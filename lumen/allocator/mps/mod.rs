#[cfg(test)]
mod tests;

use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{Allocator, DataPtr};
use crate::device::Device;

unsafe extern "C" {
    fn lumen_mps_alloc(nbytes: usize) -> *mut u8;
    fn lumen_mps_free(ptr: *mut u8);
}

#[derive(Default)]
pub struct MpsAllocator {
    allocated: AtomicUsize,
}

impl MpsAllocator {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Allocator for MpsAllocator {
    fn allocate(self: Arc<Self>, nbytes: usize, alignment: usize) -> DataPtr {
        if nbytes == 0 {
            let ptr = NonNull::new(std::ptr::without_provenance_mut(alignment)).unwrap();
            return DataPtr::new(ptr, nbytes, alignment, self);
        }

        let alloc = || NonNull::new(unsafe { lumen_mps_alloc(nbytes) });

        // Buffers freed while in flight return once their command buffers complete.
        let ptr = alloc()
            .or_else(|| {
                crate::runtime::stream::mps::synchronize();
                alloc()
            })
            .unwrap_or_else(|| panic!("mps:0 out of memory: {nbytes} bytes requested"));

        assert_eq!(
            ptr.as_ptr().addr() % alignment,
            0,
            "an MTLBuffer is page-aligned"
        );

        let total = self.allocated.fetch_add(nbytes, Ordering::Relaxed) + nbytes;
        crate::profiler::report_memory(
            Device::Mps(0),
            ptr.as_ptr().addr(),
            nbytes as i64,
            total,
            total,
        );

        DataPtr::new(ptr, nbytes, alignment, self)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, nbytes: usize, _alignment: usize) {
        if nbytes == 0 {
            return;
        }

        let total = self.allocated.fetch_sub(nbytes, Ordering::Relaxed) - nbytes;
        crate::profiler::report_memory(
            Device::Mps(0),
            ptr.as_ptr().addr(),
            -(nbytes as i64),
            total,
            total,
        );

        unsafe { lumen_mps_free(ptr.as_ptr()) }
    }
}
