#[cfg(test)]
mod tests;

use std::ptr::NonNull;
use std::sync::Arc;

use super::{Allocator, DataPtr, Region};
use crate::device::Device;

unsafe extern "C" {
    fn lumen_mps_alloc(nbytes: usize) -> *mut u8;
    fn lumen_mps_free(ptr: *mut u8);
}

pub struct MpsAllocator {
    region: Region,
}

impl MpsAllocator {
    pub fn new(capacity: usize) -> Self {
        MpsAllocator {
            region: Region::new(Device::Mps(0), capacity),
        }
    }
}

impl Allocator for MpsAllocator {
    fn allocate(self: Arc<Self>, nbytes: usize, alignment: usize) -> DataPtr {
        let reserve = |nbytes| {
            let ptr = unsafe { lumen_mps_alloc(nbytes) };
            let ptr = NonNull::new(ptr);
            ptr.unwrap_or_else(|| panic!("Metal out of memory: failed to allocate {nbytes} bytes"))
        };

        let synchronize = crate::runtime::stream::mps::synchronize;
        let ptr = self.region.take(nbytes, alignment, reserve, synchronize);

        DataPtr::new(ptr, nbytes, alignment, self)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, nbytes: usize, _alignment: usize) {
        self.region.give(ptr, nbytes)
    }
}

impl Drop for MpsAllocator {
    fn drop(&mut self) {
        if let Some(base) = self.region.base() {
            unsafe { lumen_mps_free(base.as_ptr()) }
        }
    }
}
