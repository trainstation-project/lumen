pub(crate) mod buffer;
#[cfg(test)]
mod tests;

use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{Allocator, DataPtr};
use crate::device::Device;
use crate::device::tpu::error;
use buffer::Buffer;

unsafe extern "C" {
    fn lumen_tpu_alloc(index: i32, nbytes: usize) -> *mut std::ffi::c_void;
    fn lumen_tpu_free(buffer: *mut std::ffi::c_void);
}

/// Bytes per row of a TPU buffer; buffers are whole rows.
pub(crate) const ROW: usize = 512;

fn rows(nbytes: usize, alignment: usize) -> usize {
    let rows = nbytes.div_ceil(ROW).max(1);
    rows.next_multiple_of((alignment / ROW).max(1))
}

pub struct TpuAllocator {
    index: usize,
    allocated: AtomicUsize,
}

impl TpuAllocator {
    pub fn new(index: usize) -> Self {
        TpuAllocator {
            index,
            allocated: AtomicUsize::new(0),
        }
    }
}

impl Allocator for TpuAllocator {
    fn allocate(self: Arc<Self>, nbytes: usize, alignment: usize) -> DataPtr {
        let rows = rows(nbytes, alignment);
        let size = rows * ROW;
        let handle = unsafe { lumen_tpu_alloc(self.index as i32, size) };

        let handle = NonNull::new(handle).unwrap_or_else(|| {
            panic!(
                "TPU out of memory: failed to allocate {size} bytes on tpu:{}: {}",
                self.index,
                error()
            )
        });

        let buffer = Arc::new(Buffer::new(handle, rows));
        let addr = Arc::as_ptr(&buffer).addr();

        let total = self.allocated.fetch_add(size, Ordering::Relaxed) + size;
        crate::profiler::report_memory(Device::Tpu(self.index), addr, size as i64, total, total);

        DataPtr::tpu(buffer, nbytes, alignment, self)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, nbytes: usize, alignment: usize) {
        let size = rows(nbytes, alignment) * ROW;
        let total = self.allocated.fetch_sub(size, Ordering::Relaxed) - size;
        let base = ptr.as_ptr().addr();
        crate::profiler::report_memory(Device::Tpu(self.index), base, -(size as i64), total, total);
    }
}
