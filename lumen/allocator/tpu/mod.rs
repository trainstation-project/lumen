pub(crate) mod buffer;
#[cfg(test)]
mod tests;

use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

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

/// The first address handed out, and the least alignment of and gap between buffers.
const FIRST: usize = 1 << 40;
const PAGE: usize = 1 << 12;

/// Rows of a buffer of `nbytes` at `alignment`: whole rows, a whole number of `alignment`s.
fn rows(nbytes: usize, alignment: usize) -> usize {
    let rows = nbytes.div_ceil(ROW).max(1);
    rows.next_multiple_of((alignment / ROW).max(1))
}

/// Allocator for one TPU device: each allocation is a runtime buffer of its own, which its storage holds. Its
/// pointer is an address lumen hands out, each buffer a range of its own: views and workspace slots are offsets
/// from it, as on other devices, though nothing reads through it.
pub struct TpuAllocator {
    index: usize,
    /// The next free address.
    next: Mutex<usize>,
    allocated: AtomicUsize,
}

impl TpuAllocator {
    pub fn new(index: usize) -> Self {
        TpuAllocator {
            index,
            next: Mutex::new(FIRST),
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

        let base = {
            let mut next = self.next.lock().unwrap_or_else(|e| e.into_inner());
            let base = next.next_multiple_of(alignment.max(PAGE));
            *next = base + size + PAGE;
            base
        };

        let total = self.allocated.fetch_add(size, Ordering::Relaxed) + size;
        crate::profiler::report_memory(Device::Tpu(self.index), base, size as i64, total, total);

        let ptr = NonNull::new(base as *mut u8).expect("addresses start at FIRST");
        let buffer = Arc::new(Buffer::new(handle, rows));
        DataPtr::tpu(ptr, nbytes, alignment, self, buffer)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, nbytes: usize, alignment: usize) {
        let size = rows(nbytes, alignment) * ROW;
        let total = self.allocated.fetch_sub(size, Ordering::Relaxed) - size;
        let base = ptr.as_ptr().addr();
        crate::profiler::report_memory(Device::Tpu(self.index), base, -(size as i64), total, total);
    }
}
