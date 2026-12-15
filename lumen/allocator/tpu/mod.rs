pub(crate) mod buffer;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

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

/// A device's live buffers by address, and the next free address.
struct Live {
    buffers: BTreeMap<usize, Arc<Buffer>>,
    next: usize,
}

/// Allocator for one TPU device: each allocation is a runtime buffer of its own. A runtime device address is only
/// meaningful within its buffer, so pointers are addresses lumen hands out: each buffer a range of its own.
pub struct TpuAllocator {
    index: usize,
    live: Mutex<Live>,
    allocated: AtomicUsize,
}

impl TpuAllocator {
    pub fn new(index: usize) -> Self {
        TpuAllocator {
            index,
            live: Mutex::new(Live {
                buffers: BTreeMap::new(),
                next: FIRST,
            }),
            allocated: AtomicUsize::new(0),
        }
    }

    fn live(&self) -> MutexGuard<'_, Live> {
        self.live.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The buffer holding `ptr` and its byte offset in it.
    pub(crate) fn find(&self, ptr: *const u8) -> Result<(Arc<Buffer>, usize), String> {
        let addr = ptr.addr();
        let live = self.live();
        let found = live.buffers.range(..=addr).next_back();
        let found = found.filter(|&(&base, b)| addr < base + b.rows() * ROW);

        let (base, buffer) =
            found.ok_or_else(|| format!("{addr:#x} is in no buffer on tpu:{}", self.index))?;

        Ok((Arc::clone(buffer), addr - base))
    }
}

impl Allocator for TpuAllocator {
    fn allocate(self: Arc<Self>, nbytes: usize, alignment: usize) -> DataPtr {
        let rows = nbytes.div_ceil(ROW).max(1);
        let rows = rows.next_multiple_of((alignment / ROW).max(1));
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
            let mut live = self.live();
            let base = live.next.next_multiple_of(alignment.max(PAGE));
            live.next = base + size + PAGE;
            live.buffers
                .insert(base, Arc::new(Buffer::new(handle, rows)));
            base
        };

        let total = self.allocated.fetch_add(size, Ordering::Relaxed) + size;
        crate::profiler::report_memory(Device::Tpu(self.index), base, size as i64, total, total);

        let ptr = NonNull::new(base as *mut u8).expect("checked above");
        DataPtr::new(ptr, nbytes, alignment, self)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, _nbytes: usize, _alignment: usize) {
        let base = ptr.as_ptr().addr();
        let buffer = self.live().buffers.remove(&base).expect("a live buffer");
        let size = buffer.rows() * ROW;

        let total = self.allocated.fetch_sub(size, Ordering::Relaxed) - size;
        crate::profiler::report_memory(Device::Tpu(self.index), base, -(size as i64), total, total);
    }
}
