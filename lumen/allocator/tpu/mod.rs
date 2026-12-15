pub(crate) mod buffer;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use super::{Allocator, DataPtr};
use crate::device::Device;
use crate::device::tpu::{Tpu, error};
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

/// Allocator for one TPU device: each allocation is a runtime buffer of its own. A runtime device address is only
/// meaningful within its buffer, so pointers are addresses lumen hands out: each buffer a range of its own.
pub struct TpuAllocator {
    index: usize,
    /// Live buffers by address.
    buffers: Mutex<BTreeMap<usize, Arc<Buffer>>>,
    /// The next free address.
    next: Mutex<usize>,
    /// A buffer the device's last run wrote: it is ready once every run so far finished.
    last: Mutex<Option<Arc<Buffer>>>,
    allocated: AtomicUsize,
}

impl TpuAllocator {
    pub fn new(index: usize) -> Self {
        TpuAllocator {
            index,
            buffers: Mutex::default(),
            next: Mutex::new(FIRST),
            last: Mutex::default(),
            allocated: AtomicUsize::new(0),
        }
    }

    fn buffers(&self) -> MutexGuard<'_, BTreeMap<usize, Arc<Buffer>>> {
        self.buffers.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The buffer holding device address `ptr` and its byte offset in it.
    pub(crate) fn find(&self, ptr: *const u8) -> Result<(Arc<Buffer>, usize), String> {
        let addr = ptr.addr();
        let buffers = self.buffers();
        let found = buffers.range(..=addr).next_back();
        let found = found.filter(|&(&base, b)| addr < base + b.rows() * ROW);

        let (base, buffer) =
            found.ok_or_else(|| format!("{addr:#x} is in no buffer on tpu:{}", self.index))?;

        Ok((Arc::clone(buffer), addr - base))
    }

    /// A buffer the device's last run wrote, if any ran.
    pub(crate) fn last(&self) -> Option<Arc<Buffer>> {
        self.last.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Records `buffer` as one the device's last run wrote.
    pub(crate) fn ran(&self, buffer: Arc<Buffer>) {
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Some(buffer);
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
            let mut next = self.next.lock().unwrap_or_else(|e| e.into_inner());
            let base = next.next_multiple_of(alignment.max(PAGE));
            *next = base + size + PAGE;
            base
        };

        let buffer = Buffer::new(handle, rows);

        self.buffers().insert(base, Arc::new(buffer));

        let total = self.allocated.fetch_add(size, Ordering::Relaxed) + size;
        crate::profiler::report_memory(Device::Tpu(self.index), base, size as i64, total, total);

        let ptr = NonNull::new(base as *mut u8).expect("checked above");
        DataPtr::new(ptr, nbytes, alignment, self)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, _nbytes: usize, _alignment: usize) {
        let base = ptr.as_ptr().addr();
        let buffer = self.buffers().remove(&base).expect("a live buffer");
        let size = buffer.rows() * ROW;

        let total = self.allocated.fetch_sub(size, Ordering::Relaxed) - size;
        crate::profiler::report_memory(Device::Tpu(self.index), base, -(size as i64), total, total);
    }
}

/// Where pointers on a TPU are: the distinct buffers holding them and, for each pointer, its buffer's index there
/// and its row in that buffer.
#[derive(Clone, Default)]
pub(crate) struct Located {
    pub(crate) buffers: Vec<Arc<Buffer>>,
    pub(crate) at: Vec<usize>,
    pub(crate) rows: Vec<i32>,
}

impl Located {
    /// The buffers (their positions in `buffers`) holding the pointers at `written`, in order, once each.
    pub(crate) fn writes(&self, written: &[usize]) -> Vec<usize> {
        let mut writes: Vec<usize> = written.iter().map(|&p| self.at[p]).collect();
        writes.sort_unstable();
        writes.dedup();
        writes
    }
}

/// Locates `ptrs` on TPU `index`; each must start a row of its buffer.
pub(crate) fn locate(index: usize, ptrs: &[*const u8]) -> Result<Located, String> {
    let allocator = Tpu::allocator_of(index);
    let mut located = Located::default();

    for &ptr in ptrs {
        // An empty operand has no buffer: it reads nothing, so it is placed at the start of one the kernel has.
        if ptr.is_null() {
            located.at.push(0);
            located.rows.push(0);
            continue;
        }

        let (buffer, offset) = allocator.find(ptr)?;

        if !offset.is_multiple_of(ROW) {
            return Err(format!(
                "TPU programs read and write whole rows of {ROW} bytes: offset {offset} of a buffer on \
                 tpu:{index} is not one"
            ));
        }

        let at = match located.buffers.iter().position(|b| Arc::ptr_eq(b, &buffer)) {
            Some(at) => at,
            None => {
                located.buffers.push(buffer);
                located.buffers.len() - 1
            }
        };

        located.at.push(at);
        located.rows.push((offset / ROW) as i32);
    }

    if located.buffers.is_empty() && !ptrs.is_empty() {
        return Err(format!("a launch on tpu:{index} has only empty operands"));
    }

    Ok(located)
}
