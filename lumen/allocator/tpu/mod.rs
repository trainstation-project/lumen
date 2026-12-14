//! TPU allocator: one runtime buffer per device holds every tensor, addressed in 512-byte rows.

mod reserved;
#[cfg(test)]
mod tests;

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard};

use super::{Allocator, DataPtr, Region};
use crate::device::Device;
use crate::device::tpu::Tpu;
use reserved::Reserved;

/// Bytes per row of the TPU region; allocations are whole rows.
pub(crate) const ROW: usize = 512;

/// Row-count granularity of the region: highly composite so common tile heights divide it.
const TILE_ROWS: usize = 8 * 64 * 9 * 5 * 7;

/// Allocator for one TPU device, sub-allocating a single reserved runtime buffer.
pub struct TpuAllocator {
    index: usize,
    region: Region,
    reserved: Mutex<Option<Reserved>>,
}

impl TpuAllocator {
    /// Allocator for device `index`, rounding `capacity` down to a whole number of `TILE_ROWS` rows.
    pub fn new(index: usize, capacity: usize) -> Self {
        let unit = TILE_ROWS * ROW;

        let capacity = match capacity >= unit {
            true => capacity - capacity % unit,
            false => capacity,
        };

        TpuAllocator {
            index,
            region: Region::new(Device::Tpu(index), capacity),
            reserved: Mutex::new(None),
        }
    }

    /// Locks the reserved buffer, ignoring poisoning.
    fn lock(&self) -> MutexGuard<'_, Option<Reserved>> {
        self.reserved.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Allocator for TpuAllocator {
    /// Takes `nbytes` rounded up to whole rows at a multiple of `alignment` (at least a row).
    fn allocate(self: Arc<Self>, nbytes: usize, alignment: usize) -> DataPtr {
        let reserve = |n| {
            let reserved = Reserved::new(self.index, n);
            let base = reserved.base();
            *self.lock() = Some(reserved);
            base
        };

        let rows = nbytes.next_multiple_of(ROW);
        let ptr = self.region.take(rows, alignment.max(ROW), reserve, || {});

        DataPtr::new(ptr, nbytes, alignment, self)
    }

    /// Returns the rows of a block from `allocate`.
    unsafe fn deallocate(&self, ptr: NonNull<u8>, nbytes: usize, _alignment: usize) {
        self.region.give(ptr, nbytes.next_multiple_of(ROW))
    }
}

/// Allocator of device `index`, or an error if nothing was ever allocated there.
fn allocated(index: usize) -> Result<Arc<TpuAllocator>, String> {
    let allocator = Tpu::allocators().get(&index).cloned();
    allocator.ok_or_else(|| format!("nothing is allocated on tpu:{index}"))
}

/// Calls `f` with TPU `index`'s reserved buffer, or errors when it has none.
fn with_reserved<R>(
    index: usize,
    f: impl FnOnce(&mut Reserved) -> Result<R, String>,
) -> Result<R, String> {
    let allocator = allocated(index)?;
    let mut reserved = allocator.lock();
    let reserved = reserved.as_mut();
    f(reserved.ok_or_else(|| format!("nothing is allocated on tpu:{index}"))?)
}

/// Runs `executable` on TPU `index`'s buffer.
pub(crate) fn run(
    index: usize,
    executable: *mut c_void,
    scalars: &[i32],
    host: &[u8],
) -> Result<(), String> {
    with_reserved(index, |r| r.run(executable, scalars, host))
}

/// Row indices of `ptrs` in TPU `index`'s buffer.
pub(crate) fn rows_of(index: usize, ptrs: &[*const u8]) -> Result<Vec<i32>, String> {
    with_reserved(index, |r| r.rows_of(ptrs))
}

/// Waits for TPU `index`'s pending work; a no-op when it has no buffer.
pub(crate) fn wait(index: usize) -> Result<(), String> {
    let Ok(allocator) = allocated(index) else {
        return Ok(());
    };

    allocator.lock().as_ref().map_or(Ok(()), Reserved::wait)
}

/// Readiness event of TPU `index`'s buffer, `None` when it has none.
pub(crate) fn ready_event(index: usize) -> Result<Option<NonNull<c_void>>, String> {
    let Ok(allocator) = allocated(index) else {
        return Ok(None);
    };

    let reserved = allocator.lock();
    reserved.as_ref().map(Reserved::ready_event).transpose()
}

/// Rows in TPU `index`'s reserved buffer, 0 when unreserved.
pub(crate) fn rows(index: usize) -> Result<usize, String> {
    let allocator = allocated(index)?;
    Ok(allocator.lock().as_ref().map_or(0, Reserved::rows))
}

/// Copies bytes at `ptr` on TPU `index` into `dst`.
pub(crate) fn copy_to_host(index: usize, ptr: NonNull<u8>, dst: &mut [u8]) -> Result<(), String> {
    with_reserved(index, |r| r.read(ptr, dst))
}
