//! TPU allocator: one runtime buffer per device holds every tensor, addressed in 512-byte rows.

#[cfg(test)]
mod tests;

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard};

use super::{Allocator, DataPtr, Region};
use crate::device::Device;
use crate::device::tpu::{Tpu, error, ffi};

/// Bytes per row of the TPU region; allocations are whole rows.
pub(crate) const ROW: usize = 512;

/// Row-count granularity of the region: highly composite so common tile heights divide it.
const TILE_ROWS: usize = 8 * 64 * 9 * 5 * 7;

/// Allocator for one TPU device, sub-allocating a single runtime buffer reserved when it's made.
pub struct TpuAllocator {
    index: usize,
    region: Region,
    /// Runtime handle of the buffer; a run replaces it with its result buffer.
    buffer: Mutex<NonNull<c_void>>,
    /// Device address of the buffer's first byte.
    base: NonNull<u8>,
    size: usize,
}

unsafe impl Send for TpuAllocator {}
unsafe impl Sync for TpuAllocator {}

impl TpuAllocator {
    /// Allocator for device `index`, rounding `capacity` down to a whole number of `TILE_ROWS` rows.
    pub fn new(index: usize, capacity: usize) -> Self {
        let unit = TILE_ROWS * ROW;

        let capacity = match capacity >= unit {
            true => capacity - capacity % unit,
            false => capacity,
        };

        let size = capacity - capacity % ROW;
        let mut base = 0;
        let buffer = unsafe { ffi::lumen_tpu_alloc(index as i32, size, &mut base) };
        let reserved = NonNull::new(buffer).zip(NonNull::new(base as *mut u8));

        let (buffer, base) = reserved.unwrap_or_else(|| {
            panic!(
                "TPU out of memory: failed to reserve {size} bytes on tpu:{index}: {}",
                error()
            )
        });

        TpuAllocator {
            index,
            region: Region::new(Device::Tpu(index), capacity),
            buffer: Mutex::new(buffer),
            base,
            size,
        }
    }

    /// Locks the buffer handle, ignoring poisoning.
    fn lock(&self) -> MutexGuard<'_, NonNull<c_void>> {
        self.buffer.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `dst.len()` bytes at `ptr` from the buffer into `dst`.
    fn read(&self, ptr: NonNull<u8>, dst: &mut [u8]) -> Result<(), String> {
        let buffer = self.lock();
        let offset = ptr.as_ptr().addr().wrapping_sub(self.base.as_ptr().addr());

        if offset
            .checked_add(dst.len())
            .is_none_or(|end| end > self.size)
        {
            return Err(format!(
                "{} bytes at offset {offset} are outside tpu:{}'s {}",
                dst.len(),
                self.index,
                self.size
            ));
        }

        let failed = unsafe {
            ffi::lumen_tpu_read(
                buffer.as_ptr(),
                self.size,
                offset,
                dst.as_mut_ptr().cast(),
                dst.len(),
            )
        };

        match failed {
            0 => Ok(()),
            _ => Err(error()),
        }
    }

    /// Converts device pointers into row indices of the buffer, rejecting unaligned or outside ones.
    fn rows_of(&self, ptrs: &[*const u8]) -> Result<Vec<i32>, String> {
        let row = |ptr: &*const u8| {
            let offset = ptr.addr().wrapping_sub(self.base.as_ptr().addr());

            match offset < self.size && offset.is_multiple_of(ROW) {
                true => Ok((offset / ROW) as i32),
                false => Err(format!(
                    "TPU programs read and write whole rows of {ROW} bytes: offset {offset} of \
                     tpu:{}'s memory is not one",
                    self.index
                )),
            }
        };

        ptrs.iter().map(row).collect()
    }

    /// Runs `executable` on the buffer with `scalars` and `host` bytes as extra inputs.
    fn run(&self, executable: *mut c_void, scalars: &[i32], host: &[u8]) -> Result<(), String> {
        let mut buffer = self.lock();
        let mut region = buffer.as_ptr();

        let failed = unsafe {
            ffi::lumen_tpu_run(
                executable,
                self.index as i32,
                scalars.as_ptr(),
                scalars.len(),
                host.as_ptr().cast(),
                host.len(),
                &mut region,
            )
        };

        // The run donates the buffer and hands back its output as the new region.
        *buffer = NonNull::new(region).expect("a run's result is the region");

        match failed {
            0 => Ok(()),
            _ => Err(error()),
        }
    }

    /// Blocks until work queued on the buffer finishes.
    fn wait(&self) -> Result<(), String> {
        match unsafe { ffi::lumen_tpu_wait(self.lock().as_ptr()) } {
            0 => Ok(()),
            _ => Err(error()),
        }
    }

    /// Event that fires when the buffer is ready.
    fn ready_event(&self) -> Result<NonNull<c_void>, String> {
        let event = unsafe { ffi::lumen_tpu_ready_event(self.lock().as_ptr()) };
        NonNull::new(event).ok_or_else(error)
    }
}

impl Allocator for TpuAllocator {
    /// Takes `nbytes` rounded up to whole rows at a multiple of `alignment` (at least a row).
    fn allocate(self: Arc<Self>, nbytes: usize, alignment: usize) -> DataPtr {
        let reserve = |_| self.base;

        let rows = nbytes.next_multiple_of(ROW);
        let ptr = self.region.take(rows, alignment.max(ROW), reserve, || {});

        DataPtr::new(ptr, nbytes, alignment, self)
    }

    /// Returns the rows of a block from `allocate`.
    unsafe fn deallocate(&self, ptr: NonNull<u8>, nbytes: usize, _alignment: usize) {
        self.region.give(ptr, nbytes.next_multiple_of(ROW))
    }
}

/// Frees the runtime buffer.
impl Drop for TpuAllocator {
    fn drop(&mut self) {
        unsafe { ffi::lumen_tpu_free(self.lock().as_ptr()) }
    }
}

/// Allocator of device `index`, or an error if nothing was ever allocated there.
fn allocated(index: usize) -> Result<Arc<TpuAllocator>, String> {
    let allocator = Tpu::allocators().get(&index).cloned();
    allocator.ok_or_else(|| format!("nothing is allocated on tpu:{index}"))
}

/// Runs `executable` on TPU `index`'s buffer.
pub(crate) fn run(
    index: usize,
    executable: *mut c_void,
    scalars: &[i32],
    host: &[u8],
) -> Result<(), String> {
    allocated(index)?.run(executable, scalars, host)
}

/// Row indices of `ptrs` in TPU `index`'s buffer.
pub(crate) fn rows_of(index: usize, ptrs: &[*const u8]) -> Result<Vec<i32>, String> {
    allocated(index)?.rows_of(ptrs)
}

/// Waits for TPU `index`'s pending work; a no-op when it has no allocator.
pub(crate) fn wait(index: usize) -> Result<(), String> {
    allocated(index).map_or(Ok(()), |a| a.wait())
}

/// Readiness event of TPU `index`'s buffer, `None` when it has no allocator.
pub(crate) fn ready_event(index: usize) -> Result<Option<NonNull<c_void>>, String> {
    allocated(index).map_or(Ok(None), |a| a.ready_event().map(Some))
}

/// Rows in TPU `index`'s buffer.
pub(crate) fn rows(index: usize) -> Result<usize, String> {
    Ok(allocated(index)?.size / ROW)
}

/// Copies bytes at `ptr` on TPU `index` into `dst`.
pub(crate) fn copy_to_host(index: usize, ptr: NonNull<u8>, dst: &mut [u8]) -> Result<(), String> {
    allocated(index)?.read(ptr, dst)
}
