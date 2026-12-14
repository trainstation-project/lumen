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

    pub(crate) fn offset(&self, ptr: *const u8) -> usize {
        ptr.addr().wrapping_sub(self.base.as_ptr().addr())
    }

    pub(crate) fn size(&self) -> usize {
        self.size
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, NonNull<c_void>> {
        self.buffer.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn rows_of(&self, ptrs: &[*const u8]) -> Result<Vec<i32>, String> {
        let row = |ptr: &*const u8| {
            let offset = self.offset(*ptr);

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

        *buffer = NonNull::new(region).expect("a run's result is the region");

        match failed {
            0 => Ok(()),
            _ => Err(error()),
        }
    }

    fn wait(&self) -> Result<(), String> {
        match unsafe { ffi::lumen_tpu_wait(self.lock().as_ptr()) } {
            0 => Ok(()),
            _ => Err(error()),
        }
    }

    fn ready_event(&self) -> Result<NonNull<c_void>, String> {
        let event = unsafe { ffi::lumen_tpu_ready_event(self.lock().as_ptr()) };
        NonNull::new(event).ok_or_else(error)
    }
}

impl Allocator for TpuAllocator {
    fn allocate(self: Arc<Self>, nbytes: usize, alignment: usize) -> DataPtr {
        let reserve = |_| self.base;
        let rows = nbytes.next_multiple_of(ROW);
        let ptr = self.region.take(rows, alignment.max(ROW), reserve, || {});

        DataPtr::new(ptr, nbytes, alignment, self)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, nbytes: usize, _alignment: usize) {
        self.region.give(ptr, nbytes.next_multiple_of(ROW))
    }
}

impl Drop for TpuAllocator {
    fn drop(&mut self) {
        unsafe { ffi::lumen_tpu_free(self.lock().as_ptr()) }
    }
}

pub(crate) fn allocated(index: usize) -> Result<Arc<TpuAllocator>, String> {
    let allocator = Tpu::allocators().get(&index).cloned();
    allocator.ok_or_else(|| format!("nothing is allocated on tpu:{index}"))
}

pub(crate) fn run(
    index: usize,
    executable: *mut c_void,
    scalars: &[i32],
    host: &[u8],
) -> Result<(), String> {
    allocated(index)?.run(executable, scalars, host)
}

pub(crate) fn rows_of(index: usize, ptrs: &[*const u8]) -> Result<Vec<i32>, String> {
    allocated(index)?.rows_of(ptrs)
}

pub(crate) fn wait(index: usize) -> Result<(), String> {
    allocated(index).map_or(Ok(()), |a| a.wait())
}

pub(crate) fn ready_event(index: usize) -> Result<Option<NonNull<c_void>>, String> {
    allocated(index).map_or(Ok(None), |a| a.ready_event().map(Some))
}

pub(crate) fn rows(index: usize) -> Result<usize, String> {
    Ok(allocated(index)?.size() / ROW)
}
