use std::ffi::c_void;
use std::ptr::NonNull;

use super::ROW;
use crate::device::tpu::{error, ffi};

/// Runtime buffer backing a TPU device's region.
pub(super) struct Reserved {
    index: usize,
    /// Runtime handle of the buffer; a run replaces it with its result buffer.
    buffer: NonNull<c_void>,
    /// Device address of the buffer's first byte.
    base: usize,
    size: usize,
}

unsafe impl Send for Reserved {}

impl Reserved {
    /// Allocates a runtime buffer of `nbytes` (whole rows) on device `index`.
    pub(super) fn new(index: usize, nbytes: usize) -> Self {
        let size = nbytes - nbytes % ROW;
        let mut base = 0;
        let buffer = unsafe { ffi::lumen_tpu_alloc(index as i32, size, &mut base) };

        let buffer = NonNull::new(buffer).filter(|_| base != 0);
        let buffer = buffer.unwrap_or_else(|| {
            panic!(
                "TPU out of memory: failed to reserve {size} bytes on tpu:{index}: {}",
                error()
            )
        });

        Reserved {
            index,
            buffer,
            base,
            size,
        }
    }

    /// Device address of the buffer's first byte.
    pub(super) fn base(&self) -> NonNull<u8> {
        NonNull::new(self.base as *mut u8).expect("checked in new")
    }

    /// Copies `dst.len()` bytes at `ptr` from the buffer into `dst`.
    pub(super) fn read(&self, ptr: NonNull<u8>, dst: &mut [u8]) -> Result<(), String> {
        let offset = ptr.as_ptr().addr().wrapping_sub(self.base);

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
                self.buffer.as_ptr(),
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
    pub(super) fn rows_of(&self, ptrs: &[*const u8]) -> Result<Vec<i32>, String> {
        let row = |ptr: &*const u8| {
            let offset = ptr.addr().wrapping_sub(self.base);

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
    pub(super) fn run(
        &mut self,
        executable: *mut c_void,
        scalars: &[i32],
        host: &[u8],
    ) -> Result<(), String> {
        let mut region = self.buffer.as_ptr();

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
        self.buffer = NonNull::new(region).expect("a run's result is the region");

        match failed {
            0 => Ok(()),
            _ => Err(error()),
        }
    }

    /// Blocks until work queued on the buffer finishes.
    pub(super) fn wait(&self) -> Result<(), String> {
        match unsafe { ffi::lumen_tpu_wait(self.buffer.as_ptr()) } {
            0 => Ok(()),
            _ => Err(error()),
        }
    }

    /// Event that fires when the buffer is ready.
    pub(super) fn ready_event(&self) -> Result<NonNull<c_void>, String> {
        let event = unsafe { ffi::lumen_tpu_ready_event(self.buffer.as_ptr()) };
        NonNull::new(event).ok_or_else(error)
    }

    /// Rows in the buffer.
    pub(super) fn rows(&self) -> usize {
        self.size / ROW
    }
}

impl Drop for Reserved {
    fn drop(&mut self) {
        unsafe { ffi::lumen_tpu_free(self.buffer.as_ptr()) }
    }
}
