use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Mutex, MutexGuard};

use super::lumen_tpu_free;

pub(crate) struct Buffer {
    /// Donated on run and replaced by its result.
    handle: Mutex<NonNull<c_void>>,
    rows: usize,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    pub(super) fn new(handle: NonNull<c_void>, rows: usize) -> Self {
        Buffer {
            handle: Mutex::new(handle),
            rows,
        }
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, NonNull<c_void>> {
        self.handle.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe { lumen_tpu_free(self.lock().as_ptr()) }
    }
}
