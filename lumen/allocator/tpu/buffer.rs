use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Mutex, MutexGuard};

use super::lumen_tpu_free;

/// One storage's runtime buffer on a TPU.
pub(crate) struct Buffer {
    /// Runtime handle of the buffer; a run donates it and hands back its result in its place.
    handle: Mutex<NonNull<c_void>>,
    rows: usize,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    /// The buffer of runtime `handle`, `rows` rows long.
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
