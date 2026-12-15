use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Mutex, MutexGuard};

use crate::device::tpu::ffi;

/// One storage's runtime buffer on a TPU.
pub(crate) struct Buffer {
    /// Runtime handle of the buffer; a run donates it and hands back its result in its place.
    handle: Mutex<NonNull<c_void>>,
    /// Address of the buffer's first byte: lumen's own, disjoint from every other buffer's, never dereferenced.
    base: usize,
    rows: usize,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    /// The buffer of runtime `handle`, at lumen's address `base`, `rows` rows long.
    pub(super) fn new(handle: NonNull<c_void>, base: usize, rows: usize) -> Self {
        Buffer {
            handle: Mutex::new(handle),
            base,
            rows,
        }
    }

    /// Address of the buffer's first byte.
    pub(crate) fn base(&self) -> usize {
        self.base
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
        unsafe { ffi::lumen_tpu_free(self.lock().as_ptr()) }
    }
}
