//! The TPU stream, synchronized on the device's buffer, and the batches its launches collect in to run as one
//! executable.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use super::Stream;
use crate::allocator::tpu::buffer::Buffer;
use crate::device::tpu::error;
use crate::runtime::kernel::tpu::{Assembled, Lowered, run};

unsafe extern "C" {
    fn lumen_tpu_wait(buffer: *mut std::ffi::c_void) -> i32;
}

/// lumen's stream on TPU device `index`.
pub struct TpuStream {
    pub index: usize,
}

impl Stream for TpuStream {
    /// Blocks until the TPU's queued work finishes, panicking if the wait fails.
    fn synchronize(&self) {
        wait(self.index).unwrap_or_else(|e| panic!("{e}"))
    }
}

/// For each TPU, a buffer its last run wrote: it is ready once every run so far finished.
fn runs() -> std::sync::MutexGuard<'static, HashMap<usize, Arc<Buffer>>> {
    static LAST: OnceLock<Mutex<HashMap<usize, Arc<Buffer>>>> = OnceLock::new();
    let last = LAST.get_or_init(Default::default);
    last.lock().unwrap_or_else(|e| e.into_inner())
}

/// Records `buffer` as one TPU `index`'s last run wrote.
pub(crate) fn ran(index: usize, buffer: Arc<Buffer>) {
    runs().insert(index, buffer);
}

/// A buffer TPU `index`'s last run wrote, if any ran.
pub(crate) fn last(index: usize) -> Option<Arc<Buffer>> {
    runs().get(&index).cloned()
}

/// Blocks until TPU `index`'s queued work finishes: its last run, which ran after every one before; a no-op when
/// nothing ran.
pub(crate) fn wait(index: usize) -> Result<(), String> {
    let Some(last) = last(index) else {
        return Ok(());
    };

    match unsafe { lumen_tpu_wait(last.lock().as_ptr()) } {
        0 => Ok(()),
        _ => Err(error()),
    }
}

/// An open batch: its device, the launches collected so far, and whether some already ran (a flush, or a launch
/// with host data), so the batch is more than one program.
pub(crate) struct Open {
    pub(crate) index: usize,
    pub(crate) launches: Vec<Lowered>,
    pub(crate) split: bool,
}

// Per thread, the stack of open batches.
thread_local! {
    pub(crate) static BATCHES: RefCell<Vec<Open>> = const { RefCell::new(Vec::new()) };
}

/// Collects TPU launches on one device so they run as a single executable; dropping it unrun
/// discards them.
pub(crate) struct Batch {
    /// Whether `run` consumed the batch.
    ran: bool,
}

impl Batch {
    /// Opens a batch on device `index`.
    pub(crate) fn new(index: usize) -> Batch {
        BATCHES.with(|b| {
            b.borrow_mut().push(Open {
                index,
                launches: Vec::new(),
                split: false,
            })
        });
        Batch { ran: false }
    }

    /// Runs every launch collected in the batch; the program it ran when the batch was that one program.
    pub(crate) fn run(mut self) -> Result<Option<Assembled>, String> {
        self.ran = true;
        let open = BATCHES.with(|b| b.borrow_mut().pop()).expect("a batch");
        let assembled = run(open.index, &open.launches, &[])?;
        Ok(assembled.filter(|_| !open.split))
    }
}

/// Runs the launches pending in the innermost batch now, when it is on device `index`.
pub(crate) fn flush(index: usize) -> Result<(), String> {
    let pending = BATCHES.with(|b| match b.borrow_mut().last_mut() {
        Some(open) if open.index == index && !open.launches.is_empty() => {
            open.split = true;
            std::mem::take(&mut open.launches)
        }
        _ => Vec::new(),
    });

    run(index, &pending, &[]).map(drop)
}

impl Drop for Batch {
    /// Discards the batch's launches unless it ran.
    fn drop(&mut self) {
        if !self.ran {
            BATCHES.with(|b| b.borrow_mut().pop());
        }
    }
}
