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

pub struct TpuStream {
    pub index: usize,
}

impl Stream for TpuStream {
    fn synchronize(&self) {
        wait(self.index).unwrap_or_else(|e| panic!("{e}"))
    }
}

fn runs() -> std::sync::MutexGuard<'static, HashMap<usize, Arc<Buffer>>> {
    static LAST: OnceLock<Mutex<HashMap<usize, Arc<Buffer>>>> = OnceLock::new();
    let last = LAST.get_or_init(Default::default);
    last.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn ran(index: usize, buffer: Arc<Buffer>) {
    runs().insert(index, buffer);
}

pub(crate) fn last(index: usize) -> Option<Arc<Buffer>> {
    runs().get(&index).cloned()
}

pub(crate) fn wait(index: usize) -> Result<(), String> {
    let Some(last) = last(index) else {
        return Ok(());
    };

    match unsafe { lumen_tpu_wait(last.lock().as_ptr()) } {
        0 => Ok(()),
        _ => Err(error()),
    }
}

pub(crate) struct Open {
    pub(crate) index: usize,
    pub(crate) launches: Vec<Lowered>,
    /// True once any launch already ran (flush or host data), so the batch is not one program.
    pub(crate) split: bool,
}

thread_local! {
    pub(crate) static BATCHES: RefCell<Vec<Open>> = const { RefCell::new(Vec::new()) };
}

pub(crate) struct Batch {
    ran: bool,
}

impl Batch {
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

    pub(crate) fn run(mut self) -> Result<Option<Assembled>, String> {
        self.ran = true;
        let open = BATCHES.with(|b| b.borrow_mut().pop()).expect("a batch");
        let assembled = run(open.index, &open.launches, &[])?;
        Ok(assembled.filter(|_| !open.split))
    }
}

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
    fn drop(&mut self) {
        if !self.ran {
            BATCHES.with(|b| b.borrow_mut().pop());
        }
    }
}
