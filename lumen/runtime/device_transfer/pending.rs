use std::ops::Range;
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::Tensor;
use crate::runtime::event::Event;

pub struct Pending {
    host: Range<usize>,
    event: Box<dyn Event>,
    finish: Option<Box<dyn FnOnce() + Send>>,
    _keep: Vec<Tensor>,
}

impl Pending {
    #[cfg_attr(
        not(any(lumen_cuda_linked, lumen_mps_linked, lumen_tpu_linked)),
        allow(dead_code)
    )]
    pub(super) fn new(host: &Tensor, event: Box<dyn Event>, keep: Vec<Tensor>) -> Self {
        Pending {
            host: range(host),
            event,
            finish: None,
            _keep: keep,
        }
    }

    /// `finish` runs on the host after `event` and must not wait on a tensor.
    #[cfg_attr(not(any(lumen_cuda_linked, lumen_tpu_linked)), allow(dead_code))]
    pub(super) fn then(mut self, finish: impl FnOnce() + Send + 'static) -> Self {
        self.finish = Some(Box::new(finish));
        self
    }

    fn uses(&self, addr: usize, nbytes: usize) -> bool {
        self.host.start < addr + nbytes && addr < self.host.end
    }

    fn complete(&mut self) {
        self.event
            .synchronize()
            .unwrap_or_else(|e| panic!("waiting for a copy failed: {e}"));

        if let Some(finish) = self.finish.take() {
            finish();
        }
    }
}

static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());

fn lock() -> MutexGuard<'static, Vec<Pending>> {
    PENDING.lock().unwrap_or_else(PoisonError::into_inner)
}

fn range(t: &Tensor) -> Range<usize> {
    let span = t.span();
    let start = span.data_ptr().addr();
    start..start + span.nbytes()
}

/// Hold lock across completion so waiters cannot observe an entry removed before its data lands;
/// drop tensors after releasing.
fn complete(mut pending: MutexGuard<'static, Vec<Pending>>, ready: impl Fn(&Pending) -> bool) {
    let (mut done, left): (Vec<_>, _) = std::mem::take(&mut *pending).into_iter().partition(ready);
    *pending = left;
    done.iter_mut().for_each(Pending::complete);
    drop(pending);
}

#[cfg_attr(
    not(any(lumen_cuda_linked, lumen_mps_linked, lumen_tpu_linked)),
    allow(dead_code)
)]
pub(super) fn add(copy: Pending) {
    complete(lock(), |p| p.event.query());
    lock().push(copy);
}

pub(crate) fn wait(addr: usize, nbytes: usize) {
    complete(lock(), |p| p.uses(addr, nbytes));
}

pub(crate) fn wait_for(t: &Tensor) {
    let host = range(t);

    if !lock().iter().any(|p| p.uses(host.start, host.len())) {
        return;
    }

    let mut op = crate::profiler::record_op(crate::runtime::wait::WAIT.name(), || vec![t.ty()]);
    op.outputs(|| vec![t.ty()]);
    wait(host.start, host.len());
}

#[cfg(test)]
#[path = "pending_tests.rs"]
mod tests;
