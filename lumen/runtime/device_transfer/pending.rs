//! Copies in flight: each host range a device is still writing, or still reading, with the event that ends it.
use std::ops::Range;
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::Tensor;
use crate::runtime::event::Event;

/// A started copy, over the host memory it writes (to the host) or reads (to a device).
pub struct Pending {
    host: Range<usize>,
    event: Box<dyn Event>,
    /// Host work left once the event is done: moving staged bytes to where they belong.
    finish: Option<Box<dyn FnOnce() + Send>>,
    /// What the copy reads and writes, alive until it is done.
    _keep: Vec<Tensor>,
}

impl Pending {
    /// A copy that `event`, recorded after it, ends.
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

    /// The copy with `finish` run on the host after its event. It must not wait on a tensor.
    #[cfg_attr(not(any(lumen_cuda_linked, lumen_tpu_linked)), allow(dead_code))]
    pub(super) fn then(mut self, finish: impl FnOnce() + Send + 'static) -> Self {
        self.finish = Some(Box::new(finish));
        self
    }

    /// Whether it reads or writes any of the `nbytes` at `addr`.
    fn uses(&self, addr: usize, nbytes: usize) -> bool {
        self.host.start < addr + nbytes && addr < self.host.end
    }

    /// Blocks until the copy is done.
    fn complete(&mut self) {
        self.event
            .synchronize()
            .unwrap_or_else(|e| panic!("waiting for a copy failed: {e}"));

        if let Some(finish) = self.finish.take() {
            finish();
        }
    }
}

/// The copies started and not yet known to be done, oldest first.
static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());

fn lock() -> MutexGuard<'static, Vec<Pending>> {
    PENDING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The addresses from `t`'s first element to its last.
fn range(t: &Tensor) -> Range<usize> {
    let span = t.span();
    let start = span.data_ptr().addr();
    start..start + span.nbytes()
}

/// Completes the copies `ready` picks. The lock is held throughout, so another thread waiting for one of them can't
/// find it gone before its data is there; their tensors are freed after it is released.
fn complete(mut pending: MutexGuard<'static, Vec<Pending>>, ready: impl Fn(&Pending) -> bool) {
    let (mut done, left): (Vec<_>, _) = std::mem::take(&mut *pending).into_iter().partition(ready);
    *pending = left;
    done.iter_mut().for_each(Pending::complete);
    drop(pending);
}

/// Tracks a started copy until it is waited for, or found done when a later one starts.
#[cfg_attr(
    not(any(lumen_cuda_linked, lumen_mps_linked, lumen_tpu_linked)),
    allow(dead_code)
)]
pub(super) fn add(copy: Pending) {
    complete(lock(), |p| p.event.query());
    lock().push(copy);
}

/// Blocks until no copy is using the `nbytes` of host memory at `addr`.
pub(crate) fn wait(addr: usize, nbytes: usize) {
    complete(lock(), |p| p.uses(addr, nbytes));
}

/// Blocks until no copy is using host tensor `t`'s memory.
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
