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
mod tests {
    use std::any::Any;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;
    use crate::device::Device;
    use crate::runtime::event::Recorded;

    /// An event done once its flag is set, or once it is waited for.
    struct Flag(Arc<AtomicBool>);

    impl Event for Flag {
        fn device(&self) -> Device {
            Device::Cpu(0)
        }
        fn timing(&self) -> bool {
            false
        }
        fn record(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn marks(&self) -> Option<&Arc<Recorded>> {
            None
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn query(&self) -> bool {
            self.0.load(Ordering::SeqCst)
        }
        fn synchronize(&self) -> Result<(), String> {
            self.0.store(true, Ordering::SeqCst);
            Ok(())
        }
    }

    /// The tests share `PENDING`, and starting a copy completes the finished ones.
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

    /// Starts a copy of `value` into all of `dst`, its flag returned.
    fn start(dst: &Tensor, value: f32) -> Arc<AtomicBool> {
        let done = Arc::new(AtomicBool::new(false));
        let to = dst.clone();
        let event = Box::new(Flag(done.clone()));

        add(Pending::new(dst, event, vec![dst.clone()]).then(move || {
            let at = to.data_ptr().cast::<f32>();
            (0..to.numel()).for_each(|i| unsafe { at.add(i).write(value) });
        }));

        done
    }

    fn zeros() -> Tensor {
        Tensor::from_slice(&[0.0f32; 4], crate::DType::F32)
    }

    #[test]
    fn a_read_waits_for_the_copy() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let t = zeros();
        let done = start(&t, 3.0);
        assert!(!done.load(Ordering::SeqCst));
        assert_eq!(t.to_vec::<f32>(), [3.0; 4]);
        assert!(done.load(Ordering::SeqCst));
    }

    #[test]
    fn a_write_lands_after_the_copy() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let t = zeros();
        start(&t, 3.0);
        t.fill_(crate::Scalar::Float(5.0));
        assert_eq!(t.to_vec::<f32>(), [5.0; 4]);
    }

    #[test]
    fn a_wait_leaves_other_tensors_copies_pending() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (a, b) = (zeros(), zeros());
        let (first, second) = (start(&a, 1.0), start(&b, 2.0));
        a.wait_();
        assert!(first.load(Ordering::SeqCst) && !second.load(Ordering::SeqCst));
        assert_eq!(b.to_vec::<f32>(), [2.0; 4]);
    }

    #[test]
    fn a_plan_on_the_cpu_waits_for_its_inputs() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let t = zeros();
        start(&t, 3.0);
        let cast = t.to_dtype(crate::DType::F64).unwrap();
        assert_eq!(cast.to_vec::<f64>(), [3.0; 4]);
    }

    #[test]
    fn a_finished_copy_is_released_without_a_wait() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (t, other) = (zeros(), zeros());
        let runs = Arc::new(AtomicUsize::new(0));
        let count = runs.clone();
        let event = Box::new(Flag(Arc::new(AtomicBool::new(true))));

        add(Pending::new(&t, event, vec![t.clone()]).then(move || {
            count.fetch_add(1, Ordering::SeqCst);
        }));

        start(&other, 1.0);
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        // The closure's reference is gone with the copy.
        assert_eq!(Arc::strong_count(&runs), 1);
        other.wait_();
    }
}
