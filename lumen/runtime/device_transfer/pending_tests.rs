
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
    assert_eq!(Arc::strong_count(&runs), 1);
    other.wait_();
}
