//! TPU allocator tests, run only with the TPU runtime linked.

use std::sync::Arc;

use super::TpuAllocator;
use crate::Allocator;
use crate::allocator::ALIGNMENT;
use crate::device::tpu::{ONE_AT_A_TIME, memory};

/// Holds the TPU for one test at a time.
fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn the_allocator_reserves_device_memory_and_rewinds() {
    let _one = one_at_a_time();
    let (before, limit) = memory(0).unwrap();
    let capacity = 64 << 20;
    assert!(limit > capacity);
    let allocator = Arc::new(TpuAllocator::new(0, capacity));
    let a = Arc::clone(&allocator).allocate(1000, ALIGNMENT);
    let b = Arc::clone(&allocator).allocate(1000, ALIGNMENT);
    let at = a.as_ptr();
    assert_eq!(b.as_ptr().addr() - at.addr(), 1024);
    assert!(memory(0).unwrap().0 >= before + capacity);
    drop((b, a));

    assert_eq!(
        Arc::clone(&allocator)
            .allocate(ALIGNMENT, ALIGNMENT)
            .as_ptr(),
        at
    );
    drop(allocator);
    assert!(memory(0).unwrap().0 < before + capacity);
}
