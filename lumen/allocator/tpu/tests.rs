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
fn each_allocation_is_a_buffer_of_its_own() {
    let _one = one_at_a_time();
    let before = memory(0).unwrap().0;
    let allocator = Arc::new(TpuAllocator::new(0));
    let a = Arc::clone(&allocator).allocate(1 << 20, ALIGNMENT);
    let b = Arc::clone(&allocator).allocate(1000, ALIGNMENT);
    assert!(memory(0).unwrap().0 >= before + (1 << 20));

    let (first, second) = (a.buffer().unwrap(), b.buffer().unwrap());
    assert_eq!((first.rows(), second.rows()), (2048, 2));
    assert!(!Arc::ptr_eq(first, second));
    assert!(
        a.as_ptr().addr() + (1 << 20) < b.as_ptr().addr(),
        "their addresses don't overlap"
    );
    drop((a, b));
    assert!(memory(0).unwrap().0 < before + (1 << 20));
}
