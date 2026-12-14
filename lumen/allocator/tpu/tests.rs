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

/// Each allocation is a device buffer of its own, starting at its first row, and freeing it returns its memory.
#[test]
fn each_allocation_is_a_buffer_of_its_own() {
    let _one = one_at_a_time();
    let before = memory(0).unwrap().0;
    let allocator = Arc::new(TpuAllocator::new(0));
    let a = Arc::clone(&allocator).allocate(1 << 20, ALIGNMENT);
    let b = Arc::clone(&allocator).allocate(1000, ALIGNMENT);
    assert!(memory(0).unwrap().0 >= before + (1 << 20));

    for data in [&a, &b] {
        let (buffer, offset) = allocator.find(data.as_ptr()).unwrap();
        assert_eq!((buffer.base(), offset), (data.as_ptr().addr(), 0));
    }

    let (end, _) = allocator
        .find(a.as_ptr().wrapping_add((1 << 20) - 1))
        .unwrap();
    assert_eq!(end.rows(), 2048);
    assert!(allocator.find(a.as_ptr().wrapping_add(1 << 20)).is_err());
    drop((end, a, b));
    assert!(memory(0).unwrap().0 < before + (1 << 20));
}
