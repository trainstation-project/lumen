use std::sync::Arc;

use super::CpuAllocator;
use crate::Allocator;
use crate::allocator::ALIGNMENT;

#[test]
fn can_write_and_read_back_through_the_pointer() {
    let data = Arc::new(CpuAllocator).allocate(64, ALIGNMENT);
    let bytes = unsafe { std::slice::from_raw_parts_mut(data.as_ptr(), 64) };

    for (i, b) in bytes.iter_mut().enumerate() {
        *b = i as u8;
    }

    assert_eq!(bytes[0], 0);
    assert_eq!(bytes[63], 63);
}

#[test]
fn zero_byte_allocation_is_safe() {
    let data = Arc::new(CpuAllocator).allocate(0, ALIGNMENT);
    assert_eq!(data.as_ptr() as usize % 64, 0);
}

#[test]
fn repeated_alloc_and_free_cycles_do_not_crash() {
    for i in 0..100 {
        let nbytes = 1 << (i % 12);
        drop(Arc::new(CpuAllocator).allocate(nbytes, ALIGNMENT));
    }
}
