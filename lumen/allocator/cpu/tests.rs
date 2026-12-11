//! Tests of the host heap allocator.

use crate::allocator::ALIGNMENT;
use crate::{Allocator, CpuAllocator};

/// Host allocations start on a 64-byte boundary at least.
#[test]
fn allocation_is_64_byte_aligned() {
    let data = CpuAllocator.allocate(256, ALIGNMENT);

    assert_eq!(
        data.as_ptr() as usize % 64,
        0,
        "pointer must be 64-byte aligned"
    );

    unsafe { CpuAllocator.deallocate(data, 256, ALIGNMENT) };
}

/// Allocated host bytes can be written and read back.
#[test]
fn can_write_and_read_back_through_the_pointer() {
    let data = CpuAllocator.allocate(64, ALIGNMENT);

    unsafe {
        let bytes = std::slice::from_raw_parts_mut(data.as_ptr(), 64);

        for (i, b) in bytes.iter_mut().enumerate() {
            *b = i as u8;
        }

        assert_eq!(bytes[0], 0);
        assert_eq!(bytes[63], 63);
        CpuAllocator.deallocate(data, 64, ALIGNMENT);
    }
}

/// A zero-byte allocation yields an aligned pointer that can be freed.
#[test]
fn zero_byte_allocation_is_safe() {
    let data = CpuAllocator.allocate(0, ALIGNMENT);
    assert_eq!(data.as_ptr() as usize % 64, 0);

    unsafe { CpuAllocator.deallocate(data, 0, ALIGNMENT) };
}

/// Allocating and freeing sizes up to 2 KiB many times stays sound.
#[test]
fn repeated_alloc_and_free_cycles_do_not_crash() {
    for i in 0..100 {
        let nbytes = 1 << (i % 12);
        let data = CpuAllocator.allocate(nbytes, ALIGNMENT);

        unsafe { CpuAllocator.deallocate(data, nbytes, ALIGNMENT) };
    }
}
