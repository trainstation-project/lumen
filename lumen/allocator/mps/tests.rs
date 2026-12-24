use std::sync::Arc;

use super::MpsAllocator;
use crate::Allocator;
use crate::allocator::ALIGNMENT;

fn fresh() -> Arc<MpsAllocator> {
    Arc::new(MpsAllocator::new())
}

#[test]
fn unified_memory_is_host_writable() {
    let allocator = fresh();
    let data = allocator.allocate(1024, ALIGNMENT);
    let slice = unsafe { std::slice::from_raw_parts_mut(data.as_ptr(), 1024) };

    for (i, b) in slice.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }

    assert!(slice.iter().enumerate().all(|(i, &b)| b == (i % 251) as u8));
}

#[test]
fn each_allocation_is_its_own_metal_buffer_until_freed() {
    unsafe extern "C" {
        fn lumen_mps_buffer_pointer(ptr: *const u8, offset: *mut usize) -> usize;
    }

    let allocator = fresh();
    let a = Arc::clone(&allocator).allocate(1000, ALIGNMENT);
    let b = allocator.allocate(1000, ALIGNMENT);

    let (mut at_a, mut at_b) = (1, 1);
    let buffer_a = unsafe { lumen_mps_buffer_pointer(a.as_ptr(), &mut at_a) };
    let buffer_b = unsafe { lumen_mps_buffer_pointer(b.as_ptr(), &mut at_b) };
    assert_ne!(buffer_a, 0);
    assert_ne!(buffer_a, buffer_b);
    assert_eq!((at_a, at_b), (0, 0));

    let freed = a.as_ptr();
    drop(a);
    assert_eq!(unsafe { lumen_mps_buffer_pointer(freed, &mut at_a) }, 0);
}
