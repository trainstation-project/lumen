use std::sync::Arc;

use super::CudaAllocator;
use crate::Allocator;
use crate::allocator::ALIGNMENT;

#[test]
fn each_allocation_is_its_own_aligned_device_memory() {
    let allocator = Arc::new(CudaAllocator::new(0));
    let a = Arc::clone(&allocator).allocate(1000, ALIGNMENT);
    let b = allocator.allocate(1000, ALIGNMENT);
    assert_eq!(a.as_ptr().addr() % ALIGNMENT, 0);
    assert_eq!(b.as_ptr().addr() % ALIGNMENT, 0);
    assert_ne!(a.as_ptr(), b.as_ptr());
}
