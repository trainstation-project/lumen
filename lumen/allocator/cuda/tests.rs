use std::sync::Arc;

use super::CudaAllocator;
use crate::Allocator;
use crate::allocator::ALIGNMENT;

#[test]
fn the_allocator_reserves_device_memory_and_rewinds() {
    let allocator = Arc::new(CudaAllocator::new(0, 1 << 20));
    let a = Arc::clone(&allocator).allocate(1000, ALIGNMENT);
    let b = Arc::clone(&allocator).allocate(1000, ALIGNMENT);
    let at = a.as_ptr();
    assert_eq!(at.addr() % ALIGNMENT, 0);
    assert_eq!(b.as_ptr().addr() - at.addr(), 1024);
    drop((a, b));

    assert_eq!(allocator.allocate(8, ALIGNMENT).as_ptr(), at);
}
