use super::Allocator;
use std::ptr::NonNull;

pub struct MetaAllocator;

impl Allocator for MetaAllocator {
    fn allocate(&self, _nbytes: usize, alignment: usize) -> NonNull<u8> {
        NonNull::new(std::ptr::without_provenance_mut(alignment.max(1))).expect("nonzero")
    }

    unsafe fn deallocate(&self, _ptr: NonNull<u8>, _nbytes: usize, _alignment: usize) {}
}
