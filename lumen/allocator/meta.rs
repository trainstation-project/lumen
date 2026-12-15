use super::{Allocator, DataPtr};
use std::ptr::NonNull;
use std::sync::Arc;

pub struct MetaAllocator;

impl Allocator for MetaAllocator {
    fn allocate(self: Arc<Self>, nbytes: usize, alignment: usize) -> DataPtr {
        let ptr =
            NonNull::new(std::ptr::without_provenance_mut(alignment.max(1))).expect("nonzero");
        DataPtr::new(ptr, nbytes, alignment, self)
    }

    unsafe fn deallocate(&self, _ptr: NonNull<u8>, _nbytes: usize, _alignment: usize) {}
}
