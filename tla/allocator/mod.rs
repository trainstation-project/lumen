use std::alloc::Layout;
use std::fmt;
use std::ptr::NonNull;

pub trait Allocator: Send + Sync {
    fn allocate(&self, layout: Layout) -> Result<NonNull<u8>, AllocError>;
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocError {
    pub layout: Layout,
}

impl fmt::Display for AllocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "out of memory: no room for {} bytes aligned to {}",
            self.layout.size(),
            self.layout.align()
        )
    }
}

impl std::error::Error for AllocError {}
