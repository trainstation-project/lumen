use std::ptr::NonNull;
use std::sync::Arc;

use super::Allocator;

pub struct DataPtr {
    ptr: NonNull<u8>,
    nbytes: usize,
    alignment: usize,
    allocator: Arc<dyn Allocator>,
}

unsafe impl Send for DataPtr {}
unsafe impl Sync for DataPtr {}

impl DataPtr {
    pub fn allocate(allocator: Arc<dyn Allocator>, nbytes: usize, alignment: usize) -> Self {
        DataPtr {
            ptr: allocator.allocate(nbytes, alignment),
            nbytes,
            alignment,
            allocator,
        }
    }

    pub unsafe fn from_raw_parts(
        ptr: NonNull<u8>,
        nbytes: usize,
        alignment: usize,
        allocator: Arc<dyn Allocator>,
    ) -> Self {
        DataPtr {
            ptr,
            nbytes,
            alignment,
            allocator,
        }
    }

    /// Raw pointer to the buffer's first byte.
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn nbytes(&self) -> usize {
        self.nbytes
    }

    pub fn allocator(&self) -> &Arc<dyn Allocator> {
        &self.allocator
    }
}

impl Drop for DataPtr {
    fn drop(&mut self) {
        unsafe {
            self.allocator
                .deallocate(self.ptr, self.nbytes, self.alignment)
        }
    }
}
