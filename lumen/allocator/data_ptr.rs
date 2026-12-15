use std::ptr::NonNull;
use std::sync::Arc;

use super::Allocator;

pub struct DataPtr {
    ptr: NonNull<u8>,
    nbytes: usize,
    alignment: usize,
    allocator: Arc<dyn Allocator>,
    /// A TPU storage's runtime buffer.
    #[cfg(lumen_tpu_linked)]
    buffer: Option<Arc<super::tpu::buffer::Buffer>>,
}

unsafe impl Send for DataPtr {}
unsafe impl Sync for DataPtr {}

impl DataPtr {
    pub(crate) fn new(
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
            #[cfg(lumen_tpu_linked)]
            buffer: None,
        }
    }

    #[cfg(lumen_tpu_linked)]
    pub(crate) fn tpu(
        ptr: NonNull<u8>,
        nbytes: usize,
        alignment: usize,
        allocator: Arc<dyn Allocator>,
        buffer: Arc<super::tpu::buffer::Buffer>,
    ) -> Self {
        DataPtr {
            ptr,
            nbytes,
            alignment,
            allocator,
            buffer: Some(buffer),
        }
    }

    /// A TPU storage's runtime buffer; `None` on other devices.
    #[cfg(lumen_tpu_linked)]
    pub(crate) fn buffer(&self) -> Option<&Arc<super::tpu::buffer::Buffer>> {
        self.buffer.as_ref()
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
