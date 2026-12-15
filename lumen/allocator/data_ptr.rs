use std::ptr::NonNull;
use std::sync::Arc;

use super::Allocator;

/// What an allocation is: a device address, or a TPU runtime buffer, which has none.
enum Memory {
    Ptr(NonNull<u8>),
    #[cfg(lumen_tpu_linked)]
    Tpu(Arc<super::tpu::buffer::Buffer>),
}

pub struct DataPtr {
    memory: Memory,
    nbytes: usize,
    alignment: usize,
    allocator: Arc<dyn Allocator>,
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
            memory: Memory::Ptr(ptr),
            nbytes,
            alignment,
            allocator,
        }
    }

    #[cfg(lumen_tpu_linked)]
    pub(crate) fn tpu(
        buffer: Arc<super::tpu::buffer::Buffer>,
        nbytes: usize,
        alignment: usize,
        allocator: Arc<dyn Allocator>,
    ) -> Self {
        DataPtr {
            memory: Memory::Tpu(buffer),
            nbytes,
            alignment,
            allocator,
        }
    }

    #[cfg(lumen_tpu_linked)]
    pub(crate) fn buffer(&self) -> Option<&Arc<super::tpu::buffer::Buffer>> {
        match &self.memory {
            Memory::Tpu(buffer) => Some(buffer),
            Memory::Ptr(_) => None,
        }
    }

    pub fn as_ptr(&self) -> *mut u8 {
        match &self.memory {
            Memory::Ptr(ptr) => ptr.as_ptr(),
            #[cfg(lumen_tpu_linked)]
            Memory::Tpu(_) => std::ptr::null_mut(),
        }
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
        let ptr = match &self.memory {
            Memory::Ptr(ptr) => *ptr,
            #[cfg(lumen_tpu_linked)]
            Memory::Tpu(buffer) => NonNull::from(&**buffer).cast(),
        };

        unsafe { self.allocator.deallocate(ptr, self.nbytes, self.alignment) }
    }
}
