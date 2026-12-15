pub(crate) mod graph_memory;
#[cfg(test)]
mod tests;

use std::ptr::NonNull;
use std::sync::Arc;

use super::{Allocator, DataPtr, Region};
use crate::device::Device;
use graph_memory::GraphMemory;

use crate::device::cuda::CUDA;

#[link(name = "cudart")]
unsafe extern "C" {
    fn cudaMalloc(devPtr: *mut *mut std::ffi::c_void, size: usize) -> i32;
    fn cudaFree(devPtr: *mut std::ffi::c_void) -> i32;
}

pub struct CudaAllocator {
    index: usize,
    region: Region,
}

impl CudaAllocator {
    pub fn new(index: usize, capacity: usize) -> Self {
        CudaAllocator {
            index,
            region: Region::new(Device::Cuda(index), capacity),
        }
    }
}

impl Allocator for CudaAllocator {
    fn allocate(self: Arc<Self>, nbytes: usize, alignment: usize) -> DataPtr {
        let reserve = |n| {
            CUDA.set_device(self.index);
            let mut ptr = std::ptr::null_mut();
            let err = unsafe { cudaMalloc(&mut ptr, n) };

            NonNull::new(ptr.cast())
                .filter(|_| err == 0)
                .unwrap_or_else(|| {
                    panic!(
                        "CUDA out of memory: failed to allocate {n} bytes on cuda:{}",
                        self.index
                    )
                })
        };

        let ptr = self.region.take(nbytes, alignment, reserve, || {});
        GraphMemory::track(self.index, ptr);

        DataPtr::new(ptr, nbytes, alignment, self)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, nbytes: usize, alignment: usize) {
        if GraphMemory::defer(self.index, ptr, nbytes, alignment) {
            return;
        }

        self.region.give(ptr, nbytes)
    }
}

impl Drop for CudaAllocator {
    fn drop(&mut self) {
        if let Some(base) = self.region.base() {
            CUDA.set_device(self.index);
            unsafe { cudaFree(base.as_ptr().cast()) };
        }
    }
}
