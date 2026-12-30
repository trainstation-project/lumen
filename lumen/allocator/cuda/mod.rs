pub(crate) mod graph_memory;
pub(crate) mod held_memory;
pub(crate) mod pinned;

use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{Allocator, DataPtr};
use crate::device::Device;
use graph_memory::GraphMemory;
use held_memory::HeldMemory;

use crate::device::cuda::CUDA;

#[link(name = "cudart")]
unsafe extern "C" {
    fn cudaMalloc(devPtr: *mut *mut std::ffi::c_void, size: usize) -> i32;
    fn cudaFree(devPtr: *mut std::ffi::c_void) -> i32;
    fn cudaThreadExchangeStreamCaptureMode(mode: *mut i32) -> i32;
}

/// `cudaStreamCaptureModeRelaxed`: a `cudaMalloc` on this thread doesn't invalidate a capture.
const CAPTURE_RELAXED: i32 = 2;

pub struct CudaAllocator {
    index: usize,
    allocated: AtomicUsize,
}

impl CudaAllocator {
    pub fn new(index: usize) -> Self {
        CudaAllocator {
            index,
            allocated: AtomicUsize::new(0),
        }
    }
}

impl Allocator for CudaAllocator {
    fn allocate(self: Arc<Self>, nbytes: usize, alignment: usize) -> DataPtr {
        if nbytes == 0 {
            let ptr = NonNull::new(std::ptr::without_provenance_mut(alignment)).unwrap();
            return DataPtr::new(ptr, nbytes, alignment, self);
        }

        CUDA.set_device(self.index);
        let mut ptr = std::ptr::null_mut();

        // Relaxed while it allocates, so a block taken while a graph captures doesn't end the capture.
        let mut mode = CAPTURE_RELAXED;
        unsafe { cudaThreadExchangeStreamCaptureMode(&mut mode) };
        let err = unsafe { cudaMalloc(&mut ptr, nbytes) };
        unsafe { cudaThreadExchangeStreamCaptureMode(&mut mode) };

        let ptr = NonNull::new(ptr.cast::<u8>())
            .filter(|_| err == 0)
            .unwrap_or_else(|| {
                panic!(
                    "{} out of memory: {nbytes} bytes requested",
                    Device::Cuda(self.index)
                )
            });

        assert_eq!(
            ptr.as_ptr().addr() % alignment,
            0,
            "cudaMalloc is 256-byte aligned"
        );

        GraphMemory::track(self.index, ptr);
        let total = self.allocated.fetch_add(nbytes, Ordering::Relaxed) + nbytes;
        let device = Device::Cuda(self.index);
        crate::profiler::report_memory(device, ptr.as_ptr().addr(), nbytes as i64, total, total);

        DataPtr::new(ptr, nbytes, alignment, self)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, nbytes: usize, alignment: usize) {
        if nbytes == 0 {
            return;
        }

        // Freed once the graph launching into it, or capturing, is dropped.
        if GraphMemory::defer(self.index, ptr, nbytes, alignment) {
            return;
        }

        // Freed once the stalled queue it would drain is released.
        if HeldMemory::defer(self.index, ptr, nbytes, alignment) {
            return;
        }

        let total = self.allocated.fetch_sub(nbytes, Ordering::Relaxed) - nbytes;
        let device = Device::Cuda(self.index);
        crate::profiler::report_memory(device, ptr.as_ptr().addr(), -(nbytes as i64), total, total);

        CUDA.set_device(self.index);
        unsafe { cudaFree(ptr.as_ptr().cast()) };
    }
}

#[cfg(test)]
mod tests;
