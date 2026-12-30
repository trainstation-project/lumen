use std::sync::Arc;

use super::DeviceBackend;
use crate::allocator::Allocator;
use crate::device::cuda::Cuda;
use crate::runtime::device_transfer::DeviceTransfer;
use crate::runtime::wait::DeviceWait;

mod ffi {
    use std::ffi::c_void;

    #[link(name = "cudart")]
    unsafe extern "C" {
        pub fn cudaGetDeviceCount(count: *mut i32) -> i32;
        pub fn cudaGetDevice(device: *mut i32) -> i32;
        pub fn cudaSetDevice(device: i32) -> i32;
    }

    #[link(name = "cuda")]
    unsafe extern "C" {
        pub fn cuCtxGetCurrent(ctx: *mut *mut c_void) -> i32;
    }
}

impl DeviceBackend for Cuda {
    fn name(&self) -> &'static str {
        "cuda"
    }

    fn device_count(&self) -> usize {
        let mut count = 0;
        match unsafe { ffi::cudaGetDeviceCount(&mut count) } {
            0 => count.max(0) as usize,
            _ => 0,
        }
    }

    fn check(&self, index: usize) -> Result<(), String> {
        let count = self.device_count();

        if index < count {
            return Ok(());
        }

        Err(format!(
            "CUDA device {index} is not available ({count} device(s) found)"
        ))
    }

    fn set_device(&self, index: usize) {
        let mut current = -1;
        let mut context = std::ptr::null_mut();

        unsafe {
            if ffi::cudaGetDevice(&mut current) != 0
                || current != index as i32
                || ffi::cuCtxGetCurrent(&mut context) != 0
                || context.is_null()
            {
                ffi::cudaSetDevice(index as i32);
            }
        }
    }

    fn allocator(&self, index: usize) -> Arc<dyn Allocator> {
        use crate::allocator::cuda::CudaAllocator;
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};

        static ALLOCATORS: OnceLock<Mutex<HashMap<usize, Arc<dyn Allocator>>>> = OnceLock::new();

        let mut allocators = ALLOCATORS
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        Arc::clone(
            allocators
                .entry(index)
                .or_insert_with(|| Arc::new(CudaAllocator::new(index))),
        )
    }

    fn transfer(&self) -> &dyn DeviceTransfer {
        self
    }

    fn wait(&self) -> &dyn DeviceWait {
        self
    }

    fn event(
        &self,
        index: usize,
        timing: bool,
    ) -> Result<Box<dyn crate::runtime::event::Event>, String> {
        Ok(Box::new(crate::runtime::event::cuda::CudaEvent::new(
            index, timing,
        )))
    }
}
