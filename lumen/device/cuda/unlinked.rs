use std::sync::Arc;

use super::DeviceBackend;
use crate::allocator::Allocator;
use crate::device::cuda::Cuda;
use crate::runtime::device_transfer::DeviceTransfer;
use crate::runtime::wait::DeviceWait;

impl DeviceBackend for Cuda {
    fn name(&self) -> &'static str {
        "cuda"
    }

    fn device_count(&self) -> usize {
        0
    }

    fn check(&self, index: usize) -> Result<(), String> {
        Err(format!(
            "CUDA device {index} is not available (0 device(s) found; lumen was built without CUDA)"
        ))
    }

    fn allocator(&self, _index: usize) -> Arc<dyn Allocator> {
        unreachable!("CUDA is never available without its runtime")
    }

    fn transfer(&self) -> &dyn DeviceTransfer {
        unreachable!("CUDA is never available without its runtime")
    }

    fn wait(&self) -> &dyn DeviceWait {
        unreachable!("CUDA is never available without its runtime")
    }

    fn event(
        &self,
        _index: usize,
        _timing: bool,
    ) -> Result<Box<dyn crate::runtime::event::Event>, String> {
        unreachable!("CUDA is never available without its runtime")
    }
}
