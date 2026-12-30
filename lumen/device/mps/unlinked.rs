use std::sync::Arc;

use super::DeviceBackend;
use crate::allocator::Allocator;
use crate::device::mps::Mps;
use crate::runtime::device_transfer::DeviceTransfer;
use crate::runtime::wait::DeviceWait;

impl DeviceBackend for Mps {
    fn name(&self) -> &'static str {
        "mps"
    }

    fn device_count(&self) -> usize {
        0
    }

    fn check(&self, _index: usize) -> Result<(), String> {
        Err(
            "MPS is not available (lumen was built without Metal, or there is no Metal device)"
                .into(),
        )
    }

    fn allocator(&self, _index: usize) -> Arc<dyn Allocator> {
        unreachable!("MPS is never available without Metal")
    }

    fn transfer(&self) -> &dyn DeviceTransfer {
        unreachable!("MPS is never available without Metal")
    }

    fn wait(&self) -> &dyn DeviceWait {
        unreachable!("MPS is never available without Metal")
    }

    fn event(
        &self,
        _index: usize,
        _timing: bool,
    ) -> Result<Box<dyn crate::runtime::event::Event>, String> {
        unreachable!("MPS is never available without Metal")
    }
}
