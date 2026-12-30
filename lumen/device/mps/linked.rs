use std::sync::{Arc, OnceLock};

use super::DeviceBackend;
use crate::allocator::Allocator;
use crate::device::mps::Mps;
use crate::runtime::device_transfer::DeviceTransfer;
use crate::runtime::wait::DeviceWait;

mod ffi {
    unsafe extern "C" {
        pub fn lumen_mps_available() -> bool;
    }
}

impl DeviceBackend for Mps {
    fn name(&self) -> &'static str {
        "mps"
    }

    fn device_count(&self) -> usize {
        usize::from(unsafe { ffi::lumen_mps_available() })
    }

    fn check(&self, index: usize) -> Result<(), String> {
        match (self.is_available(), index) {
            (true, 0) => Ok(()),
            (true, _) => Err(format!(
                "MPS device {index} is not available (1 device(s) found)"
            )),
            (false, _) => Err(
                "MPS is not available (lumen was built without Metal, or there is no \
                 Metal device"
                    .to_owned(),
            ),
        }
    }

    fn allocator(&self, _index: usize) -> Arc<dyn Allocator> {
        use crate::allocator::mps::MpsAllocator;

        static ALLOCATOR: OnceLock<Arc<dyn Allocator>> = OnceLock::new();
        Arc::clone(ALLOCATOR.get_or_init(|| Arc::new(MpsAllocator::new())))
    }

    fn transfer(&self) -> &dyn DeviceTransfer {
        self
    }

    fn wait(&self) -> &dyn DeviceWait {
        self
    }

    fn event(
        &self,
        _index: usize,
        timing: bool,
    ) -> Result<Box<dyn crate::runtime::event::Event>, String> {
        Ok(Box::new(crate::runtime::event::mps::MpsEvent::new(timing)))
    }
}
