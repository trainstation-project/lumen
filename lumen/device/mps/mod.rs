use std::sync::Arc;
#[cfg(lumen_mps_linked)]
use std::sync::OnceLock;

use super::{DeviceBackend, DeviceTransfer};
use crate::allocator::Allocator;
use crate::runtime::wait::DeviceWait;

#[cfg(lumen_mps_linked)]
mod ffi {
    unsafe extern "C" {
        pub fn lumen_mps_available() -> bool;
    }
}

pub struct Mps;
pub static MPS: &dyn DeviceBackend = &Mps;

impl DeviceBackend for Mps {
    fn name(&self) -> &'static str {
        "mps"
    }

    fn device_count(&self) -> usize {
        #[cfg(lumen_mps_linked)]
        {
            usize::from(unsafe { ffi::lumen_mps_available() })
        }

        #[cfg(not(lumen_mps_linked))]
        {
            0
        }
    }

    /// Accepts only index 0, with a message saying why Metal is missing.
    fn check(&self, index: usize) -> Result<(), String> {
        match (self.is_available(), index) {
            (true, 0) => Ok(()),
            (true, _) => Err(format!(
                "MPS device {index} is not available (1 device(s) found)"
            )),
            (false, _) => Err(
                "MPS is not available (lumen was built without Metal, or there is no \
                 Metal device)"
                    .to_owned(),
            ),
        }
    }

    #[cfg(lumen_mps_linked)]
    fn allocator(&self, _index: usize) -> Arc<dyn Allocator> {
        use crate::allocator::mps::MpsAllocator;

        static ALLOCATOR: OnceLock<Arc<dyn Allocator>> = OnceLock::new();
        Arc::clone(ALLOCATOR.get_or_init(|| Arc::new(MpsAllocator::new())))
    }

    #[cfg(not(lumen_mps_linked))]
    fn allocator(&self, _index: usize) -> Arc<dyn Allocator> {
        unreachable!("MPS is never available without Metal")
    }

    #[cfg(lumen_mps_linked)]
    fn transfer(&self) -> &dyn DeviceTransfer {
        self
    }

    #[cfg(not(lumen_mps_linked))]
    fn transfer(&self) -> &dyn DeviceTransfer {
        unreachable!("MPS is never available without Metal")
    }

    #[cfg(lumen_mps_linked)]
    fn wait(&self) -> &dyn DeviceWait {
        self
    }

    #[cfg(not(lumen_mps_linked))]
    fn wait(&self) -> &dyn DeviceWait {
        unreachable!("MPS is never available without Metal")
    }

    #[cfg(lumen_mps_linked)]
    fn event(
        &self,
        _index: usize,
        timing: bool,
    ) -> Result<Box<dyn crate::runtime::event::Event>, String> {
        Ok(Box::new(crate::runtime::event::mps::MpsEvent::new(timing)))
    }

    #[cfg(not(lumen_mps_linked))]
    fn event(
        &self,
        _index: usize,
        _timing: bool,
    ) -> Result<Box<dyn crate::runtime::event::Event>, String> {
        unreachable!("MPS is never available without Metal")
    }
}
