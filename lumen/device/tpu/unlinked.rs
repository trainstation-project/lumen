use std::sync::Arc;

use crate::allocator::Allocator;
use crate::device::DeviceBackend;
use crate::device::tpu::Tpu;
use crate::runtime::device_transfer::DeviceTransfer;
use crate::runtime::wait::DeviceWait;

const MISSING: &str = "lumen was built without TPU support (the `tpu` feature, on Linux)";

pub(crate) fn opened() -> bool {
    false
}

pub(crate) fn error() -> String {
    MISSING.into()
}

pub(crate) fn memory(_index: usize) -> Result<(usize, usize), String> {
    Err(error())
}

pub(crate) fn kind_of(_index: usize) -> Option<&'static str> {
    None
}

impl DeviceBackend for Tpu {
    fn name(&self) -> &'static str {
        "tpu"
    }

    fn device_count(&self) -> usize {
        0
    }

    fn check(&self, index: usize) -> Result<(), String> {
        Err(format!(
            "TPU device {index} is not available (0 device(s) found; {MISSING})"
        ))
    }

    fn allocator(&self, _index: usize) -> Arc<dyn Allocator> {
        unreachable!("TPU is never available without its runtime")
    }

    fn transfer(&self) -> &dyn DeviceTransfer {
        unreachable!("TPU is never available without its runtime")
    }

    fn wait(&self) -> &dyn DeviceWait {
        unreachable!("TPU is never available without its runtime")
    }

    fn event(
        &self,
        _index: usize,
        _timing: bool,
    ) -> Result<Box<dyn crate::runtime::event::Event>, String> {
        unreachable!("TPU is never available without its runtime")
    }
}
