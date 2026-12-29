use std::sync::{Arc, OnceLock};

use super::{DeviceBackend, DeviceTransfer};
use crate::allocator::Allocator;
use crate::allocator::cpu::CpuAllocator;
use crate::runtime::wait::DeviceWait;

pub struct Cpu;
pub static CPU: &dyn DeviceBackend = &Cpu;

impl DeviceBackend for Cpu {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn device_count(&self) -> usize {
        1
    }

    fn allocator(&self, _index: usize) -> Arc<dyn Allocator> {
        static ALLOCATOR: OnceLock<Arc<dyn Allocator>> = OnceLock::new();
        Arc::clone(ALLOCATOR.get_or_init(|| Arc::new(CpuAllocator)))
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
        Ok(Box::new(crate::runtime::event::cpu::CpuEvent::new(timing)))
    }
}
