use std::sync::{Arc, OnceLock};

use super::{DeviceBackend, DeviceTransfer};
use crate::allocator::Allocator;
use crate::allocator::meta::MetaAllocator;
use crate::runtime::wait::DeviceWait;

pub struct Meta;
pub static META: &dyn DeviceBackend = &Meta;

impl DeviceBackend for Meta {
    fn name(&self) -> &'static str {
        "meta"
    }

    fn device_count(&self) -> usize {
        1
    }

    fn allocator(&self, _index: usize) -> Arc<dyn Allocator> {
        static ALLOCATOR: OnceLock<Arc<dyn Allocator>> = OnceLock::new();
        Arc::clone(ALLOCATOR.get_or_init(|| Arc::new(MetaAllocator)))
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
        _timing: bool,
    ) -> Result<Box<dyn crate::runtime::event::Event>, String> {
        Err("the meta device runs nothing to record an event after".into())
    }
}
