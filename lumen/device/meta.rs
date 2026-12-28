use std::sync::{Arc, OnceLock};

use super::{DeviceBackend, DeviceTransfer};
use crate::allocator::Allocator;
use crate::allocator::meta::MetaAllocator;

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
}
