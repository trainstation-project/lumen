use crate::device::meta::Meta;
use crate::runtime::wait::DeviceWait;

impl DeviceWait for Meta {
    fn wait(&self, _index: usize) {}
}
