use crate::device::tpu::Tpu;
use crate::runtime::wait::DeviceWait;

impl DeviceWait for Tpu {
    fn wait(&self, _index: usize) {
        crate::runtime::stream::tpu::wait(_index).unwrap_or_else(|e| panic!("{e}"));
    }
}
