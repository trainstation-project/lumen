use crate::device::mps::Mps;
use crate::runtime::wait::DeviceWait;

impl DeviceWait for Mps {
    fn wait(&self, _index: usize) {
        crate::runtime::stream::stream_for(crate::device::Device::Mps(_index))
            .expect("a tensor's device is present")
            .synchronize();
    }
}
