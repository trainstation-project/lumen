use crate::device::mps::Mps;
use crate::runtime::wait::DeviceWait;

impl DeviceWait for Mps {
    fn wait(&self, _index: usize) {
        #[cfg(lumen_mps_linked)]
        {
            crate::runtime::stream::stream_for(crate::device::Device::Mps(_index))
                .expect("a tensor's device is present")
                .synchronize();
        }

        #[cfg(not(lumen_mps_linked))]
        unreachable!("MPS is never available without Metal");
    }
}
