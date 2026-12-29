use crate::device::tpu::Tpu;
use crate::runtime::wait::DeviceWait;

impl DeviceWait for Tpu {
    fn wait(&self, _index: usize) {
        #[cfg(lumen_tpu_linked)]
        crate::runtime::stream::tpu::wait(_index).unwrap_or_else(|e| panic!("{e}"));

        #[cfg(not(lumen_tpu_linked))]
        unreachable!("TPU is never available without its runtime");
    }
}
