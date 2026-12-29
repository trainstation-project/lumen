use crate::device::cuda::Cuda;
use crate::runtime::wait::DeviceWait;

impl DeviceWait for Cuda {
    fn wait(&self, _index: usize) {
        #[cfg(lumen_cuda_linked)]
        {
            crate::runtime::stream::stream_for(crate::device::Device::Cuda(_index))
                .expect("a tensor's device is present")
                .synchronize();
        }

        #[cfg(not(lumen_cuda_linked))]
        unreachable!("CUDA is never available without its runtime");
    }
}
