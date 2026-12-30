use super::DeviceBackend;
pub struct Cuda;
pub static CUDA: &dyn DeviceBackend = &Cuda;
