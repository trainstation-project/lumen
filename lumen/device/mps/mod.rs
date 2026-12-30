use super::DeviceBackend;
pub struct Mps;
pub static MPS: &dyn DeviceBackend = &Mps;
