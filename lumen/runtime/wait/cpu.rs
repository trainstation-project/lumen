use crate::device::cpu::Cpu;
use crate::runtime::wait::DeviceWait;

impl DeviceWait for Cpu {
    fn wait(&self, _index: usize) {}
}
