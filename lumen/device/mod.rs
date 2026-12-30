pub mod cpu;
pub mod cuda;
#[cfg(lumen_cuda_linked)]
#[path = "cuda/linked.rs"]
pub(crate) mod cuda_backend;
#[cfg(not(lumen_cuda_linked))]
#[path = "cuda/unlinked.rs"]
pub(crate) mod cuda_backend;
pub mod meta;
pub mod mps;
#[cfg(lumen_mps_linked)]
#[path = "mps/linked.rs"]
pub(crate) mod mps_backend;
#[cfg(not(lumen_mps_linked))]
#[path = "mps/unlinked.rs"]
pub(crate) mod mps_backend;
pub(crate) mod python;
pub mod tpu;
#[cfg(lumen_tpu_linked)]
#[path = "tpu/linked.rs"]
pub(crate) mod tpu_backend;
#[cfg(not(lumen_tpu_linked))]
#[path = "tpu/unlinked.rs"]
pub(crate) mod tpu_backend;

use crate::allocator::Allocator;
use crate::runtime::device_transfer::DeviceTransfer;
use crate::runtime::event::Event;
use crate::runtime::wait::DeviceWait;
use std::fmt;
use std::sync::Arc;

pub trait DeviceBackend: Sync {
    fn name(&self) -> &'static str;
    fn device_count(&self) -> usize;
    fn is_available(&self) -> bool {
        self.device_count() > 0
    }

    fn check(&self, index: usize) -> Result<(), String> {
        let count = self.device_count();

        match index < count {
            true => Ok(()),
            false => Err(format!(
                "{} device {index} is not available ({count} device(s) found)",
                self.name()
            )),
        }
    }

    fn set_device(&self, _index: usize) {}
    fn allocator(&self, index: usize) -> Arc<dyn Allocator>;
    fn transfer(&self) -> &dyn DeviceTransfer;
    fn wait(&self) -> &dyn DeviceWait;

    /// Creates an unrecorded event for this backend's device at `index`.
    fn event(&self, index: usize, timing: bool) -> Result<Box<dyn Event>, String>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Device {
    Cpu(usize),
    Mps(usize),
    Cuda(usize),
    Tpu(usize),
    Meta(usize),
}

impl Device {
    pub fn of_type(name: &str, index: usize) -> Option<Device> {
        match name {
            "cpu" => Some(Device::Cpu(index)),
            "mps" => Some(Device::Mps(index)),
            "cuda" => Some(Device::Cuda(index)),
            "tpu" => Some(Device::Tpu(index)),
            "meta" => Some(Device::Meta(index)),
            _ => None,
        }
    }

    pub fn backend(self) -> &'static dyn DeviceBackend {
        match self {
            Device::Cpu(_) => cpu::CPU,
            Device::Mps(_) => mps::MPS,
            Device::Cuda(_) => cuda::CUDA,
            Device::Tpu(_) => tpu::TPU,
            Device::Meta(_) => meta::META,
        }
    }

    pub fn index(self) -> usize {
        match self {
            Device::Cpu(index)
            | Device::Mps(index)
            | Device::Cuda(index)
            | Device::Tpu(index)
            | Device::Meta(index) => index,
        }
    }

    pub fn check(self) -> Result<(), String> {
        self.backend().check(self.index())
    }

    pub fn allocator(self) -> Result<Arc<dyn Allocator>, String> {
        self.check()?;
        Ok(self.backend().allocator(self.index()))
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.backend().name(), self.index())
    }
}

#[cfg(test)]
mod tests;
