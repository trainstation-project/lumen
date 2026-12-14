pub mod config;
mod cpu;
pub(crate) mod cuda;
mod data_ptr;
mod meta;
mod mps;
#[cfg(lumen_cuda_linked)]
pub(crate) mod pinned;
mod region;
#[cfg(test)]
mod tests;
#[cfg(lumen_tpu_linked)]
pub(crate) mod tpu;

pub use config::ALIGNMENT;
pub use cpu::CpuAllocator;
#[cfg(lumen_cuda_linked)]
pub use cuda::CudaAllocator;
pub use data_ptr::DataPtr;
pub use meta::MetaAllocator;
#[cfg(lumen_mps_linked)]
pub use mps::MpsAllocator;
#[cfg(any(lumen_mps_linked, lumen_cuda_linked, lumen_tpu_linked, test))]
pub(crate) use region::Region;
#[cfg(lumen_tpu_linked)]
pub use tpu::TpuAllocator;

use std::ptr::NonNull;

pub trait Allocator: Send + Sync {
    fn allocate(&self, nbytes: usize, alignment: usize) -> NonNull<u8>;
    /// # Safety
    ///
    /// `ptr` must be `nbytes` bytes this allocator allocated at `alignment`, not yet given back, and unused
    /// after the call.
    unsafe fn deallocate(&self, ptr: NonNull<u8>, nbytes: usize, alignment: usize);
}
