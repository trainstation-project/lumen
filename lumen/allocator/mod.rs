pub mod config;
pub(crate) mod cpu;
#[cfg(lumen_cuda_linked)]
pub(crate) mod cuda;
mod data_ptr;
pub(crate) mod meta;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
#[cfg(lumen_cuda_linked)]
pub(crate) mod pinned;
#[cfg(any(lumen_mps_linked, lumen_cuda_linked, test))]
mod region;
#[cfg(test)]
mod tests;
#[cfg(lumen_tpu_linked)]
pub(crate) mod tpu;

pub use config::ALIGNMENT;
pub use data_ptr::DataPtr;
#[cfg(any(lumen_mps_linked, lumen_cuda_linked, test))]
pub(crate) use region::Region;

use std::ptr::NonNull;
use std::sync::Arc;

pub trait Allocator: Send + Sync {
    fn allocate(self: Arc<Self>, nbytes: usize, alignment: usize) -> DataPtr;
    unsafe fn deallocate(&self, ptr: NonNull<u8>, nbytes: usize, alignment: usize);
}
