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
mod region;
#[cfg(test)]
mod tests;
#[cfg(lumen_tpu_linked)]
pub(crate) mod tpu;

pub use config::ALIGNMENT;
pub use data_ptr::DataPtr;
#[cfg(any(lumen_mps_linked, lumen_cuda_linked, lumen_tpu_linked, test))]
pub(crate) use region::Region;

use std::ptr::NonNull;

pub trait Allocator: Send + Sync {
    fn allocate(&self, nbytes: usize, alignment: usize) -> NonNull<u8>;
    /// # Safety
    ///
    /// `ptr` must be `nbytes` bytes this allocator allocated at `alignment`, not yet given back, and unused
    /// after the call.
    unsafe fn deallocate(&self, ptr: NonNull<u8>, nbytes: usize, alignment: usize);
}
