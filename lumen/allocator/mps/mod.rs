#[cfg(all(test, lumen_mps_linked))]
mod tests;

#[cfg(lumen_mps_linked)]
use std::ptr::NonNull;
#[cfg(lumen_mps_linked)]
use std::sync::{Arc, OnceLock};

#[cfg(lumen_mps_linked)]
use super::{Allocator, Region};
#[cfg(lumen_mps_linked)]
use crate::device::Device;

#[cfg(lumen_mps_linked)]
mod ffi {
    unsafe extern "C" {
        pub fn lumen_mps_alloc(nbytes: usize) -> *mut u8;
        pub fn lumen_mps_free(ptr: *mut u8);
    }
}

/// Reserves the Metal buffer backing the allocator's region, panicking when Metal is out of memory.
#[cfg(lumen_mps_linked)]
fn reserve(nbytes: usize) -> NonNull<u8> {
    NonNull::new(unsafe { ffi::lumen_mps_alloc(nbytes) })
        .unwrap_or_else(|| panic!("Metal out of memory: failed to allocate {nbytes} bytes"))
}

/// Frees a Metal allocation.
///
/// # Safety
/// `ptr` must come from `lumen_mps_alloc` and not be freed already.
#[cfg(lumen_mps_linked)]
unsafe fn free(ptr: NonNull<u8>) {
    unsafe { ffi::lumen_mps_free(ptr.as_ptr()) }
}

/// Standalone zero-initialised Metal buffer freed on drop, outside the static region.
#[cfg(lumen_mps_linked)]
pub(crate) struct Scratch(NonNull<u8>);

#[cfg(lumen_mps_linked)]
impl Scratch {
    /// Allocates `nbytes` of zeroed Metal memory, or `None` when Metal cannot allocate it.
    pub(crate) fn zeroed(nbytes: usize) -> Option<Self> {
        let data = NonNull::new(unsafe { ffi::lumen_mps_alloc(nbytes) })?;
        unsafe { std::ptr::write_bytes(data.as_ptr(), 0, nbytes) };
        Some(Scratch(data))
    }

    /// Returns the buffer's CPU-visible base pointer.
    pub(crate) fn as_ptr(&self) -> *mut u8 {
        self.0.as_ptr()
    }
}

#[cfg(lumen_mps_linked)]
impl Drop for Scratch {
    /// Frees the buffer.
    fn drop(&mut self) {
        unsafe { free(self.0) }
    }
}

#[cfg(lumen_mps_linked)]
pub struct MpsAllocator {
    region: Region,
}

#[cfg(lumen_mps_linked)]
impl MpsAllocator {
    pub fn new(capacity: usize) -> Self {
        MpsAllocator {
            region: Region::new(Device::Mps(0), capacity),
        }
    }
}

#[cfg(lumen_mps_linked)]
impl Allocator for MpsAllocator {
    /// Takes `nbytes` at `alignment` from the region, reserving its buffer on first use; kernels bind the block
    /// as that buffer at the block's offset.
    fn allocate(&self, nbytes: usize, alignment: usize) -> NonNull<u8> {
        self.region.take(
            nbytes,
            alignment,
            reserve,
            crate::runtime::stream::mps::synchronize,
        )
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, nbytes: usize, _alignment: usize) {
        self.region.give(ptr, nbytes)
    }
}

#[cfg(lumen_mps_linked)]
impl Drop for MpsAllocator {
    fn drop(&mut self) {
        if let Some(base) = self.region.base() {
            unsafe { free(base) }
        }
    }
}

/// Returns the process-wide MPS allocator sized by `static_allocator_bytes` at first use.
#[cfg(lumen_mps_linked)]
pub(super) fn allocator() -> Arc<dyn Allocator> {
    static ALLOCATOR: OnceLock<Arc<dyn Allocator>> = OnceLock::new();
    let capacity = super::config::static_allocator_bytes();
    Arc::clone(ALLOCATOR.get_or_init(|| Arc::new(MpsAllocator::new(capacity))))
}
