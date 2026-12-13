#[cfg(all(test, lumen_mps_linked))]
mod tests;

#[cfg(lumen_mps_linked)]
use std::ptr::NonNull;
#[cfg(lumen_mps_linked)]
use std::sync::{Arc, OnceLock};

#[cfg(lumen_mps_linked)]
use super::{ALIGNMENT, Allocator, DataPtr, Region};
#[cfg(lumen_mps_linked)]
use crate::device::Device;

#[cfg(lumen_mps_linked)]
unsafe extern "C" {
    fn lumen_mps_alloc(nbytes: usize) -> *mut u8;
    fn lumen_mps_free(ptr: *mut u8);
}

#[cfg(lumen_mps_linked)]
fn reserve(nbytes: usize) -> NonNull<u8> {
    let ptr = unsafe { lumen_mps_alloc(nbytes) };
    let ptr = NonNull::new(ptr);
    ptr.unwrap_or_else(|| panic!("Metal out of memory: failed to allocate {nbytes} bytes"))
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
            unsafe { lumen_mps_free(base.as_ptr()) }
        }
    }
}

#[cfg(lumen_mps_linked)]
fn shared() -> &'static Arc<MpsAllocator> {
    static ALLOCATOR: OnceLock<Arc<MpsAllocator>> = OnceLock::new();
    let capacity = super::config::static_allocator_bytes();
    ALLOCATOR.get_or_init(|| Arc::new(MpsAllocator::new(capacity)))
}

#[cfg(lumen_mps_linked)]
pub(super) fn allocator() -> Arc<dyn Allocator> {
    shared().clone()
}

#[cfg(lumen_mps_linked)]
pub(crate) fn zeroed(nbytes: usize) -> Option<DataPtr> {
    let allocator = shared();
    let ptr = allocator.region.try_take(nbytes, ALIGNMENT, reserve)?;

    unsafe {
        ptr.write_bytes(0, nbytes);
        Some(DataPtr::from_raw_parts(
            ptr,
            nbytes,
            ALIGNMENT,
            allocator.clone(),
        ))
    }
}
