use std::collections::BTreeMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::allocator::cpu::CpuAllocator;
use crate::allocator::{Allocator, DataPtr};
use crate::device::Device;

#[link(name = "cudart")]
unsafe extern "C" {
    fn cudaFreeHost(ptr: *mut std::ffi::c_void) -> i32;
}

/// Host allocator handing out one `cudaHostAlloc` per allocation; when CUDA can't pin it, the memory comes from
/// the regular host heap instead (copies into it are synchronous).
#[derive(Default)]
pub struct PinnedAllocator {
    /// Pinned allocations as address -> bytes.
    pinned: Mutex<BTreeMap<usize, usize>>,
    allocated: AtomicUsize,
}

/// The process's pinned allocator, for host tensors.
pub(crate) fn pinned() -> Arc<dyn Allocator> {
    Arc::clone(shared()) as Arc<dyn Allocator>
}

/// Whether `ptr` points into a pinned allocation.
pub(crate) fn is_pinned(ptr: *const u8) -> bool {
    let addr = ptr.addr();
    let pinned = shared().lock();

    pinned
        .range(..=addr)
        .next_back()
        .is_some_and(|(&start, &len)| addr < start + len)
}

/// The process-wide pinned allocator.
fn shared() -> &'static Arc<PinnedAllocator> {
    static PINNED: OnceLock<Arc<PinnedAllocator>> = OnceLock::new();

    PINNED.get_or_init(Default::default)
}

impl PinnedAllocator {
    /// The pinned allocations, locked.
    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<usize, usize>> {
        self.pinned.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Allocator for PinnedAllocator {
    /// A pinned block at `alignment` (`cudaHostAlloc` is page-aligned), or a regular host one when CUDA can't pin it.
    fn allocate(self: Arc<Self>, nbytes: usize, alignment: usize) -> DataPtr {
        let mut ptr = std::ptr::null_mut();

        let err = match nbytes {
            0 => 1,
            _ => unsafe { crate::runtime::stream::cuda::ffi::cudaHostAlloc(&mut ptr, nbytes, 0) },
        };

        let Some(ptr) = NonNull::new(ptr.cast::<u8>()).filter(|_| err == 0) else {
            return Arc::new(CpuAllocator).allocate(nbytes, alignment);
        };

        self.lock().insert(ptr.as_ptr().addr(), nbytes);
        let total = self.allocated.fetch_add(nbytes, Ordering::Relaxed) + nbytes;
        crate::profiler::report_memory(
            Device::Cpu(0),
            ptr.as_ptr().addr(),
            nbytes as i64,
            total,
            total,
        );

        DataPtr::new(ptr, nbytes, alignment, self)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, nbytes: usize, _alignment: usize) {
        self.lock().remove(&ptr.as_ptr().addr());
        let total = self.allocated.fetch_sub(nbytes, Ordering::Relaxed) - nbytes;
        crate::profiler::report_memory(
            Device::Cpu(0),
            ptr.as_ptr().addr(),
            -(nbytes as i64),
            total,
            total,
        );

        unsafe { cudaFreeHost(ptr.as_ptr().cast()) };
    }
}
