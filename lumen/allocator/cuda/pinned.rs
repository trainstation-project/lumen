use std::collections::BTreeMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::allocator::cpu::CpuAllocator;
use crate::allocator::{Allocator, DataPtr};
use crate::device::Device;

#[link(name = "cudart")]
unsafe extern "C" {
    fn cudaFreeHost(ptr: *mut std::ffi::c_void) -> i32;
}

pub struct PinnedAllocator;

static PINNED: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());
static ALLOCATED: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn pinned() -> Arc<dyn Allocator> {
    Arc::new(PinnedAllocator)
}

pub(crate) fn is_pinned(ptr: *const u8) -> bool {
    let addr = ptr.addr();
    let pinned = lock();

    pinned
        .range(..=addr)
        .next_back()
        .is_some_and(|(&start, &len)| addr < start + len)
}

fn lock() -> MutexGuard<'static, BTreeMap<usize, usize>> {
    PINNED.lock().unwrap_or_else(|e| e.into_inner())
}

impl Allocator for PinnedAllocator {
    fn allocate(self: Arc<Self>, nbytes: usize, alignment: usize) -> DataPtr {
        let mut ptr = std::ptr::null_mut();

        let err = match nbytes {
            0 => 1,
            _ => unsafe { crate::runtime::stream::cuda::ffi::cudaHostAlloc(&mut ptr, nbytes, 0) },
        };

        let Some(ptr) = NonNull::new(ptr.cast::<u8>()).filter(|_| err == 0) else {
            return Arc::new(CpuAllocator).allocate(nbytes, alignment);
        };

        lock().insert(ptr.as_ptr().addr(), nbytes);

        let total = ALLOCATED.fetch_add(nbytes, Ordering::Relaxed) + nbytes;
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
        lock().remove(&ptr.as_ptr().addr());

        let total = ALLOCATED.fetch_sub(nbytes, Ordering::Relaxed) - nbytes;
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
