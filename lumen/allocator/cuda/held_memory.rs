use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::device::cuda::CUDA;

/// Active queue holds; skips `HeldMemory::all` when zero.
static HOLDS: AtomicUsize = AtomicUsize::new(0);

/// Frees deferred while the queue is stalled (`cudaFree` would drain it and deadlock).
#[derive(Default)]
pub(crate) struct HeldMemory {
    release: Option<Box<dyn FnOnce() + Send>>,
    blocks: Vec<(usize, usize, usize)>,
}

impl HeldMemory {
    fn all() -> MutexGuard<'static, HashMap<usize, HeldMemory>> {
        static HELD: OnceLock<Mutex<HashMap<usize, HeldMemory>>> = OnceLock::new();

        let held = HELD.get_or_init(Default::default);
        held.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn begin(index: usize, release: Box<dyn FnOnce() + Send>) {
        HOLDS.fetch_add(1, Ordering::AcqRel);
        Self::all().entry(index).or_default().release = Some(release);
    }

    pub(crate) fn defer(index: usize, ptr: NonNull<u8>, nbytes: usize, alignment: usize) -> bool {
        if HOLDS.load(Ordering::Acquire) == 0 {
            return false;
        }

        let mut held = Self::all();
        let Some(device) = held.get_mut(&index).filter(|d| d.release.is_some()) else {
            return false;
        };

        device
            .blocks
            .push((ptr.as_ptr() as usize, nbytes, alignment));
        true
    }

    /// Releases early so draining host calls don't deadlock; only costs `autotune::time` tightness.
    pub(crate) fn release_early(index: usize) {
        if HOLDS.load(Ordering::Acquire) == 0 {
            return;
        }

        let release = Self::all().get_mut(&index).and_then(|d| d.release.take());

        if let Some(release) = release {
            release();
        }
    }

    /// Opens the gate before freeing so the queue drains without blocking.
    pub(crate) fn end(index: usize) {
        let (release, blocks) = {
            let mut held = Self::all();
            let device = held.entry(index).or_default();
            (device.release.take(), std::mem::take(&mut device.blocks))
        };

        if let Some(release) = release {
            release();
        }

        HOLDS.fetch_sub(1, Ordering::AcqRel);
        let allocator = CUDA.allocator(index);

        for (block, nbytes, alignment) in blocks {
            let ptr = NonNull::new(block as *mut u8).expect("a deferred block is not null");
            unsafe { allocator.deallocate(ptr, nbytes, alignment) };
        }
    }
}
