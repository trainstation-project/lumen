use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::device::cuda::CUDA;

/// Queue holds in force, which defer frees; while none is, freeing skips `HeldMemory::all`.
static HOLDS: AtomicUsize = AtomicUsize::new(0);

/// A device's blocks freed while its queue is stalled (`runtime::stream::hold`). `cudaFree` drains the device,
/// which a stalled queue cannot do until the hold is released, so freeing one there would deadlock: they are
/// freed when the hold ends instead.
#[derive(Default)]
pub(crate) struct HeldMemory {
    /// Opens the gate the stalled queue waits on, while the hold is in force.
    release: Option<Box<dyn FnOnce() + Send>>,
    /// Blocks freed since the hold began, with their size and alignment.
    blocks: Vec<(usize, usize, usize)>,
}

impl HeldMemory {
    /// Each device's deferred blocks.
    fn all() -> MutexGuard<'static, HashMap<usize, HeldMemory>> {
        static HELD: OnceLock<Mutex<HashMap<usize, HeldMemory>>> = OnceLock::new();

        let held = HELD.get_or_init(Default::default);
        held.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Starts deferring device `index`'s frees; `release` opens the gate its queue waits on.
    pub(crate) fn begin(index: usize, release: Box<dyn FnOnce() + Send>) {
        HOLDS.fetch_add(1, Ordering::AcqRel);
        Self::all().entry(index).or_default().release = Some(release);
    }

    /// Records `ptr` of device `index` as freed if its queue is stalled; returns whether it does.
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

    /// Releases device `index`'s hold early, so a host call that drains the device does not deadlock behind it.
    /// The timed runs of `autotune::time` then start as they are enqueued, which only costs that measurement its
    /// tightness. Does nothing when no hold is in force.
    pub(crate) fn release_early(index: usize) {
        if HOLDS.load(Ordering::Acquire) == 0 {
            return;
        }

        let release = Self::all().get_mut(&index).and_then(|d| d.release.take());

        if let Some(release) = release {
            release();
        }
    }

    /// Ends device `index`'s hold: opens its gate if `release_early` has not, then frees what was deferred. The
    /// gate opens first, so the queue drains and the frees do not block.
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
