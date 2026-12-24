use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::device::cuda::CUDA;

/// CUDA graphs capturing or alive, which hold blocks; while none is, freeing skips `GraphMemory::all`.
static GRAPHS: AtomicUsize = AtomicUsize::new(0);

/// A device's blocks taken or freed while a CUDA graph captured, each with its size and alignment once freed: the graph
/// launches into them, so a freed one is freed only when its graph is dropped.
#[derive(Default)]
pub(crate) struct GraphMemory {
    capturing: bool,
    taken: Vec<usize>,
    blocks: HashMap<usize, Option<(usize, usize)>>,
}

impl GraphMemory {
    /// Each device's held blocks.
    fn all() -> std::sync::MutexGuard<'static, HashMap<usize, GraphMemory>> {
        static HOLDS: OnceLock<Mutex<HashMap<usize, GraphMemory>>> = OnceLock::new();

        let holds = HOLDS.get_or_init(Default::default);
        let holds = holds.lock();
        holds.unwrap_or_else(|e| e.into_inner())
    }

    /// Holds `ptr`, just taken on device `index`, if a CUDA graph is capturing there.
    pub(crate) fn track(index: usize, ptr: NonNull<u8>) {
        if GRAPHS.load(Ordering::Acquire) > 0
            && let Some(held) = Self::all().get_mut(&index)
            && held.capturing
        {
            held.blocks.insert(ptr.as_ptr() as usize, None);
            held.taken.push(ptr.as_ptr() as usize);
        }
    }

    /// Records `ptr` of device `index` as freed if a CUDA graph holds it, or one is capturing there (a `cudaFree` would
    /// end the capture, and the graph may launch into it); returns whether it does.
    pub(crate) fn defer(index: usize, ptr: NonNull<u8>, nbytes: usize, alignment: usize) -> bool {
        let addr = ptr.as_ptr() as usize;

        if GRAPHS.load(Ordering::Acquire) > 0
            && let Some(held) = Self::all().get_mut(&index)
        {
            if let Some(freed) = held.blocks.get_mut(&addr) {
                *freed = Some((nbytes, alignment));
                return true;
            }

            if held.capturing {
                held.blocks.insert(addr, Some((nbytes, alignment)));
                held.taken.push(addr);
                return true;
            }
        }

        false
    }

    /// Starts holding the blocks device `index` hands out, for a CUDA graph capturing.
    pub(crate) fn begin(index: usize) {
        GRAPHS.fetch_add(1, Ordering::AcqRel);
        Self::all().entry(index).or_default().capturing = true;
    }

    /// Stops holding new blocks on device `index`; returns those taken since `begin`, which stay held.
    pub(crate) fn end(index: usize) -> Vec<usize> {
        let mut holds = Self::all();
        let held = holds.entry(index).or_default();

        held.capturing = false;
        std::mem::take(&mut held.taken)
    }

    /// Lets go of `blocks` of device `index`: those already freed are freed now, the others
    /// when freed.
    pub(crate) fn release(index: usize, blocks: &[usize]) {
        let freed: Vec<(usize, (usize, usize))> = {
            let mut holds = Self::all();
            let held = holds.entry(index).or_default();

            blocks
                .iter()
                .filter_map(|b| held.blocks.remove(b).flatten().map(|n| (*b, n)))
                .collect()
        };

        let allocator = CUDA.allocator(index);

        for (block, (nbytes, alignment)) in freed {
            let ptr = NonNull::new(block as *mut u8).expect("a held block is not null");
            unsafe { allocator.deallocate(ptr, nbytes, alignment) };
        }

        GRAPHS.fetch_sub(1, Ordering::AcqRel);
    }
}
