#[cfg(test)]
mod tests;

use std::alloc::{self, Layout};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::Allocator;
use crate::device::Device;

/// Smallest alignment of a host block: a cache line.
const MIN_ALIGNMENT: usize = 64;

/// Allocates host memory from the global Rust allocator.
pub struct CpuAllocator;

static CPU_ALLOCATOR: CpuAllocator = CpuAllocator;
/// Bytes currently allocated.
static ALLOCATED: AtomicUsize = AtomicUsize::new(0);

impl CpuAllocator {
    /// Shared CPU allocator instance.
    pub fn get() -> &'static dyn Allocator {
        &CPU_ALLOCATOR
    }
}

impl Allocator for CpuAllocator {
    /// Returns memory aligned to `alignment` (at least 64 bytes); zero-byte requests get a dangling aligned
    /// pointer.
    fn allocate(&self, nbytes: usize, alignment: usize) -> NonNull<u8> {
        let layout = layout(nbytes, alignment);

        if nbytes == 0 {
            return NonNull::new(std::ptr::without_provenance_mut(layout.align())).unwrap();
        }

        let raw = unsafe { alloc::alloc(layout) };
        let ptr = NonNull::new(raw).unwrap_or_else(|| alloc::handle_alloc_error(layout));

        let total = ALLOCATED.fetch_add(nbytes, Ordering::Relaxed) + nbytes;
        let addr = ptr.as_ptr().addr();
        crate::profiler::report_memory(Device::Cpu(0), addr, nbytes as i64, total, total);

        ptr
    }

    /// Frees the block and reports it to the profiler.
    unsafe fn deallocate(&self, ptr: NonNull<u8>, nbytes: usize, alignment: usize) {
        if nbytes == 0 {
            return;
        }

        let total = ALLOCATED.fetch_sub(nbytes, Ordering::Relaxed) - nbytes;
        let addr = ptr.as_ptr().addr();
        crate::profiler::report_memory(Device::Cpu(0), addr, -(nbytes as i64), total, total);

        unsafe { alloc::dealloc(ptr.as_ptr(), layout(nbytes, alignment)) }
    }
}

/// The layout of a block of `nbytes` at `alignment`, at least `MIN_ALIGNMENT`.
fn layout(nbytes: usize, alignment: usize) -> Layout {
    Layout::from_size_align(nbytes, alignment.max(MIN_ALIGNMENT))
        .expect("invalid allocation layout")
}
