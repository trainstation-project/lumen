#[cfg(test)]
mod tests;

use std::alloc::{self, Layout};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::Allocator;
use crate::device::Device;

const MIN_ALIGNMENT: usize = 64;

pub struct CpuAllocator;

static CPU_ALLOCATOR: CpuAllocator = CpuAllocator;
static ALLOCATED: AtomicUsize = AtomicUsize::new(0);

fn layout(nbytes: usize, alignment: usize) -> Layout {
    let alignment = alignment.max(MIN_ALIGNMENT);
    let layout = Layout::from_size_align(nbytes, alignment);
    layout.expect("invalid allocation layout")
}

impl CpuAllocator {
    pub fn get() -> &'static dyn Allocator {
        &CPU_ALLOCATOR
    }
}

impl Allocator for CpuAllocator {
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
