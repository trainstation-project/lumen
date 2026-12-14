//! Tests of `Region` backed by host memory.

use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::allocator::cpu::CpuAllocator;
use crate::allocator::{ALIGNMENT, Region};
use crate::{Allocator, DataPtr, Device};

/// `Region` over CPU memory that counts how often its range is reserved and released.
struct Host {
    region: Region,
    reservations: Arc<AtomicUsize>,
    releases: Arc<AtomicUsize>,
}

impl Allocator for Host {
    fn allocate(&self, nbytes: usize, alignment: usize) -> NonNull<u8> {
        let reserve = |n| {
            self.reservations.fetch_add(1, Ordering::Relaxed);
            CpuAllocator.allocate(n, ALIGNMENT)
        };

        self.region.take(nbytes, alignment, reserve, || {})
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, nbytes: usize, _alignment: usize) {
        self.region.give(ptr, nbytes)
    }
}

/// Releases the reserved range back to the CPU allocator, counting the release.
impl Drop for Host {
    fn drop(&mut self) {
        if let Some(base) = self.region.base() {
            self.releases.fetch_add(1, Ordering::Relaxed);

            unsafe { CpuAllocator.deallocate(base, self.region.capacity(), ALIGNMENT) }
        }
    }
}

/// Exposes the region's test accessors on `Host`.
impl std::ops::Deref for Host {
    type Target = Region;

    fn deref(&self) -> &Region {
        &self.region
    }
}

/// Host-backed region of `capacity` bytes plus its reservation and release counters.
fn counted(capacity: usize) -> (Host, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let (reservations, releases) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));

    let host = Host {
        region: Region::new(Device::Cpu(0), capacity),
        reservations: Arc::clone(&reservations),
        releases: Arc::clone(&releases),
    };

    (host, reservations, releases)
}

/// Host-backed region of `capacity` bytes.
fn allocator(capacity: usize) -> Host {
    counted(capacity).0
}

/// Gives `nbytes` at `ptr` back to `allocator`.
fn free(allocator: &Host, ptr: NonNull<u8>, nbytes: usize) {
    unsafe { Allocator::deallocate(allocator, ptr, nbytes, ALIGNMENT) }
}

/// The range is reserved on the first allocation and freed only when the allocator drops.
#[test]
fn the_region_is_reserved_once_and_released_with_the_allocator() {
    let (allocator, reservations, releases) = counted(1 << 20);
    assert_eq!(reservations.load(Ordering::Relaxed), 0);

    let (a, b) = (
        Allocator::allocate(&allocator, 100, ALIGNMENT),
        Allocator::allocate(&allocator, 100, ALIGNMENT),
    );

    assert_eq!(reservations.load(Ordering::Relaxed), 1);
    assert_eq!(allocator.capacity(), 1 << 20);
    free(&allocator, a, 100);
    free(&allocator, b, 100);
    assert_eq!(releases.load(Ordering::Relaxed), 0);
    drop(allocator);
    assert_eq!(releases.load(Ordering::Relaxed), 1);
}

/// Dropping a `DataPtr` returns its bytes to the region.
#[test]
fn a_data_ptr_gives_its_allocation_back_on_drop() {
    let allocator = Arc::new(allocator(4096));
    let data = DataPtr::allocate(Arc::clone(&allocator) as Arc<dyn Allocator>, 100, ALIGNMENT);
    assert_eq!((data.nbytes(), allocator.live_bytes()), (100, 100));
    drop(data);
    assert_eq!(allocator.live_bytes(), 0);
}

/// Consecutive allocations land at increasing `ALIGNMENT` multiples.
#[test]
fn allocations_are_aligned_bumps() {
    let allocator = allocator(1 << 20);
    let a = Allocator::allocate(&allocator, 100, ALIGNMENT);
    let b = Allocator::allocate(&allocator, 10, ALIGNMENT);
    let c = Allocator::allocate(&allocator, 300, ALIGNMENT);
    let base = a.as_ptr().addr();
    assert_eq!(b.as_ptr().addr() - base, 256);
    assert_eq!(c.as_ptr().addr() - base, 512);
    assert_eq!(allocator.used(), 512 + 300);
    assert_eq!(allocator.live_bytes(), 410);
}

/// A freed block is reused by a later allocation that fits it.
#[test]
fn freed_memory_is_reused_while_others_are_live() {
    let allocator = allocator(1 << 20);
    let a = Allocator::allocate(&allocator, 100, ALIGNMENT);
    let b = Allocator::allocate(&allocator, 100, ALIGNMENT);
    free(&allocator, a, 100);
    assert_eq!(allocator.used(), 256 + 100);
    assert_eq!(allocator.live_bytes(), 100);
    let c = Allocator::allocate(&allocator, 200, ALIGNMENT);
    assert_eq!(c, a);
    free(&allocator, b, 100);
    free(&allocator, c, 200);
    assert_eq!((allocator.used(), allocator.live_bytes()), (0, 0));
}

/// Repeated alloc/free of temporaries next to live inputs keeps the high-water mark fixed.
#[test]
fn a_loop_with_live_inputs_does_not_grow() {
    let allocator = allocator(4096);

    let _inputs = (
        Allocator::allocate(&allocator, 1000, ALIGNMENT),
        Allocator::allocate(&allocator, 1000, ALIGNMENT),
    );

    for _ in 0..100 {
        let workspace = Allocator::allocate(&allocator, 700, ALIGNMENT);
        let output = Allocator::allocate(&allocator, 300, ALIGNMENT);
        free(&allocator, workspace, 700);
        free(&allocator, output, 300);
    }

    assert_eq!(allocator.used(), 1024 + 1000);
}

/// Freeing neighbours in any order merges them back into one block.
#[test]
fn freed_neighbours_merge() {
    let allocator = allocator(1024);

    let blocks: Vec<_> = (0..4)
        .map(|_| Allocator::allocate(&allocator, 256, ALIGNMENT))
        .collect();

    for i in [2, 0, 3, 1] {
        free(&allocator, blocks[i], 256);
    }

    assert_eq!(Allocator::allocate(&allocator, 1024, ALIGNMENT), blocks[0]);
}

/// `try_take` returns `None` when no free block fits.
#[test]
fn a_full_allocator_refuses_allocations() {
    let allocator = allocator(1024);
    let _a = Allocator::allocate(&allocator, 1000, ALIGNMENT);

    assert!(
        allocator
            .try_take(1, ALIGNMENT, |n| CpuAllocator.allocate(n, ALIGNMENT))
            .is_none(),
        "the next offset is past the end"
    );

    assert!(
        allocator
            .try_take(1 << 20, ALIGNMENT, |n| CpuAllocator.allocate(n, ALIGNMENT))
            .is_none()
    );
}

/// An over-aligned block skips ahead and the skipped gap stays allocatable.
#[test]
fn aligned_allocations_start_at_their_alignment_and_leave_the_gap_free() {
    let allocator = allocator(1 << 16);
    let a = Allocator::allocate(&allocator, 300, ALIGNMENT);
    let base = a.as_ptr().addr();

    let b = allocator
        .try_take(4096, 4096, |n| CpuAllocator.allocate(n, ALIGNMENT))
        .unwrap();

    assert_eq!(b.as_ptr().addr() - base, 4096);
    let c = Allocator::allocate(&allocator, 1000, ALIGNMENT);

    assert_eq!(
        c.as_ptr().addr() - base,
        512,
        "the gap before an aligned block is free"
    );

    free(&allocator, b, 4096);
    free(&allocator, c, 1000);
    free(&allocator, a, 300);
    assert_eq!(allocator.used(), 0);
    let whole = Allocator::allocate(&allocator, 1 << 16, ALIGNMENT);
    assert_eq!(whole.as_ptr().addr(), base, "freed blocks merge back");
}

/// The out-of-memory panic points at `static_allocator_bytes`.
#[test]
#[should_panic(expected = "static_allocator_bytes")]
fn allocating_past_the_end_names_the_setting() {
    Allocator::allocate(&allocator(1024), 2048, ALIGNMENT);
}

/// Zero-byte allocations take no space.
#[test]
fn zero_byte_allocations_are_fine() {
    let allocator = allocator(1024);
    let a = Allocator::allocate(&allocator, 0, ALIGNMENT);
    let b = Allocator::allocate(&allocator, 8, ALIGNMENT);
    assert_eq!(a, b, "an empty allocation takes no room");
    free(&allocator, a, 0);
    free(&allocator, b, 8);
    assert_eq!(allocator.used(), 0);
}

/// Region memory can be written and read through the returned pointer.
#[test]
fn the_memory_is_usable() {
    let allocator = allocator(4096);
    let data = Allocator::allocate(&allocator, 1024, ALIGNMENT);
    let slice = unsafe { std::slice::from_raw_parts_mut(data.as_ptr(), 1024) };
    slice.fill(0xAB);
    assert!(slice.iter().all(|&b| b == 0xAB));
}
