//! Tests of `Region` backed by host memory.

use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::allocator::{ALIGNMENT, Region};
use crate::{Allocator, DataPtr, Device};

/// Layout of a host reservation of `nbytes`, page-aligned so tests can place blocks at alignments up to 4096.
fn layout(nbytes: usize) -> std::alloc::Layout {
    std::alloc::Layout::from_size_align(nbytes, 4096).unwrap()
}

/// Reserves `nbytes` of host memory.
fn reserve(nbytes: usize) -> Option<NonNull<u8>> {
    NonNull::new(unsafe { std::alloc::alloc(layout(nbytes)) })
}

/// `Region` over CPU memory that counts how often it reserves and releases a chunk.
struct Host {
    region: Region,
    reservations: Arc<AtomicUsize>,
    releases: Arc<AtomicUsize>,
}

impl Host {
    fn block(&self, nbytes: usize, alignment: usize) -> NonNull<u8> {
        let reserve = |n| {
            self.reservations.fetch_add(1, Ordering::Relaxed);
            reserve(n)
        };

        self.region.take(nbytes, alignment, reserve, || {})
    }
}

impl Allocator for Host {
    fn allocate(self: Arc<Self>, nbytes: usize, alignment: usize) -> DataPtr {
        let ptr = self.block(nbytes, alignment);
        DataPtr::new(ptr, nbytes, alignment, self)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, nbytes: usize, _alignment: usize) {
        self.region.give(ptr, nbytes)
    }
}

/// Releases the reserved chunks back to the CPU allocator, counting the releases.
impl Drop for Host {
    fn drop(&mut self) {
        for (base, len) in self.region.chunks() {
            self.releases.fetch_add(1, Ordering::Relaxed);
            unsafe { std::alloc::dealloc(base.as_ptr(), layout(len)) }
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

/// Host-backed region of chunks of `chunk` bytes, at most `limit` in all, plus its reservation and release counters.
fn counted(chunk: usize, limit: usize) -> (Host, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let (reservations, releases) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));

    let host = Host {
        region: Region::new(Device::Cpu(0), chunk, limit),
        reservations: Arc::clone(&reservations),
        releases: Arc::clone(&releases),
    };

    (host, reservations, releases)
}

/// Host-backed region of one chunk of `capacity` bytes.
fn allocator(capacity: usize) -> Host {
    counted(capacity, capacity).0
}

/// Gives `nbytes` at `ptr` back to `allocator`.
fn free(allocator: &Host, ptr: NonNull<u8>, nbytes: usize) {
    unsafe { Allocator::deallocate(allocator, ptr, nbytes, ALIGNMENT) }
}

/// A chunk is reserved on the first allocation and freed only when the allocator drops.
#[test]
fn the_region_is_reserved_once_and_released_with_the_allocator() {
    let (allocator, reservations, releases) = counted(1 << 20, 1 << 20);
    assert_eq!(reservations.load(Ordering::Relaxed), 0);

    let (a, b) = (
        allocator.block(100, ALIGNMENT),
        allocator.block(100, ALIGNMENT),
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
    let data = Arc::clone(&allocator).allocate(100, ALIGNMENT);
    assert_eq!((data.nbytes(), allocator.live_bytes()), (100, 100));
    drop(data);
    assert_eq!(allocator.live_bytes(), 0);
}

/// Consecutive allocations land at increasing `ALIGNMENT` multiples.
#[test]
fn allocations_are_aligned_bumps() {
    let allocator = allocator(1 << 20);
    let a = allocator.block(100, ALIGNMENT);
    let b = allocator.block(10, ALIGNMENT);
    let c = allocator.block(300, ALIGNMENT);
    let base = a.as_ptr().addr();
    assert_eq!(b.as_ptr().addr() - base, 256);
    assert_eq!(c.as_ptr().addr() - base, 512);
    assert_eq!(allocator.used(), 512 + 512);
    assert_eq!(allocator.live_bytes(), 410);
}

/// A freed block is reused by a later allocation that fits it.
#[test]
fn freed_memory_is_reused_while_others_are_live() {
    let allocator = allocator(1 << 20);
    let a = allocator.block(100, ALIGNMENT);
    let b = allocator.block(100, ALIGNMENT);
    free(&allocator, a, 100);
    assert_eq!(allocator.used(), 256 + 256);
    assert_eq!(allocator.live_bytes(), 100);
    let c = allocator.block(200, ALIGNMENT);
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
        allocator.block(1000, ALIGNMENT),
        allocator.block(1000, ALIGNMENT),
    );

    for _ in 0..100 {
        let workspace = allocator.block(700, ALIGNMENT);
        let output = allocator.block(300, ALIGNMENT);
        free(&allocator, workspace, 700);
        free(&allocator, output, 300);
    }

    assert_eq!(allocator.used(), 1024 + 1024);
}

/// Freeing neighbours in any order merges them back into one block.
#[test]
fn freed_neighbours_merge() {
    let allocator = allocator(1024);

    let blocks: Vec<_> = (0..4).map(|_| allocator.block(256, ALIGNMENT)).collect();

    for i in [2, 0, 3, 1] {
        free(&allocator, blocks[i], 256);
    }

    assert_eq!(allocator.block(1024, ALIGNMENT), blocks[0]);
}

/// `try_take` returns `None` when no free block fits.
#[test]
fn a_full_allocator_refuses_allocations() {
    let allocator = allocator(1024);
    let _a = allocator.block(1000, ALIGNMENT);

    assert!(
        allocator.try_take(1, ALIGNMENT, reserve).is_none(),
        "the next offset is past the end"
    );

    assert!(allocator.try_take(1 << 20, ALIGNMENT, reserve).is_none());
}

/// An over-aligned block skips ahead and the skipped gap stays allocatable.
#[test]
fn aligned_allocations_start_at_their_alignment_and_leave_the_gap_free() {
    let allocator = allocator(1 << 16);
    let a = allocator.block(300, ALIGNMENT);
    let base = a.as_ptr().addr();

    let b = allocator.try_take(4096, 4096, reserve).unwrap();

    assert_eq!(b.as_ptr().addr() - base, 4096);
    let c = allocator.block(1000, ALIGNMENT);

    assert_eq!(
        c.as_ptr().addr() - base,
        512,
        "the gap before an aligned block is free"
    );

    free(&allocator, b, 4096);
    free(&allocator, c, 1000);
    free(&allocator, a, 300);
    assert_eq!(allocator.used(), 0);
    let whole = allocator.block(1 << 16, ALIGNMENT);
    assert_eq!(whole.as_ptr().addr(), base, "freed blocks merge back");
}

/// A region that cannot grow past its limit panics out of memory.
#[test]
#[should_panic(expected = "cpu:0 out of memory: 2048 bytes requested")]
fn allocating_past_the_limit_panics() {
    allocator(1024).block(2048, ALIGNMENT);
}

/// A full region reserves another chunk, as large as all before it or a larger block's size; blocks of two chunks
/// never merge.
#[test]
fn a_full_region_grows_by_a_chunk() {
    let (allocator, reservations, releases) = counted(1024, usize::MAX);
    let a = allocator.block(1024, ALIGNMENT);
    let b = allocator.block(512, ALIGNMENT);
    let c = allocator.block(4096, ALIGNMENT);
    assert_eq!(reservations.load(Ordering::Relaxed), 3);
    assert_eq!(allocator.capacity(), 1024 + 1024 + 4096);
    assert!([a, b, c].into_iter().all(|p| allocator.contains(p)));
    let e = allocator.block(1024, ALIGNMENT);
    assert_eq!(
        allocator.capacity(),
        2 * (1024 + 1024 + 4096),
        "the region doubles"
    );
    free(&allocator, e, 1024);

    free(&allocator, a, 1024);
    free(&allocator, b, 512);
    let d = allocator.block(1024, ALIGNMENT);
    assert_eq!(
        reservations.load(Ordering::Relaxed),
        4,
        "freed blocks are used again"
    );

    free(&allocator, c, 4096);
    free(&allocator, d, 1024);
    drop(allocator);
    assert_eq!(releases.load(Ordering::Relaxed), 4);
}

/// Zero-byte allocations take no space.
#[test]
fn zero_byte_allocations_are_fine() {
    let allocator = allocator(1024);
    let a = allocator.block(0, ALIGNMENT);
    let b = allocator.block(8, ALIGNMENT);
    assert_eq!(a, b, "an empty allocation takes no room");
    free(&allocator, a, 0);
    free(&allocator, b, 8);
    assert_eq!(allocator.used(), 0);
}

/// Region memory can be written and read through the returned pointer.
#[test]
fn the_memory_is_usable() {
    let allocator = allocator(4096);
    let data = allocator.block(1024, ALIGNMENT);
    let slice = unsafe { std::slice::from_raw_parts_mut(data.as_ptr(), 1024) };
    slice.fill(0xAB);
    assert!(slice.iter().all(|&b| b == 0xAB));
}
