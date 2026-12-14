//! Metal allocator tests, run only when a Metal device is present.

use super::MpsAllocator;
use crate::allocator::ALIGNMENT;
use crate::{Allocator, Device, Storage};

/// Returns from the test early when Metal is unavailable.
macro_rules! require_mps {
    () => {
        if !crate::device::mps::MPS.is_available() {
            eprintln!("Metal unavailable, skipping");
            return;
        }
    };
}

/// Fresh 1 MiB MPS allocator separate from the shared one.
fn fresh() -> MpsAllocator {
    MpsAllocator::new(1 << 20)
}

/// Storage on MPS reports the MPS device.
#[test]
fn reports_mps_device() {
    require_mps!();
    assert_eq!(
        Storage::new(8, ALIGNMENT, Device::Mps(0)).device(),
        Device::Mps(0)
    );
}

/// MPS allocations live in unified memory the host can write and read.
#[test]
fn unified_memory_is_host_writable() {
    require_mps!();
    let allocator = fresh();
    let data = allocator.allocate(1024, ALIGNMENT);
    let slice = unsafe { std::slice::from_raw_parts_mut(data.as_ptr(), 1024) };

    for (i, b) in slice.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }

    assert!(slice.iter().enumerate().all(|(i, &b)| b == (i % 251) as u8));
}

/// Allocations are `ALIGNMENT`-spaced offsets into one Metal buffer.
#[test]
fn the_allocator_is_one_metal_buffer() {
    require_mps!();
    let allocator = fresh();
    let a = allocator.allocate(1000, ALIGNMENT);
    let b = allocator.allocate(1000, ALIGNMENT);
    assert_eq!(a.as_ptr().addr() % ALIGNMENT, 0);
    assert_eq!(b.as_ptr().addr() - a.as_ptr().addr(), 1024);

    unsafe extern "C" {
        fn lumen_mps_buffer_pointer(ptr: *const u8, offset: *mut usize) -> usize;
    }

    // Kernels bind each block as the one buffer at the block's offset.
    let (mut at_a, mut at_b) = (0, 0);
    let buffer_a = unsafe { lumen_mps_buffer_pointer(a.as_ptr(), &mut at_a) };
    let buffer_b = unsafe { lumen_mps_buffer_pointer(b.as_ptr(), &mut at_b) };
    assert_ne!(buffer_a, 0);
    assert_eq!((buffer_a, at_b - at_a), (buffer_b, 1024));
}
