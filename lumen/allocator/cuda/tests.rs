//! CUDA allocator tests, run only with CUDA linked and a GPU present.

use crate::allocator::allocator_for;
use crate::allocator::{ALIGNMENT, CudaAllocator};
use crate::{Allocator, Device, Storage};

/// Returns from the test early when no CUDA device is present.
macro_rules! require_cuda {
    () => {
        if !crate::device::cuda::CUDA.is_available() {
            eprintln!("no CUDA device, skipping");
            return;
        }
    };
}

/// Storage on the last CUDA device reports that device.
#[test]
fn reports_cuda_devices() {
    require_cuda!();
    let last = crate::device::cuda::CUDA.device_count() - 1;

    assert_eq!(
        Storage::new(8, ALIGNMENT, Device::Cuda(last)).device(),
        Device::Cuda(last)
    );
}

/// Blocks are `ALIGNMENT`-spaced and freed space is reused from the start.
#[test]
fn the_allocator_reserves_device_memory_and_rewinds() {
    require_cuda!();
    let allocator = CudaAllocator::new(0, 1 << 20);
    let a = allocator.allocate(1000, ALIGNMENT);
    let b = allocator.allocate(1000, ALIGNMENT);
    assert_eq!(a.as_ptr().addr() % ALIGNMENT, 0);
    assert_eq!(b.as_ptr().addr() - a.as_ptr().addr(), 1024);

    unsafe {
        allocator.deallocate(a, 1000, ALIGNMENT);
        allocator.deallocate(b, 1000, ALIGNMENT);
    }

    assert_eq!(allocator.allocate(8, ALIGNMENT), a);
}
