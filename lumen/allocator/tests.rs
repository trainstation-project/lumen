//! Tests of `Device::allocator` across devices; each backend's own tests live in its folder.

use crate::Device;
use crate::allocator::ALIGNMENT;

/// Runs `test` on every available device, holding the TPU so other TPU tests don't share it.
fn each_device(test: impl Fn(Device)) {
    #[cfg(lumen_tpu_linked)]
    let _one = crate::device::tpu::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let devices = [
        Device::Cpu(0),
        Device::Meta(0),
        Device::Mps(0),
        Device::Cuda(0),
        Device::Tpu(0),
    ];

    for device in devices.into_iter().filter(|d| d.check().is_ok()) {
        test(device);
    }
}

/// `Device::allocator` returns the same allocator for repeated calls on every available device.
#[test]
fn every_device_has_one_shared_allocator() {
    each_device(|device| {
        let (a, b) = (device.allocator().unwrap(), device.allocator().unwrap());

        assert!(std::sync::Arc::ptr_eq(&a, &b), "{device}");
    });
}

/// Every device's allocations start at the alignment they ask for.
#[test]
fn allocations_are_aligned() {
    each_device(|device| {
        let allocator = device.allocator().unwrap();
        let data = allocator.allocate(256, ALIGNMENT);

        // A TPU address is opaque: its blocks are aligned as whole rows of its buffer.
        #[cfg(lumen_tpu_linked)]
        if let Device::Tpu(index) = device {
            let located = crate::allocator::tpu::locate(index, &[data.as_ptr()]);
            assert!(located.is_ok_and(|l| l.rows == [0]), "{device}");
            return;
        }

        assert_eq!(data.as_ptr().addr() % ALIGNMENT, 0, "{device}");
    });
}

/// Missing CUDA, MPS or out-of-range devices yield an error instead of an allocator.
#[test]
fn unavailable_devices_are_reported() {
    if !cfg!(lumen_cuda_linked) {
        let err = Device::Cuda(0).allocator().err().unwrap();
        assert!(err.contains("CUDA device 0 is not available"), "{err}");
    }

    let past_last = Device::Cuda(crate::device::cuda::CUDA.device_count());
    assert!(past_last.allocator().is_err());

    if !crate::device::mps::MPS.is_available() {
        assert!(Device::Mps(0).allocator().is_err());
    }
}
