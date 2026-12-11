//! Tests of `allocator_for` across devices; each backend's own tests live in its folder.

use crate::allocator::{ALIGNMENT, allocator_for};
use crate::device::DeviceBackend;
use crate::{Device, Storage, Tensor};

/// CPU tensors and storage always allocate.
#[test]
fn cpu_is_always_available() {
    assert!(allocator_for(Device::Cpu(0)).is_ok());
    let t = Tensor::zeros(&[2], Device::Cpu(0));
    assert_eq!(t.device(), Device::Cpu(0));
    assert_eq!(
        Storage::new(8, ALIGNMENT, Device::Cpu(0)).device(),
        Device::Cpu(0)
    );
}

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

/// `allocator_for` returns the same allocator for repeated calls on every available device.
#[test]
fn every_device_has_one_shared_allocator() {
    each_device(|device| {
        let (a, b) = (
            allocator_for(device).unwrap(),
            allocator_for(device).unwrap(),
        );

        assert!(std::sync::Arc::ptr_eq(&a, &b), "{device}");
    });
}

/// Every device's allocations start at the alignment they ask for.
#[test]
fn allocations_are_aligned() {
    each_device(|device| {
        let allocator = allocator_for(device).unwrap();
        let ptr = allocator.allocate(256, ALIGNMENT);

        assert_eq!(ptr.as_ptr().addr() % ALIGNMENT, 0, "{device}");

        unsafe { allocator.deallocate(ptr, 256, ALIGNMENT) };
    });
}

/// `Storage` can move to another thread.
#[test]
fn storage_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<Storage>();
    let storage = Storage::new(16, ALIGNMENT, Device::Cpu(0));

    std::thread::spawn(move || assert!(!storage.data_ptr().is_null()))
        .join()
        .unwrap();
}

/// Missing CUDA, MPS or out-of-range devices yield an error instead of an allocator.
#[test]
fn unavailable_devices_are_reported() {
    if !crate::device::cuda::CUDA.is_available() {
        let err = allocator_for(Device::Cuda(0)).err().unwrap();
        assert!(err.contains("CUDA device 0 is not available"), "{err}");
    }

    let past_last = Device::Cuda(crate::device::cuda::CUDA.device_count());
    assert!(allocator_for(past_last).is_err());

    if !crate::device::mps::MPS.is_available() {
        assert!(allocator_for(Device::Mps(0)).is_err());
    }
}

/// Creating a tensor on a missing device panics.
#[test]
#[should_panic(expected = "is not available")]
fn tensor_on_unavailable_device_panics() {
    Tensor::zeros(&[1], Device::Cuda(crate::device::cuda::CUDA.device_count()));
}

/// CUDA reports available exactly when it has devices, and one past the last is rejected.
#[test]
fn cuda_availability_matches_the_device_count() {
    assert_eq!(
        crate::device::cuda::CUDA.is_available(),
        crate::device::cuda::CUDA.device_count() > 0
    );

    assert!(allocator_for(Device::Cuda(crate::device::cuda::CUDA.device_count())).is_err());
}

/// TPU reports available exactly when it has devices, and one past the last is rejected.
#[test]
fn tpu_availability_matches_the_device_count() {
    let tpu: &dyn DeviceBackend = crate::device::tpu::TPU;
    assert_eq!(tpu.is_available(), tpu.device_count() > 0);
    let missing = allocator_for(Device::Tpu(tpu.device_count())).err();
    assert!(missing.is_some_and(|e| e.starts_with("TPU device")));
}
