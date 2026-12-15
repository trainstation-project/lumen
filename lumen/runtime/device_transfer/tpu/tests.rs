//! TPU device-to-host copy tests, run only with the TPU runtime linked.

use std::ptr::NonNull;
use std::sync::Arc;

use super::copy_to_host;
use crate::allocator::ALIGNMENT;
use crate::device::tpu::ONE_AT_A_TIME;
use crate::{DType, Device, Tensor, TensorOptions};

/// Holds the TPU for one test at a time.
fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

fn read(ptr: NonNull<u8>, nbytes: usize) -> Vec<u8> {
    let mut bytes = vec![0; nbytes];
    copy_to_host(0, ptr, &mut bytes).unwrap();
    bytes
}

#[test]
fn allocations_read_back_at_their_offsets() {
    let _one = one_at_a_time();
    let allocator = Device::Tpu(0).allocator().unwrap();
    let a = Arc::clone(&allocator).allocate(4096, ALIGNMENT);
    let b = allocator.allocate(300, ALIGNMENT);
    let (a, b) = (
        NonNull::new(a.as_ptr()).unwrap(),
        NonNull::new(b.as_ptr()).unwrap(),
    );
    let whole = read(a, 4096);
    assert_eq!(read(a, 4096), whole);
    let inside = NonNull::new(a.as_ptr().wrapping_add(100)).unwrap();
    assert_eq!(read(inside, 200), whole[100..300]);
    assert_eq!(read(b, 300).len(), 300);
}

#[test]
fn reads_past_the_region_fail() {
    let _one = one_at_a_time();
    let allocator = Device::Tpu(0).allocator().unwrap();
    let a = allocator.allocate(256, ALIGNMENT);
    let past = NonNull::new(a.as_ptr().wrapping_add(4 << 30)).unwrap();
    assert!(copy_to_host(0, past, &mut [0; 16]).is_err());
}

#[test]
fn a_tpu_tensor_copies_to_the_host() {
    let _one = one_at_a_time();

    let options = TensorOptions::new()
        .dtype(DType::F32)
        .device(Device::Tpu(0));

    let t = unsafe { Tensor::empty(&[64, 3], options) };
    let host = t.to(Device::Cpu(0));
    assert_eq!(host.shape(), &[64, 3]);

    // The copy is its raw device bytes untiled.
    let layout = crate::device::tpu::layout::Layout::new(DType::F32, &[64, 3]).unwrap();
    let ptr = NonNull::new(t.data_ptr()).unwrap();
    let mut untiled = vec![0u8; 64 * 3 * 4];
    layout.untile(&read(ptr, layout.bytes()), &mut untiled);

    let bytes: Vec<u8> = host
        .to_vec::<f32>()
        .iter()
        .flat_map(|x| x.to_ne_bytes())
        .collect();

    assert_eq!(bytes, untiled);
}
