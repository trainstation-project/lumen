//! TPU device-to-host copy tests, run only with the TPU runtime linked.

use std::sync::Arc;

use crate::allocator::tpu::buffer::Buffer;
use crate::allocator::{ALIGNMENT, DataPtr};
use crate::device::tpu::tests::ONE_AT_A_TIME;
use crate::runtime::event::Event as _;
use crate::{DType, Device, Tensor, TensorOptions};

/// Holds the TPU for one test at a time.
fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

/// `nbytes` at byte `offset` of `buffer`, waited for.
fn read_now(buffer: &Buffer, offset: usize, nbytes: usize) -> Result<Vec<u8>, String> {
    let (event, tiles) = super::read(0, buffer, offset, nbytes)?;
    event.synchronize()?;
    Ok(tiles.bytes().to_vec())
}

/// `nbytes` at byte `offset` of `data`'s buffer.
fn read(data: &DataPtr, offset: usize, nbytes: usize) -> Vec<u8> {
    read_now(data.buffer().unwrap(), offset, nbytes).unwrap()
}

#[test]
fn allocations_read_back_at_their_offsets() {
    let _one = one_at_a_time();
    let allocator = Device::Tpu(0).allocator().unwrap();
    let a = Arc::clone(&allocator).allocate(4096, ALIGNMENT);
    let b = allocator.allocate(300, ALIGNMENT);
    let whole = read(&a, 0, 4096);
    assert_eq!(read(&a, 0, 4096), whole);
    assert_eq!(read(&a, 100, 200), whole[100..300]);
    assert_eq!(read(&b, 0, 300).len(), 300);
}

#[test]
fn reads_past_the_buffer_fail() {
    let _one = one_at_a_time();
    let a = Device::Tpu(0).allocator().unwrap().allocate(256, ALIGNMENT);
    assert!(read_now(a.buffer().unwrap(), 4 << 30, 16).is_err());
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
    let data = t.storage();
    let raw = read_now(data.buffer().unwrap(), 0, layout.bytes()).unwrap();
    let mut untiled = vec![0u8; 64 * 3 * 4];
    layout.untile(&raw, &mut untiled);

    let bytes: Vec<u8> = host
        .to_vec::<f32>()
        .iter()
        .flat_map(|x| x.to_ne_bytes())
        .collect();

    assert_eq!(bytes, untiled);
}
