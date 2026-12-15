//! TPU host/device copies; device memory holds tensors in the TPU tiled layout.

#[cfg(test)]
mod tests;

use std::ptr::NonNull;

use crate::allocator::tpu::ROW;
use crate::codegen::devices::tpu::Tpu;
use crate::device::Device;
use crate::device::tpu::error;
use crate::device::tpu::layout::{Layout, alignment};
use crate::graph::TensorType;
use crate::runtime::kernel::Launch as _;
use crate::runtime::kernel::tpu::TpuLaunch;
use crate::runtime::stream::tpu::flush;
use crate::{DType, Tensor, TensorOptions};

unsafe extern "C" {
    fn lumen_tpu_read(
        buffer: *mut std::ffi::c_void,
        size: usize,
        offset: usize,
        dst: *mut std::ffi::c_void,
        nbytes: usize,
    ) -> i32;
}

/// The TPU tiled layout of `t`'s dtype and shape.
fn layout(t: &Tensor) -> Layout {
    Layout::new(t.dtype(), t.shape()).unwrap_or_else(|e| panic!("{e}"))
}

/// Tiles host tensor `src` and launches a DMA kernel writing it into TPU tensor `dst`.
pub(super) fn copy_h2d(dst: &Tensor, src: &Tensor) {
    let nbytes = dst.nbytes();
    let bytes = unsafe { std::slice::from_raw_parts(src.data_ptr(), nbytes) };
    copy_tiled(dst, &layout(dst).tile(bytes));
}

/// Host tensors `srcs` (contiguous) sent to TPU `index` in one DMA: each tiled at its own type `types[k]`, back to
/// back at its alignment in one buffer, returned as views of it.
pub(super) fn copy_h2d_all(index: usize, srcs: &[&Tensor], types: &[&TensorType]) -> Vec<Tensor> {
    if srcs.is_empty() {
        return Vec::new();
    }

    let mut at = Vec::with_capacity(srcs.len());
    let (mut end, mut most): (usize, usize) = (0, ROW);

    for ty in types {
        let align = alignment(ty.dtype, &ty.shape);
        let start = end.next_multiple_of(align);
        at.push(start);
        end = start
            + Layout::new(ty.dtype, &ty.shape)
                .unwrap_or_else(|e| panic!("{e}"))
                .bytes();
        most = most.max(align);
    }

    let mut host = vec![0u8; end.next_multiple_of(ROW)];

    for ((src, ty), &start) in srcs.iter().zip(types).zip(&at) {
        let layout = Layout::new(ty.dtype, &ty.shape).unwrap_or_else(|e| panic!("{e}"));
        let bytes = unsafe { std::slice::from_raw_parts(src.data_ptr(), src.nbytes()) };
        let tiled = layout.tile(bytes);
        host[start..start + tiled.len()].copy_from_slice(&tiled);
    }

    let options = TensorOptions::new()
        .dtype(DType::U8)
        .device(Device::Tpu(index));
    let buffer = unsafe { Tensor::empty_aligned(&[host.len()], options, most) };
    copy_tiled(&buffer, &host);

    types
        .iter()
        .zip(&at)
        .map(|(ty, &start)| buffer.view_bytes(start, ty.dtype, &ty.shape))
        .collect()
}

/// Launches a DMA kernel writing host rows `host` (already in `dst`'s tiled layout) into TPU tensor `dst`.
fn copy_tiled(dst: &Tensor, host: &[u8]) {
    let Device::Tpu(index) = dst.device() else {
        unreachable!("the TPU copy kernel runs on TPU tensors")
    };

    let nbytes = host.len();
    debug_assert!(host.len().is_multiple_of(ROW));

    let launched = TpuLaunch {
        device: index,
        module: "lumen.runtime.device_transfer.tpu",
        kernel: "copy_h2d",
        spec: String::new(),
        rows: &[dst.data_ptr().cast_const()],
        written: &[0],
        scalars: &[],
        prefetch: None,
        host,
        sparse: None,
        lowered: None,
        carry_in: None,
        carry_out: None,
    };

    Tpu::launch(launched)
        .unwrap_or_else(|e| panic!("copying {nbytes} bytes to tpu:{index} failed: {e}"));
}

/// Launches a DMA kernel copying TPU tensor `src`'s tiles into TPU tensor `dst` on the same device: batched with the
/// device's other launches, so nothing waits for it.
pub(super) fn copy_d2d(dst: &Tensor, src: &Tensor) {
    let Device::Tpu(index) = dst.device() else {
        unreachable!("the TPU copy kernel runs on TPU tensors")
    };

    let rows = layout(dst).bytes().div_ceil(ROW);

    let launched = TpuLaunch {
        device: index,
        module: "lumen.runtime.device_transfer.tpu",
        kernel: "copy_d2d",
        spec: format!("\"device_rows\": {rows}"),
        rows: &[src.data_ptr().cast_const(), dst.data_ptr().cast_const()],
        written: &[1],
        scalars: &[],
        prefetch: None,
        host: &[],
        sparse: None,
        lowered: None,
        carry_in: None,
        carry_out: None,
    };

    Tpu::launch(launched)
        .unwrap_or_else(|e| panic!("copying {rows} rows on tpu:{index} failed: {e}"));
}

/// Runs `src`'s device's pending launches, reads its tiles back and untiles them into host tensor `dst`.
pub(super) fn copy_d2h(dst: &Tensor, src: &Tensor) {
    let Device::Tpu(index) = src.device() else {
        unreachable!("the TPU copy kernel runs on TPU tensors")
    };

    let nbytes = dst.nbytes();

    // A null pointer is an empty tensor with nothing to copy.
    let Some(ptr) = NonNull::new(src.data_ptr()) else {
        return;
    };

    flush(index)
        .unwrap_or_else(|e| panic!("running tpu:{index}'s launches before a copy failed: {e}"));

    let layout = layout(src);
    let mut memory = vec![0u8; layout.bytes()];

    copy_to_host(index, ptr, &mut memory)
        .unwrap_or_else(|e| panic!("copying {nbytes} bytes from tpu:{index} failed: {e}"));

    let dst = unsafe { std::slice::from_raw_parts_mut(dst.data_ptr(), nbytes) };
    layout.untile(&memory, dst);
}

/// Copies `dst.len()` bytes at `ptr` on TPU `index` into `dst`.
fn copy_to_host(index: usize, ptr: NonNull<u8>, dst: &mut [u8]) -> Result<(), String> {
    let (buffer, offset) = crate::device::tpu::Tpu::allocator_of(index).find(ptr.as_ptr())?;
    let size = buffer.rows() * ROW;

    if offset.checked_add(dst.len()).is_none_or(|end| end > size) {
        return Err(format!(
            "{} bytes at offset {offset} are outside their buffer's {size} on tpu:{index}",
            dst.len()
        ));
    }

    // Held across the read: a run swaps the buffer's handle.
    let handle = buffer.lock();

    let failed = unsafe {
        lumen_tpu_read(
            handle.as_ptr(),
            size,
            offset,
            dst.as_mut_ptr().cast(),
            dst.len(),
        )
    };

    match failed {
        0 => Ok(()),
        _ => Err(error()),
    }
}
