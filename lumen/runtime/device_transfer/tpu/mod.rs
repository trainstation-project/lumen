use std::ffi::c_void;
use std::ptr::NonNull;

use super::pending::Pending;
use crate::Tensor;
use crate::allocator::tpu::buffer::Buffer;
use crate::codegen::devices::tpu::Tpu;
use crate::device::Device;
use crate::device::tpu::error;
use crate::device::tpu::layout::row;
use crate::device::tpu::layout::{Layout, alignment};
use crate::graph::TensorType;
use crate::runtime::event::tpu::TpuEvent;
use crate::runtime::kernel::Launch as _;
use crate::runtime::kernel::tpu::{TpuLaunch, operand};
use crate::runtime::stream::tpu::flush;

impl super::DeviceTransfer for crate::device::tpu::Tpu {
    fn copy_d2d(&self, dst: &Tensor, src: &Tensor) {
        if dst.numel() > 0 {
            let Device::Tpu(index) = dst.device() else {
                unreachable!("the TPU copy kernel runs on TPU tensors")
            };

            let rows = layout(dst).bytes().div_ceil(row());

            let launched = TpuLaunch {
                device: index,
                module: "lumen.runtime.device_transfer.tpu",
                kernel: "copy_d2d",
                spec: format!("\"device_rows\": {rows}"),
                operands: &[operand(src, 0), operand(dst, 0)],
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
    }

    fn d2h(&self, dst: &Tensor, src: &Tensor) -> Option<Pending> {
        let Device::Tpu(index) = src.device() else {
            unreachable!("the TPU copy kernel runs on TPU tensors")
        };

        let (buffer, offset) = operand(src, 0)?;

        flush(index)
            .unwrap_or_else(|e| panic!("running tpu:{index}'s launches before a copy failed: {e}"));

        let layout = layout(src);

        let (event, tiles) = read(index, &buffer, offset, layout.bytes())
            .unwrap_or_else(|e| panic!("copying from tpu:{index} failed: {e}"));

        let to = dst.clone();
        let copy = Pending::new(dst, Box::new(event), vec![src.clone(), dst.clone()]);

        Some(copy.then(move || {
            let to = unsafe { std::slice::from_raw_parts_mut(to.data_ptr(), to.nbytes()) };
            layout.untile(tiles.bytes(), to);
        }))
    }

    fn h2d(&self, dst: &Tensor, src: &Tensor) {
        let nbytes = dst.nbytes();
        let bytes = unsafe { std::slice::from_raw_parts(src.data_ptr(), nbytes) };
        copy_tiled(dst, &layout(dst).tile(bytes));
    }
}

unsafe extern "C" {
    fn lumen_tpu_read(
        buffer: *mut c_void,
        size: usize,
        offset: usize,
        nbytes: usize,
        staging: *mut *mut c_void,
        at: *mut usize,
    ) -> *mut c_void;
    fn lumen_tpu_read_free(staging: *mut c_void);
}

struct Tiles {
    staging: *mut c_void,
    at: usize,
    nbytes: usize,
}

unsafe impl Send for Tiles {}

impl Tiles {
    /// The bytes read, once the read is done.
    fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.staging.cast::<u8>().add(self.at), self.nbytes) }
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        unsafe { lumen_tpu_read_free(self.staging) };
    }
}

fn read(
    index: usize,
    buffer: &Buffer,
    offset: usize,
    nbytes: usize,
) -> Result<(TpuEvent, Tiles), String> {
    let size = buffer.rows() * row();

    if offset.checked_add(nbytes).is_none_or(|end| end > size) {
        return Err(format!(
            "{nbytes} bytes at offset {offset} are outside their buffer's {size}"
        ));
    }

    let (mut staging, mut at) = (std::ptr::null_mut(), 0);
    let handle = buffer.lock();

    let ready =
        unsafe { lumen_tpu_read(handle.as_ptr(), size, offset, nbytes, &mut staging, &mut at) };

    let ready = NonNull::new(ready).ok_or_else(error)?;

    let tiles = Tiles {
        staging,
        at,
        nbytes,
    };

    Ok((TpuEvent::of(index, ready)?, tiles))
}

fn layout(t: &Tensor) -> Layout {
    Layout::new(t.dtype(), t.shape()).unwrap_or_else(|e| panic!("{e}"))
}

pub(crate) fn copy_h2d_all(
    index: usize,
    srcs: &[&Tensor],
    types: &[&TensorType],
    buffer: impl FnOnce(usize, usize) -> Tensor,
) -> Vec<Tensor> {
    if srcs.is_empty() {
        return Vec::new();
    }

    let mut at = Vec::with_capacity(srcs.len());
    let (mut end, mut most): (usize, usize) = (0, row());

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

    let mut host = vec![0u8; end.next_multiple_of(row())];

    for ((src, ty), &start) in srcs.iter().zip(types).zip(&at) {
        let layout = Layout::new(ty.dtype, &ty.shape).unwrap_or_else(|e| panic!("{e}"));
        let bytes = unsafe { std::slice::from_raw_parts(src.data_ptr(), src.nbytes()) };
        let tiled = layout.tile(bytes);
        host[start..start + tiled.len()].copy_from_slice(&tiled);
    }

    let buffer = buffer(host.len(), most);
    debug_assert_eq!(buffer.device(), Device::Tpu(index));
    copy_tiled(&buffer, &host);

    types
        .iter()
        .zip(&at)
        .map(|(ty, &start)| buffer.view_bytes(start, ty.dtype, &ty.shape))
        .collect()
}

fn copy_tiled(dst: &Tensor, host: &[u8]) {
    let Device::Tpu(index) = dst.device() else {
        unreachable!("the TPU copy kernel runs on TPU tensors")
    };

    let nbytes = host.len();
    debug_assert!(host.len().is_multiple_of(row()));

    let launched = TpuLaunch {
        device: index,
        module: "lumen.runtime.device_transfer.tpu",
        kernel: "copy_h2d",
        spec: String::new(),
        operands: &[operand(dst, 0)],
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

#[cfg(test)]
mod tests;
