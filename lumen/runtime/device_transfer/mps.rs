use crate::graph::TensorType;
use crate::{Device, Tensor, TensorOptions};

pub(super) static TRANSFER: crate::device::mps::Mps = crate::device::mps::Mps;

impl super::DeviceTransfer for crate::device::mps::Mps {
    fn copy_d2d(&self, dst: &Tensor, src: &Tensor) {
        crate::runtime::kernel::mps::copy(dst, src).unwrap_or_else(|e| panic!("copy_d2d: {e}"));
    }

    fn copy_d2h(&self, dst: &Tensor, src: &Tensor) {
        // MPS memory is host-visible, so reading it back is a plain memcpy.
        unsafe { std::ptr::copy_nonoverlapping(src.data_ptr(), dst.data_ptr(), dst.nbytes()) }
    }

    fn copy_h2d(&self, dst: &Tensor, src: &Tensor) {
        let options = TensorOptions::new()
            .dtype(src.dtype())
            .device(Device::Mps(0));

        let staging = unsafe { Tensor::empty(src.shape(), options) };

        unsafe { std::ptr::copy_nonoverlapping(src.data_ptr(), staging.data_ptr(), src.nbytes()) };

        let ty = TensorType::new(dst.dtype(), dst.shape());
        let (from, to) = (staging.data_ptr().cast_const(), dst.data_ptr());

        crate::codegen::dynamic_slice::mps::copy(
            from,
            to,
            &ty,
            vec![staging, dst.clone()],
            "copy_h2d",
        )
        .unwrap_or_else(|e| panic!("copy_h2d: {e}"));
    }
}
