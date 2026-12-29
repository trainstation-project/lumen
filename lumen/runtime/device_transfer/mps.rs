use super::pending::Pending;
use crate::graph::TensorType;
use crate::{Device, Tensor, TensorOptions};

impl super::DeviceTransfer for crate::device::mps::Mps {
    fn copy_d2d(&self, dst: &Tensor, src: &Tensor) {
        crate::runtime::kernel::mps::copy(dst, src).unwrap_or_else(|e| panic!("copy_d2d: {e}"));
    }

    fn host_for(&self, src: &Tensor) -> Tensor {
        let shared = src.storage().allocator().clone();
        unsafe { Tensor::empty_with(src.shape(), src.dtype(), Device::Cpu(0), shared) }
    }

    fn d2h(&self, dst: &Tensor, src: &Tensor) -> Option<Pending> {
        let shared = std::sync::Arc::ptr_eq(dst.storage().allocator(), src.storage().allocator());
        let to = if shared {
            dst.clone()
        } else {
            self.host_for(src)
        };
        let ty = TensorType::new(src.dtype(), src.shape());
        let keep = vec![src.clone(), to.clone()];

        crate::codegen::dynamic_slice::mps::copy(
            src.data_ptr().cast_const(),
            to.data_ptr(),
            &ty,
            keep.clone(),
            "copy_d2h",
        )
        .unwrap_or_else(|e| panic!("copy_d2h: {e}"));

        let device = Device::Mps(0);
        device.check().unwrap_or_else(|e| panic!("copy_d2h: {e}"));
        let mut event = device
            .backend()
            .event(device.index(), false)
            .unwrap_or_else(|e| panic!("copy_d2h: {e}"));

        event.record().unwrap_or_else(|e| panic!("copy_d2h: {e}"));

        // Committed now, so it runs while the host does something else.
        crate::runtime::stream::mps::flush();
        let copy = Pending::new(dst, event, keep);

        Some(match shared {
            true => copy,
            false => {
                let dst = dst.clone();
                copy.then(move || unsafe {
                    std::ptr::copy_nonoverlapping(to.data_ptr(), dst.data_ptr(), dst.nbytes())
                })
            }
        })
    }

    fn h2d(&self, dst: &Tensor, src: &Tensor) {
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
