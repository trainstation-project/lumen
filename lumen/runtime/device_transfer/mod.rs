mod cpu;
#[cfg(lumen_cuda_linked)]
mod cuda;
mod meta;
#[cfg(lumen_mps_linked)]
mod mps;
pub mod pending;
#[cfg(lumen_tpu_linked)]
pub(crate) mod tpu;

use crate::device::Device;
use crate::{Tensor, TensorOptions};

pub trait DeviceTransfer: Sync {
    fn copy_d2d(&self, dst: &Tensor, src: &Tensor);
    fn d2h(&self, dst: &Tensor, src: &Tensor) -> Option<pending::Pending> {
        self.copy_d2d(dst, src);
        None
    }

    fn h2d(&self, dst: &Tensor, src: &Tensor) {
        self.copy_d2d(dst, src);
    }

    /// An uninitialized host tensor of `src`'s shape, in memory the device can copy into by itself when it has such.
    fn host_for(&self, src: &Tensor) -> Tensor {
        let options = TensorOptions::new()
            .dtype(src.dtype())
            .device(Device::Cpu(0));

        unsafe { Tensor::empty(src.shape(), options) }
    }

    fn copy_h2d(&self, dst: &Tensor, src: &Tensor) {
        check(dst, src, src);

        if dst.numel() == 0 {
            return;
        }

        src.wait_();

        if dst.device() == Device::Cpu(0) {
            dst.wait_();
        }

        let _op = transfer("copy_h2d", dst, src, dst.device());
        self.h2d(dst, src);
    }

    fn copy_d2h(&self, dst: &Tensor, src: &Tensor) {
        check(dst, src, dst);

        if src.numel() == 0 {
            return;
        }

        let _op = transfer("copy_d2h", dst, src, src.device());
        dst.wait_();

        if let Some(copy) = self.d2h(dst, src) {
            pending::add(copy);
        }
    }
}

fn transfer(
    name: &'static str,
    dst: &Tensor,
    src: &Tensor,
    device: Device,
) -> Option<crate::profiler::RecordGuard> {
    if device == Device::Cpu(0) {
        return None;
    }

    let mut guard = crate::profiler::record_op(name, || vec![src.ty()]);
    guard.outputs(|| vec![dst.ty()]);
    Some(guard)
}

fn check(dst: &Tensor, src: &Tensor, host: &Tensor) {
    assert_eq!(
        host.device(),
        Device::Cpu(0),
        "the host side of a copy must be a CPU tensor"
    );

    assert_eq!(dst.dtype(), src.dtype(), "copy between dtypes");
    assert_eq!(dst.numel(), src.numel(), "copy between sizes");

    assert!(
        dst.is_contiguous() && src.is_contiguous(),
        "copy of a non-contiguous tensor"
    );

    assert!(!dst.shares_storage_with(src), "copy within one storage");
}
