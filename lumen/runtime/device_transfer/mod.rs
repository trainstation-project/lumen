mod cpu;
#[cfg(lumen_cuda_linked)]
mod cuda;
#[cfg(lumen_mps_linked)]
mod mps;
mod meta;
pub(crate) mod pending;
#[cfg(lumen_tpu_linked)]
pub(crate) mod tpu;

use crate::Tensor;
use crate::device::Device;

pub trait DeviceTransfer: Sync {
    fn copy_d2d(&self, dst: &Tensor, src: &Tensor);
    fn d2h(&self, dst: &Tensor, src: &Tensor) {
        self.copy_d2d(dst, src);
    }
    fn h2d(&self, dst: &Tensor, src: &Tensor) {
        self.copy_d2d(dst, src);
    }

    fn copy_h2d(&self, dst: &Tensor, src: &Tensor) {
        check(dst, src, src);

        if dst.numel() == 0 {
            return;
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
        src.wait_();
        self.d2h(dst, src);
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
