use crate::Tensor;

pub(super) static TRANSFER: crate::device::cpu::Cpu = crate::device::cpu::Cpu;

impl super::DeviceTransfer for crate::device::cpu::Cpu {
    fn copy_d2d(&self, dst: &Tensor, src: &Tensor) {
        unsafe { std::ptr::copy_nonoverlapping(src.data_ptr(), dst.data_ptr(), dst.nbytes()) }
    }

    fn copy_d2h(&self, dst: &Tensor, src: &Tensor) {
        self.copy_d2d(dst, src);
    }

    fn copy_h2d(&self, dst: &Tensor, src: &Tensor) {
        self.copy_d2d(dst, src);
    }
}
