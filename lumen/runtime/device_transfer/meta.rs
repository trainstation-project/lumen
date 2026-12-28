use crate::Tensor;

impl super::DeviceTransfer for crate::device::meta::Meta {
    fn copy_d2d(&self, _dst: &Tensor, _src: &Tensor) {
        unreachable!("meta tensors cannot be copied")
    }

    fn copy_d2h(&self, _dst: &Tensor, _src: &Tensor) {
        unreachable!("meta tensors cannot be copied")
    }

    fn copy_h2d(&self, _dst: &Tensor, _src: &Tensor) {
        unreachable!("meta tensors cannot be copied")
    }
}
