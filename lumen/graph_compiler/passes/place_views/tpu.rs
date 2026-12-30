use crate::codegen::devices::tpu::Tpu;
use crate::codegen::dot_general::tpu::slice_view;

impl super::StridedOperands for Tpu {
    /// TPU needs slice start offsets (`reads_slice`).
    fn reads_strided(
        _: &crate::graph::Primitive,
        _: [&crate::graph::TensorType; 2],
        _: usize,
        _: &[usize],
    ) -> bool {
        false
    }

    fn reads_slice(
        kernel: &str,
        _: &crate::graph::Primitive,
        operands: [&crate::graph::TensorType; 2],
        k: usize,
        strides: &[usize],
        starts: &[usize],
    ) -> bool {
        kernel == crate::codegen::fusion::DOT_GENERAL
            && slice_view(operands[k], strides, starts).is_some()
    }
}
