use crate::codegen::devices::triton::Triton;
use crate::graph::Primitive;

impl super::StridedOperands for Triton {
    fn reads_strided(
        _: &Primitive,
        _: [&crate::graph::TensorType; 2],
        _: usize,
        _: &[usize],
    ) -> bool {
        true
    }
}
