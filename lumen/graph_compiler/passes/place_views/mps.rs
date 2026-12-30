use crate::codegen::devices::mps::Mps;
use crate::graph::Primitive;

impl super::StridedOperands for Mps {
    fn reads_strided(
        dot: &Primitive,
        operands: [&crate::graph::TensorType; 2],
        k: usize,
        strides: &[usize],
    ) -> bool {
        crate::codegen::dot_general::mps::reads_strided(dot, operands, k, strides)
    }
}
