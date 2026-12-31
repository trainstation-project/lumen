use crate::codegen::devices::mps::Mps;
use crate::graph::Primitive;

impl super::DotLayouts for Mps {
    fn readable(dot: &Primitive, operands: [&crate::graph::TensorType; 2], k: usize) -> bool {
        let strides = crate::tensor::contiguous_strides(&operands[k].shape);
        crate::codegen::dot_general::mps::reads_strided(dot, operands, k, &strides)
    }
}
