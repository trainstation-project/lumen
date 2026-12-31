use crate::codegen::devices::triton::Triton;
use crate::graph::Primitive;

impl super::DotLayouts for Triton {
    fn readable(_: &Primitive, _: [&crate::graph::TensorType; 2], _: usize) -> bool {
        true
    }
}
