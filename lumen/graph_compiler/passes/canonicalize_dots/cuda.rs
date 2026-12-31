use crate::graph::Primitive;
use crate::graph_compiler::device::Cuda;

impl super::DotLayouts for Cuda {
    fn readable(_: &Primitive, _: [&crate::graph::TensorType; 2], _: usize) -> bool {
        true
    }
}
