use crate::graph::Primitive;
use crate::graph_compiler::device::Cpu;

impl super::DotLayouts for Cpu {
    fn readable(_: &Primitive, _: [&crate::graph::TensorType; 2], _: usize) -> bool {
        true
    }
}
