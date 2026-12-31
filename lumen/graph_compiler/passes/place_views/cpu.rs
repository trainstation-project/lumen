use crate::graph::Primitive;
use crate::graph_compiler::device::Cpu;

impl super::StridedOperands for Cpu {
    fn reads_strided(
        _: &Primitive,
        _: [&crate::graph::TensorType; 2],
        _: usize,
        _: &[usize],
    ) -> bool {
        false
    }
}
