use crate::codegen::devices::tpu::Tpu;
use crate::codegen::devices::tpu::cost::{fetches, prologue_saves};
use crate::graph_compiler::device::DeviceModule;

impl super::FusesDots for Tpu {
    fn lanes() -> usize {
        crate::device::tpu::layout::lanes()
    }

    fn slot_writes(
        graph: &crate::graph::Graph,
        concat: &crate::graph::Node,
        k: usize,
        producer: &crate::graph::Node,
    ) -> bool {
        crate::graph_compiler::passes::place_concats::tpu::slot_writes(graph, concat, k, producer)
    }

    fn cast_in_prologue(
        operand: &crate::graph::TensorType,
        stored: crate::DType,
        reads: &[(
            &crate::graph::Primitive,
            [&crate::graph::TensorType; 2],
            usize,
        )],
    ) -> bool {
        let fetched: Vec<usize> = reads
            .iter()
            .map(|&(dot, operands, k)| fetches(dot, operands, k))
            .collect();

        prologue_saves(operand, stored, &fetched) > 0.0
    }

    fn apply(m: &mut DeviceModule<'_, Self>) -> Result<(), String> {
        super::apply(m)
    }
}
