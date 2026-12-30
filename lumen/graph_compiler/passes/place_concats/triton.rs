use crate::codegen::fusion::triton::fusible;
use crate::graph::{Graph, Node, Primitive};
use crate::graph_compiler::device::{DeviceModule, Triton};

/// Reshapes and view slices alias their operand instead of writing fresh memory.
fn slot_writes(graph: &Graph, producer: &Node) -> bool {
    let copies = matches!(
        producer.primitive,
        Primitive::Transpose { .. }
            | Primitive::BroadcastInDim { .. }
            | Primitive::Slice { view: false, .. }
    );

    let kernel = fusible(graph, producer)
        && (crate::graph_compiler::elementwise(&producer.primitive) || copies);

    kernel || matches!(producer.primitive, Primitive::DotGeneral { .. })
}

impl super::Slots for DeviceModule<'_, Triton> {
    fn writes(&self, _: &Node, _: usize, producer: &Node, _: usize) -> bool {
        slot_writes(&self.graph, producer)
    }
}

impl super::Rechecks for DeviceModule<'_, Triton> {
    fn written(&self, _: &Node, _: usize, producer: &Node, _: usize) -> bool {
        match &producer.primitive {
            Primitive::Fusion { name, .. } => name == crate::codegen::fusion::ELEMENTWISE,
            _ => slot_writes(&self.graph, producer),
        }
    }
}
