use crate::device::tpu::layout::lanes;
use crate::graph::{Graph, Node, Primitive};
use crate::graph_compiler::device::{DeviceModule, Tpu};

pub(crate) fn slot_writes(graph: &Graph, concat: &Node, k: usize, producer: &Node) -> bool {
    let Primitive::Concatenate { dimension, .. } = concat.primitive else {
        return false;
    };

    let writes = match &producer.primitive {
        Primitive::DotGeneral { .. } | Primitive::Full { .. } => true,
        Primitive::Fusion { name, .. } => {
            name == crate::codegen::fusion::DOT_GENERAL
                || name == crate::codegen::fusion::ELEMENTWISE
        }
        Primitive::BroadcastInDim {
            broadcast_dimensions,
            ..
        } => broadcast_dimensions.is_empty(),
        p => crate::graph_compiler::elementwise(p),
    };

    dimension + 1 == graph.type_of(concat.output).shape.len()
        && graph.type_of(concat.inputs[k]).shape[dimension].is_multiple_of(lanes())
        && writes
}

impl super::Slots for DeviceModule<'_, Tpu> {
    fn writes(
        &self,
        concat: &crate::graph::Node,
        k: usize,
        producer: &crate::graph::Node,
        _: usize,
    ) -> bool {
        crate::graph_compiler::passes::place_concats::tpu::slot_writes(
            &self.graph,
            concat,
            k,
            producer,
        )
    }

    /// On TPU's tiled layout, fusion would copy a concatenation anyway.
    fn worth(&self, _: &crate::graph::Node, _: usize, _: &crate::graph::Node, _: usize) -> bool {
        true
    }
}

impl super::Rechecks for DeviceModule<'_, Tpu> {
    /// Only an elementwise fusion's first output can be written into a window.
    fn written(
        &self,
        concat: &crate::graph::Node,
        k: usize,
        producer: &crate::graph::Node,
        index: usize,
    ) -> bool {
        let first = match &producer.primitive {
            Primitive::Fusion { name, .. } => {
                name != crate::codegen::fusion::ELEMENTWISE || index == 0
            }
            _ => true,
        };

        first && slot_writes(&self.graph, concat, k, producer)
    }
}
