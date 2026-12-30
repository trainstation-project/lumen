use crate::codegen::devices::mps::Kernel;
use crate::codegen::fusion::mps::writes_views;
use crate::graph::{Node, Primitive};
use crate::graph_compiler::device::{DeviceModule, Mps};

fn pending(producer: &Node) -> Option<Kernel> {
    match &producer.primitive {
        Primitive::Fusion { name, .. } => Kernel::of(name),
        _ => None,
    }
}

fn slot_writes(
    m: &DeviceModule<'_, Mps>,
    concat: &Node,
    k: usize,
    producer: &Node,
    index: usize,
    before_fusion: bool,
) -> bool {
    match (pending(producer), &producer.primitive) {
        (Some(Kernel::AttentionBackward), Primitive::Fusion { body, .. }) => {
            let atomic = body.outputs().len() == 3 && index == 2;
            let at = m.graph.concat_operand_view(concat, k);
            let views = std::collections::HashMap::from([(index, (at.offset, at.strides))]);
            !atomic
                && crate::graph_compiler::passes::attention::backward_of_body_into(body, views)
                    .is_some()
        }
        (Some(Kernel::Fusion), Primitive::Fusion { body, .. }) => writes_views(body),
        (None, p) if before_fusion => {
            let layout = matches!(
                p,
                Primitive::Reshape { .. }
                    | Primitive::Transpose { .. }
                    | Primitive::BroadcastInDim { .. }
                    | Primitive::Slice { .. }
            );

            crate::codegen::fusion::mps::fusible(&m.graph, producer)
                && (layout || crate::graph_compiler::elementwise(p))
        }
        _ => false,
    }
}

impl super::Slots for DeviceModule<'_, Mps> {
    fn writes(&self, concat: &Node, k: usize, producer: &Node, index: usize) -> bool {
        slot_writes(self, concat, k, producer, index, true)
    }
}

impl super::Rechecks for DeviceModule<'_, Mps> {
    fn written(&self, concat: &Node, k: usize, producer: &Node, index: usize) -> bool {
        slot_writes(self, concat, k, producer, index, false)
    }
}
