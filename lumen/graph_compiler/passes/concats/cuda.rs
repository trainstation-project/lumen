use crate::graph::{Node, Primitive};
use crate::graph_compiler::device::{Cuda, DeviceModule};

impl super::Rechecks for DeviceModule<'_, Cuda> {
    fn written(&self, _: &Node, _: usize, producer: &Node, _: usize) -> bool {
        match &producer.primitive {
            Primitive::Fusion { name, .. } => {
                name == crate::codegen::fusion::ELEMENTWISE
                    || name == crate::codegen::fusion::HORIZONTAL
            }
            _ => crate::graph_compiler::passes::place_concats::cuda::slot_writes(
                &self.graph,
                producer,
            ),
        }
    }
}
