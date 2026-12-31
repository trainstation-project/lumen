use crate::graph::{Node, Primitive};
use crate::graph_compiler::device::{DeviceModule, Tpu};

impl super::Rechecks for DeviceModule<'_, Tpu> {
    /// Only an elementwise fusion's first output can be written into a window.
    fn written(&self, concat: &Node, k: usize, producer: &Node, index: usize) -> bool {
        let first = match &producer.primitive {
            Primitive::Fusion { name, .. } => {
                name != crate::codegen::fusion::ELEMENTWISE || index == 0
            }
            _ => true,
        };

        first
            && crate::graph_compiler::passes::place_concats::tpu::slot_writes(
                &self.graph,
                concat,
                k,
                producer,
            )
    }
}
