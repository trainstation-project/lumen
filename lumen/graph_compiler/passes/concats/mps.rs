use crate::graph::Node;
use crate::graph_compiler::device::{DeviceModule, Mps};

impl super::Rechecks for DeviceModule<'_, Mps> {
    fn written(&self, concat: &Node, k: usize, producer: &Node, index: usize) -> bool {
        crate::graph_compiler::passes::place_concats::mps::slot_writes(
            self, concat, k, producer, index, false,
        )
    }
}
