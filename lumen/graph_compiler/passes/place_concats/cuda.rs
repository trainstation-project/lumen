use crate::graph::Node;
use crate::graph_compiler::device::{Cuda, DeviceModule};

impl super::Slots for DeviceModule<'_, Cuda> {
    fn writes(&self, _: &Node, _: usize, _: &Node, _: usize) -> bool {
        false
    }
}

impl super::Rechecks for DeviceModule<'_, Cuda> {
    fn written(&self, _: &Node, _: usize, _: &Node, _: usize) -> bool {
        false
    }
}
