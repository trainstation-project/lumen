use crate::graph::Node;
use crate::graph_compiler::device::{Cpu, DeviceModule};

impl super::Rechecks for DeviceModule<'_, Cpu> {
    fn written(&self, _: &Node, _: usize, _: &Node, _: usize) -> bool {
        false
    }
}
