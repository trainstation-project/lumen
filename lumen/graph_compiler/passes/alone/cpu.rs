use crate::graph::{Graph, Node};
use crate::graph_compiler::device::{Cpu, DeviceModule};

impl super::Lone for DeviceModule<'_, Cpu> {
    fn alone(_: &Graph, _: &Node) -> bool {
        false
    }

    fn kernel(_: &Graph, _: &[bool]) -> String {
        String::new()
    }
}
