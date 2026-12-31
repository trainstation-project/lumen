use crate::graph::{Graph, Node};
use crate::graph_compiler::device::Cpu;

impl super::HorizontallyFuses for Cpu {
    const GROUPING: super::Grouping = super::Grouping::Shape;
    const BUFFERS: usize = 0;

    fn candidate(_: &Graph, _: &Node) -> bool {
        false
    }
}
