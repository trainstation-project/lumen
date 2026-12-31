use crate::graph::Graph;
use crate::graph_compiler::device::Cpu;

impl super::GathersRows for Cpu {
    fn rewrite(_: &mut Graph) {}
}
