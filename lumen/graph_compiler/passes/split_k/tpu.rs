use crate::graph::Graph;
use crate::graph_compiler::device::Tpu;

impl super::SplitsK for Tpu {
    fn rewrite(_: &mut Graph) {}
}
