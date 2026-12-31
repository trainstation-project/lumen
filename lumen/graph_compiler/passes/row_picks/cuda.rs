use crate::graph::Graph;
use crate::graph_compiler::device::Cuda;

impl super::PicksRows for Cuda {
    fn rewrite(_: &mut Graph) {}
}
