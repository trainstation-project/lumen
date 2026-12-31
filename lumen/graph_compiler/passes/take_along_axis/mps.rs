use crate::graph::Graph;
use crate::graph_compiler::device::Mps;
use crate::graph_compiler::passes::IdentityPass;

impl IdentityPass<super::TakeAlongAxis> for Mps {
    fn rewrite(graph: &mut Graph) {
        super::rewrite(graph);
    }
}
