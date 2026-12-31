use crate::graph::Graph;
use crate::graph_compiler::device::Triton;
use crate::graph_compiler::passes::IdentityPass;

impl IdentityPass<super::TakeAlongAxis> for Triton {
    fn rewrite(graph: &mut Graph) {
        super::rewrite(graph);
    }
}
