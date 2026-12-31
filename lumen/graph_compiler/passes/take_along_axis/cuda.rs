use crate::graph::Graph;
use crate::graph_compiler::device::Cuda;
use crate::graph_compiler::passes::IdentityPass;

impl IdentityPass<super::TakeAlongAxis> for Cuda {
    fn rewrite(graph: &mut Graph) {
        super::rewrite(graph);
    }
}
