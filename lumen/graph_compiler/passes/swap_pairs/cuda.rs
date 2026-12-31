use crate::graph_compiler::device::Cuda;
use crate::graph_compiler::passes::IdentityPass;

impl IdentityPass<super::SwapPairs> for Cuda {
    fn rewrite(graph: &mut crate::graph::Graph) {
        if let Some(rewritten) = super::swapped(graph) {
            *graph = rewritten;
        }
    }
}
