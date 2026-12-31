use crate::graph_compiler::device::Tpu;
use crate::graph_compiler::passes::IdentityPass;

impl IdentityPass<super::SwapPairs> for Tpu {
    fn rewrite(graph: &mut crate::graph::Graph) {
        if let Some(rewritten) = super::swapped(graph) {
            *graph = rewritten;
        }
    }
}
