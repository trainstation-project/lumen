use crate::codegen::devices::mps::Mps;
use crate::graph_compiler::passes::IdentityPass;

impl IdentityPass<super::SwapPairs> for Mps {
    fn rewrite(graph: &mut crate::graph::Graph) {
        if let Some(rewritten) = super::swapped(graph) {
            *graph = rewritten;
        }
    }
}
