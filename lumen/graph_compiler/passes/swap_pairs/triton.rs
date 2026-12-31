use crate::codegen::devices::triton::Triton;
use crate::graph_compiler::passes::IdentityPass;

impl IdentityPass<super::SwapPairs> for Triton {
    fn rewrite(graph: &mut crate::graph::Graph) {
        if let Some(rewritten) = super::swapped(graph) {
            *graph = rewritten;
        }
    }
}
