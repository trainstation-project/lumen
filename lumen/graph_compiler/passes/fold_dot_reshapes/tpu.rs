use crate::graph::Graph;
use crate::graph_compiler::device::Tpu;
use crate::graph_compiler::passes::IdentityPass;

impl IdentityPass<super::FoldDotReshapes> for Tpu {
    fn rewrite(graph: &mut Graph) {
        super::rewrite(graph);
    }
}
