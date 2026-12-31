use crate::graph::Graph;
use crate::graph_compiler::device::Cpu;
use crate::graph_compiler::passes::IdentityPass;

impl IdentityPass<super::TakeAlongAxis> for Cpu {
    fn rewrite(graph: &mut Graph) {
        super::rewrite(graph);
    }
}
