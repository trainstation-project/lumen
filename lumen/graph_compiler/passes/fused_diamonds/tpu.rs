use crate::codegen::devices::tpu::Tpu;
use crate::graph::{Graph, Node};

impl super::FusedRows for Tpu {
    fn fusible(graph: &Graph, node: &Node) -> bool {
        crate::codegen::row::tpu::fusible(graph, node)
    }

    fn fits(body: &Graph) -> bool {
        crate::codegen::row::tpu::fits(body)
    }
}
