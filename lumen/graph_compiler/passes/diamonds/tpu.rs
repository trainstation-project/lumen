use crate::codegen::devices::tpu::Tpu;

impl super::FusedRows for Tpu {
    fn fusible(graph: &crate::graph::Graph, node: &crate::graph::Node) -> bool {
        crate::codegen::row::tpu::fusible(graph, node)
    }

    fn fits(body: &crate::graph::Graph) -> bool {
        crate::codegen::row::tpu::fits(body)
    }
}
