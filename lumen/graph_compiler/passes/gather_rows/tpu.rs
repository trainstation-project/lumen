use crate::codegen::devices::tpu::Tpu;
use crate::graph::Graph;

impl super::GathersRows for Tpu {
    fn rewrite(graph: &Graph) -> Graph {
        super::gather_rows(graph, crate::codegen::row::tpu::fits)
    }
}
