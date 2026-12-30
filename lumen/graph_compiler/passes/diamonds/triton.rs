use crate::codegen::devices::triton::*;
use crate::graph::{Graph, Node};

impl super::NormalizationRows for Triton {
    const PARTIALS: super::Partials = crate::codegen::row::triton::ROW_PARTIALS;

    fn fusible(graph: &Graph, node: &Node) -> bool {
        crate::codegen::fusion::triton::fusible(graph, node)
    }
}
