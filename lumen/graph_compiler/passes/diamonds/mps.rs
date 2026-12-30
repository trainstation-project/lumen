use crate::codegen::devices::mps::*;
use crate::graph::{Graph, Node};

impl super::NormalizationRows for Mps {
    const PARTIALS: super::Partials = crate::codegen::row::mps::ROW_PARTIALS;

    fn fusible(graph: &Graph, node: &Node) -> bool {
        crate::codegen::fusion::mps::fusible(graph, node)
    }
}
