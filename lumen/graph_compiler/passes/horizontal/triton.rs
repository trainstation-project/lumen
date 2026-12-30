use crate::codegen::kinds::{gemm_dot, reduction_root};
use crate::graph::{Graph, Node, Primitive};
use crate::graph_compiler::device::Triton;

const HORIZONTAL_BUFFERS: usize = 64;

/// A lone non-elementwise op (fill, iota, etc.) runs as its own step.
fn horizontal_candidate(_: &Graph, node: &Node) -> bool {
    let Primitive::Fusion { name, body, .. } = &node.primitive else {
        return false;
    };

    let alone = match body.nodes() {
        [n] => !crate::graph_compiler::elementwise(&n.primitive),
        _ => false,
    };

    name == crate::codegen::fusion::ELEMENTWISE
        && !alone
        && reduction_root(body).is_none()
        && gemm_dot(body).is_none()
}

impl super::HorizontallyFuses for Triton {
    const GROUPING: super::Grouping = super::Grouping::Tiling;
    const BUFFERS: usize = HORIZONTAL_BUFFERS;

    fn candidate(graph: &Graph, node: &Node) -> bool {
        horizontal_candidate(graph, node)
    }
}
