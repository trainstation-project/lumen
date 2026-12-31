//! MPS merges inside `passes::fusion::mps` because its by-value scalar set converges there.

use crate::codegen::devices::mps::{Kernel, request};
use crate::graph::{Graph, Node, Primitive};
use crate::graph_compiler::device::Mps;
use crate::graph_compiler::elementwise;
use crate::graph_compiler::passes::attention_backward as attention_bwd;
use crate::graph_compiler::passes::attention_forward as attention;

pub(crate) const HORIZONTAL_BUFFERS: usize = 30;

pub(crate) fn horizontal_candidate(graph: &Graph, node: &Node) -> bool {
    match &node.primitive {
        Primitive::Fusion { name, .. } if name == crate::graph::UPDATES => false,
        Primitive::Fusion { body, .. } => {
            let reduces = body.nodes().iter().any(|n| {
                matches!(
                    n.primitive,
                    Primitive::ReduceSum { .. } | Primitive::ReduceMax { .. }
                )
            });

            !reduces
                && attention::of_body(body).is_none()
                && attention_bwd::backward_of_body(body).is_none()
                && crate::codegen::kinds::gemm_dot(body).is_none()
        }
        p => elementwise(p) && crate::codegen::fusion::mps::fusible(graph, node),
    }
}

impl super::HorizontallyFuses for Mps {
    const GROUPING: super::Grouping = super::Grouping::Tiling;
    const BUFFERS: usize = HORIZONTAL_BUFFERS;
    const SCALARS: bool = true;

    fn candidate(graph: &Graph, node: &Node) -> bool {
        horizontal_candidate(graph, node)
    }

    /// Codegen reads by-value inputs off the plan.
    fn kernel(_: &Graph, _: &[bool]) -> String {
        request(Kernel::Fusion)
    }
}
