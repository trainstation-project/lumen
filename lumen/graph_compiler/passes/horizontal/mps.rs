//! MPS's answers to the `horizontal_fusion` pass: which kernels it merges, grouped how, binding how many buffers.
//!
//! MPS merges inside its own fusion pass (`passes::fusion::mps`) rather than in the `HorizontalFusion` slot, because
//! its by-value scalar set is converged there: the rules live here with the other backends' all the same.

use crate::codegen::devices::mps::{Kernel, request};
use crate::graph::{Graph, Node, Primitive};
use crate::graph_compiler::device::Mps;
use crate::graph_compiler::elementwise;
use crate::graph_compiler::passes::attention;

/// Most buffers one horizontally fused kernel may bind.
pub(crate) const HORIZONTAL_BUFFERS: usize = 30;

/// Whether horizontal fusion may merge `node`: an elementwise node the fusion can fuse, or a fusion without
/// reductions, attention, GEMMs or updates.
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
                && attention::backward_of_body(body).is_none()
                && crate::codegen::kinds::gemm_dot(body).is_none()
        }
        p => elementwise(p) && crate::codegen::fusion::mps::fusible(graph, node),
    }
}

/// MPS merges elementwise fusions without reductions, attention, GEMMs or updates, grouped by tiling.
impl super::HorizontallyFuses for Mps {
    const GROUPING: super::Grouping = super::Grouping::Tiling;
    const BUFFERS: usize = HORIZONTAL_BUFFERS;
    const SCALARS: bool = true;

    /// `horizontal_candidate`.
    fn candidate(graph: &Graph, node: &Node) -> bool {
        horizontal_candidate(graph, node)
    }

    /// MPS names no kernel by kind: every merged fusion is requested, and codegen reads its by-value
    /// inputs off the plan.
    fn kernel(_: &Graph, _: &[bool]) -> String {
        request(Kernel::Fusion)
    }
}
