use crate::graph::{Graph, Node};
use crate::graph_compiler::device::Cuda;

impl super::NormalizationRows for Cuda {
    const PARTIALS: super::Partials = super::Partials {
        columns: 1,
        groups: 1,
        fewest_groups: usize::MAX,
    };

    fn fusible(graph: &Graph, node: &Node) -> bool {
        crate::codegen::fusion::cuda::fusible(graph, node)
    }
}
