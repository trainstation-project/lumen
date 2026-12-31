use crate::codegen::devices::tpu::Tpu;
use crate::graph::{Graph, Node};
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::CompilerPass;

impl super::NormalizationRows for Tpu {
    const PARTIALS: super::Partials = super::Partials {
        columns: 1,
        groups: 1,
        fewest_groups: usize::MAX,
    };

    fn fusible(graph: &Graph, node: &Node) -> bool {
        crate::codegen::row::tpu::fusible(graph, node)
    }

    fn apply(m: &mut DeviceModule<'_, Self>) -> Result<(), String> {
        crate::graph_compiler::passes::fused_diamonds::FusedDiamonds::of::<Self>().apply(m)
    }
}
