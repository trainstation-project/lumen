use crate::codegen::devices::tpu::Tpu;
use crate::graph::{Graph, Node};
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::Module;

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
        let rows = super::diamonds(m.graph(), Self::fusible);
        *m.graph_mut() = super::fused(
            m.graph(),
            &rows,
            Self::fusible,
            crate::codegen::row::tpu::fits,
        );
        Ok(())
    }
}
