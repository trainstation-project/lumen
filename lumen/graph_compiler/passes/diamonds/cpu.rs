use crate::graph::{Graph, Node};
use crate::graph_compiler::device::Cpu;

impl super::NormalizationRows for Cpu {
    const PARTIALS: super::Partials = super::Partials {
        columns: 1,
        groups: 1,
        fewest_groups: usize::MAX,
    };

    fn fusible(_: &Graph, _: &Node) -> bool {
        false
    }
}
