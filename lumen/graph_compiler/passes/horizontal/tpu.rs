use crate::graph::{Graph, Node, Primitive};
use crate::graph_compiler::device::Tpu;

const HORIZONTAL_BUFFERS: usize = 32;

fn horizontal_candidate(graph: &Graph, node: &Node) -> bool {
    let Primitive::Fusion { name, body, .. } = &node.primitive else {
        return false;
    };

    let placed = graph.nodes().iter().any(|n| {
        matches!(n.primitive, Primitive::Concatenate { in_place: true, .. })
            && n.inputs.contains(&node.output)
    });

    name == crate::codegen::fusion::ELEMENTWISE
        && !graph.type_of(node.output).shape.is_empty()
        && body
            .nodes()
            .iter()
            .all(|n| crate::codegen::devices::tpu::fusible(&n.primitive))
        && !placed
}

impl super::HorizontallyFuses for Tpu {
    const GROUPING: super::Grouping = super::Grouping::Shape;
    const BUFFERS: usize = HORIZONTAL_BUFFERS;

    fn candidate(graph: &crate::graph::Graph, node: &crate::graph::Node) -> bool {
        horizontal_candidate(graph, node)
    }

    fn kernel(_: &Graph, _: &[bool]) -> String {
        crate::codegen::fusion::ELEMENTWISE.to_owned()
    }
}
