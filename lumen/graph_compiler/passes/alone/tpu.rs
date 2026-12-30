use crate::codegen::devices::tpu::Tpu;
use crate::codegen::fusion::CONCATENATE;
use crate::graph::Primitive;
use crate::graph_compiler::device::DeviceModule;

impl super::Lone for DeviceModule<'_, Tpu> {
    fn alone(graph: &crate::graph::Graph, node: &crate::graph::Node) -> bool {
        let planned = || {
            let i = graph
                .nodes()
                .iter()
                .position(|n| std::ptr::eq(n, node))
                .expect("a node of the graph");

            let (body, _) = crate::graph_compiler::utils::elementwise::body(graph, &[i], i, &[]);
            crate::codegen::elementwise::tpu::grid::plan(&body, 0).is_ok()
        };

        match node.primitive {
            Primitive::Concatenate {
                in_place: false, ..
            } => true,
            Primitive::Slice { view: false, .. } => planned(),
            _ => false,
        }
    }

    fn kernel(body: &crate::graph::Graph, _: &[bool]) -> String {
        let concatenation = body
            .nodes()
            .iter()
            .any(|n| matches!(n.primitive, Primitive::Concatenate { .. }));

        match concatenation {
            true => CONCATENATE.into(),
            false => crate::codegen::fusion::ELEMENTWISE.into(),
        }
    }
}
