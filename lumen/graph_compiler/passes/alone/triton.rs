use crate::codegen::devices::triton::Triton;
use crate::codegen::fusion::triton::fusible;
use crate::graph::{Graph, Node, Primitive};
use crate::graph_compiler::device::DeviceModule;

impl super::Lone for DeviceModule<'_, Triton> {
    fn alone(graph: &Graph, n: &Node) -> bool {
        fusible(graph, n)
            && !matches!(
                n.primitive,
                Primitive::Reshape { .. }
                    | Primitive::Slice { view: true, .. }
                    | Primitive::Concatenate { in_place: true, .. }
            )
    }

    fn kernel(body: &Graph, _: &[bool]) -> String {
        crate::codegen::fusion::triton::named(body)
    }
}
