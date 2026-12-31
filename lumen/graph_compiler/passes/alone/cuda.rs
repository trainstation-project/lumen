use crate::codegen::devices::cuda::Cuda;
use crate::codegen::fusion::{ELEMENTWISE, cuda::fusible};
use crate::graph::{Graph, Node, Primitive};
use crate::graph_compiler::device::DeviceModule;

impl super::Lone for DeviceModule<'_, Cuda> {
    fn alone(graph: &Graph, n: &Node) -> bool {
        fusible(graph, n)
            && !matches!(
                n.primitive,
                Primitive::Reshape { .. } | Primitive::Concatenate { in_place: true, .. }
            )
    }

    fn kernel(_: &Graph, _: &[bool]) -> String {
        ELEMENTWISE.into()
    }
}
