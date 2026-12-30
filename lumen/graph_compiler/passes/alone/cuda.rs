use crate::codegen::devices::cuda::Cuda;
use crate::codegen::fusion::cuda::{ELEMENTWISE, fusible};
use crate::graph::{Graph, Node, Primitive};
use crate::graph_compiler::device::DeviceModule;

impl super::Lone for DeviceModule<'_, Cuda> {
    /// Whether lone `n` needs a one-node kernel: every fusible node but reshapes, which are views.
    fn alone(graph: &Graph, n: &Node) -> bool {
        fusible(graph, n) && !matches!(n.primitive, Primitive::Reshape { .. })
    }

    /// Every kernel is an elementwise one.
    fn kernel(_: &Graph, _: &[bool]) -> String {
        ELEMENTWISE.into()
    }
}
