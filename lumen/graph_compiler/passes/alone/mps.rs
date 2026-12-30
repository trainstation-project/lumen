use crate::DType;
use crate::codegen::devices::mps::Kernel;
use crate::codegen::devices::mps::Mps;
use crate::codegen::devices::mps::request;
use crate::graph::{Graph, Node, Primitive, Var};
use crate::graph_compiler::device::DeviceModule;

impl super::Lone for DeviceModule<'_, Mps> {
    fn alone(graph: &Graph, n: &Node) -> bool {
        let float = |v: Var| {
            matches!(
                graph.type_of(v).dtype,
                DType::F16 | DType::BF16 | DType::F32
            )
        };

        let gemm = matches!(n.primitive, Primitive::DotGeneral { .. })
            && n.inputs.iter().all(|&v| float(v))
            && float(n.output);

        gemm || matches!(
            n.primitive,
            Primitive::Concatenate {
                in_place: false,
                ..
            } | Primitive::Gather { .. }
                | Primitive::BroadcastInDim { .. }
                | Primitive::Transpose { .. }
                | Primitive::Slice { view: false, .. }
        ) || crate::graph_compiler::elementwise(&n.primitive)
    }

    fn scalars(&mut self) -> Option<&mut Vec<usize>> {
        Some(&mut self.scalars)
    }

    fn kernel(_: &Graph, _: &[bool]) -> String {
        request(Kernel::Fusion)
    }
}
