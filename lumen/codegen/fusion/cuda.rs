use crate::codegen::devices::cuda::cute_type;
use crate::graph::{Graph, Node, Primitive, Var};

pub(crate) fn fusible(graph: &Graph, node: &Node) -> bool {
    use crate::graph::{BinaryOp, UnaryOp};
    use Primitive::*;

    let op = match &node.primitive {
        Add
        | Sub
        | Mul
        | Div
        | Max
        | Eq
        | Lt
        | Neg
        | Exp
        | Log
        | Sqrt
        | Tanh
        | Logistic
        | Cast { .. }
        | Select
        | Reshape { .. }
        | BroadcastInDim { .. }
        | Transpose { .. }
        | Slice { .. }
        | Full { .. }
        | Iota { .. }
        | Concatenate { .. }
        | SwapPairs { .. }
        | Gather { .. } => true,
        ReduceSum { axes, .. }
            if *axes == [0]
                && matches!(
                    graph.type_of(node.inputs[0]).shape.as_slice(),
                    &[s, _, _] if s <= crate::graph_compiler::passes::split_k::MAX_SPLIT
                )
                && matches!(
                    graph.type_of(node.inputs[0]).dtype,
                    crate::DType::F16 | crate::DType::BF16 | crate::DType::F32
                )
                && matches!(
                    graph.type_of(node.output).dtype,
                    crate::DType::F16 | crate::DType::BF16 | crate::DType::F32
                ) =>
        {
            true
        }
        Unary(op) => !matches!(
            op,
            UnaryOp::PopulationCount | UnaryOp::Clz | UnaryOp::ReducePrecision { .. }
        ),
        Binary(op) => !matches!(op, BinaryOp::Nextafter),
        _ => false,
    };

    let typed = |v: &Var| cute_type(graph.type_of(*v).dtype).is_some();
    op && node.inputs.iter().chain([&node.output]).all(typed)
}
