use crate::codegen::devices::triton::triton_type;
use crate::codegen::fusion::{COMBINE, DOT_GENERAL, DOT_ROW, ELEMENTWISE, REDUCTION, ROW};
use crate::codegen::kinds::{combine_root, gemm_dot, reduction_root, row_reductions};
use crate::graph::{Graph, Node, Primitive, Var};

pub(crate) fn fusible(graph: &Graph, node: &Node) -> bool {
    use Primitive::*;

    let op = matches!(
        node.primitive,
        Add | Sub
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
            | Unary(_)
            | Binary(_)
            | Reshape { .. }
            | BroadcastInDim { .. }
            | Transpose { .. }
            | SwapPairs { .. }
            | Slice { .. }
            | Full { .. }
            | Iota { .. }
            | RandomBits { .. }
            | ReduceSum { .. }
            | ReduceMax { .. }
            | DynamicSlice { .. }
            | Gather { .. }
            | Concatenate { .. }
    );

    let typed = |v: &Var| triton_type(graph.type_of(*v).dtype).is_some();
    op && node.inputs.iter().chain([&node.output]).all(typed)
}

/// The name of a fused `body`, by its kind as MPS's codegen reads it (`codegen::kinds`): a GEMM and the
/// row reading it, a normalization row, a GEMM with its epilogue, a split-K combine with the epilogue its GEMM
/// would run, a reduction with its prologue and epilogue, or an elementwise fusion.
pub(crate) fn named(body: &Graph) -> String {
    let row = !row_reductions(body).is_empty();

    match (gemm_dot(body).is_some(), row) {
        (true, true) => DOT_ROW,
        (false, true) => ROW,
        (true, false) => DOT_GENERAL,
        _ if combine_root(body).is_some() => COMBINE,
        _ if reduction_root(body).is_some() => REDUCTION,
        _ => ELEMENTWISE,
    }
    .into()
}
