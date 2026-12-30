mod display;
mod eval;
mod infer;
mod ops;

pub(crate) use eval::{Values, from_scalars, to_elements};
#[cfg(test)]
pub(crate) use eval::{philox_bits, philox4x32};
pub(crate) use infer::free_dims;
pub use ops::{BinaryOp, Reduction, UnaryOp};

use super::{Graph, TensorType};
use crate::{DType, Scalar};

pub const FUSION_SEPARATOR: &str = " → ";
pub const NEURAL_ENGINE: &str = "coreml_";
pub const UPDATES: &str = "dynamic_update_slices";

#[derive(Debug, Clone, PartialEq)]
pub enum Primitive {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Eq,
    Lt,
    Neg,
    Exp,
    Log,
    Sqrt,
    Tanh,
    Logistic,
    Cast {
        new_dtype: DType,
    },
    Unary(UnaryOp),
    Binary(BinaryOp),
    Select,
    ReduceSum {
        axes: Vec<usize>,
        accum_dtype: DType,
    },
    ReduceMax {
        axes: Vec<usize>,
    },
    Cumsum {
        axis: usize,
        reverse: bool,
        accum_dtype: DType,
    },
    DotGeneral {
        lhs_contracting: Vec<usize>,
        rhs_contracting: Vec<usize>,
        lhs_batch: Vec<usize>,
        rhs_batch: Vec<usize>,
        accum_dtype: DType,
        /// Defaults to `accum_dtype`; simplify folds a trailing narrowing cast into this.
        output_dtype: DType,
    },
    /// Blocks the host until prior device work finishes.
    HostWait,
    /// Orders device compute after async work producing the operand, without blocking the host.
    DeviceWait,
    AllReduce {
        op: Reduction,
        ranks: Vec<usize>,
    },
    AllGather {
        ranks: Vec<usize>,
    },
    ReduceScatter {
        op: Reduction,
        ranks: Vec<usize>,
    },
    /// Exchanges leading-axis rows across `ranks`: rank `r` gets row `r` from rank `j` as row `j`.
    AllToAll {
        ranks: Vec<usize>,
    },
    Broadcast {
        root: usize,
        ranks: Vec<usize>,
    },
    /// Non-root ranks receive zeros.
    Reduce {
        op: Reduction,
        root: usize,
        ranks: Vec<usize>,
    },
    /// Non-root ranks receive zeros.
    GatherTo {
        root: usize,
        ranks: Vec<usize>,
    },
    /// Non-root operands are ignored.
    ScatterFrom {
        root: usize,
        ranks: Vec<usize>,
    },
    /// Returns an empty token kept as a trace output so the send runs.
    Send {
        peer: usize,
        ranks: Vec<usize>,
    },
    Recv {
        peer: usize,
        ranks: Vec<usize>,
        dtype: DType,
        shape: Vec<usize>,
    },
    ToHost,
    ToDevice,
    Reshape {
        new_sizes: Vec<usize>,
    },
    BroadcastInDim {
        shape: Vec<usize>,
        broadcast_dimensions: Vec<usize>,
    },
    Transpose {
        permutation: Vec<usize>,
    },
    /// Swaps each last-axis element `j` with `j ^ distance` (`distance` power of two, last dim multiple of `2 * distance`).
    SwapPairs {
        distance: usize,
    },
    /// `view` aliases the input's buffer.
    Slice {
        start_indices: Vec<usize>,
        limit_indices: Vec<usize>,
        view: bool,
    },
    DynamicSlice {
        slice_sizes: Vec<usize>,
    },
    DynamicUpdateSlice,
    Gather {
        axis: usize,
    },
    TakeAlongAxis {
        axis: usize,
    },
    ScatterAdd {
        axis: usize,
    },
    /// `in_place` has producers write straight into the output buffer.
    Concatenate {
        dimension: usize,
        in_place: bool,
    },
    Full {
        shape: Vec<usize>,
        fill_value: Scalar,
        dtype: DType,
    },
    Iota {
        dtype: DType,
        shape: Vec<usize>,
        dimension: usize,
    },
    RandomBits {
        shape: Vec<usize>,
        offset: u64,
    },
    /// Returns `[logsumexp, target_logit]` per row as `f32 [2, B]`.
    LinearCrossEntropy,
    /// Its value is `body`'s first output.
    Fusion {
        name: String,
        label: &'static str,
        body: Graph,
    },
    /// 1-based extra output (output 0 is the fusion's own value).
    FusionOutput {
        index: usize,
        ty: TensorType,
    },
    CustomCall {
        label: &'static str,
        kernel: usize,
        mutated: Vec<usize>,
        overlappable: Vec<(usize, usize)>,
    },
    PallasCall {
        label: &'static str,
        kernel: usize,
        outputs: Vec<TensorType>,
    },
}

impl Primitive {
    pub fn is_transcendental(&self) -> bool {
        use Primitive::*;
        use UnaryOp::*;

        match self {
            Exp | Log | Sqrt | Tanh | Logistic | Binary(BinaryOp::Pow) => true,
            Unary(op) => matches!(
                op,
                Sin | Cos
                    | Tan
                    | Asin
                    | Acos
                    | Atan
                    | Sinh
                    | Cosh
                    | Asinh
                    | Acosh
                    | Atanh
                    | Log1p
                    | Expm1
                    | Exp2
                    | Log2
                    | Rsqrt
                    | Cbrt
                    | ErfInv
            ),
            _ => false,
        }
    }

    pub fn is_collective(&self) -> bool {
        matches!(
            self,
            Primitive::AllReduce { .. }
                | Primitive::AllGather { .. }
                | Primitive::ReduceScatter { .. }
                | Primitive::AllToAll { .. }
                | Primitive::Broadcast { .. }
                | Primitive::Reduce { .. }
                | Primitive::GatherTo { .. }
                | Primitive::ScatterFrom { .. }
                | Primitive::Send { .. }
                | Primitive::Recv { .. }
        )
    }

    pub fn name(&self) -> &'static str {
        use Primitive::*;

        match self {
            Add => "add",
            Sub => "sub",
            Mul => "mul",
            Div => "div",
            Max => "max",
            Eq => "eq",
            Lt => "lt",
            Neg => "neg",
            Exp => "exp",
            Log => "log",
            Sqrt => "sqrt",
            Tanh => "tanh",
            Logistic => "logistic",
            Cast { .. } => "cast",
            Unary(op) => op.name(),
            Binary(op) => op.name(),
            Select => "select",
            ReduceSum { .. } => "reduce_sum",
            ReduceMax { .. } => "reduce_max",
            Cumsum { .. } => "cumsum",
            DotGeneral { .. } => "dot_general",
            HostWait => "host_wait",
            DeviceWait => "device_wait",
            AllReduce { .. } => "all_reduce",
            AllGather { .. } => "all_gather",
            ReduceScatter { .. } => "reduce_scatter",
            AllToAll { .. } => "all_to_all",
            Broadcast { .. } => "broadcast",
            Reduce { .. } => "reduce",
            GatherTo { .. } => "gather_to",
            ScatterFrom { .. } => "scatter_from",
            Send { .. } => "send",
            Recv { .. } => "recv",
            ToHost => "to_host",
            ToDevice => "to_device",
            Reshape { .. } => "reshape",
            BroadcastInDim { .. } => "broadcast_in_dim",
            Transpose { .. } => "transpose",
            SwapPairs { .. } => "swap_pairs",
            Slice { .. } => "slice",
            DynamicSlice { .. } => "dynamic_slice",
            DynamicUpdateSlice => "dynamic_update_slice",
            Gather { .. } => "gather",
            TakeAlongAxis { .. } => "take_along_axis",
            ScatterAdd { .. } => "scatter_add",
            Concatenate { .. } => "concatenate",
            Full { .. } => "full",
            Iota { .. } => "iota",
            RandomBits { .. } => "random_bits",
            LinearCrossEntropy => "linear_cross_entropy",
            Fusion { label, .. } => label,
            FusionOutput { .. } => "fusion_output",
            CustomCall { label, .. } | PallasCall { label, .. } => label,
        }
    }

    pub fn accum_dtypes(&self, output: DType) -> Vec<DType> {
        use Primitive::*;

        match self {
            DotGeneral { accum_dtype, .. }
            | ReduceSum { accum_dtype, .. }
            | Cumsum { accum_dtype, .. } => vec![*accum_dtype],
            ReduceMax { .. } => vec![output],
            Fusion { body, .. } => body
                .nodes()
                .iter()
                .flat_map(|n| n.primitive.accum_dtypes(body.type_of(n.output).dtype))
                .collect(),
            _ => Vec::new(),
        }
    }
}
