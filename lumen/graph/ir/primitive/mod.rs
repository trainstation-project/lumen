//! The primitive ops a graph node can apply: the `Primitive` enum and its names (here), the op enums it carries
//! (`ops`), output type inference (`infer`) and how it prints (`display`).

mod display;
mod infer;
mod ops;

pub(crate) use infer::free_dims;
pub use ops::{BinaryOp, Reduction, UnaryOp};

use super::{Graph, TensorType};
use crate::{DType, Scalar};

/// Joins the names of ops fused into one kernel in labels.
pub const FUSION_SEPARATOR: &str = " → ";
/// Name prefix of fusions run on the Apple Neural Engine through Core ML.
pub const NEURAL_ENGINE: &str = "coreml_";
/// Name of the fusion that groups a run of dynamic update slices.
pub const UPDATES: &str = "dynamic_update_slices";

/// An op a graph node applies, with its static parameters.
#[derive(Debug, Clone, PartialEq)]
pub enum Primitive {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Eq,
    Lt,
    /// Elementwise negation.
    Neg,
    Exp,
    Log,
    Sqrt,
    Tanh,
    Logistic,
    /// Converts to `new_dtype`.
    Cast {
        new_dtype: DType,
    },
    Unary(UnaryOp),
    Binary(BinaryOp),
    /// Picks the second operand where the bool first one is true, else the third.
    Select,
    /// Sums over `axes` (removed from the shape), accumulating and outputting `accum_dtype`.
    ReduceSum {
        axes: Vec<usize>,
        accum_dtype: DType,
    },
    ReduceMax {
        axes: Vec<usize>,
    },
    /// Running sum along `axis`, from the end when `reverse`.
    Cumsum {
        axis: usize,
        reverse: bool,
        accum_dtype: DType,
    },
    /// Generalized matmul: batch dims first, then lhs free dims, then rhs free dims. Its result is
    /// `accum_dtype`; a narrower result is a `cast` after it.
    DotGeneral {
        lhs_contracting: Vec<usize>,
        rhs_contracting: Vec<usize>,
        lhs_batch: Vec<usize>,
        rhs_batch: Vec<usize>,
        accum_dtype: DType,
        /// Compiler-internal: the dtype each element is rounded to once, `accum_dtype` as traced. Only the
        /// device pipelines' late fold of a narrowing `cast` into the dot (simplify) sets an operand's.
        output_dtype: DType,
    },
    /// Returns its operand once the device has finished all work queued before it: the host blocks.
    HostWait,
    /// Returns its operand once the asynchronous work producing it (a collective) has finished: the device's
    /// compute waits for it, the host doesn't.
    DeviceWait,
    /// Combines the operand across the processes `ranks` with `op`; each gets the result.
    AllReduce {
        op: Reduction,
        ranks: Vec<usize>,
    },
    /// Stacks every process in `ranks`'s operand along a new leading axis, in `ranks`' order.
    AllGather {
        ranks: Vec<usize>,
    },
    /// Combines the operand across `ranks` with `op` and gives the process at position `r` of `ranks` row `r`
    /// of the leading axis, which has one row per process.
    ReduceScatter {
        op: Reduction,
        ranks: Vec<usize>,
    },
    /// Exchanges rows of the leading axis (one per process in `ranks`): the process at position `r` gets, as
    /// row `j`, row `r` of the process at position `j`.
    AllToAll {
        ranks: Vec<usize>,
    },
    /// Gives every process in `ranks` the operand of process `root`.
    Broadcast {
        root: usize,
        ranks: Vec<usize>,
    },
    /// Combines the operand across `ranks` with `op` into process `root`'s result; the others' are zeros.
    Reduce {
        op: Reduction,
        root: usize,
        ranks: Vec<usize>,
    },
    /// Stacks every process in `ranks`'s operand along a new leading axis, in `ranks`' order, into process
    /// `root`'s result; the others' are zeros.
    GatherTo {
        root: usize,
        ranks: Vec<usize>,
    },
    /// Gives the process at position `r` of `ranks` row `r` of process `root`'s operand, whose leading axis
    /// has one row per process (the other processes' operands are not read).
    ScatterFrom {
        root: usize,
        ranks: Vec<usize>,
    },
    /// Sends the operand to process `peer` of the group `ranks`; the result is an empty token, which the
    /// trace keeps as an output so the send runs.
    Send {
        peer: usize,
        ranks: Vec<usize>,
    },
    /// Receives a `dtype` tensor of `shape` from process `peer` of the group `ranks` (which sends it with
    /// `Send`); takes no operand.
    Recv {
        peer: usize,
        ranks: Vec<usize>,
        dtype: DType,
        shape: Vec<usize>,
    },
    /// Copies a device value to the host.
    ToHost,
    /// Copies a host value to the device.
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
    /// Swaps each last-axis element `j` with its partner `j ^ distance` (`distance` a power of two, the last axis a
    /// multiple of `2 * distance`): with `distance` 1 each adjacent pair (an interleaved rotary embedding's), with `d / 2`
    /// the two halves of each `d` elements (a rotate-half rotary embedding's). A kernel holding both partners in
    /// registers swaps them in place.
    SwapPairs {
        distance: usize,
    },
    /// Static slice `[start, limit)` per dimension; `view` aliases the input's buffer.
    Slice {
        start_indices: Vec<usize>,
        limit_indices: Vec<usize>,
        view: bool,
    },
    /// Slice of `slice_sizes` starting at runtime scalar indices, one operand per dimension.
    DynamicSlice {
        slice_sizes: Vec<usize>,
    },
    /// Writes the update operand into the first at runtime scalar start indices.
    DynamicUpdateSlice,
    /// Takes entries of the first operand at the integer indices along `axis`.
    Gather {
        axis: usize,
    },
    /// Takes entries along `axis` with an index tensor of the operand's rank.
    TakeAlongAxis {
        axis: usize,
    },
    /// Adds updates into the first operand at the indices along `axis`.
    ScatterAdd {
        axis: usize,
    },
    /// Joins operands along `dimension`; `in_place` has producers write straight into its buffer.
    Concatenate {
        dimension: usize,
        in_place: bool,
    },
    /// A constant tensor of `fill_value`.
    Full {
        shape: Vec<usize>,
        fill_value: Scalar,
        dtype: DType,
    },
    /// Index along `dimension`, broadcast over `shape`.
    Iota {
        dtype: DType,
        shape: Vec<usize>,
        dimension: usize,
    },
    /// Counter-based `u32` random bits from a `(seed, start)` pair of `u64` scalars, shifted by `offset`.
    RandomBits {
        shape: Vec<usize>,
        offset: u64,
    },
    /// Per-row log-sum-exp and target logit of `h · wᵀ` without storing the logits: `f32 [2, B]`.
    LinearCrossEntropy,
    /// A subgraph `body` run as one kernel; its value is the body's first output.
    Fusion {
        name: String,
        label: &'static str,
        body: Graph,
    },
    /// The fusion's `index`-th extra output (1-based; the fusion's own value is output 0).
    FusionOutput {
        index: usize,
        ty: TensorType,
    },
    /// A user custom op: Python function `kernel` mutating the operands at `mutated`; each
    /// `(m, j)` of `overlappable` says mutated operand `m` may share memory with operand `j`.
    CustomCall {
        label: &'static str,
        kernel: usize,
        mutated: Vec<usize>,
        overlappable: Vec<(usize, usize)>,
    },
    /// A `lumen.kernels.pallas` TPU kernel producing `outputs`.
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
