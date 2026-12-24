use std::fmt;

use super::{Primitive, UnaryOp};
use crate::Scalar;

pub(super) struct Tuple<'a>(pub(super) &'a [usize]);

impl fmt::Display for Tuple<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let items: Vec<String> = self.0.iter().map(usize::to_string).collect();

        match items.len() {
            1 => write!(f, "({},)", items[0]),
            _ => write!(f, "({})", items.join(", ")),
        }
    }
}

impl fmt::Display for Primitive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use Primitive::*;

        if let Fusion { name, body, .. } = self {
            return write!(f, "fusion[name={name} body={body}]");
        }
        f.write_str(self.name())?;

        match self {
            Cast { new_dtype } => write!(f, "[new_dtype={new_dtype}]"),
            Unary(UnaryOp::ReducePrecision {
                exponent_bits,
                mantissa_bits,
            }) => write!(
                f,
                "[exponent_bits={exponent_bits} mantissa_bits={mantissa_bits}]"
            ),
            ReduceSum { axes, accum_dtype } => {
                write!(f, "[axes={} accum_dtype={accum_dtype}]", Tuple(axes))
            }
            ReduceMax { axes } => write!(f, "[axes={}]", Tuple(axes)),
            Cumsum {
                axis,
                reverse,
                accum_dtype,
            } => write!(
                f,
                "[axis={axis} reverse={} accum_dtype={accum_dtype}]",
                if *reverse { "True" } else { "False" }
            ),
            DotGeneral {
                lhs_contracting,
                rhs_contracting,
                lhs_batch,
                rhs_batch,
                accum_dtype,
                output_dtype,
            } => {
                write!(
                    f,
                    "[dimension_numbers=(({}, {}), ({}, {})) accum_dtype={accum_dtype}",
                    Tuple(lhs_contracting),
                    Tuple(rhs_contracting),
                    Tuple(lhs_batch),
                    Tuple(rhs_batch)
                )?;

                // Only a folded cast rounds the result narrower than its accumulator.
                if output_dtype != accum_dtype {
                    write!(f, " output_dtype={output_dtype}")?;
                }

                write!(f, "]")
            }
            DynamicSlice { slice_sizes } => write!(f, "[slice_sizes={}]", Tuple(slice_sizes)),
            CustomCall {
                mutated,
                overlappable,
                ..
            } => {
                write!(f, "[mutated={}", Tuple(mutated))?;

                if !overlappable.is_empty() {
                    let pairs: Vec<String> = overlappable
                        .iter()
                        .map(|(m, j)| format!("{m}:{j}"))
                        .collect();

                    write!(f, " overlappable=({})", pairs.join(", "))?;
                }

                f.write_str("]")
            }
            Reshape { new_sizes } => write!(f, "[new_sizes={}]", Tuple(new_sizes)),
            BroadcastInDim {
                shape,
                broadcast_dimensions,
            } => write!(
                f,
                "[broadcast_dimensions={} shape={}]",
                Tuple(broadcast_dimensions),
                Tuple(shape)
            ),
            Transpose { permutation } => write!(f, "[permutation={}]", Tuple(permutation)),
            AllReduce { op, ranks } | ReduceScatter { op, ranks } => {
                write!(f, "[op={} ranks={}]", op.name(), Tuple(ranks))
            }
            AllGather { ranks } | AllToAll { ranks } => write!(f, "[ranks={}]", Tuple(ranks)),
            Broadcast { root, ranks } | GatherTo { root, ranks } | ScatterFrom { root, ranks } => {
                write!(f, "[ranks={} root={root}]", Tuple(ranks))
            }
            Reduce { op, root, ranks } => {
                write!(f, "[op={} ranks={} root={root}]", op.name(), Tuple(ranks))
            }
            Send { peer, ranks } => write!(f, "[peer={peer} ranks={}]", Tuple(ranks)),
            Recv {
                peer,
                ranks,
                dtype,
                shape,
            } => write!(
                f,
                "[dtype={dtype} peer={peer} ranks={} shape={}]",
                Tuple(ranks),
                Tuple(shape)
            ),
            SwapPairs { distance } => write!(f, "[distance={distance}]"),
            Gather { axis } | ScatterAdd { axis } | TakeAlongAxis { axis } => {
                write!(f, "[axis={axis}]")
            }
            Slice {
                start_indices,
                limit_indices,
                view,
            } => write!(
                f,
                "[limit_indices={} start_indices={}{}]",
                Tuple(limit_indices),
                Tuple(start_indices),
                if *view { " view=True" } else { "" }
            ),
            Concatenate {
                dimension,
                in_place,
            } => write!(
                f,
                "[dimension={dimension}{}]",
                if *in_place { " in_place=True" } else { "" }
            ),
            FusionOutput { index, .. } => write!(f, "[index={index}]"),
            Full {
                shape,
                fill_value,
                dtype,
            } => {
                let value = match fill_value {
                    Scalar::Bool(b) => b.to_string(),
                    Scalar::Int(i) => i.to_string(),
                    Scalar::Float(x) => format!("{x:?}"),
                };

                write!(
                    f,
                    "[dtype={dtype} fill_value={value} shape={}]",
                    Tuple(shape)
                )
            }
            Iota {
                dtype,
                shape,
                dimension,
            } => write!(
                f,
                "[dimension={dimension} dtype={dtype} shape={}]",
                Tuple(shape)
            ),
            RandomBits { shape, offset } => {
                write!(f, "[offset={offset} shape={}]", Tuple(shape))
            }
            _ => Ok(()),
        }
    }
}
