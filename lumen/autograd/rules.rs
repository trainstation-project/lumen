use super::build::{Builder, Dims, Error, accum_dtype};
use crate::graph::{Primitive, Reduction, Var};
use crate::{DType, Scalar};

/// An operand of a node being transposed: a value of the linear program, whose cotangent is wanted
/// (JAX's `UndefinedPrimal`), or a known value.
#[derive(Clone, Copy)]
pub(crate) enum Operand {
    Linear(Var),
    Value(Var),
}

impl Operand {
    /// The operand's value in the graph.
    pub(crate) fn var(self) -> Var {
        match self {
            Operand::Linear(v) | Operand::Value(v) => v,
        }
    }

    /// Whether the operand is linear.
    fn linear(self) -> bool {
        matches!(self, Operand::Linear(_))
    }
}

/// Whether `p` is linear in all its operands: its JVP is itself on the tangents (zeros for those without one).
fn is_linear(p: &Primitive) -> bool {
    use Primitive::*;

    matches!(
        p,
        Add | Sub
            | Neg
            | Cast { .. }
            | Reshape { .. }
            | HostWait
            | DeviceWait
            | ToHost
            | ToDevice
            | Transpose { .. }
            | SwapPairs { .. }
            | ReduceSum { .. }
            | Cumsum { .. }
            | BroadcastInDim { .. }
            | Slice { .. }
            | Concatenate { .. }
            | AllGather { .. }
            | AllToAll { .. }
            | Broadcast { .. }
            | GatherTo { .. }
            | ScatterFrom { .. }
    )
}

/// The tangent of `p`'s output `out` given its operands `primals` and their `tangents` (`None` for none), or
/// `None` when it has none.
pub(crate) fn jvp(
    b: &mut Builder,
    p: &Primitive,
    primals: &[Var],
    tangents: &[Option<Var>],
    out: Var,
) -> Result<Option<Var>, Error> {
    use Primitive::*;

    if is_linear(p) {
        let mut filled = Vec::with_capacity(primals.len());

        for (&x, t) in primals.iter().zip(tangents) {
            filled.push(match t {
                Some(t) => *t,
                None => b.full_like(x, 0.0)?,
            });
        }

        return b.apply(p.clone(), &filled).map(Some);
    }

    // A sum of one term per operand with a tangent, `rule(t)` for each.
    let mut terms = Vec::new();
    let t = |k: usize| tangents.get(k).copied().flatten();

    match p {
        Mul => {
            if let Some(t) = t(0) {
                terms.push(b.mul(t, primals[1])?);
            }

            if let Some(t) = t(1) {
                terms.push(b.mul(primals[0], t)?);
            }
        }
        Div => {
            if let Some(t) = t(0) {
                terms.push(b.div(t, primals[1])?);
            }

            if let Some(t) = t(1) {
                let quotient = b.div(out, primals[1])?;
                let negated = b.neg(quotient)?;
                terms.push(b.mul(t, negated)?);
            }
        }
        Max => {
            let (x, y) = (primals[0], primals[1]);

            if let Some(t) = t(0) {
                let share = max_share(b, x, y)?;
                terms.push(b.mul(t, share)?);
            }

            if let Some(t) = t(1) {
                let share = max_share(b, y, x)?;
                terms.push(b.mul(t, share)?);
            }
        }
        Exp | Log | Sqrt | Tanh | Logistic => {
            let Some(t) = t(0) else { return Ok(None) };
            let x = primals[0];

            terms.push(match p {
                Exp => b.mul(t, out)?,
                Log => b.div(t, x)?,
                Sqrt => {
                    let twice = b.add(out, out)?;
                    b.div(t, twice)?
                }
                Tanh => {
                    let one = b.full_like(out, 1.0)?;
                    let square = b.mul(out, out)?;
                    let d = b.sub(one, square)?;
                    b.mul(t, d)?
                }
                _ => {
                    let one = b.full_like(out, 1.0)?;
                    let rest = b.sub(one, out)?;
                    let d = b.mul(out, rest)?;
                    b.mul(t, d)?
                }
            });
        }
        ReduceMax { axes } => {
            let Some(t) = t(0) else { return Ok(None) };
            let x = primals[0];
            let (dtype, shape) = (b.dtype(x), b.shape(x));
            let kept: Vec<usize> = (0..shape.len()).filter(|d| !axes.contains(d)).collect();

            // Averages the tangent over the positions equal to the max: ties share evenly.
            let whole = b.broadcast_in_dim(out, &shape, &kept)?;
            let equal = b.eq(x, whole)?;
            let at = b.cast(equal, dtype)?;
            let count = b.reduce_sum(at, axes, dtype)?;
            let picked = b.mul(t, at)?;
            let total = b.reduce_sum(picked, axes, dtype)?;
            terms.push(b.div(total, count)?);
        }
        DotGeneral {
            lhs_contracting,
            rhs_contracting,
            lhs_batch,
            rhs_batch,
            accum_dtype,
            ..
        } => {
            let dims: Dims = ((lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch));

            if let Some(t) = t(0) {
                terms.push(b.dot(t, primals[1], dims, *accum_dtype, *accum_dtype)?);
            }

            if let Some(t) = t(1) {
                terms.push(b.dot(primals[0], t, dims, *accum_dtype, *accum_dtype)?);
            }
        }
        AllReduce { op, ranks } => {
            let Some(t) = t(0) else { return Ok(None) };

            if *op == Reduction::Sum {
                return b.all_reduce(t, *op, ranks).map(Some);
            }

            // A max or min: the tangents of the ranks holding the result, averaged over ties.
            let x = primals[0];
            let whole = b.all_reduce(x, *op, ranks)?;
            let equal = b.eq(x, whole)?;
            let at = b.cast(equal, b.dtype(x))?;
            let count = b.all_reduce(at, Reduction::Sum, ranks)?;
            let picked = b.mul(t, at)?;
            let total = b.all_reduce(picked, Reduction::Sum, ranks)?;
            terms.push(b.div(total, count)?);
        }
        ReduceScatter { op, ranks } => {
            summed("reduce_scatter", *op)?;
            let Some(t) = t(0) else { return Ok(None) };
            let reduce = ReduceScatter {
                op: *op,
                ranks: ranks.clone(),
            };
            let v = b.apply(reduce, &[t])?;
            terms.push(b.device_wait(v)?);
        }
        Reduce { op, root, ranks } => {
            summed("reduce", *op)?;
            let Some(t) = t(0) else { return Ok(None) };

            let reduce = Reduce {
                op: *op,
                root: *root,
                ranks: ranks.clone(),
            };

            let v = b.apply(reduce, &[t])?;
            terms.push(b.device_wait(v)?);
        }
        Select => {
            let (pred, x, y) = (primals[0], primals[1], primals[2]);

            let (tx, ty) = match (t(1), t(2)) {
                (None, None) => return Ok(None),
                (tx, ty) => (tx, ty),
            };

            let tx = match tx {
                Some(t) => t,
                None => b.full_like(x, 0.0)?,
            };

            let ty = match ty {
                Some(t) => t,
                None => b.full_like(y, 0.0)?,
            };

            terms.push(b.select(pred, tx, ty)?);
        }
        DynamicSlice { slice_sizes } => {
            let Some(t) = t(0) else { return Ok(None) };
            terms.push(b.dynamic_slice(t, &primals[1..], slice_sizes)?);
        }
        DynamicUpdateSlice => {
            let (x, update) = (primals[0], primals[1]);

            if t(0).is_none() && t(1).is_none() {
                return Ok(None);
            }

            let tx = match t(0) {
                Some(t) => t,
                None => b.full_like(x, 0.0)?,
            };

            let tu = match t(1) {
                Some(t) => t,
                None => b.full_like(update, 0.0)?,
            };

            terms.push(b.dynamic_update_slice(tx, tu, &primals[2..])?);
        }
        Gather { axis } => {
            let Some(t) = t(0) else { return Ok(None) };
            terms.push(b.gather(t, primals[1], *axis)?);
        }
        TakeAlongAxis { axis } => {
            let Some(t) = t(0) else { return Ok(None) };
            terms.push(b.take_along_axis(t, primals[1], *axis)?);
        }
        ScatterAdd { axis } => {
            let (x, indices, updates) = (primals[0], primals[1], primals[2]);

            if t(0).is_none() && t(2).is_none() {
                return Ok(None);
            }

            let tx = match t(0) {
                Some(t) => t,
                None => b.full_like(x, 0.0)?,
            };

            let tu = match t(2) {
                Some(t) => t,
                None => b.full_like(updates, 0.0)?,
            };

            terms.push(b.scatter_add(tx, indices, tu, *axis)?);
        }
        _ => {
            return Err(Error::NotImplemented(format!(
                "{} has no JVP rule",
                p.name()
            )));
        }
    }

    let mut sum: Option<Var> = None;

    for term in terms {
        sum = Some(match sum {
            Some(s) => b.add(s, term)?,
            None => term,
        });
    }

    Ok(sum)
}

/// Where `x` is the max of `x` and `y`: 1; where tied, 0.5 (JAX's balanced share); else 0.
fn max_share(b: &mut Builder, x: Var, y: Var) -> Result<Var, Error> {
    let one = b.full_like(x, 1.0)?;
    let half = b.full_like(x, 0.5)?;
    let zero = b.full_like(x, 0.0)?;
    let below = b.lt(y, x)?;
    let tied = b.eq(x, y)?;
    let tie = b.select(tied, half, zero)?;
    b.select(below, one, tie)
}

/// Rejects differentiating a collective `name` that combines with `op` other than a sum.
fn summed(name: &str, op: Reduction) -> Result<(), Error> {
    match op {
        Reduction::Sum => Ok(()),
        _ => Err(Error::NotImplemented(format!(
            "{name}: only a sum is differentiable, got op='{}'",
            op.name()
        ))),
    }
}

/// The cotangents of `p`'s operands (`None` for a known one or none) given its output's cotangent `ct`.
pub(crate) fn transpose(
    b: &mut Builder,
    p: &Primitive,
    ct: Var,
    operands: &[Operand],
) -> Result<Vec<Option<Var>>, Error> {
    use Primitive::*;

    let linear = |k: usize| operands[k].linear();
    let x = operands[0].var();
    let when = |cond: bool, v: Result<Var, Error>| -> Result<Option<Var>, Error> {
        cond.then_some(v).transpose()
    };

    Ok(match p {
        Add => vec![linear(0).then_some(ct), linear(1).then_some(ct)],
        Sub => {
            let negated = when(linear(1), b.neg(ct))?;
            vec![linear(0).then_some(ct), negated]
        }
        Neg => vec![Some(b.neg(ct)?)],
        Cast { .. } => vec![Some(cast_transpose(b, ct, x)?)],
        Reshape { .. } => {
            let shape = b.shape(x);
            vec![Some(b.reshape(ct, &shape)?)]
        }
        HostWait | DeviceWait => vec![Some(ct)],
        ToHost => {
            let copy = b.apply(ToDevice, &[ct])?;
            vec![Some(b.device_wait(copy)?)]
        }
        ToDevice => {
            let copy = b.apply(ToHost, &[ct])?;
            vec![Some(b.device_wait(copy)?)]
        }
        Transpose { permutation } => {
            let mut inverse: Vec<usize> = (0..permutation.len()).collect();
            inverse.sort_by_key(|&i| permutation[i]);
            vec![Some(b.transpose(ct, &inverse)?)]
        }
        SwapPairs { distance } => vec![Some(b.apply(
            SwapPairs {
                distance: *distance,
            },
            &[ct],
        )?)],
        ReduceSum { axes, .. } => {
            let (dtype, shape) = (b.dtype(x), b.shape(x));
            let ct = b.to(ct, dtype)?;
            let kept: Vec<usize> = (0..shape.len()).filter(|d| !axes.contains(d)).collect();
            vec![Some(b.broadcast_in_dim(ct, &shape, &kept)?)]
        }
        Cumsum { axis, reverse, .. } => {
            let cumsum = Cumsum {
                axis: *axis,
                reverse: !reverse,
                accum_dtype: b.dtype(ct),
            };

            let summed = b.apply(cumsum, &[ct])?;
            vec![Some(b.to(summed, b.dtype(x))?)]
        }
        BroadcastInDim {
            shape,
            broadcast_dimensions: dims,
        } => {
            let x_shape = b.shape(x);

            // Size-1 operand dims broadcast to a larger size were stretched: they are summed too.
            let stretched = x_shape
                .iter()
                .enumerate()
                .filter(|&(i, &n)| n == 1 && shape[dims[i]] != 1)
                .map(|(i, _)| dims[i]);

            let mut axes: Vec<usize> = (0..shape.len())
                .filter(|d| !dims.contains(d))
                .chain(stretched)
                .collect();
            axes.sort_unstable();
            let mut ct = ct;

            if !axes.is_empty() {
                ct = b.reduce_sum(ct, &axes, accum_dtype(b.dtype(ct)))?;
                ct = b.to(ct, b.dtype(x))?;
            }

            vec![Some(b.reshape(ct, &x_shape)?)]
        }
        Slice {
            start_indices,
            limit_indices,
            ..
        } => {
            let x_shape = b.shape(x);
            let mut ct = ct;

            // Zero-pads each dimension back to the operand's size.
            for (d, (&start, &limit)) in start_indices.iter().zip(limit_indices).enumerate() {
                let mut operands = Vec::new();

                for (k, size) in [start, x_shape[d] - limit].into_iter().enumerate() {
                    if k == 1 {
                        operands.push(ct);
                    }

                    if size > 0 {
                        let mut shape = b.shape(ct);
                        shape[d] = size;
                        let dtype = b.dtype(ct);
                        operands.push(b.full(&shape, Scalar::Float(0.0), dtype)?);
                    }
                }

                if operands.len() > 1 {
                    ct = b.concatenate(&operands, d)?;
                }
            }

            vec![Some(ct)]
        }
        Concatenate { dimension, .. } => {
            let mut cts = Vec::with_capacity(operands.len());
            let mut offset = 0;

            for &operand in operands {
                let size = b.shape(operand.var())[*dimension];

                cts.push(match operand.linear() {
                    true => {
                        let mut limit = b.shape(ct);
                        let mut start = vec![0; limit.len()];
                        (start[*dimension], limit[*dimension]) = (offset, offset + size);
                        Some(b.slice(ct, &start, &limit)?)
                    }
                    false => None,
                });

                offset += size;
            }

            cts
        }
        AllReduce { op, ranks } => {
            summed("all_reduce", *op)?;
            vec![Some(b.all_reduce(ct, *op, ranks)?)]
        }
        AllGather { ranks } => {
            let reduce = ReduceScatter {
                op: Reduction::Sum,
                ranks: ranks.clone(),
            };

            let v = b.apply(reduce, &[ct])?;
            vec![Some(b.device_wait(v)?)]
        }
        ReduceScatter { op, ranks } => {
            summed("reduce_scatter", *op)?;
            let v = b.apply(
                AllGather {
                    ranks: ranks.clone(),
                },
                &[ct],
            )?;
            vec![Some(b.device_wait(v)?)]
        }
        AllToAll { ranks } => {
            let v = b.apply(
                AllToAll {
                    ranks: ranks.clone(),
                },
                &[ct],
            )?;
            vec![Some(b.device_wait(v)?)]
        }
        Broadcast { root, ranks } => {
            let reduce = Reduce {
                op: Reduction::Sum,
                root: *root,
                ranks: ranks.clone(),
            };

            let v = b.apply(reduce, &[ct])?;
            vec![Some(b.device_wait(v)?)]
        }
        Reduce { op, root, ranks } => {
            summed("reduce", *op)?;

            let broadcast = Broadcast {
                root: *root,
                ranks: ranks.clone(),
            };

            let v = b.apply(broadcast, &[ct])?;
            vec![Some(b.device_wait(v)?)]
        }
        GatherTo { root, ranks } => {
            let scatter = ScatterFrom {
                root: *root,
                ranks: ranks.clone(),
            };

            let v = b.apply(scatter, &[ct])?;
            vec![Some(b.device_wait(v)?)]
        }
        ScatterFrom { root, ranks } => {
            let gather = GatherTo {
                root: *root,
                ranks: ranks.clone(),
            };

            let v = b.apply(gather, &[ct])?;
            vec![Some(b.device_wait(v)?)]
        }
        Select => {
            let pred = operands[0].var();
            let zeros = b.full_like(ct, 0.0)?;
            let on_true = when(linear(1), b.select(pred, ct, zeros))?;
            let on_false = when(linear(2), b.select(pred, zeros, ct))?;
            vec![None, on_true, on_false]
        }
        DynamicSlice { .. } => {
            let indices: Vec<Var> = operands[1..].iter().map(|o| o.var()).collect();
            let zeros = b.full_like(x, 0.0)?;
            let mut cts = vec![Some(b.dynamic_update_slice(zeros, ct, &indices)?)];
            cts.extend(indices.iter().map(|_| None));
            cts
        }
        DynamicUpdateSlice => {
            let update = operands[1].var();
            let indices: Vec<Var> = operands[2..].iter().map(|o| o.var()).collect();

            let operand = match linear(0) {
                true => {
                    let zeros = b.full_like(update, 0.0)?;
                    Some(b.dynamic_update_slice(ct, zeros, &indices)?)
                }
                false => None,
            };

            let sizes = b.shape(update);
            let update = when(linear(1), b.dynamic_slice(ct, &indices, &sizes))?;
            let mut cts = vec![operand, update];
            cts.extend(indices.iter().map(|_| None));
            cts
        }
        Gather { axis } => {
            let (dtype, shape) = (b.dtype(x), b.shape(x));
            let accum = accum_dtype(dtype);
            let ct = b.to(ct, accum)?;
            let zeros = b.full(&shape, Scalar::Int(0), accum)?;
            let out = b.scatter_add(zeros, operands[1].var(), ct, *axis)?;
            vec![Some(b.to(out, dtype)?), None]
        }
        ScatterAdd { axis } => {
            let updates = when(linear(2), b.gather(ct, operands[1].var(), *axis))?;
            vec![linear(0).then_some(ct), None, updates]
        }
        TakeAlongAxis { axis } => vec![
            Some(take_along_axis_transpose(
                b,
                ct,
                x,
                operands[1].var(),
                *axis,
            )?),
            None,
        ],
        Mul => match linear(0) {
            true => vec![Some(b.mul(ct, operands[1].var())?), None],
            false => vec![None, Some(b.mul(x, ct)?)],
        },
        Div => vec![Some(b.div(ct, operands[1].var())?), None],
        DotGeneral {
            lhs_contracting: xc,
            rhs_contracting: yc,
            lhs_batch: xb,
            rhs_batch: yb,
            accum_dtype,
            ..
        } => {
            let y = operands[1].var();

            match linear(0) {
                true => vec![
                    Some(dot_transpose_lhs(
                        b,
                        ct,
                        x,
                        y,
                        ((xc, yc), (xb, yb)),
                        *accum_dtype,
                        false,
                    )?),
                    None,
                ],
                false => vec![
                    None,
                    Some(dot_transpose_lhs(
                        b,
                        ct,
                        y,
                        x,
                        ((yc, xc), (yb, xb)),
                        *accum_dtype,
                        true,
                    )?),
                ],
            }
        }
        _ => {
            return Err(Error::NotImplemented(format!(
                "{} has no transpose rule",
                p.name()
            )));
        }
    })
}

/// A cast's transpose: `ct` cast back to the operand `x`'s dtype. A gradient's dots rounding their accumulator to
/// the narrower dtype only for this (`x @ w.bfloat16()` with `w` float32: its gradient, its dot's), summed or
/// transposed, write their accumulator, `x`'s dtype, instead (one rounding fewer, as Megatron-LM accumulates weight
/// gradients in float32). Not for a dot's own rounding (`x` its tangent): the dot's transpose narrows the cotangent
/// back as it reads it.
fn cast_transpose(b: &mut Builder, ct: Var, x: Var) -> Result<Var, Error> {
    let dtype = b.dtype(x);

    if dtype != b.dtype(ct) && !dot_tangent(b, x) {
        let widened = widened(b, ct, dtype)?;

        if let Some(widened) = widened {
            return Ok(widened);
        }
    }

    b.cast(ct, dtype)
}

/// Whether linear value `v` is a dot's tangent: a `dot_general`, or the sum of one per linear operand.
fn dot_tangent(b: &Builder, v: Var) -> bool {
    let is_dot = |v: Var| {
        matches!(
            b.producer(v).map(|n| &n.primitive),
            Some(Primitive::DotGeneral { .. })
        )
    };

    match b.producer(v) {
        Some(node) => match node.primitive {
            Primitive::DotGeneral { .. } => true,
            Primitive::Add => node.inputs.iter().all(|&v| is_dot(v)),
            _ => false,
        },
        None => false,
    }
}

/// `v`, a cast narrower of a `dtype` value (a gradient dot's accumulator), maybe transposed or summed, as that
/// value instead; `None` if it is not one.
fn widened(b: &mut Builder, v: Var, dtype: DType) -> Result<Option<Var>, Error> {
    let Some(node) = b.producer(v) else {
        return Ok(None);
    };

    let (primitive, inputs) = (node.primitive.clone(), node.inputs.clone());

    Ok(match primitive {
        Primitive::Transpose { permutation } => match widened(b, inputs[0], dtype)? {
            Some(inner) => Some(b.transpose(inner, &permutation)?),
            None => None,
        },
        Primitive::Add => {
            let x = widened(b, inputs[0], dtype)?;
            let y = widened(b, inputs[1], dtype)?;

            match (x, y) {
                (Some(x), Some(y)) => Some(b.add(x, y)?),
                _ => None,
            }
        }
        Primitive::Cast { .. } if b.dtype(inputs[0]) == dtype => Some(inputs[0]),
        _ => None,
    })
}

/// `ct` in `dtype`: the value a widening cast made it from (a narrowing dot's cotangent cast back up), else `ct`
/// cast to it.
pub(crate) fn narrowed(b: &mut Builder, ct: Var, dtype: DType) -> Result<Var, Error> {
    if b.dtype(ct) == dtype {
        return Ok(ct);
    }

    if let Some(node) = b.producer(ct)
        && matches!(node.primitive, Primitive::Cast { .. })
        && b.dtype(node.inputs[0]) == dtype
    {
        return Ok(node.inputs[0]);
    }

    b.cast(ct, dtype)
}

/// The cotangent of dot operand `x` (the other `y`) from `ct`, a dot of `ct` and `y` transposed to `x`'s dimensions
/// (JAX's `_dot_general_transpose_lhs`); `swap` when `x` is the rhs.
pub(crate) fn dot_transpose_lhs(
    b: &mut Builder,
    ct: Var,
    x: Var,
    y: Var,
    dims: Dims<'_>,
    accum: DType,
    swap: bool,
) -> Result<Var, Error> {
    let ((x_contract, y_contract), (x_batch, y_batch)) = dims;
    let (x_rank, y_rank) = (b.shape(x).len(), b.shape(y).len());
    let kept = |rank: usize, c: &[usize], bt: &[usize]| -> Vec<usize> {
        (0..rank)
            .filter(|d| !c.contains(d) && !bt.contains(d))
            .collect()
    };
    let (x_kept, y_kept) = (
        kept(x_rank, x_contract, x_batch),
        kept(y_rank, y_contract, y_batch),
    );

    // The answer's dims: batch, then lhs free, then rhs free.
    let nb = x_batch.len();
    let ans_batch: Vec<usize> = (0..nb).collect();

    let ans_y: Vec<usize> = match swap {
        true => (nb..nb + y_kept.len()).collect(),
        false => (nb + x_kept.len()..nb + x_kept.len() + y_kept.len()).collect(),
    };

    let mut order: Vec<usize> = (0..y_contract.len()).collect();
    order.sort_by_key(|&i| y_contract[i]);

    let unsorted: Vec<usize> = x_batch
        .iter()
        .copied()
        .chain(x_kept.iter().copied())
        .chain(order.iter().map(|&i| x_contract[i]))
        .collect();

    let mut out_axes: Vec<usize> = (0..unsorted.len()).collect();
    out_axes.sort_by_key(|&i| unsorted[i]);

    let ct = narrowed(b, ct, b.dtype(y))?;
    let x_dtype = b.dtype(x);
    let x_bar = b.dot(
        ct,
        y,
        ((&ans_y, &y_kept), (&ans_batch, y_batch)),
        accum,
        x_dtype,
    )?;

    match out_axes.iter().enumerate().all(|(i, &a)| i == a) {
        true => Ok(x_bar),
        false => b.transpose(x_bar, &out_axes),
    }
}

/// `take_along_axis`'s transpose: `ct` scatter-added into a flattened `x` at each index's row-major offset.
fn take_along_axis_transpose(
    b: &mut Builder,
    ct: Var,
    x: Var,
    indices: Var,
    axis: usize,
) -> Result<Var, Error> {
    let dtype = match b.dtype(indices) {
        DType::I64 | DType::U64 => DType::I64,
        _ => DType::I32,
    };

    let (x_shape, index_shape) = (b.shape(x), b.shape(indices));
    let (mut flat, mut stride): (Option<Var>, usize) = (None, 1);

    // Row-major flat offset of every element, with `indices` substituted on `axis`.
    for d in (0..x_shape.len()).rev() {
        let at = match d == axis {
            true => b.to(indices, dtype)?,
            false => b.iota(dtype, &index_shape, d)?,
        };

        let strides = b.full(&index_shape, Scalar::Int(stride as i64), dtype)?;
        let term = b.mul(at, strides)?;

        flat = Some(match flat {
            Some(f) => b.add(f, term)?,
            None => term,
        });

        stride *= x_shape[d];
    }

    let x_dtype = b.dtype(x);
    let accum = accum_dtype(x_dtype);
    let ct = b.to(ct, accum)?;
    let numel: usize = x_shape.iter().product();
    let zeros = b.full(&[numel], Scalar::Int(0), accum)?;
    let flat = flat.expect("a dimension");
    let summed = b.scatter_add(zeros, flat, ct, 0)?;
    let out = b.reshape(summed, &x_shape)?;
    b.to(out, x_dtype)
}
