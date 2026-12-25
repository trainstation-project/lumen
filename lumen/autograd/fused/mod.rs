mod attention;
mod cross_entropy;
mod dots;
mod rms_norm;

use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use crate::graph::tracing::trace::current_graph;
use crate::graph::tracing::trace::rules::{self as r, Any};
use crate::graph::tracing::trace::tensor::{T, TracedTensor};
use crate::graph::{Primitive, Var};
use crate::{DType, Scalar};

/// Name of a fused node's entry on a tape.
pub(crate) const FUSED: &str = "autograd.Fused";

/// What a fused node is: a pattern of the forward, differentiated as a whole.
pub(crate) enum Kind {
    Attention(Box<attention::Attention>),
    CrossEntropy(cross_entropy::LinearCrossEntropy),
    Dots(dots::MergedDot),
}

/// A fused node of a tape: the nodes of a pattern replaced by one, whose backward is its own (never applied: its
/// forward is the program's).
#[pyclass(module = "lumen.autograd._C", unsendable)]
pub(crate) struct Fused {
    pub(crate) kind: Kind,
}

/// The tape with each pattern the compiler fuses replaced by one node: attention (a flash-attention backward), RMS
/// norms written out (differentiated from each row's `1 / rms`), a cross entropy of a dot's logits (a chunked
/// backward), and dots sharing an operand (differentiated as the one dot they run as). `leaves` are the
/// differentiated tensors.
pub(crate) fn substitute<'py>(tape: Vec<Any<'py>>, leaves: &[Any<'py>]) -> PyResult<Vec<Any<'py>>> {
    let tape = attention::substitute(tape)?;
    let tape = rms_norm::substitute(tape)?;
    let tape = cross_entropy::substitute(tape)?;
    dots::substitute(tape, leaves)
}

/// The cotangents of `fused`'s inputs (None for none) from those of its outputs.
pub(crate) fn backward<'py>(
    fused: &Bound<'py, Fused>,
    cts: Vec<T<'py>>,
) -> PyResult<Vec<Option<T<'py>>>> {
    match &fused.borrow().kind {
        Kind::Attention(a) => a.backward(&cts[0]),
        Kind::CrossEntropy(c) => c.backward(&cts[0]),
        Kind::Dots(d) => d.backward(&cts),
    }
}

/// Graph value `var` as a traced tensor.
pub(super) fn value(py: Python<'_>, var: Var) -> PyResult<T<'_>> {
    TracedTensor::create(&current_graph(py)?, var, None)
}

/// The output var of tape entry `entry`, None for a node of several outputs.
pub(super) fn out_of(entry: &Any<'_>) -> PyResult<Option<Var>> {
    let out = entry.get_item(3)?;

    match out.is_instance_of::<PyTuple>() {
        true => Ok(None),
        false => Ok(Some(out.extract()?)),
    }
}

/// `tape` with `node` where `out`'s entry was, the entries of `members` (but `out`'s) dropped.
pub(super) fn replaced<'py>(
    tape: Vec<Any<'py>>,
    members: &[Var],
    out: Var,
    node: &Any<'py>,
) -> PyResult<Vec<Any<'py>>> {
    let mut kept = Vec::with_capacity(tape.len());

    for e in tape {
        match out_of(&e)? {
            Some(v) if v == out => kept.push(node.clone()),
            Some(v) if members.contains(&v) => {}
            _ => kept.push(e),
        }
    }

    Ok(kept)
}

/// Whether every var of `members` has a single-output entry on `tape`.
pub(super) fn recorded(tape: &[Any<'_>], members: &[Var]) -> PyResult<bool> {
    let mut outs = std::collections::HashSet::new();

    for e in tape {
        if let Some(v) = out_of(e)? {
            outs.insert(v);
        }
    }

    Ok(members.iter().all(|v| outs.contains(v)))
}

/// A fused node's tape entry: `(FUSED, inputs, fused, outputs)`.
pub(super) fn entry<'py>(
    py: Python<'py>,
    inputs: &[Var],
    kind: Kind,
    outputs: &[Var],
) -> PyResult<Any<'py>> {
    let fused = Bound::new(py, Fused { kind })?;
    Ok((
        FUSED,
        PyList::new(py, inputs)?,
        fused,
        PyTuple::new(py, outputs)?,
    )
        .into_pyobject(py)?
        .into_any())
}

/// A dot of `x` and `y` contracting `(xc, yc)` over batch dimensions `(xb, yb)`, accumulated (and output) in
/// `accum`.
pub(super) fn dot<'py>(
    x: &T<'py>,
    y: &T<'py>,
    (xc, yc): (&[usize], &[usize]),
    (xb, yb): (&[usize], &[usize]),
    accum: DType,
) -> PyResult<T<'py>> {
    let p = Primitive::DotGeneral {
        lhs_contracting: xc.to_vec(),
        rhs_contracting: yc.to_vec(),
        lhs_batch: xb.to_vec(),
        rhs_batch: yb.to_vec(),
        accum_dtype: accum,
        output_dtype: accum,
    };

    r::binary(p, x, y)
}

/// `x` cast to `dtype` unless it has it.
pub(super) fn to<'py>(x: &T<'py>, dtype: DType) -> PyResult<T<'py>> {
    match r::dtype_of(x)? == dtype {
        true => Ok(x.clone()),
        false => r::cast(x, dtype),
    }
}

/// `x` reshaped to `shape` (the primitive: no view).
pub(super) fn reshape<'py>(x: &T<'py>, shape: &[usize]) -> PyResult<T<'py>> {
    r::unary(
        Primitive::Reshape {
            new_sizes: shape.to_vec(),
        },
        x,
    )
}

/// `x` broadcast to `shape`, dimension `i` going to `dims[i]`.
pub(super) fn broadcast_in_dim<'py>(
    x: &T<'py>,
    shape: &[usize],
    dims: &[usize],
) -> PyResult<T<'py>> {
    let p = Primitive::BroadcastInDim {
        shape: shape.to_vec(),
        broadcast_dimensions: dims.to_vec(),
    };

    r::unary(p, x)
}

/// `x`'s dimensions permuted.
pub(super) fn transpose<'py>(x: &T<'py>, permutation: &[usize]) -> PyResult<T<'py>> {
    r::unary(
        Primitive::Transpose {
            permutation: permutation.to_vec(),
        },
        x,
    )
}

/// A tensor of `shape` and `dtype` filled with float `value`.
pub(super) fn full<'py>(
    py: Python<'py>,
    shape: &[usize],
    value: f64,
    dtype: DType,
) -> PyResult<T<'py>> {
    r::full(py, shape, Scalar::Float(value), dtype)
}

/// `input` where `condition`, else `other`, broadcast together (`F.where`).
pub(super) fn where_<'py>(
    condition: &T<'py>,
    input: Any<'py>,
    other: Any<'py>,
) -> PyResult<T<'py>> {
    let dtype = r::common_dtype("where", &[input.clone(), other.clone()])?;
    let input = r::as_tensor(input, &dtype, "where")?;
    let other = r::as_tensor(other, &dtype, "where")?;
    let b = r::broadcast("where", vec![condition.clone(), input, other])?;
    r::select(&b[0], &b[1], &b[2])
}

/// The dimensions of a dot operand of `rank` in none of `used`.
pub(super) fn free(rank: usize, used: &[&[usize]]) -> Vec<usize> {
    (0..rank)
        .filter(|d| used.iter().all(|u| !u.contains(d)))
        .collect()
}
