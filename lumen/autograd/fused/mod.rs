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

pub(crate) const FUSED: &str = "autograd.Fused";

pub(crate) enum Kind {
    Attention(Box<attention::Attention>),
    CrossEntropy(cross_entropy::LinearCrossEntropy),
    Dots(dots::MergedDot),
}

#[pyclass(module = "lumen.autograd._C", unsendable)]
pub(crate) struct Fused {
    pub(crate) kind: Kind,
}

pub(crate) fn substitute<'py>(tape: Vec<Any<'py>>, leaves: &[Any<'py>]) -> PyResult<Vec<Any<'py>>> {
    let tape = attention::substitute(tape)?;
    let tape = rms_norm::substitute(tape)?;
    let tape = cross_entropy::substitute(tape)?;
    dots::substitute(tape, leaves)
}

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

pub(super) fn value(py: Python<'_>, var: Var) -> PyResult<T<'_>> {
    TracedTensor::create(&current_graph(py)?, var, None)
}

pub(super) fn out_of(entry: &Any<'_>) -> PyResult<Option<Var>> {
    let out = entry.get_item(3)?;

    match out.is_instance_of::<PyTuple>() {
        true => Ok(None),
        false => Ok(Some(out.extract()?)),
    }
}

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

pub(super) fn recorded(tape: &[Any<'_>], members: &[Var]) -> PyResult<bool> {
    let mut outs = std::collections::HashSet::new();

    for e in tape {
        if let Some(v) = out_of(e)? {
            outs.insert(v);
        }
    }

    Ok(members.iter().all(|v| outs.contains(v)))
}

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

pub(super) fn to<'py>(x: &T<'py>, dtype: DType) -> PyResult<T<'py>> {
    match r::dtype_of(x)? == dtype {
        true => Ok(x.clone()),
        false => r::cast(x, dtype),
    }
}

pub(super) fn reshape<'py>(x: &T<'py>, shape: &[usize]) -> PyResult<T<'py>> {
    r::unary(
        Primitive::Reshape {
            new_sizes: shape.to_vec(),
        },
        x,
    )
}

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

pub(super) fn transpose<'py>(x: &T<'py>, permutation: &[usize]) -> PyResult<T<'py>> {
    r::unary(
        Primitive::Transpose {
            permutation: permutation.to_vec(),
        },
        x,
    )
}

pub(super) fn full<'py>(
    py: Python<'py>,
    shape: &[usize],
    value: f64,
    dtype: DType,
) -> PyResult<T<'py>> {
    r::full(py, shape, Scalar::Float(value), dtype)
}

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

pub(super) fn free(rank: usize, used: &[&[usize]]) -> Vec<usize> {
    (0..rank)
        .filter(|d| used.iter().all(|u| !u.contains(d)))
        .collect()
}
