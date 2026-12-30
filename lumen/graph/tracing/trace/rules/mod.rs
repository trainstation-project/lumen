mod assign;
mod elementwise;
mod index;
mod promote;
mod shape;

pub(crate) use assign::*;
pub(crate) use elementwise::*;
pub(crate) use index::*;
pub(crate) use promote::*;
pub(crate) use shape::*;

use pyo3::prelude::*;

use super::prims::{Op, bound};
use super::tensor::{T, shape};
use crate::graph::Primitive;
use crate::tensor::python::parse_dtype;
use crate::{DType, Scalar};

pub(crate) type Any<'py> = Bound<'py, PyAny>;

pub(crate) fn emit<'py>(py: Python<'py>, p: Primitive, operands: &[&T<'py>]) -> PyResult<T<'py>> {
    let operands = operands.iter().map(|t| (*t).clone().into_any()).collect();
    Ok(bound(py, Op::Parsed(p), operands)?.cast_into()?)
}

pub(crate) fn dtype_of(t: &T<'_>) -> PyResult<DType> {
    parse_dtype(&t.borrow().dtype)
}

pub(crate) fn full<'py>(
    py: Python<'py>,
    shape: &[usize],
    value: Scalar,
    dtype: DType,
) -> PyResult<T<'py>> {
    let p = Primitive::Full {
        shape: shape.to_vec(),
        fill_value: value,
        dtype,
    };

    emit(py, p, &[])
}

pub(crate) fn full_like<'py>(like: &T<'py>, value: Scalar) -> PyResult<T<'py>> {
    full(like.py(), &shape(like), value, dtype_of(like)?)
}

pub(crate) fn binary<'py>(p: Primitive, x: &T<'py>, y: &T<'py>) -> PyResult<T<'py>> {
    emit(x.py(), p, &[x, y])
}

pub(crate) fn unary<'py>(p: Primitive, x: &T<'py>) -> PyResult<T<'py>> {
    emit(x.py(), p, &[x])
}

pub(crate) fn select<'py>(pred: &T<'py>, on_true: &T<'py>, on_false: &T<'py>) -> PyResult<T<'py>> {
    emit(pred.py(), Primitive::Select, &[pred, on_true, on_false])
}

pub(crate) fn cast<'py>(x: &T<'py>, dtype: DType) -> PyResult<T<'py>> {
    unary(Primitive::Cast { new_dtype: dtype }, x)
}

pub(crate) fn scalar(x: &Any<'_>) -> PyResult<Scalar> {
    if x.is_instance_of::<pyo3::types::PyBool>() {
        return Ok(Scalar::Bool(x.extract()?));
    }

    if x.is_instance_of::<pyo3::types::PyInt>() {
        return Ok(Scalar::Int(x.extract()?));
    }

    Ok(Scalar::Float(x.extract()?))
}

pub(crate) fn names_module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    py.import("lumen.tensor.names")
}
