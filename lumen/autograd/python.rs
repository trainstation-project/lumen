use std::collections::{HashMap, HashSet};

use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::rules;
use super::transforms::{self, Linear, Tracer, entries, vars};
use crate::graph::ir::python::PyGraph;
use crate::graph::{Primitive, Var};
use crate::tensor::python::parse_dtype;

#[pyclass(name = "Linear", module = "lumen", unsendable)]
pub(crate) struct PyLinear {
    inner: Linear,
}

#[pymethods]
impl PyLinear {
    fn __contains__(&self, var: Option<Var>) -> bool {
        var.is_some_and(|v| self.inner.vars.contains(&v))
    }

    #[getter]
    fn vars(&self) -> HashSet<Var> {
        self.inner.vars.clone()
    }

    fn __len__(&self) -> usize {
        self.inner.entries.len()
    }
}

#[pyfunction]
fn jvp(
    py: Python<'_>,
    graph: Py<PyGraph>,
    tape: &Bound<'_, PyAny>,
    tangents: &Bound<'_, PyDict>,
) -> PyResult<HashMap<Var, Var>> {
    let mut t = Tracer::new(py, graph);
    let mut tangents = vars(tangents)?;
    transforms::jvp_tape(&mut t, &entries(tape)?, &mut tangents, None)?;
    Ok(tangents)
}

#[pyfunction]
fn linearize(
    py: Python<'_>,
    graph: Py<PyGraph>,
    tape: &Bound<'_, PyAny>,
    seeds: &Bound<'_, PyDict>,
) -> PyResult<(PyLinear, HashMap<Var, Var>)> {
    let mut t = Tracer::new(py, graph);
    let (linear, tangents) = transforms::linearize(&mut t, &entries(tape)?, &vars(seeds)?)?;
    Ok((PyLinear { inner: linear }, tangents))
}

#[pyfunction]
fn backward_pass(
    py: Python<'_>,
    graph: Py<PyGraph>,
    linear: PyRef<'_, PyLinear>,
    cts: &Bound<'_, PyDict>,
) -> PyResult<HashMap<Var, Var>> {
    let mut t = Tracer::new(py, graph);
    let mut cts = vars(cts)?;
    transforms::backward_pass(&mut t, &linear.inner, &mut cts)?;
    Ok(cts)
}

#[pyfunction]
pub(crate) fn dot_general_transpose(
    py: Python<'_>,
    graph: Py<PyGraph>,
    ct: Var,
    x: Var,
    y: Var,
    lhs: bool,
    params: &Bound<'_, PyDict>,
) -> PyResult<Var> {
    let Primitive::DotGeneral {
        lhs_contracting: xc,
        rhs_contracting: yc,
        lhs_batch: xb,
        rhs_batch: yb,
        accum_dtype,
        ..
    } = crate::graph::ir::convert::primitive("dot_general", params)?
    else {
        unreachable!("a dot")
    };

    let mut t = Tracer::new(py, graph);

    let v = t.build(|b| match lhs {
        true => rules::dot_transpose_lhs(b, ct, x, y, ((&xc, &yc), (&xb, &yb)), accum_dtype, false),
        false => rules::dot_transpose_lhs(b, ct, y, x, ((&yc, &xc), (&yb, &xb)), accum_dtype, true),
    })?;

    t.flush()?;
    Ok(v)
}

#[pyfunction]
pub(crate) fn narrowed(py: Python<'_>, graph: Py<PyGraph>, ct: Var, dtype: &str) -> PyResult<Var> {
    let dtype = parse_dtype(dtype)?;
    let mut t = Tracer::new(py, graph);
    let v = t.build(|b| rules::narrowed(b, ct, dtype))?;
    t.flush()?;
    Ok(v)
}

#[pyfunction]
fn substitute<'py>(
    tape: Vec<Bound<'py, PyAny>>,
    leaves: Vec<Bound<'py, PyAny>>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    super::fused::substitute(tape, &leaves)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<super::fused::Fused>()?;
    m.add_function(wrap_pyfunction!(substitute, m)?)?;
    m.add_class::<PyLinear>()?;
    m.add_function(wrap_pyfunction!(jvp, m)?)?;
    m.add_function(wrap_pyfunction!(linearize, m)?)?;
    m.add_function(wrap_pyfunction!(backward_pass, m)?)?;
    m.add_function(wrap_pyfunction!(dot_general_transpose, m)?)?;
    m.add_function(wrap_pyfunction!(narrowed, m)?)
}
