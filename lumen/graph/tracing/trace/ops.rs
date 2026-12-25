use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use super::tensor::{T, TracedTensor};
use super::{current, prims};

use super::rules;

pub(crate) use super::rules::{Any, as_tensor, lift};

/// `dot_general` of `lhs` and `rhs` accumulated in `accum_dtype`, then cast to `output_dtype` (the operands' or
/// `accum_dtype`) if it differs.
fn dot<'py>(
    lhs: Any<'py>,
    rhs: Any<'py>,
    dimension_numbers: Any<'py>,
    accum: &str,
    output: &str,
) -> PyResult<Any<'py>> {
    let py = lhs.py();
    let dtype_of = |x: &Any<'py>| -> PyResult<String> { x.getattr("dtype")?.extract() };
    let (l, r) = (dtype_of(&lhs)?, dtype_of(&rhs)?);

    if output != l && output != r && output != accum {
        return Err(PyValueError::new_err(format!(
            "dot_general: outputs the operands' dtype or accum_dtype ({accum}): got output_dtype {output} for {l}"
        )));
    }

    let out = prims::dot_general(
        lhs,
        rhs,
        dimension_numbers,
        accum.into_pyobject(py)?.into_any(),
    )?;

    match output == accum {
        true => Ok(out),
        false => prims::cast(out, output.into_pyobject(py)?.into_any()),
    }
}

/// `x` with each traced tensor in it (through modules, lists and tuples) replaced by `f(t)`.
pub(crate) fn tree_map<'py>(
    x: &Any<'py>,
    f: &mut dyn FnMut(Any<'py>) -> PyResult<Any<'py>>,
) -> PyResult<Any<'py>> {
    let py = x.py();

    if x.cast::<TracedTensor>().is_ok() {
        return f(x.clone());
    }

    let module = py.import("lumen.nn")?.getattr("Module")?;

    if x.is_instance(&module)? {
        let dataclasses = py.import("dataclasses")?;
        let fields = PyDict::new(py);

        for field in dataclasses.call_method1("fields", (x,))?.try_iter()? {
            let name = field?.getattr("name")?;
            let value = x.getattr(name.cast::<PyString>()?)?;
            fields.set_item(&name, tree_map(&value, f)?)?;
        }

        return dataclasses.call_method("replace", (x,), Some(&fields));
    }

    if x.is_instance_of::<PyList>() || x.is_instance_of::<PyTuple>() {
        let items = x
            .try_iter()?
            .map(|v| tree_map(&v?, f))
            .collect::<PyResult<Vec<_>>>()?;

        return x.get_type().call1((PyList::new(py, items)?,));
    }

    Ok(x.clone())
}

/// The traced tensors in `x`, in `tree_map`'s order.
pub(crate) fn tree_leaves<'py>(x: &Any<'py>) -> PyResult<Vec<Any<'py>>> {
    let mut leaves = Vec::new();

    tree_map(x, &mut |t| {
        leaves.push(t.clone());
        Ok(t)
    })?;

    Ok(leaves)
}

#[pyfunction]
fn _is_float(dtype: &str) -> bool {
    rules::is_float(dtype)
}

#[pyfunction]
fn _accum_dtype(dtype: &str) -> String {
    rules::accum_dtype(dtype).to_string()
}

#[pyfunction]
fn _lift(x: Any<'_>) -> PyResult<Any<'_>> {
    lift(x)
}

#[pyfunction]
fn _require_float<'py>(x: Any<'py>, op: &str) -> PyResult<Any<'py>> {
    rules::require_float(&x.getattr("dtype")?.extract::<String>()?, op)?;
    Ok(x)
}

#[pyfunction]
fn _common_dtype(op: &str, operands: Vec<Any<'_>>) -> PyResult<String> {
    rules::common_dtype(op, &operands)
}

#[pyfunction]
fn _as_tensor<'py>(x: Any<'py>, dtype: &str, op: &str) -> PyResult<T<'py>> {
    as_tensor(x, dtype, op)
}

#[pyfunction]
#[pyo3(signature = (*shapes))]
fn _broadcast_shapes<'py>(
    py: Python<'py>,
    shapes: Vec<Vec<usize>>,
) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, rules::broadcast_shapes(&shapes)?)
}

#[pyfunction]
fn _broadcast_to<'py>(x: T<'py>, shape: Vec<usize>) -> PyResult<T<'py>> {
    rules::broadcast_to(&x, &shape)
}

#[pyfunction]
fn _union<'py>(
    py: Python<'py>,
    op: &str,
    named: Vec<T<'py>>,
) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyTuple>)> {
    let (names, sizes) = rules::union(op, &named)?;
    Ok((PyTuple::new(py, names)?, PyTuple::new(py, sizes)?))
}

#[pyfunction]
#[pyo3(signature = (op, *tensors))]
fn _broadcast<'py>(op: &str, tensors: Vec<T<'py>>) -> PyResult<Vec<T<'py>>> {
    rules::broadcast(op, tensors)
}

#[pyfunction]
#[pyo3(signature = (prim, *operands))]
fn _elementwise<'py>(prim: Any<'py>, operands: Vec<Any<'py>>) -> PyResult<Any<'py>> {
    let name: String = prim.getattr("__name__")?.extract()?;
    let tensors = rules::operands(name.trim_start_matches('_'), &operands)?;
    let out = prim.call1(PyTuple::new(prim.py(), tensors)?)?;
    out.setattr("weak", rules::all_weak(&operands))?;
    Ok(out)
}

#[pyfunction(name = "_min")]
fn min_py<'py>(x: T<'py>, y: T<'py>) -> PyResult<T<'py>> {
    rules::min(&x, &y)
}

#[pyfunction(name = "_le")]
fn le_py<'py>(x: T<'py>, y: T<'py>) -> PyResult<T<'py>> {
    rules::le(&x, &y)
}

#[pyfunction(name = "_gt")]
fn gt_py<'py>(x: T<'py>, y: T<'py>) -> PyResult<T<'py>> {
    rules::gt(&x, &y)
}

#[pyfunction(name = "_ge")]
fn ge_py<'py>(x: T<'py>, y: T<'py>) -> PyResult<T<'py>> {
    rules::ge(&x, &y)
}

#[pyfunction(name = "_ne")]
fn ne_py<'py>(x: T<'py>, y: T<'py>) -> PyResult<T<'py>> {
    rules::ne(&x, &y)
}

#[pyfunction]
fn _true_div<'py>(x: Any<'py>, y: Any<'py>) -> PyResult<T<'py>> {
    rules::true_div(x, y)
}

#[pyfunction]
#[pyo3(signature = (dim, ndim, names = None))]
fn _dim(dim: Any<'_>, ndim: usize, names: Option<Any<'_>>) -> PyResult<usize> {
    let py = dim.py();
    rules::dim(
        &dim,
        ndim,
        &names.unwrap_or_else(|| py.None().into_bound(py)),
    )
}

#[pyfunction]
#[pyo3(signature = (dim, ndim, names = None))]
fn _dims<'py>(
    dim: Any<'py>,
    ndim: usize,
    names: Option<Any<'py>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = dim.py();
    let names = names.unwrap_or_else(|| py.None().into_bound(py));
    PyTuple::new(py, rules::dims(&dim, ndim, &names)?)
}

#[pyfunction]
fn _dot<'py>(
    lhs: Any<'py>,
    rhs: Any<'py>,
    dimension_numbers: Any<'py>,
    accum_dtype: &str,
    output_dtype: &str,
) -> PyResult<Any<'py>> {
    dot(lhs, rhs, dimension_numbers, accum_dtype, output_dtype)
}

#[pyfunction]
fn _with_names<'py>(out: T<'py>, names: Any<'py>, x: Option<T<'py>>) -> PyResult<T<'py>> {
    rules::with_names(out, names, x.as_ref())
}

#[pyfunction]
fn _renamed<'py>(x: T<'py>, names: Any<'py>) -> PyResult<T<'py>> {
    rules::renamed(&x, names)
}

#[pyfunction]
fn _view_as<'py>(
    x: T<'py>,
    names: Any<'py>,
    placement: Any<'py>,
    shape: Vec<usize>,
) -> PyResult<T<'py>> {
    rules::view_as(&x, names, placement, shape)
}

#[pyfunction]
fn _like<'py>(t: Any<'py>, reference: T<'py>, op: &str) -> PyResult<Any<'py>> {
    rules::like(t, &reference, op)
}

#[pyfunction]
fn _tree_map<'py>(f: Any<'py>, x: Any<'py>) -> PyResult<Any<'py>> {
    tree_map(&x, &mut |t| f.call1((t,)))
}

#[pyfunction]
fn _tree_leaves<'py>(x: Any<'py>) -> PyResult<Vec<Any<'py>>> {
    tree_leaves(&x)
}

#[pyfunction]
fn _random_bits<'py>(py: Python<'py>, shape: Vec<usize>) -> PyResult<Any<'py>> {
    let trace = current(py).ok_or_else(|| {
        PyRuntimeError::new_err(
            "lumen ops run only while tracing, inside a function passed to lumen.compile",
        )
    })?;

    let (graph, rng) = {
        let t = trace.borrow();
        (t.graph.bind(py).clone(), t.rng.bind(py).clone())
    };

    let state_of = |rng: &Bound<'py, PyDict>| -> PyResult<Any<'py>> {
        Ok(rng.get_item("state")?.expect("the random state"))
    };

    if state_of(&rng)?.is_none() {
        let mut state = Vec::new();

        for _ in 0..2 {
            let var = graph
                .call_method1("input", ("uint64", PyList::empty(py)))?
                .extract()?;
            state.push(TracedTensor::create(&graph, var, None)?);
        }

        rng.set_item("state", PyList::new(py, state)?)?;
    }

    let offset = rng.get_item("drawn")?.expect("the draw count");
    let drawn: usize = offset.extract()?;
    rng.set_item("drawn", drawn + shape.iter().product::<usize>())?;

    let state = state_of(&rng)?;
    prims::random_bits(
        state.get_item(0)?,
        state.get_item(1)?,
        PyTuple::new(py, &shape)?.into_any(),
        offset,
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_is_float, m)?)?;
    m.add_function(wrap_pyfunction!(_accum_dtype, m)?)?;
    m.add_function(wrap_pyfunction!(_lift, m)?)?;
    m.add_function(wrap_pyfunction!(_require_float, m)?)?;
    m.add_function(wrap_pyfunction!(_common_dtype, m)?)?;
    m.add_function(wrap_pyfunction!(_as_tensor, m)?)?;
    m.add_function(wrap_pyfunction!(_broadcast_shapes, m)?)?;
    m.add_function(wrap_pyfunction!(_broadcast_to, m)?)?;
    m.add_function(wrap_pyfunction!(_union, m)?)?;
    m.add_function(wrap_pyfunction!(_broadcast, m)?)?;
    m.add_function(wrap_pyfunction!(_elementwise, m)?)?;
    m.add_function(wrap_pyfunction!(min_py, m)?)?;
    m.add_function(wrap_pyfunction!(le_py, m)?)?;
    m.add_function(wrap_pyfunction!(gt_py, m)?)?;
    m.add_function(wrap_pyfunction!(ge_py, m)?)?;
    m.add_function(wrap_pyfunction!(ne_py, m)?)?;
    m.add_function(wrap_pyfunction!(_true_div, m)?)?;
    m.add_function(wrap_pyfunction!(_dim, m)?)?;
    m.add_function(wrap_pyfunction!(_dims, m)?)?;
    m.add_function(wrap_pyfunction!(_dot, m)?)?;
    m.add_function(wrap_pyfunction!(_with_names, m)?)?;
    m.add_function(wrap_pyfunction!(_renamed, m)?)?;
    m.add_function(wrap_pyfunction!(_view_as, m)?)?;
    m.add_function(wrap_pyfunction!(_like, m)?)?;
    m.add_function(wrap_pyfunction!(_tree_map, m)?)?;
    m.add_function(wrap_pyfunction!(_tree_leaves, m)?)?;
    m.add_function(wrap_pyfunction!(_random_bits, m)?)?;
    Ok(())
}
