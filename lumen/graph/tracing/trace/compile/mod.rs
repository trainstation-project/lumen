//! `lumen.compile`: a function traced into a graph (`_trace`, retraced until its scalars settle: `_settled`) and
//! compiled into a plan per input signature (`Compiled`), each call running its signature's plan, and `make_graph`.

use pyo3::exceptions::{PyException, PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PySet, PyString, PyTuple, PyType};

use super::host::Host;
use super::ops::{Any, as_tensor, tree_leaves, tree_map};
use super::tensor::{T, TracedTensor, device_type, renamed, var_of};
use super::{Trace, enter, exit};
use crate::graph::Var;
use crate::graph::ir::python::PyGraph;
use crate::tensor::python::PyTensor;

mod scalars;
mod trace;
mod walk;
mod compiled;
mod prepare;
mod call;
mod run;
mod planned;
mod make_graph;
mod context;

use scalars::*;
use trace::*;
use walk::*;
use compiled::*;
use prepare::*;
use call::*;
use run::*;
use planned::*;
use make_graph::*;
use context::*;

/// The kinds of plan inputs that are runtime scalars: an int or float argument, a value the host computes from them,
/// and the random state.
const SCALARS: [&str; 3] = ["scalar", "hoisted", "rng"];

/// Python module `name`.
fn module<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyModule>> {
    py.import(name)
}

/// The `Tensor` class.
fn tensor_class(py: Python<'_>) -> Bound<'_, PyType> {
    py.get_type::<PyTensor>()
}

/// Whether `x` is a `Tensor` (or a subclass: `isinstance`).
fn is_tensor(x: &Any<'_>) -> bool {
    x.cast::<PyTensor>().is_ok()
}

/// Whether `x`'s type is exactly `Tensor`.
fn exactly_tensor(x: &Any<'_>) -> bool {
    x.get_type().is(tensor_class(x.py()))
}

/// The Python value of `x`'s type for comparing types (`type(x)`).
fn type_of<'py>(x: &Any<'py>) -> Bound<'py, PyType> {
    x.get_type()
}

/// Device `d` (a string or a `lumen.device`) as `"type:index"`.
fn device_name(d: &Any<'_>) -> PyResult<String> {
    let d = match d.is_instance_of::<PyString>() {
        true => module(d.py(), "lumen.device")?.getattr("device")?.call1((d,))?,
        false => d.clone(),
    };

    let index = d.getattr("index")?;
    let index: i64 = match index.is_truthy()? {
        true => index.extract()?,
        false => 0,
    };

    Ok(format!("{}:{index}", d.getattr("type")?.str()?))
}

/// Whether calls on `target` replay as CUDA graphs: `config.compiler.cuda_graphs` on CUDA with the Triton backend.
pub(crate) fn graphed(target: &Any<'_>) -> PyResult<bool> {
    if device_type(target)?.as_deref() != Some("cuda") {
        return Ok(false);
    }

    let compiler = module(target.py(), "lumen.config._C")?.getattr("config")?.getattr("compiler")?;
    Ok(compiler.getattr("cuda_graphs")?.is_truthy()? && compiler.getattr("use_triton_backend")?.is_truthy()?)
}

/// `repr(config.compiler)`, the flags plans are compiled with, cached by the config's version.
fn compiler_flags(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    static FLAGS: PyOnceLock<Py<PyList>> = PyOnceLock::new();

    let cache = FLAGS
        .get_or_init(py, || {
            PyList::new(py, [py.None(), py.None()]).expect("a list").unbind()
        })
        .bind(py);

    let compiler = module(py, "lumen.config._C")?.getattr("config")?.getattr("compiler")?;
    let version = compiler.getattr("_version")?;

    if !cache.get_item(0)?.eq(&version)? {
        cache.set_item(0, version)?;
        cache.set_item(1, compiler.repr()?)?;
    }

    cache.get_item(1)
}

/// Where a function of `args` runs: `device`, or the first tensor argument with data's, or the meta device if all
/// are meta, or the CPU.
fn device_of(args: &[Any<'_>]) -> PyResult<String> {
    let tensors: Vec<&Any<'_>> = args.iter().filter(|a| is_tensor(a)).collect();

    for t in &tensors {
        let d = t.getattr("device")?;

        if device_type(&d)?.as_deref() != Some("meta") {
            return Ok(d.str()?.to_string());
        }
    }

    Ok(match tensors.is_empty() {
        true => "cpu:0".into(),
        false => "meta:0".into(),
    })
}

/// Adds `compile` and its parts to `lumen.graph.tracing._C`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("_MODULE_WALKS", module(py, "weakref")?.getattr("WeakKeyDictionary")?.call0()?)?;
    m.add_class::<Compiled>()?;
    m.add_class::<MadeGraph>()?;
    m.add_class::<Tracing>()?;
    m.add_class::<Runtime>()?;
    m.add_class::<Structure>()?;
    m.add_class::<Host>()?;
    m.add_function(wrap_pyfunction!(compiled::compile, m)?)?;
    m.add_function(wrap_pyfunction!(make_graph::make_graph, m)?)?;
    m.add_function(wrap_pyfunction!(context::tracing, m)?)?;
    m.add_function(wrap_pyfunction!(context::keep, m)?)?;
    m.add_function(wrap_pyfunction!(trace::trace_py, m)?)?;
    m.add_function(wrap_pyfunction!(trace::settled_py, m)?)?;
    m.add_function(wrap_pyfunction!(scalars::runtime_py, m)?)?;
    m.add_function(wrap_pyfunction!(walk::_field_names, m)?)?;
    Ok(())
}
