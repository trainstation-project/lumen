use pyo3::exceptions::{PyException, PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PySet, PyString, PyTuple, PyType};

use super::host::Host;
use super::ops::{Any, as_tensor, tree_leaves, tree_map};
use super::rules::{device_type, renamed};
use super::tensor::{T, TracedTensor, var_of};
use super::{Trace, enter, exit};
use crate::graph::Var;
use crate::graph::ir::python::PyGraph;
use crate::tensor::python::PyTensor;

mod call;
mod compiled;
mod context;
mod make_graph;
mod planned;
mod prepare;
mod run;
mod scalars;
mod trace;
mod walk;

use call::*;
use compiled::*;
use context::*;
use make_graph::*;
use planned::*;
use prepare::*;
use run::*;
use scalars::*;
use trace::*;
use walk::*;

/// The kinds of plan inputs that are runtime scalars: an int or float argument, a value the host computes from them,
/// and the random state.
const SCALARS: [&str; 3] = ["scalar", "hoisted", "rng"];

fn module<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyModule>> {
    py.import(name)
}

fn tensor_class(py: Python<'_>) -> Bound<'_, PyType> {
    py.get_type::<PyTensor>()
}

fn is_tensor(x: &Any<'_>) -> bool {
    x.cast::<PyTensor>().is_ok()
}

fn exactly_tensor(x: &Any<'_>) -> bool {
    x.get_type().is(tensor_class(x.py()))
}

fn type_of<'py>(x: &Any<'py>) -> Bound<'py, PyType> {
    x.get_type()
}

fn device_name(d: &Any<'_>) -> PyResult<String> {
    let d = match d.is_instance_of::<PyString>() {
        true => module(d.py(), "lumen.device")?
            .getattr("device")?
            .call1((d,))?,
        false => d.clone(),
    };

    let index = d.getattr("index")?;
    let index: i64 = match index.is_truthy()? {
        true => index.extract()?,
        false => 0,
    };

    Ok(format!("{}:{index}", d.getattr("type")?.str()?))
}

pub(crate) fn graphed(target: &Any<'_>) -> PyResult<bool> {
    if device_type(target)?.as_deref() != Some("cuda") {
        return Ok(false);
    }

    let compiler = module(target.py(), "lumen.config._C")?
        .getattr("config")?
        .getattr("compiler")?;
    Ok(compiler.getattr("cuda_graphs")?.is_truthy()?
        && compiler.getattr("use_triton_backend")?.is_truthy()?)
}

fn compiler_flags(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    static FLAGS: PyOnceLock<Py<PyList>> = PyOnceLock::new();

    let cache = FLAGS
        .get_or_init(py, || {
            PyList::new(py, [py.None(), py.None()])
                .expect("a list")
                .unbind()
        })
        .bind(py);

    let compiler = module(py, "lumen.config._C")?
        .getattr("config")?
        .getattr("compiler")?;
    let version = compiler.getattr("_version")?;

    if !cache.get_item(0)?.eq(&version)? {
        cache.set_item(0, version)?;
        cache.set_item(1, compiler.repr()?)?;
    }

    cache.get_item(1)
}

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

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add(
        "_MODULE_WALKS",
        module(py, "weakref")?
            .getattr("WeakKeyDictionary")?
            .call0()?,
    )?;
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
