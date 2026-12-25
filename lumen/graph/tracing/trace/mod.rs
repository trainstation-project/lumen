mod compile;
mod host;
pub(crate) mod ops;
pub(crate) mod rules;
pub(crate) mod tensor;

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::prims;
use crate::graph::ir::python::PyGraph;
use crate::graph::{Range, Var, intern, intern_scope};

#[pyclass(module = "lumen.graph.tracing._C", unsendable, get_all)]
pub(crate) struct Trace {
    graph: Py<PyAny>,
    device: Py<PyAny>,
    host: Py<PyAny>,
    rng: Py<PyDict>,
    tape: Py<PyList>,
    leaves: Py<PyList>,
    effects: Py<PyList>,
    sources: Py<PyDict>,
}

impl Trace {
    /// The graph (a `Graph`, or a graph-like such as a pallas kernel).
    pub(crate) fn graph<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.graph.bind(py).clone()
    }

    /// The host graph, None without one.
    pub(crate) fn host<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyAny>> {
        Some(self.host.bind(py).clone()).filter(|h| !h.is_none())
    }
}

thread_local! {
    /// The open traces, innermost last.
    static TRACES: RefCell<Vec<Py<Trace>>> = const { RefCell::new(Vec::new()) };
    /// The open tapes: each traced node is appended to every one.
    static TAPES: RefCell<Vec<Py<PyList>>> = const { RefCell::new(Vec::new()) };
}

/// The number of `record_function` ranges opened so far: each range's call, telling calls of one name apart.
static CALLS: AtomicU64 = AtomicU64::new(0);

/// The innermost open trace, None outside one.
pub(crate) fn current(py: Python<'_>) -> Option<Bound<'_, Trace>> {
    TRACES.with_borrow(|t| t.last().map(|t| t.bind(py).clone()))
}

/// The directory of the `lumen` package: source lines skip its frames.
fn package(py: Python<'_>) -> PyResult<&str> {
    static PACKAGE: PyOnceLock<String> = PyOnceLock::new();

    PACKAGE
        .get_or_try_init(py, || {
            let file: String = py.import("lumen")?.getattr("__file__")?.extract()?;
            let dir = std::path::Path::new(&file)
                .parent()
                .expect("lumen's directory");
            Ok::<_, PyErr>(dir.to_string_lossy().into_owned())
        })
        .map(String::as_str)
}

/// The innermost Python frame outside the `lumen` package: its file and line, None if every frame is lumen's.
fn source(py: Python<'_>) -> PyResult<Option<(String, u32)>> {
    let package = package(py)?;
    let mut frame = py.import("sys")?.call_method1("_getframe", (0,))?;

    while !frame.is_none() {
        let file: String = frame.getattr("f_code")?.getattr("co_filename")?.extract()?;

        if !file.starts_with(package) {
            return Ok(Some((file, frame.getattr("f_lineno")?.extract()?)));
        }

        frame = frame.getattr("f_back")?;
    }

    Ok(None)
}

/// Records node `var = name(inputs, **params)` of the innermost trace: on each open tape, and its source line (the
/// innermost frame outside lumen) in the trace's sources and graph.
/// `params` is called only when a tape is open.
pub(crate) fn record<'py>(
    py: Python<'py>,
    name: &str,
    inputs: &[Var],
    params: impl FnOnce() -> PyResult<Bound<'py, PyDict>>,
    var: Var,
) -> PyResult<()> {
    let tapes = TAPES.with_borrow(|t| t.iter().map(|t| t.clone_ref(py)).collect::<Vec<_>>());

    if !tapes.is_empty() {
        let entry = (name, PyList::new(py, inputs)?, params()?, var).into_pyobject(py)?;

        for tape in tapes {
            tape.bind(py).append(&entry)?;
        }
    }

    let Some(trace) = current(py) else {
        return Ok(());
    };

    if let Some((file, line)) = source(py)? {
        let trace = trace.borrow();
        trace.sources.bind(py).set_item(var, (&file, line))?;

        // A graph-like (a pallas kernel) keeps no source lines.
        if let Ok(g) = trace.graph(py).cast::<PyGraph>() {
            let lines = crate::graph::intern_lines(&[(intern(file), line)]);
            g.borrow_mut().inner.set_sources(var, lines);
        }
    }

    Ok(())
}

/// The innermost trace's graph, if it is a `Graph`.
fn traced_graph(py: Python<'_>) -> Option<Bound<'_, PyGraph>> {
    let trace = current(py)?;
    let graph = trace.borrow().graph(py);
    graph.cast_into::<PyGraph>().ok()
}

#[pyfunction]
#[pyo3(signature = (graph, device = None, sources = None, tape = None, leaves = None, host = None))]
pub(crate) fn enter<'py>(
    py: Python<'py>,
    graph: Py<PyAny>,
    device: Option<Py<PyAny>>,
    sources: Option<Py<PyDict>>,
    tape: Option<Py<PyList>>,
    leaves: Option<Py<PyList>>,
    host: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, Trace>> {
    let rng = PyDict::new(py);
    rng.set_item("state", py.None())?;
    rng.set_item("drawn", 0)?;

    let tape = tape.unwrap_or_else(|| PyList::empty(py).unbind());

    let trace = Bound::new(
        py,
        Trace {
            graph,
            device: device.unwrap_or_else(|| py.None()),
            host: host.unwrap_or_else(|| py.None()),
            rng: rng.unbind(),
            tape: tape.clone_ref(py),
            leaves: leaves.unwrap_or_else(|| PyList::empty(py).unbind()),
            effects: PyList::empty(py).unbind(),
            sources: sources.unwrap_or_else(|| PyDict::new(py).unbind()),
        },
    )?;

    TRACES.with_borrow_mut(|t| t.push(trace.clone().unbind()));
    TAPES.with_borrow_mut(|t| t.push(tape));
    Ok(trace)
}

#[pyfunction]
pub(crate) fn exit() {
    TRACES.with_borrow_mut(|t| t.pop());
    TAPES.with_borrow_mut(|t| t.pop());
}

#[pyfunction]
fn current_trace(py: Python<'_>) -> Option<Bound<'_, Trace>> {
    current(py)
}

#[pyfunction]
pub(crate) fn current_graph(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    match current(py) {
        Some(t) => Ok(t.borrow().graph(py)),
        None => Err(PyRuntimeError::new_err(
            "lumen ops run only while tracing, inside a function passed to lumen.compile",
        )),
    }
}

#[pyfunction]
fn enter_scope(py: Python<'_>, name: String) {
    if let Some(g) = traced_graph(py) {
        let mut g = g.borrow_mut();
        let mut ranges = g.inner.scope.to_vec();

        ranges.push(Range {
            name: intern(name),
            call: CALLS.fetch_add(1, Ordering::Relaxed),
        });

        g.inner.set_scope(intern_scope(&ranges));
    }
}

#[pyfunction]
fn exit_scope(py: Python<'_>) {
    if let Some(g) = traced_graph(py) {
        let mut g = g.borrow_mut();
        let ranges = g.inner.scope;
        g.inner
            .set_scope(intern_scope(&ranges[..ranges.len().saturating_sub(1)]));
    }
}

#[pyfunction]
fn push_tape(tape: Py<PyList>) {
    TAPES.with_borrow_mut(|t| t.push(tape));
}

#[pyfunction]
fn pop_tape() {
    TAPES.with_borrow_mut(|t| t.pop());
}

#[pyfunction]
fn swap_tapes<'py>(py: Python<'py>, tapes: Vec<Py<PyList>>) -> PyResult<Bound<'py, PyTuple>> {
    let old = TAPES.with_borrow_mut(|t| std::mem::replace(t, tapes));
    PyTuple::new(py, old)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Trace>()?;
    m.add_class::<tensor::TracedTensor>()?;
    ops::register(m)?;
    compile::register(m)?;
    m.add_function(wrap_pyfunction!(enter, m)?)?;
    m.add_function(wrap_pyfunction!(exit, m)?)?;
    m.add_function(wrap_pyfunction!(current_trace, m)?)?;
    m.add_function(wrap_pyfunction!(current_graph, m)?)?;
    m.add_function(wrap_pyfunction!(enter_scope, m)?)?;
    m.add_function(wrap_pyfunction!(exit_scope, m)?)?;
    m.add_function(wrap_pyfunction!(push_tape, m)?)?;
    m.add_function(wrap_pyfunction!(pop_tape, m)?)?;
    m.add_function(wrap_pyfunction!(swap_tapes, m)?)?;
    Ok(())
}
