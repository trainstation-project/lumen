use super::*;

#[pyclass(module = "lumen.graph.tracing._C", unsendable)]
pub(crate) struct Tracing {
    args: Py<PyTuple>,
}

#[pymethods]
impl Tracing {
    fn __enter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Trace>> {
        let args = self.args.bind(py);
        let arg = |i: usize| -> PyResult<Option<Any<'py>>> {
            let a = args.get_item(i)?;
            Ok((!a.is_none()).then_some(a))
        };

        enter(
            py,
            args.get_item(0)?.unbind(),
            arg(1)?.map(Bound::unbind),
            arg(2)?
                .map(|a| a.cast_into::<PyDict>())
                .transpose()?
                .map(Bound::unbind),
            arg(3)?
                .map(|a| a.cast_into::<PyList>())
                .transpose()?
                .map(Bound::unbind),
            arg(4)?
                .map(|a| a.cast_into::<PyList>())
                .transpose()?
                .map(Bound::unbind),
            arg(5)?.map(Bound::unbind),
        )
    }

    fn __exit__(&self, _ty: Any<'_>, _value: Any<'_>, _traceback: Any<'_>) -> bool {
        exit();
        false
    }
}

#[pyfunction]
#[pyo3(signature = (graph, device = None, sources = None, tape = None, leaves = None, host = None))]
pub(super) fn tracing<'py>(
    graph: Any<'py>,
    device: Option<Any<'py>>,
    sources: Option<Any<'py>>,
    tape: Option<Any<'py>>,
    leaves: Option<Any<'py>>,
    host: Option<Any<'py>>,
) -> PyResult<Tracing> {
    let py = graph.py();
    let none = || py.None().into_bound(py);

    let args = PyTuple::new(
        py,
        [
            graph,
            device.unwrap_or_else(none),
            sources.unwrap_or_else(none),
            tape.unwrap_or_else(none),
            leaves.unwrap_or_else(none),
            host.unwrap_or_else(none),
        ],
    )?;

    Ok(Tracing {
        args: args.unbind(),
    })
}

#[pyfunction]
pub(super) fn keep(x: Any<'_>) -> PyResult<()> {
    let py = x.py();
    let trace = crate::graph::tracing::trace::current(py).expect("keep inside a trace");
    trace.borrow().effects.bind(py).append(x)
}
