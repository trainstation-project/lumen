use super::*;

#[pyclass(module = "lumen.graph.tracing._C", dict, unsendable)]
pub(crate) struct MadeGraph {
    fn_: Py<PyAny>,
}

#[pymethods]
impl MadeGraph {
    #[pyo3(signature = (*args))]
    fn __call__<'py>(&self, args: Bound<'py, PyTuple>) -> PyResult<Any<'py>> {
        let py = args.py();
        let args: Vec<Any<'py>> = args.iter().collect();
        let device = device_of(&args)?.into_pyobject(py)?.into_any();
        let (dynamic, pinned, proven) = (PySet::empty(py)?, PySet::empty(py)?, PySet::empty(py)?);
        settled(
            self.fn_.bind(py),
            &args,
            &device,
            &dynamic,
            &pinned,
            &proven,
            true,
            false,
        )?
        .get_item(0)
    }
}

#[pyfunction]
pub(super) fn make_graph<'py>(fn_: Any<'py>) -> PyResult<Bound<'py, MadeGraph>> {
    let py = fn_.py();
    let g = Bound::new(
        py,
        MadeGraph {
            fn_: fn_.clone().unbind(),
        },
    )?;
    module(py, "functools")?.call_method1("update_wrapper", (&g, &fn_))?;
    Ok(g)
}
