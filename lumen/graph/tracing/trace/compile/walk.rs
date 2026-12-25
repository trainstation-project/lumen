use super::*;

/// A module argument's walked structure: a tuple hashed once, since a cached walk is keyed into plans on every call.
#[pyclass(name = "_Structure", module = "lumen.graph.tracing._C", frozen)]
pub(crate) struct Structure {
    tuple: Py<PyTuple>,
    hash: isize,
}

#[pymethods]
impl Structure {
    #[new]
    fn new(tuple: Bound<'_, PyTuple>) -> PyResult<Self> {
        Ok(Structure {
            hash: tuple.hash()?,
            tuple: tuple.unbind(),
        })
    }

    fn __hash__(&self) -> isize {
        self.hash
    }

    fn __eq__(&self, other: &Any<'_>) -> PyResult<bool> {
        let py = other.py();

        match other.cast::<Structure>() {
            Ok(o) => self.tuple.bind(py).eq(o.get().tuple.bind(py)),
            Err(_) => self.tuple.bind(py).eq(other),
        }
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.tuple.bind(py).repr()?.to_string())
    }
}

#[pyfunction]
pub(super) fn _field_names<'py>(cls: Any<'py>) -> PyResult<Any<'py>> {
    static FIELDS: PyOnceLock<Py<PyDict>> = PyOnceLock::new();

    let py = cls.py();
    let cache = FIELDS.get_or_init(py, || PyDict::new(py).unbind()).bind(py);

    if let Some(names) = cache.get_item(&cls)? {
        return Ok(names);
    }

    let names = module(py, "dataclasses")?
        .call_method1("fields", (&cls,))?
        .try_iter()?
        .map(|f| f?.getattr("name"))
        .collect::<PyResult<Vec<_>>>()?;

    let names = PyTuple::new(py, names)?.into_any();
    cache.set_item(&cls, &names)?;
    Ok(names)
}

/// One pass over `args` (`_C.Walker.walk`): their structure, each scalar's `(slot, value)` and the modules' weights.
pub(super) fn walk<'py>(py: Python<'py>, args: &[Any<'py>]) -> PyResult<Bound<'py, PyTuple>> {
    static WALKER: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

    let walker = WALKER.get_or_try_init(py, || -> PyResult<Py<PyAny>> {
        let nn = module(py, "lumen.nn")?;
        let c = module(py, "lumen.graph.tracing._C")?;

        Ok(c.getattr("Walker")?
            .call1((
                nn.getattr("Module")?,
                nn.getattr("is_scalar")?,
                PyTuple::new(py, ["scalar"])?,
                c.getattr("_field_names")?,
                c.getattr("_Structure")?,
                c.getattr("_MODULE_WALKS")?,
            ))?
            .unbind())
    })?;

    walker
        .bind(py)
        .call_method1("walk", (PyTuple::new(py, args)?,))?
        .cast_into::<PyTuple>()
        .map_err(Into::into)
}

/// What a plan for walked arguments depends on: their `structure` and each scalar's type when `runtime`, else its
/// value.
pub(super) fn keyed<'py>(
    structure: &Any<'py>,
    slots: &Any<'py>,
    runtime: &Any<'py>,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = structure.py();
    let mut scalars = Vec::new();

    for s in slots.try_iter()? {
        let s = s?;
        let (slot, v) = (s.get_item(0)?, s.get_item(1)?);

        scalars.push(match runtime.call1((&slot, &v))?.is_truthy()? {
            true => PyTuple::new(
                py,
                [
                    "scalar".into_pyobject(py)?.into_any(),
                    type_of(&v).into_any(),
                ],
            )?,
            false => PyTuple::new(
                py,
                [
                    "static".into_pyobject(py)?.into_any(),
                    type_of(&v).into_any(),
                    v,
                ],
            )?,
        });
    }

    PyTuple::new(
        py,
        [structure.clone(), PyTuple::new(py, scalars)?.into_any()],
    )
}
