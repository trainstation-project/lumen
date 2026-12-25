//! Scalar arguments: which are baked into a plan and which are runtime inputs (`_runtime`), where each sits (its
//! slot), and its dtype as a plan input.

use super::*;

/// Whether `path` passes through a module field (a name, not an index).
pub(super) fn in_field(path: &Any<'_>) -> PyResult<bool> {
    for p in path.try_iter()? {
        if p?.is_instance_of::<PyString>() {
            return Ok(true);
        }
    }

    Ok(false)
}

/// Whether the scalar `value` at `slot` `(argument, path)` is baked in until a call passes it another value: an int
/// or a bool, or a float field of a module argument.
pub(super) fn baked(slot: &Any<'_>, value: &Any<'_>) -> PyResult<bool> {
    let py = value.py();
    let kind = type_of(value);

    if kind.is(py.get_type::<PyInt>()) || kind.is(py.get_type::<PyBool>()) {
        return Ok(true);
    }

    Ok(kind.is(py.get_type::<PyFloat>()) && in_field(&slot.get_item(1)?)?)
}

/// Which scalars are runtime: those `baked` does not bake in, and those at the slots in `dynamic`.
#[pyclass(module = "lumen.graph.tracing._C", frozen)]
pub(crate) struct Runtime {
    dynamic: Py<PyAny>,
}

#[pymethods]
impl Runtime {
    fn __call__(&self, slot: Any<'_>, value: Any<'_>) -> PyResult<bool> {
        let py = slot.py();
        Ok(!baked(&slot, &value)? || self.dynamic.bind(py).contains(&slot)?)
    }
}

/// The runtime predicate of the slots in `dynamic`.
pub(super) fn runtime<'py>(dynamic: &Any<'py>) -> PyResult<Any<'py>> {
    Ok(Bound::new(dynamic.py(), Runtime { dynamic: dynamic.clone().unbind() })?.into_any())
}

/// `(slot, value)` for each scalar of `args` (`nn.is_scalar`), its slot `(argument, path)`, in order.
pub(super) fn slots<'py>(args: &[Any<'py>]) -> PyResult<Vec<(Any<'py>, Any<'py>)>> {
    let Some(py) = args.first().map(|a| a.py()) else {
        return Ok(Vec::new());
    };

    let nn = module(py, "lumen.nn")?;
    let mut out = Vec::new();

    for (i, a) in args.iter().enumerate() {
        for path in nn.call_method1("scalar_paths", (a,))?.try_iter()? {
            let path = path?;
            let slot = PyTuple::new(py, [i.into_pyobject(py)?.into_any(), path.clone()])?.into_any();
            out.push((slot, nn.call_method1("at", (a, path))?));
        }
    }

    Ok(out)
}

/// `(slot, value)` for each runtime scalar of `args`, in order: the plan's scalar inputs.
pub(super) fn runtime_slots<'py>(args: &[Any<'py>], runtime: &Any<'py>) -> PyResult<Vec<(Any<'py>, Any<'py>)>> {
    let mut out = Vec::new();

    for (slot, v) in slots(args)? {
        if runtime.call1((&slot, &v))?.is_truthy()? {
            out.push((slot, v));
        }
    }

    Ok(out)
}

/// The dtype of a runtime scalar of `value` on `device`: a bool's, a numpy scalar's own, an int's int64, a float's
/// float64; 64-bit types 32-bit where the device has none, and float64 in a `portable` graph.
pub(super) fn scalar_dtype(device: &Any<'_>, value: &Any<'_>, portable: bool) -> PyResult<String> {
    let np = module(value.py(), "numpy")?;

    let kind = match portable {
        true => Some("meta".to_string()),
        false => device_type(device)?,
    };

    if value.is_instance_of::<PyBool>() || value.is_instance(&np.getattr("bool_")?)? {
        return Ok("bool".into());
    }

    let dtype: String = if value.is_instance(&np.getattr("generic")?)? {
        value.getattr("dtype")?.getattr("name")?.extract()?
    } else if value.is_instance_of::<PyInt>() {
        "int64".into()
    } else {
        "float64".into()
    };

    let kind = kind.as_deref();

    let narrow = match dtype.as_str() {
        "float64" => matches!(kind, Some("mps" | "tpu" | "meta")),
        "int64" | "uint64" => kind == Some("tpu"),
        _ => false,
    };

    Ok(match (narrow, dtype.as_str()) {
        (true, "float64") => "float32".into(),
        (true, "int64") => "int32".into(),
        (true, "uint64") => "uint32".into(),
        _ => dtype,
    })
}

/// A numpy scalar's Python value; any other scalar as it is.
pub(super) fn plain<'py>(value: &Any<'py>) -> PyResult<Any<'py>> {
    let python = value.is_instance_of::<PyInt>() || value.is_instance_of::<PyFloat>();

    match value.hasattr("item")? && !python {
        true => value.call_method0("item"),
        false => Ok(value.clone()),
    }
}

/// `value` (a 0-d tensor's) as a scalar of `like`'s type.
pub(super) fn python_value<'py>(value: &Any<'py>, like: &Any<'py>) -> PyResult<Any<'py>> {
    let v = value.call_method0("tolist")?.get_item(0)?;
    type_of(like).call1((v,))
}

#[pyfunction]
#[pyo3(name = "_runtime")]
pub(super) fn runtime_py<'py>(dynamic: Any<'py>) -> PyResult<Any<'py>> {
    runtime(&dynamic)
}
