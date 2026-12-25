use super::*;

#[pyfunction]
#[pyo3(signature = (fn_, device = None))]
pub(super) fn compile<'py>(
    fn_: Any<'py>,
    device: Option<Any<'py>>,
) -> PyResult<Bound<'py, Compiled>> {
    Compiled::new(fn_, device)
}

/// A function `lumen.compile` compiled (see `_C.pyi`). Its state lives in its `__dict__`, as `functools.wraps` and
/// its callers expect: `_fn`, `_device`, `_named`, `_plans`, `_latest`, `_dynamic`, `_pinned`, `_proven`, `_seen`,
/// `_baked`, `_hosts`, `_pending`, `_fast`, `_resolved`, `_graphs`, `_warm` and `_freed`.
#[pyclass(module = "lumen.graph.tracing._C", dict, unsendable)]
pub(crate) struct Compiled {}

#[pymethods]
impl Compiled {
    #[new]
    #[pyo3(signature = (fn_, device = None))]
    fn new<'py>(fn_: Any<'py>, device: Option<Any<'py>>) -> PyResult<Bound<'py, Compiled>> {
        let py = fn_.py();
        let c = Bound::new(py, Compiled {})?;
        module(py, "functools")?.call_method1("update_wrapper", (&c, &fn_))?;

        let device = device.filter(|d| !d.is_none());

        let named = match &device {
            Some(d) => device_name(d)?.into_pyobject(py)?.into_any(),
            None => py.None().into_bound(py),
        };

        c.setattr("_fn", &fn_)?;
        c.setattr(
            "_device",
            device.unwrap_or_else(|| py.None().into_bound(py)),
        )?;
        c.setattr("_named", named)?;
        c.setattr("_plans", PyDict::new(py))?;
        c.setattr("_latest", PyList::empty(py))?;
        c.setattr("_dynamic", PySet::empty(py)?)?;
        c.setattr("_pinned", PySet::empty(py)?)?;
        c.setattr("_proven", PySet::empty(py)?)?;
        c.setattr("_seen", PyDict::new(py))?;
        c.setattr("_baked", PyDict::new(py))?;
        c.setattr("_hosts", PyDict::new(py))?;
        c.setattr("_pending", PyList::empty(py))?;
        c.setattr("_fast", PyDict::new(py))?;
        // Each plan's inputs with its weights placed and packed, by plan (`_prepare`).
        c.setattr("_resolved", PyDict::new(py))?;
        // CUDA graphs by plan: each plan's graph, its staged arguments, the addresses it was captured at and its
        // outputs, or None once it cannot capture.
        c.setattr("_graphs", PyDict::new(py))?;
        c.setattr("_warm", PySet::empty(py)?)?;
        // The signatures whose plans' workspaces `deallocate_memory` freed.
        c.setattr("_freed", PySet::empty(py)?)?;
        Ok(c)
    }

    #[pyo3(signature = (args, walked = None))]
    fn _prepare<'py>(
        slf: &Bound<'py, Self>,
        args: Any<'py>,
        walked: Option<Any<'py>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let args: Vec<Any<'py>> = args.try_iter()?.collect::<PyResult<_>>()?;
        prepare(slf, &args, walked.filter(|w| !w.is_none()))
    }

    #[pyo3(signature = (*args))]
    fn __call__<'py>(slf: &Bound<'py, Self>, args: Bound<'py, PyTuple>) -> PyResult<Any<'py>> {
        call(slf, args.iter().collect())
    }

    fn _run<'py>(
        slf: &Bound<'py, Self>,
        key: Any<'py>,
        plan: Any<'py>,
        workspace: Any<'py>,
        inputs: Any<'py>,
    ) -> PyResult<Any<'py>> {
        run(slf, &key, &plan, &workspace, &inputs)
    }

    fn _capturable(&self, key: Any<'_>, plan: Any<'_>) -> PyResult<bool> {
        Ok(graphed(&key.get_item(1)?)? && plan.getattr("capturable")?.is_truthy()?)
    }

    #[pyo3(signature = (path, *args, device = None, runs = 5, json_path = None, fragment = false))]
    fn dump_graph<'py>(
        slf: &Bound<'py, Self>,
        path: Any<'py>,
        args: Bound<'py, PyTuple>,
        device: Option<Any<'py>>,
        runs: usize,
        json_path: Option<Any<'py>>,
        fragment: bool,
    ) -> PyResult<Any<'py>> {
        let py = slf.py();
        let planned = planned(slf, "dump_graph", args, device)?;
        let (graph, plan, target, inputs, workspace, scalars) = (
            planned.get_item(0)?,
            planned.get_item(1)?,
            planned.get_item(2)?,
            planned.get_item(3)?,
            planned.get_item(4)?,
            planned.get_item(5)?,
        );

        let viz = module(py, "lumen.viz")?;
        let run = runner(&plan, &workspace, &inputs)?;

        let kwargs = PyDict::new(py);
        kwargs.set_item("title", get(slf, "_fn")?.getattr("__name__")?)?;
        kwargs.set_item("runs", runs)?;
        kwargs.set_item("device", target)?;
        kwargs.set_item("run", run)?;
        kwargs.set_item("scalars", scalars)?;
        let data = viz.call_method("collect", (graph, plan, inputs), Some(&kwargs))?;

        let kwargs = PyDict::new(py);
        kwargs.set_item("json_path", json_path)?;
        kwargs.set_item("fragment", fragment)?;
        viz.call_method("write", (&data, path), Some(&kwargs))?;
        Ok(data)
    }

    #[pyo3(signature = (directory, *args, device = None))]
    fn dump_code<'py>(
        slf: &Bound<'py, Self>,
        directory: Any<'py>,
        args: Bound<'py, PyTuple>,
        device: Option<Any<'py>>,
    ) -> PyResult<Any<'py>> {
        let py = slf.py();
        let planned = planned(slf, "dump_code", args, device)?;
        let (graph, plan, target, inputs, workspace) = (
            planned.get_item(0)?,
            planned.get_item(1)?,
            planned.get_item(2)?,
            planned.get_item(3)?,
            planned.get_item(4)?,
        );

        let run = runner(&plan, &workspace, &inputs)?;
        module(py, "lumen.viz")?.call_method1("dump_code", (graph, plan, run, target, directory))
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let latest = get(slf, "_latest")?;

        if latest.len()? == 0 {
            return Ok(format!(
                "<lumen.compile of {}: not called yet, so nothing is traced>",
                get(slf, "_fn")?.getattr("__name__")?.str()?
            ));
        }

        let graph = get(slf, "_plans")?
            .get_item(latest.get_item(0)?)?
            .get_item(0)?;
        Ok(module(py, "lumen.viz")?
            .call_method1("program_source", (graph,))?
            .str()?
            .to_string())
    }

    fn deallocate_memory(slf: &Bound<'_, Self>) -> PyResult<()> {
        let py = slf.py();
        let latest = get(slf, "_latest")?;

        if latest.len()? == 0
            || device_type(&latest.get_item(0)?.get_item(1)?)?.as_deref() == Some("meta")
        {
            return Ok(());
        }

        let key = latest.get_item(0)?;
        let entries = get(slf, "_plans")?
            .get_item(&key)?
            .get_item(6)?
            .cast_into::<PyList>()?;
        let graphs = get(slf, "_graphs")?;

        for e in entries.iter() {
            let id = module(py, "builtins")?.call_method1("id", (e.get_item(0)?,))?;
            graphs.call_method1("pop", (id, py.None()))?;
        }

        let freed: Vec<Any<'_>> = entries
            .iter()
            .map(|e| Ok(PyTuple::new(py, [e.get_item(0)?, py.None().into_bound(py)])?.into_any()))
            .collect::<PyResult<_>>()?;

        entries.call_method1("__setitem__", (pyo3::types::PySlice::full(py), freed))?;

        let fast = PyDict::new(py);

        for (k, v) in get(slf, "_fast")?.cast_into::<PyDict>()?.iter() {
            if !v.get_item(4)?.eq(&key)? {
                fast.set_item(k, v)?;
            }
        }

        slf.setattr("_fast", fast)?;
        get(slf, "_freed")?.call_method1("add", (key,))?;
        Ok(())
    }

    fn allocate_memory(slf: &Bound<'_, Self>) -> PyResult<()> {
        let py = slf.py();
        let latest = get(slf, "_latest")?;
        let freed = get(slf, "_freed")?;

        if latest.len()? == 0 || !freed.contains(latest.get_item(0)?)? {
            return Ok(());
        }

        let key = latest.get_item(0)?;
        let target = key.get_item(1)?;
        let entries = get(slf, "_plans")?
            .get_item(&key)?
            .get_item(6)?
            .cast_into::<PyList>()?;

        let allocated: Vec<Any<'_>> = entries
            .iter()
            .map(|e| {
                let plan = e.get_item(0)?;
                let workspace = workspace_for(&plan, &target)?;
                Ok(PyTuple::new(py, [plan, workspace])?.into_any())
            })
            .collect::<PyResult<_>>()?;

        entries.call_method1("__setitem__", (pyo3::types::PySlice::full(py), allocated))?;
        freed.call_method1("discard", (key,))?;
        Ok(())
    }

    fn _planned<'py>(
        slf: &Bound<'py, Self>,
        name: &str,
        args: Bound<'py, PyTuple>,
        device: Option<Any<'py>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        planned(slf, name, args, device)
    }
}

/// Attribute `name` of `c`.
pub(super) fn get<'py>(c: &Bound<'py, Compiled>, name: &str) -> PyResult<Any<'py>> {
    c.getattr(name)
}

/// `(kind, k)` pairs of a layout whose kind is one of `kinds`: their positions.
pub(super) fn positions_of(layout: &Any<'_>, kinds: &[&str]) -> PyResult<Vec<usize>> {
    let mut out = Vec::new();

    for (i, entry) in layout.try_iter()?.enumerate() {
        let kind: String = entry?.get_item(0)?.extract()?;

        if kinds.contains(&kind.as_str()) {
            out.push(i);
        }
    }

    Ok(out)
}

/// A new workspace for `plan` on `target`.
pub(super) fn workspace_for<'py>(plan: &Any<'py>, target: &Any<'py>) -> PyResult<Any<'py>> {
    let py = plan.py();
    let kwargs = PyDict::new(py);
    kwargs.set_item("alignment", plan.getattr("workspace_alignment")?)?;

    tensor_class(py).call_method(
        "empty",
        (
            PyList::new(py, [plan.getattr("workspace_bytes")?])?,
            "uint8",
            target,
        ),
        Some(&kwargs),
    )
}

/// `plan.run_in(workspace, inputs)` as a callable taking nothing.
pub(super) fn runner<'py>(
    plan: &Any<'py>,
    workspace: &Any<'py>,
    inputs: &Any<'py>,
) -> PyResult<Any<'py>> {
    let py = plan.py();
    let (plan, workspace, inputs) = (
        plan.clone().unbind(),
        workspace.clone().unbind(),
        inputs.clone().unbind(),
    );

    let run = pyo3::types::PyCFunction::new_closure(
        py,
        None,
        None,
        move |a, _| -> PyResult<Py<PyAny>> {
            let py = a.py();
            Ok(plan
                .bind(py)
                .call_method1("run_in", (workspace.bind(py), inputs.bind(py)))?
                .unbind())
        },
    )?;

    Ok(run.into_any())
}

/// A `Plan` of `graph` for `target`.
pub(super) fn plan_of<'py>(
    graph: &Any<'py>,
    target: &Any<'py>,
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Any<'py>> {
    module(graph.py(), "lumen.graph_compiler._C")?
        .getattr("Plan")?
        .call((graph, target), Some(kwargs))
}

/// `value`, the plan's output for traced output `t`, named and placed as `t`.
pub(super) fn returned<'py>(value: Any<'py>, t: &Any<'py>) -> PyResult<Any<'py>> {
    let names = t.getattr("names")?;

    let value = match names.is_none() {
        true => value,
        false => value.call_method1("_with_names", (names,))?,
    };

    let placement = t.getattr("placement")?;

    match placement.is_none() {
        true => Ok(value),
        false => {
            let shape = PyList::new(
                t.py(),
                t.getattr("shape")?
                    .try_iter()?
                    .collect::<PyResult<Vec<_>>>()?,
            )?;
            value.call_method1("_with_placement", (placement, shape))
        }
    }
}
