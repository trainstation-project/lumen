//! A fresh plan, inputs and workspace for a signature, for `dump_graph` and `dump_code`.

use super::*;

/// Graph, a fresh plan on `device`, ones-filled inputs and a workspace for `args`' signature, for `name`.
pub(super) fn planned<'py>(
    c: &Bound<'py, Compiled>,
    name: &str,
    args: Bound<'py, PyTuple>,
    device: Option<Any<'py>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = c.py();

    if !args.is_empty() {
        let args: Vec<Any<'py>> = args.iter().collect();
        prepare(c, &args, None)?;
    } else if get(c, "_latest")?.len()? == 0 {
        return Err(PyRuntimeError::new_err(format!(
            "{name}: call {} first, or pass it arguments to trace",
            get(c, "_fn")?.getattr("__name__")?.str()?
        )));
    }

    let key = get(c, "_latest")?.get_item(0)?;
    let record = get(c, "_plans")?.get_item(&key)?;
    let (graph, layout) = (record.get_item(0)?, record.get_item(5)?);
    let latest_target = key.get_item(1)?;

    let fallback = match device_type(&latest_target)?.as_deref() {
        Some("meta") => "cpu".into_pyobject(py)?.into_any(),
        _ => latest_target,
    };

    let own = get(c, "_device")?;

    let chosen = match device.filter(|d| d.is_truthy().unwrap_or(false)) {
        Some(d) => d,
        None if own.is_truthy()? => own,
        None => fallback,
    };

    let target = device_name(&chosen)?.into_pyobject(py)?.into_any();

    let types: Vec<(Any<'py>, Vec<usize>)> = graph
        .call_method0("inputs")?
        .try_iter()?
        .map(|v| graph.call_method1("type_of", (v?,))?.extract())
        .collect::<PyResult<_>>()?;

    let params = positions_of(&layout, &["weight"])?;
    let scalars = positions_of(&layout, &SCALARS)?;

    let kwargs = PyDict::new(py);
    kwargs.set_item("parameters", &params)?;
    kwargs.set_item("packable", &params)?;
    kwargs.set_item("scalars", &scalars)?;
    let plan = plan_of(&graph, &target, &kwargs)?;

    let inputs = PyList::empty(py);

    for (dtype, shape) in &types {
        inputs.append(tensor_class(py).call_method1("ones", (shape.clone(), dtype, &target))?)?;
    }

    for packed in plan.getattr("packed")?.try_iter()? {
        let packed = packed?;
        let positions: Vec<usize> = packed.get_item(0)?.extract()?;
        let dimension: usize = packed.get_item(1)?.extract()?;
        let (dtype, shape) = &types[positions[0]];
        let mut shape = shape.clone();
        shape[dimension] = positions.iter().map(|&i| types[i].1[dimension]).sum();
        inputs.append(tensor_class(py).call_method1("ones", (shape, dtype, &target))?)?;
    }

    let workspace = workspace_for(&plan, &target)?;

    PyTuple::new(
        py,
        [graph, plan, target, inputs.into_any(), workspace, PyList::new(py, scalars)?.into_any()],
    )
}
