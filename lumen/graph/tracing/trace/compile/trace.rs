use super::*;

/// The weights of `args`' modules (`lumen.nn.Module`), each tensor once, in order: whole meta tensors.
pub(super) fn weights<'py>(args: &[Any<'py>]) -> PyResult<Vec<Any<'py>>> {
    let py = args.first().map(|a| a.py());

    let Some(py) = py else {
        return Ok(Vec::new());
    };

    let nn = module(py, "lumen.nn")?;
    let module_class = nn.getattr("Module")?;
    let params = PyDict::new(py);

    for a in args {
        if !a.is_instance(&module_class)? {
            continue;
        }

        for leaf in nn.call_method1("_leaves", (a, ""))?.try_iter()? {
            let t = leaf?.get_item(1)?;

            if !t.getattr("_is_parameter")?.is_truthy()? {
                return Err(PyTypeError::new_err(format!(
                    "a module's weights must be whole meta tensors, got a {} tensor of shape {}",
                    t.getattr("device")?.str()?,
                    t.getattr("shape")?.str()?
                )));
            }

            params.call_method1("setdefault", (t.getattr("storage_id")?, t))?;
        }
    }

    params.values().iter().map(Ok).collect()
}

/// A new input of `graph` on `device` for tensor `t`: of its type (a sharded tensor's local shard's), and named and
/// placed as it is.
pub(super) fn input<'py>(graph: &Any<'py>, t: &Any<'py>, device: &Any<'py>) -> PyResult<T<'py>> {
    let placement = t.getattr("placement")?;

    let local = match placement.is_none() {
        true => t.clone(),
        false => t.call_method0("to_local")?,
    };

    let var: Var = graph
        .call_method1("input", (t.getattr("dtype")?, local.getattr("shape")?))?
        .extract()?;

    let x = TracedTensor::create(graph, var, Some(device.clone()))?;
    x.borrow_mut().names = t.getattr("names")?.unbind();

    if !placement.is_none() {
        let shape: Vec<usize> = t.getattr("shape")?.extract()?;
        let mut m = x.borrow_mut();
        m.placement = placement.unbind();
        m.shape = shape;
    }

    Ok(x)
}

/// Precision warnings shown so far, so one at the same source line with the same text shows once.
pub(super) fn warned(py: Python<'_>) -> &Bound<'_, PyDict> {
    static WARNED: PyOnceLock<Py<PyDict>> = PyOnceLock::new();
    WARNED.get_or_init(py, || PyDict::new(py).unbind()).bind(py)
}

/// Runs `f` inside a trace of `graph` (`tracing`), closing it whatever `f` returns.
#[allow(clippy::too_many_arguments)]
pub(super) fn traced<'py, R>(
    graph: &Any<'py>,
    device: &Any<'py>,
    sources: &Bound<'py, PyDict>,
    tape: &Bound<'py, PyList>,
    leaves: &Bound<'py, PyList>,
    host: Option<&Bound<'py, Host>>,
    f: impl FnOnce(&Bound<'py, Trace>) -> PyResult<R>,
) -> PyResult<R> {
    let py = graph.py();

    let trace = enter(
        py,
        graph.clone().unbind(),
        Some(device.clone().unbind()),
        Some(sources.clone().unbind()),
        Some(tape.clone().unbind()),
        Some(leaves.clone().unbind()),
        host.map(|h| h.clone().into_any().unbind()),
    )?;

    let out = f(&trace);
    exit();
    out
}

/// `fn_` traced on `args`: the graph, what `fn_` returned, what it wrote back, the numbers it draws, the static scalars
/// it assigned, and each graph input's kind and index in its kind (see `_C.pyi`).
pub(super) fn trace<'py>(
    fn_: &Any<'py>,
    args: &[Any<'py>],
    device: &Any<'py>,
    runtime: &Any<'py>,
    portable: bool,
    split: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = fn_.py();
    let nn = module(py, "lumen.nn")?;
    let graph = Bound::new(py, PyGraph::default())?.into_any();

    let mut traced = Vec::with_capacity(args.len());

    for a in args {
        traced.push(match is_tensor(a) {
            true => input(&graph, a, device)?.into_any(),
            false => a.clone(),
        });
    }

    let runtime_slots = runtime_slots(args, runtime)?;
    let host = match split {
        true => Some(Host::create(&graph, device)?),
        false => None,
    };

    let kinds = PyDict::new(py);
    let mut k = 0;

    for t in &traced {
        if let Ok(t) = t.cast::<TracedTensor>() {
            kinds.set_item(var_of(t)?, ("arg", k))?;
            k += 1;
        }
    }

    let inputs = PyDict::new(py);

    for (k, (slot, value)) in runtime_slots.iter().enumerate() {
        let dtype = scalar_dtype(device, value, portable)?;

        let owner = match &host {
            None => graph.clone(),
            Some(h) => h.borrow().graph.bind(py).clone(),
        };

        let var: Var = owner
            .call_method1("input", (&dtype, PyList::empty(py)))?
            .extract()?;
        let t = TracedTensor::create(&owner, var, Some(device.clone()))?;
        t.borrow_mut().weak = true;
        inputs.set_item(slot, &t)?;

        let at = match &host {
            None => var,
            Some(h) => {
                let created = h.call_method1("precreate", (var, &dtype, PyTuple::empty(py)))?;
                created.getattr("var")?.extract()?
            }
        };

        kinds.set_item(at, ("scalar", k))?;
    }

    let weights_by_id = PyDict::new(py);

    for t in weights(args)? {
        let w = input(&graph, &t, device)?;
        kinds.set_item(var_of(&w)?, ("weight", weights_by_id.len()))?;
        weights_by_id.set_item(t.getattr("storage_id")?, w)?;
    }

    // The graph input of weight `t`, named as `t` (a weight in two fields may be named otherwise in each).
    let by_id = weights_by_id.clone().unbind();
    let weight = pyo3::types::PyCFunction::new_closure(
        py,
        None,
        None,
        move |a, _| -> PyResult<Py<PyAny>> {
            let py = a.py();
            let t = a.get_item(0)?;
            let w = by_id
                .bind(py)
                .get_item(t.getattr("storage_id")?)?
                .unwrap_or_else(|| t.clone());

            if w.is(&t) || w.getattr("names")?.eq(t.getattr("names")?)? {
                return Ok(w.unbind());
            }

            Ok(renamed(w.cast::<TracedTensor>()?, t.getattr("names")?)?
                .into_any()
                .unbind())
        },
    )?;

    let mut mapped = Vec::with_capacity(traced.len());

    for (i, a) in traced.iter().enumerate() {
        if a.cast::<TracedTensor>().is_ok() {
            mapped.push(a.clone());
            continue;
        }

        // Argument `i`'s runtime scalars swapped for their graph inputs.
        let scalars = inputs.clone().unbind();
        let scalar = pyo3::types::PyCFunction::new_closure(
            py,
            None,
            None,
            move |a, _| -> PyResult<Py<PyAny>> {
                let py = a.py();
                let (path, v) = (a.get_item(0)?, a.get_item(1)?);
                let slot = PyTuple::new(py, [i.into_pyobject(py)?.into_any(), path])?;

                Ok(scalars.bind(py).get_item(slot)?.unwrap_or(v).unbind())
            },
        )?;

        mapped.push(nn.call_method1("map_tensors", (a, &weight, scalar))?);
    }

    let traced = mapped;
    let scalars = PyList::empty(py);

    for (slot, _) in &runtime_slots {
        scalars.append(inputs.get_item(slot)?.expect("a scalar input"))?;
    }

    let sources = PyDict::new(py);

    let arguments: Vec<T<'py>> = traced
        .iter()
        .filter_map(|t| t.cast::<TracedTensor>().ok())
        .filter(|t| !t.borrow().weak)
        .cloned()
        .collect();

    let assigned = PyDict::new(py);

    for (sid, t) in weights_by_id.iter() {
        assigned.set_item(sid, var_of(t.cast::<TracedTensor>()?)?)?;
    }

    let mut assigned_scalars = Vec::new();

    for t in scalars.iter() {
        let t = t.cast_into::<TracedTensor>()?;
        assigned_scalars.push((t.borrow().graph.clone_ref(py), var_of(&t)?));
    }

    let assigned_arguments = arguments.iter().map(var_of).collect::<PyResult<Vec<_>>>()?;
    let tape = PyList::empty(py);
    let leaves = PyList::new(py, arguments.iter())?;

    for w in weights_by_id.values().iter() {
        leaves.append(w)?;
    }

    let positions = PyDict::new(py);

    for (k, (slot, _)) in runtime_slots.iter().enumerate() {
        positions.set_item(slot, k)?;
    }

    let (out, changed, effects, rng) = traced_graph_body(
        py,
        &graph,
        device,
        &sources,
        &tape,
        &leaves,
        host.as_ref(),
        |_trace| {
            let out = fn_.call1(PyTuple::new(py, &traced)?)?;
            let changed = PyList::empty(py);

            for (slot, value) in slots(args)? {
                let i: usize = slot.get_item(0)?.extract()?;
                let path = slot.get_item(1)?;

                if path.len()? == 0 {
                    continue;
                }

                let now = nn.call_method1("at", (&traced[i], &path))?;

                match positions.get_item(&slot)? {
                    None => {
                        // A changed static scalar is reported so `_settled` retraces with it runtime, or pins it.
                        let differs = now.cast::<TracedTensor>().is_ok()
                            || !type_of(&now).is(type_of(&value))
                            || now.ne(&value)?;

                        if differs {
                            changed.append((slot, now))?;
                        }
                    }
                    Some(k) => {
                        let k: usize = k.extract()?;

                        if now.is(scalars.get_item(k)?) {
                            continue;
                        }

                        let dtype = scalar_dtype(device, &value, portable)?;
                        let now = as_tensor(now, &dtype, "a scalar field's value")?;

                        let now = match now.borrow().dtype == dtype {
                            true => now.clone().into_any(),
                            false => now.call_method1("to", (&dtype,))?,
                        };

                        scalars.set_item(k, now)?;
                    }
                }
            }

            let out = match &host {
                None => out,
                Some(h) => tree_map(&out, &mut |o| {
                    if h.call_method1("owns", (&o,))?.is_truthy()? {
                        let imported = h
                            .call_method1("imported", (&o,))?
                            .cast_into::<TracedTensor>()?;
                        return Ok(renamed(&imported, o.getattr("names")?)?.into_any());
                    }

                    Ok(o)
                })?,
            };

            Ok((out, changed))
        },
    )?;

    if let Some(h) = &host {
        let (imports, hoisted) = {
            let b = h.borrow();
            (b.imports.bind(py).clone(), b.hoisted.bind(py).clone())
        };

        for (j, v) in hoisted.iter().enumerate() {
            let t = imports.get_item(v)?.expect("a hoisted import");
            kinds.set_item(t.getattr("var")?, ("hoisted", j))?;
        }
    }

    let state = rng.get_item("state")?.expect("the random state");

    if !state.is_none() {
        for (k, t) in state.try_iter()?.enumerate() {
            kinds.set_item(t?.getattr("var")?, ("rng", k))?;
        }
    }

    // Each graph input's kind and index, in the graph's input order.
    let layout = PyList::empty(py);

    for v in graph.call_method0("inputs")?.try_iter()? {
        layout.append(kinds.get_item(v?)?.expect("an input's kind"))?;
    }

    let outputs = tree_leaves(&out)?;
    let module_class = nn.getattr("Module")?;

    let shaped = out.cast::<TracedTensor>().is_ok()
        || out.is_instance(&module_class)?
        || out.is_instance_of::<PyList>()
        || out.is_instance_of::<PyTuple>();

    let mut foreign = false;

    for o in &outputs {
        foreign |= !o.getattr("graph")?.is(&graph);
    }

    if !shaped || foreign {
        return Err(PyTypeError::new_err(format!(
            "a compiled function must return tensors computed from its inputs, got {}",
            out.repr()?
        )));
    }

    // Values reassigned during the trace become extra outputs after the returned ones, then the kept effects.
    let weight_values: Vec<T<'py>> = weights_by_id
        .values()
        .iter()
        .map(|w| w.cast_into::<TracedTensor>())
        .collect::<Result<_, _>>()?;

    let mut written = Vec::new();

    for (k, (sid, _)) in weights_by_id.iter().enumerate() {
        let now = var_of(&weight_values[k])?;
        let before: Var = assigned
            .get_item(sid)?
            .expect("an assigned weight")
            .extract()?;

        if now != before {
            written.push(k);
        }
    }

    let scalar_values: Vec<T<'py>> = scalars
        .iter()
        .map(|s| s.cast_into::<TracedTensor>())
        .collect::<Result<_, _>>()?;

    let mut written_scalars = Vec::new();

    for (k, t) in scalar_values.iter().enumerate() {
        let (g, v) = (t.borrow().graph.clone_ref(py), var_of(t)?);

        if !g.is(&assigned_scalars[k].0) || v != assigned_scalars[k].1 {
            written_scalars.push(k);
        }
    }

    let (mut host_written, mut device_written) = (Vec::new(), Vec::new());

    for &k in &written_scalars {
        let on_host = match &host {
            None => false,
            Some(h) => {
                let t = &scalar_values[k];
                h.call_method1("owns", (t,))?.is_truthy()? || !t.borrow().recipe.is_none(py)
            }
        };

        match on_host {
            true => host_written.push(k),
            false => device_written.push(k),
        }
    }

    let written_scalars = device_written;
    let written_slots = PyList::empty(py);

    for &k in &written_scalars {
        written_slots.append(&runtime_slots[k].0)?;
    }

    let mut written_arguments = Vec::new();

    for (k, t) in arguments.iter().enumerate() {
        if var_of(t)? != assigned_arguments[k] {
            written_arguments.push(k);
        }
    }

    let mut all = Vec::new();

    for o in &outputs {
        all.push(o.getattr("var")?.extract::<Var>()?);
    }

    for &k in &written {
        all.push(var_of(&weight_values[k])?);
    }

    for &k in &written_scalars {
        all.push(var_of(&scalar_values[k])?);
    }

    for &k in &written_arguments {
        all.push(var_of(&arguments[k])?);
    }

    all.extend(effects);
    graph.call_method1("set_outputs", (all,))?;

    let mut host_part = (py.None().into_bound(py), 0usize, PyList::empty(py));

    if let Some(h) = &host {
        let (host_graph, hoisted) = {
            let b = h.borrow();
            (b.graph.bind(py).clone(), b.hoisted.bind(py).clone())
        };

        if !hoisted.is_empty() || !host_written.is_empty() {
            let mut outs: Vec<Var> = hoisted.extract()?;

            for &k in &host_written {
                outs.push(h.call_method1("value", (&scalar_values[k],))?.extract()?);
            }

            host_graph.call_method1("set_outputs", (outs,))?;
            host_graph.call_method0("prune")?;

            let slots = PyList::empty(py);

            for &k in &host_written {
                slots.append(&runtime_slots[k].0)?;
            }

            host_part = (host_graph, hoisted.len(), slots);
        }
    }

    let renumbered: Vec<Option<Var>> = graph.call_method0("prune")?.extract()?;
    let renumbered_sources = PyDict::new(py);

    for (v, s) in sources.iter() {
        if let Some(Some(new)) = renumbered.get(v.extract::<usize>()?) {
            renumbered_sources.set_item(new, s)?;
        }
    }

    let warnings = module(py, "warnings")?;
    let mut grads = Vec::new();

    for leaf in leaves.iter() {
        let g = leaf.getattr("grad")?;

        if !g.is_none() {
            grads.push(g);
        }
    }

    let mut pruned = true;

    for g in &grads {
        let v: usize = g.getattr("var")?.extract()?;
        pruned &= renumbered[v].is_none();
    }

    if !grads.is_empty() && pruned {
        warnings.call_method1(
            "warn",
            (
                "backward() computed gradients the compiled function does not use: it is pruned. \
              Return them (x.grad, [p.grad for p in model.parameters()]) or use them (opt.step())",
            ),
        )?;
    }

    let user_warning = py.get_type::<pyo3::exceptions::PyUserWarning>();

    for w in graph.call_method0("precision_warnings")?.try_iter()? {
        let (var, cast, mut message): (Any<'py>, Any<'py>, String) = w?.extract()?;
        let (at, cast_at) = (
            renumbered_sources.get_item(var)?,
            renumbered_sources.get_item(cast)?,
        );

        if let Some(c) = &cast_at
            && at.as_ref().is_none_or(|a| !a.eq(c).unwrap_or(false))
        {
            message += &format!(
                " (cast at {}:{})",
                c.get_item(0)?.str()?,
                c.get_item(1)?.str()?
            );
        }

        match at {
            Some(at) => {
                let kwargs = PyDict::new(py);
                kwargs.set_item("registry", warned(py))?;
                warnings.call_method(
                    "warn_explicit",
                    (message, &user_warning, at.get_item(0)?, at.get_item(1)?),
                    Some(&kwargs),
                )?;
            }
            None => {
                warnings.call_method1("warn", (message,))?;
            }
        }
    }

    let drawn = match state.is_none() {
        true => py.None().into_bound(py),
        false => rng.get_item("drawn")?.expect("the draw count"),
    };

    let written_all = (
        PyList::new(py, written)?,
        written_slots,
        PyList::new(py, written_arguments)?,
        PyTuple::new(
            py,
            [
                host_part.0,
                host_part.1.into_pyobject(py)?.into_any(),
                host_part.2.into_any(),
            ],
        )?,
    );

    PyTuple::new(
        py,
        [
            graph,
            out,
            written_all.into_pyobject(py)?.into_any(),
            drawn,
            changed.into_any(),
            layout.into_any(),
        ],
    )
}

/// The body of `trace` inside its trace: what `body` returns, the static scalars it changed, the kept effects' vars
/// and the trace's random state.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn traced_graph_body<'py>(
    py: Python<'py>,
    graph: &Any<'py>,
    device: &Any<'py>,
    sources: &Bound<'py, PyDict>,
    tape: &Bound<'py, PyList>,
    leaves: &Bound<'py, PyList>,
    host: Option<&Bound<'py, Host>>,
    body: impl FnOnce(&Bound<'py, Trace>) -> PyResult<(Any<'py>, Bound<'py, PyList>)>,
) -> PyResult<(Any<'py>, Bound<'py, PyList>, Vec<Var>, Bound<'py, PyDict>)> {
    traced(graph, device, sources, tape, leaves, host, |trace| {
        let (out, changed) = body(trace)?;
        let (effects, rng) = {
            let t = trace.borrow();
            (t.effects.bind(py).clone(), t.rng.bind(py).clone())
        };

        let effects = effects
            .iter()
            .map(|e| e.getattr("var")?.extract())
            .collect::<PyResult<Vec<Var>>>()?;

        Ok((out, changed, effects, rng))
    })
}

#[pyfunction]
#[pyo3(name = "_trace", signature = (fn_, args, device, runtime = None, portable = false, split = false))]
pub(super) fn trace_py<'py>(
    fn_: Any<'py>,
    args: Any<'py>,
    device: Any<'py>,
    runtime: Option<Any<'py>>,
    portable: bool,
    split: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = fn_.py();
    let args: Vec<Any<'py>> = args.try_iter()?.collect::<PyResult<_>>()?;

    let runtime = match runtime {
        Some(r) => r,
        None => self::runtime(&PyTuple::empty(py).into_any())?,
    };

    trace(&fn_, &args, &device, &runtime, portable, split)
}

/// `fn_` traced on `args` (`_trace`) with the ints and bools at the slots in `dynamic` runtime, traced again until it
/// settles (see `_C.pyi`).
#[allow(clippy::too_many_arguments)]
pub(super) fn settled<'py>(
    fn_: &Any<'py>,
    args: &[Any<'py>],
    device: &Any<'py>,
    dynamic: &Bound<'py, PySet>,
    pinned: &Bound<'py, PySet>,
    proven: &Bound<'py, PySet>,
    portable: bool,
    split: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = fn_.py();

    loop {
        let result = match trace(
            fn_,
            args,
            device,
            &runtime(dynamic.as_any())?,
            portable,
            split,
        ) {
            Ok(r) => r,
            Err(e) if e.is_instance_of::<PyException>(py) => {
                let mut floats = Vec::new();

                for (slot, v) in slots(args)? {
                    let float = type_of(&v).is(py.get_type::<PyFloat>()) && baked(&slot, &v)?;

                    if float && !dynamic.contains(&slot)? && !pinned.contains(&slot)? {
                        floats.push(slot);
                    }
                }

                if !floats.is_empty() {
                    for s in floats {
                        dynamic.add(s)?;
                    }

                    continue;
                }

                let mut fresh = Vec::new();

                for s in dynamic.iter() {
                    if !proven.contains(&s)? {
                        fresh.push(s);
                    }
                }

                if fresh.is_empty() {
                    return Err(e);
                }

                for s in fresh {
                    dynamic.discard(&s)?;
                    pinned.add(s)?;
                }

                continue;
            }
            Err(e) => return Err(e),
        };

        let changed = result.get_item(4)?;
        let mut need = Vec::new();

        for c in changed.try_iter()? {
            let slot = c?.get_item(0)?;

            if !pinned.contains(&slot)? {
                need.push(slot);
            }
        }

        if !need.is_empty() {
            for s in need {
                dynamic.add(s)?;
            }

            continue;
        }

        for c in changed.try_iter()? {
            let c = c?;
            let (slot, now) = (c.get_item(0)?, c.get_item(1)?);

            if now.cast::<TracedTensor>().is_ok() {
                let i = slot.get_item(0)?;
                let path: Vec<String> = slot
                    .get_item(1)?
                    .try_iter()?
                    .map(|p| Ok(p?.str()?.to_string()))
                    .collect::<PyResult<_>>()?;

                return Err(PyTypeError::new_err(format!(
                    "argument {i}'s {} is static (a shape or a condition): it cannot be assigned a traced value",
                    path.join(".")
                )));
            }
        }

        for s in dynamic.iter() {
            proven.add(s)?;
        }

        return Ok(result);
    }
}

#[pyfunction]
#[pyo3(name = "_settled", signature = (fn_, args, device, dynamic, pinned, proven, portable = false, split = true))]
#[allow(clippy::too_many_arguments)]
pub(super) fn settled_py<'py>(
    fn_: Any<'py>,
    args: Any<'py>,
    device: Any<'py>,
    dynamic: Bound<'py, PySet>,
    pinned: Bound<'py, PySet>,
    proven: Bound<'py, PySet>,
    portable: bool,
    split: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let args: Vec<Any<'py>> = args.try_iter()?.collect::<PyResult<_>>()?;
    settled(
        &fn_, &args, &device, &dynamic, &pinned, &proven, portable, split,
    )
}
