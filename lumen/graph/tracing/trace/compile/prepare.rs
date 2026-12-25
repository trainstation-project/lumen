//! Finding (or compiling) the plan for a call's arguments, and its inputs.

use super::*;

/// The plan for `args` (`walked`: their `_walk`, when the caller has it) and its inputs: the graph, the plan, its
/// workspace, what `fn` returns, and the plan's inputs.
pub(super) fn prepare<'py>(
    c: &Bound<'py, Compiled>,
    args: &[Any<'py>],
    walked: Option<Any<'py>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = c.py();
    let named = get(c, "_named")?;

    let target = match named.is_none() {
        true => device_of(args)?.into_pyobject(py)?.into_any(),
        false => named,
    };

    let walked = match walked {
        Some(w) => w,
        None => walk(py, args)?.into_any(),
    };

    let (mut structure, mut slots, mut weights) = (
        walked.get_item(0)?,
        walked.get_item(1)?,
        walked.get_item(2)?,
    );
    let (dynamic, pinned, proven) = (
        get(c, "_dynamic")?.cast_into::<PySet>()?,
        get(c, "_pinned")?.cast_into::<PySet>()?,
        get(c, "_proven")?.cast_into::<PySet>()?,
    );
    let seen = get(c, "_seen")?;

    // An int or bool seen with two values across calls is made runtime instead of recompiling per value.
    let mut flags = Vec::new();

    for s in slots.try_iter()? {
        let s = s?;
        let (slot, value) = (s.get_item(0)?, s.get_item(1)?);
        let is_baked = baked(&slot, &value)?;

        if is_baked && !dynamic.contains(&slot)? && !pinned.contains(&slot)? {
            let kind = PyTuple::new(py, [type_of(&value).into_any(), value.clone()])?;
            let before = seen.call_method1("setdefault", (&slot, &kind))?;

            if !before.eq(&kind)? {
                dynamic.add(&slot)?;
            }
        }

        flags.push(!is_baked || dynamic.contains(&slot)?);
    }

    let mut scalars_key = Vec::new();

    for (s, &f) in slots.try_iter()?.zip(&flags) {
        let v = s?.get_item(1)?;

        scalars_key.push(match f {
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

    let mut key = PyTuple::new(
        py,
        [
            PyTuple::new(
                py,
                [structure.clone(), PyTuple::new(py, scalars_key)?.into_any()],
            )?
            .into_any(),
            target.clone(),
            compiler_flags(py)?,
        ],
    )?
    .into_any();

    let plans = get(c, "_plans")?;

    if !plans.contains(&key)? {
        let result = settled(
            &get(c, "_fn")?,
            args,
            &target,
            &dynamic,
            &pinned,
            &proven,
            false,
            true,
        )?;
        let again = walk(py, args)?;
        (structure, slots, weights) = (again.get_item(0)?, again.get_item(1)?, again.get_item(2)?);
        let rt = runtime(dynamic.as_any())?;

        flags = slots
            .try_iter()?
            .map(|s| {
                let s = s?;
                rt.call1((s.get_item(0)?, s.get_item(1)?))?.is_truthy()
            })
            .collect::<PyResult<_>>()?;

        key = PyTuple::new(
            py,
            [
                keyed(&structure, &slots, &rt)?.into_any(),
                target.clone(),
                compiler_flags(py)?,
            ],
        )?
        .into_any();

        let mut entry: Vec<Any<'py>> = result.iter().collect();
        entry.push(PyList::empty(py).into_any());
        plans.set_item(&key, PyTuple::new(py, entry)?)?;
    }

    let record = plans.get_item(&key)?;
    let (graph, out, written_all, drawn, layout, entries) = (
        record.get_item(0)?,
        record.get_item(1)?,
        record.get_item(2)?,
        record.get_item(3)?,
        record.get_item(5)?,
        record.get_item(6)?.cast_into::<PyList>()?,
    );

    let host_part = written_all.get_item(3)?;
    let (host_graph, n_hoisted, host_slots) = (
        host_part.get_item(0)?,
        host_part.get_item(1)?,
        host_part.get_item(2)?,
    );

    let mut raw = Vec::new();

    for (s, &f) in slots.try_iter()?.zip(&flags) {
        if !f {
            continue;
        }

        let v = s?.get_item(1)?;
        let dtype = scalar_dtype(&target, &v, false)?;
        raw.push(tensor_class(py).call_method1("full", (PyList::empty(py), plain(&v)?, dtype))?);
    }

    let raw = PyList::new(py, raw)?;
    let pending = get(c, "_pending")?.cast_into::<PyList>()?;
    pending.call_method1("__delitem__", (pyo3::types::PySlice::full(py),))?;
    let mut hoisted = PyList::empty(py).into_any();

    if !host_graph.is_none() {
        let hosts = get(c, "_hosts")?;

        if !hosts.contains(&key)? {
            hosts.set_item(
                &key,
                plan_of(
                    &host_graph,
                    &"cpu".into_pyobject(py)?.into_any(),
                    &PyDict::new(py),
                )?,
            )?;
        }

        let values = hosts.get_item(&key)?.call_method1("run", (&raw,))?;
        let n: usize = n_hoisted.extract()?;
        hoisted = values.get_item(pyo3::types::PySlice::new(py, 0, n as isize, 1))?;
        let rest = values.get_item(pyo3::types::PySlice::new(py, n as isize, isize::MAX, 1))?;

        for (slot, value) in host_slots.try_iter()?.zip(rest.try_iter()?) {
            pending.append((slot?, value?))?;
        }
    }

    let tensors = PyList::new(py, args.iter().filter(|a| is_tensor(a)))?;

    let rng = match drawn.is_none() {
        true => PyList::empty(py).into_any(),
        false => module(py, "lumen.random")?.call_method0("_state")?,
    };

    let of = PyDict::new(py);
    of.set_item("arg", tensors)?;
    of.set_item("scalar", &raw)?;
    of.set_item("hoisted", hoisted)?;
    of.set_item("weight", &weights)?;
    of.set_item("rng", rng)?;

    let mut logical = Vec::new();

    for entry in layout.try_iter()? {
        let entry = entry?;
        logical.push(
            of.get_item(entry.get_item(0)?)?
                .expect("a kind")
                .get_item(entry.get_item(1)?)?,
        );
    }

    let latest = get(c, "_latest")?.cast_into::<PyList>()?;
    latest.call_method1(
        "__setitem__",
        (pyo3::types::PySlice::full(py), PyList::new(py, [&key])?),
    )?;

    if device_type(&target)?.as_deref() == Some("meta") {
        if entries.is_empty() {
            let plan = plan_of(
                &graph,
                &"meta".into_pyobject(py)?.into_any(),
                &PyDict::new(py),
            )?;
            entries.append((plan, py.None()))?;
        }

        let plan = entries.get_item(0)?.get_item(0)?;
        return PyTuple::new(
            py,
            [
                graph,
                plan,
                py.None().into_bound(py),
                out,
                PyList::new(py, logical)?.into_any(),
            ],
        );
    }

    let params = positions_of(&layout, &["weight"])?;
    // Under CUDA graphs, runtime scalars are device inputs the kernels read; TPU kernels read every input from device
    // memory too.
    let by_value = !graphed(&target)? && device_type(&target)?.as_deref() != Some("tpu");

    let scalars = match by_value {
        true => positions_of(&layout, &SCALARS)?,
        false => Vec::new(),
    };

    let builtins = module(py, "builtins")?;
    let id = |x: &Any<'py>| -> PyResult<Any<'py>> { builtins.call_method1("id", (x,)) };

    let held = PyList::new(
        py,
        weights
            .try_iter()?
            .map(|w| id(&w?))
            .collect::<PyResult<Vec<_>>>()?,
    )?;

    let resolved = get(c, "_resolved")?;
    let logical = PyList::new(py, logical)?;

    // The plan's inputs for this call, or None if a packed weight block cannot be read in place. A plan's placed
    // weights and packed blocks are kept (`_resolved`) and reused while a call passes the same weights.
    let inputs_for = |plan: &Any<'py>| -> PyResult<Option<Bound<'py, PyList>>> {
        if let Some(r) = resolved.cast::<PyDict>()?.get_item(id(plan)?)?
            && r.get_item(0)?.is(plan)
            && r.get_item(2)?.eq(&held)?
        {
            let inputs = r.get_item(3)?.call_method0("copy")?.cast_into::<PyList>()?;

            for i in r.get_item(4)?.try_iter()? {
                let i = i?;
                inputs.set_item(
                    i.extract::<usize>()?,
                    logical.get_item(i.extract::<usize>()?)?,
                )?;
            }

            return Ok(Some(inputs));
        }

        let pack = module(py, "lumen.tensor._C")?.getattr("_pack")?;
        let mut blocks = Vec::new();

        for (packed, regions) in plan
            .getattr("packed")?
            .try_iter()?
            .zip(plan.getattr("interleaved")?.try_iter()?)
        {
            let (packed, regions) = (packed?, regions?);
            let (positions, dimension) = (packed.get_item(0)?, packed.get_item(1)?);

            let members = positions
                .try_iter()?
                .map(|i| logical.get_item(i?.extract::<usize>()?))
                .collect::<PyResult<Vec<_>>>()?;

            let block = pack.call1((PyList::new(py, members)?, dimension, &target, regions))?;

            if block.is_none() {
                return Ok(None);
            }

            blocks.push(block);
        }

        let inputs = PyList::empty(py);
        let mut others = Vec::new();

        for (i, (entry, v)) in layout.try_iter()?.zip(logical.iter()).enumerate() {
            let kind: String = entry?.get_item(0)?.extract()?;

            match kind == "weight" {
                true => inputs.append(v.call_method1("_placed", (&target,))?)?,
                false => {
                    inputs.append(v)?;
                    others.push(i);
                }
            }
        }

        for b in blocks {
            inputs.append(b)?;
        }

        // The weights are kept too, so no other tensor can take their ids.
        resolved.set_item(
            id(plan)?,
            (
                plan,
                &weights,
                &held,
                inputs.call_method0("copy")?,
                PyList::new(py, others)?,
            ),
        )?;

        Ok(Some(inputs))
    };

    // Reuse the first cached plan whose packed weight blocks this call's weights can fill.
    for entry in entries.iter() {
        let (plan, workspace) = (entry.get_item(0)?, entry.get_item(1)?);

        if let Some(inputs) = inputs_for(&plan)? {
            return PyTuple::new(py, [graph, plan, workspace, out, inputs.into_any()]);
        }
    }

    let packable = match entries.is_empty() {
        true => params.clone(),
        false => Vec::new(),
    };

    let written: Vec<usize> = written_all.get_item(0)?.extract()?;
    let returned_count = tree_leaves(&out)?.len();
    let donate: Vec<(usize, usize)> = written
        .iter()
        .enumerate()
        .map(|(j, &w)| (params[w], returned_count + j))
        .collect();

    let kwargs = PyDict::new(py);
    kwargs.set_item("donate_into", &donate)?;
    kwargs.set_item("parameters", &params)?;
    kwargs.set_item("packable", packable)?;
    kwargs.set_item("scalars", &scalars)?;
    let mut plan = plan_of(&graph, &target, &kwargs)?;
    let workspace = workspace_for(&plan, &target)?;
    entries.append((&plan, &workspace))?;
    let mut inputs = inputs_for(&plan)?;

    // Weights that cannot be packed in place get a plan without packing.
    if inputs.is_none() {
        let kwargs = PyDict::new(py);
        kwargs.set_item("donate_into", &donate)?;
        kwargs.set_item("parameters", &params)?;
        kwargs.set_item("scalars", &scalars)?;
        plan = plan_of(&graph, &target, &kwargs)?;
        entries.set_item(entries.len() - 1, (&plan, &workspace))?;
        inputs = inputs_for(&plan)?;
    }

    let inputs = inputs.map_or_else(|| py.None().into_bound(py), Bound::into_any);
    PyTuple::new(py, [graph, plan, workspace, out, inputs])
}
