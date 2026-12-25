use super::*;

/// Runs `fn`'s plan for `args`, compiling one for a new signature.
pub(super) fn call<'py>(c: &Bound<'py, Compiled>, args: Vec<Any<'py>>) -> PyResult<Any<'py>> {
    let py = c.py();
    let latest = get(c, "_latest")?.cast_into::<PyList>()?;
    let set_latest = |key: &Any<'py>| -> PyResult<()> {
        latest.call_method1(
            "__setitem__",
            (pyo3::types::PySlice::full(py), PyList::new(py, [key])?),
        )?;
        Ok(())
    };

    // Fast path: plain tensor arguments whose signature already has a plan with nothing to write back.
    let plain_tensors = args.iter().all(exactly_tensor);

    if plain_tensors {
        let signature = PyTuple::new(
            py,
            args.iter()
                .map(|a| a.getattr("_signature"))
                .collect::<PyResult<Vec<_>>>()?,
        )?;

        let hit = get(c, "_fast")?.call_method1("get", ((signature, compiler_flags(py)?),))?;

        if !hit.is_none() {
            let (plan, workspace, out, to_host, key) = (
                hit.get_item(0)?,
                hit.get_item(1)?,
                hit.get_item(2)?,
                hit.get_item(3)?,
                hit.get_item(4)?,
            );
            set_latest(&key)?;
            let ran = run(
                c,
                &key,
                &plan,
                &workspace,
                &PyList::new(py, &args)?.into_any(),
            )?;

            if to_host.is_none() {
                return ran.get_item(0);
            }

            let mut outputs = ran.try_iter()?.zip(to_host.try_iter()?);

            return tree_map(&out, &mut |t| {
                let (value, host) = outputs.next().expect("an output");
                let value = value?;

                let value = match host?.is_truthy()? {
                    true => value.call_method0("cpu")?,
                    false => value,
                };

                returned(value, &t)
            });
        }
    }

    let walked = walk(py, &args)?;
    let prepared = prepare(c, &args, Some(walked.clone().into_any()))?;
    let (graph, plan, workspace, out, inputs) = (
        prepared.get_item(0)?,
        prepared.get_item(1)?,
        prepared.get_item(2)?,
        prepared.get_item(3)?,
        prepared.get_item(4)?,
    );

    let key = latest.get_item(0)?;

    if get(c, "_freed")?.contains(&key)? {
        return Err(PyRuntimeError::new_err(format!(
            "{}: the plan for these arguments has its memory freed (deallocate_memory); call allocate_memory() first",
            get(c, "_fn")?.getattr("__name__")?.str()?
        )));
    }

    let mut meta = false;

    for a in &args {
        meta |= is_tensor(a) && device_type(&a.getattr("device")?)?.as_deref() == Some("meta");
    }

    let ran = !(workspace.is_none() || meta);
    let builtins = module(py, "builtins")?;

    if ran && plan.getattr("neural_engine")?.is_truthy()? {
        let versions = PyList::new(
            py,
            walked
                .get_item(2)?
                .try_iter()?
                .map(|w| w?.getattr("_version"))
                .collect::<PyResult<Vec<_>>>()?,
        )?;

        let baked = get(c, "_baked")?;
        let id = builtins.call_method1("id", (&plan,))?;

        if !baked.call_method1("get", (&id,))?.eq(&versions)? {
            plan.call_method0("_invalidate_neural_engine")?;
            baked.set_item(id, versions)?;
        }
    }

    let outputs: Vec<Any<'py>> = match ran {
        false => {
            let mut outs = Vec::new();

            for v in graph.call_method0("outputs")?.try_iter()? {
                let (dtype, shape) = graph
                    .call_method1("type_of", (v?,))?
                    .extract::<(Any<'py>, Any<'py>)>()?;
                let shape = PyList::new(py, shape.try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
                outs.push(tensor_class(py).call_method1("empty", (shape, dtype, "meta"))?);
            }

            outs
        }
        true => run(c, &key, &plan, &workspace, &inputs)?
            .try_iter()?
            .collect::<PyResult<_>>()?,
    };

    let mut outputs = outputs.into_iter();
    let mut to_host = Vec::new();

    let result = tree_map(&out, &mut |t| {
        let value = outputs.next().expect("an output");
        let host = ran
            && device_type(&t.getattr("device")?)?.as_deref() == Some("cpu")
            && device_type(&value.getattr("device")?)?.as_deref() != Some("cpu");
        to_host.push(host);

        let value = match host {
            true => value.call_method0("cpu")?,
            false => value,
        };

        returned(value, &t)
    })?;

    let plans = get(c, "_plans")?;
    let record = plans.get_item(&key)?;

    if ran && plain_tensors {
        let (written, written_scalars, written_arguments, host) =
            record
                .get_item(2)?
                .extract::<(Any<'py>, Any<'py>, Any<'py>, Any<'py>)>()?;
        let drawn = record.get_item(3)?;

        let plain = host.get_item(0)?.is_none()
            && !(written.is_truthy()?
                || written_scalars.is_truthy()?
                || written_arguments.is_truthy()?
                || !drawn.is_none());

        if plain && !plan.getattr("neural_engine")?.is_truthy()? && inputs.len()? == args.len() {
            let signature = PyTuple::new(
                py,
                args.iter()
                    .map(|a| a.getattr("_signature"))
                    .collect::<PyResult<Vec<_>>>()?,
            )?;

            let lone = out.cast::<TracedTensor>().is_ok()
                && out.getattr("names")?.is_none()
                && out.getattr("placement")?.is_none()
                && to_host == [false];

            let to_host = match lone {
                true => py.None().into_bound(py),
                false => PyList::new(py, &to_host)?.into_any(),
            };

            get(c, "_fast")?.set_item(
                (signature, compiler_flags(py)?),
                (&plan, &workspace, &out, to_host, &key),
            )?;
        }
    }

    // Write assigned weights, scalars and arguments back, and advance the random stream.
    if ran {
        let nn = module(py, "lumen.nn")?;
        let weights = walked.get_item(2)?;
        let (written, written_scalars, written_arguments) = (
            record.get_item(2)?.get_item(0)?,
            record.get_item(2)?.get_item(1)?,
            record.get_item(2)?.get_item(2)?,
        );
        let target = key.get_item(1)?;

        for k in written.try_iter()? {
            let Some(value) = outputs.next() else { break };
            let w = weights.get_item(k?)?;
            let parameter = w.getattr("_is_parameter")?.is_truthy()?;

            let memory = match parameter {
                true => w.call_method1("_placed", (&target,))?,
                false => w.clone(),
            };

            if !value
                .getattr("storage_id")?
                .eq(memory.getattr("storage_id")?)?
            {
                w.call_method1("copy_", (value,))?;
            } else if parameter {
                w.call_method0("_mark_written")?;
            }
        }

        for slot in written_scalars.try_iter()? {
            let Some(value) = outputs.next() else { break };
            let slot = slot?;
            let (i, path) = (slot.get_item(0)?.extract::<usize>()?, slot.get_item(1)?);
            let like = nn.call_method1("at", (&args[i], &path))?;
            nn.call_method1("assign", (&args[i], &path, python_value(&value, &like)?))?;
        }

        for c4 in record.get_item(4)?.try_iter()? {
            let c4 = c4?;
            let (slot, value) = (c4.get_item(0)?, c4.get_item(1)?);
            let i: usize = slot.get_item(0)?.extract()?;
            nn.call_method1("assign", (&args[i], slot.get_item(1)?, value))?;
        }

        for p in get(c, "_pending")?.try_iter()? {
            let p = p?;
            let (slot, value) = (p.get_item(0)?, p.get_item(1)?);
            let (i, path) = (slot.get_item(0)?.extract::<usize>()?, slot.get_item(1)?);
            let like = nn.call_method1("at", (&args[i], &path))?;
            nn.call_method1("assign", (&args[i], &path, python_value(&value, &like)?))?;
        }

        let arguments: Vec<&Any<'py>> = args.iter().filter(|a| is_tensor(a)).collect();

        for k in written_arguments.try_iter()? {
            let Some(value) = outputs.next() else { break };
            arguments[k?.extract::<usize>()?].call_method1("copy_", (value,))?;
        }

        let drawn = record.get_item(3)?;

        if !drawn.is_none() {
            module(py, "lumen.random")?.call_method1("_advance", (drawn,))?;
        }
    }

    Ok(result)
}
