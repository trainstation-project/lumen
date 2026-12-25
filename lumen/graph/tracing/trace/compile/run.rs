//! Running a plan, captured and replayed as a CUDA graph where it can be.

use super::*;

/// `plan.run_in(workspace, inputs)` for signature `key`; on CUDA with `config.compiler.cuda_graphs`, a plan a graph can
/// capture runs as usual on its first call, is captured on its second, and from then on replays (see `_C.pyi`).
pub(super) fn run<'py>(
    c: &Bound<'py, Compiled>,
    key: &Any<'py>,
    plan: &Any<'py>,
    workspace: &Any<'py>,
    inputs: &Any<'py>,
) -> PyResult<Any<'py>> {
    let py = c.py();
    let builtins = module(py, "builtins")?;
    let plan_id = builtins.call_method1("id", (plan,))?;
    let graphs = get(c, "_graphs")?;
    let record = graphs.call_method1("get", (&plan_id, PyTuple::empty(py)))?;
    let plain_run = || plan.call_method1("run_in", (workspace, inputs));

    if record.is_none() || !c.call_method1("_capturable", (key, plan))?.is_truthy()? {
        return plain_run();
    }

    let profiler = module(py, "lumen.profiler._C")?;

    if profiler.call_method0("_profiler_enabled")?.is_truthy()?
        && !profiler
            .call_method0("_profiler_cuda_enabled")?
            .is_truthy()?
    {
        return plain_run();
    }

    let layout = get(c, "_plans")?.get_item(key)?.get_item(5)?;
    let arg_positions = positions_of(&layout, &["arg"])?;
    let scalar_positions = positions_of(&layout, &SCALARS)?;

    let mut fixed = vec![workspace.call_method0("data_ptr")?];

    for (i, t) in inputs.try_iter()?.enumerate() {
        if !arg_positions.contains(&i) && !scalar_positions.contains(&i) {
            fixed.push(t?.call_method0("data_ptr")?);
        }
    }

    let fixed = PyList::new(py, fixed)?;
    let tensor_fn = module(py, "lumen.tensor")?.getattr("tensor")?;

    // Copies this call's arguments into `buffers` and its runtime scalars into `vectors`, one copy a vector: on
    // `graph`'s stream when given, so the host doesn't wait for its last replay.
    let stage =
        |buffers: &Any<'py>, vectors: &Any<'py>, graph: Option<&Any<'py>>| -> PyResult<()> {
            let copy = |dst: Any<'py>, src: Any<'py>| -> PyResult<()> {
                match graph {
                    Some(g) => g.call_method1("stage", (dst, src))?,
                    None => dst.call_method1("copy_", (src,))?,
                };

                Ok(())
            };

            for (&i, buffer) in arg_positions.iter().zip(buffers.try_iter()?) {
                let input = inputs.get_item(i)?;

                let input = match input.call_method0("is_contiguous")?.is_truthy()? {
                    true => input,
                    false => input.call_method0("contiguous")?,
                };

                copy(buffer?, input)?;
            }

            for v in vectors.try_iter()? {
                let v = v?;
                let (positions, vector) = (v.get_item(0)?, v.get_item(1)?);

                let items = positions
                    .try_iter()?
                    .map(|i| inputs.get_item(i?)?.call_method0("item"))
                    .collect::<PyResult<Vec<_>>>()?;

                let kwargs = PyDict::new(py);
                kwargs.set_item("dtype", vector.getattr("dtype")?)?;
                copy(
                    vector,
                    tensor_fn.call((PyList::new(py, items)?,), Some(&kwargs))?,
                )?;
            }

            Ok(())
        };

    if record.len()? > 0 && record.get_item(3)?.eq(&fixed)? {
        let (graph, buffers, vectors, outputs) = (
            record.get_item(0)?,
            record.get_item(1)?,
            record.get_item(2)?,
            record.get_item(4)?,
        );
        stage(&buffers, &vectors, Some(&graph))?;

        if profiler.call_method0("_profiler_enabled")?.is_truthy()? {
            let range =
                module(py, "lumen.profiler")?.call_method1("record_function", ("CUDA graph",))?;
            range.call_method0("__enter__")?;
            let replayed = graph.call_method0("replay");
            range.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
            replayed?;
        } else {
            graph.call_method0("replay")?;
        }

        return Ok(outputs);
    }

    let warm = get(c, "_warm")?;

    if !warm.contains(&plan_id)? {
        // The first call compiles the plan's kernels, which capturing cannot.
        warm.call_method1("add", (&plan_id,))?;
        return plain_run();
    }

    let triton = module(py, "lumen.codegen.devices.triton")?;
    let cuda_graph = module(py, "lumen.runtime.stream._C")?.getattr("CudaGraph")?;
    graphs.call_method1("pop", (&plan_id, py.None()))?;
    let target = key.get_item(1)?;

    let mut buffers = Vec::new();

    for &i in &arg_positions {
        let input = inputs.get_item(i)?;
        let shape = PyList::new(
            py,
            input
                .call_method0("to_local")?
                .getattr("shape")?
                .try_iter()?
                .collect::<PyResult<Vec<_>>>()?,
        )?;
        buffers.push(
            tensor_class(py).call_method1("empty", (shape, input.getattr("dtype")?, &target))?,
        );
    }

    let by_dtype = PyDict::new(py);

    for &i in &scalar_positions {
        let dtype = inputs.get_item(i)?.getattr("dtype")?;
        by_dtype
            .call_method1("setdefault", (&dtype, PyList::empty(py)))?
            .call_method1("append", (i,))?;
    }

    let mut vectors = Vec::new();

    for (dtype, positions) in by_dtype.iter() {
        let vector = tensor_class(py).call_method1(
            "empty",
            (PyList::new(py, [positions.len()?])?, &dtype, &target),
        )?;
        vectors.push(PyTuple::new(py, [positions, vector])?);
    }

    let buffers = PyList::new(py, buffers)?;
    let vectors = PyList::new(py, vectors)?;
    stage(buffers.as_any(), vectors.as_any(), None)?;

    let captured = PyList::new(py, inputs.try_iter()?.collect::<PyResult<Vec<_>>>()?)?;

    for (&i, buffer) in arg_positions.iter().zip(buffers.iter()) {
        captured.set_item(i, buffer)?;
    }

    for v in vectors.iter() {
        let (positions, vector) = (v.get_item(0)?, v.get_item(1)?);

        for (j, i) in positions.try_iter()?.enumerate() {
            captured.set_item(
                i?.extract::<usize>()?,
                vector.call_method1("select", (0, j))?,
            )?;
        }
    }

    let graph = cuda_graph.call1((&target,))?;

    let attempt = (|| -> PyResult<Any<'py>> {
        let stream = triton.call_method1("on_stream", (graph.getattr("stream")?,))?;
        stream.call_method0("__enter__")?;
        let outputs = plan.call_method1("run_in", (workspace, &captured));

        match &outputs {
            Ok(_) => stream.call_method1("__exit__", (py.None(), py.None(), py.None()))?,
            Err(e) => stream.call_method1("__exit__", (e.get_type(py), e.value(py), py.None()))?,
        };

        let outputs = outputs?;
        graph.call_method0("end")?;
        Ok(outputs)
    })();

    let outputs = match attempt {
        Ok(o) => o,
        Err(e) => {
            // Dropping the graph ends its capture, so lumen launches on its own stream again.
            drop(graph);

            if e.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py)
                || e.is_instance_of::<pyo3::exceptions::PySystemExit>(py)
            {
                return Err(e);
            }

            graphs.set_item(&plan_id, py.None())?;
            module(py, "warnings")?.call_method1(
                "warn",
                (format!(
                    "{}: a CUDA graph could not capture its plan, which runs uncaptured: {}",
                    get(c, "_fn")?.getattr("__name__")?.str()?,
                    e.value(py).str()?
                ),),
            )?;

            return plain_run();
        }
    };

    graph.call_method0("replay")?;
    graphs.set_item(&plan_id, (&graph, &buffers, &vectors, &fixed, &outputs))?;
    Ok(outputs)
}
