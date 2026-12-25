use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList, PyTuple};

use crate::graph::Primitive;
use crate::graph::Var;
use crate::graph::ir::convert::{params_of, primitive};
use crate::graph::ir::python::PyGraph;
use crate::graph::tracing::trace::ops::lift;
use crate::graph::tracing::trace::tensor::{TracedTensor, var_of};
use crate::graph::tracing::trace::{current, current_graph, record};

/// Attribute `name` of `x`, None when `x` lacks it or it is None (Python's `getattr(x, name, None)`).
fn attr<'py>(x: &Bound<'py, PyAny>, name: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    Ok(x.getattr_opt(name)?.filter(|v| !v.is_none()))
}

/// `x` as a tuple (Python's `tuple(x)`).
fn tuple<'py>(x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(x.py(), x.try_iter()?.collect::<PyResult<Vec<_>>>()?)
}

/// The two items of `x` (Python's `a, b = x`).
fn pair<'py>(x: &Bound<'py, PyAny>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let items = x.try_iter()?.collect::<PyResult<Vec<_>>>()?;

    match <[_; 2]>::try_from(items) {
        Ok([a, b]) => Ok((a, b)),
        Err(items) => Err(PyValueError::new_err(format!(
            "expected 2 values to unpack, got {}",
            items.len()
        ))),
    }
}

/// A primitive to bind: as Python names it (a name and its params) or already parsed.
pub(crate) enum Op<'a, 'py> {
    Raw(&'a str, &'a Bound<'py, PyDict>),
    Parsed(Primitive),
}

impl<'py> Op<'_, 'py> {
    /// The primitive's name.
    fn name(&self) -> &str {
        match self {
            Op::Raw(name, _) => name,
            Op::Parsed(p) => p.name(),
        }
    }

    /// The primitive's params as `prims` passes them (tuples, not lists).
    fn params(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        match self {
            Op::Raw(_, params) => Ok((*params).clone()),
            Op::Parsed(p) => {
                let params = params_of(py, p)?;

                for (k, value) in params.iter().collect::<Vec<_>>() {
                    if let Ok(list) = value.cast::<PyList>() {
                        params.set_item(k, list.to_tuple())?;
                    }
                }

                Ok(params)
            }
        }
    }

    /// The primitive.
    fn primitive(&self) -> PyResult<Primitive> {
        match self {
            Op::Raw(name, params) => primitive(name, params),
            Op::Parsed(p) => Ok(p.clone()),
        }
    }
}

/// `out`, `op`'s result on `operands`, named by the primitive's rule (`Primitive::names`) when an operand has names.
fn named<'py>(
    out: Bound<'py, PyAny>,
    op: &Op<'_, 'py>,
    operands: &[Bound<'py, PyAny>],
) -> PyResult<Bound<'py, PyAny>> {
    let mut names = Vec::with_capacity(operands.len());

    for x in operands {
        names.push(attr(x, "names")?);
    }

    if names.iter().all(Option::is_none) {
        return Ok(out);
    }

    let mut shapes = Vec::with_capacity(operands.len());

    for (x, names) in operands.iter().zip(&names) {
        let shape: Vec<usize> = x.getattr("shape")?.extract()?;
        let names: Option<Vec<String>> = names.as_ref().map(|n| n.extract()).transpose()?;
        shapes.push((shape, names));
    }

    let operands: Vec<crate::graph::propagation::Named> =
        shapes.iter().map(|(s, n)| (&s[..], n.as_deref())).collect();

    let shape: Vec<usize> = out.getattr("shape")?.extract()?;

    let names = op
        .primitive()?
        .names(&operands, &shape)
        .map_err(PyValueError::new_err)?;

    let names = match names {
        Some(n) => PyTuple::new(out.py(), n)?.into_any(),
        None => out.py().None().into_bound(out.py()),
    };

    out.setattr("names", names)?;
    Ok(out)
}

/// Whether device `d` (a string, a `lumen.device` or None) is a CPU.
fn on_cpu(d: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(!d.is_none() && d.str()?.to_str()?.split(':').next() == Some("cpu"))
}

/// `op` of `operands` recorded in the graph being traced (`bind`); its result named from the operands' names, placed
/// on sharded operands, and run on the host graph when it is scalar work.
pub(crate) fn bound<'py>(
    py: Python<'py>,
    op: Op<'_, 'py>,
    operands: Vec<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let graph = current_graph(py)?;
    let name = op.name().to_string();

    let mut operands = operands
        .into_iter()
        .map(lift)
        .collect::<PyResult<Vec<_>>>()?;

    let mut placed = false;

    for x in &operands {
        placed |= attr(x, "placement")?.is_some();
    }

    if placed {
        let sharding = py.import("lumen.graph.propagation.sharding")?;
        let out = sharding.call_method1(
            "propagate",
            (&name, PyList::new(py, &operands)?, op.params(py)?),
        )?;
        return named(out, &op, &operands);
    }

    // Scalar-only work may run on the host graph; device ops read host values as imported scalar inputs.
    let host = current(py).and_then(|t| t.borrow().host(py));

    if let Some(host) = host {
        let out =
            host.call_method1("bind", (&name, PyList::new(py, &operands)?, op.params(py)?))?;

        if !out.is_none() {
            let same = operands.len() == 1
                && out.getattr("dtype")?.eq(operands[0].getattr("dtype")?)?
                && out.getattr("shape")?.eq(operands[0].getattr("shape")?)?;
            let weak = same && operands[0].getattr("weak")?.is_truthy()?;
            out.setattr("weak", weak)?;
            return named(out, &op, &operands);
        }

        for x in &mut operands {
            if host.call_method1("owns", (&*x,))?.is_truthy()? {
                *x = host.call_method1("imported", (&*x,))?;
            }
        }
    }

    let mut traced = Vec::with_capacity(operands.len());

    for x in &operands {
        match x.cast::<TracedTensor>() {
            Ok(t) if t.borrow().graph.bind(py).is(&graph) => traced.push(t.clone()),
            _ => {
                if let Some(reason) = x.getattr_opt("_not_an_operand")? {
                    return Err(PyTypeError::new_err(reason.call1((&name,))?.unbind()));
                }

                return Err(PyTypeError::new_err(format!(
                    "{name}: operands must be traced tensors of the current trace, got {}",
                    x.repr()?
                )));
            }
        }
    }

    let inputs = traced.iter().map(var_of).collect::<PyResult<Vec<Var>>>()?;

    // The trace's graph is a `Graph`, or a graph-like (a pallas kernel) applying nodes itself.
    let var: Var = match graph.cast::<PyGraph>() {
        Ok(g) => g
            .borrow_mut()
            .inner
            .apply(op.primitive()?, &inputs)
            .map_err(PyValueError::new_err)?,
        Err(_) => graph
            .call_method1("apply", (&name, PyList::new(py, &inputs)?, op.params(py)?))?
            .extract()?,
    };

    record(py, &name, &inputs, || op.params(py), var)?;
    let out = TracedTensor::create(&graph, var, None)?;

    // A unary op keeps a weak (Python-scalar) operand weak only when its type is unchanged.
    let weak = traced.len() == 1 && traced[0].borrow().weak && {
        let (o, x) = (out.borrow(), traced[0].borrow());
        o.dtype == x.dtype && o.shape == x.shape
    };

    out.borrow_mut().weak = weak;

    // Ops on constants alone keep a recipe so the host can replay them.
    if traced.iter().all(|x| !x.borrow().recipe.is_none(py)) {
        let recipe = (&name, op.params(py)?, PyList::new(py, &operands)?);
        out.borrow_mut().recipe = recipe.into_pyobject(py)?.into_any().unbind();
    }

    // Results computed from any CPU operand, or copied to the host, live on the CPU.
    let mut cpu = name == "to_host";

    if name != "to_device" {
        for x in &traced {
            cpu |= on_cpu(x.borrow().device.bind(py))?;
        }
    }

    if cpu {
        out.borrow_mut().device = "cpu:0".into_pyobject(py)?.into_any().unbind();
    }

    named(out.into_any(), &op, &operands)
}

fn call<'py>(
    py: Python<'py>,
    name: &str,
    operands: Vec<Bound<'py, PyAny>>,
    params: &[(&str, Bound<'py, PyAny>)],
) -> PyResult<Bound<'py, PyAny>> {
    let dict = PyDict::new(py);

    for (k, v) in params {
        dict.set_item(k, v)?;
    }

    bound(py, Op::Raw(name, &dict), operands)
}

#[pyfunction]
#[pyo3(signature = (name, *operands, **params))]
pub(crate) fn bind<'py>(
    py: Python<'py>,
    name: &str,
    operands: &Bound<'py, PyTuple>,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let params = match params {
        Some(p) => p.clone(),
        None => PyDict::new(py),
    };

    bound(py, Op::Raw(name, &params), operands.iter().collect())
}

macro_rules! operands_only {
    ($($f:ident($($x:ident),+) => $name:literal;)*) => {
        $(
            #[pyfunction]
            pub(crate) fn $f<'py>($($x: Bound<'py, PyAny>),+) -> PyResult<Bound<'py, PyAny>> {
                let operands = vec![$($x),+];
                call(operands[0].py(), $name, operands, &[])
            }
        )*

        /// Adds the primitives taking only operands to `m`.
        fn register_operands_only(m: &Bound<'_, PyModule>) -> PyResult<()> {
            $(m.add_function(wrap_pyfunction!($f, m)?)?;)*
            Ok(())
        }
    };
}

operands_only! {
    add(x, y) => "add";
    sub(x, y) => "sub";
    mul(x, y) => "mul";
    div(x, y) => "div";
    max(x, y) => "max";
    eq(x, y) => "eq";
    lt(x, y) => "lt";
    neg(x) => "neg";
    exp(x) => "exp";
    log(x) => "log";
    sqrt(x) => "sqrt";
    tanh(x) => "tanh";
    logistic(x) => "logistic";
    select(pred, on_true, on_false) => "select";
    host_wait(x) => "host_wait";
    device_wait(x) => "device_wait";
    to_host(x) => "to_host";
    to_device(x) => "to_device";
    linear_cross_entropy(h, w, target) => "linear_cross_entropy";
    sin(x) => "sin";
    cos(x) => "cos";
    tan(x) => "tan";
    asin(x) => "asin";
    acos(x) => "acos";
    atan(x) => "atan";
    sinh(x) => "sinh";
    cosh(x) => "cosh";
    asinh(x) => "asinh";
    acosh(x) => "acosh";
    atanh(x) => "atanh";
    floor(x) => "floor";
    ceil(x) => "ceil";
    round(x) => "round";
    log1p(x) => "log1p";
    expm1(x) => "expm1";
    exp2(x) => "exp2";
    log2(x) => "log2";
    rsqrt(x) => "rsqrt";
    cbrt(x) => "cbrt";
    erf_inv(x) => "erf_inv";
    is_finite(x) => "is_finite";
    abs(x) => "abs";
    sign(x) => "sign";
    not_(x) => "not";
    population_count(x) => "population_count";
    clz(x) => "clz";
    pow(x, y) => "pow";
    rem(x, y) => "rem";
    min(x, y) => "min";
    and_(x, y) => "and";
    or_(x, y) => "or";
    xor(x, y) => "xor";
    shift_left(x, y) => "shift_left";
    shift_right_logical(x, y) => "shift_right_logical";
    shift_right_arithmetic(x, y) => "shift_right_arithmetic";
    nextafter(x, y) => "nextafter";
}

#[pyfunction]
pub(crate) fn cast<'py>(
    x: Bound<'py, PyAny>,
    new_dtype: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    call(x.py(), "cast", vec![x], &[("new_dtype", new_dtype)])
}

#[pyfunction]
pub(crate) fn reduce_sum<'py>(
    x: Bound<'py, PyAny>,
    axes: Bound<'py, PyAny>,
    accum_dtype: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let axes = tuple(&axes)?.into_any();
    call(
        x.py(),
        "reduce_sum",
        vec![x],
        &[("axes", axes), ("accum_dtype", accum_dtype)],
    )
}

#[pyfunction]
pub(crate) fn reduce_max<'py>(
    x: Bound<'py, PyAny>,
    axes: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let axes = tuple(&axes)?.into_any();
    call(x.py(), "reduce_max", vec![x], &[("axes", axes)])
}

#[pyfunction]
pub(crate) fn cumsum<'py>(
    x: Bound<'py, PyAny>,
    axis: Bound<'py, PyAny>,
    reverse: Bound<'py, PyAny>,
    accum_dtype: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = x.py();
    let axis = py.get_type::<PyInt>().call1((axis,))?;
    let reverse = py.get_type::<PyBool>().call1((reverse,))?;

    call(
        py,
        "cumsum",
        vec![x],
        &[
            ("axis", axis),
            ("reverse", reverse),
            ("accum_dtype", accum_dtype),
        ],
    )
}

#[pyfunction]
pub(crate) fn dot_general<'py>(
    lhs: Bound<'py, PyAny>,
    rhs: Bound<'py, PyAny>,
    dimension_numbers: Bound<'py, PyAny>,
    accum_dtype: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (contracting, batch) = pair(&dimension_numbers)?;
    let (lhs_contracting, rhs_contracting) = pair(&contracting)?;
    let (lhs_batch, rhs_batch) = pair(&batch)?;

    call(
        lhs.py(),
        "dot_general",
        vec![lhs, rhs],
        &[
            ("lhs_contracting", tuple(&lhs_contracting)?.into_any()),
            ("rhs_contracting", tuple(&rhs_contracting)?.into_any()),
            ("lhs_batch", tuple(&lhs_batch)?.into_any()),
            ("rhs_batch", tuple(&rhs_batch)?.into_any()),
            ("accum_dtype", accum_dtype),
        ],
    )
}

#[pyfunction]
pub(crate) fn all_reduce<'py>(
    x: Bound<'py, PyAny>,
    op: Bound<'py, PyAny>,
    ranks: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ranks = tuple(&ranks)?.into_any();
    call(
        x.py(),
        "all_reduce",
        vec![x],
        &[("op", op), ("ranks", ranks)],
    )
}

#[pyfunction]
pub(crate) fn all_gather<'py>(
    x: Bound<'py, PyAny>,
    ranks: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ranks = tuple(&ranks)?.into_any();
    call(x.py(), "all_gather", vec![x], &[("ranks", ranks)])
}

#[pyfunction]
pub(crate) fn reduce_scatter<'py>(
    x: Bound<'py, PyAny>,
    op: Bound<'py, PyAny>,
    ranks: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ranks = tuple(&ranks)?.into_any();
    call(
        x.py(),
        "reduce_scatter",
        vec![x],
        &[("op", op), ("ranks", ranks)],
    )
}

#[pyfunction]
pub(crate) fn all_to_all<'py>(
    x: Bound<'py, PyAny>,
    ranks: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ranks = tuple(&ranks)?.into_any();
    call(x.py(), "all_to_all", vec![x], &[("ranks", ranks)])
}

#[pyfunction]
pub(crate) fn broadcast<'py>(
    x: Bound<'py, PyAny>,
    root: Bound<'py, PyAny>,
    ranks: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ranks = tuple(&ranks)?.into_any();
    call(
        x.py(),
        "broadcast",
        vec![x],
        &[("root", root), ("ranks", ranks)],
    )
}

#[pyfunction]
pub(crate) fn reduce<'py>(
    x: Bound<'py, PyAny>,
    op: Bound<'py, PyAny>,
    root: Bound<'py, PyAny>,
    ranks: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ranks = tuple(&ranks)?.into_any();
    call(
        x.py(),
        "reduce",
        vec![x],
        &[("op", op), ("root", root), ("ranks", ranks)],
    )
}

#[pyfunction]
pub(crate) fn gather_to<'py>(
    x: Bound<'py, PyAny>,
    root: Bound<'py, PyAny>,
    ranks: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ranks = tuple(&ranks)?.into_any();
    call(
        x.py(),
        "gather_to",
        vec![x],
        &[("root", root), ("ranks", ranks)],
    )
}

#[pyfunction]
pub(crate) fn scatter_from<'py>(
    x: Bound<'py, PyAny>,
    root: Bound<'py, PyAny>,
    ranks: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ranks = tuple(&ranks)?.into_any();
    call(
        x.py(),
        "scatter_from",
        vec![x],
        &[("root", root), ("ranks", ranks)],
    )
}

#[pyfunction]
pub(crate) fn send<'py>(
    x: Bound<'py, PyAny>,
    peer: Bound<'py, PyAny>,
    ranks: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ranks = tuple(&ranks)?.into_any();
    call(x.py(), "send", vec![x], &[("peer", peer), ("ranks", ranks)])
}

#[pyfunction]
pub(crate) fn recv<'py>(
    shape: Bound<'py, PyAny>,
    dtype: Bound<'py, PyAny>,
    peer: Bound<'py, PyAny>,
    ranks: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = shape.py();
    let ranks = tuple(&ranks)?.into_any();
    let shape = tuple(&shape)?.into_any();

    let out = call(
        py,
        "recv",
        vec![],
        &[
            ("peer", peer),
            ("ranks", ranks),
            ("dtype", dtype),
            ("shape", shape),
        ],
    )?;

    // Each receive is its own message: never replayed on the host like an op on constants.
    out.setattr("recipe", py.None())?;
    Ok(out)
}

#[pyfunction]
pub(crate) fn reshape<'py>(
    x: Bound<'py, PyAny>,
    new_sizes: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let new_sizes = tuple(&new_sizes)?.into_any();
    call(x.py(), "reshape", vec![x], &[("new_sizes", new_sizes)])
}

#[pyfunction]
pub(crate) fn broadcast_in_dim<'py>(
    x: Bound<'py, PyAny>,
    shape: Bound<'py, PyAny>,
    broadcast_dimensions: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let shape = tuple(&shape)?.into_any();
    let broadcast_dimensions = tuple(&broadcast_dimensions)?.into_any();

    call(
        x.py(),
        "broadcast_in_dim",
        vec![x],
        &[
            ("shape", shape),
            ("broadcast_dimensions", broadcast_dimensions),
        ],
    )
}

#[pyfunction]
pub(crate) fn transpose<'py>(
    x: Bound<'py, PyAny>,
    permutation: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let permutation = tuple(&permutation)?.into_any();
    call(
        x.py(),
        "transpose",
        vec![x],
        &[("permutation", permutation)],
    )
}

#[pyfunction]
#[pyo3(signature = (x, distance = None))]
pub(crate) fn swap_pairs<'py>(
    x: Bound<'py, PyAny>,
    distance: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = x.py();
    let distance = match distance {
        Some(d) => d,
        None => 1i64.into_pyobject(py)?.into_any(),
    };

    call(py, "swap_pairs", vec![x], &[("distance", distance)])
}

#[pyfunction]
pub(crate) fn slice<'py>(
    x: Bound<'py, PyAny>,
    start_indices: Bound<'py, PyAny>,
    limit_indices: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let start_indices = tuple(&start_indices)?.into_any();
    let limit_indices = tuple(&limit_indices)?.into_any();

    call(
        x.py(),
        "slice",
        vec![x],
        &[
            ("start_indices", start_indices),
            ("limit_indices", limit_indices),
        ],
    )
}

/// Start indices as the primitives take them: a scalar each, Python ints as constants of the traced ones' dtype
/// (int32 if none).
fn start_indices<'py>(start_indices: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let py = start_indices.py();

    let indices = start_indices.try_iter()?.collect::<PyResult<Vec<_>>>()?;

    let dtype = match indices.iter().find(|i| !i.is_instance_of::<PyInt>()) {
        Some(i) => lift(i.clone())?.getattr("dtype")?,
        None => "int32".into_pyobject(py)?.into_any(),
    };

    indices
        .into_iter()
        .map(|i| match i.is_instance_of::<PyInt>() {
            true => full_of(py, PyTuple::empty(py).into_any(), i, dtype.clone()),
            false => Ok(i),
        })
        .collect()
}

#[pyfunction]
pub(crate) fn dynamic_slice<'py>(
    x: Bound<'py, PyAny>,
    start_indices: Bound<'py, PyAny>,
    slice_sizes: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut operands = vec![x];
    operands.extend(self::start_indices(&start_indices)?);
    let slice_sizes = tuple(&slice_sizes)?.into_any();

    call(
        start_indices.py(),
        "dynamic_slice",
        operands,
        &[("slice_sizes", slice_sizes)],
    )
}

#[pyfunction]
pub(crate) fn dynamic_update_slice<'py>(
    x: Bound<'py, PyAny>,
    update: Bound<'py, PyAny>,
    start_indices: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut operands = vec![x, update];
    operands.extend(self::start_indices(&start_indices)?);
    call(start_indices.py(), "dynamic_update_slice", operands, &[])
}

#[pyfunction]
pub(crate) fn gather<'py>(
    x: Bound<'py, PyAny>,
    indices: Bound<'py, PyAny>,
    axis: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    call(x.py(), "gather", vec![x, indices], &[("axis", axis)])
}

#[pyfunction]
pub(crate) fn take_along_axis<'py>(
    x: Bound<'py, PyAny>,
    indices: Bound<'py, PyAny>,
    axis: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    call(
        x.py(),
        "take_along_axis",
        vec![x, indices],
        &[("axis", axis)],
    )
}

#[pyfunction]
pub(crate) fn scatter_add<'py>(
    x: Bound<'py, PyAny>,
    indices: Bound<'py, PyAny>,
    updates: Bound<'py, PyAny>,
    axis: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    call(
        x.py(),
        "scatter_add",
        vec![x, indices, updates],
        &[("axis", axis)],
    )
}

#[pyfunction]
#[pyo3(signature = (operands, name, kernel, mutated, overlappable = None))]
pub(crate) fn _custom_call<'py>(
    operands: Bound<'py, PyAny>,
    name: Bound<'py, PyAny>,
    kernel: Bound<'py, PyAny>,
    mutated: Bound<'py, PyAny>,
    overlappable: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let py = operands.py();
    let operands = operands.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let mutated = tuple(&mutated)?;

    let mut pairs = Vec::new();

    if let Some(o) = overlappable {
        for pair in o.try_iter()? {
            pairs.push(tuple(&pair?)?);
        }
    }

    let first = call(
        py,
        "custom_call",
        operands.clone(),
        &[
            ("op", name),
            ("kernel", kernel),
            ("mutated", mutated.clone().into_any()),
            ("overlappable", PyList::new(py, pairs)?.into_any()),
        ],
    )?;

    let mut values = vec![first.clone()];

    for (k, m) in mutated.iter().enumerate().skip(1) {
        let operand = &operands[m.extract::<usize>()?];
        let shape = tuple(&operand.getattr("shape")?)?.into_any();

        values.push(call(
            py,
            "fusion_output",
            vec![first.clone()],
            &[
                ("index", k.into_pyobject(py)?.into_any()),
                ("dtype", operand.getattr("dtype")?),
                ("shape", shape),
            ],
        )?);
    }

    PyList::new(py, values)
}

#[pyfunction]
pub(crate) fn concatenate<'py>(
    operands: Bound<'py, PyAny>,
    dimension: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = operands.py();
    let operands = operands.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    call(py, "concatenate", operands, &[("dimension", dimension)])
}

/// `full(shape, fill_value, dtype)`.
fn full_of<'py>(
    py: Python<'py>,
    shape: Bound<'py, PyAny>,
    fill_value: Bound<'py, PyAny>,
    dtype: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let shape = tuple(&shape)?.into_any();

    call(
        py,
        "full",
        vec![],
        &[
            ("shape", shape),
            ("fill_value", fill_value),
            ("dtype", dtype),
        ],
    )
}

#[pyfunction]
pub(crate) fn full<'py>(
    shape: Bound<'py, PyAny>,
    fill_value: Bound<'py, PyAny>,
    dtype: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    full_of(shape.py(), shape, fill_value, dtype)
}

#[pyfunction]
pub(crate) fn random_bits<'py>(
    seed: Bound<'py, PyAny>,
    start: Bound<'py, PyAny>,
    shape: Bound<'py, PyAny>,
    offset: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let shape = tuple(&shape)?.into_any();

    call(
        seed.py(),
        "random_bits",
        vec![seed, start],
        &[("shape", shape), ("offset", offset)],
    )
}

#[pyfunction]
pub(crate) fn iota<'py>(
    dtype: Bound<'py, PyAny>,
    shape: Bound<'py, PyAny>,
    dimension: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = dtype.py();
    let shape = tuple(&shape)?.into_any();

    call(
        py,
        "iota",
        vec![],
        &[("dtype", dtype), ("shape", shape), ("dimension", dimension)],
    )
}

#[pyfunction]
pub(crate) fn reduce_precision<'py>(
    x: Bound<'py, PyAny>,
    exponent_bits: Bound<'py, PyAny>,
    mantissa_bits: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    call(
        x.py(),
        "reduce_precision",
        vec![x],
        &[
            ("exponent_bits", exponent_bits),
            ("mantissa_bits", mantissa_bits),
        ],
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register_operands_only(m)?;

    m.add_function(wrap_pyfunction!(bind, m)?)?;
    m.add_function(wrap_pyfunction!(_custom_call, m)?)?;
    m.add_function(wrap_pyfunction!(cast, m)?)?;
    m.add_function(wrap_pyfunction!(reduce_sum, m)?)?;
    m.add_function(wrap_pyfunction!(reduce_max, m)?)?;
    m.add_function(wrap_pyfunction!(cumsum, m)?)?;
    m.add_function(wrap_pyfunction!(dot_general, m)?)?;
    m.add_function(wrap_pyfunction!(all_reduce, m)?)?;
    m.add_function(wrap_pyfunction!(all_gather, m)?)?;
    m.add_function(wrap_pyfunction!(reduce_scatter, m)?)?;
    m.add_function(wrap_pyfunction!(all_to_all, m)?)?;
    m.add_function(wrap_pyfunction!(broadcast, m)?)?;
    m.add_function(wrap_pyfunction!(reduce, m)?)?;
    m.add_function(wrap_pyfunction!(gather_to, m)?)?;
    m.add_function(wrap_pyfunction!(scatter_from, m)?)?;
    m.add_function(wrap_pyfunction!(send, m)?)?;
    m.add_function(wrap_pyfunction!(recv, m)?)?;
    m.add_function(wrap_pyfunction!(reshape, m)?)?;
    m.add_function(wrap_pyfunction!(broadcast_in_dim, m)?)?;
    m.add_function(wrap_pyfunction!(transpose, m)?)?;
    m.add_function(wrap_pyfunction!(swap_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(slice, m)?)?;
    m.add_function(wrap_pyfunction!(dynamic_slice, m)?)?;
    m.add_function(wrap_pyfunction!(dynamic_update_slice, m)?)?;
    m.add_function(wrap_pyfunction!(gather, m)?)?;
    m.add_function(wrap_pyfunction!(take_along_axis, m)?)?;
    m.add_function(wrap_pyfunction!(scatter_add, m)?)?;
    m.add_function(wrap_pyfunction!(concatenate, m)?)?;
    m.add_function(wrap_pyfunction!(full, m)?)?;
    m.add_function(wrap_pyfunction!(random_bits, m)?)?;
    m.add_function(wrap_pyfunction!(iota, m)?)?;
    m.add_function(wrap_pyfunction!(reduce_precision, m)?)?;
    Ok(())
}
