use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyList, PyString, PyTuple};

use super::{Any, broadcast_to, emit, names_module};
use crate::graph::Primitive;
use crate::graph::tracing::prims;
use crate::graph::tracing::trace::tensor::{T, TracedTensor, names, placement, shape};

/// A start of a dynamic slice: a constant or a 0-d traced integer read when it runs.
pub(crate) enum Start {
    Int(usize),
    Tensor(Py<TracedTensor>),
}

/// A view's op: how it is derived from its base.
pub(crate) enum ViewOp {
    Reshape(Vec<usize>),
    Permute(Vec<usize>),
    Slice(Vec<usize>, Vec<usize>),
    DynamicSlice(Vec<Start>, Vec<usize>),
}

impl Start {
    /// The start as `prims.dynamic_slice` takes it.
    fn object<'py>(&self, py: Python<'py>) -> PyResult<Any<'py>> {
        match self {
            Start::Int(i) => Ok(i.into_pyobject(py)?.into_any()),
            Start::Tensor(t) => Ok(t.bind(py).clone().into_any()),
        }
    }
}

impl ViewOp {
    /// A copy of the op.
    pub(crate) fn clone_ref(&self, py: Python<'_>) -> Self {
        let starts = |s: &[Start]| {
            s.iter()
                .map(|s| match s {
                    Start::Int(i) => Start::Int(*i),
                    Start::Tensor(t) => Start::Tensor(t.clone_ref(py)),
                })
                .collect()
        };

        match self {
            ViewOp::Reshape(s) => ViewOp::Reshape(s.clone()),
            ViewOp::Permute(p) => ViewOp::Permute(p.clone()),
            ViewOp::Slice(s, l) => ViewOp::Slice(s.clone(), l.clone()),
            ViewOp::DynamicSlice(s, n) => ViewOp::DynamicSlice(starts(s), n.clone()),
        }
    }

    /// Whether `other` is the same op (traced starts by identity).
    pub(crate) fn same(&self, other: &ViewOp) -> bool {
        let start = |a: &Start, b: &Start| match (a, b) {
            (Start::Int(x), Start::Int(y)) => x == y,
            (Start::Tensor(x), Start::Tensor(y)) => x.is(y),
            _ => false,
        };

        match (self, other) {
            (ViewOp::Reshape(a), ViewOp::Reshape(b)) | (ViewOp::Permute(a), ViewOp::Permute(b)) => {
                a == b
            }
            (ViewOp::Slice(a, b), ViewOp::Slice(c, d)) => a == c && b == d,
            (ViewOp::DynamicSlice(a, b), ViewOp::DynamicSlice(c, d)) => {
                b == d && a.len() == c.len() && a.iter().zip(c).all(|(x, y)| start(x, y))
            }
            _ => false,
        }
    }

    /// `x` through the op.
    fn apply<'py>(&self, x: &T<'py>) -> PyResult<T<'py>> {
        let py = x.py();

        match self {
            ViewOp::Reshape(s) => reshaped(x, s),
            ViewOp::Permute(p) => transposed(x, p),
            ViewOp::Slice(s, l) => sliced(x, s, l),
            ViewOp::DynamicSlice(starts, sizes) => {
                let starts = starts
                    .iter()
                    .map(|s| s.object(py))
                    .collect::<PyResult<Vec<_>>>()?;

                Ok(prims::dynamic_slice(
                    x.clone().into_any(),
                    PyList::new(py, starts)?.into_any(),
                    PyTuple::new(py, sizes)?.into_any(),
                )?
                .cast_into()?)
            }
        }
    }

    /// The starts of the part of a tensor the op takes, for writing it back (`dynamic_update_slice`).
    fn starts<'py>(&self, py: Python<'py>) -> PyResult<Any<'py>> {
        match self {
            ViewOp::Slice(s, _) => Ok(PyTuple::new(py, s)?.into_any()),
            ViewOp::DynamicSlice(s, _) => Ok(PyTuple::new(
                py,
                s.iter()
                    .map(|s| s.object(py))
                    .collect::<PyResult<Vec<_>>>()?,
            )?
            .into_any()),
            _ => unreachable!("only slices write back at their start"),
        }
    }
}

/// `x` reshaped to `shape`.
pub(crate) fn reshaped<'py>(x: &T<'py>, shape: &[usize]) -> PyResult<T<'py>> {
    emit(
        x.py(),
        Primitive::Reshape {
            new_sizes: shape.to_vec(),
        },
        &[x],
    )
}

/// `x` with result dimension `i` taken from dimension `permutation[i]`.
pub(crate) fn transposed<'py>(x: &T<'py>, permutation: &[usize]) -> PyResult<T<'py>> {
    emit(
        x.py(),
        Primitive::Transpose {
            permutation: permutation.to_vec(),
        },
        &[x],
    )
}

/// The block `[starts, limits)` of `x`.
fn sliced<'py>(x: &T<'py>, starts: &[usize], limits: &[usize]) -> PyResult<T<'py>> {
    let p = Primitive::Slice {
        start_indices: starts.to_vec(),
        limit_indices: limits.to_vec(),
        view: false,
    };

    emit(x.py(), p, &[x])
}

/// Its base, None if it is not a view.
pub(crate) fn base<'py>(t: &T<'py>) -> Option<T<'py>> {
    t.borrow().base.as_ref().map(|b| b.bind(t.py()).clone())
}

/// Its view ops.
fn ops_of(t: &T<'_>) -> Vec<ViewOp> {
    t.borrow().ops.iter().map(|o| o.clone_ref(t.py())).collect()
}

/// The view `ops` derive from `base`'s current value.
pub(crate) fn derive<'py>(base: &T<'py>, ops: &[ViewOp]) -> PyResult<T<'py>> {
    let mut x = base.clone();

    for op in ops {
        x = op.apply(&x)?;
    }

    Ok(x)
}

/// `x` with the part `ops` derive from it replaced by `value`: a reshape's back, a permute's inverse, a slice's
/// written at its start (`dynamic_update_slice`).
pub(crate) fn scatter<'py>(x: &T<'py>, ops: &[ViewOp], value: &T<'py>) -> PyResult<T<'py>> {
    let py = x.py();

    let Some(op) = ops.first() else {
        return Ok(value.clone());
    };

    let new = scatter(&op.apply(x)?, &ops[1..], value)?;

    match op {
        ViewOp::Reshape(_) => reshaped(&new, &shape(x)),
        ViewOp::Permute(p) => {
            let mut inverse: Vec<usize> = (0..p.len()).collect();
            inverse.sort_by_key(|&i| p[i]);
            transposed(&new, &inverse)
        }
        _ => Ok(
            prims::dynamic_update_slice(x.clone().into_any(), new.into_any(), op.starts(py)?)?
                .cast_into()?,
        ),
    }
}

/// `out`, `op` of `x`, as a view of `x`'s base: it reads the base's assignments (`copy_`), and its own reach the
/// base.
pub(crate) fn view<'py>(x: &T<'py>, out: T<'py>, op: ViewOp) -> PyResult<T<'py>> {
    let b = base(x).unwrap_or_else(|| x.clone());
    let mut ops = ops_of(x);
    ops.push(op);

    {
        let version = b.borrow().version;
        let mut m = out.borrow_mut();
        m.base = Some(b.unbind());
        m.ops = ops;
        m.seen = version;
    }

    Ok(out)
}

/// A view of traced `x` named `names` and placed by `placement` as a tensor of global `shape`, unchecked: metadata
/// alone, no op.
pub(crate) fn view_as<'py>(
    x: &T<'py>,
    names: Any<'py>,
    placement: Any<'py>,
    shape: Vec<usize>,
) -> PyResult<T<'py>> {
    let py = x.py();
    let (graph, var, device) = {
        let r = x.borrow();
        (r.graph.bind(py).clone(), r.var, r.device.bind(py).clone())
    };

    let out = TracedTensor::create(&graph, var, Some(device))?;
    let b = base(x).unwrap_or_else(|| x.clone());
    let ops = ops_of(x);

    {
        let r = x.borrow();
        let version = b.borrow().version;
        let mut m = out.borrow_mut();
        m.base = Some(b.clone().unbind());
        m.ops = ops;
        m.seen = version;
        m.weak = r.weak;
        m.recipe = r.recipe.clone_ref(py);
        m.names = names.unbind();
        m.placement = placement.unbind();
        m.shape = shape;
    }

    Ok(out)
}

/// Traced `x` named `names` (unchecked), with no op: `x` itself if it has them, else a view of `x`.
pub(crate) fn renamed<'py>(x: &T<'py>, names: Any<'py>) -> PyResult<T<'py>> {
    if self::names(x).eq(&names)? {
        return Ok(x.clone());
    }

    view_as(x, names, placement(x), shape(x))
}

/// `out`, the result of an op on traced `x` (`x` itself when the op changed nothing), named `names`.
pub(crate) fn with_names<'py>(
    out: T<'py>,
    names: Any<'py>,
    x: Option<&T<'py>>,
) -> PyResult<T<'py>> {
    if let Some(x) = x
        && out.is(x)
    {
        return renamed(x, names);
    }

    out.borrow_mut().names = names.unbind();
    Ok(out)
}

/// The contiguous strides of `shape`.
fn contiguous(shape: &[usize]) -> Vec<usize> {
    (0..shape.len())
        .map(|d| shape[d + 1..].iter().product())
        .collect()
}

/// `x`'s strides as torch's view of its base (contiguous) would have them: its ops' strides from the base's.
fn strides(x: &T<'_>) -> Vec<usize> {
    let b = base(x).unwrap_or_else(|| x.clone());
    let mut shape = self::shape(&b);
    let mut strides = contiguous(&shape);

    for op in x.borrow().ops.iter() {
        match op {
            ViewOp::Reshape(new) => {
                // A recorded reshape always had strides.
                strides = reshape_strides(&shape, &strides, new).unwrap_or_default();
                shape = new.clone();
            }
            ViewOp::Permute(p) => {
                strides = p.iter().map(|&d| strides[d]).collect();
                shape = p.iter().map(|&d| shape[d]).collect();
            }
            ViewOp::DynamicSlice(_, sizes) => shape = sizes.clone(),
            ViewOp::Slice(s, l) => shape = s.iter().zip(l).map(|(s, l)| l - s).collect(),
        }
    }

    strides
}

/// The strides of a view of `new_shape` of a tensor of `shape` at `strides`, or None if there is none (torch:
/// `computeStride`).
pub(crate) fn reshape_strides(
    shape: &[usize],
    strides: &[usize],
    new_shape: &[usize],
) -> Option<Vec<usize>> {
    if shape.is_empty() {
        return Some(vec![1; new_shape.len()]);
    }

    if shape.iter().product::<usize>() == 0 {
        return Some(contiguous(new_shape));
    }

    let mut new_strides = vec![0; new_shape.len()];
    let mut view_d = new_shape.len() as isize - 1;
    let (mut chunk_stride, mut tensor_numel, mut view_numel) = (strides[strides.len() - 1], 1, 1);

    for d in (0..shape.len()).rev() {
        tensor_numel *= shape[d];

        if d == 0 || (shape[d - 1] != 1 && strides[d - 1] != tensor_numel * chunk_stride) {
            while view_d >= 0 && (view_numel < tensor_numel || new_shape[view_d as usize] == 1) {
                new_strides[view_d as usize] = view_numel * chunk_stride;
                view_numel *= new_shape[view_d as usize];
                view_d -= 1;
            }

            if view_numel != tensor_numel {
                return None;
            }

            if d > 0 {
                (chunk_stride, tensor_numel, view_numel) = (strides[d - 1], 1, 1);
            }
        }
    }

    (view_d == -1).then_some(new_strides)
}

/// `dim` (a position in `[-ndim, ndim)` or an axis name of `names`) as a nonnegative dimension (`names.axis`).
pub(crate) fn dim(dim: &Any<'_>, ndim: usize, names: &Any<'_>) -> PyResult<usize> {
    names_module(dim.py())?
        .call_method1("axis", (dim, ndim, names))?
        .extract()
}

/// A `dim=` argument (None, an int or a name, or a sequence of them) as a sorted list; None or `()` means every
/// dimension.
pub(crate) fn dims(d: &Any<'_>, ndim: usize, names: &Any<'_>) -> PyResult<Vec<usize>> {
    if d.is_none() || d.eq(PyTuple::empty(d.py()))? {
        return Ok((0..ndim).collect());
    }

    let items: Vec<Any<'_>> = match d.is_instance_of::<PyInt>() || d.is_instance_of::<PyString>() {
        true => vec![d.clone()],
        false => d.try_iter()?.collect::<PyResult<_>>()?,
    };

    let mut out = Vec::new();

    for i in items {
        let i = dim(&i, ndim, names)?;

        if i < ndim && !out.contains(&i) {
            out.push(i);
        }
    }

    out.sort();
    Ok(out)
}

/// `*sizes` or a single sequence of sizes, as `reshape` and friends take.
pub(crate) fn sizes<'py>(args: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyTuple>> {
    if args.len() == 1 && !args.get_item(0)?.is_instance_of::<PyInt>() {
        let items = args
            .get_item(0)?
            .try_iter()?
            .collect::<PyResult<Vec<_>>>()?;
        return PyTuple::new(args.py(), items);
    }

    Ok(args.clone())
}

/// `x` reshaped to `new` (one `-1` inferred), a view of it when torch's strides allow one.
pub(crate) fn reshape<'py>(x: &T<'py>, mut new: Vec<i64>) -> PyResult<T<'py>> {
    let own = shape(x);
    let numel = own.iter().product::<usize>() as i64;

    if new.iter().filter(|&&n| n == -1).count() > 1 {
        return Err(PyRuntimeError::new_err(
            "only one dimension can be inferred",
        ));
    }

    let invalid = |new: &[i64]| {
        PyRuntimeError::new_err(format!(
            "shape '{new:?}' is invalid for input of size {numel}"
        ))
    };

    if let Some(at) = new.iter().position(|&n| n == -1) {
        let known: i64 = new.iter().filter(|&&n| n != -1).product();

        if known == 0 || numel % known != 0 {
            return Err(invalid(&new));
        }

        new[at] = numel / known;
    }

    if new.iter().product::<i64>() != numel || new.iter().any(|&n| n < 0) {
        return Err(invalid(&new));
    }

    let new: Vec<usize> = new.iter().map(|&n| n as usize).collect();

    if new == own {
        return Ok(x.clone());
    }

    let out = reshaped(x, &new)?;

    // Only a reshape torch could do without copying stays a view that sees later in-place writes.
    match reshape_strides(&own, &strides(x), &new) {
        Some(_) => view(x, out, ViewOp::Reshape(new)),
        None => Ok(out),
    }
}

/// `x` reshaped to `shape` (no `-1`).
fn reshape_to<'py>(x: &T<'py>, shape: &[usize]) -> PyResult<T<'py>> {
    reshape(x, shape.iter().map(|&n| n as i64).collect())
}

/// Dimensions `start..=end` of `x` merged into one.
pub(crate) fn flatten<'py>(x: &T<'py>, start: &Any<'py>, end: &Any<'py>) -> PyResult<T<'py>> {
    if start.is_instance_of::<PyList>() || start.is_instance_of::<PyTuple>() {
        return merge(x, start, end);
    }

    let own = shape(x);

    if own.is_empty() {
        return reshape(x, vec![1]);
    }

    let n = names(x);
    let (start, end) = (dim(start, own.len(), &n)?, dim(end, own.len(), &n)?);

    let new = own[..start]
        .iter()
        .map(|&s| s as i64)
        .chain([-1])
        .chain(own[end + 1..].iter().map(|&s| s as i64))
        .collect();

    reshape(x, new)
}

/// Named `flatten`: `axes` (names) merged into one axis named `into`, where the first of them stored is.
pub(crate) fn merge<'py>(x: &T<'py>, axes: &Any<'py>, into: &Any<'py>) -> PyResult<T<'py>> {
    let py = x.py();
    let names_mod = names_module(py)?;

    if !into.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(format!(
            "flatten: the merged axis needs a name, got {}",
            into.repr()?
        )));
    }

    let axes: Vec<String> = names_mod
        .call_method1("check", (axes, axes.len()?, "flatten"))?
        .extract()?;

    if axes.is_empty() {
        return Err(PyValueError::new_err("flatten: name the axes to merge"));
    }

    let own_names = names(x);

    for n in &axes {
        names_mod.call_method1("position", (&own_names, n, "flatten"))?;
    }

    let own: Vec<String> = own_names.extract()?;
    let into: String = into.extract()?;
    let position = |n: &String| own.iter().position(|m| m == n).expect("a checked name");

    // The merged group goes where its first stored axis is, so an adjacent group needs no transpose.
    let at = axes.iter().map(position).min().expect("an axis");
    let before: Vec<&String> = own[..at].iter().filter(|n| !axes.contains(n)).collect();
    let after: Vec<&String> = own[at..].iter().filter(|n| !axes.contains(n)).collect();

    let merged: Vec<&String> = before
        .iter()
        .copied()
        .chain([&into])
        .chain(after.iter().copied())
        .collect();
    let new_names = names_mod.call_method1(
        "check",
        (PyTuple::new(py, &merged)?, merged.len(), "flatten"),
    )?;

    let sizes = shape(x);
    let size = |n: &String| sizes[position(n)];

    let new: Vec<usize> = before
        .iter()
        .map(|n| size(n))
        .chain([axes.iter().map(&size).product()])
        .chain(after.iter().map(|n| size(n)))
        .collect();

    let order: Vec<&String> = before
        .iter()
        .copied()
        .chain(axes.iter())
        .chain(after.iter().copied())
        .collect();
    let aligned = align_to(x, PyTuple::new(py, order)?.into_any())?;
    with_names(reshape_to(&aligned, &new)?, new_names, Some(&aligned))
}

/// Dimension `dim` of `x` split into dimensions of `sizes` (torch's `unflatten`); named sizes name the new axes.
pub(crate) fn unflatten<'py>(x: &T<'py>, dim: &Any<'py>, sizes: &Any<'py>) -> PyResult<T<'py>> {
    let py = x.py();
    let own = shape(x);
    let own_names = names(x);
    let d = self::dim(dim, own.len(), &own_names)?;

    let pairs: Vec<Any<'py>> = match sizes.cast::<PyDict>() {
        Ok(dict) => dict.items().iter().collect(),
        Err(_) => sizes.try_iter()?.collect::<PyResult<_>>()?,
    };

    let named = !pairs.is_empty()
        && pairs
            .iter()
            .all(|p| p.is_instance_of::<PyList>() || p.is_instance_of::<PyTuple>());
    let int = py.get_type::<PyInt>();

    let mut parts: Vec<i64> = pairs
        .iter()
        .map(|p| match named {
            true => int.call1((p.get_item(1)?,))?.extract(),
            false => int.call1((p,))?.extract(),
        })
        .collect::<PyResult<_>>()?;

    if parts.is_empty() {
        return Err(PyValueError::new_err(
            "unflatten: give the sizes to split into",
        ));
    }

    let n = own[d] as i64;

    if parts.iter().filter(|&&p| p == -1).count() > 1 {
        return Err(PyValueError::new_err(format!(
            "unflatten: only one size can be inferred, got {parts:?}"
        )));
    }

    let bad = |parts: &[i64]| -> PyResult<PyErr> {
        Ok(PyValueError::new_err(format!(
            "unflatten: dimension {} of size {n} does not split into {parts:?}",
            dim.repr()?
        )))
    };

    let known: i64 = parts.iter().filter(|&&p| p != -1).product();

    if let Some(at) = parts.iter().position(|&p| p == -1) {
        if known == 0 || n % known != 0 {
            return Err(bad(&parts)?);
        }

        parts[at] = n / known;
    }

    if parts.iter().product::<i64>() != n {
        return Err(bad(&parts)?);
    }

    let new = own[..d]
        .iter()
        .map(|&s| s as i64)
        .chain(parts.iter().copied())
        .chain(own[d + 1..].iter().map(|&s| s as i64))
        .collect();

    let out = reshape(x, new)?;

    if !named || own_names.is_none() {
        return Ok(out);
    }

    let own_names: Vec<Any<'py>> = own_names.try_iter()?.collect::<PyResult<_>>()?;
    let mut new_names: Vec<Any<'py>> = own_names[..d].to_vec();

    for p in &pairs {
        new_names.push(p.get_item(0)?);
    }

    new_names.extend(own_names[d + 1..].iter().cloned());
    let ndim = shape(&out).len();
    let checked = names_module(py)?
        .call_method1("check", (PyTuple::new(py, new_names)?, ndim, "unflatten"))?;
    with_names(out, checked, Some(x))
}

/// A size-1 dimension inserted into `x` at `dim`.
pub(crate) fn unsqueeze<'py>(x: &T<'py>, dim: &Any<'py>) -> PyResult<T<'py>> {
    let py = x.py();
    let mut new: Vec<i64> = shape(x).iter().map(|&s| s as i64).collect();
    let d = self::dim(dim, new.len() + 1, &py.None().into_bound(py))?;
    new.insert(d, 1);
    reshape(x, new)
}

/// `x`'s size-1 dimensions among `dim` removed (all of them if None).
pub(crate) fn squeeze<'py>(x: &T<'py>, dim: &Any<'py>) -> PyResult<T<'py>> {
    let own = shape(x);
    let ds = dims(dim, own.len(), &names(x))?;

    let new = own
        .iter()
        .enumerate()
        .filter(|&(d, &n)| !(ds.contains(&d) && n == 1))
        .map(|(_, &n)| n as i64)
        .collect();

    reshape(x, new)
}

/// `x` with its dimensions reordered to `dims` (a sequence of positions or names).
pub(crate) fn permute<'py>(x: &T<'py>, dims: Any<'py>) -> PyResult<T<'py>> {
    let ndim = shape(x).len();
    let own_names = names(x);
    let dims: Vec<usize> = dims
        .try_iter()?
        .map(|d| dim(&d?, ndim, &own_names))
        .collect::<PyResult<_>>()?;

    let mut sorted = dims.clone();
    sorted.sort();

    if sorted != (0..ndim).collect::<Vec<_>>() {
        return Err(PyRuntimeError::new_err(format!(
            "permute: {dims:?} is not a permutation of the dimensions of a {ndim}-d tensor"
        )));
    }

    if dims == sorted {
        return Ok(x.clone());
    }

    let out = transposed(x, &dims)?;
    view(x, out, ViewOp::Permute(dims))
}

/// `x` with its axes in `order` (names; one `...` stands for the others): a transpose, none if in order.
pub(crate) fn align_to<'py>(x: &T<'py>, order: Any<'py>) -> PyResult<T<'py>> {
    let py = x.py();
    let own = names(x);
    let order = names_module(py)?.call_method1("order", (&own, order, "align_to"))?;

    let positions: Vec<Any<'py>> = order
        .try_iter()?
        .map(|n| own.call_method1("index", (n?,)))
        .collect::<PyResult<_>>()?;

    permute(x, PyList::new(py, positions)?.into_any())
}

/// `x` with dimensions `dim0` and `dim1` swapped.
pub(crate) fn transpose<'py>(x: &T<'py>, dim0: &Any<'py>, dim1: &Any<'py>) -> PyResult<T<'py>> {
    let ndim = shape(x).len();
    let own_names = names(x);
    let mut dims: Vec<usize> = (0..ndim).collect();
    let (a, b) = (dim(dim0, ndim, &own_names)?, dim(dim1, ndim, &own_names)?);
    dims.swap(a, b);
    permute(x, PyList::new(x.py(), dims)?.into_any())
}

/// `x` broadcast to `sizes` (`-1` keeps a dimension), adding leading dimensions as needed.
pub(crate) fn expand<'py>(x: &T<'py>, sizes: Vec<i64>) -> PyResult<T<'py>> {
    let own = shape(x);

    if sizes.len() < own.len() {
        return Err(PyRuntimeError::new_err(format!(
            "expand: the number of sizes ({}) must be at least the tensor's rank ({})",
            sizes.len(),
            own.len()
        )));
    }

    let lead = sizes.len() - own.len();

    let target: Vec<usize> = sizes
        .iter()
        .enumerate()
        .map(|(i, &n)| match n == -1 && i >= lead {
            true => own[i - lead],
            false => n as usize,
        })
        .collect();

    broadcast_to(x, &target)
}

/// A view of the static block `[starts, limits)` of `x`; `x` itself if that is the whole tensor.
pub(crate) fn slice<'py>(x: &T<'py>, starts: Vec<usize>, limits: Vec<usize>) -> PyResult<T<'py>> {
    if starts.iter().all(|&s| s == 0) && limits == shape(x) {
        return Ok(x.clone());
    }

    let out = sliced(x, &starts, &limits)?;
    view(x, out, ViewOp::Slice(starts, limits))
}
