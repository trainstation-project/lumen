//! `TracedTensor`, the tensor type inside a trace, and its views: a view (a reshape, permute or slice of a base)
//! records its ops and derives its value again from its base's once the base, or another view of it, is assigned
//! (`copy_`), as torch's views read in-place writes.

use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyList, PySlice, PyString, PyTuple};

use super::ops::{
    self, Any, as_tensor, broadcast_shapes, broadcast_to, dim, dims, elementwise, is_float,
    is_operand, lift, require_float, sizes,
};
use super::{current, prims};
use crate::graph::Var;
use crate::graph::ir::python::PyGraph;
use crate::tensor::python::dtype_name;

/// A traced tensor, typed.
pub(crate) type T<'py> = Bound<'py, TracedTensor>;

#[pyclass(name = "TracedTensor", module = "lumen.graph.tracing._C", unsendable)]
pub(crate) struct TracedTensor {
    #[pyo3(get, set)]
    pub(crate) graph: Py<PyAny>,
    #[pyo3(get, set)]
    pub(crate) names: Py<PyAny>,
    #[pyo3(get, set)]
    pub(crate) placement: Py<PyAny>,
    pub(crate) var: Var,
    #[pyo3(get, set)]
    pub(crate) dtype: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) weak: bool,
    #[pyo3(get, set)]
    pub(crate) grad: Py<PyAny>,
    pub(crate) base: Option<Py<TracedTensor>>,
    pub(crate) ops: Py<PyTuple>,
    pub(crate) seen: u64,
    pub(crate) version: u64,
    #[pyo3(get, set)]
    pub(crate) device: Py<PyAny>,
    #[pyo3(get, set)]
    pub(crate) recipe: Py<PyAny>,
}

/// The dtype and shape of `var` in `graph` (a `Graph`, or a graph-like answering `type_of`).
fn type_of(graph: &Bound<'_, PyAny>, var: Var) -> PyResult<(String, Vec<usize>)> {
    match graph.cast::<PyGraph>() {
        Ok(g) => {
            let g = g.borrow();

            if var >= g.inner.types.len() {
                return Err(PyValueError::new_err(format!(
                    "%{var} is not a value of this graph"
                )));
            }

            let ty = g.inner.type_of(var);
            Ok((dtype_name(ty.dtype).to_string(), ty.shape.clone()))
        }
        Err(_) => graph.call_method1("type_of", (var,))?.extract(),
    }
}

impl TracedTensor {
    /// A traced value `var` of `graph` on `device` (default: the trace's).
    pub(crate) fn create<'py>(
        graph: &Bound<'py, PyAny>,
        var: Var,
        device: Option<Bound<'py, PyAny>>,
    ) -> PyResult<T<'py>> {
        let py = graph.py();
        let (dtype, shape) = type_of(graph, var)?;

        let device = match device.filter(|d| d.is_truthy().unwrap_or(true)) {
            Some(d) => d.unbind(),
            None => match current(py) {
                Some(t) => t.borrow().device.clone_ref(py),
                None => py.None(),
            },
        };

        Bound::new(
            py,
            TracedTensor {
                graph: graph.clone().unbind(),
                names: py.None(),
                placement: py.None(),
                var,
                dtype,
                shape,
                weak: false,
                grad: py.None(),
                base: None,
                ops: PyTuple::empty(py).unbind(),
                seen: 0,
                version: 0,
                device,
                recipe: py.None(),
            },
        )
    }
}

/// Its shape.
pub(crate) fn shape(t: &T<'_>) -> Vec<usize> {
    t.borrow().shape.clone()
}

/// Its dtype.
pub(crate) fn dtype(t: &T<'_>) -> String {
    t.borrow().dtype.clone()
}

/// Whether it is weakly typed.
pub(crate) fn weak(t: &T<'_>) -> bool {
    t.borrow().weak
}

/// Sets whether it is weakly typed.
pub(crate) fn set_weak(t: &T<'_>, weak: bool) {
    t.borrow_mut().weak = weak;
}

/// Its names (None or a tuple).
pub(crate) fn names<'py>(t: &T<'py>) -> Bound<'py, PyAny> {
    t.borrow().names.bind(t.py()).clone()
}

/// Its placement (None for a local value).
pub(crate) fn placement<'py>(t: &T<'py>) -> Bound<'py, PyAny> {
    t.borrow().placement.bind(t.py()).clone()
}

/// Its base, None if it is not a view.
fn base<'py>(t: &T<'py>) -> Option<T<'py>> {
    t.borrow().base.as_ref().map(|b| b.bind(t.py()).clone())
}

/// Its value in the graph: a view's derived again from its base's once the base has been assigned since.
pub(crate) fn var_of(t: &T<'_>) -> PyResult<Var> {
    let Some(b) = base(t) else {
        return Ok(t.borrow().var);
    };

    let version = b.borrow().version;

    if t.borrow().seen == version {
        return Ok(t.borrow().var);
    }

    let ops = t.borrow().ops.bind(t.py()).clone();
    let derived = derive(&b, &ops)?;
    let var = var_of(&derived)?;

    let mut m = t.borrow_mut();
    m.var = var;
    m.seen = version;
    Ok(var)
}

/// `out`, `op` (a reshape, permute or slice) of `x`, as a view of `x`'s base: it reads the base's assignments
/// (`copy_`), and its own reach the base.
pub(crate) fn view<'py>(x: &T<'py>, out: T<'py>, op: Bound<'py, PyTuple>) -> PyResult<T<'py>> {
    let py = x.py();
    let b = base(x).unwrap_or_else(|| x.clone());
    let ops = x.borrow().ops.bind(py).clone();

    let mut all: Vec<Bound<'py, PyAny>> = ops.iter().collect();
    all.push(op.into_any());

    {
        let version = b.borrow().version;
        let mut m = out.borrow_mut();
        m.base = Some(b.unbind());
        m.ops = PyTuple::new(py, all)?.unbind();
        m.seen = version;
    }

    Ok(out)
}

/// A view of traced `x` (assigning one assigns the other) named `names` and placed by `placement` as a tensor of
/// global `shape`, unchecked: metadata alone, no op.
pub(crate) fn view_as<'py>(
    x: &T<'py>,
    names: Bound<'py, PyAny>,
    placement: Bound<'py, PyAny>,
    shape: Vec<usize>,
) -> PyResult<T<'py>> {
    let py = x.py();
    let (graph, var, device) = {
        let r = x.borrow();
        (r.graph.bind(py).clone(), r.var, r.device.bind(py).clone())
    };

    let out = TracedTensor::create(&graph, var, Some(device))?;
    let b = base(x).unwrap_or_else(|| x.clone());

    {
        let r = x.borrow();
        let version = b.borrow().version;
        let mut m = out.borrow_mut();
        m.base = Some(b.clone().unbind());
        m.ops = r.ops.clone_ref(py);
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
pub(crate) fn renamed<'py>(x: &T<'py>, names: Bound<'py, PyAny>) -> PyResult<T<'py>> {
    if self::names(x).eq(&names)? {
        return Ok(x.clone());
    }

    let (placement, shape) = (placement(x), shape(x));
    view_as(x, names, placement, shape)
}

/// `out`, the result of an op on traced `x` (`x` itself when the op changed nothing), named `names`.
pub(crate) fn with_names<'py>(
    out: T<'py>,
    names: Bound<'py, PyAny>,
    x: &T<'py>,
) -> PyResult<T<'py>> {
    if out.is(x) {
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
fn strides(x: &T<'_>) -> PyResult<Vec<usize>> {
    let b = base(x).unwrap_or_else(|| x.clone());
    let mut shape = self::shape(&b);
    let mut strides = contiguous(&shape);

    for op in x.borrow().ops.bind(x.py()).iter() {
        let kind: String = op.get_item(0)?.extract()?;

        match kind.as_str() {
            "reshape" => {
                let new: Vec<usize> = op.get_item(1)?.extract()?;
                // A recorded reshape always had strides.
                strides = reshape_strides(&shape, &strides, &new).unwrap_or_default();
                shape = new;
            }
            "permute" => {
                let perm: Vec<usize> = op.get_item(1)?.extract()?;
                strides = perm.iter().map(|&d| strides[d]).collect();
                shape = perm.iter().map(|&d| shape[d]).collect();
            }
            "dynamic_slice" => shape = op.get_item(2)?.extract()?,
            _ => {
                let starts: Vec<usize> = op.get_item(1)?.extract()?;
                let limits: Vec<usize> = op.get_item(2)?.extract()?;
                shape = starts.iter().zip(&limits).map(|(s, l)| l - s).collect();
            }
        }
    }

    Ok(strides)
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
            while view_d >= 0
                && (view_numel < tensor_numel || new_shape[view_d as usize] == 1)
            {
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

/// `op` of `x`: a view op, as recorded by `view`.
fn apply<'py>(x: &T<'py>, op: &Bound<'py, PyAny>) -> PyResult<T<'py>> {
    let kind: String = op.get_item(0)?.extract()?;
    let x = x.clone().into_any();

    let out = match kind.as_str() {
        "reshape" => prims::reshape(x, op.get_item(1)?)?,
        "permute" => prims::transpose(x, op.get_item(1)?)?,
        "dynamic_slice" => prims::dynamic_slice(x, op.get_item(1)?, op.get_item(2)?)?,
        _ => prims::slice(x, op.get_item(1)?, op.get_item(2)?)?,
    };

    Ok(out.cast_into()?)
}

/// The view `ops` derive from `base`'s current value.
fn derive<'py>(base: &T<'py>, ops: &Bound<'py, PyTuple>) -> PyResult<T<'py>> {
    let mut x = base.clone();

    for op in ops.iter() {
        x = apply(&x, &op)?;
    }

    Ok(x)
}

/// `x` with the part `ops` derive from it replaced by `value`: a reshape's back, a permute's inverse, a slice's
/// written at its start (`dynamic_update_slice`).
fn scatter<'py>(x: &T<'py>, ops: &[Bound<'py, PyAny>], value: &T<'py>) -> PyResult<T<'py>> {
    let py = x.py();

    let Some(op) = ops.first() else {
        return Ok(value.clone());
    };

    let new = scatter(&apply(x, op)?, &ops[1..], value)?.into_any();
    let kind: String = op.get_item(0)?.extract()?;

    let out = match kind.as_str() {
        "reshape" => prims::reshape(new, PyTuple::new(py, shape(x))?.into_any())?,
        "permute" => {
            let perm: Vec<usize> = op.get_item(1)?.extract()?;
            let mut inverse: Vec<usize> = (0..perm.len()).collect();
            inverse.sort_by_key(|&i| perm[i]);
            prims::transpose(new, PyTuple::new(py, inverse)?.into_any())?
        }
        _ => prims::dynamic_update_slice(x.clone().into_any(), new, op.get_item(1)?)?,
    };

    Ok(out.cast_into()?)
}

/// `lumen.tensor.names`.
fn names_module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    py.import("lumen.tensor.names")
}

/// The type of device `d` (`"cpu"` of `"cpu:0"`), None for none.
pub(crate) fn device_type(d: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    match d.is_none() {
        true => Ok(None),
        false => Ok(Some(
            d.str()?.to_str()?.split(':').next().unwrap_or("").to_string(),
        )),
    }
}

/// Whether `x` names a device (`"cpu"`, `"mps"`, `"cuda:0"`, a `lumen.device`), not a dtype.
fn is_device(x: &Bound<'_, PyAny>) -> PyResult<bool> {
    let device = x.py().import("lumen.device")?.getattr("device")?;

    if x.is_instance(&device)? {
        return Ok(true);
    }

    Ok(x.is_instance_of::<PyString>()
        && matches!(
            device_type(x)?.as_deref(),
            Some("cpu" | "mps" | "cuda" | "tpu" | "meta")
        ))
}

/// The ints of a Python sequence of sizes as a tuple.
fn tuple_of<'py>(py: Python<'py>, v: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyTuple::new(py, v)?.into_any())
}

/// Python's `list(shape)` text: `[2, 3]`.
fn listed(shape: &[usize]) -> String {
    format!("{shape:?}")
}

/// The product of `shape`.
fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

#[pymethods]
impl TracedTensor {
    #[new]
    #[pyo3(signature = (graph, var, device = None))]
    fn new<'py>(
        graph: &Bound<'py, PyAny>,
        var: Var,
        device: Option<Bound<'py, PyAny>>,
    ) -> PyResult<T<'py>> {
        TracedTensor::create(graph, var, device)
    }

    #[getter(var)]
    fn get_var(slf: &T<'_>) -> PyResult<Var> {
        var_of(slf)
    }

    #[getter(_var)]
    fn get_raw_var(&self) -> Var {
        self.var
    }

    #[getter(shape)]
    fn get_shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.shape)
    }

    #[setter(shape)]
    fn set_shape(&mut self, shape: Vec<usize>) {
        self.shape = shape;
    }

    #[getter(weak)]
    fn get_weak(&self) -> bool {
        self.weak
    }

    #[setter(weak)]
    fn set_weak_attr(&mut self, weak: &Bound<'_, PyAny>) -> PyResult<()> {
        self.weak = weak.is_truthy()?;
        Ok(())
    }

    fn __repr__(slf: &T<'_>) -> PyResult<String> {
        let var = var_of(slf)?;
        let r = slf.borrow();
        let py = slf.py();

        let names = match r.names.is_none(py) {
            true => String::new(),
            false => format!(", names={}", r.names.bind(py).str()?),
        };

        let placement = match r.placement.is_none(py) {
            true => String::new(),
            false => format!(", placement={}", r.placement.bind(py).str()?),
        };

        Ok(format!(
            "TracedTensor(%{var}, dtype={}, shape={}{names}{placement})",
            r.dtype,
            listed(&r.shape)
        ))
    }

    fn __bool__(&self) -> PyResult<bool> {
        Err(PyTypeError::new_err(
            "a traced tensor has no value: control flow cannot depend on tensor data inside lumen.compile",
        ))
    }

    fn __hash__(slf: &T<'_>) -> isize {
        slf.as_ptr() as isize
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.shape.len()
    }

    fn dim(&self) -> usize {
        self.shape.len()
    }

    #[pyo3(signature = (dim = None))]
    fn size<'py>(slf: &T<'py>, dim: Option<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let shape = shape(slf);

        match dim {
            None => tuple_of(py, &shape),
            Some(d) => {
                let d = self::dim(&d, shape.len(), &names(slf))?;
                Ok(shape[d].into_pyobject(py)?.into_any())
            }
        }
    }

    fn dim_of<'py>(slf: &T<'py>, name: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        names_module(slf.py())?.call_method1("position", (names(slf), name, "dim_of"))
    }

    #[pyo3(signature = (*names, **mapping))]
    fn rename<'py>(
        slf: &T<'py>,
        names: Bound<'py, PyTuple>,
        mapping: Option<Bound<'py, PyDict>>,
    ) -> PyResult<T<'py>> {
        let py = slf.py();
        let mapping = mapping.unwrap_or_else(|| PyDict::new(py));
        let ndim = shape(slf).len();
        let new = names_module(py)?.call_method1("renamed", (self::names(slf), ndim, names, mapping))?;
        renamed(slf, new)
    }

    #[pyo3(signature = (*names))]
    fn refine_names<'py>(slf: &T<'py>, names: Bound<'py, PyTuple>) -> PyResult<T<'py>> {
        let ndim = shape(slf).len();
        let new = names_module(slf.py())?.call_method1("refined", (self::names(slf), ndim, names))?;
        renamed(slf, new)
    }

    #[pyo3(signature = (*order))]
    fn align_to<'py>(slf: &T<'py>, order: Bound<'py, PyTuple>) -> PyResult<T<'py>> {
        align_to(slf, order.into_any())
    }

    #[getter]
    fn placements<'py>(slf: &T<'py>) -> PyResult<Bound<'py, PyAny>> {
        let p = placement(slf);

        match p.is_none() {
            true => Ok(p),
            false => p.getattr("placements"),
        }
    }

    #[getter]
    fn device_mesh<'py>(slf: &T<'py>) -> PyResult<Bound<'py, PyAny>> {
        let p = placement(slf);

        match p.is_none() {
            true => Ok(p),
            false => p.getattr("mesh"),
        }
    }

    fn distribute<'py>(
        slf: &T<'py>,
        mesh: Bound<'py, PyAny>,
        placements: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        slf.py()
            .import("lumen.graph.propagation.redistribute")?
            .call_method1("distribute", (slf, mesh, placements))
    }

    fn to_local<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        if placement(slf).is_none() {
            return Ok(slf.clone());
        }

        let py = slf.py();
        let graph = slf.borrow().graph.bind(py).clone();
        let (_, local) = type_of(&graph, var_of(slf)?)?;
        view_as(slf, names(slf), py.None().into_bound(py), local)
    }

    fn full_tensor<'py>(slf: &T<'py>) -> PyResult<Bound<'py, PyAny>> {
        let p = placement(slf);

        if p.is_none() {
            return Ok(slf.clone().into_any());
        }

        let py = slf.py();
        let replicated = py
            .import("lumen.tensor.placements")?
            .call_method1("replicated", (p.getattr("mesh")?,))?
            .getattr("placements")?;

        let kwargs = PyDict::new(py);
        kwargs.set_item("placements", replicated)?;

        slf.call_method("redistribute", (), Some(&kwargs))?
            .call_method0("to_local")
    }

    #[pyo3(signature = (device_mesh = None, placements = None))]
    fn redistribute<'py>(
        slf: &T<'py>,
        device_mesh: Option<Bound<'py, PyAny>>,
        placements: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        slf.py()
            .import("lumen.graph.propagation.redistribute")?
            .call_method1("redistribute", (slf, device_mesh, placements))
    }

    fn numel(&self) -> usize {
        numel(&self.shape)
    }

    fn __len__(&self) -> PyResult<usize> {
        match self.shape.first() {
            Some(&n) => Ok(n),
            None => Err(PyTypeError::new_err("len() of a 0-d tensor")),
        }
    }

    fn __add__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "add", false)
    }

    fn __radd__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "add", true)
    }

    fn __sub__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "sub", false)
    }

    fn __rsub__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "sub", true)
    }

    fn __mul__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "mul", false)
    }

    fn __rmul__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "mul", true)
    }

    fn __richcmp__<'py>(
        slf: &T<'py>,
        other: Any<'py>,
        op: pyo3::basic::CompareOp,
    ) -> PyResult<Any<'py>> {
        use pyo3::basic::CompareOp::*;

        let name = match op {
            Eq => "eq",
            Ne => "_ne",
            Lt => "lt",
            Le => "_le",
            Gt => "_gt",
            Ge => "_ge",
        };

        ops::binary(slf, other, name, false)
    }

    fn __truediv__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        match is_operand(&other) {
            true => Ok(ops::true_div(slf.clone().into_any(), other)?.into_any()),
            false => Ok(slf.py().NotImplemented().into_bound(slf.py())),
        }
    }

    fn __rtruediv__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        match is_operand(&other) {
            true => Ok(ops::true_div(other, slf.clone().into_any())?.into_any()),
            false => Ok(slf.py().NotImplemented().into_bound(slf.py())),
        }
    }

    fn __neg__<'py>(slf: &T<'py>) -> PyResult<Any<'py>> {
        prims::neg(slf.clone().into_any())
    }

    fn __and__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "and_", false)
    }

    fn __rand__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "and_", true)
    }

    fn __or__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "or_", false)
    }

    fn __ror__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "or_", true)
    }

    fn __xor__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "xor", false)
    }

    fn __rxor__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "xor", true)
    }

    fn __lshift__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "shift_left", false)
    }

    fn __rlshift__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "shift_left", true)
    }

    fn __rshift__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "_right_shift", false)
    }

    fn __rrshift__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "_right_shift", true)
    }

    fn __mod__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "_floor_mod", false)
    }

    fn __rmod__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "_floor_mod", true)
    }

    fn __floordiv__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "_floor_div", false)
    }

    fn __rfloordiv__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<Any<'py>> {
        ops::binary(slf, other, "_floor_div", true)
    }

    fn __pow__<'py>(slf: &T<'py>, other: Any<'py>, _modulo: Option<Any<'py>>) -> PyResult<Any<'py>> {
        match is_operand(&other) {
            true => ops::power(slf, other),
            false => Ok(slf.py().NotImplemented().into_bound(slf.py())),
        }
    }

    fn __rpow__<'py>(slf: &T<'py>, other: Any<'py>, _modulo: Option<Any<'py>>) -> PyResult<Any<'py>> {
        match is_operand(&other) {
            true => Ok(elementwise("pow", &[other, slf.clone().into_any()])?.into_any()),
            false => Ok(slf.py().NotImplemented().into_bound(slf.py())),
        }
    }

    fn __invert__<'py>(slf: &T<'py>) -> PyResult<Any<'py>> {
        prims::not_(slf.clone().into_any())
    }

    fn __abs__<'py>(slf: &T<'py>) -> PyResult<Any<'py>> {
        prims::abs(slf.clone().into_any())
    }

    fn copy_<'py>(slf: &T<'py>, value: Any<'py>) -> PyResult<T<'py>> {
        copy(slf, value)
    }

    fn _assign<'py>(slf: &T<'py>, value: Any<'py>, op: &str) -> PyResult<T<'py>> {
        assign(slf, value, op)
    }

    #[pyo3(signature = (other, alpha = None))]
    fn add_<'py>(slf: &T<'py>, other: Any<'py>, alpha: Option<Any<'py>>) -> PyResult<T<'py>> {
        let other = scaled(other, alpha)?;
        assign(slf, slf.add(other)?, "add_")
    }

    #[pyo3(signature = (other, alpha = None))]
    fn sub_<'py>(slf: &T<'py>, other: Any<'py>, alpha: Option<Any<'py>>) -> PyResult<T<'py>> {
        let other = scaled(other, alpha)?;
        assign(slf, slf.sub(other)?, "sub_")
    }

    fn mul_<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<T<'py>> {
        assign(slf, slf.mul(other)?, "mul_")
    }

    fn div_<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<T<'py>> {
        assign(slf, slf.div(other)?, "div_")
    }

    fn neg_<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        assign(slf, slf.neg()?, "neg_")
    }

    fn exp_<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        assign(slf, prims::exp(require_float(slf.clone().into_any(), "exp_")?)?, "exp_")
    }

    fn log_<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        assign(slf, prims::log(require_float(slf.clone().into_any(), "log_")?)?, "log_")
    }

    fn sqrt_<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        assign(slf, prims::sqrt(require_float(slf.clone().into_any(), "sqrt_")?)?, "sqrt_")
    }

    fn tanh_<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        assign(slf, prims::tanh(require_float(slf.clone().into_any(), "tanh_")?)?, "tanh_")
    }

    fn sigmoid_<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        let x = require_float(slf.clone().into_any(), "sigmoid_")?;
        assign(slf, prims::logistic(x)?, "sigmoid_")
    }

    fn relu_<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        let zero = 0i64.into_pyobject(slf.py())?.into_any();
        let value = elementwise("max", &[slf.clone().into_any(), zero])?;
        assign(slf, value.into_any(), "relu_")
    }

    #[pyo3(signature = (min = None, max = None))]
    fn clamp_<'py>(slf: &T<'py>, min: Option<Any<'py>>, max: Option<Any<'py>>) -> PyResult<T<'py>> {
        clamp(slf, min.filter(|m| !m.is_none()), max.filter(|m| !m.is_none()))
    }

    fn clamp_min_<'py>(slf: &T<'py>, min: Any<'py>) -> PyResult<T<'py>> {
        clamp(slf, Some(min).filter(|m| !m.is_none()), None)
    }

    fn clamp_max_<'py>(slf: &T<'py>, max: Any<'py>) -> PyResult<T<'py>> {
        clamp(slf, None, Some(max).filter(|m| !m.is_none()))
    }

    #[pyo3(signature = (from_ = None, to = None))]
    fn uniform_<'py>(slf: &T<'py>, from_: Option<Any<'py>>, to: Option<Any<'py>>) -> PyResult<T<'py>> {
        let py = slf.py();
        let from_ = from_.unwrap_or_else(|| 0.0f64.into_pyobject(py).unwrap().into_any());
        let to = to.unwrap_or_else(|| 1.0f64.into_pyobject(py).unwrap().into_any());

        let value = py.import("lumen.random")?.call_method1(
            "_uniform",
            (tuple_of(py, &shape(slf))?, dtype(slf), from_, to),
        )?;

        assign(slf, value, "uniform_")
    }

    fn zero_<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        let py = slf.py();

        let value = match dtype(slf) == "bool" {
            true => false.into_pyobject(py)?.to_owned().into_any(),
            false => 0i64.into_pyobject(py)?.into_any(),
        };

        fill(slf, value)
    }

    fn fill_<'py>(slf: &T<'py>, value: Any<'py>) -> PyResult<T<'py>> {
        fill(slf, value)
    }

    fn masked_fill_<'py>(slf: &T<'py>, mask: Any<'py>, value: Any<'py>) -> PyResult<T<'py>> {
        let mask = lift(mask)?;

        let mask = match mask.cast::<TracedTensor>() {
            Ok(m) if dtype(m) == "bool" => m.clone(),
            _ => {
                return Err(PyTypeError::new_err(
                    "masked_fill_ only supports boolean masks",
                ));
            }
        };

        let own = shape(slf);
        let value = as_tensor(value, &dtype(slf), "masked_fill_")?;
        let value = broadcast_to(&value, &own)?;
        let wide = broadcast_shapes(&[shape(&mask), own.clone()])?;
        let mask = broadcast_to(&mask, &wide)?;

        let picked = prims::select(
            mask.into_any(),
            value.into_any(),
            slf.clone().into_any(),
        )?;

        assign(slf, picked, "masked_fill_")
    }

    fn __iadd__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<()> {
        let other = scaled(other, None)?;
        assign(slf, slf.add(other)?, "add_").map(|_| ())
    }

    fn __isub__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<()> {
        let other = scaled(other, None)?;
        assign(slf, slf.sub(other)?, "sub_").map(|_| ())
    }

    fn __imul__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<()> {
        assign(slf, slf.mul(other)?, "mul_").map(|_| ())
    }

    fn __itruediv__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<()> {
        assign(slf, slf.div(other)?, "div_").map(|_| ())
    }

    fn __getitem__<'py>(slf: &T<'py>, key: Any<'py>) -> PyResult<Any<'py>> {
        index(slf, key)
    }

    fn __setitem__<'py>(slf: &T<'py>, key: Any<'py>, value: Any<'py>) -> PyResult<()> {
        let view = index(slf, key)?.cast_into::<TracedTensor>()?;
        let b = base(&view);

        if let (Ok(v), Some(b)) = (value.cast::<TracedTensor>(), &b)
            && !v.is(&view)
            && base(v).is_some_and(|vb| vb.is(b))
            && v.borrow().ops.bind(slf.py()).eq(view.borrow().ops.bind(slf.py()))?
            && v.borrow().seen == b.borrow().version
        {
            return Ok(());
        }

        let own = dtype(slf);
        let value = as_tensor(value, &own, "index assignment")?;

        if dtype(&value) != own {
            return Err(PyTypeError::new_err(format!(
                "index assignment: got a {} value for a {own} tensor",
                dtype(&value)
            )));
        }

        let full = shape(&value);
        let target = shape(&view);
        let mut short = &full[..];

        while short.len() > target.len() && short[0] == 1 {
            short = &short[1..];
        }

        let fits = short.len() <= target.len()
            && broadcast_shapes(&[short.to_vec(), target.clone()]).is_ok_and(|s| s == target);

        if !fits {
            return Err(PyRuntimeError::new_err(format!(
                "shape mismatch: value tensor of shape {} cannot be broadcast to indexing result of shape {}",
                listed(&full),
                listed(&target)
            )));
        }

        let reshaped = reshape(&value, short.iter().map(|&n| n as i64).collect())?;
        copy(&view, broadcast_to(&reshaped, &target)?.into_any())?;
        Ok(())
    }

    #[pyo3(signature = (gradient = None))]
    fn backward<'py>(slf: &T<'py>, gradient: Option<Any<'py>>) -> PyResult<()> {
        let py = slf.py();
        let trace = current(py).expect("backward inside a trace");
        let (tape, leaves) = {
            let t = trace.borrow();
            (t.tape.bind(py).clone(), t.leaves.bind(py).clone())
        };

        let gradient = match gradient.filter(|g| !g.is_none()) {
            Some(g) => g,
            None => {
                let d = dtype(slf);

                if !shape(slf).is_empty() || !is_float(&d) {
                    return Err(PyRuntimeError::new_err(format!(
                        "backward: a gradient is needed for a non-scalar output, got {}",
                        slf.repr()?
                    )));
                }

                prims::full(
                    PyTuple::empty(py).into_any(),
                    1.0f64.into_pyobject(py)?.into_any(),
                    d.into_pyobject(py)?.into_any(),
                )?
            }
        };

        let gradient = like(lift(gradient)?, slf, "backward")?;
        let grads = py.import("lumen.autograd.transforms")?.call_method1(
            "backward",
            (slf, gradient, PyList::new(py, tape.iter())?, &leaves),
        )?;

        for (leaf, g) in leaves.iter().zip(grads.try_iter()?) {
            let mut g = g?;

            if g.is_none() {
                continue;
            }

            let prior = leaf.getattr("grad")?;

            if !prior.is_none() {
                g = prior.add(g)?;
            }

            let leaf = leaf.cast_into::<TracedTensor>()?;
            let g = renamed(&g.cast_into::<TracedTensor>()?, names(&leaf))?;
            leaf.borrow_mut().grad = g.into_any().unbind();
        }

        Ok(())
    }

    fn __matmul__(&self, _other: Any<'_>) -> PyResult<()> {
        Err(PyTypeError::new_err(
            "@ has no dtypes: use lumen.functional.matmul(x, y, accum_dtype, output_dtype)",
        ))
    }

    fn __rmatmul__(&self, _other: Any<'_>) -> PyResult<()> {
        Err(PyTypeError::new_err(
            "@ has no dtypes: use lumen.functional.matmul(x, y, accum_dtype, output_dtype)",
        ))
    }

    #[pyo3(signature = (*args, dtype = None, device = None, non_blocking = false, copy = false))]
    fn to<'py>(
        slf: &T<'py>,
        args: Bound<'py, PyTuple>,
        dtype: Option<Any<'py>>,
        device: Option<Any<'py>>,
        non_blocking: bool,
        copy: bool,
    ) -> PyResult<T<'py>> {
        let _ = (non_blocking, copy);
        let (mut dtype, mut device) = (dtype, device);

        for a in args.iter() {
            if let Ok(t) = a.cast::<TracedTensor>() {
                dtype = Some(self::dtype(t).into_pyobject(slf.py())?.into_any());
            } else if is_device(&a)? {
                device = Some(a);
            } else {
                dtype = Some(a);
            }
        }

        to(slf, dtype, device)
    }

    fn cpu<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        cpu(slf)
    }

    fn type_as<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<T<'py>> {
        to(slf, Some(other.getattr("dtype")?), None)
    }

    fn float<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        cast_to(slf, "float32")
    }

    fn double<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        cast_to(slf, "float64")
    }

    fn half<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        cast_to(slf, "float16")
    }

    fn bfloat16<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        cast_to(slf, "bfloat16")
    }

    fn int<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        cast_to(slf, "int32")
    }

    fn long<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        cast_to(slf, "int64")
    }

    fn bool<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        cast_to(slf, "bool")
    }

    #[pyo3(signature = (*shape))]
    fn reshape<'py>(slf: &T<'py>, shape: Bound<'py, PyTuple>) -> PyResult<T<'py>> {
        reshape(slf, sizes(&shape)?.extract()?)
    }

    #[pyo3(signature = (*shape))]
    fn view<'py>(slf: &T<'py>, shape: Bound<'py, PyTuple>) -> PyResult<T<'py>> {
        reshape(slf, sizes(&shape)?.extract()?)
    }

    #[pyo3(signature = (start_dim = None, end_dim = None))]
    fn flatten<'py>(
        slf: &T<'py>,
        start_dim: Option<Any<'py>>,
        end_dim: Option<Any<'py>>,
    ) -> PyResult<T<'py>> {
        let py = slf.py();
        let start_dim = start_dim.unwrap_or_else(|| 0i64.into_pyobject(py).unwrap().into_any());
        let end_dim = end_dim.unwrap_or_else(|| (-1i64).into_pyobject(py).unwrap().into_any());

        if start_dim.is_instance_of::<PyList>() || start_dim.is_instance_of::<PyTuple>() {
            return merge(slf, start_dim, end_dim);
        }

        let own = shape(slf);

        if own.is_empty() {
            return reshape(slf, vec![1]);
        }

        let n = names(slf);
        let (start, end) = (dim(&start_dim, own.len(), &n)?, dim(&end_dim, own.len(), &n)?);

        let new: Vec<i64> = own[..start]
            .iter()
            .map(|&s| s as i64)
            .chain([-1])
            .chain(own[end + 1..].iter().map(|&s| s as i64))
            .collect();

        reshape(slf, new)
    }

    fn _merge<'py>(slf: &T<'py>, axes: Any<'py>, into: Any<'py>) -> PyResult<T<'py>> {
        merge(slf, axes, into)
    }

    fn unflatten<'py>(slf: &T<'py>, dim: Any<'py>, sizes: Any<'py>) -> PyResult<T<'py>> {
        unflatten(slf, dim, sizes)
    }

    fn unsqueeze<'py>(slf: &T<'py>, dim: Any<'py>) -> PyResult<T<'py>> {
        let py = slf.py();
        let own = shape(slf);
        let d = self::dim(&dim, own.len() + 1, &py.None().into_bound(py))?;
        let mut new: Vec<i64> = own.iter().map(|&s| s as i64).collect();
        new.insert(d, 1);
        reshape(slf, new)
    }

    #[pyo3(signature = (dim = None))]
    fn squeeze<'py>(slf: &T<'py>, dim: Option<Any<'py>>) -> PyResult<T<'py>> {
        let py = slf.py();
        let own = shape(slf);
        let dim = dim.unwrap_or_else(|| py.None().into_bound(py));
        let ds = dims(&dim, own.len(), &names(slf))?;

        let new: Vec<i64> = own
            .iter()
            .enumerate()
            .filter(|&(d, &n)| !(ds.contains(&d) && n == 1))
            .map(|(_, &n)| n as i64)
            .collect();

        reshape(slf, new)
    }

    #[pyo3(signature = (*dims))]
    fn permute<'py>(slf: &T<'py>, dims: Bound<'py, PyTuple>) -> PyResult<T<'py>> {
        permute(slf, sizes(&dims)?.into_any())
    }

    fn transpose<'py>(slf: &T<'py>, dim0: Any<'py>, dim1: Any<'py>) -> PyResult<T<'py>> {
        transpose(slf, &dim0, &dim1)
    }

    fn t<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        let py = slf.py();
        let ndim = shape(slf).len();

        if ndim > 2 {
            return Err(PyRuntimeError::new_err(format!(
                "t() expects a tensor with <= 2 dimensions, but self is {ndim}D"
            )));
        }

        match ndim == 2 {
            true => transpose(
                slf,
                &0i64.into_pyobject(py)?.into_any(),
                &(-1i64).into_pyobject(py)?.into_any(),
            ),
            false => Ok(slf.clone()),
        }
    }

    #[getter(mT)]
    fn m_t<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        let py = slf.py();
        transpose(
            slf,
            &(-2i64).into_pyobject(py)?.into_any(),
            &(-1i64).into_pyobject(py)?.into_any(),
        )
    }

    #[pyo3(signature = (*sizes))]
    fn expand<'py>(slf: &T<'py>, sizes: Bound<'py, PyTuple>) -> PyResult<T<'py>> {
        expand(slf, self::sizes(&sizes)?.extract()?)
    }

    fn expand_as<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<T<'py>> {
        expand(slf, other.getattr("shape")?.extract()?)
    }

    fn broadcast_to<'py>(slf: &T<'py>, shape: Any<'py>) -> PyResult<T<'py>> {
        expand(slf, shape.extract()?)
    }

    fn _slice<'py>(slf: &T<'py>, starts: Vec<usize>, limits: Vec<usize>) -> PyResult<T<'py>> {
        slice(slf, starts, limits)
    }

    fn _by_name<'py>(slf: &T<'py>, selection: Bound<'py, PyDict>) -> PyResult<Any<'py>> {
        by_name(slf, selection)
    }

    fn narrow<'py>(slf: &T<'py>, dim: Any<'py>, start: Any<'py>, length: usize) -> PyResult<T<'py>> {
        let d = self::dim(&dim, shape(slf).len(), &names(slf))?;
        narrow(slf, d, start, length)
    }

    #[pyo3(signature = (split_size_or_sections, dim = None))]
    fn split<'py>(
        slf: &T<'py>,
        split_size_or_sections: Any<'py>,
        dim: Option<Any<'py>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let dim = dim.unwrap_or_else(|| 0i64.into_pyobject(py).unwrap().into_any());
        split(slf, split_size_or_sections, dim)
    }

    #[pyo3(signature = (chunks, dim = None))]
    fn chunk<'py>(slf: &T<'py>, chunks: i64, dim: Option<Any<'py>>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let dim = dim.unwrap_or_else(|| 0i64.into_pyobject(py).unwrap().into_any());

        if chunks <= 0 {
            return Err(PyRuntimeError::new_err(format!(
                "chunk expects `chunks` to be greater than 0, got: {chunks}"
            )));
        }

        let own = shape(slf);
        let n = own[self::dim(&dim, own.len(), &names(slf))?] as i64;
        let size = (-(-n).div_euclid(chunks)).max(1);
        split(slf, size.into_pyobject(py)?.into_any(), dim)
    }
}

/// `other`, times `alpha` unless it is 1 or None (`add_`'s and `sub_`'s scaling).
fn scaled<'py>(other: Any<'py>, alpha: Option<Any<'py>>) -> PyResult<Any<'py>> {
    match alpha.filter(|a| !a.is_none()) {
        Some(a) if !a.eq(1)? => other.mul(a),
        _ => Ok(other),
    }
}

/// `x` cast to `dtype`, itself if it has it.
fn cast_to<'py>(x: &T<'py>, dtype: &str) -> PyResult<T<'py>> {
    to(x, Some(dtype.into_pyobject(x.py())?.into_any()), None)
}

/// `x` converted to `dtype` and/or on `device` (`Tensor.to`): on the CPU, `cpu`; on another, a host value copied to
/// the plan's device (`prims.to_device`), a device value as it is.
fn to<'py>(x: &T<'py>, dtype: Option<Any<'py>>, device: Option<Any<'py>>) -> PyResult<T<'py>> {
    let py = x.py();
    let dtype = dtype.filter(|d| !d.is_none());

    let mut out = match dtype {
        Some(d) if !d.eq(self::dtype(x))? => {
            prims::cast(x.clone().into_any(), d)?.cast_into::<TracedTensor>()?
        }
        _ => x.clone(),
    };

    let kind = match device {
        Some(d) => device_type(&d)?,
        None => None,
    };

    let here = device_type(out.borrow().device.bind(py))?;

    match kind.as_deref() {
        Some("cpu") => out = cpu(&out)?,
        Some("meta") | None => {}
        Some(_) if here.as_deref() == Some("cpu") => {
            out = prims::to_device(out.into_any())?.cast_into()?;
        }
        Some(_) => {}
    }

    Ok(out)
}

/// `x` on the host (`Tensor.cpu`): itself if it is there, else copied there (`prims.to_host`).
fn cpu<'py>(x: &T<'py>) -> PyResult<T<'py>> {
    let here = device_type(x.borrow().device.bind(x.py()))?;

    if here.as_deref() == Some("cpu") {
        return Ok(x.clone());
    }

    let out = prims::to_host(x.clone().into_any())?.cast_into::<TracedTensor>()?;
    set_weak(&out, weak(x));
    Ok(out)
}

/// Assign `value` (of its type) to `x`, in place (torch's `copy_`).
pub(crate) fn copy<'py>(x: &T<'py>, value: Any<'py>) -> PyResult<T<'py>> {
    let py = x.py();
    let mut value = lift(value)?;
    let own = placement(x);

    // A sharded tensor takes the value placed as it is (DTensor's copy_ redistributes).
    if let Ok(v) = value.cast::<TracedTensor>()
        && !own.is_none()
        && placement(v).ne(&own)?
    {
        let mesh = own.getattr("mesh")?;
        let placements = own.getattr("placements")?;

        value = match placement(v).is_none() {
            true => v.call_method1("distribute", (mesh, placements))?,
            false => v.call_method1("redistribute", (mesh, placements))?,
        };
    }

    let typed = match value.cast::<TracedTensor>() {
        Ok(v) => {
            dtype(v) == dtype(x) && shape(v) == shape(x) && placement(v).eq(placement(x))?
        }
        Err(_) => false,
    };

    if !typed {
        return Err(PyTypeError::new_err(format!(
            "copy_: needs a tensor of its type, {}{}, got {}",
            dtype(x),
            listed(&shape(x)),
            value.repr()?
        )));
    }

    let value = value.cast_into::<TracedTensor>()?;
    let value_var = var_of(&value)?;

    match base(x) {
        None => {
            let (graph, recipe) = {
                let v = value.borrow();
                (v.graph.clone_ref(py), v.recipe.clone_ref(py))
            };

            let mut m = x.borrow_mut();
            m.graph = graph;
            m.var = value_var;
            m.recipe = recipe;
            m.version += 1;
        }
        Some(b) => {
            let ops: Vec<Any<'py>> = x.borrow().ops.bind(py).iter().collect();
            let scattered = scatter(&b, &ops, &value)?;
            let var = var_of(&scattered)?;

            let version = {
                let mut m = b.borrow_mut();
                m.var = var;
                m.version += 1;
                m.version
            };

            let mut m = x.borrow_mut();
            m.var = value_var;
            m.seen = version;
        }
    }

    Ok(x.clone())
}

/// Assign `value`, `op` of `x` computed out of place, as torch's in-place `op`: of `x`'s shape and dtype.
fn assign<'py>(x: &T<'py>, value: Any<'py>, op: &str) -> PyResult<T<'py>> {
    let v = value.cast::<TracedTensor>()?;

    if shape(v) != shape(x) {
        return Err(PyRuntimeError::new_err(format!(
            "{op}: output with shape {} doesn't match the broadcast shape {}",
            listed(&shape(x)),
            listed(&shape(v))
        )));
    }

    if dtype(v) != dtype(x) {
        return Err(PyTypeError::new_err(format!(
            "{op}: result type {} can't be cast to the desired output type {}",
            dtype(v),
            dtype(x)
        )));
    }

    copy(x, value)
}

/// In-place clamp of `x` to `[min, max]`.
fn clamp<'py>(x: &T<'py>, min: Option<Any<'py>>, max: Option<Any<'py>>) -> PyResult<T<'py>> {
    if min.is_none() && max.is_none() {
        return Err(PyRuntimeError::new_err(
            "clamp_: at least one of 'min' or 'max' must not be None",
        ));
    }

    let mut value = x.clone();

    if let Some(m) = min {
        value = elementwise("max", &[value.into_any(), m])?;
    }

    if let Some(m) = max {
        value = elementwise("_min", &[value.into_any(), m])?;
    }

    assign(x, value.into_any(), "clamp_")
}

/// Fill `x` with the 0-d `value`, a scalar or tensor of its dtype.
fn fill<'py>(x: &T<'py>, value: Any<'py>) -> PyResult<T<'py>> {
    let value = as_tensor(value, &dtype(x), "fill_")?;
    let ndim = shape(&value).len();

    if ndim != 0 {
        return Err(PyRuntimeError::new_err(format!(
            "fill_ only supports 0-dimension value tensor but got tensor with {ndim} dimensions."
        )));
    }

    assign(x, broadcast_to(&value, &shape(x))?.into_any(), "fill_")
}

/// `x` reshaped to `new` (one `-1` inferred), a view of it when torch's strides allow one.
pub(crate) fn reshape<'py>(x: &T<'py>, mut new: Vec<i64>) -> PyResult<T<'py>> {
    let py = x.py();
    let own = shape(x);
    let numel = numel(&own) as i64;

    if new.iter().filter(|&&n| n == -1).count() > 1 {
        return Err(PyRuntimeError::new_err("only one dimension can be inferred"));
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

    let out = prims::reshape(x.clone().into_any(), tuple_of(py, &new)?)?.cast_into::<TracedTensor>()?;

    // Only a reshape torch could do without copying stays a view that sees later in-place writes.
    if reshape_strides(&own, &strides(x)?, &new).is_none() {
        return Ok(out);
    }

    let op = PyTuple::new(py, ["reshape".into_pyobject(py)?.into_any(), tuple_of(py, &new)?])?;
    view(x, out, op)
}

/// Named `flatten`: `axes` (names) merged into one axis named `into`.
fn merge<'py>(x: &T<'py>, axes: Any<'py>, into: Any<'py>) -> PyResult<T<'py>> {
    let py = x.py();
    let names_mod = names_module(py)?;

    if !into.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(format!(
            "flatten: the merged axis needs a name, got {}",
            into.repr()?
        )));
    }

    let axes: Vec<String> = names_mod
        .call_method1("check", (&axes, axes.len()?, "flatten"))?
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

    // The merged group goes where its first stored axis is, so an adjacent group needs no transpose.
    let at = axes
        .iter()
        .map(|n| own.iter().position(|m| m == n).expect("a checked name"))
        .min()
        .expect("an axis");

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
    let size = |n: &String| sizes[own.iter().position(|m| m == n).expect("a name")];

    let new: Vec<i64> = before
        .iter()
        .map(|n| size(n) as i64)
        .chain([axes.iter().map(&size).product::<usize>() as i64])
        .chain(after.iter().map(|n| size(n) as i64))
        .collect();

    let order: Vec<&String> = before
        .iter()
        .copied()
        .chain(axes.iter())
        .chain(after.iter().copied())
        .collect();

    let aligned = align_to(x, PyTuple::new(py, order)?.into_any())?;
    with_names(reshape(&aligned, new)?, new_names, &aligned)
}

/// Dimension `dim` of `x` split into dimensions of `sizes` (torch's `unflatten`); named sizes name the new axes.
fn unflatten<'py>(x: &T<'py>, dim: Any<'py>, sizes: Any<'py>) -> PyResult<T<'py>> {
    let py = x.py();
    let own = shape(x);
    let own_names = names(x);
    let d = self::dim(&dim, own.len(), &own_names)?;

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
        return Err(PyValueError::new_err("unflatten: give the sizes to split into"));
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

    let new: Vec<i64> = own[..d]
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

    let checked = names_module(py)?.call_method1(
        "check",
        (PyTuple::new(py, new_names)?, ndim, "unflatten"),
    )?;

    with_names(out, checked, x)
}

/// `x` with its dimensions reordered to `dims` (a sequence of positions or names).
fn permute<'py>(x: &T<'py>, dims: Any<'py>) -> PyResult<T<'py>> {
    let py = x.py();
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

    let out = prims::transpose(x.clone().into_any(), tuple_of(py, &dims)?)?.cast_into()?;
    let op = PyTuple::new(py, ["permute".into_pyobject(py)?.into_any(), tuple_of(py, &dims)?])?;
    view(x, out, op)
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
fn transpose<'py>(x: &T<'py>, dim0: &Any<'py>, dim1: &Any<'py>) -> PyResult<T<'py>> {
    let ndim = shape(x).len();
    let own_names = names(x);
    let mut dims: Vec<usize> = (0..ndim).collect();
    let (a, b) = (dim(dim0, ndim, &own_names)?, dim(dim1, ndim, &own_names)?);
    dims.swap(a, b);
    permute(x, PyList::new(x.py(), dims)?.into_any())
}

/// `x` broadcast to `sizes` (`-1` keeps a dimension), adding leading dimensions as needed.
fn expand<'py>(x: &T<'py>, sizes: Vec<i64>) -> PyResult<T<'py>> {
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
fn slice<'py>(x: &T<'py>, starts: Vec<usize>, limits: Vec<usize>) -> PyResult<T<'py>> {
    let py = x.py();
    let own = shape(x);

    if starts.iter().all(|&s| s == 0) && limits == own {
        return Ok(x.clone());
    }

    let out = prims::slice(
        x.clone().into_any(),
        tuple_of(py, &starts)?,
        tuple_of(py, &limits)?,
    )?
    .cast_into()?;

    let op = PyTuple::new(
        py,
        [
            "slice".into_pyobject(py)?.into_any(),
            tuple_of(py, &starts)?,
            tuple_of(py, &limits)?,
        ],
    )?;

    view(x, out, op)
}

/// Basic indexing of `x`: integers, unit-step slices and one `...`; a tensor of indices into the first dimension
/// (a gather); a dict indexes by name.
fn index<'py>(x: &T<'py>, key: Any<'py>) -> PyResult<Any<'py>> {
    let py = x.py();

    if key.cast::<TracedTensor>().is_ok() {
        return prims::gather(x.clone().into_any(), key, 0i64.into_pyobject(py)?.into_any());
    }

    if let Ok(selection) = key.cast::<PyDict>() {
        return by_name(x, selection.clone());
    }

    let key: Vec<Any<'py>> = match key.cast::<PyTuple>() {
        Ok(t) => t.iter().collect(),
        Err(_) => vec![key],
    };

    let own = shape(x);
    let ellipsis = py.Ellipsis();
    let ellipses: Vec<usize> = (0..key.len()).filter(|&i| key[i].is(&ellipsis)).collect();

    if ellipses.len() > 1 {
        return Err(PyIndexError::new_err(
            "an index can only have a single ellipsis ('...')",
        ));
    }

    if key.len() - ellipses.len() > own.len() {
        return Err(PyIndexError::new_err(format!(
            "too many indices for tensor of dimension {}",
            own.len()
        )));
    }

    // Expand the one `...` into full slices so the key has one entry per dimension.
    let at = ellipses.first().copied().unwrap_or(key.len());
    let fill = own.len() - (key.len() - ellipses.len());
    let full = PySlice::full(py).into_any();

    let key: Vec<Any<'py>> = key[..at]
        .iter()
        .cloned()
        .chain(std::iter::repeat_n(full, fill))
        .chain(key[at + ellipses.len()..].iter().cloned())
        .collect();

    let (mut starts, mut limits, mut kept) = (Vec::new(), Vec::new(), Vec::new());

    for (d, (k, &n)) in key.iter().zip(&own).enumerate() {
        if let Ok(s) = k.cast::<PySlice>() {
            let i = s.indices(n as isize)?;

            if i.step != 1 {
                return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                    "slices with steps other than 1 are not supported",
                ));
            }

            let start = i.start as usize;
            let limit = i.start.max(i.stop) as usize;
            starts.push(start);
            limits.push(limit);
            kept.push(limit - start);
        } else if k.is_instance_of::<PyInt>() && !k.is_instance_of::<pyo3::types::PyBool>() {
            let i: i64 = k.extract()?;
            let n = n as i64;

            if !(-n <= i && i < n) {
                return Err(PyIndexError::new_err(format!(
                    "index {i} is out of bounds for dimension {d} with size {n}"
                )));
            }

            starts.push(i.rem_euclid(n) as usize);
            limits.push(i.rem_euclid(n) as usize + 1);
        } else {
            return Err(PyTypeError::new_err(format!(
                "indices must be integers, slices or '...', got {}",
                k.get_type().name()?
            )));
        }
    }

    let out = slice(x, starts, limits)?;

    // Integer indices kept their dimension as size 1 in the slice; reshape drops them.
    if kept == shape(&out) {
        return Ok(out.into_any());
    }

    let out = reshape(&out, kept.iter().map(|&n| n as i64).collect())?;
    let own_names = names(x);

    if own_names.is_none() {
        return Ok(out.into_any());
    }

    let kept_names: Vec<Any<'py>> = own_names
        .try_iter()?
        .zip(&key)
        .filter(|(_, k)| k.cast::<PySlice>().is_ok())
        .map(|(n, _)| n)
        .collect::<PyResult<_>>()?;

    Ok(with_names(out, PyTuple::new(py, kept_names)?.into_any(), x)?.into_any())
}

/// `x` indexed by name: each axis of `selection` takes an int (dropped), a unit-step slice (kept, narrowed), or a
/// named tensor of indices (a gather: the axis replaced by the indices' axes).
fn by_name<'py>(x: &T<'py>, selection: Bound<'py, PyDict>) -> PyResult<Any<'py>> {
    let py = x.py();
    let own_names = names(x);
    let names_mod = names_module(py)?;

    for n in selection.keys() {
        names_mod.call_method1("position", (&own_names, n, "indexing by name"))?;
    }

    let (mut key, mut gathers) = (Vec::new(), Vec::new());
    let full = PySlice::full(py).into_any();

    for n in own_names.try_iter()? {
        let n = n?;
        let k = selection.get_item(&n)?.unwrap_or_else(|| full.clone());

        if let Ok(ids) = k.cast::<TracedTensor>() {
            if names(ids).is_none() && !shape(ids).is_empty() {
                return Err(PyTypeError::new_err(format!(
                    "indexing by name: the indices for axis {} need names (rename)",
                    n.repr()?
                )));
            }

            gathers.push((n, ids.clone()));
            key.push(full.clone());
            continue;
        }

        let ok = (k.is_instance_of::<PyInt>() || k.cast::<PySlice>().is_ok())
            && !k.is_instance_of::<pyo3::types::PyBool>();

        if !ok {
            return Err(PyTypeError::new_err(format!(
                "indexing by name: axis {} takes an int, a slice or a tensor of indices, got {}",
                n.repr()?,
                k.repr()?
            )));
        }

        key.push(k);
    }

    let mut out = index(x, PyTuple::new(py, key)?.into_any())?;

    for (n, ids) in gathers {
        let out_names = out.getattr("names")?;
        let mut clash = Vec::new();

        if !names(&ids).is_none() {
            for m in names(&ids).try_iter()? {
                let m = m?;

                if out_names.contains(&m)? && !m.eq(&n)? {
                    clash.push(m);
                }
            }
        }

        if !clash.is_empty() {
            return Err(PyValueError::new_err(format!(
                "indexing by name: the indices' axes {} are already axes of the tensor indexed",
                PyList::new(py, clash)?.repr()?
            )));
        }

        let axis = out_names.call_method1("index", (&n,))?;
        out = prims::gather(out, ids.into_any(), axis)?;
    }

    Ok(out)
}

/// The `length` elements of dimension `d` of `x` from `start`: an int, or a 0-d integer tensor read when it runs.
fn narrow<'py>(x: &T<'py>, d: usize, start: Any<'py>, length: usize) -> PyResult<T<'py>> {
    let py = x.py();
    let own = shape(x);
    let n = own[d];

    if start.cast::<TracedTensor>().is_ok() {
        let mut starts: Vec<Any<'py>> = (0..own.len()).map(|_| PyInt::new(py, 0).into_any()).collect();
        let mut sizes = own.clone();
        starts[d] = start;
        sizes[d] = length;

        let starts = PyList::new(py, starts)?;
        let out = prims::dynamic_slice(x.clone().into_any(), starts.clone().into_any(), tuple_of(py, &sizes)?)?
            .cast_into()?;

        let op = PyTuple::new(
            py,
            [
                "dynamic_slice".into_pyobject(py)?.into_any(),
                starts.to_tuple().into_any(),
                tuple_of(py, &sizes)?,
            ],
        )?;

        return view(x, out, op);
    }

    let start: i64 = start.extract()?;
    let start = if start < 0 { start + n as i64 } else { start };

    if start < 0 || start as usize + length > n {
        return Err(PyIndexError::new_err(format!(
            "narrow: [{start}, {}) is not within dimension {d} of size {n}",
            start + length as i64
        )));
    }

    let mut starts = vec![0; own.len()];
    let mut limits = own.clone();
    starts[d] = start as usize;
    limits[d] = start as usize + length;
    slice(x, starts, limits)
}

/// Pieces of `x` along `dim`: of `split_size_or_sections` elements each (the last may be smaller), or of the given
/// sizes.
fn split<'py>(
    x: &T<'py>,
    split_size_or_sections: Any<'py>,
    dim: Any<'py>,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = x.py();
    let own = shape(x);
    let d = self::dim(&dim, own.len(), &names(x))?;
    let n = own[d] as i64;

    let sizes: Vec<i64> = match split_size_or_sections.is_instance_of::<PyInt>() {
        true => {
            let size: i64 = split_size_or_sections.extract()?;

            if size <= 0 {
                return Err(PyRuntimeError::new_err(format!(
                    "split expects split_size be positive, but got split_size={size}"
                )));
            }

            let sizes: Vec<i64> = (0..n).step_by(size as usize).map(|s| size.min(n - s)).collect();

            match sizes.is_empty() {
                true => vec![0],
                false => sizes,
            }
        }
        false => {
            let sizes: Vec<i64> = split_size_or_sections.extract()?;

            if sizes.iter().sum::<i64>() != n {
                return Err(PyRuntimeError::new_err(format!(
                    "split_with_sizes expects split_sizes to sum exactly to {n} (input tensor's size at dimension {d}), but got split_sizes={sizes:?}"
                )));
            }

            sizes
        }
    };

    let mut pieces = Vec::new();
    let mut start = 0i64;

    for size in sizes {
        let start_obj = start.into_pyobject(py)?.into_any();
        pieces.push(narrow(x, d, start_obj, size as usize)?);
        start += size;
    }

    PyTuple::new(py, pieces)
}

/// Traced `t`, a value of `reference`'s type (a gradient, a tangent), named as `reference`: aligned to it by name if
/// both are named (a ValueError naming `op` if their names differ), renamed if only `reference` is.
pub(crate) fn like<'py>(t: Any<'py>, reference: &T<'py>, op: &str) -> PyResult<Any<'py>> {
    let py = t.py();
    let ref_names = names(reference);

    let Ok(tt) = t.cast::<TracedTensor>() else {
        return Ok(t);
    };

    if ref_names.is_none() || names(tt).eq(&ref_names)? {
        return Ok(t);
    }

    let mut tt = tt.clone();
    let own = names(&tt);

    if !own.is_none() {
        let set = py.get_type::<pyo3::types::PySet>();

        if !set.call1((&own,))?.eq(set.call1((&ref_names,))?)? {
            return Err(PyValueError::new_err(format!(
                "{op}: axes {} do not match {}",
                own.str()?,
                ref_names.str()?
            )));
        }

        tt = align_to(&tt, ref_names.clone())?;
    }

    Ok(renamed(&tt, ref_names)?.into_any())
}
