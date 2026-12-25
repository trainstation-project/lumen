use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::current;
use super::rules::{self as r, Any, ViewOp};
use crate::graph::ir::python::PyGraph;
use crate::graph::{Primitive, UnaryOp, Var};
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
    pub(crate) ops: Vec<ViewOp>,
    pub(crate) seen: u64,
    pub(crate) version: u64,
    #[pyo3(get, set)]
    pub(crate) device: Py<PyAny>,
    #[pyo3(get, set)]
    pub(crate) recipe: Py<PyAny>,
}

/// The dtype and shape of `var` in `graph` (a `Graph`, or a graph-like answering `type_of`).
fn type_of(graph: &Any<'_>, var: Var) -> PyResult<(String, Vec<usize>)> {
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
        graph: &Any<'py>,
        var: Var,
        device: Option<Any<'py>>,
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
                ops: Vec::new(),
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

/// Sets whether it is weakly typed.
pub(crate) fn set_weak(t: &T<'_>, weak: bool) {
    t.borrow_mut().weak = weak;
}

/// Its names (None or a tuple).
pub(crate) fn names<'py>(t: &T<'py>) -> Any<'py> {
    t.borrow().names.bind(t.py()).clone()
}

/// Its placement (None for a local value).
pub(crate) fn placement<'py>(t: &T<'py>) -> Any<'py> {
    t.borrow().placement.bind(t.py()).clone()
}

/// Its value in the graph: a view's derived again from its base's once the base has been assigned since.
pub(crate) fn var_of(t: &T<'_>) -> PyResult<Var> {
    let Some(b) = r::base(t) else {
        return Ok(t.borrow().var);
    };

    let version = b.borrow().version;

    if t.borrow().seen == version {
        return Ok(t.borrow().var);
    }

    let ops: Vec<ViewOp> = t.borrow().ops.iter().map(|o| o.clone_ref(t.py())).collect();
    let var = var_of(&r::derive(&b, &ops)?)?;

    let mut m = t.borrow_mut();
    m.var = var;
    m.seen = version;
    Ok(var)
}

/// `x`'s operator `name` with `other`, or NotImplemented for a non-operand.
fn operator<'py>(x: &T<'py>, other: Any<'py>, name: &str, reflected: bool) -> PyResult<Any<'py>> {
    let py = x.py();

    Ok(match r::operator(x, other, name, reflected)? {
        Some(out) => out.into_any(),
        None => py.NotImplemented().into_bound(py),
    })
}

/// A Python int.
fn int(py: Python<'_>, i: i64) -> Any<'_> {
    i.into_pyobject(py).expect("an int").into_any()
}

/// `dim` or its default.
fn or<'py>(dim: Option<Any<'py>>, default: i64, py: Python<'py>) -> Any<'py> {
    dim.unwrap_or_else(|| int(py, default))
}

/// NotImplemented, for a non-operand.
fn not_implemented(py: Python<'_>) -> Any<'_> {
    py.NotImplemented().into_bound(py)
}

#[pymethods]
impl TracedTensor {
    #[new]
    #[pyo3(signature = (graph, var, device = None))]
    fn new<'py>(graph: &Any<'py>, var: Var, device: Option<Any<'py>>) -> PyResult<T<'py>> {
        TracedTensor::create(graph, var, device)
    }

    #[getter(var)]
    fn get_var(slf: &T<'_>) -> PyResult<Var> {
        var_of(slf)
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
    fn set_weak_attr(&mut self, weak: &Any<'_>) -> PyResult<()> {
        self.weak = weak.is_truthy()?;
        Ok(())
    }

    fn __repr__(slf: &T<'_>) -> PyResult<String> {
        let var = var_of(slf)?;
        let (py, r) = (slf.py(), slf.borrow());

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
            r::listed(&r.shape)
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

    fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    fn __len__(&self) -> PyResult<usize> {
        self.shape
            .first()
            .copied()
            .ok_or_else(|| PyTypeError::new_err("len() of a 0-d tensor"))
    }

    #[pyo3(signature = (dim = None))]
    fn size<'py>(slf: &T<'py>, dim: Option<Any<'py>>) -> PyResult<Any<'py>> {
        let (py, own) = (slf.py(), shape(slf));

        match dim {
            None => Ok(PyTuple::new(py, own)?.into_any()),
            Some(d) => Ok(own[r::dim(&d, own.len(), &names(slf))?]
                .into_pyobject(py)?
                .into_any()),
        }
    }

    fn dim_of<'py>(slf: &T<'py>, name: Any<'py>) -> PyResult<Any<'py>> {
        r::names_module(slf.py())?.call_method1("position", (names(slf), name, "dim_of"))
    }

    #[pyo3(signature = (*names, **mapping))]
    fn rename<'py>(
        slf: &T<'py>,
        names: Bound<'py, PyTuple>,
        mapping: Option<Bound<'py, PyDict>>,
    ) -> PyResult<T<'py>> {
        let mapping = mapping.unwrap_or_else(|| PyDict::new(slf.py()));
        r::renamed_by(slf, "renamed", (names.into_any(), mapping.into_any()))
    }

    #[pyo3(signature = (*names))]
    fn refine_names<'py>(slf: &T<'py>, names: Bound<'py, PyTuple>) -> PyResult<T<'py>> {
        r::renamed_by(
            slf,
            "refined",
            (names.into_any(), slf.py().None().into_bound(slf.py())),
        )
    }

    #[pyo3(signature = (*order))]
    fn align_to<'py>(slf: &T<'py>, order: Bound<'py, PyTuple>) -> PyResult<T<'py>> {
        r::align_to(slf, order.into_any())
    }

    #[getter]
    fn placements<'py>(slf: &T<'py>) -> PyResult<Any<'py>> {
        let p = placement(slf);

        match p.is_none() {
            true => Ok(p),
            false => p.getattr("placements"),
        }
    }

    #[getter]
    fn device_mesh<'py>(slf: &T<'py>) -> PyResult<Any<'py>> {
        let p = placement(slf);

        match p.is_none() {
            true => Ok(p),
            false => p.getattr("mesh"),
        }
    }

    fn distribute<'py>(slf: &T<'py>, mesh: Any<'py>, placements: Any<'py>) -> PyResult<Any<'py>> {
        let redistribute = slf.py().import("lumen.graph.propagation.redistribute")?;
        redistribute.call_method1("distribute", (slf, mesh, placements))
    }

    #[pyo3(signature = (device_mesh = None, placements = None))]
    fn redistribute<'py>(
        slf: &T<'py>,
        device_mesh: Option<Any<'py>>,
        placements: Option<Any<'py>>,
    ) -> PyResult<Any<'py>> {
        let redistribute = slf.py().import("lumen.graph.propagation.redistribute")?;
        redistribute.call_method1("redistribute", (slf, device_mesh, placements))
    }

    fn to_local<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        r::to_local(slf)
    }

    fn full_tensor<'py>(slf: &T<'py>) -> PyResult<Any<'py>> {
        let (py, p) = (slf.py(), placement(slf));

        if p.is_none() {
            return Ok(slf.clone().into_any());
        }

        let replicated = py
            .import("lumen.tensor.placements")?
            .call_method1("replicated", (p.getattr("mesh")?,))?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("placements", replicated.getattr("placements")?)?;
        slf.call_method("redistribute", (), Some(&kwargs))?
            .call_method0("to_local")
    }

    fn __add__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "add", false)
    }

    fn __radd__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "add", true)
    }

    fn __sub__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "sub", false)
    }

    fn __rsub__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "sub", true)
    }

    fn __mul__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "mul", false)
    }

    fn __rmul__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "mul", true)
    }

    fn __and__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "and_", false)
    }

    fn __rand__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "and_", true)
    }

    fn __or__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "or_", false)
    }

    fn __ror__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "or_", true)
    }

    fn __xor__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "xor", false)
    }

    fn __rxor__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "xor", true)
    }

    fn __lshift__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "shift_left", false)
    }

    fn __rlshift__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "shift_left", true)
    }

    fn __rshift__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "_right_shift", false)
    }

    fn __rrshift__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "_right_shift", true)
    }

    fn __mod__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "_floor_mod", false)
    }

    fn __rmod__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "_floor_mod", true)
    }

    fn __floordiv__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "_floor_div", false)
    }

    fn __rfloordiv__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        operator(slf, o, "_floor_div", true)
    }

    fn __richcmp__<'py>(
        slf: &T<'py>,
        o: Any<'py>,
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

        operator(slf, o, name, false)
    }

    fn __truediv__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        match r::is_operand(&o) {
            true => Ok(r::true_div(slf.clone().into_any(), o)?.into_any()),
            false => Ok(not_implemented(slf.py())),
        }
    }

    fn __rtruediv__<'py>(slf: &T<'py>, o: Any<'py>) -> PyResult<Any<'py>> {
        match r::is_operand(&o) {
            true => Ok(r::true_div(o, slf.clone().into_any())?.into_any()),
            false => Ok(not_implemented(slf.py())),
        }
    }

    fn __pow__<'py>(slf: &T<'py>, o: Any<'py>, _modulo: Option<Any<'py>>) -> PyResult<Any<'py>> {
        match r::is_operand(&o) {
            true => Ok(r::power(slf, o)?.into_any()),
            false => Ok(not_implemented(slf.py())),
        }
    }

    fn __rpow__<'py>(slf: &T<'py>, o: Any<'py>, _modulo: Option<Any<'py>>) -> PyResult<Any<'py>> {
        match r::is_operand(&o) {
            true => Ok(r::elementwise("pow", &[o, slf.clone().into_any()])?.into_any()),
            false => Ok(not_implemented(slf.py())),
        }
    }

    fn __neg__<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        r::unary(Primitive::Neg, slf)
    }

    fn __invert__<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        r::unary(Primitive::Unary(UnaryOp::Not), slf)
    }

    fn __abs__<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        r::unary(Primitive::Unary(UnaryOp::Abs), slf)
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

    fn copy_<'py>(slf: &T<'py>, value: Any<'py>) -> PyResult<T<'py>> {
        r::copy(slf, value)
    }

    fn _assign<'py>(slf: &T<'py>, value: Any<'py>, op: &str) -> PyResult<T<'py>> {
        r::assign(slf, value, op)
    }

    #[pyo3(signature = (other, alpha = None))]
    fn add_<'py>(slf: &T<'py>, other: Any<'py>, alpha: Option<Any<'py>>) -> PyResult<T<'py>> {
        r::assign(slf, slf.add(scaled(other, alpha)?)?, "add_")
    }

    #[pyo3(signature = (other, alpha = None))]
    fn sub_<'py>(slf: &T<'py>, other: Any<'py>, alpha: Option<Any<'py>>) -> PyResult<T<'py>> {
        r::assign(slf, slf.sub(scaled(other, alpha)?)?, "sub_")
    }

    fn mul_<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<T<'py>> {
        r::assign(slf, slf.mul(other)?, "mul_")
    }

    fn div_<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<T<'py>> {
        r::assign(slf, slf.div(other)?, "div_")
    }

    fn neg_<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        r::assign(slf, slf.neg()?, "neg_")
    }

    fn exp_<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        r::assign_float(slf, Primitive::Exp, "exp_")
    }

    fn log_<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        r::assign_float(slf, Primitive::Log, "log_")
    }

    fn sqrt_<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        r::assign_float(slf, Primitive::Sqrt, "sqrt_")
    }

    fn tanh_<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        r::assign_float(slf, Primitive::Tanh, "tanh_")
    }

    fn sigmoid_<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        r::assign_float(slf, Primitive::Logistic, "sigmoid_")
    }

    fn relu_<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        let value = r::elementwise("max", &[slf.clone().into_any(), int(slf.py(), 0)])?;
        r::assign(slf, value.into_any(), "relu_")
    }

    #[pyo3(signature = (min = None, max = None))]
    fn clamp_<'py>(slf: &T<'py>, min: Option<Any<'py>>, max: Option<Any<'py>>) -> PyResult<T<'py>> {
        r::clamp(slf, min, max)
    }

    fn clamp_min_<'py>(slf: &T<'py>, min: Any<'py>) -> PyResult<T<'py>> {
        r::clamp(slf, Some(min), None)
    }

    fn clamp_max_<'py>(slf: &T<'py>, max: Any<'py>) -> PyResult<T<'py>> {
        r::clamp(slf, None, Some(max))
    }

    #[pyo3(signature = (from_ = None, to = None))]
    fn uniform_<'py>(
        slf: &T<'py>,
        from_: Option<Any<'py>>,
        to: Option<Any<'py>>,
    ) -> PyResult<T<'py>> {
        let py = slf.py();
        let from_ =
            from_.map_or_else(|| Ok(0.0f64.into_pyobject(py)?.into_any()), Ok::<_, PyErr>)?;
        let to = to.map_or_else(|| Ok(1.0f64.into_pyobject(py)?.into_any()), Ok::<_, PyErr>)?;
        let random = py.import("lumen.random")?;
        let value = random.call_method1(
            "_uniform",
            (PyTuple::new(py, shape(slf))?, dtype(slf), from_, to),
        )?;
        r::assign(slf, value, "uniform_")
    }

    fn zero_<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        let py = slf.py();

        let zero = match dtype(slf) == "bool" {
            true => false.into_pyobject(py)?.to_owned().into_any(),
            false => int(py, 0),
        };

        r::fill(slf, zero)
    }

    fn fill_<'py>(slf: &T<'py>, value: Any<'py>) -> PyResult<T<'py>> {
        r::fill(slf, value)
    }

    fn masked_fill_<'py>(slf: &T<'py>, mask: Any<'py>, value: Any<'py>) -> PyResult<T<'py>> {
        r::masked_fill(slf, mask, value)
    }

    fn __iadd__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<()> {
        r::assign(slf, slf.add(other)?, "add_").map(drop)
    }

    fn __isub__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<()> {
        r::assign(slf, slf.sub(other)?, "sub_").map(drop)
    }

    fn __imul__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<()> {
        r::assign(slf, slf.mul(other)?, "mul_").map(drop)
    }

    fn __itruediv__<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<()> {
        r::assign(slf, slf.div(other)?, "div_").map(drop)
    }

    fn __getitem__<'py>(slf: &T<'py>, key: Any<'py>) -> PyResult<T<'py>> {
        r::index(slf, key)
    }

    fn __setitem__<'py>(slf: &T<'py>, key: Any<'py>, value: Any<'py>) -> PyResult<()> {
        r::set_item(slf, key, value)
    }

    #[pyo3(signature = (gradient = None))]
    fn backward<'py>(slf: &T<'py>, gradient: Option<Any<'py>>) -> PyResult<()> {
        let py = slf.py();
        let trace =
            current(py).ok_or_else(|| PyRuntimeError::new_err("backward runs while tracing"))?;
        let (tape, leaves) = {
            let t = trace.borrow();
            (t.tape.bind(py).clone(), t.leaves.bind(py).clone())
        };

        let gradient = match gradient.filter(|g| !g.is_none()) {
            Some(g) => g,
            None => {
                if !shape(slf).is_empty() || !r::is_float(&dtype(slf)) {
                    return Err(PyRuntimeError::new_err(format!(
                        "backward: a gradient is needed for a non-scalar output, got {}",
                        slf.repr()?
                    )));
                }

                r::full(py, &[], crate::Scalar::Float(1.0), r::dtype_of(slf)?)?.into_any()
            }
        };

        let gradient = r::like(r::lift(gradient)?, slf, "backward")?;
        let transforms = py.import("lumen.autograd.transforms")?;
        let grads = transforms.call_method1(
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
            let g = r::renamed(&g.cast_into::<TracedTensor>()?, names(&leaf))?;
            leaf.borrow_mut().grad = g.into_any().unbind();
        }

        Ok(())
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
            } else if r::is_device(&a)? {
                device = Some(a);
            } else {
                dtype = Some(a);
            }
        }

        r::to(slf, dtype, device)
    }

    fn cpu<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        r::cpu(slf)
    }

    fn type_as<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<T<'py>> {
        r::to(slf, Some(other.getattr("dtype")?), None)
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
        r::reshape(slf, r::sizes(&shape)?.extract()?)
    }

    #[pyo3(signature = (*shape))]
    fn view<'py>(slf: &T<'py>, shape: Bound<'py, PyTuple>) -> PyResult<T<'py>> {
        r::reshape(slf, r::sizes(&shape)?.extract()?)
    }

    #[pyo3(signature = (start_dim = None, end_dim = None))]
    fn flatten<'py>(
        slf: &T<'py>,
        start_dim: Option<Any<'py>>,
        end_dim: Option<Any<'py>>,
    ) -> PyResult<T<'py>> {
        let py = slf.py();
        r::flatten(slf, &or(start_dim, 0, py), &or(end_dim, -1, py))
    }

    fn _merge<'py>(slf: &T<'py>, axes: Any<'py>, into: Any<'py>) -> PyResult<T<'py>> {
        r::merge(slf, &axes, &into)
    }

    fn unflatten<'py>(slf: &T<'py>, dim: Any<'py>, sizes: Any<'py>) -> PyResult<T<'py>> {
        r::unflatten(slf, &dim, &sizes)
    }

    fn unsqueeze<'py>(slf: &T<'py>, dim: Any<'py>) -> PyResult<T<'py>> {
        r::unsqueeze(slf, &dim)
    }

    #[pyo3(signature = (dim = None))]
    fn squeeze<'py>(slf: &T<'py>, dim: Option<Any<'py>>) -> PyResult<T<'py>> {
        let py = slf.py();
        r::squeeze(slf, &dim.unwrap_or_else(|| py.None().into_bound(py)))
    }

    #[pyo3(signature = (*dims))]
    fn permute<'py>(slf: &T<'py>, dims: Bound<'py, PyTuple>) -> PyResult<T<'py>> {
        r::permute(slf, r::sizes(&dims)?.into_any())
    }

    fn transpose<'py>(slf: &T<'py>, dim0: Any<'py>, dim1: Any<'py>) -> PyResult<T<'py>> {
        r::transpose(slf, &dim0, &dim1)
    }

    fn t<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        let (py, ndim) = (slf.py(), shape(slf).len());

        match ndim {
            0 | 1 => Ok(slf.clone()),
            2 => r::transpose(slf, &int(py, 0), &int(py, -1)),
            _ => Err(PyRuntimeError::new_err(format!(
                "t() expects a tensor with <= 2 dimensions, but self is {ndim}D"
            ))),
        }
    }

    #[getter(mT)]
    fn m_t<'py>(slf: &T<'py>) -> PyResult<T<'py>> {
        let py = slf.py();
        r::transpose(slf, &int(py, -2), &int(py, -1))
    }

    #[pyo3(signature = (*sizes))]
    fn expand<'py>(slf: &T<'py>, sizes: Bound<'py, PyTuple>) -> PyResult<T<'py>> {
        r::expand(slf, r::sizes(&sizes)?.extract()?)
    }

    fn expand_as<'py>(slf: &T<'py>, other: Any<'py>) -> PyResult<T<'py>> {
        r::expand(slf, other.getattr("shape")?.extract()?)
    }

    fn broadcast_to<'py>(slf: &T<'py>, shape: Any<'py>) -> PyResult<T<'py>> {
        r::expand(slf, shape.extract()?)
    }

    fn _slice<'py>(slf: &T<'py>, starts: Vec<usize>, limits: Vec<usize>) -> PyResult<T<'py>> {
        r::slice(slf, starts, limits)
    }

    fn narrow<'py>(
        slf: &T<'py>,
        dim: Any<'py>,
        start: Any<'py>,
        length: usize,
    ) -> PyResult<T<'py>> {
        let d = r::dim(&dim, shape(slf).len(), &names(slf))?;
        r::narrow(slf, d, start, length)
    }

    #[pyo3(signature = (split_size_or_sections, dim = None))]
    fn split<'py>(
        slf: &T<'py>,
        split_size_or_sections: Any<'py>,
        dim: Option<Any<'py>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let pieces = r::split(slf, &split_size_or_sections, &or(dim, 0, slf.py()))?;
        PyTuple::new(slf.py(), pieces)
    }

    #[pyo3(signature = (chunks, dim = None))]
    fn chunk<'py>(
        slf: &T<'py>,
        chunks: i64,
        dim: Option<Any<'py>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let pieces = r::chunk(slf, chunks, &or(dim, 0, slf.py()))?;
        PyTuple::new(slf.py(), pieces)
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
    r::to(x, Some(dtype.into_pyobject(x.py())?.into_any()), None)
}
