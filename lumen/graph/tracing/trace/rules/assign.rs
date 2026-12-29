use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PySet, PyString};

use super::shape::{align_to, base, renamed, reshape, scatter, view_as};
use super::{
    Any, as_tensor, broadcast_shapes, broadcast_to, elementwise, emit, lift, names_module, select,
};
use crate::graph::Primitive;
use crate::graph::tracing::prims;
use crate::graph::tracing::trace::tensor::{
    self, T, TracedTensor, names, placement, shape, var_of,
};

/// Python's `list(shape)` text: `[2, 3]`.
pub(crate) fn listed(shape: &[usize]) -> String {
    format!("{shape:?}")
}

/// Assign `value` (of its type) to `x`, in place (torch's `copy_`): every reference to `x`, and every view of the
/// same tensor, reads it from here on.
pub(crate) fn copy<'py>(x: &T<'py>, value: Any<'py>) -> PyResult<T<'py>> {
    let py = x.py();
    let mut value = lift(value)?;
    let own = placement(x);

    // A sharded tensor takes the value placed as it is (DTensor's copy_ redistributes).
    if let Ok(v) = value.cast::<TracedTensor>()
        && !own.is_none()
        && placement(v).ne(&own)?
    {
        let (mesh, placements) = (own.getattr("mesh")?, own.getattr("placements")?);

        value = match placement(v).is_none() {
            true => v.call_method1("distribute", (mesh, placements))?,
            false => v.call_method1("redistribute", (mesh, placements))?,
        };
    }

    let typed = match value.cast::<TracedTensor>() {
        Ok(v) => {
            tensor::dtype(v) == tensor::dtype(x)
                && shape(v) == shape(x)
                && placement(v).eq(placement(x))?
        }
        Err(_) => false,
    };

    if !typed {
        return Err(PyTypeError::new_err(format!(
            "copy_: needs a tensor of its type, {}{}, got {}",
            tensor::dtype(x),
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
            let ops: Vec<_> = x.borrow().ops.iter().map(|o| o.clone_ref(py)).collect();
            let var = var_of(&scatter(&b, &ops, &value)?)?;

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
pub(crate) fn assign<'py>(x: &T<'py>, value: Any<'py>, op: &str) -> PyResult<T<'py>> {
    let v = value.cast::<TracedTensor>()?;

    if shape(v) != shape(x) {
        return Err(PyRuntimeError::new_err(format!(
            "{op}: output with shape {} doesn't match the broadcast shape {}",
            listed(&shape(x)),
            listed(&shape(v))
        )));
    }

    if tensor::dtype(v) != tensor::dtype(x) {
        return Err(PyTypeError::new_err(format!(
            "{op}: result type {} can't be cast to the desired output type {}",
            tensor::dtype(v),
            tensor::dtype(x)
        )));
    }

    copy(x, value)
}

/// In-place `p` of `x`, a float tensor (`exp_`, `log_`, ...).
pub(crate) fn assign_float<'py>(x: &T<'py>, p: Primitive, op: &str) -> PyResult<T<'py>> {
    super::require_float(&tensor::dtype(x), op)?;
    let value = emit(x.py(), p, &[x])?;
    assign(x, value.into_any(), op)
}

/// In-place clamp of `x` to `[min, max]`.
pub(crate) fn clamp<'py>(
    x: &T<'py>,
    min: Option<Any<'py>>,
    max: Option<Any<'py>>,
) -> PyResult<T<'py>> {
    let (min, max) = (min.filter(|m| !m.is_none()), max.filter(|m| !m.is_none()));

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
pub(crate) fn fill<'py>(x: &T<'py>, value: Any<'py>) -> PyResult<T<'py>> {
    let value = as_tensor(value, &tensor::dtype(x), "fill_")?;
    let ndim = shape(&value).len();

    if ndim != 0 {
        return Err(PyRuntimeError::new_err(format!(
            "fill_ only supports 0-dimension value tensor but got tensor with {ndim} dimensions."
        )));
    }

    assign(x, broadcast_to(&value, &shape(x))?.into_any(), "fill_")
}

/// `value` where `mask` (a bool tensor broadcast to `x`), in place.
pub(crate) fn masked_fill<'py>(x: &T<'py>, mask: Any<'py>, value: Any<'py>) -> PyResult<T<'py>> {
    let mask = match lift(mask)?.cast_into::<TracedTensor>() {
        Ok(m) if tensor::dtype(&m) == "bool" => m,
        _ => {
            return Err(PyTypeError::new_err(
                "masked_fill_ only supports boolean masks",
            ));
        }
    };

    let own = shape(x);
    let value = broadcast_to(&as_tensor(value, &tensor::dtype(x), "masked_fill_")?, &own)?;
    let mask = broadcast_to(&mask, &broadcast_shapes(&[shape(&mask), own])?)?;
    assign(x, select(&mask, &value, x)?.into_any(), "masked_fill_")
}

/// `x[key] = value`: the indexed view of `x` assigned `value` (a Python scalar, or a tensor of its dtype broadcast to
/// the view).
pub(crate) fn set_item<'py>(x: &T<'py>, key: Any<'py>, value: Any<'py>) -> PyResult<()> {
    let view = super::index(x, key)?;

    // Skip a self-assignment of the very view being written (`x[k] = x[k]` after an in-place op on it).
    if let (Ok(v), Some(b)) = (value.cast::<TracedTensor>(), base(&view))
        && !v.is(&view)
        && base(v).is_some_and(|vb| vb.is(&b))
    {
        let same = {
            let (v, w) = (v.borrow(), view.borrow());
            v.ops.len() == w.ops.len() && v.ops.iter().zip(&w.ops).all(|(a, b)| a.same(b))
        };

        if same && v.borrow().seen == b.borrow().version {
            return Ok(());
        }
    }

    let own = tensor::dtype(x);
    let value = as_tensor(value, &own, "index assignment")?;

    if tensor::dtype(&value) != own {
        return Err(PyTypeError::new_err(format!(
            "index assignment: got a {} value for a {own} tensor",
            tensor::dtype(&value)
        )));
    }

    let (full, target) = (shape(&value), shape(&view));
    let mut short = &full[..];

    // Drop leading size-1 dims of the value so it can broadcast to a lower-rank view, as torch does.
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

/// The type of device `d` (`"cpu"` of `"cpu:0"`), None for none.
pub(crate) fn device_type(d: &Any<'_>) -> PyResult<Option<String>> {
    match d.is_none() {
        true => Ok(None),
        false => Ok(Some(
            d.str()?
                .to_str()?
                .split(':')
                .next()
                .unwrap_or("")
                .to_string(),
        )),
    }
}

/// Whether `x` names a device (`"cpu"`, `"mps"`, `"cuda:0"`, a `lumen.device`), not a dtype.
pub(crate) fn is_device(x: &Any<'_>) -> PyResult<bool> {
    if x.is_instance(&x.py().import("lumen.device")?.getattr("device")?)? {
        return Ok(true);
    }

    Ok(x.is_instance_of::<PyString>()
        && matches!(
            device_type(x)?.as_deref(),
            Some("cpu" | "mps" | "cuda" | "tpu" | "meta")
        ))
}

/// `x` converted to `dtype` and/or on `device` (`Tensor.to`): on the CPU, `cpu`; on another, a host value copied to
/// the plan's device (`prims.to_device`), a device value as it is.
pub(crate) fn to<'py>(
    x: &T<'py>,
    dtype: Option<Any<'py>>,
    device: Option<Any<'py>>,
) -> PyResult<T<'py>> {
    let mut out = match dtype.filter(|d| !d.is_none()) {
        Some(d) if !d.eq(tensor::dtype(x))? => prims::cast(x.clone().into_any(), d)?.cast_into()?,
        _ => x.clone(),
    };

    let kind = match device {
        Some(d) => device_type(&d)?,
        None => None,
    };

    let here = device_type(out.borrow().device.bind(x.py()))?;

    match kind.as_deref() {
        Some("cpu") => out = cpu(&out)?,
        Some("meta") | None => {}
        Some(_) if here.as_deref() == Some("cpu") => {
            let copy = emit(x.py(), Primitive::ToDevice, &[&out])?;
            out = emit(x.py(), Primitive::DeviceWait, &[&copy])?
        }
        Some(_) => {}
    }

    Ok(out)
}

/// `x` on the host (`Tensor.cpu`): itself if it is there, else copied there (`prims.to_host`) and waited for,
/// which the scheduler does as late as it can.
pub(crate) fn cpu<'py>(x: &T<'py>) -> PyResult<T<'py>> {
    if device_type(x.borrow().device.bind(x.py()))?.as_deref() == Some("cpu") {
        return Ok(x.clone());
    }

    let copy = emit(x.py(), Primitive::ToHost, &[x])?;
    let out = emit(x.py(), Primitive::DeviceWait, &[&copy])?;
    out.borrow_mut().weak = x.borrow().weak;
    Ok(out)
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
        let set = py.get_type::<PySet>();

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

/// `x`'s local shard, a local value (DTensor's `to_local`): no op.
pub(crate) fn to_local<'py>(x: &T<'py>) -> PyResult<T<'py>> {
    if placement(x).is_none() {
        return Ok(x.clone());
    }

    let py = x.py();
    let graph = x.borrow().graph.bind(py).clone();
    let local: Vec<usize> = graph
        .call_method1("type_of", (var_of(x)?,))?
        .get_item(1)?
        .extract()?;
    view_as(x, names(x), py.None().into_bound(py), local)
}

/// `lumen.tensor.names`, for `rename`, `refine_names` and `dim_of`.
pub(crate) fn renamed_by<'py>(
    x: &T<'py>,
    how: &str,
    args: (Any<'py>, Any<'py>),
) -> PyResult<T<'py>> {
    let ndim = shape(x).len();
    let names_mod = names_module(x.py())?;

    let new = match how {
        "renamed" => names_mod.call_method1("renamed", (names(x), ndim, args.0, args.1))?,
        _ => names_mod.call_method1("refined", (names(x), ndim, args.0))?,
    };

    renamed(x, new)
}
