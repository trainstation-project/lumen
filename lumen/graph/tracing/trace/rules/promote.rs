use std::collections::{BTreeSet, HashMap};

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt, PyList, PyString, PyTuple};

use super::{Any, cast, emit, full, scalar};
use crate::graph::Primitive;
use crate::graph::tracing::trace::current;
use crate::graph::tracing::trace::tensor::{self, T, TracedTensor, names, set_weak, shape};
use crate::tensor::python::{PyTensor, parse_dtype};

/// Whether `dtype` names a floating-point dtype.
pub(crate) fn is_float(dtype: &str) -> bool {
    dtype.contains("float")
}

/// The dtype a matmul of `dtype` accumulates in: float32 for floats, or their own if wider (float64); integers their
/// own.
pub(crate) fn accum_dtype(dtype: &str) -> &str {
    match !is_float(dtype) || dtype == "float64" {
        true => dtype,
        false => "float32",
    }
}

/// `x` as an operand of the graph being traced; a tensor the function closes over is an error.
pub(crate) fn lift(x: Any<'_>) -> PyResult<Any<'_>> {
    if let Ok(t) = x.cast::<PyTensor>()
        && current(x.py()).is_some()
    {
        return Err(PyTypeError::new_err(format!(
            "a compiled function cannot close over a tensor ({}, shape {}): pass data as an argument, and weights in a lumen.nn.Module argument",
            t.getattr("device")?.str()?,
            t.getattr("shape")?.str()?
        )));
    }

    Ok(x)
}

/// Raises a TypeError naming `op` unless `dtype` is floating-point.
pub(crate) fn require_float(dtype: &str, op: &str) -> PyResult<()> {
    match is_float(dtype) {
        true => Ok(()),
        false => Err(PyTypeError::new_err(format!(
            "{op} needs a floating-point tensor, got {dtype}: convert it with .to(dtype)"
        ))),
    }
}

/// The width in bits a dtype's name gives (`8` for none).
fn width(dtype: &str) -> u32 {
    let digits: String = dtype.chars().filter(char::is_ascii_digit).collect();
    digits.parse().unwrap_or(8)
}

/// The dtype the tensors among `operands` share (weakly typed ones take the others'; of weakly typed ones alone, the
/// widest float's, else int's, else bool's).
pub(crate) fn common_dtype(op: &str, operands: &[Any<'_>]) -> PyResult<String> {
    let mut tensors = Vec::new();

    for x in operands {
        if let Ok(t) = lift(x.clone())?.cast_into::<TracedTensor>() {
            tensors.push(t);
        }
    }

    let strong: BTreeSet<String> = tensors
        .iter()
        .filter(|t| !t.borrow().weak)
        .map(tensor::dtype)
        .collect();

    let dtypes: Vec<String> = match strong.is_empty() {
        true => tensors
            .iter()
            .map(tensor::dtype)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect(),
        false => strong.into_iter().collect(),
    };

    if dtypes.is_empty() {
        for x in operands {
            if let Some(reason) = x.getattr_opt("_not_an_operand")? {
                return Err(PyTypeError::new_err(reason.call1((op,))?.unbind()));
            }
        }

        return Err(PyTypeError::new_err(format!("{op} needs a tensor operand")));
    }

    if dtypes.len() > 1 && tensors.iter().all(|t| t.borrow().weak) {
        let key = |d: &String| (d.contains("float"), d.contains("int"), width(d));
        let mut best = &dtypes[0];

        for d in &dtypes[1..] {
            if key(d) > key(best) {
                best = d;
            }
        }

        return Ok(best.clone());
    }

    if dtypes.len() > 1 {
        return Err(PyTypeError::new_err(format!(
            "{op} got tensors of dtypes {}: convert them to one with .to(dtype)",
            dtypes.join(" and ")
        )));
    }

    Ok(dtypes[0].clone())
}

/// Whether Python scalar `x` is of `dtype`'s kind: a bool of bool, an int of an integer or floating-point dtype, a
/// float of a floating-point one.
fn scalar_fits(x: &Any<'_>, dtype: &str) -> bool {
    if x.is_instance_of::<PyBool>() {
        return dtype == "bool";
    }

    if x.is_instance_of::<PyInt>() {
        return dtype != "bool";
    }

    is_float(dtype)
}

/// Whether `x` can be an elementwise operand: a traced tensor or a Python scalar.
pub(crate) fn is_operand(x: &Any<'_>) -> bool {
    x.cast::<TracedTensor>().is_ok()
        || x.is_instance_of::<PyBool>()
        || x.is_instance_of::<PyInt>()
        || x.is_instance_of::<PyFloat>()
}

/// `x` (a traced tensor of `dtype`, or a Python scalar of its kind) as a traced tensor.
pub(crate) fn as_tensor<'py>(x: Any<'py>, dtype: &str, op: &str) -> PyResult<T<'py>> {
    let py = x.py();
    let x = lift(x)?;

    if let Ok(t) = x.cast::<TracedTensor>() {
        if t.borrow().weak && tensor::dtype(t) != dtype {
            if !is_float(dtype) {
                return Err(PyTypeError::new_err(format!(
                    "{op} of a {dtype} tensor and a float: convert the tensor with .to(dtype)"
                )));
            }

            return cast(t, parse_dtype(dtype)?);
        }

        return Ok(t.clone());
    }

    if !is_operand(&x) {
        return Err(PyTypeError::new_err(format!(
            "expected a tensor or a Python scalar, got {}",
            x.get_type().name()?
        )));
    }

    if !scalar_fits(&x, dtype) {
        return Err(PyTypeError::new_err(format!(
            "{op} of a {dtype} tensor and the {} {}: convert the tensor with .to(dtype)",
            x.get_type().name()?,
            x.repr()?
        )));
    }

    full(py, &[], scalar(&x)?, parse_dtype(dtype)?)
}

/// The NumPy broadcast of `shapes`, aligned at the trailing dimensions.
pub(crate) fn broadcast_shapes(shapes: &[Vec<usize>]) -> PyResult<Vec<usize>> {
    let ndim = shapes.iter().map(Vec::len).max().unwrap_or(0);
    let mut out = Vec::with_capacity(ndim);

    for d in (1..=ndim).rev() {
        let mut sizes: Vec<usize> = shapes
            .iter()
            .filter(|s| s.len() >= d)
            .map(|s| s[s.len() - d])
            .filter(|&n| n != 1)
            .collect();
        sizes.sort();
        sizes.dedup();

        if sizes.len() > 1 {
            let listed: Vec<String> = shapes.iter().map(|s| format!("{s:?}")).collect();

            return Err(PyRuntimeError::new_err(format!(
                "shapes {} are not broadcastable at dimension -{d}",
                listed.join(", ")
            )));
        }

        out.push(sizes.first().copied().unwrap_or(1));
    }

    Ok(out)
}

/// `x` broadcast to `target` by adding leading dimensions and expanding size-1 ones.
pub(crate) fn broadcast_to<'py>(x: &T<'py>, target: &[usize]) -> PyResult<T<'py>> {
    let own = shape(x);

    if own == target {
        return Ok(x.clone());
    }

    let lead = target.len() - own.len();

    let p = Primitive::BroadcastInDim {
        shape: target.to_vec(),
        broadcast_dimensions: (lead..target.len()).collect(),
    };

    emit(x.py(), p, &[x])
}

/// The names of a tensor (None or a tuple) as strings.
pub(crate) fn names_of(names: &Any<'_>) -> PyResult<Option<Vec<String>>> {
    match names.is_none() {
        true => Ok(None),
        false => Ok(Some(names.extract()?)),
    }
}

/// The axes of a broadcast by name of the `named` traced tensors, and their sizes: the order of the one with the
/// most axes (the first such), then each other name in order of first appearance. A name's sizes must agree.
pub(crate) fn union(op: &str, named: &[T<'_>]) -> PyResult<(Vec<String>, Vec<usize>)> {
    let py = named[0].py();
    let mut order: Vec<String> = Vec::new();
    let mut sizes: HashMap<String, usize> = HashMap::new();

    for t in named {
        let ns = names_of(&names(t))?.expect("a named tensor");

        for (n, size) in ns.into_iter().zip(shape(t)) {
            match sizes.get(&n) {
                Some(&s) if s != size => {
                    return Err(PyValueError::new_err(format!(
                        "{op}: axis {} has size {s} in one operand and {size} in another",
                        PyString::new(py, &n).repr()?
                    )));
                }
                Some(_) => {}
                None => {
                    sizes.insert(n.clone(), size);
                    order.push(n);
                }
            }
        }
    }

    let mut widest = &named[0];

    for t in &named[1..] {
        if shape(t).len() > shape(widest).len() {
            widest = t;
        }
    }

    let mut all = names_of(&names(widest))?.expect("a named tensor");

    for n in order {
        if !all.contains(&n) {
            all.push(n);
        }
    }

    let shape = all.iter().map(|n| sizes[n]).collect();
    Ok((all, shape))
}

/// Traced `tensors` broadcast to one shape: by name when two or more are named (each named one aligned to the
/// union's order and broadcast over the names it lacks; the unnamed ones positionally to it), else positionally.
pub(crate) fn broadcast<'py>(op: &str, tensors: Vec<T<'py>>) -> PyResult<Vec<T<'py>>> {
    let py = tensors[0].py();
    let named: Vec<T<'py>> = tensors
        .iter()
        .filter(|t| !names(t).is_none())
        .cloned()
        .collect();

    if named.len() < 2 {
        let target = broadcast_shapes(&tensors.iter().map(shape).collect::<Vec<_>>())?;
        return tensors.iter().map(|t| broadcast_to(t, &target)).collect();
    }

    let (all, target) = union(op, &named)?;
    let unnamed: Vec<Vec<usize>> = tensors
        .iter()
        .filter(|t| names(t).is_none())
        .map(shape)
        .collect();

    let mut shapes = vec![target.clone()];
    shapes.extend(unnamed.iter().cloned());

    if !broadcast_shapes(&shapes).is_ok_and(|s| s == target) {
        let unnamed = PyList::new(
            py,
            unnamed
                .iter()
                .map(|s| PyTuple::new(py, s))
                .collect::<PyResult<Vec<_>>>()?,
        )?;

        return Err(PyValueError::new_err(format!(
            "{op}: unnamed operands of shapes {} do not broadcast to the axes {} {}",
            unnamed.repr()?,
            PyTuple::new(py, &all)?.repr()?,
            PyTuple::new(py, &target)?.repr()?
        )));
    }

    let all_names = PyTuple::new(py, &all)?;

    tensors
        .iter()
        .map(|t| {
            let Some(own) = names_of(&names(t))? else {
                return broadcast_to(t, &target);
            };

            // Named `t` laid out for the union: its axes in their order, broadcast over the others.
            let mine: Vec<&String> = all.iter().filter(|n| own.contains(n)).collect();
            let t = super::align_to(t, PyTuple::new(py, &mine)?.into_any())?;

            if shape(&t) == target {
                return Ok(t);
            }

            let p = Primitive::BroadcastInDim {
                shape: target.clone(),
                broadcast_dimensions: mine
                    .iter()
                    .map(|n| all.iter().position(|m| m == *n).expect("a union name"))
                    .collect(),
            };

            let out = emit(py, p, &[&t])?;
            out.borrow_mut().names = all_names.clone().into_any().unbind();
            Ok(out)
        })
        .collect()
}

/// `operands` as traced tensors of their common dtype, broadcast to a common shape.
pub(crate) fn operands<'py>(op: &str, operands: &[Any<'py>]) -> PyResult<Vec<T<'py>>> {
    let d = common_dtype(op, operands)?;

    let tensors = operands
        .iter()
        .map(|x| as_tensor(x.clone(), &d, op))
        .collect::<PyResult<Vec<_>>>()?;

    broadcast(op, tensors)
}

/// Whether there are tensors among `operands` and every one is weakly typed.
pub(crate) fn all_weak(operands: &[Any<'_>]) -> bool {
    let tensors: Vec<_> = operands
        .iter()
        .filter_map(|x| x.cast::<TracedTensor>().ok())
        .collect();
    !tensors.is_empty() && tensors.iter().all(|t| t.borrow().weak)
}

/// `out`, weakly typed when every tensor among `operands` is.
pub(crate) fn weak_as<'py>(out: T<'py>, operands: &[Any<'_>]) -> T<'py> {
    set_weak(&out, all_weak(operands));
    out
}
