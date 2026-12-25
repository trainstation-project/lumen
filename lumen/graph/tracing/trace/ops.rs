//! The tracer's elementwise semantics: dtype promotion (weakly typed runtime scalars take their tensor operand's
//! dtype), broadcasting (positional, or by name when several operands are named), the operators built from
//! primitives (`min`, `<=`, `!=`, floor division, ...), and the helpers `lumen.functional` shares.

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

use super::tensor::{
    self, T, TracedTensor, dtype, names, renamed, set_weak, shape, view_as, weak,
};
use super::{current, prims};

/// Any Python value.
pub(crate) type Any<'py> = Bound<'py, PyAny>;

/// Whether `dtype` names a floating-point dtype.
pub(crate) fn is_float(dtype: &str) -> bool {
    dtype.contains("float")
}

/// The dtype a matmul of `dtype` accumulates in: float32 for floats, or their own if wider (float64); integers their
/// own.
fn accum_dtype(dtype: &str) -> &str {
    match !is_float(dtype) || dtype == "float64" {
        true => dtype,
        false => "float32",
    }
}

/// `x` as an operand of the graph being traced; a tensor the function closes over is an error.
pub(crate) fn lift(x: Any<'_>) -> PyResult<Any<'_>> {
    if let Ok(t) = x.cast::<crate::tensor::python::PyTensor>()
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

/// `x`, or a TypeError naming `op` if it is not floating-point.
pub(crate) fn require_float<'py>(x: Any<'py>, op: &str) -> PyResult<Any<'py>> {
    let d: String = x.getattr("dtype")?.extract()?;

    if !is_float(&d) {
        return Err(PyTypeError::new_err(format!(
            "{op} needs a floating-point tensor, got {d}: convert it with .to(dtype)"
        )));
    }

    Ok(x)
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

    let strong: std::collections::BTreeSet<String> =
        tensors.iter().filter(|t| !weak(t)).map(dtype).collect();

    let dtypes: Vec<String> = match strong.is_empty() {
        true => tensors
            .iter()
            .map(dtype)
            .collect::<std::collections::BTreeSet<_>>()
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

    if dtypes.len() > 1 && tensors.iter().all(weak) {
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
        if weak(t) && self::tensor::dtype(t) != dtype {
            if !is_float(dtype) {
                return Err(PyTypeError::new_err(format!(
                    "{op} of a {dtype} tensor and a float: convert the tensor with .to(dtype)"
                )));
            }

            return Ok(t.call_method1("to", (dtype,))?.cast_into()?);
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

    Ok(prims::full(
        PyTuple::empty(py).into_any(),
        x,
        dtype.into_pyobject(py)?.into_any(),
    )?
    .cast_into()?)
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

/// `x` broadcast to `shape` by adding leading dimensions and expanding size-1 ones.
pub(crate) fn broadcast_to<'py>(x: &T<'py>, target: &[usize]) -> PyResult<T<'py>> {
    let py = x.py();
    let own = shape(x);

    if own == target {
        return Ok(x.clone());
    }

    let lead = target.len() - own.len();

    Ok(prims::broadcast_in_dim(
        x.clone().into_any(),
        PyTuple::new(py, target)?.into_any(),
        PyTuple::new(py, lead..target.len())?.into_any(),
    )?
    .cast_into()?)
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
fn union(op: &str, named: &[T<'_>]) -> PyResult<(Vec<String>, Vec<usize>)> {
    let py = named[0].py();
    let mut order: Vec<String> = Vec::new();
    let mut sizes: std::collections::HashMap<String, usize> = std::collections::HashMap::new();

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
    let fits = broadcast_shapes(&shapes).is_ok_and(|s| s == target);

    if !fits {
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
            let t = tensor::align_to(t, PyTuple::new(py, &mine)?.into_any())?;

            if shape(&t) == target {
                return Ok(t);
            }

            let at: Vec<usize> = mine
                .iter()
                .map(|n| all.iter().position(|m| m == *n).expect("a union name"))
                .collect();

            let out = prims::broadcast_in_dim(
                t.into_any(),
                PyTuple::new(py, &target)?.into_any(),
                PyTuple::new(py, at)?.into_any(),
            )?
            .cast_into::<TracedTensor>()?;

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

/// Primitive or operator `name` (a `prims` function, or one of this module's `_ne`, `_le`, ...) on `x` and `y`.
fn apply<'py>(name: &str, x: Any<'py>, y: Any<'py>) -> PyResult<Any<'py>> {
    match name {
        "add" => prims::add(x, y),
        "sub" => prims::sub(x, y),
        "mul" => prims::mul(x, y),
        "div" => prims::div(x, y),
        "max" => prims::max(x, y),
        "eq" => prims::eq(x, y),
        "lt" => prims::lt(x, y),
        "pow" => prims::pow(x, y),
        "and_" => prims::and_(x, y),
        "or_" => prims::or_(x, y),
        "xor" => prims::xor(x, y),
        "shift_left" => prims::shift_left(x, y),
        "_min" => min(x, y),
        "_le" => le(x, y),
        "_gt" => gt(x, y),
        "_ge" => ge(x, y),
        "_ne" => ne(x, y),
        "_floor_mod" => floor_mod(x, y),
        "_floor_div" => floor_div(x, y),
        "_right_shift" => right_shift(x, y),
        _ => unreachable!("an elementwise operator: {name}"),
    }
}

/// Operator `name` on `operands`, of one dtype, broadcast to a common shape: weakly typed if every tensor among them
/// is.
pub(crate) fn elementwise<'py>(name: &str, operands: &[Any<'py>]) -> PyResult<T<'py>> {
    let tensors = self::operands(name.trim_start_matches('_'), operands)?;
    let mut it = tensors.into_iter().map(Bound::into_any);
    let (x, y) = (it.next().expect("an operand"), it.next().expect("an operand"));
    let out = apply(name, x, y)?.cast_into::<TracedTensor>()?;
    set_weak(&out, all_weak(operands));
    Ok(out)
}

/// Whether there are tensors among `operands` and every one is weakly typed.
fn all_weak(operands: &[Any<'_>]) -> bool {
    let tensors: Vec<_> = operands
        .iter()
        .filter_map(|x| x.cast::<TracedTensor>().ok())
        .collect();

    !tensors.is_empty() && tensors.iter().all(|t| weak(t))
}

/// An operator method: `name` on `x` and `other` (swapped if `reflected`), promoted and broadcast; NotImplemented
/// for a non-operand.
pub(crate) fn binary<'py>(x: &T<'py>, other: Any<'py>, name: &str, reflected: bool) -> PyResult<Any<'py>> {
    let other = lift(other)?;

    if !is_operand(&other) {
        return Ok(x.py().NotImplemented().into_bound(x.py()));
    }

    let x = x.clone().into_any();

    let operands = match reflected {
        true => [other, x],
        false => [x, other],
    };

    Ok(elementwise(name, &operands)?.into_any())
}

/// A traced tensor's dtype, of any value answering `dtype`.
fn dtype_of(x: &Any<'_>) -> PyResult<String> {
    x.getattr("dtype")?.extract()
}

/// A tensor of `like`'s shape and dtype filled with `value`.
fn full_like<'py>(like: &Any<'py>, value: Any<'py>) -> PyResult<Any<'py>> {
    prims::full(like.getattr("shape")?, value, like.getattr("dtype")?)
}

/// Elementwise minimum; floats as `-max(-x, -y)` to keep `max`'s NaN handling.
fn min<'py>(x: Any<'py>, y: Any<'py>) -> PyResult<Any<'py>> {
    match is_float(&dtype_of(&x)?) {
        true => prims::neg(prims::max(prims::neg(x)?, prims::neg(y)?)?),
        false => prims::select(prims::lt(y.clone(), x.clone())?, y, x),
    }
}

/// Elementwise `x <= y`.
fn le<'py>(x: Any<'py>, y: Any<'py>) -> PyResult<Any<'py>> {
    let less = prims::lt(x.clone(), y.clone())?;
    prims::select(less.clone(), less, prims::eq(x, y)?)
}

/// Elementwise `x > y`, traced as `y < x`.
fn gt<'py>(x: Any<'py>, y: Any<'py>) -> PyResult<Any<'py>> {
    prims::lt(y, x)
}

/// Elementwise `x >= y`, traced as `y <= x`.
fn ge<'py>(x: Any<'py>, y: Any<'py>) -> PyResult<Any<'py>> {
    le(y, x)
}

/// Elementwise `x != y`, as `(x == y) == False`.
fn ne<'py>(x: Any<'py>, y: Any<'py>) -> PyResult<Any<'py>> {
    let py = x.py();
    let shape = x.getattr("shape")?;
    let equal = prims::eq(x, y)?;

    let falses = prims::full(
        shape,
        false.into_pyobject(py)?.to_owned().into_any(),
        "bool".into_pyobject(py)?.into_any(),
    )?;

    prims::eq(equal, falses)
}

/// The two operands of a binary operator, of one dtype and shape.
fn pair<'py>(op: &str, x: Any<'py>, y: Any<'py>) -> PyResult<(Any<'py>, Any<'py>)> {
    let mut it = operands(op, &[x, y])?.into_iter().map(Bound::into_any);
    Ok((it.next().expect("x"), it.next().expect("y")))
}

/// `x % y` with Python's (and torch's) sign: the divisor's.
fn floor_mod<'py>(x: Any<'py>, y: Any<'py>) -> PyResult<Any<'py>> {
    let py = x.py();
    let (x, y) = pair("rem", x, y)?;
    let r = prims::rem(x, y.clone())?;
    let zero = full_like(&r, 0i64.into_pyobject(py)?.into_any())?;

    let fix = prims::and_(
        ne(r.clone(), zero.clone())?,
        ne(prims::lt(r.clone(), zero.clone())?, prims::lt(y.clone(), zero)?)?,
    )?;

    prims::select(fix, prims::add(r.clone(), y)?, r)
}

/// `x // y`: the quotient rounded down (`torch.floor_divide`).
fn floor_div<'py>(x: Any<'py>, y: Any<'py>) -> PyResult<Any<'py>> {
    let py = x.py();
    let (x, y) = pair("div", x, y)?;

    if is_float(&dtype_of(&x)?) {
        return prims::floor(prims::div(x, y)?);
    }

    let q = prims::div(x.clone(), y.clone())?;
    let zero = full_like(&q, 0i64.into_pyobject(py)?.into_any())?;
    let inexact = ne(prims::rem(x.clone(), y.clone())?, zero.clone())?;

    let fix = prims::and_(
        inexact,
        ne(prims::lt(x, zero.clone())?, prims::lt(y, zero)?)?,
    )?;

    let one = full_like(&q, 1i64.into_pyobject(py)?.into_any())?;
    prims::select(fix, prims::sub(q.clone(), one)?, q)
}

/// `x >> y`: arithmetic for signed integers, logical for unsigned.
fn right_shift<'py>(x: Any<'py>, y: Any<'py>) -> PyResult<Any<'py>> {
    let (x, y) = pair("shift_right", x, y)?;

    match dtype_of(&x)?.starts_with("uint") {
        true => prims::shift_right_logical(x, y),
        false => prims::shift_right_arithmetic(x, y),
    }
}

/// `x ** y`: a float's power (`lax.pow`); an integer's to a non-negative Python int exponent, by multiplications
/// (`lax.integer_pow`).
pub(crate) fn power<'py>(x: &T<'py>, y: Any<'py>) -> PyResult<Any<'py>> {
    let py = x.py();
    let d = dtype(x);

    if y.is_instance_of::<PyInt>() && !y.is_instance_of::<PyBool>() && !is_float(&d) {
        let mut e: i64 = y.extract()?;

        if e >= 0 {
            let mut result = full_like(x.as_any(), 1i64.into_pyobject(py)?.into_any())?;
            let mut base = x.clone().into_any();

            while e != 0 {
                if e & 1 == 1 {
                    result = prims::mul(result, base.clone())?;
                }

                base = prims::mul(base.clone(), base)?;
                e >>= 1;
            }

            return Ok(result);
        }
    }

    if let Ok(t) = y.cast::<TracedTensor>() {
        let yd = dtype(t);

        if is_float(&d) && !is_float(&yd) && yd != "bool" {
            let mut it = broadcast("pow", vec![x.clone(), t.clone()])?
                .into_iter()
                .map(Bound::into_any);
            return prims::pow(it.next().expect("x"), it.next().expect("y"));
        }
    }

    Ok(elementwise("pow", &[x.clone().into_any(), y])?.into_any())
}

/// `x / y` (floats only); a constant or weak divisor is applied as a multiply by its reciprocal.
pub(crate) fn true_div<'py>(x: Any<'py>, y: Any<'py>) -> PyResult<T<'py>> {
    let py = x.py();
    const OP: &str = "true division (/)";

    // A static divisor folds into a multiply by its reciprocal.
    if (y.is_instance_of::<PyInt>() || y.is_instance_of::<PyFloat>())
        && !y.is_instance_of::<PyBool>()
        && !y.eq(0)?
    {
        let reciprocal = 1.0f64.into_pyobject(py)?.into_any().div(&y)?;
        return elementwise("mul", &[require_float(x, OP)?, reciprocal]);
    }

    if let Ok(t) = y.cast::<TracedTensor>() {
        let x_weak = match x.getattr_opt("weak")? {
            Some(w) => w.is_truthy()?,
            None => true,
        };

        if weak(t) && !x_weak {
            let r = true_div(1.0f64.into_pyobject(py)?.into_any(), y.clone())?;
            set_weak(&r, true);
            return elementwise("mul", &[require_float(x, OP)?, r.into_any()]);
        }
    }

    // The result is weak only if every tensor operand is.
    let weak = all_weak(&[x.clone(), y.clone()]);
    let (x, y) = pair("div", x, y)?;
    let out = prims::div(require_float(x, OP)?, y)?.cast_into::<TracedTensor>()?;
    set_weak(&out, weak);
    Ok(out)
}

/// `dim` (a position in `[-ndim, ndim)` or an axis name of `names`) as a nonnegative dimension (`names.axis`).
pub(crate) fn dim(dim: &Any<'_>, ndim: usize, names: &Any<'_>) -> PyResult<usize> {
    dim.py()
        .import("lumen.tensor.names")?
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
        let items = args.get_item(0)?.try_iter()?.collect::<PyResult<Vec<_>>>()?;
        return PyTuple::new(args.py(), items);
    }

    Ok(args.clone())
}

/// `dot_general` of `lhs` and `rhs` accumulated in `accum_dtype`, then cast to `output_dtype` (the operands' or
/// `accum_dtype`) if it differs.
fn dot<'py>(
    lhs: Any<'py>,
    rhs: Any<'py>,
    dimension_numbers: Any<'py>,
    accum: &str,
    output: &str,
) -> PyResult<Any<'py>> {
    let py = lhs.py();
    let (l, r) = (dtype_of(&lhs)?, dtype_of(&rhs)?);

    if output != l && output != r && output != accum {
        return Err(PyValueError::new_err(format!(
            "dot_general: outputs the operands' dtype or accum_dtype ({accum}): got output_dtype {output} for {l}"
        )));
    }

    let out = prims::dot_general(lhs, rhs, dimension_numbers, accum.into_pyobject(py)?.into_any())?;

    match output == accum {
        true => Ok(out),
        false => prims::cast(out, output.into_pyobject(py)?.into_any()),
    }
}

/// `x` with each traced tensor in it (through modules, lists and tuples) replaced by `f(t)`.
pub(crate) fn tree_map<'py>(
    x: &Any<'py>,
    f: &mut dyn FnMut(Any<'py>) -> PyResult<Any<'py>>,
) -> PyResult<Any<'py>> {
    let py = x.py();

    if x.cast::<TracedTensor>().is_ok() {
        return f(x.clone());
    }

    let module = py.import("lumen.nn")?.getattr("Module")?;

    if x.is_instance(&module)? {
        let dataclasses = py.import("dataclasses")?;
        let fields = PyDict::new(py);

        for field in dataclasses.call_method1("fields", (x,))?.try_iter()? {
            let name = field?.getattr("name")?;
            let value = x.getattr(name.cast::<PyString>()?)?;
            fields.set_item(&name, tree_map(&value, f)?)?;
        }

        return dataclasses.call_method("replace", (x,), Some(&fields));
    }

    if x.is_instance_of::<PyList>() || x.is_instance_of::<PyTuple>() {
        let items = x
            .try_iter()?
            .map(|v| tree_map(&v?, f))
            .collect::<PyResult<Vec<_>>>()?;

        return x.get_type().call1((PyList::new(py, items)?,));
    }

    Ok(x.clone())
}

/// The traced tensors in `x`, in `tree_map`'s order.
pub(crate) fn tree_leaves<'py>(x: &Any<'py>) -> PyResult<Vec<Any<'py>>> {
    let mut leaves = Vec::new();

    tree_map(x, &mut |t| {
        leaves.push(t.clone());
        Ok(t)
    })?;

    Ok(leaves)
}

#[pyfunction]
fn _is_float(dtype: &str) -> bool {
    is_float(dtype)
}

#[pyfunction]
fn _accum_dtype(dtype: &str) -> String {
    accum_dtype(dtype).to_string()
}

#[pyfunction]
fn _lift(x: Any<'_>) -> PyResult<Any<'_>> {
    lift(x)
}

#[pyfunction]
fn _require_float<'py>(x: Any<'py>, op: &str) -> PyResult<Any<'py>> {
    require_float(x, op)
}

#[pyfunction]
fn _common_dtype(op: &str, operands: Vec<Any<'_>>) -> PyResult<String> {
    common_dtype(op, &operands)
}

#[pyfunction]
fn _as_tensor<'py>(x: Any<'py>, dtype: &str, op: &str) -> PyResult<T<'py>> {
    as_tensor(x, dtype, op)
}

#[pyfunction]
#[pyo3(signature = (*shapes))]
fn _broadcast_shapes<'py>(py: Python<'py>, shapes: Vec<Vec<usize>>) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, broadcast_shapes(&shapes)?)
}

#[pyfunction]
fn _broadcast_to<'py>(x: T<'py>, shape: Vec<usize>) -> PyResult<T<'py>> {
    broadcast_to(&x, &shape)
}

#[pyfunction]
fn _union<'py>(
    py: Python<'py>,
    op: &str,
    named: Vec<T<'py>>,
) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyTuple>)> {
    let (names, sizes) = union(op, &named)?;
    Ok((PyTuple::new(py, names)?, PyTuple::new(py, sizes)?))
}

#[pyfunction]
#[pyo3(signature = (op, *tensors))]
fn _broadcast<'py>(op: &str, tensors: Vec<T<'py>>) -> PyResult<Vec<T<'py>>> {
    broadcast(op, tensors)
}

#[pyfunction]
#[pyo3(signature = (prim, *operands))]
fn _elementwise<'py>(prim: Any<'py>, operands: Vec<Any<'py>>) -> PyResult<Any<'py>> {
    let name: String = prim.getattr("__name__")?.extract()?;
    let tensors = self::operands(name.trim_start_matches('_'), &operands)?;
    let out = prim.call1(PyTuple::new(prim.py(), tensors)?)?;
    out.setattr("weak", all_weak(&operands))?;
    Ok(out)
}

#[pyfunction(name = "_min")]
fn min_py<'py>(x: Any<'py>, y: Any<'py>) -> PyResult<Any<'py>> {
    min(x, y)
}

#[pyfunction(name = "_le")]
fn le_py<'py>(x: Any<'py>, y: Any<'py>) -> PyResult<Any<'py>> {
    le(x, y)
}

#[pyfunction(name = "_gt")]
fn gt_py<'py>(x: Any<'py>, y: Any<'py>) -> PyResult<Any<'py>> {
    gt(x, y)
}

#[pyfunction(name = "_ge")]
fn ge_py<'py>(x: Any<'py>, y: Any<'py>) -> PyResult<Any<'py>> {
    ge(x, y)
}

#[pyfunction(name = "_ne")]
fn ne_py<'py>(x: Any<'py>, y: Any<'py>) -> PyResult<Any<'py>> {
    ne(x, y)
}

#[pyfunction]
fn _true_div<'py>(x: Any<'py>, y: Any<'py>) -> PyResult<T<'py>> {
    true_div(x, y)
}

#[pyfunction]
#[pyo3(signature = (dim, ndim, names = None))]
fn _dim(dim: Any<'_>, ndim: usize, names: Option<Any<'_>>) -> PyResult<usize> {
    let py = dim.py();
    self::dim(&dim, ndim, &names.unwrap_or_else(|| py.None().into_bound(py)))
}

#[pyfunction]
#[pyo3(signature = (dim, ndim, names = None))]
fn _dims<'py>(dim: Any<'py>, ndim: usize, names: Option<Any<'py>>) -> PyResult<Bound<'py, PyTuple>> {
    let py = dim.py();
    let names = names.unwrap_or_else(|| py.None().into_bound(py));
    PyTuple::new(py, dims(&dim, ndim, &names)?)
}

#[pyfunction]
fn _dot<'py>(
    lhs: Any<'py>,
    rhs: Any<'py>,
    dimension_numbers: Any<'py>,
    accum_dtype: &str,
    output_dtype: &str,
) -> PyResult<Any<'py>> {
    dot(lhs, rhs, dimension_numbers, accum_dtype, output_dtype)
}

#[pyfunction]
fn _with_names<'py>(out: T<'py>, names: Any<'py>, x: Option<T<'py>>) -> PyResult<T<'py>> {
    match x {
        Some(x) => tensor::with_names(out, names, &x),
        None => {
            out.borrow_mut().names = names.unbind();
            Ok(out)
        }
    }
}

#[pyfunction]
fn _renamed<'py>(x: T<'py>, names: Any<'py>) -> PyResult<T<'py>> {
    renamed(&x, names)
}

#[pyfunction]
fn _view_as<'py>(x: T<'py>, names: Any<'py>, placement: Any<'py>, shape: Vec<usize>) -> PyResult<T<'py>> {
    view_as(&x, names, placement, shape)
}

#[pyfunction]
fn _like<'py>(t: Any<'py>, reference: T<'py>, op: &str) -> PyResult<Any<'py>> {
    tensor::like(t, &reference, op)
}

#[pyfunction]
fn _tree_map<'py>(f: Any<'py>, x: Any<'py>) -> PyResult<Any<'py>> {
    tree_map(&x, &mut |t| f.call1((t,)))
}

#[pyfunction]
fn _tree_leaves<'py>(x: Any<'py>) -> PyResult<Vec<Any<'py>>> {
    tree_leaves(&x)
}

#[pyfunction]
fn _random_bits<'py>(py: Python<'py>, shape: Vec<usize>) -> PyResult<Any<'py>> {
    let trace = current(py).ok_or_else(|| {
        PyRuntimeError::new_err(
            "lumen ops run only while tracing, inside a function passed to lumen.compile",
        )
    })?;

    let (graph, rng) = {
        let t = trace.borrow();
        (t.graph.bind(py).clone(), t.rng.bind(py).clone())
    };

    let state_of = |rng: &Bound<'py, PyDict>| -> PyResult<Any<'py>> {
        Ok(rng.get_item("state")?.expect("the random state"))
    };

    if state_of(&rng)?.is_none() {
        let mut state = Vec::new();

        for _ in 0..2 {
            let var = graph.call_method1("input", ("uint64", PyList::empty(py)))?.extract()?;
            state.push(TracedTensor::create(&graph, var, None)?);
        }

        rng.set_item("state", PyList::new(py, state)?)?;
    }

    let offset = rng.get_item("drawn")?.expect("the draw count");
    let drawn: usize = offset.extract()?;
    rng.set_item("drawn", drawn + shape.iter().product::<usize>())?;

    let state = state_of(&rng)?;
    prims::random_bits(
        state.get_item(0)?,
        state.get_item(1)?,
        PyTuple::new(py, &shape)?.into_any(),
        offset,
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_is_float, m)?)?;
    m.add_function(wrap_pyfunction!(_accum_dtype, m)?)?;
    m.add_function(wrap_pyfunction!(_lift, m)?)?;
    m.add_function(wrap_pyfunction!(_require_float, m)?)?;
    m.add_function(wrap_pyfunction!(_common_dtype, m)?)?;
    m.add_function(wrap_pyfunction!(_as_tensor, m)?)?;
    m.add_function(wrap_pyfunction!(_broadcast_shapes, m)?)?;
    m.add_function(wrap_pyfunction!(_broadcast_to, m)?)?;
    m.add_function(wrap_pyfunction!(_union, m)?)?;
    m.add_function(wrap_pyfunction!(_broadcast, m)?)?;
    m.add_function(wrap_pyfunction!(_elementwise, m)?)?;
    m.add_function(wrap_pyfunction!(min_py, m)?)?;
    m.add_function(wrap_pyfunction!(le_py, m)?)?;
    m.add_function(wrap_pyfunction!(gt_py, m)?)?;
    m.add_function(wrap_pyfunction!(ge_py, m)?)?;
    m.add_function(wrap_pyfunction!(ne_py, m)?)?;
    m.add_function(wrap_pyfunction!(_true_div, m)?)?;
    m.add_function(wrap_pyfunction!(_dim, m)?)?;
    m.add_function(wrap_pyfunction!(_dims, m)?)?;
    m.add_function(wrap_pyfunction!(_dot, m)?)?;
    m.add_function(wrap_pyfunction!(_with_names, m)?)?;
    m.add_function(wrap_pyfunction!(_renamed, m)?)?;
    m.add_function(wrap_pyfunction!(_view_as, m)?)?;
    m.add_function(wrap_pyfunction!(_like, m)?)?;
    m.add_function(wrap_pyfunction!(_tree_map, m)?)?;
    m.add_function(wrap_pyfunction!(_tree_leaves, m)?)?;
    m.add_function(wrap_pyfunction!(_random_bits, m)?)?;
    Ok(())
}
