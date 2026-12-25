use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt};

use super::{
    Any, all_weak, binary, broadcast, full, full_like, is_float, operands, require_float, select,
    unary, weak_as,
};
use crate::Scalar;
use crate::graph::tracing::trace::tensor::{self, T, TracedTensor, set_weak, shape};
use crate::graph::{BinaryOp, Primitive, UnaryOp};

/// An elementwise operator of two operands, by the name `lumen.functional` and the operator methods use.
pub(crate) fn apply<'py>(name: &str, x: &T<'py>, y: &T<'py>) -> PyResult<T<'py>> {
    use Primitive::*;

    match name {
        "add" => binary(Add, x, y),
        "sub" => binary(Sub, x, y),
        "mul" => binary(Mul, x, y),
        "div" => binary(Div, x, y),
        "max" => binary(Max, x, y),
        "eq" => binary(Eq, x, y),
        "lt" => binary(Lt, x, y),
        "pow" => binary(Binary(BinaryOp::Pow), x, y),
        "and_" => binary(Binary(BinaryOp::And), x, y),
        "or_" => binary(Binary(BinaryOp::Or), x, y),
        "xor" => binary(Binary(BinaryOp::Xor), x, y),
        "shift_left" => binary(Binary(BinaryOp::ShiftLeft), x, y),
        "_min" => min(x, y),
        "_le" => le(x, y),
        "_gt" => gt(x, y),
        "_ge" => ge(x, y),
        "_ne" => ne(x, y),
        "_floor_mod" => floor_mod(&x.clone().into_any(), &y.clone().into_any()),
        "_floor_div" => floor_div(&x.clone().into_any(), &y.clone().into_any()),
        "_right_shift" => right_shift(&x.clone().into_any(), &y.clone().into_any()),
        _ => unreachable!("an elementwise operator: {name}"),
    }
}

/// Operator `name` on `operands`, of one dtype, broadcast to a common shape: weakly typed if every tensor among them
/// is.
pub(crate) fn elementwise<'py>(name: &str, ops: &[Any<'py>]) -> PyResult<T<'py>> {
    let tensors = operands(name.trim_start_matches('_'), ops)?;
    Ok(weak_as(apply(name, &tensors[0], &tensors[1])?, ops))
}

/// An operator method: `name` on `x` and `other` (swapped if `reflected`), promoted and broadcast; None for a
/// non-operand (Python's NotImplemented).
pub(crate) fn operator<'py>(
    x: &T<'py>,
    other: Any<'py>,
    name: &str,
    reflected: bool,
) -> PyResult<Option<T<'py>>> {
    let other = super::lift(other)?;

    if !super::is_operand(&other) {
        return Ok(None);
    }

    let x = x.clone().into_any();

    let ops = match reflected {
        true => [other, x],
        false => [x, other],
    };

    elementwise(name, &ops).map(Some)
}

/// The two operands of a binary operator, of one dtype and shape.
fn pair<'py>(op: &str, x: &Any<'py>, y: &Any<'py>) -> PyResult<(T<'py>, T<'py>)> {
    let mut it = operands(op, &[x.clone(), y.clone()])?.into_iter();
    Ok((it.next().expect("x"), it.next().expect("y")))
}

/// Elementwise minimum; floats as `-max(-x, -y)` to keep `max`'s NaN handling.
pub(crate) fn min<'py>(x: &T<'py>, y: &T<'py>) -> PyResult<T<'py>> {
    match is_float(&tensor::dtype(x)) {
        true => unary(
            Primitive::Neg,
            &binary(
                Primitive::Max,
                &unary(Primitive::Neg, x)?,
                &unary(Primitive::Neg, y)?,
            )?,
        ),
        false => select(&binary(Primitive::Lt, y, x)?, y, x),
    }
}

/// Elementwise `x <= y`.
pub(crate) fn le<'py>(x: &T<'py>, y: &T<'py>) -> PyResult<T<'py>> {
    let less = binary(Primitive::Lt, x, y)?;
    select(&less, &less, &binary(Primitive::Eq, x, y)?)
}

/// Elementwise `x > y`, traced as `y < x`.
pub(crate) fn gt<'py>(x: &T<'py>, y: &T<'py>) -> PyResult<T<'py>> {
    binary(Primitive::Lt, y, x)
}

/// Elementwise `x >= y`, traced as `y <= x`.
pub(crate) fn ge<'py>(x: &T<'py>, y: &T<'py>) -> PyResult<T<'py>> {
    le(y, x)
}

/// Elementwise `x != y`, as `(x == y) == False`.
pub(crate) fn ne<'py>(x: &T<'py>, y: &T<'py>) -> PyResult<T<'py>> {
    let equal = binary(Primitive::Eq, x, y)?;
    let falses = full(x.py(), &shape(x), Scalar::Bool(false), crate::DType::Bool)?;
    binary(Primitive::Eq, &equal, &falses)
}

/// `x % y` with Python's (and torch's) sign: the divisor's.
pub(crate) fn floor_mod<'py>(x: &Any<'py>, y: &Any<'py>) -> PyResult<T<'py>> {
    let (x, y) = pair("rem", x, y)?;
    let r = binary(Primitive::Binary(BinaryOp::Rem), &x, &y)?;
    let zero = full_like(&r, Scalar::Int(0))?;
    let nonzero = ne(&r, &zero)?;
    let signs = ne(
        &binary(Primitive::Lt, &r, &zero)?,
        &binary(Primitive::Lt, &y, &zero)?,
    )?;
    let fix = binary(Primitive::Binary(BinaryOp::And), &nonzero, &signs)?;
    select(&fix, &binary(Primitive::Add, &r, &y)?, &r)
}

/// `x // y`: the quotient rounded down (`torch.floor_divide`).
pub(crate) fn floor_div<'py>(x: &Any<'py>, y: &Any<'py>) -> PyResult<T<'py>> {
    let (x, y) = pair("div", x, y)?;

    if is_float(&tensor::dtype(&x)) {
        return unary(
            Primitive::Unary(UnaryOp::Floor),
            &binary(Primitive::Div, &x, &y)?,
        );
    }

    let q = binary(Primitive::Div, &x, &y)?;
    let zero = full_like(&q, Scalar::Int(0))?;
    let inexact = ne(&binary(Primitive::Binary(BinaryOp::Rem), &x, &y)?, &zero)?;
    let signs = ne(
        &binary(Primitive::Lt, &x, &zero)?,
        &binary(Primitive::Lt, &y, &zero)?,
    )?;
    let fix = binary(Primitive::Binary(BinaryOp::And), &inexact, &signs)?;
    let one = full_like(&q, Scalar::Int(1))?;
    select(&fix, &binary(Primitive::Sub, &q, &one)?, &q)
}

/// `x >> y`: arithmetic for signed integers, logical for unsigned.
pub(crate) fn right_shift<'py>(x: &Any<'py>, y: &Any<'py>) -> PyResult<T<'py>> {
    let (x, y) = pair("shift_right", x, y)?;

    let op = match tensor::dtype(&x).starts_with("uint") {
        true => BinaryOp::ShiftRightLogical,
        false => BinaryOp::ShiftRightArithmetic,
    };

    binary(Primitive::Binary(op), &x, &y)
}

/// `x ** y`: a float's power (`lax.pow`); an integer's to a non-negative Python int exponent, by multiplications
/// (`lax.integer_pow`).
pub(crate) fn power<'py>(x: &T<'py>, y: Any<'py>) -> PyResult<T<'py>> {
    let d = tensor::dtype(x);

    if y.is_instance_of::<PyInt>() && !y.is_instance_of::<PyBool>() && !is_float(&d) {
        let mut e: i64 = y.extract()?;

        if e >= 0 {
            let mut result = full_like(x, Scalar::Int(1))?;
            let mut base = x.clone();

            while e != 0 {
                if e & 1 == 1 {
                    result = binary(Primitive::Mul, &result, &base)?;
                }

                base = binary(Primitive::Mul, &base, &base)?;
                e >>= 1;
            }

            return Ok(result);
        }
    }

    if let Ok(t) = y.cast::<TracedTensor>() {
        let yd = tensor::dtype(t);

        if is_float(&d) && !is_float(&yd) && yd != "bool" {
            let b = broadcast("pow", vec![x.clone(), t.clone()])?;
            return binary(Primitive::Binary(BinaryOp::Pow), &b[0], &b[1]);
        }
    }

    elementwise("pow", &[x.clone().into_any(), y])
}

/// `x / y` (floats only); a constant or weak divisor is applied as a multiply by its reciprocal.
pub(crate) fn true_div<'py>(x: Any<'py>, y: Any<'py>) -> PyResult<T<'py>> {
    let py = x.py();
    const OP: &str = "true division (/)";
    let float_of = |x: &Any<'py>| -> PyResult<()> {
        require_float(&x.getattr("dtype")?.extract::<String>()?, OP)
    };

    // A static divisor folds into a multiply by its reciprocal.
    if (y.is_instance_of::<PyInt>() || y.is_instance_of::<PyFloat>())
        && !y.is_instance_of::<PyBool>()
        && !y.eq(0)?
    {
        float_of(&x)?;
        let reciprocal = 1.0f64.into_pyobject(py)?.into_any().div(&y)?;
        return elementwise("mul", &[x, reciprocal]);
    }

    if let Ok(t) = y.cast::<TracedTensor>() {
        let x_weak = match x.getattr_opt("weak")? {
            Some(w) => w.is_truthy()?,
            None => true,
        };

        if t.borrow().weak && !x_weak {
            let r = true_div(1.0f64.into_pyobject(py)?.into_any(), y.clone())?;
            set_weak(&r, true);
            float_of(&x)?;
            return elementwise("mul", &[x, r.into_any()]);
        }
    }

    // The result is weak only if every tensor operand is.
    let weak = all_weak(&[x.clone(), y.clone()]);
    let (x, y) = pair("div", &x, &y)?;
    require_float(&tensor::dtype(&x), OP)?;
    let out = binary(Primitive::Div, &x, &y)?;
    set_weak(&out, weak);
    Ok(out)
}
