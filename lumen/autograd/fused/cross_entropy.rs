use std::collections::{HashMap, HashSet};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PySlice, PyTuple};

use super::{Kind, dot, entry, full, out_of, to, value};
use crate::DType;
use crate::graph::tracing::prims;
use crate::graph::tracing::trace::rules::{self as r, Any};
use crate::graph::tracing::trace::tensor::{T, shape};
use crate::graph::{Primitive, Var};
use crate::tensor::python::parse_dtype;

/// Name of a `Function` call's entry on a tape.
const FUNCTION: &str = "autograd.Function";

/// `cross_entropy(h @ w', target)`, differentiated a chunk of rows at a time from each row's log-sum-exp, the logits
/// recomputed.
pub(crate) struct LinearCrossEntropy {
    h: Var,
    w: Var,
    target: Var,
    lse: Var,
    /// Chunks of rows to differentiate in; 0 for one chunk of every row.
    chunks: usize,
    /// Mask of the rows that count, when some are ignored.
    kept: Option<Var>,
    /// Whether the logits are `h @ w` (else `h @ w.T`).
    transposed: bool,
}

/// Whether a cotangent of a node reading the losses at positions `at` reads them again: false only for the
/// primitives the losses pass through linearly, whose own operands' cotangents read neither them nor the
/// node's result.
fn linear(name: &str, at: &[usize]) -> bool {
    match name {
        "add"
        | "sub"
        | "neg"
        | "reduce_sum"
        | "reshape"
        | "broadcast_in_dim"
        | "transpose"
        | "swap_pairs"
        | "slice"
        | "concatenate"
        | "cast"
        | "dynamic_update_slice" => true,
        // A product is linear in one operand only while the other is none of the losses'.
        "mul" => at.len() == 1,
        // A quotient only in its numerator.
        "div" => at == [0],
        // A choice only in the branches it picks between, never in the predicate it reads.
        "select" => !at.contains(&0),
        _ => false,
    }
}

/// Whether the cotangent of `out` reads `out` itself: true unless every entry of `tape` it reaches is linear
/// in it. Then no chunk's cotangent is known until every chunk's loss is, so the chunks recompute logits a
/// forward has already computed, and keeping the losses whole costs one pass instead of two.
fn cotangent_reads(tape: &[Any<'_>], out: Var) -> PyResult<bool> {
    let mut losses = HashSet::from([out]);

    for e in tape {
        let inputs: Vec<Var> = e.get_item(1)?.extract()?;
        let at: Vec<usize> = (0..inputs.len())
            .filter(|&i| losses.contains(&inputs[i]))
            .collect();

        if at.is_empty() {
            continue;
        }

        // A node of several outputs, a Function and a Fused node are all read as reading them.
        let (Some(v), Ok(name)) = (out_of(e)?, e.get_item(0)?.extract::<String>()) else {
            return Ok(true);
        };

        if !linear(&name, &at) {
            return Ok(true);
        }

        losses.insert(v);
    }

    Ok(false)
}

/// `tape` with each cross entropy of a dot's logits nothing else reads replaced by one node of the dot's operands and
/// the classes (where the cross entropy was), the dot dropped.
pub(super) fn substitute(tape: Vec<Any<'_>>) -> PyResult<Vec<Any<'_>>> {
    let Some(py) = tape.first().map(|e| e.py()) else {
        return Ok(tape);
    };

    let configured = crate::graph_compiler::config::config().fused_linear_cross_entropy_num_chunks;

    let cross_entropy = py
        .import("lumen.functional.cross_entropy.logits")?
        .getattr("_CrossEntropy")?;

    // Tape index of each single-output node, and which tape entries read each var.
    let mut at = HashMap::new();
    let mut readers: HashMap<Var, HashSet<usize>> = HashMap::new();

    for (k, e) in tape.iter().enumerate() {
        if let Some(v) = out_of(e)? {
            at.insert(v, k);
        }

        for v in e.get_item(1)?.extract::<Vec<Var>>()? {
            readers.entry(v).or_default().insert(k);
        }
    }

    let mut replaced: HashMap<usize, Option<Any<'_>>> = HashMap::new();

    for (k, e) in tape.iter().enumerate() {
        let params = e.get_item(2)?;
        let name: String = e.get_item(0)?.extract()?;

        if name != FUNCTION || !params.get_item("function")?.is(&cross_entropy) {
            continue;
        }

        let inputs: Vec<Var> = e.get_item(1)?.extract()?;
        let Some(&d) = at.get(&inputs[0]) else {
            continue;
        };
        let dot_entry = &tape[d];
        let only = readers
            .get(&inputs[0])
            .is_some_and(|r| r.len() == 1 && r.contains(&k));

        if dot_entry.get_item(0)?.extract::<String>()? != "dot_general" || !only {
            continue;
        }

        let p = dot_entry.get_item(2)?;
        let operands: Vec<Var> = dot_entry.get_item(1)?.extract()?;
        let (h, w) = (value(py, operands[0])?, value(py, operands[1])?);
        let rhs: Vec<usize> = p.get_item("rhs_contracting")?.extract()?;

        // Only plain 2-D `h @ w` or `h @ w.T` with float32 logits is fused.
        let fits = shape(&h).len() == 2
            && shape(&w).len() == 2
            && h.borrow().dtype == w.borrow().dtype
            && !p.get_item("lhs_batch")?.is_truthy()?
            && p.get_item("lhs_contracting")?.extract::<Vec<usize>>()? == [1]
            && (rhs == [0] || rhs == [1])
            && p.get_item("accum_dtype")?.extract::<String>()? == "float32";

        if !fits {
            continue;
        }

        let ctx = params.get_item("ctx")?;

        // The mask of a cross entropy with ignored rows, which the chunks below scale the cotangent by.
        let kept: Option<Var> = match ctx
            .getattr("saved_named_tensors")
            .and_then(|named| named.get_item("kept"))
        {
            Ok(mask) if !mask.is_none() => Some(mask.getattr("var")?.extract()?),
            _ => None,
        };

        let saved = ctx.getattr("saved_tensors")?;
        let (target, lse): (Var, Var) = (
            saved.get_item(1)?.getattr("var")?.extract()?,
            saved.get_item(2)?.getattr("var")?.extract()?,
        );

        let outputs: Vec<Var> = e.get_item(3)?.extract()?;

        // Chunks whose cotangent reads their own losses would recompute logits the forward has already
        // computed, so keep the losses whole instead: one chunk of every row, as an unfused program runs.
        let mut whole = false;
        for &v in &outputs {
            whole |= cotangent_reads(&tape, v)?;
        }

        let fused = LinearCrossEntropy {
            h: operands[0],
            w: operands[1],
            target,
            lse,
            chunks: if whole { 1 } else { configured },
            kept,
            transposed: rhs == [0],
        };

        let mut inputs = vec![operands[0], operands[1], target];

        inputs.extend(kept);

        let node = entry(py, &inputs, Kind::CrossEntropy(fused), &outputs)?;
        replaced.insert(k, Some(node));
        replaced.insert(d, None);
    }

    Ok(tape
        .into_iter()
        .enumerate()
        .filter_map(|(k, e)| match replaced.remove(&k) {
            Some(node) => node,
            None => Some(e),
        })
        .collect())
}

/// `x @ y` of 2-D operands accumulated in `accum`, cast to `output` (`F.matmul`'s).
fn matmul<'py>(x: &T<'py>, y: &T<'py>, accum: DType, output: DType) -> PyResult<T<'py>> {
    r::common_dtype("matmul", &[x.clone().into_any(), y.clone().into_any()])?;
    let (xd, yd) = (r::dtype_of(x)?, r::dtype_of(y)?);

    if output != xd && output != yd && output != accum {
        return Err(PyValueError::new_err(format!(
            "dot_general: outputs the operands' dtype or accum_dtype ({accum:?}): got output_dtype {output:?} for {xd:?}"
        )));
    }

    to(&dot(x, y, (&[1], &[0]), (&[], &[]), accum)?, output)
}

/// `x`'s transpose (`Tensor.t`, a view).
fn t<'py>(x: &T<'py>) -> PyResult<T<'py>> {
    let py = x.py();
    r::transpose(
        x,
        &0i64.into_pyobject(py)?.into_any(),
        &(-1i64).into_pyobject(py)?.into_any(),
    )
}

/// `x` as a column, `[n, 1]` (a view when it can be).
fn column<'py>(x: &T<'py>) -> PyResult<T<'py>> {
    r::reshape(x, vec![-1, 1])
}

/// `a op b` of traced operands, promoted and broadcast.
fn op<'py>(a: &T<'py>, b: &T<'py>, name: &str) -> PyResult<T<'py>> {
    Ok(r::operator(a, b.clone().into_any(), name, false)?.expect("a traced operand"))
}

impl LinearCrossEntropy {
    /// The gradients of `h` and `w` (none for `target`) from the per-row loss gradient `g`, one chunk of rows of
    /// logits at a time.
    pub(super) fn backward<'py>(&self, g: &T<'py>) -> PyResult<Vec<Option<T<'py>>>> {
        let py = g.py();
        let (h, w, target, lse) = (
            value(py, self.h)?,
            value(py, self.w)?,
            value(py, self.target)?,
            value(py, self.lse)?,
        );
        let f32 = DType::F32;
        let (hd, wd) = (r::dtype_of(&h)?, r::dtype_of(&w)?);

        // An ignored row's loss is zero whatever its logits are, so zero its cotangent: every gradient
        // below is a product with it, and the chunks need no mask of their own.
        let g = &match self.kept {
            Some(kept) => op(g, &r::cast(&value(py, kept)?, r::dtype_of(g)?)?, "mul")?,
            None => g.clone(),
        };

        let wt = match self.transposed {
            true => w.clone(),
            false => t(&w)?,
        };

        let (b, d, v) = (shape(&h)[0], shape(&h)[1], shape(&wt)[1]);
        let mut dh = full(py, &[b, d], 0.0, hd)?;
        let mut dw: Option<T<'py>> = None;

        // Rows a chunk takes: the rows split into `chunks` of them, at least one.
        let chunk = match self.chunks {
            0 => b.max(1),
            chunks => b.div_ceil(chunks).max(1),
        };

        for start in (0..b).step_by(chunk) {
            let rows =
                PySlice::new(py, start as isize, (start + chunk).min(b) as isize, 1).into_any();
            let hc = r::index(&h, rows.clone())?;

            // Softmax minus one-hot, scaled by the incoming per-row gradient.
            let x = matmul(&hc, &wt, f32, f32)?;
            let shifted = op(&x, &column(&r::index(&lse, rows.clone())?)?, "sub")?;
            let p = r::unary(Primitive::Exp, &shifted)?;
            let hot = one_hot(&r::index(&target, rows.clone())?, v)?;
            let scaled = op(&op(&p, &hot, "sub")?, &column(&r::index(g, rows)?)?, "mul")?;
            let ds = to(&scaled, hd)?;

            let update = matmul(&ds, &t(&wt)?, f32, hd)?;
            let starts = PyTuple::new(py, [start, 0])?.into_any();
            dh = prims::dynamic_update_slice(dh.into_any(), update.into_any(), starts)?
                .cast_into()?;

            let part = matmul(&t(&ds)?, &hc, f32, f32)?;

            dw = Some(match dw {
                None => part,
                Some(dw) => op(&dw, &part, "add")?,
            });
        }

        let dw = dw.expect("a chunk");

        let dw = match self.transposed {
            true => t(&dw)?,
            false => dw,
        };

        let grads = vec![Some(dh), Some(to(&dw, wd)?), None];

        // None for the classes, and none for the mask when the node reads one.
        Ok(match self.kept {
            Some(_) => [grads, vec![None]].concat(),
            None => grads,
        })
    }
}

/// `target`'s classes of `n` as float32 rows of zeros and a one.
fn one_hot<'py>(target: &T<'py>, n: usize) -> PyResult<T<'py>> {
    let py = target.py();
    let mut column = shape(target).iter().map(|&s| s as i64).collect::<Vec<_>>();
    column.push(1);
    let column = r::reshape(target, column)?;

    let classes = Primitive::Iota {
        dtype: parse_dtype(&target.borrow().dtype)?,
        shape: vec![n],
        dimension: 0,
    };

    let classes = r::emit(py, classes, &[])?;
    let hit = r::elementwise("eq", &[column.into_any(), classes.into_any()])?;
    r::cast(&hit, DType::F32)
}
