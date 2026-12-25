use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::{recorded, replaced, reshape, to, value};
use crate::graph::ir::python::PyGraph;
use crate::graph::tracing::trace::current_graph;
use crate::graph::tracing::trace::rules::{self as r, Any};
use crate::graph::tracing::trace::tensor::{shape, var_of};
use crate::tensor::python::parse_dtype;

/// Name of a `Function` call's entry on a tape.
const FUNCTION: &str = "autograd.Function";

/// `tape` with each RMS norm written out as primitives (as the compiler matches them, with the weight multiplying its
/// rows if any) whose nodes it recorded replaced by one node of its operand and weight: `F.rms_norm`'s (`_RMSNorm`),
/// differentiated from each row's `1 / rms` (the forward's own `rsqrt`, or its `rms` the backward inverts).
pub(super) fn substitute(tape: Vec<Any<'_>>) -> PyResult<Vec<Any<'_>>> {
    let Some(py) = tape.first().map(|e| e.py()) else {
        return Ok(tape);
    };

    let function = py.import("lumen.autograd.function")?;
    let norm = py
        .import("lumen.functional.functions")?
        .getattr("_RMSNorm")?;
    let graph = current_graph(py)?;
    let found = crate::graph_compiler::passes::rms_norm::rms_norms(
        &graph.cast::<PyGraph>()?.borrow().inner,
    );
    let mut tape = tape;

    for m in found {
        if !recorded(&tape, &m.members)? {
            continue;
        }

        let (x, out, rms) = (value(py, m.x)?, value(py, m.out)?, value(py, m.rms)?);
        let weight = m.weight.map(|w| value(py, w)).transpose()?;

        // Each row's value as `[..., 1]`, broadcasting against the rows, in the backward's accumulation dtype.
        let mut rows = shape(&out);
        *rows.last_mut().expect("a row axis") = 1;
        let accum = parse_dtype(r::accum_dtype(&x.borrow().dtype.clone()))?;
        let saved = to(&reshape(&rms, &rows)?, accum)?;

        // An `rms` (not its inverse) is inverted by the backward, in its own kernel.
        let ctx = function.getattr("FunctionCtx")?.call0()?;
        ctx.setattr("reciprocal", !m.inverse)?;
        ctx.call_method1("save_for_backward", (&x, &weight, &saved))?;

        let operands: Vec<Any<'_>> = [Some(x.into_any()), weight.map(Bound::into_any)]
            .into_iter()
            .flatten()
            .collect();
        let entries = PyList::new(py, operands.iter().enumerate().collect::<Vec<_>>())?;
        let vars = operands
            .iter()
            .map(|t| t.getattr("var"))
            .collect::<PyResult<Vec<_>>>()?;

        let params = PyDict::new(py);
        params.set_item("function", &norm)?;
        params.set_item("ctx", ctx)?;
        params.set_item("entries", entries)?;
        params.set_item("nargs", 3)?;

        let out_var = var_of(&out)?;
        let node = (
            FUNCTION,
            PyList::new(py, vars)?,
            params,
            PyTuple::new(py, [out_var])?,
        )
            .into_pyobject(py)?
            .into_any();
        tape = replaced(tape, &m.members, out_var, &node)?;
    }

    Ok(tape)
}
