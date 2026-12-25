use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::{Kind, entry, free, value};
use crate::graph::ir::python::PyGraph;
use crate::graph::tracing::trace::current_graph;
use crate::graph::tracing::trace::rules::{self as r, Any};
use crate::graph::tracing::trace::tensor::{T, shape, var_of};
use crate::graph::{Primitive, Var};

/// Dots `x @ w_i` sharing their lhs, differentiated as the one dot `x @ [w_1 | ...]` they run as.
pub(crate) struct MergedDot {
    /// The dots' params, as the tape recorded them.
    params: Py<PyDict>,
    x: Var,
    ws: Vec<Var>,
}

/// The dots' contracting and batch dimensions of the rhs.
fn rhs_dims(params: &Bound<'_, PyDict>) -> PyResult<(Vec<usize>, Vec<usize>)> {
    let get =
        |k: &str| -> PyResult<Vec<usize>> { params.get_item(k)?.expect("a dot param").extract() };
    Ok((get("rhs_contracting")?, get("rhs_batch")?))
}

/// `tape` with each group of dots sharing their lhs, their rhs distinct float weights among `leaves` alike but in
/// their one free dimension, replaced by one node (where the first was).
pub(super) fn substitute<'py>(tape: Vec<Any<'py>>, leaves: &[Any<'py>]) -> PyResult<Vec<Any<'py>>> {
    let Some(py) = tape.first().map(|e| e.py()) else {
        return Ok(tape);
    };

    if !crate::graph_compiler::config::config().merge_dots {
        return Ok(tape);
    }

    let graph = current_graph(py)?;
    let mut weights = Vec::new();

    for t in leaves {
        if !t.getattr("weak")?.is_truthy()? {
            weights.push(t.getattr("var")?.extract::<Var>()?);
        }
    }

    let mut tape = tape;

    // Each pass merges one group and starts again, so the tape's indices stay valid.
    loop {
        // Groups by lhs, dot params, weight dtype and weight shape with the free dimension wildcarded, in order.
        let groups = PyDict::new(py);

        for (k, e) in tape.iter().enumerate() {
            let inputs: Vec<Var> = e.get_item(1)?.extract()?;

            if e.get_item(0)?.extract::<String>()? != "dot_general"
                || !weights.contains(&inputs[1])
                || inputs[0] == inputs[1]
            {
                continue;
            }

            let params = e.get_item(2)?.cast_into::<PyDict>()?;
            let (rc, rb) = rhs_dims(&params)?;
            let (dtype, shape): (String, Vec<usize>) =
                graph.call_method1("type_of", (inputs[1],))?.extract()?;
            let free = free(shape.len(), &[&rc, &rb]);

            if free.len() != 1 {
                continue;
            }

            let rest: Vec<Option<usize>> = shape
                .iter()
                .enumerate()
                .map(|(d, &n)| (d != free[0]).then_some(n))
                .collect();
            let items = params.items();
            items.sort()?;
            let key = (inputs[0], items.to_tuple(), dtype, PyTuple::new(py, rest)?);
            groups
                .call_method1("setdefault", (key, PyList::empty(py)))?
                .call_method1("append", (k,))?;
        }

        let mut merged = None;

        for ks in groups.values().iter() {
            let ks: Vec<usize> = ks.extract()?;
            let weight =
                |k: usize| -> PyResult<Var> { tape[k].get_item(1)?.get_item(1)?.extract() };

            // Keep only the first dot of each distinct weight.
            let mut kept: Vec<usize> = Vec::new();
            let mut seen = Vec::new();

            for k in ks {
                let w = weight(k)?;

                if !seen.contains(&w) {
                    seen.push(w);
                    kept.push(k);
                }
            }

            if kept.len() >= 2 {
                merged = Some(kept);
                break;
            }
        }

        let Some(ks) = merged else {
            return Ok(tape);
        };

        let first = &tape[ks[0]];
        let x: Var = first.get_item(1)?.get_item(0)?.extract()?;
        let ws = ks
            .iter()
            .map(|&k| tape[k].get_item(1)?.get_item(1)?.extract())
            .collect::<PyResult<Vec<Var>>>()?;
        let outputs = ks
            .iter()
            .map(|&k| tape[k].get_item(3)?.extract())
            .collect::<PyResult<Vec<Var>>>()?;

        let fused = MergedDot {
            params: first.get_item(2)?.cast_into::<PyDict>()?.unbind(),
            x,
            ws: ws.clone(),
        };

        let inputs: Vec<Var> = [x].into_iter().chain(ws).collect();
        let node = entry(py, &inputs, Kind::Dots(fused), &outputs)?;

        tape = tape
            .into_iter()
            .enumerate()
            .filter_map(|(i, e)| match (i == ks[0], ks[1..].contains(&i)) {
                (true, _) => Some(node.clone()),
                (_, true) => None,
                _ => Some(e),
            })
            .collect();
    }
}

impl MergedDot {
    /// The gradients of `x` and each `w_i` from the dots' cotangents `grads`, from one transposed dot over the
    /// concatenated weights.
    pub(super) fn backward<'py>(&self, grads: &[T<'py>]) -> PyResult<Vec<Option<T<'py>>>> {
        let py = grads[0].py();
        let params = self.params.bind(py);
        let (rc, rb) = rhs_dims(params)?;
        let x = value(py, self.x)?;
        let ws = self
            .ws
            .iter()
            .map(|&w| value(py, w))
            .collect::<PyResult<Vec<_>>>()?;
        let dim = free(shape(&ws[0]).len(), &[&rc, &rb])[0];

        let concatenate = |ts: &[&T<'py>], dimension: usize| {
            r::emit(
                py,
                Primitive::Concatenate {
                    dimension,
                    in_place: false,
                },
                ts,
            )
        };
        let w = concatenate(&ws.iter().collect::<Vec<_>>(), dim)?;
        let w_dtype = w.borrow().dtype.clone();
        let graph: Py<PyGraph> = current_graph(py)?.cast_into::<PyGraph>()?.unbind();

        // Each dot's cotangent in the weights' dtype, so the concatenation is not cast back down.
        let mut narrowed = Vec::new();

        for g in grads {
            let var =
                crate::autograd::python::narrowed(py, graph.clone_ref(py), var_of(g)?, &w_dtype)?;
            narrowed.push(value(py, var)?);
        }

        let g = concatenate(
            &narrowed.iter().collect::<Vec<_>>(),
            shape(&grads[0]).len() - 1,
        )?;
        let transpose = |lhs| {
            crate::autograd::python::dot_general_transpose(
                py,
                graph.clone_ref(py),
                var_of(&g)?,
                var_of(&x)?,
                var_of(&w)?,
                lhs,
                params,
            )
        };
        let dx = value(py, transpose(true)?)?;
        let dw = value(py, transpose(false)?)?;
        let mut out = vec![Some(dx)];
        let mut start = 0;

        // Split the merged weight gradient back into each weight's slice.
        for wi in &ws {
            let (mut starts, mut limits) = (vec![0; shape(&dw).len()], shape(&dw));
            starts[dim] = start;
            limits[dim] = start + shape(wi)[dim];

            let p = Primitive::Slice {
                start_indices: starts,
                limit_indices: limits,
                view: false,
            };

            out.push(Some(r::unary(p, &dw)?));
            start += shape(wi)[dim];
        }

        Ok(out)
    }
}
