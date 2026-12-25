use pyo3::prelude::*;

use super::{
    Kind, broadcast_in_dim, dot, entry, free, full, recorded, replaced, reshape, to, transpose,
    value, where_,
};
use crate::DType;
use crate::graph::Primitive;
use crate::graph::Var;
use crate::graph::ir::python::PyGraph;
use crate::graph::tracing::trace::current_graph;
use crate::graph::tracing::trace::rules::{self as r, Any};
use crate::graph::tracing::trace::tensor::{T, shape, var_of};
use crate::graph_compiler::passes::attention::{Score, traced};

/// An attention the compiler matches, `o = softmax(chain(q' k'^T)) v'` over the dots' batch dimensions, with what
/// its backward reads.
pub(crate) struct Attention {
    /// The scores dot's contracting and batch dimensions, `(lhs, rhs)` each, and its accumulation dtype.
    contracting: (Vec<usize>, Vec<usize>),
    batch: (Vec<usize>, Vec<usize>),
    accum: DType,
    /// The output dot's rhs (`v`) contracting and batch dimensions.
    v_contracting: Vec<usize>,
    v_batch: Vec<usize>,
    /// The ops between the scores dot and the softmax: rounds and scales.
    chain: Vec<Score>,
    /// The causal mask's offset, if masked.
    causal: Option<i64>,
    /// The dropout mask and the kept probabilities' scale, if dropped.
    dropout: Option<(Var, f64)>,
    q: Var,
    k: Var,
    v: Var,
    o: Var,
    /// Each query's log-sum-exp, `max + log(sum)`.
    lse: Var,
}

/// `tape` with each attention whose nodes it recorded replaced by one node of `q`, `k` and `v` where its output was;
/// its log-sum-exp (from the softmax's own max and sum) is added to the graph for its backward.
pub(super) fn substitute(tape: Vec<Any<'_>>) -> PyResult<Vec<Any<'_>>> {
    let Some(py) = tape.first().map(|e| e.py()) else {
        return Ok(tape);
    };

    if !crate::graph_compiler::config::config().flash_attention {
        return Ok(tape);
    }

    let graph = current_graph(py)?;

    let found = {
        let g = graph.cast::<PyGraph>()?.borrow();
        let nodes = g.inner.nodes();

        traced(&g.inner)
            .into_iter()
            .map(|(a, out, members)| {
                let (d1, d2) = (&nodes[a.dot1], &nodes[a.dot2]);
                (
                    a,
                    out,
                    members,
                    d1.primitive.clone(),
                    d2.primitive.clone(),
                    d1.inputs.clone(),
                    d2.inputs[1],
                )
            })
            .collect::<Vec<_>>()
    };

    let mut tape = tape;

    for (a, out, members, dot1, dot2, qk, v) in found {
        if !recorded(&tape, &members)? {
            continue;
        }

        let Primitive::DotGeneral {
            lhs_contracting,
            rhs_contracting,
            lhs_batch,
            rhs_batch,
            accum_dtype,
            ..
        } = dot1
        else {
            unreachable!("the scores dot")
        };

        let Primitive::DotGeneral {
            rhs_contracting: v_contracting,
            rhs_batch: v_batch,
            ..
        } = dot2
        else {
            unreachable!("the output dot")
        };

        let o = value(py, out)?;
        let (mut mx, mut total) = (value(py, a.max)?, value(py, a.sum)?);

        // The softmax's max and sum drop the reduced key axis; restore it so they broadcast against `o`.
        if shape(&mx).len() < shape(&o).len() {
            let mut kept = shape(&mx);
            kept.push(1);
            mx = reshape(&mx, &kept)?;
            total = reshape(&total, &kept)?;
        }

        let lse = r::binary(Primitive::Add, &mx, &r::unary(Primitive::Log, &total)?)?;

        let fused = Attention {
            contracting: (lhs_contracting, rhs_contracting),
            batch: (lhs_batch, rhs_batch),
            accum: accum_dtype,
            v_contracting,
            v_batch,
            chain: a.scores.clone(),
            causal: a.causal,
            dropout: a.dropout.as_ref().map(|d| (d.mask, d.scale)),
            q: qk[0],
            k: qk[1],
            v,
            o: out,
            lse: var_of(&lse)?,
        };

        let node = entry(
            py,
            &[qk[0], qk[1], v],
            Kind::Attention(Box::new(fused)),
            &[out],
        )?;
        tape = replaced(tape, &members, out, &node)?;
    }

    Ok(tape)
}

impl Attention {
    /// The gradients of `q`, `k` and `v` from `o`'s, `g0`: the probabilities recomputed from the saved log-sum-exp
    /// (FlashAttention-2's backward).
    pub(super) fn backward<'py>(&self, g0: &T<'py>) -> PyResult<Vec<Option<T<'py>>>> {
        let py = g0.py();
        let (q, k, v, o) = (
            value(py, self.q)?,
            value(py, self.k)?,
            value(py, self.v)?,
            value(py, self.o)?,
        );
        let (lc1, rc1) = (&self.contracting.0[..], &self.contracting.1[..]);
        let (lb1, rb1) = (&self.batch.0[..], &self.batch.1[..]);
        let (rc2, rb2) = (&self.v_contracting[..], &self.v_batch[..]);
        let (nb, accum, dtype) = (lb1.len(), self.accum, r::dtype_of(&q)?);
        let (qs, ks, vs, os) = (shape(&q), shape(&k), shape(&v), shape(&o));

        // Free (non-batch, non-contracted) dimension of each operand: query rows, key rows, value columns.
        let qf = free(qs.len(), &[lb1, lc1])[0];
        let kf = free(ks.len(), &[rb1, rc1])[0];
        let vf = free(vs.len(), &[rb2, rc2])[0];
        let (batch, sq, sk) = (os[..nb].to_vec(), os[nb], ks[kf]);
        let every: Vec<usize> = (0..nb).collect();
        let with = |tail: [usize; 2]| [batch.clone(), tail.to_vec()].concat();

        // Scores are computed transposed as `[batch..., sk, sq]` and replay the forward's scale/round chain.
        let mut st = dot(&k, &q, (rc1, lc1), (rb1, lb1), accum)?;
        let mut scale = 1.0;

        for step in &self.chain {
            match *step {
                Score::Round(t) => st = to(&st, t)?,
                Score::Mul(c, t) => {
                    let factor = full(py, &shape(&st), c, t)?;
                    st = r::binary(Primitive::Mul, &st, &factor)?;
                    scale *= c;
                }
            }
        }

        if let Some(causal) = self.causal {
            let iota = |dimension| {
                let p = Primitive::Iota {
                    dtype: DType::I64,
                    shape: shape(&st),
                    dimension,
                };

                r::emit(py, p, &[])
            };

            let (keys, queries) = (iota(nb)?, iota(nb + 1)?);
            let shifted =
                r::operator(&queries, causal.into_pyobject(py)?.into_any(), "add", false)?;
            let visible = r::elementwise(
                "_le",
                &[keys.into_any(), shifted.expect("an operand").into_any()],
            )?;
            st = where_(
                &visible,
                st.into_any(),
                f64::NEG_INFINITY.into_pyobject(py)?.into_any(),
            )?;
        }

        let per_query: Vec<usize> = (0..nb + 2).collect();
        let lse = broadcast_in_dim(
            &reshape(&value(py, self.lse)?, &with([1, sq]))?,
            &with([sk, sq]),
            &per_query,
        )?;
        let pt = r::unary(Primitive::Exp, &r::binary(Primitive::Sub, &st, &lse)?)?;
        let g = to(g0, dtype)?;
        let rows: Vec<usize> = (0..nb + 1).collect();

        // `d = rowsum(do * o)`, the softmax backward's per-query correction term.
        let d = dot(g0, &o, (&[nb + 1], &[nb + 1]), (&rows, &rows), accum)?;
        let d = broadcast_in_dim(&reshape(&d, &with([1, sq]))?, &with([sk, sq]), &per_query)?;
        let mut dpt = dot(&v, &g, (&[vf], &[nb + 1]), (rb2, &every), accum)?;

        let dropped = match self.dropout {
            Some((mask, keep)) => {
                let swap: Vec<usize> = (0..nb).chain([nb + 1, nb]).collect();
                let dropped = transpose(&value(py, mask)?, &swap)?;
                dpt = self.dropped(&dropped, dpt, keep)?;
                Some((dropped, keep))
            }
            None => None,
        };

        let correction = r::binary(Primitive::Mul, &pt, &r::binary(Primitive::Sub, &dpt, &d)?)?;
        let ds = r::binary(
            Primitive::Mul,
            &correction,
            &full(py, &shape(&pt), scale, accum)?,
        )?;

        let pt = match &dropped {
            Some((dropped, keep)) => self.dropped(dropped, pt, *keep)?,
            None => pt,
        };

        let (ds, pt) = (to(&ds, dtype)?, to(&pt, dtype)?);
        let dv = dot(&pt, &g, (&[nb + 1], &[nb]), (&every, &every), accum)?;
        let dk = dot(&ds, &q, (&[nb + 1], &[qf]), (&every, lb1), accum)?;
        let dq = dot(&ds, &k, (&[nb], &[kf]), (&every, rb1), accum)?;

        Ok(vec![
            Some(operand(&dq, &q, lb1, qf, lc1[0])?),
            Some(operand(&dk, &k, rb1, kf, rc1[0])?),
            Some(operand(&dv, &v, rb2, rc2[0], vf)?),
        ])
    }

    /// `t` with the dropped probabilities zeroed and the kept ones scaled by `keep`.
    fn dropped<'py>(&self, dropped: &T<'py>, t: T<'py>, keep: f64) -> PyResult<T<'py>> {
        let py = t.py();
        let kept =
            r::operator(&t, keep.into_pyobject(py)?.into_any(), "mul", false)?.expect("an operand");
        where_(
            dropped,
            0.0f64.into_pyobject(py)?.into_any(),
            kept.into_any(),
        )
    }
}

/// `grad`, `[batch..., row, col]`, permuted into `x`'s layout and cast to its dtype.
fn operand<'py>(
    grad: &T<'py>,
    x: &T<'py>,
    batch: &[usize],
    row: usize,
    col: usize,
) -> PyResult<T<'py>> {
    let nb = batch.len();
    let mut order = vec![0; shape(x).len()];

    for (i, &d) in batch.iter().enumerate() {
        order[d] = i;
    }

    order[row] = nb;
    order[col] = nb + 1;

    let grad = match order.iter().enumerate().all(|(i, &d)| i == d) {
        true => grad.clone(),
        false => transpose(grad, &order)?,
    };

    to(&grad, r::dtype_of(x)?)
}
