"""Rewrites matched attention subgraphs into one node with a flash-attention style backward."""

from lumen.autograd.core import _value
from lumen.autograd.function import _FUNCTION, Function, FunctionCtx
from lumen.config._C import config
from lumen.graph.tracing import prims, tracer
from lumen.graph_compiler._C import attentions


__all__ = ["substitute"]


def substitute(tape):
    """``tape`` with each attention whose nodes it recorded replaced by one
    node, an ``_Attention`` of the dots' operands: its output the second
    dot's (or its cast to the operands' dtype), its log-sum-exp
    (``max + log(sum)``, from the softmax's own max and sum) added to the
    graph for its backward."""
    if not config.compiler.flash_attention:
        return tape
    graph = tracer.current_graph()
    for m in attentions(graph):
        # Map each recorded output var to its tape index; tuple outputs belong to multi-output nodes.
        at = {entry[3]: k for k, entry in enumerate(tape) if not isinstance(entry[3], tuple)}
        if not all(v in at for v in m["members"]):
            continue
        members = set(m["members"])
        ctx = FunctionCtx()
        ctx.dot1, ctx.dot2 = tape[at[m["scores"]]][2], tape[at[m["dot"]]][2]
        ctx.chain, ctx.causal, ctx.dropout = m["chain"], m["causal"], m["dropout"]
        q, k, v, o = (_value(m[name]) for name in ("q", "k", "v", "out"))
        mx, total = _value(m["max"]), _value(m["sum"])
        # The softmax's max/sum drop the reduced key axis; restore it so they broadcast against ``o``.
        if mx.ndim < o.ndim:
            kept = [*mx.shape, 1]
            mx, total = prims.reshape(mx, kept), prims.reshape(total, kept)
        lse = prims.add(mx, prims.log(total))
        ctx.save_for_backward(q, k, v, o, lse=lse)
        node = (
            _FUNCTION,
            [q.var, k.var, v.var],
            {"function": _Attention, "ctx": ctx, "entries": [(0, q), (1, k), (2, v)], "nargs": 3},
            (o.var,),
        )
        # Drop the attention's interior nodes and put the fused node where its output was recorded.
        tape = [node if e[3] == o.var else e for e in tape if e[3] not in members or e[3] == o.var]
    return tape


def _free(rank, *used):
    """The one dimension of a dot operand of ``rank`` in none of ``used``."""
    return next(d for d in range(rank) if all(d not in u for u in used))


class _Attention(Function):
    """An attention found by :func:`substitute` (never applied: its forward
    is the program's): ``o = softmax(chain(q' k'^T)) v'`` over the dots'
    batch dimensions, as the compiler matched it."""

    @staticmethod
    def backward(ctx, do):
        """Gradients of ``q``, ``k``, ``v`` from ``do``, recomputing the probabilities from the saved lse."""
        from lumen import functional as F

        q, k, v, o = ctx.saved_tensors
        lse = ctx.saved_named_tensors["lse"]
        p1, p2 = ctx.dot1, ctx.dot2
        lc1, rc1, lb1, rb1 = p1["lhs_contracting"], p1["rhs_contracting"], p1["lhs_batch"], p1["rhs_batch"]
        rc2, rb2 = p2["rhs_contracting"], p2["rhs_batch"]
        nb, accum, dtype = len(lb1), p1["accum_dtype"], q.dtype
        # Free (non-batch, non-contracted) dimension of each operand: query rows, key rows, value columns.
        qf, kf, vf = _free(q.ndim, lb1, lc1), _free(k.ndim, rb1, rc1), _free(v.ndim, rb2, rc2)
        batch, sq, sk = list(o.shape[:nb]), o.shape[nb], k.shape[kf]
        every = tuple(range(nb))
        # Scores are computed transposed as ``[batch..., sk, sq]`` and replay the forward's scale/round chain.
        st = prims.dot_general(k, q, ((rc1, lc1), (rb1, lb1)), accum)
        scale = 1.0
        for step in ctx.chain:
            if step[0] == "round":
                st = st if st.dtype == step[1] else prims.cast(st, step[1])
            else:
                st = prims.mul(st, prims.full(st.shape, step[1], step[2]))
                scale *= step[1]
        if ctx.causal is not None:
            keys = prims.iota("int64", st.shape, nb)
            queries = prims.iota("int64", st.shape, nb + 1)
            st = F.where(F.le(keys, queries + ctx.causal), st, float("-inf"))
        per_query = list(range(nb + 2))
        lse = prims.broadcast_in_dim(prims.reshape(lse, batch + [1, sq]), batch + [sk, sq], per_query)
        pt = prims.exp(prims.sub(st, lse))
        g = do if do.dtype == dtype else prims.cast(do, dtype)
        rows = tuple(range(nb + 1))
        # ``d = rowsum(do * o)``, the softmax backward's per-query correction term.
        d = prims.dot_general(do, o, (((nb + 1,), (nb + 1,)), (rows, rows)), accum)
        d = prims.broadcast_in_dim(prims.reshape(d, batch + [1, sq]), batch + [sk, sq], per_query)
        dpt = prims.dot_general(v, g, (((vf,), (nb + 1,)), (rb2, every)), accum)
        if ctx.dropout is not None:
            swap = list(range(nb)) + [nb + 1, nb]
            dropped, keep = prims.transpose(_value(ctx.dropout["mask"]), swap), ctx.dropout["scale"]
            dpt = F.where(dropped, 0.0, dpt * keep)
        ds = prims.mul(prims.mul(pt, prims.sub(dpt, d)), prims.full(pt.shape, scale, accum))
        if ctx.dropout is not None:
            pt = F.where(dropped, 0.0, pt * keep)
        ds, pt = (t if dtype == accum else prims.cast(t, dtype) for t in (ds, pt))
        dv = prims.dot_general(pt, g, (((nb + 1,), (nb,)), (every, every)), accum)
        dk = prims.dot_general(ds, q, (((nb + 1,), (qf,)), (every, lb1)), accum)
        dq = prims.dot_general(ds, k, (((nb,), (kf,)), (every, rb1)), accum)

        def operand(grad, x, batch_dims, row, col):
            """Permutes ``grad`` from ``[batch..., row, col]`` into ``x``'s layout and dtype."""
            order = {d: i for i, d in enumerate(batch_dims)} | {row: nb, col: nb + 1}
            perm = [order[d] for d in range(x.ndim)]
            grad = grad if perm == list(range(x.ndim)) else prims.transpose(grad, perm)
            return grad if grad.dtype == x.dtype else prims.cast(grad, x.dtype)

        return (
            operand(dq, q, lb1, qf, lc1[0]),
            operand(dk, k, rb1, kf, rc1[0]),
            operand(dv, v, rb2, rc2[0], vf),
        )
