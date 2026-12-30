import math

from lumen.autograd.function import Function
from lumen.functional.cross_entropy.utils import _one_hot
from lumen.functional.functions import amax, exp, log, ne, sum, where
from lumen.graph.tracing import prims
from lumen.graph.tracing.tracer import _lift, _require_float


__all__ = ["cross_entropy"]


class _CrossEntropy(Function):
    @staticmethod
    def forward(ctx, x, target, kept=None):
        """Each row's loss, zero where `kept` (a mask of the rows that count) is false."""
        m = amax(x, -1, keepdim=True)
        lse = m.reshape(*target.shape) + log(sum(exp(x - m), -1))
        ctx.save_for_backward(x, target, lse, kept=kept)
        rows, n = math.prod(target.shape), x.shape[-1]
        at = prims.iota(target.dtype, [rows], 0) * n + target.reshape(rows)
        loss = lse - prims.gather(x.reshape(rows * n), at, 0).reshape(*target.shape)
        return loss if kept is None else where(kept, loss, 0.0)

    @staticmethod
    def backward(ctx, g):
        """Gradient `(softmax(x) - one_hot(target)) * g` for `x`, zero in an
        ignored row as its loss is; none for `target` or the mask."""
        x, target, lse = ctx.saved_tensors
        kept = ctx.saved_named_tensors.get("kept")
        p = exp(x - lse.reshape(*target.shape, 1))
        d = (p - _one_hot(target, x.shape[-1], x.dtype)) * g.reshape(*target.shape, 1)
        return d if kept is None else where(kept.reshape(*target.shape, 1), d, 0.0), None, None


def cross_entropy(input, target, ignore_index=None):
    """The cross entropy of each row of `input`'s logits at `target`'s class.

    A row whose class is `ignore_index` has no loss and no gradient; its
    class is not read, so it may be any value (PyTorch's -100, say)."""
    x = _require_float(_lift(input), "cross_entropy")
    target = _lift(target)
    if tuple(target.shape) != tuple(x.shape[:-1]):
        raise ValueError(f"cross_entropy: target of shape {target.shape} for input of shape {x.shape}")
    if ignore_index is None:
        return _CrossEntropy.apply(x, target)
    # An ignored row still indexes the gather, so read its class 0 and drop the loss.
    kept = ne(target, ignore_index)
    return _CrossEntropy.apply(x, where(kept, target, 0), kept)
