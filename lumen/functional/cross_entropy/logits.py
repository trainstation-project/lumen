import math

from lumen.autograd.function import Function
from lumen.functional.cross_entropy.utils import _one_hot
from lumen.functional.functions import amax, exp, log, sum
from lumen.graph.tracing import prims
from lumen.graph.tracing.tracer import _lift, _require_float


__all__ = ["cross_entropy"]


class _CrossEntropy(Function):
    @staticmethod
    def forward(ctx, x, target):
        m = amax(x, -1, keepdim=True)
        lse = m.reshape(*target.shape) + log(sum(exp(x - m), -1))
        ctx.save_for_backward(x, target, lse)
        rows, n = math.prod(target.shape), x.shape[-1]
        at = prims.iota(target.dtype, [rows], 0) * n + target.reshape(rows)
        return lse - prims.gather(x.reshape(rows * n), at, 0).reshape(*target.shape)

    @staticmethod
    def backward(ctx, g):
        """Gradient `(softmax(x) - one_hot(target)) * g` for `x`; none for `target`."""
        x, target, lse = ctx.saved_tensors
        p = exp(x - lse.reshape(*target.shape, 1))
        return (p - _one_hot(target, x.shape[-1], x.dtype)) * g.reshape(*target.shape, 1), None


def cross_entropy(input, target):
    x = _require_float(_lift(input), "cross_entropy")
    target = _lift(target)
    if tuple(target.shape) != tuple(x.shape[:-1]):
        raise ValueError(f"cross_entropy: target of shape {target.shape} for input of shape {x.shape}")
    return _CrossEntropy.apply(x, target)
