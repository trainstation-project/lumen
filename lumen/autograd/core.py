"""Registries of primitive JVP and transpose rules, and helpers for defining them."""

import functools

from lumen.graph.tracing import prims, tracer
from lumen.graph.tracing.tracer import TracedTensor


primitive_jvps = {}
primitive_transposes = {}


class UndefinedPrimal:
    """A linear operand of a node being transposed: only its type is known
    (JAX's ``ad.UndefinedPrimal``)."""

    def __init__(self, shape, dtype, var=None):
        """Records the operand's shape and dtype, and its value in the
        linear program (``var``) if known."""
        self.shape, self.dtype, self.var = tuple(shape), dtype, var

    @property
    def ndim(self):
        """Number of dimensions."""
        return len(self.shape)


def _is_float(dtype):
    """Whether ``dtype`` is a floating-point dtype."""
    return tracer._is_float(dtype)


def _full(like, value):
    """A tensor of ``like``'s type (a sharded one's local shard's: a local value) filled with ``value``."""
    sharded = getattr(like, "placement", None) is not None
    shape = tracer.current_graph().type_of(like.var)[1] if sharded else like.shape
    return prims.full(shape, float(value) if _is_float(like.dtype) else int(value), like.dtype)


def _sum(xs):
    """The sum of the tensors among ``xs`` (None: zero), or None."""
    xs = [x for x in xs if x is not None]
    return functools.reduce(prims.add, xs) if xs else None


def defjvp(primitive, *rules):
    """``primitive``'s JVP (``prims.exp``): the sum over its operands with
    a tangent of ``rule(t, out, *primals, **params)`` (JAX's ``defjvp2``)."""

    def jvp(primals, tangents, out, **params):
        return _sum(rule(t, out, *primals, **params) for rule, t in zip(rules, tangents) if rule and t is not None)

    primitive_jvps[primitive] = jvp


def deflinear(primitive, transpose_rule):
    """``primitive`` (``prims.neg``) is linear in all its operands: its JVP
    is itself, on the tangents (zeros for those without);
    ``transpose_rule``, its transpose."""

    def jvp(primals, tangents, out, **params):
        tangents = [t if t is not None else _full(p, 0) for p, t in zip(primals, tangents)]
        return prims.bind(primitive.__name__, *tangents, **params)

    primitive_jvps[primitive] = jvp
    primitive_transposes[primitive] = transpose_rule


def _value(var):
    """Wraps graph variable ``var`` as a tensor in the graph being traced."""
    return TracedTensor(tracer.current_graph(), var)


def _accumulate(cts, v, c):
    """Add cotangent ``c`` to ``v``'s in ``cts``."""
    cts[v] = prims.add(_value(cts[v]), c).var if v in cts else c.var
