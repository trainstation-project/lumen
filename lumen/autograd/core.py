"""Helpers the Python side of autograd shares: values from graph vars, zeros, and summing cotangents."""

from lumen.graph.tracing import prims, tracer
from lumen.graph.tracing.tracer import TracedTensor


def _is_float(dtype):
    """Whether ``dtype`` is a floating-point dtype."""
    return tracer._is_float(dtype)


def _full(like, value):
    """A tensor of ``like``'s type (a sharded one's local shard's: a local value) filled with ``value``."""
    sharded = getattr(like, "placement", None) is not None
    shape = tracer.current_graph().type_of(like.var)[1] if sharded else like.shape
    return prims.full(shape, float(value) if _is_float(like.dtype) else int(value), like.dtype)


def _value(var):
    """Wraps graph variable ``var`` as a tensor in the graph being traced."""
    return TracedTensor(tracer.current_graph(), var)


def _accumulate(cts, v, c):
    """Add cotangent ``c`` to ``v``'s in ``cts``."""
    cts[v] = prims.add(_value(cts[v]), c).var if v in cts else c.var
