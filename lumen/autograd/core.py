from lumen.graph.tracing import prims, tracer
from lumen.graph.tracing.tracer import TracedTensor


def _is_float(dtype):
    return tracer._is_float(dtype)


def _full(like, value):
    sharded = getattr(like, "placement", None) is not None
    shape = tracer.current_graph().type_of(like.var)[1] if sharded else like.shape
    return prims.full(shape, float(value) if _is_float(like.dtype) else int(value), like.dtype)


def _value(var):
    return TracedTensor(tracer.current_graph(), var)


def _accumulate(cts, v, c):
    cts[v] = prims.add(_value(cts[v]), c).var if v in cts else c.var
