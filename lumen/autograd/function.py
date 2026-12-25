"""User-defined differentiable ``Function``s and how they enter the autograd tape."""

import inspect

from lumen.autograd.core import _accumulate, _full, _value
from lumen.graph.tracing import tracer
from lumen.graph.tracing.tracer import TracedTensor


_FUNCTION = "autograd.Function"


class FunctionCtx:
    """Per-call scratch object passed to a Function's forward, backward and jvp."""

    def save_for_backward(self, *tensors, **named):
        """Stores tensors for backward, positionally in ``saved_tensors`` and by name in ``saved_named_tensors``."""
        self.saved_tensors = tensors
        self.saved_named_tensors = named


class Function:
    """Base class for an op with a hand-written derivative; subclasses define static ``forward``/``backward``/``jvp``."""

    @staticmethod
    def forward(ctx, *args):
        """Computes the outputs from ``args`` using traced ops."""
        raise NotImplementedError("a Function defines forward(ctx, *args)")

    @staticmethod
    def backward(ctx, *grads):
        """Returns the inputs' gradients given the outputs' cotangents."""
        raise NotImplementedError("a Function defines backward(ctx, *grads) for reverse mode")

    @staticmethod
    def jvp(ctx, *tangents, **kw_tangents):
        """Returns the outputs' tangents given the inputs' tangents."""
        raise NotImplementedError("a Function defines jvp(ctx, *tangents, **kw_tangents) for forward mode")

    @classmethod
    def apply(cls, *args, **kwargs):
        """``forward(ctx, *args, **kwargs)``, recorded as one node whose
        derivative is ``backward``.
        Arguments bind to ``forward``'s parameters (defaults included).
        ``backward`` returns the gradients of the positional ones in order
        (a tuple), of any by name (a dict: keyword-only ones too), or the
        first positional ones then a dict; None, or a name left out, is
        none.
        ``jvp`` takes their tangents so too: positional, then by name."""

        bound = inspect.signature(cls.forward).bind(None, *args, **kwargs)
        bound.apply_defaults()

        args = bound.args[1:]
        kwargs = bound.kwargs

        tracer.current_graph()
        sharded = [v for v in (*args, *kwargs.values()) if isinstance(v, TracedTensor) and v.placement is not None]
        if sharded:
            return _replicated(cls, sharded, args, kwargs)
        ctx = FunctionCtx()

        # Hide the outer tapes while forward runs so its inner ops are not recorded individually.
        tapes = tracer._TAPES[:]
        tracer._TAPES.clear()

        try:
            out = cls.forward(ctx, *args, **kwargs)
        finally:
            tracer._TAPES[:] = tapes

        outs = (out,) if isinstance(out, TracedTensor) else tuple(out)
        if not outs or not all(isinstance(o, TracedTensor) for o in outs):
            raise TypeError(f"{cls.__name__}.forward must return a tensor or a tuple of them, got {out!r}")

        entries = list(enumerate(args)) + list(kwargs.items())
        inputs = [v.var for _, v in entries if isinstance(v, TracedTensor)]
        params = {"function": cls, "ctx": ctx, "entries": entries, "nargs": len(args)}

        for tape in tapes:
            tape.append((_FUNCTION, inputs, params, tuple(o.var for o in outs)))

        return out


def _replicated(cls, sharded, args, kwargs):
    """``cls.apply(*args, **kwargs)`` with ``sharded`` among its arguments: run on every argument's whole
    value (a sharded one gathered and reduced first), as a primitive without strategies runs, its results
    replicated over the arguments' mesh. Its ``forward`` and ``backward`` see local values alone."""
    from lumen.graph.propagation import redistribute, sharding
    from lumen.tensor.placements import replicated

    mesh = sharding.mesh_of(sharded)
    whole = lambda v: redistribute.replicate(v) if isinstance(v, TracedTensor) else v  # noqa: E731
    out = cls.apply(*map(whole, args), **{k: whole(v) for k, v in kwargs.items()})
    place = lambda o: o.distribute(mesh, replicated(mesh).placements)  # noqa: E731
    return place(out) if isinstance(out, TracedTensor) else type(out)(map(place, out))


def _arg_tangents(params, ts):
    """Each argument's tangent among ``ts`` (one per tensor argument, in order), None for one that isn't a tensor."""
    by_arg = iter(ts)
    return [next(by_arg) if isinstance(v, TracedTensor) else None for _, v in params["entries"]]


def _linear_params(params, ts):
    """A Function's linear node, for linearizing: its params with each argument's tangent added (``tangents``,
    for ``backward`` to transpose into), and its inputs, the tangents given."""
    tangents = _arg_tangents(params, ts)
    return dict(params, tangents=tangents), [t for t in tangents if t is not None]


def _function_jvp(params, ts, outs):
    """A Function's ``jvp`` given its tensor arguments' tangents ``ts``: each output's tangent var (None for none)."""
    fn, n = params["function"], params["nargs"]
    ts = [_value(t) if t is not None else None for t in _arg_tangents(params, ts)]
    names = [k for k, _ in params["entries"][n:]]

    out = fn.jvp(params["ctx"], *ts[:n], **dict(zip(names, ts[n:])))
    out = (out,) if isinstance(out, TracedTensor) else tuple(out)

    if len(out) != len(outs):
        raise ValueError(f"{fn.__name__}.jvp returned {len(out)} tangents for {len(outs)} outputs")
    for o, t in zip(outs, out):
        if t is not None:
            _check_type(fn.__name__ + ".jvp", t, o)
    return [None if t is None else t.var for t in out]


def _function_transpose(params, outs, cts):
    """A Function's linear node transposed: its ``backward`` on the
    cotangents of its outputs (zeros for those without)."""
    cs = [cts.pop(o, None) for o in outs]
    if all(c is None for c in cs):
        return
    fn, entries, n = params["function"], params["entries"], params["nargs"]
    grads = fn.backward(
        params["ctx"], *(_value(c) if c is not None else _full(_value(o), 0) for c, o in zip(cs, outs))
    )
    for (_, v), t, g in zip(entries, params["tangents"], _gradients(fn, grads, entries, n)):
        if t is not None and g is not None:
            _check_type(fn.__name__ + ".backward", g, v.var)
            _accumulate(cts, t, g)


def _gradients(fn, grads, entries, n):
    """What ``fn.backward`` returned (a tuple of the positional arguments'
    gradients, a dict of any by name, or the first positional ones then a
    dict), each entry's gradient (None for none)."""
    named = {}
    if isinstance(grads, dict):
        grads, named = (), grads
    elif isinstance(grads, (tuple, list)):
        grads = tuple(grads)
        if grads and isinstance(grads[-1], dict):
            grads, named = grads[:-1], grads[-1]
    else:
        grads = (grads,)
    if len(grads) > n or (not named and len(grads) != n):
        raise ValueError(f"{fn.__name__}.backward returned {len(grads)} gradients for {n} positional arguments")
    names = list(inspect.signature(fn.forward).parameters)[1:]
    by_key = dict(enumerate(grads))
    for name, g in named.items():
        key = names.index(name) if name in names[:n] else name
        if key not in dict(entries):
            raise ValueError(f"{fn.__name__}.backward returned a gradient for {name!r}, not an argument")
        by_key[key] = g
    return [by_key.get(k) for k, _ in entries]


def _check_type(where, t, v):
    """``t`` must have value ``v``'s type."""
    dtype, shape = tracer.current_graph().type_of(v)
    if (t.dtype, list(t.shape)) != (dtype, list(shape)):
        raise TypeError(f"{where}: returned {t.dtype}{list(t.shape)} for {dtype}{list(shape)}")
