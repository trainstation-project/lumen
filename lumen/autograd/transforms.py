import functools

# The tape rewrites run before linearizing; ``_C`` holds every primitive's rules and the transforms' loops.
from lumen.autograd import _C, attention, cross_entropy, dots, rms_norm
from lumen.autograd.core import _full, _is_float, _value
from lumen.graph.propagation import gradients
from lumen.graph.tracing import prims, tracer
from lumen.graph.tracing.tracer import TracedTensor


def _record(fn, *args):
    """``fn(*args)``, and the nodes it bound."""
    tape = []
    tracer._tracing.push_tape(tape)

    try:
        return fn(*args), tape
    finally:
        tracer._tracing.pop_tape()


def _check(fn_name, args):
    """Raises unless tracing and ``args`` hold tensors; returns their leaves."""
    if tracer._tracing.current_trace() is None:
        raise RuntimeError(f"lumen.{fn_name} runs while tracing: call it inside a function passed to lumen.compile")

    leaves = tracer._tree_leaves(args)
    if not leaves:
        raise TypeError(f"lumen.{fn_name}: nothing to differentiate: the arguments have no tensors")

    return leaves


def jvp(fn, primals, tangents):
    """``fn(*primals)`` and its derivative along ``tangents`` (forward
    mode, ``jax.jvp``): each a tree (tensors, modules, lists, tuples) of
    ``primals``' structure, a named tangent aligned to its primal by name;
    the result's tangent is of its structure, each named as its value."""

    leaves = _check("jvp", primals)
    tangent_leaves = tracer._tree_leaves(tangents)

    if len(tangent_leaves) != len(leaves):
        raise ValueError(f"jvp: {len(leaves)} primals, {len(tangent_leaves)} tangents")

    out, tape = _record(fn, *primals)
    tangent = {}

    for p, t in zip(leaves, tangent_leaves):
        t = tracer._like(t, p, "jvp")
        if (t.dtype, t.shape) != (p.dtype, p.shape):
            raise TypeError(
                f"jvp: a tangent must have its primal's type, got {t.dtype}{list(t.shape)} for {p.dtype}{list(p.shape)}"
            )

        if _is_float(p.dtype):
            tangent[p.var] = gradients.tangent(t, p).var

    tangent = _C.jvp(tracer.current_graph(), tape, tangent)

    def tangent_of(o):
        """Output ``o``'s tangent, zeros if it has none, named and placed as ``o``."""
        t = _value(tangent[o.var]) if o.var in tangent else _full(o, 0)
        return tracer._renamed(gradients.placed_like(t, o), o.names)

    return out, tracer._tree_map(tangent_of, out)


def linearize(fn, *primals):
    """``fn(*primals)``, and its linear program at them: ``(seeds,
    linear, tangents)``, the tangent seed of each primal (by var: a
    placeholder), the linear nodes (dependent on the seeds) in order, and
    the tangent of each output (by var). JAX's ``ad.linearize``."""
    leaves = _check("linearize", primals)
    out, tape = _record(fn, *primals)
    return out, _linearize_tape(tape, leaves)


def _linearize_tape(tape, leaves):
    """The linear program of the nodes ``tape`` recorded, at ``leaves``:
    ``(seeds, linear, linear_vars, tangents)``, as :func:`linearize`. Each
    attention among them first becomes one node, whose backward is flash
    attention's (``attention.substitute``); each RMS norm written out,
    one node differentiated from its rows' ``1 / rms``
    (``rms_norm.substitute``); a cross entropy of a dot's
    logits, one node whose backward takes a chunk of rows at a time
    (``cross_entropy.substitute``); dots sharing an operand, one
    node differentiated as the one dot they run as (``dots.substitute``)."""
    tape = dots.substitute(cross_entropy.substitute(rms_norm.substitute(attention.substitute(tape))), leaves)
    # Each float leaf's seed is a zero placeholder whose var marks the start of the linear program.
    seeds = {p.var: _full(p, 0).var for p in leaves if _is_float(p.dtype)}
    linear, tangents = _C.linearize(tracer.current_graph(), tape, seeds)
    return seeds, linear, linear, tangents


def backward(out, ct, tape, leaves):
    """The gradient of each of ``leaves`` (None for one ``out`` does not
    depend on), ``out``'s cotangent ``ct``, through the nodes ``tape``
    recorded (``TracedTensor.backward``)."""

    if (ct.dtype, ct.shape) != (out.dtype, out.shape):
        raise TypeError(f"backward: a gradient must have its value's type, got {ct.dtype}{list(ct.shape)} for {out!r}")

    seeds, linear, linear_vars, tangents = _linearize_tape(tape, leaves)
    t = tangents.get(out.var)
    cts = backward_pass(linear, linear_vars, {t: gradients.cotangent(ct, out).var} if t in linear_vars else {})

    return [gradients.gradient(_value(cts[seeds[p.var]]), p) if seeds.get(p.var) in cts else None for p in leaves]


def backward_pass(linear, linear_vars, cts):
    """The cotangents of the linear program ``linear`` (``linearize``'s):
    ``cts`` (var -> cotangent) of its outputs, extended to its inputs',
    each node's transpose rule applied in reverse order (JAX's
    ``ad.backward_pass``)."""
    return _C.backward_pass(tracer.current_graph(), linear, cts)


def vjp(fn, *primals):
    """``fn(*primals)``, and a function from a cotangent of it (of its
    structure, a named one aligned to its value by name) to those of
    ``primals`` (a tuple, each of its primal's structure, named as it):
    reverse mode, ``jax.vjp``."""
    out, (seeds, linear, linear_vars, tangents) = linearize(fn, *primals)

    def vjp_fn(ct):
        """Cotangents of ``primals`` given ``ct``, a cotangent of ``fn``'s output tree."""
        cts = {}
        for o, c in zip(tracer._tree_leaves(out), tracer._tree_leaves(ct)):
            c = tracer._like(c, o, "vjp")
            if (c.dtype, c.shape) != (o.dtype, o.shape):
                raise TypeError(
                    f"vjp: a cotangent must have its value's type, got {c.dtype}{list(c.shape)} for {o.dtype}{list(o.shape)}"
                )
            t = tangents.get(o.var)
            if t in linear_vars:
                c = gradients.cotangent(c, o)
                cts[t] = prims.add(_value(cts[t]), c).var if t in cts else c.var
        cts = backward_pass(linear, linear_vars, cts)

        def cotangent(p):
            """``p``'s cotangent, zeros if nothing reached its seed, named and placed as ``p``."""
            seed = seeds.get(p.var)
            if seed in cts:
                return tracer._renamed(gradients.gradient(_value(cts[seed]), p), p.names)
            return tracer._renamed(gradients.placed_like(_full(p, 0), p), p.names)

        return tuple(tracer._tree_map(cotangent, p) for p in primals)

    return out, vjp_fn


def value_and_grad(fn, argnums=0):
    """A function returning ``fn``'s value (a float scalar) and its
    gradient with respect to argument ``argnums`` (a tensor, or a module:
    a module of its gradients; named as the argument), or each of a tuple
    of them: ``jax.value_and_grad``.
    Like every op, it runs while tracing (inside ``lumen.compile``)."""

    def value_and_grad_fn(*args):
        """Returns ``fn(*args)`` and its gradient with respect to the ``argnums`` arguments."""
        nums = (argnums,) if isinstance(argnums, int) else tuple(argnums)

        def f(*diff):
            """``fn`` with the differentiated arguments replaced by ``diff``."""
            full = list(args)
            for i, d in zip(nums, diff):
                full[i] = d
            return fn(*full)

        out, pullback = vjp(f, *(args[i] for i in nums))
        if not isinstance(out, TracedTensor) or out.shape != () or not _is_float(out.dtype):
            raise TypeError(f"grad: fn must return a float scalar, got {out!r}")
        grads = pullback(_full(out, 1))
        return out, grads[0] if isinstance(argnums, int) else grads

    return value_and_grad_fn


def grad(fn, argnums=0):
    """The gradient of ``fn`` (returning a float scalar) with respect to
    argument ``argnums``, as :func:`value_and_grad` (``jax.grad``)."""
    value_and_grad_fn = value_and_grad(fn, argnums)

    @functools.wraps(fn)
    def grad_fn(*args):
        """Returns only the gradient part of ``value_and_grad_fn``."""
        return value_and_grad_fn(*args)[1]

    return grad_fn
