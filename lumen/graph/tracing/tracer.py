"""Tracing Python functions into lumen graphs: ``TracedTensor``, ``compile`` and ``make_graph``."""

from __future__ import annotations

import builtins
import contextlib
import dataclasses
import functools
import itertools
import warnings
import weakref

from lumen import nn
from lumen.config._C import config
from lumen.graph.ir._C import Graph
from lumen.graph.tracing import _C as _tracing
from lumen.graph.tracing import prims
from lumen.graph.tracing._C import (  # noqa: F401
    TracedTensor,
    _accum_dtype,
    _as_tensor,
    _broadcast,
    _broadcast_shapes,
    _broadcast_to,
    _common_dtype,
    _dim,
    _dims,
    _dot,
    _elementwise,
    _ge,
    _gt,
    _is_float,
    _le,
    _lift,
    _like,
    _min,
    _ne,
    _random_bits,
    _renamed,
    _require_float,
    _tree_leaves,
    _tree_map,
    _true_div,
    _union,
    _view_as,
    _with_names,
)
from lumen.graph_compiler._C import Plan
from lumen.tensor import names as _names
from lumen.tensor._C import Tensor, _pack
from lumen.tensor.names import Axes, AxisType


__all__ = [
    "TracedTensor",
    "compile",
    "make_graph",
]

# Precision warnings shown so far, so one at the same source line with the same text shows once (per layer it repeats).
_WARNED = {}

# The trace state lives in Rust (``lumen/graph/tracing/trace.rs``): the open traces, the tapes and recording nodes.
current_graph = _tracing.current_graph


def _is_device(x):
    """Whether ``x`` names a device (``"cpu"``, ``"mps"``, ``"tpu"``, ``"cuda:0"``, a
    ``lumen.device``), not a dtype."""
    from lumen.device import device

    return isinstance(x, device) or (isinstance(x, str) and _device_type(x) in ("cpu", "mps", "cuda", "tpu", "meta"))


def _device_name(d):
    """Device ``d`` (a string or a ``lumen.device``) as ``"type:index"``: an
    unindexed one is device 0 of its type, as tensors' devices print."""
    from lumen.device import device

    d = device(d) if isinstance(d, str) else d
    return f"{d.type}:{d.index or 0}"


def _device_type(d):
    """The type of device ``d`` (``"cpu"`` of ``"cpu:0"``, a string or a
    ``lumen.device``), or None for none."""
    return None if d is None else str(d).split(":")[0]


@contextlib.contextmanager
def tracing(graph, device=None, sources=None, tape=None, leaves=None, host=None):
    """Ops record into ``graph`` (a ``Graph``, or anything answering as one:
    a ``lumen.kernels.pallas`` kernel) inside: a trace of its own, on ``device``,
    its values' source lines in ``sources``, its nodes on ``tape`` (for
    ``.backward()`` of ``leaves``), its scalars' math on ``host`` (a
    ``_Host``, or None). Yields the trace (``_C.Trace``)."""
    trace = _tracing.enter(graph, device, sources, tape, leaves, host)
    try:
        yield trace
    finally:
        _tracing.exit()


def keep(x):
    """Keeps traced ``x`` (a send's token) computed though nothing reads it: the trace outputs it after
    every other output, and a compiled function drops it."""
    _tracing.current_trace().effects.append(x)


def _weights(args):
    """The weights of ``args``' modules (``lumen.nn.Module``), each tensor
    once, in order: whole meta tensors."""
    params = {}
    for a in args:
        if isinstance(a, nn.Module):
            for _, t in nn._leaves(a, ""):
                if not t._is_parameter:
                    raise TypeError(
                        f"a module's weights must be whole meta tensors, got a {t.device} tensor of shape {t.shape}"
                    )
                params.setdefault(t.storage_id, t)
    return list(params.values())


def _baked(slot, value):
    """Whether the scalar ``value`` at ``slot`` ``(argument, path)`` is baked
    in until a call passes it another value: an int or a bool, or a float
    field of a module argument (a norm's ``eps``, a constant of the model
    as ``jax.jit`` keeps a module's Python floats)."""
    kind = type(value)
    return kind is int or kind is bool or (kind is float and _in_field(slot[1]))


@functools.lru_cache(maxsize=None)
def _in_field(path):
    """Whether ``path`` passes through a module field (a name, not an index)."""
    return any(isinstance(p, str) for p in path)


def _runtime(dynamic):
    """Which scalars are runtime: those ``_baked`` does not bake in (float
    arguments, numpy scalars), and those at the slots ``(argument, path)`` in
    ``dynamic``."""

    def runtime(slot, value):
        """Whether the scalar at ``slot`` is a runtime input rather than baked in."""
        return not _baked(slot, value) or slot in dynamic

    return runtime


def _slots(args):
    """``(slot, value)`` for each scalar of ``args`` (``nn.is_scalar``), its
    slot ``(argument, path)``, in order."""
    return [((i, path), nn.at(a, path)) for i, a in enumerate(args) for path in nn.scalar_paths(a)]


def _runtime_slots(args, runtime):
    """``(slot, value)`` for each runtime scalar of ``args``, in order: the
    plan's scalar inputs."""
    return [(slot, v) for slot, v in _slots(args) if runtime(slot, v)]


def _scalar_dtype(device, value, portable=False):
    """The dtype of a runtime scalar of ``value`` on ``device``: a bool's,
    a numpy scalar's own, an int's int64, a float's float64; 64-bit types
    32-bit where the device has none (MPS's float64, TPU's 64-bit types),
    and float64 in a ``portable`` graph (the meta device's, ``make_graph``'s:
    compiled for any device)."""
    import numpy as np

    kind = "meta" if portable else _device_type(device)
    if isinstance(value, (bool, np.bool_)):
        return "bool"
    dtype = value.dtype.name if isinstance(value, np.generic) else "int64" if isinstance(value, int) else "float64"
    narrow = {"float64": kind in ("mps", "tpu", "meta"), "int64": kind == "tpu", "uint64": kind == "tpu"}
    return {"float64": "float32", "int64": "int32", "uint64": "uint32"}[dtype] if narrow.get(dtype) else dtype


def _plain(value):
    """A numpy scalar's Python value; any other scalar as it is."""
    return value.item() if hasattr(value, "item") and not isinstance(value, (int, float, bool)) else value


def _python(value, like):
    """``value`` (a 0-d tensor's) as a scalar of ``like``'s type."""
    (v,) = value.tolist()
    return type(like)(v)


class _Host:
    """The host part of a trace: the ops of 0-d values computed from runtime
    scalars and constants alone (a step count's ``t + 1``, a bias
    correction), recorded into ``graph`` to run on the CPU each call, before
    the device plan. A device op reading one of its values reads it as a
    scalar input of the device graph, passed by value (``imported``): the
    scalars' own inputs, or values it computes (``hoisted``). When calls
    replay as CUDA graphs (``mirrored``), each host op is also recorded in
    the device graph, on the scalars' inputs there: device ops read those
    copies, computed inside the graph, and nothing is hoisted."""

    def __init__(self, device_graph, device):
        """A host trace feeding ``device_graph`` on ``device``."""
        self.graph = Graph()
        self.device_graph, self.device = device_graph, device
        self.imports, self.hoisted, self.constants = {}, [], {}
        self.mirrored = _graphed(device)

    def owns(self, x):
        """Whether ``x`` is a value of the host graph."""
        return isinstance(x, TracedTensor) and x.graph is self.graph

    def precreate(self, var, dtype, shape):
        """The device input for host value ``var``, created now."""
        t = TracedTensor(self.device_graph, self.device_graph.input(dtype, list(shape)), self.device)
        self.imports[var] = t
        return t

    def imported(self, x):
        """Host value ``x`` as a value of the device graph: its input."""
        t = self.imports.get(x.var)
        if t is None:
            t = self.precreate(x.var, x.dtype, x.shape)
            self.hoisted.append(x.var)
        t.weak = x.weak
        return t

    def replay(self, x):
        """Constant ``x`` of the device graph (``recipe``) recorded again in
        the host graph: its value there."""
        v = self.constants.get(x.var)
        if v is None:
            name, params, operands = x.recipe
            v = self.graph.apply(name, [self.replay(o) for o in operands], params)
            self.constants[x.var] = v
        return v

    def value(self, x):
        """``x`` (a host value or a constant) as a value of the host graph."""
        return x.var if self.owns(x) else self.replay(x)

    def bind(self, name, operands, params):
        """``name`` of ``operands`` recorded in the host graph if they are
        its values and constants, 0-d, and so is the result; else None."""
        if not any(self.owns(x) for x in operands):
            return None
        constant = lambda x: isinstance(x, TracedTensor) and (self.owns(x) or x.recipe is not None)  # noqa: E731
        if not all(constant(x) and not x.shape for x in operands):
            return None
        var = self.graph.apply(name, [self.value(x) for x in operands], params)
        if self.graph.type_of(var)[1]:
            return None
        if self.mirrored:
            mirror = self.device_graph.apply(
                name, [self.imports[x.var].var if self.owns(x) else x.var for x in operands], params
            )
            self.imports[var] = TracedTensor(self.device_graph, mirror, self.device)
        return TracedTensor(self.graph, var, self.device)


def _trace(fn, args, device, runtime=_runtime(()), portable=False, split=False):
    """``fn`` traced on ``args``: the graph, and what ``fn`` returned (a
    traced tensor, or modules, lists and tuples of them: the structure the
    graph's outputs, its traced tensors in order, are returned in). The graph's inputs
    are the tensor arguments, then the runtime scalars (``_runtime_slots``
    of ``runtime``: 0-d inputs of ``_scalar_dtype`` (``portable``), weakly typed: each
    takes its tensor operand's dtype; a module's scalar field assigned in
    ``fn`` written back), then the weights of the module arguments
    (``_weights``), each a whole meta tensor, then, if ``fn`` draws random
    numbers (``lumen.random``), the random state (the seed and the stream's
    position, uint64 runtime scalars), and the host values device ops read
    (``hoisted``), in the order they are first read; the numbers it draws
    are returned, then the static scalars ``fn`` assigned (``(slot,
    value)``), then each input's kind and index in its kind (``layout``:
    ``arg``, ``scalar``, ``hoisted``, ``weight``, ``rng``).

    With ``split``, the scalars' math runs on the host (``_Host``): the host
    graph computes the hoisted values and the scalars ``fn`` assigns from
    scalars alone, from the scalars, each call; without (``make_graph``),
    in the one graph. Precision warnings point at the line computing the
    value they are about."""
    graph = Graph()
    traced = [_input(graph, a, device) if isinstance(a, Tensor) else a for a in args]
    runtime_slots = _runtime_slots(args, runtime)
    host = _Host(graph, device) if split else None
    kinds = {t.var: ("arg", k) for k, t in enumerate(t for t in traced if isinstance(t, TracedTensor))}
    inputs = {}
    for k, (slot, value) in enumerate(runtime_slots):
        dtype = _scalar_dtype(device, value, portable)
        owner = graph if host is None else host.graph
        inputs[slot] = TracedTensor(owner, owner.input(dtype, []), device)
        inputs[slot].weak = True
        kinds[inputs[slot].var if host is None else host.precreate(inputs[slot].var, dtype, ()).var] = ("scalar", k)
    weights = {}
    for t in _weights(args):
        weights[t.storage_id] = _input(graph, t, device)
        kinds[weights[t.storage_id].var] = ("weight", len(weights) - 1)

    def weight(t):
        """The graph input of weight ``t``, named as ``t`` (a weight in two fields may be named otherwise in each)."""
        w = weights.get(t.storage_id, t)
        return w if w is t or w.names == t.names else _renamed(w, t.names)

    def mapped(i, a):
        """Argument ``i`` with its module weights and runtime scalars swapped for their graph inputs."""
        if isinstance(a, TracedTensor):
            return a
        return nn.map_tensors(a, weight, lambda path, v: inputs.get((i, path), v))

    traced = [mapped(i, a) for i, a in enumerate(traced)]
    scalars = [inputs[slot] for slot, _ in runtime_slots]

    sources = {}
    arguments = [t for t in traced if isinstance(t, TracedTensor) and not t.weak]
    assigned = {sid: t.var for sid, t in weights.items()}
    assigned_scalars = [(t.graph, t.var) for t in scalars]
    assigned_arguments = [t.var for t in arguments]
    tape = []
    leaves = [t for t in traced if isinstance(t, TracedTensor) and not t.weak] + list(weights.values())

    with tracing(graph, device, sources, tape, leaves, host) as trace:
        out = fn(*traced)
        changed = []
        positions = {slot: k for k, (slot, _) in enumerate(runtime_slots)}
        for slot, value in _slots(args):
            i, path = slot
            if not path:
                continue
            now = nn.at(traced[i], path)
            k = positions.get(slot)
            if k is None:
                # A changed static scalar is reported so _settled retraces with it runtime, or pins it.
                if isinstance(now, TracedTensor) or type(now) is not type(value) or now != value:
                    changed.append((slot, now))
            elif now is not scalars[k]:
                dtype = _scalar_dtype(device, value, portable)
                now = _as_tensor(now, dtype, "a scalar field's value")
                scalars[k] = now if now.dtype == dtype else now.to(dtype)
        if host is not None:
            out = _tree_map(lambda o: _renamed(host.imported(o), o.names) if host.owns(o) else o, out)
        effects = [t.var for t in trace.effects]
    if host is not None:
        kinds.update({host.imports[v].var: ("hoisted", j) for j, v in enumerate(host.hoisted)})
    rng = trace.rng
    kinds.update({t.var: ("rng", k) for k, t in enumerate(rng["state"] or ())})
    # Map each graph input to its kind and index, in the graph's input order.
    layout = [kinds[v] for v in graph.inputs()]

    outputs = _tree_leaves(out)
    if not isinstance(out, (TracedTensor, nn.Module, list, tuple)) or any(o.graph is not graph for o in outputs):
        raise TypeError(f"a compiled function must return tensors computed from its inputs, got {out!r}")
    # Values reassigned during the trace become extra outputs after the returned ones, then the kept effects.
    written = [k for k, (sid, t) in enumerate(weights.items()) if t.var != assigned[sid]]
    written_scalars = [k for k, t in enumerate(scalars) if (t.graph, t.var) != assigned_scalars[k]]
    on_host = [host is not None and (host.owns(scalars[k]) or scalars[k].recipe is not None) for k in written_scalars]
    host_written = [k for k, h in zip(written_scalars, on_host) if h]
    written_scalars = [k for k, h in zip(written_scalars, on_host) if not h]
    written_slots = [runtime_slots[k][0] for k in written_scalars]
    written_arguments = [k for k, t in enumerate(arguments) if t.var != assigned_arguments[k]]
    graph.set_outputs(
        [o.var for o in outputs]
        + [list(weights.values())[k].var for k in written]
        + [scalars[k].var for k in written_scalars]
        + [arguments[k].var for k in written_arguments]
        + effects
    )
    host_part = (None, 0, [])
    if host is not None and (host.hoisted or host_written):
        host.graph.set_outputs(host.hoisted + [host.value(scalars[k]) for k in host_written])
        host.graph.prune()
        host_part = (host.graph, len(host.hoisted), [runtime_slots[k][0] for k in host_written])
    renumbered = graph.prune()
    sources = {renumbered[v]: s for v, s in sources.items() if renumbered[v] is not None}
    grads = [t.grad for t in leaves if t.grad is not None]
    if grads and all(renumbered[g.var] is None for g in grads):
        warnings.warn(
            "backward() computed gradients the compiled function does not use: it is pruned. "
            "Return them (x.grad, [p.grad for p in model.parameters()]) or use them (opt.step())",
            stacklevel=3,
        )
    for var, cast, message in graph.precision_warnings():
        where, cast_at = sources.get(var), sources.get(cast)
        if cast_at and cast_at != where:
            message += f" (cast at {cast_at[0]}:{cast_at[1]})"
        if where:
            warnings.warn_explicit(message, UserWarning, *where, registry=_WARNED)
        else:
            warnings.warn(message)
    drawn = rng["drawn"] if rng["state"] is not None else None
    return graph, out, (written, written_slots, written_arguments, host_part), drawn, changed, layout


def _input(graph, t, device):
    """A new input of ``graph`` on ``device`` for tensor ``t``: of its type (a sharded tensor's local
    shard's), and named and placed as it is."""
    local = t if t.placement is None else t.to_local()
    x = TracedTensor(graph, graph.input(t.dtype, local.shape), device)
    x.names = t.names
    if t.placement is not None:
        x.placement, x.shape = t.placement, tuple(t.shape)
    return x


def _returned(value, t):
    """``value``, the plan's output for traced output ``t``, named and placed as ``t``."""
    value = value if t.names is None else value._with_names(t.names)
    return value if t.placement is None else value._with_placement(t.placement, list(t.shape))


# Field names of each module class, in order (``dataclasses.fields``, looked up once a class).
_FIELDS = {}

# Where a scalar sits in a walked structure; whether it is runtime or static is in the key's scalars.
_SCALAR = ("scalar",)


class _Structure(tuple):
    """A module argument's walked structure: a tuple hashed once, since a cached walk (``_C.ModuleWalk``) is keyed into
    plans on every call."""

    def __hash__(self):
        """The tuple's hash, computed on first use."""
        h = self.__dict__.get("hash")
        if h is None:
            h = self.__dict__["hash"] = tuple.__hash__(self)
        return h


def _field_names(cls):
    """The field names of module class ``cls``, in order (looked up once a class)."""
    names = _FIELDS.get(cls)
    if names is None:
        names = _FIELDS[cls] = tuple(f.name for f in dataclasses.fields(cls))
    return names


# Each module argument's walk (a ``_C.ModuleWalk``), while the module lives and its walk holds.
_MODULE_WALKS = weakref.WeakKeyDictionary()

_WALKER = _tracing.Walker(nn.Module, nn.is_scalar, _SCALAR, _field_names, _Structure, _MODULE_WALKS)


def _walk(args):
    """One pass over ``args`` (``_C.Walker.walk``): their structure, hashable
    (``nn.structure``'s, a marker at each scalar, and which module tensors
    share storage); each scalar's ``(slot, value)`` (``_slots``); and the
    modules' weights, each once, in order (``_weights``). A module
    argument's walk is cached and only its scalars re-read while it holds."""
    return _WALKER.walk(tuple(args))


def _keyed(structure, slots, runtime):
    """What a plan for walked arguments depends on (``_signature``): their
    ``structure`` and each scalar's type when ``runtime``, else its value."""
    return structure, tuple(("scalar", type(v)) if runtime(slot, v) else ("static", type(v), v) for slot, v in slots)


def _signature(args, runtime):
    """What a plan for ``args`` depends on: the tensors' types and names, the
    modules' and containers' structure (``nn.structure``: a runtime
    scalar's type, a static one's value), which weights are shared, and the
    other arguments' values."""
    structure, slots, _ = _walk(args)
    return _keyed(structure, slots, runtime)


def _settled(fn, args, device, dynamic, pinned, proven, portable=False, split=True):
    """``fn`` traced on ``args`` (``_trace``) with the ints and bools at the
    slots in ``dynamic`` runtime, traced again until it settles: one ``fn``
    assigns is made runtime, written back each call; one that cannot be
    (used as a shape or a condition, which a runtime scalar cannot be) is
    ``pinned`` static, its new value baked in. A trace that fails with
    module float fields baked in (one read as a tensor: ``copy_`` into it)
    is traced again with them runtime. ``proven``: the slots traced runtime
    before. With ``split``, the scalars' math runs on the host
    (``_trace``)."""
    while True:
        try:
            result = _trace(fn, args, device, _runtime(dynamic), portable, split)
        except Exception:
            floats = {slot for slot, v in _slots(args) if type(v) is float and _baked(slot, v)} - dynamic - pinned
            if floats:
                dynamic |= floats
                continue
            fresh = dynamic - proven
            if not fresh:
                raise
            dynamic -= fresh
            pinned |= fresh
            continue
        need = {slot for slot, _ in result[4] if slot not in pinned}
        if need:
            dynamic |= need
            continue
        for (i, path), now in result[4]:
            if isinstance(now, TracedTensor):
                where = ".".join(map(str, path))
                raise TypeError(
                    f"argument {i}'s {where} is static (a shape or a condition): it cannot be assigned a traced value"
                )
        proven |= dynamic
        return result


_flags = [None, None]


# The kinds of plan inputs that are runtime scalars: an int or float argument, a value the host computes
# from them, and the random state.
_SCALARS = ("scalar", "hoisted", "rng")


def _graphed(target):
    """Whether calls on ``target`` replay as CUDA graphs: ``config.compiler.cuda_graphs`` on CUDA with
    the Triton backend (without it, CUDA plans run on the CPU)."""
    compiler = config.compiler
    return _device_type(target) == "cuda" and compiler.cuda_graphs and compiler.use_triton_backend


def _compiler_flags():
    """``repr(config.compiler)``, the flags plans are compiled with."""
    version = config.compiler._version
    if _flags[0] != version:
        _flags[:] = [version, repr(config.compiler)]
    return _flags[1]


def _device(args, device):
    """Where a function of ``args`` runs: ``device``, or the first tensor
    argument with data's, or the meta device if all are meta (nothing
    runs), or the CPU."""
    if device is not None:
        return _device_name(device)
    tensors = [a for a in args if isinstance(a, Tensor)]
    data = [a for a in tensors if _device_type(a.device) != "meta"]
    return str(data[0].device) if data else ("meta:0" if tensors else "cpu:0")


def compile(fn, device=None):
    """``fn`` compiled (``torch.compile``, ``jax.jit``): traced into a graph
    and compiled into a static plan for ``device`` on its first call with
    each input signature (the tensor arguments' dtypes and shapes, and the
    values of the other arguments but floats), which every call then runs.
    Float arguments are runtime scalars, as in ``jax.jit``: inputs of the
    plan, whose values each call passes (another value reuses the plan),
    weakly typed (each takes its tensor operand's dtype). Ints, bools and
    float fields of module arguments (a norm's ``eps``) are static, baked
    into the plan, until a call passes one another value: from then on it
    is runtime too. ``device``
    defaults to the first tensor argument with data's (the CPU without
    any).

    The compiled function owns its memory (XLA: buffer assignment over the
    whole program). Its plan places every value, its tensor arguments and
    results included, in one workspace, allocated once: each call copies
    the arguments in (from any device) and returns views of the results,
    which the next call overwrites (``.clone()`` one to keep it).

    Its weights are the tensors of its ``lumen.nn.Module`` arguments (meta
    tensors): never the caller's to allocate, they are placed on the device
    when the first compiled function taking them compiles, and every
    compiled function taking them shares that memory, read in place (a
    module argument costs no copy). Where dots that share an operand merge
    into one (``x @ w1`` and ``x @ w3``), their weights are placed side by side
    in one block, read by the merged dot, never concatenated. A call with
    meta tensor arguments compiles without running (meta results); then
    ``model.load_state_dict`` (or ``w.copy_``) writes the weights' data into
    their memory, once::

        f = lumen.compile(lambda model, x: model(x), device="mps")
        f(model, lumen.empty([seq, dim], device="meta"))  # compile: place weights
        model.load_state_dict(lumen.safetensors.load_file("model.safetensors"))
        y = f(model, x)  # each call copies x in

    With only meta tensors and no ``device``, nothing is compiled for a
    device: results are meta tensors of the right types.

    A weight the function assigns (``w.copy_(value)``, an optimizer's
    step) is written back into the weight's memory after each call; a
    module's float so assigned (a step count), into the module.

    It returns a ``Compiled``, called as ``fn`` is. ``print`` it to read
    the latest call's signature's traced program as Python (the
    ``program.py`` of ``dump_code``). ``compiled.dump_graph(path)`` writes
    the graph and plan of the latest call's signature, profiled, as an HTML
    page (``lumen.viz``); ``compiled.dump_graph(path, *args)``, those of
    ``args``' signature. ``compiled.dump_code(directory)`` writes the code
    of every kernel a call of that signature runs, in the order it runs
    them, a file each (``lumen.viz.dump_code``).
    ``compiled.deallocate_memory()`` frees the workspace of the current
    plan (the latest call's signature's) and ``compiled.allocate_memory()``
    allocates it again; the plan stays compiled.

    With ``lumen.config.compiler.neural_engine``, an MPS plan runs the large
    float16 dots of the weights the function does not write (and the
    float16 work after them) on the Apple Neural Engine, their values baked
    into Core ML programs: compiled again once a weight is written
    (``copy_``, or by another compiled function)."""
    return Compiled(fn, device)


class Compiled:
    """A function ``lumen.compile`` compiled: calling it runs the plan for
    its arguments' signature, compiling one on a new signature (see
    ``compile``). ``print`` it to read the latest signature's traced
    program; ``dump_graph`` and ``dump_code`` show its plans, and
    ``deallocate_memory`` and ``allocate_memory`` free and take back the
    current plan's workspace."""

    def __init__(self, fn, device=None):
        """Compiles ``fn`` for ``device`` (default: its tensor arguments') on its calls."""
        functools.update_wrapper(self, fn)
        self._fn = fn
        self._device = device
        self._named = None if device is None else _device_name(device)
        self._plans = {}
        self._latest = []
        self._dynamic, self._pinned, self._proven, self._seen = set(), set(), set(), {}
        self._baked = {}
        self._hosts, self._pending = {}, []
        self._fast = {}
        # Each plan's inputs with its weights placed and packed, by plan: ``(plan, weights, their ids, inputs, the
        # positions each call fills)`` (``_prepare``).
        self._resolved = {}
        # CUDA graphs by plan (``config.compiler.cuda_graphs``): each plan's graph, its staged
        # arguments, the addresses it was captured at and its outputs, or None once it cannot capture.
        self._graphs, self._warm = {}, set()
        # The signatures whose plans' workspaces `deallocate_memory` freed: their calls wait for `allocate_memory`.
        self._freed = set()

    def _prepare(self, args, walked=None):
        """The plan for ``args`` (``walked``: their ``_walk``, when the caller
        has it) and its inputs: the graph, the plan, its workspace, what
        ``fn`` returns (its outputs' structure), and the plan's inputs (the
        arguments, then the weights placed, and their blocks)."""
        target = self._named or _device(args, None)
        structure, slots, weights = walked or _walk(args)
        # An int or bool seen with two values across calls is made runtime instead of recompiling per value. Each
        # scalar's runtime flag (``_runtime``) is worked out in the same pass.
        flags = []
        for slot, value in slots:
            baked = _baked(slot, value)
            if baked and slot not in self._dynamic and slot not in self._pinned:
                if self._seen.setdefault(slot, (type(value), value)) != (type(value), value):
                    self._dynamic.add(slot)
            flags.append(not baked or slot in self._dynamic)
        scalars_key = tuple(("scalar", type(v)) if f else ("static", type(v), v) for (_, v), f in zip(slots, flags))
        key = (structure, scalars_key), target, _compiler_flags()
        result = None
        if key not in self._plans:
            result = _settled(self._fn, args, target, self._dynamic, self._pinned, self._proven)
            structure, slots, weights = _walk(args)
            runtime = _runtime(self._dynamic)
            flags = [runtime(slot, v) for slot, v in slots]
            key = _keyed(structure, slots, runtime), target, _compiler_flags()
        if result is not None:
            self._plans[key] = (*result, [])
        graph, out, written_all, drawn, _, layout, entries = self._plans[key]
        host_graph, n_hoisted, host_slots = written_all[3]
        runtime_slots = [sv for sv, f in zip(slots, flags) if f]
        raw = [Tensor.full([], _plain(v), _scalar_dtype(target, v)) for _, v in runtime_slots]
        self._pending[:] = []
        hoisted = []
        if host_graph is not None:
            if key not in self._hosts:
                self._hosts[key] = Plan(host_graph, "cpu")
            values = self._hosts[key].run(raw)
            hoisted, self._pending[:] = values[:n_hoisted], list(zip(host_slots, values[n_hoisted:]))
        from lumen import random

        of = {
            "arg": [a for a in args if isinstance(a, Tensor)],
            "scalar": raw,
            "hoisted": hoisted,
            "weight": weights,
            "rng": random._state() if drawn is not None else [],
        }
        logical = [of[kind][k] for kind, k in layout]
        self._latest[:] = [key]
        if _device_type(target) == "meta":
            if not entries:
                entries.append((Plan(graph, "meta"), None))
            return graph, entries[0][0], None, out, logical
        params = [i for i, (kind, _) in enumerate(layout) if kind == "weight"]
        # Under CUDA graphs, runtime scalars are device inputs the kernels read, so a replay reads each call's; TPU
        # kernels read every input from device memory too.
        by_value = not _graphed(target) and _device_type(target) != "tpu"
        scalars = [i for i, (kind, _) in enumerate(layout) if kind in _SCALARS] if by_value else []

        held = [id(w) for w in weights]

        def inputs_for(plan):
            """The plan's inputs for this call, or None if a packed weight block cannot be read in place. A plan's
            placed weights and packed blocks are kept (``_resolved``) and reused while a call passes the same
            weights: a weight's placement never changes once made."""
            resolved = self._resolved.get(id(plan))
            if resolved is not None and resolved[0] is plan and resolved[2] == held:
                inputs = resolved[3].copy()
                for i in resolved[4]:
                    inputs[i] = logical[i]
                return inputs
            blocks = []
            for (positions, dimension), regions in zip(plan.packed, plan.interleaved):
                block = _pack([logical[i] for i in positions], dimension, target, regions)
                if block is None:
                    return None
                blocks.append(block)
            inputs = [v._placed(target) if kind == "weight" else v for (kind, _), v in zip(layout, logical)] + blocks
            others = [i for i, (kind, _) in enumerate(layout) if kind != "weight"]
            # The weights are kept too, so no other tensor can take their ids.
            self._resolved[id(plan)] = (plan, weights, held, inputs.copy(), others)
            return inputs

        # Reuse the first cached plan whose packed weight blocks this call's weights can fill.
        for plan, workspace in entries:
            inputs = inputs_for(plan)
            if inputs is not None:
                return graph, plan, workspace, out, inputs
        packable = params if not entries else []
        written, written_scalars, written_arguments, _ = written_all
        returned = len(_tree_leaves(out))
        donate = [(params[w], returned + j) for j, w in enumerate(written)]
        plan = Plan(graph, target, donate_into=donate, parameters=params, packable=packable, scalars=scalars)
        workspace = Tensor.empty([plan.workspace_bytes], "uint8", target, alignment=plan.workspace_alignment)
        entries.append((plan, workspace))
        inputs = inputs_for(plan)
        # Weights that cannot be packed in place get a plan without packing.
        if inputs is None:
            plan = Plan(graph, target, donate_into=donate, parameters=params, scalars=scalars)
            entries[-1] = plan, workspace
            inputs = inputs_for(plan)
        return graph, plan, workspace, out, inputs

    def __call__(self, *args):
        """Run ``fn``'s plan for ``args``, compiling one for a new signature; see ``compile``."""
        # Fast path: plain tensor arguments whose signature already has a plan with nothing to write back.
        if all(type(a) is Tensor for a in args):
            hit = self._fast.get((tuple([a._signature for a in args]), _compiler_flags()))
            if hit is not None:
                plan, workspace, out, to_host, key = hit
                self._latest[:] = [key]
                if to_host is None:
                    return self._run(key, plan, workspace, list(args))[0]
                outputs = iter(zip(self._run(key, plan, workspace, list(args)), to_host))

                def returned(t):
                    """The next plan output for traced output ``t``: copied to the host if ``t`` was on the CPU,
                    and named and placed as ``t``."""
                    value, host = next(outputs)
                    return _returned(value.cpu() if host else value, t)

                return _tree_map(returned, out)
        walked = _walk(args)
        graph, plan, workspace, out, inputs = self._prepare(args, walked)
        if self._latest[0] in self._freed:
            raise RuntimeError(
                f"{self._fn.__name__}: the plan for these arguments has its memory freed (deallocate_memory); "
                "call allocate_memory() first"
            )
        ran = not (workspace is None or any(isinstance(a, Tensor) and _device_type(a.device) == "meta" for a in args))
        if ran and plan.neural_engine:
            versions = [w._version for w in walked[2]]
            if self._baked.get(id(plan)) != versions:
                plan._invalidate_neural_engine()
                self._baked[id(plan)] = versions
        if not ran:
            outputs = [
                Tensor.empty(list(shape), dtype, "meta") for dtype, shape in map(graph.type_of, graph.outputs())
            ]
        else:
            outputs = self._run(self._latest[0], plan, workspace, inputs)
        outputs = iter(outputs)

        to_host = []

        def result_of(t):
            """The next plan output for traced output ``t``, copied to the host when ``t`` is a CPU value,
            and named and placed as ``t``."""
            value = next(outputs)
            host = ran and _device_type(t.device) == "cpu" and _device_type(value.device) != "cpu"
            to_host.append(host)
            return _returned(value.cpu() if host else value, t)

        result = _tree_map(result_of, out)
        if ran and all(type(a) is Tensor for a in args):
            written, written_scalars, written_arguments, host = self._plans[self._latest[0]][2]
            drawn = self._plans[self._latest[0]][3]
            plain = host[0] is None and not (written or written_scalars or written_arguments or drawn is not None)
            if plain and not plan.neural_engine and len(inputs) == len(args):
                signature = tuple([a._signature for a in args])
                lone = (
                    isinstance(out, TracedTensor)
                    and out.names is None
                    and out.placement is None
                    and to_host == [False]
                )
                self._fast[signature, _compiler_flags()] = (
                    plan,
                    workspace,
                    out,
                    None if lone else to_host,
                    self._latest[0],
                )
        # Write assigned weights, scalars and arguments back, and advance the random stream.
        if ran:
            weights = walked[2]
            written, written_scalars, written_arguments, _ = self._plans[self._latest[0]][2]
            target = self._latest[0][1]
            for k, value in zip(written, outputs):
                w = weights[k]
                memory = w._placed(target) if w._is_parameter else w
                if value.storage_id != memory.storage_id:
                    w.copy_(value)
                elif w._is_parameter:
                    w._mark_written()
            for (i, path), value in zip(written_scalars, outputs):
                nn.assign(args[i], path, _python(value, nn.at(args[i], path)))
            for (i, path), value in self._plans[self._latest[0]][4]:
                nn.assign(args[i], path, value)
            for (i, path), value in self._pending:
                nn.assign(args[i], path, _python(value, nn.at(args[i], path)))
            arguments = [a for a in args if isinstance(a, Tensor)]
            for k, value in zip(written_arguments, outputs):
                arguments[k].copy_(value)
            drawn = self._plans[self._latest[0]][3]
            if drawn is not None:
                from lumen import random

                random._advance(drawn)
        return result

    def _run(self, key, plan, workspace, inputs):
        """``plan.run_in(workspace, inputs)`` for signature ``key``; on CUDA with
        ``config.compiler.cuda_graphs``, a plan a graph can capture
        (``_capturable``) runs as usual on its first call, is captured on its
        second, its arguments copied into device buffers of its own and its
        runtime scalars into a device vector per dtype, and from then on
        replays: each call copies them in (a copy a vector) and launches the
        graph, then writes back as usual. Weights and the
        workspace are read where they were captured; when one moves, the plan
        is captured again. While the profiler times CUDA, a replay runs in a
        ``CUDA graph`` range, each kernel timed under the step that launched
        it; while it records the host alone, calls run uncaptured, so its
        trace has their steps."""
        record = self._graphs.get(id(plan), ())
        if record is None or not self._capturable(key, plan):
            return plan.run_in(workspace, inputs)
        from lumen.profiler import _C as profiler

        if profiler._profiler_enabled() and not profiler._profiler_cuda_enabled():
            return plan.run_in(workspace, inputs)
        from lumen.tensor import tensor

        layout = self._plans[key][5]
        args = [i for i, (kind, _) in enumerate(layout) if kind == "arg"]
        scalars = [i for i, (kind, _) in enumerate(layout) if kind in _SCALARS]
        staged = set(args + scalars)
        fixed = [workspace.data_ptr()] + [t.data_ptr() for i, t in enumerate(inputs) if i not in staged]

        def stage(buffers, vectors, graph=None):
            """Copies this call's arguments into ``buffers`` and its runtime scalars into ``vectors``
            (``(positions, vector)`` per dtype), one copy a vector: on ``graph``'s stream when given,
            so the host doesn't wait for its last replay."""
            copy = (lambda dst, src: dst.copy_(src)) if graph is None else graph.stage
            for i, buffer in zip(args, buffers):
                copy(buffer, inputs[i] if inputs[i].is_contiguous() else inputs[i].contiguous())
            for positions, vector in vectors:
                copy(vector, tensor([inputs[i].item() for i in positions], dtype=vector.dtype))

        if record and record[3] == fixed:
            graph, buffers, vectors, _, outputs = record
            stage(buffers, vectors, graph)
            if profiler._profiler_enabled():
                from lumen.profiler import record_function

                with record_function("CUDA graph"):
                    graph.replay()
            else:
                graph.replay()
            return outputs
        if id(plan) not in self._warm:
            # The first call compiles the plan's kernels, which capturing cannot.
            self._warm.add(id(plan))
            return plan.run_in(workspace, inputs)
        from lumen.codegen.devices import triton
        from lumen.runtime.stream._C import CudaGraph

        self._graphs.pop(id(plan), None)
        buffers = [Tensor.empty(list(inputs[i].to_local().shape), inputs[i].dtype, key[1]) for i in args]
        by_dtype = {}
        for i in scalars:
            by_dtype.setdefault(inputs[i].dtype, []).append(i)
        vectors = [(positions, Tensor.empty([len(positions)], dtype, key[1])) for dtype, positions in by_dtype.items()]
        stage(buffers, vectors)
        captured = list(inputs)
        for i, buffer in zip(args, buffers):
            captured[i] = buffer
        for positions, vector in vectors:
            for j, i in enumerate(positions):
                captured[i] = vector.select(0, j)
        graph = CudaGraph(key[1])
        try:
            with triton.on_stream(graph.stream):
                outputs = plan.run_in(workspace, captured)
            graph.end()
        except BaseException as e:
            # Dropping the graph ends its capture, so lumen launches on its own stream again.
            del graph
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            self._graphs[id(plan)] = None
            warnings.warn(f"{self._fn.__name__}: a CUDA graph could not capture its plan, which runs uncaptured: {e}")
            return plan.run_in(workspace, inputs)
        graph.replay()
        self._graphs[id(plan)] = graph, buffers, vectors, fixed, outputs
        return outputs

    def _capturable(self, key, plan):
        """Whether a CUDA graph may capture ``plan``, signature ``key``'s:
        its calls replay as graphs (``_graphed``, which compiled its runtime
        scalars as device inputs) and ``plan.capturable``."""
        return _graphed(key[1]) and plan.capturable

    def dump_graph(self, path, *args, device=None, runs=5, json_path=None, fragment=False):
        """Write the graph and plan for ``args``' signature (default: the
        latest call's; meta tensors trace it without data) to ``path`` as an
        HTML page, compiled for and profiled on ``device`` (default: the
        function's) over ``runs`` runs on new tensors of the signature's
        types; ``json_path`` also gets the page's data, which is returned.
        ``fragment`` leaves out the doctype, for a host that wraps the page
        (a published artifact)."""
        graph, plan, target, inputs, workspace, scalars = self._planned("dump_graph", args, device)
        from lumen import viz

        data = viz.collect(
            graph,
            plan,
            inputs,
            title=self._fn.__name__,
            runs=runs,
            device=target,
            run=lambda: plan.run_in(workspace, inputs),
            scalars=scalars,
        )
        viz.write(data, path, json_path=json_path, fragment=fragment)
        return data

    def dump_code(self, directory, *args, device=None):
        """Write the code of every kernel the plan for ``args`` (default: the latest call's) runs to ``directory``."""
        graph, plan, target, inputs, workspace, _ = self._planned("dump_code", args, device)
        from lumen import viz

        return viz.dump_code(graph, plan, lambda: plan.run_in(workspace, inputs), target, directory)

    def __repr__(self):
        """The latest call's signature's traced program as Python: the ``program.py`` of ``dump_code``."""
        if not self._latest:
            return f"<lumen.compile of {self._fn.__name__}: not called yet, so nothing is traced>"
        from lumen import viz

        return viz.program_source(self._plans[self._latest[0]][0])

    def deallocate_memory(self):
        """Frees the workspace of the current plan, the latest call's
        signature's, back to its device's allocator. The plan stays
        compiled and the plans of other signatures keep theirs; the
        weights, shared with their modules and other compiled functions,
        stay placed. Results of earlier calls are views of the workspace
        and keep it until they go. Calls with that signature raise until
        ``allocate_memory``."""
        if not self._latest or _device_type(self._latest[0][1]) == "meta":
            return
        key = self._latest[0]
        entries = self._plans[key][6]
        for plan, _ in entries:
            self._graphs.pop(id(plan), None)
        entries[:] = [(plan, None) for plan, _ in entries]
        self._fast = {k: v for k, v in self._fast.items() if v[4] != key}
        self._freed.add(key)

    def allocate_memory(self):
        """Allocates the current plan's workspace again, after ``deallocate_memory`` freed it."""
        if not self._latest or self._latest[0] not in self._freed:
            return
        key = self._latest[0]
        target = key[1]
        entries = self._plans[key][6]
        entries[:] = [
            (plan, Tensor.empty([plan.workspace_bytes], "uint8", target, alignment=plan.workspace_alignment))
            for plan, _ in entries
        ]
        self._freed.discard(key)

    def _planned(self, name, args, device):
        """Graph, a fresh plan on ``device``, ones-filled inputs and a workspace for ``args``' signature, for ``name``."""
        if args:
            self._prepare(args)
        elif not self._latest:
            raise RuntimeError(f"{name}: call {self._fn.__name__} first, or pass it arguments to trace")
        ((_, target, _),) = self._latest
        graph, _, _, _, _, layout, _ = self._plans[self._latest[0]]
        target = _device_name(device or self._device or (target if _device_type(target) != "meta" else "cpu"))
        types = [graph.type_of(v) for v in graph.inputs()]
        params = [i for i, (kind, _) in enumerate(layout) if kind == "weight"]
        scalars = [i for i, (kind, _) in enumerate(layout) if kind in ("scalar", "hoisted", "rng")]
        plan = Plan(graph, target, parameters=params, packable=params, scalars=scalars)
        inputs = [Tensor.ones(list(shape), dtype, target) for dtype, shape in types]
        for positions, dimension in plan.packed:
            dtype, shape = types[positions[0]]
            shape = list(shape)
            shape[dimension] = sum(types[i][1][dimension] for i in positions)
            inputs.append(Tensor.ones(shape, dtype, target))
        workspace = Tensor.empty([plan.workspace_bytes], "uint8", target, alignment=plan.workspace_alignment)
        return graph, plan, target, inputs, workspace, scalars


def make_graph(fn):
    """A function returning the graph ``fn`` traces to on the given
    arguments (``jax.make_jaxpr``), which may be meta tensors; ``print`` it
    to read it. Its runtime scalars are portable (``_scalar_dtype``): the
    graph compiles for any device."""

    @functools.wraps(fn)
    def graph(*args):
        """The graph ``fn`` traces to on ``args``."""
        return _settled(fn, args, _device(args, None), set(), set(), set(), portable=True, split=False)[0]

    return graph
