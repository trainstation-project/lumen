from typing import Any, Callable, Sequence

from lumen.tensor.names import Axes, AxisType


class ModuleWalk:
    """One module argument's walk, cached (by ``Walker``) while its lists hold the same elements and its fields the
    same values."""


class Walker:
    """The tracer's walk over a compiled call's arguments (``tracer._walk``)."""

    def __init__(
        self,
        module: type,
        scalar: Callable[[Any], bool],
        marker: Any,
        fields: Callable[[type], tuple[str, ...]],
        structure: Callable[[tuple], tuple],
        walks: Any,
    ) -> None:
        """A walker using the module class, the scalar test (``nn.is_scalar``), the scalar marker, the field names
        of a module class, the cached structure's class and the cache of module walks (a ``WeakKeyDictionary``)."""

    def walk(self, args: tuple) -> tuple[tuple[tuple, tuple[int, ...]], list[tuple[tuple[int, tuple], Any]], list]:
        """``((structure, shared), slots, weights)`` of ``args``: their structure (a marker at each scalar) with
        which module tensors share storage, each scalar's ``((argument, path), value)``, and the modules' weights,
        each once, in order. A module argument's walk is cached and only its scalars re-read while it holds."""


def bind(name: str, *operands: Any, **params: Any) -> Any:
    """Record ``name(*operands, **params)`` in the graph being traced; its result is named from the
    operands' names (``Primitive::names``). With a sharded operand, it runs on the local shards after the
    collectives its strategy needs, and its result is placed (``sharding``)."""


def add(x: Any, y: Any) -> Any:
    """Elementwise ``x + y``."""


def sub(x: Any, y: Any) -> Any:
    """Elementwise ``x - y``."""


def mul(x: Any, y: Any) -> Any:
    """Elementwise ``x * y``."""


def div(x: Any, y: Any) -> Any:
    """Division; truncating for integers."""


def max(x: Any, y: Any) -> Any:
    """Elementwise maximum, propagating NaN."""


def eq(x: Any, y: Any) -> Any:
    """Elementwise ``x == y`` as bool."""


def lt(x: Any, y: Any) -> Any:
    """Elementwise ``x < y`` as bool."""


def neg(x: Any) -> Any:
    """Elementwise ``-x``."""


def exp(x: Any) -> Any:
    """Elementwise ``e**x``."""


def log(x: Any) -> Any:
    """Elementwise natural logarithm."""


def sqrt(x: Any) -> Any:
    """Elementwise square root."""


def tanh(x: Any) -> Any:
    """Elementwise hyperbolic tangent."""


def logistic(x: Any) -> Any:
    """Elementwise sigmoid ``1 / (1 + e**-x)``."""


def cast(x: Any, new_dtype: Any) -> Any:
    """``x`` converted elementwise to ``new_dtype``."""


def select(pred: Any, on_true: Any, on_false: Any) -> Any:
    """``on_true`` where the bool ``pred`` holds, else ``on_false``."""


def reduce_sum(x: Any, axes: Any, accum_dtype: Any) -> Any:
    """The sum over ``axes``, accumulated in ``accum_dtype``, the result's
    dtype: ``x``'s, or ``float32`` for floats narrower than it."""


def reduce_max(x: Any, axes: Any) -> Any:
    """The maximum over ``axes``, in ``x``'s dtype."""


def cumsum(x: Any, axis: Any, reverse: Any, accum_dtype: Any) -> Any:
    """The inclusive cumulative sum along ``axis`` (from its end if
    ``reverse``), accumulated in ``accum_dtype``, the result's dtype: ``x``'s,
    or ``float32`` for floats narrower than it (``lax.cumsum``)."""


def dot_general(lhs: Any, rhs: Any, dimension_numbers: Any, accum_dtype: Any) -> Any:
    """``dimension_numbers = ((lhs_contracting, rhs_contracting),
    (lhs_batch, rhs_batch))``; the result's dimensions are the batch
    dimensions, then the free ones of ``lhs``, then those of ``rhs``. It
    accumulates in ``accum_dtype`` (the operands', or ``float32`` for floats
    narrower than it), the result's dtype: a narrower one is a ``cast``
    after it."""


def host_wait(x: Any) -> Any:
    """``x``, once the device has finished all work queued before it: the
    host blocks until then (PyTorch: ``torch.cuda.synchronize``). In place:
    no copy."""


def device_wait(x: Any) -> Any:
    """``x``, once the asynchronous work producing it (a collective) has finished: the device's later work
    waits for it, the host doesn't (PyTorch's ``wait_tensor`` after a functional collective). In place: no
    copy."""


def all_reduce(x: Any, op: Any, ranks: Any) -> Any:
    """``x`` combined across the processes ``ranks`` with ``op`` (``"sum"``, ``"max"`` or ``"min"``); every one
    of them gets the result (PyTorch's functional ``all_reduce``; NCCL's ``ncclAllReduce`` on CUDA)."""


def all_gather(x: Any, ranks: Any) -> Any:
    """Every process in ``ranks``'s ``x`` stacked along a new leading axis, in ``ranks``' order (``ncclAllGather``)."""


def reduce_scatter(x: Any, op: Any, ranks: Any) -> Any:
    """``x`` (a leading axis of one row per process in ``ranks``) combined across them with ``op``; the process at
    position ``r`` of ``ranks`` gets row ``r`` (``ncclReduceScatter``)."""


def all_to_all(x: Any, ranks: Any) -> Any:
    """Rows of ``x``'s leading axis (one per process in ``ranks``) exchanged: the process at position ``r`` gets,
    as row ``j``, row ``r`` of the process at position ``j`` (PyTorch's ``all_to_all_single``)."""


def broadcast(x: Any, root: Any, ranks: Any) -> Any:
    """Process ``root``'s ``x``, given to every process in ``ranks`` (``ncclBroadcast``)."""


def reduce(x: Any, op: Any, root: Any, ranks: Any) -> Any:
    """``x`` combined across ``ranks`` with ``op`` on process ``root``; zeros on the others (``ncclReduce``)."""


def gather_to(x: Any, root: Any, ranks: Any) -> Any:
    """Every process in ``ranks``'s ``x`` stacked along a new leading axis, in ``ranks``' order, on process
    ``root``; zeros on the others."""


def scatter_from(x: Any, root: Any, ranks: Any) -> Any:
    """Row ``r`` of process ``root``'s ``x`` (a leading axis of one row per process in ``ranks``) for the process
    at position ``r``; the other processes' ``x`` is not read."""


def send(x: Any, peer: Any, ranks: Any) -> Any:
    """Sends ``x`` to process ``peer`` of the group ``ranks``; returns an empty token (``ncclSend``)."""


def recv(shape: Any, dtype: Any, peer: Any, ranks: Any) -> Any:
    """A ``dtype`` tensor of ``shape`` received from process ``peer`` of the group ``ranks`` (``ncclRecv``)."""


def to_host(x: Any) -> Any:
    """``x`` copied to the host (``Tensor.cpu``): the plan's step waits for
    it and copies it there (none on the CPU), its result if returned; the
    steps after it read it on the plan's device."""


def to_device(x: Any) -> Any:
    """``x``, a host value, copied to the plan's device (``Tensor.to``): in
    stream order, the host not waiting; a device value as it is."""


def reshape(x: Any, new_sizes: Any) -> Any:
    """``x``'s elements in row-major order with shape ``new_sizes``."""


def broadcast_in_dim(x: Any, shape: Any, broadcast_dimensions: Any) -> Any:
    """Operand dimension ``i`` becomes result dimension
    ``broadcast_dimensions[i]`` (size 1, or the result's size)."""


def transpose(x: Any, permutation: Any) -> Any:
    """``x`` with result dimension ``i`` taken from operand dimension ``permutation[i]``."""


def swap_pairs(x: Any, distance: Any = 1) -> Any:
    """``x`` with each last-axis element ``j`` swapped with ``j ^ distance`` (a power of two; the last axis a multiple
    of twice it): with 1, each adjacent pair; with ``d / 2``, the two halves of each ``d`` elements."""


def slice(x: Any, start_indices: Any, limit_indices: Any) -> Any:
    """The elements from ``start_indices`` up to ``limit_indices``
    (exclusive) in each dimension (``lax.slice``, unit strides)."""


def dynamic_slice(x: Any, start_indices: Any, slice_sizes: Any) -> Any:
    """The ``slice_sizes`` block of ``x`` at ``start_indices`` (one integer
    scalar, or int, a dimension, read when it runs), each clamped so the
    block is inside ``x`` (``lax.dynamic_slice``)."""


def dynamic_update_slice(x: Any, update: Any, start_indices: Any) -> Any:
    """``x`` with the block ``update`` written at ``start_indices`` (as
    :func:`dynamic_slice`'s) (``lax.dynamic_update_slice``); where nothing
    reads ``x`` after it, written in ``x``'s memory alone (in place: a
    donated input's, a weight assigned with ``copy_``)."""


def gather(x: Any, indices: Any, axis: Any) -> Any:
    """``x``'s entries along ``axis`` that ``indices`` (int32 or int64, any
    shape) pick: ``x``'s shape with ``axis`` replaced by the indices'
    (``jnp.take``; MLX's ``take``, ``weight[ids]``), each index in the axis
    (one out of it the program's error)."""


def take_along_axis(x: Any, indices: Any, axis: Any) -> Any:
    """``x``'s entries along ``axis`` at ``indices`` (integers of ``x``'s
    rank, no larger but along ``axis``), the others where they are
    (``jnp.take_along_axis``, ``torch.gather``)."""


def scatter_add(x: Any, indices: Any, updates: Any, axis: Any) -> Any:
    """``x`` with ``updates`` (shaped as :func:`gather` of it at ``indices``)
    added at the entries along ``axis`` the indices pick, in range as the
    gather's (``lax.scatter_add``): a gather's gradient. Where nothing reads
    ``x`` after it, added in ``x``'s memory (in place)."""


def _custom_call(operands: Any, name: Any, kernel: Any, mutated: Any, overlappable: Any = ()) -> list[Any]:
    """Custom op ``name`` (``lumen.custom_op``), function ``kernel`` (its
    handle) on ``operands``, mutating those at ``mutated``, each ``(m, j)``
    of ``overlappable`` the mutated operand ``m`` perhaps in operand ``j``'s
    memory: their new values."""


def concatenate(operands: Any, dimension: Any) -> Any:
    """``operands`` one after another along ``dimension``, their other
    dimensions equal (``lax.concatenate``)."""


def full(shape: Any, fill_value: Any, dtype: Any) -> Any:
    """A tensor of ``shape`` and ``dtype`` filled with ``fill_value``."""


def random_bits(seed: Any, start: Any, shape: Any, offset: Any) -> Any:
    """uint32 random bits of ``shape``: Philox4x32-10 keyed by ``seed``,
    element ``i`` at counter ``start`` plus ``offset`` plus ``i`` (``seed``
    and ``start``: uint64 scalars; XLA's ``RngBitGenerator``, PyTorch's
    ``philox_rand``)."""


def linear_cross_entropy(h: Any, w: Any, target: Any) -> Any:
    """Each row of ``h`` ``[B, D]``'s logits ``h · wᵀ`` (``w`` ``[V, D]``,
    accumulated in float32, never stored) reduced to their log-sum-exp and
    the logit of its class (``target`` ``[B]``, int32 or int64): float32
    ``[B, 2]``, ``[lse, logit]`` a row (Cut Cross-Entropy's forward)."""


def iota(dtype: Any, shape: Any, dimension: Any) -> Any:
    """The index along ``dimension`` (``lax.broadcasted_iota``)."""


def sin(x: Any) -> Any:
    """Elementwise sine."""


def cos(x: Any) -> Any:
    """Elementwise cosine."""


def tan(x: Any) -> Any:
    """Elementwise tangent."""


def asin(x: Any) -> Any:
    """Elementwise arcsine."""


def acos(x: Any) -> Any:
    """Elementwise arccosine."""


def atan(x: Any) -> Any:
    """Elementwise arctangent."""


def sinh(x: Any) -> Any:
    """Elementwise hyperbolic sine."""


def cosh(x: Any) -> Any:
    """Elementwise hyperbolic cosine."""


def asinh(x: Any) -> Any:
    """Elementwise inverse hyperbolic sine."""


def acosh(x: Any) -> Any:
    """Elementwise inverse hyperbolic cosine."""


def atanh(x: Any) -> Any:
    """Elementwise inverse hyperbolic tangent."""


def floor(x: Any) -> Any:
    """Elementwise round toward negative infinity."""


def ceil(x: Any) -> Any:
    """Elementwise round toward positive infinity."""


def round(x: Any) -> Any:
    """Elementwise round to nearest integer value."""


def log1p(x: Any) -> Any:
    """Elementwise ``log(1 + x)``, accurate near zero."""


def expm1(x: Any) -> Any:
    """Elementwise ``e**x - 1``, accurate near zero."""


def exp2(x: Any) -> Any:
    """Elementwise ``2**x``."""


def log2(x: Any) -> Any:
    """Elementwise base-2 logarithm."""


def rsqrt(x: Any) -> Any:
    """Elementwise ``1 / sqrt(x)``."""


def cbrt(x: Any) -> Any:
    """Elementwise cube root."""


def erf_inv(x: Any) -> Any:
    """Elementwise inverse error function."""


def is_finite(x: Any) -> Any:
    """Elementwise bool: neither infinite nor NaN."""


def abs(x: Any) -> Any:
    """Elementwise absolute value."""


def sign(x: Any) -> Any:
    """Elementwise sign: -1, 0 or 1 (NaN for NaN)."""


def not_(x: Any) -> Any:
    """Elementwise logical not for bool, bitwise not for integers."""


def population_count(x: Any) -> Any:
    """Elementwise number of set bits."""


def clz(x: Any) -> Any:
    """Elementwise number of leading zero bits."""


def pow(x: Any, y: Any) -> Any:
    """Elementwise ``x**y``."""


def rem(x: Any, y: Any) -> Any:
    """Elementwise remainder with the sign of ``x`` (C ``fmod``)."""


def min(x: Any, y: Any) -> Any:
    """Elementwise minimum, propagating NaN."""


def and_(x: Any, y: Any) -> Any:
    """Elementwise logical and for bool, bitwise and for integers."""


def or_(x: Any, y: Any) -> Any:
    """Elementwise logical or for bool, bitwise or for integers."""


def xor(x: Any, y: Any) -> Any:
    """Elementwise logical xor for bool, bitwise xor for integers."""


def shift_left(x: Any, y: Any) -> Any:
    """Elementwise ``x << y``."""


def shift_right_logical(x: Any, y: Any) -> Any:
    """Elementwise ``x >> y`` filling with zeros."""


def shift_right_arithmetic(x: Any, y: Any) -> Any:
    """Elementwise ``x >> y`` filling with the sign bit."""


def nextafter(x: Any, y: Any) -> Any:
    """Elementwise next representable value after ``x`` toward ``y``."""


def reduce_precision(x: Any, exponent_bits: Any, mantissa_bits: Any) -> Any:
    """``x`` rounded to a float of ``exponent_bits`` and ``mantissa_bits``,
    of its dtype."""


class Trace:
    """One open trace (``tracer.tracing``): the graph its ops record into (a ``Graph``, or a graph-like such as a
    ``lumen.kernels.pallas`` kernel), its device, the host graph its scalars' math runs on (a ``_Host``, or None),
    its random state (``{"state", "drawn"}``), its tape and the leaves ``.backward()`` differentiates, the values kept
    for their effect alone (``effects``), and its values' source lines (``sources``)."""

    graph: Any
    device: Any
    host: Any
    rng: dict[str, Any]
    tape: list
    leaves: list
    effects: list
    sources: dict[int, tuple[str, int]]


def enter(
    graph: Any,
    device: Any = None,
    sources: dict | None = None,
    tape: list | None = None,
    leaves: list | None = None,
    host: Any = None,
) -> Trace:
    """Opens a trace into ``graph`` (innermost from now on) and pushes its tape; returns it."""


def exit() -> None:
    """Closes the innermost trace and pops its tape."""


def current_trace() -> Trace | None:
    """The innermost open trace, None outside one."""


def current_graph() -> Any:
    """The graph being traced into; raises outside ``lumen.compile``."""


def enter_scope(name: str) -> None:
    """Opens ``record_function`` range ``name`` in the trace's graph, if one is being traced: the nodes traced until it
    closes are in it."""


def exit_scope() -> None:
    """Closes the innermost ``record_function`` range of the trace's graph, if one is being traced."""


def push_tape(tape: list) -> None:
    """Opens ``tape``: each node traced from now on is appended to it, ``(name, inputs, params, var)``."""


def pop_tape() -> None:
    """Closes the innermost tape."""


def swap_tapes(tapes: list[list]) -> tuple[list, ...]:
    """Makes ``tapes`` the open tapes; returns the ones open before."""


class TracedTensor:
    """A value of the graph being traced, standing in for a tensor inside a
    function passed to ``lumen.compile``. It has a dtype and shape but no
    data; its methods record primitives into the graph.

    Its axes may have names (``names``: a tuple of strings, one per axis,
    unique; None, the default, for an unnamed tensor). Every method and
    ``lumen.functional`` op taking a dimension then also takes a name, and
    elementwise ops broadcast named operands by name (``_broadcast``). Each
    primitive names its result from its operands' (``Primitive::names``), so
    names cost nothing when the plan runs.

    It may be sharded over a device mesh (``placement``: a ``Sharding`` of
    ``lumen/tensor/placements.py``; None, the default, for a local value):
    its ``shape`` is then the global one and its graph value this process's
    local shard. Each primitive on sharded operands runs on the local
    shards after the collectives its cheapest strategy needs (``sharding``,
    PyTorch DTensor's propagation)."""

    graph: Any
    names: tuple[str, ...] | None
    placement: Any
    dtype: str
    shape: tuple[int, ...]
    weak: bool
    grad: TracedTensor | None
    device: Any
    recipe: Any

    def __init__(self, graph: Any, var: Any, device: Any = None) -> Any:
        """A traced value ``var`` of ``graph`` on ``device`` (default: the trace's)."""

    @property
    def var(self) -> Any:
        """Its value in the graph. A view's is derived again from its base's
        once the base, or another of its views, is assigned (``copy_``),
        as torch's view of a tensor modified in place reads the change."""

    def __repr__(self) -> Any:
        """The value's graph variable, dtype and shape, its axes' names if it has them, and its placement if
        it is sharded."""

    def __bool__(self) -> Any:
        """Raises: a traced value has no data to branch on."""

    @property
    def ndim(self) -> Any:
        """Number of dimensions."""

    def dim(self) -> Any:
        """Number of dimensions (torch's ``dim()``)."""

    def size(self, dim: AxisType | None = None) -> Any:
        """The shape, or the size of dimension ``dim`` (a position or an axis name)."""

    def dim_of(self, name: str) -> Any:
        """The position of axis ``name``; a KeyError if it has none."""

    def rename(self, *names: Any, **mapping: Any) -> Any:
        """It with its axes named ``names``, one per axis (a lone None drops
        the names), or renamed by ``mapping`` (old name to new): no op, a
        view of it (torch's ``rename``)."""

    def refine_names(self, *names: Any) -> Any:
        """It named ``names`` if it is unnamed; a named tensor must have them already (torch's ``refine_names``)."""

    def align_to(self, *order: Any) -> Any:
        """It with its axes in ``order`` (names; one ``...`` stands for the
        others in their order): a transpose, none if they are in order
        already."""

    @property
    def placements(self) -> Any:
        """Its placement on each mesh dimension (a tuple), or None for a local value (DTensor's ``placements``)."""

    @property
    def device_mesh(self) -> Any:
        """The mesh it is sharded over, or None for a local value (DTensor's ``device_mesh``)."""

    def distribute(self, mesh: Any, placements: Any) -> Any:
        """It, a global value every process holds, placed over ``mesh`` by ``placements`` (one
        ``Shard``, ``Replicate`` or ``Partial`` per mesh dimension): this process keeps its shard
        (DTensor's ``distribute_tensor``)."""

    def to_local(self) -> Any:
        """Its local shard, a local value (DTensor's ``to_local``): no op."""

    def full_tensor(self) -> Any:
        """The whole global value on every process, a local value: its shards gathered and its partial
        values reduced (DTensor's ``full_tensor``)."""

    def redistribute(self, device_mesh: Any = None, placements: Any = None) -> Any:
        """It placed by ``placements`` instead (over its own mesh: ``device_mesh``, if given, must be it),
        through the collectives that takes (DTensor's ``redistribute``)."""

    def numel(self) -> Any:
        """Number of elements."""

    def __len__(self) -> Any:
        """Size of the first dimension; raises for a 0-d tensor."""

    def __add__(self, other: Any) -> Any: ...

    def __radd__(self, other: Any) -> Any: ...

    def __sub__(self, other: Any) -> Any: ...

    def __rsub__(self, other: Any) -> Any: ...

    def __mul__(self, other: Any) -> Any: ...

    def __rmul__(self, other: Any) -> Any: ...

    def __eq__(self, other: Any) -> Any: ...

    def __ne__(self, other: Any) -> Any: ...

    def __lt__(self, other: Any) -> Any: ...

    def __le__(self, other: Any) -> Any: ...

    def __gt__(self, other: Any) -> Any: ...

    def __ge__(self, other: Any) -> Any: ...

    def __truediv__(self, other: Any) -> Any:
        """``self / other`` (float division)."""

    def __rtruediv__(self, other: Any) -> Any:
        """``other / self`` (float division)."""

    def __neg__(self) -> Any:
        """Elementwise negation."""

    def __and__(self, other: Any) -> Any: ...

    def __rand__(self, other: Any) -> Any: ...

    def __or__(self, other: Any) -> Any: ...

    def __ror__(self, other: Any) -> Any: ...

    def __xor__(self, other: Any) -> Any: ...

    def __rxor__(self, other: Any) -> Any: ...

    def __lshift__(self, other: Any) -> Any: ...

    def __rlshift__(self, other: Any) -> Any: ...

    def __rshift__(self, other: Any) -> Any: ...

    def __rrshift__(self, other: Any) -> Any: ...

    def __mod__(self, other: Any) -> Any: ...

    def __rmod__(self, other: Any) -> Any: ...

    def __floordiv__(self, other: Any) -> Any: ...

    def __rfloordiv__(self, other: Any) -> Any: ...

    def __pow__(self, other: Any) -> Any:
        """``self ** other``."""

    def __rpow__(self, other: Any) -> Any:
        """``other ** self``."""

    def __invert__(self) -> Any:
        """Logical not for bools, bitwise not for integers."""

    def __abs__(self) -> Any:
        """Elementwise absolute value."""

    def copy_(self, value: Any) -> Any:
        """Assign ``value`` (of its type) to it, in place (torch's ``copy_``):
        every reference to it reads ``value`` from here on, and so does
        every view of the same tensor (a view's part of its base). A
        module's weight or a tensor argument so assigned is written back
        into it after each call of the compiled function (an optimizer's
        step)."""

    def _assign(self, value: Any, op: Any) -> Any:
        """Assign ``value``, ``op`` of it computed out of place, as torch's
        in-place ``op``: of its shape (the other operand broadcast to it,
        never it to the other's) and dtype."""

    def add_(self, other: Any, alpha: Any = 1) -> Any:
        """In-place ``self += alpha * other``."""

    def sub_(self, other: Any, alpha: Any = 1) -> Any:
        """In-place ``self -= alpha * other``."""

    def mul_(self, other: Any) -> Any:
        """In-place ``self *= other``."""

    def div_(self, other: Any) -> Any:
        """In-place ``self /= other``."""

    def neg_(self) -> Any:
        """In-place negation."""

    def exp_(self) -> Any:
        """In-place ``exp`` of a float tensor."""

    def log_(self) -> Any:
        """In-place natural log of a float tensor."""

    def sqrt_(self) -> Any:
        """In-place square root of a float tensor."""

    def tanh_(self) -> Any:
        """In-place ``tanh`` of a float tensor."""

    def sigmoid_(self) -> Any:
        """In-place logistic sigmoid of a float tensor."""

    def relu_(self) -> Any:
        """In-place ``max(self, 0)``."""

    def clamp_(self, min: Any = None, max: Any = None) -> Any:
        """In-place clamp to ``[min, max]``; either bound may be None but not both."""

    def clamp_min_(self, min: Any) -> Any:
        """In-place lower clamp."""

    def clamp_max_(self, max: Any) -> Any:
        """In-place upper clamp."""

    def uniform_(self, from_: Any = 0.0, to: Any = 1.0) -> Any:
        """Fill it with uniform random numbers in ``[from_, to)``
        (``Tensor.uniform_``, its ``from`` here ``from_``), drawn from the
        generator (``lumen.random``): a weight so filled inside a compiled
        function is written back after the call (an initialization)."""

    def zero_(self) -> Any:
        """Fill it with zeros (False for bool)."""

    def fill_(self, value: Any) -> Any:
        """Fill it with the 0-d ``value``, a scalar or tensor of its dtype."""

    def masked_fill_(self, mask: Any, value: Any) -> Any:
        """``value`` where ``mask`` (a bool tensor broadcast to it)."""

    def __iadd__(self, other: Any) -> Any:
        """``self += other``, in place."""

    def __isub__(self, other: Any) -> Any:
        """``self -= other``, in place."""

    def __imul__(self, other: Any) -> Any:
        """``self *= other``, in place."""

    def __itruediv__(self, other: Any) -> Any:
        """``self /= other``, in place."""

    def __setitem__(self, key: Any, value: Any) -> Any:
        """``x[key] = value``: the indexed view of it assigned ``value`` (a
        Python scalar, or a tensor of its dtype broadcast to the view)."""

    def backward(self, gradient: Any = None) -> Any:
        """Its gradient (``gradient``: its cotangent, aligned to it by name
        if both are named; for a scalar, 1 by default) with respect to the
        traced function's tensor arguments and its modules' weights, added
        to their ``.grad``, named as they are (``torch.Tensor.backward``,
        within the trace: return them). As ``lumen.grad`` computes it."""

    def __matmul__(self, other: Any) -> Any:
        """Raises: matmul needs explicit dtypes, through ``lumen.functional.matmul``."""

    def __rmatmul__(self, other: Any) -> Any:
        """Raises: matmul needs explicit dtypes, through ``lumen.functional.matmul``."""

    def to(
        self, *args: Any, dtype: Any = None, device: Any = None, non_blocking: Any = False, copy: Any = False
    ) -> Any:
        """It converted to ``dtype`` and/or on ``device`` (``Tensor.to``: a
        dtype, a device, both, or another tensor, whose dtype it takes): on
        the CPU, :meth:`cpu`; on another, a host value copied to the plan's
        device (``prims.to_device``), a device value as it is."""

    def cpu(self) -> Any:
        """It on the host (``Tensor.cpu``): itself if it is there, else copied
        there (``prims.to_host``: the plan waits for it and copies it). The
        ops reading it run on the host, as PyTorch runs ops on CPU tensors on
        the CPU (reading it and a device value in one op raises); returned,
        it is a CPU tensor."""

    def type_as(self, other: Any) -> Any:
        """It cast to ``other``'s dtype."""

    def float(self) -> Any:
        """It cast to float32."""

    def double(self) -> Any:
        """It cast to float64."""

    def half(self) -> Any:
        """It cast to float16."""

    def bfloat16(self) -> Any:
        """It cast to bfloat16."""

    def int(self) -> Any:
        """It cast to int32."""

    def long(self) -> Any:
        """It cast to int64."""

    def bool(self) -> Any:
        """It cast to bool."""

    def reshape(self, *shape: Any) -> Any:
        """It reshaped to ``shape`` (one ``-1`` inferred), a view of it when torch's strides allow one."""

    def view(self, *shape: Any) -> Any:
        """Same as ``reshape``."""

    def flatten(self, start_dim: AxisType | Sequence[str] = 0, end_dim: AxisType = -1) -> Any:
        """Dimensions ``start_dim..=end_dim`` (positions or names) merged
        into one. Named (torch's ``flatten(dims, out_dim)``): axes
        ``start_dim`` (a sequence of names, the first the outermost) merged
        into one named ``end_dim``, where the first of them stored is, after
        a transpose only if they are not already adjacent and in that
        order."""

    def _merge(self, axes: Any, into: Any) -> Any:
        """Named ``flatten``: ``axes`` (names) merged into one axis named ``into``."""

    def unflatten(self, dim: AxisType, sizes: Any) -> Any:
        """Dimension ``dim`` (a position or a name) split into dimensions of
        ``sizes`` (the first the outermost; one may be -1, inferred), where
        it was (torch's ``unflatten``): a reshape. Sizes given with names, as
        ``(name, size)`` pairs or a dict (``x.unflatten("embed", {"heads":
        8, "head": -1})``), name the new axes; the others keep theirs."""

    def unsqueeze(self, dim: int) -> Any:
        """A size-1 dimension inserted at ``dim``."""

    def squeeze(self, dim: Axes | None = None) -> Any:
        """Size-1 dimensions removed: those in ``dim`` (positions or names), or all if None."""

    def permute(self, *dims: Any) -> Any:
        """A view with its dimensions reordered to ``dims`` (positions or names)."""

    def transpose(self, dim0: AxisType, dim1: AxisType) -> Any:
        """A view with dimensions ``dim0`` and ``dim1`` (positions or names) swapped."""

    def t(self) -> Any:
        """The transpose of a 2-d tensor; a 0-d or 1-d one as it is."""

    @property
    def mT(self) -> Any:
        """Its last two dimensions swapped."""

    def expand(self, *sizes: Any) -> Any:
        """It broadcast to ``sizes`` (``-1`` keeps a dimension), adding leading dimensions as needed."""

    def expand_as(self, other: Any) -> Any:
        """It broadcast to ``other``'s shape."""

    def broadcast_to(self, shape: Any) -> Any:
        """It broadcast to ``shape``."""

    def _slice(self, starts: Any, limits: Any) -> Any:
        """A view of the static block ``[starts, limits)``; itself if that is the whole tensor."""

    def __getitem__(self, key: Any) -> Any:
        """Basic indexing (torch, NumPy): integers (which drop their
        dimension), slices with unit steps, and one ``...``; or a tensor of
        integer indices into the first dimension (``weight[ids]``, an
        embedding's lookup: ``prims.gather``). A named tensor keeps the
        names of the dimensions it keeps. A dict indexes by name
        (``_by_name``)."""

    def _by_name(self, selection: Any) -> Any:
        """It indexed by name: ``selection`` maps axis names to an int (the
        axis is dropped), a slice of unit step (it is kept, narrowed), or a
        named tensor of integer indices (a gather: the axis is replaced by
        the indices' axes, ``weight[{"vocab": ids}]``)."""

    def narrow(self, dim: AxisType, start: Any, length: Any) -> Any:
        """The ``length`` elements of dimension ``dim`` (a position or a
        name) from ``start``: an int, or a 0-d integer tensor read when it
        runs (clamped so the elements are inside, as ``prims.dynamic_slice``)."""

    def split(self, split_size_or_sections: Any, dim: AxisType = 0) -> Any:
        """Pieces along ``dim`` (a position or a name; torch): of
        ``split_size_or_sections`` elements each (the last may be smaller),
        or of the given sizes."""

    def chunk(self, chunks: Any, dim: AxisType = 0) -> Any:
        """Up to ``chunks`` equal pieces along ``dim`` (torch: each of
        ``ceil(size / chunks)`` elements, the last possibly smaller)."""


def _is_float(dtype: Any) -> Any:
    """Whether ``dtype`` names a floating-point dtype."""


def _accum_dtype(dtype: Any) -> Any:
    """The dtype a matmul of ``dtype`` accumulates in: float32 for floats,
    or their own if wider (float64); integers their own."""


def _lift(x: Any) -> Any:
    """``x`` as an operand of the graph being traced; a tensor the function
    closes over is an error (it would be invisible to the graph)."""


def _require_float(x: Any, op: Any) -> Any:
    """``x``, or a TypeError naming ``op`` if it is not floating-point."""


def _common_dtype(op: Any, operands: Any) -> Any:
    """The dtype the tensors among ``operands`` share (weakly typed ones,
    runtime scalars, take the others'; of weakly typed ones alone, the
    widest float's, else int's, else bool's: ``step * log(beta)``)."""


def _as_tensor(x: Any, dtype: Any, op: Any) -> Any:
    """``x`` (a traced tensor of ``dtype``, or a Python scalar of its kind)
    as a traced tensor."""


def _broadcast_shapes(*shapes: Any) -> Any:
    """The NumPy broadcast of ``shapes``, aligned at the trailing dimensions."""


def _broadcast_to(x: Any, shape: Any) -> Any:
    """``x`` broadcast to ``shape`` by adding leading dimensions and expanding size-1 ones."""


def _union(op: Any, named: Any) -> Any:
    """The axes of a broadcast by name of the ``named`` traced tensors, and
    their sizes: the order of the one with the most axes (the first such),
    so it is read as stored, then each other name in order of first
    appearance. A name's sizes must agree (no size-1 stretching)."""


def _broadcast(op: Any, *tensors: Any) -> Any:
    """Traced ``tensors`` broadcast to one shape (the ``op`` they are operands
    of, for errors). Two or more with names broadcast by name: each named
    one transposed to the union's order (``_union``) and broadcast over
    the names it lacks, named as the union; the unnamed ones broadcast
    positionally to it. Otherwise positionally (NumPy's rules), so an
    unnamed program traces as it always has."""


def _elementwise(prim: Any, *operands: Any) -> Any:
    """``prim`` on ``operands``, of one dtype, broadcast to a common shape:
    weakly typed if every tensor among them is (``eps * 2``)."""


def _min(x: Any, y: Any) -> Any:
    """Elementwise minimum; floats as ``-max(-x, -y)`` to keep ``max``'s NaN handling."""


def _le(x: Any, y: Any) -> Any:
    """Elementwise ``x <= y``."""


def _gt(x: Any, y: Any) -> Any:
    """Elementwise ``x > y``, traced as ``y < x``."""


def _ge(x: Any, y: Any) -> Any:
    """Elementwise ``x >= y``, traced as ``y <= x``."""


def _ne(x: Any, y: Any) -> Any:
    """Elementwise ``x != y``, as ``(x == y) == False``."""


def _true_div(x: Any, y: Any) -> Any:
    """``x / y`` (floats only); a constant or weak divisor is applied as a multiply by its reciprocal."""


def _dim(dim: AxisType, ndim: int, names: tuple[str, ...] | None = None) -> Any:
    """``dim`` (a position in ``[-ndim, ndim)`` or an axis name of ``names``,
    the tensor's) as a nonnegative dimension (``names.axis``)."""


def _dims(dim: Axes | None, ndim: int, names: tuple[str, ...] | None = None) -> Any:
    """A ``dim=`` argument (None, an int or an axis name of ``names``, or a
    sequence of them) as a sorted tuple; None or ``()`` means every
    dimension."""


def _dot(lhs: Any, rhs: Any, dimension_numbers: Any, accum_dtype: Any, output_dtype: Any) -> Any:
    """``dot_general`` of ``lhs`` and ``rhs`` accumulated in ``accum_dtype``,
    then cast to ``output_dtype`` (the operands' or ``accum_dtype``) if it
    differs: each element rounded to it once (the compiler folds the cast
    into the dot's kernel)."""


def _with_names(out: Any, names: Any, x: Any) -> Any:
    """``out``, the result of an op on traced ``x`` (``x`` itself when the
    op changed nothing), named ``names``: a named split or merge, which
    the reshape it is does not name (``Primitive::names``)."""


def _renamed(x: Any, names: Any) -> Any:
    """Traced ``x`` named ``names`` (unchecked), with no op: ``x`` itself if it has them, else a view of
    ``x`` (assigning one assigns the other, as torch's ``rename``)."""


def _view_as(x: Any, names: Any, placement: Any, shape: Any) -> Any:
    """A view of traced ``x`` (assigning one assigns the other) named ``names`` and placed by
    ``placement`` (a ``Sharding``, or None for a local value) as a tensor of global ``shape``, unchecked:
    metadata alone, no op."""


def _like(t: Any, ref: Any, op: Any) -> Any:
    """Traced ``t``, a value of ``ref``'s type (a gradient, a tangent),
    named as ``ref``: aligned to it by name if both are named (a ValueError
    naming ``op`` if their names differ), renamed if only ``ref`` is."""


def _tree_map(f: Any, x: Any) -> Any:
    """``x`` with each traced tensor in it (through modules, lists and
    tuples) replaced by ``f(t)``."""


def _tree_leaves(x: Any) -> Any:
    """The traced tensors in ``x``, in ``_tree_map``'s order."""


def _random_bits(shape: Any) -> Any:
    """uint32 random bits of ``shape`` (``lumen.random``): the next run of
    the stream, from the trace's random state: two hidden inputs of the
    graph, after the weights, made at the first draw (the seed and the
    stream's position, uint64 runtime scalars: kernels take them by value)."""


class Compiled:
    """A function ``lumen.compile`` compiled: calling it runs the plan for
    its arguments' signature, compiling one on a new signature (see
    ``compile``). ``print`` it to read the latest signature's traced
    program; ``dump_graph`` and ``dump_code`` show its plans, and
    ``deallocate_memory`` and ``allocate_memory`` free and take back the
    current plan's workspace."""

    def __init__(self, fn: Any, device: Any = None) -> Any:
        """Compiles ``fn`` for ``device`` (default: its tensor arguments') on its calls."""

    def _prepare(self, args: Any, walked: Any = None) -> Any:
        """The plan for ``args`` (``walked``: their ``_walk``, when the caller
        has it) and its inputs: the graph, the plan, its workspace, what
        ``fn`` returns (its outputs' structure), and the plan's inputs (the
        arguments, then the weights placed, and their blocks)."""

    def __call__(self, *args: Any) -> Any:
        """Run ``fn``'s plan for ``args``, compiling one for a new signature; see ``compile``."""

    def _run(self, key: Any, plan: Any, workspace: Any, inputs: Any) -> Any:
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

    def _capturable(self, key: Any, plan: Any) -> Any:
        """Whether a CUDA graph may capture ``plan``, signature ``key``'s:
        its calls replay as graphs (``_graphed``, which compiled its runtime
        scalars as device inputs) and ``plan.capturable``."""

    def dump_graph(
        self, path: Any, *args: Any, device: Any = None, runs: Any = 5, json_path: Any = None, fragment: Any = False
    ) -> Any:
        """Write the graph and plan for ``args``' signature (default: the
        latest call's; meta tensors trace it without data) to ``path`` as an
        HTML page, compiled for and profiled on ``device`` (default: the
        function's) over ``runs`` runs on new tensors of the signature's
        types; ``json_path`` also gets the page's data, which is returned.
        ``fragment`` leaves out the doctype, for a host that wraps the page
        (a published artifact)."""

    def dump_code(self, directory: Any, *args: Any, device: Any = None) -> Any:
        """Write the code of every kernel the plan for ``args`` (default: the latest call's) runs to ``directory``."""

    def __repr__(self) -> Any:
        """The latest call's signature's traced program as Python: the ``program.py`` of ``dump_code``."""

    def deallocate_memory(self) -> Any:
        """Frees the workspace of the current plan, the latest call's
        signature's, back to its device's allocator. The plan stays
        compiled and the plans of other signatures keep theirs; the
        weights, shared with their modules and other compiled functions,
        stay placed. Results of earlier calls are views of the workspace
        and keep it until they go. Calls with that signature raise until
        ``allocate_memory``."""

    def allocate_memory(self) -> Any:
        """Allocates the current plan's workspace again, after ``deallocate_memory`` freed it."""

    def _planned(self, name: Any, args: Any, device: Any) -> Any:
        """Graph, a fresh plan on ``device``, ones-filled inputs and a workspace for ``args``' signature, for ``name``."""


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

    def __init__(self, device_graph: Any, device: Any) -> Any:
        """A host trace feeding ``device_graph`` on ``device``."""

    def owns(self, x: Any) -> Any:
        """Whether ``x`` is a value of the host graph."""

    def precreate(self, var: Any, dtype: Any, shape: Any) -> Any:
        """The device input for host value ``var``, created now."""

    def imported(self, x: Any) -> Any:
        """Host value ``x`` as a value of the device graph: its input."""

    def replay(self, x: Any) -> Any:
        """Constant ``x`` of the device graph (``recipe``) recorded again in
        the host graph: its value there."""

    def value(self, x: Any) -> Any:
        """``x`` (a host value or a constant) as a value of the host graph."""

    def bind(self, name: Any, operands: Any, params: Any) -> Any:
        """``name`` of ``operands`` recorded in the host graph if they are
        its values and constants, 0-d, and so is the result; else None."""


class _Structure:
    """A module argument's walked structure: a tuple hashed once, since a cached walk (``ModuleWalk``) is keyed into
    plans on every call."""

    def __init__(self, tuple: tuple) -> None: ...


class Runtime:
    """Which scalars are runtime (``_runtime``): those not baked in, and those at the slots in its ``dynamic``."""

    def __call__(self, slot: tuple, value: Any) -> bool: ...


class MadeGraph:
    """The function ``make_graph`` returns: called, the graph its function traces to on the arguments."""

    def __call__(self, *args: Any) -> Any: ...


class Tracing:
    """The context ``tracing`` returns: it opens the trace on entering (giving the ``Trace``) and closes it on leaving."""

    def __enter__(self) -> Trace: ...
    def __exit__(self, *exc: Any) -> bool: ...


_MODULE_WALKS: Any
"""Each module argument's walk (a ``ModuleWalk``), while the module lives and its walk holds (a ``WeakKeyDictionary``)."""


def _field_names(cls: type) -> tuple[str, ...]:
    """The field names of module class ``cls``, in order (looked up once a class)."""


def compile(fn: Any, device: Any = None) -> Any:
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


def make_graph(fn: Any) -> Any:
    """A function returning the graph ``fn`` traces to on the given
    arguments (``jax.make_jaxpr``), which may be meta tensors; ``print`` it
    to read it. Its runtime scalars are portable (``_scalar_dtype``): the
    graph compiles for any device."""


def tracing(
    graph: Any, device: Any = None, sources: Any = None, tape: Any = None, leaves: Any = None, host: Any = None
) -> Any:
    """Ops record into ``graph`` (a ``Graph``, or anything answering as one:
    a ``lumen.kernels.pallas`` kernel) inside: a trace of its own, on ``device``,
    its values' source lines in ``sources``, its nodes on ``tape`` (for
    ``.backward()`` of ``leaves``), its scalars' math on ``host`` (a
    ``_Host``, or None). Yields the trace (``_C.Trace``)."""


def keep(x: Any) -> Any:
    """Keeps traced ``x`` (a send's token) computed though nothing reads it: the trace outputs it after
    every other output, and a compiled function drops it."""


def _trace(fn: Any, args: Any, device: Any, runtime: Any = None, portable: Any = False, split: Any = False) -> Any:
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


def _settled(
    fn: Any, args: Any, device: Any, dynamic: Any, pinned: Any, proven: Any, portable: Any = False, split: Any = True
) -> Any:
    """``fn`` traced on ``args`` (``_trace``) with the ints and bools at the
    slots in ``dynamic`` runtime, traced again until it settles: one ``fn``
    assigns is made runtime, written back each call; one that cannot be
    (used as a shape or a condition, which a runtime scalar cannot be) is
    ``pinned`` static, its new value baked in. A trace that fails with
    module float fields baked in (one read as a tensor: ``copy_`` into it)
    is traced again with them runtime. ``proven``: the slots traced runtime
    before. With ``split``, the scalars' math runs on the host
    (``_trace``)."""


def _runtime(dynamic: Any) -> Any:
    """Which scalars are runtime: those ``_baked`` does not bake in (float
    arguments, numpy scalars), and those at the slots ``(argument, path)`` in
    ``dynamic``."""
