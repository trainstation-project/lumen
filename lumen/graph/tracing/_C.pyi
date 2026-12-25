from typing import Any, Callable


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
