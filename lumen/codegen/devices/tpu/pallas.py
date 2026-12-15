"""Lowers lumen.kernels.pallas TPU kernels to Mosaic for the Rust TPU runtime, and views into device memory."""

import importlib
import json

from lumen.kernels import pallas as pl
from lumen.kernels.pallas._C import LANES, SUBLANES


def lower(module: str, spec: str) -> str:
    """The Mosaic module of ``module``'s kernel for ``spec`` (JSON)."""
    return importlib.import_module(module).program(json.loads(spec))


def lower_source(source: str, device: str) -> str:
    """The Mosaic module of a generated kernel: ``source`` defines ``program(device)``, traced on the device the
    JSON ``device`` describes (its ``scalars``, ``host_rows`` (or None), ``buffers`` and ``at``, and any carried
    window)."""
    scope = {}
    exec(compile(source, "<lumen generated TPU kernel>", "exec"), scope)
    return scope["program"](json.loads(device))


# The VMEM window and DMA semaphores the kernel being traced was handed by the kernel before it, if any.
_CARRIED = []

# The start of the copy the kernel being traced hands the next kernel, until a pipeline claims it (`handing`).
_HANDING = []


def carried():
    """The ``(window, sems)`` the kernel being traced was handed by the kernel
    before it (``spec["carry_in"]``: its prefetched operand's double-buffered
    blocks, the first started), or ``None``."""
    return _CARRIED[-1] if _CARRIED else None


def handing(kernel):
    """The start of the copy the kernel being traced hands the next kernel
    (``spec["carry_out"]``), for a pipeline to issue once its last step's
    inputs are in, so it doesn't share HBM with the pipeline's own copies;
    ``None`` when there is none, it was claimed, or ``kernel`` is inside a
    loop or branch (where a start might run other than once)."""
    if not _HANDING or _HANDING[-1] is None or not kernel.is_closed():
        return None
    start, _HANDING[-1] = _HANDING[-1], None
    return start


# For each row loaded from the kernel being traced's scalars, the buffer it is a row of.
_BUFFER_OF = []


class Rows:
    """A kernel's scalars, whose first ones (and, prefetching, its last) are rows of its buffers: ``rows[i]`` loads
    scalar ``i`` and, for a row, records its buffer (``spec["at"]``) for ``view`` to read."""

    def __init__(self, ref, at):
        self.ref, self.at = ref, at

    def __getitem__(self, index):
        value = self.ref[index]
        if isinstance(index, int) and self.at[index] is not None:
            _BUFFER_OF[-1][value.var] = self.at[index]
        return value

    def within(self, start, stop):
        """Scalars ``start`` to ``stop``, rows of one buffer, to read at a traced index."""
        found = {self.at[i] for i in range(start, stop)}
        if len(found) != 1:
            raise NotImplementedError("rows of several buffers read at a traced index are not supported yet")
        return _Within(self.ref, found.pop())

    def __getattr__(self, name):
        return getattr(self.ref, name)


class _Within:
    """Scalars that are rows of buffer ``buffer``, read at any index."""

    def __init__(self, ref, buffer):
        self.ref, self.buffer = ref, buffer

    def __getitem__(self, index):
        value = self.ref[index]
        _BUFFER_OF[-1][value.var] = self.buffer
        return value


class Memory:
    """A kernel's buffers as it reads or writes them (``None`` for one it doesn't write): ``of(row)`` is the buffer
    ``row`` is a row of."""

    def __init__(self, refs):
        self.refs = refs

    def of(self, row):
        """The buffer ``row`` (loaded from ``Rows``) is a row of; a kernel of one buffer reads every row in it."""
        if len(self.refs) == 1:
            ref = self.refs[0]
        elif row.var not in _BUFFER_OF[-1]:
            raise ValueError("a view's row is read from the kernel's scalars as it is (`rows[i]`)")
        else:
            ref = self.refs[_BUFFER_OF[-1][row.var]]
        if ref is None:
            raise ValueError("a kernel writes only its outputs' buffers")
        return ref


def same_buffer(row, other):
    """Whether rows ``row`` and ``other`` (loaded from ``Rows``) are of one buffer."""
    return _BUFFER_OF[-1][row.var] == _BUFFER_OF[-1][other.var]


def program(kernel, spec, scratch=(), name="kernel") -> str:
    """``kernel(rows, [host,] memory, result, *scratch)`` traced on the
    buffers of ``spec`` and lowered to Mosaic: ``rows`` its scalars (``Rows``)
    and ``memory`` / ``result`` its buffers read and written (``Memory``),
    which ``view`` reads at a row. With ``spec["carry_out"]``
    (``window``: the next kernel's operand window ``[2, *block]`` and
    ``dtype``; ``view``: its operand's shape, read at the last scalar's row;
    ``block``: its first block's start and size each dimension), the kernel
    starts that block's copy into slot 0 of a window it hands the next
    kernel, unwaited, so it streams while this kernel ends and the next
    starts: in its pipeline's last step (``handing``), else at its end. With
    ``spec["carry_in"]`` (``window``, ``dtype``), the window it was handed is
    ``carried()`` while it is traced."""
    into, out = spec.get("carry_in"), spec.get("carry_out")
    host = spec["host_rows"] is not None
    n, written = len(spec["buffers"]), spec["written"]

    def traced(scalars, *refs):
        """Traces ``kernel`` with the window this one was handed, starting the next kernel's first block in it."""
        refs = list(refs)
        at = 1 if host else 0
        hosts = refs[:at]
        memory = Memory(refs[at : at + n])
        at += n
        handed = (refs[at], refs[at + 1]) if into else None
        if into:
            del refs[at : at + 2]
        results = [None] * n
        for b, ref in zip(written, refs[at : at + len(written)]):
            results[b] = ref
        result = Memory(results)
        at += len(written)
        start = None
        if out:
            window, sems = refs[at], refs[at + 1]
            del refs[at : at + 2]

            def start():
                """Starts the next kernel's first block's copy into slot 0 of the window handed on."""
                source = view(memory, rows[spec["scalars"] - 1], out["view"], out["dtype"])
                block = tuple(pl.ds(begin, size) for begin, size in out["block"])
                pl.make_async_copy(source.at[block], window.at[0], sems.at[0]).start()

        rows = Rows(scalars, spec["at"])
        _BUFFER_OF.append({})
        _CARRIED.append(handed)
        _HANDING.append(start)
        try:
            kernel(rows, *hosts, memory, result, *refs[at:])
            # No pipeline claimed it: start it last.
            if _HANDING[-1] is not None:
                _HANDING[-1]()
        finally:
            _BUFFER_OF.pop()
            _CARRIED.pop()
            _HANDING.pop()

    def window(c):
        """The carried window's ``(dtype, shape)``."""
        return None if c is None else (c["dtype"], list(c["window"]))

    return pl.kernel(
        traced,
        scalars=spec["scalars"],
        buffers=spec["buffers"],
        written=written,
        host_rows=spec["host_rows"],
        scratch=scratch,
        name=name,
        carry_in=window(into),
        carry_out=window(out),
    )


def view(memory, row, shape, dtype):
    """The ``shape`` of ``dtype`` at ``row`` of ``memory`` (a buffer, or the
    ``Memory`` holding the one ``row`` is of): a ref of it in place, in its
    TPU layout (``device::tpu::layout``); a scalar's as a ``(1,)``'s (the
    same bytes), which a TPU copies (whole rows), read as a scalar."""
    if isinstance(memory, Memory):
        memory = memory.of(row)
    k = memory.kernel
    if tuple(shape) == ():
        return pl.Ref(k, k.view(memory.var, row.var, dtype, [1]), shape=())
    ref = pl.Ref(k, k.view(memory.var, row.var, dtype, list(shape)))
    ref._view = (memory, row)
    return ref
