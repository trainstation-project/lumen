"""Lowers lumen.kernels.pallas TPU kernels to Mosaic for the Rust TPU runtime, and views into device memory."""

import importlib
import json

from lumen.kernels import pallas as pl


def lower(module: str, spec: str) -> str:
    """The Mosaic module of ``module``'s kernel for ``spec`` (JSON)."""
    return importlib.import_module(module).program(json.loads(spec))


def lower_source(source: str, device: str) -> str:
    """The Mosaic module of a generated kernel: ``source`` defines ``program(device)``, traced on the device the
    JSON ``device`` describes (its ``scalars``, ``host_rows`` (or None) and ``rows``, and any carried window)."""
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


def program(kernel, spec, scratch=()) -> str:
    """``kernel(scalars, [host,] memory, result, *scratch)`` traced on the
    memory of ``spec`` and lowered to Mosaic. With ``spec["carry_out"]``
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

    def traced(rows, *refs):
        """Traces ``kernel`` with the window this one was handed, starting the next kernel's first block in it."""
        refs = list(refs)
        memory = refs[1] if host else refs[0]
        at = 2 if host else 1
        handed = (refs[at], refs[at + 1]) if into else None
        if into:
            del refs[at : at + 2]
        result = refs[at]
        start = None
        if out:
            window, sems = refs[at + 1], refs[at + 2]
            del refs[at + 1 : at + 3]

            def start():
                """Starts the next kernel's first block's copy into slot 0 of the window handed on."""
                source = view(memory, rows[spec["scalars"] - 1], out["view"], out["dtype"])
                block = tuple(pl.ds(begin, size) for begin, size in out["block"])
                pl.make_async_copy(source.at[block], window.at[0], sems.at[0]).start()

        _CARRIED.append(handed)
        _HANDING.append(start)
        try:
            kernel(rows, *refs[:at], result, *refs[at + 1 :])
            # No pipeline claimed it: start it last.
            if _HANDING[-1] is not None:
                _HANDING[-1]()
        finally:
            _CARRIED.pop()
            _HANDING.pop()

    def window(c):
        """The carried window's ``(dtype, shape)``."""
        return None if c is None else (c["dtype"], list(c["window"]))

    return pl.kernel(
        traced,
        scalars=spec["scalars"],
        rows=spec["rows"],
        host_rows=spec["host_rows"],
        scratch=scratch,
        carry_in=window(into),
        carry_out=window(out),
    )


def view(memory, row, shape, dtype):
    """The ``shape`` of ``dtype`` at ``row`` of ``memory``: a ref of it in
    place, in its TPU layout (``device::tpu::layout``); a scalar's as a
    ``(1,)``'s (the same bytes), which a TPU copies (whole rows), read as
    a scalar."""
    k = memory.kernel
    if tuple(shape) == ():
        return pl.Ref(k, k.view(memory.var, row.var, dtype, [1]), shape=())
    ref = pl.Ref(k, k.view(memory.var, row.var, dtype, list(shape)))
    ref._view = (memory, row)
    return ref
