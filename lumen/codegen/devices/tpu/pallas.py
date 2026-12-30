import importlib
import json

from lumen.kernels import pallas as pl
from lumen.kernels.pallas._C import LANES, SUBLANES


def lower(module: str, spec: str) -> str:
    return importlib.import_module(module).program(json.loads(spec))


def lower_source(source: str, device: str) -> str:
    scope = {}
    exec(compile(source, "<lumen generated TPU kernel>", "exec"), scope)
    return scope["program"](json.loads(device))


_CARRIED = []
_HANDING = []


def carried():
    return _CARRIED[-1] if _CARRIED else None


def handing(kernel):
    """Claims the copy handed to the next kernel, or returns None inside a loop/branch where it may not run once."""
    if not _HANDING or _HANDING[-1] is None or not kernel.is_closed():
        return None
    start, _HANDING[-1] = _HANDING[-1], None
    return start


_BUFFER_OF = []


class Rows:
    def __init__(self, ref, at):
        self.ref, self.at = ref, at

    def __getitem__(self, index):
        value = self.ref[index]
        if isinstance(index, int) and self.at[index] is not None:
            _BUFFER_OF[-1][value.var] = self.at[index]
        return value

    def within(self, start, stop):
        found = {self.at[i] for i in range(start, stop)}
        if len(found) != 1:
            raise NotImplementedError("rows of several buffers read at a traced index are not supported yet")
        return _Within(self.ref, found.pop())

    def __getattr__(self, name):
        return getattr(self.ref, name)


class _Within:
    def __init__(self, ref, buffer):
        self.ref, self.buffer = ref, buffer

    def __getitem__(self, index):
        value = self.ref[index]
        _BUFFER_OF[-1][value.var] = self.buffer
        return value


class Memory:
    def __init__(self, refs):
        self.refs = refs

    def of(self, row):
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
    return _BUFFER_OF[-1][row.var] == _BUFFER_OF[-1][other.var]


def program(kernel, spec, scratch=(), name="kernel") -> str:
    into, out = spec.get("carry_in"), spec.get("carry_out")
    host = spec["host_rows"] is not None
    n, written = len(spec["buffers"]), spec["written"]

    def traced(scalars, *refs):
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
    if isinstance(memory, Memory):
        memory = memory.of(row)
    k = memory.kernel
    # Scalars are stored as (1,) since TPU copies whole rows.
    if tuple(shape) == ():
        return pl.Ref(k, k.view(memory.var, row.var, dtype, [1]), shape=())
    ref = pl.Ref(k, k.view(memory.var, row.var, dtype, list(shape)))
    ref._view = (memory, row)
    return ref
