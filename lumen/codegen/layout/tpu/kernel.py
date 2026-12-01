"""Pallas reshapes for TPU that split or merge the last dimension of a TPU-tiled tensor, and small ones through SMEM."""

from lumen.codegen.devices.tpu import pallas
from lumen.kernels import pallas as pl


def _smem(spec):
    """A small 32-bit reshape moving values between tiles: the operand
    copied into SMEM at its ``from`` shape (flat, or ``[lead, m, n]`` tiled),
    each value moved to its row-major place in the result's ``to`` shape,
    and the result copied out. Its scalars are the operand's row, then the
    result's."""
    source, target, dtype = tuple(spec["from"]), tuple(spec["to"]), spec["dtype"]
    count = 1
    for d in source:
        count *= d

    def place(i, shape):
        """The index of row-major position ``i`` in ``shape``."""
        at = []
        for d in reversed(shape):
            at.append(i % d)
            i = i // d
        return tuple(reversed(at))

    def kernel(rows, memory, result):
        """Copies the operand into SMEM, moves each value, and copies the result out."""
        x = pl.scratch(pl.SMEM(source, dtype))
        y = pl.scratch(pl.SMEM(target, dtype))
        sem = pl.scratch(pl.SemaphoreType.DMA)

        def copy(src, dst):
            """Copies `src` to `dst` with a blocking DMA."""
            c = pl.make_async_copy(src, dst, sem)
            c.start()
            c.wait()

        copy(pallas.view(memory, rows[0], source, dtype), x)

        @pl.loop(0, count)
        def _(i):
            """Moves the `i`-th value in row-major order."""
            y[place(i, target)] = x[place(i, source)]

        copy(y, pallas.view(result, rows[1], target, dtype))

    return pallas.program(kernel, spec)


def program(spec):
    """A reshape that splits (``split``) a last dimension of ``a`` times
    ``w`` into ``[a, w]``, or merges ``[a, w]`` into one: ``lead`` slabs of
    ``m`` rows, ``bm`` rows a block, the ``[a, w]`` side ``lead * m`` slabs
    of ``a`` rows. Its scalars are the operand's row, then the result's."""
    if spec.get("smem"):
        return _smem(spec)
    lead, m, a, w, bm, dtype = (spec[k] for k in ("lead", "m", "a", "w", "bm", "dtype"))
    blocks = m // bm
    flat = pl.BlockSpec((None, bm, a * w), lambda l, i: (l, i, 0))
    tiled = pl.BlockSpec((bm, a, w), lambda l, i: (l * blocks + i, 0, 0))

    def kernel(rows, memory, result):
        """Copies blocks between the flat `[.., m, a * w]` and tiled `[.., a, w]` forms."""
        flat_shape, tiled_shape = (lead, m, a * w), (lead * m, a, w)
        if spec["split"]:
            x = pallas.view(memory, rows[0], flat_shape, dtype)
            y = pallas.view(result, rows[1], tiled_shape, dtype)

            def body(xb, yb):
                """Splits each block's columns into `a` slices of `w`."""
                v = xb[...]
                for k in range(a):
                    yb[:, k, :] = v[:, k * w : (k + 1) * w]

            pl.emit_pipeline(body, grid=(lead, blocks), in_specs=[flat], out_specs=[tiled])(x, y)
            return
        x = pallas.view(memory, rows[0], tiled_shape, dtype)
        y = pallas.view(result, rows[1], flat_shape, dtype)

        def body(xb, yb):
            """Merges each block's `a` slices of `w` back into columns."""
            for k in range(a):
                yb[:, k * w : (k + 1) * w] = xb[:, k, :]

        pl.emit_pipeline(body, grid=(lead, blocks), in_specs=[tiled], out_specs=[flat])(x, y)

    return pallas.program(kernel, spec)
