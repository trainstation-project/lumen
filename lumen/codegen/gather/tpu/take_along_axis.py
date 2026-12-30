import lumen
import lumen.functional as F
from lumen.codegen.devices.tpu import pallas
from lumen.kernels import pallas as pl


LANES = pallas.LANES


def _int(n, shape):
    n = lumen.full((), n, "int32") if isinstance(n, int) else n
    return n.expand(tuple(shape))


def _slab(l, lead, strides, axis=None, at=None):
    slab, step = 0, 1
    for d in reversed(range(len(lead))):
        coordinate = at if d == axis else l // step % lead[d]
        slab = slab + coordinate * strides[d]
        step *= lead[d]
    return slab


def _picked(x, local, size, axis):
    # Mosaic gathers require indices clamped into range.
    clamped = F.minimum(F.maximum(local, _int(0, local.shape)), _int(size - 1, local.shape))
    return F.gather(x, axis, clamped)


def program(spec):
    kind, dtype = spec["kind"], spec["dtype"]
    (slabs, m, n), (islabs, mi, ni) = spec["x"], spec["idx"]
    lead, strides, bm, bn = spec["lead"], spec["strides"], spec["bm"], spec["bn"]
    grid = (islabs, mi // bm, ni // bn)
    block = pl.BlockSpec((None, bm, bn), lambda l, i, j: (l, i, j))

    def kernel(rows, memory, result):
        x = pallas.view(memory, rows[0], (slabs, m, n), dtype)
        idx = pallas.view(memory, rows[1], (islabs, mi, ni), "int32")
        out = pallas.view(result, rows[2], (islabs, mi, ni), dtype)

        if kind == "lanes":
            whole = pl.BlockSpec((None, bm, n), lambda l, i, j: (_slab(l, lead, strides), i, 0))

            def body(ib, xb, ob):
                at = ib[...]

                def chunk(c, acc):
                    base = pl.multiple_of(c * LANES, LANES)
                    local = at - _int(base, at.shape)
                    hit = (local >= _int(0, at.shape)) & (local < _int(LANES, at.shape))
                    return F.where(hit, _picked(xb[:, pl.ds(base, LANES)], local, LANES, 1), acc)

                ob[...] = pl.fori_loop(0, n // LANES, chunk, lumen.zeros((bm, bn), dtype))

            pl.emit_pipeline(body, grid=grid, in_specs=[block, whole], out_specs=[block])(idx, x, out)
        elif kind == "sublanes":
            tile = spec["tile"]
            whole = pl.BlockSpec((None, m, bn), lambda l, i, j: (_slab(l, lead, strides), 0, j))

            def body(ib, xb, ob):
                at = ib[...]

                def chunk(c, acc):
                    base = pl.multiple_of(c * tile, tile)
                    local = at - _int(base, at.shape)
                    hit = (local >= _int(0, at.shape)) & (local < _int(tile, at.shape))
                    return F.where(hit, _picked(xb[pl.ds(base, tile), pl.ds(0, bn)], local, tile, 0), acc)

                ob[...] = pl.fori_loop(0, m // tile, chunk, lumen.zeros((bm, bn), dtype))

            pl.emit_pipeline(body, grid=grid, in_specs=[block, whole], out_specs=[block])(idx, x, out)
        else:
            axis, length = spec["axis"], spec["n"]
            sem = pl.scratch(pl.SemaphoreType.DMA(()))
            held = pl.scratch(pl.VMEM((bm, bn), dtype))

            def body(ib, ob):
                l, i, j = pl.program_id(0), pl.program_id(1), pl.program_id(2)
                at = ib[...]

                def position(k, acc):
                    slab = _slab(l, lead, strides, axis, k)
                    rows_, columns = pl.ds(pl.multiple_of(i * bm, bm), bm), pl.ds(pl.multiple_of(j * bn, bn), bn)
                    c = pl.make_async_copy(x.at[slab, rows_, columns], held, sem)
                    c.start()
                    c.wait()
                    return F.where(at == _int(k, at.shape), held[...], acc)

                ob[...] = pl.fori_loop(0, length, position, lumen.zeros((bm, bn), dtype))

            pl.emit_pipeline(body, grid=grid, in_specs=[block], out_specs=[block])(idx, out)

    return pallas.program(kernel, spec)
