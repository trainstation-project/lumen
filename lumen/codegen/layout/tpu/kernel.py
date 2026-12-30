from lumen.codegen.devices.tpu import pallas
from lumen.kernels import pallas as pl


def _smem(spec):
    source, target, dtype = tuple(spec["from"]), tuple(spec["to"]), spec["dtype"]
    count = 1
    for d in source:
        count *= d

    def place(i, shape):
        at = []
        for d in reversed(shape):
            at.append(i % d)
            i = i // d
        return tuple(reversed(at))

    def kernel(rows, memory, result):
        x = pl.scratch(pl.SMEM(source, dtype))
        y = pl.scratch(pl.SMEM(target, dtype))
        sem = pl.scratch(pl.SemaphoreType.DMA)

        def copy(src, dst):
            c = pl.make_async_copy(src, dst, sem)
            c.start()
            c.wait()

        copy(pallas.view(memory, rows[0], source, dtype), x)

        @pl.loop(0, count)
        def _(i):
            y[place(i, target)] = x[place(i, source)]

        copy(y, pallas.view(result, rows[1], target, dtype))

    return pallas.program(kernel, spec)


def program(spec):
    if spec.get("smem"):
        return _smem(spec)
    lead, m, a, w, bm, dtype = (spec[k] for k in ("lead", "m", "a", "w", "bm", "dtype"))
    blocks = m // bm
    flat = pl.BlockSpec((None, bm, a * w), lambda l, i: (l, i, 0))
    tiled = pl.BlockSpec((bm, a, w), lambda l, i: (l * blocks + i, 0, 0))

    def kernel(rows, memory, result):
        flat_shape, tiled_shape = (lead, m, a * w), (lead * m, a, w)
        if spec["split"]:
            x = pallas.view(memory, rows[0], flat_shape, dtype)
            y = pallas.view(result, rows[1], tiled_shape, dtype)

            def body(xb, yb):
                v = xb[...]
                for k in range(a):
                    yb[:, k, :] = v[:, k * w : (k + 1) * w]

            pl.emit_pipeline(body, grid=(lead, blocks), in_specs=[flat], out_specs=[tiled])(x, y)
            return
        x = pallas.view(memory, rows[0], tiled_shape, dtype)
        y = pallas.view(result, rows[1], flat_shape, dtype)

        def body(xb, yb):
            for k in range(a):
                yb[:, k * w : (k + 1) * w] = xb[:, k, :]

        pl.emit_pipeline(body, grid=(lead, blocks), in_specs=[tiled], out_specs=[flat])(x, y)

    return pallas.program(kernel, spec)
