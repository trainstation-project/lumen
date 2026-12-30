from lumen.codegen.devices.tpu import pallas
from lumen.kernels import pallas as pl


def program(spec):
    shape, out, starts, dtype = spec["shape"], spec["out"], spec["starts"], spec["dtype"]
    r0, rw, c0, cw = spec["window"]
    rank = len(out)
    lead = out[:-2]
    (r, c), (m, n) = starts[-2:], out[-2:]
    grid = tuple(lead) or (1,)

    def x_index(*l):
        at = tuple(i + s for i, s in zip(l, starts[:-2])) if lead else ()
        return (*at, r0, c0)

    def o_index(*l):
        return (*(l if lead else ()), 0, 0)

    # Pad windows extending past the operand's last tile.
    high = [max(r0 + rw - shape[-2], 0), max(c0 + cw - shape[-1], 0)]
    window = (pl.Element(rw, (0, high[0])), pl.Element(cw, (0, high[1])))
    x_spec = pl.BlockSpec((*([None] * (rank - 2)), *window), x_index)
    o_spec = pl.BlockSpec((*([None] * (rank - 2)), m, n), o_index)

    def kernel(rows, memory, result):
        x = pallas.view(memory, rows[0], tuple(shape), dtype)
        o = pallas.view(result, rows[1], tuple(out), dtype)

        def body(xb, ob):
            ob[...] = xb[...][r - r0 : r - r0 + m, c - c0 : c - c0 + n]

        pl.emit_pipeline(body, grid=grid, in_specs=[x_spec], out_specs=[o_spec])(x, o)

    return pallas.program(kernel, spec)
