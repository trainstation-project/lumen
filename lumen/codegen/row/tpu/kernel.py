from lumen.codegen.devices.tpu import pallas, per_row
from lumen.graph.tracing import prims
from lumen.kernels import pallas as pl


# 32-bit words per TPU tile lane (8 rows for 32-bit, 16 packed rows for 16-bit).
SUBLANES = pallas.SUBLANES


def _gathered(gather, table, ids, tiles, picked, sems, n, bm):
    # Moved as bits to preserve subnormals and -0.0.
    pack = 2 if gather["dtype"] == "bfloat16" else 1
    base = pl.program_id(0) * bm
    rows = [ids[(base + k,) if gather["flat"] else (0, base + k)] for k in range(bm)]

    copies = []
    for k, row in enumerate(rows):
        start = pl.multiple_of(row // pack // SUBLANES * SUBLANES, SUBLANES)
        c = pl.make_async_copy(table.at[pl.ds(start, SUBLANES)], tiles.at[k], sems.at[k])
        c.start()
        copies.append(c)

    shape = (SUBLANES, n)
    sublane = pl.broadcasted_iota("int32", shape, 0)
    bits = []
    for k, (c, row) in enumerate(zip(copies, rows)):
        c.wait()
        mine = prims.eq(sublane, prims.broadcast_in_dim(row // pack % SUBLANES, shape, ()))
        word = prims.reduce_sum(prims.select(mine, tiles[k], prims.full(shape, 0, "int32")), (0,), "int32")
        if pack > 1:
            half = prims.broadcast_in_dim(row % pack * 16, (n,), ())
            word = pl.bitwise_and(pl.shift_right_logical(word, half), prims.full((n,), 0xFFFF, "int32"))
        bits.append(word)

    # Two 16-bit rows share a word, the even row in its low half.
    for w in range(-(-bm // pack)):
        word = bits[w * pack]
        if pack > 1 and w * pack + 1 < bm:
            word = pl.bitwise_or(word, pl.shift_left(bits[w * pack + 1], prims.full((n,), 16, "int32")))
        picked[pl.ds(w, 1), :] = prims.reshape(word, (1, n))
    words = picked if gather["dtype"] == "int32" else picked.bitcast(gather["dtype"])
    return words[pl.ds(0, bm), :]


def program(spec):
    rows, n, bm = spec["height"], spec["n"], spec["block"]
    shapes = {"full": (bm, n), "row": (bm, 1), "lanes": (1, n), "scalar": (1, 1)}
    views = {"full": (rows, n), "row": (rows, 1), "flat": (rows,), "lanes": (n,)}
    blocks = {
        "full": pl.BlockSpec((bm, n), lambda i: (i, 0)),
        "row": pl.BlockSpec((bm, 1), lambda i: (i, 0)),
        "flat": pl.BlockSpec((bm,), lambda i: (i,)),
        "lanes": pl.BlockSpec((n,), lambda i: (0,)),
    }
    inputs, outputs, gather = spec["inputs"], spec["outputs"], spec.get("gather")
    # Gathered input 0 takes two operands (table and ids).
    shift = 1 if gather else 0

    def kernel(refs, memory, result):
        def copy(src, dst):
            c = pl.make_async_copy(src, dst, pl.scratch(pl.SemaphoreType.DMA))
            c.start()
            c.wait()

        fetch = None
        if gather:
            pack = 2 if gather["dtype"] == "bfloat16" else 1
            words = -(-gather["vocab"] // pack)
            table = pallas.view(memory, refs[0], (-(-words // SUBLANES) * SUBLANES, n), "int32")
            at = (rows,) if gather["flat"] else (1, rows)
            ids = pl.scratch(pl.SMEM(at, "int32"))
            copy(pallas.view(memory, refs[1], at, "int32"), ids)
            tiles = pl.scratch(pl.VMEM((bm, SUBLANES, n), "int32"))
            picked = pl.scratch(pl.VMEM((-(-(-(-bm // pack)) // SUBLANES) * SUBLANES, n), "int32"))
            sems = pl.scratch(pl.SemaphoreType.DMA((bm,)))

            def fetch():
                return _gathered(gather, table, ids, tiles, picked, sems, n, bm)

        piped, specs, scalars = [], [], {}
        for i, (dtype, kind) in enumerate(inputs):
            if gather and i == 0:
                continue
            ref = refs[i + shift]
            if kind == "scalar":
                scalars[i] = pl.scratch(pl.VMEM((1,), dtype))
                copy(pallas.view(memory, ref, (), dtype), scalars[i])
                continue
            piped.append(pallas.view(memory, ref, views[kind], dtype))
            specs.append(blocks[kind])
        read = {i: s[...].expand((1, 1)) for i, s in scalars.items()}
        outs = [
            pallas.view(result, refs[len(inputs) + shift + k], views[kind], dtype)
            for k, (_, dtype, kind) in enumerate(outputs)
        ]

        def body(*refs_):
            given = iter(refs_[: len(piped)])
            values = []
            for i, (_, kind) in enumerate(inputs):
                if gather and i == 0:
                    values.append(fetch())
                    continue
                if i in read:
                    values.append(read[i])
                    continue
                v = next(given)[...]
                values.append(v.reshape(1, n) if kind == "lanes" else v.reshape(bm, 1) if kind == "flat" else v)
            values = per_row(spec["nodes"], values, shapes)
            for ref, (k, _, kind) in zip(refs_[len(piped) :], outputs):
                ref[...] = values[k].reshape(bm) if kind == "flat" else values[k]

        o_specs = [blocks[kind] for _, _, kind in outputs]
        pl.emit_pipeline(body, grid=(rows // bm,), in_specs=specs, out_specs=o_specs)(*piped, *outs)

    return pallas.program(kernel, spec)
