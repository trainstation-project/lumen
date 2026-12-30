from lumen.codegen.devices.tpu import pallas
from lumen.graph.tracing import prims
from lumen.kernels import pallas as pl


SUBLANES = pallas.SUBLANES


def program(spec):
    vocab, width, lead, picks, dtype = spec["vocab"], spec["width"], spec["lead"], spec["picks"], spec["dtype"]
    tb, bn, chunk = spec["tiles"], spec["bn"], spec["chunk"]
    tiles, groups = -(-vocab // SUBLANES), -(-picks // SUBLANES)
    indices = (picks,) if spec["flat"] else (lead, picks)
    shape = (SUBLANES, bn)

    def kernel(rows, memory, result):
        table = pallas.view(memory, rows[0], (tiles, SUBLANES, width), dtype)
        updates = pallas.view(memory, rows[2], (lead, groups, SUBLANES, width), dtype)
        out = pallas.view(result, rows[3], (tiles, SUBLANES, width), dtype)
        ids = pl.scratch(pl.SMEM(indices, "int32"))
        block = pl.scratch(pl.VMEM((tb, SUBLANES, bn), dtype))
        held = pl.scratch(pl.VMEM((chunk, SUBLANES, bn), dtype))
        sem = pl.scratch(pl.SemaphoreType.DMA)

        def copy(src, dst):
            c = pl.make_async_copy(src, dst, sem)
            c.start()
            c.wait()

        copy(pallas.view(memory, rows[1], indices, "int32"), ids)
        sublane = pl.broadcasted_iota("int32", shape, 0)

        def add(a, pick, k, first):
            row = ids[(pick,) if spec["flat"] else (a, pick)] - first * SUBLANES

            @pl.when(row >= 0)
            def _():
                @pl.when(row < tb * SUBLANES)
                def _():
                    t = row // SUBLANES
                    mine = prims.eq(sublane, prims.broadcast_in_dim(row % SUBLANES, shape, ()))
                    value = prims.broadcast_in_dim(held[k[0], pl.ds(k[1], 1), :], shape, (0, 1))
                    tile = block[t]
                    block[t] = prims.select(mine, prims.add(tile, value), tile)

        @pl.loop(0, width // bn)
        def _(j):
            columns = pl.ds(pl.multiple_of(j * bn, bn), bn)

            @pl.loop(0, tiles // tb)
            def _(i):
                first = i * tb
                copy(table.at[pl.ds(first, tb), :, columns], block)

                @pl.loop(0, lead)
                def _(a):
                    @pl.loop(0, groups // chunk)
                    def _(c):
                        copy(updates.at[a, pl.ds(c * chunk, chunk), :, columns], held)

                        @pl.loop(0, chunk)
                        def _(g):
                            for k in range(SUBLANES):
                                pick = (c * chunk + g) * SUBLANES + k

                                @pl.when(pick < picks)
                                def _():
                                    add(a, pick, (g, k), first)

                copy(block, out.at[pl.ds(first, tb), :, columns])

    return pallas.program(kernel, spec)
