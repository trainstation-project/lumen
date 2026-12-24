"""Pallas TPU scatter-add: rows of updates added into a ``[vocab, n]`` table at int32 indices, in update order."""

from lumen.codegen.devices.tpu import pallas
from lumen.graph.tracing import prims
from lumen.kernels import pallas as pl


SUBLANES = pallas.SUBLANES


def program(spec):
    """The scatter-add of update rows into a float32 or int32 table of
    ``vocab`` rows at int32 indices ``[lead, picks]`` (``flat``: one row of
    ``picks``, stored as one dimension), the output a copy of the table with
    each update added at its index's row. The table and the updates are
    seen as their tiles, as a TPU stores them: rows padded to whole 8-row
    tiles, ``width`` the columns padded to whole lanes (padding adds to
    padding, which nothing reads). For each block of ``bn`` columns and of
    ``tiles`` of the table's 8-row tiles, it loads the block, walks the
    updates in order a ``chunk`` of 8-row groups at a time, adds each
    update falling in the block into its row (a select on the row's tile, so
    every other value stays as it is, ``-0.0`` included), and writes the
    block out: each row's updates are added in update order. The operands
    are the table, the indices and the updates, then the output."""
    vocab, width, lead, picks, dtype = spec["vocab"], spec["width"], spec["lead"], spec["picks"], spec["dtype"]
    tb, bn, chunk = spec["tiles"], spec["bn"], spec["chunk"]
    tiles, groups = -(-vocab // SUBLANES), -(-picks // SUBLANES)
    indices = (picks,) if spec["flat"] else (lead, picks)
    shape = (SUBLANES, bn)

    def kernel(rows, memory, result):
        """Scatters every update into the output, a block of the table at a time."""
        table = pallas.view(memory, rows[0], (tiles, SUBLANES, width), dtype)
        updates = pallas.view(memory, rows[2], (lead, groups, SUBLANES, width), dtype)
        out = pallas.view(result, rows[3], (tiles, SUBLANES, width), dtype)
        ids = pl.scratch(pl.SMEM(indices, "int32"))
        block = pl.scratch(pl.VMEM((tb, SUBLANES, bn), dtype))
        held = pl.scratch(pl.VMEM((chunk, SUBLANES, bn), dtype))
        sem = pl.scratch(pl.SemaphoreType.DMA)

        def copy(src, dst):
            """Copies `src` to `dst` with a blocking DMA."""
            c = pl.make_async_copy(src, dst, sem)
            c.start()
            c.wait()

        copy(pallas.view(memory, rows[1], indices, "int32"), ids)
        sublane = pl.broadcasted_iota("int32", shape, 0)

        def add(a, pick, k, first):
            """Adds update ``pick`` of index row ``a`` (row ``k`` of its group in ``held``) into ``block`` when its
            table row is among the block's, from tile ``first``."""
            row = ids[(pick,) if spec["flat"] else (a, pick)] - first * SUBLANES

            @pl.when(row >= 0)
            def _():
                """It is at or after the block's first row."""

                @pl.when(row < tb * SUBLANES)
                def _():
                    """It is in the block: added into its tile, at its row's sublane alone."""
                    t = row // SUBLANES
                    mine = prims.eq(sublane, prims.broadcast_in_dim(row % SUBLANES, shape, ()))
                    value = prims.broadcast_in_dim(held[k[0], pl.ds(k[1], 1), :], shape, (0, 1))
                    tile = block[t]
                    block[t] = prims.select(mine, prims.add(tile, value), tile)

        @pl.loop(0, width // bn)
        def _(j):
            """Scatters into the table's `j`-th block of columns."""
            columns = pl.ds(pl.multiple_of(j * bn, bn), bn)

            @pl.loop(0, tiles // tb)
            def _(i):
                """Scatters into the `i`-th block of the table's tiles."""
                first = i * tb
                copy(table.at[pl.ds(first, tb), :, columns], block)

                @pl.loop(0, lead)
                def _(a):
                    """Adds index row `a`'s updates."""

                    @pl.loop(0, groups // chunk)
                    def _(c):
                        """Adds the `c`-th chunk of the row's updates."""
                        copy(updates.at[a, pl.ds(c * chunk, chunk), :, columns], held)

                        @pl.loop(0, chunk)
                        def _(g):
                            """Adds the chunk's `g`-th group of 8 updates, in order."""
                            for k in range(SUBLANES):
                                pick = (c * chunk + g) * SUBLANES + k

                                @pl.when(pick < picks)
                                def _():
                                    """It is an update, not the group's padding."""
                                    add(a, pick, (g, k), first)

                copy(block, out.at[pl.ds(first, tb), :, columns])

    return pallas.program(kernel, spec)
