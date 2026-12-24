"""Pallas program for a TPU dot with a fused elementwise epilogue."""

import lumen
import lumen.functional as F
from lumen.codegen.devices.tpu import computed, pallas
from lumen.kernels import pallas as pl


# Length of the SMEM row holding a cache update's fetched start row.
SCALARS = pallas.LANES


def _bits(dtype):
    """Bits of one element of ``dtype``."""
    return {"bfloat16": 16, "float16": 16, "int16": 16, "uint16": 16, "int8": 8, "uint8": 8, "bool": 32}.get(dtype, 32)


def program(spec):
    """The dot of ``spec``: ``batch``, ``lead``, ``m``, ``n``, ``k``,
    ``transposed`` (a ``[n, k]`` rhs), ``lhs_transposed`` (a ``[k, m]``
    lhs), ``lhs`` (the sizes of the lhs's parts, buffers of their own side
    by side along k if ``lhs_k``, else m; none: one buffer), the
    ``operands`` and ``value`` (its result's) dtypes, ``stored`` (each
    operand's dtype in memory: a wider one is cast block by block, a
    prologue cast), ``blocks`` (bm, bn,
    bk), ``widths`` (its members: ranges of its rows if ``split_rows``, else of
    its columns, in order), ``inputs`` (its epilogue's other operands,
    each ``[dtype, 0-d, member, raw]``: ``raw`` ones, a cache update's
    cache and row, read whole), ``nodes`` (its epilogue, as the
    elementwise kernel's, its values the result, the inputs, then the
    nodes), ``outputs`` (each ``[value, member, dtype, n, start, output]``:
    written at columns ``start`` on of a buffer ``n`` wide, or, ``n`` 0, a
    buffer of its own) and ``updates`` (each ``[output, value, member,
    dtype, cache, pos, [b, heads, rows, w]]``: the member's value split into
    heads ``w`` wide, written into rows ``pos`` on of input ``cache`` of that
    shape, which the output is, after copying it there when it isn't
    in place; or, ``cache`` and ``pos`` null, into the output's own rows
    from 0, heads-major; or, with the last flag, of one row, as the rows
    of one ``[heads, w]`` matrix a batch index). With ``together``, members of one width, each step
    computes every member's block at its columns, from a stream of the rhs's
    blocks each, so the epilogue reads them all. ``views`` (the lhs's, the
    rhs's): each ``null`` or ``[rows, columns, row, column]``, the operand
    a slice from ``row`` and ``column`` of a value whose buffer it reads,
    viewed with slabs of ``rows`` rows and ``columns`` columns. Its scalars
    are the rows of the lhs's parts, the rhs, the inputs and the
    outputs."""
    batch, lead, m, n, k = spec["batch"], spec["lead"], spec["m"], spec["n"], spec["k"]
    bm, bn, bk = spec["blocks"]
    t, tl = spec["transposed"], spec["lhs_transposed"]
    dtype, value = spec["operands"], spec["value"]
    # Each operand as stored: a wider one (a float32 weight cast in the prologue) is cast block by block.
    stored = spec.get("stored", [dtype, dtype])
    mb, nb, kb = m // bm, n // bn, k // bk
    widths, inputs, nodes, outputs, views, updates = (
        spec[k] for k in ("widths", "inputs", "nodes", "outputs", "views", "updates")
    )
    rows_split, lhs_k, together = spec["split_rows"], spec["lhs_k"], spec["together"]
    # Members and lhs parts are tiled in whole blocks; these are their block offsets and counts.
    parts = spec["lhs"] or [k if lhs_k else m]
    unit = bm if rows_split else bn
    starts = [sum(widths[:p]) // unit for p in range(len(widths))]
    counts = [w // unit for w in widths]
    part_unit = bk if lhs_k else bm
    part_starts = [sum(parts[:p]) // part_unit for p in range(len(parts))]
    part_counts = [w // part_unit for w in parts]
    blocked = [i for i, (_, scalar, _, raw) in enumerate(inputs) if not scalar and not raw]
    split = len(parts) > 1
    results = len(widths)
    streams = results if together else 1
    if together:
        nb = widths[0] // bn

    def rhs_batch(b):
        """The rhs batch of grid batch ``b``: lhs batches are ``lead`` times as many."""
        if lead == 1:
            return b
        return b // lead

    def clamp(x, start, count):
        """``x`` shifted by ``start`` and clamped to ``[0, count)``, so a block index stays in a member's range."""
        if isinstance(x, int):
            return min(max(x - start, 0), count - 1)
        return F.minimum(F.maximum(x - start, 0), count - 1)

    def between(x, lo, hi):
        """``x`` clamped to ``[lo, hi]``."""
        if isinstance(x, int) and isinstance(lo, int) and isinstance(hi, int):
            return min(max(x, lo), hi)
        return F.minimum(F.maximum(x, lo), hi)

    def within(x, start, count):
        """Whether block index ``x`` falls in ``[start, start + count)``."""
        return (x >= start) & (x < start + count)

    def product(xb, yb):
        """The float32 product of an lhs and rhs block, honouring both transposes."""
        x, y = xb[...], yb[...]
        x = x if stored[0] == dtype else x.to(dtype)
        y = y if stored[1] == dtype else y.to(dtype)
        if not tl:
            return pl.dot(x, y, trans_b=t)
        numbers = (([0], [1 if t else 0]), ([], []))
        return pl.dot_general(x, y, numbers, preferred_element_type="float32")

    def shifted(k, index, block):
        """Block index map ``index`` of operand ``k`` (blocks ``block`` of
        its rows and columns), stepping from its slice's start when it
        reads a view."""
        if views[k] is None:
            return index
        _, _, row, column = views[k]

        def at(*grid):
            """The block of grid step ``grid`` in the viewed value."""
            b, i, j = index(*grid)
            return b, i + row // block[0], j + column // block[1]

        return at

    def viewed(k, memory, row, shape):
        """Operand ``k`` of ``shape``, at ``row`` of ``memory``, as stored:
        its buffer's value with the view's rows and columns when it reads
        one."""
        if views[k] is not None:
            shape = (shape[0], *views[k][:2])
        return pallas.view(memory, row, shape, stored[k])

    def cache_writes(rows, memory, result, first, base):
        """The writer of each block written by heads, its targets set up: a cache read in place, or copied into
        its output first, its rows' start read; a heads-major output written from row 0. ``first`` is the row of
        the first epilogue input, ``base`` the first output's."""
        caches, outs, at = [], [], []
        for o, _, _, d, cache, pos, (b, heads, height, w), matrix in updates:
            shape = (b, heads, w) if matrix else (b * heads, height, w)
            target = pallas.view(result, rows[base + o], shape, d)
            caches.append(target)
            if cache is None:
                at.append(0)
                continue
            source_row, target_row = rows[first + cache], rows[base + o]
            source = pallas.view(memory, source_row, (b * heads, height, w), d)

            def copied(source=source, target=target):
                """Copies the cache into the output, which isn't it."""
                pl.async_copy(source, target, pl.scratch(pl.SemaphoreType.DMA)).wait()

            # A cache in another buffer is never the output; in the output's, it is unless at another row.
            if pallas.same_buffer(source_row, target_row):
                pl.when(source_row != target_row)(copied)
            else:
                copied()

            held = pl.scratch(pl.SMEM((1, SCALARS), "int32"))
            pl.async_copy(
                pallas.view(memory, rows[first + pos], (SCALARS,), "int32"),
                held.at[0],
                pl.scratch(pl.SemaphoreType.DMA),
            ).wait()
            at.append(held[0, 0])

        def write(u, p, block):
            """Writes ``block`` (member ``p``'s, at this grid step) into update ``u``'s cache: each head's rows by a
            read, merge and write of the tile-aligned window holding them, the rows rolled into place, or, when they
            fill whole tiles of a heads-major output, written as they are. Every head's window is read at once, then
            every head's written at once."""
            _, _, _, d, cache, _, (b, heads, height, w), matrix = updates[u]
            if matrix:
                return heads_rows(u, p, block)
            tile = 8 * (32 // _bits(d))
            count = bn // w
            first_head = (pl.program_id(2) - starts[p]) * count
            # A heads-major output (no cache: from row 0) whose row blocks fill whole tiles, or are all its rows: each
            # head's rows are written as they are, nothing around them to keep.
            if cache is None and height % bm == 0 and (bm == height or bm % tile == 0):
                buffers, stores = pl.scratch(pl.VMEM((count, bm, w), d)), pl.scratch(pl.SemaphoreType.DMA((count,)))
                writes = []
                for k in range(count):
                    target = caches[u].at[pl.program_id(0) * heads + first_head + k, pl.ds(pl.program_id(1) * bm, bm)]
                    buffers[k] = block[:, k * w : (k + 1) * w].to(d)
                    writes.append(pl.make_async_copy(buffers.at[k], target, stores.at[k]))
                    writes[-1].start()
                for c in writes:
                    c.wait()
                return
            window = min(-(-(bm + tile - 1) // tile) * tile, height)
            wide = "float32" if d.startswith(("float", "bfloat")) else "int32"
            row = at[u] + pl.program_id(1) * bm
            top = pl.multiple_of(F.minimum(F.maximum(row // tile * tile, 0), height - window), tile)
            shift = row - top
            buffers = pl.scratch(pl.VMEM((count, window, w), d))
            reads, stores = pl.scratch(pl.SemaphoreType.DMA((count,))), pl.scratch(pl.SemaphoreType.DMA((count,)))
            inside = pl.broadcasted_iota("int32", (window, w), 0)
            seen = (inside >= shift) & (inside < shift + bm)
            targets = [
                caches[u].at[pl.program_id(0) * heads + first_head + k, pl.ds(top, window)] for k in range(count)
            ]
            loads = [pl.make_async_copy(targets[k], buffers.at[k], reads.at[k]) for k in range(count)]
            for c in loads:
                c.start()
            writes = []
            for k in range(count):
                loads[k].wait()
                piece = block[:, k * w : (k + 1) * w].to(wide)
                if window > bm:
                    piece = F.cat([piece, lumen.zeros((window - bm, w), wide)], 0)
                placed = pl.roll(piece, shift, 0)
                buffers[k] = F.where(seen, placed, buffers[k].to(wide)).to(d)
                writes.append(pl.make_async_copy(buffers.at[k], targets[k], stores.at[k]))
                writes[-1].start()
            for c in writes:
                c.wait()

        def heads_rows(u, p, block):
            """Writes row 0 of ``block`` (member ``p``'s, at this grid step, of one row) as rows of update ``u``'s
            matrix, one a head: its heads gathered into rows, then read, merged and written as the tile-aligned
            window of the matrix holding them."""
            _, _, _, d, _, _, (b, heads, height, w), _ = updates[u]
            tile = 8 * (32 // _bits(d))
            count = bn // w
            window = min(-(-(count + tile - 1) // tile) * tile, heads)
            wide = "float32" if d.startswith(("float", "bfloat")) else "int32"
            first_head = (pl.program_id(2) - starts[p]) * count
            top = pl.multiple_of(F.minimum(first_head // tile * tile, heads - window), tile)
            shift = first_head - top
            index = pl.broadcasted_iota("int32", (count, w), 0)
            piece = lumen.zeros((count, w), wide)
            for k in range(count):
                row = block[0:1, k * w : (k + 1) * w].to(wide).expand((count, w))
                piece = F.where(index == k, row, piece)
            if window > count:
                piece = F.cat([piece, lumen.zeros((window - count, w), wide)], 0)
            placed = pl.roll(piece, shift, 0)
            inside = pl.broadcasted_iota("int32", (window, w), 0)
            seen = (inside >= shift) & (inside < shift + count)
            target = caches[u].at[pl.program_id(0), pl.ds(top, window)]
            buffer = pl.scratch(pl.VMEM((window, w), d))
            pl.async_copy(target, buffer, pl.scratch(pl.SemaphoreType.DMA)).wait()
            buffer[...] = F.where(seen, placed, buffer[...].to(wide)).to(d)
            pl.async_copy(buffer, target, pl.scratch(pl.SemaphoreType.DMA)).wait()

        return write

    def needed(indices):
        """The values ``indices`` are computed from, and they."""
        first = results + len(inputs)
        stack, seen = list(indices), set()
        while stack:
            v = stack.pop()
            if v not in seen:
                seen.add(v)
                if v >= first:
                    stack.extend(nodes[v - first]["args"])
        return seen

    def kernel(rows, memory, result, *scratch):
        """Reads the operands from ``memory`` and pipelines the blocked dot and epilogue into ``result``."""

        def copy(src, dst):
            """Blocking DMA of ``src`` into ``dst``."""
            c = pl.make_async_copy(src, dst, pl.scratch(pl.SemaphoreType.DMA))
            c.start()
            c.wait()

        def lhs_shape(size):
            """Shape of an lhs part ``size`` long along its split axis."""
            free, contracting = (m, size) if lhs_k else (size, k)
            return (batch * lead, contracting, free) if tl else (batch * lead, free, contracting)

        xs = [viewed(0, memory, rows[p], lhs_shape(size)) for p, size in enumerate(parts)]
        r = len(parts)
        y = viewed(1, memory, rows[r], (batch, n, k) if t else (batch, k, n))
        # Scalar epilogue inputs are copied to VMEM once, up front.
        scalars = {}
        for i, (d, scalar, _, raw) in enumerate(inputs):
            if scalar and not raw:
                scalars[i] = pl.scratch(pl.VMEM((1,), d))
                copy(pallas.view(memory, rows[r + 1 + i], (), d), scalars[i])
        read = {i: s[...] for i, s in scalars.items()}

        def member_shape(p):
            """Shape of member ``p``'s slab of rows or columns."""
            return (batch * lead, widths[p], n) if rows_split else (batch * lead, m, widths[p])

        extra = [pallas.view(memory, rows[r + 1 + i], member_shape(inputs[i][2]), inputs[i][0]) for i in blocked]
        base = r + 1 + len(inputs)
        outs = [
            pallas.view(result, rows[base + o], (batch * lead, m, whole) if whole else member_shape(p), d)
            for _, p, d, whole, _, o in outputs
        ]
        writes = cache_writes(rows, memory, result, r + 1, base)

        def lhs_spec(p):
            """Block spec of lhs part ``p``, its block index clamped into the part."""
            start, count = part_starts[p], part_counts[p]

            def index(b, i, j, s):
                """Lhs block of grid step ``(b, i, j, s)``."""
                if split and lhs_k:
                    s = clamp(s, start, count)
                elif split:
                    i = clamp(i, start, count)
                return (b, s, i) if tl else (b, i, s)

            block = (bk, bm) if tl else (bm, bk)
            return pl.BlockSpec((None, *block), shifted(0, index, block))

        x_specs = [lhs_spec(p) for p in range(len(parts))]

        def rhs_spec(p):
            """Block spec of rhs stream ``p``, offset to its member's columns when ``together``."""
            at = starts[p] if together else 0

            def index(b, i, j, s):
                """Rhs block of grid step ``(b, i, j, s)``."""
                if at:
                    j = j + at
                return (rhs_batch(b), j, s) if t else (rhs_batch(b), s, j)

            block = (bn, bk) if t else (bk, bn)
            return pl.BlockSpec((None, *block), shifted(1, index, block))

        y_specs = [rhs_spec(p) for p in range(streams)]

        def member_spec(p, at=0):
            """Block spec of member ``p``'s blocks, shifted ``at`` columns into a shared output."""
            start, count = starts[p], counts[p]

            def index(b, i, j, s):
                """Member block of grid step ``(b, i, j, s)``."""
                if rows_split:
                    # Off its rows, a member stays on its first block (before them) or last (after), so the
                    # pipeline writes no block back it didn't compute: its column steps would each write one.
                    before = between(start - i, 0, 1)
                    after = between(i - start - count + 1, 0, 1)
                    return b, clamp(i, start, count), between(j, (nb - 1) * after, (nb - 1) * (1 - before))
                column = j if together else clamp(j, start, count)
                if at and isinstance(column, int):
                    column += at // bn
                elif at:
                    column = column + at // bn
                return b, i, column

            return pl.BlockSpec((None, bm, bn), index)

        e_specs = [member_spec(inputs[i][2]) for i in blocked]
        o_specs = [member_spec(p, at) for _, p, _, _, at, _ in outputs]

        def finish(accs, blocks, obs):
            """Runs the epilogue on the accumulated ``accs`` and writes each output block of the current member."""
            products = [a.to(value) for a in accs] * (results // len(accs))
            members = [0] if together else sorted({o[1] for o in outputs} | {u[2] for u in updates})
            for p in members:
                written = [o for o, out in enumerate(outputs) if together or out[1] == p]
                cached = [u for u, update in enumerate(updates) if update[2] == p]

                def store(written=written, cached=cached, p=p):
                    """Computes the nodes the member's outputs need and writes them."""
                    wanted = needed([outputs[o][0] for o in written] + [updates[u][1] for u in cached])
                    # A raw input (a cache update's cache or row) is no value of the block.
                    values = products + [
                        read[i] if i in read else blocks[blocked.index(i)][...] if i in blocked else None
                        for i in range(len(inputs))
                    ]
                    first = len(values)
                    values += [None] * len(nodes)
                    for v in sorted(w for w in wanted if w >= first):
                        node = nodes[v - first]
                        values[v] = computed(
                            [{**node, "args": list(range(len(node["args"])))}],
                            [values[a] for a in node["args"]],
                            (bm, bn),
                        )[-1]
                    for o in written:
                        obs[o][...] = values[outputs[o][0]].to(outputs[o][2])
                    for u in cached:
                        writes(u, p, values[updates[u][1]])

                if len(members) == 1:
                    store()
                    continue
                at = pl.program_id(1 if rows_split else 2)
                pl.when(within(at, starts[p], counts[p]))(store)

        def body(*refs):
            """One grid step: accumulate this K block's product, finishing on the last."""
            xbs, ybs = refs[: len(parts)], refs[len(parts) : len(parts) + streams]
            rest = refs[len(parts) + streams :]
            blocks, obs = rest[: len(blocked)], rest[len(blocked) :]
            if kb == 1 and not split:
                finish([product(xbs[0], yb) for yb in ybs], blocks, obs)
                return
            step = pl.program_id(3)

            @pl.when(step == 0)
            def _():
                """Zeroes the accumulators on the first K step."""
                for acc in scratch:
                    acc[...] = 0.0

            if not split:
                for acc, yb in zip(scratch, ybs):
                    acc[...] += product(xbs[0], yb)
            for p, xb in enumerate(xbs if split else []):
                # A split lhs adds only the part whose block range holds this step.
                at = pl.program_id(3 if lhs_k else 1)

                @pl.when(within(at, part_starts[p], part_counts[p]))
                def _(xb=xb):
                    """Accumulates part ``xb``'s product."""
                    scratch[0][...] += product(xb, ybs[0])

            @pl.when(step == kb - 1)
            def _():
                """Runs the epilogue after the last K step."""
                finish([acc[...] for acc in scratch], blocks, obs)

        grid = (batch * lead, mb, nb, kb)
        in_specs = x_specs + y_specs + e_specs
        # A window the kernel before handed on holds the rhs's (first stream's) first block already.
        handed = pallas.carried()
        prefetched = {} if handed is None else {len(parts): handed}
        pl.emit_pipeline(body, grid=grid, in_specs=in_specs, out_specs=o_specs, prefetched=prefetched)(
            *xs, *[y] * streams, *extra, *outs
        )

    accumulated = kb > 1 or split
    scratch = [pl.VMEM((bm, bn), "float32") for _ in range(streams)] if accumulated else []
    return pallas.program(kernel, spec, scratch=scratch)
