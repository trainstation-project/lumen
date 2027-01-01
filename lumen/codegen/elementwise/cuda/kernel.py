import functools
import inspect
import types

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64


THREADS = 256
STEP_BYTES = 16


def fast(f):
    # CuTe accepts either `fastmath` or `rounding`, so drop `rounding` when enabling fastmath.
    try:
        takes = "fastmath" in inspect.signature(f).parameters
    except (TypeError, ValueError):
        takes = False

    if not takes:
        return f

    @functools.wraps(f)
    def call(*args, rounding=None, **kwargs):
        return f(*args, fastmath=True, **kwargs)

    return call


FAST_MATH = types.SimpleNamespace(
    **{name: fast(f) if callable(f) else f for name, f in vars(cute.math).items() if not name.startswith("_")}
)


def vectors(t, V):
    return cute.make_tensor(t.iterator, cute.make_layout((V, cute.size(t) // V), stride=(1, V)))


class ElementwiseKernel:
    def __init__(
        self,
        body,
        segments,
        types,
        spans,
        fragments_in,
        fragments_out,
        contiguous,
        vectorized,
        threads=THREADS,
        step_bytes=STEP_BYTES,
    ):
        self.body = body
        self.segments = segments
        self.types = types
        self.spans = spans
        self.fragments_in = fragments_in
        self.fragments_out = fragments_out
        self.contiguous = contiguous
        self.vectorized = vectorized
        self.threads = threads
        self.step_bytes = step_bytes

    @cute.kernel
    def kernel(self, ins: list, outs: list):
        THREAD_ID, _, _ = cute.arch.thread_idx()
        BLOCK_ID, _, _ = cute.arch.block_idx()
        NUM_BLOCKS, _, _ = cute.arch.grid_dim()

        # Pointers keep only their storage type, so retype each (the body reads unsigned ints, which stay
        # signless, by bitcasts).
        flat = [
            cute.make_tensor(cute.recast_ptr(p, dtype=dtype), cute.make_layout(span))
            for p, dtype, span in zip(list(ins) + list(outs), self.types, self.spans)
        ]
        ins, outs = flat[: len(ins)], flat[len(ins) :]

        widest = max(t.element_type.width for t in list(ins) + list(outs))
        THREADS = self.threads
        V = max(self.step_bytes * 8 // widest, 1)
        tile = THREADS * V

        self._dispatch(ins, outs, BLOCK_ID, THREAD_ID, THREADS, V, tile, 0, 0)

    @cute.jit
    def _dispatch(
        self,
        ins: list,
        outs: list,
        BLOCK_ID,
        THREAD_ID,
        THREADS: cutlass.Constexpr,
        V: cutlass.Constexpr,
        tile: cutlass.Constexpr,
        SEGMENT: cutlass.Constexpr,
        first_block: cutlass.Constexpr,
    ):
        if cutlass.const_expr(SEGMENT < len(self.segments)):
            n = self.segments[SEGMENT]
            seg_blocks = (n + tile - 1) // tile

            if cutlass.const_expr(SEGMENT + 1 == len(self.segments)):
                self._run_segment(ins, outs, BLOCK_ID, THREAD_ID, THREADS, V, tile, SEGMENT, first_block)
            else:
                if BLOCK_ID < first_block + seg_blocks:
                    self._run_segment(ins, outs, BLOCK_ID, THREAD_ID, THREADS, V, tile, SEGMENT, first_block)
                else:
                    self._dispatch(
                        ins, outs, BLOCK_ID, THREAD_ID, THREADS, V, tile, SEGMENT + 1, first_block + seg_blocks
                    )

    @cute.jit
    def _run_segment(
        self,
        ins: list,
        outs: list,
        BLOCK_ID,
        THREAD_ID,
        THREADS: cutlass.Constexpr,
        V: cutlass.Constexpr,
        tile: cutlass.Constexpr,
        SEGMENT: cutlass.Constexpr,
        first_block: cutlass.Constexpr,
    ):
        n = self.segments[SEGMENT]
        Index = Int32 if n < 2**31 - tile else Int64
        tiles = n // tile
        local_block = Index(BLOCK_ID - first_block)

        if local_block < tiles:
            if cutlass.const_expr(self.vectorized and self.contiguous[SEGMENT]):
                # The thread's vector: elements `q * V` to `q * V + V - 1`.
                q = local_block * THREADS + Index(THREAD_ID)
                fins = list(ins)
                fouts = list(outs)

                for k in self.fragments_in[SEGMENT]:
                    fins[k] = cute.make_rmem_tensor((V,), ins[k].element_type)
                    fins[k].store(vectors(ins[k], V)[(None, q)].load())

                for k in self.fragments_out[SEGMENT]:
                    fouts[k] = cute.make_rmem_tensor((V,), outs[k].element_type)

                for v in cutlass.range_constexpr(V):
                    self.body(ins, outs, fins, fouts, q * V + v, v, SEGMENT)

                for k in self.fragments_out[SEGMENT]:
                    vectors(outs[k], V)[(None, q)].store(fouts[k].load())
            else:
                base = local_block * tile + Index(THREAD_ID)

                for v in cutlass.range_constexpr(V):
                    j = base + v * THREADS
                    self.body(ins, outs, ins, outs, j, j, SEGMENT)
        elif cutlass.const_expr(tiles * tile < n):
            j = Index(tiles * tile) + Index(THREAD_ID)

            while j < n:
                self.body(ins, outs, ins, outs, j, j, SEGMENT)
                j += THREADS

    @cute.jit
    def launch(self, ins: list, outs: list, blocks: Int32, stream: cuda.CUstream):
        self.kernel(ins, outs).launch(grid=[blocks, 1, 1], block=[self.threads, 1, 1], stream=stream)


class SharedElementwiseKernel:
    """Runs one shared body over isomorphic segments after selecting the active block's pointers and size."""

    def __init__(
        self,
        select,
        body,
        segments,
        in_types,
        out_type,
        vectorized,
        threads=THREADS,
        step_bytes=STEP_BYTES,
    ):
        self.select = select
        self.body = body
        self.segments = segments
        self.in_types = in_types
        self.out_type = out_type
        self.vectorized = vectorized
        self.threads = threads
        self.step_bytes = step_bytes

    @cute.kernel
    def kernel(self, ins: list, outs: list):
        THREAD_ID, _, _ = cute.arch.thread_idx()
        BLOCK_ID, _, _ = cute.arch.block_idx()

        widest = max(max(t.width for t in self.in_types), self.out_type.width)
        THREADS = self.threads
        V = max(self.step_bytes * 8 // widest, 1)
        tile = THREADS * V
        Index = Int64 if max(self.segments) >= 2**31 - tile else Int32

        selected_ins, selected_out, n, local_block = self.select(ins, outs, BLOCK_ID, tile, Index)
        n = Index(n)
        local_block = Index(local_block)
        tiles = n // tile

        flat_ins = [
            cute.make_tensor(cute.recast_ptr(p, dtype=dtype), cute.make_layout(n))
            for p, dtype in zip(selected_ins, self.in_types)
        ]
        flat_out = cute.make_tensor(cute.recast_ptr(selected_out, dtype=self.out_type), cute.make_layout(n))

        if local_block < tiles:
            if cutlass.const_expr(self.vectorized):
                q = local_block * THREADS + Index(THREAD_ID)
                fins = [cute.make_rmem_tensor((V,), t.element_type) for t in flat_ins]

                for k in cutlass.range_constexpr(len(self.in_types)):
                    fins[k].store(vectors(flat_ins[k], V)[(None, q)].load())

                fout = cute.make_rmem_tensor((V,), flat_out.element_type)

                for v in cutlass.range_constexpr(V):
                    self.body(fins, fout, v)

                vectors(flat_out, V)[(None, q)].store(fout.load())
            else:
                base = local_block * tile + Index(THREAD_ID)

                for v in cutlass.range_constexpr(V):
                    j = base + v * THREADS
                    self.body(flat_ins, flat_out, j)
        else:
            j = tiles * tile + Index(THREAD_ID)

            while j < n:
                self.body(flat_ins, flat_out, j)
                j += THREADS

    @cute.jit
    def launch(self, ins: list, outs: list, blocks: Int32, stream: cuda.CUstream):
        self.kernel(ins, outs).launch(grid=[blocks, 1, 1], block=[self.threads, 1, 1], stream=stream)
