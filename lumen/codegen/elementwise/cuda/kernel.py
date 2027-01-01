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

        first_block = 0

        for SEGMENT in cutlass.range_constexpr(len(self.segments)):
            n = self.segments[SEGMENT]
            Index = Int32 if n < 2**31 - tile else Int64
            tiles = n // tile
            seg_blocks = (n + tile - 1) // tile

            if BLOCK_ID >= first_block and BLOCK_ID < first_block + seg_blocks:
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

            first_block += seg_blocks

    @cute.jit
    def launch(self, ins: list, outs: list, blocks: Int32, stream: cuda.CUstream):
        self.kernel(ins, outs).launch(grid=[blocks, 1, 1], block=[self.threads, 1, 1], stream=stream)
