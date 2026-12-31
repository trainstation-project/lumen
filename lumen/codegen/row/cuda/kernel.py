"""Row reduction kernel adapted from QuACK's ReductionBase, Softmax, and row_reduce."""

import builtins
import linecache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.base_dsl.enums import Arch
from cutlass.cute.runtime import make_ptr

from lumen.codegen.devices.cuda import VECTOR_BYTES, check, compiled_cubin, modules
from lumen.kernels.cuda.reduce import block_or_cluster_reduce, warp_reduce
from lumen.kernels.cuda.reduction_base import ReductionBase


def threads_per_row_for(n):
    for limit, threads in [(64, 8), (128, 16), (3072, 32), (6144, 64), (16384, 128)]:
        if n <= limit:
            return threads
    return 256


def num_threads_for(n, threads_per_row):
    return max(128 if n <= 16384 else 256, threads_per_row)


def cluster_n_for(n, dtype_width, threads_per_row):
    arch = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
    if arch < Arch.sm_90:
        return 1
    max_cluster = 8 if arch.major == 12 else 16
    if arch.major == 12 and dtype_width >= 32:
        thresholds = [(16 * 1024, 1), (32 * 1024, 2), (64 * 1024, 4), (128 * 1024, 8)]
    elif dtype_width == 16:
        thresholds = [(16 * 1024, 1), (32 * 1024, 2), (64 * 1024, 4), (128 * 1024, 8)]
    else:
        thresholds = [(32 * 1024, 1), (64 * 1024, 2), (128 * 1024, 4), (256 * 1024, 8)]
    cluster_n = max_cluster
    for limit, cluster in thresholds:
        if n <= limit:
            cluster_n = cluster
            break
    max_for_n = max(1, n // threads_per_row)
    return min(cluster_n, max_for_n)


@cute.jit
def add_f16(a, b):
    return cute.math.add(a, b, rounding=cute.math.RoundingMode.NEAREST_EVEN).to(cutlass.Float16).to(cutlass.Float32)


@cute.jit
def add_bf16(a, b):
    return cute.math.add(a, b, rounding=cute.math.RoundingMode.NEAREST_EVEN).to(cutlass.BFloat16).to(cutlass.Float32)


@cute.jit
def reduce_stage(
    val,
    op,
    init_val,
    stage: cutlass.Constexpr,
    threads_per_row: cutlass.Constexpr,
    cluster_n: cutlass.Constexpr,
    bufs,
    mbar_ptr,
    dtype: cutlass.Constexpr,
):
    val = warp_reduce(val, op, threads_in_group=min(threads_per_row, cute.arch.WARP_SIZE), dtype=dtype)
    if const_expr(stage == 0 and cluster_n > 1):
        cute.arch.cluster_wait()
    if const_expr(threads_per_row > cute.arch.WARP_SIZE or cluster_n > 1):
        buf = bufs[stage]
        mbar = (mbar_ptr + stage) if const_expr(cluster_n > 1) else None
        val = block_or_cluster_reduce(val, op, buf, mbar, init_val=init_val, dtype=dtype)
    return val


class RowKernel(ReductionBase):
    def __init__(self, body, types, spans, width, red_types, threads_per_row, num_threads, cluster_n):
        super().__init__(Float32, width, stage=max(len(red_types), 1), reduction_dtype=Float32)
        self.body = body
        self.types = types
        self.spans = spans
        self.red_types = red_types
        self._threads_per_row_val = threads_per_row
        self._num_threads_val = num_threads
        self.cluster_n = cluster_n
        self.rows_per_block = num_threads // threads_per_row
        self.warps_per_row = max(threads_per_row // cute.arch.WARP_SIZE, 1)

    def _threads_per_row(self):
        return self._threads_per_row_val

    def _num_threads(self):
        return self._num_threads_val

    def _set_cluster_n(self):
        pass

    @cute.kernel
    def kernel(self, ins: list, outs: list, rows: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cluster_y = const_expr(0) if const_expr(self.cluster_n == 1) else cute.arch.block_idx()[1]

        flat = [
            cute.make_tensor(cute.recast_ptr(p, dtype=dtype), cute.make_layout(span))
            for p, dtype, span in zip(list(ins) + list(outs), self.types, self.spans)
        ]
        ins, outs = flat[: len(ins)], flat[len(ins) :]

        row_in_block = tidx // self._threads_per_row_val
        tid = tidx % self._threads_per_row_val
        row = Int64(bidx) * Int64(self.rows_per_block) + Int64(row_in_block)

        if const_expr((self.warps_per_row > 1 or self.cluster_n > 1) and len(self.red_types) > 0):
            smem = cutlass.utils.SmemAllocator()
            layout = cute.make_ordered_layout(
                (self.rows_per_block, (self.warps_per_row, self.cluster_n)),
                order=(1, 0),
            )
            bufs = tuple(smem.allocate_tensor(dt, layout, byte_alignment=8) for dt in self.red_types)
            if const_expr(self.cluster_n > 1):
                mbar_ptr = smem.allocate_array(Int64, num_elems=len(self.red_types))
                num_warps = self._num_threads_val // cute.arch.WARP_SIZE
                self._initialize_cluster(tidx, mbar_ptr, num_warps)
            else:
                mbar_ptr = None
        else:
            bufs = ()
            mbar_ptr = None

        self.body(
            ins,
            outs,
            row,
            cluster_y,
            tid,
            rows,
            self.N,
            self._threads_per_row_val,
            self.cluster_n,
            bufs,
            mbar_ptr,
        )

    @cute.jit
    def launch(self, ins: list, outs: list, rows: Int64, blocks: Int32, stream: cuda.CUstream):
        self.kernel(ins, outs, rows).launch(
            grid=[blocks, self.cluster_n, 1],
            block=[self._num_threads_val, 1, 1],
            cluster=[1, self.cluster_n, 1] if const_expr(self.cluster_n > 1) else None,
            stream=stream,
        )


def compile(name, source, dtypes, aligned, width):
    filename = f"<lumen {name}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    scope = {"__name__": name}
    exec(builtins.compile(source, filename, "exec"), scope)

    align = VECTOR_BYTES if aligned else None
    types = [getattr(cutlass, d.removeprefix("cutlass.")) for d in dtypes]
    pointers = [make_ptr(t, VECTOR_BYTES, cute.AddressSpace.gmem, assumed_align=align) for t in types]
    tpr = threads_per_row_for(width)
    num_threads = num_threads_for(width, tpr)
    max_width = max(t.width for t in types)
    cluster_n = cluster_n_for(width, max_width, tpr)

    compiled, cubin = compiled_cubin(
        scope["launch"], *pointers, Int64(1), Int32(1), cuda.CUstream(0), tpr, num_threads, cluster_n
    )
    (entry,) = compiled.kernel_info

    status, module = cuda.cuModuleLoadData(cubin)
    check(status, name)
    modules.append(module)
    status, function = cuda.cuModuleGetFunction(module, entry.encode())
    check(status, name)

    sizes = []
    while (info := cuda.cuFuncGetParamInfo(function, len(sizes)))[0] == cuda.CUresult.CUDA_SUCCESS:
        sizes.append(info[2])
    expected = [8] * (len(dtypes) + 1)
    if sizes != expected:
        raise RuntimeError(f"row: the CUDA kernel's parameters are {sizes} bytes, not {expected}")

    return int(function), num_threads // 32, 0, True, ["*"] * len(dtypes) + ["i64"], cluster_n, num_threads // tpr
