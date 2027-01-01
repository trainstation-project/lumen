"""Row reduction kernels built on QuACK's ReductionBase, tiled copies, and row reductions."""

import builtins
import linecache
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.base_dsl.enums import Arch
from cutlass.cute.runtime import make_ptr

import lumen.kernels.cuda.copy_utils as copy_utils
import lumen.kernels.cuda.layout_utils as layout_utils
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


def cluster_n_for(n, dtype_width, threads_per_row, vecsize=1):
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
    max_for_n = max(1, (n // vecsize) // threads_per_row)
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


def _reduction_smem_bytes(num_threads, threads_per_row, cluster_n, red_types):
    warps_per_row = max(threads_per_row // 32, 1)
    if not (warps_per_row > 1 or cluster_n > 1) or not red_types:
        return 0
    num_warps = num_threads // 32
    total = sum((num_warps * cluster_n * (dt.width // 8) + 7) & ~7 for dt in red_types)
    if cluster_n > 1:
        total += len(red_types) * 8
    return total


def _tiled_smem_bytes(width, vecsize, num_threads, threads_per_row, cluster_n, row_in_types, red_types):
    rows_per_block = num_threads // threads_per_row
    num_blocks_n = (width // vecsize + threads_per_row * cluster_n - 1) // (threads_per_row * cluster_n)
    cols = vecsize * num_blocks_n * threads_per_row
    sx = sum((rows_per_block * cols * (dt.width // 8) + 15) & ~15 for dt in row_in_types)
    return sx + _reduction_smem_bytes(num_threads, threads_per_row, cluster_n, red_types)


def _cutlass_types(names):
    return [getattr(cutlass, d.removeprefix("cutlass.")) for d in names]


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


class TiledRowKernel(ReductionBase):
    """Vectorized 128-bit tiled row kernel with cp.async and smem row caching."""

    def __init__(
        self,
        body,
        in_types,
        out_types,
        in_kinds,
        out_kinds,
        in_spans,
        out_spans,
        width,
        red_types,
        vecsize,
        threads_per_row,
        num_threads,
        cluster_n,
        reload_smem,
    ):
        super().__init__(Float32, width, stage=max(len(red_types), 1), reduction_dtype=Float32)
        self.body = body
        self.in_types = in_types
        self.out_types = out_types
        self.in_kinds = in_kinds
        self.out_kinds = out_kinds
        self.in_spans = in_spans
        self.out_spans = out_spans
        self.red_types = red_types
        self.vecsize = vecsize
        self._threads_per_row_val = threads_per_row
        self._num_threads_val = num_threads
        self.cluster_n = cluster_n
        self.reload_smem = reload_smem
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

        num_blocks_n = cute.ceil_div(self.N // self.vecsize, self._threads_per_row_val * self.cluster_n)
        tiler_mn = (self.rows_per_block, self.vecsize * num_blocks_n * self._threads_per_row_val)

        smem = cutlass.utils.SmemAllocator()
        s_row_list = []
        for k in cutlass.range_constexpr(len(self.in_types)):
            if const_expr(self.in_kinds[k] == "row"):
                s_row_list.append(
                    smem.allocate_tensor(
                        self.in_types[k],
                        cute.make_ordered_layout(tiler_mn, order=(1, 0)),
                        byte_alignment=16,
                    )
                )
            else:
                s_row_list.append(None)

        if const_expr((self.warps_per_row > 1 or self.cluster_n > 1) and len(self.red_types) > 0):
            red_layout = cute.make_ordered_layout(
                (self.rows_per_block, (self.warps_per_row, self.cluster_n)),
                order=(1, 0),
            )
            bufs = tuple(smem.allocate_tensor(dt, red_layout, byte_alignment=8) for dt in self.red_types)
            if const_expr(self.cluster_n > 1):
                mbar_ptr = smem.allocate_array(Int64, num_elems=len(self.red_types))
                num_warps = self._num_threads_val // cute.arch.WARP_SIZE
                self._initialize_cluster(tidx, mbar_ptr, num_warps)
            else:
                mbar_ptr = None
        else:
            bufs = ()
            mbar_ptr = None

        idX = cute.make_identity_tensor((rows, self.N))
        cX = cute.local_tile(idX, tiler_mn, (bidx, cluster_y))

        coord_dtype = self.in_types[0] if len(self.in_types) > 0 else self.out_types[0]
        for k in cutlass.range_constexpr(len(self.in_types)):
            if const_expr(self.in_kinds[k] in ("row", "col")):
                coord_dtype = self.in_types[k]
        for o in cutlass.range_constexpr(len(self.out_types)):
            if const_expr(self.out_kinds[o] == "row"):
                coord_dtype = self.out_types[o]

        coord_copy = copy_utils.tiled_copy_2d(
            coord_dtype, self._threads_per_row_val, self._num_threads_val, self.vecsize
        ).get_slice(tidx)
        tXcX = coord_copy.partition_S(cX)[(0, None), None, None]
        row = tXcX[0][0]
        tid = tidx % self._threads_per_row_val

        is_even_N = const_expr(self.N == tiler_mn[1] * self.cluster_n)
        tXpX = None if is_even_N else copy_utils.predicate_k(coord_copy.partition_S(cX), limit=self.N)

        raw_ins = [
            cute.make_tensor(cute.recast_ptr(p, dtype=dt), cute.make_layout(span))
            for p, dt, span in zip(ins, self.in_types, self.in_spans)
        ]
        raw_outs = [
            cute.make_tensor(cute.recast_ptr(p, dtype=dt), cute.make_layout(span))
            for p, dt, span in zip(outs, self.out_types, self.out_spans)
        ]

        fins = []
        any_async = False
        for k in cutlass.range_constexpr(len(self.in_types)):
            if const_expr(self.in_kinds[k] == "row"):
                dt = self.in_types[k]
                mIn = cute.make_tensor(
                    cute.recast_ptr(ins[k], dtype=dt),
                    cute.make_layout((rows, self.N), stride=(self.N, 1)),
                )
                gIn = cute.local_tile(mIn, tiler_mn, (bidx, cluster_y))
                tc = copy_utils.tiled_copy_2d(
                    dt, self._threads_per_row_val, self._num_threads_val, self.vecsize
                ).get_slice(tidx)
                tXgIn = tc.partition_S(gIn)
                tXsIn = tc.partition_D(s_row_list[k])
                tXrIn = cute.make_rmem_tensor_like(tXgIn)
                use_async = const_expr(self.vecsize * dt.width >= 32)
                if const_expr(use_async):
                    any_async = True
                if row < rows:
                    copy_utils.copy(tXgIn, tXsIn, pred=tXpX, is_async=use_async)
                fins.append((tXsIn, tXrIn))
            else:
                fins.append(None)

        if const_expr(any_async):
            cute.arch.cp_async_commit_group()

        col_fins = []
        for k in cutlass.range_constexpr(len(self.in_types)):
            if const_expr(self.in_kinds[k] == "col"):
                dt = self.in_types[k]
                mCol = layout_utils.expand(
                    cute.make_tensor(cute.recast_ptr(ins[k], dtype=dt), cute.make_layout((self.N,), stride=(1,))),
                    dim=0,
                    size=tiler_mn[0],
                )
                gCol = cute.local_tile(mCol, tiler_mn, (0, cluster_y))
                tc = copy_utils.tiled_copy_2d(
                    dt, self._threads_per_row_val, self._num_threads_val, self.vecsize
                ).get_slice(tidx)
                tXgCol = tc.partition_S(gCol)
                tXrCol = cute.make_rmem_tensor_like(tXgCol)
                copy_utils.copy(tXgCol, tXrCol, pred=tXpX)
                col_fins.append(tXrCol)
            else:
                col_fins.append(None)

        if const_expr(any_async):
            cute.arch.cp_async_wait_group(0)

        tXs_out = []
        tXr_out = []
        body_fins = []
        for k in cutlass.range_constexpr(len(self.in_types)):
            if const_expr(self.in_kinds[k] == "row"):
                tXsIn, tXrIn = fins[k]
                cute.autovec_copy(tXsIn, tXrIn)
                tXs_out.append(tXsIn)
                tXr_out.append(tXrIn)
                body_fins.append(tXrIn)
            elif const_expr(self.in_kinds[k] == "col"):
                tXs_out.append(None)
                tXr_out.append(None)
                body_fins.append(col_fins[k])
            else:
                tXs_out.append(None)
                tXr_out.append(None)
                body_fins.append(None)

        tXg_outs = []
        body_fouts = []
        for o in cutlass.range_constexpr(len(self.out_types)):
            if const_expr(self.out_kinds[o] == "row"):
                dt = self.out_types[o]
                mOut = cute.make_tensor(
                    cute.recast_ptr(outs[o], dtype=dt),
                    cute.make_layout((rows, self.N), stride=(self.N, 1)),
                )
                gOut = cute.local_tile(mOut, tiler_mn, (bidx, cluster_y))
                tc = copy_utils.tiled_copy_2d(
                    dt, self._threads_per_row_val, self._num_threads_val, self.vecsize
                ).get_slice(tidx)
                tXgOut = tc.partition_D(gOut)
                tXrOut = cute.make_rmem_tensor_like(tXgOut)
                tXg_outs.append(tXgOut)
                body_fouts.append(tXrOut)
            else:
                tXg_outs.append(None)
                body_fouts.append(None)

        loop_shape = tXcX.shape
        self.body(
            raw_ins,
            raw_outs,
            body_fins,
            body_fouts,
            tXs_out,
            tXr_out,
            row,
            cluster_y,
            tid,
            rows,
            self.N,
            self._threads_per_row_val,
            self.cluster_n,
            is_even_N,
            self.reload_smem,
            tXpX,
            tXcX,
            (self.vecsize, loop_shape[0], loop_shape[2]),
            bufs,
            mbar_ptr,
        )

        for o in cutlass.range_constexpr(len(self.out_types)):
            if const_expr(self.out_kinds[o] == "row"):
                if row < rows:
                    copy_utils.copy(body_fouts[o], tXg_outs[o], pred=tXpX)

    @cute.jit
    def launch(self, ins: list, outs: list, rows: Int64, blocks: Int32, stream: cuda.CUstream):
        self.kernel(ins, outs, rows).launch(
            grid=[blocks, self.cluster_n, 1],
            block=[self._num_threads_val, 1, 1],
            cluster=[1, self.cluster_n, 1] if const_expr(self.cluster_n > 1) else None,
            stream=stream,
        )


def compile(name, source, aligned, width, max_smem):
    filename = f"<lumen {name}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    scope = {"__name__": name}
    exec(builtins.compile(source, filename, "exec"), scope)

    tiled = scope.get("TILED", False)
    in_types = _cutlass_types(scope["IN_TYPES"])
    out_types = _cutlass_types(scope["OUT_TYPES"])
    red_types = _cutlass_types(scope["RED_TYPES"])
    tpr = threads_per_row_for(width)
    num_threads = num_threads_for(width, tpr)

    if tiled:
        in_kinds = scope["IN_KINDS"]
        out_kinds = scope["OUT_KINDS"]
        tiled_widths = [t.width for t, k in zip(in_types, in_kinds) if k in ("row", "col")] + [
            t.width for t, k in zip(out_types, out_kinds) if k == "row"
        ]
        max_width = max(tiled_widths)
        vecsize = math.gcd(width, 128 // max_width)
        cluster_n = cluster_n_for(width, max_width, tpr, vecsize)
        row_in_types = [t for t, k in zip(in_types, in_kinds) if k == "row"]
        shared = _tiled_smem_bytes(width, vecsize, num_threads, tpr, cluster_n, row_in_types, red_types)
        if shared > max_smem:
            return 0, 0, 0, True, [], 1, 1
        reload_threshold = 16 * 1024 if len(red_types) >= 2 else 8 * 1024
        reload_smem = width > reload_threshold
        pairs = list(zip(in_types, in_kinds)) + list(zip(out_types, out_kinds))
        pointers = [
            make_ptr(
                t,
                (b := vecsize * (t.width // 8) if k in ("row", "col") else VECTOR_BYTES),
                cute.AddressSpace.gmem,
                assumed_align=(b if aligned else None),
            )
            for t, k in pairs
        ]
        args = (*pointers, Int64(1), Int32(1), cuda.CUstream(0), vecsize, tpr, num_threads, cluster_n, reload_smem)
    else:
        all_types = in_types + out_types
        max_width = max(t.width for t in all_types)
        cluster_n = cluster_n_for(width, max_width, tpr)
        shared = _reduction_smem_bytes(num_threads, tpr, cluster_n, red_types)
        align = VECTOR_BYTES if aligned else None
        pointers = [make_ptr(t, VECTOR_BYTES, cute.AddressSpace.gmem, assumed_align=align) for t in all_types]
        args = (*pointers, Int64(1), Int32(1), cuda.CUstream(0), tpr, num_threads, cluster_n)

    compiled, cubin = compiled_cubin(scope["launch"], *args)
    (entry,) = compiled.kernel_info

    status, module = cuda.cuModuleLoadData(cubin)
    check(status, name)
    modules.append(module)
    status, function = cuda.cuModuleGetFunction(module, entry.encode())
    check(status, name)

    sizes = []
    while (info := cuda.cuFuncGetParamInfo(function, len(sizes)))[0] == cuda.CUresult.CUDA_SUCCESS:
        sizes.append(info[2])
    n_ptrs = len(in_types) + len(out_types)
    expected = [8] * (n_ptrs + 1)
    if sizes != expected:
        raise RuntimeError(f"row: the CUDA kernel's parameters are {sizes} bytes, not {expected}")

    if shared > 0:
        attr = cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        (status,) = cuda.cuFuncSetAttribute(function, attr, shared)
        check(status, name)

    return int(function), num_threads // 32, shared, True, ["*"] * n_ptrs + ["i64"], cluster_n, num_threads // tpr
