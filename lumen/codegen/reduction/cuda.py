# Copyright (c) 2026, QuACK team.
"""After QuACK's SplitKReduce (https://github.com/Dao-AILab/quack, Apache-2.0)."""

from __future__ import annotations

import builtins
import linecache
import math
import types

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, const_expr
from cutlass.cute.runtime import make_ptr

from lumen.codegen.devices.cuda import VECTOR_BYTES, check, compiled_cubin, modules
from lumen.kernels.cuda import copy_utils


DTYPES = {"float16": cutlass.Float16, "bfloat16": cutlass.BFloat16, "float32": cutlass.Float32}


def _module(name, source):
    filename = f"<lumen {name}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    module = types.ModuleType(name)
    exec(builtins.compile(source, filename, "exec"), vars(module))
    return module


class SplitKReduce:
    """Deterministically sum split_k partial slices in ascending order, then store or run a fused epilogue.

    mWs has shape (M, N, split_k) with N contiguous.
    """

    num_threads = 128
    threads_per_row = 16

    def __init__(
        self,
        out_dtype: type[cutlass.Numeric],
        split_k: int,
        vec_elems: int,
        epilogue: types.ModuleType | None = None,
        epilogue_aligned: bool = False,
        aligned_n: bool = True,
    ):
        assert split_k >= 2
        assert vec_elems in (1, 2, 4, 8)
        self.out_dtype = out_dtype
        self.split_k = split_k
        self.vec_elems = vec_elems
        self.load_elems = min(vec_elems, 4)
        self.epilogue_module = epilogue
        self.epilogue_aligned = epilogue_aligned
        self.aligned_n = aligned_n
        self.tiler_mn = (
            self.num_threads // self.threads_per_row,
            self.threads_per_row * self.vec_elems,
        )

    @cute.jit
    def __call__(
        self,
        mWs: cute.Tensor,
        mOut: cute.Tensor | None,
        ins: list,
        outs: list,
        stream: cuda.CUstream,
    ):
        if const_expr(self.epilogue_module is None):
            tiled_copy_ws = copy_utils.tiled_copy_2d(
                mWs.element_type, self.threads_per_row, self.num_threads, num_copy_elems=self.load_elems
            )
            tiled_copy_out = copy_utils.tiled_copy_2d(
                self.out_dtype, self.threads_per_row, self.num_threads, num_copy_elems=self.vec_elems
            )
            self.kernel_plain(mWs, mOut, tiled_copy_ws, tiled_copy_out).launch(
                grid=[
                    cute.ceil_div(mOut.shape[0], self.tiler_mn[0]),
                    cute.ceil_div(mOut.shape[1], self.tiler_mn[1]),
                    1,
                ],
                block=[self.num_threads, 1, 1],
                stream=stream,
            )
        else:
            self.kernel_fused(mWs, ins, outs).launch(
                grid=[
                    cute.ceil_div(mWs.shape[0], self.tiler_mn[0]),
                    cute.ceil_div(mWs.shape[1], self.tiler_mn[1]),
                    1,
                ],
                block=[self.num_threads, 1, 1],
                stream=stream,
            )

    @cute.kernel
    def kernel_plain(
        self,
        mWs: cute.Tensor,
        mOut: cute.Tensor,
        tiled_copy_ws: cute.TiledCopy,
        tiled_copy_out: cute.TiledCopy,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        shape_mn = (mOut.shape[0], mOut.shape[1])

        thr_copy_ws = tiled_copy_ws.get_slice(tidx)
        thr_copy_out = tiled_copy_out.get_slice(tidx)

        idMN = cute.make_identity_tensor(shape_mn)
        cMN = cute.local_tile(idMN, self.tiler_mn, (bidx, bidy))
        tXcX = thr_copy_ws.partition_S(cMN)[(0, None), None, None]
        row_ok = tXcX[0][0] < shape_mn[0]
        tXpX = copy_utils.predicate_k(thr_copy_ws.partition_S(cMN), limit=shape_mn[1])

        gOut = cute.local_tile(mOut, self.tiler_mn, (bidx, bidy))
        tXgOut = thr_copy_out.partition_S(gOut)

        tXgWs = [
            thr_copy_ws.partition_S(cute.local_tile(mWs[None, None, s], self.tiler_mn, (bidx, bidy)))
            for s in range(self.split_k)
        ]
        frags = [cute.make_rmem_tensor_like(tXgW) for tXgW in tXgWs]
        if row_ok:
            for s in cutlass.range_constexpr(self.split_k):
                copy_utils.copy(tXgWs[s], frags[s], pred=tXpX)

        acc = frags[0].load().to(Float32)
        for s in cutlass.range_constexpr(1, self.split_k):
            acc = acc + frags[s].load().to(Float32)

        tXrOut = cute.make_rmem_tensor_like(tXgOut)
        tXrOut.store(acc.to(self.out_dtype))
        if row_ok:
            copy_utils.copy(tXrOut, tXgOut, pred=tXpX)

    @cute.kernel
    def kernel_fused(
        self,
        mWs: cute.Tensor,
        ins: list,
        outs: list,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()

        module = self.epilogue_module
        flat = [
            cute.make_tensor(cute.recast_ptr(p, dtype=dtype), cute.make_layout(span))
            for p, dtype, span in zip(list(ins) + list(outs), module.TYPES, module.SPANS)
        ]
        ins, outs = flat[: module.INPUTS], flat[module.INPUTS :]

        row = bidx * self.tiler_mn[0] + tidx // self.threads_per_row
        col = bidy * self.tiler_mn[1] + (tidx % self.threads_per_row) * self.vec_elems
        cols = mWs.shape[1]

        if row < mWs.shape[0] and col < cols:
            acc = cute.make_rmem_tensor((self.vec_elems,), Float32)
            if const_expr(self.aligned_n):
                chunks = self.vec_elems // self.load_elems
                load_atom = copy_utils.get_copy_atom(mWs.element_type, self.load_elems)
                part = cute.make_rmem_tensor((self.load_elems,), mWs.element_type)
                mWs_v = cute.make_tensor(
                    mWs.iterator,
                    cute.make_layout(
                        (self.load_elems, mWs.shape[0], cols // self.load_elems, mWs.shape[2]),
                        stride=(1, mWs.stride[0], self.load_elems, mWs.stride[2]),
                    ),
                )
                col_v_base = bidy * (self.threads_per_row * chunks) + (tidx % self.threads_per_row) * chunks
                for c in cutlass.range_constexpr(chunks):
                    offset = c * self.load_elems
                    col_v = col_v_base + c
                    cute.copy(load_atom, mWs_v[None, row, col_v, 0], part)
                    sum_v = part.load().to(Float32)
                    for s in cutlass.range_constexpr(1, self.split_k):
                        cute.copy(load_atom, mWs_v[None, row, col_v, s], part)
                        sum_v = sum_v + part.load().to(Float32)
                    for k in cutlass.range_constexpr(self.load_elems):
                        acc[offset + k] = sum_v[k]
            else:
                for k in cutlass.range_constexpr(self.vec_elems):
                    if col + k < cols:
                        val = mWs[row, col + k, 0].to(Float32)
                        for s in cutlass.range_constexpr(1, self.split_k):
                            val = val + mWs[row, col + k, s].to(Float32)
                        acc[k] = val
                    else:
                        acc[k] = Float32(0.0)

            rD = cute.make_rmem_tensor((self.vec_elems,), self.out_dtype)
            rD.store(acc.load().to(self.out_dtype))
            self.epilogue_module.EPILOGUE(ins, outs, rD, 0, row, col, self.epilogue_aligned)


def _launcher(reduce, pointers, inputs, fused):
    names = [f"p{i}" for i in range(pointers)]
    params = "".join(f"{p}, " for p in names)
    out = "None" if fused else "out"
    source = (
        f"def launch(ws, {'' if fused else 'out, '}{params}stream):\n"
        f"    reduce(ws, {out}, [{', '.join(names[:inputs])}], [{', '.join(names[inputs:])}], stream)\n"
    )
    filename = f"<lumen split_k_reduce launch {pointers} {inputs} {fused}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    scope = {"reduce": reduce}
    exec(builtins.compile(source, filename, "exec"), scope)
    return cute.jit(scope["launch"])


def compile_split_k_reduce(
    ws_dtype,
    out_dtype,
    split_k,
    ws_shape,
    ws_strides,
    ws_align,
    out_layout=None,
    epilogue=None,
    out_copy_bytes=16,
):
    if ws_dtype not in DTYPES or out_dtype not in DTYPES:
        raise RuntimeError(f"split_k_reduce: unsupported dtypes {ws_dtype} -> {out_dtype}")

    ws_dt, out_dt = DTYPES[ws_dtype], DTYPES[out_dtype]
    ws_elem_bytes = ws_dt.width // 8
    out_elem_bytes = out_dt.width // 8
    generated = None if epilogue is None else _module(*epilogue[:2])
    aligned = epilogue is not None and epilogue[2]
    n_contig = ws_shape[1]

    if generated is None:
        max_ws_vec = max(1, ws_align // ws_elem_bytes)
        max_out_vec = max(1, out_copy_bytes // out_elem_bytes)
        vec_elems = math.gcd(n_contig, 4, max_ws_vec, max_out_vec)
        aligned_n = True
    else:
        vec_elems = generated.VECTOR
        load_elems = min(vec_elems, 4)
        aligned_n = (n_contig % vec_elems == 0) and (ws_align >= load_elems * ws_elem_bytes)

    reduce = SplitKReduce(
        out_dt,
        split_k,
        vec_elems,
        epilogue=generated,
        epilogue_aligned=aligned,
        aligned_n=aligned_n,
    )

    ws_tensor = cute.runtime.make_fake_tensor(ws_dt, tuple(ws_shape), stride=tuple(ws_strides), assumed_align=ws_align)
    tensors = [ws_tensor]
    if generated is None:
        out_shape, out_strides = out_layout
        tensors.append(
            cute.runtime.make_fake_tensor(
                out_dt, tuple(out_shape), stride=tuple(out_strides), assumed_align=out_copy_bytes
            )
        )

    align = VECTOR_BYTES if aligned else None
    pointers = [] if generated is None else generated.TYPES
    pointers = [make_ptr(t, VECTOR_BYTES, cute.AddressSpace.gmem, assumed_align=align) for t in pointers]
    launch = _launcher(reduce, len(pointers), 0 if generated is None else generated.INPUTS, generated is not None)

    compiled, cubin = compiled_cubin(launch, *tensors, *pointers, cute.runtime.make_fake_stream())
    (entry,) = compiled.kernel_info

    status, module = cuda.cuModuleLoadData(cubin)
    check(status, entry)
    modules.append(module)
    status, function = cuda.cuModuleGetFunction(module, entry.encode())
    check(status, entry)

    sizes = []
    while (info := cuda.cuFuncGetParamInfo(function, len(sizes)))[0] == cuda.CUresult.CUDA_SUCCESS:
        sizes.append(info[2])
    if sizes != [8] * (len(tensors) + len(pointers)):
        raise RuntimeError(f"split_k_reduce: parameters are {sizes} bytes, not addresses")

    if generated is None:
        extra_types = []
    else:
        used_in = set(generated.USED_INS)
        used_out = set(generated.USED_OUTS)
        extra_types = ["*" if i in used_in else "constexpr" for i in range(generated.ALL_INPUTS)] + [
            "*" if i in used_out else "constexpr" for i in range(generated.ALL_OUTPUTS)
        ]

    return int(function), reduce.num_threads // 32, 0, True, ["tensor"] * len(tensors) + extra_types
