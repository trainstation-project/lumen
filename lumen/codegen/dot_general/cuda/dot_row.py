"""Fused Ampere GEMM + register-fragment row reduction kernel (reusing AmpereGemm's mainloop)."""

import builtins
import linecache
import types

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, const_expr
from cutlass.cute.runtime import make_ptr
from cutlass.utils import LayoutEnum

from lumen.codegen.devices.cuda import VECTOR_BYTES, check, compiled_cubin, modules
from lumen.codegen.dot_general.cuda.ampere import AmpereGemm
from lumen.codegen.dot_general.cuda.launch import DTYPES
from lumen.kernels.cuda import layout_utils


def pick_tile(n):
    if n <= 64:
        return (64, 64, 32), 4, 3, (4, 1, 1)
    if n <= 128:
        return (64, 128, 32), 4, 3, (4, 1, 1)
    return (32, 256, 32), 4, 2, (2, 2, 1)


def _module(name, source):
    filename = f"<lumen {name}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    module = types.ModuleType(name)
    exec(builtins.compile(source, filename, "exec"), vars(module))
    return module


def _launcher(gemm, n_ins, n_outs):
    ins = [f"i{k}" for k in range(n_ins)]
    outs = [f"o{k}" for k in range(n_outs)]
    params = "".join(f"{p}, " for p in ins + outs)
    source = (
        f"def launch(a, b, {params}stream):\n" f"    gemm(a, b, [{', '.join(ins)}], [{', '.join(outs)}], stream)\n"
    )
    filename = f"<lumen dot_row launch {n_ins} {n_outs}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    scope = {"gemm": gemm}
    exec(builtins.compile(source, filename, "exec"), scope)
    return cute.jit(scope["launch"])


class AmpereDotRowGemm(AmpereGemm):
    def __init__(
        self,
        row_module,
        row_width,
        d_dtype,
        tile_mnk,
        warps,
        ab_stage,
        atom_layout_mnk,
        aligned_m,
        aligned_n,
        aligned_k,
        copy_bytes,
        a_dtype,
        partial_tile=0,
    ):
        super().__init__(
            cutlass.Float32,
            a_dtype,
            tile_shape_mnk=tile_mnk,
            NUM_WARPS=warps,
            occupancy=1,
            aligned_m=aligned_m,
            aligned_n=aligned_n,
            aligned_k=aligned_k,
            ab_stage=ab_stage,
            d_dtype=d_dtype,
            copy_bytes=(copy_bytes[0], copy_bytes[1], 16),
        )
        self.atom_layout_mnk = atom_layout_mnk
        self.row_module = row_module
        self.row_width = row_width
        self.partial_tile = partial_tile

    def _setup_attributes(self):
        self._setup_tiled_mma()
        self.ab_stage = self.fixed_ab_stage
        tile_m, tile_n, tile_k = self.cta_tile_shape_mnk
        self.a_smem_layout_staged = self._make_smem_layout(
            self.a_dtype, self.a_layout, (tile_m, tile_k), self.ab_stage
        )
        self.b_smem_layout_staged = self._make_smem_layout(
            self.b_dtype, self.b_layout, (tile_n, tile_k), self.ab_stage
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        mA_mkl: cute.Tensor,
        mB_nkl: cute.Tensor,
        ins: list,
        outs: list,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid_m, pid_n, _ = cute.arch.block_idx()
        warp_idx = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()

        row_body = self.row_module.ROW_BODY
        row_types = self.row_module.TYPES
        row_spans = self.row_module.SPANS
        row_inputs = self.row_module.INPUTS
        row_width = self.row_width
        flat = [
            cute.make_tensor(cute.recast_ptr(p, dtype=dt), cute.make_layout(span))
            for p, dt, span in zip(list(ins) + list(outs), row_types, row_spans)
        ]
        ins, outs = flat[:row_inputs], flat[row_inputs:]

        shape_m = cute.size(mA_mkl, mode=[0])
        shape_n = cute.size(mB_nkl, mode=[0])
        tile_m, tile_n, _ = self.cta_tile_shape_mnk
        atom_m, atom_n, _ = self.atom_layout_mnk
        warp_n = warp_idx // atom_m
        partial_tile = const_expr(self.partial_tile)
        num_groups = const_expr(tile_n // partial_tile) if const_expr(partial_tile > 0) else 1

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
        sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
        if const_expr(atom_n > 1):
            if const_expr(partial_tile > 0):
                sRed = storage.sRed.get_tensor(
                    cute.make_layout((tile_m, num_groups, atom_n), stride=(num_groups * atom_n, atom_n, 1))
                )
            else:
                sRed = storage.sRed.get_tensor(cute.make_layout((tile_m, atom_n), stride=(atom_n, 1)))
        else:
            sRed = None

        thr_mma = tiled_mma.get_slice(tidx)
        acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((tile_m, tile_n)), self.accum_dtype)
        tCrA = thr_mma.make_fragment_A(thr_mma.partition_A(sA)[None, None, None, 0])
        tCrB = thr_mma.make_fragment_B(thr_mma.partition_B(sB)[None, None, None, 0])

        copy_block_A = self.smem_load_copy_fn(
            cute.make_tiled_copy_A, tiled_mma, sA, tCrA, self.a_layout.is_m_major_a(), tidx
        )
        copy_block_B = self.smem_load_copy_fn(
            cute.make_tiled_copy_B, tiled_mma, sB, tCrB, self.b_layout.is_n_major_b(), tidx
        )
        copy_A = self.gmem_load_copy_fn(tiled_copy_A, mA_mkl[None, None, 0], sA, pid_m, tile_m, self.aligned_m, tidx)
        copy_B = self.gmem_load_copy_fn(tiled_copy_B, mB_nkl[None, None, 0], sB, pid_n, tile_n, self.aligned_n, tidx)

        k_tile_cnt = cute.ceil_div(cute.size(mA_mkl, mode=[1]), self.cta_tile_shape_mnk[2])
        acc.fill(0.0)
        self.mma(tiled_mma, acc, k_tile_cnt, copy_A, copy_B, copy_block_A, copy_block_B, tCrA, tCrB)

        cD = thr_mma.partition_C(cute.make_identity_tensor((tile_m, tile_n)))
        mma_m = const_expr(cute.size(acc, mode=[1]))
        mma_n = const_expr(cute.size(acc, mode=[2]))
        if const_expr(partial_tile > 0):
            row_body(
                ins,
                outs,
                acc,
                cD,
                sRed,
                pid_m * tile_m,
                pid_n * tile_n,
                shape_m,
                shape_n,
                lane,
                warp_n,
                row_width,
                tile_n,
                mma_m,
                mma_n,
                atom_n,
                partial_tile,
                num_groups,
            )
        else:
            row_body(
                ins,
                outs,
                acc,
                cD,
                sRed,
                pid_m * tile_m,
                shape_m,
                lane,
                warp_n,
                row_width,
                tile_n,
                mma_m,
                mma_n,
                atom_n,
            )

    @cute.jit
    def __call__(self, mA: cute.Tensor, mB: cute.Tensor, ins: list, outs: list, stream: cuda.CUstream):
        mA, mB = [self._batch_last(t) for t in (mA, mB)]
        mB = layout_utils.select(mB, [1, 0, 2])
        self.a_dtype = mA.element_type
        self.b_dtype = mB.element_type
        self.a_layout = LayoutEnum.from_tensor(mA)
        self.b_layout = LayoutEnum.from_tensor(mB)
        self.d_dtype = self.fused_d_dtype
        self.d_layout = LayoutEnum.ROW_MAJOR
        self._setup_attributes()

        tile_m, tile_n, _ = self.cta_tile_shape_mnk
        atom_m, atom_n, _ = self.atom_layout_mnk
        partial_tile = const_expr(self.partial_tile)
        num_groups = const_expr(tile_n // partial_tile) if const_expr(partial_tile > 0) else 1
        tiled_copy_A = self._make_gmem_tiled_copy_AB(self.a_dtype, self.a_layout, tile_m, self.a_copy_bytes * 8)
        tiled_copy_B = self._make_gmem_tiled_copy_AB(self.b_dtype, self.b_layout, tile_n, self.b_copy_bytes * 8)

        if const_expr(atom_n > 1):

            @cute.struct
            class SharedStorage:
                sA: cute.struct.Align[
                    cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged)], self.buffer_align_bytes
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged)], self.buffer_align_bytes
                ]
                sRed: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, tile_m * num_groups * atom_n], 16]

        else:

            @cute.struct
            class SharedStorage:
                sA: cute.struct.Align[
                    cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged)], self.buffer_align_bytes
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged)], self.buffer_align_bytes
                ]

        self.shared_storage = SharedStorage
        self.shared_bytes = SharedStorage.size_in_bytes()
        blocks_m = cute.ceil_div(cute.size(mA, mode=[0]), tile_m)
        blocks_n = cute.ceil_div(cute.size(mB, mode=[0]), tile_n) if const_expr(partial_tile > 0) else 1

        self.kernel(
            self.tiled_mma,
            mA,
            mB,
            ins,
            outs,
            tiled_copy_A,
            tiled_copy_B,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
        ).launch(grid=[blocks_m, blocks_n, 1], block=[self.NUM_THREADS, 1, 1], smem=self.shared_bytes, stream=stream)


def compile_dot_row(
    name,
    source,
    dtypes,
    aligned,
    layouts,
    copy_bytes,
    row_width,
    extra_aligned=False,
    tile_cfg=None,
    partial_tile=0,
):
    a_dtype, b_dtype, d_dtype = dtypes
    aligned_m, aligned_n, aligned_k = aligned
    ab, out = DTYPES[a_dtype], DTYPES[d_dtype]
    tile_mnk, warps, ab_stage, atom_layout = pick_tile(row_width) if tile_cfg is None else tile_cfg
    module = _module(name, source)
    gemm = AmpereDotRowGemm(
        module,
        row_width,
        out,
        tile_mnk,
        warps,
        ab_stage,
        atom_layout,
        aligned_m,
        aligned_n,
        aligned_k,
        copy_bytes,
        ab,
        partial_tile=partial_tile,
    )

    tensors = [
        cute.runtime.make_fake_tensor(dt, tuple(shape), stride=tuple(strides), assumed_align=width)
        for dt, (shape, strides), width in zip((ab, ab), layouts, copy_bytes)
    ]
    align = VECTOR_BYTES if (extra_aligned and row_width % 2 == 0) else None
    pointers = [make_ptr(t, VECTOR_BYTES, cute.AddressSpace.gmem, assumed_align=align) for t in module.TYPES]
    launch = _launcher(gemm, module.INPUTS, len(module.TYPES) - module.INPUTS)

    compiled, cubin = compiled_cubin(launch, *tensors, *pointers, cute.runtime.make_fake_stream())
    (entry,) = compiled.kernel_info

    status, mod = cuda.cuModuleLoadData(cubin)
    check(status, entry)
    modules.append(mod)
    status, function = cuda.cuModuleGetFunction(mod, entry.encode())
    check(status, entry)

    sizes = []
    while (info := cuda.cuFuncGetParamInfo(function, len(sizes)))[0] == cuda.CUresult.CUDA_SUCCESS:
        sizes.append(info[2])
    expected = [8] * (2 + len(pointers))
    if sizes != expected:
        raise RuntimeError(f"dot_row: kernel parameters are {sizes} bytes, not {expected}")

    attr = cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
    (status,) = cuda.cuFuncSetAttribute(function, attr, gemm.shared_bytes)
    check(status, entry)

    extra_types = ["*" if i in set(module.USED_INS) else "constexpr" for i in range(module.ALL_INPUTS)] + [
        "*" if i in set(module.USED_OUTS) else "constexpr" for i in range(module.ALL_OUTPUTS)
    ]
    return int(function), warps, gemm.shared_bytes, True, ["tensor", "tensor"] + extra_types, tile_mnk[0]
