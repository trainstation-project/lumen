import math
import operator

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.utils import LayoutEnum

from lumen.codegen.dot_general.cuda.ampere import AmpereGemm
from lumen.kernels.cuda import layout_utils
from lumen.kernels.cuda.tile_scheduler import TileScheduler


LOG2_E = 1.0 / math.log(2.0)


class AmpereLinearCrossEntropy(AmpereGemm):
    def __init__(
        self,
        accum_dtype: type[cutlass.Numeric],
        a_dtype: type[cutlass.Numeric],
        target_dtype: type[cutlass.Numeric],
        target_stride: int,
        tile_shape_mnk: tuple[int, int] | tuple[int, int, int],
        NUM_WARPS: int | None = None,
        occupancy: int | None = None,
        arch: int = 80,
        aligned_m: bool = False,
        aligned_n: bool = False,
        aligned_k: bool = False,
        ab_stage: int | None = None,
        copy_bytes: tuple[int, int] = (16, 16),
    ):
        super().__init__(
            accum_dtype=accum_dtype,
            a_dtype=a_dtype,
            tile_shape_mnk=tile_shape_mnk,
            NUM_WARPS=NUM_WARPS,
            occupancy=occupancy,
            arch=arch,
            aligned_m=aligned_m,
            aligned_n=aligned_n,
            aligned_k=aligned_k,
            ab_stage=ab_stage,
            d_dtype=cutlass.Float32,
            copy_bytes=(copy_bytes[0], copy_bytes[1], 16),
        )
        if self.cta_tile_shape_mnk[0] % 32 != 0:
            raise ValueError("linear_cross_entropy: tile_m must be divisible by 32")

        self.target_dtype = target_dtype
        self.target_stride = target_stride
        self.warps_n = self.NUM_WARPS >> 1
        self.partials_elems = self.cta_tile_shape_mnk[0] * self.warps_n

    def _partials_smem_bytes(self) -> int:
        raw = self.partials_elems * 4
        aligned = (raw + self.buffer_align_bytes - 1) // self.buffer_align_bytes * self.buffer_align_bytes
        return 2 * aligned

    def _ab_stages(self, occupancy: int, ab_stage: int | None) -> int:
        tile_m, tile_n, tile_k = self.cta_tile_shape_mnk
        ab_bytes_per_stage = (tile_m + tile_n) * tile_k * self.a_dtype.width // 8
        remaining = self.smem_capacity // occupancy - self.buffer_align_bytes - self._partials_smem_bytes()
        return remaining // ab_bytes_per_stage if ab_stage is None else ab_stage

    def _setup_attributes(self) -> None:
        self._setup_tiled_mma()

        if self.fixed_ab_stage is not None:
            fits = [o for o in range(self.occupancy, 0, -1) if self._ab_stages(o, None) >= self.fixed_ab_stage]
            if not fits or (self.occupancy_given and fits[0] != self.occupancy):
                raise ValueError(f"SM80 LCE: {self.fixed_ab_stage} A/B stages do not fit shared memory")
            self.occupancy = fits[0]

        self.ab_stage = self._ab_stages(self.occupancy, self.fixed_ab_stage)
        assert self.ab_stage >= 2, f"SM80 LCE needs >= 2 A/B stages, shared memory fits {self.ab_stage}"

        tile_m, tile_n, tile_k = self.cta_tile_shape_mnk
        self.a_smem_layout_staged = self._make_smem_layout(
            self.a_dtype, self.a_layout, (tile_m, tile_k), self.ab_stage
        )
        self.b_smem_layout_staged = self._make_smem_layout(
            self.b_dtype, self.b_layout, (tile_n, tile_k), self.ab_stage
        )

    @cute.jit
    def epilogue(
        self,
        tiled_mma: cute.TiledMma,
        acc: cute.Tensor,
        mTarget: cute.Tensor,
        mPeaks: cute.Tensor,
        mSums: cute.Tensor,
        mPicked: cute.Tensor,
        sMax: cute.Tensor,
        sSum: cute.Tensor,
        tile_coord_mnkl: cute.Coord,
        tidx: Int32,
    ):
        tile_m, tile_n, _ = self.cta_tile_shape_mnk
        pid_m, pid_n = tile_coord_mnkl[0], tile_coord_mnkl[1]
        M, N, n_tiles = self.rows, self.cols, self.n_tiles
        warp_id = tidx // 32
        lane_id = tidx % 32
        warp_n = warp_id >> 1

        thr_mma = tiled_mma.get_slice(tidx)
        cC = cute.make_identity_tensor((tile_m, tile_n))
        tCcC_mn = layout_utils.reshape_acc_to_mn(thr_mma.partition_C(cC))
        tCrC_mn = layout_utils.reshape_acc_to_mn(acc)
        num_rows = cute.size(tCrC_mn, mode=[0])
        num_cols = cute.size(tCrC_mn, mode=[1])

        for r in cutlass.range_constexpr(num_rows):
            local_m = tCcC_mn[r, 0][0]
            global_m = pid_m * tile_m + local_m
            row_ok = True if const_expr(self.aligned_m) else global_m < M

            if const_expr(self.aligned_m):
                tgt = Int64(mTarget[global_m * self.target_stride])
            else:
                tgt = Int64(mTarget[global_m * self.target_stride]) if row_ok else Int64(-1)

            m_cur = -Float32.inf
            for c in cutlass.range_constexpr(num_cols):
                local_n = tCcC_mn[r, c][1]
                global_n = pid_n * tile_n + local_n
                val = Float32(tCrC_mn[r, c])
                col_ok = True if const_expr(self.aligned_n) else global_n < N
                if const_expr(not self.aligned_n):
                    val = cutlass.select_(col_ok, val, -Float32.inf)
                m_cur = cute.arch.fmax(m_cur, val)
                if row_ok and col_ok:
                    if Int64(global_n) == tgt:
                        mPicked[global_m] = val

            # Columns of a row are spread over the 4 threads of a quad.
            row_max = cute.arch.warp_reduction_max(m_cur, threads_in_group=4)
            # Empty slot (-inf) subtracts 0 so exp2(-inf) stays 0 instead of NaN.
            m_sub = cutlass.select_(row_max == -Float32.inf, Float32(0.0), row_max)

            s_cur = Float32(0.0)
            for c in cutlass.range_constexpr(num_cols):
                local_n = tCcC_mn[r, c][1]
                global_n = pid_n * tile_n + local_n
                val = Float32(tCrC_mn[r, c])
                if const_expr(not self.aligned_n):
                    val = cutlass.select_(global_n < N, val, -Float32.inf)
                s_cur = s_cur + cute.math.exp2((val - m_sub) * LOG2_E, fastmath=True)

            row_sum = cute.arch.warp_reduction(s_cur, operator.add, threads_in_group=4)

            if lane_id % 4 == 0:
                sMax[local_m, warp_n] = row_max
                sSum[local_m, warp_n] = row_sum

        cute.arch.barrier()

        row = tidx
        while row < tile_m:
            global_m = pid_m * tile_m + row
            if const_expr(self.aligned_m) or global_m < M:
                m_fin = sMax[row, 0]
                s_fin = sSum[row, 0]
                for wn in cutlass.range_constexpr(1, self.warps_n):
                    om = sMax[row, wn]
                    os = sSum[row, wn]
                    m_new = cute.arch.fmax(m_fin, om)
                    m_sub = cutlass.select_(m_new == -Float32.inf, Float32(0.0), m_new)
                    s_fin = s_fin * cute.math.exp2((m_fin - m_sub) * LOG2_E, fastmath=True) + os * cute.math.exp2(
                        (om - m_sub) * LOG2_E, fastmath=True
                    )
                    m_fin = m_new
                at = Int64(global_m) * n_tiles + Int64(pid_n)
                mPeaks[at] = m_fin
                mSums[at] = s_fin
            row += self.NUM_THREADS

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        mA_mkl: cute.Tensor,
        mB_nkl: cute.Tensor,
        target_ptr: cute.Pointer,
        peaks_ptr: cute.Pointer,
        sums_ptr: cute.Pointer,
        picked_ptr: cute.Pointer,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
        TileSchedulerCls: cutlass.Constexpr[object],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        M, n_tiles = self.rows, self.n_tiles
        target_span = 1 + (M - 1) * self.target_stride if const_expr(M > 0) else 1
        mTarget = cute.make_tensor(
            cute.recast_ptr(target_ptr, dtype=self.target_dtype),
            cute.make_layout(target_span),
        )
        mPeaks = cute.make_tensor(
            cute.recast_ptr(peaks_ptr, dtype=Float32),
            cute.make_layout(M * n_tiles),
        )
        mSums = cute.make_tensor(
            cute.recast_ptr(sums_ptr, dtype=Float32),
            cute.make_layout(M * n_tiles),
        )
        mPicked = cute.make_tensor(
            cute.recast_ptr(picked_ptr, dtype=Float32),
            cute.make_layout(M),
        )

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
        sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
        partials_layout = cute.make_layout((self.cta_tile_shape_mnk[0], self.warps_n), stride=(self.warps_n, 1))
        sMax = storage.sMax.get_tensor(partials_layout)
        sSum = storage.sSum.get_tensor(partials_layout)

        thr_mma = tiled_mma.get_slice(tidx)
        acc = cute.make_rmem_tensor(thr_mma.partition_shape_C(self.cta_tile_shape_mnk[:2]), self.accum_dtype)
        tCrA = thr_mma.make_fragment_A(thr_mma.partition_A(sA)[None, None, None, 0])
        tCrB = thr_mma.make_fragment_B(thr_mma.partition_B(sB)[None, None, None, 0])

        copy_block_A = self.smem_load_copy_fn(
            cute.make_tiled_copy_A, tiled_mma, sA, tCrA, self.a_layout.is_m_major_a(), tidx
        )
        copy_block_B = self.smem_load_copy_fn(
            cute.make_tiled_copy_B, tiled_mma, sB, tCrB, self.b_layout.is_n_major_b(), tidx
        )

        k_tile_cnt = cute.ceil_div(cute.size(mA_mkl, mode=[1]), self.cta_tile_shape_mnk[2])
        tile_scheduler = TileSchedulerCls.create(self._scheduler_params(mA_mkl, mB_nkl))
        work_tile = tile_scheduler.initial_work_tile_info()

        while work_tile.is_valid_tile:
            tile_coord_mnkl = work_tile.tile_idx
            batch_idx = tile_coord_mnkl[3]

            copy_A = self.gmem_load_copy_fn(
                tiled_copy_A,
                mA_mkl[None, None, batch_idx],
                sA,
                tile_coord_mnkl[0],
                self.cta_tile_shape_mnk[0],
                self.aligned_m,
                tidx,
            )
            copy_B = self.gmem_load_copy_fn(
                tiled_copy_B,
                mB_nkl[None, None, batch_idx],
                sB,
                tile_coord_mnkl[1],
                self.cta_tile_shape_mnk[1],
                self.aligned_n,
                tidx,
            )

            acc.fill(0.0)
            self.mma(tiled_mma, acc, k_tile_cnt, copy_A, copy_B, copy_block_A, copy_block_B, tCrA, tCrB)
            self.epilogue(tiled_mma, acc, mTarget, mPeaks, mSums, mPicked, sMax, sSum, tile_coord_mnkl, tidx)

            tile_scheduler.advance_to_next_work()
            work_tile = tile_scheduler.get_current_work()

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        target_ptr: cute.Pointer,
        peaks_ptr: cute.Pointer,
        sums_ptr: cute.Pointer,
        picked_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ) -> None:
        mA, mB = [self._batch_last(t) for t in (mA, mB)]
        mB = layout_utils.select(mB, [1, 0, 2])

        self.a_dtype = mA.element_type
        self.b_dtype = mB.element_type
        self.a_layout = LayoutEnum.from_tensor(mA)
        self.b_layout = LayoutEnum.from_tensor(mB)
        self.d_dtype = cutlass.Float32
        self.d_layout = LayoutEnum.ROW_MAJOR
        self.rows = cute.size(mA, mode=[0])
        self.cols = cute.size(mB, mode=[0])
        self.n_tiles = cute.ceil_div(self.cols, self.cta_tile_shape_mnk[1])

        if const_expr(self.a_dtype != self.b_dtype):
            raise TypeError(f"Type mismatch: {self.a_dtype} != {self.b_dtype}")

        if const_expr(self.a_dtype.width != 16):
            raise TypeError("SM80 LCE takes float16 or bfloat16 operands")

        self._setup_attributes()

        tiled_copy_A = self._make_gmem_tiled_copy_AB(
            self.a_dtype, self.a_layout, self.cta_tile_shape_mnk[0], self.a_copy_bytes * 8
        )
        tiled_copy_B = self._make_gmem_tiled_copy_AB(
            self.b_dtype, self.b_layout, self.cta_tile_shape_mnk[1], self.b_copy_bytes * 8
        )

        grid = TileScheduler.get_grid_shape(self._scheduler_params(mA, mB), Int32(0))

        @cute.struct
        class SharedStorage:
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sMax: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, self.partials_elems],
                self.buffer_align_bytes,
            ]
            sSum: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, self.partials_elems],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage
        self.shared_bytes = SharedStorage.size_in_bytes()

        self.kernel(
            self.tiled_mma,
            mA,
            mB,
            target_ptr,
            peaks_ptr,
            sums_ptr,
            picked_ptr,
            tiled_copy_A,
            tiled_copy_B,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            TileScheduler,
        ).launch(
            grid=grid,
            block=[self.NUM_THREADS, 1, 1],
            smem=self.shared_bytes,
            stream=stream,
            min_blocks_per_mp=self.occupancy,
            use_pdl=self.use_pdl,
        )


class CrossEntropyCombine:
    def __init__(self, rows: int, tiles: int, rows_per_block: int = 4):
        self.rows = rows
        self.tiles = tiles
        self.rows_per_block = rows_per_block
        self.threads = rows_per_block * 32

    @cute.kernel
    def kernel(
        self,
        peaks_ptr: cute.Pointer,
        sums_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        row = bidx * self.rows_per_block + (tidx >> 5)
        lane = tidx & 31

        # Uniform across the warp, so warp reductions below never diverge.
        if row < self.rows:
            peaks = cute.make_tensor(
                cute.recast_ptr(peaks_ptr, dtype=Float32),
                cute.make_layout(self.rows * self.tiles),
            )
            sums = cute.make_tensor(
                cute.recast_ptr(sums_ptr, dtype=Float32),
                cute.make_layout(self.rows * self.tiles),
            )
            out = cute.make_tensor(
                cute.recast_ptr(out_ptr, dtype=Float32),
                cute.make_layout(2 * self.rows),
            )

            base = Int64(row) * self.tiles
            m_cur = -Float32.inf
            t = lane
            while t < self.tiles:
                m_cur = cute.arch.fmax(m_cur, peaks[base + t])
                t += 32
            m_cur = cute.arch.warp_reduction_max(m_cur)
            m_sub = cutlass.select_(m_cur == -Float32.inf, Float32(0.0), m_cur)

            s_cur = Float32(0.0)
            t = lane
            while t < self.tiles:
                s_cur = s_cur + sums[base + t] * cute.math.exp2((peaks[base + t] - m_sub) * LOG2_E, fastmath=True)
                t += 32
            s_cur = cute.arch.warp_reduction(s_cur, operator.add)

            if lane == 0:
                lse = m_cur + cute.math.log(s_cur, fastmath=True)
                out[row] = lse - out[row]
                out[self.rows + row] = lse

    @cute.jit
    def __call__(
        self,
        peaks_ptr: cute.Pointer,
        sums_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        grid = [(self.rows + self.rows_per_block - 1) // self.rows_per_block, 1, 1]
        self.kernel(peaks_ptr, sums_ptr, out_ptr).launch(
            grid=grid,
            block=[self.threads, 1, 1],
            stream=stream,
        )
