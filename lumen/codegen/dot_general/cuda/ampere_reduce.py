"""Register-fragment reductions for Ampere MMA (`m16n8k16`) accumulators.

Matches the roles of CODA/QuACK's `ColVecReduce`, `RowVecReduce`, and `GroupedColStatsBase`
using warp shuffles and small SMEM reduction buffers without Hopper TMA or `stmatrix`.

In `AmpereGemm`'s `partition_C` layout `((val_n, val_m), MMA_M, MMA_N)`:
- 4 threads share a row (`lane % 4`, shuffle xor offsets `1, 2`).
- 8 threads share a column (`lane // 4`, shuffle xor offsets `4, 8, 16`).
"""

from typing import Callable

import cutlass
import cutlass.cute as cute
from cutlass import Int32, const_expr


@cute.jit
def _shfl_xor_reduce(val, op: Callable, offsets: cutlass.Constexpr):
    for off in cutlass.range_constexpr(len(offsets)):
        val = op(val, cute.arch.shuffle_sync_bfly(val, offset=offsets[off]))
    return val


@cute.jit
def col_vec_reduce(
    frag: cute.Tensor,
    cD: cute.Tensor,
    op: Callable,
    s_red: cute.Tensor | None,
    warp_n: Int32,
    atom_n: cutlass.Constexpr[int],
    init_val,
) -> cute.Tensor:
    """Row-wise reduction across N on an Ampere MMA fragment `((2, 2), MMA_M, MMA_N)`.

    Returns a register tensor of shape `(2, MMA_M)` holding the full CTA row reduction
    for each `(vm, mi)` row owned by this thread.
    """
    lane = cute.arch.lane_idx()
    mma_m = const_expr(cute.size(frag, mode=[1]))
    mma_n = const_expr(cute.size(frag, mode=[2]))
    out = cute.make_rmem_tensor((2, mma_m), frag.element_type)

    for mi in cutlass.range_constexpr(mma_m):
        for vm in cutlass.range_constexpr(2):
            v = init_val
            for ni in cutlass.range_constexpr(mma_n):
                for vn in cutlass.range_constexpr(2):
                    v = op(v, frag[(vn, vm), mi, ni])
            v = _shfl_xor_reduce(v, op, (1, 2))
            if const_expr(atom_n > 1):
                if (lane & 3) == 0:
                    s_red[cD[(0, vm), mi, 0][0], warp_n] = v
            else:
                out[vm, mi] = v

    if const_expr(atom_n > 1):
        cute.arch.sync_threads()
        for mi in cutlass.range_constexpr(mma_m):
            for vm in cutlass.range_constexpr(2):
                rr = cD[(0, vm), mi, 0][0]
                v = init_val
                for w in cutlass.range_constexpr(atom_n):
                    v = op(v, s_red[rr, w])
                out[vm, mi] = v
        cute.arch.sync_threads()

    return out


@cute.jit
def row_vec_reduce(
    frag: cute.Tensor,
    cD: cute.Tensor,
    op: Callable,
    s_red: cute.Tensor | None,
    warp_m: Int32,
    atom_m: cutlass.Constexpr[int],
    init_val,
) -> cute.Tensor:
    """Column-wise reduction across M on an Ampere MMA fragment `((2, 2), MMA_M, MMA_N)`.

    Returns a register tensor of shape `(2, MMA_N)` holding the full CTA column reduction
    for each `(vn, ni)` column owned by this thread.
    """
    lane = cute.arch.lane_idx()
    mma_m = const_expr(cute.size(frag, mode=[1]))
    mma_n = const_expr(cute.size(frag, mode=[2]))
    out = cute.make_rmem_tensor((2, mma_n), frag.element_type)

    for ni in cutlass.range_constexpr(mma_n):
        for vn in cutlass.range_constexpr(2):
            v = init_val
            for mi in cutlass.range_constexpr(mma_m):
                for vm in cutlass.range_constexpr(2):
                    v = op(v, frag[(vn, vm), mi, ni])
            v = _shfl_xor_reduce(v, op, (4, 8, 16))
            if const_expr(atom_m > 1):
                if (lane >> 2) == 0:
                    s_red[warp_m, cD[(vn, 0), 0, ni][1]] = v
            else:
                out[vn, ni] = v

    if const_expr(atom_m > 1):
        cute.arch.sync_threads()
        for ni in cutlass.range_constexpr(mma_n):
            for vn in cutlass.range_constexpr(2):
                cc = cD[(vn, 0), 0, ni][1]
                v = init_val
                for w in cutlass.range_constexpr(atom_m):
                    v = op(v, s_red[w, cc])
                out[vn, ni] = v
        cute.arch.sync_threads()

    return out


@cute.jit
def grouped_col_stats(
    frag: cute.Tensor,
    cD: cute.Tensor,
    group_cols: cutlass.Constexpr[int],
    num_groups: cutlass.Constexpr[int],
    op: Callable,
    s_red: cute.Tensor | None,
    warp_n: Int32,
    atom_n: cutlass.Constexpr[int],
    init_val,
    stat_fn: Callable | None = None,
) -> cute.Tensor:
    """Grouped row-wise reduction across `group_cols`-wide chunks of N.

    Requires `group_cols % 8 == 0` so each 8-column MMA subtile belongs to a single group.
    Returns a register tensor of shape `(2, MMA_M, num_groups)`.
    """
    lane = cute.arch.lane_idx()
    mma_m = const_expr(cute.size(frag, mode=[1]))
    mma_n = const_expr(cute.size(frag, mode=[2]))
    out = cute.make_rmem_tensor((2, mma_m, num_groups), frag.element_type)
    out.fill(init_val)

    for ni in cutlass.range_constexpr(mma_n):
        g = cD[(0, 0), 0, ni][1] // group_cols
        for mi in cutlass.range_constexpr(mma_m):
            for vm in cutlass.range_constexpr(2):
                pair = op(frag[(0, vm), mi, ni], frag[(1, vm), mi, ni])
                out[vm, mi, g] = op(out[vm, mi, g], pair)

    for mi in cutlass.range_constexpr(mma_m):
        for vm in cutlass.range_constexpr(2):
            for g in cutlass.range_constexpr(num_groups):
                v = _shfl_xor_reduce(out[vm, mi, g], op, (1, 2))
                if const_expr(atom_n > 1):
                    if (lane & 3) == 0:
                        s_red[cD[(0, vm), mi, 0][0], g, warp_n] = v
                else:
                    out[vm, mi, g] = stat_fn(v, group_cols) if const_expr(stat_fn is not None) else v

    if const_expr(atom_n > 1):
        cute.arch.sync_threads()
        for mi in cutlass.range_constexpr(mma_m):
            for vm in cutlass.range_constexpr(2):
                rr = cD[(0, vm), mi, 0][0]
                for g in cutlass.range_constexpr(num_groups):
                    v = init_val
                    for w in cutlass.range_constexpr(atom_n):
                        v = op(v, s_red[rr, g, w])
                    out[vm, mi, g] = stat_fn(v, group_cols) if const_expr(stat_fn is not None) else v
        cute.arch.sync_threads()

    return out
