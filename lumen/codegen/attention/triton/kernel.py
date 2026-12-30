import triton
import triton.language as tl

from lumen.codegen.devices.triton import compiled_launch, functions


@triton.jit
def _seen(rows, keys, SQ, SK, shift, CAUSAL: tl.constexpr):
    seen = (rows < SQ)[:, None] & (keys < SK)[None, :]
    if CAUSAL:
        seen = seen & (keys[None, :] <= rows[:, None] + shift)
    return seen


@triton.jit
def _keys_end(start, SQ, SK, shift, BLOCK_SIZE_M: tl.constexpr, CAUSAL: tl.constexpr):
    end = SK
    if CAUSAL:
        end = tl.minimum(tl.maximum(tl.minimum(start + BLOCK_SIZE_M, SQ) + shift, 0), SK)
    return end


@triton.jit
def forward_kernel(
    Q,
    K,
    V,
    O,
    LSE,
    OFFSET,
    EXTRA,
    SQ,
    SK,
    SHIFT,
    LOAD_Q: tl.constexpr,
    LOAD_K: tl.constexpr,
    LOAD_V: tl.constexpr,
    STORE_O: tl.constexpr,
    STORE_LSE: tl.constexpr,
    SCORE: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_HV: tl.constexpr,
    CAUSAL: tl.constexpr,
    HAS_OFFSET: tl.constexpr,
    HAS_LSE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    BLOCK_ID_M = tl.program_id(axis=0)
    BLOCK_ID_H = tl.program_id(axis=1).to(tl.int64)
    BLOCK_ID_B = tl.program_id(axis=2).to(tl.int64)

    start = BLOCK_ID_M * BLOCK_SIZE_M
    BLOCK_M = (start + tl.arange(0, BLOCK_SIZE_M)).to(tl.int64)
    BLOCK_H = tl.arange(0, BLOCK_SIZE_H).to(tl.int64)
    BLOCK_HV = tl.arange(0, BLOCK_SIZE_HV).to(tl.int64)

    MASK_M = BLOCK_M < SQ
    MASK_H = BLOCK_H < H
    MASK_HV = BLOCK_HV < HV

    q = LOAD_Q(Q, BLOCK_ID_B, BLOCK_ID_H, BLOCK_M[:, None], BLOCK_H[None, :], MASK_M[:, None] & MASK_H[None, :])
    shift = SHIFT
    if HAS_OFFSET:
        shift += tl.load(OFFSET).to(tl.int64)
    m = tl.full([BLOCK_SIZE_M], float("-inf"), tl.float32)
    l = tl.zeros([BLOCK_SIZE_M], tl.float32)
    acc = tl.zeros([BLOCK_SIZE_M, BLOCK_SIZE_HV], tl.float32)
    for k0 in range(0, _keys_end(start, SQ, SK, shift, BLOCK_SIZE_M, CAUSAL), BLOCK_SIZE_N):
        BLOCK_N = (k0 + tl.arange(0, BLOCK_SIZE_N)).to(tl.int64)
        MASK_N = BLOCK_N < SK
        k = LOAD_K(K, BLOCK_ID_B, BLOCK_ID_H, BLOCK_N[:, None], BLOCK_H[None, :], MASK_N[:, None] & MASK_H[None, :])
        s = SCORE(tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32))
        s = tl.where(_seen(BLOCK_M, BLOCK_N, SQ, SK, shift, CAUSAL), s, float("-inf"))
        # Rescale the running sum and output to the new running max; rows that have seen no key keep 0.
        m_new = tl.maximum(m, tl.max(s, 1))
        empty = m_new == float("-inf")
        alpha = tl.where(empty, 1.0, tl.exp(m - m_new))
        p = tl.where(empty[:, None], 0.0, tl.exp(s - m_new[:, None]))
        l = l * alpha + tl.sum(p, 1)
        v = LOAD_V(V, BLOCK_ID_B, BLOCK_ID_H, BLOCK_N[:, None], BLOCK_HV[None, :], MASK_N[:, None] & MASK_HV[None, :])
        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None], input_precision="ieee", out_dtype=tl.float32)
        m = m_new
    if HAS_LSE:
        STORE_LSE(LSE, BLOCK_ID_B, BLOCK_ID_H, BLOCK_M, 0, m + tl.log(l), MASK_M)
    MASK = MASK_M[:, None] & MASK_HV[None, :]
    STORE_O(O, EXTRA, BLOCK_ID_B, BLOCK_ID_H, BLOCK_M[:, None], BLOCK_HV[None, :], acc / l[:, None], MASK)


@triton.jit
def dkdv_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    DELTA,
    DK,
    DV,
    DQ,
    SQ,
    SK,
    SHIFT,
    SCALE,
    LOAD_Q: tl.constexpr,
    LOAD_K: tl.constexpr,
    LOAD_V: tl.constexpr,
    LOAD_DO: tl.constexpr,
    LOAD_LSE: tl.constexpr,
    LOAD_DELTA: tl.constexpr,
    STORE_DK: tl.constexpr,
    STORE_DV: tl.constexpr,
    SCORE: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_HV: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    ADD_DQ: tl.constexpr = None,
):
    BLOCK_ID_N = tl.program_id(axis=0)
    BLOCK_ID_H = tl.program_id(axis=1).to(tl.int64)
    BLOCK_ID_B = tl.program_id(axis=2).to(tl.int64)

    start = BLOCK_ID_N * BLOCK_SIZE_N
    BLOCK_N = (start + tl.arange(0, BLOCK_SIZE_N)).to(tl.int64)
    BLOCK_H = tl.arange(0, BLOCK_SIZE_H).to(tl.int64)
    BLOCK_HV = tl.arange(0, BLOCK_SIZE_HV).to(tl.int64)

    MASK_N = BLOCK_N < SK
    MASK_H = BLOCK_H < H
    MASK_HV = BLOCK_HV < HV

    k_mask = MASK_N[:, None] & MASK_H[None, :]
    v_mask = MASK_N[:, None] & MASK_HV[None, :]
    k = LOAD_K(K, BLOCK_ID_B, BLOCK_ID_H, BLOCK_N[:, None], BLOCK_H[None, :], k_mask)
    v = LOAD_V(V, BLOCK_ID_B, BLOCK_ID_H, BLOCK_N[:, None], BLOCK_HV[None, :], v_mask)
    dk_acc = tl.zeros([BLOCK_SIZE_N, BLOCK_SIZE_H], tl.float32)
    dv_acc = tl.zeros([BLOCK_SIZE_N, BLOCK_SIZE_HV], tl.float32)
    first = 0
    if CAUSAL:
        first = tl.maximum(start - SHIFT, 0) // BLOCK_SIZE_M * BLOCK_SIZE_M
    for q0 in range(first, SQ, BLOCK_SIZE_M):
        BLOCK_M = (q0 + tl.arange(0, BLOCK_SIZE_M)).to(tl.int64)
        MASK_M = BLOCK_M < SQ
        q = LOAD_Q(Q, BLOCK_ID_B, BLOCK_ID_H, BLOCK_M[:, None], BLOCK_H[None, :], MASK_M[:, None] & MASK_H[None, :])
        do = LOAD_DO(
            DO, BLOCK_ID_B, BLOCK_ID_H, BLOCK_M[:, None], BLOCK_HV[None, :], MASK_M[:, None] & MASK_HV[None, :]
        )
        lse = LOAD_LSE(LSE, BLOCK_ID_B, BLOCK_ID_H, 0, BLOCK_M, MASK_M)
        delta = LOAD_DELTA(DELTA, BLOCK_ID_B, BLOCK_ID_H, 0, BLOCK_M, MASK_M)
        st = SCORE(tl.dot(k, tl.trans(q), input_precision="ieee", out_dtype=tl.float32))
        seen = MASK_N[:, None] & MASK_M[None, :]
        if CAUSAL:
            seen = seen & (BLOCK_N[:, None] <= BLOCK_M[None, :] + SHIFT)
        pt = tl.where(seen, tl.exp(st - lse[None, :]), 0.0)
        dv_acc = tl.dot(pt.to(do.dtype), do, dv_acc, input_precision="ieee", out_dtype=tl.float32)
        dpt = tl.dot(v, tl.trans(do), input_precision="ieee", out_dtype=tl.float32)
        dst = pt * (dpt - delta[None, :]) * SCALE
        dk_acc = tl.dot(dst.to(q.dtype), q, dk_acc, input_precision="ieee", out_dtype=tl.float32)
        if ADD_DQ is not None:
            dq = tl.dot(tl.trans(dst.to(k.dtype)), k, input_precision="ieee", out_dtype=tl.float32)
            ADD_DQ(
                DQ, BLOCK_ID_B, BLOCK_ID_H, BLOCK_M[:, None], BLOCK_H[None, :], dq, MASK_M[:, None] & MASK_H[None, :]
            )
    STORE_DK(DK, BLOCK_ID_B, BLOCK_ID_H, BLOCK_N[:, None], BLOCK_H[None, :], dk_acc, k_mask)
    STORE_DV(DV, BLOCK_ID_B, BLOCK_ID_H, BLOCK_N[:, None], BLOCK_HV[None, :], dv_acc, v_mask)


@triton.jit
def dq_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    DELTA,
    DQ,
    SQ,
    SK,
    SHIFT,
    SCALE,
    LOAD_Q: tl.constexpr,
    LOAD_K: tl.constexpr,
    LOAD_V: tl.constexpr,
    LOAD_DO: tl.constexpr,
    LOAD_LSE: tl.constexpr,
    LOAD_DELTA: tl.constexpr,
    STORE_DQ: tl.constexpr,
    SCORE: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_HV: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    BLOCK_ID_M = tl.program_id(axis=0)
    BLOCK_ID_H = tl.program_id(axis=1).to(tl.int64)
    BLOCK_ID_B = tl.program_id(axis=2).to(tl.int64)

    start = BLOCK_ID_M * BLOCK_SIZE_M
    BLOCK_M = (start + tl.arange(0, BLOCK_SIZE_M)).to(tl.int64)
    BLOCK_H = tl.arange(0, BLOCK_SIZE_H).to(tl.int64)
    BLOCK_HV = tl.arange(0, BLOCK_SIZE_HV).to(tl.int64)

    MASK_M = BLOCK_M < SQ
    MASK_H = BLOCK_H < H
    MASK_HV = BLOCK_HV < HV

    q_mask = MASK_M[:, None] & MASK_H[None, :]
    q = LOAD_Q(Q, BLOCK_ID_B, BLOCK_ID_H, BLOCK_M[:, None], BLOCK_H[None, :], q_mask)
    do = LOAD_DO(DO, BLOCK_ID_B, BLOCK_ID_H, BLOCK_M[:, None], BLOCK_HV[None, :], MASK_M[:, None] & MASK_HV[None, :])
    lse = LOAD_LSE(LSE, BLOCK_ID_B, BLOCK_ID_H, 0, BLOCK_M, MASK_M)
    delta = LOAD_DELTA(DELTA, BLOCK_ID_B, BLOCK_ID_H, 0, BLOCK_M, MASK_M)
    dq_acc = tl.zeros([BLOCK_SIZE_M, BLOCK_SIZE_H], tl.float32)
    for k0 in range(0, _keys_end(start, SQ, SK, SHIFT, BLOCK_SIZE_M, CAUSAL), BLOCK_SIZE_N):
        BLOCK_N = (k0 + tl.arange(0, BLOCK_SIZE_N)).to(tl.int64)
        MASK_N = BLOCK_N < SK
        k = LOAD_K(K, BLOCK_ID_B, BLOCK_ID_H, BLOCK_N[:, None], BLOCK_H[None, :], MASK_N[:, None] & MASK_H[None, :])
        v = LOAD_V(V, BLOCK_ID_B, BLOCK_ID_H, BLOCK_N[:, None], BLOCK_HV[None, :], MASK_N[:, None] & MASK_HV[None, :])
        s = SCORE(tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32))
        p = tl.where(_seen(BLOCK_M, BLOCK_N, SQ, SK, SHIFT, CAUSAL), tl.exp(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v), input_precision="ieee", out_dtype=tl.float32)
        ds = p * (dp - delta[:, None]) * SCALE
        dq_acc = tl.dot(ds.to(k.dtype), k, dq_acc, input_precision="ieee", out_dtype=tl.float32)
    STORE_DQ(DQ, BLOCK_ID_B, BLOCK_ID_H, BLOCK_M[:, None], BLOCK_H[None, :], dq_acc, q_mask)


KERNELS = {"forward": forward_kernel, "dkdv": dkdv_kernel, "dq": dq_kernel}


def _width(n):
    return max(16, triton.next_power_of_2(n))


def attention(kernel, tensors, specs, sizes, causal, scale, config, compile=False):
    batch, heads, sq, sk, h, hv = sizes
    block_m, block_n, stages, warps = config
    if batch == 0 or heads == 0 or sq == 0 or sk == 0:
        return None
    args = dict(
        SQ=sq,
        SK=sk,
        SHIFT=causal or 0,
        **functions(specs),
        H=h,
        HV=hv,
        BLOCK_SIZE_H=_width(h),
        BLOCK_SIZE_HV=_width(hv),
        CAUSAL=causal is not None,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        num_stages=stages,
        num_warps=warps,
    )
    if kernel == "forward":
        args.update(HAS_LSE=tensors[4] is not None, HAS_OFFSET=tensors[5] is not None)
    else:
        args.update(SCALE=scale)
    blocks = triton.cdiv(sk, block_n) if kernel == "dkdv" else triton.cdiv(sq, block_m)
    if kernel == "dkdv" and len(tensors) == 8:
        tensors = [*tensors, None]
    # An optional tensor the kernel doesn't read is passed as the first one, never dereferenced.
    tensors = [t if t is not None else tensors[0] for t in tensors]
    if kernel == "forward":
        # The epilogue's tensors, past the sixth, as one tuple, never empty.
        tensors = [*tensors[:6], tuple(tensors[6:] or tensors[:1])]
    if compile:
        return compiled_launch(KERNELS[kernel], (blocks, heads, batch), tensors, args)
    KERNELS[kernel][(blocks, heads, batch)](*tensors, **args)
