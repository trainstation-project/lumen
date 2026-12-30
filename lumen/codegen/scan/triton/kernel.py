import triton
import triton.language as tl


@triton.jit
def add(a, b):
    return (a + b).to(a.dtype)


@triton.jit
def scan_kernel(
    EXTRA,
    LOAD0: tl.constexpr,
    STORE: tl.constexpr,
    N: tl.constexpr,
    LENGTH: tl.constexpr,
    INNER: tl.constexpr,
    LANES: tl.constexpr,
    ROWS: tl.constexpr,
    REVERSE: tl.constexpr,
    ACCUM_DTYPE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    in0, out = EXTRA[0], EXTRA[1]

    OUTPUTS: tl.constexpr = BLOCK_SIZE // LANES
    O = tl.program_id(0).to(tl.int64) * OUTPUTS + tl.arange(0, OUTPUTS)
    JO = (O // INNER) * (LENGTH * INNER) + O % INNER
    CARRY = tl.zeros([OUTPUTS], ACCUM_DTYPE)

    for START in range(0, LENGTH, LANES):
        K = START + tl.arange(0, LANES)

        if REVERSE:
            JK = (LENGTH - 1 - K) * INNER
        else:
            JK = K * INNER

        if ROWS:
            J = JO[:, None] + JK[None, :]
            MASK = (O < N)[:, None] & (K < LENGTH)[None, :]
        else:
            J = JK[:, None] + JO[None, :]
            MASK = (K < LENGTH)[:, None] & (O < N)[None, :]

        X = LOAD0(in0, J, MASK).to(ACCUM_DTYPE)
        X = tl.where(MASK, X, tl.zeros_like(X))

        if ROWS:
            STORE(out, J, CARRY[:, None] + tl.associative_scan(X, 1, add), MASK)
            CARRY = CARRY + tl.sum(X, 1, dtype=ACCUM_DTYPE)
        else:
            STORE(out, J, CARRY[None, :] + tl.associative_scan(X, 0, add), MASK)
            CARRY = CARRY + tl.sum(X, 0, dtype=ACCUM_DTYPE)
