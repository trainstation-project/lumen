import triton
import triton.language as tl


@triton.jit
def transpose_kernel(
    EXTRA,
    BODY: tl.constexpr,
    A: tl.constexpr,
    B: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    NUM_BLOCKS_A = (A + TILE - 1) // TILE
    NUM_BLOCKS_B = (B + TILE - 1) // TILE

    BLOCK_ID = tl.program_id(0).to(tl.int64)
    BLOCK_ID_Z = BLOCK_ID // (NUM_BLOCKS_A * NUM_BLOCKS_B)
    BLOCK_ID_A = BLOCK_ID // NUM_BLOCKS_B % NUM_BLOCKS_A
    BLOCK_ID_B = BLOCK_ID % NUM_BLOCKS_B

    BLOCK_A = BLOCK_ID_A * TILE + tl.arange(0, TILE)
    BLOCK_B = BLOCK_ID_B * TILE + tl.arange(0, TILE)
    MASK = (BLOCK_A[:, None] < A) & (BLOCK_B[None, :] < B)

    BODY(EXTRA, BLOCK_ID_Z, BLOCK_A, BLOCK_B, MASK)
