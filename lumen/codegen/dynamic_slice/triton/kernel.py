import triton
import triton.language as tl


@triton.jit
def dynamic_update_slice_kernel(EXTRA, BODY: tl.constexpr, N: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    BLOCK_ID = tl.program_id(0).to(tl.int64)
    BLOCK = BLOCK_ID * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    BODY(EXTRA, BLOCK, BLOCK < N)
