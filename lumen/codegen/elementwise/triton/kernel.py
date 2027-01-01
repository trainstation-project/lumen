import triton
import triton.language as tl


@triton.jit
def elementwise_kernel(EXTRA, BODY: tl.constexpr, N: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    BLOCK = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    BODY(EXTRA, BLOCK, BLOCK < N)
