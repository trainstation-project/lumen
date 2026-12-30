import triton
import triton.language as tl


@triton.jit
def elementwise_kernel(EXTRA, BODY: tl.constexpr, SEGMENTS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    BLOCK_ID = tl.program_id(0).to(tl.int64)
    FIRST_BLOCK_ID = 0

    for SEGMENT in tl.static_range(len(SEGMENTS)):
        NUM_BLOCKS = (SEGMENTS[SEGMENT] + BLOCK_SIZE - 1) // BLOCK_SIZE

        if (BLOCK_ID >= FIRST_BLOCK_ID) & (BLOCK_ID < FIRST_BLOCK_ID + NUM_BLOCKS):
            BLOCK = (BLOCK_ID - FIRST_BLOCK_ID) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            BODY(EXTRA, BLOCK, BLOCK < SEGMENTS[SEGMENT], SEGMENT)

        FIRST_BLOCK_ID += NUM_BLOCKS
