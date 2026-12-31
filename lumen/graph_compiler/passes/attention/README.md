# passes/attention

Flash attention. These passes find forward and backward attention written as primitives in a traced graph, then replace each match with a fusion kernel (`flash_attention` or `flash_attention_backward`). They run early in each device's pass list: after dot merges, before `linear_cross_entropy` and `simplify` (`matched: true`).

## Files

- `mod.rs` - matcher, operand layouts and helper types shared by both directions.
- `forward/` - the forward pass and its backend implementations.
- `backward/` - the backward pass and its backend implementations.
- `layouts.rs` - the `AttentionLayouts` pass and `TiledAttentions` trait for TPU whole-tile kernels.
- `tpu.rs` - TPU's `TiledAttentions` implementation.

Gates: forward runs with `fuse` and `flash_attention` on MPS, Triton, CUDA and TPU. Backward runs on MPS,
Triton and TPU; CUDA implements it as an identity, and CPU's shared container disables fusion.

## Invariants

- Fusion bodies keep the matched subgraph. Codegen re-matches it with `of_body`, `of_body_strided`, `backward_of_body` and their variants, so the matcher remains the source of what a kernel computes.
- Operands are read in place as strided views when the matcher can express them as an `Access`; offsets must fit in 32 bits (`fits32`).
- Liveness comes from graph outputs. With no outputs while tracing, every node is live, which `forward::traced` relies on.
