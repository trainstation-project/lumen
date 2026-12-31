# passes/attention/backward

The backward `flash_attention_backward` pass matches gradients of a forward attention and extracts one or two backward fusion bodies.

## Files

- `mod.rs` - backward matching, rewriting, the `AttentionBackwards` trait and the `BACKWARD` kernel name.
- `mps.rs`, `triton.rs`, `tpu.rs` - each backend's backward kernel policy. CUDA has no backward implementation.
