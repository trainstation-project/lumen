# passes/attention/forward

The forward `flash_attention` pass matches `softmax(scores(Q K^T)) V`, extracts its fusion body and asks each backend whether it can run the match.

## Files

- `mod.rs` - matching, rewriting, the `Attentions` trait and the `FORWARD` kernel name.
- `cuda.rs`, `mps.rs`, `triton.rs`, `tpu.rs` - each backend's matching limits, scalar handling and kernel name.
