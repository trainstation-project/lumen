# passes/place_concats

Concatenations written in place: `place_concats`, before fusion, marks concatenations whose operands' producers can
write straight into their slots; `concats`, after it, copies the ones fusion left unable to be.

## Files

- `mod.rs` - `in_place_concats`, `worth`, the `Slots` trait (which producers write a slot, and which slots are
  worth placing) and the `PlaceConcats` pass.
- `concats.rs` - the `Rechecks` trait (the rule after fusion) and the `Concats` pass.
- `mps.rs` - MPS's `Slots` and `Rechecks`: what its kernels can write through a slot's strides.
- `cpu.rs` - CPU's `Slots` and `Rechecks`, both identity rules.
- `cuda.rs` - CUDA's `Slots` and `Rechecks`, both identity rules.
- `triton.rs` - Triton's `Slots` and `Rechecks`: a kernel of its own writing fresh memory (a matmul, or a fusible
  elementwise or copying layout op), and an elementwise fusion writing through its output strides.
- `tpu.rs` - TPU's `Slots` and `Rechecks`, and `slot_writes`, which `dot/fuse` reads too.
