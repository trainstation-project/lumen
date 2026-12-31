# updates

Merges chains of constant-offset `dynamic_update_slice` nodes into one `updates` fusion, which writes every update
into the original operand. The backends set the shortest and longest chain they merge through the `Merges` trait.

## Files

- `mod.rs` — shared chain matching and rewrite, plus `starts` and `overlaps` for codegen.
- `mps.rs` — merges chains of 2 to 29 updates, limited by Metal's buffer bindings.
- `triton.rs` — merges chains of 2 or more updates.
- `tpu.rs` — merges chains of 1 or more updates because TPU writes the update in place.
- `cpu.rs` — sets the minimum chain length to `usize::MAX`, so no update chain is rewritten.
- `cuda.rs` — sets the minimum chain length to `usize::MAX`, so no update chain is rewritten.
