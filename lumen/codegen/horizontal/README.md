# horizontal

Code generation for horizontally fused elementwise kernels (multiple independent outputs fused into one launch by `graph_compiler/passes/horizontal`). Single-segment elementwise kernels live in `codegen/elementwise`.

## Files

- `mod.rs` — declares the backend submodules (`cuda`, `mps`, `triton`).
- `cuda/` — `HorizontalKernel` (segmented `elif`-style `_dispatch`/`_run_segment`), `SharedHorizontalKernel` (one body over pointer-selected isomorphic segments), `shared_group`, `split_segments`, and `total_blocks`.
- `triton/` — `horizontal_kernel` (`tl.static_range` over `SEGMENTS`) and its `BODY(EXTRA, BLOCK, MASK, SEGMENT: tl.constexpr)` generator.
- `mps/` — multi-segment Metal functor generation and thread-range dispatch.
