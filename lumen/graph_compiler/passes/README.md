# graph_compiler/passes

Every graph rewrite the compiler runs between tracing and codegen. Each device lists the passes it runs, in order, in
its own pass list (`graph_compiler/pass_container/<device>.rs`); the passes are shared.

## How a pass is written

- `Module` is what a pass rewrites: a graph, its `Options` and the device's `CompilerConfig`.
- `CompilerPass<M>` has `name` (used for profiler ranges and dump files) and `apply`. A device's list builds each
  pass it runs and pushes it, inside an `if` on the config flags it runs with; a pass reading its device's answers
  through a trait is built with `X::of::<Device>()`.
- A pass whose code is the same on every device that runs it is one file, `passes/<pass>.rs`, with no trait: the
  device lists that run it add it (`swap_pairs/mod.rs`, `sink_reshapes/mod.rs`). A value a device gives it is a field the
  list sets (`linear_reordering.rs`'s row tile, `updates`' chain lengths, `merge_dots`' `Target`).
- A pass with code of its own per device is a folder, `passes/<pass>/`: `mod.rs` holds the shared matching and
  rewriting and the trait the pass reads its device answers through (what is fusible, kernel names, limits); each
  device implements it in `passes/<pass>/<device>.rs` (`cpu`, `cuda`, `mps`, `triton`, `tpu`; `mps` only when MPS
  is linked). A device runs it where its list adds it, which needs that impl.
- The flags a pass runs with, and a device's own conditions (running a pass only with `fuse`), are in each list's
  `if`s, not the pass.

## Device passes, in order (devices whose lists add it in brackets)

1. `preserve_precision` - drop `cast(cast(x, b), a)` round trips for forward readers (flag `preserve_precision`);
   before CSE, which would share the casts forward and gradient readers keep apart [every device].
2. `cse` - common subexpression elimination (never of custom calls or collectives: each collective is a message
   every process must issue) [every device].
3. `simplify` (`matched: false`) - algebraic simplification without structural rewrites (identities, such as an
   update as large as its operand being the update) [every device].
4. `unsupported` - reject ops the device has no kernel for [cpu, cuda, mps, triton, tpu].
5. `row_picks` - rewrite flat per-row gathers into one-hot selects and row sums to keep the TPU input two-dimensional; identity elsewhere [every device].
6. `take_along_axis` - lower `take_along_axis` to a flat `gather` [cpu, cuda, mps, triton].
7. `chunked_cross_entropy` - replay a cross entropy per row chunk when the logits are already chunked [mps, triton].
8. `merge_dots_backward` - merge gradient dots that share an operand [cuda, mps, triton, tpu with `fuse` and `contraction_epilogues`].
9. `merge_dots` - merge forward dots sharing an operand into one dot against a packed weight block [cuda, mps, triton; tpu with `fuse`].
10. `flash_attention` - replace `softmax(QK^T)V` with a `flash_attention` fusion [cuda, mps, triton, tpu with `fuse`].
11. `flash_attention_backward` - replace attention gradients with backward fusions on MPS, Triton and TPU with `fuse`; identity on CUDA.
12. `attention_layouts` - fold attention output layout chains and `delta` into the fusions [tpu with `fuse`].
13. `linear_cross_entropy` - replace `cross_entropy(h @ w, target)` with one `LinearCrossEntropy` op [cuda, mps, triton].
14. `fold_dot_reshapes` - fold a reshape flattening leading dims into a 2-D dot's lhs [tpu].
15. `simplify` (`matched: true`) - full simplification, including structural rewrites [every device, CPU too].
16. `swap_pairs` - swaps of a last axis's partners written as slices and a concatenation become `SwapPairs { distance }`: adjacent pairs (`distance` 1, an interleaved rotary's), or each `d` elements' halves (`d / 2`, a rotate-half rotary's; a negated half becomes a sign multiply). Kernels read the partner at `j ^ distance`; a Triton GEMM accumulator swaps adjacent pairs in registers [cuda, mps, triton, tpu; identity on CPU].
17. `sink_reshapes` - compute a matmul product's elementwise readers before the reshape splitting its last axis, so they stay in the GEMM's epilogue [tpu].
18. `dot_strength` - vector-vector dots become multiply plus reduce-sum [cpu, cuda, mps, triton, tpu].
19. `merge_dots` - TPU's dot merging, after simplification, packing whole vector lanes [tpu].
20. `neural_engine` - offload float16 GEMM regions over fixed weights to the Apple Neural Engine on MPS; identity
    on CPU, CUDA and Triton when enabled.
21. `linear_reordering` - move a per-row or per-column factor of a matmul operand to its output [mps, triton].
22. `split_k` - split long-K, few-tile matmuls into partial products over K chunks on MPS and Triton; identity on
    CPU, CUDA and TPU.
23. `canonicalize_dots` - transpose dot operands into the layout the matmul kernels read; identity on CPU and CUDA [cpu, cuda, mps, triton, tpu].
24. `normalization_diamonds` (`Diamonds`) - replace normalization rows with `row` fusions [tpu with `fuse`; identity on CUDA].
25. `dot_rows` - fuse a matmul into the `row` fusion that reads its whole rows [tpu with `fuse`].
26. `gather_rows` - join a row gather (an embedding lookup) into a fitting TPU `row` fusion, which fetches the
    rows itself; keep the gathered value as an extra output when the residual reads it. Identity on CPU, CUDA,
    MPS and Triton. Runs after `dot_rows` when `fuse` and `normalization_diamonds` are on.
27. `dynamic_update_slices` (`Updates`) - chains of `dynamic_update_slice` become one in-place fusion [mps, triton; tpu with `fuse`; identity on CUDA].
28. `normalization_diamonds` (`Diamonds`) - find normalization rows and keep them for fusion [mps, triton; identity on CUDA].
29. `fuse_dots` - fuse TPU matmuls with their slices, stacked lhs and epilogues [tpu with `fuse`].
30. `place_concats` - let producers write directly into their concatenation slot [mps, triton; tpu with `fuse`; identity on CUDA].
31. `fusion` - group elementwise chains, reductions, rows and epilogues into `Fusion` kernels [cuda, mps and triton with `fuse`; TPU always, one operation per kernel when `fuse` is off].
32. `layout_assignment` - store each group of values joined by reshapes and transposes in the one form its kernels
    write and read through, dropping the copies between them [tpu].
33. `place_views` - slices read only by GEMMs become strided views; identity on CPU and CUDA [cpu, cuda, mps, triton, tpu].
34. `alone` - wrap leftover nodes that only a generated kernel can compute into one-node fusions; identity on CPU
    [cpu, cuda, mps, triton, tpu].
35. `concats` - copy the concatenations fusion could not place in place; identity on CPU and CUDA [cpu, cuda, mps, triton, tpu].
36. `horizontal_fusion` - merge independent small kernels of the same kind into one launch [triton, tpu with `fuse`; identity on CUDA].

CPU uses the shared GPU pass container with `fuse` and linear reordering disabled; device hooks that require a
kernel backend use identity rules on CPU. CUDA uses the same container and its CUDA-specific fusion target,
disabling linear reordering, which CUDA does not run.

On TPU, `fuse` disables multi-op and specialized fusion. TPU also uses the shared `gpu.rs` container (with
`late_merge = true` and `always_fuse = true`, disabling fused linear cross entropy and linear reordering). The
`Fusion` pass remains to wrap each eligible operation in its own kernel, since TPU codegen requires fusion nodes;
`Alone` still wraps standalone concatenations and slices, and layout assignment handles the resulting fusion bodies.

## Other files

- `mod.rs` - the `Module`, `CompilerPass` and device-specific `IdentityPass<P>` traits.
- `names.rs` - constants for pass names, used by each pass and the pass-list tests.
- `gather_rows/`, `row_picks/` - TPU row rewrites and device implementations, including identities.
- `canonicalize_dots/`, `split_k/`, `dot_rows/`, `fuse_dots/` - device-specific dot passes, each with its own shared rewrite and backend implementations.
- `fold_dot_reshapes.rs`, `dot_strength.rs`, `merge_dots_forward.rs`, `merge_dots_backward.rs` - shared dot passes with no device-specific logic.
- Folders with each device's answers beside the pass: `alone/`, `attention/`, `diamonds/`, `fusion/`, `gather_rows/`,
  `horizontal/`, `layout_assignment/`, `place_concats/`, `place_views/`, `row_picks/`, `unsupported/` (each with a README); `neural_engine/`
  and `updates/` group their files.
