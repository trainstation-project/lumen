# autograd

Automatic differentiation, run during tracing: the rules and the transforms' loops are Rust, the public API, `Function` and the tape rewrites Python. The transforms read the nodes the tracer (`lumen/graph/tracing/tracer.py`) recorded while running a function and bind new primitives for the derivative into the same graph, so forward and backward reach the graph compiler as one program. They raise when called outside a trace.

## Files

- `__init__.py` exports the public API: `Function`, `grad`, `value_and_grad`, `jvp`, `vjp`, `linearize` and `backward_pass`. `lumen/__init__.py` re-exports `grad`, `jvp`, `value_and_grad` and `vjp`.
- `transforms.py` holds the transforms' Python side: checking arguments, walking trees, the sharding edges and the tape rewrites. `jvp` runs forward mode over the recorded tape. `linearize` builds the linear program at the primals; `vjp`, `grad`, `value_and_grad` and `TracedTensor.backward` (through `backward`) transpose that program in reverse order (`backward_pass`). The loops themselves run natively (`_C`).
- `core.py` holds helpers the Python side shares: `_value`, `_full`, `_is_float` and `_accumulate`.
- `rules.rs` holds the JVP and transpose rule of every differentiable primitive (elementwise, casts, layout, slicing, gather and scatter, scans, reductions, `dot_general` and the collectives), as JAX defines them; `Operand` is a linear operand (JAX's `UndefinedPrimal`) or a known value.
- `build.rs` holds `Builder`, which appends the derivative's nodes to the graph, and `Producers`, the node producing each value.
- `transforms.rs` holds the loops: `jvp_tape` (forward mode, or the linear program's nodes when linearizing), `linearize` and `backward_pass`. It records the nodes it makes in the trace (`trace::record`) before any Python runs, so tapes and source lines stay in order, and calls a `Function`'s Python side (`_linear_params`, `_function_jvp`, `_function_transpose`).
- `fused/` holds the patterns differentiated as a whole, which `substitute` puts on the recorded tape before linearizing, in this order:
  - `attention.rs` replaces a written-out attention with one node whose backward is flash attention's (gated by `config.compiler.flash_attention`).
  - `rms_norm.rs` replaces a written-out RMS norm with one `F.rms_norm` node (`_RMSNorm`), differentiated from each row's `1 / rms`.
  - `cross_entropy.rs` replaces a cross entropy over a dot's logits with a linear cross entropy whose backward works a chunk of rows at a time, the rows split into `config.compiler.fused_linear_cross_entropy_num_chunks` chunks.
  - `dots.rs` merges dots that share their lhs into one node differentiated as one dot (gated by `config.compiler.merge_dots`).
  - `mod.rs` holds `Fused`, a fused node's tape entry (`autograd.Fused`), whose backward runs in Rust on traced tensors (`lumen.graph.tracing`'s rules), so its nodes are recorded as any traced op's.
- `python.rs` binds them as `lumen.autograd._C` (`jvp`, `linearize`, `backward_pass`, `substitute`, `Linear`, `Fused`); `_C.pyi` types it.
- `function.py` holds `Function` and `FunctionCtx`, for ops with a hand-written `forward`, `backward` and `jvp`. A `Function` call enters the tape as one node named `autograd.Function`.

## How it connects

- Primitives come from `lumen.graph.tracing.prims`; the trace state (tapes) from `lumen.graph.tracing._C`; tree helpers from `lumen.graph.tracing.tracer`.
- The fused patterns are the compiler's matches (`graph_compiler::passes::attention::traced`, `rms_norm::rms_norms`); the RMS norm node is `lumen.functional`'s `_RMSNorm`, and a cross entropy is found as `_CrossEntropy`'s node.

## Conventions

- `all_reduce` by max or min differentiates as `reduce_max` does: the tangents of the processes holding the result, averaged over ties.
- Rules follow JAX's design: a JVP rule per primitive, a transpose rule for each linear primitive, and reverse mode by transposing the linearized program.
- Primals, tangents, cotangents and outputs are trees walked by `tracer._tree_map`: tensors, modules, lists and tuples. Gradients, cotangents and tangents come back named as their primals or outputs; a named tangent or cotangent given is aligned to its value by name (`tracer._like`). Rules work on values rebuilt from vars (`core._value`), unnamed.
- Only float leaves get tangents; integer and bool values have none.
- Sharded values (placements) need nothing of the rules: the tape holds local values and explicit collectives, whose existing rules transpose them. The transforms translate at the edges (`lumen/graph/propagation/sharding.py`): a cotangent of a replicated output enters on one process of each group (the others' zero), so the copies' gradients add up to it once; a replicated leaf's gradient (partial over its processes) is all-reduced, a partial sum leaf's partitioned; a cotangent of a partial average is divided among the parts, of a partial max or min given to the parts equal to the whole (ties share), and such a leaf's parts' gradients are summed; gradients come back placed as their leaves. A `Function` with a sharded argument runs on replicated arguments, its results replicated.
- Tangents and cotangents must match their primal's dtype and shape exactly; the transforms raise `TypeError` otherwise.
- A new differentiable primitive needs its rules in `rules.rs`: an arm of `jvp`, and of `transpose` if it is linear (or listed in `is_linear`, whose JVP is the primitive itself on the tangents).
