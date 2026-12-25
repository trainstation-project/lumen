# tracing

The Python tracer: it runs a function on traced tensors and records each primitive into the Rust `Graph` (`lumen.graph.ir._C`), which `lumen.graph_compiler` then compiles. `lumen.graph` re-exports `TracedTensor`, `compile`, `make_graph` and `prims`.

## Files

- `tracer.py` is `compile` and `Compiled`, `make_graph` and the `tracing` context; it re-exports `TracedTensor` and the helpers of `trace/` the rest of the Python code uses.
- `prims.rs` (bound as `lumen.graph.tracing._C`) has one function per primitive; each calls `bind`, which records the node into the current graph and names its result by the primitive's rule (`Primitive::names`) when an operand is named; with a sharded operand, `sharding.propagate` records it on the local shards. `prims.py` re-exports them; `_C.pyi` documents them.
- `mod.rs`, `python.rs` (Rust, bound as `lumen.graph.tracing._C`): `Walker`, the walk over a compiled call's arguments
  (`tracer._walk`: their structure, each scalar's slot and value, the modules' weights), and `ModuleWalk`, a module
  argument's walk, cached by module (`tracer._MODULE_WALKS`, weakly) while its lists hold the same elements and its
  fields the same values, so a call re-reads only its scalars. `_C.pyi` types it.
- `trace/` (Rust, bound as `lumen.graph.tracing._C`) is the tracer's core:
  - `mod.rs`, the trace state: the stack of open traces (`Trace`: the graph, device, host graph, random state, tape and leaves, kept effects and source lines; `enter`, `exit`, `current_trace`, `current_graph`), the stack of autograd tapes (`push_tape`, `pop_tape`, `swap_tapes`), and `record`, which appends a node to every tape and stamps its source line (the innermost frame outside lumen). A trace's profiler scope lives in its graph; `enter_scope` and `exit_scope` (`lumen.profiler.record_function`) open and close ranges there.
  - `tensor.rs`, `TracedTensor`: the tensor type inside a trace, with torch-style methods, optional axis `names` and an optional `placement` (a sharded value's `shape` is global, its var the local shard), and its views (a reshape, permute or slice of a base records its ops, and derives its value again once the base is assigned).
  - `ops.rs`, the elementwise semantics: dtype promotion (`_common_dtype`, weakly typed scalars), broadcasting (`_broadcast`: positional, or by name when several operands are named), the operators built from primitives (`_min`, `_le`, `_ne`, floor division, `_true_div`), dimension helpers (`_dim`, `_dims`), and the helpers `lumen.functional` shares (`_lift`, `_accum_dtype`, `_dot`, `_tree_map`).
- `__init__.py` marks the Python package.

How compiled calls trace, cache plans and treat scalars is in the parent README (`lumen/graph/README.md`).
