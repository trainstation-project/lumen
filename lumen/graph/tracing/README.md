# tracing

The Python tracer: it runs a function on traced tensors and records each primitive into the Rust `Graph` (`lumen.graph.ir._C`), which `lumen.graph_compiler` then compiles. `lumen.graph` re-exports `TracedTensor`, `compile`, `make_graph` and `prims`.

## Files

- `tracer.py` re-exports what `trace/` binds: `TracedTensor`, `compile`, `make_graph`, the `tracing` context, and the helpers the rest of the Python code uses.
- `prims.rs` (bound as `lumen.graph.tracing._C`) has one function per primitive; each calls `bind`, which records the node into the current graph and names its result by the primitive's rule (`Primitive::names`) when an operand is named; with a sharded operand, `sharding.propagate` records it on the local shards. `prims.py` re-exports them; `_C.pyi` documents them.
- `mod.rs`, `python.rs` (Rust, bound as `lumen.graph.tracing._C`): `Walker`, the walk over a compiled call's arguments
  (`tracer._walk`: their structure, each scalar's slot and value, the modules' weights), and `ModuleWalk`, a module
  argument's walk, cached by module (`tracer._MODULE_WALKS`, weakly) while its lists hold the same elements and its
  fields the same values, so a call re-reads only its scalars. `_C.pyi` types it.
- `trace/` (Rust, bound as `lumen.graph.tracing._C`) is the tracer's core:
  - `mod.rs`, the trace state: the stack of open traces (`Trace`: the graph, device, host graph, random state, tape and leaves, kept effects and source lines; `enter`, `exit`, `current_trace`, `current_graph`), the stack of autograd tapes (`push_tape`, `pop_tape`, `swap_tapes`), and `record`, which appends a node to every tape and stamps its source line (the innermost frame outside lumen). A trace's profiler scope lives in its graph; `enter_scope` and `exit_scope` (`lumen.profiler.record_function`) open and close ranges there.
  - `tensor.rs`, `TracedTensor`: the tensor type inside a trace, with torch-style methods, optional axis `names` and an optional `placement` (a sharded value's `shape` is global, its var the local shard). Its methods parse their arguments and call a rule of `rules/`.
  - `rules/`, what each operation means, on typed traced tensors: `mod.rs` (`emit`, a `Primitive` recorded through `prims.bind`, so names, sharding, the host graph and the tape apply to every node), `promote.rs` (dtype promotion with weakly typed scalars, positional and by-name broadcasting), `elementwise.rs` (the operators built from primitives: `min`, `<=`, `!=`, floor division and modulo, right shift, integer power, true division), `shape.rs` (views, `ViewOp`, recording how a view derives from its base and writing an assignment back; reshape, flatten, unflatten, squeeze, permute, expand, slice), `index.rs` (basic and by-name indexing, narrow, split, chunk) and `assign.rs` (`copy_` and the in-place ops, `to`, `cpu`).
  - `ops.rs`, the helpers `lumen.functional` shares (`_elementwise`, `_min`, `_broadcast`, `_dot`, `_tree_map`, ...), calling the same rules.
  - `host.rs`, `_Host`: a trace's host part, the 0-d ops of runtime scalars and constants alone (a step count's `t + 1`), recorded into a graph of their own that runs on the CPU each call, before the device plan; device ops read its values as scalar inputs (mirrored into the device graph when calls replay as CUDA graphs).
  - `compile/`, `lumen.compile`: `scalars.rs` (which scalars are baked in and which are runtime: `_runtime`, each one's slot and dtype), `trace.rs` (`_trace`, a function traced into a graph, and `_settled`, traced again until its scalars settle), `walk.rs` (the argument walk's setup and the plan key), `compiled.rs` (`Compiled`, its plans and workspaces), `prepare.rs` (a call's plan and inputs), `call.rs` (a call: its plan run and its writes written back), `run.rs` (a plan run, replayed as a CUDA graph where it can be), `planned.rs` (`dump_graph`'s and `dump_code`'s plans), `make_graph.rs` and `context.rs` (`tracing`, `keep`).
- `__init__.py` marks the Python package.

How compiled calls trace, cache plans and treat scalars is in the parent README (`lumen/graph/README.md`).
