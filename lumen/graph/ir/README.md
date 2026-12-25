# ir

The Rust graph the tracer builds and every pass rewrites: values, nodes and the primitives they apply.

## Files

- `mod.rs` declares the files and re-exports their types, so the crate names them `crate::graph::Graph`.
- `tensor_type.rs` holds `TensorType` (dtype and shape).
- `node.rs` holds `Node` (one primitive applied to input vars, producing one output, with its scope, source lines, label and a `backward` flag), `Scope`, `Range` and `Lines`, and their interning as `'static` slices (`intern`, `intern_lines`, `intern_scope`).
- `graph.rs` holds `Var` (a value: an index into a graph's type table) and `Graph` (types, inputs, nodes in topological order, outputs): building it (`input`, `apply`, `set_outputs`, the scope, origin and label setters), reading it back (`type_of`, `inputs`, `nodes`, `outputs`, `label`) and its display.
- `prune.rs`: `prune` drops nodes no output needs, keeping all inputs.
- `placements.rs`: `View`, `concat_operand_view` and `views_into_other_buffers`, the values stored inside another value's buffer (view slices and operands of in-place concatenates).
- `precision.rs`: `precision_warnings`, accumulations rounded to a narrow dtype and later cast back up.
- `primitive/` holds the ops a node applies:
  - `mod.rs`: the `Primitive` enum and its names, plus the label markers `FUSION_SEPARATOR`, `NEURAL_ENGINE` and `UPDATES` used in fused node names.
  - `ops.rs`: `UnaryOp` and `BinaryOp` (elementwise ops beyond `Primitive`'s core set) and `Reduction` (how a collective combines), with their names.
  - `infer.rs`: `Primitive::infer`, the output type inference every `Graph::apply` runs, and its operand checks; `free_dims`.
  - `eval.rs`: what a primitive computes (`Primitive::eval`, its reference semantics), element by element in `i128`/`f64` rounded or wrapped to the result's dtype, the numeric helpers it needs (wrapping, rounding, saturating casts, `erf_inv`, `nextafter`, Philox) `eval_graph`, a graph evaluated node by node, and `Graph::run`, the graph on tensors (the ground truth the device backends are tested against).
  - `display.rs`: how a primitive prints in graph text.
- `python.rs` binds `Graph` to Python as `lumen.graph.ir._C.Graph` (`input`, `apply`, `prune`, `set_outputs`, `nodes`, `run`, `Graph::run`), and `scope_names`.
- `convert.rs` converts a primitive's name plus params dict to `Primitive` (`primitive`) and back (`primitive_dict`).
- `_C.pyi` types `lumen.graph.ir._C`; `__init__.py` marks the Python package.
- `tests.rs` holds unit tests of primitive type inference, graph display and the reference interpreter.

## Conventions

- Every `Graph::apply` type-checks through `Primitive::infer`; nodes are kept in topological order, and passes rely on it.
- `Scope` and `Lines` are interned `'static` slices, so nodes are cheap to clone.
