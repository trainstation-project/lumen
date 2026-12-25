# reference

The reference interpreter's runner: it evaluates a `Graph` on tensors on the host, as the ground truth the device backends are tested against, and runs the CPU plan's steps. What each primitive computes, `Primitive::eval`, sits beside its type rule in `lumen/graph/ir/primitive/eval.rs`; this folder only moves values in and out of tensors and buffers.

## Files

- `mod.rs` holds:
  - `run(graph, inputs)`, which checks the inputs, evaluates the graph (`eval_graph`) and returns the outputs as tensors on the first input's device;
  - `eval_raw`, which evaluates one primitive on raw host buffers (used by `lumen/plan/step/cpu.rs` to run CPU steps).

## How it connects

- `lumen.graph.Graph.run` in Python (`lumen/graph/ir/python.rs`) calls `run`.
- Graph compiler tests (`lumen/graph_compiler/tests`) compare a rewritten graph's results with the original's through `run`, so every pass must keep the reference results unchanged.

## Conventions

- Values are flattened row-major and widened: integers and bools to `i128`, floats to `f64`. Each result is rounded or wrapped back to its own dtype after every primitive, so the interpreter rounds exactly where the graph says to and nowhere else.
- Integers wrap with two's complement overflow, including the 2- and 4-bit types; float-to-integer casts saturate and turn NaN into 0.
- Gather, take-along-axis and dynamic slice indices are clamped into range (`taken`, `starts`, in `primitive/eval.rs`).
- `erf_inv` uses Giles' single-precision polynomial approximation, not an exact inverse.
- Every new `Primitive` needs a case in `Primitive::eval`; tests and the CPU backend depend on it.
