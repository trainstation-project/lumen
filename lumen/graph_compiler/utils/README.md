# graph_compiler/utils

Shared graph analysis and rewriting helpers used by compiler passes and other graph compiler code.

## Files

- `elementwise.rs` - builds fusion bodies from groups of graph nodes.
- `multi_output.rs` - finds values a fusion can write as extra outputs for later readers.
- `rms_norm.rs` - recognizes RMS norms written as graph primitives, for autograd and compiler use.
