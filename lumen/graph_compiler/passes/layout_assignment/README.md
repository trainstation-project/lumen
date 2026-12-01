# passes/layout_assignment

The `layout_assignment` pass, right after fusion (TPU's list). A TPU stores a value laid out by its logical shape
(128-lane tiles over its last two dims), so a reshape or transpose between kernels is a copy. For each group of values
joined by such steps (the "links": bare reshapes and transposes, and `elementwise` fusions of only those), the pass
stores the one form whose producer kernel writes it and whose every reader kernel reads it, folding the chains into
their bodies; the links go. This is XLA's layout assignment for kernels that, like Pallas calls, pin their operands'
layouts: here the kernels absorb the chains instead.

## Files

- `mod.rs` - the groups (a root and the tree of values links make from it; `FusionOutput`s are their fusion's
  outputs, not readers), the chains between members (`inverse`, `simplified`: reshapes merge, transposes compose,
  identities drop), the body builders (`read_through` puts a chain right before an input's first reader, every input
  keeping its position; `written_through` appends one to an output), `assign` (a form is taken when its producer and
  every reader take their bodies and no graph output needs another member; the cheapest by `bytes` wins, ties keeping
  the root; otherwise the group stays), the `Forms` trait and the `LayoutAssignment` pass (`of::<Device>()`).
- `tpu.rs` - TPU's `Forms`: the attention kernels (`codegen::attention::tpu::kernel`), the row kernel
  (`codegen::row::tpu::fits`) and the elementwise grid (`codegen::elementwise::tpu::grid::plan`) check a body; other
  kernels take none (their groups stay). `bytes` is the tiled layout's.

## Not yet

A form some reader can't take is not chosen, so no copy is ever inserted for one reader; other TPU kernel families
(matmuls, reductions, gathers, updates) answer no; parameters keep their traced shapes.
