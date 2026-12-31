# fuse_dots

Fuses TPU matmuls with slices, stacked lhs values, and epilogues. The rewrite and `FusesDots` trait live in
`mod.rs`; TPU supplies its lane, concat, and prologue-cast rules in `tpu.rs`.
