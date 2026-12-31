# dot_rows

Fuses a matmul into a TPU `row` fusion that reads its whole rows. The rewrite and `FullRows` trait live in
`mod.rs`; TPU supplies the row classification in `tpu.rs`.
