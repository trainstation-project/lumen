# gather_rows

Joins a two-dimensional row gather into a TPU `row` fusion when the combined body fits the TPU row kernel.
The rewrite lives in `tpu.rs`; CPU, CUDA, MPS and Triton implement the pass as an identity.
