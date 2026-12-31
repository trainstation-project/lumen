# row_picks

Rewrites TPU flat row gathers into one-hot selects and row sums so the source stays two-dimensional. The
matching and rewrite live in `tpu.rs`; CPU, CUDA, MPS and Triton implement the pass as an identity.
