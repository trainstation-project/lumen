# split_k

Splits long-K, few-output-tile matmuls into partial products over K chunks on MPS and Triton. CPU, CUDA, and TPU
implement the pass as an identity. `SplitRules` in `mod.rs` holds the tile and unsplit rules for devices that split.
