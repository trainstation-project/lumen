# split_k

Splits long-K, few-output-tile matmuls into partial products over K chunks. The rewrite and `SplitsK` trait
live in `mod.rs`; MPS and Triton supply their tile and unsplit rules in separate files.
