# split_k

Splits long-K, few-output-tile matmuls into partial products over K chunks on MPS and Triton. The rewrite and
`SplitRules` live in `mod.rs`; those devices supply tile and unsplit rules. TPU implements the pass as an identity.
