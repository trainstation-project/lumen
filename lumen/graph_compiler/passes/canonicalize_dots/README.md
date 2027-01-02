# canonicalize_dots

Transposes dot operands into layouts readable by each device's matrix multiplication kernels. The shared
rewrite and `DotLayouts` trait live in `mod.rs`; each device supplies its layout rule in its own file. CPU
accepts every layout. CUDA keeps rank-2/3 single-contracting dots zero-copy via `permute` and flattens
higher-rank, mismatched-rank, or multi-contracting dots to 2D/3D.
