# canonicalize_dots

Transposes dot operands into layouts readable by each device's matrix multiplication kernels. The shared
rewrite and `DotLayouts` trait live in `mod.rs`; each device supplies its layout rule in its own file. CPU and
CUDA accept every layout, leaving the pass as an identity there.
