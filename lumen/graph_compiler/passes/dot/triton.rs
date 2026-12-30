use crate::codegen::devices::triton::Triton;
use crate::graph::Primitive;

impl super::canonicalize::DotLayouts for Triton {
    fn readable(_: &Primitive, _: [&crate::graph::TensorType; 2], _: usize) -> bool {
        true
    }
}

/// Tiles a Triton split aims for: on an H100, outputs of 64 or more 128x128 tiles already keep the GPU busy (a
/// 1024x1024 bfloat16 matmul is slower split), while 16 tiles gain about 2x.
const SPLIT_TARGET: usize = 128;

// Partials are summed by a reduction (no atomics) so results stay deterministic.
impl super::split_k::SplitsK for Triton {
    const TARGET: usize = SPLIT_TARGET;

    fn tiles(m: usize, n: usize) -> usize {
        use crate::codegen::dot_general::triton::{CONFIGS, UNTUNED};
        let tile = CONFIGS[UNTUNED];
        m.div_ceil(tile.block_m) * n.div_ceil(tile.block_n)
    }

    fn unsplit(
        dot: &Primitive,
        lhs: &crate::graph::TensorType,
        rhs: &crate::graph::TensorType,
        _: &crate::graph::TensorType,
    ) -> bool {
        crate::codegen::dot_general::triton::gemv(dot, lhs, rhs)
    }
}
