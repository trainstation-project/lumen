use crate::DType;
use crate::graph::{Primitive, TensorType};
use crate::graph_compiler::device::Cuda;
use crate::graph_compiler::passes::IdentityPass;

/// One 128x128 wave on an 84-SM A6000: 1..4 tiles -> 8 splits, 16 tiles -> 4 splits, 64+ stay unsplit
/// (splitting 64 tiles to 128 spills to a second wave and regresses).
const SPLIT_TARGET: usize = 64;
const TILE_M: usize = 128;
const TILE_N: usize = 128;

impl super::SplitRules for Cuda {
    const TARGET: usize = SPLIT_TARGET;

    fn tiles(m: usize, n: usize) -> usize {
        m.div_ceil(TILE_M) * n.div_ceil(TILE_N)
    }

    fn unsplit(dot: &Primitive, lhs: &TensorType, rhs: &TensorType, out: &TensorType) -> bool {
        let Primitive::DotGeneral { accum_dtype, .. } = dot else {
            return true;
        };

        lhs.dtype != rhs.dtype
            || !matches!(lhs.dtype, DType::F16 | DType::BF16)
            || *accum_dtype != DType::F32
            || !matches!(out.dtype, DType::F16 | DType::BF16 | DType::F32)
    }
}

impl IdentityPass<super::SplitK> for Cuda {
    fn rewrite(graph: &mut crate::graph::Graph) {
        *graph = super::split::<Cuda>(graph);
    }
}
