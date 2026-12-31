use super::Pass;
use crate::graph::{Graph, Node};
use crate::graph_compiler::CompilerConfig;
use crate::graph_compiler::device::{Device, DeviceModule};
use crate::graph_compiler::passes::IdentityPass;
use crate::graph_compiler::passes::alone::{Alone, Lone};
use crate::graph_compiler::passes::attention::{
    AttentionBackwards, Attentions, FlashAttention, FlashAttentionBackward,
};
use crate::graph_compiler::passes::canonicalize_dots::{CanonicalizeDots, DotLayouts};
use crate::graph_compiler::passes::chunked_cross_entropy::ChunkedCrossEntropy;
use crate::graph_compiler::passes::cse::Cse;
use crate::graph_compiler::passes::diamonds::{Diamonds, NormalizationRows};
use crate::graph_compiler::passes::dot_strength::DotStrength;
use crate::graph_compiler::passes::fusion::{Fuses, Fusion};
use crate::graph_compiler::passes::gather_rows::{GatherRows, GathersRows};
use crate::graph_compiler::passes::horizontal::{HorizontalFusion, HorizontallyFuses};
use crate::graph_compiler::passes::linear_cross_entropy::LinearCrossEntropy;
use crate::graph_compiler::passes::linear_reordering::LinearReordering;
use crate::graph_compiler::passes::merge_dots::{MergeDots, MergeDotsBackward, Target};
use crate::graph_compiler::passes::neural_engine::{NeuralEngine, Offloads};
use crate::graph_compiler::passes::place_concats::{Concats, PlaceConcats, Rechecks};
use crate::graph_compiler::passes::place_views::{PlaceViews, StridedOperands};
use crate::graph_compiler::passes::preserve_precision::PreservePrecision;
use crate::graph_compiler::passes::row_picks::{PicksRows, RowPicks};
use crate::graph_compiler::passes::simplify::Simplify;
use crate::graph_compiler::passes::split_k::SplitK;
use crate::graph_compiler::passes::swap_pairs::SwapPairs as SwapPairsPass;
use crate::graph_compiler::passes::swap_pairs::SwapPairs;
use crate::graph_compiler::passes::take_along_axis::TakeAlongAxis;
use crate::graph_compiler::passes::unsupported::{Supports, Unsupported};
use crate::graph_compiler::passes::updates::{Merges, Updates};

pub(crate) fn passes<'a, D>(
    config: &CompilerConfig,
    reads: fn(&Graph, &Node) -> bool,
    columns: usize,
    row_tile: usize,
) -> Vec<Pass<DeviceModule<'a, D>>>
where
    D: Device
        + DotLayouts
        + Fuses
        + GathersRows
        + HorizontallyFuses
        + Merges
        + NormalizationRows
        + Offloads
        + PicksRows
        + StridedOperands
        + Supports
        + IdentityPass<SplitK>
        + IdentityPass<SwapPairsPass>,
    DeviceModule<'a, D>: Attentions + AttentionBackwards + Lone + Rechecks,
{
    let fuse = config.fuse;
    let target = Target {
        reads,
        views: true,
        lanes: 1,
        columns,
    };

    let mut passes: Vec<Pass<DeviceModule<'a, D>>> = Vec::new();

    if config.preserve_precision {
        passes.push(Box::new(PreservePrecision));
    }

    passes.push(Box::new(Cse));
    passes.push(Box::new(Simplify { matched: false }));
    passes.push(Box::new(Unsupported::of::<D>()));
    passes.push(Box::new(RowPicks));
    passes.push(Box::new(TakeAlongAxis));
    passes.push(Box::new(GatherRows));

    if fuse && config.fused_linear_cross_entropy {
        passes.push(Box::new(ChunkedCrossEntropy));
    }

    if fuse && config.contraction_epilogues && config.merge_dots {
        passes.push(Box::new(MergeDotsBackward));
    }

    if fuse && config.merge_dots {
        passes.push(Box::new(MergeDots { target }));
    }

    if fuse && config.flash_attention {
        passes.push(Box::new(FlashAttention));
        passes.push(Box::new(FlashAttentionBackward));
    }

    if fuse && config.fused_linear_cross_entropy {
        passes.push(Box::new(LinearCrossEntropy));
    }

    passes.push(Box::new(Simplify { matched: true }));
    passes.push(Box::new(SwapPairs));
    passes.push(Box::new(DotStrength));

    if config.neural_engine {
        passes.push(Box::new(NeuralEngine));
    }

    if config.linear_reordering {
        passes.push(Box::new(LinearReordering {
            tile: Some(row_tile),
        }));
    }

    if config.split_k {
        passes.push(Box::new(SplitK));
    }

    passes.push(Box::new(CanonicalizeDots::of::<D>()));

    if fuse {
        passes.push(Box::new(Updates::of::<D>()));
    }

    if fuse && config.normalization_diamonds {
        passes.push(Box::new(Diamonds::of::<D>()));
    }

    if fuse {
        passes.push(Box::new(PlaceConcats));
        passes.push(Box::new(Fusion));
    }

    passes.push(Box::new(PlaceViews::of::<D>()));
    passes.push(Box::new(Alone));
    passes.push(Box::new(Concats));

    if fuse && config.horizontal_fusion {
        passes.push(Box::new(HorizontalFusion::of::<D>()));
    }

    passes
}
