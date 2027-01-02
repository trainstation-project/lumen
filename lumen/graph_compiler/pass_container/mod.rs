mod cpu;
mod cuda;
#[cfg(lumen_mps_linked)]
mod mps;
mod tpu;
mod triton;

use crate::graph::Graph;
use crate::graph_compiler::CompilerConfig;
use crate::graph_compiler::device::{Device, DeviceModule};
use crate::graph_compiler::passes::alone::{Alone, Lone};
use crate::graph_compiler::passes::attention_backward::{
    AttentionBackwards, FlashAttentionBackward,
};
use crate::graph_compiler::passes::attention_forward::{Attentions, FlashAttention};
use crate::graph_compiler::passes::attention_layouts::{AttentionLayouts, TiledAttentions};
use crate::graph_compiler::passes::canonicalize_dots::{CanonicalizeDots, DotLayouts};
use crate::graph_compiler::passes::chunked_cross_entropy::ChunkedCrossEntropy;
use crate::graph_compiler::passes::concats::{Concats, Rechecks};
use crate::graph_compiler::passes::cse::Cse;
use crate::graph_compiler::passes::diamonds::{Diamonds, NormalizationRows};
use crate::graph_compiler::passes::dot_rows::{DotRows, FullRows};
use crate::graph_compiler::passes::dot_strength::DotStrength;
use crate::graph_compiler::passes::fold_dot_reshapes::FoldDotReshapes;
use crate::graph_compiler::passes::fsdp::Fsdp;
use crate::graph_compiler::passes::fuse_dots::{FuseDots, FusesDots};
use crate::graph_compiler::passes::fusion::{Fuses, Fusion};
use crate::graph_compiler::passes::gather_rows::GatherRows;
use crate::graph_compiler::passes::horizontal::{HorizontalFusion, HorizontallyFuses};
use crate::graph_compiler::passes::layout_assignment::{Forms, LayoutAssignment};
use crate::graph_compiler::passes::linear_cross_entropy::LinearCrossEntropy;
use crate::graph_compiler::passes::linear_reordering::LinearReordering;
use crate::graph_compiler::passes::merge_dots_backward::MergeDotsBackward;
use crate::graph_compiler::passes::merge_dots_forward::{MergeDots, Target};
use crate::graph_compiler::passes::neural_engine::{NeuralEngine, Offloads};
use crate::graph_compiler::passes::place_concats::PlaceConcats;
use crate::graph_compiler::passes::place_views::{PlaceViews, StridedOperands};
use crate::graph_compiler::passes::preserve_precision::PreservePrecision;
use crate::graph_compiler::passes::row_picks::RowPicks;
use crate::graph_compiler::passes::simplify::Simplify;
use crate::graph_compiler::passes::sink_reshapes::{SinkReshapes, Sinks};
use crate::graph_compiler::passes::split_k::SplitK;
use crate::graph_compiler::passes::swap_pairs::SwapPairs;
use crate::graph_compiler::passes::take_along_axis::TakeAlongAxis;
use crate::graph_compiler::passes::unsupported::{Supports, Unsupported};
use crate::graph_compiler::passes::updates::{Merges, Updates};
use crate::graph_compiler::passes::{CompilerPass, IdentityPass, Module};
use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) type Pass<M> = Box<dyn CompilerPass<M>>;

pub(crate) fn passes<'a, D>(
    config: &CompilerConfig,
    target: Target,
    row_tile: usize,
    late_merge: bool,
    always_fuse: bool,
) -> Vec<Pass<DeviceModule<'a, D>>>
where
    D: Device
        + DotLayouts
        + Forms
        + FullRows
        + Fuses
        + FusesDots
        + HorizontallyFuses
        + Merges
        + NormalizationRows
        + Offloads
        + Sinks
        + StridedOperands
        + Supports
        + TiledAttentions
        + IdentityPass<FoldDotReshapes>
        + IdentityPass<GatherRows>
        + IdentityPass<RowPicks>
        + IdentityPass<SplitK>
        + IdentityPass<SwapPairs>
        + IdentityPass<TakeAlongAxis>,
    DeviceModule<'a, D>: Attentions + AttentionBackwards + Lone + Rechecks,
{
    let fuse = config.fuse;
    let mut target = Some(target);
    let mut passes: Vec<Pass<DeviceModule<'a, D>>> = Vec::new();

    if config.preserve_precision {
        passes.push(Box::new(PreservePrecision));
    }

    passes.push(Box::new(Cse));
    passes.push(Box::new(Fsdp {
        first_bucket_bytes: config.first_bucket_bytes,
        max_bucket_bytes: config.max_bucket_bytes,
    }));
    passes.push(Box::new(Simplify { matched: false }));
    passes.push(Box::new(Unsupported::of::<D>()));
    passes.push(Box::new(RowPicks));
    passes.push(Box::new(TakeAlongAxis));

    if fuse && config.fused_linear_cross_entropy {
        passes.push(Box::new(ChunkedCrossEntropy));
    }

    if fuse && config.contraction_epilogues && config.merge_dots {
        passes.push(Box::new(MergeDotsBackward));
    }

    if fuse && config.merge_dots && !late_merge {
        passes.push(Box::new(MergeDots {
            target: target.take().expect("one merge target"),
        }));
    }

    if fuse && config.flash_attention {
        passes.push(Box::new(FlashAttention));
        passes.push(Box::new(FlashAttentionBackward));
        passes.push(Box::new(AttentionLayouts));
    }

    if fuse && config.fused_linear_cross_entropy {
        passes.push(Box::new(LinearCrossEntropy));
    }

    passes.push(Box::new(FoldDotReshapes));
    passes.push(Box::new(Simplify { matched: true }));
    passes.push(Box::new(SwapPairs));
    passes.push(Box::new(SinkReshapes));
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

    if fuse && config.merge_dots && late_merge {
        passes.push(Box::new(MergeDots {
            target: target.take().expect("one merge target"),
        }));
    }

    passes.push(Box::new(CanonicalizeDots::of::<D>()));

    if fuse {
        passes.push(Box::new(Updates::of::<D>()));
    }

    if fuse && config.normalization_diamonds {
        passes.push(Box::new(Diamonds::of::<D>()));
        passes.push(Box::new(GatherRows));
    }

    if fuse {
        passes.push(Box::new(FuseDots));
        passes.push(Box::new(PlaceConcats));
    }

    if fuse || always_fuse {
        passes.push(Box::new(Fusion));
    }

    if fuse && config.contraction_epilogues {
        passes.push(Box::new(DotRows));
    }

    passes.push(Box::new(LayoutAssignment::of::<D>()));
    passes.push(Box::new(PlaceViews::of::<D>()));
    passes.push(Box::new(Alone));
    passes.push(Box::new(Concats));

    if fuse && config.horizontal_fusion {
        passes.push(Box::new(HorizontalFusion::of::<D>()));
    }

    passes
}

pub(crate) trait Passes: Device {
    fn passes<'a>(config: &CompilerConfig) -> Vec<Pass<DeviceModule<'a, Self>>>;

    fn run(module: &mut DeviceModule<'_, Self>) -> Result<(), String> {
        let name = Self::NAME;

        let dump = module.config().dump_to().map(str::to_owned).map(|dir| {
            let id = DUMPED.fetch_add(1, Ordering::Relaxed);

            move |step: usize, pass: &str, graph: &Graph| {
                let file = format!("{dir}/{id:04}.{name}.{step:02}.{pass}.txt");

                std::fs::create_dir_all(&dir)
                    .and_then(|()| std::fs::write(&file, graph.to_string()))
                    .map_err(|e| format!("dumping {file}: {e}"))
            }
        });

        if let Some(dump) = &dump {
            dump(0, "input", module.graph())?;
        }

        let passes = Self::passes(module.config());

        for (step, mut pass) in passes.into_iter().enumerate() {
            let range = format!("{name}::{}", pass.name());
            let _range = crate::profiler::record_function(range);
            pass.apply(module)?;

            if let Some(dump) = &dump {
                dump(step + 1, pass.name(), module.graph())?;
            }
        }

        Ok(())
    }
}

/// Counter numbering runs so each run's dump files are distinct
static DUMPED: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn rewritten<D, P>(graph: &Graph, mut pass: P) -> Graph
where
    P: for<'a> CompilerPass<DeviceModule<'a, D>>,
{
    let options = crate::graph_compiler::Options::default();

    let mut module = DeviceModule::<D>::new(graph, &options);

    pass.apply(&mut module).expect("a rewritten graph");
    module.graph
}
