use super::{CompilerConfig, Options};
use crate::graph::Graph;

pub(crate) mod alone;
#[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
pub(crate) mod attention_backward;
#[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
pub(crate) mod attention_forward;
pub(crate) mod attention_layouts;
pub(crate) mod canonicalize_dots;
#[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
pub(crate) mod chunked_cross_entropy;
pub(crate) mod concats;
#[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
pub(crate) mod cse;
pub(crate) mod diamonds;
pub(crate) mod dot_rows;
pub(crate) mod dot_strength;
pub(crate) mod fold_dot_reshapes;
pub(crate) mod fuse_dots;
pub(crate) mod fused_diamonds;
pub(crate) mod fusion;
pub(crate) mod gather_rows;
pub(crate) mod horizontal;
pub(crate) mod layout_assignment;
#[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
pub(crate) mod linear_cross_entropy;
pub(crate) mod linear_reordering;
#[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
pub(crate) mod merge_dots_backward;
pub(crate) mod merge_dots_forward;
pub(crate) mod names;
pub(crate) mod neural_engine;
pub(crate) mod place_concats;
pub(crate) mod place_views;
pub(crate) mod preserve_precision;
pub(crate) mod row_picks;
pub(crate) mod simplify;
pub(crate) mod sink_reshapes;
pub(crate) mod split_k;
pub(crate) mod swap_pairs;
#[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
pub(crate) mod take_along_axis;
pub(crate) mod unsupported;
pub(crate) mod updates;

pub(crate) trait Module {
    fn graph(&self) -> &Graph;
    fn graph_mut(&mut self) -> &mut Graph;
    fn options(&self) -> &Options;
    fn config(&self) -> &CompilerConfig;
}

pub(crate) trait CompilerPass<M> {
    fn name(&self) -> &'static str;
    fn apply(&mut self, module: &mut M) -> Result<(), String>;
}

pub(crate) trait IdentityPass<P> {
    fn rewrite(_: &mut Graph) {}
}
