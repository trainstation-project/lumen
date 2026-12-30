pub(crate) mod alone;
#[cfg(lumen_mps_linked)]
pub(crate) mod apple_neural_engine;
#[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
pub(crate) mod attention;
#[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
pub(crate) mod chunked_cross_entropy;
#[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
pub(crate) mod cse;
pub(crate) mod diamonds;
pub(crate) mod dot;
pub(crate) mod elementwise;
pub(crate) mod fusion;
pub(crate) mod gather_rows;
pub(crate) mod horizontal;
pub(crate) mod layout_assignment;
#[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
pub(crate) mod linear_cross_entropy;
pub(crate) mod linear_reordering;
pub(crate) mod merge_dots;
pub(crate) mod multi_output;
pub(crate) mod place_concats;
pub(crate) mod place_views;
pub(crate) mod preserve_precision;
pub(crate) mod rms_norm;
pub(crate) mod row_picks;
pub(crate) mod simplify;
pub(crate) mod sink_reshapes;
pub(crate) mod swap_pairs;
#[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
pub(crate) mod take_along_axis;
pub(crate) mod unsupported;
pub(crate) mod updates;

use super::{CompilerConfig, Options};
use crate::graph::Graph;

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
