pub(crate) use backward::MergeDotsBackward;
pub(crate) use forward::{Blocks, MergeDots, Packs, Target};

#[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
mod backward;
mod forward;

#[cfg(all(test, lumen_mps_linked))]
pub(crate) use forward::merge_dots;
