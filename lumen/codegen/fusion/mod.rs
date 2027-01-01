pub(crate) mod cuda;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
pub(crate) mod triton;

pub(crate) const DOT_ROW: &str = "dot_row";
pub(crate) const ROW: &str = "row";
pub(crate) const DOT_GENERAL: &str = "dot_general";
pub(crate) const ELEMENTWISE: &str = "elementwise";
pub(crate) const HORIZONTAL: &str = "horizontal";
pub(crate) const COMBINE: &str = "combine";
pub(crate) const REDUCTION: &str = "reduction";
pub(crate) const CONCATENATE: &str = "concatenate";
