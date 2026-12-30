pub(crate) mod cuda;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
pub(crate) mod triton;

pub(crate) const REDUCTION: &str = "reduction";
