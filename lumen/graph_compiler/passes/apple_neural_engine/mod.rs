#[cfg(lumen_mps_linked)]
pub(crate) mod mil;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
#[cfg(lumen_mps_linked)]
pub(crate) mod proto;

#[cfg(lumen_mps_linked)]
pub(crate) use mps::NeuralEngine;
