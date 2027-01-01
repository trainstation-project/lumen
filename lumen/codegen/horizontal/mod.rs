#[cfg_attr(not(lumen_cuda_linked), allow(dead_code))]
pub(crate) mod cuda;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
pub(crate) mod triton;
