#[cfg_attr(not(lumen_cuda_linked), allow(dead_code))]
pub(crate) mod cuda;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
pub(crate) mod tpu;
pub(crate) mod triton;

use crate::graph::{Graph, Node};

pub(crate) trait GemmCodegen {
    type Code;
    type Options: ?Sized;
    fn gemm(
        body: &Graph,
        dot: &Node,
        by_value: &[bool],
        options: &Self::Options,
    ) -> Result<Self::Code, String>;
}
