pub(crate) mod cuda;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
pub(crate) mod tpu;
pub(crate) mod triton;

use crate::graph::{Graph, Node};

pub(crate) trait ReductionCodegen {
    type Code;
    fn reduction(body: &Graph, by_value: &[bool], root: &Node) -> Result<Self::Code, String>;
}
