pub(crate) mod cuda;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
#[cfg_attr(not(lumen_tpu_linked), allow(dead_code))]
pub(crate) mod tpu;
pub(crate) mod triton;
#[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
pub(crate) mod wide;

use crate::graph::Graph;

pub(crate) trait RowCodegen {
    type Code;
    type Options: ?Sized;

    fn row(body: &Graph, by_value: &[bool], options: &Self::Options) -> Result<Self::Code, String>;
}
