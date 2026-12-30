#[cfg_attr(not(lumen_cuda_linked), allow(dead_code))]
pub(crate) mod cuda;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
pub(crate) mod tpu;
pub(crate) mod triton;

use std::collections::HashMap;

use crate::graph::Graph;

pub(crate) trait ElementwiseCodegen {
    type Code;
    type Schedule;
    fn elementwise(
        body: &Graph,
        by_value: &[bool],
        views: &HashMap<usize, (usize, Vec<usize>)>,
        schedule: &Self::Schedule,
    ) -> Result<Self::Code, String>;
}
