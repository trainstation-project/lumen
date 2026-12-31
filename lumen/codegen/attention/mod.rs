#[cfg_attr(not(lumen_cuda_linked), allow(dead_code))]
pub(crate) mod cuda;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
pub(crate) mod tpu;
pub(crate) mod triton;

use crate::DType;
use crate::graph::Graph;
use crate::graph_compiler::passes::attention_backward::Backward;
use crate::graph_compiler::passes::attention_forward::{Attention, Dropout, Score, Strides};

pub(crate) trait AttentionCodegen {
    type Code;
    fn forward(body: &Graph, a: &Attention, strides: &Strides) -> Result<Self::Code, String>;
    fn backward(body: &Graph, b: &Backward, strides: &Strides) -> Result<Self::Code, String>;
    fn score(scores: &[Score]) -> String;
    fn dropout(d: &Dropout, dtype: DType, sq: usize, sk: usize) -> Result<String, String>;
}
