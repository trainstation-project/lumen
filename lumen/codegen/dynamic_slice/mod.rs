#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
#[cfg(lumen_tpu_linked)]
pub(crate) mod tpu;
pub(crate) mod triton;

use crate::graph::{Graph, TensorType};

pub(crate) trait DynamicSliceCodegen {
    type Code;
    type Options: ?Sized;

    fn updates(body: &Graph, options: &Self::Options) -> Result<Self::Code, String>;

    fn update(
        operand: &TensorType,
        update: &TensorType,
        by_value: &[bool],
        options: &Self::Options,
    ) -> Result<Self::Code, String>;
}
