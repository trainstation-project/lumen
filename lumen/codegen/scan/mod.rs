#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
pub(crate) mod triton;

use crate::DType;
use crate::graph::TensorType;

pub(crate) trait ScanCodegen {
    type Code;

    fn scan(
        x: &TensorType,
        axis: usize,
        reverse: bool,
        accum_dtype: DType,
    ) -> Result<Self::Code, String>;
}
