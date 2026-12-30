#[cfg(lumen_cuda_linked)]
pub(crate) mod cuda;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
#[cfg(lumen_tpu_linked)]
pub(crate) mod tpu;
pub(crate) mod triton;

use crate::Tensor;

#[allow(dead_code)]
pub enum Output<'a> {
    Product(&'a Tensor),
    Epilogue {
        code: &'a (String, String),
        dtype: crate::DType,
        inputs: &'a [Tensor],
        outputs: &'a [Tensor],
    },
}

#[allow(dead_code)]
pub(crate) trait Launch {
    type Args<'a>;
    fn launch(args: Self::Args<'_>) -> Result<(), String>;
}
