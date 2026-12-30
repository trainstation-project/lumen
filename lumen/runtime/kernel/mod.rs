//! Launching compiled kernels: each backend hands one kernel, its buffers and arguments to its queue, without
//! waiting for it. Metal records it into the open command buffer, a TPU batches it into the program it runs on
//! flush, CUDA enqueues it on lumen's stream, and Triton launches its compiled kernels as CUDA's.

#[cfg(lumen_cuda_linked)]
pub(crate) mod cuda;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
#[cfg(lumen_tpu_linked)]
pub(crate) mod tpu;
pub(crate) mod triton;

use crate::Tensor;

/// What a CUDA GEMM writes: its product, or the outputs of the epilogue fused after it.
#[allow(dead_code)]
pub enum Output<'a> {
    /// The product, into this (m, n) or batched (l, m, n) tensor.
    Product(&'a Tensor),
    /// The outputs of a GEMM fusion: its generated epilogue (`codegen::dot_general::cuda`), as its module's name
    /// and source, computes them from the product, rounded to `dtype`, reading the fusion's `inputs` and writing
    /// its `outputs`.
    Epilogue {
        code: &'a (String, String),
        dtype: crate::DType,
        inputs: &'a [Tensor],
        outputs: &'a [Tensor],
    },
}

/// A backend's kernel launcher.
#[cfg_attr(
    not(any(lumen_mps_linked, lumen_tpu_linked, lumen_cuda_linked)),
    allow(dead_code)
)]
pub(crate) trait Launch {
    /// One launch: the compiled kernel and what it runs on, in the device's form.
    type Args<'a>;
    /// Queues the kernel in `args` on the device.
    fn launch(args: Self::Args<'_>) -> Result<(), String>;
}
