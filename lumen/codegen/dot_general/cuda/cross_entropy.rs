use crate::DType;
use crate::codegen::dot_general::cuda::{CONFIGS, Config, TUNED_MACS, untuned};
use crate::codegen::kernel::Kernel;
use crate::graph::TensorType;
use crate::plan::CudaStep;
use crate::plan::step::Tensors;

const MIN_TILE_N: usize = 128;

pub(crate) fn supports(h: &TensorType, w: &TensorType, target: &TensorType) -> bool {
    matches!(h.dtype, DType::F16 | DType::BF16)
        && h.dtype == w.dtype
        && matches!(target.dtype, DType::I32 | DType::I64)
        && h.shape.len() == 2
        && w.shape.len() == 2
        && h.shape[1] == w.shape[1]
        && target.shape == [h.shape[0]]
        && h.shape[1] > 0
}

pub(crate) fn linear_cross_entropy_scratch(h: &TensorType, w: &TensorType) -> usize {
    let (b, v) = (h.shape[0], w.shape[0]);
    2 * b * v.div_ceil(MIN_TILE_N) * 4
}

pub(crate) fn lce_configs() -> Vec<Config> {
    CONFIGS
        .iter()
        .copied()
        .filter(|c| c.tile_m.is_multiple_of(32) && c.tile_n >= MIN_TILE_N)
        .collect()
}

pub(crate) fn untuned_lce(b: usize, v: usize, sms: usize) -> Config {
    untuned(1, b, v, sms)
}

pub(crate) struct LinearCrossEntropy;

impl Kernel for LinearCrossEntropy {
    type Step = CudaStep;
    type Buffers = Tensors;
    type Config = Config;

    fn configs(&self, step: &CudaStep) -> Vec<Config> {
        let (h, w) = (&step.inputs[0].1, &step.inputs[1].1);
        let macs = h.shape[0] * h.shape[1] * w.shape[0];

        match macs >= TUNED_MACS {
            true => lce_configs(),
            false => Vec::new(),
        }
    }

    fn accepts(&self, _: &CudaStep, config: &Config) -> bool {
        config.tile_m.is_multiple_of(32)
            && config.tile_n >= MIN_TILE_N
            && matches!(config.warps, 4 | 8)
    }

    fn run(
        &self,
        step: &CudaStep,
        config: Option<&Config>,
        (inputs, out, _, scratch): &Tensors,
    ) -> Result<(), String> {
        let [h, w, target] = inputs.as_slice() else {
            unreachable!("linear_cross_entropy reads h, w and the labels")
        };

        let (b, v) = (h.shape()[0], w.shape()[0]);

        if b == 0 || v == 0 {
            return Ok(());
        }

        if !out.is_contiguous() {
            return Err(format!(
                "{}: the combine writes a contiguous [2, b] result, got strides {:?}",
                step.label,
                out.strides()
            ));
        }

        let Some(scratch) = scratch else {
            return Err(format!(
                "{}: needs workspace scratch for its partials",
                step.label
            ));
        };

        let w_t = w.transpose(0, 1);

        crate::graph_compiler::python::cuda_linear_cross_entropy(
            h, &w_t, target, out, scratch, config,
        )
    }
}
