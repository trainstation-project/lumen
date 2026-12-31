use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use super::triton::traced;
use super::{Tensors, unsupported};
use crate::autotune::{KernelStep, Timer};
use crate::codegen::kernel::Runner;
use crate::plan::run::Buffers;
use crate::plan::{Step, StepBase};
use crate::{Device, Tensor, TensorOptions};

#[derive(Debug, Clone)]
pub struct CudaStep {
    pub base: StepBase,
    pub(crate) kernel: Arc<dyn Runner<CudaStep, Tensors>>,
}

impl Deref for CudaStep {
    type Target = StepBase;

    fn deref(&self) -> &StepBase {
        &self.base
    }
}

impl DerefMut for CudaStep {
    fn deref_mut(&mut self) -> &mut StepBase {
        &mut self.base
    }
}

impl Step for CudaStep {
    fn run(&self, buffers: &Buffers) -> Result<(), String> {
        let tensors = buffers.tensors(self);
        traced(self, &tensors.1, || {
            self.kernel.run(self, self.tuned.as_ref(), &tensors)
        })
    }

    fn check(steps: &[Self], device: Device) -> Result<(), String> {
        let runs = |d| matches!(d, Device::Cuda(_));

        match unsupported(steps, device, runs, "CUDA") {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn into_base(self) -> StepBase {
        self.base
    }
}

impl KernelStep for CudaStep {
    type Buffers = Tensors;

    fn kernel(&self) -> &dyn Runner<CudaStep, Tensors> {
        self.kernel.as_ref()
    }
}

pub(crate) struct CudaTimer {
    pub(crate) device: Device,
}

impl Timer for CudaTimer {
    type Step = CudaStep;
    type Buffers = Tensors;

    fn device(&self) -> Device {
        self.device
    }

    /// Floats get nonzero values so GPU clocks match real data; ints stay zeroed (may be indices).
    fn buffers(&self, step: &CudaStep) -> Result<Option<Self::Buffers>, String> {
        let options = |ty: &crate::graph::TensorType| {
            TensorOptions::new().dtype(ty.dtype).device(self.device)
        };
        let zeros = |ty: &crate::graph::TensorType| Tensor::zeros(&ty.shape, options(ty));

        let input = |ty: &crate::graph::TensorType| match ty.dtype.is_float() {
            true => Tensor::from_slice(&noise(ty.shape.iter().product()), options(ty))
                .reshape(&ty.shape),
            false => zeros(ty),
        };

        let inputs = step.inputs.iter().map(|(_, ty)| input(ty)).collect();
        let outs = step.extra_outputs.iter().map(|(_, ty)| zeros(ty)).collect();

        let scratch = step.scratch.map(|(_, bytes)| {
            Tensor::zeros(
                &[bytes],
                TensorOptions::new()
                    .dtype(crate::DType::U8)
                    .device(self.device),
            )
        });

        Ok(Some((inputs, zeros(&step.output.1), outs, scratch)))
    }

    fn run(&self, tensors: &Tensors, step: &CudaStep, _: usize) -> Result<(), String> {
        step.kernel.run(step, step.tuned.as_ref(), tensors)
    }
}

/// Deterministic pseudo-random values in [-1, 1) (high bits of a 64-bit LCG).
fn noise(n: usize) -> Vec<f32> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;

    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);

            (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}
