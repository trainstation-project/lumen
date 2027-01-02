use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use super::{Tensors, unsupported};
use crate::autotune::{KernelStep, Timer};
use crate::codegen::devices::triton::Kernel;
use crate::codegen::elementwise::triton::copy;
use crate::codegen::kernel::Runner;
use crate::graph::{Primitive, TensorType};
use crate::plan::run::Buffers;
use crate::plan::{Buffer, Step, StepBase};
use crate::{DType, Device, Tensor, TensorOptions};

#[derive(Debug, Clone)]
pub struct TritonStep {
    base: StepBase,
    pub(crate) code: Option<Kernel>,
    pub(crate) kernel: Arc<dyn Runner<TritonStep, Tensors>>,
}

impl TritonStep {
    pub(crate) fn new(
        base: StepBase,
        code: Option<Kernel>,
        kernel: Arc<dyn Runner<TritonStep, Tensors>>,
    ) -> Self {
        TritonStep { base, code, kernel }
    }
}

impl Deref for TritonStep {
    type Target = StepBase;

    fn deref(&self) -> &StepBase {
        &self.base
    }
}

impl DerefMut for TritonStep {
    fn deref_mut(&mut self) -> &mut StepBase {
        &mut self.base
    }
}

pub(crate) fn traced(
    step: &StepBase,
    out: &Tensor,
    run: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    #[cfg(lumen_cuda_linked)]
    let run = || crate::runtime::kernel::cuda::driver::counted(step, run);

    #[cfg(lumen_cupti_linked)]
    let run = || {
        crate::profiler::next_launch(step.label, || step.io_types());
        crate::profiler::cupti::correlated(out.device(), run)
    };

    let _ = (step, out);
    run()
}

impl Step for TritonStep {
    fn run(&self, buffers: &Buffers) -> Result<(), String> {
        let tensors = buffers.tensors(self);
        traced(self, &tensors.1, || {
            self.kernel.run(self, self.tuned.as_ref(), &tensors)
        })
    }

    fn reads_strided(&self, k: usize, shape: &[usize], _: &[usize]) -> bool {
        self.inputs[k].1.shape == shape
            && matches!(
                self.primitive,
                Primitive::DotGeneral { .. }
                    | Primitive::Fusion { .. }
                    | Primitive::Cumsum { .. }
                    | Primitive::LinearCrossEntropy
            )
    }

    fn writes_strided(&self, k: usize, shape: &[usize], _: &[usize]) -> bool {
        use crate::codegen::devices::triton::Template;

        let out = match k {
            0 => &self.output,
            k => &self.extra_outputs[k - 1],
        };

        let Some(kernel) = self.code.as_ref() else {
            return false;
        };

        self.output_views[k].is_none()
            && out.1.shape == shape
            && matches!(
                kernel.template,
                Some(Template::Elementwise | Template::Horizontal)
            )
            && !matches!(
                &self.primitive,
                Primitive::Fusion { body, .. }
                    if crate::codegen::horizontal::triton::concat_segments(body).is_some()
            )
    }

    fn check(steps: &[Self], device: Device) -> Result<(), String> {
        match unsupported(steps, device, |d| matches!(d, Device::Cuda(_)), "CUDA") {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn into_base(self) -> StepBase {
        self.base
    }
}

impl KernelStep for TritonStep {
    type Buffers = Tensors;

    fn kernel(&self) -> &dyn Runner<TritonStep, Tensors> {
        self.kernel.as_ref()
    }
}

pub(crate) struct Collective;

impl crate::codegen::kernel::Kernel for Collective {
    type Step = TritonStep;
    type Buffers = Tensors;
    type Config = ();

    fn run(
        &self,
        step: &TritonStep,
        _: Option<&()>,
        (inputs, out, _, _): &Tensors,
    ) -> Result<(), String> {
        #[cfg(lumen_cuda_linked)]
        return crate::distributed::nccl::run(&step.primitive, inputs, out);

        #[cfg(not(lumen_cuda_linked))]
        {
            let _ = (inputs, out);
            Err(format!("{}: has no Triton kernel on CUDA yet", step.label))
        }
    }
}

pub(crate) struct Wait;

impl crate::codegen::kernel::Kernel for Wait {
    type Step = TritonStep;
    type Buffers = Tensors;
    type Config = ();

    fn run(
        &self,
        step: &TritonStep,
        _: Option<&()>,
        (inputs, out, _, _): &Tensors,
    ) -> Result<(), String> {
        match step.primitive {
            Primitive::DeviceWait => {
                #[cfg(lumen_cuda_linked)]
                crate::distributed::nccl::device_wait(&inputs[0])?;
            }
            _ => crate::runtime::stream::stream_for(out.device())?.synchronize(),
        }

        match out.data_ptr() == inputs[0].data_ptr() {
            true => Ok(()),
            false => copy(out, &inputs[0]),
        }
    }
}

pub(crate) struct Unsupported;

impl crate::codegen::kernel::Kernel for Unsupported {
    type Step = TritonStep;
    type Buffers = Tensors;
    type Config = ();

    fn run(&self, step: &TritonStep, _: Option<&()>, _: &Tensors) -> Result<(), String> {
        Err(format!("{}: has no Triton kernel on CUDA yet", step.label))
    }
}

pub(crate) fn layouts<'a>(tensors: impl IntoIterator<Item = &'a Tensor>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();

    for t in tensors {
        (t.dtype(), t.shape(), t.strides()).hash(&mut hasher);
    }

    hasher.finish()
}

pub(crate) struct TritonTimer {
    pub(crate) device: Device,
}

impl Timer for TritonTimer {
    type Step = TritonStep;
    type Buffers = Tensors;

    fn device(&self) -> Device {
        self.device
    }

    fn buffers(&self, step: &TritonStep) -> Result<Option<Self::Buffers>, String> {
        let zeros = |ty: &TensorType, device| {
            Tensor::zeros(
                &ty.shape,
                TensorOptions::new().dtype(ty.dtype).device(device),
            )
        };

        let inputs: Vec<Tensor> = step
            .inputs
            .iter()
            .map(|(b, ty)| match b {
                Buffer::Scalar(_) => zeros(ty, Device::Cpu(0)),
                _ => zeros(ty, self.device),
            })
            .collect();

        let out = match step.primitive {
            Primitive::DynamicUpdateSlice | Primitive::ScatterAdd { .. } => inputs[0].clone(),
            _ => zeros(&step.output.1, self.device),
        };

        let outs = step
            .extra_outputs
            .iter()
            .map(|(_, ty)| zeros(ty, self.device))
            .collect();

        // Allocated once so timed runs never call `cudaFree` between queue hold and release (deadlock).
        let scratch = step.scratch.map(|(_, bytes)| {
            Tensor::zeros(
                &[bytes],
                TensorOptions::new().dtype(DType::U8).device(self.device),
            )
        });

        Ok(Some((inputs, out, outs, scratch)))
    }

    fn run(&self, tensors: &Tensors, step: &TritonStep, _: usize) -> Result<(), String> {
        step.kernel.run(step, step.tuned.as_ref(), tensors)
    }
}
