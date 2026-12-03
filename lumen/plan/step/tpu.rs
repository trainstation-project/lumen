//! Running plan steps on TPU: each step's kernel (`codegen::kernel`), which codegen picked: its Pallas kernel,
//! generated when its plan compiles, lowered once per device and launched into the device's batch.

use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use super::unsupported;
use crate::Device;
use crate::codegen::devices::tpu::Kernel;
use crate::codegen::kernel::Runner;
use crate::graph::Primitive;
use crate::plan::run::Buffers;
use crate::plan::{Buffer, Step, StepBase};

/// The raw buffers a TPU step runs on: its TPU, its inputs (then its further outputs) and its output; and the
/// buffer whose first block its kernel starts for the next step's (`Kernel::carry_out`).
pub(crate) struct Pointers {
    pub(crate) index: usize,
    pub(crate) inputs: Vec<*const u8>,
    pub(crate) output: *mut u8,
    pub(crate) prefetch: Option<*const u8>,
}

/// A step on a TPU: the step, the kernel it runs, and the Pallas kernel codegen generated for it.
#[derive(Debug, Clone)]
pub struct TpuStep {
    base: StepBase,
    /// The Pallas kernel codegen generated for the step; none when it has nothing to launch, or is a gather only
    /// the SparseCore may take.
    pub(crate) code: Option<Kernel>,
    /// The kernel the step runs.
    pub(crate) kernel: Arc<dyn Runner<TpuStep, Pointers>>,
}

impl TpuStep {
    /// `base`, running `kernel`, with the Pallas kernel `code` codegen generated for it.
    pub(crate) fn new(
        base: StepBase,
        code: Option<Kernel>,
        kernel: Arc<dyn Runner<TpuStep, Pointers>>,
    ) -> Self {
        TpuStep { base, code, kernel }
    }
}

impl Deref for TpuStep {
    type Target = StepBase;

    /// The step's primitive and buffers.
    fn deref(&self) -> &StepBase {
        &self.base
    }
}

impl DerefMut for TpuStep {
    /// The step's primitive and buffers.
    fn deref_mut(&mut self) -> &mut StepBase {
        &mut self.base
    }
}

impl Step for TpuStep {
    /// Runs the step's kernel on its TPU's buffers, launched into the device's batch; profiled, its kernel is timed
    /// under the step's label with its types.
    fn run(&self, buffers: &Buffers) -> Result<(), String> {
        let Device::Tpu(index) = buffers.device else {
            unreachable!("a TPU plan runs on a TPU")
        };

        // A view's kernel reads its whole buffer from the start, at the slice its spec holds.
        let inputs = self
            .inputs
            .iter()
            .chain(&self.extra_outputs)
            .map(|s| buffers.pointer(s).cast_const())
            .collect();

        let prefetch = self
            .code
            .as_ref()
            .and_then(|k| k.carry_out.as_ref())
            .map(|(_, at)| buffers.pointer(at).cast_const());

        let pointers = Pointers {
            index,
            inputs,
            output: buffers.pointer(&self.output),
            prefetch,
        };

        crate::profiler::next_launch(self.label, || self.io_types());
        let ran = self.kernel.run(self, self.tuned.as_ref(), &pointers);

        // A step that launched nothing leaves no label for the next step's kernel.
        crate::profiler::clear_next_launch();
        ran
    }

    /// Errors unless `device` is a TPU, no step reads runtime scalars, and only matmuls (`place_views`) read an
    /// operand through a view.
    fn check(steps: &[Self], device: Device) -> Result<(), String> {
        let runs = |d| matches!(d, Device::Tpu(_));

        if let Some(e) = unsupported(steps, device, runs, "a TPU") {
            return Err(e);
        }

        let gemm = |s: &Self| match &s.primitive {
            Primitive::DotGeneral { .. } => true,
            Primitive::Fusion { name, .. } => name == "dot_general",
            _ => false,
        };

        if let Some(step) = steps
            .iter()
            .find(|s| !gemm(s) && s.views.iter().any(Option::is_some))
        {
            return Err(format!(
                "{}: operands read as views run on TPU only in a matmul",
                step.label
            ));
        }

        let scalar = steps.iter().find(|s| {
            !matches!(s.primitive, Primitive::CustomCall { .. })
                && s.inputs.iter().any(|(b, _)| matches!(b, Buffer::Scalar(_)))
        });

        match scalar {
            Some(step) => Err(format!(
                "{}: runtime scalars do not run on TPU yet",
                step.label
            )),
            None => Ok(()),
        }
    }

    /// Runs `run` in a batch on the TPU, then the batch's launches as one program.
    fn batched(device: Device, run: &mut dyn FnMut() -> Result<(), String>) -> Result<(), String> {
        let Device::Tpu(index) = device else {
            unreachable!("a TPU plan runs on a TPU")
        };

        let batch = crate::runtime::stream::tpu::Batch::new(index);
        run()?;
        batch.run()
    }

    /// The step without its kernel.
    fn into_base(self) -> StepBase {
        self.base
    }
}
