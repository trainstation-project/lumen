//! Running plan steps on TPU: each step's kernel (`codegen::kernel`), which codegen picked: its Pallas kernel,
//! generated when its plan compiles, lowered once per device and launched into the device's batch.

use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use super::unsupported;
use crate::allocator::tpu::buffer::Buffer as TpuBuffer;
use crate::codegen::devices::tpu::Kernel;
use crate::codegen::kernel::Runner;
use crate::graph::Primitive;
use crate::plan::Replay;
use crate::plan::run::Buffers;
use crate::plan::{Buffer, Step, StepBase};
use crate::runtime::kernel::tpu::Assembled;
use crate::runtime::stream::tpu::Batch;
use crate::{Device, Tensor};

/// The raw buffers a TPU step runs on: its TPU, its inputs (then its further outputs) and its output; and the
/// buffer whose first block its kernel starts for the next step's (`Kernel::carry_out`).
pub(crate) struct Pointers {
    pub(crate) index: usize,
    pub(crate) inputs: Vec<*const u8>,
    pub(crate) output: *mut u8,
    pub(crate) prefetch: Option<*const u8>,
}

/// How a plan's tensors lie in TPU buffers: for each, its buffer (its position among theirs) and its byte offset
/// there (`None` when empty), and each buffer's rows.
#[derive(PartialEq)]
struct Layout {
    at: Vec<Option<(usize, usize)>>,
    rows: Vec<usize>,
}

/// The layout of `tensors` on TPU `index`, and their buffers.
fn laid_out(index: usize, tensors: &[&Tensor]) -> Result<(Layout, Vec<Arc<TpuBuffer>>), String> {
    let allocator = crate::device::tpu::Tpu::allocator_of(index);
    let mut buffers: Vec<Arc<TpuBuffer>> = Vec::new();
    let mut at = Vec::with_capacity(tensors.len());

    for t in tensors {
        if t.data_ptr().is_null() {
            at.push(None);
            continue;
        }

        let (buffer, offset) = allocator.find(t.data_ptr())?;

        let b = match buffers.iter().position(|b| Arc::ptr_eq(b, &buffer)) {
            Some(b) => b,
            None => {
                buffers.push(buffer);
                buffers.len() - 1
            }
        };

        at.push(Some((b, offset)));
    }

    let rows = buffers.iter().map(|b| b.rows()).collect();
    Ok((Layout { at, rows }, buffers))
}

/// Where a recorded program's buffer comes from: one of the plan's tensors' (its position among theirs), or one of
/// its own.
enum Slot {
    Tensor(usize),
    Own(Arc<TpuBuffer>),
}

/// A plan's last run on a TPU: how its tensors lay, and the program it ran, each of whose buffers is a slot.
struct Recorded {
    layout: Layout,
    program: Assembled,
    slots: Vec<Slot>,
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

    /// Runs `run` in a batch on the TPU, then the batch's launches as one program. With `replay`, a plan whose
    /// tensors lie in their buffers as on its last run runs the program it ran then, on their buffers now, without
    /// launching a step; else it records the program it runs, when that is one.
    fn batched(
        device: Device,
        replay: Option<(&Replay, &[&Tensor])>,
        run: &mut dyn FnMut() -> Result<(), String>,
    ) -> Result<(), String> {
        let Device::Tpu(index) = device else {
            unreachable!("a TPU plan runs on a TPU")
        };

        // A profiled run launches its steps, which the profiler times.
        let Some((record, tensors)) = replay.filter(|_| !crate::profiler::is_enabled()) else {
            let batch = Batch::new(index);
            run()?;
            return batch.run().map(drop);
        };

        let (layout, buffers) = laid_out(index, tensors)?;
        let mut held = record.lock();

        if let Some(last) = held.as_ref().and_then(|r| r.downcast_ref::<Recorded>())
            && last.layout == layout
        {
            let now: Vec<&Arc<TpuBuffer>> = last
                .slots
                .iter()
                .map(|slot| match slot {
                    Slot::Tensor(t) => &buffers[*t],
                    Slot::Own(b) => b,
                })
                .collect();

            return last.program.execute(index, &now);
        }

        let batch = Batch::new(index);
        run()?;

        *held = batch.run()?.map(|mut program| {
            let slots = std::mem::take(&mut program.buffers)
                .into_iter()
                .map(|b| match buffers.iter().position(|t| Arc::ptr_eq(t, &b)) {
                    Some(t) => Slot::Tensor(t),
                    None => Slot::Own(b),
                })
                .collect();

            Box::new(Recorded {
                layout,
                program,
                slots,
            }) as Box<dyn std::any::Any + Send>
        });

        Ok(())
    }

    /// The step without its kernel.
    fn into_base(self) -> StepBase {
        self.base
    }
}
