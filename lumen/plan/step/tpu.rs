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
use crate::runtime::kernel::tpu::{Assembled, Operand};
use crate::runtime::stream::tpu::Batch;
use crate::{Device, Tensor};

pub(crate) struct Pointers {
    pub(crate) index: usize,
    pub(crate) inputs: Vec<Operand>,
    pub(crate) output: Operand,
    pub(crate) prefetch: Option<Operand>,
}

#[derive(PartialEq)]
struct Layout {
    at: Vec<Option<(usize, usize)>>,
    rows: Vec<usize>,
}

fn laid_out(tensors: &[&Tensor]) -> (Layout, Vec<Arc<TpuBuffer>>) {
    let mut buffers: Vec<Arc<TpuBuffer>> = Vec::new();
    let mut at = Vec::with_capacity(tensors.len());

    for t in tensors {
        let Some((buffer, offset)) = crate::runtime::kernel::tpu::operand(t, 0) else {
            at.push(None);
            continue;
        };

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
    (Layout { at, rows }, buffers)
}

enum Slot {
    Tensor(usize),
    Own(Arc<TpuBuffer>),
}

struct Recorded {
    layout: Layout,
    program: Assembled,
    slots: Vec<Slot>,
}

#[derive(Debug, Clone)]
pub struct TpuStep {
    base: StepBase,
    pub(crate) code: Option<Kernel>,
    pub(crate) kernel: Arc<dyn Runner<TpuStep, Pointers>>,
}

impl TpuStep {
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

    fn deref(&self) -> &StepBase {
        &self.base
    }
}

impl DerefMut for TpuStep {
    fn deref_mut(&mut self) -> &mut StepBase {
        &mut self.base
    }
}

impl Step for TpuStep {
    fn run(&self, buffers: &Buffers) -> Result<(), String> {
        let Device::Tpu(index) = buffers.device else {
            unreachable!("a TPU plan runs on a TPU")
        };

        // A view's kernel reads its whole buffer from the start, at the slice its spec holds.
        let inputs = self
            .inputs
            .iter()
            .chain(&self.extra_outputs)
            .map(|s| buffers.operand(s))
            .collect();

        let prefetch = self
            .code
            .as_ref()
            .and_then(|k| k.carry_out.as_ref())
            .map(|(_, at)| buffers.operand(at));

        let pointers = Pointers {
            index,
            inputs,
            output: buffers.operand(&self.output),
            prefetch,
        };

        crate::profiler::next_launch(self.label, || self.io_types());
        let ran = self.kernel.run(self, self.tuned.as_ref(), &pointers);

        // A step that launched nothing leaves no label for the next step's kernel.
        crate::profiler::clear_next_launch();
        ran
    }

    fn check(steps: &[Self], device: Device) -> Result<(), String> {
        let runs = |d| matches!(d, Device::Tpu(_));

        if let Some(e) = unsupported(steps, device, runs, "a TPU") {
            return Err(e);
        }

        let gemm = |s: &Self| match &s.primitive {
            Primitive::DotGeneral { .. } => true,
            Primitive::Fusion { name, .. } => name == crate::codegen::fusion::DOT_GENERAL,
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

        let (layout, buffers) = laid_out(tensors);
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

    fn into_base(self) -> StepBase {
        self.base
    }
}
