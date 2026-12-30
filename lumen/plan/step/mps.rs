use super::unsupported;
use crate::autotune::{KernelStep, Timer};
use crate::codegen::elementwise::mps::Tunable;
use crate::codegen::kernel::Runner;
use crate::graph::{NEURAL_ENGINE, Primitive, TensorType, View};
use crate::plan::run::Buffers;
use crate::plan::{Buffer, Step, StepBase};
use crate::runtime::kernel::mps::{Pointers, Prepared, Unprepared, capture, prepare, replay};
use crate::runtime::wait::wait;
use crate::{DType, Device, Tensor, TensorOptions};
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, OnceLock};

pub(crate) struct Encoding {
    pub(crate) inputs: Vec<*const u8>,
    pub(crate) output: *mut u8,
    pub(crate) scratch: *mut u8,
    pub(crate) keep: Vec<Tensor>,
}

#[derive(Debug, Clone)]
pub struct MpsStep {
    base: StepBase,
    pub(crate) code: Option<Tunable>,
    pub(crate) kernel: Arc<dyn Runner<MpsStep, Encoding>>,
    /// `None` once capture determines the step cannot be replayed.
    captured: OnceLock<Option<Prepared>>,
}

impl MpsStep {
    pub(crate) fn new(
        base: StepBase,
        code: Option<Tunable>,
        kernel: Arc<dyn Runner<MpsStep, Encoding>>,
    ) -> Self {
        MpsStep {
            base,
            code,
            kernel,
            captured: OnceLock::new(),
        }
    }

    pub(crate) fn run_raw(
        &self,
        inputs: &[*const u8],
        output: *mut u8,
        scratch: *mut u8,
        keep: Vec<Tensor>,
    ) -> Result<(), String> {
        let n = self.output.1.numel();

        if n > u32::MAX as usize {
            return Err(format!(
                "{}: {n} elements are more than MPS kernels index",
                self.primitive.name()
            ));
        }

        // Tuned config only applies to matching views when the kernel doesn't load views element-by-element.
        let tuned = self
            .tuned
            .as_ref()
            .filter(|t| t.views == self.views && !crate::codegen::fusion::mps::loads_views(self));

        let encoding = Encoding {
            inputs: inputs.to_vec(),
            output,
            scratch,
            keep,
        };

        self.kernel.run(self, tuned, &encoding)
    }
}

impl Deref for MpsStep {
    type Target = StepBase;

    fn deref(&self) -> &StepBase {
        &self.base
    }
}

impl DerefMut for MpsStep {
    /// Drops cached launches because they may no longer match.
    fn deref_mut(&mut self) -> &mut StepBase {
        self.captured = OnceLock::new();
        &mut self.base
    }
}

/// Host-side work, custom calls, and runtime scalar reads cannot be replayed.
fn replayable(step: &StepBase) -> bool {
    use Primitive::*;

    let launches = match &step.primitive {
        Fusion { name, .. } => !name.starts_with(NEURAL_ENGINE),
        HostWait | DeviceWait | ToHost | ToDevice | CustomCall { .. } | PallasCall { .. } => false,
        _ => true,
    };

    launches
        && !step
            .inputs
            .iter()
            .any(|(b, _)| matches!(b, Buffer::Scalar(_)))
}

fn extent(ty: &TensorType, view: Option<&View>) -> usize {
    let size = ty.dtype.size_of();

    match view {
        None => ty.numel() * size,
        Some(view) => {
            let last: usize = ty
                .shape
                .iter()
                .zip(&view.strides)
                .map(|(&n, &stride)| n.saturating_sub(1) * stride)
                .sum();

            (last + 1) * size
        }
    }
}

impl Step for MpsStep {
    fn run(&self, buffers: &Buffers) -> Result<(), String> {
        let step = &self.base;
        let args = buffers.args(step);
        let out = buffers.pointer(&step.output);
        let scratch = buffers.scratch(step);

        let mut keep: Vec<Tensor> = step
            .inputs
            .iter()
            .chain([&step.output])
            .chain(&step.extra_outputs)
            .map(|&(b, _)| buffers.tensor(b).holding())
            .collect();

        if step.scratch.is_some() {
            keep.push(buffers.workspace.holding());
        }

        if buffers.viewed || crate::profiler::is_enabled() || !replayable(step) {
            return self.run_raw(&args, out, scratch, keep);
        }

        let sizes = step
            .inputs
            .iter()
            .zip(&step.views)
            .map(|(s, v)| extent(&s.1, v.as_ref()))
            .chain(step.extra_outputs.iter().map(|s| extent(&s.1, None)));

        let operands: Vec<(*const u8, usize)> = args.iter().copied().zip(sizes).collect();
        let workspace = buffers.workspace;

        let pointers = Pointers {
            workspace: (workspace.data_ptr().cast_const(), workspace.nbytes()),
            operands: &operands,
            output: (out.cast_const(), extent(&step.output.1, None)),
        };

        match self.captured.get() {
            Some(Some(prepared)) => replay(prepared, &pointers, keep),
            Some(None) => self.run_raw(&args, out, scratch, keep),
            None => {
                let captured = capture(|| self.run_raw(&args, out, scratch, Vec::new()))?;

                match prepare(captured, &pointers) {
                    Ok(prepared) => {
                        replay(&prepared, &pointers, keep)?;
                        let _ = self.captured.set(Some(prepared));
                        Ok(())
                    }
                    Err(unprepared) => {
                        if let Unprepared::Unplaced = unprepared {
                            let _ = self.captured.set(None);
                        }

                        self.run_raw(&args, out, scratch, keep)
                    }
                }
            }
        }
    }

    fn reads_strided(&self, k: usize, shape: &[usize], strides: &[usize]) -> bool {
        let view = &self.views[k];

        match &self.primitive {
            Primitive::DotGeneral { .. } => {
                let operands = [&self.inputs[0].1, &self.inputs[1].1];

                view.is_none()
                    && operands[k].shape == shape
                    && crate::codegen::dot_general::mps::reads_strided(
                        &self.primitive,
                        operands,
                        k,
                        strides,
                    )
            }
            Primitive::Fusion { name, .. } if name.starts_with(NEURAL_ENGINE) => true,
            Primitive::Fusion { body, .. } => {
                view.is_none()
                    && self.inputs[k].1.shape == shape
                    && (crate::codegen::fusion::mps::fusion_reads_strided(body, k, strides)
                        || crate::codegen::fusion::mps::loads_strided(body, k)
                        || crate::codegen::attention::mps::attention_reads_strided(body, strides))
            }
            _ => false,
        }
    }

    fn check(steps: &[Self], device: Device) -> Result<(), String> {
        match unsupported(steps, device, |d| d == Device::Mps(0), "MPS") {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn into_base(self) -> StepBase {
        self.base
    }
}

impl KernelStep for MpsStep {
    type Buffers = Encoding;

    fn kernel(&self) -> &dyn Runner<MpsStep, Encoding> {
        self.kernel.as_ref()
    }
}

pub(crate) struct HostWait;

impl crate::codegen::kernel::Kernel for HostWait {
    type Step = MpsStep;
    type Buffers = Encoding;
    type Config = ();

    fn run(&self, _: &MpsStep, _: Option<&()>, e: &Encoding) -> Result<(), String> {
        wait(&e.keep[0]);
        Ok(())
    }
}

pub(crate) struct Unsupported;

impl crate::codegen::kernel::Kernel for Unsupported {
    type Step = MpsStep;
    type Buffers = Encoding;
    type Config = ();

    fn run(&self, step: &MpsStep, _: Option<&()>, _: &Encoding) -> Result<(), String> {
        Err(match &step.primitive {
            Primitive::Concatenate { .. } => {
                "concatenate runs in a fusion on MPS: compile with fuse".into()
            }
            p if p.is_collective() || matches!(p, Primitive::DeviceWait) => format!(
                "{}: collectives across processes run on CUDA (NCCL); an MPS mesh is one process",
                step.label
            ),
            p => format!("{}: no Metal kernel runs {}", step.label, p.name()),
        })
    }
}

const ALIGNMENT: usize = 256;

pub(crate) struct MpsTimer;

impl Timer for MpsTimer {
    type Step = MpsStep;
    type Buffers = TimerBuffers;

    fn device(&self) -> Device {
        Device::Mps(0)
    }

    fn buffers(&self, step: &MpsStep) -> Result<Option<TimerBuffers>, String> {
        Ok(Some(TimerBuffers::new(step)))
    }

    fn run(&self, buffers: &TimerBuffers, step: &MpsStep, rep: usize) -> Result<(), String> {
        let inputs = &buffers.copies[rep % buffers.copies.len()];
        step.run_raw(inputs, buffers.output, buffers.scratch, Vec::new())
    }
}

/// Input bytes spread across rotated copies so repeated runs miss cache.
const COLD_BYTES: usize = 64 << 20;
const MOST_COPIES: usize = 256;

pub(crate) struct TimerBuffers {
    _memory: Tensor,
    copies: Vec<Vec<*const u8>>,
    output: *mut u8,
    scratch: *mut u8,
}

fn bytes_spanned(ty: &TensorType, view: Option<&View>, offset: bool) -> usize {
    let size = ty.dtype.size_of();

    match view {
        _ if ty.numel() == 0 => 0,
        None => ty.numel() * size,
        Some(view) => {
            let last: usize = ty
                .shape
                .iter()
                .zip(&view.strides)
                .map(|(&d, &s)| (d - 1) * s)
                .sum();

            (last + 1 + if offset { view.offset } else { 0 }) * size
        }
    }
}

fn aligned(bytes: usize) -> usize {
    bytes.div_ceil(ALIGNMENT).max(1) * ALIGNMENT
}

impl TimerBuffers {
    fn new(step: &MpsStep) -> Self {
        let inputs: Vec<usize> = step
            .inputs
            .iter()
            .zip(&step.views)
            .map(|((b, ty), view)| match b {
                Buffer::Scalar(_) => ty.dtype.size_of(),
                _ => bytes_spanned(ty, view.as_ref(), false),
            })
            .map(aligned)
            .collect();

        let outputs: Vec<usize> = std::iter::once(&step.output)
            .chain(&step.extra_outputs)
            .enumerate()
            .map(|(k, (_, ty))| {
                bytes_spanned(ty, step.output_views.get(k).and_then(Option::as_ref), true)
            })
            .map(aligned)
            .collect();

        let scratch = aligned(step.scratch.map_or(0, |(_, bytes)| bytes));
        let read: usize = inputs.iter().sum();
        let written: usize = outputs.iter().sum();
        let copies = COLD_BYTES.div_ceil(read).clamp(2, MOST_COPIES);
        let bytes = read * copies + written + scratch;
        let memory = Tensor::zeros(
            &[bytes],
            TensorOptions::new().dtype(DType::U8).device(Device::Mps(0)),
        );

        // Layout: `copies` input sets back to back, then the outputs, then scratch.
        let base = memory.data_ptr();
        let mut at = read * copies;
        let mut outs = Vec::with_capacity(outputs.len());

        for size in &outputs {
            outs.push(base.wrapping_add(at));
            at += size;
        }

        let copies = (0..copies)
            .map(|c| {
                let mut at = c * read;

                let ins = inputs.iter().map(|size| {
                    let p = base.wrapping_add(at).cast_const();
                    at += size;
                    p
                });

                ins.chain(outs[1..].iter().map(|p| p.cast_const()))
                    .collect()
            })
            .collect();

        TimerBuffers {
            output: outs[0],
            scratch: base.wrapping_add(at),
            _memory: memory,
            copies,
        }
    }
}
