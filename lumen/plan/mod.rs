mod compile;
pub(crate) mod run;
pub(crate) mod step;

#[cfg(lumen_mps_linked)]
pub(crate) use step::mps::MpsStep;
#[cfg(lumen_tpu_linked)]
pub(crate) use step::tpu::TpuStep;
pub use step::{Buffer, Memo, Step, StepBase, Tuned};
pub(crate) use step::{cpu::CpuStep, cuda::CudaStep, triton::TritonStep};

use std::fmt;
use std::ops::{Deref, DerefMut};

pub use crate::graph::View;
use crate::graph::{Primitive, TensorType};
use crate::{Device, Tensor};

pub const ALIGNMENT: usize = 256;

pub type ScratchFn = fn(&Primitive, &[&TensorType], &TensorType) -> usize;

#[derive(Debug, Clone, Default)]
pub struct PlanOptions {
    pub scratch: Option<ScratchFn>,
    /// Inputs whose buffers may hold any output of the same type.
    pub donate: Vec<usize>,
    /// `(input, output)` pairs where the input buffer may hold only that output.
    pub donate_into: Vec<(usize, usize)>,
    /// `Some` produces an owned plan run with `Plan::run_in`.
    pub parameters: Option<Vec<bool>>,
    pub scalars: Vec<usize>,
    /// Workspace bytes above which values are rematerialized.
    pub memory_limit: Option<usize>,
    /// `(block, members)` packed parameter blocks; members stay live while the block is read.
    pub blocks: Vec<(usize, Vec<usize>)>,
    /// `None` means dense row-major.
    pub layout: Option<DeviceLayout>,
}

#[derive(Debug, Clone, Copy)]
pub struct DeviceLayout {
    pub bytes: fn(&TensorType) -> usize,
    pub same: fn(&TensorType, &TensorType) -> bool,
    pub align: fn(&TensorType) -> usize,
}

pub(crate) fn lcm(a: usize, b: usize) -> usize {
    let (mut x, mut y) = (a, b);

    while y != 0 {
        (x, y) = (y, x % y);
    }

    a / x * b
}

#[derive(Debug, Clone)]
pub struct PlanBase {
    /// Includes packed blocks after the program's own inputs.
    inputs: Vec<TensorType>,
    outputs: Vec<TensorType>,
    aliases: Vec<Option<usize>>,
    inputs_at: Vec<Buffer>,
    /// Whether an owned plan treats each input as a caller argument rather than a parameter.
    arguments: Vec<bool>,
    outputs_at: Vec<Buffer>,
    workspace_bytes: usize,
    workspace_alignment: usize,
    /// `(member positions, dimension)`; block tensors follow regular inputs.
    pub(crate) packed: Vec<(Vec<usize>, usize)>,
    pub(crate) interleaved: Vec<Vec<usize>>,
}

pub trait Plan:
    Deref<Target = PlanBase> + DerefMut + fmt::Display + fmt::Debug + Send + Sync
{
    fn steps(&self) -> Vec<&dyn Step>;

    fn staged(&self) -> Option<&Staged> {
        None
    }

    fn run_on(&self, inputs: &[Tensor], device: Device) -> Result<Vec<Tensor>, String> {
        if device == Device::Cpu(0) {
            for t in inputs.iter().filter(|t| t.device() == device) {
                t.wait_();
            }
        }

        self.run_pending(inputs, device)
    }

    /// Like `run_on`, allowing inputs with pending copies waited on by `device_wait`.
    fn run_pending(&self, inputs: &[Tensor], device: Device) -> Result<Vec<Tensor>, String>;

    /// Outputs placed in `workspace` are views overwritten by the next run.
    fn run_in(&self, workspace: &Tensor, inputs: &[Tensor]) -> Result<Vec<Tensor>, String>;

    fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, String> {
        self.run_on(
            inputs,
            inputs.first().map_or(Device::Cpu(0), Tensor::device),
        )
    }
}

#[derive(Debug, Clone)]
pub struct DevicePlan<S> {
    base: PlanBase,
    steps: Vec<S>,
    replay: Replay,
    staging: Staging,
}

/// Cleared on `Clone` because a cloned plan's steps may change.
#[derive(Default)]
#[cfg_attr(not(lumen_tpu_linked), allow(dead_code))]
pub struct Replay(std::sync::Mutex<Option<Box<dyn std::any::Any + Send>>>);

impl Replay {
    #[cfg_attr(not(lumen_tpu_linked), allow(dead_code))]
    pub(crate) fn lock(&self) -> std::sync::MutexGuard<'_, Option<Box<dyn std::any::Any + Send>>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Clone for Replay {
    fn clone(&self) -> Self {
        Replay::default()
    }
}

/// Reused staging buffers, cleared on `Clone`.
#[derive(Default)]
pub struct Staging(std::sync::Mutex<Kept>);

#[derive(Default)]
struct Kept {
    tensors: std::collections::HashMap<usize, Tensor>,
    #[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
    uploads: std::collections::HashMap<usize, Vec<Upload>>,
    /// `(slot, index)` written this run; fenced on `finish`.
    written: Vec<(usize, usize)>,
}

struct Upload {
    #[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
    buffer: Tensor,
    /// `None` while this run is writing it.
    read: Option<std::sync::Arc<dyn crate::runtime::event::Event>>,
    #[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
    writing: bool,
}

impl Staging {
    pub(crate) fn get(
        &self,
        slot: usize,
        like: impl Fn(&Tensor) -> bool,
        make: impl FnOnce() -> Tensor,
    ) -> Tensor {
        let mut kept = self.lock();

        match kept.tensors.get(&slot) {
            Some(t) if like(t) => t.clone(),
            _ => kept.tensors.entry(slot).insert_entry(make()).get().clone(),
        }
    }

    /// For MPS host uploads, picks or allocates an upload buffer whose last reader finished.
    pub(crate) fn copied(&self, slot: usize, t: &Tensor, device: Device) -> Result<Tensor, String> {
        if matches!(t.device(), Device::Cpu(_)) {
            t.wait_();
        }

        let like =
            |k: &Tensor| k.dtype() == t.dtype() && k.shape() == t.shape() && k.device() == device;

        let make = || {
            let options = crate::TensorOptions::new().dtype(t.dtype()).device(device);
            unsafe { Tensor::empty(t.shape(), options) }
        };

        #[cfg(lumen_mps_linked)]
        if matches!(device, Device::Mps(_)) && t.device() == Device::Cpu(0) {
            let mut op = crate::profiler::record_op("copy_h2d", || vec![t.ty()]);
            op.outputs(|| vec![t.ty()]);

            let mut kept = self.lock();
            let buffers = kept.uploads.entry(slot).or_default();

            let free = buffers.iter().position(|u| {
                !u.writing && like(&u.buffer) && u.read.as_ref().is_none_or(|e| e.query())
            });

            let index = free.unwrap_or_else(|| {
                buffers.push(Upload {
                    buffer: make(),
                    read: None,
                    writing: false,
                });

                buffers.len() - 1
            });

            let upload = &mut buffers[index];
            upload.writing = true;
            let buffer = upload.buffer.clone();
            let t = crate::tensor::dtype::dispatch_dtype!(t.dtype(), T => t.contiguous::<T>());
            unsafe { std::ptr::copy_nonoverlapping(t.data_ptr(), buffer.data_ptr(), t.nbytes()) };
            kept.written.push((slot, index));
            return Ok(buffer);
        }

        let copy = self.get(slot, like, make);

        let kept = t.shares_storage_with(&copy)
            && t.is_contiguous()
            && t.storage_offset() == copy.storage_offset();

        if !kept {
            copy.copy_(t)?;
        }

        Ok(copy)
    }

    pub(crate) fn finish(&self, device: Device) -> Result<(), String> {
        let mut kept = self.lock();

        if kept.written.is_empty() {
            return Ok(());
        }

        device.check()?;
        let mut event = device.backend().event(device.index(), false)?;
        event.record()?;
        let event: std::sync::Arc<dyn crate::runtime::event::Event> = event.into();

        for (slot, index) in std::mem::take(&mut kept.written) {
            if let Some(upload) = kept.uploads.get_mut(&slot).and_then(|b| b.get_mut(index)) {
                upload.read = Some(event.clone());
                upload.writing = false;
            }
        }

        Ok(())
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Kept> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Clone for Staging {
    fn clone(&self) -> Self {
        Staging::default()
    }
}

impl fmt::Debug for Staging {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Staging")
    }
}

impl fmt::Debug for Replay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Replay")
    }
}

pub type CpuPlan = DevicePlan<CpuStep>;
#[cfg(lumen_mps_linked)]
pub type MpsPlan = DevicePlan<MpsStep>;
#[cfg(lumen_tpu_linked)]
pub type TpuPlan = DevicePlan<TpuStep>;
pub type TritonPlan = DevicePlan<TritonStep>;
pub type CudaPlan = DevicePlan<CudaStep>;

impl<S> Deref for DevicePlan<S> {
    type Target = PlanBase;

    fn deref(&self) -> &PlanBase {
        &self.base
    }
}

impl<S> DerefMut for DevicePlan<S> {
    fn deref_mut(&mut self) -> &mut PlanBase {
        &mut self.base
    }
}

impl<S: Step> DevicePlan<S> {
    pub fn steps(&self) -> &[S] {
        &self.steps
    }

    /// Invalidates cached replay state.
    pub(crate) fn steps_mut(&mut self) -> &mut [S] {
        self.replay = Replay::default();
        &mut self.steps
    }

    pub(crate) fn replay(&self) -> &Replay {
        &self.replay
    }

    pub(crate) fn map<T>(
        self,
        f: impl FnMut(S) -> Result<T, String>,
    ) -> Result<DevicePlan<T>, String> {
        Ok(DevicePlan {
            base: self.base,
            steps: self.steps.into_iter().map(f).collect::<Result<_, _>>()?,
            replay: Replay::default(),
            staging: Staging::default(),
        })
    }
}

#[derive(Debug)]
pub struct Staged {
    pub(crate) stages: Vec<Stage>,
    pub(crate) outputs: Vec<Source>,
}

#[derive(Debug)]
pub struct StagedPlan {
    base: PlanBase,
    staged: Staged,
    staging: Staging,
}

impl Deref for StagedPlan {
    type Target = PlanBase;

    fn deref(&self) -> &PlanBase {
        &self.base
    }
}

impl DerefMut for StagedPlan {
    fn deref_mut(&mut self) -> &mut PlanBase {
        &mut self.base
    }
}

#[derive(Debug)]
pub(crate) struct Stage {
    pub(crate) host: bool,
    pub(crate) plan: Box<dyn Plan>,
    pub(crate) inputs: Vec<Source>,
    /// Indices into the parent plan's packed blocks, appended after `inputs`.
    pub(crate) blocks: Vec<usize>,
    /// Byte offset inside the parent workspace.
    pub(crate) offset: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Source {
    Input(usize),
    Stage(usize, usize),
    ToHost(usize, usize),
    ToDevice(usize, usize),
}

impl PlanBase {
    pub(crate) fn input_types(&self) -> &[TensorType] {
        &self.inputs
    }

    pub fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }

    pub fn workspace_alignment(&self) -> usize {
        self.workspace_alignment
    }

    pub fn packed(&self) -> &[(Vec<usize>, usize)] {
        &self.packed
    }

    pub fn interleaved(&self) -> &[Vec<usize>] {
        &self.interleaved
    }
}

impl<S: Step> fmt::Display for DevicePlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "plan (workspace {} bytes)", self.workspace_bytes)?;

        for step in &self.steps {
            let (out, ty) = &step.output;
            write!(f, "\n    {out}:{ty}")?;

            for (b, ty) in &step.extra_outputs {
                write!(f, ", {b}:{ty}")?;
            }

            write!(f, " = {}", step.primitive)?;

            for ((b, _), v) in step.inputs.iter().zip(&step.views) {
                write!(f, " {b}")?;

                if let Some(View { offset, strides }) = v {
                    write!(f, "[+{offset} strides {strides:?}]")?;
                }
            }

            if let Some((offset, bytes)) = step.scratch {
                write!(f, " (scratch ws+{offset}, {bytes} bytes)")?;
            }
        }

        Ok(())
    }
}

impl fmt::Display for StagedPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "staged plan (workspace {} bytes)", self.workspace_bytes)?;

        for (s, stage) in self.staged.stages.iter().enumerate() {
            let side = if stage.host { "host" } else { "device" };

            write!(
                f,
                "\nstage {s} ({side}, inputs {:?}): {}",
                stage.inputs, stage.plan
            )?;
        }

        write!(f, "\noutputs {:?}", self.staged.outputs)
    }
}

#[cfg(test)]
pub(crate) mod tests;
