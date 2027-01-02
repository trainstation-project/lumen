pub(crate) mod cpu;
pub(crate) mod cuda;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
#[cfg(lumen_tpu_linked)]
pub(crate) mod tpu;
pub(crate) mod triton;

use std::any::Any;
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use super::run::Buffers;
use crate::graph::{Primitive, Scope, TensorType, View};
use crate::tensor::contiguous_strides;
use crate::{Device, Tensor};

pub(crate) type Tensors = (Vec<Tensor>, Tensor, Vec<Tensor>, Option<Tensor>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Buffer {
    Input(usize),
    Output(usize),
    Workspace(usize),
    Scalar(usize),
}

impl fmt::Display for Buffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Buffer::Input(i) => write!(f, "in{i}"),
            Buffer::Output(i) => write!(f, "out{i}"),
            Buffer::Workspace(offset) => write!(f, "ws+{offset}"),
            Buffer::Scalar(i) => write!(f, "s{i}"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct StepBase {
    pub primitive: Primitive,
    pub label: &'static str,
    pub inputs: Vec<(Buffer, TensorType)>,
    pub views: Vec<Option<View>>,
    pub output: (Buffer, TensorType),
    pub extra_outputs: Vec<(Buffer, TensorType)>,
    /// Per output (main output first), where it is written inside a larger buffer.
    pub output_views: Vec<Option<View>>,
    /// Workspace `(offset, bytes)` for kernel scratch.
    pub scratch: Option<(usize, usize)>,
    pub scope: Scope,
    pub sources: Vec<(&'static str, u32)>,
    pub tuned: Option<Tuned>,
    pub memo: Memo,
}

/// Memoized launch preparations keyed by layout; shared across clones.
#[derive(Clone, Default)]
pub struct Memo(Arc<std::sync::Mutex<std::collections::HashMap<u64, Arc<dyn Any + Send + Sync>>>>);

impl Memo {
    /// Failures are not cached.
    pub(crate) fn get<T: Send + Sync + 'static>(
        &self,
        key: u64,
        make: impl FnOnce() -> Result<T, String>,
    ) -> Result<Arc<T>, String> {
        let kept = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .cloned();

        if let Some(t) = kept.and_then(|k| k.downcast::<T>().ok()) {
            return Ok(t);
        }

        let made = Arc::new(make()?);

        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, made.clone());

        Ok(made)
    }
}

impl fmt::Debug for Memo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Memo")
    }
}

#[derive(Clone)]
pub struct Tuned {
    pub kernel: String,
    launch: Arc<dyn Any + Send + Sync>,
    /// Operand views this tuning assumes (MPS variants depend on them).
    #[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
    pub(crate) views: Vec<Option<View>>,
}

impl Tuned {
    pub(crate) fn new<L: Send + Sync + 'static>(kernel: String, launch: L) -> Self {
        Tuned {
            kernel,
            launch: Arc::new(launch),
            views: Vec::new(),
        }
    }

    pub(crate) fn for_views(self, views: Vec<Option<View>>) -> Self {
        Tuned { views, ..self }
    }

    pub(crate) fn launch<L: 'static>(&self) -> Option<&L> {
        self.launch.downcast_ref::<L>()
    }
}

impl fmt::Debug for Tuned {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.kernel)
    }
}

impl StepBase {
    pub(crate) fn io_types(&self) -> crate::profiler::IoTypes {
        let outputs = std::iter::once(&self.output).chain(&self.extra_outputs);

        crate::profiler::IoTypes {
            inputs: self.inputs.iter().map(|(_, ty)| ty.clone()).collect(),
            outputs: outputs.map(|(_, ty)| ty.clone()).collect(),
            input_strides: self.input_strides(),
            output_strides: self.output_strides(),
        }
    }

    pub(crate) fn input_strides(&self) -> Vec<Vec<usize>> {
        let strides = |(_, ty): &(Buffer, TensorType), view: &Option<View>| match view {
            Some(view) => view.strides.clone(),
            None => contiguous_strides(&ty.shape),
        };

        self.inputs
            .iter()
            .zip(&self.views)
            .map(|(i, v)| strides(i, v))
            .collect()
    }

    pub(crate) fn output_strides(&self) -> Vec<Vec<usize>> {
        std::iter::once(&self.output)
            .chain(&self.extra_outputs)
            .zip(&self.output_views)
            .map(|((_, ty), view)| match view {
                Some(view) => view.strides.clone(),
                None => contiguous_strides(&ty.shape),
            })
            .collect()
    }
}

pub trait Step: Deref<Target = StepBase> + DerefMut + fmt::Debug + Send + Sync {
    fn run(&self, buffers: &Buffers) -> Result<(), String>;

    fn reads_strided(&self, k: usize, shape: &[usize], strides: &[usize]) -> bool {
        let _ = (k, shape, strides);
        false
    }

    fn writes_strided(&self, k: usize, shape: &[usize], strides: &[usize]) -> bool {
        let _ = (k, shape, strides);
        false
    }

    fn check(steps: &[Self], device: Device) -> Result<(), String>
    where
        Self: Sized;

    /// Backends that batch launches may flush after `run` or replay from `replay`.
    fn batched(
        device: Device,
        replay: Option<(&crate::plan::Replay, &[&Tensor])>,
        run: &mut dyn FnMut() -> Result<(), String>,
    ) -> Result<(), String>
    where
        Self: Sized,
    {
        let _ = (device, replay);
        run()
    }

    fn into_base(self) -> StepBase
    where
        Self: Sized;
}

pub(crate) fn unsupported<S: Step>(
    steps: &[S],
    device: Device,
    runs: impl Fn(Device) -> bool,
    name: &str,
) -> Option<String> {
    if !runs(device) {
        return Some(format!(
            "the plan was compiled for {name}, so it runs there, not on {device}"
        ));
    }

    // Only a TPU runs a lumen.kernels.pallas kernel.
    steps
        .iter()
        .find(|s| {
            matches!(s.primitive, Primitive::PallasCall { .. }) && !matches!(device, Device::Tpu(_))
        })
        .map(|s| {
            format!(
                "{}: a lumen.kernels.pallas kernel runs on a TPU, not {device}",
                s.label
            )
        })
}

pub(crate) fn viewed<S: Step>(steps: &[S]) -> Option<String> {
    steps
        .iter()
        .flat_map(|s| &s.views)
        .any(Option::is_some)
        .then(|| "operands read as views run on MPS only".to_string())
}
