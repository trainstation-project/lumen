//! Running plan steps on the CPU: each step's kernel (`codegen::kernel`), its reference implementation, a host
//! collective, or a wait for a copy from the device.

use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use super::{unsupported, viewed};
use crate::{Device, Element};
use crate::codegen::kernel::Runner;
use crate::graph::{Primitive, TensorType};
use crate::plan::run::Buffers;
use crate::plan::{Step, StepBase};
use crate::graph::ir::primitive::{Values, from_scalars, to_elements};
use crate::tensor::dtype::dispatch_dtype;

/// The raw buffers a CPU step runs on: its inputs and its output.
pub(crate) struct Pointers {
    pub(crate) inputs: Vec<*const u8>,
    pub(crate) output: *mut u8,
}

/// A step the CPU runs: the step and the kernel it runs; every device's codegen lowers it to its own step.
#[derive(Debug, Clone)]
pub struct CpuStep {
    /// The step's primitive and buffers.
    pub base: StepBase,
    /// The kernel the step runs: a host collective, a wait, else the reference implementation.
    pub(crate) kernel: Arc<dyn Runner<CpuStep, Pointers>>,
}

impl CpuStep {
    /// `base`, running a host collective for a collective's primitive, a wait for `device_wait`, else its
    /// reference implementation.
    pub(crate) fn new(base: StepBase) -> Self {
        let collective = crate::distributed::collective::ranks(&base.primitive).is_some();

        let kernel: Arc<dyn Runner<CpuStep, Pointers>> = match base.primitive {
            _ if collective => Arc::new(HostCollective),
            crate::graph::Primitive::DeviceWait => Arc::new(Wait),
            _ => Arc::new(Reference),
        };

        CpuStep { base, kernel }
    }
}

impl Deref for CpuStep {
    type Target = StepBase;

    /// The step's primitive and buffers.
    fn deref(&self) -> &StepBase {
        &self.base
    }
}

impl DerefMut for CpuStep {
    /// The step's primitive and buffers.
    fn deref_mut(&mut self) -> &mut StepBase {
        &mut self.base
    }
}

impl Step for CpuStep {
    /// Runs the step's kernel on its buffers, recorded as a host kernel.
    fn run(&self, buffers: &Buffers) -> Result<(), String> {
        let pointers = Pointers {
            inputs: buffers.args(self),
            output: buffers.pointer(&self.output),
        };

        let _kernel = crate::profiler::record_host_kernel(self.label);
        crate::profiler::launched::launched(self.label, || None);
        self.kernel.run(self, self.tuned.as_ref(), &pointers)
    }

    /// Errors unless `device` is the CPU and no step reads an operand through a view.
    fn check(steps: &[Self], device: Device) -> Result<(), String> {
        let runs = |d| matches!(d, Device::Cpu(_));

        match unsupported(steps, device, runs, "the CPU").or_else(|| viewed(steps)) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// The step itself.
    fn into_base(self) -> StepBase {
        self.base
    }
}

/// A host collective (an all-reduce and the like across processes), through the default group's store.
pub(crate) struct HostCollective;

impl crate::codegen::kernel::Kernel for HostCollective {
    type Step = CpuStep;
    type Buffers = Pointers;
    type Config = ();

    /// Runs the collective over its ranks, sending its operand (if any) and receiving into the output.
    fn run(&self, step: &CpuStep, _: Option<&()>, p: &Pointers) -> Result<(), String> {
        let ranks = crate::distributed::collective::ranks(&step.primitive).expect("a collective");
        let comm = crate::distributed::host::Host::new(ranks)?;
        let send = p.inputs.first().copied().unwrap_or(std::ptr::null());
        let operand = step.inputs.first().map(|(_, ty)| ty);

        unsafe {
            crate::distributed::collective::run(
                &comm,
                &step.primitive,
                send,
                p.output,
                operand,
                &step.output.1,
            )
        }
    }
}

/// `device_wait` on the host: blocks until the copy from the device writing the operand (a staged plan's transfer,
/// `device_transfer::pending`) has finished, then passes the operand through.
pub(crate) struct Wait;

impl crate::codegen::kernel::Kernel for Wait {
    type Step = CpuStep;
    type Buffers = Pointers;
    type Config = ();

    /// Waits for the operand's pending copy, then writes it to the output unless it is already there.
    fn run(&self, step: &CpuStep, _: Option<&()>, p: &Pointers) -> Result<(), String> {
        crate::runtime::device_transfer::pending::wait(p.inputs[0].addr());

        if p.output.cast_const() != p.inputs[0] {
            let nbytes = step.output.1.numel() * step.output.1.dtype.size_of();
            unsafe { std::ptr::copy_nonoverlapping(p.inputs[0], p.output, nbytes) };
        }

        Ok(())
    }
}

/// The reference implementation of a step's primitive (`eval_raw`).
pub(crate) struct Reference;

impl crate::codegen::kernel::Kernel for Reference {
    type Step = CpuStep;
    type Buffers = Pointers;
    type Config = ();

    /// Evaluates the primitive on its operands into the output.
    fn run(&self, step: &CpuStep, _: Option<&()>, p: &Pointers) -> Result<(), String> {
        let types: Vec<&TensorType> = step.inputs.iter().map(|(_, ty)| ty).collect();
        unsafe {
            eval_raw(&step.primitive, &p.inputs, &types, p.output, &step.output.1)
        };
        Ok(())
    }
}

/// Evaluates primitive `p` on raw host buffers and writes the result to `output`.
///
/// # Safety
/// Each `inputs[i]` must point to `types[i].numel()` readable elements of `types[i].dtype`, and `output` to
/// `out.numel()` writable elements of `out.dtype`.
unsafe fn eval_raw(
    p: &Primitive,
    inputs: &[*const u8],
    types: &[&TensorType],
    output: *mut u8,
    out: &TensorType,
) {
    let args: Vec<Values> = inputs
        .iter()
        .zip(types)
        .map(|(&ptr, ty)| {
            dispatch_dtype!(ty.dtype, T => {
                let ptr = ptr.cast::<T>();
                let scalars = (0..ty.numel()).map(|i| unsafe { ptr.add(i).read_unaligned() }.to_scalar());
                from_scalars(scalars, ty.dtype)
            })
        })
        .collect();

    let values = p.eval(&args.iter().collect::<Vec<_>>(), types, out);

    dispatch_dtype!(out.dtype, T => {
        let ptr = output.cast::<T>();

        for (i, x) in to_elements::<T>(&values).enumerate() {
            unsafe { ptr.add(i).write_unaligned(x) };
        }
    })
}
