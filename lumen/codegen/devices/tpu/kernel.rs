//! TPU codegen: each planned step's kernel, generated once when the plan compiles and kept in the step's
//! memo; the runtime lowers it once per device and launches it.

use super::Tpu;
use super::lowering::{device, lowering};
use crate::codegen::elementwise::tpu::elementwise;
use crate::codegen::fusion::CONCATENATE;
use crate::codegen::gather::tpu::Gather;
use crate::codegen::kernel::Runner;
use crate::graph::Primitive;
use crate::graph_compiler::Options;
use crate::plan::step::tpu::Pointers;
use crate::plan::{CpuPlan, Step as _, StepBase, TpuPlan, TpuStep};
use crate::runtime::kernel::Launch as _;
use crate::runtime::kernel::tpu::{Operand, TpuLaunch, locate, same};
use std::sync::Arc;

/// The `module` of a launch whose `spec` is the generated source of its program rather than a spec for a
/// module's.
pub(crate) const GENERATED: &str = "generated";

/// How a kernel's buffers are ordered among a step's input and output buffers.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Rows {
    /// The step's inputs, its output, then its extra buffers.
    Split,
    /// Every input buffer, then the output.
    Last,
    /// The step's inputs, then its output.
    Step,
}

/// A step's TPU kernel: generated once, when its plan compiles, and lowered once per device.
#[derive(Debug, Clone)]
pub(crate) struct Kernel {
    /// Python module whose `program(spec)` lowers the kernel, or `GENERATED` for a generated program.
    pub(crate) module: &'static str,
    /// Name shown in profiles.
    pub(crate) kernel: String,
    /// JSON object fields describing the kernel (without braces), or a generated program's source.
    pub(crate) spec: String,
    /// The spec for when the step's first input isn't its output buffer, so the kernel copies it first.
    pub(crate) copied: Option<String>,
    /// Extra `i32` scalars after the row offsets.
    pub(crate) scalars: Vec<i32>,
    /// How its buffers are ordered.
    pub(crate) rows: Rows,
    /// What a failed launch's error starts with.
    pub(crate) context: Option<String>,
    /// The window the kernel before this one hands it (`pallas.program`'s `carry_in`), as JSON.
    pub(crate) carry_in: Option<Carried>,
    /// The window this kernel hands the next (`carry_out`), as JSON, and the buffer whose first block it starts.
    pub(crate) carry_out: Option<(Carried, (crate::plan::Buffer, crate::graph::TensorType))>,
    /// The operand block a kernel before this one may start for it (a matmul's rhs).
    pub(crate) prefetch: Option<Prefetch>,
}

/// An operand's first block a kernel may have the kernel before it start: the step input it is, the window it goes in
/// (`[2, *block]` of the dtype it is stored as, as `emit_pipeline` double-buffers it), the operand's view, and the
/// block's start and size each dimension.
#[derive(Debug, Clone)]
pub(crate) struct Prefetch {
    pub(crate) input: usize,
    pub(crate) window: crate::graph::TensorType,
    pub(crate) view: Vec<usize>,
    pub(crate) block: Vec<(usize, usize)>,
}

/// A VMEM window carried between two kernels: its type (`[2, *block]`, the next kernel's double-buffered operand)
/// and the JSON fields `pallas.program` reads (`window`, `dtype`; out, also `view` and `block`).
#[derive(Debug, Clone)]
pub(crate) struct Carried {
    pub(crate) window: crate::graph::TensorType,
    pub(crate) fields: String,
}

impl Kernel {
    /// A kernel of `module` named `kernel` with `spec`, its buffers ordered by `rows`.
    pub(crate) fn new(module: &'static str, kernel: String, spec: String, rows: Rows) -> Kernel {
        Kernel {
            module,
            kernel,
            spec,
            copied: None,
            scalars: Vec::new(),
            rows,
            context: None,
            carry_in: None,
            carry_out: None,
            prefetch: None,
        }
    }
}

/// Plan `step`'s TPU kernel, by its primitive or fusion kind; `None` when it has nothing to launch.
pub(crate) fn kernel(step: &StepBase) -> Result<Option<Kernel>, String> {
    match step.primitive {
        Primitive::Fusion { ref name, .. }
            if name == crate::graph_compiler::passes::attention::FORWARD
                || name == crate::graph_compiler::passes::attention::BACKWARD =>
        {
            crate::codegen::attention::tpu::step_kernel(step).map(Some)
        }
        Primitive::Fusion { ref name, .. } if name == crate::codegen::fusion::REDUCTION => {
            crate::codegen::reduction::tpu::kernel(step).map(Some)
        }
        Primitive::Fusion { ref name, .. } if name == crate::codegen::fusion::DOT_ROW => {
            crate::codegen::dot_general::tpu::row::kernel(step).map(Some)
        }
        Primitive::Fusion { ref name, .. } if name == crate::codegen::fusion::ROW => {
            crate::codegen::row::tpu::kernel(step).map(Some)
        }
        Primitive::Fusion { ref name, .. } if name == crate::graph::UPDATES => {
            crate::codegen::dynamic_slice::tpu::kernel(step)
        }
        Primitive::Fusion { ref name, .. }
            if name == crate::codegen::elementwise::tpu::small::SMALL =>
        {
            crate::codegen::elementwise::tpu::small::kernel(step).map(Some)
        }
        Primitive::Fusion { ref name, .. } if name == crate::codegen::fusion::ELEMENTWISE => {
            elementwise(step)
        }
        Primitive::Fusion { ref name, .. } if name == CONCATENATE => {
            crate::codegen::layout::tpu::concatenate(step).map(Some)
        }
        Primitive::DotGeneral { .. } | Primitive::Fusion { .. } => {
            crate::codegen::dot_general::tpu::kernel(step)
        }
        Primitive::Reshape { .. } => crate::codegen::layout::tpu::kernel(step).map(Some),
        Primitive::Slice { view: false, .. } => crate::codegen::layout::tpu::slice(step).map(Some),
        Primitive::Gather { .. } => crate::codegen::gather::tpu::kernel(step).map(Some),
        Primitive::ScatterAdd { .. } => crate::codegen::scatter_add::tpu::kernel(step).map(Some),
        Primitive::TakeAlongAxis { .. } => {
            crate::codegen::gather::tpu::take_along_axis(step).map(Some)
        }
        Primitive::DynamicUpdateSlice => crate::codegen::dynamic_slice::tpu::kernel(step),
        Primitive::PallasCall { kernel, .. } => {
            // Pallas kernels see their inputs, then the output, then any scratch buffers.
            let mut pallas = Kernel::new(
                "lumen.kernels.pallas",
                step.primitive.name().to_owned(),
                format!("\"kernel\": {kernel}"),
                Rows::Split,
            );

            pallas.context = Some(step.label.to_string());
            Ok(Some(pallas))
        }
        // Custom calls run their registered kernels, not a TPU program.
        Primitive::CustomCall { .. } => Ok(None),
        _ => Err(format!(
            "{} does not run on TPU yet: {} of {}",
            step.primitive.name(),
            step.label,
            step.inputs
                .iter()
                .map(|(_, t)| t.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

/// The TPU plan of `plan`: each step with its kernel, generated now so runs only launch them; fails on a step no
/// TPU kernel takes (a gather, only once its launch finds the SparseCore can't run it either).
pub(crate) fn codegen(plan: CpuPlan, options: &Options) -> Result<TpuPlan, String> {
    let mut plan = plan.map(|step| {
        let kernel = match kernel(&step) {
            Ok(kernel) => kernel,
            // A gather its TensorCore kernel can't take may still run on the SparseCore, which its launch decides.
            Err(_) if matches!(step.primitive, Primitive::Gather { .. }) => None,
            Err(e) => return Err(e),
        };

        let base = step.into_base();

        let runner: Arc<dyn Runner<TpuStep, Pointers>> = match (&base.primitive, &kernel) {
            (Primitive::Gather { .. }, _) => Arc::new(Gather),
            (_, Some(_)) => Arc::new(Pallas),
            (_, None) => Arc::new(Nothing),
        };

        Ok(TpuStep::new(base, kernel, runner))
    })?;

    if options.config.prefetch_weights {
        prefetch(plan.steps_mut());
    }

    Ok(plan)
}

/// Kernels whose one pipeline starts a handed-on copy in its last step (`pallas.handing`), its own blocks all in. A
/// kernel waits for its copies before it ends, so one starting it at its end (any other) would only wait for it.
const HANDING: [&str; 2] = [
    "lumen.codegen.dot_general.tpu.gemm_kernel",
    "lumen.codegen.dot_general.tpu.row_kernel",
];

/// Has each kernel before a matmul start the matmul's first block of the operand it may prefetch (`Kernel::prefetch`)
/// and hand it the window: when that kernel's pipeline can start it in its last step (`HANDING`), it doesn't write
/// the operand, and the window fits `CARRIED_BYTES`.
fn prefetch(steps: &mut [TpuStep]) {
    for i in 1..steps.len() {
        let (before, rest) = steps.split_at_mut(i);
        let (prev, step) = (&mut before[i - 1], &mut rest[0]);

        let Some(p) = step.code.as_ref().and_then(|k| k.prefetch.clone()) else {
            continue;
        };

        let operand = step.inputs[p.input].clone();
        let writes = std::iter::once(&prev.output)
            .chain(&prev.extra_outputs)
            .any(|(b, _)| *b == operand.0);

        let bytes = p.window.numel() * p.window.dtype.size_of();

        let Some(code) = prev.code.as_mut() else {
            continue;
        };

        if writes
            || bytes > crate::device::tpu::chip::CARRIED_BYTES
            || code.carry_out.is_some()
            || !HANDING.contains(&code.module)
        {
            continue;
        }

        let list = |v: &[usize]| {
            v.iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        let shape = |t: &crate::graph::TensorType| {
            format!(
                "\"window\": [{}], \"dtype\": \"{}\"",
                list(&t.shape),
                t.dtype.full_name()
            )
        };

        let block = p
            .block
            .iter()
            .map(|(s, n)| format!("[{s}, {n}]"))
            .collect::<Vec<_>>()
            .join(", ");

        let fields = format!(
            "{}, \"view\": [{}], \"block\": [{block}]",
            shape(&p.window),
            list(&p.view)
        );
        code.carry_out = Some((
            Carried {
                window: p.window.clone(),
                fields,
            },
            operand,
        ));

        let code = step.code.as_mut().expect("a kernel to prefetch for");
        code.carry_in = Some(Carried {
            window: p.window.clone(),
            fields: shape(&p.window),
        });
    }
}

/// A step's generated Pallas kernel: lowered once per device (kept in the step's memo) and launched into the
/// device's batch.
pub(crate) struct Pallas;

impl crate::codegen::kernel::Kernel for Pallas {
    type Step = TpuStep;
    type Buffers = Pointers;
    type Config = ();

    /// Launches the step's kernel on its buffers.
    fn run(&self, step: &TpuStep, _: Option<&()>, p: &Pointers) -> Result<(), String> {
        let (index, inputs, output) = (p.index, &p.inputs, &p.output);
        let kernel = step.code.as_ref().expect("a step's generated kernel");

        let n = step.inputs.len();

        let rows: Vec<Operand> = match kernel.rows {
            Rows::Split => inputs[..n]
                .iter()
                .chain([output])
                .chain(&inputs[n..])
                .cloned()
                .collect(),
            Rows::Last => inputs.iter().chain([output]).cloned().collect(),
            Rows::Step => inputs[..n].iter().chain([output]).cloned().collect(),
        };

        // It writes the output, and any extra outputs after the step's inputs.
        let written: Vec<usize> = match kernel.rows {
            Rows::Split => (n..rows.len()).collect(),
            Rows::Last => (n..rows.len()).collect(),
            Rows::Step => vec![n],
        };

        let copy = kernel.copied.is_some() && !same(&inputs[0], output);

        // A kernel prefetching the next one's first block reads its buffer's row as its last scalar.
        let extra = &kernel.scalars;
        let prefetch = p.prefetch.is_some();
        let scalars = rows.len() + extra.len() + usize::from(prefetch);
        let operands: Vec<Operand> = rows.iter().cloned().chain(p.prefetch.clone()).collect();
        let located = locate(&operands)?;
        let writes = located.writes(&written);
        let device = device(scalars, None, (&located, &writes), prefetch);

        let carry: Vec<String> = [
            kernel
                .carry_in
                .as_ref()
                .map(|c| format!("\"carry_in\": {{{}}}", c.fields)),
            kernel
                .carry_out
                .as_ref()
                .map(|(c, _)| format!("\"carry_out\": {{{}}}", c.fields)),
        ]
        .into_iter()
        .flatten()
        .collect();
        let key = {
            use std::hash::{Hash, Hasher};

            let mut h = std::collections::hash_map::DefaultHasher::new();
            (&device, copy).hash(&mut h);
            h.finish()
        };

        let launched = || -> Result<(), String> {
            let (mosaic, spec) = &*step.memo.get(key, || {
                let fields = match (copy, &kernel.copied) {
                    (true, Some(copied)) => copied,
                    _ => &kernel.spec,
                };

                lowering(kernel.module, fields, &device, &carry.join(", "))
                    .map_err(|e| format!("{}: {e}", kernel.kernel))
            })?;

            Tpu::launch(TpuLaunch {
                device: index,
                module: kernel.module,
                kernel: &kernel.kernel,
                spec: String::new(),
                operands: &rows,
                written: &written,
                scalars: extra,
                prefetch: p.prefetch.clone(),
                host: &[],
                sparse: None,
                lowered: Some((Arc::clone(mosaic), Arc::clone(spec))),
                carry_in: kernel.carry_in.as_ref().map(|c| c.window.clone()),
                carry_out: kernel.carry_out.as_ref().map(|(c, _)| c.window.clone()),
            })
        };

        launched().map_err(|e| match &kernel.context {
            Some(context) => format!("{context}: {e}"),
            None => e,
        })
    }
}

/// A step with nothing to launch on the TPU (a custom call runs its registered kernel).
pub(crate) struct Nothing;

impl crate::codegen::kernel::Kernel for Nothing {
    type Step = TpuStep;
    type Buffers = Pointers;
    type Config = ();

    /// Does nothing.
    fn run(&self, _: &TpuStep, _: Option<&()>, _: &Pointers) -> Result<(), String> {
        Ok(())
    }
}
