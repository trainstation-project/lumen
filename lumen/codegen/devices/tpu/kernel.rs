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

/// Sentinel `Kernel::module` when `spec` holds generated program source instead of JSON fields.
pub(crate) const GENERATED: &str = "generated";

#[derive(Debug, Clone, Copy)]
pub(crate) enum Rows {
    /// Inputs, output, then extra buffers.
    Split,
    /// All input buffers, then the output.
    Last,
    /// Step inputs, then the output.
    Step,
}

#[derive(Debug, Clone)]
pub(crate) struct Kernel {
    pub(crate) module: &'static str,
    pub(crate) kernel: String,
    /// JSON object fields without braces, or generated source when `module == GENERATED`.
    pub(crate) spec: String,
    /// Spec used when the first input and output alias differs and the kernel must copy first.
    pub(crate) copied: Option<String>,
    pub(crate) scalars: Vec<i32>,
    pub(crate) rows: Rows,
    pub(crate) context: Option<String>,
    pub(crate) carry_in: Option<Carried>,
    pub(crate) carry_out: Option<(Carried, (crate::plan::Buffer, crate::graph::TensorType))>,
    pub(crate) prefetch: Option<Prefetch>,
}

#[derive(Debug, Clone)]
pub(crate) struct Prefetch {
    pub(crate) input: usize,
    pub(crate) window: crate::graph::TensorType,
    pub(crate) view: Vec<usize>,
    pub(crate) block: Vec<(usize, usize)>,
}

#[derive(Debug, Clone)]
pub(crate) struct Carried {
    pub(crate) window: crate::graph::TensorType,
    pub(crate) fields: String,
}

impl Kernel {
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

pub(crate) fn kernel(step: &StepBase) -> Result<Option<Kernel>, String> {
    match step.primitive {
        Primitive::Fusion { ref name, .. }
            if name == crate::graph_compiler::passes::attention_forward::FORWARD
                || name == crate::graph_compiler::passes::attention_backward::BACKWARD =>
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

/// Only kernels whose pipeline starts a handed-on copy in its last step (others would block on it at exit).
const HANDING: [&str; 2] = [
    "lumen.codegen.dot_general.tpu.gemm_kernel",
    "lumen.codegen.dot_general.tpu.row_kernel",
];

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

pub(crate) struct Pallas;

impl crate::codegen::kernel::Kernel for Pallas {
    type Step = TpuStep;
    type Buffers = Pointers;
    type Config = ();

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

pub(crate) struct Nothing;

impl crate::codegen::kernel::Kernel for Nothing {
    type Step = TpuStep;
    type Buffers = Pointers;
    type Config = ();

    fn run(&self, _: &TpuStep, _: Option<&()>, _: &Pointers) -> Result<(), String> {
        Ok(())
    }
}
