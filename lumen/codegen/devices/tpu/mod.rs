use crate::Scalar;
use crate::graph::{Primitive, UnaryOp};
use crate::graph_compiler::device::{Device, DeviceModule};
use crate::graph_compiler::{plan_options, positions};
use crate::plan::{CpuPlan, DeviceLayout, Plan, PlanOptions};

pub(crate) mod cost;
#[cfg(lumen_tpu_linked)]
mod kernel;
#[cfg(lumen_tpu_linked)]
pub(crate) mod lowering;
#[cfg(lumen_tpu_linked)]
use crate::plan::StepBase;
#[cfg(lumen_tpu_linked)]
pub(crate) use kernel::*;

pub(crate) struct Tpu;

/// Only scalar broadcasts and pair swaps (block width multiple of `2 * distance`) fuse into elementwise kernels.
pub(crate) fn fusible(p: &Primitive) -> bool {
    use Primitive::*;

    if let BroadcastInDim {
        broadcast_dimensions,
        ..
    } = p
    {
        return broadcast_dimensions.is_empty();
    }
    matches!(
        p,
        Add | Sub
            | Mul
            | Div
            | Max
            | Eq
            | Lt
            | Neg
            | Exp
            | Log
            | Sqrt
            | Tanh
            | Logistic
            | Cast { .. }
            | Full { .. }
            | Select
            | Unary(_)
            | Binary(_)
            | SwapPairs { .. }
    )
}

pub(crate) fn swap_block(body: &crate::graph::Graph) -> usize {
    body.nodes()
        .iter()
        .filter_map(|n| match n.primitive {
            Primitive::SwapPairs { distance } => Some(2 * distance),
            _ => None,
        })
        .max()
        .unwrap_or(1)
}

pub(crate) fn node(p: &Primitive, args: &[usize]) -> String {
    let params = match p {
        Primitive::Full {
            fill_value, dtype, ..
        } => {
            // JSON has no NaN or infinity literals; Python's json module reads these spellings.
            let value = match *fill_value {
                Scalar::Bool(b) => b.to_string(),
                Scalar::Int(i) => i.to_string(),
                Scalar::Float(f) if f.is_nan() => "NaN".into(),
                Scalar::Float(f) if f.is_infinite() => {
                    format!("{}Infinity", if f < 0.0 { "-" } else { "" })
                }
                Scalar::Float(f) => format!("{f:?}"),
            };

            format!(
                "\"fill_value\": {value}, \"dtype\": \"{}\"",
                dtype.full_name()
            )
        }
        Primitive::BroadcastInDim { .. } => "\"broadcast_dimensions\": []".into(),
        Primitive::Cast { new_dtype } => format!("\"new_dtype\": \"{}\"", new_dtype.full_name()),
        Primitive::SwapPairs { distance } => format!("\"distance\": {distance}"),
        Primitive::Unary(UnaryOp::ReducePrecision {
            exponent_bits,
            mantissa_bits,
        }) => format!("\"exponent_bits\": {exponent_bits}, \"mantissa_bits\": {mantissa_bits}"),
        _ => String::new(),
    };

    format!(
        "{{\"name\": \"{}\", \"params\": {{{params}}}, \"args\": {args:?}}}",
        p.name()
    )
}

#[cfg(lumen_tpu_linked)]
pub(crate) fn window(step: &StepBase, k: usize) -> Option<(usize, usize)> {
    let view = step.output_views.get(k)?.as_ref()?;
    window_at(view.offset, &view.strides)
}

#[cfg(lumen_tpu_linked)]
pub(crate) fn window_at(offset: usize, strides: &[usize]) -> Option<(usize, usize)> {
    let rank = strides.len();
    (rank >= 2).then(|| (strides[rank - 2], offset % strides[rank - 2]))
}

const LAYOUT: DeviceLayout = DeviceLayout {
    bytes: |t| {
        crate::device::tpu::layout::bytes(t.dtype, &t.shape)
            .unwrap_or(t.numel() * t.dtype.size_of())
    },
    same: crate::device::tpu::layout::same,
    align: |t| crate::device::tpu::layout::alignment(t.dtype, &t.shape),
};

impl Device for Tpu {
    const NAME: &'static str = "tpu";

    fn lower(module: DeviceModule<'_, Self>, _: crate::Device) -> Result<Box<dyn Plan>, String> {
        let DeviceModule {
            graph,
            options,
            packed,
            interleaved,
            ..
        } = module;

        let config = &options.config;

        let plan = PlanOptions {
            layout: Some(LAYOUT),
            ..plan_options(
                &graph,
                options,
                config,
                &packed,
                positions(&options.scalars),
            )
        };

        let mut plan = CpuPlan::compile_with(&graph, &plan);
        plan.packed = packed;
        plan.interleaved = interleaved;

        #[cfg(lumen_tpu_linked)]
        return Ok(Box::new(crate::codegen::devices::tpu::codegen(
            plan, options,
        )?));

        #[cfg(not(lumen_tpu_linked))]
        Ok(Box::new(plan))
    }
}
