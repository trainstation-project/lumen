use crate::autotune::Autotuner;
use crate::codegen::attention::cuda::FlashAttention;
use crate::codegen::devices::triton::bits;
use crate::codegen::dot_general::cuda::{DotRow, Gemm, LinearCrossEntropy, matmul, row_dot};
use crate::codegen::elementwise::cuda::{Elementwise, Layouts};
use crate::codegen::elementwise::cuda::{extent, generated};
use crate::codegen::fusion::{COMBINE, HORIZONTAL};
use crate::codegen::horizontal::cuda::Horizontal;
use crate::codegen::kernel::Runner;
use crate::codegen::kinds::{combine_root, gemm_dot, row_reductions};
use crate::graph::Primitive;
use crate::graph_compiler::device::{Device, DeviceModule};
use crate::graph_compiler::passes::attention_forward::FORWARD;
use crate::graph_compiler::{Options, plan_options};
use crate::plan::step::Tensors;
use crate::plan::step::cuda::CudaTimer;
use crate::plan::{CpuPlan, CudaPlan, CudaStep, Plan, PlanOptions, Step as _};
use crate::{DType, Scalar};
use std::sync::Arc;

pub(crate) struct Cuda;

pub(crate) fn cute_type(dtype: DType) -> Option<&'static str> {
    use DType::*;

    Some(match dtype {
        Bool => "cutlass.Boolean",
        U8 => "cutlass.Uint8",
        U16 => "cutlass.Uint16",
        U32 => "cutlass.Uint32",
        U64 => "cutlass.Uint64",
        I8 => "cutlass.Int8",
        I16 => "cutlass.Int16",
        I32 => "cutlass.Int32",
        I64 => "cutlass.Int64",
        F16 => "cutlass.Float16",
        BF16 => "cutlass.BFloat16",
        F32 => "cutlass.Float32",
        F64 => "cutlass.Float64",
        _ => return None,
    })
}

pub(crate) fn unsigned(bits: usize) -> &'static str {
    match bits {
        8 => "cutlass.Uint8",
        16 => "cutlass.Uint16",
        32 => "cutlass.Uint32",
        _ => "cutlass.Uint64",
    }
}

pub(crate) fn constant(dtype: DType, value: Scalar) -> String {
    let bits = bits(dtype, value);
    let t = cute_type(dtype).expect("a CuTe dtype");

    match dtype {
        DType::Bool => format!("cutlass.Boolean({})", bits != 0),
        d if d.is_float() => format!("{}({bits:#x}).bitcast({t})", unsigned(d.bits())),
        _ => format!("{t}({})", signed_bits(dtype, bits)),
    }
}

fn signed_bits(dtype: DType, bits: u64) -> String {
    let width = dtype.bits();

    match dtype {
        DType::I8 | DType::I16 | DType::I32 | DType::I64 => {
            let shifted = (bits << (64 - width)) as i64 >> (64 - width);
            shifted.to_string()
        }
        _ => bits.to_string(),
    }
}

pub(crate) fn codegen(plan: CpuPlan, _: &Options, device: usize) -> Result<CudaPlan, String> {
    for step in plan.steps() {
        let outputs = std::iter::once(&step.output).chain(&step.extra_outputs);

        let attention =
            matches!(&step.primitive, Primitive::Fusion { name, .. } if name == FORWARD);

        if outputs.clone().all(|(_, ty)| ty.numel() == 0)
            || matches!(
                step.primitive,
                Primitive::DotGeneral { .. } | Primitive::LinearCrossEntropy
            )
            || attention
        {
            continue;
        }

        let dot_row =
            matches!(&step.primitive, Primitive::Fusion { body, .. } if row_dot(body).is_some());

        let row = matches!(
            &step.primitive,
            Primitive::Fusion { body, .. }
                if gemm_dot(body).is_none() && !row_reductions(body).is_empty()
        );

        let combine = matches!(
            &step.primitive,
            Primitive::Fusion { name, body, .. }
                if name == COMBINE || (gemm_dot(body).is_none() && combine_root(body).is_some())
        );

        if dot_row || combine {
            continue;
        }

        let (inputs, outputs_at) = (step.input_strides(), step.output_strides());
        let types = step.inputs.iter().chain(outputs).map(|(_, ty)| &ty.shape);

        let spans = types
            .zip(inputs.iter().chain(&outputs_at))
            .map(|(shape, strides)| extent(shape, strides))
            .collect();

        let layouts = Layouts {
            inputs,
            outputs: outputs_at,
            spans,
        };

        let horizontal = matches!(
            &step.primitive,
            Primitive::Fusion { name, body, .. }
                if gemm_dot(body).is_none()
                    && row_reductions(body).is_empty()
                    && (name == HORIZONTAL
                        || crate::graph_compiler::passes::horizontal::segments(body).len() > 1)
        );

        match (row, horizontal) {
            (true, _) => crate::codegen::row::cuda::generated(step, layouts)?,
            (false, true) => crate::codegen::horizontal::cuda::generated(step, layouts, device)?,
            (false, false) => generated(step, layouts, device)?,
        };
    }

    plan.map(|step| {
        let base = step.into_base();

        let kernel: Arc<dyn Runner<CudaStep, Tensors>> = match &base.primitive {
            Primitive::DotGeneral { .. } => Arc::new(Gemm),
            Primitive::LinearCrossEntropy => Arc::new(LinearCrossEntropy),
            Primitive::Fusion { name, .. } if name == FORWARD => Arc::new(FlashAttention),
            Primitive::Fusion { body, .. } if row_dot(body).is_some() => Arc::new(DotRow),
            Primitive::Fusion { body, .. } if gemm_dot(body).is_some() => Arc::new(Gemm),
            Primitive::Fusion { name, body, .. }
                if name == COMBINE || combine_root(body).is_some() =>
            {
                Arc::new(crate::codegen::reduction::cuda::SplitKCombine)
            }
            Primitive::Fusion { body, .. } if !row_reductions(body).is_empty() => {
                Arc::new(crate::codegen::row::cuda::Row)
            }
            Primitive::Fusion { name, body, .. }
                if gemm_dot(body).is_none()
                    && row_reductions(body).is_empty()
                    && (name == HORIZONTAL
                        || crate::graph_compiler::passes::horizontal::segments(body).len() > 1) =>
            {
                Arc::new(Horizontal)
            }
            _ => Arc::new(Elementwise),
        };

        Ok(CudaStep { base, kernel })
    })
}

fn scratch_bytes(
    p: &Primitive,
    inputs: &[&crate::graph::TensorType],
    _: &crate::graph::TensorType,
) -> usize {
    match p {
        Primitive::LinearCrossEntropy => {
            crate::codegen::dot_general::cuda::linear_cross_entropy_scratch(inputs[0], inputs[1])
        }
        Primitive::Fusion { body, .. } => crate::codegen::dot_general::cuda::dot_row_scratch(body),
        _ => 0,
    }
}

impl Device for Cuda {
    const NAME: &'static str = "cuda";

    fn lower(
        module: DeviceModule<'_, Self>,
        device: crate::Device,
    ) -> Result<Box<dyn Plan>, String> {
        let DeviceModule {
            graph: fused,
            options,
            packed,
            interleaved,
            ..
        } = module;

        if let Some(node) = fused.nodes().iter().find(|n| {
            let lce = matches!(n.primitive, Primitive::LinearCrossEntropy)
                && crate::codegen::dot_general::cuda::supports(
                    fused.type_of(n.inputs[0]),
                    fused.type_of(n.inputs[1]),
                    fused.type_of(n.inputs[2]),
                );

            !matches!(
                n.primitive,
                Primitive::Fusion { .. }
                    | Primitive::FusionOutput { .. }
                    | Primitive::Reshape { .. }
                    | Primitive::Concatenate { in_place: true, .. }
            ) && !matmul(&fused, n)
                && !lce
        }) {
            return Err(format!(
                "{}: the CUDA (CuTe DSL) backend has no kernel for it yet; turn \
                 config.compiler.use_triton_backend on to run it on Triton",
                node.primitive.name()
            ));
        }

        let config = &options.config;

        let plan = PlanOptions {
            scratch: Some(scratch_bytes),
            ..plan_options(&fused, options, config, &packed, Vec::new())
        };
        let mut plan = CpuPlan::compile_with(&fused, &plan);
        plan.packed = packed;
        plan.interleaved = interleaved;
        let mut plan = crate::codegen::devices::cuda::codegen(plan, options, device.index())?;

        if config.autotune || crate::autotune::forcing() {
            let tuner = Autotuner {
                timer: CudaTimer { device },
                autotune: config.autotune,
            };

            tuner.tune_steps(&mut plan)?;
        }

        Ok(Box::new(plan))
    }
}
