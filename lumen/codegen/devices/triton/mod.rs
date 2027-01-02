use crate::DType;
use crate::autotune::Autotuner;
use crate::codegen::attention::triton::FlashAttention;
use crate::codegen::dot_general::triton::Gemm;
use crate::codegen::elementwise::triton::Loop;
use crate::codegen::fusion::COMBINE;
pub(crate) use crate::codegen::fusion::ROW;
use crate::codegen::kernel::Runner;
use crate::codegen::kinds::{combine_root, gemm_dot, reduction_root};
use crate::codegen::layout::{TILE, transpose_tiling};
use crate::codegen::reduction::ReductionCodegen;
use crate::codegen::row::RowCodegen;
use crate::codegen::scan::triton::Scan;
use crate::codegen::scan::triton::scan;
use crate::codegen::scatter_add::triton::atomic_add;
use crate::codegen::scatter_add::triton::launch::Scatter;
use crate::codegen::store::triton::{load, store};
use crate::graph::{Primitive, TensorType, UPDATES};
use crate::graph_compiler::device::{Device, DeviceModule};
use crate::graph_compiler::passes::horizontal::{cuda_sm_count, independent_segments, segments};
use crate::graph_compiler::{Options, PlanOptions, plan_options, positions};
use crate::plan::step::triton::{Collective, TritonTimer, Unsupported, Wait};
use crate::plan::{Buffer, CpuPlan, Plan, Step as _, StepBase, TritonPlan, TritonStep};
use crate::tensor::dtype::dispatch_dtype;
use crate::tensor::storage::as_bytes;
use crate::{Element, Scalar};
use indoc::formatdoc;
use std::fmt::Write;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

pub(crate) struct Triton;

pub(crate) fn triton_type(dtype: DType) -> Option<&'static str> {
    use DType::*;

    Some(match dtype {
        Bool => "tl.int1",
        U8 => "tl.uint8",
        U16 => "tl.uint16",
        U32 => "tl.uint32",
        U64 => "tl.uint64",
        I8 => "tl.int8",
        I16 => "tl.int16",
        I32 => "tl.int32",
        I64 => "tl.int64",
        F16 => "tl.float16",
        BF16 => "tl.bfloat16",
        F32 => "tl.float32",
        F64 => "tl.float64",
        _ => return None,
    })
}

pub(crate) fn params(by_value: &[bool], extra: Option<&str>, stores: usize) -> String {
    let inputs = (0..by_value.len())
        .map(|k| format!("in{k}"))
        .chain(extra.map(String::from));

    let loads = (0..by_value.len())
        .filter(|&k| !by_value[k])
        .map(|k| format!("LOAD{k}: tl.constexpr"));

    inputs
        .chain(["out".into(), "n".into()])
        .chain(loads)
        .chain((0..stores).map(|k| match k {
            0 => "STORE: tl.constexpr".into(),
            k => format!("STORE{k}: tl.constexpr"),
        }))
        .chain(["BLOCK_SIZE: tl.constexpr".into()])
        .map(|p| format!("    {p},\n"))
        .collect()
}

pub(crate) fn fill(dtype: DType) -> (String, String) {
    let value = match dtype {
        DType::Bool => "bits != 0".to_string(),
        _ => format!(
            "tl.full([], bits, {}).to({}, bitcast=True)",
            raw_type(dtype),
            triton_type(dtype).expect("a Triton dtype")
        ),
    };

    let source = formatdoc!(
        "
        @triton.jit
        def NAME(bits, out, n, STORE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
            j = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            STORE(out, j, {value}, j < n)
        "
    );

    named("fill", source)
}

pub(crate) type Owned = (Vec<usize>, Vec<usize>);

pub(crate) struct Tensors {
    pub(crate) inputs: Vec<Option<Owned>>,
    pub(crate) outputs: Vec<Owned>,
}

pub(crate) fn body_function(
    kind: &str,
    layouts: &Tensors,
    params: &str,
    code: &str,
) -> (String, String) {
    let (inputs, outputs) = (layouts.inputs.len(), layouts.outputs.len());
    let mut helpers = String::new();

    for (k, layout) in layouts.inputs.iter().enumerate() {
        if let Some((shape, strides)) = layout {
            let (name, source) = load(shape, strides);
            helpers += &source.replace(&format!("def {name}("), &format!("def LOAD{k}("));
            helpers += "\n";
        }
    }

    for (k, (shape, strides)) in layouts.outputs.iter().enumerate() {
        let (name, source) = store(shape, strides);

        let param = match k {
            0 => "STORE".to_string(),
            k => format!("STORE{k}"),
        };

        helpers += &source.replace(&format!("def {name}("), &format!("def {param}("));
        helpers += "\n";
    }

    let mut bind: String = (0..inputs)
        .map(|k| format!("    in{k} = EXTRA[{k}]\n"))
        .collect();

    for k in 1..outputs {
        writeln!(bind, "    out{k} = EXTRA[{}]", inputs + k - 1).unwrap();
    }

    writeln!(bind, "    out = EXTRA[{}]", inputs + outputs - 1).unwrap();

    named(
        kind,
        format!("{helpers}@triton.jit\ndef NAME(EXTRA, {params}):\n{bind}{code}"),
    )
}

pub(crate) fn bits(dtype: DType, value: Scalar) -> u64 {
    let bytes = dispatch_dtype!(dtype, T => as_bytes(std::slice::from_ref(&T::from_scalar(value))).to_vec());

    bytes
        .iter()
        .rev()
        .fold(0u64, |acc, &b| (acc << 8) | b as u64)
}

pub(crate) fn named(kind: &str, source: String) -> (String, String) {
    let mut hasher = DefaultHasher::new();
    source.hash(&mut hasher);
    let name = format!("{kind}_{:016x}", hasher.finish());
    (name.clone(), source.replace("NAME", &name))
}

fn raw_type(dtype: DType) -> &'static str {
    match dtype.size_of() {
        1 => "tl.uint8",
        2 => "tl.uint16",
        4 => "tl.uint32",
        _ => "tl.uint64",
    }
}

pub(crate) fn constant(dtype: DType, value: Scalar) -> String {
    let (bits, raw) = (bits(dtype, value), raw_type(dtype));

    match dtype {
        DType::Bool => format!("tl.full([], {}, tl.int1)", (bits != 0) as u8),
        _ => format!(
            "tl.full([], {bits:#x}, {raw}).to({}, bitcast=True)",
            triton_type(dtype).expect("a Triton dtype")
        ),
    }
}

pub(crate) fn indented(lines: &str) -> String {
    lines.lines().map(|l| format!("    {l}\n")).collect()
}

#[derive(Debug, Clone)]
pub struct Kernel {
    pub name: String,
    pub source: String,
    pub by_value: Vec<bool>,
    pub lanes: usize,
    pub splits: usize,
    /// Per-segment element counts for horizontal fusions; empty when all outputs share one count.
    pub segments: Vec<usize>,
    /// Fixed template kernel when `source` is empty and `BODY` is generated per layout at launch.
    pub template: Option<Template>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Template {
    Elementwise,
    Horizontal,
    Transpose {
        a: usize,
        b: usize,
    },
    DynamicUpdateSlice,
    CrossEntropyCombine {
        tiles: usize,
    },
    ScatterAdd {
        outer: usize,
        length: usize,
        after: usize,
        picks: usize,
        kernel: Scatter,
    },
    Scan(Scan),
}

impl Template {
    pub fn kernel(self) -> (&'static str, &'static str) {
        match self {
            Template::Elementwise => (
                "lumen.codegen.elementwise.triton.kernel",
                "elementwise_kernel",
            ),
            Template::Horizontal => (
                "lumen.codegen.horizontal.triton.kernel",
                "horizontal_kernel",
            ),
            Template::Transpose { .. } => {
                ("lumen.codegen.layout.triton.kernel", "transpose_kernel")
            }
            Template::DynamicUpdateSlice => (
                "lumen.codegen.dynamic_slice.triton.kernel",
                "dynamic_update_slice_kernel",
            ),
            Template::CrossEntropyCombine { .. } => (
                "lumen.codegen.dot_general.triton.linear_cross_entropy_kernel",
                "cross_entropy_combine_kernel",
            ),
            Template::ScatterAdd { kernel, .. } => {
                ("lumen.codegen.scatter_add.triton.kernel", kernel.name())
            }
            Template::Scan(_) => ("lumen.codegen.scan.triton.kernel", "scan_kernel"),
        }
    }

    pub fn constexprs(self, n: usize, segments: &[usize]) -> Vec<(&'static str, Constexpr)> {
        match self {
            Template::Elementwise => vec![("N", Constexpr::Int(n))],
            Template::Horizontal => {
                let segments = match segments {
                    [] => vec![n],
                    segments => segments.to_vec(),
                };

                vec![("SEGMENTS", Constexpr::Ints(segments))]
            }
            Template::Transpose { a, b } => vec![
                ("A", Constexpr::Int(a)),
                ("B", Constexpr::Int(b)),
                ("TILE", Constexpr::Int(TILE)),
            ],
            Template::DynamicUpdateSlice => vec![("N", Constexpr::Int(n))],
            Template::CrossEntropyCombine { tiles } => {
                vec![("N", Constexpr::Int(n)), ("TILES", Constexpr::Int(tiles))]
            }
            Template::ScatterAdd {
                outer,
                length,
                after,
                picks,
                ..
            } => vec![
                ("N", Constexpr::Int(n)),
                ("OUTER", Constexpr::Int(outer)),
                ("LENGTH", Constexpr::Int(length)),
                ("AFTER", Constexpr::Int(after)),
                ("PICKS", Constexpr::Int(picks)),
            ],
            Template::Scan(scan) => vec![
                ("N", Constexpr::Int(n)),
                ("LENGTH", Constexpr::Int(scan.length)),
                ("INNER", Constexpr::Int(scan.inner)),
                ("LANES", Constexpr::Int(scan.lanes)),
                ("ROWS", Constexpr::Int(scan.rows.into())),
                ("REVERSE", Constexpr::Int(scan.reverse.into())),
                ("ACCUM_DTYPE", Constexpr::DType(scan.accum_dtype)),
            ],
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Constexpr {
    Int(usize),
    Ints(Vec<usize>),
    DType(DType),
}

pub(crate) fn codegen(plan: CpuPlan, options: &Options) -> Result<TritonPlan, String> {
    let deterministic = options.config.deterministic;

    plan.map(|step| {
        let code = loop_kernel(&step, deterministic)?;
        let base = step.into_base();
        let kernel = kernel_of(&base, code.is_some());
        Ok(TritonStep::new(base, code, kernel))
    })
}

fn kernel_of(
    step: &StepBase,
    looped: bool,
) -> Arc<dyn Runner<TritonStep, crate::plan::step::Tensors>> {
    match &step.primitive {
        p if crate::codegen::attention::triton::launch::is_attention(p) => Arc::new(FlashAttention),
        _ if crate::codegen::dot_general::triton::launch::is_gemm(step) => Arc::new(Gemm),
        p if p.is_collective() => Arc::new(Collective),
        Primitive::DeviceWait | Primitive::HostWait => Arc::new(Wait),
        Primitive::Fusion { .. }
        | Primitive::Cumsum { .. }
        | Primitive::DynamicUpdateSlice
        | Primitive::ScatterAdd { .. }
            if looped =>
        {
            Arc::new(Loop)
        }
        _ => Arc::new(Unsupported),
    }
}

fn templated(kind: &str, key: &str) -> String {
    use std::hash::{Hash, Hasher};

    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut hasher);
    format!("{kind}_{:016x}", hasher.finish())
}

pub(crate) fn loop_kernel(step: &StepBase, deterministic: bool) -> Result<Option<Kernel>, String> {
    let by_value: Vec<bool> = step
        .inputs
        .iter()
        .map(|(b, _)| matches!(b, Buffer::Scalar(_)))
        .collect();

    let atomic = !deterministic && atomic_add(step.output.1.dtype);

    let (name, source, lanes, splits) = match &step.primitive {
        Primitive::Fusion { name, body, .. } if name == UPDATES => (
            templated("dynamic_update_slice", &body.to_string()),
            String::new(),
            1,
            1,
        ),
        Primitive::Fusion { body, .. } if gemm_dot(body).is_some() => return Ok(None),
        Primitive::Fusion { name, body, .. } if name == ROW => {
            let r =
                Triton::row(body, &by_value, &()).map_err(|e| format!("{}: {e}", step.label))?;

            (r.name, r.source, r.lanes, r.splits)
        }
        Primitive::Fusion { name, body, .. } if name == COMBINE => {
            let root = combine_root(body).expect("a split-K combine's sum");
            let r = crate::codegen::reduction::triton::split_k_combine(body, &by_value, root)
                .map_err(|e| format!("{}: {e}", step.label))?;

            (r.name, r.source, r.lanes, r.splits)
        }
        Primitive::Fusion { name, body, .. } => match reduction_root(body) {
            Some(root) => {
                let r = Triton::reduction(body, &by_value, root)
                    .map_err(|e| format!("{}: {e}", step.label))?;

                (r.name, r.source, r.lanes, r.splits)
            }
            None if transpose_tiling(body).is_none()
                && (name == crate::codegen::fusion::HORIZONTAL || segments(body).len() > 1) =>
            {
                (
                    templated("horizontal", &body.to_string()),
                    String::new(),
                    1,
                    1,
                )
            }
            None => (
                templated("elementwise", &body.to_string()),
                String::new(),
                1,
                1,
            ),
        },
        Primitive::Cumsum { .. } => (
            templated(
                "scan",
                &format!("{:?} {}", step.primitive, step.inputs[0].1),
            ),
            String::new(),
            scan(step)?.lanes,
            1,
        ),
        Primitive::DynamicUpdateSlice => {
            let types: Vec<String> = step.inputs.iter().map(|(_, t)| t.to_string()).collect();

            (
                templated("dynamic_update_slice", &format!("{types:?} {by_value:?}")),
                String::new(),
                1,
                1,
            )
        }
        Primitive::ScatterAdd { .. } => {
            let types: Vec<String> = step.inputs.iter().map(|(_, t)| t.to_string()).collect();

            let kind = match atomic {
                true => "scatter_add_atomic",
                false => "scatter_add_sorted",
            };

            (
                templated(kind, &format!("{:?} {types:?}", step.primitive)),
                String::new(),
                1,
                1,
            )
        }
        _ => return Ok(None),
    };

    let concat_parts = |body: &crate::graph::Graph| -> Option<Vec<usize>> {
        crate::codegen::horizontal::triton::concat_segments(body)
            .map(|(_, parts)| parts.into_iter().map(|(_, n)| n).collect())
    };

    let segments = match &step.primitive {
        Primitive::Fusion { name, body, .. }
            if name != ROW && name != COMBINE && reduction_root(body).is_none() =>
        {
            match transpose_tiling(body) {
                Some(_) => segments(body),
                None if name == crate::codegen::fusion::HORIZONTAL || segments(body).len() > 1 => {
                    independent_segments(
                        body,
                        2 * cuda_sm_count(0),
                        crate::codegen::elementwise::triton::LOOP_CONFIGS
                            [crate::codegen::elementwise::triton::UNTUNED_LOOP]
                            .block_size,
                    )
                }
                None => concat_parts(body)
                    .map(|ps| ps.into_iter().map(|n| (n, Vec::new())).collect())
                    .unwrap_or_default(),
            }
        }
        _ => Vec::new(),
    };

    let segments = match segments.len() {
        0 | 1 => Vec::new(),
        _ => segments.into_iter().map(|(numel, _)| numel).collect(),
    };

    let template = match &step.primitive {
        Primitive::Cumsum { .. } => Some(Template::Scan(scan(step)?)),
        Primitive::Fusion { name, .. } if name == UPDATES => Some(Template::DynamicUpdateSlice),
        Primitive::DynamicUpdateSlice => Some(Template::DynamicUpdateSlice),
        Primitive::ScatterAdd { axis } => {
            let x = &step.inputs[0].1.shape;

            Some(Template::ScatterAdd {
                outer: x[..*axis].iter().product(),
                length: x[*axis],
                after: x[axis + 1..].iter().product(),
                picks: step.inputs[1].1.numel(),
                kernel: match atomic {
                    true => Scatter::Atomic,
                    false => Scatter::Rows,
                },
            })
        }
        Primitive::Fusion { name, body, .. }
            if name != UPDATES
                && name != ROW
                && name != COMBINE
                && reduction_root(body).is_none() =>
        {
            match transpose_tiling(body) {
                Some(tiling) => Some(Template::Transpose {
                    a: tiling.a,
                    b: tiling.b,
                }),
                None if name == crate::codegen::fusion::HORIZONTAL
                    || crate::graph_compiler::passes::horizontal::segments(body).len() > 1
                    || concat_parts(body).is_some() =>
                {
                    Some(Template::Horizontal)
                }
                None => Some(Template::Elementwise),
            }
        }
        _ => None,
    };

    Ok(Some(Kernel {
        name,
        source,
        by_value,
        lanes,
        splits,
        segments,
        template,
    }))
}

impl Device for Triton {
    const NAME: &'static str = "triton";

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

        let config = &options.config;
        let scalars = positions(&options.scalars);
        let plan = PlanOptions {
            scratch: Some(scratch_bytes),
            ..plan_options(&fused, options, config, &packed, scalars)
        };
        let mut plan = CpuPlan::compile_with(&fused, &plan);
        plan.packed = packed;
        plan.interleaved = interleaved;
        let mut plan = codegen(plan, options)?;

        if config.autotune || crate::autotune::forcing() {
            let tuner = Autotuner {
                timer: TritonTimer { device },
                autotune: config.autotune,
            };

            tuner.tune_steps(&mut plan)?;
        }

        Ok(Box::new(plan))
    }
}

pub(crate) fn scratch_bytes(p: &Primitive, _inputs: &[&TensorType], output: &TensorType) -> usize {
    if let Primitive::Fusion { name, body, .. } = p
        && name == crate::codegen::dot_general::triton::launch::DOT_ROW
        && let Some(layout) = crate::codegen::dot_general::triton::row::tile_scratch(body)
    {
        return layout.bytes;
    }

    crate::codegen::elementwise::triton::scratch_bytes(p, output)
}
