use std::collections::HashMap;
use std::fmt::Write;
use std::sync::{Arc, Mutex, PoisonError};

use super::ElementwiseCodegen;
use crate::TensorOptions;
use crate::codegen::devices::triton as codegen;
use crate::codegen::devices::triton::ROW;
use crate::codegen::devices::triton::*;
use crate::codegen::devices::triton::{Kernel, Template};
use crate::codegen::dynamic_slice::DynamicSliceCodegen;
use crate::codegen::emitter::Emit;
use crate::codegen::emitter::triton::Emitter;
use crate::codegen::fusion::COMBINE;
use crate::codegen::kinds::{combine_root, reduction_root};
use crate::codegen::layout::{LayoutCodegen, transpose_tiling};
use crate::codegen::reduction::triton::combine_blocks;
use crate::codegen::row::triton::{row_count, row_groups, row_looped};
use crate::codegen::store::triton::load;
use crate::codegen::store::triton::store;
use crate::graph::{Graph, TensorType};
use crate::graph::{Primitive, UPDATES};
use crate::graph_compiler::passes::horizontal::{cuda_sm_count, independent_segments};
use crate::plan::step::Tensors as StepTensors;
use crate::plan::step::triton::layouts;
use crate::plan::{StepBase, TritonStep};
use crate::runtime::kernel::triton::{Function, Launches, launch};
use crate::{DType, Scalar, Tensor};

impl ElementwiseCodegen for Triton {
    type Code = (String, String);
    type Schedule = Tensors;

    fn elementwise(
        body: &Graph,
        by_value: &[bool],
        _: &HashMap<usize, (usize, Vec<usize>)>,
        layouts: &Tensors,
    ) -> Result<(String, String), String> {
        let segments = independent_segments(
            body,
            2 * cuda_sm_count(0),
            LOOP_CONFIGS[UNTUNED_LOOP].block_size,
        );
        let mut emitter = Emitter::new(body, by_value);
        emitter.mask = "MASK".into();

        // Statements computing and storing the outputs at `k`, then the ones computing them.
        let stored = |emitter: &mut Emitter, k: &[usize]| {
            let stores: String = k
                .iter()
                .map(|&k| {
                    let result = emitter.value(body.outputs()[k], "BLOCK".into());

                    match k {
                        0 => format!("    STORE(out, BLOCK, {result}, MASK)\n"),
                        k => format!("    STORE{k}(out{k}, BLOCK, {result}, MASK)\n"),
                    }
                })
                .collect::<Vec<_>>()
                .concat();

            std::mem::take(&mut emitter.lines) + &stores
        };

        let code = match segments.as_slice() {
            [(_, k)] => stored(&mut emitter, k),
            _ => {
                let mut code = String::new();

                for (s, (_, k)) in segments.iter().enumerate() {
                    let branch = match s {
                        0 => "if SEGMENT == 0".to_string(),
                        s => format!("elif SEGMENT == {s}"),
                    };

                    // Values computed in another branch aren't defined in this one.
                    emitter.values.clear();
                    emitter.indices.clear();

                    let statements: String = stored(&mut emitter, k)
                        .lines()
                        .map(|line| format!("    {line}\n"))
                        .collect();

                    write!(code, "    {branch}:\n{statements}").unwrap();
                }

                code
            }
        };

        Ok(body_function(
            "elementwise",
            layouts,
            "BLOCK, MASK, SEGMENT: tl.constexpr",
            &code,
        ))
    }
}

struct Utility {
    kernel: Kernel,
    functions: Vec<Function>,
    launches: Launches,
}

fn utility(layouts: &[&Tensor], make: impl FnOnce() -> (Kernel, Vec<Function>)) -> Arc<Utility> {
    type Layout = (DType, Vec<usize>, Vec<usize>);
    static UTILITIES: Mutex<Option<HashMap<Vec<Layout>, Arc<Utility>>>> = Mutex::new(None);

    let key: Vec<Layout> = layouts
        .iter()
        .map(|t| (t.dtype(), t.shape().to_vec(), t.strides().to_vec()))
        .collect();

    let mut cache = UTILITIES.lock().unwrap_or_else(PoisonError::into_inner);
    let cache = cache.get_or_insert_with(HashMap::new);

    cache
        .entry(key)
        .or_insert_with(|| {
            let (kernel, functions) = make();

            Arc::new(Utility {
                kernel,
                functions,
                launches: Launches::default(),
            })
        })
        .clone()
}

pub(crate) fn fill(t: &Tensor, value: Scalar) -> Result<(), String> {
    let fill = utility(&[t], || {
        let (name, source) = codegen::fill(t.dtype());

        let kernel = Kernel {
            name,
            source,
            by_value: vec![true],
            lanes: 1,
            splits: 1,
            segments: Vec::new(),
            template: None,
        };

        let store = Function::new("STORE", store(t.shape(), t.strides()));
        (kernel, vec![store])
    });

    let bits = Tensor::from_slice(&[codegen::bits(t.dtype(), value)], DType::U64);

    launch(
        &fill.kernel,
        &LOOP_CONFIGS[UNTUNED_LOOP],
        &fill.functions,
        &fill.launches,
        &[bits],
        t,
        t.numel(),
    )
}

pub(crate) fn copy(dst: &Tensor, src: &Tensor) -> Result<(), String> {
    let copy = utility(&[dst, src], || {
        let mut body = Graph::new();
        let x = body.input(TensorType::new(src.dtype(), src.shape()));
        body.set_outputs(&[x]).expect("the copied value");

        let layouts = codegen::Tensors {
            inputs: vec![Some((src.shape().to_vec(), src.strides().to_vec()))],
            outputs: vec![(dst.shape().to_vec(), dst.strides().to_vec())],
        };

        let generated = codegen::Triton::elementwise(&body, &[false], &HashMap::new(), &layouts)
            .expect("a Triton loop of a copy");

        let kernel = Kernel {
            name: generated.0.clone(),
            source: String::new(),
            by_value: vec![false],
            lanes: 1,
            splits: 1,
            segments: Vec::new(),
            template: Some(Template::Elementwise),
        };

        let functions = vec![Function::new("BODY", generated)];

        (kernel, functions)
    });

    launch(
        &copy.kernel,
        &LOOP_CONFIGS[UNTUNED_LOOP],
        &copy.functions,
        &copy.launches,
        std::slice::from_ref(src),
        dst,
        dst.numel(),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopConfig {
    pub block_size: usize,
    pub warps: usize,
}

const BLOCK_SIZES: [usize; 9] = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192];
const WARPS: [usize; 4] = [4, 8, 16, 32];

pub(crate) const LOOP_CONFIGS: [LoopConfig; BLOCK_SIZES.len() * WARPS.len()] = {
    let mut configs = [LoopConfig {
        block_size: 0,
        warps: 0,
    }; BLOCK_SIZES.len() * WARPS.len()];

    let mut i = 0;

    while i < configs.len() {
        configs[i] = LoopConfig {
            block_size: BLOCK_SIZES[i / WARPS.len()],
            warps: WARPS[i % WARPS.len()],
        };

        i += 1;
    }

    configs
};

pub(crate) const UNTUNED_LOOP: usize = 5 * WARPS.len();

pub(crate) fn loop_configs(lanes: usize) -> Vec<LoopConfig> {
    let fitting: Vec<LoopConfig> = LOOP_CONFIGS
        .into_iter()
        .filter(|c| c.block_size >= lanes)
        .collect();

    match fitting.is_empty() {
        true => WARPS
            .iter()
            .map(|&warps| LoopConfig {
                block_size: lanes,
                warps,
            })
            .collect(),
        false => fitting,
    }
}

pub(crate) fn untuned_loop(lanes: usize) -> LoopConfig {
    let config = LOOP_CONFIGS[UNTUNED_LOOP];

    LoopConfig {
        block_size: config.block_size.max(lanes),
        ..config
    }
}

crate::autotune::python::config_class! {
    PyTritonLoopConfig(LoopConfig) = "TritonLoopConfig" {
        block_size: usize,
        warps: usize,
    }

    #[staticmethod]
    #[pyo3(signature = (lanes=None))]
    fn candidates(lanes: Option<usize>) -> Vec<Self> {
        match lanes {
            Some(lanes) => loop_configs(lanes),
            None => LOOP_CONFIGS.to_vec(),
        }
        .into_iter()
        .map(PyTritonLoopConfig)
        .collect()
    }
}

pub(crate) struct Loop;

impl crate::codegen::kernel::Kernel for Loop {
    type Step = TritonStep;
    type Buffers = StepTensors;
    type Config = LoopConfig;

    fn configs(&self, step: &TritonStep) -> Vec<LoopConfig> {
        let Some(kernel) = step.code.as_ref() else {
            return Vec::new();
        };

        // Scatter-add timings on zeroed indices would measure contention, not kernel throughput.
        if let Some(Template::ScatterAdd { .. }) = kernel.template {
            return Vec::new();
        }

        loop_configs(kernel.lanes.max(kernel.splits.next_power_of_two()))
    }

    fn run(
        &self,
        step: &TritonStep,
        config: Option<&LoopConfig>,
        (inputs, out, outs, scratch): &StepTensors,
    ) -> Result<(), String> {
        let kernel = step.code.as_ref().expect("a loop step's generated kernel");
        let (inputs, outs): (&[Tensor], &[Tensor]) = (inputs, outs);

        // A fusion's other outputs follow its inputs, each with its own store.
        let outs: &[Tensor] = match &step.primitive {
            Primitive::Fusion { .. } => outs,
            _ => &[],
        };

        if let Primitive::ScatterAdd { .. } = step.primitive
            && out.dtype() == DType::Bool
        {
            return Err(format!(
                "{}: booleans have no sum to scatter-add",
                step.label
            ));
        }
        let key = layouts(inputs.iter().chain([out]).chain(outs));

        let helpers = step
            .memo
            .get(key, || Ok(loop_helpers(step, kernel, inputs, out, outs)))?;

        let (functions, launches) = (&helpers.functions, &helpers.launches);

        // A split-K combine's epilogue may update operands (KV caches) in place.
        if let Primitive::Fusion { name, body, .. } = &step.primitive
            && name == COMBINE
        {
            crate::codegen::dot_general::triton::launch::hold_operands(body, inputs, out, outs)?;
        }

        let inputs: &[Tensor] = &[inputs, outs].concat();
        let untuned = untuned_loop(kernel.lanes);
        let config = config.unwrap_or(&untuned);
        // A looped row kernel walks one row a program, a block of it at a time; one with column
        // partials one group of rows a program; a tiled transpose one tile a program.
        let looped;

        let kernel = match &step.primitive {
            Primitive::Fusion { name, body, .. }
                if name == ROW && (row_looped(body) || row_groups(body).is_some())
                    || name == COMBINE
                    || name != ROW && transpose_tiling(body).is_some() =>
            {
                looped = Kernel {
                    lanes: config.block_size,
                    ..kernel.clone()
                };

                &looped
            }
            _ => kernel,
        };

        // Grid size: outputs, or a row fusion's rows (its row groups with partials), or a tiled
        // transpose's tiles, or a split-K combine's blocks, or lines for a scan (a scatter-add sizes its own
        // launches).
        let n = match &step.primitive {
            Primitive::Fusion { name, body, .. } if name == COMBINE => {
                combine_root(body).map(|root| combine_blocks(body, root))
            }
            Primitive::Fusion { name, body, .. } if name == ROW => {
                Some(row_groups(body).unwrap_or(row_count(body)))
            }
            Primitive::Fusion { body, .. } if transpose_tiling(body).is_some() => {
                transpose_tiling(body).map(|tiling| tiling.tiles())
            }
            Primitive::Cumsum { axis, .. } => out.numel().checked_div(out.shape()[*axis]),
            Primitive::DynamicUpdateSlice => Some(inputs[1].numel()),
            Primitive::Fusion { name, .. } if name == UPDATES => Some(inputs[1].numel()),
            _ => Some(out.numel()),
        };

        // In-place ops start from a copy of their operand.
        let updates = matches!(&step.primitive, Primitive::Fusion { name, .. } if name == UPDATES);

        if (updates
            || matches!(
                step.primitive,
                Primitive::DynamicUpdateSlice | Primitive::ScatterAdd { .. }
            ))
            && out.data_ptr() != inputs[0].data_ptr()
        {
            copy(out, &inputs[0])?;
        }

        if let Some(Template::ScatterAdd { .. }) = kernel.template {
            return crate::codegen::scatter_add::triton::launch::run(kernel, launches, inputs, out);
        }

        let n = n.unwrap_or(0);

        if kernel.splits == 1 {
            return launch(kernel, config, functions, launches, inputs, out, n);
        }

        // A split reduction writes per-split partials, then a second kernel combines them into `out`.
        let Primitive::Fusion { body, .. } = &step.primitive else {
            unreachable!("a split reduction")
        };

        let reduced = reduction_root(body).expect("a reduction").output;

        let dtype = body.type_of(reduced).dtype;
        let options = TensorOptions::new().dtype(dtype).device(out.device());
        let want = n * kernel.splits;

        // Use workspace scratch to avoid per-launch cudaFree sync inside autotuning windows.
        let partials = match scratch {
            Some(s) if s.numel() >= want * dtype.size_of() => s.view_bytes(0, dtype, &[want]),
            _ => unsafe { Tensor::empty(&[want], options) },
        };
        // The first pass also writes the fusion's other outputs; the second only the result.
        launch(kernel, config, functions, launches, inputs, &partials, n)?;

        let last = Kernel {
            name: format!("{}_final", kernel.name),
            source: kernel.source.clone(),
            by_value: [kernel.by_value.as_slice(), &[false]].concat(),
            lanes: kernel.splits.next_power_of_two(),
            splits: 1,
            segments: Vec::new(),
            template: None,
        };

        let inputs = [inputs, std::slice::from_ref(&partials)].concat();

        let finals: Vec<Function> = functions
            .iter()
            .filter(|f| f.param == "STORE" || !f.param.starts_with("STORE"))
            .cloned()
            .collect();

        launch(&last, config, &finals, launches, &inputs, out, n)
    }
}

pub(crate) fn scratch_bytes(p: &Primitive, output: &TensorType) -> usize {
    let Primitive::Fusion { body, .. } = p else {
        return 0;
    };

    let Some(root) = reduction_root(body) else {
        return 0;
    };

    let splits = crate::codegen::reduction::triton::splits_for(body, root);

    if splits <= 1 {
        return 0;
    }

    // The grid of the first pass, sized as `run` sizes it.
    let n = match p {
        Primitive::Fusion { name, .. } if name == COMBINE => {
            combine_root(body).map_or(0, |r| combine_blocks(body, r))
        }
        Primitive::Fusion { name, .. } if name == ROW => {
            row_groups(body).unwrap_or_else(|| row_count(body))
        }
        _ if transpose_tiling(body).is_some() => transpose_tiling(body).map_or(0, |t| t.tiles()),
        _ => output.numel(),
    };

    n * splits * body.type_of(root.output).dtype.size_of()
}

struct Helpers {
    functions: Vec<Function>,
    launches: Launches,
}

fn loop_helpers(
    step: &StepBase,
    kernel: &Kernel,
    inputs: &[Tensor],
    out: &Tensor,
    outs: &[Tensor],
) -> Helpers {
    // A scatter-add's kernel is fixed: its tensors are contiguous, as it reads no strided inputs.
    if let Some(Template::ScatterAdd { .. }) = kernel.template {
        return Helpers {
            functions: Vec::new(),
            launches: Launches::default(),
        };
    }

    // A scan's kernel is fixed too, its tensors loaded and stored through the helpers below.
    if let Some(template) = kernel.template.filter(|t| !matches!(t, Template::Scan(_))) {
        let owned = |t: &Tensor| (t.shape().to_vec(), t.strides().to_vec());

        let layouts = codegen::Tensors {
            inputs: inputs
                .iter()
                .zip(&kernel.by_value)
                .map(|(t, &scalar)| (!scalar).then(|| owned(t)))
                .collect(),
            outputs: std::iter::once(out).chain(outs).map(owned).collect(),
        };

        let generated = match (template, &step.primitive) {
            (Template::Elementwise, Primitive::Fusion { body, .. }) => {
                codegen::Triton::elementwise(body, &kernel.by_value, &HashMap::new(), &layouts)
                    .expect("a Triton kernel of every elementwise body")
            }
            (Template::Transpose { .. }, Primitive::Fusion { body, .. }) => {
                codegen::Triton::transpose(body, &kernel.by_value, &layouts)
                    .expect("a Triton kernel of every tiled transpose")
            }
            (Template::DynamicUpdateSlice, Primitive::Fusion { body, .. }) => {
                codegen::Triton::updates(body, &layouts)
                    .expect("a Triton kernel of every updates body")
            }
            (Template::DynamicUpdateSlice, _) => codegen::Triton::update(
                &step.inputs[0].1,
                &step.inputs[1].1,
                &kernel.by_value,
                &layouts,
            )
            .expect("a Triton kernel of every dynamic_update_slice"),
            _ => unreachable!("a templated kernel's fusion"),
        };

        return Helpers {
            functions: vec![Function::new("BODY", generated)],
            launches: Launches::default(),
        };
    }

    let mut functions: Vec<Function> = inputs
        .iter()
        .enumerate()
        .filter(|&(k, _)| !kernel.by_value[k])
        .map(|(k, t)| Function::new(format!("LOAD{k}"), load(t.shape(), t.strides())))
        .collect();

    functions.push(Function::new("STORE", store(out.shape(), out.strides())));

    for (k, t) in outs.iter().enumerate() {
        functions.push(Function::new(
            format!("STORE{}", k + 1),
            store(t.shape(), t.strides()),
        ));
    }

    Helpers {
        functions,
        launches: Launches::default(),
    }
}
