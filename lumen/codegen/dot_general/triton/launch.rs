//! Running GEMM steps (plain dots and dots with fused epilogues) through the Python Triton GEMM kernel.

use crate::codegen::devices::triton::{Kernel, Triton};
use crate::codegen::dot_general::GemmCodegen;
use crate::codegen::dot_general::triton::cross_entropy;
use crate::codegen::dot_general::triton::{self as codegen, CONFIGS, Config, UNTUNED};
use crate::codegen::elementwise::triton::untuned_loop;
pub(crate) use crate::codegen::fusion::DOT_ROW;
use crate::codegen::kinds::row_reductions;
use crate::codegen::store::triton::{load, store};
use crate::graph::{Graph, Node, Primitive};
use crate::plan::Buffer;
use crate::plan::StepBase;
use crate::plan::step::triton::layouts;
use crate::runtime::kernel::triton::{Function, Launches, launch as launch_loop};
use crate::tensor::contiguous_strides;
use crate::{DType, Tensor, TensorOptions};

/// Launches the Triton GEMM on `[lhs, rhs, out]` with `[batch, m, k, n]` sizes, the tile config, the
/// generated prologue/epilogue jit functions (their compiled kernels kept in the launches) and the
/// epilogue's extra operands; with `gemv`, the matrix-vector kernel (`gemv_kernel.py`) instead.
pub type Gemm = fn(
    tensors: [&Tensor; 3],
    sizes: [usize; 4],
    accum_dtype: DType,
    config: &Config,
    functions: &[Function],
    launches: &Launches,
    epilogue: &Epilogue,
    gemv: bool,
) -> Result<(), String>;

/// Extra operands of a fused epilogue.
pub struct Epilogue<'a> {
    /// The fusion's inputs then its secondary outputs, passed to the epilogue in `EXTRA`.
    pub tensors: &'a [Tensor],
    /// Indices of `tensors` passed by value as scalars.
    pub scalars: &'a [usize],
    /// How the kernel shapes its accumulator for the epilogue.
    pub flags: codegen::EpilogueFlags,
}

/// Name of a fusion of a matmul and the normalization row reading its product.

/// A tensor's shape and strides.
fn layout(t: &Tensor) -> (&[usize], &[usize]) {
    (t.shape(), t.strides())
}

/// The combine pass of a wide `dot_row` fusion, generated once per layout.
struct WideCombine {
    kernel: Kernel,
    functions: Vec<Function>,
    launches: Launches,
    /// Indices into the step's `inputs` that the combine reads.
    inputs: Vec<usize>,
    /// Output indices (into `[out, outs...]`) written by the partials pass.
    early: Vec<usize>,
    /// Output index read as the cut (`Cut::Output`), if any.
    read: Option<usize>,
    /// Leading reduction indices (into `row_reductions(body)`) reduced per tile.
    tiled: Vec<usize>,
    cut: codegen::row::Cut,
    rows: usize,
    width: usize,
    tiles: usize,
    looped: bool,
}

/// What a GEMM step's launch needs beyond its tensors and tile, generated from their layouts.
struct Prepared {
    /// The prologues and epilogue.
    functions: Vec<Function>,
    /// `[batch, m, k, n]`.
    sizes: [usize; 4],
    flags: codegen::EpilogueFlags,
    /// Fusion inputs passed by value.
    scalars: Vec<usize>,
    accum: DType,
    launches: Launches,
    /// The combine pass, for a wide `dot_row` fusion.
    combine: Option<WideCombine>,
}

/// Generates a wide `dot_row` step's combine kernel and its layout-specific load/store helpers.
fn prepare_combine(
    body: &Graph,
    dot: &Node,
    by_value: &[bool],
    inputs: &[Tensor],
    outputs: &[&Tensor],
) -> WideCombine {
    let tiled = codegen::row::tile_reductions(body).expect("a wide row's tile reductions");
    let passes = codegen::row::tile_passes(body).expect("a wide row's passes");
    let cut = codegen::row::cut(body, dot.output);

    let plan = crate::codegen::row::triton::combine_plan(
        body,
        dot.output,
        &tiled,
        cut,
        &passes.early,
        &passes.combine,
        codegen::PARTIAL_WIDTH,
    );

    let mut combine_by_value: Vec<bool> = passes.combine.iter().map(|&i| by_value[i]).collect();

    combine_by_value.resize(
        combine_by_value.len()
            + tiled.len()
            + usize::from(!matches!(cut, codegen::row::Cut::Nothing)),
        false,
    );

    let generated = crate::codegen::row::triton::combine(&plan, &combine_by_value);

    let mut functions: Vec<Function> = Vec::new();
    let mut next = 0;

    for &i in &passes.combine {
        if !by_value[i] {
            functions.push(Function::new(
                format!("LOAD{next}"),
                load(inputs[i].shape(), inputs[i].strides()),
            ));
        }

        next += 1;
    }

    let tile_shape = [plan.rows, plan.tiles];
    let tile_strides = contiguous_strides(&tile_shape);

    for _ in &tiled {
        functions.push(Function::new(
            format!("LOAD{next}"),
            load(&tile_shape, &tile_strides),
        ));
        next += 1;
    }

    let row_shape = [plan.rows, plan.width];
    let row_strides = contiguous_strides(&row_shape);

    match cut {
        codegen::row::Cut::Nothing => {}
        codegen::row::Cut::Dot | codegen::row::Cut::Scratch(_) => {
            functions.push(Function::new(
                format!("LOAD{next}"),
                load(&row_shape, &row_strides),
            ));
        }
        codegen::row::Cut::Output(k) => {
            functions.push(Function::new(
                format!("LOAD{next}"),
                load(outputs[k].shape(), outputs[k].strides()),
            ));
        }
    }

    let late: Vec<&&Tensor> = outputs
        .iter()
        .enumerate()
        .filter(|(k, _)| !passes.early.contains(k))
        .map(|(_, t)| t)
        .collect();

    for (o, t) in late.iter().enumerate() {
        let param = match o {
            0 => "STORE".to_string(),
            o => format!("STORE{o}"),
        };

        functions.push(Function::new(param, store(t.shape(), t.strides())));
    }

    let kernel = Kernel {
        name: generated.name,
        source: generated.source,
        by_value: combine_by_value,
        lanes: generated.lanes,
        splits: generated.splits,
        segments: Vec::new(),
        template: None,
    };

    WideCombine {
        kernel,
        functions,
        launches: Launches::default(),
        inputs: passes.combine,
        early: passes.early,
        read: passes.read,
        tiled,
        cut,
        rows: plan.rows,
        width: plan.width,
        tiles: plan.tiles,
        looped: plan.looped,
    }
}

/// Generates a GEMM step's prologues and epilogue for the layouts of `inputs`, `out` and `outs`.
fn prepare(step: &StepBase, inputs: &[Tensor], out: &Tensor, outs: &[Tensor]) -> Prepared {
    let Primitive::Fusion { name, body, .. } = &step.primitive else {
        let code = codegen::gemm(
            &step.primitive,
            layout(&inputs[0]),
            layout(&inputs[1]),
            layout(out),
        );

        return Prepared {
            functions: vec![
                Function::new("PROLOGUE_A", code.prologue_a),
                Function::new("PROLOGUE_B", code.prologue_b),
                Function::new("EPILOGUE", code.epilogue),
            ],
            sizes: code.sizes,
            flags: codegen::EpilogueFlags {
                group: 1,
                ..codegen::EpilogueFlags::default()
            },
            scalars: Vec::new(),
            accum: accum_dtype(&step.primitive),
            launches: Launches::default(),
            combine: None,
        };
    };

    // A fusion: the dot computes into a contiguous tile and the epilogue writes the fusion's outputs.
    let dot = codegen::gemm_dot(body).expect("a GEMM epilogue's dot");
    let (lhs, rhs) = operands(body, dot, inputs);

    let by_value: Vec<bool> = step
        .inputs
        .iter()
        .map(|(b, _)| matches!(b, Buffer::Scalar(_)))
        .collect();

    let wide = name == DOT_ROW && codegen::row::tile_scratch(body).is_some();
    let all_outputs: Vec<&Tensor> = std::iter::once(out).chain(outs).collect();

    let code = match name.as_str() {
        // A GEMM whose rows a normalization reads: single-tile epilogue, or wide partials pass.
        DOT_ROW => {
            let product = body.type_of(dot.output);
            let contiguous = contiguous_strides(&product.shape);

            let mut code = codegen::gemm(
                &dot.primitive,
                layout(lhs),
                layout(rhs),
                (&product.shape, &contiguous),
            );

            let layouts: Vec<_> = inputs.iter().map(layout).collect();
            let [_, rows, _, cols] = code.sizes;
            let outputs: Vec<_> = all_outputs.iter().copied().map(layout).collect();

            code.epilogue = match wide {
                true => codegen::row::partials_epilogue(
                    body,
                    &by_value,
                    dot,
                    &layouts,
                    &outputs,
                    [rows, cols],
                ),
                false => codegen::row::row_epilogue(
                    body,
                    &by_value,
                    dot,
                    &layouts,
                    &outputs,
                    [rows, cols],
                ),
            };

            code
        }
        _ => {
            let owned = |t: &Tensor| (t.shape().to_vec(), t.strides().to_vec());

            let layouts = codegen::Layouts {
                lhs: owned(lhs),
                rhs: owned(rhs),
                inputs: inputs.iter().map(owned).collect(),
                outputs: all_outputs.iter().copied().map(owned).collect(),
            };

            Triton::gemm(body, dot, &by_value, &layouts).expect("a Triton GEMM of every GEMM body")
        }
    };

    let flags = match name == DOT_ROW {
        true => codegen::EpilogueFlags {
            group: 1,
            ..codegen::EpilogueFlags::default()
        },
        false => codegen::gemm_flags(body, dot),
    };

    let combine = wide.then(|| prepare_combine(body, dot, &by_value, inputs, &all_outputs));

    Prepared {
        functions: vec![
            Function::new("PROLOGUE_A", code.prologue_a),
            Function::new("PROLOGUE_B", code.prologue_b),
            Function::new("EPILOGUE", code.epilogue),
        ],
        sizes: code.sizes,
        flags,
        scalars: (0..inputs.len()).filter(|&k| by_value[k]).collect(),
        accum: accum_dtype(&dot.primitive),
        launches: Launches::default(),
        combine,
    }
}

/// The dot's lhs and rhs among a GEMM fusion's `inputs`.
fn operands<'a>(body: &Graph, dot: &Node, inputs: &'a [Tensor]) -> (&'a Tensor, &'a Tensor) {
    let operand = |k: usize| {
        let at = body.inputs().iter().position(|&v| v == dot.inputs[k]);
        &inputs[at.expect("the dot's operands are the fusion's inputs")]
    };

    (operand(0), operand(1))
}

/// Runs a dot, GEMM-epilogue fusion or linear cross entropy `step` with tile `config` (the untuned one
/// when `None`), its strided prologues and epilogue generated once per layout of its tensors; secondary
/// fusion outputs go in `outs`, and wide `dot_row` partials/cuts live in `scratch`.
pub(crate) fn gemm(
    step: &StepBase,
    inputs: &[Tensor],
    out: &Tensor,
    outs: &[Tensor],
    scratch: Option<&Tensor>,
    tuned: Option<&Config>,
) -> Result<(), String> {
    let launch: Gemm = crate::graph_compiler::python::triton_gemm;

    if let Primitive::LinearCrossEntropy = step.primitive {
        let config = tuned.copied().unwrap_or(CONFIGS[UNTUNED]);
        return cross_entropy::run(launch, step, inputs, out, &config);
    }

    let key = layouts(inputs.iter().chain([out]).chain(outs));

    let prepared = step
        .memo
        .get(key, || Ok(prepare(step, inputs, out, outs)))?;

    let cols = prepared.sizes[3];
    let gemv = runs_gemv(step);

    // A single-tile row epilogue needs whole rows in each program's tile; a wide row's partials pass
    // takes any normal GEMM tile (every `block_n` is a multiple of `PARTIAL_WIDTH`).
    let config = match (&step.primitive, tuned) {
        (_, Some(c)) => *c,
        _ if gemv => codegen::untuned_gemv(prepared.sizes[1]),
        (Primitive::Fusion { name, .. }, None) if name == DOT_ROW && prepared.combine.is_none() => {
            codegen::untuned_row_gemm(cols)
        }
        _ => CONFIGS[UNTUNED],
    };

    let Primitive::Fusion { body, .. } = &step.primitive else {
        let tensors = [&inputs[0], &inputs[1], out];

        let plain = Epilogue {
            tensors: &[],
            scalars: &[],
            flags: prepared.flags,
        };

        return launch(
            tensors,
            prepared.sizes,
            prepared.accum,
            &config,
            &prepared.functions,
            &prepared.launches,
            &plain,
            gemv,
        );
    };

    let dot = codegen::gemm_dot(body).expect("a GEMM epilogue's dot");
    let (lhs, rhs) = operands(body, dot, inputs);
    hold_operands(body, inputs, out, outs)?;

    let Some(combine) = &prepared.combine else {
        let extra: Vec<Tensor> = inputs.iter().chain(outs).cloned().collect();

        let fused = Epilogue {
            tensors: &extra,
            scalars: &prepared.scalars,
            flags: prepared.flags,
        };

        return launch(
            [lhs, rhs, out],
            prepared.sizes,
            prepared.accum,
            &config,
            &prepared.functions,
            &prepared.launches,
            &fused,
            gemv,
        );
    };

    // Wide `dot_row`: carve scratch buffers, launch the partials GEMM, then the combine row kernel.
    let layout = codegen::row::tile_scratch(body).expect("a wide row's scratch layout");

    let owned_scratch = match scratch {
        Some(s) if s.numel() >= layout.bytes => s.clone(),
        _ => unsafe {
            Tensor::empty(
                &[layout.bytes],
                TensorOptions::new().dtype(DType::U8).device(out.device()),
            )
        },
    };

    let mut extra: Vec<Tensor> = inputs.iter().chain(outs).cloned().collect();
    let row_shape = [combine.rows, combine.width];
    let tile_shape = [combine.rows, combine.tiles];

    let dotv = layout
        .dot
        .map(|offset| owned_scratch.view_bytes(offset, body.type_of(dot.output).dtype, &row_shape));

    if let Some(t) = &dotv {
        extra.push(t.clone());
    }

    let reductions = row_reductions(body);

    let tiles: Vec<Tensor> = combine
        .tiled
        .iter()
        .zip(&layout.partials)
        .map(|(&k, &offset)| {
            let dtype = body.type_of(reductions[k].output).dtype;
            owned_scratch.view_bytes(offset, dtype, &tile_shape)
        })
        .collect();

    extra.extend(tiles.iter().cloned());

    let cutv = match (combine.cut, layout.cut) {
        (codegen::row::Cut::Scratch(u), Some(offset)) => {
            let dtype = body.type_of(u).dtype;
            Some(owned_scratch.view_bytes(offset, dtype, &row_shape))
        }
        _ => None,
    };

    if let Some(t) = &cutv {
        extra.push(t.clone());
    }

    let fused = Epilogue {
        tensors: &extra,
        scalars: &prepared.scalars,
        flags: prepared.flags,
    };

    launch(
        [lhs, rhs, out],
        prepared.sizes,
        prepared.accum,
        &config,
        &prepared.functions,
        &prepared.launches,
        &fused,
        false,
    )?;

    let all_outputs: Vec<&Tensor> = std::iter::once(out).chain(outs).collect();

    let late: Vec<&Tensor> = all_outputs
        .iter()
        .enumerate()
        .filter(|(k, _)| !combine.early.contains(k))
        .map(|(_, &t)| t)
        .collect();

    let Some((first_out, rest_outs)) = late.split_first() else {
        return Ok(());
    };

    let mut combine_inputs: Vec<Tensor> =
        combine.inputs.iter().map(|&i| inputs[i].clone()).collect();
    combine_inputs.extend(tiles);

    match combine.cut {
        codegen::row::Cut::Nothing => {}
        codegen::row::Cut::Dot => combine_inputs.push(dotv.expect("dotv")),
        codegen::row::Cut::Scratch(_) => combine_inputs.push(cutv.expect("cutv")),
        codegen::row::Cut::Output(_) => {
            let k = combine.read.expect("the cut output");
            combine_inputs.push(all_outputs[k].clone());
        }
    }

    combine_inputs.extend(rest_outs.iter().map(|&t| t.clone()));

    let loop_config = untuned_loop(combine.kernel.lanes);

    let kernel = if combine.looped {
        Kernel {
            lanes: loop_config.block_size,
            ..combine.kernel.clone()
        }
    } else {
        combine.kernel.clone()
    };

    launch_loop(
        &kernel,
        &loop_config,
        &combine.functions,
        &combine.launches,
        &combine_inputs,
        first_out,
        combine.rows,
    )
}

/// Whether `step` runs on the GEMV kernel: a matrix-vector product (`codegen::gemv`, as MPS picks its GEMV),
/// unless a row epilogue needs the GEMM's whole-row tiles or its accumulator splits into row halves.
pub(crate) fn runs_gemv(step: &StepBase) -> bool {
    let (body, dot) = match &step.primitive {
        Primitive::Fusion { name, .. } if name == DOT_ROW => return false,
        Primitive::Fusion { body, .. } => match codegen::gemm_dot(body) {
            Some(dot) => (body, dot),
            None => return false,
        },
        p @ Primitive::DotGeneral { .. } => {
            let [lhs, rhs] = [&step.inputs[0].1, &step.inputs[1].1];
            return codegen::gemv(p, lhs, rhs);
        }
        _ => return false,
    };

    let flags = codegen::gemm_flags(body, dot);
    let row_halves = flags.group > 1 && !flags.interleaved && flags.rows;
    let ty = |v| body.type_of(v);

    codegen::gemv(&dot.primitive, ty(dot.inputs[0]), ty(dot.inputs[1])) && !row_halves
}

/// Starts each output of fusion `body` that an epilogue updates in place (`codegen::updated`, a KV cache) from
/// its operand, as a lone update does, unless it already lives in the operand's buffer (planned in place).
pub(crate) fn hold_operands(
    body: &Graph,
    inputs: &[Tensor],
    out: &Tensor,
    outs: &[Tensor],
) -> Result<(), String> {
    for (o, &v) in body.outputs().iter().enumerate() {
        let Some(update) = codegen::updated(body, v) else {
            continue;
        };

        let at = body.inputs().iter().position(|&u| u == update.inputs[0]);
        let operand = &inputs[at.expect("the operand is a body input")];
        let output = if o == 0 { out } else { &outs[o - 1] };

        if output.data_ptr() != operand.data_ptr() {
            crate::codegen::elementwise::triton::copy(output, operand)?;
        }
    }

    Ok(())
}

/// Accumulator dtype of a `dot_general`.
fn accum_dtype(dot: &Primitive) -> DType {
    let Primitive::DotGeneral { accum_dtype, .. } = dot else {
        unreachable!("a dot_general")
    };

    *accum_dtype
}

/// Whether `step` runs on the GEMM kernel: a dot, a fusion around one, or a linear cross entropy.
pub(crate) fn is_gemm(step: &StepBase) -> bool {
    match &step.primitive {
        Primitive::DotGeneral { .. } | Primitive::LinearCrossEntropy => true,
        p @ Primitive::Fusion { body, .. } => {
            !crate::codegen::attention::triton::launch::is_attention(p)
                && codegen::gemm_dot(body).is_some()
        }
        _ => false,
    }
}
