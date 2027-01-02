use std::collections::HashMap;
use std::fmt::Write;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use super::ElementwiseCodegen;
use crate::codegen::devices::cuda::{Cuda, cute_type, unsigned};
use crate::codegen::dot_general::GemmCodegen;
use crate::codegen::emitter::Emit;
use crate::codegen::emitter::cuda::{Emitter, compute_capability, emit_packed_outputs};
use crate::codegen::kernel::Kernel;
use crate::codegen::kinds::gemm_dot;
use crate::codegen::store::triton::gather_index;
use crate::graph::{Graph, Primitive, TensorType};
use crate::plan::step::Tensors;
use crate::plan::{CudaStep, StepBase};
use crate::{DType, Tensor};

/// `(threads, step_bytes)`.
pub(crate) type Shape = (usize, usize);

pub(crate) const UNTUNED: Shape = (256, 16);

pub(crate) fn shapes() -> Vec<Shape> {
    let threads = (1..=8).map(|k| 128 * k);
    threads.flat_map(|t| [16, 32, 64].map(|b| (t, b))).collect()
}

pub(crate) struct Layouts {
    pub inputs: Vec<Vec<usize>>,
    pub outputs: Vec<Vec<usize>>,
    pub spans: Vec<usize>,
}

impl ElementwiseCodegen for Cuda {
    type Code = (String, String);
    type Schedule = Layouts;

    fn elementwise(
        body: &Graph,
        by_value: &[bool],
        _: &HashMap<usize, (usize, Vec<usize>)>,
        layouts: &Layouts,
    ) -> Result<(String, String), String> {
        elementwise_for(body, by_value, layouts, 0)
    }
}

fn elementwise_for(
    body: &Graph,
    by_value: &[bool],
    layouts: &Layouts,
    device: usize,
) -> Result<(String, String), String> {
    let mut emitter = Emitter::new(body, by_value);
    emitter.strides = layouts.inputs.clone();
    emitter.indent = " ".repeat(4);

    let n = body
        .outputs()
        .iter()
        .map(|&v| body.type_of(v).numel())
        .max()
        .unwrap_or(0);

    let mut stores = String::new();
    let mut written = Vec::new();

    for (k, &v) in body.outputs().iter().enumerate() {
        let value = emitter.value(v, "j".into());

        let value = match body.type_of(v).dtype {
            DType::Bool => format!("cutlass.Boolean({value}).to(cutlass.Uint8)"),
            _ => value,
        };

        let at = gather_index("j", &body.type_of(v).shape, &layouts.outputs[k]);

        match at == "j" {
            true => {
                written.push(k);
                writeln!(stores, "    fout{k}[v] = {value}").unwrap();
            }
            false => writeln!(stores, "    out{k}[{at}] = {value}").unwrap(),
        }
    }

    let listed = |ks: &mut dyn Iterator<Item = usize>| -> String {
        format!("({})", ks.map(|k| format!("{k}, ")).collect::<String>())
    };

    let fragments_in = listed(&mut emitter.fragments.iter().copied());
    let fragments_out = listed(&mut written.into_iter());
    let contiguous = if emitter.scattered { "False" } else { "True" };

    let unpack = |prefix: &str, count: usize| -> String {
        (0..count)
            .map(|k| format!("    {prefix}{k} = {prefix}s[{k}]\n"))
            .collect::<String>()
    };

    let names = |prefix: &str, count: usize| -> Vec<String> {
        (0..count).map(|k| format!("{prefix}{k}")).collect()
    };

    let (ins, outs) = (
        names("in", body.inputs().len()),
        names("out", body.outputs().len()),
    );

    let fast_math = crate::graph_compiler::config::config().fast_math;
    let arch = compute_capability(device);
    let in_contiguous: Vec<bool> = body
        .inputs()
        .iter()
        .enumerate()
        .map(|(k, &v)| {
            layouts.inputs[k] == crate::tensor::contiguous_strides(&body.type_of(v).shape)
        })
        .collect();
    let out_contiguous: Vec<bool> = body
        .outputs()
        .iter()
        .enumerate()
        .map(|(k, &v)| {
            layouts.outputs[k] == crate::tensor::contiguous_strides(&body.type_of(v).shape)
        })
        .collect();
    let (body2_def, body2_arg) = match (body.outputs().len() == 1).then(|| {
        emit_packed_outputs(
            body,
            &[0],
            by_value,
            &in_contiguous,
            &out_contiguous,
            arch,
            fast_math,
            "    ",
            &|k| format!("fout{k}"),
        )
    }) {
        Some(Some(packed_lines)) => (
            format!(
                "\n\n@cute.jit\ndef BODY2(ins, outs, fins, fouts, j, v):\n{}{}{}",
                unpack("fin", ins.len()),
                unpack("fout", outs.len()),
                packed_lines
            ),
            ", BODY2",
        ),
        _ => (String::new(), ""),
    };

    let source = format!(
        r#"import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32

from lumen.codegen.elementwise.cuda.kernel import FAST_MATH, ElementwiseKernel

# The math functions BODY calls: CuTe's, or their fast approximations under config.compiler.fast_math.
math = {math}


@cute.jit
def BODY(ins, outs, fins, fouts, j, v):
    """Every output at flat index `j`, the tensors read and written at `j` through `fins` and `fouts` at `v`."""
{unpack_ins}{unpack_outs}{unpack_fins}{unpack_fouts}{lines}{stores}{body2_def}

@cute.jit
def launch(
    {tensors},
    blocks: Int32,
    stream: cuda.CUstream,
    vectorized: cutlass.Constexpr,
    threads: cutlass.Constexpr,
    step_bytes: cutlass.Constexpr,
):
    """Runs the fusion's `ElementwiseKernel` on `blocks` blocks on `stream`, with vector loads and stores
    when `vectorized` (every tensor 16-byte aligned), its blocks of `threads` threads each moving `step_bytes`
    of its widest tensor a step."""
    kernel = ElementwiseKernel(BODY, {n}, ({types}), ({spans}), {fragments_in}, {fragments_out}, {contiguous}, vectorized, threads, step_bytes{body2_arg})
    kernel.launch([{ins}], [{outs}], blocks, stream)
"#,
        math = match fast_math {
            true => "FAST_MATH",
            false => "cute.math",
        },
        unpack_ins = unpack("in", ins.len()),
        unpack_outs = unpack("out", outs.len()),
        unpack_fins = unpack("fin", ins.len()),
        unpack_fouts = unpack("fout", outs.len()),
        lines = emitter.lines,
        body2_def = body2_def,
        body2_arg = body2_arg,
        types = body
            .inputs()
            .iter()
            .chain(body.outputs())
            .map(|&v| match body.type_of(v).dtype {
                DType::Bool => format!("{}, ", unsigned(8)),
                d => format!("{}, ", cute_type(d).expect("a CuTe dtype")),
            })
            .collect::<String>(),
        spans = layouts
            .spans
            .iter()
            .map(|n| format!("{n}, "))
            .collect::<String>(),
        tensors = [ins.clone(), outs.clone()].concat().join(", "),
        ins = ins.join(", "),
        outs = outs.join(", "),
    );

    let mut hasher = DefaultHasher::new();
    source.hash(&mut hasher);

    Ok((format!("cuda_elementwise_{:016x}", hasher.finish()), source))
}

pub(crate) fn blocks(n: usize, widest: usize, (threads, step_bytes): Shape) -> usize {
    let per_thread = (step_bytes / widest).max(1);
    n.div_ceil(threads * per_thread).max(1)
}

pub(crate) struct Elementwise;

impl Kernel for Elementwise {
    type Step = CudaStep;
    type Buffers = Tensors;
    type Config = ();

    fn run(
        &self,
        step: &CudaStep,
        _: Option<&()>,
        (inputs, out, outs, _scratch): &Tensors,
    ) -> Result<(), String> {
        let outputs: Vec<&Tensor> = std::iter::once(out).chain(outs).collect();
        let n = outputs.iter().map(|t| t.numel()).max().unwrap_or(0);

        if n == 0 {
            return Ok(());
        }

        let tensors: Vec<Tensor> = inputs
            .iter()
            .chain(outputs.iter().copied())
            .map(Tensor::flat)
            .collect();

        let layouts = Layouts {
            inputs: inputs.iter().map(|t| t.strides().to_vec()).collect(),
            outputs: outputs.iter().map(|t| t.strides().to_vec()).collect(),
            spans: tensors.iter().map(Tensor::numel).collect(),
        };

        let code = generated(step, layouts, out.device().index())?;
        let (name, source) = code.as_ref();
        crate::graph_compiler::python::cuda_launch(name, source, &tensors, outputs.len(), &[n])
    }
}

pub(crate) fn generated(
    step: &StepBase,
    layouts: Layouts,
    device: usize,
) -> Result<Arc<(String, String)>, String> {
    let key = layouts
        .inputs
        .iter()
        .chain(&layouts.outputs)
        .chain(std::iter::once(&layouts.spans))
        .fold(0u64, |h, s| {
            let mut hasher = DefaultHasher::new();
            (h, s).hash(&mut hasher);
            hasher.finish()
        });

    step.memo.get(key, || {
        let by_value = vec![false; layouts.inputs.len()];

        let body = match &step.primitive {
            Primitive::Fusion { body, .. } => match gemm_dot(body) {
                Some(dot) => return Cuda::gemm(body, dot, &by_value, &layouts),
                None => body.clone(),
            },
            Primitive::Reshape { new_sizes } => copy_body(&step.inputs[0].1, new_sizes),
            p => {
                return Err(format!(
                    "{}: the CUDA backend has no kernel for it yet",
                    p.name()
                ));
            }
        };

        elementwise_for(&body, &by_value, &layouts, device)
    })
}

pub(crate) fn extent(shape: &[usize], strides: &[usize]) -> usize {
    match shape.contains(&0) {
        true => 0,
        false => {
            shape
                .iter()
                .zip(strides)
                .map(|(&n, &s)| (n - 1) * s)
                .sum::<usize>()
                + 1
        }
    }
}

pub(crate) fn copy_body(x: &TensorType, shape: &[usize]) -> Graph {
    let mut body = Graph::new();
    let input = body.input(x.clone());

    let output = body
        .apply(
            Primitive::Reshape {
                new_sizes: shape.to_vec(),
            },
            &[input],
        )
        .expect("a reshape of the copied value");

    body.set_outputs(&[output]).expect("the copied value");
    body
}
