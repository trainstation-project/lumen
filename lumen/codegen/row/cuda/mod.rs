use std::fmt::Write;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use super::RowCodegen;
use crate::DType;
use crate::Tensor;
use crate::codegen::devices::cuda::{Cuda, cute_type, unsigned};
use crate::codegen::elementwise::cuda::Layouts;
use crate::codegen::emitter::Emit;
use crate::codegen::emitter::cuda::Emitter;
use crate::codegen::kernel::Kernel;
use crate::codegen::store::triton::gather_index;
use crate::graph::{Graph, Node, Primitive, TensorType, Var};
use crate::graph_compiler::elementwise;
use crate::plan::step::Tensors;
use crate::plan::{CudaStep, StepBase};

#[cfg_attr(not(lumen_cuda_linked), allow(dead_code))]
pub(crate) fn threads_per_row(n: usize) -> usize {
    for (limit, threads) in [(64, 8), (128, 16), (3072, 32), (6144, 64), (16384, 128)] {
        if n <= limit {
            return threads;
        }
    }

    256
}

#[cfg_attr(not(lumen_cuda_linked), allow(dead_code))]
pub(crate) fn num_threads(n: usize, tpr: usize) -> usize {
    (if n <= 16384 { 128 } else { 256 }).max(tpr)
}

pub(crate) fn rows_type(body: &Graph) -> &TensorType {
    body.nodes()
        .iter()
        .find_map(|n| match &n.primitive {
            Primitive::ReduceSum { axes, .. } | Primitive::ReduceMax { axes } => {
                let x = body.type_of(n.inputs[0]);
                (axes == &[x.shape.len().saturating_sub(1)]).then_some(x)
            }
            _ => None,
        })
        .unwrap_or_else(|| body.type_of(body.outputs()[0]))
}

pub(crate) fn width(body: &Graph) -> usize {
    rows_type(body).shape.last().copied().unwrap_or(1)
}

pub(crate) fn row_count(body: &Graph) -> usize {
    rows_type(body).numel() / width(body).max(1)
}

pub(crate) fn row_fits(body: &Graph) -> bool {
    let root = rows_type(body);

    let Some(&n) = root.shape.last() else {
        return false;
    };

    let rows = root.numel() / n.max(1);
    let last = root.shape.len() - 1;
    let mut per_row = vec![false; body.types.len()];

    let supported_dtype = |v: &Var| cute_type(body.type_of(*v).dtype).is_some();

    if !body.inputs().iter().all(supported_dtype) || !body.outputs().iter().all(supported_dtype) {
        return false;
    }

    for node in body.nodes() {
        let read = node.inputs.iter().any(|&v| per_row[v]);
        let out = body.type_of(node.output);

        if !supported_dtype(&node.output) {
            return false;
        }

        match &node.primitive {
            Primitive::ReduceSum { axes, .. } | Primitive::ReduceMax { axes } => {
                if read || body.type_of(node.inputs[0]).shape != root.shape || axes != &[last] {
                    return false;
                }

                per_row[node.output] = true;
            }
            _ if !read => {}
            Primitive::BroadcastInDim {
                broadcast_dimensions,
                ..
            } => {
                let x = body.type_of(node.inputs[0]);

                let along = broadcast_dimensions
                    .iter()
                    .zip(&x.shape)
                    .all(|(&d, &size)| d != last || size == 1);

                if out.shape != root.shape || !along {
                    return false;
                }
            }
            p if (elementwise(p) || matches!(p, Primitive::Reshape { .. }))
                && out.numel() == rows =>
            {
                per_row[node.output] = true;
            }
            _ => return false,
        }
    }

    let written = |v: &Var| {
        let numel = body.type_of(*v).numel();
        numel == rows || numel == root.numel()
    };

    n > 1 && body.outputs().iter().all(written)
}

fn identity(node: &Node, dtype: DType) -> String {
    let t = cute_type(dtype).expect("a CuTe dtype");

    match node.primitive {
        Primitive::ReduceSum { .. } => format!("{t}(0)"),
        Primitive::ReduceMax { .. } if dtype.is_float() => format!("-{t}.inf"),
        Primitive::ReduceMax { .. }
            if matches!(dtype, DType::I8 | DType::I16 | DType::I32 | DType::I64) =>
        {
            let bits = dtype.bits();
            format!("{t}({})", -(1i128 << (bits - 1)))
        }
        Primitive::ReduceMax { .. } => format!("{t}(0)"),
        _ => unreachable!("a row reduction"),
    }
}

fn reduce_op(node: &Node, dtype: DType) -> &'static str {
    match (&node.primitive, dtype) {
        (Primitive::ReduceSum { .. }, _) => "operator.add",
        (Primitive::ReduceMax { .. }, DType::F32) => "cute.arch.fmax",
        (Primitive::ReduceMax { .. }, _) => "max",
        _ => unreachable!("a row reduction"),
    }
}

fn combine_expr(node: &Node, acc: &str, val: &str, dtype: DType) -> String {
    match (&node.primitive, dtype.is_float()) {
        (Primitive::ReduceSum { .. }, true) => {
            format!("math.add({acc}, {val}, rounding=math.RoundingMode.NEAREST_EVEN)")
        }
        (Primitive::ReduceSum { .. }, false) => format!("{acc} + {val}"),
        (Primitive::ReduceMax { .. }, true) => {
            format!("math.max({acc}, {val}, propagate_nan=True)")
        }
        (Primitive::ReduceMax { .. }, false) => format!("cutlass.max({acc}, {val})"),
        _ => unreachable!("a row reduction"),
    }
}

fn stored(value: String, dtype: DType) -> String {
    match dtype {
        DType::Bool => format!("cutlass.Boolean({value}).to(cutlass.Uint8)"),
        _ => value,
    }
}

impl RowCodegen for Cuda {
    type Code = (String, String);
    type Options = Layouts;

    fn row(body: &Graph, by_value: &[bool], layouts: &Layouts) -> Result<(String, String), String> {
        if !row_fits(body) {
            return Err("row: the CUDA row kernel does not support this body".into());
        }

        let root = rows_type(body);
        let n = width(body);
        let reductions = crate::codegen::kinds::row_reductions(body);
        let mut emitter = Emitter::new(body, by_value);
        emitter.strides = layouts.inputs.clone();

        let mut code = String::new();
        let mut red_types = String::new();

        for (k, node) in reductions.iter().enumerate() {
            let out_dtype = body.type_of(node.output).dtype;

            let acc_dtype = match out_dtype {
                DType::F16 | DType::BF16 => DType::F32,
                d => d,
            };

            let acc_ty = cute_type(acc_dtype).expect("a CuTe dtype");
            let init = identity(node, acc_dtype);
            let op = reduce_op(node, acc_dtype);
            let in_dtype = body.type_of(node.inputs[0]).dtype;

            write!(red_types, "{acc_ty}, ").unwrap();
            writeln!(code, "    acc{k} = {init}").unwrap();
            writeln!(
                code,
                "    if row < rows:\n        col = Int64(cluster_y) * Int64(tpr) + Int64(tid)\n        while col < width:\n            j = row * Int64(width) + col\n            v = j"
            )
            .unwrap();

            emitter.lines.clear();
            emitter.values.clear();
            emitter.indices.clear();
            emitter.indent = " ".repeat(12);
            let raw = emitter.value(node.inputs[0], "j".into());

            let val = match in_dtype == acc_dtype {
                true => raw,
                false => format!("{raw}.to({acc_ty})"),
            };

            let next = combine_expr(node, &format!("acc{k}"), &val, acc_dtype);
            write!(code, "{}", emitter.lines).unwrap();
            writeln!(
                code,
                "            acc{k} = {next}\n            col += Int64(cluster_n * tpr)"
            )
            .unwrap();

            let buf =
                format!("bufs[{k}] if cutlass.const_expr(tpr > 32 or cluster_n > 1) else None");
            let mbar = format!("(mbar_ptr + {k}) if cutlass.const_expr(cluster_n > 1) else None");
            let wait_cluster = match k {
                0 => "cluster_n > 1",
                _ => "False",
            };
            writeln!(
                code,
                "    r{k} = row_reduce_op(acc{k}, {op}, {init}, {buf}, {mbar}, {wait_cluster}, tpr, cluster_n, {acc_ty})"
            )
            .unwrap();

            let fixed = match out_dtype == acc_dtype {
                true => format!("r{k}"),
                false => {
                    let out_ty = cute_type(out_dtype).expect("a CuTe dtype");
                    format!("r{k}.to({out_ty})")
                }
            };

            emitter.fixed.insert(node.output, fixed);
        }

        let mut row_stores = String::new();
        let mut elem_stores = String::new();

        let mut row_emitter = Emitter::new(body, by_value);
        row_emitter.strides = layouts.inputs.clone();
        row_emitter.fixed = emitter.fixed.clone();
        row_emitter.indent = " ".repeat(12);

        let mut elem_emitter = Emitter::new(body, by_value);
        elem_emitter.strides = layouts.inputs.clone();
        elem_emitter.fixed = emitter.fixed.clone();
        elem_emitter.indent = " ".repeat(12);

        for (o, &v) in body.outputs().iter().enumerate() {
            let ty = body.type_of(v);

            if ty.numel() == root.numel() {
                let value = stored(elem_emitter.value(v, "j".into()), ty.dtype);
                let at = gather_index("j", &ty.shape, &layouts.outputs[o]);
                writeln!(elem_stores, "            out{o}[{at}] = {value}").unwrap();
            } else {
                let value = stored(row_emitter.value(v, "row".into()), ty.dtype);
                let at = gather_index("row", &ty.shape, &layouts.outputs[o]);
                writeln!(row_stores, "            out{o}[{at}] = {value}").unwrap();
            }
        }

        if !row_stores.is_empty() {
            write!(
                code,
                "    if row < rows:\n        if cluster_y == 0 and tid == 0:\n{}{row_stores}",
                row_emitter.lines
            )
            .unwrap();
        }

        if !elem_stores.is_empty() {
            write!(
                code,
                "    if row < rows:\n        col = Int64(cluster_y) * Int64(tpr) + Int64(tid)\n        while col < width:\n            j = row * Int64(width) + col\n            v = j\n{}{elem_stores}            col += Int64(cluster_n * tpr)\n",
                elem_emitter.lines
            )
            .unwrap();
        }

        let unpack = |prefix: &str, count: usize| -> String {
            (0..count)
                .map(|k| format!("    {prefix}{k} = {prefix}s[{k}]\n"))
                .collect()
        };

        let fin_aliases = |count: usize| -> String {
            (0..count)
                .map(|k| format!("    fin{k} = in{k}\n"))
                .collect()
        };

        let names = |prefix: &str, count: usize| -> Vec<String> {
            (0..count).map(|k| format!("{prefix}{k}")).collect()
        };

        let (ins, outs) = (
            names("in", body.inputs().len()),
            names("out", body.outputs().len()),
        );

        let source = format!(
            r#"import operator

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

from lumen.codegen.elementwise.cuda.kernel import FAST_MATH
from lumen.codegen.row.cuda.kernel import RowKernel, row_reduce_op

math = {math}


@cute.jit
def BODY(
    ins,
    outs,
    row,
    cluster_y,
    tid,
    rows,
    width: cutlass.Constexpr,
    tpr: cutlass.Constexpr,
    cluster_n: cutlass.Constexpr,
    bufs,
    mbar_ptr,
):
{unpack_ins}{unpack_outs}{fin_aliases}{code}

@cute.jit
def launch(
    {tensors},
    rows: Int64,
    blocks: Int32,
    stream: cuda.CUstream,
    threads_per_row: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    cluster_n: cutlass.Constexpr,
):
    kernel = RowKernel(BODY, ({types}), ({spans}), {n}, ({red_types}), threads_per_row, num_threads, cluster_n)
    kernel.launch([{ins}], [{outs}], rows, blocks, stream)
"#,
            math = match crate::graph_compiler::config::config().fast_math {
                true => "FAST_MATH",
                false => "cute.math",
            },
            unpack_ins = unpack("in", ins.len()),
            unpack_outs = unpack("out", outs.len()),
            fin_aliases = fin_aliases(ins.len()),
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
                .map(|s| format!("{s}, "))
                .collect::<String>(),
            tensors = [ins.clone(), outs.clone()].concat().join(", "),
            ins = ins.join(", "),
            outs = outs.join(", "),
        );

        let mut hasher = DefaultHasher::new();
        source.hash(&mut hasher);

        Ok((format!("cuda_row_{:016x}", hasher.finish()), source))
    }
}

pub(crate) fn generated(
    step: &StepBase,
    layouts: Layouts,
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

        let Primitive::Fusion { body, .. } = &step.primitive else {
            return Err("row: expected a row fusion step".into());
        };

        Cuda::row(body, &by_value, &layouts)
    })
}

pub(crate) struct Row;

impl Kernel for Row {
    type Step = CudaStep;
    type Buffers = Tensors;
    type Config = ();

    fn run(
        &self,
        step: &CudaStep,
        _: Option<&()>,
        (inputs, out, outs, _scratch): &Tensors,
    ) -> Result<(), String> {
        let Primitive::Fusion { body, .. } = &step.primitive else {
            unreachable!("a row fusion step")
        };

        let outputs: Vec<&Tensor> = std::iter::once(out).chain(outs).collect();

        if outputs.iter().all(|t| t.numel() == 0) {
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

        let code = generated(step, layouts)?;
        let (name, source) = code.as_ref();

        crate::graph_compiler::python::cuda_row(
            name,
            source,
            &tensors,
            row_count(body),
            width(body),
        )
    }
}
