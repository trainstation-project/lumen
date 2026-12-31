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
        (Primitive::ReduceSum { .. }, DType::F16) => "add_f16",
        (Primitive::ReduceSum { .. }, DType::BF16) => "add_bf16",
        (Primitive::ReduceSum { .. }, _) => "operator.add",
        (Primitive::ReduceMax { .. }, DType::F16 | DType::BF16 | DType::F32) => "cute.arch.fmax",
        (Primitive::ReduceMax { .. }, _) => "max",
        _ => unreachable!("a row reduction"),
    }
}

fn combine_expr(node: &Node, acc: &str, val: &str, out_dtype: DType) -> String {
    match (&node.primitive, out_dtype) {
        (Primitive::ReduceSum { .. }, DType::F16 | DType::BF16) => {
            let t = cute_type(out_dtype).expect("a CuTe dtype");
            format!(
                "math.add({acc}, {val}, rounding=math.RoundingMode.NEAREST_EVEN).to({t}).to(cutlass.Float32)"
            )
        }
        (Primitive::ReduceSum { .. }, d) if d.is_float() => {
            format!("math.add({acc}, {val}, rounding=math.RoundingMode.NEAREST_EVEN)")
        }
        (Primitive::ReduceSum { .. }, _) => format!("{acc} + {val}"),
        (Primitive::ReduceMax { .. }, d) if d.is_float() => {
            format!("math.max({acc}, {val}, propagate_nan=True)")
        }
        (Primitive::ReduceMax { .. }, _) => format!("cutlass.max({acc}, {val})"),
        _ => unreachable!("a row reduction"),
    }
}

fn stored(value: String, dtype: DType) -> String {
    match dtype {
        DType::Bool => format!("cutlass.Boolean({value}).to(cutlass.Uint8)"),
        _ => value,
    }
}

fn is_contiguous_row(shape: &[usize], strides: &[usize], width: usize) -> bool {
    shape.len() >= 2
        && shape.last() == Some(&width)
        && strides.last() == Some(&1)
        && (shape.len() == 2 || strides == crate::tensor::contiguous_strides(shape))
}

fn tiled_kinds(body: &Graph, layouts: &Layouts) -> Option<(Vec<&'static str>, Vec<&'static str>)> {
    let root = rows_type(body);
    let n = width(body);
    let rows = row_count(body);

    if n <= 1 || rows == 0 {
        return None;
    }

    let mut in_kinds = Vec::with_capacity(body.inputs().len());

    for (k, &v) in body.inputs().iter().enumerate() {
        let ty = body.type_of(v);
        let strides = &layouts.inputs[k];

        let kind = if ty.numel() == root.numel() && is_contiguous_row(&ty.shape, strides, n) {
            "row"
        } else if ty.numel() == n && ty.shape.last() == Some(&n) && strides.last() == Some(&1) {
            "col"
        } else if ty.numel() == 1 || ty.numel() == rows {
            "scalar"
        } else {
            return None;
        };

        in_kinds.push(kind);
    }

    let mut out_kinds = Vec::with_capacity(body.outputs().len());

    for (o, &v) in body.outputs().iter().enumerate() {
        let ty = body.type_of(v);
        let strides = &layouts.outputs[o];

        let kind = if ty.numel() == root.numel() && is_contiguous_row(&ty.shape, strides, n) {
            "row"
        } else if ty.numel() == rows {
            "scalar"
        } else {
            return None;
        };

        out_kinds.push(kind);
    }

    let has_tiled = in_kinds.contains(&"row") || out_kinds.contains(&"row");
    has_tiled.then_some((in_kinds, out_kinds))
}

fn type_name(dtype: DType) -> &'static str {
    match dtype {
        DType::Bool => unsigned(8),
        d => cute_type(d).expect("a CuTe dtype"),
    }
}

fn emit_tiled(
    body: &Graph,
    by_value: &[bool],
    layouts: &Layouts,
    in_kinds: &[&str],
    out_kinds: &[&str],
) -> (String, String) {
    let n = width(body);
    let rows = row_count(body);
    let reductions = crate::codegen::kinds::row_reductions(body);

    let mut fixed = std::collections::HashMap::new();
    let mut invariant = vec![false; body.types.len()];

    for (k, &v) in body.inputs().iter().enumerate() {
        let ty = body.type_of(v);

        let expr = match in_kinds[k] {
            "row" | "col" => {
                let read = format!("fin{k}[v]");

                match ty.dtype {
                    DType::Bool => format!("{read} != 0"),
                    DType::U8 | DType::U16 | DType::U32 | DType::U64 => {
                        format!(
                            "{read}.bitcast({})",
                            cute_type(ty.dtype).expect("a CuTe dtype")
                        )
                    }
                    _ => read,
                }
            }
            _ if ty.numel() == 1 => {
                invariant[v] = true;
                format!("in{k}[0]")
            }
            _ if ty.numel() == rows => format!("in{k}[row]"),
            _ => unreachable!("tiled input kind"),
        };

        fixed.insert(v, expr);
    }

    let mut emitter = Emitter::new(body, by_value);
    emitter.strides = layouts.inputs.clone();
    emitter.fixed = fixed.clone();

    let mut hoist_emitter = Emitter::new(body, by_value);
    hoist_emitter.strides = layouts.inputs.clone();
    hoist_emitter.fixed = fixed;
    hoist_emitter.indent = "    ".into();

    let hoist_ready = |node: &Node, inv: &[bool]| -> bool {
        if matches!(
            node.primitive,
            Primitive::ReduceSum { .. } | Primitive::ReduceMax { .. }
        ) {
            return false;
        }

        let out_numel = body.type_of(node.output).numel();

        if matches!(node.primitive, Primitive::Full { .. }) {
            return out_numel == 1 || out_numel == rows;
        }

        if matches!(
            node.primitive,
            Primitive::Reshape { .. } | Primitive::BroadcastInDim { .. }
        ) {
            return node.inputs.len() == 1 && inv[node.inputs[0]];
        }

        elementwise(&node.primitive)
            && (out_numel == 1 || out_numel == rows)
            && node.inputs.iter().all(|&i| inv[i])
    };

    let mut code = String::new();
    let mut red_types = String::new();
    let mut red_list = Vec::new();
    let row_in_indices: Vec<usize> = in_kinds
        .iter()
        .enumerate()
        .filter_map(|(k, &kind)| (kind == "row").then_some(k))
        .collect();

    let mut hoisted = vec![false; body.types.len()];

    let hoist_pass = |out: &mut String,
                      h_em: &mut Emitter<'_>,
                      inv: &mut [bool],
                      done: &mut [bool],
                      em_fixed: &mut std::collections::HashMap<Var, String>| {
        h_em.lines.clear();

        for node in body.nodes() {
            if done[node.output] || !hoist_ready(node, inv) {
                continue;
            }

            if matches!(
                node.primitive,
                Primitive::Reshape { .. } | Primitive::BroadcastInDim { .. }
            ) {
                let src = h_em.fixed[&node.inputs[0]].clone();
                h_em.fixed.insert(node.output, src.clone());
                em_fixed.insert(node.output, src);
                inv[node.output] = true;
                done[node.output] = true;
                continue;
            }

            let val = h_em.value(node.output, "row".into());
            let name = h_em.local(val);
            h_em.fixed.insert(node.output, name.clone());
            em_fixed.insert(node.output, name);
            inv[node.output] = true;
            done[node.output] = true;
        }

        write!(out, "{}", h_em.lines).unwrap();
    };

    hoist_pass(
        &mut code,
        &mut hoist_emitter,
        &mut invariant,
        &mut hoisted,
        &mut emitter.fixed,
    );
    emitter.locals = hoist_emitter.locals;

    let reload_block = |out: &mut String| {
        if !row_in_indices.is_empty() {
            writeln!(out, "    if cutlass.const_expr(reload_smem):").unwrap();

            for &k in &row_in_indices {
                writeln!(out, "        cute.autovec_copy(tXs[{k}], tXr[{k}])").unwrap();
            }
        }
    };

    for (s, node) in reductions.iter().enumerate() {
        let out_dtype = body.type_of(node.output).dtype;

        let acc_dtype = match out_dtype {
            DType::F16 | DType::BF16 => DType::F32,
            d => d,
        };

        let acc_ty = cute_type(acc_dtype).expect("a CuTe dtype");
        let init = identity(node, acc_dtype);
        let op = reduce_op(node, out_dtype);
        let in_dtype = body.type_of(node.inputs[0]).dtype;

        if s > 0 {
            reload_block(&mut code);
        }

        write!(red_types, "{acc_ty}, ").unwrap();
        red_list.push(acc_ty.to_string());
        writeln!(code, "    acc{s} = {init}").unwrap();
        writeln!(
            code,
            "    for rk in cutlass.range_constexpr(loop_shape[2]):\n        for rv in cutlass.range_constexpr(loop_shape[1]):\n            if cutlass.const_expr(is_even_N) or tXpX[rv, 0, rk]:\n                col_base = tXcX[rv, 0, rk][1]\n                for vv in cutlass.range_constexpr(loop_shape[0]):\n                    v = ((vv, rv), 0, rk)\n                    j = row * Int64(width) + Int64(col_base + vv)"
        )
        .unwrap();

        emitter.lines.clear();
        emitter.values.clear();
        emitter.indices.clear();
        emitter.indent = " ".repeat(20);
        let raw = emitter.value(node.inputs[0], "j".into());

        let val = match in_dtype == acc_dtype {
            true => raw,
            false => format!("{raw}.to({acc_ty})"),
        };

        let next = combine_expr(node, &format!("acc{s}"), &val, out_dtype);
        write!(code, "{}", emitter.lines).unwrap();
        writeln!(code, "                    acc{s} = {next}").unwrap();
        writeln!(
            code,
            "    r{s} = reduce_stage(acc{s}, {op}, {init}, {s}, tpr, cluster_n, bufs, mbar_ptr, {acc_ty})"
        )
        .unwrap();

        let val_fixed = match out_dtype == acc_dtype {
            true => format!("r{s}"),
            false => {
                let out_ty = cute_type(out_dtype).expect("a CuTe dtype");
                format!("r{s}.to({out_ty})")
            }
        };

        emitter.fixed.insert(node.output, val_fixed.clone());
        hoist_emitter.fixed.insert(node.output, val_fixed);
        invariant[node.output] = true;
        hoisted[node.output] = true;
        hoist_emitter.locals = emitter.locals;
        hoist_pass(
            &mut code,
            &mut hoist_emitter,
            &mut invariant,
            &mut hoisted,
            &mut emitter.fixed,
        );
        emitter.locals = hoist_emitter.locals;
    }

    let mut row_stores = String::new();
    let mut elem_stores = String::new();

    let mut row_emitter = Emitter::new(body, by_value);
    row_emitter.strides = layouts.inputs.clone();
    row_emitter.fixed = emitter.fixed.clone();
    row_emitter.locals = emitter.locals;
    row_emitter.indent = " ".repeat(12);

    let mut elem_emitter = Emitter::new(body, by_value);
    elem_emitter.strides = layouts.inputs.clone();
    elem_emitter.fixed = emitter.fixed.clone();
    elem_emitter.locals = row_emitter.locals + 1000;
    elem_emitter.indent = " ".repeat(20);

    let mut inv_by_denom = std::collections::HashMap::<String, String>::new();

    for node in body.nodes() {
        if matches!(node.primitive, Primitive::Div)
            && body.type_of(node.output).dtype == DType::F32
            && invariant[node.inputs[1]]
            && !invariant[node.inputs[0]]
            && let Some(denom) = emitter.fixed.get(&node.inputs[1])
        {
            let inv = inv_by_denom
                .entry(denom.clone())
                .or_insert_with(|| {
                    let name = format!("inv{}", node.output);
                    writeln!(code, "    {name} = cutlass.Float32(1.0) / {denom}").unwrap();
                    name
                })
                .clone();

            elem_emitter.reciprocals.insert(node.output, inv);
        }
    }

    for (o, &v) in body.outputs().iter().enumerate() {
        let ty = body.type_of(v);

        if out_kinds[o] == "row" {
            let value = stored(elem_emitter.value(v, "j".into()), ty.dtype);
            writeln!(elem_stores, "                    fout{o}[v] = {value}").unwrap();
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
        if !reductions.is_empty() {
            reload_block(&mut code);
        }

        write!(
            code,
            "    for rk in cutlass.range_constexpr(loop_shape[2]):\n        for rv in cutlass.range_constexpr(loop_shape[1]):\n            if cutlass.const_expr(is_even_N) or tXpX[rv, 0, rk]:\n                col_base = tXcX[rv, 0, rk][1]\n                for vv in cutlass.range_constexpr(loop_shape[0]):\n                    v = ((vv, rv), 0, rk)\n                    j = row * Int64(width) + Int64(col_base + vv)\n{}{elem_stores}",
            elem_emitter.lines
        )
        .unwrap();
    }

    let unpack = |prefix: &str, src: &str, count: usize| -> String {
        (0..count)
            .map(|k| format!("    {prefix}{k} = {src}[{k}]\n"))
            .collect()
    };

    let names = |prefix: &str, count: usize| -> Vec<String> {
        (0..count).map(|k| format!("{prefix}{k}")).collect()
    };

    let (ins, outs) = (
        names("in", body.inputs().len()),
        names("out", body.outputs().len()),
    );

    let in_types = body
        .inputs()
        .iter()
        .map(|&v| format!("{}, ", type_name(body.type_of(v).dtype)))
        .collect::<String>();

    let out_types = body
        .outputs()
        .iter()
        .map(|&v| format!("{}, ", type_name(body.type_of(v).dtype)))
        .collect::<String>();

    let in_spans = layouts.spans[..ins.len()]
        .iter()
        .map(|s| format!("{s}, "))
        .collect::<String>();

    let out_spans = layouts.spans[ins.len()..]
        .iter()
        .map(|s| format!("{s}, "))
        .collect::<String>();

    let in_type_names = body
        .inputs()
        .iter()
        .map(|&v| format!("\"{}\", ", type_name(body.type_of(v).dtype)))
        .collect::<String>();

    let out_type_names = body
        .outputs()
        .iter()
        .map(|&v| format!("\"{}\", ", type_name(body.type_of(v).dtype)))
        .collect::<String>();

    let red_type_names = red_list
        .iter()
        .map(|t| format!("\"{t}\", "))
        .collect::<String>();

    let in_k_str = in_kinds
        .iter()
        .map(|k| format!("\"{k}\", "))
        .collect::<String>();

    let out_k_str = out_kinds
        .iter()
        .map(|k| format!("\"{k}\", "))
        .collect::<String>();

    let source = format!(
        r#"import operator

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

from lumen.codegen.elementwise.cuda.kernel import FAST_MATH
from lumen.codegen.row.cuda.kernel import TiledRowKernel, add_bf16, add_f16, reduce_stage

math = {math}
TILED = True
IN_TYPES = ({in_type_names})
OUT_TYPES = ({out_type_names})
IN_KINDS = ({in_k_str})
OUT_KINDS = ({out_k_str})
RED_TYPES = ({red_type_names})


@cute.jit
def TILED_BODY(
    ins,
    outs,
    fins,
    fouts,
    tXs,
    tXr,
    row,
    cluster_y,
    tid,
    rows,
    width: cutlass.Constexpr,
    tpr: cutlass.Constexpr,
    cluster_n: cutlass.Constexpr,
    is_even_N: cutlass.Constexpr,
    reload_smem: cutlass.Constexpr,
    tXpX,
    tXcX,
    loop_shape: cutlass.Constexpr,
    bufs,
    mbar_ptr,
):
{unpack_ins}{unpack_outs}{unpack_fins}{unpack_fouts}{code}

@cute.jit
def launch(
    {tensors},
    rows: Int64,
    blocks: Int32,
    stream: cuda.CUstream,
    vecsize: cutlass.Constexpr,
    threads_per_row: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    cluster_n: cutlass.Constexpr,
    reload_smem: cutlass.Constexpr,
):
    kernel = TiledRowKernel(
        TILED_BODY,
        ({in_types}),
        ({out_types}),
        IN_KINDS,
        OUT_KINDS,
        ({in_spans}),
        ({out_spans}),
        {n},
        ({red_types}),
        vecsize,
        threads_per_row,
        num_threads,
        cluster_n,
        reload_smem,
    )
    kernel.launch([{ins}], [{outs}], rows, blocks, stream)
"#,
        math = match crate::graph_compiler::config::config().fast_math {
            true => "FAST_MATH",
            false => "cute.math",
        },
        unpack_ins = unpack("in", "ins", ins.len()),
        unpack_outs = unpack("out", "outs", outs.len()),
        unpack_fins = unpack("fin", "fins", ins.len()),
        unpack_fouts = unpack("fout", "fouts", outs.len()),
        tensors = [ins.clone(), outs.clone()].concat().join(", "),
        ins = ins.join(", "),
        outs = outs.join(", "),
    );

    let mut hasher = DefaultHasher::new();
    source.hash(&mut hasher);

    (format!("cuda_row_tiled_{:016x}", hasher.finish()), source)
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
            let op = reduce_op(node, out_dtype);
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

            let next = combine_expr(node, &format!("acc{k}"), &val, out_dtype);
            write!(code, "{}", emitter.lines).unwrap();
            writeln!(
                code,
                "            acc{k} = {next}\n            col += Int64(cluster_n * tpr)"
            )
            .unwrap();

            writeln!(
                code,
                "    r{k} = reduce_stage(acc{k}, {op}, {init}, {k}, tpr, cluster_n, bufs, mbar_ptr, {acc_ty})"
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
from lumen.codegen.row.cuda.kernel import RowKernel, add_bf16, add_f16, reduce_stage

math = {math}
IN_TYPES = ({in_type_names})
OUT_TYPES = ({out_type_names})
RED_TYPES = ({red_names})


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
            in_type_names = body
                .inputs()
                .iter()
                .map(|&v| format!("\"{}\", ", type_name(body.type_of(v).dtype)))
                .collect::<String>(),
            out_type_names = body
                .outputs()
                .iter()
                .map(|&v| format!("\"{}\", ", type_name(body.type_of(v).dtype)))
                .collect::<String>(),
            red_names = reductions
                .iter()
                .map(|node| {
                    let out_dtype = body.type_of(node.output).dtype;
                    let acc_dtype = match out_dtype {
                        DType::F16 | DType::BF16 => DType::F32,
                        d => d,
                    };
                    format!("\"{}\", ", cute_type(acc_dtype).expect("a CuTe dtype"))
                })
                .collect::<String>(),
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

fn layout_key(layouts: &Layouts, tag: u8) -> u64 {
    layouts
        .inputs
        .iter()
        .chain(&layouts.outputs)
        .chain(std::iter::once(&layouts.spans))
        .fold(u64::from(tag), |h, s| {
            let mut hasher = DefaultHasher::new();
            (h, s).hash(&mut hasher);
            hasher.finish()
        })
}

pub(crate) fn generated(
    step: &StepBase,
    layouts: Layouts,
) -> Result<Arc<(String, String)>, String> {
    let key = layout_key(&layouts, 0);

    step.memo.get(key, || {
        let by_value = vec![false; layouts.inputs.len()];

        let Primitive::Fusion { body, .. } = &step.primitive else {
            return Err("row: expected a row fusion step".into());
        };

        Cuda::row(body, &by_value, &layouts)
    })
}

fn generated_tiled(
    step: &StepBase,
    layouts: &Layouts,
    in_kinds: &[&str],
    out_kinds: &[&str],
) -> Result<Arc<(String, String)>, String> {
    let key = layout_key(layouts, 1);

    step.memo.get(key, || {
        let by_value = vec![false; layouts.inputs.len()];

        let Primitive::Fusion { body, .. } = &step.primitive else {
            return Err("row: expected a row fusion step".into());
        };

        Ok(emit_tiled(body, &by_value, layouts, in_kinds, out_kinds))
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

        let n = width(body);
        let rows = row_count(body);

        if let Some((in_kinds, out_kinds)) = tiled_kinds(body, &layouts) {
            let code = generated_tiled(step, &layouts, &in_kinds, &out_kinds)?;
            let (name, source) = code.as_ref();

            if crate::graph_compiler::python::cuda_row(name, source, &tensors, rows, n)? {
                return Ok(());
            }
        }

        let code = generated(step, layouts)?;
        let (name, source) = code.as_ref();

        crate::graph_compiler::python::cuda_row(name, source, &tensors, rows, n)?;
        Ok(())
    }
}
