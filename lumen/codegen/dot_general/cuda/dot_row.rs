use std::collections::HashMap;
use std::fmt::Write;
use std::hash::{DefaultHasher, Hash, Hasher};

use super::{Config, used};
use crate::DType;
use crate::Tensor;
use crate::codegen::devices::cuda::{cute_type, unsigned};
use crate::codegen::elementwise::cuda::Layouts;
use crate::codegen::emitter::Emit;
use crate::codegen::emitter::cuda::Emitter;
use crate::codegen::kernel::Kernel;
use crate::codegen::kinds::{gemm_dot, row_reductions};
use crate::codegen::row::cuda::row_fits;
use crate::codegen::store::triton::gather_index;
use crate::graph::{Graph, Node, Primitive, Var};
use crate::graph_compiler::elementwise;
use crate::plan::CudaStep;
use crate::plan::step::Tensors;
use crate::tensor::contiguous_strides;

pub(crate) const ROW_TILE: usize = 256;

/// Matches an unbatched Ampere matmul fused with last-axis row reductions of width `<= ROW_TILE`.
pub(crate) fn row_dot(body: &Graph) -> Option<&Node> {
    let dot = gemm_dot(body)?;

    if !super::matmul(body, dot) {
        return None;
    }

    let Primitive::DotGeneral { lhs_batch, .. } = &dot.primitive else {
        return None;
    };

    let dots = body
        .nodes()
        .iter()
        .filter(|n| matches!(n.primitive, Primitive::DotGeneral { .. }))
        .count();

    if dots != 1 || !lhs_batch.is_empty() || row_reductions(body).is_empty() {
        return None;
    }

    let dot_shape = &body.type_of(dot.output).shape;

    if dot_shape.len() != 2 || dot_shape[1] <= 1 || dot_shape[1] > ROW_TILE {
        return None;
    }

    if !dot.inputs.iter().all(|v| body.inputs().contains(v)) {
        return None;
    }

    let mut rows = Graph::new();
    let mut map: HashMap<Var, Var> = HashMap::new();

    for &v in body.inputs() {
        map.insert(v, rows.input(body.type_of(v).clone()));
    }

    map.insert(dot.output, rows.input(body.type_of(dot.output).clone()));

    for n in body.nodes().iter().filter(|n| n.output != dot.output) {
        let ins: Vec<Var> = n.inputs.iter().map(|v| map[v]).collect();
        let v = rows.apply(n.primitive.clone(), &ins).ok()?;
        map.insert(n.output, v);
    }

    let outs: Vec<Var> = body.outputs().iter().map(|v| map[v]).collect();
    rows.set_outputs(&outs).ok()?;

    let root = crate::codegen::row::cuda::rows_type(&rows);
    (root.shape == *dot_shape && row_fits(&rows)).then_some(dot)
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

fn warp_op(node: &Node, dtype: DType) -> &'static str {
    match (&node.primitive, dtype) {
        (Primitive::ReduceSum { .. }, DType::F16) => "add_f16",
        (Primitive::ReduceSum { .. }, DType::BF16) => "add_bf16",
        (Primitive::ReduceSum { .. }, _) => "operator.add",
        (Primitive::ReduceMax { .. }, DType::F16 | DType::BF16 | DType::F32) => "cute.arch.fmax",
        (Primitive::ReduceMax { .. }, _) => "max",
        _ => unreachable!("a row reduction"),
    }
}

fn stored(value: String, dtype: DType) -> String {
    match dtype {
        DType::Bool => format!("cutlass.Boolean({value}).to(cutlass.Uint8)"),
        _ => value,
    }
}

fn rmem_dtype(dtype: DType) -> &'static str {
    match dtype {
        DType::Bool => "cutlass.Boolean",
        d => cute_type(d).expect("a CuTe dtype"),
    }
}

fn emit_dot_row(
    body: &Graph,
    dot: &Node,
    by_value: &[bool],
    layouts: &Layouts,
) -> (String, String) {
    let dot_shape = &body.type_of(dot.output).shape;
    let (rows, width) = (dot_shape[0], dot_shape[1]);
    let full_numel = rows * width;
    let reductions = row_reductions(body);

    let post_used = |v: Var| -> bool {
        body.outputs().contains(&v)
            || body
                .nodes()
                .iter()
                .any(|n| n.output != dot.output && n.inputs.contains(&v))
    };

    let idx_ty = match full_numel <= i32::MAX as usize {
        true => "Int32",
        false => "Int64",
    };

    let dot_expr = match body.type_of(dot.output).dtype {
        DType::F32 => "acc[(vn, vm), mi, ni]".into(),
        d => format!(
            "acc[(vn, vm), mi, ni].to({})",
            cute_type(d).expect("a CuTe dtype")
        ),
    };

    let mut fixed: HashMap<Var, String> = HashMap::new();
    let mut invariant = vec![false; body.types.len()];
    let mut is_scalar = vec![false; body.types.len()];
    fixed.insert(dot.output, dot_expr);

    let mut code = String::new();
    let vec2 = width.is_multiple_of(2);

    for (k, &v) in body.inputs().iter().enumerate() {
        if !post_used(v) {
            continue;
        }

        let ty = body.type_of(v);
        let contiguous = layouts.inputs[k] == contiguous_strides(&ty.shape);
        let preloadable = matches!(
            ty.dtype,
            DType::F16
                | DType::BF16
                | DType::F32
                | DType::F64
                | DType::I8
                | DType::I16
                | DType::I32
                | DType::I64
        );

        if ty.numel() == 1 {
            invariant[v] = true;
            is_scalar[v] = true;
            fixed.insert(v, format!("in{k}[0]"));
        } else if contiguous && preloadable && ty.shape == [rows, width] {
            let ct = rmem_dtype(ty.dtype);

            if vec2 {
                writeln!(
                    code,
                    "    ri{k} = cute.make_rmem_tensor(((2, 2), mma_m, mma_n), {ct})\n    for mi in cutlass.range_constexpr(mma_m):\n        for vm in cutlass.range_constexpr(2):\n            row = m0 + cD[(0, vm), mi, 0][0]\n            row_base = {idx_ty}(row) * {idx_ty}(width)\n            for ni in cutlass.range_constexpr(mma_n):\n                col0 = cD[(0, 0), 0, ni][1]\n                if (row < rows) and (col0 < width):\n                    _g = cute.make_tensor(in{k}.iterator + row_base + {idx_ty}(col0), cute.make_layout(2))\n                    _v = cute.make_rmem_tensor(2, {ct})\n                    cute.autovec_copy(_g, _v)\n                    ri{k}[(0, vm), mi, ni] = _v[0]\n                    ri{k}[(1, vm), mi, ni] = _v[1]\n                else:\n                    ri{k}[(0, vm), mi, ni] = {ct}(0)\n                    ri{k}[(1, vm), mi, ni] = {ct}(0)"
                )
                .unwrap();
            } else {
                writeln!(
                    code,
                    "    ri{k} = cute.make_rmem_tensor(((2, 2), mma_m, mma_n), {ct})\n    for mi in cutlass.range_constexpr(mma_m):\n        for vm in cutlass.range_constexpr(2):\n            row = m0 + cD[(0, vm), mi, 0][0]\n            row_base = {idx_ty}(row) * {idx_ty}(width)\n            for ni in cutlass.range_constexpr(mma_n):\n                for vn in cutlass.range_constexpr(2):\n                    col = cD[(vn, 0), 0, ni][1]\n                    if (row < rows) and (col < width):\n                        ri{k}[(vn, vm), mi, ni] = in{k}[row_base + {idx_ty}(col)]\n                    else:\n                        ri{k}[(vn, vm), mi, ni] = {ct}(0)"
                )
                .unwrap();
            }

            fixed.insert(v, format!("ri{k}[(vn, vm), mi, ni]"));
        } else if contiguous && preloadable && ty.shape == [width] {
            let ct = rmem_dtype(ty.dtype);

            if vec2 {
                writeln!(
                    code,
                    "    ri{k} = cute.make_rmem_tensor((2, mma_n), {ct})\n    for ni in cutlass.range_constexpr(mma_n):\n        col0 = cD[(0, 0), 0, ni][1]\n        if col0 < width:\n            _g = cute.make_tensor(in{k}.iterator + {idx_ty}(col0), cute.make_layout(2))\n            _v = cute.make_rmem_tensor(2, {ct})\n            cute.autovec_copy(_g, _v)\n            ri{k}[0, ni] = _v[0]\n            ri{k}[1, ni] = _v[1]\n        else:\n            ri{k}[0, ni] = {ct}(0)\n            ri{k}[1, ni] = {ct}(0)"
                )
                .unwrap();
            } else {
                writeln!(
                    code,
                    "    ri{k} = cute.make_rmem_tensor((2, mma_n), {ct})\n    for ni in cutlass.range_constexpr(mma_n):\n        for vn in cutlass.range_constexpr(2):\n            col = cD[(vn, 0), 0, ni][1]\n            if col < width:\n                ri{k}[vn, ni] = in{k}[col]\n            else:\n                ri{k}[vn, ni] = {ct}(0)"
                )
                .unwrap();
            }

            fixed.insert(v, format!("ri{k}[vn, ni]"));
        }
    }

    let mut emitter = Emitter::new(body, by_value);
    emitter.strides = layouts.inputs.clone();
    emitter.fixed = fixed.clone();

    let mut hoist_emitter = Emitter::new(body, by_value);
    hoist_emitter.strides = layouts.inputs.clone();
    hoist_emitter.fixed = fixed;

    let hoist_ready = |node: &Node, inv: &[bool]| -> bool {
        if node.output == dot.output
            || matches!(
                node.primitive,
                Primitive::ReduceSum { .. } | Primitive::ReduceMax { .. }
            )
        {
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

    let mut hoisted = vec![false; body.types.len()];
    hoisted[dot.output] = true;

    let hoist_pass = |out: &mut String,
                      h_em: &mut Emitter<'_>,
                      inv: &mut [bool],
                      sc: &mut [bool],
                      done: &mut [bool],
                      em_fixed: &mut HashMap<Var, String>| {
        let mut row_nodes = Vec::new();

        for node in body.nodes() {
            if done[node.output] || !hoist_ready(node, inv) {
                continue;
            }

            if matches!(
                node.primitive,
                Primitive::Reshape { .. } | Primitive::BroadcastInDim { .. }
            ) {
                let src = h_em.fixed[&node.inputs[0]].clone();
                let src_sc = sc[node.inputs[0]];
                h_em.fixed.insert(node.output, src.clone());
                em_fixed.insert(node.output, src);
                inv[node.output] = true;
                sc[node.output] = src_sc;
                done[node.output] = true;
                continue;
            }

            let out_numel = body.type_of(node.output).numel();
            let all_scalar = out_numel == 1 && node.inputs.iter().all(|&i| sc[i]);

            if all_scalar {
                h_em.lines.clear();
                h_em.values.clear();
                h_em.indices.clear();
                h_em.indent = "    ".into();
                let val = h_em.value(node.output, "row".into());
                let name = h_em.local(val);
                write!(out, "{}", h_em.lines).unwrap();
                h_em.fixed.insert(node.output, name.clone());
                em_fixed.insert(node.output, name);
                inv[node.output] = true;
                sc[node.output] = true;
                done[node.output] = true;
            } else {
                row_nodes.push(node);
            }
        }

        if row_nodes.is_empty() {
            return;
        }

        for node in &row_nodes {
            let ct = rmem_dtype(body.type_of(node.output).dtype);
            writeln!(
                out,
                "    ht{} = cute.make_rmem_tensor((2, mma_m), {ct})",
                node.output
            )
            .unwrap();
        }

        writeln!(
            out,
            "    for mi in cutlass.range_constexpr(mma_m):\n        for vm in cutlass.range_constexpr(2):\n            row = m0 + cD[(0, vm), mi, 0][0]\n            if row < rows:"
        )
        .unwrap();

        h_em.lines.clear();
        h_em.values.clear();
        h_em.indices.clear();
        h_em.indent = "                ".into();

        for node in &row_nodes {
            let val = h_em.value(node.output, "row".into());
            let name = format!("ht{}[vm, mi]", node.output);
            writeln!(h_em.lines, "                {name} = {val}").unwrap();
            h_em.fixed.insert(node.output, name.clone());
            em_fixed.insert(node.output, name);
            inv[node.output] = true;
            sc[node.output] = false;
            done[node.output] = true;
        }

        write!(out, "{}", h_em.lines).unwrap();
    };

    hoist_pass(
        &mut code,
        &mut hoist_emitter,
        &mut invariant,
        &mut is_scalar,
        &mut hoisted,
        &mut emitter.fixed,
    );
    emitter.locals = hoist_emitter.locals;

    for (s, node) in reductions.iter().enumerate() {
        let out_dtype = body.type_of(node.output).dtype;

        let acc_dtype = match out_dtype {
            DType::F16 | DType::BF16 => DType::F32,
            d => d,
        };

        let acc_ty = cute_type(acc_dtype).expect("a CuTe dtype");
        let init = identity(node, acc_dtype);
        let op = warp_op(node, out_dtype);
        let in_dtype = body.type_of(node.inputs[0]).dtype;

        writeln!(
            code,
            "    rf{s} = cute.make_rmem_tensor(((2, 2), mma_m, mma_n), {acc_ty})\n    for mi in cutlass.range_constexpr(mma_m):\n        for vm in cutlass.range_constexpr(2):\n            row = m0 + cD[(0, vm), mi, 0][0]\n            row_base = {idx_ty}(row) * {idx_ty}(width)\n            for ni in cutlass.range_constexpr(mma_n):\n                for vn in cutlass.range_constexpr(2):\n                    col = cD[(vn, 0), 0, ni][1]\n                    if (row < rows) and (col < width):\n                        idx = row_base + {idx_ty}(col)"
        )
        .unwrap();

        emitter.lines.clear();
        emitter.values.clear();
        emitter.indices.clear();
        emitter.indent = "                        ".into();
        let raw = emitter.value(node.inputs[0], "idx".into());

        let val = match in_dtype == acc_dtype {
            true => raw,
            false => format!("{raw}.to({acc_ty})"),
        };

        write!(code, "{}", emitter.lines).unwrap();
        writeln!(
            code,
            "                        rf{s}[(vn, vm), mi, ni] = {val}\n                    else:\n                        rf{s}[(vn, vm), mi, ni] = {init}"
        )
        .unwrap();

        writeln!(
            code,
            "    r{s} = col_vec_reduce(rf{s}, cD, {op}, s_red, warp_n, atom_n, {init})"
        )
        .unwrap();

        let val_fixed = match out_dtype == acc_dtype {
            true => format!("r{s}[vm, mi]"),
            false => {
                let out_ty = cute_type(out_dtype).expect("a CuTe dtype");
                format!("r{s}[vm, mi].to({out_ty})")
            }
        };

        emitter.fixed.insert(node.output, val_fixed.clone());
        hoist_emitter.fixed.insert(node.output, val_fixed);
        invariant[node.output] = true;
        is_scalar[node.output] = false;
        hoisted[node.output] = true;
        hoist_emitter.locals = emitter.locals;
        hoist_pass(
            &mut code,
            &mut hoist_emitter,
            &mut invariant,
            &mut is_scalar,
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
    row_emitter.indent = "                ".into();

    let mut elem_emitter = Emitter::new(body, by_value);
    elem_emitter.strides = layouts.inputs.clone();
    elem_emitter.fixed = emitter.fixed.clone();
    elem_emitter.locals = row_emitter.locals + 1000;

    let full_outs: Vec<(usize, Var)> = body
        .outputs()
        .iter()
        .enumerate()
        .filter(|(_, v)| body.type_of(**v).numel() == full_numel)
        .map(|(o, &v)| (o, v))
        .collect();

    let vec_out = vec2
        && !full_outs.is_empty()
        && full_outs.iter().all(|&(o, v)| {
            let ty = body.type_of(v);
            ty.shape == [rows, width]
                && ty.dtype != DType::Bool
                && layouts.outputs[o] == contiguous_strides(&ty.shape)
        });

    for (o, &v) in body.outputs().iter().enumerate() {
        let ty = body.type_of(v);

        if ty.numel() != full_numel {
            let value = stored(row_emitter.value(v, "row".into()), ty.dtype);
            let at = gather_index("row", &ty.shape, &layouts.outputs[o]);
            writeln!(row_stores, "                out{o}[{at}] = {value}").unwrap();
        }
    }

    if !row_stores.is_empty() {
        write!(
            code,
            "    if (warp_n == 0) and ((lane & 3) == 0):\n        for mi in cutlass.range_constexpr(mma_m):\n            for vm in cutlass.range_constexpr(2):\n                row = m0 + cD[(0, vm), mi, 0][0]\n                if row < rows:\n{}{row_stores}",
            row_emitter.lines
        )
        .unwrap();
    }

    if vec_out {
        writeln!(
            code,
            "    for mi in cutlass.range_constexpr(mma_m):\n        for vm in cutlass.range_constexpr(2):\n            row = m0 + cD[(0, vm), mi, 0][0]\n            row_base = {idx_ty}(row) * {idx_ty}(width)\n            for ni in cutlass.range_constexpr(mma_n):\n                col0 = cD[(0, 0), 0, ni][1]\n                if (row < rows) and (col0 < width):"
        )
        .unwrap();

        elem_emitter.indent = "                    ".into();
        let mut pair_vals: Vec<(usize, DType, String, String)> = Vec::new();
        let mut v_emit0 = String::new();
        let mut v_emit1 = String::new();

        elem_emitter.lines.clear();
        elem_emitter.values.clear();
        elem_emitter.indices.clear();
        writeln!(
            v_emit0,
            "                    vn = 0\n                    col = col0\n                    idx = row_base + {idx_ty}(col0)"
        )
        .unwrap();
        let vals0: Vec<String> = full_outs
            .iter()
            .map(|&(_, v)| stored(elem_emitter.value(v, "idx".into()), body.type_of(v).dtype))
            .collect();
        write!(v_emit0, "{}", elem_emitter.lines).unwrap();

        elem_emitter.lines.clear();
        elem_emitter.values.clear();
        elem_emitter.indices.clear();
        writeln!(
            v_emit1,
            "                    vn = 1\n                    col = col0 + 1\n                    idx = row_base + {idx_ty}(col0 + 1)"
        )
        .unwrap();
        let vals1: Vec<String> = full_outs
            .iter()
            .map(|&(_, v)| stored(elem_emitter.value(v, "idx".into()), body.type_of(v).dtype))
            .collect();
        write!(v_emit1, "{}", elem_emitter.lines).unwrap();

        for ((&(o, v), v0), v1) in full_outs.iter().zip(vals0).zip(vals1) {
            pair_vals.push((o, body.type_of(v).dtype, v0, v1));
        }

        write!(code, "{v_emit0}{v_emit1}").unwrap();

        for (o, dt, v0, v1) in pair_vals {
            let ct = rmem_dtype(dt);
            writeln!(
                code,
                "                    _vo{o} = cute.make_rmem_tensor(2, {ct})\n                    _vo{o}[0] = {v0}\n                    _vo{o}[1] = {v1}\n                    cute.autovec_copy(_vo{o}, cute.make_tensor(out{o}.iterator + row_base + {idx_ty}(col0), cute.make_layout(2)))"
            )
            .unwrap();
        }
    } else {
        elem_emitter.indent = "                        ".into();

        for &(o, v) in &full_outs {
            let ty = body.type_of(v);
            let value = stored(elem_emitter.value(v, "idx".into()), ty.dtype);
            let at = gather_index("idx", &ty.shape, &layouts.outputs[o]);
            writeln!(
                elem_stores,
                "                        out{o}[{at}] = {value}"
            )
            .unwrap();
        }

        if !elem_stores.is_empty() {
            write!(
                code,
                "    for mi in cutlass.range_constexpr(mma_m):\n        for vm in cutlass.range_constexpr(2):\n            row = m0 + cD[(0, vm), mi, 0][0]\n            row_base = {idx_ty}(row) * {idx_ty}(width)\n            for ni in cutlass.range_constexpr(mma_n):\n                for vn in cutlass.range_constexpr(2):\n                    col = cD[(vn, 0), 0, ni][1]\n                    if (row < rows) and (col < width):\n                        idx = row_base + {idx_ty}(col)\n{}{elem_stores}",
                elem_emitter.lines
            )
            .unwrap();
        }
    }

    let used_ins = used(&code, "in", body.inputs().len());
    let used_outs = used(&code, "out", body.outputs().len());

    let unpack = |prefix: &str, indices: &[usize]| -> String {
        indices
            .iter()
            .enumerate()
            .map(|(i, k)| format!("    {prefix}{k} = {prefix}s[{i}]\n"))
            .collect()
    };

    let used_vars: Vec<Var> = used_ins
        .iter()
        .map(|&k| body.inputs()[k])
        .chain(used_outs.iter().map(|&k| body.outputs()[k]))
        .collect();

    let used_spans: Vec<usize> = used_ins
        .iter()
        .map(|&k| layouts.spans[k])
        .chain(
            used_outs
                .iter()
                .map(|&k| layouts.spans[body.inputs().len() + k]),
        )
        .collect();

    let indices = |ks: &[usize]| -> String { ks.iter().map(|k| format!("{k}, ")).collect() };

    let source = format!(
        r#"import operator

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

from lumen.codegen.dot_general.cuda.ampere_reduce import col_vec_reduce
from lumen.codegen.elementwise.cuda.kernel import FAST_MATH
from lumen.codegen.row.cuda.kernel import add_bf16, add_f16

math = {math}
TYPES = ({types})
SPANS = ({spans})
INPUTS = {inputs}
ALL_INPUTS = {all_inputs}
ALL_OUTPUTS = {all_outputs}
USED_INS = ({used_in_indices})
USED_OUTS = ({used_out_indices})


@cute.jit
def ROW_BODY(ins, outs, acc, cD, s_red, m0, rows, lane, warp_n, width: cutlass.Constexpr, tile_n: cutlass.Constexpr, mma_m: cutlass.Constexpr, mma_n: cutlass.Constexpr, atom_n: cutlass.Constexpr):
{unpack_ins}{unpack_outs}{code}"#,
        math = match crate::graph_compiler::config::config().fast_math {
            true => "FAST_MATH",
            false => "cute.math",
        },
        types = used_vars
            .iter()
            .map(|&v| match body.type_of(v).dtype {
                DType::Bool => format!("{}, ", unsigned(8)),
                d => format!("{}, ", cute_type(d).expect("a CuTe dtype")),
            })
            .collect::<String>(),
        spans = used_spans
            .iter()
            .map(|n| format!("{n}, "))
            .collect::<String>(),
        inputs = used_ins.len(),
        all_inputs = body.inputs().len(),
        all_outputs = body.outputs().len(),
        used_in_indices = indices(&used_ins),
        used_out_indices = indices(&used_outs),
        unpack_ins = unpack("in", &used_ins),
        unpack_outs = unpack("out", &used_outs),
    );

    let mut hasher = DefaultHasher::new();
    source.hash(&mut hasher);

    (format!("cuda_dot_row_{:016x}", hasher.finish()), source)
}

fn dot_row_tile_n(width: usize) -> usize {
    if width <= 64 {
        64
    } else if width <= 128 {
        128
    } else {
        256
    }
}

fn dot_row_configs(width: usize) -> Vec<Config> {
    let tn = dot_row_tile_n(width);
    let specs: &[(usize, usize, usize, usize)] = match tn {
        64 => &[(64, 32, 4, 3), (32, 32, 4, 3), (64, 32, 4, 4)],
        128 => &[
            (64, 32, 4, 3),
            (32, 32, 4, 4),
            (32, 32, 4, 3),
            (64, 32, 8, 3),
        ],
        _ => &[(64, 32, 8, 3), (32, 32, 4, 3), (32, 32, 4, 2)],
    };

    specs
        .iter()
        .map(|&(tile_m, tile_k, warps, stages)| Config {
            tile_m,
            tile_n: tn,
            tile_k,
            warps,
            stages,
        })
        .collect()
}

pub(crate) fn untuned_dot_row(m: usize, width: usize) -> Config {
    let tile_n = dot_row_tile_n(width);

    let (tile_m, warps, stages) = match (tile_n, m >= 2048) {
        (64, _) => (64, 4, 3),
        (128, true) => (64, 4, 3),
        (128, false) => (32, 4, 4),
        (_, true) => (64, 8, 3),
        (_, false) => (32, 4, 3),
    };

    Config {
        tile_m,
        tile_n,
        tile_k: 32,
        warps,
        stages,
    }
}

pub(crate) struct DotRow;

impl Kernel for DotRow {
    type Step = CudaStep;
    type Buffers = Tensors;
    type Config = Config;

    fn configs(&self, step: &CudaStep) -> Vec<Config> {
        let Primitive::Fusion { body, .. } = &step.primitive else {
            return Vec::new();
        };

        let Some(dot) = row_dot(body) else {
            return Vec::new();
        };

        let width = body.type_of(dot.output).shape[1];
        dot_row_configs(width)
    }

    fn accepts(&self, step: &CudaStep, config: &Config) -> bool {
        let Primitive::Fusion { body, .. } = &step.primitive else {
            return false;
        };

        let Some(dot) = row_dot(body) else {
            return false;
        };

        let width = body.type_of(dot.output).shape[1];
        let copy_threads_m = (config.warps * 32) / (config.tile_k / 8).max(1);
        config.tile_n == dot_row_tile_n(width)
            && config.tile_m >= copy_threads_m
            && config.tile_n >= copy_threads_m
            && config.tile_m.is_multiple_of(32)
            && matches!(config.warps, 4 | 8)
            && config.stages >= 2
    }

    fn run(
        &self,
        step: &CudaStep,
        config: Option<&Config>,
        (inputs, out, outs, _scratch): &Tensors,
    ) -> Result<(), String> {
        let Primitive::Fusion { body, .. } = &step.primitive else {
            unreachable!("a dot_row fusion step")
        };

        let dot = row_dot(body).expect("a dot_row fusion");
        let outputs: Vec<Tensor> = std::iter::once(out).chain(outs).cloned().collect();

        if outputs.iter().all(|t| t.numel() == 0) {
            return Ok(());
        }

        let pos = |v: Var| {
            body.inputs()
                .iter()
                .position(|&i| i == v)
                .expect("a dot operand")
        };

        let (lhs, rhs) = (pos(dot.inputs[0]), pos(dot.inputs[1]));

        let Primitive::DotGeneral {
            lhs_contracting,
            rhs_contracting,
            ..
        } = &dot.primitive
        else {
            unreachable!("a dot_general")
        };

        let rank = inputs[lhs].ndim();

        let a = match lhs_contracting[0] == rank - 1 {
            true => inputs[lhs].clone(),
            false => inputs[lhs].transpose(rank - 2, rank - 1),
        };

        let b = match rhs_contracting[0] == rank - 2 {
            true => inputs[rhs].clone(),
            false => inputs[rhs].transpose(rank - 2, rank - 1),
        };

        let tensors: Vec<Tensor> = inputs.iter().chain(&outputs).map(Tensor::flat).collect();
        let (ins, out_tensors) = tensors.split_at(inputs.len());

        let layouts = Layouts {
            inputs: inputs.iter().map(|t| t.strides().to_vec()).collect(),
            outputs: outputs.iter().map(|t| t.strides().to_vec()).collect(),
            spans: tensors.iter().map(Tensor::numel).collect(),
        };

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

        let code = step.memo.get(key, || {
            let by_value = vec![false; inputs.len()];
            Ok(emit_dot_row(body, dot, &by_value, &layouts))
        })?;

        let (name, source) = code.as_ref();
        let d_dtype = body.type_of(dot.output).dtype;
        let (rows, width) = (
            body.type_of(dot.output).shape[0],
            body.type_of(dot.output).shape[1],
        );
        let cfg = config
            .copied()
            .unwrap_or_else(|| untuned_dot_row(rows, width));

        crate::graph_compiler::python::cuda_dot_row(
            name,
            source,
            &a,
            &b,
            d_dtype,
            ins,
            out_tensors,
            width,
            &cfg,
        )
    }
}
