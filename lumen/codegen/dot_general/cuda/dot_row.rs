use std::collections::HashMap;
use std::fmt::Write;
use std::hash::{DefaultHasher, Hash, Hasher};

use super::{Config, used};
use crate::DType;
use crate::Tensor;
use crate::TensorOptions;
use crate::codegen::devices::cuda::{cute_type, unsigned};
use crate::codegen::elementwise::cuda::Layouts;
use crate::codegen::emitter::Emit;
use crate::codegen::emitter::cuda::Emitter;
use crate::codegen::kernel::Kernel;
use crate::codegen::kinds::{gemm_dot, row_reductions};
use crate::codegen::row::RowCodegen;
use crate::codegen::row::cuda::row_fits;
use crate::codegen::row::wide::{
    Cut, WideTiles, cut, early_outputs, tile_passes, tile_reductions, tile_scratch,
};
use crate::codegen::store::triton::gather_index;
use crate::graph::{Graph, Node, Primitive, Var};
use crate::graph_compiler::device::Cuda;
use crate::graph_compiler::elementwise;
use crate::plan::CudaStep;
use crate::plan::step::Tensors;
use crate::tensor::contiguous_strides;

pub(crate) const ROW_TILE: usize = 256;
pub(crate) const PARTIAL_TILE: usize = 128;

impl WideTiles for Cuda {
    const ROW_TILE: usize = ROW_TILE;
    const PARTIAL_TILE: usize = PARTIAL_TILE;

    fn reducible(dtype: DType) -> bool {
        matches!(dtype, DType::F32 | DType::F16 | DType::BF16 | DType::I32)
    }

    fn row_dot(body: &Graph) -> Option<&Node> {
        row_dot(body)
    }
}

pub(crate) fn dot_row_scratch(body: &Graph) -> usize {
    tile_scratch::<Cuda>(body).map_or(0, |s| s.bytes)
}

/// Matches an unbatched Ampere matmul fused with last-axis row reductions (single-tile or wide-row partials).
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

    if dot_shape.len() != 2 || dot_shape[1] <= 1 {
        return None;
    }

    let wide = dot_shape[1] > ROW_TILE;

    if wide && tile_reductions::<Cuda>(body).is_none() {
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

fn emit_wide_partials(
    body: &Graph,
    dot: &Node,
    by_value: &[bool],
    layouts: &Layouts,
    extra_types: &[(DType, usize)],
) -> (String, String) {
    let dot_shape = &body.type_of(dot.output).shape;
    let (rows, width) = (dot_shape[0], dot_shape[1]);
    let full_numel = rows * width;
    let tiles = width.div_ceil(PARTIAL_TILE);
    let reductions = row_reductions(body);
    let tiled = tile_reductions::<Cuda>(body).expect("a wide row's tile reductions");
    let early = early_outputs(body);
    let cut_kind = cut::<Cuda>(body, dot.output);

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

    let n_outs = body.outputs().len();
    let mut next_out = n_outs;

    let dot_out = (cut_kind == Cut::Dot).then(|| {
        let idx = next_out;
        next_out += 1;
        idx
    });

    let tile_outs: Vec<(usize, usize)> = tiled
        .iter()
        .map(|&k| {
            let idx = next_out;
            next_out += 1;
            (k, idx)
        })
        .collect();

    let cut_out = match cut_kind {
        Cut::Scratch(u) => {
            let idx = next_out;
            Some((u, idx))
        }
        _ => None,
    };

    let mut fixed: HashMap<Var, String> = HashMap::new();
    fixed.insert(dot.output, dot_expr);

    let mut in_elem = vec![false; body.types.len()];
    let mut stack: Vec<Var> = Vec::new();
    stack.extend(early.iter().map(|&k| body.outputs()[k]));

    if let Some((u, _)) = cut_out {
        stack.push(u);
    }

    let producer: HashMap<Var, &Node> = body.nodes().iter().map(|n| (n.output, n)).collect();

    while let Some(v) = stack.pop() {
        if std::mem::replace(&mut in_elem[v], true) || v == dot.output {
            continue;
        }

        if let Some(n) = producer.get(&v) {
            stack.extend(&n.inputs);
        }
    }

    let mut tile_uses = vec![0usize; body.types.len()];

    for &k in &tiled {
        let mut seen = vec![false; body.types.len()];
        let mut st = vec![reductions[k].inputs[0]];

        while let Some(v) = st.pop() {
            if std::mem::replace(&mut seen[v], true) || v == dot.output {
                continue;
            }

            tile_uses[v] += 1;

            if let Some(n) = producer.get(&v) {
                st.extend(&n.inputs);
            }
        }
    }

    let mut code = String::new();
    let vec2 = width.is_multiple_of(2);

    for (k, &v) in body.inputs().iter().enumerate() {
        let uses = usize::from(in_elem[v]) + tile_uses[v];

        if uses == 0 {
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
            fixed.insert(v, format!("in{k}[0]"));
        } else if contiguous && preloadable && ty.shape == [rows, width] && uses >= 2 {
            let ct = rmem_dtype(ty.dtype);

            if vec2 {
                writeln!(
                    code,
                    "    ri{k} = cute.make_rmem_tensor(((2, 2), mma_m, mma_n), {ct})\n    for mi in cutlass.range_constexpr(mma_m):\n        for vm in cutlass.range_constexpr(2):\n            row = m0 + cD[(0, vm), mi, 0][0]\n            row_base = {idx_ty}(row) * {idx_ty}(cols)\n            for ni in cutlass.range_constexpr(mma_n):\n                col0 = n0 + cD[(0, 0), 0, ni][1]\n                if (row < rows) and (col0 < cols):\n                    _g = cute.make_tensor(in{k}.iterator + row_base + {idx_ty}(col0), cute.make_layout(2))\n                    _v = cute.make_rmem_tensor(2, {ct})\n                    cute.autovec_copy(_g, _v)\n                    ri{k}[(0, vm), mi, ni] = _v[0]\n                    ri{k}[(1, vm), mi, ni] = _v[1]\n                else:\n                    ri{k}[(0, vm), mi, ni] = {ct}(0)\n                    ri{k}[(1, vm), mi, ni] = {ct}(0)"
                )
                .unwrap();
            } else {
                writeln!(
                    code,
                    "    ri{k} = cute.make_rmem_tensor(((2, 2), mma_m, mma_n), {ct})\n    for mi in cutlass.range_constexpr(mma_m):\n        for vm in cutlass.range_constexpr(2):\n            row = m0 + cD[(0, vm), mi, 0][0]\n            row_base = {idx_ty}(row) * {idx_ty}(cols)\n            for ni in cutlass.range_constexpr(mma_n):\n                for vn in cutlass.range_constexpr(2):\n                    col = n0 + cD[(vn, 0), 0, ni][1]\n                    if (row < rows) and (col < cols):\n                        ri{k}[(vn, vm), mi, ni] = in{k}[row_base + {idx_ty}(col)]\n                    else:\n                        ri{k}[(vn, vm), mi, ni] = {ct}(0)"
                )
                .unwrap();
            }

            fixed.insert(v, format!("ri{k}[(vn, vm), mi, ni]"));
        } else if contiguous && preloadable && ty.shape == [width] {
            let ct = rmem_dtype(ty.dtype);

            if vec2 {
                writeln!(
                    code,
                    "    ri{k} = cute.make_rmem_tensor((2, mma_n), {ct})\n    for ni in cutlass.range_constexpr(mma_n):\n        col0 = n0 + cD[(0, 0), 0, ni][1]\n        if col0 < cols:\n            _g = cute.make_tensor(in{k}.iterator + {idx_ty}(col0), cute.make_layout(2))\n            _v = cute.make_rmem_tensor(2, {ct})\n            cute.autovec_copy(_g, _v)\n            ri{k}[0, ni] = _v[0]\n            ri{k}[1, ni] = _v[1]\n        else:\n            ri{k}[0, ni] = {ct}(0)\n            ri{k}[1, ni] = {ct}(0)"
                )
                .unwrap();
            } else {
                writeln!(
                    code,
                    "    ri{k} = cute.make_rmem_tensor((2, mma_n), {ct})\n    for ni in cutlass.range_constexpr(mma_n):\n        for vn in cutlass.range_constexpr(2):\n            col = n0 + cD[(vn, 0), 0, ni][1]\n            if col < cols:\n                ri{k}[vn, ni] = in{k}[col]\n            else:\n                ri{k}[vn, ni] = {ct}(0)"
                )
                .unwrap();
            }

            fixed.insert(v, format!("ri{k}[vn, ni]"));
        }
    }

    let mut emitter = Emitter::new(body, by_value);
    emitter.strides = layouts.inputs.clone();
    emitter.fixed = fixed;

    let mut elem_targets: Vec<(usize, Var, bool)> = Vec::new();

    if let Some(idx) = dot_out {
        elem_targets.push((idx, dot.output, true));
    }

    for &k in &early {
        let v = body.outputs()[k];
        let ty = body.type_of(v);
        let ok = ty.shape == [rows, width]
            && ty.dtype != DType::Bool
            && layouts.outputs[k] == contiguous_strides(&ty.shape);
        elem_targets.push((k, v, ok));
    }

    if let Some((u, idx)) = cut_out {
        elem_targets.push((idx, u, body.type_of(u).dtype != DType::Bool));
    }

    if !elem_targets.is_empty() {
        let all_vec = vec2 && elem_targets.iter().all(|&(_, _, ok)| ok);

        if all_vec {
            writeln!(
                code,
                "    for mi in cutlass.range_constexpr(mma_m):\n        for vm in cutlass.range_constexpr(2):\n            row = m0 + cD[(0, vm), mi, 0][0]\n            row_base = {idx_ty}(row) * {idx_ty}(cols)\n            for ni in cutlass.range_constexpr(mma_n):\n                col0 = n0 + cD[(0, 0), 0, ni][1]\n                if (row < rows) and (col0 < cols):"
            )
            .unwrap();

            emitter.indent = "                    ".into();
            emitter.lines.clear();
            emitter.values.clear();
            emitter.indices.clear();
            writeln!(
                code,
                "                    vn = 0\n                    col = col0\n                    idx = row_base + {idx_ty}(col0)"
            )
            .unwrap();

            let vals0: Vec<String> = elem_targets
                .iter()
                .map(|&(_, v, _)| stored(emitter.value(v, "idx".into()), body.type_of(v).dtype))
                .collect();

            write!(code, "{}", emitter.lines).unwrap();
            emitter.lines.clear();
            emitter.values.clear();
            emitter.indices.clear();
            writeln!(
                code,
                "                    vn = 1\n                    col = col0 + 1\n                    idx = row_base + {idx_ty}(col0 + 1)"
            )
            .unwrap();

            let vals1: Vec<String> = elem_targets
                .iter()
                .map(|&(_, v, _)| stored(emitter.value(v, "idx".into()), body.type_of(v).dtype))
                .collect();

            write!(code, "{}", emitter.lines).unwrap();

            for ((&(out_idx, v, _), v0), v1) in elem_targets.iter().zip(vals0).zip(vals1) {
                let ct = rmem_dtype(body.type_of(v).dtype);
                writeln!(
                    code,
                    "                    _vo{out_idx} = cute.make_rmem_tensor(2, {ct})\n                    _vo{out_idx}[0] = {v0}\n                    _vo{out_idx}[1] = {v1}\n                    cute.autovec_copy(_vo{out_idx}, cute.make_tensor(out{out_idx}.iterator + row_base + {idx_ty}(col0), cute.make_layout(2)))"
                )
                .unwrap();
            }
        } else {
            writeln!(
                code,
                "    for mi in cutlass.range_constexpr(mma_m):\n        for vm in cutlass.range_constexpr(2):\n            row = m0 + cD[(0, vm), mi, 0][0]\n            row_base = {idx_ty}(row) * {idx_ty}(cols)\n            for ni in cutlass.range_constexpr(mma_n):\n                for vn in cutlass.range_constexpr(2):\n                    col = n0 + cD[(vn, 0), 0, ni][1]\n                    if (row < rows) and (col < cols):\n                        idx = row_base + {idx_ty}(col)"
            )
            .unwrap();

            emitter.indent = "                        ".into();
            emitter.lines.clear();
            emitter.values.clear();
            emitter.indices.clear();
            let mut stores = String::new();

            for &(out_idx, v, _) in &elem_targets {
                let ty = body.type_of(v);
                let val = stored(emitter.value(v, "idx".into()), ty.dtype);

                let at = match out_idx < n_outs {
                    true => gather_index("idx", &ty.shape, &layouts.outputs[out_idx]),
                    false => "idx".into(),
                };

                writeln!(stores, "                        out{out_idx}[{at}] = {val}").unwrap();
            }

            write!(code, "{}{stores}", emitter.lines).unwrap();
        }
    }

    for &(k, out_idx) in &tile_outs {
        let node = reductions[k];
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
            "    rf{k} = cute.make_rmem_tensor(((2, 2), mma_m, mma_n), {acc_ty})\n    for mi in cutlass.range_constexpr(mma_m):\n        for vm in cutlass.range_constexpr(2):\n            row = m0 + cD[(0, vm), mi, 0][0]\n            row_base = {idx_ty}(row) * {idx_ty}(cols)\n            for ni in cutlass.range_constexpr(mma_n):\n                for vn in cutlass.range_constexpr(2):\n                    col = n0 + cD[(vn, 0), 0, ni][1]\n                    if (row < rows) and (col < cols):\n                        idx = row_base + {idx_ty}(col)"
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
            "                        rf{k}[(vn, vm), mi, ni] = {val}\n                    else:\n                        rf{k}[(vn, vm), mi, ni] = {init}"
        )
        .unwrap();

        writeln!(
            code,
            "    p{k} = grouped_col_stats(rf{k}, cD, partial_tile, num_groups, {op}, s_red, warp_n, atom_n, {init})"
        )
        .unwrap();

        let cast_val = match out_dtype == acc_dtype {
            true => format!("p{k}[vm, mi, g]"),
            false => {
                let out_ty = cute_type(out_dtype).expect("a CuTe dtype");
                format!("p{k}[vm, mi, g].to({out_ty})")
            }
        };

        writeln!(
            code,
            "    if (warp_n == 0) and ((lane & 3) == 0):\n        for mi in cutlass.range_constexpr(mma_m):\n            for vm in cutlass.range_constexpr(2):\n                row = m0 + cD[(0, vm), mi, 0][0]\n                if row < rows:\n                    for g in cutlass.range_constexpr(num_groups):\n                        t_col = (n0 // partial_tile) + g\n                        if t_col < {tiles}:\n                            out{out_idx}[Int64(row) * Int64({tiles}) + Int64(t_col)] = {cast_val}"
        )
        .unwrap();
    }

    let all_outputs = n_outs + extra_types.len();
    let used_ins = used(&code, "in", body.inputs().len());
    let used_outs = used(&code, "out", all_outputs);

    let unpack = |prefix: &str, indices: &[usize]| -> String {
        indices
            .iter()
            .enumerate()
            .map(|(i, k)| format!("    {prefix}{k} = {prefix}s[{i}]\n"))
            .collect()
    };

    let out_info = |k: usize| -> (DType, usize) {
        if k < n_outs {
            (
                body.type_of(body.outputs()[k]).dtype,
                layouts.spans[body.inputs().len() + k],
            )
        } else {
            extra_types[k - n_outs]
        }
    };

    let mut types = String::new();
    let mut spans = String::new();

    for &k in &used_ins {
        let dt = body.type_of(body.inputs()[k]).dtype;
        let t = match dt {
            DType::Bool => unsigned(8),
            d => cute_type(d).expect("a CuTe dtype"),
        };
        write!(types, "{t}, ").unwrap();
        write!(spans, "{}, ", layouts.spans[k]).unwrap();
    }

    for &k in &used_outs {
        let (dt, sp) = out_info(k);
        let t = match dt {
            DType::Bool => unsigned(8),
            d => cute_type(d).expect("a CuTe dtype"),
        };
        write!(types, "{t}, ").unwrap();
        write!(spans, "{sp}, ").unwrap();
    }

    let indices = |ks: &[usize]| -> String { ks.iter().map(|k| format!("{k}, ")).collect() };

    let source = format!(
        r#"import operator

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

from lumen.codegen.dot_general.cuda.ampere_reduce import grouped_col_stats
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
def ROW_BODY(ins, outs, acc, cD, s_red, m0, n0, rows, cols, lane, warp_n, width: cutlass.Constexpr, tile_n: cutlass.Constexpr, mma_m: cutlass.Constexpr, mma_n: cutlass.Constexpr, atom_n: cutlass.Constexpr, partial_tile: cutlass.Constexpr, num_groups: cutlass.Constexpr):
{unpack_ins}{unpack_outs}{code}"#,
        math = match crate::graph_compiler::config::config().fast_math {
            true => "FAST_MATH",
            false => "cute.math",
        },
        inputs = used_ins.len(),
        all_inputs = body.inputs().len(),
        all_outputs = all_outputs,
        used_in_indices = indices(&used_ins),
        used_out_indices = indices(&used_outs),
        unpack_ins = unpack("in", &used_ins),
        unpack_outs = unpack("out", &used_outs),
    );

    let mut hasher = DefaultHasher::new();
    source.hash(&mut hasher);

    (
        format!("cuda_dot_row_partials_{:016x}", hasher.finish()),
        source,
    )
}

fn emit_wide_combine(
    plan: &crate::codegen::row::triton::CombinePlan,
    by_value: &[bool],
    layouts: &Layouts,
) -> Result<(String, String), String> {
    let body = &plan.graph;
    let (rows, width, tiles) = (plan.rows, plan.width, plan.tiles);
    let full_numel = rows * width;

    let mut emitter = Emitter::new(body, by_value);
    emitter.strides = layouts.inputs.clone();
    let mut code = String::new();
    let mut red_types = String::new();
    let mut red_type_names = String::new();

    for (s, &(var, input_idx)) in plan.tiled.iter().enumerate() {
        let node = body
            .nodes()
            .iter()
            .find(|n| n.output == var)
            .expect("a tiled reduction node");

        let out_dtype = body.type_of(var).dtype;

        let acc_dtype = match out_dtype {
            DType::F16 | DType::BF16 => DType::F32,
            d => d,
        };

        let acc_ty = cute_type(acc_dtype).expect("a CuTe dtype");
        let in_dtype = body.type_of(body.inputs()[input_idx]).dtype;
        let init = identity(node, acc_dtype);
        let op = warp_op(node, out_dtype);
        write!(red_types, "{acc_ty}, ").unwrap();
        write!(red_type_names, "\"{acc_ty}\", ").unwrap();

        let read = match in_dtype == acc_dtype {
            true => format!("in{input_idx}[Int64(row) * Int64({tiles}) + Int64(tc)]"),
            false => format!("in{input_idx}[Int64(row) * Int64({tiles}) + Int64(tc)].to({acc_ty})"),
        };

        let comb = match (&node.primitive, out_dtype) {
            (Primitive::ReduceSum { .. }, DType::F16 | DType::BF16) => {
                let t = cute_type(out_dtype).expect("a CuTe dtype");
                format!(
                    "math.add(acc{s}, {read}, rounding=math.RoundingMode.NEAREST_EVEN).to({t}).to(cutlass.Float32)"
                )
            }
            (Primitive::ReduceSum { .. }, d) if d.is_float() => {
                format!("math.add(acc{s}, {read}, rounding=math.RoundingMode.NEAREST_EVEN)")
            }
            (Primitive::ReduceSum { .. }, _) => format!("acc{s} + {read}"),
            (Primitive::ReduceMax { .. }, d) if d.is_float() => {
                format!("math.max(acc{s}, {read}, propagate_nan=True)")
            }
            (Primitive::ReduceMax { .. }, _) => format!("cutlass.max(acc{s}, {read})"),
            _ => unreachable!("a row reduction"),
        };

        writeln!(
            code,
            "    acc{s} = {init}\n    if row < rows:\n        tc = Int32(tid)\n        while tc < {tiles}:\n            acc{s} = {comb}\n            tc += threads_per_row\n    r{s} = reduce_stage(acc{s}, {op}, {init}, {s}, threads_per_row, cluster_n, bufs, mbar_ptr, {acc_ty})"
        )
        .unwrap();

        let val_fixed = match out_dtype == acc_dtype {
            true => format!("r{s}"),
            false => {
                let out_ty = cute_type(out_dtype).expect("a CuTe dtype");
                format!("r{s}.to({out_ty})")
            }
        };

        emitter.fixed.insert(var, val_fixed);
    }

    let idx_ty = match full_numel <= i32::MAX as usize {
        true => "Int32",
        false => "Int64",
    };

    let full_outs: Vec<(usize, Var)> = body
        .outputs()
        .iter()
        .enumerate()
        .filter(|(_, v)| body.type_of(**v).numel() == full_numel)
        .map(|(o, &v)| (o, v))
        .collect();

    let full_ins: Vec<(usize, Var)> = body
        .inputs()
        .iter()
        .enumerate()
        .filter(|(_, v)| body.type_of(**v).numel() == full_numel)
        .map(|(k, &v)| (k, v))
        .collect();

    let vec4 = width.is_multiple_of(4)
        && !full_outs.is_empty()
        && full_outs.iter().all(|&(o, v)| {
            let ty = body.type_of(v);
            ty.shape == [rows, width]
                && ty.dtype != DType::Bool
                && layouts.outputs[o] == contiguous_strides(&ty.shape)
        })
        && full_ins.iter().all(|&(k, v)| {
            let ty = body.type_of(v);
            ty.shape == [rows, width]
                && ty.dtype != DType::Bool
                && layouts.inputs[k] == contiguous_strides(&ty.shape)
        });

    let mut row_emitter = Emitter::new(body, by_value);
    row_emitter.strides = layouts.inputs.clone();
    row_emitter.fixed = emitter.fixed.clone();
    row_emitter.indent = "        ".into();

    let mut row_stores = String::new();

    for (o, &v) in body.outputs().iter().enumerate() {
        let ty = body.type_of(v);

        if ty.numel() != full_numel {
            let val = stored(row_emitter.value(v, "row".into()), ty.dtype);
            let at = gather_index("row", &ty.shape, &layouts.outputs[o]);
            writeln!(row_stores, "        out{o}[{at}] = {val}").unwrap();
        }
    }

    let mut body_code = String::new();
    write!(body_code, "{code}").unwrap();

    if !row_stores.is_empty() {
        write!(
            body_code,
            "    if (row < rows) and (tid == 0):\n{}{row_stores}",
            row_emitter.lines
        )
        .unwrap();
    }

    if vec4 {
        let mut elem_emitter = Emitter::new(body, by_value);
        elem_emitter.strides = layouts.inputs.clone();
        elem_emitter.fixed = emitter.fixed.clone();
        elem_emitter.locals = 1000;
        elem_emitter.indent = "            ".into();

        writeln!(
            body_code,
            "    if row < rows:\n        row_base = {idx_ty}(row) * {idx_ty}(width)\n        col = Int32(tid) * 4\n        while col < width:\n            base = row_base + {idx_ty}(col)"
        )
        .unwrap();

        for &(k, v) in &full_ins {
            let ct = rmem_dtype(body.type_of(v).dtype);
            writeln!(
                body_code,
                "            _vi{k} = cute.make_rmem_tensor(4, {ct})\n            cute.autovec_copy(cute.make_tensor(in{k}.iterator + base, cute.make_layout(4)), _vi{k})"
            )
            .unwrap();
        }

        for &(o, v) in &full_outs {
            let ct = rmem_dtype(body.type_of(v).dtype);
            writeln!(
                body_code,
                "            _vo{o} = cute.make_rmem_tensor(4, {ct})"
            )
            .unwrap();
        }

        // Preload any 1D [width] contiguous non-Bool inputs via vec4 too.
        let vec_in1d: Vec<(usize, Var)> = body
            .inputs()
            .iter()
            .enumerate()
            .filter(|&(k, v)| {
                let ty = body.type_of(*v);
                ty.shape == [width]
                    && ty.dtype != DType::Bool
                    && layouts.inputs[k] == contiguous_strides(&ty.shape)
            })
            .map(|(k, &v)| (k, v))
            .collect();

        for &(k, v) in &vec_in1d {
            let ct = rmem_dtype(body.type_of(v).dtype);
            writeln!(
                body_code,
                "            _vw{k} = cute.make_rmem_tensor(4, {ct})\n            cute.autovec_copy(cute.make_tensor(in{k}.iterator + {idx_ty}(col), cute.make_layout(4)), _vw{k})"
            )
            .unwrap();
        }

        for lane_j in 0..4 {
            elem_emitter.lines.clear();
            elem_emitter.values.clear();
            elem_emitter.indices.clear();
            for &(_, v) in &full_ins {
                let k = body.inputs().iter().position(|&i| i == v).unwrap();
                elem_emitter.fixed.insert(v, format!("_vi{k}[{lane_j}]"));
            }
            for &(_, v) in &vec_in1d {
                let k = body.inputs().iter().position(|&i| i == v).unwrap();
                elem_emitter.fixed.insert(v, format!("_vw{k}[{lane_j}]"));
            }
            writeln!(body_code, "            idx = base + {idx_ty}({lane_j})").unwrap();
            let mut stores = String::new();

            for &(o, v) in &full_outs {
                let val = stored(elem_emitter.value(v, "idx".into()), body.type_of(v).dtype);
                writeln!(stores, "            _vo{o}[{lane_j}] = {val}").unwrap();
            }

            write!(body_code, "{}{stores}", elem_emitter.lines).unwrap();
        }

        for &(o, _) in &full_outs {
            writeln!(
                body_code,
                "            cute.autovec_copy(_vo{o}, cute.make_tensor(out{o}.iterator + base, cute.make_layout(4)))"
            )
            .unwrap();
        }

        writeln!(body_code, "            col += threads_per_row * 4").unwrap();
    } else if !full_outs.is_empty() {
        let mut elem_emitter = Emitter::new(body, by_value);
        elem_emitter.strides = layouts.inputs.clone();
        elem_emitter.fixed = emitter.fixed.clone();
        elem_emitter.locals = 1000;
        elem_emitter.indent = "            ".into();
        let mut elem_stores = String::new();

        for &(o, v) in &full_outs {
            let ty = body.type_of(v);
            let val = stored(elem_emitter.value(v, "idx".into()), ty.dtype);
            let at = gather_index("idx", &ty.shape, &layouts.outputs[o]);
            writeln!(elem_stores, "            out{o}[{at}] = {val}").unwrap();
        }

        write!(
            body_code,
            "    if row < rows:\n        col = Int32(tid)\n        while col < width:\n            idx = {idx_ty}(row) * {idx_ty}(width) + {idx_ty}(col)\n{}{elem_stores}            col += threads_per_row\n",
            elem_emitter.lines
        )
        .unwrap();
    }

    let in_count = body.inputs().len();
    let out_count = body.outputs().len();
    let in_args: String = (0..in_count).map(|k| format!("in{k}, ")).collect();
    let out_args: String = (0..out_count).map(|k| format!("out{k}, ")).collect();
    let unpack_ins: String = (0..in_count)
        .map(|k| format!("    in{k} = ins[{k}]\n"))
        .collect();
    let unpack_outs: String = (0..out_count)
        .map(|k| format!("    out{k} = outs[{k}]\n"))
        .collect();

    let mut types = String::new();
    let mut in_type_names = String::new();
    let mut out_type_names = String::new();
    let mut spans = String::new();

    for (k, &v) in body.inputs().iter().enumerate() {
        let t = match body.type_of(v).dtype {
            DType::Bool => unsigned(8),
            d => cute_type(d).expect("a CuTe dtype"),
        };
        write!(types, "{t}, ").unwrap();
        write!(in_type_names, "\"{t}\", ").unwrap();
        write!(spans, "{}, ", layouts.spans[k]).unwrap();
    }

    for (k, &v) in body.outputs().iter().enumerate() {
        let t = match body.type_of(v).dtype {
            DType::Bool => unsigned(8),
            d => cute_type(d).expect("a CuTe dtype"),
        };
        write!(types, "{t}, ").unwrap();
        write!(out_type_names, "\"{t}\", ").unwrap();
        write!(spans, "{}, ", layouts.spans[in_count + k]).unwrap();
    }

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
RED_TYPES = ({red_type_names})


@cute.jit
def body(ins, outs, row, cluster_y, tid, rows, width: cutlass.Constexpr, threads_per_row: cutlass.Constexpr, cluster_n: cutlass.Constexpr, bufs, mbar_ptr):
{unpack_ins}{unpack_outs}{body_code}

@cute.jit
def launch({in_args}{out_args}rows: Int64, blocks: Int32, stream: cuda.CUstream, threads_per_row: cutlass.Constexpr, num_threads: cutlass.Constexpr, cluster_n: cutlass.Constexpr):
    RowKernel(body, ({types}), ({spans}), {width}, ({red_types}), threads_per_row, num_threads, cluster_n).launch([{in_args}], [{out_args}], rows, blocks, stream)
"#,
        math = match crate::graph_compiler::config::config().fast_math {
            true => "FAST_MATH",
            false => "cute.math",
        },
    );

    let mut hasher = DefaultHasher::new();
    source.hash(&mut hasher);

    Ok((
        format!("cuda_dot_row_combine_{:016x}", hasher.finish()),
        source,
    ))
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
    if width > ROW_TILE {
        return [
            (128, 128, 32, 4, 3),
            (128, 128, 32, 8, 3),
            (128, 128, 64, 4, 2),
            (128, 128, 64, 8, 3),
            (128, 256, 32, 8, 2),
            (128, 256, 32, 8, 3),
            (64, 128, 32, 4, 3),
            (64, 256, 32, 8, 3),
        ]
        .into_iter()
        .map(|(tile_m, tile_n, tile_k, warps, stages)| Config {
            tile_m,
            tile_n,
            tile_k,
            warps,
            stages,
        })
        .collect();
    }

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
    if width > ROW_TILE {
        let (tile_m, tile_n, warps, stages) = match m >= 2048 {
            true => (64, 256, 8, 3),
            false => (64, 128, 4, 3),
        };

        return Config {
            tile_m,
            tile_n,
            tile_k: 32,
            warps,
            stages,
        };
    }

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

        let tile_n_ok = match width > ROW_TILE {
            true => config.tile_n == 128 || config.tile_n == 256,
            false => config.tile_n == dot_row_tile_n(width),
        };

        tile_n_ok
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
        (inputs, out, outs, scratch): &Tensors,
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

        let d_dtype = body.type_of(dot.output).dtype;
        let (rows, width) = (
            body.type_of(dot.output).shape[0],
            body.type_of(dot.output).shape[1],
        );
        let cfg = config
            .copied()
            .unwrap_or_else(|| untuned_dot_row(rows, width));

        if width <= ROW_TILE {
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

            return crate::graph_compiler::python::cuda_dot_row(
                name,
                source,
                &a,
                &b,
                d_dtype,
                ins,
                out_tensors,
                width,
                &cfg,
                0,
            );
        }

        // Wide `dot_row`: carve scratch, launch partials GEMM, then combine with the CUDA row kernel.
        let scratch_layout = tile_scratch::<Cuda>(body).expect("a wide row's scratch layout");
        let passes = tile_passes::<Cuda>(body).expect("a wide row's tile passes");
        let tiled = tile_reductions::<Cuda>(body).expect("a wide row's tile reductions");
        let cut_kind = cut::<Cuda>(body, dot.output);
        let reductions = row_reductions(body);
        let tiles = width.div_ceil(PARTIAL_TILE);

        let owned_scratch = match scratch {
            Some(s) if s.numel() >= scratch_layout.bytes => s.clone(),
            _ => unsafe {
                Tensor::empty(
                    &[scratch_layout.bytes],
                    TensorOptions::new().dtype(DType::U8).device(out.device()),
                )
            },
        };

        let row_dims = [rows, width];
        let tile_dims = [rows, tiles];
        let mut extra_outs: Vec<Tensor> = outputs.clone();
        let mut extra_types: Vec<(DType, usize)> = Vec::new();

        let dotv = scratch_layout.dot.map(|offset| {
            let dt = body.type_of(dot.output).dtype;
            owned_scratch.view_bytes(offset, dt, &row_dims)
        });

        if let Some(t) = &dotv {
            extra_outs.push(t.clone());
            extra_types.push((t.dtype(), t.numel()));
        }

        let tile_bufs: Vec<Tensor> = tiled
            .iter()
            .zip(&scratch_layout.partials)
            .map(|(&k, &offset)| {
                let dt = body.type_of(reductions[k].output).dtype;
                owned_scratch.view_bytes(offset, dt, &tile_dims)
            })
            .collect();

        for t in &tile_bufs {
            extra_outs.push(t.clone());
            extra_types.push((t.dtype(), t.numel()));
        }

        let cutv = match (cut_kind, scratch_layout.cut) {
            (Cut::Scratch(u), Some(offset)) => {
                let dt = body.type_of(u).dtype;
                Some(owned_scratch.view_bytes(offset, dt, &row_dims))
            }
            _ => None,
        };

        if let Some(t) = &cutv {
            extra_outs.push(t.clone());
            extra_types.push((t.dtype(), t.numel()));
        }

        let all_tensors: Vec<Tensor> = inputs.iter().chain(&extra_outs).map(Tensor::flat).collect();
        let (ins, out_tensors) = all_tensors.split_at(inputs.len());

        let layouts = Layouts {
            inputs: inputs.iter().map(|t| t.strides().to_vec()).collect(),
            outputs: extra_outs.iter().map(|t| t.strides().to_vec()).collect(),
            spans: all_tensors.iter().map(Tensor::numel).collect(),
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

        let partials_code = step.memo.get(key, || {
            let by_value = vec![false; inputs.len()];
            Ok(emit_wide_partials(
                body,
                dot,
                &by_value,
                &layouts,
                &extra_types,
            ))
        })?;

        let (p_name, p_source) = partials_code.as_ref();

        crate::graph_compiler::python::cuda_dot_row(
            p_name,
            p_source,
            &a,
            &b,
            d_dtype,
            ins,
            out_tensors,
            width,
            &cfg,
            PARTIAL_TILE,
        )?;

        let plan = crate::codegen::row::triton::combine_plan(
            body,
            dot.output,
            &tiled,
            cut_kind,
            &passes.early,
            &passes.combine,
            PARTIAL_TILE,
        );

        let mut combine_ins: Vec<Tensor> =
            passes.combine.iter().map(|&i| inputs[i].clone()).collect();
        combine_ins.extend(tile_bufs);

        if let Some(t) = dotv.or(cutv) {
            combine_ins.push(t);
        } else if let Cut::Output(k) = cut_kind {
            combine_ins.push(outputs[k].clone());
        }

        let combine_outs: Vec<Tensor> = (0..outputs.len())
            .filter(|k| !passes.early.contains(k))
            .map(|k| outputs[k].clone())
            .collect();

        let combine_flat: Vec<Tensor> = combine_ins
            .iter()
            .chain(&combine_outs)
            .map(Tensor::flat)
            .collect();

        let combine_layouts = Layouts {
            inputs: combine_ins.iter().map(|t| t.strides().to_vec()).collect(),
            outputs: combine_outs.iter().map(|t| t.strides().to_vec()).collect(),
            spans: combine_flat.iter().map(Tensor::numel).collect(),
        };

        let combine_key = key ^ 0x434F_4D42_494E_4500u64;

        let combine_code = step.memo.get(combine_key, || {
            let by_value = vec![false; combine_ins.len()];

            match plan.no_rows {
                true => Cuda::row(&plan.graph, &by_value, &combine_layouts),
                false => emit_wide_combine(&plan, &by_value, &combine_layouts),
            }
        })?;

        let (c_name, c_source) = combine_code.as_ref();
        let combine_width = if plan.no_rows { plan.tiles } else { plan.width };

        let launched = crate::graph_compiler::python::cuda_row(
            c_name,
            c_source,
            &combine_flat,
            rows,
            combine_width,
        )?;

        if !launched {
            return Err(format!(
                "{c_name}: combine row kernel did not fit in shared memory"
            ));
        }

        Ok(())
    }
}
