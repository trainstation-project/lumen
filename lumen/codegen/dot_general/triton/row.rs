//! Triton GEMMs fused with the row reductions reading their product: the epilogue of a tile holding whole
//! rows, and the column partials of wider rows.

use std::fmt::Write;

use indoc::formatdoc;

use super::{PARTIAL_WIDTH, ROW_TILE};
use crate::DType;
use crate::codegen::devices::triton::*;
use crate::codegen::emitter::Emit;
use crate::codegen::emitter::triton::Emitter;
use crate::codegen::kinds::{gemm_dot, row_partials, row_reductions};
use crate::codegen::reduction::triton::reduce_along;
use crate::codegen::row::triton::*;
use crate::codegen::store::triton::{load, stored_at};
use crate::graph::{Graph, Node, Primitive, Var};
use crate::graph_compiler::elementwise;

/// The shared start of a GEMM row epilogue: the input loads it defines, then its statements binding
/// the inputs and output pointers packed in `EXTRA`, the product's flat index `j`, the rows' mask and
/// the product `value` in the dot's dtype; with the output pointers' names.
fn preamble(
    body: &Graph,
    by_value: &[bool],
    dot: &Node,
    inputs: &[(&[usize], &[usize])],
    outputs: &[(&[usize], &[usize])],
    [rows, cols]: [usize; 2],
) -> (String, String, Vec<String>) {
    let t = triton_type(body.type_of(dot.output).dtype).expect("a Triton dtype");

    let loads: String = inputs
        .iter()
        .enumerate()
        .filter(|&(k, _)| !by_value[k])
        .map(|(k, &(shape, strides))| {
            let (name, source) = load(shape, strides);
            source.replace(&format!("def {name}("), &format!("def LOAD{k}(")) + "\n\n"
        })
        .collect();

    let mut code: String = (0..inputs.len())
        .map(|k| format!("    in{k} = EXTRA[{k}]\n"))
        .collect();

    let pointers: Vec<String> = (0..outputs.len())
        .map(|o| match o {
            0 => "ptr".to_string(),
            _ => {
                writeln!(code, "    out{o} = EXTRA[{}]", inputs.len() + o - 1).unwrap();
                format!("out{o}")
            }
        })
        .collect();

    writeln!(
        code,
        "    j = m * {cols} + n\n    row_mask = m < {rows}\n    product = value.to({t})"
    )
    .unwrap();

    (loads, code, pointers)
}

/// Generates the GEMM epilogue of a `dot_row` fusion: its program's tile holds whole output rows, so
/// the row's reductions run over the accumulator `value` and its outputs are written from registers,
/// the product never reaching memory. `inputs` and `outputs` are the fusion's layouts; `rows` and
/// `cols` the product's.
pub(crate) fn row_epilogue(
    body: &Graph,
    by_value: &[bool],
    dot: &Node,
    inputs: &[(&[usize], &[usize])],
    outputs: &[(&[usize], &[usize])],
    [rows, cols]: [usize; 2],
) -> (String, String) {
    let (loads, mut code, pointers) = preamble(body, by_value, dot, inputs, outputs, [rows, cols]);
    let mut emitter = Emitter::new(body, by_value);
    emitter.tile = Some(dot.output);

    emitter
        .values
        .insert((dot.output, "j".into()), "product".into());

    let mut combines = String::new();

    for (k, node) in reductions(body).into_iter().enumerate() {
        whole(&mut emitter, k, node, &mut combines);
    }

    for (o, &v) in body.outputs().iter().enumerate() {
        let (index, mask) = match body.type_of(v).numel() == rows {
            true => ("m", "row_mask"),
            false => ("j", "mask"),
        };

        emitter.mask = mask.into();
        let value = emitter.value(v, index.into());
        let (shape, strides) = outputs[o];

        writeln!(
            emitter.lines,
            "    tl.store({} + {}, {value}, mask={mask})",
            pointers[o],
            stored_at(index, shape, strides)
        )
        .unwrap();
    }

    code += &emitter.lines;

    named(
        "row_epilogue",
        formatdoc!(
            "
            {loads}{combines}@triton.jit
            def NAME(ptr, EXTRA, l, m, n, value, mask):
            {code}"
        ),
    )
}

/// The GEMM feeding a row fusion's rows: one unbatched float matmul over the body's inputs whose
/// product is the rows, whatever their width.
fn gemm_fed_row(body: &Graph) -> Option<&Node> {
    let dot = gemm_dot(body)?;

    let float = |v: Var| matches!(body.type_of(v).dtype, DType::F16 | DType::BF16 | DType::F32);

    let Primitive::DotGeneral { lhs_batch, .. } = &dot.primitive else {
        return None;
    };

    let dots = body
        .nodes()
        .iter()
        .filter(|n| matches!(n.primitive, Primitive::DotGeneral { .. }))
        .count();

    let rows = rows_type(body);

    // As MPS's `row_dot`: one unbatched float matmul over the body's inputs whose product is the rows.
    let fed = dots == 1
        && lhs_batch.is_empty()
        && !row_reductions(body).is_empty()
        && row_partials(body).is_empty()
        && rows.shape.len() == 2
        && body.type_of(dot.output).shape == rows.shape
        && dot
            .inputs
            .iter()
            .all(|v| body.inputs().contains(v) && float(*v))
        && float(dot.output);

    fed.then_some(dot)
}

/// The single unbatched float matmul in a body whose row reductions can run over its output rows,
/// either in one tile (`<= ROW_TILE`) or split into a partials pass and a combine (`> ROW_TILE`).
pub(crate) fn row_dot(body: &Graph) -> Option<&Node> {
    let dot = gemm_fed_row(body)?;

    let fits = match width(body) <= ROW_TILE {
        true => row_fits(body) && at_own_index(body, dot.output, true),
        false => {
            tile_reductions(body).is_some()
                && row_fits(body)
                && at_own_index(body, dot.output, false)
        }
    };

    fits.then_some(dot)
}

/// Whether one tile of a GEMM-fed row holds its rows whole, so the row runs in the GEMM's epilogue.
pub(crate) fn dot_row_fits(body: &Graph) -> bool {
    row_dot(body).is_some() && width(body) <= ROW_TILE
}

/// Whether every value of `body` computed from `product` is read at its own element (elementwise ops),
/// reduced along its rows, or (when `gather` is true, in a single-tile whole-row epilogue) flattened and
/// picked once a row by a gather: the epilogue sees each product element once, in its tile, so any
/// other layout op reading it cannot run there.
fn at_own_index(body: &Graph, product: Var, gather: bool) -> bool {
    let rows = row_count(body);
    let mut derived = vec![false; body.types.len()];
    // The rows flattened, readable only as a gather's operand picking one element a row.
    let mut flat = vec![false; body.types.len()];
    derived[product] = true;

    for node in body.nodes() {
        if node.inputs.iter().any(|&v| flat[v]) {
            let picks = matches!(node.primitive, Primitive::Gather { axis: 0 })
                && flat[node.inputs[0]]
                && !flat[node.inputs[1]]
                && !derived[node.inputs[1]]
                && body.type_of(node.output).numel() == rows;

            if !picks {
                return false;
            }

            continue;
        }

        if !node.inputs.iter().any(|&v| derived[v]) {
            continue;
        }

        match &node.primitive {
            Primitive::ReduceSum { .. } | Primitive::ReduceMax { .. } => {}
            Primitive::Reshape { new_sizes } if gather && new_sizes.len() == 1 => {
                flat[node.output] = true
            }
            p if elementwise(p) => derived[node.output] = true,
            _ => return false,
        }
    }

    true
}

/// Generates the GEMM epilogue of a wide `dot_row` fusion's first pass (partials): computes each
/// leading tile reduction's partials over `PARTIAL_WIDTH`-column blocks (`tiles{k}`), writes outputs
/// that read no row reduction ([`early_outputs`]), and writes the dot's value (`dotv`) or a cheaper
/// cut value (`cutv`) to scratch when [`cut`] picks it.
pub(crate) fn partials_epilogue(
    body: &Graph,
    by_value: &[bool],
    dot: &Node,
    inputs: &[(&[usize], &[usize])],
    outputs: &[(&[usize], &[usize])],
    [rows, cols]: [usize; 2],
) -> (String, String) {
    let (loads, mut code, pointers) = preamble(body, by_value, dot, inputs, outputs, [rows, cols]);
    let reductions = row_reductions(body);
    let tiled = tile_reductions(body).expect("a wide row's tile reductions");
    let early = early_outputs(body);
    let cut = cut(body, dot.output);
    let mut next = inputs.len() + outputs.len() - 1;

    if cut == Cut::Dot {
        writeln!(code, "    dotv = EXTRA[{next}]").unwrap();
        next += 1;
    }

    for &k in &tiled {
        writeln!(code, "    tiles{k} = EXTRA[{next}]").unwrap();
        next += 1;
    }

    if matches!(cut, Cut::Scratch(_)) {
        writeln!(code, "    cutv = EXTRA[{next}]").unwrap();
    }

    let mut emitter = Emitter::new(body, by_value);
    emitter.mask = "mask".into();

    emitter
        .values
        .insert((dot.output, "j".into()), "product".into());

    if cut == Cut::Dot {
        writeln!(emitter.lines, "    tl.store(dotv + j, product, mask=mask)").unwrap();
    }

    for k in early {
        let value = emitter.value(body.outputs()[k], "j".into());
        let (shape, strides) = outputs[k];

        writeln!(
            emitter.lines,
            "    tl.store({} + {}, {value}, mask=mask)",
            pointers[k],
            stored_at("j", shape, strides)
        )
        .unwrap();
    }

    if let Cut::Scratch(u) = cut {
        let value = emitter.value(u, "j".into());
        writeln!(emitter.lines, "    tl.store(cutv + j, {value}, mask=mask)").unwrap();
    }

    let tile = PARTIAL_WIDTH;
    let tiles = cols.div_ceil(tile);

    writeln!(
        emitter.lines,
        "    blocks = tl.min(n, 1)[:, None] // {tile} + tl.arange(0, value.shape[1] // {tile})[None, :]"
    )
    .unwrap();

    let mut combines = String::new();

    for &k in &tiled {
        let reduction = reductions[k];
        let a = body.type_of(reduction.output).dtype;
        let acc = triton_type(a).expect("a Triton dtype");
        let sum = matches!(reduction.primitive, Primitive::ReduceSum { .. });
        let x = emitter.value(reduction.inputs[0], "j".into());

        let x = match body.type_of(reduction.inputs[0]).dtype == a {
            true => x,
            false => format!("{x}.to({acc})"),
        };

        // The tile's columns split into `PARTIAL_WIDTH`-wide blocks, each reduced to its partial.
        let masked = emitter.local(format!(
            "tl.reshape(tl.where(mask, {x}, tl.full([], {}, {acc})), (value.shape[0], value.shape[1] // {tile}, {tile}))",
            identity(reduction, a)
        ));

        let call = reduce_along(&masked, 2, sum, a, &format!("NAME_combine{k}"));

        if call.starts_with("tl.reduce") {
            combined(&mut combines, k, reduction, a);
        }

        let partial = emitter.local(call);

        writeln!(
            emitter.lines,
            "    tl.store(tiles{k} + m * {tiles} + blocks, {partial}, mask=row_mask & (blocks < {tiles}))"
        )
        .unwrap();
    }

    code += &emitter.lines;

    named(
        "partials_epilogue",
        formatdoc!(
            "
            {loads}{combines}@triton.jit
            def NAME(ptr, EXTRA, l, m, n, value, mask):
            {code}"
        ),
    )
}

/// Triton reduces a row wider than `ROW_TILE` over `PARTIAL_WIDTH`-column blocks (which divide every
/// candidate GEMM tile width).
impl crate::codegen::row::wide::WideTiles for Triton {
    const ROW_TILE: usize = ROW_TILE;
    const PARTIAL_TILE: usize = PARTIAL_WIDTH;

    /// What `tl.reduce` takes across a block.
    fn reducible(dtype: DType) -> bool {
        matches!(dtype, DType::F32 | DType::F16 | DType::BF16 | DType::I32)
    }

    /// [`row_dot`].
    fn row_dot(body: &Graph) -> Option<&Node> {
        row_dot(body)
    }
}

pub(crate) use crate::codegen::row::wide::{Cut, TilePasses, TileScratch};

/// [`crate::codegen::row::wide::tile_reductions`] for Triton.
pub(crate) fn tile_reductions(body: &Graph) -> Option<Vec<usize>> {
    crate::codegen::row::wide::tile_reductions::<Triton>(body)
}

/// [`crate::codegen::row::wide::early_outputs`] for Triton.
pub(crate) fn early_outputs(body: &Graph) -> Vec<usize> {
    crate::codegen::row::wide::early_outputs(body)
}

/// [`crate::codegen::row::wide::cut`] for Triton.
pub(crate) fn cut(body: &Graph, dot: Var) -> Cut {
    crate::codegen::row::wide::cut::<Triton>(body, dot)
}

/// [`crate::codegen::row::wide::tile_scratch`] for Triton.
pub(crate) fn tile_scratch(body: &Graph) -> Option<TileScratch> {
    crate::codegen::row::wide::tile_scratch::<Triton>(body)
}

/// [`crate::codegen::row::wide::tile_passes`] for Triton.
pub(crate) fn tile_passes(body: &Graph) -> Option<TilePasses> {
    crate::codegen::row::wide::tile_passes::<Triton>(body)
}
