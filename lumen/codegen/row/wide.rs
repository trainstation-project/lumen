//! Wide row matmuls: the analysis the backends share whose row kernel reduces a row wider than one
//! tile across column tiles. Which leading reductions fold into the GEMM ([`tile_reductions`]), what
//! its partials pass writes ([`early_outputs`]), where that pass is cut from the combine ([`cut`]),
//! the scratch between them ([`tile_scratch`]) and the two passes' reads and writes ([`tile_passes`]).
//!
//! Each backend answers [`WideTiles`] beside its own row generator; the analysis itself is the same.

use crate::DType;
use crate::codegen::kinds::{row_partials, row_reductions};
use crate::graph::{Graph, Node, TensorType, Var};
use std::collections::HashMap;

/// A backend whose row kernel reduces a row wider than one tile across column tiles.
pub(crate) trait WideTiles {
    /// Widest output row one tile holds whole; wider rows split into a partials pass and a combine.
    const ROW_TILE: usize;
    /// Output columns each per-tile partial covers (divides every candidate GEMM tile width).
    const PARTIAL_TILE: usize = Self::ROW_TILE;
    /// Whether the partials pass always needs a buffer for the dot's value even when the cut is not
    /// `Cut::Dot` (MPS's MPP and GEMV kernels write there first; Triton's epilogue receives registers).
    const ALWAYS_STAGE_DOT: bool = false;
    /// Whether a reduction of `dtype` runs on the backend's cross-lane reduce.
    fn reducible(dtype: DType) -> bool;
    /// The backend's rule for a row its GEMM feeds, and that GEMM's dot.
    fn row_dot(body: &Graph) -> Option<&Node>;
}

/// Rows and row length of the first row reduction's operand.
pub(crate) fn row_shape(body: &Graph) -> (usize, usize) {
    let reductions = row_reductions(body);
    let x = body.type_of(reductions.first().expect("a row reduction").inputs[0]);
    let n = x.shape.last().copied().unwrap_or(1).max(1);
    (x.numel() / n, n)
}

/// Indices of the leading row reductions that can be partially reduced per tile (none reads an
/// earlier one's result), or `None` if a softmax pair or a non-SIMD-reducible dtype prevents it.
pub(crate) fn tile_reductions<D: WideTiles>(body: &Graph) -> Option<Vec<usize>> {
    let reductions = row_reductions(body);
    let first = crate::graph_compiler::passes::diamonds::tile_reductions(body, &reductions)?;

    let simd = |&k: &usize| D::reducible(body.type_of(reductions[k].output).dtype);

    first.iter().all(simd).then_some(first)
}

/// Outputs of a multi-tile row matmul's `body` (by output index) its partials pass writes: whole rows
/// that read no row reduction (a residual stream; CODA's rows scaled by a norm's weight, its `1 / rms`
/// moved past the next matmul), from the GEMM's accumulators. The combine writes the rest.
pub(crate) fn early_outputs(body: &Graph) -> Vec<usize> {
    let (rows, _) = row_shape(body);
    let reduced: Vec<Var> = row_reductions(body).iter().map(|r| r.output).collect();
    let summed: Vec<Var> = row_partials(body).iter().map(|p| p.output).collect();

    (0..body.outputs().len())
        .filter(|&k| {
            let v = body.outputs()[k];

            body.type_of(v).numel() != rows
                && !summed.contains(&v)
                && !crate::graph_compiler::passes::diamonds::depends_on(body, v, &reduced)
        })
        .collect()
}

/// Where the combine of a multi-tile row matmul reads its rows from: the value of the partials pass
/// that cuts it from the dot most cheaply ([`cut`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cut {
    /// The combine's outputs follow from the tiles' partials alone: it reads no rows.
    Nothing,
    /// The dot's value, staged in scratch (`dotv`).
    Dot,
    /// Output `.0` (by index), which the partials pass writes anyway.
    Output(usize),
    /// Value `.0`, which the partials pass writes to scratch (`cutv`).
    Scratch(Var),
}

/// The cheapest cut, in bytes moved, between a multi-tile row matmul's partials pass and its combine,
/// in `body` whose matmul's value is `dot` (its node's output, or the staged input of the rows body):
/// each value the partials pass computes from the dot (before any tile reduction) that leaves the
/// combine needing neither the dot nor more of the rows costs its read, its write unless it is an output
/// written anyway, and the inputs the combine still reads (row-sized ones as a full read); the dot itself
/// a write and a read. Values an earlier pass computes are computed there, never again.
pub(crate) fn cut<D: WideTiles>(body: &Graph, dot: Var) -> Cut {
    let (rows, n) = row_shape(body);
    let reductions = row_reductions(body);
    let reduced: Vec<Var> = reductions.iter().map(|r| r.output).collect();
    let early = early_outputs(body);
    let producer: HashMap<Var, &Node> = body.nodes().iter().map(|n| (n.output, n)).collect();

    let tiled: Vec<Var> = tile_reductions::<D>(body)
        .unwrap_or_default()
        .iter()
        .map(|&k| reduced[k])
        .collect();

    // What the combine computes: its outputs and the operands of the reductions it runs itself.
    let roots: Vec<Var> = (0..body.outputs().len())
        .filter(|k| !early.contains(k))
        .map(|k| body.outputs()[k])
        .chain(
            reductions
                .iter()
                .filter(|r| !tiled.contains(&r.output))
                .map(|r| r.inputs[0]),
        )
        .collect();

    let whole = rows * n;
    let bytes = |v: Var| body.type_of(v).numel().min(whole) * body.type_of(v).dtype.size_of();

    // The values the combine reaches with `stop` read from memory, not past the tiles' partials.
    let reached = |stop: Option<Var>| {
        let (mut stack, mut seen) = (roots.clone(), vec![false; body.types.len()]);
        let mut reached = Vec::new();

        while let Some(v) = stack.pop() {
            if std::mem::replace(&mut seen[v], true) || tiled.contains(&v) {
                continue;
            }

            reached.push(v);

            if Some(v) != stop {
                stack.extend(producer.get(&v).map_or(&[][..], |n| &n.inputs[..]));
            }
        }

        reached
    };

    let rows_of = |v: Var| body.type_of(v).numel() == whole;

    if !reached(None).into_iter().any(rows_of) {
        return Cut::Nothing;
    }

    let output = |v: Var| body.outputs().iter().position(|&o| o == v);

    // A candidate's cost: its read, its write unless written anyway, and the inputs left to read.
    let cost = |u: Var| -> Option<usize> {
        let reached = reached(Some(u));

        if u != dot && reached.contains(&dot) {
            return None;
        }

        let inputs: usize = reached
            .iter()
            .filter(|&&v| v != u && body.inputs().contains(&v))
            .map(|&v| bytes(v))
            .sum();

        let write = match output(u) {
            Some(_) => 0,
            None => bytes(u),
        };

        Some(bytes(u) + write + inputs)
    };

    let candidates = body
        .nodes()
        .iter()
        .map(|node| node.output)
        .filter(|&v| {
            rows_of(v)
                && crate::graph_compiler::passes::diamonds::depends_on(body, v, &[dot])
                && !crate::graph_compiler::passes::diamonds::depends_on(body, v, &reduced)
        })
        .chain([dot]);

    let best = candidates
        .filter_map(|u| cost(u).map(|c| (c, output(u).is_none(), u)))
        .min()
        .map(|(_, _, u)| u);

    match best {
        Some(u) => match output(u) {
            Some(k) => Cut::Output(k),
            None if u == dot => Cut::Dot,
            None => Cut::Scratch(u),
        },
        None => Cut::Dot,
    }
}

/// Byte offsets into scratch of a multi-tile row matmul's buffers, and the total scratch size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TileScratch {
    /// Offset of the dot's value (`dotv`), when allocated (`Cut::Dot` or `ALWAYS_STAGE_DOT`).
    pub(crate) dot: Option<usize>,
    /// Offsets of each tile reduction's partials (`[rows, tiles]`), in `tile_reductions` order.
    pub(crate) partials: Vec<usize>,
    /// Offset of the cut value (`cutv`), when `Cut::Scratch`.
    pub(crate) cut: Option<usize>,
    /// Total aligned scratch size in bytes.
    pub(crate) bytes: usize,
}

/// For a multi-tile row matmul, byte offsets into scratch of the dot value (when allocated), each
/// tile-reduction's partials, then the [`Cut`] when the partials pass writes it there, and the total
/// scratch size.
pub(crate) fn tile_scratch<D: WideTiles>(body: &Graph) -> Option<TileScratch> {
    let dot = D::row_dot(body)?;
    let (rows, n) = row_shape(body);

    if n <= D::ROW_TILE {
        return None;
    }

    let reductions = row_reductions(body);
    let tiles = n.div_ceil(D::PARTIAL_TILE);
    let aligned = |bytes: usize| bytes.next_multiple_of(crate::plan::ALIGNMENT);
    let cut = cut::<D>(body, dot.output);
    let mut at = 0;

    let dot_offset = (D::ALWAYS_STAGE_DOT || cut == Cut::Dot).then(|| {
        let offset = at;
        at += aligned(rows * n * body.type_of(dot.output).dtype.size_of());
        offset
    });

    let mut partials = Vec::new();

    for k in tile_reductions::<D>(body)? {
        partials.push(at);
        at += aligned(rows * tiles * body.type_of(reductions[k].output).dtype.size_of());
    }

    let cut_offset = match cut {
        Cut::Scratch(u) => {
            let offset = at;
            at += aligned(rows * n * body.type_of(u).dtype.size_of());
            Some(offset)
        }
        _ => None,
    };

    Some(TileScratch {
        dot: dot_offset,
        partials,
        cut: cut_offset,
        bytes: at,
    })
}

/// A multi-tile row matmul's two launches, as the profiler shows them: the body inputs each reads (by
/// position), the outputs the partials pass writes, and the scratch values between them.
pub(crate) struct TilePasses {
    /// Inputs the partials pass reads: the dot's operands and what its tile reductions and early
    /// outputs read.
    #[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
    pub(crate) partials: Vec<usize>,
    /// Inputs the combine pass reads: what its outputs read past the dot's value and the partials.
    pub(crate) combine: Vec<usize>,
    /// Outputs (by index) the partials pass writes ([`early_outputs`]); the combine writes the rest.
    pub(crate) early: Vec<usize>,
    /// The output (by index) the combine reads its rows from, when the [`Cut`] is one.
    pub(crate) read: Option<usize>,
    /// What the partials pass writes to scratch and the combine reads: the dot's value when the cut is
    /// the dot, each tile reduction's partials (`[rows, tiles]`), then the cut when it is kept there.
    #[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
    pub(crate) scratch: Vec<TensorType>,
}

/// [`TilePasses`] of `body`, a multi-tile row matmul, or `None` when its rows fit one tile.
pub(crate) fn tile_passes<D: WideTiles>(body: &Graph) -> Option<TilePasses> {
    let dot = D::row_dot(body)?;
    let (rows, n) = row_shape(body);

    if n <= D::ROW_TILE {
        return None;
    }

    let reductions = row_reductions(body);
    let tiled: Vec<Var> = tile_reductions::<D>(body)?
        .iter()
        .map(|&k| reductions[k].output)
        .collect();
    let tiles = n.div_ceil(D::PARTIAL_TILE);
    let mut producer = vec![None; body.types.len()];

    for node in body.nodes() {
        producer[node.output] = Some(node);
    }

    // The inputs reached walking back from `roots`, not past the values in `stops` (read from scratch).
    let reads = |roots: Vec<Var>, stops: &[Var]| {
        let mut seen = vec![false; body.types.len()];
        let mut stack = roots;

        while let Some(v) = stack.pop() {
            if std::mem::replace(&mut seen[v], true) || stops.contains(&v) {
                continue;
            }

            if let Some(node) = producer[v] {
                stack.extend(&node.inputs);
            }
        }

        (0..body.inputs().len())
            .filter(|&i| seen[body.inputs()[i]])
            .collect::<Vec<_>>()
    };

    let mut stops = vec![dot.output];
    stops.extend(&tiled);

    let early = early_outputs(body);
    let late: Vec<Var> = (0..body.outputs().len())
        .filter(|k| !early.contains(k))
        .map(|k| body.outputs()[k])
        .collect();

    // The combine reads its rows from the cut, not past it.
    let cut = cut::<D>(body, dot.output);

    let (value, kept) = match cut {
        Cut::Dot => (Some(dot.output), None),
        Cut::Scratch(u) => (None, Some(u)),
        Cut::Output(k) => {
            stops.push(body.outputs()[k]);
            (None, None)
        }
        Cut::Nothing => (None, None),
    };

    stops.extend(kept);

    let rows_of = |v: Var| TensorType::new(body.type_of(v).dtype, &[rows, n]);

    let scratch = value
        .map(rows_of)
        .into_iter()
        .chain(
            tiled
                .iter()
                .map(|&v| TensorType::new(body.type_of(v).dtype, &[rows, tiles])),
        )
        .chain(kept.map(rows_of))
        .collect();

    let written = early.iter().map(|&k| body.outputs()[k]);

    Some(TilePasses {
        partials: reads(
            std::iter::once(dot.output)
                .chain(tiled.iter().copied())
                .chain(written)
                .chain(kept)
                .collect(),
            &[],
        ),
        combine: reads(late, &stops),
        early,
        read: match cut {
            Cut::Output(k) => Some(k),
            _ => None,
        },
        scratch,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::devices::triton::Triton;
    use crate::codegen::dot_general::triton::row as triton_row;
    use crate::codegen::row::triton::{combine, combine_plan};
    use crate::graph::{Graph, Primitive};
    use crate::tensor::contiguous_strides;
    use crate::Scalar;

    fn matmul(out_dtype: DType) -> Primitive {
        Primitive::DotGeneral {
            lhs_contracting: vec![1],
            rhs_contracting: vec![1],
            lhs_batch: vec![],
            rhs_batch: vec![],
            accum_dtype: DType::F32,
            output_dtype: out_dtype,
        }
    }

    fn rms_norm_residual(m: usize, n: usize, keep_f32: bool) -> Graph {
        let mut g = Graph::new();
        let x = g.input(TensorType::new(DType::BF16, &[m, n]));
        let w = g.input(TensorType::new(DType::BF16, &[n, n]));
        let r = g.input(TensorType::new(DType::F32, &[m, n]));
        let scale = g.input(TensorType::new(DType::F32, &[n]));
        let dot = g.apply(matmul(DType::F32), &[x, w]).unwrap();
        let s = g.apply(Primitive::Add, &[dot, r]).unwrap();

        let s_bf = g
            .apply(Primitive::Cast { new_dtype: DType::BF16 }, &[s])
            .unwrap();

        let f = g
            .apply(Primitive::Cast { new_dtype: DType::F32 }, &[s_bf])
            .unwrap();

        let sq = g.apply(Primitive::Mul, &[f, f]).unwrap();

        let sum = g
            .apply(
                Primitive::ReduceSum {
                    axes: vec![1],
                    accum_dtype: DType::F32,
                },
                &[sq],
            )
            .unwrap();

        let n_val = g
            .apply(
                Primitive::Full {
                    shape: vec![m],
                    fill_value: Scalar::Float(n as f64),
                    dtype: DType::F32,
                },
                &[],
            )
            .unwrap();

        let mean = g.apply(Primitive::Div, &[sum, n_val]).unwrap();

        let eps = g
            .apply(
                Primitive::Full {
                    shape: vec![m],
                    fill_value: Scalar::Float(1e-6),
                    dtype: DType::F32,
                },
                &[],
            )
            .unwrap();
        let var = g.apply(Primitive::Add, &[mean, eps]).unwrap();
        let rms = g.apply(Primitive::Sqrt, &[var]).unwrap();
        let rms_b = g
            .apply(
                Primitive::BroadcastInDim {
                    shape: vec![m, n],
                    broadcast_dimensions: vec![0],
                },
                &[rms],
            )
            .unwrap();
        let normed = g.apply(Primitive::Div, &[f, rms_b]).unwrap();
        let scale_b = g
            .apply(
                Primitive::BroadcastInDim {
                    shape: vec![m, n],
                    broadcast_dimensions: vec![1],
                },
                &[scale],
            )
            .unwrap();
        let scaled = g.apply(Primitive::Mul, &[normed, scale_b]).unwrap();
        let out = g
            .apply(Primitive::Cast { new_dtype: DType::BF16 }, &[scaled])
            .unwrap();

        if keep_f32 {
            g.set_outputs(&[out, s]).unwrap();
        } else {
            g.set_outputs(&[out]).unwrap();
        }

        g
    }

    #[test]
    fn triton_cuts_at_output_without_staging_dot() {
        let g = rms_norm_residual(64, 1024, true);
        let dot = triton_row::row_dot(&g).expect("wide dot_row fits");
        assert_eq!(triton_row::early_outputs(&g), vec![1]);
        assert_eq!(triton_row::cut(&g, dot.output), Cut::Output(1));

        let scratch = triton_row::tile_scratch(&g).expect("wide scratch");
        assert_eq!(scratch.dot, None);
        assert_eq!(scratch.cut, None);
        assert_eq!(scratch.partials.len(), 1);
        assert_eq!(
            scratch.bytes,
            (64 * 1024usize.div_ceil(32) * 4).next_multiple_of(crate::plan::ALIGNMENT)
        );

        let passes = triton_row::tile_passes(&g).expect("tile passes");
        assert_eq!(passes.early, vec![1]);
        assert_eq!(passes.read, Some(1));
        assert_eq!(passes.combine, vec![3]);
        assert_eq!(passes.scratch.len(), 1);
        assert_eq!(passes.scratch[0].shape, vec![64, 32]);
    }

    #[test]
    fn triton_cuts_at_narrower_scratch_intermediate() {
        let g = rms_norm_residual(64, 1024, false);
        let dot = triton_row::row_dot(&g).expect("wide dot_row fits");
        let cut = triton_row::cut(&g, dot.output);
        let Cut::Scratch(u) = cut else {
            panic!("expected Scratch cut at bf16 cast, got {cut:?}");
        };
        assert_eq!(g.type_of(u).dtype, DType::BF16);

        let scratch = triton_row::tile_scratch(&g).expect("wide scratch");
        assert_eq!(scratch.dot, None);
        assert!(scratch.cut.is_some());
        assert_eq!(scratch.partials.len(), 1);
    }

    #[test]
    fn triton_pure_row_reduction_uses_cut_nothing() {
        let (m, n) = (64, 1000);
        let mut g = Graph::new();
        let x = g.input(TensorType::new(DType::BF16, &[m, n]));
        let w = g.input(TensorType::new(DType::BF16, &[n, n]));
        let dot = g.apply(matmul(DType::F32), &[x, w]).unwrap();
        let sum = g
            .apply(
                Primitive::ReduceSum {
                    axes: vec![1],
                    accum_dtype: DType::F32,
                },
                &[dot],
            )
            .unwrap();
        let peak = g
            .apply(Primitive::ReduceMax { axes: vec![1] }, &[dot])
            .unwrap();
        let out = g.apply(Primitive::Add, &[sum, peak]).unwrap();
        g.set_outputs(&[out]).unwrap();

        let dot_node = triton_row::row_dot(&g).expect("wide dot_row fits");
        assert_eq!(triton_row::cut(&g, dot_node.output), Cut::Nothing);

        let scratch = triton_row::tile_scratch(&g).expect("wide scratch");
        assert_eq!(scratch.dot, None);
        assert_eq!(scratch.cut, None);
        assert_eq!(scratch.partials.len(), 2);

        let passes = triton_row::tile_passes(&g).expect("tile passes");
        let tiled = triton_row::tile_reductions(&g).unwrap();
        let plan = combine_plan(
            &g,
            dot_node.output,
            &tiled,
            Cut::Nothing,
            &passes.early,
            &passes.combine,
            32,
        );
        assert!(plan.no_rows);
        assert_eq!(plan.tiles, 1000usize.div_ceil(32));

        let kernel = combine(&plan, &[false]);
        assert_eq!(kernel.lanes, 32);
        assert!(kernel.source.contains("tl.sum("));
    }

    #[test]
    fn dot_as_output_cuts_at_output_not_dot() {
        let (m, n) = (64, 512);
        let mut g = Graph::new();
        let x = g.input(TensorType::new(DType::BF16, &[m, n]));
        let w = g.input(TensorType::new(DType::BF16, &[n, n]));
        let dot = g.apply(matmul(DType::F32), &[x, w]).unwrap();
        let sq = g.apply(Primitive::Mul, &[dot, dot]).unwrap();
        let sum = g
            .apply(
                Primitive::ReduceSum {
                    axes: vec![1],
                    accum_dtype: DType::F32,
                },
                &[sq],
            )
            .unwrap();
        let b = g
            .apply(
                Primitive::BroadcastInDim {
                    shape: vec![m, n],
                    broadcast_dimensions: vec![0],
                },
                &[sum],
            )
            .unwrap();
        let out = g.apply(Primitive::Div, &[dot, b]).unwrap();
        g.set_outputs(&[out, dot]).unwrap();

        assert_eq!(cut::<Triton>(&g, dot), Cut::Output(1));
        assert_eq!(tile_scratch::<Triton>(&g).unwrap().dot, None);
    }

    #[test]
    fn triton_generates_partials_and_combine_for_residual_rms_norm() {
        let g = rms_norm_residual(64, 1024, true);
        let dot = triton_row::row_dot(&g).expect("wide dot_row fits");
        let inputs: Vec<(Vec<usize>, Vec<usize>)> = g
            .inputs()
            .iter()
            .map(|&v| {
                let s = g.type_of(v).shape.clone();
                let st = contiguous_strides(&s);
                (s, st)
            })
            .collect();
        let in_refs: Vec<(&[usize], &[usize])> =
            inputs.iter().map(|(s, st)| (s.as_slice(), st.as_slice())).collect();
        let outputs: Vec<(Vec<usize>, Vec<usize>)> = g
            .outputs()
            .iter()
            .map(|&v| {
                let s = g.type_of(v).shape.clone();
                let st = contiguous_strides(&s);
                (s, st)
            })
            .collect();
        let out_refs: Vec<(&[usize], &[usize])> =
            outputs.iter().map(|(s, st)| (s.as_slice(), st.as_slice())).collect();

        let (_, partials_src) = triton_row::partials_epilogue(
            &g,
            &[false; 4],
            dot,
            &in_refs,
            &out_refs,
            [64, 1024],
        );
        assert!(partials_src.contains("tiles0 = EXTRA[5]"), "{partials_src}");
        assert!(!partials_src.contains("dotv"), "{partials_src}");
        assert!(partials_src.contains("tl.store(out1 + "), "{partials_src}");
        assert!(partials_src.contains("tl.store(tiles0 + "), "{partials_src}");

        let passes = triton_row::tile_passes(&g).unwrap();
        let tiled = triton_row::tile_reductions(&g).unwrap();
        let plan = combine_plan(
            &g,
            dot.output,
            &tiled,
            Cut::Output(1),
            &passes.early,
            &passes.combine,
            32,
        );
        let kernel = combine(&plan, &[false, false, false]);
        assert!(!plan.no_rows);
        assert_eq!(plan.tiles, 32);
        assert_eq!(kernel.lanes, 1024);
        assert!(kernel.source.contains("LOAD1(in1, o * 32"), "{}", kernel.source);
        assert!(kernel.source.contains("LOAD2(in2, "), "{}", kernel.source);
    }

    #[test]
    fn triton_generates_chunked_combine_for_very_wide_rows() {
        let g = rms_norm_residual(4, 100_003, true);
        let dot = triton_row::row_dot(&g).expect("wide dot_row fits");
        let passes = triton_row::tile_passes(&g).unwrap();
        let tiled = triton_row::tile_reductions(&g).unwrap();
        let cut = triton_row::cut(&g, dot.output);
        let plan = combine_plan(
            &g,
            dot.output,
            &tiled,
            cut,
            &passes.early,
            &passes.combine,
            32,
        );
        assert!(plan.looped);
        assert_eq!(plan.tiles, 100_003usize.div_ceil(32));

        let kernel = combine(&plan, &[false, false, false]);
        assert_eq!(kernel.lanes, 1);
        assert!(kernel.source.contains("for start in range(0, 100003, BLOCK_SIZE):"), "{}", kernel.source);
    }
}

