use crate::DType;
use crate::codegen::kinds::{row_partials, row_reductions};
use crate::graph::{Graph, Node, TensorType, Var};
use std::collections::HashMap;

pub(crate) trait WideTiles {
    const ROW_TILE: usize;
    /// Must divide every candidate GEMM tile width.
    const PARTIAL_TILE: usize = Self::ROW_TILE;
    /// True when the partials pass must stage the dot buffer even if the cut isn't `Cut::Dot`.
    const ALWAYS_STAGE_DOT: bool = false;
    fn reducible(dtype: DType) -> bool;
    fn row_dot(body: &Graph) -> Option<&Node>;
}

pub(crate) fn row_shape(body: &Graph) -> (usize, usize) {
    let reductions = row_reductions(body);
    let x = body.type_of(reductions.first().expect("a row reduction").inputs[0]);
    let n = x.shape.last().copied().unwrap_or(1).max(1);
    (x.numel() / n, n)
}

pub(crate) fn tile_reductions<D: WideTiles>(body: &Graph) -> Option<Vec<usize>> {
    let reductions = row_reductions(body);
    let first = crate::graph_compiler::passes::diamonds::tile_reductions(body, &reductions)?;

    let simd = |&k: &usize| D::reducible(body.type_of(reductions[k].output).dtype);

    first.iter().all(simd).then_some(first)
}

/// Whole-row outputs that depend on no row reduction, written in the partials pass.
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cut {
    Nothing,
    Dot,
    Output(usize),
    Scratch(Var),
}

/// Cheapest cut (bytes moved) between the partials pass and combine.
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TileScratch {
    pub(crate) dot: Option<usize>,
    pub(crate) partials: Vec<usize>,
    pub(crate) cut: Option<usize>,
    pub(crate) bytes: usize,
}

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

pub(crate) struct TilePasses {
    pub(crate) partials: Vec<usize>,
    pub(crate) combine: Vec<usize>,
    pub(crate) early: Vec<usize>,
    pub(crate) read: Option<usize>,
    pub(crate) scratch: Vec<TensorType>,
}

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
mod tests;
