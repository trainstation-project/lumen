use crate::graph::{Graph, Node, Primitive, Var};

/// Column granularity required for row-kernel windowing.
pub(crate) const ROW_COLUMNS: usize = 8;

pub(crate) enum Region<'a> {
    /// Interleaved tuple members from a split reshape; also used for two contiguous halves.
    Group(Vec<&'a Node>),
    Plain(&'a Node),
}

pub(crate) struct Columns<'a> {
    pub(crate) axis: usize,
    pub(crate) offset: usize,
    pub(crate) width: usize,
    pub(crate) region: Region<'a>,
}

impl Columns<'_> {
    pub(crate) fn members(&self) -> Vec<Var> {
        match &self.region {
            Region::Group(members) => members.iter().map(|m| m.output).collect(),
            Region::Plain(s) => vec![s.output],
        }
    }

    pub(crate) fn k(&self) -> usize {
        match &self.region {
            Region::Group(members) => members.len(),
            Region::Plain(_) => 1,
        }
    }

    pub(crate) fn size(&self) -> usize {
        self.width / self.k()
    }
}

pub(crate) fn gemm_regions<'a>(body: &'a Graph, dot: &Node) -> Option<Vec<Columns<'a>>> {
    let Primitive::DotGeneral {
        lhs_batch,
        lhs_contracting,
        rhs_contracting,
        ..
    } = &dot.primitive
    else {
        return None;
    };

    let rank = body.type_of(dot.output).shape.len();

    let one_free = |side: usize, contracting: &[usize]| {
        body.type_of(dot.inputs[side]).shape.len() == contracting.len() + 1
    };

    if !lhs_batch.is_empty() || body.outputs().contains(&dot.output) || rank == 0 {
        return None;
    }

    let along = |axis: usize| {
        regions_along(body, dot.output, axis, false).or_else(|| halves(body, dot.output, axis))
    };

    let columns = one_free(1, rhs_contracting)
        .then(|| along(rank - 1))
        .flatten();

    columns.or_else(|| {
        (one_free(0, lhs_contracting) && rank > 1)
            .then(|| along(0))
            .flatten()
    })
}

/// Column regions of a split-K combine; readers of the whole value stay so the epilogue stores it too.
pub(crate) fn combine_regions(body: &Graph, value: Var) -> Option<Vec<Columns<'_>>> {
    let rank = body.type_of(value).shape.len();
    (rank > 0).then(|| regions_along(body, value, rank - 1, true))?
}

/// Narrowing cast solely reading `reduce`, if any, else `reduce`.
pub(crate) fn combine_value(body: &Graph, reduce: &Node) -> Var {
    match readers_of(body, reduce.output).as_slice() {
        [cast]
            if matches!(cast.primitive, Primitive::Cast { .. })
                && body.type_of(cast.output).dtype.is_float()
                && body.type_of(cast.output).dtype.size_of()
                    < body.type_of(reduce.output).dtype.size_of()
                && !body.outputs().contains(&reduce.output) =>
        {
            cast.output
        }
        _ => reduce.output,
    }
}

fn halves<'a>(body: &'a Graph, product: Var, axis: usize) -> Option<Vec<Columns<'a>>> {
    let shape = &body.type_of(product).shape;
    let n = shape[axis];

    let half = |node: &Node, start: usize| match &node.primitive {
        Primitive::Slice {
            start_indices,
            limit_indices,
            ..
        } => (0..shape.len()).all(|d| match d == axis {
            true => start_indices[d] == start && limit_indices[d] == start + n / 2,
            false => start_indices[d] == 0 && limit_indices[d] == shape[d],
        }),
        _ => false,
    };

    let (a, b) = match readers_of(body, product).as_slice() {
        [a, b] if half(a, 0) && half(b, n / 2) => (*a, *b),
        [a, b] if half(b, 0) && half(a, n / 2) => (*b, *a),
        _ => return None,
    };

    n.is_multiple_of(2).then(|| {
        vec![Columns {
            axis,
            offset: 0,
            width: n,
            region: Region::Group(vec![a, b]),
        }]
    })
}

/// With `whole`, ungrouped readers of the whole product are left to read it as stored.
fn regions_along<'a>(
    body: &'a Graph,
    product: Var,
    axis: usize,
    whole: bool,
) -> Option<Vec<Columns<'a>>> {
    let shape = &body.type_of(product).shape;
    let (rank, n) = (shape.len(), shape[axis]);
    let outputs = body.outputs();

    let along = |node: &Node, of: &[usize], axis: usize| match &node.primitive {
        Primitive::Slice {
            start_indices,
            limit_indices,
            ..
        } => (0..of.len())
            .all(|d| d == axis || (start_indices[d] == 0 && limit_indices[d] == of[d]))
            .then(|| (start_indices[axis], limit_indices[axis])),
        _ => None,
    };

    let group = |tupling: &'a Node, width: usize| -> Option<Region<'a>> {
        let Primitive::Reshape { new_sizes: tuples } = &tupling.primitive else {
            return None;
        };
        let k = *tuples.get(axis + 1)?;
        let fits = tuples.len() == rank + 1
            && tuples[..axis] == shape[..axis]
            && tuples[axis + 2..] == shape[axis + 1..]
            && tuples[axis] * k == width
            && matches!(k, 2 | 4 | 8)
            && !outputs.contains(&tupling.output);
        if !fits {
            return None;
        }
        let mut members: Vec<Option<&Node>> = vec![None; k];
        for member in readers_of(body, tupling.output) {
            let (first, last) = along(member, tuples, axis + 1)?;

            if last != first + 1 || members[first].is_some() {
                return None;
            }

            members[first] = Some(member);
        }
        Some(Region::Group(
            members.into_iter().collect::<Option<Vec<_>>>()?,
        ))
    };

    let mut regions: Vec<Columns> = Vec::new();

    for top in readers_of(body, product) {
        let (start, width, region) = match &top.primitive {
            Primitive::Reshape { .. } => match group(top, n) {
                Some(group) => (0, n, group),
                None if whole => continue,
                None => return None,
            },
            _ => {
                let (start, limit) = match along(top, shape, axis) {
                    Some(range) => range,
                    None if whole => continue,
                    None => return None,
                };
                let width = limit - start;

                // Reshaped into tuples -> interleaved group; otherwise plain region.
                let region = match readers_of(body, top.output).as_slice() {
                    [r] if matches!(r.primitive, Primitive::Reshape { .. }) => {
                        match group(r, width) {
                            Some(_) if outputs.contains(&top.output) => return None,
                            Some(group) => group,
                            None => Region::Plain(top),
                        }
                    }
                    _ => Region::Plain(top),
                };

                (start, width, region)
            }
        };

        regions.push(Columns {
            axis,
            offset: start,
            width,
            region,
        });
    }

    regions.sort_by_key(|c| c.offset);

    let covers = regions.first().is_some_and(|c| c.offset == 0)
        && regions
            .windows(2)
            .all(|w| w[0].offset + w[0].width == w[1].offset)
        && regions.last().is_some_and(|c| c.offset + c.width == n);

    // Gated pairs (`halves`) and view-only splits stay unsplit here.
    let several = regions.len() > 1
        && halves(body, product, axis).is_none()
        && regions
            .iter()
            .any(|c| c.members().iter().any(|&v| epilogue_read(body, v)));
    let grouped = regions.iter().any(|c| c.k() > 1) || several;

    let returned = axis + 1 == rank
        && regions
            .iter()
            .any(|c| c.members().iter().any(|v| outputs.contains(v)));

    let one_pair = axis + 1 == rank && regions.len() == 1 && regions[0].k() == 2;
    let windows = one_pair || regions.iter().all(|c| c.width % ROW_COLUMNS == 0);
    (covers && (grouped || returned) && windows).then_some(regions)
}

fn epilogue_read(body: &Graph, v: Var) -> bool {
    readers_of(body, v).iter().any(|r| match r.primitive {
        Primitive::Reshape { .. } => epilogue_read(body, r.output),
        ref p => crate::graph_compiler::elementwise(p) || matches!(p, Primitive::SwapPairs { .. }),
    })
}

pub(crate) fn readers_of(body: &Graph, v: Var) -> Vec<&Node> {
    body.nodes()
        .iter()
        .filter(|node| node.inputs.contains(&v))
        .collect()
}

/// Single two-member group along the last axis (e.g. a gated activation).
pub(crate) fn gemm_pair<'a>(body: &'a Graph, dot: &Node) -> Option<(&'a Node, &'a Node)> {
    let rank = body.type_of(dot.output).shape.len();

    match gemm_regions(body, dot)?.as_slice() {
        [
            Columns {
                axis,
                region: Region::Group(members),
                ..
            },
        ] if axis + 1 == rank && members.len() == 2 => Some((members[0], members[1])),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Expansion {
    Columns,
    /// Interleaved on a new trailing axis.
    Pairs,
    Rows,
}

pub(crate) fn expansion(graph: &Graph, dot: &Node, concat: &Node) -> Option<Expansion> {
    let Primitive::Concatenate { dimension, .. } = concat.primitive else {
        return None;
    };

    let Primitive::DotGeneral {
        lhs_batch,
        lhs_contracting,
        ..
    } = &dot.primitive
    else {
        return None;
    };

    let shape = &graph.type_of(dot.output).shape;
    let rank = shape.len();

    let shaped = |of: &[usize]| {
        concat.inputs.len() == 2 && concat.inputs.iter().all(|&v| graph.type_of(v).shape == of)
    };

    let tupled = |at: usize| {
        let mut tupled = shape.clone();
        tupled.insert(at, 1);
        tupled
    };

    let rows = lhs_batch.is_empty()
        && rank >= 2
        && graph.type_of(dot.inputs[0]).shape.len() == lhs_contracting.len() + 1;

    match dimension {
        d if d + 1 == rank && shaped(shape) => Some(Expansion::Columns),
        d if d == rank && shaped(&tupled(rank)) => Some(Expansion::Pairs),
        1 if rows && shaped(&tupled(1)) => Some(Expansion::Columns),
        0 if rows && shaped(shape) => Some(Expansion::Rows),
        _ => None,
    }
}

pub(crate) fn gemm_expanded(body: &Graph, dot: &Node) -> Option<([Var; 2], Expansion)> {
    let out = body.outputs()[0];
    let concat = body.nodes().iter().find(|n| n.output == out)?;
    let layout = expansion(body, dot, concat)?;

    match concat.inputs.as_slice() {
        &[a, b] if gemm_pair(body, dot).is_none() => Some(([a, b], layout)),
        _ => None,
    }
}
