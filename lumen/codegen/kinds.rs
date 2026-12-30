use crate::graph::{Graph, Node, Primitive};
use crate::graph_compiler::{constant, elementwise};

pub(crate) fn gemm_dot(body: &Graph) -> Option<&Node> {
    body.nodes()
        .iter()
        .find(|n| matches!(n.primitive, Primitive::DotGeneral { .. }))
}

/// Body's only reduction if reachable from output 0 through elementwise/reshape nodes alone.
pub(crate) fn reduction_root(body: &Graph) -> Option<&Node> {
    use Primitive::*;
    let nodes = body.nodes();
    let mut producer = vec![None; body.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        producer[node.output] = Some(i);
    }

    let (mut found, mut stack) = (None, vec![body.outputs()[0]]);

    while let Some(v) = stack.pop() {
        let i = producer[v]?;
        let node = &nodes[i];

        match &node.primitive {
            ReduceSum { .. } | ReduceMax { .. } if found.is_none_or(|f| f == i) => found = Some(i),
            p if elementwise(p) || matches!(p, Reshape { .. }) => stack.extend(
                node.inputs
                    .iter()
                    .filter(|&&u| !constant(body, &producer, u)),
            ),
            _ => return None,
        }
    }

    let reductions = nodes
        .iter()
        .filter(|n| matches!(n.primitive, ReduceSum { .. } | ReduceMax { .. }))
        .count();

    found.filter(|_| reductions == 1).map(|i| &nodes[i])
}

/// Body's only reduction if it sums axis 0 (≤ `MAX_SPLIT` chunks) of an input and feeds all outputs.
pub(crate) fn combine_root(body: &Graph) -> Option<&Node> {
    use crate::graph_compiler::passes::dot::split_k::MAX_SPLIT;

    let mut reductions = body.nodes().iter().filter(|n| {
        matches!(
            n.primitive,
            Primitive::ReduceSum { .. } | Primitive::ReduceMax { .. }
        )
    });

    let root = match (reductions.next(), reductions.next()) {
        (Some(root), None) => root,
        _ => return None,
    };

    let Primitive::ReduceSum { axes, .. } = &root.primitive else {
        return None;
    };

    let products = body.type_of(root.inputs[0]);

    let mut from = vec![false; body.types.len()];
    from[root.output] = true;

    for node in body.nodes() {
        from[node.output] |= node.inputs.iter().any(|&v| from[v]);
    }

    (*axes == [0]
        && body.inputs().contains(&root.inputs[0])
        && products.shape.len() >= 2
        && products.shape[0] <= MAX_SPLIT
        && body.outputs().iter().all(|&v| from[v]))
    .then_some(root)
}

/// Last-axis reductions excluding the first output; empty for plain reductions.
pub(crate) fn row_reductions(body: &Graph) -> Vec<&Node> {
    reductions_of_rows(body, true)
}

/// Reductions keeping the last axis, present only alongside row reductions.
pub(crate) fn row_partials(body: &Graph) -> Vec<&Node> {
    match row_reductions(body).is_empty() {
        true => Vec::new(),
        false => reductions_of_rows(body, false),
    }
}

fn reductions_of_rows(body: &Graph, last: bool) -> Vec<&Node> {
    if reduction_root(body).is_some() {
        return Vec::new();
    }

    let out = body.outputs()[0];

    body.nodes()
        .iter()
        .filter(|n| n.output != out)
        .filter(|n| match &n.primitive {
            Primitive::ReduceSum { axes, .. } | Primitive::ReduceMax { axes } => {
                let rank = body.type_of(n.inputs[0]).shape.len();
                axes.contains(&(rank - 1)) == last
            }
            _ => false,
        })
        .collect()
}
