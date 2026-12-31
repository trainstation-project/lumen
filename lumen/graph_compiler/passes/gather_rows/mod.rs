use super::names::GATHER_ROWS;
use crate::DType;
use crate::graph::{FUSION_SEPARATOR, Graph, Node, Primitive, Var, intern};
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::{CompilerPass, Module};

mod cpu;
mod cuda;
#[cfg(lumen_mps_linked)]
mod mps;
mod tpu;
mod triton;

/// `(gather node, optional reshape, row operand slot)`.
type Joined = (usize, Option<usize>, usize);

fn row_gather(graph: &Graph, node: &Node) -> bool {
    let Primitive::Gather { axis: 0 } = node.primitive else {
        return false;
    };

    let (table, ids) = (graph.type_of(node.inputs[0]), graph.type_of(node.inputs[1]));
    let rank = ids.shape.len();

    table.shape.len() == 2
        && ids.dtype == DType::I32
        && rank >= 1
        && ids.shape[..rank - 1].iter().all(|&d| d == 1)
}

fn unit_reshape(graph: &Graph, node: &Node) -> bool {
    let dims = |v: Var| -> Vec<usize> {
        graph
            .type_of(v)
            .shape
            .iter()
            .copied()
            .filter(|&d| d != 1)
            .collect()
    };

    matches!(node.primitive, Primitive::Reshape { .. }) && dims(node.inputs[0]) == dims(node.output)
}

fn ancestors(graph: &Graph, producer: &[Option<usize>], r: usize) -> Vec<bool> {
    let nodes = graph.nodes();
    let mut seen = vec![false; nodes.len()];
    let mut stack = vec![r];

    while let Some(k) = stack.pop() {
        for &v in &nodes[k].inputs {
            if let Some(p) = producer[v]
                && !seen[p]
            {
                seen[p] = true;
                stack.push(p);
            }
        }
    }

    seen
}

fn joined(graph: &Graph, producer: &[Option<usize>], (r, row): (usize, &Node)) -> Option<Joined> {
    let Primitive::Fusion { name, .. } = &row.primitive else {
        return None;
    };

    if name != crate::codegen::fusion::ROW {
        return None;
    }

    let nodes = graph.nodes();

    let read_only_by = |v: Var, by: usize| {
        !graph.outputs().contains(&v)
            && nodes
                .iter()
                .enumerate()
                .all(|(k, n)| k == by || !n.inputs.contains(&v))
    };

    row.inputs.iter().enumerate().find_map(|(at, &v)| {
        let k = producer[v]?;

        let (g, reshape) = match unit_reshape(graph, &nodes[k]) {
            true => (producer[nodes[k].inputs[0]]?, Some(k)),
            false => (k, None),
        };

        let through = reshape.is_none_or(|k| read_only_by(nodes[k].inputs[0], k));

        let before = ancestors(graph, producer, r);

        let independent = nodes
            .iter()
            .enumerate()
            .all(|(k, n)| k == r || !before[k] || !n.inputs.contains(&v));

        let once = row.inputs.iter().filter(|&&u| u == v).count() == 1;

        (row_gather(graph, &nodes[g]) && through && independent && once).then_some((g, reshape, at))
    })
}

fn reads(graph: &Graph, (g, _, at): Joined, row: &Node) -> Vec<Var> {
    let gather = &graph.nodes()[g];

    [gather.inputs[0], gather.inputs[1]]
        .into_iter()
        .chain(
            row.inputs
                .iter()
                .enumerate()
                .filter(|&(k, _)| k != at)
                .map(|(_, &v)| v),
        )
        .collect()
}

fn read(graph: &Graph, (g, reshape, _): Joined) -> Var {
    graph.nodes()[reshape.unwrap_or(g)].output
}

fn kept(graph: &Graph, pair: Joined, row: &Node) -> bool {
    let v = read(graph, pair);

    graph.outputs().contains(&v)
        || graph
            .nodes()
            .iter()
            .any(|n| n.inputs.contains(&v) && !std::ptr::eq(n, row))
}

fn body(graph: &Graph, pair @ (g, reshape, at): Joined, row: &Node) -> Graph {
    let Primitive::Fusion { body: rows, .. } = &row.primitive else {
        unreachable!("a row fusion")
    };

    let nodes = graph.nodes();
    let mut out = Graph::new();

    let inputs: Vec<Var> = reads(graph, pair, row)
        .iter()
        .map(|&v| out.input(graph.type_of(v).clone()))
        .collect();

    let mut gathered = out
        .apply(nodes[g].primitive.clone(), &inputs[..2])
        .expect("the gather");

    if let Some(k) = reshape {
        gathered = out
            .apply(nodes[k].primitive.clone(), &[gathered])
            .expect("the reshape");
    }

    let mut others = inputs[2..].iter().copied();
    let mut map: Vec<Var> = vec![usize::MAX; rows.types.len()];

    for (k, &v) in rows.inputs().iter().enumerate() {
        map[v] = match k == at {
            true => gathered,
            false => others.next().expect("a row's operand"),
        };
    }

    for node in rows.nodes() {
        let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();

        map[node.output] = out
            .apply(node.primitive.clone(), &inputs)
            .expect("a node of the row");
    }

    let outputs: Vec<Var> = rows
        .outputs()
        .iter()
        .map(|&v| map[v])
        .chain(kept(graph, pair, row).then_some(gathered))
        .collect();

    out.set_outputs(&outputs).expect("the row's values");
    out
}

pub(crate) fn gather_rows(graph: &Graph, fits: fn(&Graph) -> bool) -> Graph {
    let nodes = graph.nodes();
    let mut producer: Vec<Option<usize>> = vec![None; graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        producer[node.output] = Some(i);
    }

    let mut gather_of: Vec<Option<Joined>> = vec![None; nodes.len()];
    let mut taken = vec![false; nodes.len()];

    for (r, row) in nodes.iter().enumerate() {
        if let Some(pair @ (g, reshape, _)) = joined(graph, &producer, (r, row))
            && !taken[g]
            && fits(&body(graph, pair, row))
        {
            taken[g] = true;
            reshape.into_iter().for_each(|k| taken[k] = true);
            gather_of[r] = Some(pair);
        }
    }

    if gather_of.iter().all(Option::is_none) {
        return graph.clone();
    }

    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![usize::MAX; graph.types.len()];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    // Defer readers whose joined value now comes from a later row fusion.
    let mut deferred: Vec<usize> = Vec::new();

    for (i, &inside) in taken.iter().enumerate() {
        if inside {
            continue;
        }

        deferred.push(i);

        while let Some(k) = deferred.iter().position(|&j| {
            let reads = match gather_of[j] {
                Some(pair) => reads(graph, pair, &nodes[j]),
                None => nodes[j].inputs.clone(),
            };

            reads.iter().all(|&v| map[v] != usize::MAX)
        }) {
            let j = deferred.remove(k);
            emit(&mut out, &mut map, graph, j, gather_of[j]);
        }
    }

    assert!(
        deferred.is_empty(),
        "every node reads values computed before it"
    );

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).expect("values of the graph");
    out
}

fn emit(out: &mut Graph, map: &mut [Var], graph: &Graph, i: usize, joined: Option<Joined>) {
    let nodes = graph.nodes();
    let node = &nodes[i];
    out.set_origin(node);

    let Some(pair @ (g, reshape, _)) = joined else {
        let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();

        map[node.output] = out
            .apply(node.primitive.clone(), &inputs)
            .expect("a node of the graph");

        out.set_label(map[node.output], node.label);
        return;
    };

    let read_values: Vec<Var> = reads(graph, pair, node).iter().map(|&v| map[v]).collect();

    let label = std::iter::once(&nodes[g])
        .chain(reshape.map(|k| &nodes[k]))
        .chain([node])
        .map(|n| graph.label(n))
        .collect::<Vec<_>>()
        .join(FUSION_SEPARATOR);

    let fused = Primitive::Fusion {
        name: crate::codegen::fusion::ROW.into(),
        label: intern(label),
        body: body(graph, pair, node),
    };

    let value = out
        .apply(fused, &read_values)
        .expect("a fusion typed as its row");

    map[node.output] = value;

    if kept(graph, pair, node) {
        let Primitive::Fusion { body: rows, .. } = &node.primitive else {
            unreachable!("a row fusion")
        };

        let v = read(graph, pair);
        let ty = graph.type_of(v).clone();
        let index = rows.outputs().len();

        map[v] = out
            .apply(Primitive::FusionOutput { index, ty }, &[value])
            .expect("the gathered value");
    }
}

pub(crate) trait GathersRows {
    fn rewrite(graph: &Graph) -> Graph;
}

pub(crate) struct GatherRows;

impl<D: GathersRows> CompilerPass<DeviceModule<'_, D>> for GatherRows {
    fn name(&self) -> &'static str {
        GATHER_ROWS
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        *m.graph_mut() = D::rewrite(m.graph());
        Ok(())
    }
}
