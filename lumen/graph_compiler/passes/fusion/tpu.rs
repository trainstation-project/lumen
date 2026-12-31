use std::collections::HashMap;

use crate::codegen::devices::tpu::fusible;
use crate::codegen::elementwise::tpu::grid::{layout, plan};
use crate::codegen::reduction::tpu::reducible;
use crate::device::tpu::layout::same;
use crate::graph::{Graph, Primitive, Var};
use crate::graph_compiler::device::{DeviceModule, Tpu};
use crate::graph_compiler::utils::elementwise::{body, fused, members};

#[derive(Clone, Copy, PartialEq)]
enum Join {
    Any,
    Alone,
    Bare,
}

struct Groups {
    group: Vec<Option<usize>>,
    reduces: Vec<bool>,
}

fn spreads(graph: &Graph, i: usize) -> bool {
    matches!(graph.nodes()[i].primitive, Primitive::BroadcastInDim { .. })
}

fn rows_take(graph: &Graph, i: usize) -> bool {
    let node = &graph.nodes()[i];

    let unit = |v| -> Vec<usize> {
        graph
            .type_of(v)
            .shape
            .iter()
            .copied()
            .filter(|&d| d != 1)
            .collect()
    };

    spreads(graph, i)
        || matches!(node.primitive, Primitive::Reshape { .. })
            && unit(node.inputs[0]) == unit(node.output)
}

fn indexes(graph: &Graph, i: usize) -> bool {
    let p = &graph.nodes()[i].primitive;
    layout(p) && !fusible(p)
}

fn groups(graph: &Graph, join: &[Join]) -> Groups {
    let nodes = graph.nodes();
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        for &v in &node.inputs {
            if !readers[v].contains(&i) {
                readers[v].push(i);
            }
        }
    }

    let mut group: Vec<Option<usize>> = vec![None; nodes.len()];
    let mut reduces = vec![false; nodes.len()];
    let mut layouts = vec![false; nodes.len()];
    let reducing = |r: usize| reducible(graph, &nodes[r]);

    for i in (0..nodes.len()).rev() {
        let (reduction, indexed) = (reducing(i), indexes(graph, i));

        if join[i] == Join::Bare || !(fusible(&nodes[i].primitive) || reduction || indexed) {
            continue;
        }

        let v = nodes[i].output;
        let shape = &graph.type_of(v).shape;

        // A scalar fill only broadcast by its readers fuses regardless of shape.
        let constant = shape.is_empty()
            && matches!(nodes[i].primitive, Primitive::Full { .. })
            && readers[v]
                .iter()
                .all(|&r| matches!(nodes[r].primitive, Primitive::BroadcastInDim { .. }));

        let shaped = |r: usize| {
            reducing(r) || indexes(graph, r) || graph.type_of(nodes[r].output).shape == *shape
        };

        // One reduction per group; no layout ops except broadcasts and unit reshapes alongside a reduction.
        let spread = rows_take(graph, i);

        let joined = match readers[v].split_first() {
            Some((&first, rest)) if join[i] == Join::Any && !graph.outputs().contains(&v) => {
                group[first].filter(|&g| {
                    rest.iter().all(|&r| group[r] == Some(g))
                        && (readers[v].iter().all(|&r| shaped(r)) || constant)
                        && !(reduction && (reduces[g] || layouts[g]))
                        && !(indexed && !spread && reduces[g])
                })
            }
            _ => None,
        };

        let g = joined.unwrap_or(i);
        group[i] = Some(g);
        reduces[g] |= reduction;
        layouts[g] |= indexed && !spread;
    }

    Groups { group, reduces }
}

fn planned(graph: &Graph, held: &[bool], fuse: bool) -> Groups {
    let mut join: Vec<Join> = held
        .iter()
        .map(|&h| match (h, fuse) {
            (true, _) => Join::Bare,
            (false, true) => Join::Any,
            (false, false) => Join::Alone,
        })
        .collect();

    loop {
        let groups = groups(graph, &join);
        let mut changed = false;

        for root in 0..join.len() {
            if groups.group[root] != Some(root) {
                continue;
            }

            let members = members(&groups.group, root);

            let layouts: Vec<usize> = members
                .iter()
                .copied()
                .filter(|&j| indexes(graph, j))
                .collect();

            let fine = |b: &Graph| match groups.reduces[root] {
                true => crate::codegen::row::tpu::fits(b),
                false => plan(b, 0).is_ok(),
            };

            if layouts.is_empty() || fine(&body(graph, &members, root, &[]).0) {
                continue;
            }

            changed = true;
            // Isolate offending layout ops: drop a lone root, otherwise split non-root ops (broadcasts last).
            let joined: Vec<usize> = layouts.iter().copied().filter(|&j| j != root).collect();
            let broadcast = |j: &usize| spreads(graph, *j);

            let joined: Vec<usize> = match joined.iter().any(|j| !broadcast(j)) {
                true => joined.into_iter().filter(|j| !broadcast(j)).collect(),
                false => joined,
            };

            match joined.is_empty() {
                true => join[root] = Join::Bare,
                false => joined.iter().for_each(|&j| join[j] = Join::Alone),
            }
        }

        if !changed {
            return groups;
        }
    }
}

fn small_groups(graph: &Graph) -> Vec<Option<usize>> {
    use crate::codegen::elementwise::tpu::small::{buffer, takes};

    let nodes = graph.nodes();
    let mut producer: Vec<Option<usize>> = vec![None; graph.types.len()];
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        producer[node.output] = Some(i);
        node.inputs.iter().for_each(|&v| readers[v].push(i));
    }

    let mut ok = vec![false; nodes.len()];

    for (i, node) in nodes.iter().enumerate() {
        ok[i] = takes(graph, node)
            && node
                .inputs
                .iter()
                .all(|&v| producer[v].is_none_or(|k| ok[k]));
    }

    let mut parent: Vec<usize> = (0..nodes.len()).collect();

    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }

    for (i, node) in nodes.iter().enumerate().filter(|&(i, _)| ok[i]) {
        for &v in &node.inputs {
            if let Some(k) = producer[v].filter(|&k| ok[k]) {
                let (a, b) = (find(&mut parent, i), find(&mut parent, k));
                parent[a] = b;
            }
        }
    }

    let mut members: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];

    for i in (0..nodes.len()).filter(|&i| ok[i]) {
        let r = find(&mut parent, i);
        members[r].push(i);
    }

    let mut group = vec![None; nodes.len()];

    for m in members.iter().filter(|m| m.len() >= 2) {
        let inside = |k: usize| m.contains(&k);

        let reads = m
            .iter()
            .flat_map(|&k| &nodes[k].inputs)
            .filter(|&&v| producer[v].is_none_or(|k| !inside(k)));

        let written = m
            .iter()
            .map(|&k| nodes[k].output)
            .filter(|&v| graph.outputs().contains(&v) || readers[v].iter().any(|&r| !inside(r)));

        let iota = m
            .iter()
            .any(|&k| matches!(nodes[k].primitive, Primitive::Iota { .. }));

        let whole = iota
            && reads.clone().all(|&v| buffer(graph.type_of(v), false))
            && written.clone().all(|v| buffer(graph.type_of(v), true))
            && written.count() > 0;

        if whole {
            m.iter().for_each(|&k| group[k] = Some(0));
        }
    }

    // Small groups read graph inputs alone, so they run as one kernel at their last node.
    let root = (0..nodes.len()).rev().find(|&k| group[k].is_some());
    group
        .iter_mut()
        .flatten()
        .for_each(|r| *r = root.expect("a member"));
    group
}

fn first(graph: &Graph, group: &[Option<usize>]) -> Graph {
    if group.iter().all(Option::is_none) {
        return graph.clone();
    }

    let nodes = graph.nodes();
    let mut out = Graph::new();
    let mut map: Vec<usize> = vec![usize::MAX; graph.types.len()];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    let order = (0..nodes.len())
        .filter(|&k| group[k].is_some())
        .chain((0..nodes.len()).filter(|&k| group[k].is_none()));

    for k in order {
        let node = &nodes[k];
        out.set_origin(node);
        let inputs: Vec<usize> = node.inputs.iter().map(|&v| map[v]).collect();
        map[node.output] = out
            .apply(node.primitive.clone(), &inputs)
            .expect("a node of the graph");
        out.set_label(map[node.output], node.label);
    }

    let outputs: Vec<usize> = graph.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).expect("values of the graph");
    out
}

fn shared_broadcasts(graph: &Graph) -> Graph {
    let nodes = graph.nodes();
    let small = small_groups(graph);
    let held: Vec<bool> = small.iter().map(Option::is_some).collect();
    let Groups { group, .. } = planned(graph, &held, true);

    let takes = |r: usize| group[r].filter(|_| small[r].is_none());

    let alone = |b: usize| {
        matches!(nodes[b].primitive, Primitive::BroadcastInDim { .. })
            && group[b] == Some(b)
            && members(&group, b).len() == 1
    };

    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        node.inputs.iter().for_each(|&v| readers[v].push(i));
    }

    let copied: Vec<bool> = (0..nodes.len())
        .map(|b| alone(b) && readers[nodes[b].output].iter().any(|&r| takes(r).is_some()))
        .collect();

    if !copied.contains(&true) {
        return graph.clone();
    }

    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![usize::MAX; graph.types.len()];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    let mut copies: HashMap<(usize, usize), Var> = HashMap::new();
    let producer = |v: Var| nodes.iter().position(|n| n.output == v);

    for (i, node) in nodes.iter().enumerate() {
        out.set_origin(node);

        let mut inputs = Vec::with_capacity(node.inputs.len());

        for &v in &node.inputs {
            let b = producer(v).filter(|&b| copied[b]);

            let read = match (b, takes(i)) {
                (Some(b), Some(g)) => *copies.entry((b, g)).or_insert_with(|| {
                    let copy = out
                        .apply(nodes[b].primitive.clone(), &[map[nodes[b].inputs[0]]])
                        .expect("a copy of the broadcast");

                    out.set_label(copy, nodes[b].label);
                    copy
                }),
                _ => map[v],
            };

            inputs.push(read);
        }

        map[node.output] = out
            .apply(node.primitive.clone(), &inputs)
            .expect("a node of the graph");

        out.set_label(map[node.output], node.label);
    }

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).expect("values of the graph");
    out.prune().0
}

pub(crate) fn elementwise_fusion(graph: &Graph, fuse: bool) -> Graph {
    // Small groups read graph inputs alone, so they move to the start before any reader.
    let moved = match fuse {
        true => shared_broadcasts(&first(graph, &small_groups(graph))),
        false => graph.clone(),
    };
    let graph = &moved;
    let nodes = graph.nodes();
    let small = match fuse {
        true => small_groups(graph),
        false => vec![None; nodes.len()],
    };
    let held: Vec<bool> = small.iter().map(Option::is_some).collect();
    let Groups { mut group, reduces } = planned(graph, &held, fuse);

    for (i, &s) in small.iter().enumerate() {
        if s.is_some() {
            group[i] = s;
        }
    }

    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        node.inputs.iter().for_each(|&v| readers[v].push(i));
    }

    // Keep lone slices (potential views) and tile-preserving reshapes out of fusions.
    for (i, node) in nodes.iter().enumerate() {
        let view = match node.primitive {
            Primitive::Slice { .. } => true,
            Primitive::Reshape { .. } => {
                same(graph.type_of(node.inputs[0]), graph.type_of(node.output))
            }
            _ => false,
        };

        if group[i] == Some(i) && view && members(&group, i).len() == 1 {
            group[i] = None;
        }
    }

    fused(
        graph,
        &group,
        |root, members| {
            // A reducing member leads a reduction so the kernel is built around it.
            let main = members.iter().find(|&&j| reducible(graph, &nodes[j]));
            let row = reduces[root] && members.iter().any(|&j| rows_take(graph, j));

            match (small[root].is_some(), reduces[root], row) {
                (true, _, _) => (crate::codegen::elementwise::tpu::small::SMALL, root),
                (_, true, true) => (crate::codegen::fusion::ROW, *main.unwrap_or(&root)),
                (_, true, false) => (crate::codegen::fusion::REDUCTION, *main.unwrap_or(&root)),
                _ => (crate::codegen::fusion::ELEMENTWISE, root),
            }
        },
        |root| match small[root] {
            Some(_) => members(&group, root)
                .into_iter()
                .filter(|&k| k != root)
                .map(|k| nodes[k].output)
                .filter(|&v| {
                    graph.outputs().contains(&v)
                        || readers[v].iter().any(|&r| group[r] != Some(root))
                })
                .collect(),
            None => Vec::new(),
        },
    )
}

impl super::Fuses for Tpu {
    fn fuse(m: &mut DeviceModule<'_, Tpu>) -> Result<(), String> {
        m.graph = elementwise_fusion(&m.graph, m.options.config.fuse);
        Ok(())
    }
}
