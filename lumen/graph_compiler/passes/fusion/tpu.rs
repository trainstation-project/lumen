//! TPU's fusion, by planned groups: plans which nodes fuse together into `elementwise`, `reduction` and `row` kernels
//! (a reduction with broadcasts), copying a broadcast into each group reading it and splitting off layout ops until
//! every group's indexing can be planned, and turns the groups into fusions, a reduction's reducing member leading.

use std::collections::HashMap;

use crate::codegen::devices::tpu::fusible;
use crate::codegen::elementwise::tpu::grid::{layout, plan};
use crate::codegen::reduction::tpu::reducible;
use crate::device::tpu::layout::same;
use crate::graph::{Graph, Primitive, Var};
use crate::graph_compiler::device::{DeviceModule, Tpu};
use crate::graph_compiler::utils::elementwise::{body, fused, members};

/// How a node may join the fusion group of its readers.
#[derive(Clone, Copy, PartialEq)]
enum Join {
    /// Joins its readers' group when the usual rules allow.
    Any,
    /// Starts its own group, which its producers may still join.
    Alone,
    /// Stays out of every fusion.
    Bare,
}

/// Fusion assignment of every node.
struct Groups {
    /// Root node of the group each node belongs to, `None` for unfused nodes.
    group: Vec<Option<usize>>,
    /// Per root, whether its group contains a reduction.
    reduces: Vec<bool>,
}

/// Whether node `i` is a broadcast.
fn spreads(graph: &Graph, i: usize) -> bool {
    matches!(graph.nodes()[i].primitive, Primitive::BroadcastInDim { .. })
}

/// Whether node `i` is a broadcast or a reshape adding or dropping unit dims: layout ops a row kernel runs on its
/// per-row and per-lane values.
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

/// Whether node `i` moves data by index (a layout op) and isn't plain elementwise.
fn indexes(graph: &Graph, i: usize) -> bool {
    let p = &graph.nodes()[i].primitive;
    layout(p) && !fusible(p)
}

/// Groups nodes back to front: each fusible node joins its readers' group when they all share one.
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

    // Walk consumers before producers so a producer can join the group of its readers.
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

        // Join only when every reader is in one group; a group holds at most one reduction and never mixes a
        // reduction with layout ops other than broadcasts and unit reshapes (a row kernel's per-row and per-lane values).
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

/// Groups nodes but the `held` ones (a small fusion's), splitting off layout ops until every elementwise group's
/// indexing can be planned and every reducing group with broadcasts runs as a row kernel (`row::tpu::fits`).
fn planned(graph: &Graph, held: &[bool]) -> Groups {
    let mut join: Vec<Join> = held
        .iter()
        .map(|&h| if h { Join::Bare } else { Join::Any })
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

            // Groups whose indexing plans fine stay as they are: a reducing one runs as a row kernel when it has
            // broadcasts, else as a reduction.
            let fine = |b: &Graph| match groups.reduces[root] {
                true => crate::codegen::row::tpu::fits(b),
                false => plan(b, 0).is_ok(),
            };

            if layouts.is_empty() || fine(&body(graph, &members, root, &[]).0) {
                continue;
            }

            changed = true;
            // Isolate the offending layout ops: drop a lone root from fusion, otherwise give each non-root layout op
            // its own group, broadcasts last (a group's broadcasts plan once its reshapes and transposes are out).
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

/// Each node's small fusion (`codegen::elementwise::tpu::small`), by its root (its last node): the connected groups
/// of two or more nodes the small kernel takes, each reading only graph inputs and other such nodes (so the group is
/// computed from inputs alone) and building on an iota (a table, as a rotary's angles or its swap's sign), whose inputs
/// and outputs it reads and writes whole, all joined into one fusion.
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

    // Connected groups of taken nodes, by union-find.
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

    // The groups read graph inputs alone, so they run as one kernel, rooted at their last node.
    let root = (0..nodes.len()).rev().find(|&k| group[k].is_some());
    group
        .iter_mut()
        .flatten()
        .for_each(|r| *r = root.expect("a member"));
    group
}

/// `graph` with the nodes `group` assigns a group moved to its start, in order (they read graph inputs alone).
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

/// `graph` with each broadcast its planned groups leave alone (its readers in several groups) copied into each
/// elementwise group reading it, so every copy fuses there and no kernel writes the broadcast whole; the original stays
/// for readers no copy serves (a reducing group, a graph output, a node no group takes).
fn shared_broadcasts(graph: &Graph) -> Graph {
    let nodes = graph.nodes();
    let small = small_groups(graph);
    let held: Vec<bool> = small.iter().map(Option::is_some).collect();
    let Groups { group, .. } = planned(graph, &held);

    // A reader's group takes a copy unless it is a small fusion's: an elementwise group plans it, a reducing one runs
    // it in a row kernel (`planned` splits it off again otherwise).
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

    // Each copied broadcast's copy per reading group, made right before the group's first reader.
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

/// Rewrites `graph` with each planned group replaced by one fusion, named `reduction` when it reduces, and each small
/// group (`small_groups`) by a `small` fusion. Broadcasts read by several groups are first copied into each
/// (`shared_broadcasts`).
pub(crate) fn elementwise_fusion(graph: &Graph) -> Graph {
    // Small groups read graph inputs alone: they move to the start, so each fusion (at its last node) precedes every
    // reader of its values.
    let moved = shared_broadcasts(&first(graph, &small_groups(graph)));
    let graph = &moved;
    let nodes = graph.nodes();
    let small = small_groups(graph);
    let held: Vec<bool> = small.iter().map(Option::is_some).collect();
    let Groups { mut group, reduces } = planned(graph, &held);

    for (i, &s) in small.iter().enumerate() {
        if s.is_some() {
            group[i] = s;
        }
    }

    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        node.inputs.iter().for_each(|&v| readers[v].push(i));
    }

    // A slice alone in its group stays out: `place_views` may make it a view, else `alone` wraps it. So does a reshape
    // keeping every element in its tile (a leading unit axis added or dropped): the plan reads its input's memory as it.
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
            // A reducing member leads a reduction so the kernel is built around it (and is in its scope); a reducing
            // group with broadcasts (`planned` checked it fits) is a row kernel's body.
            let main = members.iter().find(|&&j| reducible(graph, &nodes[j]));
            let row = reduces[root] && members.iter().any(|&j| rows_take(graph, j));

            match (small[root].is_some(), reduces[root], row) {
                (true, _, _) => (crate::codegen::elementwise::tpu::small::SMALL, root),
                (_, true, true) => (crate::codegen::fusion::ROW, *main.unwrap_or(&root)),
                (_, true, false) => (crate::codegen::fusion::REDUCTION, *main.unwrap_or(&root)),
                _ => (crate::codegen::fusion::ELEMENTWISE, root),
            }
        },
        // A small group's other values read outside it are its further outputs.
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

/// TPU's fusion (the `fusion` pass): its planned groups.
impl super::Fuses for Tpu {
    /// Rewrites the graph with each planned group fused into an `elementwise` or `reduction` fusion.
    fn fuse(m: &mut DeviceModule<'_, Tpu>) -> Result<(), String> {
        m.graph = elementwise_fusion(&m.graph);
        Ok(())
    }
}
