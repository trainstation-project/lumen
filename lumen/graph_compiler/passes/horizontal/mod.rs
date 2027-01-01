mod cpu;
mod cuda;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
mod tpu;
mod triton;

use super::names::HORIZONTAL_FUSION;
use crate::codegen::layout::{MAX_HEROES, transpose_tiling};
use crate::graph::{Graph, Node, Primitive, Scope, Var, intern};
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::{CompilerPass, Module};
use std::collections::HashMap;

const MAX_MEMBERS: usize = 32;
/// Larger kernels fill the device alone.
const MAX_ELEMENTS: usize = 1 << 20;
/// Oldest group per key closes when more open.
const MAX_OPEN: usize = 4;
/// Max lifetime growth from moving reads later or writes earlier.
const MAX_EXTENDED_BYTES: usize = 16 << 20;

struct Group {
    members: Vec<usize>,
    reads: Vec<Var>,
    values: usize,
    /// Earliest position after all operands exist.
    at: usize,
}

pub(crate) trait Target {
    fn candidate(&self, graph: &Graph, node: &Node) -> bool;
    /// Equal keys in the same scope may share a group.
    fn key(&self, graph: &Graph, node: &Node) -> Vec<usize>;
    fn fits(&self, graph: &Graph, members: &[usize], buffers: usize) -> bool;
    fn accepts(&self, graph: &Graph, members: &[usize], body: &Graph) -> bool;
    fn kernel(&mut self, body: &Graph, by_value: &[bool]) -> String;
}

/// `scalars` are values passed to kernels by value.
pub(crate) fn fuse(graph: &Graph, scalars: &[Var], target: &mut impl Target) -> Graph {
    let nodes = graph.nodes();
    let n = graph.types.len();
    let mut producer: Vec<Option<usize>> = vec![None; n];

    for (i, node) in nodes.iter().enumerate() {
        producer[node.output] = Some(i);
    }

    // Include each fusion's extra outputs (`FusionOutput` readers).
    let mut values: Vec<Vec<Var>> = nodes.iter().map(|node| vec![node.output]).collect();
    let mut output_of = vec![false; nodes.len()];
    let mut extra: Vec<Vec<(usize, Var)>> = vec![Vec::new(); nodes.len()];

    for (f, node) in nodes.iter().enumerate() {
        if let Primitive::FusionOutput { index, .. } = node.primitive {
            let p = producer[node.inputs[0]].expect("a fusion's output");
            extra[p].push((index, node.output));
            output_of[f] = true;
        }
    }

    for (i, e) in extra.iter_mut().enumerate() {
        e.sort_unstable();
        values[i].extend(e.iter().map(|&(_, v)| v));
    }

    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (i, node) in nodes.iter().enumerate().filter(|&(i, _)| !output_of[i]) {
        node.inputs.iter().for_each(|&v| readers[v].push(i));
    }

    let last_read = |v: Var| readers[v].iter().copied().max();
    let successors = |i: usize| values[i].iter().flat_map(|&v| readers[v].iter().copied());

    let cycles = |members: &[usize], group_of: &[Option<usize>], groups: &[Group]| {
        let (mut seen, mut stack) = (vec![false; nodes.len()], Vec::new());
        stack.extend(members.iter().flat_map(|&m| successors(m)));

        while let Some(y) = stack.pop() {
            if std::mem::replace(&mut seen[y], true) {
                continue;
            }

            if members.contains(&y) {
                return true;
            }

            match group_of[y] {
                Some(h) => stack.extend(groups[h].members.iter().flat_map(|&m| successors(m))),
                None => stack.extend(successors(y)),
            }
        }

        false
    };

    let step_of = |v: Var| {
        producer[v].map(|p| match output_of[p] {
            true => producer[nodes[p].inputs[0]].expect("a fusion's output"),
            false => p,
        })
    };

    // Whether an ungrouped node before `at` depends on a member.
    let defers = |members: &[usize], at: usize, group_of: &[Option<usize>], groups: &[Group]| {
        let before = |m: &usize| successors(*m).filter(|&r| r < at).collect::<Vec<_>>();
        let mut stack: Vec<usize> = members.iter().flat_map(before).collect();
        let mut seen = vec![false; nodes.len()];

        while let Some(y) = stack.pop() {
            if members.contains(&y) || std::mem::replace(&mut seen[y], true) {
                continue;
            }

            match group_of[y] {
                Some(h) => stack.extend(groups[h].members.iter().flat_map(before)),
                None => return true,
            }
        }

        false
    };

    let mut groups: Vec<Group> = Vec::new();
    let mut group_of: Vec<Option<usize>> = vec![None; nodes.len()];
    let bytes = |v: Var| graph.type_of(v).numel() * graph.type_of(v).dtype.size_of();
    type Key = (Vec<usize>, Scope);
    let mut open: HashMap<Key, Vec<usize>> = HashMap::new();

    for (c, node) in nodes.iter().enumerate() {
        let whole = match &node.primitive {
            Primitive::Fusion { body, .. } => body.outputs().len() == values[c].len(),
            _ => true,
        };

        if !target.candidate(graph, node) || !whole {
            continue;
        }

        let key = (target.key(graph, node), node.scope);
        let mut mine = node.inputs.clone();
        mine.sort_unstable();
        mine.dedup();
        let count = values[c].len();

        // Joining `g` runs the group at `at`: reads before it live longer, members after it write earlier.
        let joins = |g: &Group| {
            let mut all = g.reads.clone();
            all.extend(&mine);
            all.sort_unstable();
            all.dedup();
            let mut members = g.members.clone();
            members.push(c);

            let at = all
                .iter()
                .filter_map(|&v| step_of(v))
                .map(|p| group_of[p].map_or(p, |h| groups[h].at) + 1)
                .fold(members[0], usize::max);

            let read: usize = all
                .iter()
                .filter(|&&v| producer[v].is_some() && last_read(v).is_some_and(|r| r < at))
                .map(|&v| bytes(v))
                .sum();

            let written: usize = members
                .iter()
                .filter(|&&m| m > at)
                .flat_map(|&m| values[m].iter().map(|&v| bytes(v)))
                .sum();

            let fits = g.members.len() < MAX_MEMBERS
                && target.fits(graph, &members, all.len() + g.values + count)
                && read + written <= MAX_EXTENDED_BYTES
                && !cycles(&members, &group_of, &groups)
                && !defers(&members, at, &group_of, &groups);

            fits.then_some(at)
        };

        let growing = open.entry(key).or_default();

        let found = growing
            .iter()
            .find_map(|&k| joins(&groups[k]).map(|at| (k, at)));

        match found {
            Some((k, at)) => {
                let g = &mut groups[k];
                g.members.push(c);
                g.reads.extend(&mine);
                g.reads.sort_unstable();
                g.reads.dedup();
                g.values += count;
                g.at = at;
                group_of[c] = Some(k);
            }
            None => {
                group_of[c] = Some(groups.len());
                growing.push(groups.len());

                groups.push(Group {
                    members: vec![c],
                    reads: mine,
                    values: count,
                    at: c,
                });

                if growing.len() > MAX_OPEN {
                    growing.remove(0);
                }
            }
        }
    }

    let mut bodies: Vec<Option<(Graph, Vec<Var>)>> = Vec::new();

    for g in &groups {
        let made = (g.members.len() > 1)
            .then(|| body(graph, &g.members, &g.reads, &values))
            .filter(|(body, _)| target.accepts(graph, &g.members, body));

        if made.is_none() {
            g.members.iter().for_each(|&m| group_of[m] = None);
        }

        bodies.push(made);
    }

    let member_output = |i: usize| {
        output_of[i] && producer[nodes[i].inputs[0]].is_some_and(|p| group_of[p].is_some())
    };

    let order = {
        let mut ready = vec![false; n];
        graph.inputs().iter().for_each(|&v| ready[v] = true);
        let (mut order, mut waiting) = (Vec::new(), Vec::new());

        for i in 0..nodes.len() {
            let step = match group_of[i] {
                Some(k) => groups[k].members[0] == i,
                None => !member_output(i),
            };

            if step {
                waiting.push(i);
            }

            while let Some(w) = waiting.iter().position(|&w| match group_of[w] {
                Some(k) => groups[k].reads.iter().all(|&v| ready[v]),
                None => nodes[w].inputs.iter().all(|&v| ready[v]),
            }) {
                let w = waiting.remove(w);

                match group_of[w] {
                    Some(k) => {
                        for &m in &groups[k].members {
                            values[m].iter().for_each(|&v| ready[v] = true);
                        }
                    }
                    None => ready[nodes[w].output] = true,
                }

                order.push(w);
            }
        }

        assert!(
            waiting.is_empty(),
            "horizontal fusion keeps the graph acyclic"
        );

        order
    };

    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![usize::MAX; n];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    for i in order {
        let node = &nodes[i];

        let Some(k) = group_of[i] else {
            out.set_origin(node);
            let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();

            map[node.output] = out
                .apply(node.primitive.clone(), &inputs)
                .expect("a graph is typed as the original");

            out.set_label(map[node.output], node.label);
            continue;
        };

        let g = &groups[k];
        let (body, outputs) = bodies[k].take().expect("a group's body");
        let by_value: Vec<bool> = g.reads.iter().map(|v| scalars.contains(v)).collect();
        let name = target.kernel(&body, &by_value);
        let mut labels: Vec<(&str, usize)> = Vec::new();

        for &m in &g.members {
            let l = label(graph, &nodes[m]);

            match labels.iter_mut().find(|(seen, _)| *seen == l) {
                Some((_, count)) => *count += 1,
                None => labels.push((l, 1)),
            }
        }

        let labels: Vec<String> = labels
            .into_iter()
            .map(|(l, count)| match count {
                1 => l.to_owned(),
                n => format!("{n}x {l}"),
            })
            .collect();

        let label = intern(labels.join(" | "));
        out.set_origin(&nodes[g.members[0]]);
        let reads: Vec<Var> = g.reads.iter().map(|&v| map[v]).collect();

        let fused = out
            .apply(Primitive::Fusion { name, label, body }, &reads)
            .expect("a fusion of its members' values");

        map[outputs[0]] = fused;

        for (index, &v) in outputs.iter().enumerate().skip(1) {
            let ty = graph.type_of(v).clone();

            map[v] = out
                .apply(Primitive::FusionOutput { index, ty }, &[fused])
                .expect("the fusion's output");
        }
    }

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();

    out.set_outputs(&outputs)
        .expect("outputs are values of the graph");

    out
}

/// Output indices grouped by element count so each group runs on its own grid range.
pub(crate) fn segments(body: &Graph) -> Vec<(usize, Vec<usize>)> {
    let mut segments: Vec<(usize, Vec<usize>)> = Vec::new();

    for (k, &v) in body.outputs().iter().enumerate() {
        let numel = body.type_of(v).numel();

        match segments.iter_mut().find(|(n, _)| *n == numel) {
            Some((_, outputs)) => outputs.push(k),
            None => segments.push((numel, vec![k])),
        }
    }

    segments
}

pub(crate) fn cuda_sm_count(device: usize) -> usize {
    #[cfg(lumen_cuda_linked)]
    if let Ok(sms) = crate::runtime::kernel::cuda::driver::sm_count(device) {
        return sms;
    }

    let _ = device;
    // Fallback when CUDA isn't linked (2 * 128 * 1024 == 1 << 18).
    128
}

/// Like `segments`, but splits independent small same-size outputs into separate segments
/// when a single output launches fewer than `min_blocks` blocks of `tile` elements.
pub(crate) fn independent_segments(
    body: &Graph,
    min_blocks: usize,
    tile: usize,
) -> Vec<(usize, Vec<usize>)> {
    let grouped = segments(body);
    let mut out = Vec::new();
    let mut producer: HashMap<Var, usize> = HashMap::new();

    for (i, node) in body.nodes().iter().enumerate() {
        producer.insert(node.output, i);
    }

    for (n, outs) in grouped {
        if n == 0 {
            continue;
        }

        if outs.len() == 1 || n.div_ceil(tile) >= min_blocks {
            out.push((n, outs));
            continue;
        }

        let mut input_sets: Vec<std::collections::BTreeSet<Var>> = Vec::with_capacity(outs.len());

        for &k in &outs {
            let mut ins = std::collections::BTreeSet::new();
            let mut stack = vec![body.outputs()[k]];
            let mut seen = std::collections::BTreeSet::new();

            while let Some(v) = stack.pop() {
                if !seen.insert(v) {
                    continue;
                }

                match producer.get(&v) {
                    Some(&p) => stack.extend(&body.nodes()[p].inputs),
                    None => {
                        ins.insert(v);
                    }
                }
            }

            input_sets.push(ins);
        }

        let mut clusters: Vec<(std::collections::BTreeSet<Var>, Vec<usize>)> = Vec::new();

        for (k, ins) in outs.into_iter().zip(input_sets) {
            let mut merged = vec![k];
            let mut all_ins = ins;
            let mut idx = 0;

            while idx < clusters.len() {
                if !all_ins.is_disjoint(&clusters[idx].0) {
                    let (other_ins, other_ks) = clusters.swap_remove(idx);
                    all_ins.extend(other_ins);
                    merged.extend(other_ks);
                } else {
                    idx += 1;
                }
            }

            clusters.push((all_ins, merged));
        }

        for (_, ks) in clusters {
            out.push((n, ks));
        }
    }

    out
}

fn label(graph: &Graph, node: &Node) -> &'static str {
    match &node.primitive {
        Primitive::Fusion { label, .. } => label,
        _ => graph.label(node),
    }
}

fn body(graph: &Graph, members: &[usize], reads: &[Var], values: &[Vec<Var>]) -> (Graph, Vec<Var>) {
    let mut body = Graph::new();
    let mut var: HashMap<Var, Var> = HashMap::new();

    for &v in reads {
        var.insert(v, body.input(graph.type_of(v).clone()));
    }

    let (mut outputs, mut written) = (Vec::new(), Vec::new());

    for &m in members {
        let node = &graph.nodes()[m];
        let inputs: Vec<Var> = node.inputs.iter().map(|v| var[v]).collect();

        match &node.primitive {
            Primitive::Fusion { body: inner, .. } => {
                let mut local: HashMap<Var, Var> =
                    inner.inputs().iter().copied().zip(inputs).collect();

                for n in inner.nodes() {
                    let ins: Vec<Var> = n.inputs.iter().map(|v| local[v]).collect();
                    body.set_origin(n);

                    let v = body
                        .apply(n.primitive.clone(), &ins)
                        .expect("a member's body is typed");

                    local.insert(n.output, v);
                }

                written.extend(inner.outputs().iter().map(|v| local[v]));
            }
            p => {
                body.set_origin(node);
                written.push(body.apply(p.clone(), &inputs).expect("a member is typed"))
            }
        }

        outputs.extend(&values[m]);
    }

    body.set_outputs(&written)
        .expect("the members' values are values of the body");

    (body, outputs)
}

pub(crate) fn tiled(node: &Node) -> bool {
    match &node.primitive {
        Primitive::Fusion { body, .. } => transpose_tiling(body).is_some(),
        _ => false,
    }
}

/// Tiled kernels key by exact shape (grid is the shape's tiles); others share one key.
pub(crate) fn tiling_key(graph: &Graph, node: &Node) -> Vec<usize> {
    match tiled(node) {
        true => graph.type_of(node.output).shape.clone(),
        false => Vec::new(),
    }
}

/// Each staged transpose in a tiled group needs its own tile.
pub(crate) fn heroes_fit(graph: &Graph, members: &[usize]) -> bool {
    let nodes = graph.nodes();

    let transposes = |m: &usize| match &nodes[*m].primitive {
        Primitive::Fusion { body, .. } => body
            .nodes()
            .iter()
            .filter(|n| matches!(n.primitive, Primitive::Transpose { .. }))
            .count(),
        _ => 0,
    };

    !tiled(&nodes[members[0]]) || members.iter().map(transposes).sum::<usize>() <= MAX_HEROES
}

pub(crate) fn keeps_tiling(graph: &Graph, members: &[usize], body: &Graph) -> bool {
    transpose_tiling(body).is_some() == tiled(&graph.nodes()[members[0]])
}

#[derive(Clone, Copy)]
pub(crate) enum Grouping {
    /// Tiled kernels group by exact shape; others share one key.
    Tiling,
    Shape,
}

pub(crate) struct Kernels<'a> {
    pub candidate: fn(&Graph, &Node) -> bool,
    pub grouping: Grouping,
    pub buffers: usize,
    pub kernel: &'a mut dyn FnMut(&Graph, &[bool]) -> String,
}

impl Target for Kernels<'_> {
    fn candidate(&self, graph: &Graph, node: &Node) -> bool {
        let elements = graph.type_of(node.output).numel();
        elements > 0 && elements <= MAX_ELEMENTS && (self.candidate)(graph, node)
    }

    fn key(&self, graph: &Graph, node: &Node) -> Vec<usize> {
        match self.grouping {
            Grouping::Tiling => tiling_key(graph, node),
            Grouping::Shape => graph.type_of(node.output).shape.clone(),
        }
    }

    fn fits(&self, graph: &Graph, members: &[usize], buffers: usize) -> bool {
        let heroes = match self.grouping {
            Grouping::Tiling => heroes_fit(graph, members),
            Grouping::Shape => true,
        };

        heroes && buffers <= self.buffers
    }

    fn accepts(&self, graph: &Graph, members: &[usize], body: &Graph) -> bool {
        match self.grouping {
            Grouping::Tiling => keeps_tiling(graph, members, body),
            Grouping::Shape => true,
        }
    }

    fn kernel(&mut self, body: &Graph, by_value: &[bool]) -> String {
        (self.kernel)(body, by_value)
    }
}

pub(crate) trait HorizontallyFuses {
    const GROUPING: crate::graph_compiler::passes::horizontal::Grouping;
    const BUFFERS: usize;
    /// By-value scalars become constants in the merged kernel.
    const SCALARS: bool = false;
    fn candidate(graph: &crate::graph::Graph, node: &crate::graph::Node) -> bool;
    fn kernel(_body: &Graph, _by_value: &[bool]) -> String {
        crate::codegen::fusion::ELEMENTWISE.to_owned()
    }
}

pub(crate) struct HorizontalFusion {
    pub candidate: fn(&Graph, &Node) -> bool,
    pub grouping: Grouping,
    pub buffers: usize,
    pub kernel: fn(&Graph, &[bool]) -> String,
    pub scalars: bool,
}

impl HorizontalFusion {
    pub(crate) fn of<D: HorizontallyFuses>() -> Self {
        HorizontalFusion {
            candidate: D::candidate,
            grouping: D::GROUPING,
            buffers: D::BUFFERS,
            kernel: D::kernel,
            scalars: D::SCALARS,
        }
    }
}

impl<D: HorizontallyFuses> CompilerPass<DeviceModule<'_, D>> for HorizontalFusion {
    fn name(&self) -> &'static str {
        HORIZONTAL_FUSION
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        // Dead nodes are dropped first: a dead member would be an output of its group no step writes.
        let graph = m.graph().prune().0;

        let scalars: Vec<Var> = match self.scalars {
            true => m.scalars.iter().map(|&i| graph.inputs()[i]).collect(),
            false => Vec::new(),
        };

        let request = self.kernel;

        let mut target = Kernels {
            candidate: self.candidate,
            grouping: self.grouping,
            buffers: self.buffers,
            kernel: &mut |body, by_value| request(body, by_value),
        };

        *m.graph_mut() = fuse(&graph, &scalars, &mut target);
        Ok(())
    }
}
