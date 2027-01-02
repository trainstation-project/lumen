use super::{
    ALIGNMENT, Buffer, CpuPlan, CpuStep, DevicePlan, Memo, PlanBase, PlanOptions, Staged,
    StagedPlan, StepBase, lcm,
};
use crate::graph::{Graph, NEURAL_ENGINE, Node, Primitive, TensorType, UPDATES, Var, View};
use std::cmp::Reverse;

impl CpuPlan {
    pub fn compile(graph: &Graph) -> Self {
        Self::compile_with(graph, &PlanOptions::default())
    }

    pub fn compile_with(graph: &Graph, options: &PlanOptions) -> Self {
        let mut best = (graph.clone(), Self::compile_in_order(graph, options, true));

        for order in [
            crate::graph_compiler::schedule::list(graph),
            crate::graph_compiler::schedule::dfs(graph),
        ] {
            let scheduled = graph.reordered(&order);
            let plan = Self::compile_in_order(&scheduled, options, true);

            if plan.workspace_bytes < best.1.workspace_bytes {
                best = (scheduled, plan);
            }
        }

        let (scheduled, plan) = best;

        match options.memory_limit {
            Some(limit) if plan.workspace_bytes > limit => {
                crate::graph_compiler::remat::rematerialize(&scheduled, limit, |g| {
                    // Keep rematerialized collectives where remat placed them instead of hoisting them back.
                    Self::compile_in_order(g, options, false)
                })
            }
            _ => plan,
        }
    }

    fn compile_in_order(graph: &Graph, options: &PlanOptions, overlap: bool) -> Self {
        let reordered;
        let graph = if overlap {
            reordered = graph.reordered(&crate::graph_compiler::schedule::overlap(graph));
            &reordered
        } else {
            graph
        };
        let n = graph.types.len();
        let ty = |v: Var| graph.type_of(v).clone();

        let is_reshape = |node: &Node| {
            matches!(node.primitive, Primitive::Reshape { .. })
                && options.layout.is_none_or(|l| {
                    (l.same)(graph.type_of(node.inputs[0]), graph.type_of(node.output))
                })
        };

        let bytes = |v: Var| match options.layout {
            Some(l) => (l.bytes)(graph.type_of(v)),
            None => graph.type_of(v).numel() * graph.type_of(v).dtype.size_of(),
        };

        let mut live = vec![false; n];

        for &v in graph.outputs() {
            live[v] = true;
        }

        for node in graph.nodes().iter().rev() {
            if live[node.output] {
                for &v in &node.inputs {
                    live[v] = true;
                }
            }
        }

        // A `device_wait` keeps its collective's operands live until the wait completes.
        let mut producer: Vec<Option<&Node>> = vec![None; n];

        for node in graph.nodes() {
            producer[node.output] = Some(node);
        }

        let reads = |node: &Node| -> Vec<Var> {
            let mut vars = node.inputs.clone();

            if let Primitive::DeviceWait = node.primitive
                && let Some(collective) = producer[node.inputs[0]]
                && collective.primitive.is_collective()
            {
                vars.extend(&collective.inputs);
            }

            vars
        };

        let mut readers: Vec<Vec<usize>> = vec![Vec::new(); n];

        for (t, node) in graph.nodes().iter().enumerate() {
            if live[node.output] {
                reads(node).into_iter().for_each(|v| readers[v].push(t));
            }
        }

        let callers = |r: Var| graph.inputs().contains(&r);
        let placements = graph.views_into_other_buffers();

        let in_place = |node: &Node| {
            matches!(
                node.primitive,
                Primitive::Concatenate { in_place: true, .. }
            )
        };

        let mut placed = vec![false; n];

        for node in graph.nodes().iter().filter(|node| in_place(node)) {
            for &v in &node.inputs {
                placed[v] = true;

                if let Primitive::Concatenate { dimension: 0, .. } = node.primitive {
                    let mut cur = v;

                    while let Some(p) = producer[cur]
                        && is_reshape(p)
                    {
                        cur = p.inputs[0];
                        placed[cur] = true;
                    }
                }
            }
        }

        // `root[v]` is the value whose buffer `v` lives in.
        let mut root: Vec<Var> = (0..n).collect();
        let mut view: Vec<Option<View>> = vec![None; n];
        let mut written_at: Vec<Option<View>> = vec![None; n];

        for (t, node) in graph.nodes().iter().enumerate() {
            if is_reshape(node)
                || matches!(node.primitive, Primitive::HostWait | Primitive::DeviceWait)
            {
                root[node.output] = root[node.inputs[0]];
            }

            let written: Vec<(Var, usize)> = match &node.primitive {
                p if updates_operand(p) => vec![(node.output, 0)],
                Primitive::CustomCall { mutated, .. } => {
                    let mut written = vec![(node.output, mutated[0])];

                    for other in graph.nodes() {
                        if let Primitive::FusionOutput { index, .. } = other.primitive
                            && other.inputs[0] == node.output
                        {
                            written.push((other.output, mutated[index]));
                        }
                    }

                    written
                }
                _ => Vec::new(),
            };

            let overlappable: &[(usize, usize)] = match &node.primitive {
                Primitive::CustomCall { overlappable, .. } => overlappable,
                _ => &[],
            };

            for (out, position) in written {
                if !live[out] {
                    continue;
                }

                let candidates = std::iter::once(position).chain(
                    overlappable
                        .iter()
                        .filter(|&&(m, _)| m == position)
                        .map(|&(_, j)| j),
                );

                for j in candidates {
                    let r = root[node.inputs[j]];
                    let mine = |v: Var| root[v] == r;

                    let others = node
                        .inputs
                        .iter()
                        .enumerate()
                        .any(|(i, &v)| i != j && i != position && mine(v));

                    let free = graph.type_of(node.inputs[j]) == graph.type_of(out)
                        && !callers(r)
                        && !graph.outputs().iter().any(|&o| mine(o))
                        && !others
                        && (j == position || root[node.inputs[position]] != r)
                        && !(0..n).any(|v| mine(v) && readers[v].iter().any(|&u| u > t));

                    if free {
                        root[out] = r;
                        break;
                    }
                }
            }

            let neural_engine = matches!(&node.primitive, Primitive::Fusion { name, .. } if name.starts_with(NEURAL_ENGINE));

            let step = !neural_engine
                && !in_place(node)
                && !placed[node.output]
                && !updates_operand(&node.primitive)
                && !matches!(
                    node.primitive,
                    Primitive::CustomCall { .. }
                        | Primitive::Reshape { .. }
                        | Primitive::HostWait
                        | Primitive::DeviceWait
                        | Primitive::FusionOutput { .. }
                );

            let donated = graph.outputs().iter().enumerate().any(|(k, &o)| {
                o == node.output
                    && (options
                        .donate
                        .iter()
                        .any(|&i| graph.type_of(graph.inputs()[i]) == graph.type_of(o))
                        || options.donate_into.iter().any(|&(_, j)| j == k))
            });

            if step && live[node.output] && !donated {
                for &u in &node.inputs {
                    let r = root[u];
                    let mine = |v: Var| root[v] == r;

                    let free = graph.type_of(u) == graph.type_of(node.output)
                        && !callers(r)
                        && !graph.outputs().iter().any(|&o| mine(o))
                        && !(0..n).any(|v| mine(v) && readers[v].iter().any(|&w| w > t))
                        && reads_in_place(graph, node, node.output, r, &root);

                    if free {
                        root[node.output] = r;
                        break;
                    }
                }
            }

            if in_place(node) {
                for &v in &node.inputs {
                    let target = root[v];
                    let is_through_reshape = target != v
                        && matches!(node.primitive, Primitive::Concatenate { dimension: 0, .. })
                        && producer[v].is_some_and(is_reshape);

                    assert!(
                        root[v] == v || is_through_reshape,
                        "an in-place concatenate's operand in its own memory"
                    );

                    root[target] = root[node.output];
                    root[v] = root[node.output];
                    written_at[target] = placements[target].as_ref().map(|(_, at)| at.clone());

                    if target != v {
                        let mut cur = v;

                        while let Some(p) = producer[cur]
                            && is_reshape(p)
                        {
                            root[cur] = root[node.output];
                            cur = p.inputs[0];
                        }
                    }
                }
            }

            if let Primitive::Slice { view: true, .. } = node.primitive {
                let x = node.inputs[0];
                assert!(view[x].is_none(), "a view of a view");
                root[node.output] = root[x];
                view[node.output] = placements[node.output].as_ref().map(|(_, at)| at.clone());
            }
        }

        let is_view = |v: Var| view[v].is_some();
        let is_fusion_output = |p: &Primitive| matches!(p, Primitive::FusionOutput { .. });

        let nodes: Vec<_> = graph
            .nodes()
            .iter()
            .filter(|node| {
                live[node.output]
                    && !is_reshape(node)
                    && !is_view(node.output)
                    && !is_fusion_output(&node.primitive)
                    && !in_place(node)
            })
            .collect();

        let owned = options.parameters.as_ref();
        let mut buffer: Vec<Option<Buffer>> = vec![None; n];

        for (i, &v) in graph.inputs().iter().enumerate() {
            buffer[v] = Some(match options.scalars.contains(&i) {
                true => Buffer::Scalar(i),
                false => Buffer::Input(i),
            });
        }

        let arguments = (0..graph.inputs().len())
            .map(|i| owned.is_some_and(|p| !p[i]) && !options.scalars.contains(&i))
            .collect();

        let mut copies = Vec::new();

        if owned.is_none() {
            for (k, &v) in graph.outputs().iter().enumerate() {
                match buffer[root[v]] {
                    None => buffer[root[v]] = Some(Buffer::Output(k)),
                    Some(_) => copies.push((k, v)),
                }
            }
        }

        let mut first = vec![usize::MAX; n];
        let mut last = vec![0; n];

        for (t, node) in nodes.iter().enumerate() {
            first[root[node.output]] = first[root[node.output]].min(t);
            last[root[node.output]] = t;

            for v in reads(node) {
                last[root[v]] = t;
            }
        }

        for &(_, v) in &copies {
            last[root[v]] = nodes.len();
        }

        let mut extra: Vec<Vec<(usize, Var)>> = vec![Vec::new(); n];

        for node in graph.nodes().iter().filter(|n| live[n.output]) {
            if let Primitive::FusionOutput { index, .. } = node.primitive {
                let fusion = node.inputs[0];
                let r = root[node.output];
                first[r] = first[r].min(first[root[fusion]]);
                last[r] = last[r].max(first[r]);
                extra[fusion].push((index, node.output));
            }
        }

        if owned.is_some() {
            for &v in graph.outputs() {
                last[root[v]] = nodes.len();
            }
        }

        let mut aliases = vec![None; graph.outputs().len()];
        let paired = |i: usize| options.donate_into.iter().any(|&(j, _)| j == i);
        let mut donors: Vec<usize> = options.donate.clone();
        donors.extend(options.donate_into.iter().map(|&(i, _)| i));

        for (k, &v) in graph.outputs().iter().enumerate() {
            let unplaced = match owned {
                None => buffer[v] == Some(Buffer::Output(k)),
                Some(_) => buffer[v].is_none(),
            };

            if v != root[v] || !unplaced {
                continue;
            }

            let fits = |&i: &usize| {
                let u = graph.inputs()[i];
                let writer = nodes[first[v]];
                let read_by_writer = writer.inputs.iter().any(|&w| root[w] == u);

                let block_read_later = options.blocks.iter().any(|(b, members)| {
                    let b = graph.inputs()[*b];
                    members.contains(&i) && !readers[b].is_empty() && last[root[b]] >= first[v]
                });

                let read_later = last[u] > first[v]
                    || block_read_later
                    || (read_by_writer && !reads_in_place(graph, writer, v, u, &root));

                let is_output = graph.outputs().iter().any(|&o| root[o] == u);
                let its = !paired(i) || options.donate_into.contains(&(i, k));
                ty(u) == ty(v) && !read_later && !is_output && its
            };

            if let Some(pos) = donors.iter().position(fits) {
                let i = donors.remove(pos);
                buffer[v] = Some(Buffer::Input(i));
                aliases[k] = Some(i);
            }
        }

        enum Region {
            Value(Var),
            Scratch(usize),
        }

        let align = |v: Var| match options.layout {
            Some(l) => (l.align)(graph.type_of(v)).max(ALIGNMENT),
            None => ALIGNMENT,
        };

        let mut regions: Vec<(usize, usize, usize, Region)> = (0..n)
            .filter(|&r| root[r] == r && buffer[r].is_none() && first[r] != usize::MAX)
            .map(|r| (bytes(r), first[r], last[r], Region::Value(r)))
            .collect();

        if let Some(scratch) = options.scratch {
            for (t, node) in nodes.iter().enumerate() {
                let types: Vec<&TensorType> =
                    node.inputs.iter().map(|&v| graph.type_of(v)).collect();

                let size = scratch(&node.primitive, &types, graph.type_of(node.output));

                if size > 0 {
                    regions.push((size, t, t, Region::Scratch(t)));
                }
            }
        }

        // Largest first, at the lowest aligned offset not overlapping live ranges.
        regions.sort_by_key(|&(size, ..)| Reverse(size));
        let mut placed: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut scratch_at = vec![None; nodes.len()];
        let mut workspace_bytes = 0;
        let mut workspace_alignment = ALIGNMENT;

        for (size, from, to, region) in regions {
            let alignment = match region {
                Region::Value(r) => align(r),
                Region::Scratch(_) => ALIGNMENT,
            };

            workspace_alignment = lcm(workspace_alignment, alignment);

            let mut taken: Vec<(usize, usize)> = placed
                .iter()
                .filter(|&&(_, _, f, l)| f <= to && from <= l)
                .map(|&(offset, size, _, _)| (offset, size))
                .collect();

            taken.sort();
            let mut offset = 0;

            for (start, len) in taken {
                if offset + size <= start {
                    break;
                }

                offset = offset.max((start + len).next_multiple_of(alignment));
            }

            placed.push((offset, size, from, to));

            match region {
                Region::Value(r) => buffer[r] = Some(Buffer::Workspace(offset)),
                Region::Scratch(t) => scratch_at[t] = Some((offset, size)),
            }

            workspace_bytes = workspace_bytes.max(offset + size);
        }

        let slot = |v: Var| {
            (
                buffer[root[v]].expect("every live value has a buffer"),
                ty(v),
            )
        };

        let inputs_at = graph
            .inputs()
            .iter()
            .map(|&v| buffer[v].expect("every input has a buffer"))
            .collect();

        let outputs_at = graph
            .outputs()
            .iter()
            .enumerate()
            .map(|(k, &v)| match owned {
                Some(_) => buffer[root[v]].expect("every output has a buffer"),
                None => Buffer::Output(k),
            })
            .collect();

        let mut steps: Vec<StepBase> = nodes
            .iter()
            .zip(scratch_at)
            .map(|(node, scratch)| StepBase {
                primitive: node.primitive.clone(),
                label: graph.label(node),
                inputs: node.inputs.iter().map(|&v| slot(v)).collect(),
                views: node.inputs.iter().map(|&v| view[v].clone()).collect(),
                output: slot(node.output),
                extra_outputs: {
                    let mut outputs = extra[node.output].clone();
                    outputs.sort_unstable();
                    outputs.into_iter().map(|(_, v)| slot(v)).collect()
                },
                output_views: {
                    let mut outputs = extra[node.output].clone();
                    outputs.sort_unstable();
                    std::iter::once(node.output)
                        .chain(outputs.into_iter().map(|(_, v)| v))
                        .map(|v| written_at[v].clone())
                        .collect()
                },
                scratch,
                scope: node.scope,
                sources: {
                    let mut sources = Vec::new();
                    sources_of(node, &mut sources);
                    sources
                },
                tuned: None,
                memo: Memo::default(),
            })
            .collect();

        for (k, v) in copies {
            steps.push(StepBase {
                primitive: Primitive::Reshape {
                    new_sizes: ty(v).shape,
                },
                label: "reshape",
                inputs: vec![slot(v)],
                views: vec![view[v].clone()],
                output: (Buffer::Output(k), ty(v)),
                extra_outputs: Vec::new(),
                output_views: vec![None],
                scratch: None,
                scope: &[],
                sources: Vec::new(),
                tuned: None,
                memo: Memo::default(),
            });
        }

        DevicePlan {
            base: PlanBase {
                inputs: graph.inputs().iter().map(|&v| ty(v)).collect(),
                outputs: graph.outputs().iter().map(|&v| ty(v)).collect(),
                aliases,
                inputs_at,
                arguments,
                outputs_at,
                workspace_bytes,
                workspace_alignment,
                packed: Vec::new(),
                interleaved: Vec::new(),
            },
            steps: steps.into_iter().map(CpuStep::new).collect(),
            replay: Default::default(),
            staging: Default::default(),
        }
    }
}

impl StagedPlan {
    pub(crate) fn new(
        inputs: Vec<TensorType>,
        outputs: Vec<TensorType>,
        staged: Staged,
        (workspace_bytes, workspace_alignment): (usize, usize),
        packed: Vec<(Vec<usize>, usize)>,
        interleaved: Vec<Vec<usize>>,
    ) -> Self {
        StagedPlan {
            base: PlanBase {
                aliases: vec![None; outputs.len()],
                inputs,
                outputs,
                inputs_at: Vec::new(),
                arguments: Vec::new(),
                outputs_at: Vec::new(),
                workspace_bytes,
                workspace_alignment,
                packed,
                interleaved,
            },
            staged,
            staging: Default::default(),
        }
    }
}

fn updates_operand(p: &Primitive) -> bool {
    match p {
        Primitive::DynamicUpdateSlice | Primitive::ScatterAdd { .. } => true,
        Primitive::Fusion { name, .. } => name.starts_with(UPDATES),
        _ => false,
    }
}

fn reads_in_place(graph: &Graph, node: &Node, out: Var, r: Var, root: &[Var]) -> bool {
    use Primitive::*;

    let elementwise = |p: &Primitive| {
        matches!(
            p,
            Add | Sub
                | Mul
                | Div
                | Max
                | Eq
                | Lt
                | Neg
                | Exp
                | Log
                | Sqrt
                | Tanh
                | Logistic
                | Cast { .. }
                | Select
        )
    };

    match &node.primitive {
        p if updates_operand(p) => node.inputs[1..].iter().all(|&v| root[v] != r),
        Fusion { name, body, .. } => {
            let k = graph.nodes().iter().find_map(|n| match n.primitive {
                FusionOutput { index, .. } if n.output == out && n.inputs[0] == node.output => {
                    Some(index)
                }
                _ => None,
            });

            let written = body.outputs()[k.unwrap_or(0)];
            let segmented = name == crate::codegen::fusion::HORIZONTAL
                || body
                    .outputs()
                    .iter()
                    .any(|&o| body.type_of(o).numel() != body.type_of(written).numel());

            // An update making `out` leaves untouched elements alone.
            let updates = |n: &Node, v: Var| {
                matches!(n.primitive, DynamicUpdateSlice)
                    && n.output == written
                    && n.inputs[0] == v
                    && !n.inputs[1..].contains(&v)
            };

            node.inputs
                .iter()
                .zip(body.inputs())
                .filter(|&(&v, _)| root[v] == r)
                .all(|(_, &b)| {
                    let (mut stack, mut seen) = (vec![b], vec![false; body.types.len()]);

                    while let Some(v) = stack.pop() {
                        for n in body.nodes().iter().filter(|n| n.inputs.contains(&v)) {
                            if updates(n, v) {
                                continue;
                            }

                            if !elementwise(&n.primitive) {
                                return false;
                            }

                            if !std::mem::replace(&mut seen[n.output], true) {
                                stack.push(n.output);
                            }
                        }
                    }

                    // Horizontal segments run on separate blocks, so an input read by
                    // another output cannot share `written`'s buffer.
                    !(segmented
                        && body
                            .outputs()
                            .iter()
                            .any(|&o| o != written && (o == b || seen[o])))
                })
        }
        CustomCall { mutated, .. } => {
            let k = graph.nodes().iter().find_map(|n| match n.primitive {
                FusionOutput { index, .. } if n.output == out && n.inputs[0] == node.output => {
                    Some(index)
                }
                _ => None,
            });

            let position = mutated[k.unwrap_or(0)];

            node.inputs
                .iter()
                .enumerate()
                .all(|(j, &v)| (root[v] == r) == (j == position))
        }
        p => elementwise(p),
    }
}

fn sources_of(node: &Node, sources: &mut Vec<(&'static str, u32)>) {
    for &s in node.sources {
        if !sources.contains(&s) {
            sources.push(s);
        }
    }

    if let Primitive::Fusion { body, .. } = &node.primitive {
        for n in body.nodes() {
            sources_of(n, sources);
        }
    }
}
