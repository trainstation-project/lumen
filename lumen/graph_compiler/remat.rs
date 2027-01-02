use crate::graph::{Graph, Node, Primitive, Var};
use crate::plan::CpuPlan;

fn recomputable(graph: &Graph, node: &Node) -> bool {
    let multi_output = graph.nodes().iter().any(|n| {
        matches!(n.primitive, Primitive::FusionOutput { .. }) && n.inputs[0] == node.output
    });

    !multi_output
        && !(node.primitive.is_collective()
            && !matches!(node.primitive, Primitive::AllGather { .. }))
        && !matches!(
            node.primitive,
            Primitive::CustomCall { .. }
                | Primitive::FusionOutput { .. }
                | Primitive::Reshape { .. }
        )
}

/// Recomputes node `i` (and up to `depth` producer levels) before its `k`th reader.
fn recompute(graph: &Graph, i: usize, k: usize, depth: usize) -> Graph {
    let v = graph.nodes[i].output;

    let at = (i + 1..graph.nodes.len())
        .filter(|&j| graph.nodes[j].inputs.contains(&v))
        .nth(k)
        .expect("a kth reader");

    let mut block = vec![i];
    let mut level = vec![i];

    // Never split a `DeviceWait` from its `AllGather`: re-gather both together.
    let wait_of_gather = |j: usize| -> Option<usize> {
        let node = &graph.nodes[j];
        if !matches!(node.primitive, Primitive::DeviceWait) {
            return None;
        }
        let u = *node.inputs.first()?;
        graph.nodes[..j]
            .iter()
            .position(|n| n.output == u && matches!(n.primitive, Primitive::AllGather { .. }))
    };

    if let Some(ag) = wait_of_gather(i) {
        block.push(ag);
        level.push(ag);
    }

    for _ in 0..depth {
        let mut next = Vec::new();

        for &j in &level {
            for &u in &graph.nodes[j].inputs {
                if let Some(p) = graph.nodes[..j].iter().position(|n| n.output == u)
                    && recomputable(graph, &graph.nodes[p])
                    && !block.contains(&p)
                {
                    block.push(p);
                    next.push(p);
                    if let Some(ag) = wait_of_gather(p)
                        && !block.contains(&ag)
                    {
                        block.push(ag);
                        next.push(ag);
                    }
                }
            }
        }

        level = next;
    }

    block.sort_unstable();
    let mut g = graph.clone();
    let mut copies = Vec::new();

    for (n, &j) in block.iter().enumerate() {
        let node = &graph.nodes[j];
        let copy = g.types.len();
        g.types.push(g.types[node.output].clone());

        let inputs = node
            .inputs
            .iter()
            .map(|u| {
                copies
                    .iter()
                    .find(|&&(o, _)| o == *u)
                    .map_or(*u, |&(_, c)| c)
            })
            .collect();

        g.nodes.insert(
            at + n,
            Node {
                primitive: node.primitive.clone(),
                inputs,
                output: copy,
                scope: node.scope,
                sources: node.sources,
                label: node.label,
                backward: node.backward,
            },
        );

        copies.push((node.output, copy));
    }

    let copy = copies
        .iter()
        .find(|&&(o, _)| o == v)
        .expect("the value's copy")
        .1;

    for later in &mut g.nodes[at + block.len()..] {
        for input in &mut later.inputs {
            if *input == v {
                *input = copy;
            }
        }
    }

    g
}

/// Estimated live bytes per node (reshapes alias their input; outputs stay live).
fn usage(graph: &Graph) -> Vec<usize> {
    let n = graph.nodes.len();
    let mut root: Vec<Var> = (0..graph.types.len()).collect();
    let mut first = vec![usize::MAX; graph.types.len()];
    let mut last = vec![0; graph.types.len()];

    for (t, node) in graph.nodes.iter().enumerate() {
        if matches!(
            node.primitive,
            Primitive::Reshape { .. } | Primitive::DeviceWait
        ) {
            root[node.output] = root[node.inputs[0]];
        }
        let r = match node.primitive {
            Primitive::FusionOutput { .. } => node.output,
            _ => root[node.output],
        };

        first[r] = first[r].min(t);

        for &u in &node.inputs {
            last[root[u]] = t;
        }
    }

    for &o in &graph.outputs {
        last[root[o]] = n;
    }

    let mut delta = vec![0i64; n + 2];

    for r in (0..graph.types.len()).filter(|&r| root[r] == r && first[r] != usize::MAX) {
        if last[r] < first[r] {
            continue;
        }

        let ty = graph.type_of(r);
        let bytes = (ty.numel() * ty.dtype.size_of()) as i64;
        delta[first[r]] += bytes;
        delta[last[r] + 1] -= bytes;
    }

    let mut live = 0;

    delta[..n]
        .iter()
        .map(|d| {
            live += d;
            live as usize
        })
        .collect()
}

pub(crate) fn rematerialize(
    graph: &Graph,
    limit: usize,
    plan: impl Fn(&Graph) -> CpuPlan,
) -> CpuPlan {
    const MIN_REMAT_BYTES: usize = 64 << 10;
    const MAX_DEPTH: usize = 2;
    const ROUNDS: usize = 4;
    let mut graph = graph.clone();
    let mut best = plan(&graph);
    let mut target = limit;
    let mut budget = graph.nodes.len();

    for _ in 0..ROUNDS {
        if best.workspace_bytes() <= limit {
            break;
        }

        let before = graph.nodes.len();

        while budget > 0 {
            let live = usage(&graph);

            let (peak_at, &peak) = live
                .iter()
                .enumerate()
                .max_by_key(|&(t, &b)| (b, std::cmp::Reverse(t)))
                .expect("a node");

            if peak <= target {
                break;
            }

            type Pick = ((usize, usize, std::cmp::Reverse<usize>), Graph);
            let mut pick: Option<Pick> = None;

            for (i, node) in graph.nodes[..peak_at].iter().enumerate() {
                let ty = graph.type_of(node.output);

                if ty.numel() * ty.dtype.size_of() < MIN_REMAT_BYTES
                    || graph.outputs.contains(&node.output)
                    || !recomputable(&graph, node)
                    || matches!(node.primitive, Primitive::AllGather { .. })
                {
                    continue;
                }

                let readers: Vec<usize> = (i + 1..graph.nodes.len())
                    .filter(|&j| graph.nodes[j].inputs.contains(&node.output))
                    .collect();

                if readers.contains(&peak_at) || readers.last().is_none_or(|&j| j < peak_at) {
                    continue;
                }

                let k = readers.iter().filter(|&&j| j < peak_at).count();
                let next_use = readers[k];

                for depth in 0..=MAX_DEPTH {
                    let candidate = recompute(&graph, i, k, depth);
                    let live = usage(&candidate);
                    // Break ties by farthest next reader (Belady's OPT: keeps soonest-needed layers pinned).
                    let score = (
                        *live.iter().max().expect("a node"),
                        live[peak_at],
                        std::cmp::Reverse(next_use),
                    );

                    if pick.as_ref().is_none_or(|(s, _)| score < *s) {
                        pick = Some((score, candidate));
                    }
                }
            }

            match pick {
                Some(((p, at, _), candidate)) if p < peak || at + MIN_REMAT_BYTES <= peak => {
                    graph = candidate;
                    budget -= 1;
                }
                _ => break,
            }
        }

        if graph.nodes.len() == before {
            break;
        }

        let measured = plan(&graph);

        if measured.workspace_bytes() >= best.workspace_bytes() {
            break;
        }

        // Retarget the model's peak by its gap to the measured workspace (alignment, scratch).
        let model = usage(&graph).into_iter().max().unwrap_or(0);
        target = limit.saturating_sub(measured.workspace_bytes().saturating_sub(model));
        best = measured;
    }

    best
}
