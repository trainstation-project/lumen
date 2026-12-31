mod cpu;
mod cuda;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
mod tpu;
mod triton;

use crate::graph::{FUSION_SEPARATOR, Graph, Node, Primitive, Var, intern};
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::elementwise;
use crate::graph_compiler::passes::CompilerPass;

pub(crate) type Joins = fn(&Graph, usize) -> bool;

fn plain(graph: &Graph, dot: &Node) -> bool {
    let Primitive::DotGeneral {
        lhs_contracting,
        rhs_contracting,
        lhs_batch,
        ..
    } = &dot.primitive
    else {
        return false;
    };

    let (lhs, rhs) = (graph.type_of(dot.inputs[0]), graph.type_of(dot.inputs[1]));

    lhs_batch.is_empty()
        && lhs.shape.len() >= 2
        && *lhs_contracting == [lhs.shape.len() - 1]
        && rhs.shape.len() == 2
        && rhs_contracting.len() == 1
}

/// Prepends size-1 dims directly onto plain dots read only by a unit-prepending reshape (so `dot_rows` can join through a residual add).
pub(crate) fn unit_results(graph: &Graph) -> Graph {
    let nodes = graph.nodes();
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        node.inputs.iter().for_each(|&v| readers[v].push(i));
    }

    let prepended = |d: &Node| -> Option<usize> {
        let [r] = readers[d.output][..] else {
            return None;
        };

        let to = &graph.type_of(nodes[r].output).shape;
        let from = &graph.type_of(d.output).shape;
        let extra = to.len().checked_sub(from.len()).filter(|&e| e > 0)?;

        (matches!(nodes[r].primitive, Primitive::Reshape { .. })
            && plain(graph, d)
            && !graph.outputs().contains(&d.output)
            && to[..extra].iter().all(|&s| s == 1)
            && to[extra..] == from[..])
            .then_some(extra)
    };

    if !nodes.iter().any(|n| prepended(n).is_some()) {
        return graph.clone();
    }

    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![usize::MAX; graph.types.len()];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    let made = |v: Var| nodes.iter().find(|n| n.output == v);

    for node in nodes {
        out.set_origin(node);
        let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();

        if matches!(node.primitive, Primitive::Reshape { .. })
            && made(node.inputs[0]).is_some_and(|d| prepended(d).is_some())
        {
            map[node.output] = inputs[0];
            continue;
        }

        let (primitive, inputs) = match (prepended(node), &node.primitive) {
            (
                Some(extra),
                Primitive::DotGeneral {
                    lhs_contracting,
                    rhs_contracting,
                    lhs_batch,
                    rhs_batch,
                    accum_dtype,
                    output_dtype,
                },
            ) => {
                let lhs = &graph.type_of(node.inputs[0]).shape;
                let mut shape = vec![1; extra];
                shape.extend(lhs);

                // A reshaped lhs is reshaped once, from its operand.
                let from = match made(node.inputs[0]) {
                    Some(r) if matches!(r.primitive, Primitive::Reshape { .. }) => map[r.inputs[0]],
                    _ => inputs[0],
                };

                let reshaped = out
                    .apply(Primitive::Reshape { new_sizes: shape }, &[from])
                    .expect("the lhs with size-1 dims");

                let dot = Primitive::DotGeneral {
                    lhs_contracting: lhs_contracting.iter().map(|&d| d + extra).collect(),
                    rhs_contracting: rhs_contracting.clone(),
                    lhs_batch: lhs_batch.clone(),
                    rhs_batch: rhs_batch.clone(),
                    accum_dtype: *accum_dtype,
                    output_dtype: *output_dtype,
                };

                (dot, vec![reshaped, inputs[1]])
            }
            (_, p) => (p.clone(), inputs),
        };

        map[node.output] = out.apply(primitive, &inputs).expect("a node of the graph");
        out.set_label(map[node.output], node.label);
    }

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).expect("values of the graph");
    out
}

type Joined = (usize, Option<usize>, usize);

fn joined(
    graph: &Graph,
    producer: &[Option<usize>],
    (r, row): (usize, &Node),
    joins: Joins,
    through: bool,
) -> Option<Joined> {
    let Primitive::Fusion { name, body, .. } = &row.primitive else {
        return None;
    };

    if name != crate::codegen::fusion::ROW {
        return None;
    }

    let nodes = graph.nodes();

    let readers = |v: Var| {
        nodes
            .iter()
            .enumerate()
            .filter(move |(_, n)| n.inputs.contains(&v))
    };

    let only =
        |v: Var, by: usize| readers(v).all(|(k, _)| k == by) && !graph.outputs().contains(&v);

    row.inputs.iter().enumerate().find_map(|(at, &v)| {
        if !joins(body, at) {
            return None;
        }

        let k = producer[v]?;

        if plain(graph, &nodes[k]) && only(v, r) {
            return Some((k, None, at));
        }

        let e = &nodes[k];
        let fed = |&u: &Var| producer[u].is_some_and(|d| plain(graph, &nodes[d]) && only(u, k));
        let dot = e.inputs.iter().find(|u| fed(u))?;
        let later = readers(v).all(|(k, _)| k >= r);
        let same = graph.type_of(*dot).shape == graph.type_of(v).shape;

        (through && elementwise(&e.primitive) && later && same)
            .then(|| (producer[*dot].expect("a dot"), Some(k), at))
    })
}

fn reads(graph: &Graph, (d, link, at): Joined, row: &Node) -> Vec<Var> {
    let nodes = graph.nodes();
    let dot = &nodes[d];

    let linked = link
        .into_iter()
        .flat_map(|e| nodes[e].inputs.iter().copied().filter(|&u| u != dot.output));

    [dot.inputs[0], dot.inputs[1]]
        .into_iter()
        .chain(linked)
        .chain(
            row.inputs
                .iter()
                .enumerate()
                .filter(|&(k, _)| k != at)
                .map(|(_, &v)| v),
        )
        .collect()
}

fn kept(graph: &Graph, link: Option<usize>, row: &Node) -> Option<Var> {
    let v = graph.nodes()[link?].output;

    let outside = graph
        .nodes()
        .iter()
        .any(|n| n.inputs.contains(&v) && !std::ptr::eq(n, row));

    (outside || graph.outputs().contains(&v)).then_some(v)
}

fn product(out: &mut Graph, graph: &Graph, (d, link, _): Joined, inputs: &[Var]) -> (Var, usize) {
    let nodes = graph.nodes();
    let dot = &nodes[d];

    let mut product = out
        .apply(dot.primitive.clone(), &inputs[..2])
        .expect("the dot");

    let mut next = 2;

    if let Some(e) = link {
        let operands: Vec<Var> = nodes[e]
            .inputs
            .iter()
            .map(|&u| match u == dot.output {
                true => product,
                false => {
                    next += 1;
                    inputs[next - 1]
                }
            })
            .collect();

        product = out
            .apply(nodes[e].primitive.clone(), &operands)
            .expect("the linking op");
    }

    (product, next)
}

fn body(graph: &Graph, (d, link, at): Joined, row: &Node) -> Graph {
    let Primitive::Fusion { body: rows, .. } = &row.primitive else {
        unreachable!("a row fusion")
    };

    let mut out = Graph::new();
    let read = reads(graph, (d, link, at), row);

    let inputs: Vec<Var> = read
        .iter()
        .map(|&v| out.input(graph.type_of(v).clone()))
        .collect();

    let (product, next) = product(&mut out, graph, (d, link, at), &inputs);
    let linked = product;
    let others: Vec<Var> = inputs[next..].to_vec();
    let mut map: Vec<Var> = vec![usize::MAX; rows.types.len()];
    let mut others = others.into_iter();

    for (k, &v) in rows.inputs().iter().enumerate() {
        map[v] = match k == at {
            true => product,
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
        .chain(kept(graph, link, row).map(|_| linked))
        .collect();

    out.set_outputs(&outputs).expect("the row's values");
    out
}

pub(crate) fn dot_rows(
    graph: &Graph,
    joins: Joins,
    fits: fn(&Graph) -> bool,
    through: bool,
) -> Graph {
    let nodes = graph.nodes();
    let mut producer: Vec<Option<usize>> = vec![None; graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        producer[node.output] = Some(i);
    }

    let mut dot_of: Vec<Option<Joined>> = vec![None; nodes.len()];
    let mut taken = vec![false; nodes.len()];

    for (r, row) in nodes.iter().enumerate() {
        if let Some((d, link, at)) = joined(graph, &producer, (r, row), joins, through)
            && !taken[d]
            && link.is_none_or(|e| !taken[e])
            && fits(&body(graph, (d, link, at), row))
        {
            taken[d] = true;
            link.into_iter().for_each(|e| taken[e] = true);
            dot_of[r] = Some((d, link, at));
        }
    }

    if dot_of.iter().all(Option::is_none) {
        return graph.clone();
    }

    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![usize::MAX; graph.types.len()];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    for (i, node) in nodes.iter().enumerate() {
        if taken[i] {
            continue;
        }

        out.set_origin(node);

        if let Some(pair @ (d, link, _)) = dot_of[i] {
            let read: Vec<Var> = reads(graph, pair, node).iter().map(|&v| map[v]).collect();

            let label = std::iter::once(&nodes[d])
                .chain(link.map(|e| &nodes[e]))
                .chain([node])
                .map(|n| graph.label(n))
                .collect::<Vec<_>>()
                .join(FUSION_SEPARATOR);

            let fused = Primitive::Fusion {
                name: crate::codegen::fusion::DOT_ROW.into(),
                label: intern(label),
                body: body(graph, pair, node),
            };

            let value = out.apply(fused, &read).expect("a fusion typed as its row");
            map[node.output] = value;

            if let Some(v) = kept(graph, link, node) {
                let Primitive::Fusion { body: rows, .. } = &node.primitive else {
                    unreachable!("a row fusion")
                };

                let ty = graph.type_of(v).clone();
                let index = rows.outputs().len();

                map[v] = out
                    .apply(Primitive::FusionOutput { index, ty }, &[value])
                    .expect("the linking op's value");
            }

            continue;
        }

        let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();

        map[node.output] = out
            .apply(node.primitive.clone(), &inputs)
            .expect("a node of the graph");

        out.set_label(map[node.output], node.label);
    }

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).expect("values of the graph");
    out
}

/// Merges a `DOT_GENERAL` fusion (or plain `DotGeneral`) into a downstream `ROW` fusion.
pub(crate) fn merge_fusions(
    graph: &Graph,
    max_inputs: usize,
    accepts: impl Fn(&Graph) -> bool,
    rename: impl Fn(&Graph, &str) -> String,
) -> Graph {
    let nodes = graph.nodes();
    let mut producer: Vec<Option<usize>> = vec![None; graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        producer[node.output] = Some(i);
    }

    let is_row = |node: &Node| {
        matches!(
            &node.primitive,
            Primitive::Fusion { body, .. }
                if !crate::codegen::kinds::row_reductions(body).is_empty()
                    && crate::codegen::kinds::gemm_dot(body).is_none()
        )
    };

    let is_dot = |node: &Node| match &node.primitive {
        Primitive::DotGeneral { .. } => true,
        Primitive::Fusion { body, .. } => {
            crate::codegen::kinds::gemm_dot(body).is_some()
                && crate::codegen::kinds::row_reductions(body).is_empty()
        }
        _ => false,
    };

    let outputs_of = |p: usize| -> Vec<(usize, Var)> {
        let mut outs = vec![(0, nodes[p].output)];

        for (i, n) in nodes.iter().enumerate() {
            if let Primitive::FusionOutput { index, .. } = n.primitive
                && n.inputs[0] == nodes[p].output
            {
                outs.push((index, nodes[i].output));
            }
        }

        outs.sort_by_key(|&(idx, _)| idx);
        outs
    };

    type Merged = (usize, Vec<Var>, Graph, Vec<(usize, Var)>);
    let mut merge_of: Vec<Option<Merged>> = vec![None; nodes.len()];
    let mut taken = vec![false; nodes.len()];
    let mut fo_taken = vec![false; nodes.len()];

    for (f, row) in nodes.iter().enumerate() {
        if !is_row(row) {
            continue;
        }

        let Primitive::Fusion { body: row_body, .. } = &row.primitive else {
            unreachable!("a row fusion")
        };

        for &u in &row.inputs {
            let Some(src) = producer[u] else {
                continue;
            };

            let p = match nodes[src].primitive {
                Primitive::FusionOutput { .. } => match producer[nodes[src].inputs[0]] {
                    Some(owner) => owner,
                    None => continue,
                },
                _ => src,
            };

            if p >= f || taken[p] || !is_dot(&nodes[p]) {
                continue;
            }

            let p_outs = outputs_of(p);
            let p_out_vars: Vec<Var> = p_outs.iter().map(|&(_, v)| v).collect();

            // Every value the dot writes must be read only at or after the row fusion.
            let safe = p_out_vars.iter().all(|&w| {
                nodes
                    .iter()
                    .enumerate()
                    .filter(|(i, n)| {
                        *i != p
                            && !matches!(n.primitive, Primitive::FusionOutput { .. })
                            && n.inputs.contains(&w)
                    })
                    .all(|(i, _)| i >= f)
            });

            if !safe {
                continue;
            }

            let p_reads: &[Var] = &nodes[p].inputs;
            let mut merged_reads: Vec<Var> = p_reads.to_vec();

            for &r in &row.inputs {
                if !p_out_vars.contains(&r) && !merged_reads.contains(&r) {
                    merged_reads.push(r);
                }
            }

            if merged_reads.len() > max_inputs {
                continue;
            }

            let kept: Vec<(usize, Var)> = p_outs
                .iter()
                .copied()
                .filter(|&(_, w)| {
                    graph.outputs().contains(&w)
                        || nodes.iter().enumerate().any(|(i, n)| {
                            i != f
                                && !matches!(n.primitive, Primitive::FusionOutput { .. })
                                && n.inputs.contains(&w)
                        })
                })
                .collect();

            let mut merged = Graph::new();
            let mut read_map = std::collections::HashMap::new();

            for &r in &merged_reads {
                read_map.insert(r, merged.input(graph.type_of(r).clone()));
            }

            let p_body_outs: Vec<Var> = match &nodes[p].primitive {
                Primitive::Fusion { body: pb, .. } => {
                    let mut pmap: Vec<Var> = vec![usize::MAX; pb.types.len()];

                    for (&bv, &gv) in pb.inputs().iter().zip(p_reads) {
                        pmap[bv] = read_map[&gv];
                    }

                    for n in pb.nodes() {
                        merged.set_origin(n);
                        let ins: Vec<Var> = n.inputs.iter().map(|&v| pmap[v]).collect();
                        pmap[n.output] = merged
                            .apply(n.primitive.clone(), &ins)
                            .expect("a node of the dot fusion");
                        merged.set_label(pmap[n.output], n.label);
                    }

                    pb.outputs().iter().map(|&v| pmap[v]).collect()
                }
                dot => {
                    merged.set_origin(&nodes[p]);
                    let ins: Vec<Var> = p_reads.iter().map(|&v| read_map[&v]).collect();
                    let out = merged
                        .apply(dot.clone(), &ins)
                        .expect("a dot node of the fusion");
                    merged.set_label(out, nodes[p].label);
                    vec![out]
                }
            };

            let mut rmap: Vec<Var> = vec![usize::MAX; row_body.types.len()];

            for (&bv, &gv) in row_body.inputs().iter().zip(&row.inputs) {
                rmap[bv] = match p_outs.iter().position(|&(_, w)| w == gv) {
                    Some(pos) => p_body_outs[pos],
                    None => read_map[&gv],
                };
            }

            for n in row_body.nodes() {
                merged.set_origin(n);
                let ins: Vec<Var> = n.inputs.iter().map(|&v| rmap[v]).collect();
                rmap[n.output] = merged
                    .apply(n.primitive.clone(), &ins)
                    .expect("a node of the row fusion");
                merged.set_label(rmap[n.output], n.label);
            }

            let mut final_outs: Vec<Var> = row_body.outputs().iter().map(|&v| rmap[v]).collect();
            let mut remapped = Vec::new();

            for (pos, w) in kept {
                let new_index = final_outs.len();
                let body_v = p_outs
                    .iter()
                    .position(|&(idx, _)| idx == pos)
                    .expect("producer output index");
                final_outs.push(p_body_outs[body_v]);
                remapped.push((new_index, w));
            }

            merged
                .set_outputs(&final_outs)
                .expect("merged dot_row outputs");

            if !accepts(&merged) {
                continue;
            }

            taken[p] = true;

            for (i, n) in nodes.iter().enumerate() {
                if let Primitive::FusionOutput { .. } = n.primitive
                    && n.inputs[0] == nodes[p].output
                {
                    fo_taken[i] = true;
                }
            }

            merge_of[f] = Some((p, merged_reads, merged, remapped));
            break;
        }
    }

    if merge_of.iter().all(Option::is_none) {
        return graph.clone();
    }

    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![usize::MAX; graph.types.len()];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    let mut ready = vec![false; graph.types.len()];
    graph.inputs().iter().for_each(|&v| ready[v] = true);
    let mut waiting: Vec<usize> = Vec::new();

    for i in 0..nodes.len() {
        if taken[i] || fo_taken[i] {
            continue;
        }

        waiting.push(i);

        while let Some(k) = waiting.iter().position(|&w| {
            let reads: &[Var] = match &merge_of[w] {
                Some((_, mr, _, _)) => mr,
                None => &nodes[w].inputs,
            };

            reads.iter().all(|&v| ready[v])
        }) {
            let w = waiting.remove(k);
            let node = &nodes[w];

            if let Some((p, mr, merged, remapped)) = merge_of[w].take() {
                let Primitive::Fusion { name: row_name, .. } = &node.primitive else {
                    unreachable!("a row fusion")
                };

                let name = rename(&merged, row_name);

                let label = format!(
                    "{}{}{}",
                    graph.label(&nodes[p]),
                    FUSION_SEPARATOR,
                    graph.label(node)
                );

                out.set_origin(&nodes[p]);
                let ins: Vec<Var> = mr.iter().map(|&v| map[v]).collect();

                let fused = out
                    .apply(
                        Primitive::Fusion {
                            name,
                            label: intern(label),
                            body: merged,
                        },
                        &ins,
                    )
                    .expect("a merged dot_row fusion");

                map[node.output] = fused;
                ready[node.output] = true;

                for (index, orig_v) in remapped {
                    let ty = graph.type_of(orig_v).clone();

                    map[orig_v] = out
                        .apply(Primitive::FusionOutput { index, ty }, &[fused])
                        .expect("a kept dot output");

                    ready[orig_v] = true;
                }
            } else {
                out.set_origin(node);
                let ins: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();

                map[node.output] = out
                    .apply(node.primitive.clone(), &ins)
                    .expect("a node of the graph");

                out.set_label(map[node.output], node.label);
                ready[node.output] = true;
            }
        }
    }

    assert!(
        waiting.is_empty(),
        "every step reads values computed before it"
    );

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).expect("values of the graph");
    out
}

pub(crate) trait FullRows: Sized {
    fn full(_: &crate::graph::Graph, _: usize) -> bool {
        false
    }

    fn apply(_: &mut DeviceModule<'_, Self>) -> Result<(), String> {
        Ok(())
    }
}

/// Splits the final elementwise op out of an `ELEMENTWISE` fusion when it links a plain dot to a `ROW` fusion.
fn split_links(graph: &Graph, joins: Joins) -> Graph {
    let nodes = graph.nodes();
    let mut producer: Vec<Option<usize>> = vec![None; graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        producer[node.output] = Some(i);
    }

    let only = |v: Var, by: usize| {
        !graph.outputs().contains(&v)
            && nodes
                .iter()
                .enumerate()
                .all(|(k, n)| k == by || !n.inputs.contains(&v))
    };

    let split_of = |k: usize| -> bool {
        let node = &nodes[k];

        let Primitive::Fusion { name, body, .. } = &node.primitive else {
            return false;
        };

        if name != crate::codegen::fusion::ELEMENTWISE
            || body.outputs().len() != 1
            || body.nodes().len() < 2
        {
            return false;
        }

        let v = node.output;

        let feeds_row = nodes.iter().any(|n| match &n.primitive {
            Primitive::Fusion {
                name,
                body: row_body,
                ..
            } if name == crate::codegen::fusion::ROW => n
                .inputs
                .iter()
                .enumerate()
                .any(|(at, &u)| u == v && joins(row_body, at)),
            _ => false,
        });

        if !feeds_row {
            return false;
        }

        let last = body.nodes().len() - 1;
        let root = &body.nodes()[last];

        if !elementwise(&root.primitive) || root.output != body.outputs()[0] {
            return false;
        }

        let prefix = &body.nodes()[..last];

        root.inputs.iter().any(|&rv| {
            let Some(pos) = body.inputs().iter().position(|&iv| iv == rv) else {
                return false;
            };

            let gv = node.inputs[pos];

            let Some(d) = producer[gv] else {
                return false;
            };

            let used_in_prefix = prefix.iter().any(|n| n.inputs.contains(&rv));
            let same_shape = graph.type_of(gv).shape == graph.type_of(v).shape;
            plain(graph, &nodes[d]) && only(gv, k) && !used_in_prefix && same_shape
        })
    };

    let splits: Vec<bool> = (0..nodes.len()).map(split_of).collect();

    if !splits.contains(&true) {
        return graph.clone();
    }

    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![usize::MAX; graph.types.len()];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    for (i, node) in nodes.iter().enumerate() {
        if splits[i]
            && let Primitive::Fusion { body, .. } = &node.primitive
        {
            let last = body.nodes().len() - 1;
            let prefix = &body.nodes()[..last];
            let root = &body.nodes()[last];

            let mut bmap: Vec<Var> = vec![usize::MAX; body.types.len()];

            for (&bv, &gv) in body.inputs().iter().zip(&node.inputs) {
                bmap[bv] = map[gv];
            }

            let mut pre_reads: Vec<Var> = Vec::new();

            for p in prefix {
                for &v in &p.inputs {
                    if body.inputs().contains(&v) && !pre_reads.contains(&v) {
                        pre_reads.push(v);
                    }
                }
            }

            let mut pre_outs: Vec<Var> = Vec::new();

            for p in prefix {
                if root.inputs.contains(&p.output) && !pre_outs.contains(&p.output) {
                    pre_outs.push(p.output);
                }
            }

            let mut pb = Graph::new();
            let mut pmap: Vec<Var> = vec![usize::MAX; body.types.len()];

            for &v in &pre_reads {
                pmap[v] = pb.input(body.type_of(v).clone());
            }

            for p in prefix {
                pb.set_origin(p);
                let ins: Vec<Var> = p.inputs.iter().map(|&v| pmap[v]).collect();
                pmap[p.output] = pb.apply(p.primitive.clone(), &ins).expect("a prefix node");
                pb.set_label(pmap[p.output], p.label);
            }

            let pb_outs: Vec<Var> = pre_outs.iter().map(|&v| pmap[v]).collect();
            pb.set_outputs(&pb_outs).expect("prefix outputs");

            let label = prefix
                .iter()
                .map(|p| body.label(p))
                .collect::<Vec<_>>()
                .join(FUSION_SEPARATOR);

            let g_reads: Vec<Var> = pre_reads.iter().map(|&v| bmap[v]).collect();
            let fused = out
                .apply(
                    Primitive::Fusion {
                        name: crate::codegen::fusion::ELEMENTWISE.into(),
                        label: intern(label),
                        body: pb,
                    },
                    &g_reads,
                )
                .expect("a prefix fusion");

            for (idx, &ov) in pre_outs.iter().enumerate() {
                bmap[ov] = match idx {
                    0 => fused,
                    _ => out
                        .apply(
                            Primitive::FusionOutput {
                                index: idx,
                                ty: body.type_of(ov).clone(),
                            },
                            &[fused],
                        )
                        .expect("a prefix output"),
                };
            }

            out.set_origin(root);
            let root_ins: Vec<Var> = root.inputs.iter().map(|&v| bmap[v]).collect();
            map[node.output] = out
                .apply(root.primitive.clone(), &root_ins)
                .expect("a linking op");
            out.set_label(map[node.output], root.label);
            continue;
        }

        out.set_origin(node);
        let ins: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();
        map[node.output] = out
            .apply(node.primitive.clone(), &ins)
            .expect("a node of the graph");
        out.set_label(map[node.output], node.label);
    }

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).expect("values of the graph");
    out
}

pub(crate) fn apply<D: FullRows>(m: &mut DeviceModule<'_, D>) -> Result<(), String> {
    if m.options.config.contraction_epilogues {
        let g = split_links(&unit_results(&m.graph), D::full);
        m.graph = dot_rows(&g, D::full, |_| true, true);
    }

    Ok(())
}

pub(crate) struct DotRows;

impl<D: FullRows> CompilerPass<DeviceModule<'_, D>> for DotRows {
    fn name(&self) -> &'static str {
        crate::graph_compiler::passes::names::DOT_ROWS
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        D::apply(m)
    }
}
