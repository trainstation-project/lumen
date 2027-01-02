use std::collections::{HashMap, HashSet};

use super::names::FSDP;
use crate::DType;
use crate::graph::{Graph, Node, Primitive, Reduction, Var};
use crate::graph_compiler::passes::{CompilerPass, Module};

type SeenPost = HashMap<(&'static str, Vec<Var>), Vec<(Primitive, Var)>>;

/// First bucket cap per key so early collectives launch sooner (matches PyTorch DDP's 1 MiB default).
pub(crate) const FIRST_BUCKET_BYTES: usize = 1 << 20;
/// Maximum combined payload per subsequent bucketed collective (matches PyTorch DDP's 25 MiB default).
pub(crate) const MAX_BUCKET_BYTES: usize = 25 << 20;

/// FSDP/DDP graph canonicalization:
/// 1. Deduplicates repeated `AllGather` unshard chains (TorchTitan's `deduplicate_fsdp_unshard_chains_pass`).
/// 2. Hoists narrowing `Cast`s before `AllGather` when every reader uses that lower dtype.
/// 3. Orders adjacent `AllReduce` runs by gradient readiness and buckets collectives
///    (`FIRST_BUCKET_BYTES` for the first bucket per key, `MAX_BUCKET_BYTES` thereafter).
pub(crate) struct Fsdp {
    pub(crate) first_bucket_bytes: usize,
    pub(crate) max_bucket_bytes: usize,
}

impl<M: Module> CompilerPass<M> for Fsdp {
    fn name(&self) -> &'static str {
        FSDP
    }

    fn apply(&mut self, m: &mut M) -> Result<(), String> {
        let has_collectives = m.graph().nodes().iter().any(|n| {
            matches!(
                n.primitive,
                Primitive::AllGather { .. }
                    | Primitive::ReduceScatter { .. }
                    | Primitive::AllReduce { .. }
            )
        });

        if !has_collectives {
            return Ok(());
        }

        if let Some(deduped) = deduplicate_unshard_chains(m.graph()) {
            *m.graph_mut() = deduped;
        }

        if let Some(reordered) = reorder_casts(m.graph()) {
            *m.graph_mut() = reordered;
        }

        if let Some(ordered) = order_all_reduces(m.graph()) {
            *m.graph_mut() = ordered;
        }

        if let Some(bucketed) =
            bucket_collectives(m.graph(), self.first_bucket_bytes, self.max_bucket_bytes)
        {
            *m.graph_mut() = bucketed;
        }

        Ok(())
    }
}

#[derive(Clone, PartialEq)]
enum BucketKind {
    AllGather(Vec<usize>),
    ReduceScatter(Reduction, Vec<usize>),
    AllReduce(Reduction, Vec<usize>),
}

#[derive(Clone, PartialEq)]
struct BucketKey {
    kind: BucketKind,
    dtype: DType,
}

impl BucketKey {
    fn of(node: &Node, graph: &Graph) -> Option<Self> {
        let ty = graph.type_of(node.output);

        if ty.numel() == 0 {
            return None;
        }

        let kind = match &node.primitive {
            Primitive::AllGather { ranks } if ranks.len() >= 2 => {
                BucketKind::AllGather(ranks.clone())
            }
            Primitive::ReduceScatter { op, ranks } if ranks.len() >= 2 => {
                BucketKind::ReduceScatter(*op, ranks.clone())
            }
            Primitive::AllReduce { op, ranks } if ranks.len() >= 2 => {
                BucketKind::AllReduce(*op, ranks.clone())
            }
            _ => return None,
        };

        Some(BucketKey {
            kind,
            dtype: ty.dtype,
        })
    }

    fn is_all_gather(&self) -> bool {
        matches!(self.kind, BucketKind::AllGather(_))
    }

    fn is_all_reduce(&self) -> bool {
        matches!(self.kind, BucketKind::AllReduce(_, _))
    }
}

struct BucketMember {
    node_idx: usize,
    wait_idx: usize,
    bytes: usize,
}

struct Bucket {
    key: BucketKey,
    cap: usize,
    members: Vec<BucketMember>,
    bytes: usize,
    prep: Vec<usize>,
    deferred: Vec<usize>,
    deferred_vals: HashSet<Var>,
}

fn is_bucket_transparent(primitive: &Primitive) -> bool {
    matches!(
        primitive,
        Primitive::DeviceWait
            | Primitive::Reshape { .. }
            | Primitive::Slice { .. }
            | Primitive::Transpose { .. }
            | Primitive::Cast { .. }
            | Primitive::Full { .. }
            | Primitive::DynamicUpdateSlice
    )
}

fn is_all_reduce_transparent(primitive: &Primitive) -> bool {
    is_bucket_transparent(primitive)
        || matches!(
            primitive,
            Primitive::BroadcastInDim { .. } | Primitive::Mul | Primitive::Div
        )
}

pub(crate) fn reorder_casts(graph: &Graph) -> Option<Graph> {
    let nodes = graph.nodes();
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        for &u in &node.inputs {
            readers[u].push(i);
        }
    }

    let is_output: HashSet<Var> = graph.outputs().iter().copied().collect();
    let mut hoist_ag: HashMap<usize, DType> = HashMap::new();
    let mut bypass_cast: HashSet<usize> = HashSet::new();
    let mut casts_after: HashMap<Var, Vec<(DType, usize)>> = HashMap::new();

    for (ag_idx, node) in nodes.iter().enumerate() {
        let Primitive::AllGather { ranks } = &node.primitive else {
            continue;
        };

        if ranks.len() < 2 || is_output.contains(&node.output) {
            continue;
        }

        let ag_rs = &readers[node.output];

        if ag_rs.len() != 1 || !matches!(nodes[ag_rs[0]].primitive, Primitive::DeviceWait) {
            continue;
        }

        let wait_out = nodes[ag_rs[0]].output;
        let src = node.inputs[0];
        let src_dtype = graph.type_of(src).dtype;
        let mut stack = vec![wait_out];
        let mut visited: HashSet<Var> = HashSet::new();
        let mut target: Option<DType> = None;
        let mut casts: Vec<usize> = Vec::new();
        let mut ok = true;

        'walk: while let Some(v) = stack.pop() {
            if !visited.insert(v) {
                continue;
            }

            if is_output.contains(&v) || readers[v].is_empty() {
                ok = false;
                break;
            }

            for &r_idx in &readers[v] {
                match &nodes[r_idx].primitive {
                    Primitive::Cast { new_dtype }
                        if new_dtype.size_of() < src_dtype.size_of()
                            && target.is_none_or(|t| t == *new_dtype) =>
                    {
                        target = Some(*new_dtype);
                        casts.push(r_idx);
                    }
                    Primitive::Reshape { .. } | Primitive::Transpose { .. } => {
                        stack.push(nodes[r_idx].output);
                    }
                    _ => {
                        ok = false;
                        break 'walk;
                    }
                }
            }
        }

        if ok
            && let Some(new_dtype) = target
            && !casts.is_empty()
        {
            hoist_ag.insert(ag_idx, new_dtype);
            bypass_cast.extend(casts);

            let entry = casts_after.entry(src).or_default();

            if !entry.iter().any(|&(d, _)| d == new_dtype) {
                entry.push((new_dtype, ag_idx));
            }
        }
    }

    if hoist_ag.is_empty() {
        return None;
    }

    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![0; graph.types.len()];
    let mut cast_memo: HashMap<(Var, DType), Var> = HashMap::new();

    let emit_hoisted =
        |orig: Var, mapped: Var, out: &mut Graph, cast_memo: &mut HashMap<(Var, DType), Var>| {
            if let Some(list) = casts_after.get(&orig) {
                for &(new_dtype, ag_idx) in list {
                    out.set_origin(&nodes[ag_idx]);
                    let cast = out
                        .apply(Primitive::Cast { new_dtype }, &[mapped])
                        .expect("cast shard before all_gather");
                    cast_memo.insert((orig, new_dtype), cast);
                }
            }
        };

    for &v in graph.inputs() {
        let mapped = out.input(graph.type_of(v).clone());
        map[v] = mapped;
        emit_hoisted(v, mapped, &mut out, &mut cast_memo);
    }

    for (i, node) in nodes.iter().enumerate() {
        if bypass_cast.contains(&i) {
            map[node.output] = map[node.inputs[0]];
            continue;
        }

        out.set_origin(node);
        let inputs: Vec<Var> = if let Some(&new_dtype) = hoist_ag.get(&i) {
            vec![cast_memo[&(node.inputs[0], new_dtype)]]
        } else {
            node.inputs.iter().map(|&v| map[v]).collect()
        };

        let v = out
            .apply(node.primitive.clone(), &inputs)
            .expect("the node's own operands");

        out.set_label(v, node.label);
        map[node.output] = v;
        emit_hoisted(node.output, v, &mut out, &mut cast_memo);
    }

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).expect("values of the graph");
    Some(out)
}

/// Reorders contiguous independent `AllReduce` runs by producer position so the earliest-ready
/// gradients enter the first bucket and launch before backward finishes.
pub(crate) fn order_all_reduces(graph: &Graph) -> Option<Graph> {
    struct ArMember {
        node_idx: usize,
        wait_idx: usize,
        ready_at: usize,
        deferred: Vec<usize>,
    }

    struct ArRun {
        key: BucketKey,
        start: usize,
        members: Vec<ArMember>,
        neutral: Vec<usize>,
        val_owner: HashMap<Var, usize>,
    }

    let nodes = graph.nodes();
    let mut def_pos: Vec<Option<usize>> = vec![None; graph.types.len()];
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        def_pos[node.output] = Some(i);

        for &u in &node.inputs {
            readers[u].push(i);
        }
    }

    let is_output: HashSet<Var> = graph.outputs().iter().copied().collect();

    let single_wait = |node_idx: usize| -> Option<usize> {
        let out_v = nodes[node_idx].output;

        if is_output.contains(&out_v) {
            return None;
        }

        let rs = &readers[out_v];

        if rs.len() == 1 && matches!(nodes[rs[0]].primitive, Primitive::DeviceWait) {
            Some(rs[0])
        } else {
            None
        }
    };

    let mut runs: Vec<ArRun> = Vec::new();
    let mut open: Option<ArRun> = None;

    let close = |open: &mut Option<ArRun>, runs: &mut Vec<ArRun>| {
        if let Some(run) = open.take()
            && run.members.len() >= 2
        {
            let mut order: Vec<usize> = (0..run.members.len()).collect();
            order.sort_by_key(|&k| (run.members[k].ready_at, k));

            if order.iter().enumerate().any(|(pos, &k)| pos != k) {
                runs.push(run);
            }
        }
    };

    for (i, node) in nodes.iter().enumerate() {
        if let Some(key) = BucketKey::of(node, graph)
            && key.is_all_reduce()
        {
            let Some(wait_idx) = single_wait(i) else {
                close(&mut open, &mut runs);
                continue;
            };

            let src = node.inputs[0];
            let ready_at = def_pos[src].map_or(0, |p| p + 1);
            let same_run = open
                .as_ref()
                .is_some_and(|r| r.key == key && !r.val_owner.contains_key(&src));

            if !same_run {
                close(&mut open, &mut runs);
                let mut val_owner = HashMap::new();
                val_owner.insert(nodes[wait_idx].output, 0);
                open = Some(ArRun {
                    key,
                    start: i,
                    members: vec![ArMember {
                        node_idx: i,
                        wait_idx,
                        ready_at,
                        deferred: Vec::new(),
                    }],
                    neutral: Vec::new(),
                    val_owner,
                });
            } else if let Some(r) = open.as_mut() {
                let idx = r.members.len();
                r.val_owner.insert(nodes[wait_idx].output, idx);
                r.members.push(ArMember {
                    node_idx: i,
                    wait_idx,
                    ready_at,
                    deferred: Vec::new(),
                });
            }

            continue;
        }

        if let Some(r) = open.as_mut() {
            let is_wait = matches!(node.primitive, Primitive::DeviceWait)
                && r.members
                    .iter()
                    .any(|m| m.wait_idx == i && nodes[m.node_idx].output == node.inputs[0]);

            if is_wait {
                continue;
            }

            if !is_all_reduce_transparent(&node.primitive) {
                close(&mut open, &mut runs);
                continue;
            }

            let mut owner: Option<usize> = None;
            let mut multi_owner = false;

            for &u in &node.inputs {
                if let Some(&o) = r.val_owner.get(&u) {
                    match owner {
                        None => owner = Some(o),
                        Some(prev) if prev == o => {}
                        Some(_) => {
                            multi_owner = true;
                            break;
                        }
                    }
                }
            }

            if multi_owner {
                close(&mut open, &mut runs);
                continue;
            }

            if let Some(o) = owner {
                r.members[o].deferred.push(i);
                r.val_owner.insert(node.output, o);
            } else {
                r.neutral.push(i);
            }
        }
    }

    close(&mut open, &mut runs);

    if runs.is_empty() {
        return None;
    }

    let mut run_at: HashMap<usize, usize> = HashMap::new();
    let mut skip: HashSet<usize> = HashSet::new();

    for (ri, r) in runs.iter().enumerate() {
        run_at.insert(r.start, ri);

        for &n in &r.neutral {
            skip.insert(n);
        }

        for m in &r.members {
            skip.insert(m.node_idx);
            skip.insert(m.wait_idx);

            for &d in &m.deferred {
                skip.insert(d);
            }
        }
    }

    let emit_node = |out: &mut Graph, map: &mut [Var], idx: usize| {
        let node = &nodes[idx];
        out.set_origin(node);
        let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();
        let v = out
            .apply(node.primitive.clone(), &inputs)
            .expect("the node's own operands");
        out.set_label(v, node.label);
        map[node.output] = v;
    };

    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![0; graph.types.len()];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    for i in 0..nodes.len() {
        if let Some(&ri) = run_at.get(&i) {
            let r = &runs[ri];

            for &n in &r.neutral {
                emit_node(&mut out, &mut map, n);
            }

            let mut order: Vec<usize> = (0..r.members.len()).collect();
            order.sort_by_key(|&k| (r.members[k].ready_at, k));

            for k in order {
                let m = &r.members[k];
                emit_node(&mut out, &mut map, m.node_idx);
                emit_node(&mut out, &mut map, m.wait_idx);

                for &d in &m.deferred {
                    emit_node(&mut out, &mut map, d);
                }
            }
        }

        if skip.contains(&i) {
            continue;
        }

        emit_node(&mut out, &mut map, i);
    }

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).expect("values of the graph");
    Some(out)
}

pub(crate) fn bucket_collectives(
    graph: &Graph,
    first_bucket_bytes: usize,
    max_bucket_bytes: usize,
) -> Option<Graph> {
    let nodes = graph.nodes();
    let mut def_pos: Vec<Option<usize>> = vec![None; graph.types.len()];
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        def_pos[node.output] = Some(i);

        for &u in &node.inputs {
            readers[u].push(i);
        }
    }

    let is_output: HashSet<Var> = graph.outputs().iter().copied().collect();

    let single_wait = |node_idx: usize| -> Option<usize> {
        let out_v = nodes[node_idx].output;

        if is_output.contains(&out_v) {
            return None;
        }

        let rs = &readers[out_v];

        if rs.len() == 1 && matches!(nodes[rs[0]].primitive, Primitive::DeviceWait) {
            Some(rs[0])
        } else {
            None
        }
    };

    let mut buckets: Vec<Bucket> = Vec::new();
    let mut open: Option<Bucket> = None;
    let mut seen_keys: Vec<BucketKey> = Vec::new();

    let close =
        |open: &mut Option<Bucket>, buckets: &mut Vec<Bucket>, seen_keys: &mut Vec<BucketKey>| {
            if let Some(mut b) = open.take() {
                // Even a single-member bucket > first_bucket_bytes consumes the first-bucket slot.
                if !seen_keys.contains(&b.key) {
                    seen_keys.push(b.key.clone());
                }

                if b.members.len() >= 2 {
                    let last = b.members.last().expect("non-empty bucket").node_idx;
                    b.deferred.retain(|&d| d < last);
                    b.prep.sort_unstable();
                    b.prep.dedup();
                    b.deferred.sort_unstable();
                    b.deferred.dedup();
                    buckets.push(b);
                }
            }
        };

    let collect_prep = |b: &Bucket, src: Var| -> Option<Vec<usize>> {
        let first = b.members[0].node_idx;
        let mut stack = vec![src];
        let mut prep = Vec::new();
        let mut seen = HashSet::new();

        while let Some(v) = stack.pop() {
            let Some(d) = def_pos[v] else {
                continue;
            };

            if d < first || !seen.insert(d) {
                continue;
            }

            if b.deferred_vals.contains(&v)
                || b.members.iter().any(|m| nodes[m.wait_idx].output == v)
                || !is_bucket_transparent(&nodes[d].primitive)
            {
                return None;
            }

            prep.push(d);

            for &u in &nodes[d].inputs {
                stack.push(u);
            }
        }

        Some(prep)
    };

    for (i, node) in nodes.iter().enumerate() {
        if let Some(key) = BucketKey::of(node, graph) {
            let Some(wait_idx) = single_wait(i) else {
                close(&mut open, &mut buckets, &mut seen_keys);
                continue;
            };

            let member_bytes = {
                let ty = graph.type_of(if key.is_all_gather() {
                    node.inputs[0]
                } else {
                    node.output
                });
                ty.numel() * ty.dtype.size_of()
            };

            let join_prep = open.as_ref().and_then(|b| {
                if b.key != key || b.bytes.saturating_add(member_bytes) > b.cap {
                    return None;
                }

                let src = node.inputs[0];
                let depends_on_bucket = b.deferred_vals.contains(&src)
                    || b.members.iter().any(|m| nodes[m.wait_idx].output == src);

                if depends_on_bucket {
                    return None;
                }

                if key.is_all_gather() {
                    collect_prep(b, src)
                } else {
                    Some(Vec::new())
                }
            });

            if join_prep.is_none() {
                close(&mut open, &mut buckets, &mut seen_keys);
            }

            let member = BucketMember {
                node_idx: i,
                wait_idx,
                bytes: member_bytes,
            };

            match (open.as_mut(), join_prep) {
                (Some(b), Some(prep)) => {
                    b.bytes += member.bytes;
                    b.prep.extend(prep);
                    b.members.push(member);
                }
                _ => {
                    let cap = if seen_keys.contains(&key) {
                        max_bucket_bytes
                    } else {
                        first_bucket_bytes
                    };
                    let mut deferred_vals = HashSet::new();
                    deferred_vals.insert(nodes[wait_idx].output);
                    open = Some(Bucket {
                        key,
                        cap,
                        bytes: member.bytes,
                        members: vec![member],
                        prep: Vec::new(),
                        deferred: Vec::new(),
                        deferred_vals,
                    });
                    continue;
                }
            }

            if let Some(b) = open.as_mut() {
                b.deferred_vals.insert(nodes[wait_idx].output);
            }

            continue;
        }

        if let Some(b) = open.as_mut() {
            let is_wait_of_member = matches!(node.primitive, Primitive::DeviceWait)
                && b.members
                    .iter()
                    .any(|m| m.wait_idx == i && nodes[m.node_idx].output == node.inputs[0]);

            if is_wait_of_member {
                continue;
            }

            let consumes_bucket = node.inputs.iter().any(|&u| b.deferred_vals.contains(&u));

            let transparent = if b.key.is_all_reduce() {
                is_all_reduce_transparent(&node.primitive)
            } else {
                is_bucket_transparent(&node.primitive)
            };

            if !transparent {
                close(&mut open, &mut buckets, &mut seen_keys);
            } else if consumes_bucket {
                // Defer transparent post-processing (e.g. uneven-shard unpad slices or DDP / world_size
                // scaling) until after the bucketed collective so buckets stay intact and symmetric.
                if b.key.is_all_gather() {
                    close(&mut open, &mut buckets, &mut seen_keys);
                } else {
                    b.deferred.push(i);
                    b.deferred_vals.insert(node.output);
                }
            }
        }
    }

    close(&mut open, &mut buckets, &mut seen_keys);

    if buckets.is_empty() {
        return None;
    }

    let mut emit_before: HashMap<usize, usize> = HashMap::new();
    let mut emit_after: HashMap<usize, usize> = HashMap::new();
    let mut skip_nodes: HashSet<usize> = HashSet::new();

    for (bi, b) in buckets.iter().enumerate() {
        if b.key.is_all_gather() {
            emit_before.insert(b.members[0].node_idx, bi);
        } else {
            emit_after.insert(b.members.last().expect("non-empty bucket").node_idx, bi);
        }

        for m in &b.members {
            skip_nodes.insert(m.node_idx);
            skip_nodes.insert(m.wait_idx);
        }

        for &p in &b.prep {
            skip_nodes.insert(p);
        }

        for &d in &b.deferred {
            skip_nodes.insert(d);
        }
    }

    let emit_node = |out: &mut Graph, map: &mut [Var], idx: usize| {
        let node = &nodes[idx];
        out.set_origin(node);
        let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();
        let v = out
            .apply(node.primitive.clone(), &inputs)
            .expect("the node's own operands");
        out.set_label(v, node.label);
        map[node.output] = v;
    };

    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![0; graph.types.len()];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    for (i, node) in nodes.iter().enumerate() {
        if let Some(&bi) = emit_before.get(&i) {
            for &p in &buckets[bi].prep {
                emit_node(&mut out, &mut map, p);
            }

            emit_bucket(&mut out, graph, &mut map, &buckets[bi]);
        }

        if let Some(&bi) = emit_after.get(&i) {
            emit_bucket(&mut out, graph, &mut map, &buckets[bi]);

            for &d in &buckets[bi].deferred {
                emit_node(&mut out, &mut map, d);
            }
        }

        if skip_nodes.contains(&i) {
            continue;
        }

        out.set_origin(node);
        let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();
        let v = out
            .apply(node.primitive.clone(), &inputs)
            .expect("the node's own operands");

        out.set_label(v, node.label);
        map[node.output] = v;
    }

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).expect("values of the graph");
    Some(out)
}

fn emit_bucket(out: &mut Graph, graph: &Graph, map: &mut [Var], bucket: &Bucket) {
    let nodes = graph.nodes();
    out.set_origin(&nodes[bucket.members[0].node_idx]);

    match &bucket.key.kind {
        BucketKind::AllGather(ranks) => {
            let world = ranks.len();
            let mut flats = Vec::with_capacity(bucket.members.len());
            let mut counts = Vec::with_capacity(bucket.members.len());
            let mut shapes = Vec::with_capacity(bucket.members.len());

            for m in &bucket.members {
                let src_orig = nodes[m.node_idx].inputs[0];
                let src_ty = graph.type_of(src_orig);
                let count = src_ty.numel();
                let mapped = map[src_orig];

                let flat = if src_ty.shape.len() == 1 {
                    mapped
                } else {
                    out.apply(
                        Primitive::Reshape {
                            new_sizes: vec![count],
                        },
                        &[mapped],
                    )
                    .expect("flatten for bucketed all_gather")
                };

                flats.push(flat);
                counts.push(count);
                shapes.push(src_ty.shape.clone());
            }

            let packed = out
                .apply(
                    Primitive::Concatenate {
                        dimension: 0,
                        in_place: false,
                    },
                    &flats,
                )
                .expect("pack bucketed all_gather");

            let ag = out
                .apply(
                    Primitive::AllGather {
                        ranks: ranks.clone(),
                    },
                    &[packed],
                )
                .expect("bucketed all_gather");

            let waited = out
                .apply(Primitive::DeviceWait, &[ag])
                .expect("wait bucketed all_gather");

            let mut offset = 0;

            for ((m, count), shape) in bucket.members.iter().zip(counts).zip(shapes) {
                let sliced = out
                    .apply(
                        Primitive::Slice {
                            start_indices: vec![0, offset],
                            limit_indices: vec![world, offset + count],
                            view: false,
                        },
                        &[waited],
                    )
                    .expect("unpack bucketed all_gather");

                let mut full_shape = Vec::with_capacity(1 + shape.len());
                full_shape.push(world);
                full_shape.extend(shape);

                let unpacked = if full_shape.len() == 2 {
                    sliced
                } else {
                    out.apply(
                        Primitive::Reshape {
                            new_sizes: full_shape,
                        },
                        &[sliced],
                    )
                    .expect("reshape unpacked all_gather")
                };

                let wait_out = nodes[m.wait_idx].output;
                map[wait_out] = unpacked;
                offset += count;
            }
        }
        BucketKind::ReduceScatter(op, ranks) => {
            let world = ranks.len();
            let mut flats = Vec::with_capacity(bucket.members.len());
            let mut counts = Vec::with_capacity(bucket.members.len());
            let mut out_shapes = Vec::with_capacity(bucket.members.len());

            for m in &bucket.members {
                let node = &nodes[m.node_idx];
                let src_orig = node.inputs[0];
                let src_ty = graph.type_of(src_orig);
                let out_ty = graph.type_of(node.output);
                let count = out_ty.numel();
                let mapped = map[src_orig];

                let flat = if src_ty.shape.len() == 2 {
                    mapped
                } else {
                    out.apply(
                        Primitive::Reshape {
                            new_sizes: vec![world, count],
                        },
                        &[mapped],
                    )
                    .expect("flatten for bucketed reduce_scatter")
                };

                flats.push(flat);
                counts.push(count);
                out_shapes.push(out_ty.shape.clone());
            }

            let packed = out
                .apply(
                    Primitive::Concatenate {
                        dimension: 1,
                        in_place: false,
                    },
                    &flats,
                )
                .expect("pack bucketed reduce_scatter");

            let rs = out
                .apply(
                    Primitive::ReduceScatter {
                        op: *op,
                        ranks: ranks.clone(),
                    },
                    &[packed],
                )
                .expect("bucketed reduce_scatter");

            let waited = out
                .apply(Primitive::DeviceWait, &[rs])
                .expect("wait bucketed reduce_scatter");

            let mut offset = 0;

            for ((m, count), out_shape) in bucket.members.iter().zip(counts).zip(out_shapes) {
                let sliced = out
                    .apply(
                        Primitive::Slice {
                            start_indices: vec![offset],
                            limit_indices: vec![offset + count],
                            view: false,
                        },
                        &[waited],
                    )
                    .expect("unpack bucketed reduce_scatter");

                let unpacked = if out_shape.len() == 1 {
                    sliced
                } else {
                    out.apply(
                        Primitive::Reshape {
                            new_sizes: out_shape,
                        },
                        &[sliced],
                    )
                    .expect("reshape unpacked reduce_scatter")
                };

                let wait_out = nodes[m.wait_idx].output;
                map[wait_out] = unpacked;
                offset += count;
            }
        }
        BucketKind::AllReduce(op, ranks) => {
            let mut flats = Vec::with_capacity(bucket.members.len());
            let mut counts = Vec::with_capacity(bucket.members.len());
            let mut out_shapes = Vec::with_capacity(bucket.members.len());

            for m in &bucket.members {
                let node = &nodes[m.node_idx];
                let src_orig = node.inputs[0];
                let src_ty = graph.type_of(src_orig);
                let out_ty = graph.type_of(node.output);
                let count = out_ty.numel();
                let mapped = map[src_orig];

                let flat = if src_ty.shape.len() == 1 {
                    mapped
                } else {
                    out.apply(
                        Primitive::Reshape {
                            new_sizes: vec![count],
                        },
                        &[mapped],
                    )
                    .expect("flatten for bucketed all_reduce")
                };

                flats.push(flat);
                counts.push(count);
                out_shapes.push(out_ty.shape.clone());
            }

            let packed = out
                .apply(
                    Primitive::Concatenate {
                        dimension: 0,
                        in_place: false,
                    },
                    &flats,
                )
                .expect("pack bucketed all_reduce");

            let ar = out
                .apply(
                    Primitive::AllReduce {
                        op: *op,
                        ranks: ranks.clone(),
                    },
                    &[packed],
                )
                .expect("bucketed all_reduce");

            let waited = out
                .apply(Primitive::DeviceWait, &[ar])
                .expect("wait bucketed all_reduce");

            let mut offset = 0;

            for ((m, count), out_shape) in bucket.members.iter().zip(counts).zip(out_shapes) {
                let sliced = out
                    .apply(
                        Primitive::Slice {
                            start_indices: vec![offset],
                            limit_indices: vec![offset + count],
                            view: false,
                        },
                        &[waited],
                    )
                    .expect("unpack bucketed all_reduce");

                let unpacked = if out_shape.len() == 1 {
                    sliced
                } else {
                    out.apply(
                        Primitive::Reshape {
                            new_sizes: out_shape,
                        },
                        &[sliced],
                    )
                    .expect("reshape unpacked all_reduce")
                };

                let wait_out = nodes[m.wait_idx].output;
                map[wait_out] = unpacked;
                offset += count;
            }
        }
    }
}

pub(crate) fn deduplicate_unshard_chains(graph: &Graph) -> Option<Graph> {
    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![0; graph.types.len()];
    let mut is_gather: Vec<bool> = Vec::with_capacity(graph.types.len());
    let mut is_unsharded: Vec<bool> = Vec::with_capacity(graph.types.len());
    let mut gathers: HashMap<(Var, Vec<usize>), Var> = HashMap::new();
    let mut waits: HashMap<Var, Var> = HashMap::new();
    let mut seen_post: SeenPost = HashMap::new();
    let mut changed = false;

    let mark = |v: Var, g: bool, u: bool, ig: &mut Vec<bool>, iu: &mut Vec<bool>| {
        if v >= ig.len() {
            ig.resize(v + 1, false);
            iu.resize(v + 1, false);
        }

        ig[v] = g;
        iu[v] = u;
    };

    for &v in graph.inputs() {
        let mapped = out.input(graph.type_of(v).clone());
        map[v] = mapped;
        mark(mapped, false, false, &mut is_gather, &mut is_unsharded);
    }

    for node in graph.nodes() {
        out.set_origin(node);
        let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();

        match &node.primitive {
            Primitive::AllGather { ranks } => {
                let key = (inputs[0], ranks.clone());

                if let Some(&existing) = gathers.get(&key) {
                    map[node.output] = existing;
                    changed = true;
                    continue;
                }

                let v = out
                    .apply(node.primitive.clone(), &inputs)
                    .expect("the node's own operands");

                out.set_label(v, node.label);
                mark(v, true, false, &mut is_gather, &mut is_unsharded);
                gathers.insert(key, v);
                map[node.output] = v;
            }
            Primitive::DeviceWait if is_gather.get(inputs[0]).copied().unwrap_or(false) => {
                if let Some(&existing) = waits.get(&inputs[0]) {
                    map[node.output] = existing;
                    changed = true;
                    continue;
                }

                let v = out
                    .apply(node.primitive.clone(), &inputs)
                    .expect("the node's own operands");

                out.set_label(v, node.label);
                mark(v, false, true, &mut is_gather, &mut is_unsharded);
                waits.insert(inputs[0], v);
                map[node.output] = v;
            }
            Primitive::Slice { .. }
            | Primitive::Reshape { .. }
            | Primitive::Transpose { .. }
            | Primitive::Cast { .. }
                if inputs.len() == 1 && is_unsharded.get(inputs[0]).copied().unwrap_or(false) =>
            {
                let earlier = seen_post
                    .entry((node.primitive.name(), inputs.clone()))
                    .or_default();

                if let Some(&(_, existing)) = earlier.iter().find(|(p, _)| *p == node.primitive) {
                    map[node.output] = existing;
                    changed = true;
                    continue;
                }

                let v = out
                    .apply(node.primitive.clone(), &inputs)
                    .expect("the node's own operands");

                out.set_label(v, node.label);
                mark(v, false, true, &mut is_gather, &mut is_unsharded);
                earlier.push((node.primitive.clone(), v));
                map[node.output] = v;
            }
            _ => {
                let v = out
                    .apply(node.primitive.clone(), &inputs)
                    .expect("the node's own operands");

                out.set_label(v, node.label);
                mark(v, false, false, &mut is_gather, &mut is_unsharded);
                map[node.output] = v;
            }
        }
    }

    if !changed {
        return None;
    }

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).expect("values of the graph");
    Some(out)
}
