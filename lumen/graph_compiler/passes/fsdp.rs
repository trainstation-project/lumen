use std::collections::{HashMap, HashSet};

use super::names::FSDP;
use crate::DType;
use crate::graph::{Graph, Node, Primitive, Reduction, Var};
use crate::graph_compiler::passes::{CompilerPass, Module};

type SeenPost = HashMap<(&'static str, Vec<Var>), Vec<(Primitive, Var)>>;

/// Maximum combined payload per bucketed `AllGather` or `ReduceScatter` (bytes per rank).
pub(crate) const MAX_BUCKET_BYTES: usize = 64 << 20;

/// FSDP graph canonicalization:
/// 1. Deduplicates repeated `AllGather` unshard chains (TorchTitan's `deduplicate_fsdp_unshard_chains_pass`).
/// 2. Buckets adjacent independent `AllGather` / `ReduceScatter` calls with matching group, op, and dtype
///    into a single packed collective (up to `MAX_BUCKET_BYTES`).
pub(crate) struct Fsdp;

impl<M: Module> CompilerPass<M> for Fsdp {
    fn name(&self) -> &'static str {
        FSDP
    }

    fn apply(&mut self, m: &mut M) -> Result<(), String> {
        let has_collectives = m.graph().nodes().iter().any(|n| {
            matches!(
                n.primitive,
                Primitive::AllGather { .. } | Primitive::ReduceScatter { .. }
            )
        });

        if !has_collectives {
            return Ok(());
        }

        if let Some(deduped) = deduplicate_unshard_chains(m.graph()) {
            *m.graph_mut() = deduped;
        }

        if let Some(bucketed) = bucket_collectives(m.graph(), MAX_BUCKET_BYTES) {
            *m.graph_mut() = bucketed;
        }

        Ok(())
    }
}

#[derive(Clone, PartialEq)]
enum BucketKind {
    AllGather(Vec<usize>),
    ReduceScatter(Reduction, Vec<usize>),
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
}

struct BucketMember {
    node_idx: usize,
    wait_idx: usize,
    bytes: usize,
}

struct Bucket {
    key: BucketKey,
    members: Vec<BucketMember>,
    bytes: usize,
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

pub(crate) fn bucket_collectives(graph: &Graph, max_bucket_bytes: usize) -> Option<Graph> {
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

    let close = |open: &mut Option<Bucket>, buckets: &mut Vec<Bucket>| {
        if let Some(b) = open.take()
            && b.members.len() >= 2
        {
            buckets.push(b);
        }
    };

    for (i, node) in nodes.iter().enumerate() {
        if let Some(key) = BucketKey::of(node, graph) {
            let Some(wait_idx) = single_wait(i) else {
                close(&mut open, &mut buckets);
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

            let fits = open.as_ref().is_some_and(|b| {
                let first = b.members[0].node_idx;
                let ready =
                    !key.is_all_gather() || def_pos[node.inputs[0]].is_none_or(|d| d < first);

                b.key == key && ready && b.bytes.saturating_add(member_bytes) <= max_bucket_bytes
            });

            if !fits {
                close(&mut open, &mut buckets);
            }

            let member = BucketMember {
                node_idx: i,
                wait_idx,
                bytes: member_bytes,
            };

            match open.as_mut() {
                Some(b) => {
                    b.bytes += member.bytes;
                    b.members.push(member);
                }
                None => {
                    open = Some(Bucket {
                        key,
                        bytes: member.bytes,
                        members: vec![member],
                    });
                }
            }

            continue;
        }

        if let Some(b) = open.as_ref() {
            let consumes_bucket = node
                .inputs
                .iter()
                .any(|&u| b.members.iter().any(|m| nodes[m.wait_idx].output == u));

            if consumes_bucket || !is_bucket_transparent(&node.primitive) {
                close(&mut open, &mut buckets);
            }
        }
    }

    close(&mut open, &mut buckets);

    if buckets.is_empty() {
        return None;
    }

    let mut emit_at: HashMap<usize, usize> = HashMap::new();
    let mut skip_nodes: HashSet<usize> = HashSet::new();

    for (bi, b) in buckets.iter().enumerate() {
        let anchor = if b.key.is_all_gather() {
            b.members[0].node_idx
        } else {
            b.members.last().expect("non-empty bucket").node_idx
        };

        emit_at.insert(anchor, bi);

        for m in &b.members {
            skip_nodes.insert(m.node_idx);
            skip_nodes.insert(m.wait_idx);
        }
    }

    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![0; graph.types.len()];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    for (i, node) in nodes.iter().enumerate() {
        if let Some(&bi) = emit_at.get(&i) {
            emit_bucket(&mut out, graph, &mut map, &buckets[bi]);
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
