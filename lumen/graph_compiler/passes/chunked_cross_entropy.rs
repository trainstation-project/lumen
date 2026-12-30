use super::linear_cross_entropy::{Found, matched, uses};
use crate::graph::{Graph, Node, Primitive, Var};
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::{CompilerPass, Module};

/// Returns `None` if chunks don't tile rows or read order would change.
fn chunked(graph: &Graph, producer: &[Option<usize>], dot: usize, f: &Found) -> Option<Graph> {
    let nodes = graph.nodes();
    let (b, d) = (graph.type_of(f.h).shape[0], graph.type_of(f.h).shape[1]);

    let mut chunks: Vec<(usize, usize, usize)> = (0..nodes.len())
        .filter(|&k| {
            k != dot
                && nodes[k].primitive == nodes[dot].primitive
                && nodes[k].inputs[1] == nodes[dot].inputs[1]
        })
        .filter_map(|k| {
            let s = &nodes[producer[nodes[k].inputs[0]]?];

            match &s.primitive {
                Primitive::Slice {
                    start_indices,
                    limit_indices,
                    ..
                } if s.inputs[0] == f.h && start_indices[1] == 0 && limit_indices[1] == d => {
                    Some((k, start_indices[0], limit_indices[0]))
                }
                _ => None,
            }
        })
        .collect();

    chunks.sort_by_key(|c| c.1);

    let covered = chunks
        .iter()
        .try_fold(0, |row, c| (c.1 == row).then_some(c.2));

    if chunks.is_empty() || covered != Some(b) {
        return None;
    }

    // Softmax region plus gather-index ops above target.
    let mut region: Vec<usize> = f.members.iter().copied().filter(|&k| k != dot).collect();
    let mut stack = vec![nodes[f.pick].inputs[1]];

    while let Some(v) = stack.pop() {
        if v == f.target {
            continue;
        }

        let k = producer[v]?;

        if !region.contains(&k) {
            region.push(k);
            stack.extend(&nodes[k].inputs);
        }
    }

    region.sort_unstable();
    let (lse, loss) = (nodes[f.lse].output, nodes[f.loss].output);
    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![usize::MAX; graph.types.len()];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    let mut waiting = vec![false; graph.types.len()];
    let mut logits = vec![false; graph.types.len()];
    let mut deferred = Vec::new();
    let mut rows: Vec<(usize, usize, Var, Var)> = Vec::new();

    let emit = |out: &mut Graph, map: &mut [Var], node: &Node| {
        out.set_origin(node);
        let ins: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();
        map[node.output] = out.apply(node.primitive.clone(), &ins).expect("well typed");
        out.set_label(map[node.output], node.label);
    };

    for (k, node) in nodes.iter().enumerate() {
        if f.members.contains(&k) {
            continue;
        }

        if let Some(&(_, start, end)) = chunks.iter().find(|c| c.0 == k) {
            out.set_origins(&[node, &nodes[dot]]);
            let ins: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();
            map[node.output] = out.apply(node.primitive.clone(), &ins).ok()?;
            out.set_label(map[node.output], node.label);
            logits[node.output] = true;
            out.set_origin(&nodes[f.pick]);

            let target = Primitive::Slice {
                start_indices: vec![start],
                limit_indices: vec![end],
                view: false,
            };

            let mut local = vec![usize::MAX; graph.types.len()];
            local[nodes[dot].output] = map[node.output];
            local[f.target] = out.apply(target, &[map[f.target]]).ok()?;

            for &j in &region {
                let n = &nodes[j];
                let p = of_rows(&n.primitive, b, end - start)?;

                let ins: Vec<Var> = n
                    .inputs
                    .iter()
                    .map(|&v| {
                        if local[v] != usize::MAX {
                            local[v]
                        } else {
                            map[v]
                        }
                    })
                    .collect();

                out.set_origin(n);
                local[n.output] = out.apply(p, &ins).ok()?;
                out.set_label(local[n.output], n.label);
            }

            rows.push((start, end, local[lse], local[loss]));

            if rows.len() < chunks.len() {
                continue;
            }

            rows.sort_by_key(|r| r.0);
            out.set_origin(&nodes[f.lse]);
            map[lse] = joined(&mut out, rows.iter().map(|r| r.2).collect())?;
            out.set_origin(&nodes[f.loss]);
            map[loss] = joined(&mut out, rows.iter().map(|r| r.3).collect())?;
            continue;
        }

        if let Primitive::Slice {
            start_indices,
            limit_indices,
            ..
        } = &node.primitive
            && let Some(r) = rows
                .iter()
                .find(|r| start_indices == &[r.0] && limit_indices == &[r.1])
        {
            match node.inputs[0] {
                v if v == lse => {
                    map[node.output] = r.2;
                    continue;
                }
                v if v == loss => {
                    map[node.output] = r.3;
                    continue;
                }
                _ => {}
            }
        }
        logits[node.output] = node.inputs.iter().any(|&v| logits[v]);

        // Readers of the lse/loss go after the last chunk; reading logits too would need them earlier.
        if node
            .inputs
            .iter()
            .any(|&v| waiting[v] || v == lse || v == loss)
        {
            if logits[node.output] {
                return None;
            }

            waiting[node.output] = true;
            deferred.push(k);
            continue;
        }

        emit(&mut out, &mut map, node);
    }

    if rows.len() < chunks.len() {
        return None;
    }

    for j in deferred {
        emit(&mut out, &mut map, &nodes[j]);
    }

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).ok()?;
    Some(out.prune().0)
}

/// Chunks into concatenates of at most 16 operands.
fn joined(out: &mut Graph, mut values: Vec<Var>) -> Option<Var> {
    while values.len() > 1 {
        values = values
            .chunks(16)
            .map(|part| match part {
                [v] => Some(*v),
                _ => out
                    .apply(
                        Primitive::Concatenate {
                            dimension: 0,
                            in_place: false,
                        },
                        part,
                    )
                    .ok(),
            })
            .collect::<Option<_>>()?;
    }

    values.pop()
}

fn of_rows(p: &Primitive, b: usize, c: usize) -> Option<Primitive> {
    use Primitive::*;

    let rows = |shape: &[usize]| {
        let mut shape = shape.to_vec();

        if let Some(n) = shape.first_mut() {
            if *n % b != 0 {
                return None;
            }
            *n = *n / b * c;
        }

        Some(shape)
    };

    Some(match p {
        Reshape { new_sizes } => Reshape {
            new_sizes: rows(new_sizes)?,
        },
        BroadcastInDim {
            shape,
            broadcast_dimensions,
        } => BroadcastInDim {
            shape: rows(shape)?,
            broadcast_dimensions: broadcast_dimensions.clone(),
        },
        Iota {
            dtype,
            shape,
            dimension: 0,
        } => Iota {
            dtype: *dtype,
            shape: rows(shape)?,
            dimension: 0,
        },
        Full {
            shape,
            fill_value,
            dtype,
        } => Full {
            shape: rows(shape)?,
            fill_value: *fill_value,
            dtype: *dtype,
        },
        ReduceMax { .. } | ReduceSum { .. } | Gather { axis: 0 } | Sub | Add | Mul | Exp | Log => {
            p.clone()
        }
        _ => return None,
    })
}

pub(crate) struct ChunkedCrossEntropy;

impl<D> CompilerPass<DeviceModule<'_, D>> for ChunkedCrossEntropy {
    fn name(&self) -> &'static str {
        "chunked_cross_entropy"
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        loop {
            let graph = m.graph();
            let (producer, readers) = uses(graph);

            let rewritten = (0..graph.nodes().len()).find_map(|i| {
                let f = matched(graph, &producer, &readers, i)?;
                chunked(graph, &producer, i, &f)
            });

            match rewritten {
                Some(g) => *m.graph_mut() = g,
                None => return Ok(()),
            }
        }
    }
}
