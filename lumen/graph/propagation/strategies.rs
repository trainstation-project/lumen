use super::rules::{Linear, elementwise, groups, reduce, unique};
use super::{Op, Placement, Strategy};
use crate::graph::{BinaryOp, Primitive};

impl Primitive {
    /// All-replicated is implicit and omitted; empty means replicated operands only.
    pub fn strategies(
        &self,
        placements: &[Placement],
        shapes: &[&[usize]],
        shape: &[usize],
    ) -> Vec<Strategy> {
        use Placement::*;
        use Primitive::*;

        let keep = |ok: bool| match ok {
            true => vec![(vec![placements[0]], placements[0])],
            false => Vec::new(),
        };

        match self {
            Add | Sub | Neg => elementwise(placements, Linear::Sum),
            Mul => elementwise(placements, Linear::Scale),
            Div => elementwise(placements, Linear::Numerator),
            Max => elementwise(placements, Linear::Same(Op::Max)),
            Binary(BinaryOp::Min) => elementwise(placements, Linear::Same(Op::Min)),
            ToHost | ToDevice | HostWait | DeviceWait => elementwise(placements, Linear::Any),
            Eq
            | Lt
            | Exp
            | Log
            | Sqrt
            | Tanh
            | Logistic
            | Cast { .. }
            | Unary(_)
            | Binary(_)
            | Select
            | AllReduce { .. }
            | Broadcast { .. }
            | Reduce { .. } => elementwise(placements, Linear::No),

            ReduceSum { axes, .. } => reduce(placements[0], axes, Op::Sum),
            ReduceMax { axes } => reduce(placements[0], axes, Op::Max),

            // Sharding the last axis could split a swapped pair.
            SwapPairs { .. } => {
                let p = placements[0];
                let last = shapes[0].len() - 1;
                keep(matches!(p, Shard(d) if d != last) || matches!(p, Partial(_)))
            }

            Cumsum { axis, .. } => {
                let p = placements[0];
                keep(matches!(p, Shard(d) if d != *axis) || p.summed())
            }

            Slice {
                start_indices,
                limit_indices,
                ..
            } => keep(match placements[0] {
                Shard(d) => start_indices[d] == 0 && limit_indices[d] == shapes[0][d],
                Partial(_) => true,
                Replicate => false,
            }),

            Transpose { permutation } => match placements[0] {
                p @ Shard(d) => {
                    let to = permutation
                        .iter()
                        .position(|&a| a == d)
                        .expect("a permutation");
                    vec![(vec![p], Shard(to))]
                }
                p => keep(matches!(p, Partial(_))),
            },

            // Only the outermost non-1 dim of a run stays contiguous across a reshape.
            Reshape { .. } => match placements[0] {
                Partial(_) => keep(true),
                p @ Shard(d) if shape.iter().product::<usize>() != 0 => {
                    let outer = |dims: &[usize], sizes: &[usize]| {
                        dims.iter().copied().find(|&k| sizes[k] != 1)
                    };

                    groups(shapes[0], shape)
                        .into_iter()
                        .find(|(mine, _)| mine.contains(&d))
                        .filter(|(mine, _)| outer(mine, shapes[0]) == Some(d))
                        .and_then(|(_, theirs)| outer(&theirs, shape))
                        .map(|to| vec![(vec![p], Shard(to))])
                        .unwrap_or_default()
                }
                _ => Vec::new(),
            },

            BroadcastInDim {
                broadcast_dimensions,
                ..
            } => match placements[0] {
                Partial(_) => keep(true),
                p @ Shard(d) => {
                    let to = broadcast_dimensions[d];

                    match shapes[0][d] == shape[to] {
                        true => vec![(vec![p], Shard(to))],
                        false => Vec::new(),
                    }
                }
                Replicate => Vec::new(),
            },

            DotGeneral {
                lhs_contracting,
                rhs_contracting,
                lhs_batch,
                rhs_batch,
                ..
            } => {
                let free = |rank: usize, batch: &[usize], contracting: &[usize]| {
                    (0..rank)
                        .filter(|d| !batch.contains(d) && !contracting.contains(d))
                        .collect::<Vec<_>>()
                };

                let lhs_free = free(shapes[0].len(), lhs_batch, lhs_contracting);
                let rhs_free = free(shapes[1].len(), rhs_batch, rhs_contracting);
                let batch = lhs_batch.len();
                let mut out = Vec::new();

                for (k, (&a, &b)) in lhs_batch.iter().zip(rhs_batch).enumerate() {
                    out.push((vec![Shard(a), Shard(b)], Shard(k)));
                }

                for (&a, &b) in lhs_contracting.iter().zip(rhs_contracting) {
                    out.push((vec![Shard(a), Shard(b)], Partial(Op::Sum)));
                }

                for (k, &a) in lhs_free.iter().enumerate() {
                    out.push((vec![Shard(a), Replicate], Shard(batch + k)));
                }

                for (k, &b) in rhs_free.iter().enumerate() {
                    out.push((vec![Replicate, Shard(b)], Shard(batch + lhs_free.len() + k)));
                }

                let (lhs, rhs) = (placements[0], placements[1]);

                if lhs.summed() {
                    out.push((vec![lhs, Replicate], lhs));
                }

                if rhs.summed() {
                    out.push((vec![Replicate, rhs], rhs));
                }

                out
            }

            DynamicSlice { slice_sizes } => {
                let indices = vec![Replicate; placements.len() - 1];

                let ok = match placements[0] {
                    Shard(d) => slice_sizes[d] == shapes[0][d],
                    Partial(_) => true,
                    Replicate => false,
                };

                match ok {
                    true => vec![([vec![placements[0]], indices].concat(), placements[0])],
                    false => Vec::new(),
                }
            }

            DynamicUpdateSlice => {
                let indices = vec![Replicate; placements.len() - 2];

                unique(&placements[..2])
                    .into_iter()
                    .filter(|&p| match p {
                        Shard(d) => shapes[1][d] == shapes[0][d],
                        p => p.summed(),
                    })
                    .map(|p| ([vec![p, p], indices.clone()].concat(), p))
                    .collect()
            }

            // Sharding the gathered axis uses masked local lookup (DTensor MaskPartial in `sharding.py`).
            Gather { axis } => {
                let ids = shapes[1].len();
                let mut out = Vec::new();

                for p in unique(placements) {
                    match p {
                        Shard(d) if p == placements[0] && d != *axis => {
                            let to = if d < *axis { d } else { d + ids - 1 };
                            out.push((vec![p, Replicate], Shard(to)));
                        }
                        Shard(_) if p == placements[0] => {
                            out.push((vec![p, Replicate], Partial(Op::Sum)));
                        }
                        Shard(k) if p == placements[1] => {
                            out.push((vec![Replicate, p], Shard(axis + k)));
                        }
                        p if p == placements[0] && p.summed() => out.push((vec![p, Replicate], p)),
                        _ => {}
                    }
                }

                out
            }

            TakeAlongAxis { axis } => {
                let mut out = Vec::new();

                for p in unique(placements) {
                    match p {
                        Shard(d) if d != *axis && shapes[0][d] == shapes[1][d] => {
                            out.push((vec![p, p], p));
                        }
                        p if p == placements[0] && p.summed() => out.push((vec![p, Replicate], p)),
                        _ => {}
                    }
                }

                out
            }

            ScatterAdd { axis } => {
                let ids = shapes[1].len();
                let mut out = Vec::new();

                for p in unique(placements) {
                    match p {
                        Shard(d) if p == placements[0] && d != *axis => {
                            let at = if d < *axis { d } else { d + ids - 1 };
                            out.push((vec![p, Replicate, Shard(at)], p));
                        }
                        p if p.summed() => out.push((vec![p, Replicate, p], p)),
                        _ => {}
                    }
                }

                out
            }

            Concatenate { dimension, .. } => unique(placements)
                .into_iter()
                .filter(|&p| match p {
                    Shard(d) => d != *dimension,
                    Partial(_) => true,
                    Replicate => false,
                })
                .map(|p| (vec![p; placements.len()], p))
                .collect(),

            AllGather { .. }
            | ReduceScatter { .. }
            | AllToAll { .. }
            | GatherTo { .. }
            | ScatterFrom { .. }
            | Send { .. }
            | Recv { .. }
            | Full { .. }
            | Iota { .. }
            | RandomBits { .. }
            | LinearCrossEntropy
            | Fusion { .. }
            | FusionOutput { .. }
            | CustomCall { .. }
            | PallasCall { .. } => Vec::new(),
        }
    }
}
