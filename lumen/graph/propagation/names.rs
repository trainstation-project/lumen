use crate::graph::Primitive;

pub type Named<'a> = (&'a [usize], Option<&'a [String]>);

fn agreed(named: &[&[String]], what: &str) -> Result<Option<Vec<String>>, String> {
    for names in &named[1..] {
        if names != &named[0] {
            return Err(format!(
                "{what}: operands named {} and {} do not match: align them first (align_to)",
                tuple(named[0]),
                tuple(names)
            ));
        }
    }

    Ok(named.first().map(|n| n.to_vec()))
}

fn tuple<S: AsRef<str>>(names: &[S]) -> String {
    let quoted: Vec<String> = names.iter().map(|n| format!("'{}'", n.as_ref())).collect();

    match quoted.len() {
        1 => format!("({},)", quoted[0]),
        _ => format!("({})", quoted.join(", ")),
    }
}

fn distinct(names: Vec<String>) -> Option<Vec<String>> {
    let unique: std::collections::BTreeSet<&String> = names.iter().collect();
    (unique.len() == names.len()).then_some(names)
}

impl Primitive {
    pub fn names(
        &self,
        operands: &[Named],
        shape: &[usize],
    ) -> Result<Option<Vec<String>>, String> {
        use Primitive::*;

        let first = || operands[0].1.map(<[String]>::to_vec);

        Ok(match self {
            Add
            | Sub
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
            | Unary(_)
            | Binary(_)
            | Select
            | HostWait
            | DeviceWait
            | ToHost
            | ToDevice
            | AllReduce { .. }
            | Broadcast { .. }
            | Reduce { .. } => {
                let named: Vec<&[String]> = operands
                    .iter()
                    .filter(|(s, _)| *s == shape)
                    .filter_map(|(_, n)| *n)
                    .collect();

                agreed(&named, "elementwise op")?
            }

            ReduceSum { axes, .. } | ReduceMax { axes } => first().map(|names| {
                names
                    .into_iter()
                    .enumerate()
                    .filter(|(d, _)| !axes.contains(d))
                    .map(|(_, n)| n)
                    .collect()
            }),

            SwapPairs { .. }
            | Cumsum { .. }
            | Slice { .. }
            | DynamicSlice { .. }
            | DynamicUpdateSlice
            | ScatterAdd { .. } => first(),

            Transpose { permutation } => {
                first().map(|names| permutation.iter().map(|&d| names[d].clone()).collect())
            }

            Reshape { .. } => first().filter(|_| operands[0].0 == shape),
            BroadcastInDim {
                broadcast_dimensions,
                ..
            } => first().filter(|_| {
                operands[0].0 == shape && broadcast_dimensions.iter().copied().eq(0..shape.len())
            }),

            DotGeneral {
                lhs_contracting,
                rhs_contracting,
                lhs_batch,
                rhs_batch,
                ..
            } => {
                let (Some(lhs), Some(rhs)) = (operands[0].1, operands[1].1) else {
                    return Ok(None);
                };

                let batch: Vec<&String> = lhs_batch.iter().map(|&d| &lhs[d]).collect();
                let rhs_names: Vec<&String> = rhs_batch.iter().map(|&d| &rhs[d]).collect();

                if batch != rhs_names {
                    return Err(format!(
                        "dot_general: batch axes named {} and {} do not match",
                        tuple(&batch),
                        tuple(&rhs_names)
                    ));
                }

                let free = |names: &[String], batch: &[usize], contracting: &[usize]| {
                    names
                        .iter()
                        .enumerate()
                        .filter(|(d, _)| !batch.contains(d) && !contracting.contains(d))
                        .map(|(_, n)| n.clone())
                        .collect::<Vec<_>>()
                };

                let mut names: Vec<String> = batch.into_iter().cloned().collect();
                names.extend(free(lhs, lhs_batch, lhs_contracting));
                names.extend(free(rhs, rhs_batch, rhs_contracting));
                distinct(names)
            }

            // A 0-d index adds no axis names.
            Gather { axis } => {
                let (x, (index_shape, index_names)) = (operands[0].1, operands[1]);

                let ids = match index_names {
                    Some(n) => Some(n),
                    None if index_shape.is_empty() => Some(&[][..]),
                    None => None,
                };

                let (Some(x), Some(ids)) = (x, ids) else {
                    return Ok(None);
                };

                distinct([&x[..*axis], ids, &x[axis + 1..]].concat())
            }

            TakeAlongAxis { .. } => operands[1].1.or(operands[0].1).map(<[String]>::to_vec),

            Concatenate { .. } => {
                let named: Vec<&[String]> = operands.iter().filter_map(|(_, n)| *n).collect();
                agreed(&named, "concatenate")?
            }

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
            | PallasCall { .. } => None,
        })
    }
}
