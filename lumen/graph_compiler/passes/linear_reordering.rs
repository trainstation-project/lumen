//! Moves linear operand factors past matmuls (CODA); shifts rounding to the unscaled value.

use crate::DType;
use crate::graph::{Graph, Node, Primitive, Var};
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::{CompilerPass, Module};

/// Rebuilt operand without its factor; each `usize` is the original node index for origin tracking.
enum Expr {
    Old(Var),
    Mul(Box<Expr>, Var, usize),
    Div(Box<Expr>, Var, usize),
    Cast(Box<Expr>, DType, usize),
    Neg(Box<Expr>, usize),
}

/// `(factor value, divide, origin node index)`.
type Factor = (Var, bool, usize);
type Stripped = (Expr, Factor);

struct Uses {
    producer: Vec<Option<usize>>,
    readers: Vec<Vec<usize>>,
}

fn plain(graph: &Graph, node: &Node) -> bool {
    let Primitive::DotGeneral {
        lhs_contracting,
        rhs_contracting,
        lhs_batch,
        accum_dtype,
        ..
    } = &node.primitive
    else {
        return false;
    };

    let (l, r) = (graph.type_of(node.inputs[0]), graph.type_of(node.inputs[1]));

    let lhs = match l.shape.len() {
        2 => lhs_contracting.len() == 1,
        n => n > 2 && *lhs_contracting == [n - 1],
    };

    node.inputs[0] != node.inputs[1]
        && lhs_batch.is_empty()
        && lhs
        && r.shape.len() == 2
        && rhs_contracting.len() == 1
        && accum_dtype.is_float()
}

fn kept(graph: &Graph, node: &Node, side: usize) -> Vec<usize> {
    let Primitive::DotGeneral {
        lhs_contracting,
        rhs_contracting,
        ..
    } = &node.primitive
    else {
        unreachable!("a matmul")
    };

    match side {
        0 => (0..graph.type_of(node.inputs[0]).shape.len())
            .filter(|a| !lhs_contracting.contains(a))
            .collect(),
        _ => vec![1 - rhs_contracting[0]],
    }
}

fn factor(graph: &Graph, uses: &Uses, b: Var, like: Var, kept: &[usize]) -> Option<Var> {
    let node = &graph.nodes()[uses.producer[b]?];

    let Primitive::BroadcastInDim {
        shape,
        broadcast_dimensions,
    } = &node.primitive
    else {
        return None;
    };

    let full = &graph.type_of(like).shape;
    let source = graph.type_of(node.inputs[0]);
    let sizes: Vec<usize> = kept.iter().map(|&a| full[a]).collect();
    let every: Vec<usize> = (0..full.len()).collect();

    let ones = (0..full.len())
        .map(|a| if kept.contains(&a) { full[a] } else { 1 })
        .collect::<Vec<_>>();

    let along = (source.shape == sizes && *broadcast_dimensions == kept)
        || (source.shape == ones && *broadcast_dimensions == every);

    (shape == full && source.dtype.is_float() && along).then_some(node.inputs[0])
}

fn strip(graph: &Graph, uses: &Uses, v: Var, kept: &[usize]) -> Option<Stripped> {
    let k = uses.producer[v]?;
    let node = &graph.nodes()[k];
    let float = |u: Var| graph.type_of(u).dtype.is_float();

    match node.primitive {
        Primitive::Mul => {
            let [a, b] = node.inputs[..] else { return None };

            if let Some(f) = factor(graph, uses, b, v, kept) {
                return Some((Expr::Old(a), (f, false, k)));
            }

            if let Some(f) = factor(graph, uses, a, v, kept) {
                return Some((Expr::Old(b), (f, false, k)));
            }

            if let Some((e, f)) = strip(graph, uses, a, kept) {
                return Some((Expr::Mul(Box::new(e), b, k), f));
            }

            let (e, f) = strip(graph, uses, b, kept)?;
            Some((Expr::Mul(Box::new(e), a, k), f))
        }
        Primitive::Div => {
            let [a, b] = node.inputs[..] else { return None };

            if let Some(f) = factor(graph, uses, b, v, kept) {
                return Some((Expr::Old(a), (f, true, k)));
            }

            let (e, f) = strip(graph, uses, a, kept)?;
            Some((Expr::Div(Box::new(e), b, k), f))
        }
        Primitive::Cast { new_dtype } if float(node.inputs[0]) && new_dtype.is_float() => {
            let (e, f) = strip(graph, uses, node.inputs[0], kept)?;
            Some((Expr::Cast(Box::new(e), new_dtype, k), f))
        }
        Primitive::Neg => {
            let (e, f) = strip(graph, uses, node.inputs[0], kept)?;
            Some((Expr::Neg(Box::new(e), k), f))
        }
        _ => None,
    }
}

fn emit(out: &mut Graph, graph: &Graph, map: &[Var], e: &Expr) -> Var {
    let apply = |out: &mut Graph, k: usize, p: Primitive, ins: &[Var]| {
        out.set_origin(&graph.nodes()[k]);
        out.apply(p, ins).expect("well typed")
    };

    match e {
        Expr::Old(v) => map[*v],
        Expr::Mul(e, b, k) => {
            let a = emit(out, graph, map, e);
            apply(out, *k, Primitive::Mul, &[a, map[*b]])
        }
        Expr::Div(e, b, k) => {
            let a = emit(out, graph, map, e);
            apply(out, *k, Primitive::Div, &[a, map[*b]])
        }
        Expr::Cast(e, dtype, k) => {
            let a = emit(out, graph, map, e);
            apply(out, *k, Primitive::Cast { new_dtype: *dtype }, &[a])
        }
        Expr::Neg(e, k) => {
            let a = emit(out, graph, map, e);
            apply(out, *k, Primitive::Neg, &[a])
        }
    }
}

/// Only strips when every reader is a matmul reading it with the same kept axes.
fn stripped(graph: &Graph, uses: &Uses, k: usize, side: usize) -> Option<Stripped> {
    let nodes = graph.nodes();
    let (node, v) = (&nodes[k], nodes[k].inputs[side]);
    let axes = kept(graph, node, side);

    let alike = |&r: &usize| {
        let reader = &nodes[r];
        plain(graph, reader) && reader.inputs[side] == v && kept(graph, reader, side) == axes
    };

    let only_matmuls = !graph.outputs().contains(&v) && uses.readers[v].iter().all(alike);

    only_matmuls.then(|| strip(graph, uses, v, &axes)).flatten()
}

fn spread(
    out: &mut Graph,
    graph: &Graph,
    map: &[Var],
    (factor, side, kept): (Var, usize, &[usize]),
    shape: &[usize],
    dtype: DType,
) -> Var {
    let apply = |out: &mut Graph, p: Primitive, ins: &[Var]| out.apply(p, ins).expect("well typed");
    let source = graph.type_of(factor);
    let rows = shape.len() - 1;
    let mut f = map[factor];

    if source.dtype != dtype {
        f = apply(out, Primitive::Cast { new_dtype: dtype }, &[f]);
    }

    let at: Vec<usize> = match side {
        0 => (0..rows).collect(),
        _ => vec![rows],
    };

    // `[rows..., 1]` broadcasts directly; other rank-preserving factors reshape to `kept` first.
    let leading = side == 0 && kept.iter().copied().eq(0..rows);

    let dims = match source.shape.len() == kept.len() {
        true => at,
        false if leading => (0..=rows).collect(),
        false => {
            let new_sizes = at.iter().map(|&a| shape[a]).collect();
            f = apply(out, Primitive::Reshape { new_sizes }, &[f]);
            at
        }
    };

    let broadcast = Primitive::BroadcastInDim {
        shape: shape.to_vec(),
        broadcast_dimensions: dims,
    };

    apply(out, broadcast, &[f])
}

fn crosses_tiles(graph: &Graph, uses: &Uses, f: Var, tile: usize) -> bool {
    let nodes = graph.nodes();
    let (mut stack, mut seen) = (vec![f], vec![false; graph.types.len()]);

    while let Some(v) = stack.pop() {
        let Some(p) = uses.producer[v].filter(|_| !std::mem::replace(&mut seen[v], true)) else {
            continue;
        };

        let node = &nodes[p];

        if let Primitive::ReduceSum { axes, .. } | Primitive::ReduceMax { axes } = &node.primitive {
            let x = graph.type_of(node.inputs[0]);
            let last = x.shape.len().saturating_sub(1);

            if *axes == [last] && x.shape.get(last).is_some_and(|&n| n > tile) {
                return true;
            }
        }

        stack.extend(&node.inputs);
    }

    false
}

pub(crate) struct LinearReordering {
    /// Widest row held in one GEMM tile; `None` moves factors of every row.
    pub(crate) tile: Option<usize>,
}

impl<D> CompilerPass<DeviceModule<'_, D>> for LinearReordering {
    fn name(&self) -> &'static str {
        "linear_reordering"
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        let graph = m.graph();
        let tile = self.tile;

        let nodes = graph.nodes();

        let mut uses = Uses {
            producer: vec![None; graph.types.len()],
            readers: vec![Vec::new(); graph.types.len()],
        };

        for (i, node) in nodes.iter().enumerate() {
            uses.producer[node.output] = Some(i);

            for &v in &node.inputs {
                uses.readers[v].push(i);
            }
        }

        let reordered: Vec<[Option<Stripped>; 2]> = (0..nodes.len())
            .map(|k| match plain(graph, &nodes[k]) {
                true => [0, 1].map(|side| {
                    stripped(graph, &uses, k, side).filter(|(_, (f, _, _))| {
                        tile.is_none_or(|tile| crosses_tiles(graph, &uses, *f, tile))
                    })
                }),
                false => [None, None],
            })
            .collect();

        if reordered.iter().flatten().all(Option::is_none) {
            return Ok(());
        }

        let mut out = Graph::new();
        let mut map: Vec<Var> = vec![usize::MAX; graph.types.len()];

        for &v in graph.inputs() {
            map[v] = out.input(graph.type_of(v).clone());
        }

        for (k, node) in nodes.iter().enumerate() {
            out.set_origin(node);

            if reordered[k].iter().all(Option::is_none) {
                let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();

                map[node.output] = out
                    .apply(node.primitive.clone(), &inputs)
                    .expect("well typed");

                continue;
            }

            let Primitive::DotGeneral {
                accum_dtype,
                output_dtype,
                ..
            } = &node.primitive
            else {
                unreachable!("a matmul")
            };

            let mut dot = node.primitive.clone();

            if let Primitive::DotGeneral { output_dtype, .. } = &mut dot {
                *output_dtype = *accum_dtype;
            }

            let operands = [0, 1].map(|side| match &reordered[k][side] {
                Some((e, _)) => emit(&mut out, graph, &map, e),
                None => map[node.inputs[side]],
            });

            let shape = graph.type_of(node.output).shape.clone();
            out.set_origin(node);
            let mut v = out.apply(dot, &operands).expect("well typed");

            for (side, s) in reordered[k].iter().enumerate() {
                let Some((_, (f, divide, at))) = s else {
                    continue;
                };

                out.set_origin(&nodes[*at]);
                let axes = kept(graph, node, side);
                let f = spread(
                    &mut out,
                    graph,
                    &map,
                    (*f, side, &axes),
                    &shape,
                    *accum_dtype,
                );
                let op = if *divide {
                    Primitive::Div
                } else {
                    Primitive::Mul
                };
                v = out.apply(op, &[v, f]).expect("well typed");
            }

            if output_dtype != accum_dtype {
                let cast = Primitive::Cast {
                    new_dtype: *output_dtype,
                };

                out.set_origin(node);
                v = out.apply(cast, &[v]).expect("well typed");
            }

            map[node.output] = v;
        }

        let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
        out.set_outputs(&outputs).expect("values of the graph");

        *m.graph_mut() = out.prune().0;
        Ok(())
    }
}
