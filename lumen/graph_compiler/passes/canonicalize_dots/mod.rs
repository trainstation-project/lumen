mod cpu;
mod cuda;
#[cfg(lumen_mps_linked)]
mod mps;
mod tpu;
mod triton;

use crate::graph::ir::primitive::free_dims;
use crate::graph::{Graph, Primitive, TensorType, Var};
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::{CompilerPass, Module};

pub(crate) type Readable = fn(&Primitive, [&TensorType; 2], usize) -> bool;
pub(crate) type Flatten = fn(&Primitive, [&TensorType; 2]) -> bool;

pub(crate) struct MatmulOrder {
    pub lhs: Vec<usize>,
    pub rhs: Vec<usize>,
    pub lhs_split: (usize, usize),
    pub rhs_split: (usize, usize),
}

pub(crate) fn matmul_order(p: &Primitive, lhs_rank: usize, rhs_rank: usize) -> MatmulOrder {
    let Primitive::DotGeneral {
        lhs_contracting,
        rhs_contracting,
        lhs_batch,
        rhs_batch,
        ..
    } = p
    else {
        unreachable!("a dot_general")
    };

    let lhs_used = [lhs_batch.as_slice(), lhs_contracting].concat();
    let rhs_used = [rhs_batch.as_slice(), rhs_contracting].concat();
    let lhs_free: Vec<usize> = free_dims(lhs_rank, &lhs_used).collect();
    let rhs_free: Vec<usize> = free_dims(rhs_rank, &rhs_used).collect();
    let (nb, nk) = (lhs_batch.len(), lhs_contracting.len());

    MatmulOrder {
        lhs: [lhs_batch.as_slice(), &lhs_free, lhs_contracting].concat(),
        rhs: [rhs_batch.as_slice(), rhs_contracting, &rhs_free].concat(),
        lhs_split: (nb, nb + lhs_free.len()),
        rhs_split: (nb, nb + nk),
    }
}

pub(crate) trait DotLayouts {
    fn readable(
        dot: &crate::graph::Primitive,
        operands: [&crate::graph::TensorType; 2],
        k: usize,
    ) -> bool;

    fn flatten(_dot: &crate::graph::Primitive, _operands: [&crate::graph::TensorType; 2]) -> bool {
        false
    }
}

pub(crate) struct CanonicalizeDots {
    pub readable: Readable,
    pub flatten: Flatten,
}

impl CanonicalizeDots {
    pub(crate) fn of<D: DotLayouts>() -> Self {
        CanonicalizeDots {
            readable: D::readable,
            flatten: D::flatten,
        }
    }
}

impl<D: DotLayouts> CompilerPass<DeviceModule<'_, D>> for CanonicalizeDots {
    fn name(&self) -> &'static str {
        crate::graph_compiler::passes::names::CANONICALIZE_DOTS
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        let graph = m.graph();
        let (readable, flatten) = (self.readable, self.flatten);

        let mut out = Graph::new();
        let mut map: Vec<Var> = vec![0; graph.types.len()];
        let mut changed = false;

        for &v in graph.inputs() {
            map[v] = out.input(graph.type_of(v).clone());
        }

        for node in graph.nodes() {
            out.set_origin(node);
            let mut inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();
            let mut reshape_out: Option<Vec<usize>> = None;

            let primitive = match &node.primitive {
                p @ Primitive::DotGeneral {
                    lhs_contracting,
                    rhs_contracting,
                    lhs_batch,
                    rhs_batch,
                    accum_dtype,
                    output_dtype,
                } => {
                    let (lhs, rhs) = (graph.type_of(node.inputs[0]), graph.type_of(node.inputs[1]));
                    let order = matmul_order(p, lhs.shape.len(), rhs.shape.len());
                    let (mut lc, mut rc) = (lhs_contracting.clone(), rhs_contracting.clone());
                    let (mut lb, mut rb) = (lhs_batch.clone(), rhs_batch.clone());

                    let mut transposed = |input: &mut Var, permutation: &[usize]| -> bool {
                        if permutation.iter().enumerate().all(|(i, &d)| i == d) {
                            return false;
                        }

                        let t = Primitive::Transpose {
                            permutation: permutation.to_vec(),
                        };

                        *input = out
                            .apply(t, &[*input])
                            .expect("a permutation of its dimensions");

                        true
                    };

                    if flatten(p, [lhs, rhs]) {
                        transposed(&mut inputs[0], &order.lhs);
                        transposed(&mut inputs[1], &order.rhs);
                        changed = true;

                        let prod = |shape: &[usize], dims: &[usize]| -> usize {
                            dims.iter().map(|&d| shape[d]).product()
                        };

                        let (ls, lf) = order.lhs_split;
                        let (_, rf) = order.rhs_split;
                        let b = prod(&lhs.shape, &order.lhs[..ls]);
                        let m = prod(&lhs.shape, &order.lhs[ls..lf]);
                        let k = prod(&lhs.shape, &order.lhs[lf..]);
                        let n = prod(&rhs.shape, &order.rhs[rf..]);
                        let batched = !lhs_batch.is_empty();

                        let (lhs_target, rhs_target, dot_out) = if batched {
                            (vec![b, m, k], vec![b, k, n], vec![b, m, n])
                        } else {
                            (vec![m, k], vec![k, n], vec![m, n])
                        };

                        let mut reshaped = |input: &mut Var, target: Vec<usize>| {
                            if out.type_of(*input).shape != target {
                                *input = out
                                    .apply(Primitive::Reshape { new_sizes: target }, &[*input])
                                    .expect("a reshape of the same elements");
                            }
                        };

                        reshaped(&mut inputs[0], lhs_target);
                        reshaped(&mut inputs[1], rhs_target);

                        let orig_out = &graph.type_of(node.output).shape;

                        if *orig_out != dot_out {
                            reshape_out = Some(orig_out.clone());
                        }

                        if batched {
                            lb = vec![0];
                            rb = vec![0];
                            lc = vec![2];
                            rc = vec![1];
                        } else {
                            lb = Vec::new();
                            rb = Vec::new();
                            lc = vec![1];
                            rc = vec![0];
                        }
                    } else {
                        if !readable(p, [lhs, rhs], 0) && transposed(&mut inputs[0], &order.lhs) {
                            changed = true;
                            let (i, j) = order.lhs_split;
                            (lb, lc) = ((0..i).collect(), (j..order.lhs.len()).collect());
                        }

                        if !readable(p, [lhs, rhs], 1) && transposed(&mut inputs[1], &order.rhs) {
                            changed = true;
                            let (i, j) = order.rhs_split;
                            (rb, rc) = ((0..i).collect(), (i..j).collect());
                        }
                    }

                    Primitive::DotGeneral {
                        lhs_contracting: lc,
                        rhs_contracting: rc,
                        lhs_batch: lb,
                        rhs_batch: rb,
                        accum_dtype: *accum_dtype,
                        output_dtype: *output_dtype,
                    }
                }
                p => p.clone(),
            };

            let mut v = out
                .apply(primitive, &inputs)
                .expect("a rewrite keeps the node's type");

            if let Some(new_sizes) = reshape_out {
                v = out
                    .apply(Primitive::Reshape { new_sizes }, &[v])
                    .expect("a reshape of the dot's output");
            }

            out.set_label(v, node.label);
            map[node.output] = v;
        }

        if !changed {
            return Ok(());
        }

        let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
        out.set_outputs(&outputs).expect("values of the graph");

        *m.graph_mut() = out;
        Ok(())
    }
}
