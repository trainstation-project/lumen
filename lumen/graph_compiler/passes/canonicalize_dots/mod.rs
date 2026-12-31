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
}

pub(crate) struct CanonicalizeDots {
    pub readable: Readable,
}

impl CanonicalizeDots {
    pub(crate) fn of<D: DotLayouts>() -> Self {
        CanonicalizeDots {
            readable: D::readable,
        }
    }
}

impl<D: DotLayouts> CompilerPass<DeviceModule<'_, D>> for CanonicalizeDots {
    fn name(&self) -> &'static str {
        crate::graph_compiler::passes::names::CANONICALIZE_DOTS
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        let graph = m.graph();
        let readable = self.readable;

        let mut out = Graph::new();
        let mut map: Vec<Var> = vec![0; graph.types.len()];
        let mut transposes = false;

        for &v in graph.inputs() {
            map[v] = out.input(graph.type_of(v).clone());
        }

        for node in graph.nodes() {
            out.set_origin(node);
            let mut inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();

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

                    let mut transposed = |input: &mut Var, permutation: &[usize]| {
                        let t = Primitive::Transpose {
                            permutation: permutation.to_vec(),
                        };

                        *input = out
                            .apply(t, &[*input])
                            .expect("a permutation of its dimensions");
                    };

                    if !readable(p, [lhs, rhs], 0) {
                        transposes = true;
                        transposed(&mut inputs[0], &order.lhs);
                        let (i, j) = order.lhs_split;
                        (lb, lc) = ((0..i).collect(), (j..order.lhs.len()).collect());
                    }

                    if !readable(p, [lhs, rhs], 1) {
                        transposes = true;
                        transposed(&mut inputs[1], &order.rhs);
                        let (i, j) = order.rhs_split;
                        (rb, rc) = ((0..i).collect(), (i..j).collect());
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

            map[node.output] = out
                .apply(primitive, &inputs)
                .expect("a rewrite keeps the node's type");

            out.set_label(map[node.output], node.label);
        }

        if !transposes {
            return Ok(());
        }

        let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
        out.set_outputs(&outputs).expect("values of the graph");

        *m.graph_mut() = out;
        Ok(())
    }
}
