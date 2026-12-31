mod cpu;
mod cuda;
#[cfg(lumen_mps_linked)]
mod mps;
mod tpu;
mod triton;

use super::names::PLACE_VIEWS;
use crate::codegen::kinds::gemm_dot;
use crate::graph::{Graph, Primitive, TensorType, Var};
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::{CompilerPass, Module};
use crate::tensor::contiguous_strides;

/// `(kernel, dot, operand types, operand k, strides, slice starts) -> bool`.
pub(crate) type ReadsSlice =
    fn(&str, &Primitive, [&TensorType; 2], usize, &[usize], &[usize]) -> bool;

pub(crate) fn place_views(graph: &mut Graph, reads: ReadsSlice) {
    for v in dot_views(graph, reads) {
        let node = graph.nodes.iter_mut().find(|n| n.output == v);

        if let Some(Primitive::Slice { view, .. }) = node.map(|n| &mut n.primitive) {
            *view = true;
        }
    }
}

fn dot_views(graph: &Graph, reads: ReadsSlice) -> Vec<Var> {
    let nodes = graph.nodes();
    let mut views = Vec::new();

    for node in nodes {
        let (Primitive::Slice { start_indices, .. }, &[x]) =
            (&node.primitive, node.inputs.as_slice())
        else {
            continue;
        };

        let v = node.output;

        if graph.outputs().contains(&v) || views.contains(&x) {
            continue;
        }

        let strides = contiguous_strides(&graph.type_of(x).shape);
        let mut readers = nodes.iter().filter(|n| n.inputs.contains(&v)).peekable();
        let read = readers.peek().is_some();

        let in_place = readers.all(|n| match &n.primitive {
            Primitive::DotGeneral { .. } => {
                let operands = [graph.type_of(n.inputs[0]), graph.type_of(n.inputs[1])];
                let kernel = n.primitive.name();

                (0..2).all(|k| {
                    n.inputs[k] != v
                        || reads(kernel, &n.primitive, operands, k, &strides, start_indices)
                })
            }
            Primitive::Fusion { name, body, .. } => (0..n.inputs.len()).all(|k| {
                let read =
                    |dot: &Primitive, operands: [&TensorType; 2], side, strides: &[usize]| {
                        reads(name, dot, operands, side, strides, start_indices)
                    };

                n.inputs[k] != v || fusion_reads_strided(body, k, &strides, read)
            }),
            _ => false,
        });

        if read && in_place {
            views.push(v);
        }
    }

    views
}

pub(crate) fn fusion_reads_strided(
    body: &Graph,
    k: usize,
    strides: &[usize],
    reads: impl Fn(&Primitive, [&TensorType; 2], usize, &[usize]) -> bool,
) -> bool {
    let (Some(dot), Some(&v)) = (gemm_dot(body), body.inputs().get(k)) else {
        return false;
    };

    let side = dot.inputs.iter().position(|&u| u == v);

    let only = body
        .nodes()
        .iter()
        .all(|n| std::ptr::eq(n, dot) || !n.inputs.contains(&v));

    let operands = [body.type_of(dot.inputs[0]), body.type_of(dot.inputs[1])];

    match side {
        Some(side) if only && dot.inputs[0] != dot.inputs[1] => {
            reads(&dot.primitive, operands, side, strides)
        }
        _ => false,
    }
}

pub(crate) trait StridedOperands {
    fn reads_strided(
        dot: &crate::graph::Primitive,
        operands: [&crate::graph::TensorType; 2],
        k: usize,
        strides: &[usize],
    ) -> bool;

    fn reads_slice(
        _kernel: &str,
        dot: &crate::graph::Primitive,
        operands: [&crate::graph::TensorType; 2],
        k: usize,
        strides: &[usize],
        _starts: &[usize],
    ) -> bool {
        Self::reads_strided(dot, operands, k, strides)
    }
}

pub(crate) struct PlaceViews {
    pub reads: ReadsSlice,
}

impl PlaceViews {
    pub(crate) fn of<D: StridedOperands>() -> Self {
        PlaceViews {
            reads: D::reads_slice,
        }
    }
}

impl<D: StridedOperands> CompilerPass<DeviceModule<'_, D>> for PlaceViews {
    fn name(&self) -> &'static str {
        PLACE_VIEWS
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        place_views(m.graph_mut(), self.reads);
        Ok(())
    }
}
