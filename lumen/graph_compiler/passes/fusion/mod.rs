use super::names::FUSION;
use crate::graph::{Graph, Node, Primitive, Var};
use crate::graph_compiler::CompilerConfig;
use crate::graph_compiler::passes::diamonds::Row;
pub(crate) use crate::graph_compiler::{constant, elementwise, label};

mod analysis;
mod cpu;
mod cuda;
mod dot_epilogues;
mod emit;
mod hosts;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
mod reduction_epilogues;
mod rows;
mod tpu;
mod triton;

#[derive(Clone, Copy)]
pub(crate) struct Backend {
    pub fusible: fn(&Graph, &Node) -> bool,
    pub max_inputs: usize,
    pub max_aux: usize,
    pub multi_output_fusion: bool,
    pub reduction_epilogues: bool,
    pub contraction_epilogues: bool,
    pub dot_epilogue: fn(&Graph, &Node) -> bool,
    pub expansion: fn(&Graph, &Node, &Node) -> bool,
    pub row_dot: fn(&Graph) -> bool,
    /// Allow distance-1 `SwapPairs` (threads hold adjacent elements side by side).
    pub swap_epilogues: bool,
    pub combine_epilogues: bool,
    pub update_epilogues: bool,
}

impl Backend {
    pub(crate) fn new(fusible: fn(&Graph, &Node) -> bool, config: &CompilerConfig) -> Self {
        Backend {
            fusible,
            max_inputs: usize::MAX,
            max_aux: 4,
            multi_output_fusion: config.multi_output_fusion,
            reduction_epilogues: false,
            contraction_epilogues: config.contraction_epilogues,
            dot_epilogue: |_, _| true,
            expansion: |graph, dot, concat| {
                crate::codegen::regions::expansion(graph, dot, concat).is_some()
            },
            row_dot: |_| false,
            swap_epilogues: false,
            combine_epilogues: false,
            update_epilogues: false,
        }
    }
}

fn is_reduction(node: &Node) -> bool {
    matches!(
        node.primitive,
        Primitive::ReduceSum { .. } | Primitive::ReduceMax { .. }
    )
}

fn expensive(graph: &Graph, node: &Node) -> bool {
    use Primitive::*;

    match node.primitive {
        Exp | Log | Sqrt | Tanh | Logistic => true,
        Div => graph.type_of(node.output).dtype.is_float(),
        _ => false,
    }
}

pub(crate) fn fuse(
    graph: &Graph,
    rows: &[Row],
    scalars: &[Var],
    backend: &Backend,
    kernel: impl FnMut(&Graph, &[bool]) -> String,
) -> Graph {
    let mut a = analysis::Analysis::new(graph, backend.fusible);
    let rows = rows::extended(&a, rows);
    let dots = dot_epilogues::dot_epilogues(&a, &rows, backend);

    // An update an epilogue writes through joins its fusion; any other stays a kernel of its own.
    for &u in &dots.updates {
        a.fusible[u] = true;
    }

    let reductions = reduction_epilogues::reduction_epilogues(&a, &rows, backend, &dots);
    let mut root = hosts::roots(&a, &rows, &reductions, &dots);
    let mut host = hosts::hosts(&a, &rows, backend, &root, &reductions, &dots);
    let mut fusions = emit::fusions(&a, backend, &mut root, &mut host);

    emit::row_dots(
        &a,
        &rows,
        backend,
        &dots,
        &mut root,
        &mut host,
        &mut fusions,
    );

    emit::emitted(
        &a,
        scalars,
        &root,
        &host,
        &fusions,
        &dots,
        &reductions,
        kernel,
    )
}

pub(crate) trait Fuses: Sized {
    fn fuse(m: &mut crate::graph_compiler::device::DeviceModule<'_, Self>) -> Result<(), String>;
}

pub(crate) struct Fusion;

impl<D: Fuses>
    crate::graph_compiler::passes::CompilerPass<crate::graph_compiler::device::DeviceModule<'_, D>>
    for Fusion
{
    fn name(&self) -> &'static str {
        FUSION
    }

    fn apply(
        &mut self,
        m: &mut crate::graph_compiler::device::DeviceModule<'_, D>,
    ) -> Result<(), String> {
        D::fuse(m)
    }
}
