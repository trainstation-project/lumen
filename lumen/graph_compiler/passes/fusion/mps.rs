//! MPS's fusion: the shared fusion with its kernels' limits and names.

use crate::codegen::devices::mps::{Kernel, request};
use crate::codegen::fusion::mps::fusible;
use crate::graph::{Graph, Node, Primitive, Var};
use crate::graph_compiler::CompilerConfig;
use crate::graph_compiler::device::{DeviceModule, Mps};
use crate::graph_compiler::passes::diamonds::Row;
use crate::graph_compiler::passes::fusion::{self as shared, Backend};

/// The shared fusion's view of Metal: its kernels bind at most 29 buffers, a GEMM epilogue
/// writes at most 4 extra outputs, and the GEMM shapes the Metal kernels take. A GEMM joins a row
/// wider than one tile only with `linear_reordering`: otherwise the combine reads the rows back,
/// as a row kernel after the GEMM would, and the split saves nothing.
fn backend(config: &CompilerConfig) -> Backend {
    let row_dot: fn(&Graph) -> bool = match config.linear_reordering {
        true => |body| crate::codegen::dot_general::mps::row_dot(body).is_some(),
        false => |body| {
            crate::codegen::dot_general::mps::row_dot(body).is_some()
                && crate::codegen::row::mps::row_shape(body).1
                    <= crate::codegen::dot_general::mps::ROW_TILE
        },
    };

    Backend {
        fusible,
        max_inputs: 29,
        max_aux: 4,
        multi_output_fusion: config.multi_output_fusion,
        reduction_epilogues: config.reduction_epilogues,
        contraction_epilogues: config.contraction_epilogues,
        dot_epilogue: |_, _| true,
        expansion: |graph, dot, concat| {
            crate::codegen::regions::expansion(graph, dot, concat).is_some()
        },
        row_dot,
        // The Metal GEMM's epilogue functor sees one element, not a thread's pair.
        swap_epilogues: false,
        combine_epilogues: false,
        update_epilogues: false,
    }
}

/// Fuses `graph` for Metal under `config`, given its normalization `rows` and by-value `scalars`;
/// `kernel` names each fusion body's kernel.
pub(crate) fn fuse(
    graph: &Graph,
    rows: &[Row],
    scalars: &[Var],
    config: &CompilerConfig,
    kernel: impl FnMut(&Graph, &[bool]) -> String,
) -> Graph {
    shared::fuse(graph, rows, scalars, &backend(config), kernel)
}

/// MPS's fusion (the `fusion` pass): the shared fusion with Metal's limits. MPS fuses only with `fuse`;
/// it merges kernels in the `horizontal_fusion` pass, as the other backends do.
impl super::Fuses for Mps {
    /// Fuses the graph, repeating until every by-value scalar is read only by fusions.
    fn fuse(m: &mut DeviceModule<'_, Mps>) -> Result<(), String> {
        let config = &m.options.config;

        // Dropping a scalar that some unfused node reads changes kernel signatures, so fuse again from scratch.
        let graph = loop {
            let mut kernel = |_: &Graph, _: &[bool]| request(Kernel::Fusion);

            let vars: Vec<Var> = m.scalars.iter().map(|&i| m.graph.inputs()[i]).collect();
            let fused = fuse(&m.graph, &m.rows, &vars, config, &mut kernel);

            let unfused = |&i: &usize| {
                let v = fused.inputs()[i];
                let read = |n: &&Node| n.inputs.contains(&v);
                let mut readers = fused.nodes().iter().filter(read);

                readers.any(|n| !matches!(n.primitive, Primitive::Fusion { .. }))
                    || fused.outputs().contains(&v)
            };

            let before = m.scalars.len();
            m.scalars.retain(|i| !unfused(i));

            if m.scalars.len() == before {
                break fused;
            }
        };

        m.graph = graph;
        m.rows.clear();
        Ok(())
    }
}

