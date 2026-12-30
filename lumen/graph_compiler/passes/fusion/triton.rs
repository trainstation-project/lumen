use crate::codegen::dot_general::triton::gemv_body;
use crate::codegen::dot_general::triton::row::{dot_row_fits, row_dot};
use crate::codegen::fusion::triton::fusible;
use crate::codegen::fusion::triton::named;
use crate::codegen::regions::expansion;
use crate::graph::{Graph, Var};
use crate::graph_compiler::device::{DeviceModule, Triton};
use crate::graph_compiler::passes::fusion::{Backend, fuse};

fn backend(m: &DeviceModule<'_, Triton>) -> Backend {
    let config = &m.options.config;

    // A matrix-vector product runs on the GEMV kernel, not a row kernel's GEMM.
    let row_dot: fn(&Graph) -> bool = match config.linear_reordering {
        true => |body| row_dot(body).is_some() && !gemv_body(body),
        false => |body| dot_row_fits(body) && !gemv_body(body),
    };

    Backend {
        fusible,
        max_inputs: usize::MAX,
        max_aux: 4,
        multi_output_fusion: config.multi_output_fusion,
        reduction_epilogues: config.reduction_epilogues,
        contraction_epilogues: config.contraction_epilogues,
        dot_epilogue: |_, _| true,
        expansion: |graph, dot, concat| expansion(graph, dot, concat).is_some(),
        row_dot,
        swap_epilogues: true,
        combine_epilogues: true,
        update_epilogues: true,
    }
}

impl super::Fuses for Triton {
    fn fuse(m: &mut DeviceModule<'_, Triton>) -> Result<(), String> {
        let scalars: Vec<Var> = crate::graph_compiler::positions(&m.options.scalars)
            .into_iter()
            .map(|i| m.graph.inputs()[i])
            .collect();

        let backend = backend(m);
        m.graph = fuse(&m.graph, &m.rows, &scalars, &backend, |body, _| named(body));
        m.rows.clear();
        Ok(())
    }
}
