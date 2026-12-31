use crate::codegen::dot_general::triton::gemv_body;
use crate::codegen::dot_general::triton::row::{dot_row_fits, row_dot};
use crate::codegen::fusion::triton::fusible;
use crate::codegen::fusion::triton::named;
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
        reduction_epilogues: config.reduction_epilogues,
        row_dot,
        swap_epilogues: true,
        combine_epilogues: true,
        update_epilogues: true,
        ..Backend::new(fusible, config)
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
