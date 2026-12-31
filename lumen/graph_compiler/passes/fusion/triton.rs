use crate::codegen::fusion::triton::fusible;
use crate::codegen::fusion::triton::named;
use crate::graph::Var;
use crate::graph_compiler::device::{DeviceModule, Triton};
use crate::graph_compiler::passes::fusion::{Backend, fuse};

fn backend(m: &DeviceModule<'_, Triton>) -> Backend {
    let config = &m.options.config;

    Backend {
        reduction_epilogues: config.reduction_epilogues,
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
