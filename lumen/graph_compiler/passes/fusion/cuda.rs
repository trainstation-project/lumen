use crate::codegen::dot_general::cuda::epilogue;
use crate::codegen::fusion::cuda::fusible;
use crate::codegen::fusion::{COMBINE, DOT_GENERAL, ELEMENTWISE};
use crate::codegen::kinds::{combine_root, gemm_dot};
use crate::graph::Graph;
use crate::graph_compiler::device::{Cuda, DeviceModule};
use crate::graph_compiler::passes::fusion::{Backend, fuse};

fn backend(m: &DeviceModule<'_, Cuda>) -> Backend {
    Backend {
        dot_epilogue: epilogue,
        reduction_epilogues: m.options.config.reduction_epilogues,
        combine_epilogues: true,
        ..Backend::new(fusible, &m.options.config)
    }
}

fn named(body: &Graph) -> String {
    match () {
        _ if gemm_dot(body).is_some() => DOT_GENERAL,
        _ if combine_root(body).is_some() => COMBINE,
        _ => ELEMENTWISE,
    }
    .into()
}

impl super::Fuses for Cuda {
    fn fuse(m: &mut DeviceModule<'_, Cuda>) -> Result<(), String> {
        let backend = backend(m);
        m.graph = fuse(&m.graph, &m.rows, &[], &backend, |body, _| named(body));
        m.rows.clear();
        Ok(())
    }
}
