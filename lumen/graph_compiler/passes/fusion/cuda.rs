use crate::codegen::dot_general::cuda::epilogue;
use crate::codegen::fusion::cuda::fusible;
use crate::codegen::fusion::{DOT_GENERAL, ELEMENTWISE};
use crate::codegen::kinds::gemm_dot;
use crate::graph::Graph;
use crate::graph_compiler::device::{Cuda, DeviceModule};
use crate::graph_compiler::passes::fusion::{Backend, fuse};

fn backend(m: &DeviceModule<'_, Cuda>) -> Backend {
    Backend {
        dot_epilogue: epilogue,
        ..Backend::new(fusible, &m.options.config)
    }
}

fn named(body: &Graph) -> String {
    match gemm_dot(body) {
        Some(_) => DOT_GENERAL,
        None => ELEMENTWISE,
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
