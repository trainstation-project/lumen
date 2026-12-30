use crate::codegen::dot_general::cuda::epilogue;
use crate::codegen::fusion::cuda::fusible;
use crate::codegen::fusion::{DOT_GENERAL, ELEMENTWISE};
use crate::codegen::kinds::gemm_dot;
use crate::codegen::regions::expansion;
use crate::graph::Graph;
use crate::graph_compiler::device::{Cuda, DeviceModule};
use crate::graph_compiler::passes::fusion::{Backend, fuse};

fn backend(m: &DeviceModule<'_, Cuda>) -> Backend {
    let config = &m.options.config;

    Backend {
        fusible,
        max_inputs: usize::MAX,
        max_aux: 4,
        multi_output_fusion: config.multi_output_fusion,
        reduction_epilogues: false,
        contraction_epilogues: config.contraction_epilogues,
        dot_epilogue: epilogue,
        expansion: |graph, dot, concat| expansion(graph, dot, concat).is_some(),
        row_dot: |_| false,
        swap_epilogues: false,
        combine_epilogues: false,
        update_epilogues: false,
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
        m.graph = fuse(&m.graph, &[], &[], &backend, |body, _| named(body));
        Ok(())
    }
}
