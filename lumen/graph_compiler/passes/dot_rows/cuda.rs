use crate::codegen::dot_general::cuda::row_dot;
use crate::codegen::fusion::DOT_ROW;
use crate::graph_compiler::device::{Cuda, DeviceModule};

impl super::FullRows for Cuda {
    fn apply(m: &mut DeviceModule<'_, Self>) -> Result<(), String> {
        if !m.options.config.contraction_epilogues {
            return Ok(());
        }

        m.graph = super::merge_fusions(
            &m.graph,
            usize::MAX,
            |body| row_dot(body).is_some(),
            |_, _| DOT_ROW.into(),
        );

        Ok(())
    }
}
