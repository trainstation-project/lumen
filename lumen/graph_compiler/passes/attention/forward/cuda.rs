use crate::graph_compiler::device::{Cuda, DeviceModule};

impl super::Attentions for DeviceModule<'_, Cuda> {
    fn contraction_epilogues(&self) -> bool {
        false
    }

    fn scalars(&self) -> Vec<crate::graph::Var> {
        Vec::new()
    }

    fn kernel(&mut self) -> String {
        super::FORWARD.into()
    }

    fn runtime_offsets(&self) -> bool {
        false
    }

    fn supports(&self) -> super::Supports {
        crate::codegen::attention::cuda::supports
    }
}
