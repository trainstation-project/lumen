use crate::codegen::devices::mps::*;
use crate::codegen::devices::mps::{Kernel as Request, request};
use crate::graph_compiler::device::DeviceModule;

impl super::Attentions for DeviceModule<'_, Mps> {
    fn scalars(&self) -> Vec<crate::graph::Var> {
        self.scalars
            .iter()
            .map(|&i| self.graph.inputs()[i])
            .collect()
    }

    fn kernel(&mut self) -> String {
        request(Request::Attention)
    }
}
