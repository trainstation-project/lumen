use crate::codegen::devices::triton::Triton;
use crate::graph_compiler::device::DeviceModule;

impl super::Attentions for DeviceModule<'_, Triton> {
    fn scalars(&self) -> Vec<crate::graph::Var> {
        crate::graph_compiler::positions(&self.options.scalars)
            .into_iter()
            .map(|i| self.graph.inputs()[i])
            .collect()
    }

    fn kernel(&mut self) -> String {
        super::FORWARD.into()
    }
}
