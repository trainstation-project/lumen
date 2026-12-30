use crate::codegen::devices::triton::Triton;
use crate::graph_compiler::device::DeviceModule;

impl super::Attentions for DeviceModule<'_, Triton> {
    fn contraction_epilogues(&self) -> bool {
        true
    }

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

impl super::AttentionBackwards for DeviceModule<'_, Triton> {
    fn together(&self) -> impl Fn(&super::Backward) -> bool + 'static {
        let deterministic = self.options.config.deterministic;
        move |_| !deterministic
    }

    fn backward_kernel(&mut self) -> String {
        super::BACKWARD.into()
    }
}
