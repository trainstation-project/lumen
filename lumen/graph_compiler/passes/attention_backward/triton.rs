use crate::codegen::devices::triton::Triton;
use crate::graph_compiler::device::DeviceModule;

impl super::AttentionBackwards for DeviceModule<'_, Triton> {
    fn together(&self) -> impl Fn(&super::Backward) -> bool + 'static {
        let deterministic = self.options.config.deterministic;
        move |_| !deterministic
    }

    fn backward_kernel(&mut self) -> String {
        super::BACKWARD.into()
    }
}
