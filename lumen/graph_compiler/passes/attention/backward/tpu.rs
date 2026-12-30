use crate::codegen::devices::tpu::Tpu;
use crate::graph_compiler::device::DeviceModule;

impl super::AttentionBackwards for DeviceModule<'_, Tpu> {
    fn together(&self) -> impl Fn(&super::Backward) -> bool + 'static {
        |_| false
    }

    fn backward_kernel(&mut self) -> String {
        super::BACKWARD.into()
    }
}
