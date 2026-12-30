use crate::codegen::devices::mps::*;
use crate::codegen::devices::mps::{Kernel as Request, request};
use crate::graph_compiler::device::DeviceModule;

impl super::AttentionBackwards for DeviceModule<'_, Mps> {
    /// Backwards whose dQ fits the dK/dV kernel, unless deterministic mode forbids its atomic dQ accumulation.
    fn together(&self) -> impl Fn(&super::Backward) -> bool + 'static {
        let deterministic = self.options.config.deterministic;
        move |b| {
            !deterministic && crate::codegen::attention::mps::backward_block_with_dq(b).is_some()
        }
    }

    fn backward_kernel(&mut self) -> String {
        request(Request::AttentionBackward)
    }
}
