use crate::codegen::devices::tpu::Tpu;
use crate::graph_compiler::device::DeviceModule;

/// Each attention backward runs as a dK/dV kernel and a dQ kernel.
impl super::AttentionBackwards for DeviceModule<'_, Tpu> {
    /// None: the TPU backward runs dK/dV and dQ as separate kernels.
    fn together(&self) -> impl Fn(&super::Backward) -> bool + 'static {
        |_| false
    }

    fn backward_kernel(&mut self) -> String {
        "flash_attention_backward".into()
    }
}
