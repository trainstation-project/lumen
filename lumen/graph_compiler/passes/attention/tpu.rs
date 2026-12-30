//! TPU's answers to the attention passes: which attentions its kernels run, and how they are named.

use crate::codegen::devices::tpu::Tpu;

/// TPU's attention kernels read and write whole tiles: `attention_layouts` adapts its attention fusions, checking
/// each against `codegen::attention::tpu::kernel`.
impl super::layouts::TiledAttentions for Tpu {
    /// What `codegen::attention::tpu::kernel` makes of the fusion.
    fn check(name: &str, body: &crate::graph::Graph) -> Result<(), String> {
        crate::codegen::attention::tpu::kernel(name, body).map(|_| ())
    }
}
