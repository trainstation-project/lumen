use super::{Pass, Passes};
use crate::graph_compiler::CompilerConfig;
use crate::graph_compiler::device::{DeviceModule, Tpu};
use crate::graph_compiler::passes::merge_dots_forward::Target;

impl Passes for Tpu {
    /// TPU merges forward dots late over whole vector lanes and always runs `Fusion`.
    fn passes<'a>(config: &CompilerConfig) -> Vec<Pass<DeviceModule<'a, Tpu>>> {
        let mut config = config.clone();
        config.fused_linear_cross_entropy = false;
        config.linear_reordering = false;

        let target = Target {
            reads: |_, _| true,
            views: false,
            lanes: crate::device::tpu::layout::lanes(),
            columns: 1,
        };

        super::passes::<Tpu>(&config, target, 1, true, true)
    }
}
