use super::{Pass, Passes};
use crate::graph_compiler::CompilerConfig;
use crate::graph_compiler::device::{Cuda, DeviceModule};
use crate::graph_compiler::passes::merge_dots::Target;

impl Passes for Cuda {
    fn passes<'a>(config: &CompilerConfig) -> Vec<Pass<DeviceModule<'a, Cuda>>> {
        let mut config = config.clone();
        config.fused_linear_cross_entropy = false;
        config.linear_reordering = false;

        let target = Target {
            reads: crate::codegen::fusion::cuda::fusible,
            views: true,
            lanes: 1,
            columns: 8,
        };

        super::gpu::passes::<Cuda>(&config, target, 1, false, false)
    }
}
