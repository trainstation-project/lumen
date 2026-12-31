use super::{Pass, Passes};
use crate::graph_compiler::CompilerConfig;
use crate::graph_compiler::device::{Cuda, DeviceModule};

impl Passes for Cuda {
    fn passes<'a>(config: &CompilerConfig) -> Vec<Pass<DeviceModule<'a, Cuda>>> {
        let mut config = config.clone();
        config.fused_linear_cross_entropy = false;
        config.linear_reordering = false;

        super::gpu::passes::<Cuda>(&config, crate::codegen::fusion::cuda::fusible, 8, 1)
    }
}
