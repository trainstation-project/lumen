use crate::graph_compiler::device::Cuda;

impl super::Merges for Cuda {
    const LEAST: usize = usize::MAX;
}
