use crate::graph_compiler::device::Tpu;

impl super::Merges for Tpu {
    const LEAST: usize = 1;
}
