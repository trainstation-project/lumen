use crate::codegen::devices::tpu::Tpu;
use crate::codegen::row::tpu::{Kind, kinds, unflattened};
use crate::graph_compiler::device::DeviceModule;

impl super::FullRows for Tpu {
    fn full(body: &crate::graph::Graph, at: usize) -> bool {
        unflattened(body) && kinds(body).is_some_and(|kinds| kinds[body.inputs()[at]] == Kind::Full)
    }

    fn apply(m: &mut DeviceModule<'_, Self>) -> Result<(), String> {
        super::apply(m)
    }
}
