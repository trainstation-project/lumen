use crate::graph_compiler::device::{Cpu, DeviceModule};

impl super::Fuses for Cpu {
    fn fuse(_: &mut DeviceModule<'_, Self>) -> Result<(), String> {
        Ok(())
    }
}
