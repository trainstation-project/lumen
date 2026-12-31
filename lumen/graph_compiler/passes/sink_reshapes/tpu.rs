use crate::graph_compiler::device::{DeviceModule, Tpu};
use crate::graph_compiler::passes::cse::Cse;
use crate::graph_compiler::passes::{CompilerPass, Module};

impl super::Sinks for Tpu {
    fn apply(m: &mut DeviceModule<'_, Self>) -> Result<(), String> {
        if let Some(graph) = super::sunk(m.graph()) {
            *m.graph_mut() = graph;
            // Deduplicate tables/signs rebuilt per chain.
            Cse.apply(m)?;
        }

        Ok(())
    }
}
