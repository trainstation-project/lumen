use crate::graph::Graph;
use crate::graph_compiler::device::{Cpu, DeviceModule};

fn unsupported(_: &Graph, _: &super::Attention) -> bool {
    false
}

impl super::Attentions for DeviceModule<'_, Cpu> {
    fn scalars(&self) -> Vec<crate::graph::Var> {
        Vec::new()
    }

    fn kernel(&mut self) -> String {
        super::FORWARD.into()
    }

    fn supports(&self) -> super::Supports {
        unsupported
    }
}
