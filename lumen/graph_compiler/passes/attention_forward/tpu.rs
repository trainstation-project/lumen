use crate::codegen::devices::tpu::Tpu;
use crate::graph_compiler::device::DeviceModule;

impl super::Attentions for DeviceModule<'_, Tpu> {
    fn epilogues(&self) -> super::Epilogues {
        super::Epilogues {
            leaves: |graph, v| graph.type_of(v).shape.is_empty(),
            reshaped: true,
            transposed: false,
        }
    }

    fn scalars(&self) -> Vec<crate::graph::Var> {
        Vec::new()
    }

    fn kernel(&mut self) -> String {
        super::FORWARD.into()
    }

    fn runtime_offsets(&self) -> bool {
        true
    }
}
