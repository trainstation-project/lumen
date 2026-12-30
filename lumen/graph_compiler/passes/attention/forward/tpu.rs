use crate::codegen::devices::tpu::Tpu;
use crate::graph_compiler::device::DeviceModule;

/// Flash-attention matching for TPU: scalar epilogue leaves, no extra scalars, runtime offsets for decode.
impl super::Attentions for DeviceModule<'_, Tpu> {
    /// Epilogues reading only scalar leaves, through reshapes but not transposes.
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
        "flash_attention".into()
    }

    fn runtime_offsets(&self) -> bool {
        true
    }
}
