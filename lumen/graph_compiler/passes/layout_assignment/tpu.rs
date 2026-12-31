use crate::codegen::devices::tpu::Tpu;
use crate::graph::{Graph, TensorType};

impl super::Forms for Tpu {
    fn takes(name: &str, body: &Graph) -> bool {
        match name {
            crate::graph_compiler::passes::attention_forward::FORWARD
            | crate::graph_compiler::passes::attention_backward::BACKWARD => {
                crate::codegen::attention::tpu::kernel(name, body).is_ok()
            }
            crate::codegen::fusion::ROW => crate::codegen::row::tpu::fits(body),
            crate::codegen::fusion::ELEMENTWISE => {
                crate::codegen::elementwise::tpu::grid::plan(body, 0).is_ok()
            }
            _ => false,
        }
    }

    fn bytes(t: &TensorType) -> usize {
        crate::device::tpu::layout::bytes(t.dtype, &t.shape).unwrap_or(usize::MAX)
    }

    fn rewrite(graph: &mut Graph) {
        *graph = super::assign::<Self>(graph);
    }
}
