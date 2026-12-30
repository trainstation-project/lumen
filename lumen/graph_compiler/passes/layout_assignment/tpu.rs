//! TPU's answers to `layout_assignment`: its kernels' own checks of a body reading or writing through a chain, and its
//! tiled layout's bytes.

use crate::codegen::devices::tpu::Tpu;
use crate::graph::{Graph, TensorType};

/// The attention kernels (`codegen::attention::tpu::kernel`), the row kernel (`codegen::row::tpu::fits`) and the
/// elementwise grid (`codegen::elementwise::tpu::grid::plan`) say whether they take a body; other kernels take none.
impl super::Forms for Tpu {
    /// Whether the kernel running fusion `name` takes `body`.
    fn takes(name: &str, body: &Graph) -> bool {
        match name {
            crate::graph_compiler::passes::attention::FORWARD
            | crate::graph_compiler::passes::attention::BACKWARD => {
                crate::codegen::attention::tpu::kernel(name, body).is_ok()
            }
            crate::codegen::fusion::ROW => crate::codegen::row::tpu::fits(body),
            crate::codegen::fusion::ELEMENTWISE => {
                crate::codegen::elementwise::tpu::grid::plan(body, 0).is_ok()
            }
            _ => false,
        }
    }

    /// The bytes of `t` laid out in TPU tiles, or none for a type no TPU stores.
    fn bytes(t: &TensorType) -> usize {
        crate::device::tpu::layout::bytes(t.dtype, &t.shape).unwrap_or(usize::MAX)
    }
}
