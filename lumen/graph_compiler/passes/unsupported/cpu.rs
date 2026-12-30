use crate::graph::{Graph, Primitive};
use crate::graph_compiler::device::Cpu;

impl super::Supports for Cpu {
    fn check(graph: &Graph) -> Result<(), String> {
        match graph
            .nodes()
            .iter()
            .find(|n| matches!(n.primitive, Primitive::PallasCall { .. }))
        {
            Some(n) => Err(format!(
                "{}: a lumen.kernels.pallas kernel runs on a TPU, not the CPU",
                n.primitive.name()
            )),
            None => Ok(()),
        }
    }
}
