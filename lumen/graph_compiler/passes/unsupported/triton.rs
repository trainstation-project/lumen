use crate::DType;
use crate::codegen::devices::triton::Triton;
use crate::graph::Graph;

impl super::Supports for Triton {
    fn check(graph: &Graph) -> Result<(), String> {
        for node in graph.nodes() {
            let x = graph.type_of(node.inputs.first().copied().unwrap_or(node.output));

            super::check_transcendental(node, x, &[DType::F16, DType::BF16], "Triton")?;
        }

        Ok(())
    }
}
