use crate::codegen::devices::cuda::Cuda;
use crate::codegen::fusion::cuda::fusible;
use crate::graph::{Graph, Primitive};

impl super::Supports for Cuda {
    fn check(graph: &Graph) -> Result<(), String> {
        for node in graph.nodes() {
            let runs = fusible(graph, node)
                || matches!(
                    node.primitive,
                    Primitive::DotGeneral { .. }
                        | Primitive::LinearCrossEntropy
                        | Primitive::TakeAlongAxis { .. }
                        | Primitive::ReduceSum { .. }
                        | Primitive::ReduceMax { .. }
                );

            if !runs {
                return Err(format!(
                    "{}: the CUDA (CuTe DSL) backend has no kernel for it yet; turn \
                     config.compiler.use_triton_backend on to run it on Triton",
                    node.primitive.name()
                ));
            }
        }

        Ok(())
    }
}
