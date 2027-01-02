use crate::graph::{Primitive, TensorType};
use crate::graph_compiler::device::Cuda;

impl super::DotLayouts for Cuda {
    fn readable(_: &Primitive, _: [&TensorType; 2], _: usize) -> bool {
        true
    }

    fn flatten(dot: &Primitive, operands: [&TensorType; 2]) -> bool {
        let Primitive::DotGeneral {
            lhs_contracting,
            rhs_contracting,
            lhs_batch,
            rhs_batch,
            ..
        } = dot
        else {
            return false;
        };

        let [lhs, rhs] = operands;
        let rank = lhs.shape.len();
        let same_rank = rank == rhs.shape.len();
        let supported_rank = matches!(
            (rank, lhs_batch.len(), rhs_batch.len()),
            (2, 0, 0) | (3, 1, 1)
        );
        let single_k = lhs_contracting.len() == 1 && rhs_contracting.len() == 1;

        !(same_rank && supported_rank && single_k)
    }
}
