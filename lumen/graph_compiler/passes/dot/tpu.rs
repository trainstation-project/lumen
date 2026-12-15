//! TPU's answers to the dot passes.

use crate::codegen::devices::tpu::Tpu;

/// TPU's matmul kernel reads its batch dims leading, the lhs as batch, free dims then one contracting one (or batch,
/// contracting, free), the rhs as batch, then one contracting and one free dim in either order.
impl super::canonicalize::DotLayouts for Tpu {
    /// Whether the TPU matmul kernel reads operand `k` of `dot` over `operands` as laid out.
    fn readable(
        dot: &crate::graph::Primitive,
        operands: [&crate::graph::TensorType; 2],
        k: usize,
    ) -> bool {
        let crate::graph::Primitive::DotGeneral {
            lhs_contracting,
            rhs_contracting,
            lhs_batch,
            rhs_batch,
            ..
        } = dot
        else {
            unreachable!("a dot_general")
        };

        let leads = |batch: &[usize]| batch.iter().enumerate().all(|(i, &d)| d == i);
        let nb = lhs_batch.len();
        let rank = operands[k].shape.len();

        match k {
            0 => {
                let last = *lhs_contracting == [rank - 1];
                let transposed = rank == nb + 2 && *lhs_contracting == [nb];
                leads(lhs_batch) && rank >= nb + 2 && (last || transposed)
            }
            _ => leads(rhs_batch) && rank == nb + 2 && rhs_contracting.len() == 1,
        }
    }
}

/// TPU fuses matmuls with their slices, stacked lhs and epilogues, in whole vector lanes, a producer writing a
/// concatenation's slot as `place_concats::tpu::slot_writes` accepts.
impl super::fuse::FusesDots for Tpu {
    fn lanes() -> usize {
        crate::device::tpu::layout::lanes()
    }

    /// `place_concats::tpu::slot_writes`.
    fn slot_writes(
        graph: &crate::graph::Graph,
        concat: &crate::graph::Node,
        k: usize,
        producer: &crate::graph::Node,
    ) -> bool {
        crate::graph_compiler::passes::place_concats::tpu::slot_writes(graph, concat, k, producer)
    }

    /// Whether `codegen::devices::tpu::cost` estimates the dots casting the blocks they fetch (`fetches` of each)
    /// cheaper than a cast kernel and the narrow reads after it.
    fn cast_in_prologue(
        operand: &crate::graph::TensorType,
        stored: crate::DType,
        reads: &[(
            &crate::graph::Primitive,
            [&crate::graph::TensorType; 2],
            usize,
        )],
    ) -> bool {
        use crate::codegen::devices::tpu::cost::{fetches, prologue_saves};

        let fetched: Vec<usize> = reads
            .iter()
            .map(|&(dot, operands, k)| fetches(dot, operands, k))
            .collect();

        prologue_saves(operand, stored, &fetched) > 0.0
    }
}

/// TPU's row kernel reads the inputs it classes `Kind::Full` as whole rows.
impl super::rows::FullRows for Tpu {
    /// Whether `codegen::row::tpu::kinds` classes input `at` of `body` as full rows, and no per-row value of `body` is
    /// stored flat (which the matmul's row kernel doesn't read or write).
    fn full(body: &crate::graph::Graph, at: usize) -> bool {
        use crate::codegen::row::tpu::{Kind, kinds, unflattened};
        unflattened(body) && kinds(body).is_some_and(|kinds| kinds[body.inputs()[at]] == Kind::Full)
    }
}
