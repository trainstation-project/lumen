use crate::codegen::devices::tpu::Tpu;

impl super::canonicalize::DotLayouts for Tpu {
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

impl super::fuse::FusesDots for Tpu {
    fn lanes() -> usize {
        crate::device::tpu::layout::lanes()
    }

    fn slot_writes(
        graph: &crate::graph::Graph,
        concat: &crate::graph::Node,
        k: usize,
        producer: &crate::graph::Node,
    ) -> bool {
        crate::graph_compiler::passes::place_concats::tpu::slot_writes(graph, concat, k, producer)
    }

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

impl super::rows::FullRows for Tpu {
    fn full(body: &crate::graph::Graph, at: usize) -> bool {
        use crate::codegen::row::tpu::{Kind, kinds, unflattened};
        unflattened(body) && kinds(body).is_some_and(|kinds| kinds[body.inputs()[at]] == Kind::Full)
    }
}
