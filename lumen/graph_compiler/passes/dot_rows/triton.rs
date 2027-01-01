use crate::codegen::dot_general::triton::gemv_body;
use crate::codegen::dot_general::triton::row::{Cut, cut, dot_row_fits, row_dot};
use crate::codegen::fusion::triton::named;
use crate::graph::Graph;
use crate::graph_compiler::device::{DeviceModule, Triton};

impl super::FullRows for Triton {
    fn apply(m: &mut DeviceModule<'_, Self>) -> Result<(), String> {
        let config = &m.options.config;

        if !config.contraction_epilogues {
            return Ok(());
        }

        let accepts: fn(&Graph) -> bool = match config.linear_reordering {
            true => |body| row_dot(body).is_some() && !gemv_body(body),
            false => |body| {
                (dot_row_fits(body)
                    || row_dot(body).is_some_and(|dot| cut(body, dot.output) == Cut::Nothing))
                    && !gemv_body(body)
            },
        };

        m.graph = super::merge_fusions(&m.graph, usize::MAX, accepts, |body, _| named(body));
        Ok(())
    }
}
