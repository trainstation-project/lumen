use crate::codegen::dot_general::cuda::{ROW_TILE, row_dot};
use crate::codegen::fusion::DOT_ROW;
use crate::codegen::row::wide::{Cut, cut, row_shape};
use crate::graph::Graph;
use crate::graph_compiler::device::{Cuda, DeviceModule};

impl super::FullRows for Cuda {
    fn apply(m: &mut DeviceModule<'_, Self>) -> Result<(), String> {
        let config = &m.options.config;

        if !config.contraction_epilogues {
            return Ok(());
        }

        let accepts: fn(&Graph) -> bool = match config.linear_reordering {
            true => |body| row_dot(body).is_some(),
            false => |body| {
                row_dot(body).is_some_and(|dot| {
                    row_shape(body).1 <= ROW_TILE
                        || cut::<crate::codegen::devices::cuda::Cuda>(body, dot.output)
                            == Cut::Nothing
                })
            },
        };

        m.graph = super::merge_fusions(&m.graph, usize::MAX, accepts, |_, _| DOT_ROW.into());

        Ok(())
    }
}
