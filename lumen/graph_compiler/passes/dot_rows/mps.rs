use crate::graph::Graph;
use crate::graph_compiler::CompilerConfig;
use crate::graph_compiler::device::{DeviceModule, Mps};

pub(crate) fn merge(graph: &Graph, config: &CompilerConfig) -> Graph {
    if !config.contraction_epilogues {
        return graph.clone();
    }

    let accepts: fn(&Graph) -> bool = match config.linear_reordering {
        true => |body| crate::codegen::dot_general::mps::row_dot(body).is_some(),
        false => |body| {
            crate::codegen::dot_general::mps::row_dot(body).is_some_and(|dot| {
                crate::codegen::row::mps::row_shape(body).1
                    <= crate::codegen::dot_general::mps::ROW_TILE
                    || crate::codegen::dot_general::mps::cut(body, dot.output)
                        == crate::codegen::dot_general::mps::Cut::Nothing
            })
        },
    };

    super::merge_fusions(graph, 29, accepts, |_, row_name| row_name.to_owned())
}

impl super::FullRows for Mps {
    fn apply(m: &mut DeviceModule<'_, Self>) -> Result<(), String> {
        m.graph = merge(&m.graph, &m.options.config);
        Ok(())
    }
}
