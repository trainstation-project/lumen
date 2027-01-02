use super::{Graph, Node, Primitive, Var};
use crate::tensor::contiguous_strides;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct View {
    pub offset: usize,
    pub strides: Vec<usize>,
}

impl Graph {
    pub fn concat_operand_view(&self, node: &Node, k: usize) -> View {
        let Primitive::Concatenate { dimension, .. } = node.primitive else {
            panic!("{}: not a concatenate", node.primitive)
        };

        let strides = contiguous_strides(&self.types[node.output].shape);

        let before: usize = node.inputs[..k]
            .iter()
            .map(|&v| self.types[v].shape[dimension])
            .sum();

        View {
            offset: before * strides[dimension],
            strides,
        }
    }

    /// `(host, view)` for values stored inside another's buffer.
    pub fn views_into_other_buffers(&self) -> Vec<Option<(Var, View)>> {
        let mut placed = vec![None; self.types.len()];

        for node in &self.nodes {
            match &node.primitive {
                Primitive::Slice {
                    start_indices,
                    view: true,
                    ..
                } => {
                    let x = node.inputs[0];
                    let strides = contiguous_strides(&self.types[x].shape);
                    let offset = start_indices.iter().zip(&strides).map(|(s, t)| s * t).sum();
                    placed[node.output] = Some((x, View { offset, strides }));
                }
                Primitive::Concatenate {
                    dimension,
                    in_place: true,
                } => {
                    for (k, &v) in node.inputs.iter().enumerate() {
                        let mut at = self.concat_operand_view(node, k);
                        placed[v] = Some((node.output, at.clone()));

                        if *dimension == 0 {
                            let mut cur = v;

                            while let Some(p) = self.nodes.iter().find(|n| n.output == cur)
                                && matches!(p.primitive, Primitive::Reshape { .. })
                            {
                                let inner = p.inputs[0];
                                at = View {
                                    offset: at.offset,
                                    strides: contiguous_strides(&self.types[inner].shape),
                                };
                                placed[inner] = Some((node.output, at.clone()));
                                cur = inner;
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        placed
    }
}
