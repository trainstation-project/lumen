use crate::Tensor;
use crate::codegen::dot_general::cuda::emit_epilogue;
use crate::codegen::elementwise::cuda::Layouts;
use crate::codegen::kernel::Kernel;
use crate::codegen::kinds::combine_root;
use crate::codegen::regions::{Region, combine_regions, combine_value};
use crate::graph::Primitive;
use crate::plan::CudaStep;
use crate::plan::step::Tensors;

const VECTOR_BYTES: usize = 16;

pub(crate) struct SplitKCombine;

impl Kernel for SplitKCombine {
    type Step = CudaStep;
    type Buffers = Tensors;
    type Config = ();

    fn run(
        &self,
        step: &CudaStep,
        _: Option<&()>,
        (inputs, out, outs, _): &Tensors,
    ) -> Result<(), String> {
        let Primitive::Fusion { body, .. } = &step.primitive else {
            unreachable!("split-K combine runs on a fusion step");
        };

        let root = combine_root(body).expect("a split-K combine's sum");
        let value = combine_value(body, root);
        let value_ty = body.type_of(value);
        let regions = combine_regions(body, value);
        let outputs: Vec<Tensor> = std::iter::once(out).chain(outs).cloned().collect();

        if outputs.iter().all(|t| t.numel() == 0) {
            return Ok(());
        }

        let partials_pos = body
            .inputs()
            .iter()
            .position(|&v| v == root.inputs[0])
            .expect("the partials are a body input");

        let partials = &inputs[partials_pos];
        let plain = regions.is_none() && body.outputs() == [value];

        if plain {
            return crate::graph_compiler::python::cuda_split_k_combine(
                partials,
                Some(out),
                value_ty.dtype,
                &[],
                &[],
                None,
            );
        }

        let lanes = VECTOR_BYTES / value_ty.dtype.size_of();
        let rank = value_ty.shape.len();

        let fits = regions.as_ref().is_none_or(|rs| {
            value_ty.shape[rank - 1].is_multiple_of(lanes)
                && rs.iter().all(|c| {
                    let ok = match &c.region {
                        Region::Plain(_) => true,
                        Region::Group(members) => lanes.is_multiple_of(members.len()),
                    };

                    c.axis + 1 == rank
                        && c.offset.is_multiple_of(lanes)
                        && c.width.is_multiple_of(lanes)
                        && ok
                })
        });

        if !fits {
            return Err(format!(
                "{}: CUDA split-K combine epilogue does not fit {lanes}-lane vectors",
                step.label
            ));
        }

        let by_value = vec![false; body.inputs().len()];
        let tensors: Vec<Tensor> = inputs.iter().chain(&outputs).map(Tensor::flat).collect();
        let (ins, outs_flat) = tensors.split_at(inputs.len());

        let layouts = Layouts {
            inputs: inputs.iter().map(|t| t.strides().to_vec()).collect(),
            outputs: outputs.iter().map(|t| t.strides().to_vec()).collect(),
            spans: tensors.iter().map(Tensor::numel).collect(),
        };

        let code = emit_epilogue(body, value, regions, None, &by_value, &layouts);

        crate::graph_compiler::python::cuda_split_k_combine(
            partials,
            None,
            value_ty.dtype,
            ins,
            outs_flat,
            Some((code.0.as_str(), code.1.as_str())),
        )
    }
}
