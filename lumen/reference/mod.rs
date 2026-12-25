//! Reference interpreter: evaluates graphs element by element on the host in i128/f64, rounding to each result
//! dtype, as the ground truth backends are tested against.
use crate::graph::ir::primitive::{Values, eval_graph, from_scalars};
use crate::graph::{Graph, Primitive, TensorType};
use crate::tensor::dtype::dispatch_dtype;
use crate::{Device, Element, Scalar, Tensor, TensorOptions};

/// Evaluates `graph` on `inputs` and returns its outputs as tensors on the first input's device.
pub fn run(graph: &Graph, inputs: &[Tensor]) -> Result<Vec<Tensor>, String> {
    if inputs.len() != graph.inputs().len() {
        return Err(format!(
            "the graph takes {} inputs, got {}",
            graph.inputs().len(),
            inputs.len()
        ));
    }

    for (&var, t) in graph.inputs().iter().zip(inputs) {
        let ty = graph.type_of(var);

        if t.dtype() != ty.dtype || t.shape() != ty.shape {
            return Err(format!(
                "input %{var} must be {ty}, got {}",
                TensorType::new(t.dtype(), t.shape())
            ));
        }
    }

    let outputs = eval_graph(graph, inputs.iter().map(load).collect());
    let device = inputs.first().map_or(Device::Cpu(0), Tensor::device);

    Ok(graph
        .outputs()
        .iter()
        .zip(&outputs)
        .map(|(&v, values)| store(values, graph.type_of(v), device))
        .collect())
}

/// Reads a tensor's elements into `Values`.
fn load(t: &Tensor) -> Values {
    let dtype = t.dtype();
    dispatch_dtype!(dtype, T => from_scalars(t.to_vec::<T>().into_iter().map(Element::to_scalar), dtype))
}

/// Evaluates primitive `p` on raw host buffers and writes the result to `output`.
///
/// # Safety
/// Each `inputs[i]` must point to `types[i].numel()` readable elements of `types[i].dtype`, and `output` to
/// `out.numel()` writable elements of `out.dtype`.
pub(crate) unsafe fn eval_raw(
    p: &Primitive,
    inputs: &[*const u8],
    types: &[&TensorType],
    output: *mut u8,
    out: &TensorType,
) {
    let args: Vec<Values> = inputs
        .iter()
        .zip(types)
        .map(|(&ptr, ty)| {
            dispatch_dtype!(ty.dtype, T => {
                let ptr = ptr.cast::<T>();
                let scalars = (0..ty.numel()).map(|i| unsafe { ptr.add(i).read_unaligned() }.to_scalar());
                from_scalars(scalars, ty.dtype)
            })
        })
        .collect();

    let values = p.eval(&args.iter().collect::<Vec<_>>(), types, out);

    dispatch_dtype!(out.dtype, T => {
        let ptr = output.cast::<T>();

        for (i, x) in to_elements::<T>(&values).enumerate() {
            unsafe { ptr.add(i).write_unaligned(x) };
        }
    })
}

/// Converts values to elements of `T`.
fn to_elements<T: Element>(values: &Values) -> Box<dyn Iterator<Item = T> + '_> {
    match values {
        Values::Int(v) => Box::new(v.iter().map(|&x| T::from_scalar(Scalar::Int(x as i64)))),
        Values::Float(v) => Box::new(v.iter().map(|&x| T::from_scalar(Scalar::Float(x)))),
    }
}

/// Builds a tensor of type `ty` on `device` from values.
fn store(values: &Values, ty: &TensorType, device: Device) -> Tensor {
    dispatch_dtype!(ty.dtype, T => {
        let data: Vec<T> = to_elements(values).collect();
        Tensor::from_slice(&data, TensorOptions::new().device(device)).reshape(&ty.shape)
    })
}
