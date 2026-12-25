//! The host part of a trace: the ops of 0-d values computed from runtime scalars and constants alone (a step count's
//! `t + 1`, a bias correction), recorded into a graph of its own to run on the CPU each call, before the device plan.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use super::compile::graphed;
use super::tensor::{T, TracedTensor, var_of};
use crate::graph::Var;
use crate::graph::ir::python::PyGraph;

/// A device op reading one of the host graph's values reads it as a scalar input of the device graph, passed by value
/// (`imported`): the scalars' own inputs, or values it computes (`hoisted`). When calls replay as CUDA graphs
/// (`mirrored`), each host op is also recorded in the device graph, on the scalars' inputs there: device ops read
/// those copies, computed inside the graph, and nothing is hoisted.
#[pyclass(name = "_Host", module = "lumen.graph.tracing._C", unsendable)]
pub(crate) struct Host {
    #[pyo3(get)]
    pub(crate) graph: Py<PyAny>,
    device_graph: Py<PyAny>,
    device: Py<PyAny>,
    #[pyo3(get)]
    pub(crate) imports: Py<PyDict>,
    #[pyo3(get)]
    pub(crate) hoisted: Py<PyList>,
    constants: Py<PyDict>,
    mirrored: bool,
}

impl Host {
    /// A host trace feeding `device_graph` on `device`.
    pub(crate) fn create<'py>(
        device_graph: &Bound<'py, PyAny>,
        device: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Host>> {
        let py = device_graph.py();

        Bound::new(
            py,
            Host {
                graph: Bound::new(py, PyGraph::default())?.into_any().unbind(),
                device_graph: device_graph.clone().unbind(),
                device: device.clone().unbind(),
                imports: PyDict::new(py).unbind(),
                hoisted: PyList::empty(py).unbind(),
                constants: PyDict::new(py).unbind(),
                mirrored: graphed(device)?,
            },
        )
    }
}

/// Whether `x` is a value of `host`'s graph.
fn owned(host: &Bound<'_, Host>, x: &Bound<'_, PyAny>) -> bool {
    let graph = host.borrow().graph.clone_ref(host.py());

    match x.cast::<TracedTensor>() {
        Ok(t) => t.borrow().graph.is(&graph),
        Err(_) => false,
    }
}

/// The device input for host value `var`, created now.
fn precreated<'py>(
    host: &Bound<'py, Host>,
    var: Var,
    dtype: &str,
    shape: Vec<usize>,
) -> PyResult<T<'py>> {
    let py = host.py();
    let (graph, device, imports) = {
        let h = host.borrow();
        (
            h.device_graph.bind(py).clone(),
            h.device.bind(py).clone(),
            h.imports.bind(py).clone(),
        )
    };

    let input: Var = graph.call_method1("input", (dtype, shape))?.extract()?;
    let t = TracedTensor::create(&graph, input, Some(device))?;
    imports.set_item(var, &t)?;
    Ok(t)
}

/// Constant `x` of the device graph (`recipe`) recorded again in `host`'s graph: its value there.
fn replay(host: &Bound<'_, Host>, x: &Bound<'_, PyAny>) -> PyResult<Var> {
    let py = host.py();
    let var: Var = x.getattr("var")?.extract()?;
    let (graph, constants) = {
        let h = host.borrow();
        (h.graph.bind(py).clone(), h.constants.bind(py).clone())
    };

    if let Some(v) = constants.get_item(var)? {
        return v.extract();
    }

    let recipe = x.getattr("recipe")?;
    let (name, params, operands) = (
        recipe.get_item(0)?,
        recipe.get_item(1)?,
        recipe.get_item(2)?,
    );

    let inputs = operands
        .try_iter()?
        .map(|o| replay(host, &o?))
        .collect::<PyResult<Vec<Var>>>()?;

    let v: Var = graph
        .call_method1("apply", (name, inputs, params))?
        .extract()?;

    constants.set_item(var, v)?;
    Ok(v)
}

/// `x` (a host value or a constant) as a value of `host`'s graph.
fn value_of(host: &Bound<'_, Host>, x: &Bound<'_, PyAny>) -> PyResult<Var> {
    match owned(host, x) {
        true => x.getattr("var")?.extract(),
        false => replay(host, x),
    }
}

#[pymethods]
impl Host {
    #[new]
    fn new<'py>(
        device_graph: Bound<'py, PyAny>,
        device: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Host>> {
        Host::create(&device_graph, &device)
    }

    fn owns(slf: &Bound<'_, Self>, x: &Bound<'_, PyAny>) -> bool {
        owned(slf, x)
    }

    fn precreate<'py>(
        slf: &Bound<'py, Self>,
        var: Var,
        dtype: &str,
        shape: Vec<usize>,
    ) -> PyResult<T<'py>> {
        precreated(slf, var, dtype, shape)
    }

    fn imported<'py>(slf: &Bound<'py, Self>, x: &T<'py>) -> PyResult<T<'py>> {
        let py = slf.py();
        let var = var_of(x)?;
        let (imports, hoisted) = {
            let h = slf.borrow();
            (h.imports.bind(py).clone(), h.hoisted.bind(py).clone())
        };

        let t = match imports.get_item(var)? {
            Some(t) => t.cast_into::<TracedTensor>()?,
            None => {
                let (dtype, shape) = {
                    let r = x.borrow();
                    (r.dtype.clone(), r.shape.clone())
                };

                let t = precreated(slf, var, &dtype, shape)?;
                hoisted.append(var)?;
                t
            }
        };

        let weak = x.borrow().weak;
        t.borrow_mut().weak = weak;
        Ok(t)
    }

    fn replay(slf: &Bound<'_, Self>, x: &Bound<'_, PyAny>) -> PyResult<Var> {
        replay(slf, x)
    }

    fn value(slf: &Bound<'_, Self>, x: &Bound<'_, PyAny>) -> PyResult<Var> {
        value_of(slf, x)
    }

    fn bind<'py>(
        slf: &Bound<'py, Self>,
        name: &str,
        operands: Vec<Bound<'py, PyAny>>,
        params: &Bound<'py, PyDict>,
    ) -> PyResult<Option<T<'py>>> {
        let py = slf.py();

        if !operands.iter().any(|x| owned(slf, x)) {
            return Ok(None);
        }

        for x in &operands {
            let Ok(t) = x.cast::<TracedTensor>() else {
                return Ok(None);
            };

            let constant = owned(slf, x) || !t.borrow().recipe.is_none(py);

            if !constant || !t.borrow().shape.is_empty() {
                return Ok(None);
            }
        }

        let (graph, device_graph, device, imports, mirrored) = {
            let h = slf.borrow();
            (
                h.graph.bind(py).clone(),
                h.device_graph.bind(py).clone(),
                h.device.bind(py).clone(),
                h.imports.bind(py).clone(),
                h.mirrored,
            )
        };

        let inputs = operands
            .iter()
            .map(|x| value_of(slf, x))
            .collect::<PyResult<Vec<Var>>>()?;

        let var: Var = graph
            .call_method1("apply", (name, inputs, params))?
            .extract()?;
        let shape: Vec<usize> = graph
            .call_method1("type_of", (var,))?
            .get_item(1)?
            .extract()?;

        if !shape.is_empty() {
            return Ok(None);
        }

        if mirrored {
            let mut mirrored_inputs = Vec::new();

            for x in &operands {
                let v = match owned(slf, x) {
                    true => {
                        let own: Var = x.getattr("var")?.extract()?;
                        imports
                            .get_item(own)?
                            .expect("an imported host value")
                            .getattr("var")?
                            .extract::<Var>()?
                    }
                    false => x.getattr("var")?.extract()?,
                };

                mirrored_inputs.push(v);
            }

            let mirror: Var = device_graph
                .call_method1("apply", (name, mirrored_inputs, params))?
                .extract()?;

            let t = TracedTensor::create(&device_graph, mirror, Some(device.clone()))?;
            imports.set_item(var, t)?;
        }

        Ok(Some(TracedTensor::create(&graph, var, Some(device))?))
    }
}
