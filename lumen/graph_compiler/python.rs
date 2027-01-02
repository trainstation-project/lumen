#[cfg(lumen_cuda_linked)]
use crate::codegen::devices::cuda::Cuda;
#[cfg(lumen_cuda_linked)]
use crate::codegen::devices::triton::Triton;
#[cfg(lumen_cuda_linked)]
use crate::runtime::kernel::Launch as _;
#[cfg(lumen_cuda_linked)]
use crate::runtime::kernel::cuda::CudaLaunch;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::Plan;
use crate::DType;
use crate::device::Device;
use crate::device::python::resolve_device;
use crate::graph::ir::convert::primitive_dict;
use crate::graph::ir::python::{PyGraph, scope_names};
use crate::graph::{Primitive, TensorType};
use crate::plan::Buffer;
use crate::tensor::python::{PyTensor, dtype_name};

#[pyclass(name = "Plan", module = "lumen", frozen)]
struct PyPlan {
    inner: Box<dyn Plan>,
}

#[pymethods]
impl PyPlan {
    #[new]
    #[pyo3(signature = (graph, device = None, fuse = None, donate = Vec::new(), parameters = None, packable = Vec::new(), scalars = Vec::new(), donate_into = Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        graph: PyRef<'_, PyGraph>,
        device: Option<&Bound<'_, PyAny>>,
        fuse: Option<bool>,
        donate: Vec<usize>,
        parameters: Option<Vec<usize>>,
        packable: Vec<usize>,
        scalars: Vec<usize>,
        donate_into: Vec<(usize, usize)>,
    ) -> PyResult<Self> {
        let n = graph.inner.inputs().len();

        let all = donate
            .iter()
            .chain(donate_into.iter().map(|(i, _)| i))
            .chain(parameters.iter().flatten())
            .chain(&packable)
            .chain(&scalars);

        if let Some(&i) = all.into_iter().find(|&&i| i >= n) {
            return Err(PyValueError::new_err(format!(
                "the graph has {n} inputs, got input {i}"
            )));
        }

        let mask = |positions: &[usize]| (0..n).map(|i| positions.contains(&i)).collect();
        let mut config = crate::graph_compiler::config::config();
        config.fuse = fuse.unwrap_or(config.fuse);

        let options = crate::graph_compiler::Options {
            config,
            donate,
            donate_into,
            parameters: parameters.as_deref().map(mask),
            packable: mask(&packable),
            scalars: mask(&scalars),
        };

        let inner =
            crate::graph_compiler::compile_with(&graph.inner, resolve_device(device)?, &options)
                .map_err(PyRuntimeError::new_err)?;

        Ok(PyPlan { inner })
    }

    /// Packed blocks as `(member input positions, packed axis)`.
    #[getter]
    fn packed(&self) -> Vec<(Vec<usize>, usize)> {
        self.inner.packed().to_vec()
    }

    /// Per packed block, the region sizes its members are interleaved with.
    #[getter]
    fn interleaved(&self) -> Vec<Vec<usize>> {
        self.inner.interleaved().to_vec()
    }

    fn run_in(
        &self,
        workspace: PyRef<'_, PyTensor>,
        inputs: Vec<PyRef<'_, PyTensor>>,
    ) -> PyResult<Vec<PyTensor>> {
        let inputs: Vec<_> = inputs.iter().map(|t| t.inner.clone()).collect();

        let outputs = self
            .inner
            .run_in(&workspace.inner, &inputs)
            .map_err(PyValueError::new_err)?;

        Ok(outputs.into_iter().map(PyTensor::wrap).collect())
    }

    #[getter]
    fn neural_engine(&self) -> bool {
        self.inner.steps().iter().any(|s| {
            matches!(&s.primitive, Primitive::Fusion { name, .. } if name.starts_with(crate::graph::NEURAL_ENGINE))
        })
    }

    #[getter]
    fn capturable(&self) -> bool {
        self.inner.staged().is_none()
            && !self.inner.steps().iter().any(|s| {
                matches!(
                    s.primitive,
                    Primitive::HostWait
                        | Primitive::DeviceWait
                        | Primitive::ToHost
                        | Primitive::ToDevice
                        | Primitive::CustomCall { .. }
                        | Primitive::PallasCall { .. }
                        | Primitive::AllReduce { .. }
                        | Primitive::AllGather { .. }
                        | Primitive::ReduceScatter { .. }
                )
            })
    }

    fn _invalidate_neural_engine(&self) {
        #[cfg(lumen_mps_linked)]
        crate::graph_compiler::passes::neural_engine::mps::invalidate(
            self.inner.steps().into_iter().map(|s| &**s),
        );
    }

    #[getter]
    fn workspace_bytes(&self) -> usize {
        self.inner.workspace_bytes()
    }

    #[getter]
    fn workspace_alignment(&self) -> usize {
        self.inner.workspace_alignment()
    }

    fn steps<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let typed = |(buffer, ty): &(Buffer, TensorType)| {
            (buffer.to_string(), dtype_name(ty.dtype), ty.shape.clone())
        };

        self.inner
            .steps()
            .iter()
            .map(|step| {
                let d = primitive_dict(py, &step.primitive)?;
                d.set_item("inputs", step.inputs.iter().map(typed).collect::<Vec<_>>())?;
                d.set_item("output", typed(&step.output))?;
                let extra: Vec<_> = step.extra_outputs.iter().map(typed).collect();
                d.set_item("extra_outputs", extra)?;
                d.set_item("label", step.label)?;

                let views = step
                    .views
                    .iter()
                    .map(|v| v.as_ref().map(|v| (v.offset, v.strides.clone())));

                d.set_item("views", views.collect::<Vec<_>>())?;
                d.set_item("scratch", step.scratch)?;
                d.set_item("scope", scope_names(step.scope))?;
                d.set_item("sources", step.sources.clone())?;
                Ok(d)
            })
            .collect()
    }

    #[pyo3(signature = (inputs, device = None))]
    fn run(
        &self,
        inputs: Vec<PyRef<'_, PyTensor>>,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<PyTensor>> {
        let inputs: Vec<_> = inputs.iter().map(|t| t.inner.clone()).collect();

        let outputs = match device {
            Some(d) if !d.is_none() => self.inner.run_on(&inputs, resolve_device(Some(d))?),
            _ => self.inner.run(&inputs),
        }
        .map_err(PyValueError::new_err)?;

        Ok(outputs.into_iter().map(PyTensor::wrap).collect())
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> String {
        self.inner.to_string()
    }
}

#[pyfunction]
fn _capture_launches() {
    crate::profiler::launched::capture();
}

/// `(step, label, kernel, code, Pallas (module, spec))`.
type Captured = (
    usize,
    &'static str,
    String,
    Option<String>,
    Option<(String, String)>,
);

#[pyfunction]
fn _captured_launches() -> Vec<Captured> {
    crate::profiler::launched::captured()
        .into_iter()
        .map(|l| (l.step, l.label, l.kernel, l.code, l.template))
        .collect()
}

#[pyfunction]
fn _kernel_source(name: &str) -> Option<String> {
    #[cfg(lumen_mps_linked)]
    return crate::runtime::kernel::mps::fusion_source(name);

    #[cfg(not(lumen_mps_linked))]
    return {
        let _ = name;
        None
    };
}

fn triton_functions(
    functions: &[crate::runtime::kernel::triton::Function],
) -> Vec<(&str, &str, &str)> {
    functions
        .iter()
        .map(|f| (f.param.as_str(), f.name.as_str(), f.source.as_str()))
        .collect()
}

fn triton_code(kernel: &str, functions: &[crate::runtime::kernel::triton::Function]) -> String {
    let passed: Vec<String> = functions
        .iter()
        .map(|f| format!("# {} = {}\n{}", f.param, f.name, f.source))
        .collect();

    [passed.join("\n"), kernel.to_owned()].join("\n")
}

#[cfg(lumen_cuda_linked)]
struct Entry {
    name: String,
    config: [usize; 6],
    constexprs: Vec<(&'static str, crate::codegen::devices::triton::Constexpr)>,
    device: usize,
    classes: Vec<crate::runtime::kernel::cuda::driver::Class>,
    kernel: std::sync::Arc<crate::runtime::kernel::cuda::driver::Compiled>,
}

/// Launches via `cuLaunchKernel` when compiled as a plain launch; returns `false` to fall back to Python.
#[cfg(lumen_cuda_linked)]
#[allow(clippy::too_many_arguments)]
fn direct(
    launches: &crate::runtime::kernel::triton::Launches,
    name: &str,
    config: [usize; 6],
    constexprs: &[(&'static str, crate::codegen::devices::triton::Constexpr)],
    identity: impl FnOnce() -> String,
    on: &crate::Tensor,
    values: &[crate::runtime::kernel::cuda::driver::Value],
    grid: [usize; 3],
    compile: impl for<'py> FnOnce(Python<'py>, Bound<'py, PyDict>) -> PyResult<Py<PyAny>>,
) -> Result<bool, String> {
    use crate::runtime::kernel::cuda::driver;
    use std::sync::PoisonError;

    let Device::Cuda(device) = on.device() else {
        return Ok(false);
    };

    let found = launches
        .0
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .filter_map(|e| e.downcast_ref::<Entry>())
        .find(|e| {
            e.name == name
                && e.config == config
                && e.constexprs == constexprs
                && e.device == device
                && e.classes.len() == values.len()
                && e.classes.iter().zip(values).all(|(c, v)| *c == v.class())
        })
        .map(|e| e.kernel.clone());

    let kernel = match found {
        Some(kernel) => kernel,
        None => {
            let key = driver::key(&identity(), device, values);
            let mut nothing = false;

            let kernel = driver::compiled(&key, || {
                Python::attach(|py| {
                    let kwargs = PyDict::new(py);
                    kwargs.set_item("compile", true)?;
                    let info = compile(py, kwargs)?.into_bound(py);

                    if info.is_none() {
                        nothing = true;

                        return Ok(driver::Compiled {
                            function: 0,
                            warps: 0,
                            shared: 0,
                            plain: false,
                            cluster: 1,
                            types: Vec::new(),
                        });
                    }

                    let (function, warps, shared, plain, types): (
                        usize,
                        u32,
                        u32,
                        bool,
                        Vec<String>,
                    ) = info.extract()?;

                    Ok(driver::Compiled {
                        function,
                        warps,
                        shared,
                        plain,
                        cluster: 1,
                        types,
                    })
                })
                .map_err(|e: PyErr| e.to_string())
            })?;

            if nothing {
                return Ok(true);
            }

            launches
                .0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(std::sync::Arc::new(Entry {
                    name: name.to_owned(),
                    config,
                    constexprs: constexprs.to_vec(),
                    device,
                    classes: values.iter().map(|v| v.class()).collect(),
                    kernel: kernel.clone(),
                }));

            kernel
        }
    };

    if !kernel.plain {
        return Ok(false);
    }

    Triton::launch(CudaLaunch {
        kernel: &kernel,
        grid,
        values,
    })?;
    Ok(true)
}

/// Helper function names content-hash their sources.
#[cfg(lumen_cuda_linked)]
fn names(functions: &[crate::runtime::kernel::triton::Function]) -> String {
    let names: Vec<&str> = functions.iter().map(|f| f.name.as_str()).collect();
    names.join(",")
}

fn current(t: &crate::Tensor) {
    if let Device::Cuda(index) = t.device() {
        crate::device::cuda::CUDA.set_device(index);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn triton_gemm(
    tensors: [&crate::Tensor; 3],
    sizes: [usize; 4],
    accum_dtype: DType,
    config: &crate::codegen::dot_general::triton::Config,
    functions: &[crate::runtime::kernel::triton::Function],
    launches: &crate::runtime::kernel::triton::Launches,
    epilogue: &crate::codegen::dot_general::triton::launch::Epilogue,
    gemv: bool,
) -> Result<(), String> {
    let (module, kernel) = match gemv {
        true => ("gemv_kernel", "gemv"),
        false => ("gemm_kernel", "gemm"),
    };

    crate::profiler::launched::launched(crate::codegen::fusion::DOT_GENERAL, || {
        let template = format!(
            "# @triton.jit: lumen/codegen/dot_general/triton/{module}.py's kernel, BLOCK_SIZE_M={} BLOCK_SIZE_N={} BLOCK_SIZE_K={} GROUP_SIZE_M={} stages={} warps={}\n",
            config.block_m,
            config.block_n,
            config.block_k,
            config.group_m,
            config.stages,
            config.warps
        );

        Some(triton_code(&template, functions))
    });

    #[cfg(not(lumen_cuda_linked))]
    let _ = (launches, kernel);

    current(tensors[2]);

    let call = |py: Python<'_>, kwargs: Option<Bound<'_, PyDict>>| -> PyResult<Py<PyAny>> {
        let tensors = tensors.map(|t| PyTensor::wrap(t.clone()));
        let extra: Vec<PyTensor> = epilogue
            .tensors
            .iter()
            .map(|t| PyTensor::wrap(t.clone()))
            .collect();
        py.import(format!("lumen.codegen.dot_general.triton.{module}"))?
            .getattr("dot_general")?
            .call(
                (
                    tensors,
                    sizes,
                    dtype_name(accum_dtype),
                    (
                        config.block_m,
                        config.block_n,
                        config.block_k,
                        config.group_m,
                        config.stages,
                        config.warps,
                    ),
                    triton_functions(functions),
                    extra,
                    epilogue.scalars,
                    (
                        epilogue.flags.group,
                        epilogue.flags.interleaved,
                        epilogue.flags.rows,
                    ),
                ),
                kwargs.as_ref(),
            )
            .map(Bound::unbind)
    };

    #[cfg(lumen_cuda_linked)]
    {
        use crate::runtime::kernel::cuda::driver::Value;
        let [l, m, _, n] = sizes;
        let flags = epilogue.flags;
        let halves = flags.group > 1 && !flags.interleaved;
        let grid_m = if halves && flags.rows {
            m / flags.group
        } else {
            m
        };
        let grid_n = if halves && !flags.rows {
            n / flags.group
        } else {
            n
        };
        // The GEMV's programs each hold every row.
        let programs = match gemv {
            true => grid_n.div_ceil(config.block_n),
            false => grid_m.div_ceil(config.block_m) * grid_n.div_ceil(config.block_n),
        };
        let extra =
            epilogue
                .tensors
                .iter()
                .enumerate()
                .map(|(k, t)| match epilogue.scalars.contains(&k) {
                    true => Value::scalar(t),
                    false => Value::of(t),
                });
        let values: Vec<Value> = tensors
            .iter()
            .map(|t| Value::of(t))
            .chain(extra)
            .chain(sizes[1..].iter().map(|&s| Value::Int(s as i128)))
            .collect();
        let identity = || {
            format!(
                "{kernel}|{accum_dtype}|{config:?}|{:?}|{:?}|{}",
                (flags.group, flags.interleaved, flags.rows),
                epilogue.scalars,
                names(functions)
            )
        };
        let tiles = [
            config.block_m,
            config.block_n,
            config.block_k,
            config.group_m,
            config.stages,
            config.warps,
        ];
        let grid = [l, programs, 1];
        if direct(
            launches,
            kernel,
            tiles,
            &[],
            identity,
            tensors[2],
            &values,
            grid,
            |py, kw| call(py, Some(kw)),
        )? {
            return Ok(());
        }
    }

    Python::attach(|py| call(py, None).map(|_| ())).map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn triton_loop(
    kernel: &crate::codegen::devices::triton::Kernel,
    config: &crate::codegen::elementwise::triton::LoopConfig,
    functions: &[crate::runtime::kernel::triton::Function],
    launches: &crate::runtime::kernel::triton::Launches,
    inputs: &[crate::Tensor],
    out: &crate::Tensor,
    n: usize,
    programs: usize,
) -> Result<(), String> {
    crate::profiler::launched::launched(&kernel.name, || {
        let source = match kernel.template {
            Some(template) => {
                let (module, name) = template.kernel();

                format!(
                    "# @triton.jit: {module}'s {name}, BLOCK_SIZE={} warps={}\n",
                    config.block_size, config.warps
                )
            }
            None => format!(
                "# BLOCK_SIZE={} warps={}\n{}",
                config.block_size, config.warps, kernel.source
            ),
        };

        Some(triton_code(&source, functions))
    });

    let constexprs = kernel
        .template
        .map(|t| t.constexprs(n, &kernel.segments))
        .unwrap_or_default();

    #[cfg(not(lumen_cuda_linked))]
    let _ = launches;

    current(out);

    let call = |py: Python<'_>, kwargs: Option<Bound<'_, PyDict>>| -> PyResult<Py<PyAny>> {
        let inputs: Vec<PyTensor> = inputs.iter().map(|t| PyTensor::wrap(t.clone())).collect();
        let scalars: Vec<usize> = (0..kernel.by_value.len())
            .filter(|&k| kernel.by_value[k])
            .collect();

        // Templates take tensors as `EXTRA` and constexprs by name.
        if let Some(template) = kernel.template {
            let (module, name) = template.kernel();

            let tensors: Vec<PyTensor> = inputs
                .into_iter()
                .chain([PyTensor::wrap(out.clone())])
                .collect();

            let values = PyDict::new(py);

            for (key, value) in &constexprs {
                match value {
                    crate::codegen::devices::triton::Constexpr::Int(v) => {
                        values.set_item(key, v)?
                    }
                    crate::codegen::devices::triton::Constexpr::Ints(v) => {
                        values.set_item(key, pyo3::types::PyTuple::new(py, v)?)?
                    }
                    crate::codegen::devices::triton::Constexpr::DType(dtype) => {
                        let name = crate::codegen::devices::triton::triton_type(*dtype)
                            .expect("a Triton dtype")
                            .trim_start_matches("tl.");

                        values.set_item(key, py.import("triton.language")?.getattr(name)?)?
                    }
                }
            }

            return py
                .import("lumen.codegen.devices.triton")?
                .getattr("template")?
                .call(
                    (
                        module,
                        name,
                        tensors,
                        scalars,
                        triton_functions(functions),
                        values,
                        programs,
                        config.block_size,
                        config.warps,
                    ),
                    kwargs.as_ref(),
                )
                .map(Bound::unbind);
        }

        py.import("lumen.codegen.devices.triton")?
            .getattr("launch")?
            .call(
                (
                    kernel.name.as_str(),
                    kernel.source.as_str(),
                    inputs,
                    scalars,
                    PyTensor::wrap(out.clone()),
                    triton_functions(functions),
                    n,
                    programs,
                    config.block_size,
                    config.warps,
                ),
                kwargs.as_ref(),
            )
            .map(Bound::unbind)
    };

    #[cfg(lumen_cuda_linked)]
    {
        use crate::runtime::kernel::cuda::driver::Value;
        let scalar = |k: usize| kernel.by_value.get(k).copied().unwrap_or(false);
        let values: Vec<Value> = inputs
            .iter()
            .enumerate()
            .map(|(k, t)| match scalar(k) {
                true => Value::scalar(t),
                false => Value::of(t),
            })
            .chain([Value::of(out)])
            // A template kernel's element counts are constexprs; a generated one takes `n`.
            .chain(kernel.template.is_none().then_some(Value::Int(n as i128)))
            .collect();
        let identity = || {
            format!(
                "loop|{}|{}|{}|{}|{:?}",
                kernel.name,
                config.block_size,
                config.warps,
                names(functions),
                constexprs
            )
        };
        let tiles = [config.block_size, config.warps, 0, 0, 0, 0];
        if direct(
            launches,
            &kernel.name,
            tiles,
            &constexprs,
            identity,
            out,
            &values,
            [programs, 1, 1],
            |py, kw| call(py, Some(kw)),
        )? {
            return Ok(());
        }
    }

    Python::attach(|py| call(py, None).map(|_| ())).map_err(|e| e.to_string())
}

pub(crate) fn triton_attention(
    launch: &crate::codegen::attention::triton::launch::Launch,
) -> Result<(), String> {
    let config = launch.config;

    crate::profiler::launched::launched(
        crate::graph_compiler::passes::attention_forward::FORWARD,
        || {
            let template = format!(
                "# @triton.jit: lumen/codegen/attention/triton's {} kernel, BLOCK_SIZE_M={} BLOCK_SIZE_N={} stages={} warps={}\n",
                launch.kernel, config.block_m, config.block_n, config.stages, config.warps
            );

            Some(triton_code(&template, launch.functions))
        },
    );

    let device = launch
        .tensors
        .iter()
        .flatten()
        .next()
        .ok_or("an attention reads tensors")?;

    current(device);

    let call = |py: Python<'_>, kwargs: Option<Bound<'_, PyDict>>| -> PyResult<Py<PyAny>> {
        let tensors: Vec<Option<PyTensor>> = launch
            .tensors
            .iter()
            .map(|t| t.as_ref().map(|t| PyTensor::wrap(t.clone())))
            .collect();
        py.import("lumen.codegen.attention.triton.kernel")?
            .getattr("attention")?
            .call(
                (
                    launch.kernel,
                    tensors,
                    triton_functions(launch.functions),
                    launch.sizes,
                    launch.causal,
                    launch.scale,
                    (config.block_m, config.block_n, config.stages, config.warps),
                ),
                kwargs.as_ref(),
            )
            .map(Bound::unbind)
    };

    #[cfg(lumen_cuda_linked)]
    {
        use crate::runtime::kernel::cuda::driver::Value;
        let [batch, heads, sq, sk, h, hv] = launch.sizes;
        // The dK/dV kernel always takes a dQ; one it doesn't read, like any absent tensor, is the first.
        let mut tensors: Vec<Option<&crate::Tensor>> =
            launch.tensors.iter().map(Option::as_ref).collect();
        if launch.kernel == "dkdv" && tensors.len() == 8 {
            tensors.push(None);
        }
        let absent: Vec<bool> = tensors.iter().map(Option::is_none).collect();
        let mut values: Vec<Value> = tensors
            .iter()
            .map(|t| Value::of(t.unwrap_or(device)))
            .collect();
        // The forward kernel's `EXTRA` tuple, flattened, holds at least the first tensor.
        if launch.kernel == "forward" && values.len() == 6 {
            values.push(Value::of(device));
        }
        values.extend([sq, sk].map(|s| Value::Int(s as i128)));
        values.push(Value::Int(launch.causal.unwrap_or(0) as i128));
        if launch.kernel != "forward" {
            values.push(Value::Float(launch.scale));
        }
        let blocks = match launch.kernel {
            "dkdv" => sk.div_ceil(config.block_n),
            _ => sq.div_ceil(config.block_m),
        };
        let identity = || {
            format!(
                "attention|{}|{h},{hv}|{}|{absent:?}|{config:?}|{}",
                launch.kernel,
                launch.causal.is_some(),
                names(launch.functions)
            )
        };
        let tiles = [
            config.block_m,
            config.block_n,
            config.stages,
            config.warps,
            0,
            0,
        ];
        if direct(
            launch.launches,
            launch.kernel,
            tiles,
            &[],
            identity,
            device,
            &values,
            [blocks, heads, batch],
            |py, kw| call(py, Some(kw)),
        )? {
            return Ok(());
        }
    }

    Python::attach(|py| call(py, None).map(|_| ())).map_err(|e| e.to_string())
}

#[cfg_attr(not(lumen_cuda_linked), allow(unused_variables))]
pub(crate) fn cuda_gemm(
    a: &crate::Tensor,
    b: &crate::Tensor,
    output: crate::runtime::kernel::Output<'_>,
    config: Option<&crate::codegen::dot_general::cuda::Config>,
) -> Result<(), String> {
    current(a);
    crate::profiler::launched::launched(crate::codegen::fusion::DOT_GENERAL, || None);

    #[cfg(lumen_cuda_linked)]
    {
        use crate::runtime::kernel::Output;
        use crate::runtime::kernel::cuda::driver::{self, Class, Value};

        let Device::Cuda(device) = a.device() else {
            return Err("dot_general: the CUDA GEMM ran on a host tensor".into());
        };

        let (rank, k) = (a.shape().len(), a.shape()[a.shape().len() - 1]);
        let (m, n) = (a.shape()[rank - 2], b.shape()[rank - 1]);
        let batch = match rank {
            3 => a.shape()[0],
            2 => 1,
            _ => return Err("dot_general: the CUDA GEMM reads rank-2 or 3 operands".into()),
        };

        let config = match config {
            Some(c) => *c,
            None => {
                let sms = driver::sm_count(device)?;
                crate::codegen::dot_general::cuda::untuned(batch, m, n, sms)
            }
        };

        let batched = rank == 3;
        let tile = (
            config.tile_m,
            config.tile_n,
            config.tile_k,
            config.warps,
            config.stages,
        );
        let aligned_m = m % config.tile_m == 0;
        let aligned_n = n % config.tile_n == 0;
        let aligned_k = k % config.tile_k == 0;

        let product: Vec<&crate::Tensor> = match &output {
            Output::Product(d) => vec![*d],
            Output::Epilogue { .. } => Vec::new(),
        };

        let operands: Vec<&crate::Tensor> = [a, b].into_iter().chain(product).collect();

        // Keyed only when narrower than 16 bytes so aligned GEMM keys stay unchanged.
        let mut widths = [16; 3];

        for (w, t) in widths.iter_mut().zip(&operands) {
            *w = copy_bytes(t);
        }

        let narrow = match widths == [16; 3] {
            true => String::new(),
            false => format!("|{widths:?}"),
        };

        let dtype = match &output {
            Output::Product(d) => d.dtype(),
            Output::Epilogue { dtype, .. } => *dtype,
        };

        let dtypes = [a.dtype(), b.dtype(), dtype].map(dtype_name);
        let layouts: Vec<(Vec<usize>, Vec<usize>)> = operands
            .iter()
            .map(|t| (t.shape().to_vec(), t.strides().to_vec()))
            .collect();

        // Each operand as the kernel takes it, its (rows, cols) in the kernel's mode order: A (m, k), B (n, k), D (m, n).
        let (a_major, a) = gemm_tensor(a, false, ["m", "k"])?;
        let (b_major, b) = gemm_tensor(b, true, ["k", "n"])?;

        let (d_major, mut values, extra) = match &output {
            Output::Product(d) => {
                let (major, d) = gemm_tensor(d, false, ["m", "n"])?;
                (major, vec![a, b, d], Vec::new())
            }
            Output::Epilogue {
                inputs, outputs, ..
            } => {
                let extra: Vec<Value> = inputs.iter().chain(*outputs).map(Value::of).collect();
                ("n", vec![a, b], extra)
            }
        };

        let aligned = extra
            .iter()
            .all(|v| matches!(v.class(), Class::Pointer(_, true)));

        let epilogue = match &output {
            Output::Product(_) => None,
            Output::Epilogue { code, .. } => Some((code.0.as_str(), code.1.as_str(), aligned)),
        };

        let key = format!(
            "gemm|cuda:{device}|{dtypes:?}|{a_major}{b_major}{d_major}|{batched}|{tile:?}|{aligned_m}{aligned_n}{aligned_k}|{layouts:?}{narrow}|{:?}",
            epilogue.map(|(name, _, aligned)| (name, aligned))
        );

        let kernel = driver::compiled(&key, || {
            Python::attach(|py| {
                let kwargs = PyDict::new(py);
                kwargs.set_item("epilogue", epilogue)?;
                kwargs.set_item("copy_bytes", &widths[..operands.len()])?;

                let (function, warps, shared, plain, types) = py
                    .import("lumen.codegen.dot_general.cuda.launch")?
                    .getattr("compile")?
                    .call(
                        (
                            dtypes[0],
                            dtypes[1],
                            dtypes[2],
                            a_major,
                            b_major,
                            d_major,
                            batched,
                            tile,
                            aligned_m,
                            aligned_n,
                            aligned_k,
                            layouts.clone(),
                        ),
                        Some(&kwargs),
                    )?
                    .extract()?;

                Ok(driver::Compiled {
                    function,
                    warps,
                    shared,
                    plain,
                    cluster: 1,
                    types,
                })
            })
            .map_err(|e: PyErr| e.to_string())
        })?;

        let tiles = m.div_ceil(config.tile_m) * n.div_ceil(config.tile_n);

        // Compiled for these exact shapes and strides, the kernel takes each tensor as its address alone.
        let address = |v: Value| match v {
            Value::Struct(raw, _) => Value::Struct(raw, 8),
            v => v,
        };

        values = values.into_iter().map(address).chain(extra).collect();

        Cuda::launch(CudaLaunch {
            kernel: &kernel,
            grid: [tiles, 1, batch],
            values: &values,
        })
    }

    #[cfg(not(lumen_cuda_linked))]
    Err("dot_general: the CUDA GEMM runs only where lumen links CUDA".into())
}

#[cfg_attr(not(lumen_cuda_linked), allow(unused_variables))]
pub(crate) fn cuda_split_k_combine(
    partials: &crate::Tensor,
    out: Option<&crate::Tensor>,
    out_dtype: DType,
    inputs: &[crate::Tensor],
    outputs: &[crate::Tensor],
    epilogue: Option<(&str, &str)>,
) -> Result<(), String> {
    current(partials);
    crate::profiler::launched::launched(crate::codegen::fusion::COMBINE, || None);

    #[cfg(lumen_cuda_linked)]
    {
        use crate::runtime::kernel::cuda::driver::{self, Class, Value};

        let Device::Cuda(device) = partials.device() else {
            return Err("split_k_combine: ran on a host tensor".into());
        };

        let shape = partials.shape();
        let strides = partials.strides();

        if shape.len() != 3 {
            return Err(format!(
                "split_k_combine: expected rank-3 partials, got shape {shape:?}"
            ));
        }

        let (split_k, m, n) = (shape[0], shape[1], shape[2]);

        if strides[2] != 1 {
            return Err(format!(
                "split_k_combine: expected N-contiguous partials, got strides {strides:?}"
            ));
        }

        let ws_shape = vec![m, n, split_k];
        let ws_strides = vec![strides[1], strides[2], strides[0]];
        let ws_align = copy_bytes(partials);
        let ws_dtype = dtype_name(partials.dtype());
        let out_dtype_name = dtype_name(out_dtype);

        let address = |v: Value| match v {
            Value::Struct(raw, _) => Value::Struct(raw, 8),
            v => v,
        };

        let (_, ws_val) = gemm_tensor(partials, false, ["m", "n"])?;

        let extra: Vec<Value> = inputs.iter().chain(outputs).map(Value::of).collect();
        let aligned = extra
            .iter()
            .all(|v| matches!(v.class(), Class::Pointer(_, true)));

        let epilogue_arg = epilogue.map(|(name, source)| (name, source, aligned));

        let (out_layout, out_cb, vec_elems) = match out {
            Some(d) => {
                let s = d.strides();
                let cb = copy_bytes(d);
                let max_ws_vec = (ws_align / partials.dtype().size_of()).max(1);
                let max_out_vec = (cb / out_dtype.size_of()).max(1);
                let v = gcd(gcd(n, 4), gcd(max_ws_vec, max_out_vec));
                (Some((vec![m, n], vec![s[0], s[1]])), cb, v)
            }
            None => (None, 16, 16 / out_dtype.size_of()),
        };

        let key = format!(
            "split_k_combine|cuda:{device}|{ws_dtype}|{out_dtype_name}|sk{split_k}|{ws_shape:?}|{ws_strides:?}|{ws_align}|{out_layout:?}|{out_cb}|{:?}",
            epilogue_arg.map(|(name, _, aligned)| (name, aligned))
        );

        let kernel = driver::compiled(&key, || {
            Python::attach(|py| {
                let kwargs = PyDict::new(py);
                kwargs.set_item("out_layout", out_layout.clone())?;
                kwargs.set_item("epilogue", epilogue_arg)?;
                kwargs.set_item("out_copy_bytes", out_cb)?;

                let (function, warps, shared, plain, types) = py
                    .import("lumen.codegen.reduction.cuda")?
                    .getattr("compile_split_k_reduce")?
                    .call(
                        (
                            ws_dtype,
                            out_dtype_name,
                            split_k,
                            ws_shape.clone(),
                            ws_strides.clone(),
                            ws_align,
                        ),
                        Some(&kwargs),
                    )?
                    .extract()?;

                Ok(driver::Compiled {
                    function,
                    warps,
                    shared,
                    plain,
                    cluster: 1,
                    types,
                })
            })
            .map_err(|e: PyErr| e.to_string())
        })?;

        let mut values = vec![address(ws_val)];

        match out {
            Some(d) => {
                let (_, d_val) = gemm_tensor(d, false, ["m", "n"])?;
                values.push(address(d_val));
            }
            None => values.extend(extra),
        }

        Cuda::launch(CudaLaunch {
            kernel: &kernel,
            grid: [m.div_ceil(8), n.div_ceil(16 * vec_elems), 1],
            values: &values,
        })
    }

    #[cfg(not(lumen_cuda_linked))]
    Err("split_k_combine: CUDA kernels launch only where lumen links CUDA".into())
}

#[cfg(lumen_cuda_linked)]
fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }

    a
}

#[cfg_attr(not(lumen_cuda_linked), allow(unused_variables))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cuda_dot_row(
    name: &str,
    source: &str,
    a: &crate::Tensor,
    b: &crate::Tensor,
    d_dtype: DType,
    inputs: &[crate::Tensor],
    outputs: &[crate::Tensor],
    row_width: usize,
    config: &crate::codegen::dot_general::cuda::Config,
    partial_tile: usize,
) -> Result<(), String> {
    current(a);
    crate::profiler::launched::launched(name, || Some(source.to_string()));

    #[cfg(lumen_cuda_linked)]
    {
        use crate::runtime::kernel::cuda::driver::{self, Class, Value};
        use std::collections::HashMap;
        use std::sync::{Mutex, PoisonError};

        static TILE_M: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

        let Device::Cuda(device) = a.device() else {
            return Err(format!("{name}: a CUDA dot_row launched on a host tensor"));
        };

        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = b.shape()[1];
        let tile_m = config.tile_m;
        let tile_n = config.tile_n;
        let tile_k = config.tile_k;
        let warps = config.warps;
        let stages = config.stages;
        let atom_m = (tile_m / 16).min(warps);
        let atom_n = warps / atom_m;
        let aligned_m = m % tile_m == 0;
        let aligned_n = n % tile_n == 0;
        let aligned_k = k % tile_k == 0;
        let widths = [copy_bytes(a), copy_bytes(b)];
        let dtypes = [a.dtype(), b.dtype(), d_dtype].map(dtype_name);
        let layouts: Vec<(Vec<usize>, Vec<usize>)> = [a, b]
            .iter()
            .map(|t| (t.shape().to_vec(), t.strides().to_vec()))
            .collect();

        let (a_major, a_val) = gemm_tensor(a, false, ["m", "k"])?;
        let (b_major, b_val) = gemm_tensor(b, true, ["k", "n"])?;
        let extra: Vec<Value> = inputs.iter().chain(outputs).map(Value::of).collect();
        let extra_aligned = extra
            .iter()
            .all(|v| matches!(v.class(), Class::Pointer(_, true)));

        let key = format!(
            "dot_row|{name}|cuda:{device}|{dtypes:?}|{a_major}{b_major}|{tile_m}x{tile_n}x{tile_k}|w{warps}s{stages}|pt{partial_tile}|{aligned_m}{aligned_n}{aligned_k}|{extra_aligned}|{layouts:?}|{widths:?}|{row_width}"
        );

        let kernel = driver::compiled(&key, || {
            Python::attach(|py| {
                let tile_cfg = ((tile_m, tile_n, tile_k), warps, stages, (atom_m, atom_n, 1));
                let (function, warps, shared, plain, types, tm): (
                    usize,
                    u32,
                    u32,
                    bool,
                    Vec<String>,
                    usize,
                ) = py
                    .import("lumen.codegen.dot_general.cuda.dot_row")?
                    .getattr("compile_dot_row")?
                    .call1((
                        name,
                        source,
                        dtypes,
                        (aligned_m, aligned_n, aligned_k),
                        layouts.clone(),
                        widths,
                        row_width,
                        extra_aligned,
                        tile_cfg,
                        partial_tile,
                    ))?
                    .extract()?;

                TILE_M
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .get_or_insert_with(HashMap::new)
                    .insert(function, tm);

                Ok(driver::Compiled {
                    function,
                    warps,
                    shared,
                    plain,
                    cluster: 1,
                    types,
                })
            })
            .map_err(|e: PyErr| e.to_string())
        })?;

        let tm = TILE_M
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .and_then(|map| map.get(&kernel.function).copied())
            .ok_or(format!("{name}: missing tile_m for compiled kernel"))?;

        let address = |v: Value| match v {
            Value::Struct(raw, _) => Value::Struct(raw, 8),
            v => v,
        };

        let values: Vec<Value> = [a_val, b_val]
            .into_iter()
            .map(address)
            .chain(extra)
            .collect();

        let grid_y = match partial_tile > 0 {
            true => n.div_ceil(tile_n),
            false => 1,
        };

        Cuda::launch(CudaLaunch {
            kernel: &kernel,
            grid: [m.div_ceil(tm), grid_y, 1],
            values: &values,
        })
    }

    #[cfg(not(lumen_cuda_linked))]
    Err("dot_general: CUDA kernels launch only where lumen links CUDA".into())
}

#[cfg_attr(not(lumen_cuda_linked), allow(unused_variables))]
pub(crate) fn cuda_linear_cross_entropy(
    h: &crate::Tensor,
    w_t: &crate::Tensor,
    target: &crate::Tensor,
    out: &crate::Tensor,
    scratch: &crate::Tensor,
    config: Option<&crate::codegen::dot_general::cuda::Config>,
) -> Result<(), String> {
    current(h);
    crate::profiler::launched::launched("linear_cross_entropy", || None);

    #[cfg(lumen_cuda_linked)]
    {
        use crate::runtime::kernel::cuda::driver::{self, Value};

        let Device::Cuda(device) = h.device() else {
            return Err("linear_cross_entropy: the CUDA kernel ran on a host tensor".into());
        };

        let (m, k, n) = (h.shape()[0], h.shape()[1], w_t.shape()[1]);

        let config = match config {
            Some(c) => *c,
            None => {
                let sms = driver::sm_count(device)?;
                crate::codegen::dot_general::cuda::untuned_lce(m, n, sms)
            }
        };

        let tiles = n.div_ceil(config.tile_n);
        let tile = (
            config.tile_m,
            config.tile_n,
            config.tile_k,
            config.warps,
            config.stages,
        );
        let aligned_m = m % config.tile_m == 0;
        let aligned_n = n % config.tile_n == 0;
        let aligned_k = k % config.tile_k == 0;

        let widths = [copy_bytes(h), copy_bytes(w_t)];
        let narrow = match widths == [16, 16] {
            true => String::new(),
            false => format!("|{widths:?}"),
        };

        let ab_dtype = dtype_name(h.dtype());
        let target_dtype = dtype_name(target.dtype());
        let target_stride = target.strides()[0];
        let layouts: Vec<(Vec<usize>, Vec<usize>)> = [h, w_t]
            .iter()
            .map(|t| (t.shape().to_vec(), t.strides().to_vec()))
            .collect();

        let (a_major, a) = gemm_tensor(h, false, ["m", "k"])?;
        let (b_major, b) = gemm_tensor(w_t, true, ["k", "n"])?;

        let key = format!(
            "lce|cuda:{device}|{ab_dtype}|{target_dtype}|{target_stride}|{a_major}{b_major}|{tile:?}|{aligned_m}{aligned_n}{aligned_k}|{layouts:?}{narrow}"
        );

        let partials = driver::compiled(&key, || {
            Python::attach(|py| {
                let kwargs = PyDict::new(py);
                kwargs.set_item("copy_bytes", &widths[..])?;

                let (function, warps, shared, plain, types) = py
                    .import("lumen.codegen.dot_general.cuda.launch")?
                    .getattr("compile_linear_cross_entropy")?
                    .call(
                        (
                            ab_dtype,
                            target_dtype,
                            target_stride,
                            tile,
                            aligned_m,
                            aligned_n,
                            aligned_k,
                            layouts.clone(),
                        ),
                        Some(&kwargs),
                    )?
                    .extract()?;

                Ok(driver::Compiled {
                    function,
                    warps,
                    shared,
                    plain,
                    cluster: 1,
                    types,
                })
            })
            .map_err(|e: PyErr| e.to_string())
        })?;

        let combine_key = format!("lce_combine|cuda:{device}|{m}|{tiles}");

        let combine = driver::compiled(&combine_key, || {
            Python::attach(|py| {
                let (function, warps, shared, plain, types) = py
                    .import("lumen.codegen.dot_general.cuda.launch")?
                    .getattr("compile_linear_cross_entropy_combine")?
                    .call1((m, tiles))?
                    .extract()?;

                Ok(driver::Compiled {
                    function,
                    warps,
                    shared,
                    plain,
                    cluster: 1,
                    types,
                })
            })
            .map_err(|e: PyErr| e.to_string())
        })?;

        let peaks_ptr = scratch.data_ptr() as u64;
        let sums_ptr = peaks_ptr + (m * tiles * 4) as u64;
        let peaks = Value::Pointer(peaks_ptr, DType::F32);
        let sums = Value::Pointer(sums_ptr, DType::F32);
        let out_ptr = Value::Pointer(out.data_ptr() as u64, DType::F32);

        let address = |v: Value| match v {
            Value::Struct(raw, _) => Value::Struct(raw, 8),
            v => v,
        };

        let stage1 = [
            address(a),
            address(b),
            Value::of(target),
            peaks,
            sums,
            out_ptr,
        ];

        Cuda::launch(CudaLaunch {
            kernel: &partials,
            grid: [m.div_ceil(config.tile_m) * tiles, 1, 1],
            values: &stage1,
        })?;

        Cuda::launch(CudaLaunch {
            kernel: &combine,
            grid: [m.div_ceil(4), 1, 1],
            values: &[peaks, sums, out_ptr],
        })
    }

    #[cfg(not(lumen_cuda_linked))]
    Err("linear_cross_entropy: CUDA kernels launch only where lumen links CUDA".into())
}

/// Widest copy width (16/8/4/2) dividing address, contiguous extent and non-unit strides.
#[cfg(lumen_cuda_linked)]
fn copy_bytes(t: &crate::Tensor) -> usize {
    let size = t.dtype().size_of();
    let address = t.data_ptr() as usize;

    let contiguous = t
        .shape()
        .iter()
        .zip(t.strides())
        .find(|&(_, &s)| s == 1)
        .map_or(1, |(&d, _)| d);

    let fits = |v: usize| {
        address.is_multiple_of(v)
            && (contiguous * size).is_multiple_of(v)
            && t.strides()
                .iter()
                .all(|&s| s == 1 || (s * size).is_multiple_of(v))
    };

    [16, 8, 4, 2]
        .into_iter()
        .find(|&v| v <= size || fits(v))
        .unwrap_or(size)
        .max(size)
}

#[cfg_attr(not(lumen_cuda_linked), allow(unused_variables))]
pub(crate) fn cuda_attention(
    forward: &crate::codegen::attention::cuda::Forward,
    tensors: &[crate::Tensor],
    config: &crate::codegen::attention::cuda::Config,
) -> Result<(), String> {
    current(&tensors[0]);
    crate::profiler::launched::launched(
        crate::graph_compiler::passes::attention_forward::FORWARD,
        || None,
    );

    #[cfg(lumen_cuda_linked)]
    {
        use crate::graph_compiler::passes::attention_forward::Score;
        use crate::runtime::kernel::cuda::driver::{self, PARAM_BYTES, Value};

        let Device::Cuda(device) = tensors[0].device() else {
            return Err("flash_attention: the CUDA kernel ran on a host tensor".into());
        };

        let dtype = dtype_name(forward.dtype);
        let layouts: Vec<(Vec<usize>, Vec<usize>)> = forward
            .operands
            .iter()
            .map(|o| (o.shape.clone(), o.strides.clone()))
            .collect();

        let scores: Vec<(&str, f64, &str)> = forward
            .scores
            .iter()
            .map(|s| match *s {
                Score::Round(d) => ("round", 0.0, dtype_name(d)),
                Score::Mul(c, d) => ("mul", c, dtype_name(d)),
            })
            .collect();

        let tile = (
            config.tile_m,
            config.tile_n,
            config.stages,
            config.warps,
            config.q_in_regs,
        );
        let (heads_per_kv, causal) = (forward.heads_per_kv, forward.causal);

        let key = format!(
            "flash_attention|cuda:{device}|{dtype}|{layouts:?}|{heads_per_kv}|{causal:?}|{scores:?}|{tile:?}"
        );

        let kernel = driver::compiled(&key, || {
            Python::attach(|py| {
                let (function, warps, shared, plain, types) = py
                    .import("lumen.codegen.attention.cuda.launch")?
                    .getattr("compile")?
                    .call1((
                        dtype,
                        layouts.clone(),
                        heads_per_kv,
                        causal,
                        scores.clone(),
                        tile,
                    ))?
                    .extract()?;

                Ok(driver::Compiled {
                    function,
                    warps,
                    shared,
                    plain,
                    cluster: 1,
                    types,
                })
            })
            .map_err(|e: PyErr| e.to_string())
        })?;

        // Compiled for these exact layouts, the kernel takes each operand as its first element's address.
        let values: Vec<Value> = forward
            .operands
            .iter()
            .zip(tensors)
            .map(|(o, t)| {
                let mut raw = [0u8; PARAM_BYTES];
                let at = t.data_ptr() as u64 + (o.offset * t.dtype().size_of()) as u64;
                raw[..8].copy_from_slice(&at.to_le_bytes());
                Value::Struct(raw, 8)
            })
            .collect();

        let [outer, heads, sq] = forward.grid;

        Cuda::launch(CudaLaunch {
            kernel: &kernel,
            grid: [sq.div_ceil(config.tile_m), heads, outer],
            values: &values,
        })
    }

    #[cfg(not(lumen_cuda_linked))]
    Err("flash_attention: CUDA kernels launch only where lumen links CUDA".into())
}

/// CuTe tensor struct (address, int32 extents padded to 8 bytes, non-unit-stride int64 strides) in
/// (rows, cols, batch) order, or (cols, rows, batch) when `swapped`.
#[cfg(lumen_cuda_linked)]
fn gemm_tensor(
    t: &crate::Tensor,
    swapped: bool,
    names: [&'static str; 2],
) -> Result<(&'static str, crate::runtime::kernel::cuda::driver::Value), String> {
    use crate::runtime::kernel::cuda::driver::{PARAM_BYTES, Value};

    let (shape, strides, rank) = (t.shape(), t.strides(), t.shape().len());
    let (rows, cols) = (rank - 2, rank - 1);

    let contiguous = match (strides[rows], strides[cols]) {
        (_, 1) => cols,
        (1, _) => rows,
        _ => {
            return Err(format!(
                "dot_general: the CUDA GEMM read an operand of strides {strides:?}"
            ));
        }
    };

    let mut modes = if swapped {
        vec![cols, rows]
    } else {
        vec![rows, cols]
    };
    modes.extend((rank == 3).then_some(0));

    let mut raw = [0u8; PARAM_BYTES];
    let mut at = 0;

    let mut put = |bytes: &[u8]| {
        raw[at..at + bytes.len()].copy_from_slice(bytes);
        at += bytes.len();
    };

    put(&(t.data_ptr() as u64).to_le_bytes());

    for &mode in &modes {
        put(&(shape[mode] as i32).to_le_bytes());
    }

    if modes.len() % 2 == 1 {
        put(&[0; 4]);
    }

    for &mode in modes.iter().filter(|&&mode| mode != contiguous) {
        put(&(strides[mode] as i64).to_le_bytes());
    }

    let name = names[(contiguous == cols) as usize];
    Ok((name, Value::Struct(raw, at)))
}

#[cfg_attr(not(lumen_cuda_linked), allow(unused_variables))]
pub(crate) fn cuda_row(
    name: &str,
    source: &str,
    tensors: &[crate::Tensor],
    rows: usize,
    width: usize,
) -> Result<bool, String> {
    current(&tensors[0]);

    #[cfg(lumen_cuda_linked)]
    {
        use crate::runtime::kernel::cuda::driver::{self, Class, Value};
        use std::collections::HashMap;
        use std::sync::{Mutex, PoisonError};

        static ROWS_PER_BLOCK: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

        let Device::Cuda(device) = tensors[0].device() else {
            return Err(format!(
                "{name}: a CUDA row kernel launched on a host tensor"
            ));
        };

        let mut values: Vec<Value> = tensors.iter().map(Value::of).collect();
        let key = format!("{}|{width}", driver::key(name, device, &values));

        let kernel = driver::compiled(&key, || {
            let aligned = values
                .iter()
                .all(|v| matches!(v.class(), Class::Pointer(_, true)));

            let max_smem = driver::max_shared_memory(device)?;

            Python::attach(|py| {
                let (function, warps, shared, plain, types, cluster, rows_per_block): (
                    usize,
                    u32,
                    u32,
                    bool,
                    Vec<String>,
                    u32,
                    usize,
                ) = py
                    .import("lumen.codegen.row.cuda.kernel")?
                    .getattr("compile")?
                    .call1((name, source, aligned, width, max_smem))?
                    .extract()?;

                if function != 0 {
                    ROWS_PER_BLOCK
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .get_or_insert_with(HashMap::new)
                        .insert(function, rows_per_block);
                }

                Ok(driver::Compiled {
                    function,
                    warps,
                    shared,
                    plain,
                    cluster,
                    types,
                })
            })
            .map_err(|e: PyErr| e.to_string())
        })?;

        if kernel.function == 0 {
            return Ok(false);
        }

        let rows_per_block = ROWS_PER_BLOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .and_then(|m| m.get(&kernel.function).copied())
            .ok_or(format!(
                "{name}: missing rows_per_block for compiled kernel"
            ))?;

        let blocks = rows.div_ceil(rows_per_block);
        values.push(Value::Int(rows as i128));
        crate::profiler::launched::launched(name, || Some(source.to_string()));

        Cuda::launch(CudaLaunch {
            kernel: &kernel,
            grid: [blocks, kernel.cluster as usize, 1],
            values: &values,
        })?;

        Ok(true)
    }

    #[cfg(not(lumen_cuda_linked))]
    Err(format!(
        "{name}: CUDA kernels launch only where lumen links CUDA"
    ))
}

#[cfg_attr(not(lumen_cuda_linked), allow(unused_variables))]
pub(crate) fn cuda_launch(
    name: &str,
    source: &str,
    tensors: &[crate::Tensor],
    outputs: usize,
    segments: &[usize],
) -> Result<(), String> {
    current(&tensors[0]);

    crate::profiler::launched::launched(name, || Some(source.to_string()));

    #[cfg(lumen_cuda_linked)]
    {
        use crate::codegen::elementwise::cuda::{Shape, UNTUNED};
        use crate::codegen::horizontal::cuda::total_blocks;
        use crate::runtime::kernel::cuda::driver::{self, Class, Value};

        let Device::Cuda(device) = tensors[0].device() else {
            return Err(format!("{name}: a CUDA kernel launched on a host tensor"));
        };

        let values: Vec<Value> = tensors.iter().map(Value::of).collect();
        let key = driver::key(name, device, &values);
        let widest = tensors
            .iter()
            .map(|t| t.dtype().size_of())
            .max()
            .unwrap_or(1);

        let compiled = |(threads, step_bytes): Shape| {
            driver::compiled(&format!("{key}|{threads}x{step_bytes}"), || {
                let dtypes = tensors
                    .iter()
                    .map(|t| crate::codegen::devices::cuda::cute_type(t.dtype()))
                    .collect::<Option<Vec<&str>>>()
                    .ok_or(format!("{name}: a dtype CuTe has no type for"))?;

                let aligned = values
                    .iter()
                    .all(|v| matches!(v.class(), Class::Pointer(_, true)));

                Python::attach(|py| {
                    let (function, warps, shared, plain, types) = py
                        .import("lumen.codegen.devices.cuda")?
                        .getattr("compile")?
                        .call1((name, source, dtypes, aligned, threads, step_bytes))?
                        .extract()?;

                    Ok(driver::Compiled {
                        function,
                        warps,
                        shared,
                        plain,
                        cluster: 1,
                        types,
                    })
                })
                .map_err(|e: PyErr| e.to_string())
            })
        };

        let total: usize = segments.iter().sum();

        let shape = match super::config::config().autotune && total >= TUNED_ELEMENTS {
            true => tuned(&key, tensors, outputs, |shape| {
                let kernel = compiled(shape)?;
                Ok((kernel, total_blocks(segments, widest, shape)))
            })?,
            false => UNTUNED,
        };

        let kernel = compiled(shape)?;
        Cuda::launch(CudaLaunch {
            kernel: &kernel,
            grid: [total_blocks(segments, widest, shape), 1, 1],
            values: &values,
        })
    }

    #[cfg(not(lumen_cuda_linked))]
    Err(format!(
        "{name}: CUDA kernels launch only where lumen links CUDA"
    ))
}

/// Below this, launch overhead outweighs tuning and compile cost.
#[cfg(lumen_cuda_linked)]
const TUNED_ELEMENTS: usize = 1 << 20;

/// Uses scratch copies of outputs so aliased inputs stay untouched.
#[cfg(lumen_cuda_linked)]
fn tuned(
    key: &str,
    tensors: &[crate::Tensor],
    outputs: usize,
    build: impl Fn(
        crate::codegen::elementwise::cuda::Shape,
    ) -> Result<
        (
            std::sync::Arc<crate::runtime::kernel::cuda::driver::Compiled>,
            usize,
        ),
        String,
    >,
) -> Result<crate::codegen::elementwise::cuda::Shape, String> {
    use crate::codegen::elementwise::cuda::{Shape, shapes};
    use crate::runtime::kernel::cuda::driver::{self, Value};
    use std::collections::HashMap;
    use std::sync::{Mutex, PoisonError};

    static TUNED: Mutex<Option<HashMap<String, Shape>>> = Mutex::new(None);

    let found = TUNED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get_or_insert_with(HashMap::new)
        .get(key)
        .copied();

    if let Some(shape) = found {
        return Ok(shape);
    }

    let device = tensors[0].device();
    let inputs = tensors.len() - outputs;

    let scratch: Vec<crate::Tensor> = tensors[inputs..]
        .iter()
        .map(|t| {
            let options = crate::TensorOptions::new().dtype(t.dtype()).device(device);
            unsafe { crate::Tensor::empty(t.shape(), options) }
        })
        .collect();

    let values: Vec<Value> = tensors[..inputs]
        .iter()
        .chain(&scratch)
        .map(Value::of)
        .collect();

    let time = |kernel: &driver::Compiled, blocks: usize| -> Result<f64, String> {
        const REPS: usize = 10;

        Cuda::launch(CudaLaunch {
            kernel,
            grid: [blocks, 1, 1],
            values: &values,
        })?;
        let mut best = f64::INFINITY;

        for _ in 0..2 {
            device.check()?;
            let mut start = device.backend().event(device.index(), true)?;
            let mut end = device.backend().event(device.index(), true)?;
            start.record()?;

            for _ in 0..REPS {
                Cuda::launch(CudaLaunch {
                    kernel,
                    grid: [blocks, 1, 1],
                    values: &values,
                })?;
            }

            end.record()?;
            end.synchronize()?;
            best = best.min(start.elapsed_time(end.as_ref())? / 1e3 / REPS as f64);
        }

        Ok(best)
    };

    let mut fastest = (f64::INFINITY, crate::codegen::elementwise::cuda::UNTUNED);

    for shape in shapes() {
        let (kernel, blocks) = build(shape)?;
        let seconds = time(&kernel, blocks)?;

        if seconds < fastest.0 {
            fastest = (seconds, shape);
        }
    }

    TUNED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get_or_insert_with(HashMap::new)
        .insert(key.to_owned(), fastest.1);

    Ok(fastest.1)
}

#[pyfunction]
fn attentions<'py>(
    py: Python<'py>,
    graph: PyRef<'_, PyGraph>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    use crate::graph_compiler::passes::attention_forward::{Score, traced};
    let nodes = graph.inner.nodes();

    traced(&graph.inner)
        .into_iter()
        .map(|(a, out, members)| {
            let d = PyDict::new(py);
            let (d1, d2) = (&nodes[a.dot1], &nodes[a.dot2]);
            d.set_item("q", d1.inputs[0])?;
            d.set_item("k", d1.inputs[1])?;
            d.set_item("v", d2.inputs[1])?;
            d.set_item("scores", d1.output)?;
            d.set_item("dot", d2.output)?;
            d.set_item("out", out)?;
            d.set_item("max", a.max)?;
            d.set_item("sum", a.sum)?;

            let chain: Vec<Bound<'py, PyAny>> = a
                .scores
                .iter()
                .map(|s| match *s {
                    Score::Round(t) => ("round", dtype_name(t))
                        .into_pyobject(py)
                        .map(|t| t.into_any()),
                    Score::Mul(c, t) => ("mul", c, dtype_name(t))
                        .into_pyobject(py)
                        .map(|t| t.into_any()),
                })
                .collect::<PyResult<_>>()?;

            d.set_item("chain", chain)?;
            d.set_item("causal", a.causal)?;

            let dropout = match &a.dropout {
                Some(drop) => {
                    let dict = PyDict::new(py);
                    dict.set_item("mask", drop.mask)?;
                    dict.set_item("scale", drop.scale)?;
                    dict.into_any()
                }
                None => py.None().into_bound(py),
            };

            d.set_item("dropout", dropout)?;
            d.set_item("members", members)?;
            Ok(d)
        })
        .collect()
}

#[pyfunction]
fn rms_norms<'py>(py: Python<'py>, graph: PyRef<'_, PyGraph>) -> PyResult<Vec<Bound<'py, PyDict>>> {
    crate::graph_compiler::utils::rms_norm::rms_norms(&graph.inner)
        .into_iter()
        .map(|r| {
            let d = PyDict::new(py);
            d.set_item("x", r.x)?;
            d.set_item("out", r.out)?;
            d.set_item("weight", r.weight)?;
            d.set_item("rms", r.rms)?;
            d.set_item("inverse", r.inverse)?;
            d.set_item("members", r.members)?;
            Ok(d)
        })
        .collect()
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_capture_launches, m)?)?;
    m.add_function(wrap_pyfunction!(_captured_launches, m)?)?;
    m.add_function(wrap_pyfunction!(_kernel_source, m)?)?;
    m.add_function(wrap_pyfunction!(attentions, m)?)?;
    m.add_function(wrap_pyfunction!(rms_norms, m)?)?;
    m.add_class::<PyPlan>()
}
