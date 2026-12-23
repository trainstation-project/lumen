use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate as core;
use crate::graph_compiler::config::PyCompilerConfig;

#[pyclass(name = "Config", module = "lumen")]
struct Config;

#[pymethods]
impl Config {
    /// PJRT's name for the TPU lumen plans kernels for (`device::tpu::chip`): the attached one unless set.
    #[getter]
    fn tpu_kind(&self) -> &'static str {
        core::device::tpu::chip::kind()
    }

    /// Plans TPU kernels for the TPU PJRT calls `kind`, or with `None` the attached one; kernels compiled before keep
    /// their sizes.
    #[setter]
    fn set_tpu_kind(&self, kind: Option<&str>) {
        core::device::tpu::chip::set_kind(kind);
    }

    /// The compiler's settings, every device's compiler reading them.
    #[getter]
    fn compiler(&self) -> PyCompilerConfig {
        PyCompilerConfig
    }

    /// Shows the TPU planned for.
    fn __repr__(&self) -> String {
        format!(
            "{}.config(tpu_kind='{}')",
            crate::LIBRARY_NAME,
            core::device::tpu::chip::kind()
        )
    }

    /// The settings in `values` set while in use, as a `with` block or a function decorator, each
    /// restored on the way out (`lumen.config.patch(tpu_kind=...)`).
    #[pyo3(signature = (**values))]
    fn patch<'py>(
        slf: &Bound<'py, Self>,
        values: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        patch(slf.as_any(), values)
    }
}

/// A `lumen.config.Patch` of `target`'s settings in `values` (none if `None`): the Python shim's context
/// manager and decorator, shared by `lumen.config` and `lumen.config.compiler`.
pub(crate) fn patch<'py>(
    target: &Bound<'py, PyAny>,
    values: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = target.py();

    let values = match values {
        Some(v) => v.clone(),
        None => PyDict::new(py),
    };

    py.import("lumen.config")?
        .getattr("Patch")?
        .call1((target, values))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Config>()?;
    m.add("config", Config)
}
