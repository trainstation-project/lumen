//! Lowering TPU kernels to Mosaic: each Pallas kernel (or generated program) traced by
//! `lumen.codegen.devices.tpu.pallas` for a device's memory, once per spec and device.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::codegen::devices::tpu::GENERATED;

/// Mosaic source of `module`'s kernel for JSON `spec`, lowered by `lumen.codegen.devices.tpu.pallas`.
#[cfg(feature = "python")]
fn lower(module: &str, spec: &str) -> Result<String, String> {
    use pyo3::prelude::*;

    Python::attach(|py| {
        py.import("lumen.codegen.devices.tpu.pallas")?
            .call_method1("lower", (module, spec))?
            .extract::<String>()
    })
    .map_err(|e| e.to_string())
}

/// Mosaic source of the generated program `source` (defining `program(device)`), traced on the device the JSON
/// `device` describes (its scalars, host rows and memory rows, and any carried window) by
/// `lumen.codegen.devices.tpu.pallas`.
#[cfg(feature = "python")]
fn lower_source(source: &str, device: &str) -> Result<String, String> {
    use pyo3::prelude::*;

    Python::attach(|py| {
        py.import("lumen.codegen.devices.tpu.pallas")?
            .call_method1("lower_source", (source, device))?
            .extract::<String>()
    })
    .map_err(|e| e.to_string())
}

/// Fails: TPU kernels are traced from Python.
#[cfg(not(feature = "python"))]
fn lower_source(_: &str, _: &str) -> Result<String, String> {
    Err("generated TPU kernels are lumen.kernels.pallas programs, traced from Python: run lumen from Python".into())
}

/// Fails: TPU kernels are traced from Python.
#[cfg(not(feature = "python"))]
fn lower(module: &str, _spec: &str) -> Result<String, String> {
    Err(format!(
        "{module}: TPU kernels are lumen.kernels.pallas kernels, traced from Python: run lumen from Python"
    ))
}

/// Mosaic of `module` for `spec`, cached per `(module, spec)`.
fn lowered(module: &str, spec: &str) -> Result<Arc<str>, String> {
    cached(format!("{module} {spec}"), || lower(module, spec))
}

/// Mosaic cached under `key`, lowered by `lower` the first time.
fn cached(key: String, lower: impl FnOnce() -> Result<String, String>) -> Result<Arc<str>, String> {
    static CACHE: OnceLock<Mutex<HashMap<String, Arc<str>>>> = OnceLock::new();

    let cache = || {
        CACHE
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    };

    if let Some(mosaic) = cache().get(&key) {
        return Ok(Arc::clone(mosaic));
    }

    let mosaic: Arc<str> = lower()?.into();
    cache().insert(key, Arc::clone(&mosaic));
    Ok(mosaic)
}

/// The device JSON fields of a kernel with `scalars` scalars and `host` host rows whose buffers are `located`: their
/// rows (`buffers`), those it writes (`written`) and, for each scalar, the buffer its row is in (`at`, `null` for
/// other scalars). The located pointers are its first scalars, and with `prefetch` its last one.
pub(crate) fn device(
    scalars: usize,
    host: Option<usize>,
    (located, writes): (&crate::runtime::kernel::tpu::Located, &[usize]),
    prefetch: bool,
) -> String {
    let rows: Vec<String> = located
        .buffers
        .iter()
        .map(|b| b.rows().to_string())
        .collect();
    let mut at = vec!["null".to_string(); scalars];
    let first = located.at.len() - usize::from(prefetch);

    for (k, b) in located.at[..first].iter().enumerate() {
        at[k] = b.to_string();
    }

    if prefetch {
        at[scalars - 1] = located.at[first].to_string();
    }

    let writes: Vec<String> = writes.iter().map(|w| w.to_string()).collect();

    format!(
        "\"scalars\": {scalars}, \"host_rows\": {}, \"buffers\": [{}], \"written\": [{}], \"at\": [{}]",
        host.map_or("null".to_string(), |h| h.to_string()),
        rows.join(", "),
        writes.join(", "),
        at.join(", ")
    )
}

/// Mosaic of a kernel of `module` with spec `fields` on the `device` fields ([`device`]), and the full spec it was
/// lowered from; `carry` adds JSON fields of the window it is handed or hands on (`carry_in`, `carry_out`:
/// `codegen::devices::tpu::pallas.program`), or is empty.
pub(crate) fn lowering(
    module: &str,
    fields: &str,
    device: &str,
    carry: &str,
) -> Result<(Arc<str>, Arc<str>), String> {
    let mut device = device.to_owned();

    if !carry.is_empty() {
        device += &format!(", {carry}");
    }

    let spec = match (module, fields) {
        (GENERATED, source) => source.to_owned(),
        (_, "") => format!("{{{device}}}"),
        (_, fields) => format!("{{{fields}, {device}}}"),
    };

    // A generated program's Mosaic depends on the device's memory as well as its source.
    let mosaic = match module {
        GENERATED => cached(format!("{{{device}}}\n{spec}"), || {
            lower_source(&spec, &format!("{{{device}}}"))
        }),
        module => lowered(module, &spec),
    }?;

    Ok((mosaic, spec.into()))
}
