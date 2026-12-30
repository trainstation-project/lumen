//! The TPU device type and layout helpers. The importer selects its linked or unavailable backend implementation.

use super::DeviceBackend;

pub mod chip;
pub mod layout;

/// Only the tests of the modules the TPU runtime links take the lock it holds.

/// The TPU device backend.
pub struct Tpu;
/// The TPU backend as a `DeviceBackend`.
pub static TPU: &dyn DeviceBackend = &Tpu;

impl Tpu {
    /// Whether the TPU runtime is open.
    pub fn opened(&self) -> bool {
        super::tpu_backend::opened()
    }
}

/// The message of the last failed TPU call.
#[allow(dead_code)]
pub(crate) fn error() -> String {
    super::tpu_backend::error()
}

/// The bytes in use and the memory limit of TPU `index`.
pub(crate) fn memory(index: usize) -> Result<(usize, usize), String> {
    super::tpu_backend::memory(index)
}

#[cfg(all(test, lumen_tpu_linked))]
pub(crate) mod tests;
