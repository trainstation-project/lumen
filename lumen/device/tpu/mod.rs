use super::DeviceBackend;

pub mod chip;
pub mod layout;

pub struct Tpu;
pub static TPU: &dyn DeviceBackend = &Tpu;

impl Tpu {
    pub fn opened(&self) -> bool {
        super::tpu_backend::opened()
    }
}

#[allow(dead_code)]
pub(crate) fn error() -> String {
    super::tpu_backend::error()
}

pub(crate) fn memory(index: usize) -> Result<(usize, usize), String> {
    super::tpu_backend::memory(index)
}

#[cfg(all(test, lumen_tpu_linked))]
pub(crate) mod tests;
