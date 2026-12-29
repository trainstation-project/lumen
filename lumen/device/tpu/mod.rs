//! The TPU device backend, backed by the PJRT shim linked in with the `tpu` feature.

use std::sync::Arc;

use super::{DeviceBackend, DeviceTransfer};
use crate::allocator::Allocator;
use crate::runtime::wait::DeviceWait;

pub mod chip;
pub mod layout;

#[cfg(lumen_tpu_linked)]
unsafe extern "C" {
    fn lumen_tpu_opened() -> i32;
    fn lumen_tpu_device_count() -> i32;
    fn lumen_tpu_error() -> *const std::ffi::c_char;
    fn lumen_tpu_memory(index: i32, in_use: *mut i64, limit: *mut i64) -> i32;
}

/// The message of the last failed TPU call.
#[cfg(lumen_tpu_linked)]
pub(crate) fn error() -> String {
    unsafe { std::ffi::CStr::from_ptr(lumen_tpu_error()) }
        .to_string_lossy()
        .into_owned()
}

/// The bytes in use and the memory limit of TPU `index`.
#[cfg(lumen_tpu_linked)]
pub(crate) fn memory(index: usize) -> Result<(usize, usize), String> {
    let (mut in_use, mut limit) = (0, 0);

    match unsafe { lumen_tpu_memory(index as i32, &mut in_use, &mut limit) } {
        0 => Ok((in_use.max(0) as usize, limit.max(0) as usize)),
        _ => Err(error()),
    }
}

/// Serialises tests that need a whole TPU.
#[cfg(all(test, lumen_tpu_linked))]
pub(crate) static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The TPU device backend.
pub struct Tpu;
/// The TPU backend as a `DeviceBackend`.
pub static TPU: &dyn DeviceBackend = &Tpu;

impl Tpu {
    /// Device `index`'s allocator, made on first use.
    #[cfg(lumen_tpu_linked)]
    pub(crate) fn allocator_of(index: usize) -> Arc<crate::allocator::tpu::TpuAllocator> {
        use crate::allocator::tpu::TpuAllocator;
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};

        static ALLOCATORS: OnceLock<Mutex<HashMap<usize, Arc<TpuAllocator>>>> = OnceLock::new();

        let allocators = ALLOCATORS.get_or_init(Default::default);
        let mut allocators = allocators.lock().unwrap_or_else(|e| e.into_inner());
        let allocator = allocators.entry(index);
        Arc::clone(allocator.or_insert_with(|| Arc::new(TpuAllocator::new(index))))
    }

    /// Whether the TPU runtime is open; always false without TPU support.
    pub fn opened(&self) -> bool {
        #[cfg(lumen_tpu_linked)]
        {
            unsafe { lumen_tpu_opened() != 0 }
        }

        #[cfg(not(lumen_tpu_linked))]
        {
            false
        }
    }
}

impl DeviceBackend for Tpu {
    fn name(&self) -> &'static str {
        "tpu"
    }

    fn device_count(&self) -> usize {
        #[cfg(lumen_tpu_linked)]
        {
            unsafe { lumen_tpu_device_count() }.max(0) as usize
        }

        #[cfg(not(lumen_tpu_linked))]
        {
            0
        }
    }

    fn check(&self, index: usize) -> Result<(), String> {
        let count = self.device_count();

        if index < count {
            return Ok(());
        }

        #[cfg(lumen_tpu_linked)]
        let why = match count {
            0 => format!("; {}", error()),
            _ => String::new(),
        };

        #[cfg(not(lumen_tpu_linked))]
        let why = "; lumen was built without TPU support (the `tpu` feature, on Linux)";

        Err(format!(
            "TPU device {index} is not available ({count} device(s) found{why})"
        ))
    }

    #[cfg(lumen_tpu_linked)]
    fn allocator(&self, index: usize) -> Arc<dyn Allocator> {
        Tpu::allocator_of(index)
    }

    #[cfg(not(lumen_tpu_linked))]
    fn allocator(&self, _index: usize) -> Arc<dyn Allocator> {
        unreachable!("TPU is never available without its runtime")
    }

    #[cfg(lumen_tpu_linked)]
    fn transfer(&self) -> &dyn DeviceTransfer {
        self
    }

    #[cfg(not(lumen_tpu_linked))]
    fn transfer(&self) -> &dyn DeviceTransfer {
        unreachable!("TPU is never available without its runtime")
    }

    #[cfg(lumen_tpu_linked)]
    fn wait(&self) -> &dyn DeviceWait {
        self
    }

    #[cfg(not(lumen_tpu_linked))]
    fn wait(&self) -> &dyn DeviceWait {
        unreachable!("TPU is never available without its runtime")
    }

    #[cfg(lumen_tpu_linked)]
    fn event(
        &self,
        index: usize,
        timing: bool,
    ) -> Result<Box<dyn crate::runtime::event::Event>, String> {
        Ok(Box::new(crate::runtime::event::tpu::TpuEvent::new(
            index, timing,
        )))
    }

    #[cfg(not(lumen_tpu_linked))]
    fn event(
        &self,
        _index: usize,
        _timing: bool,
    ) -> Result<Box<dyn crate::runtime::event::Event>, String> {
        unreachable!("TPU is never available without its runtime")
    }
}
