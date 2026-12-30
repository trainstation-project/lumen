use std::sync::Arc;

use crate::allocator::Allocator;
use crate::device::DeviceBackend;
use crate::device::tpu::Tpu;
use crate::runtime::device_transfer::DeviceTransfer;
use crate::runtime::wait::DeviceWait;

unsafe extern "C" {
    fn lumen_tpu_opened() -> i32;
    fn lumen_tpu_device_count() -> i32;
    fn lumen_tpu_error() -> *const std::ffi::c_char;
    fn lumen_tpu_memory(index: i32, in_use: *mut i64, limit: *mut i64) -> i32;
    fn lumen_tpu_kind(index: i32, dst: *mut std::ffi::c_char, size: usize) -> i32;
}

/// Whether the TPU runtime is open.
pub(crate) fn opened() -> bool {
    unsafe { lumen_tpu_opened() != 0 }
}

/// The message of the last failed TPU call.
pub(crate) fn error() -> String {
    unsafe { std::ffi::CStr::from_ptr(lumen_tpu_error()) }
        .to_string_lossy()
        .into_owned()
}

/// The bytes in use and the memory limit of TPU `index`.
pub(crate) fn memory(index: usize) -> Result<(usize, usize), String> {
    let (mut in_use, mut limit) = (0, 0);

    match unsafe { lumen_tpu_memory(index as i32, &mut in_use, &mut limit) } {
        0 => Ok((in_use.max(0) as usize, limit.max(0) as usize)),
        _ => Err(error()),
    }
}

/// PJRT's name for TPU `index`, if it is attached.
pub(crate) fn kind_of(index: usize) -> Option<&'static str> {
    let mut kind = [0u8; 64];

    if unsafe { lumen_tpu_kind(index as i32, kind.as_mut_ptr().cast(), kind.len()) } != 0 {
        return None;
    }

    let kind = std::ffi::CStr::from_bytes_until_nul(&kind)
        .ok()?
        .to_str()
        .ok()?;
    Some(Box::leak(kind.to_owned().into_boxed_str()))
}

/// Device `index`'s allocator, made on first use.
fn allocator_of(index: usize) -> Arc<crate::allocator::tpu::TpuAllocator> {
    use crate::allocator::tpu::TpuAllocator;
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    static ALLOCATORS: OnceLock<Mutex<HashMap<usize, Arc<TpuAllocator>>>> = OnceLock::new();

    let allocators = ALLOCATORS.get_or_init(Default::default);
    let mut allocators = allocators.lock().unwrap_or_else(|e| e.into_inner());
    let allocator = allocators.entry(index);
    Arc::clone(allocator.or_insert_with(|| Arc::new(TpuAllocator::new(index))))
}

impl DeviceBackend for Tpu {
    fn name(&self) -> &'static str {
        "tpu"
    }

    fn device_count(&self) -> usize {
        unsafe { lumen_tpu_device_count() }.max(0) as usize
    }

    fn check(&self, index: usize) -> Result<(), String> {
        let count = self.device_count();

        if index < count {
            return Ok(());
        }

        let why = match count {
            0 => format!("; {}", error()),
            _ => String::new(),
        };

        Err(format!(
            "TPU device {index} is not available ({count} device(s) found{why})"
        ))
    }

    fn allocator(&self, index: usize) -> Arc<dyn Allocator> {
        allocator_of(index)
    }

    fn transfer(&self) -> &dyn DeviceTransfer {
        self
    }

    fn wait(&self) -> &dyn DeviceWait {
        self
    }

    fn event(
        &self,
        index: usize,
        timing: bool,
    ) -> Result<Box<dyn crate::runtime::event::Event>, String> {
        Ok(Box::new(crate::runtime::event::tpu::TpuEvent::new(
            index, timing,
        )))
    }
}
