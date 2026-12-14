//! The TPU device backend, backed by the PJRT shim linked in with the `tpu` feature.

use std::sync::Arc;

use super::DeviceBackend;
use crate::allocator::Allocator;

pub mod layout;

/// Bindings to the C shim around the TPU runtime; failing calls leave their message for `lumen_tpu_error`.
#[cfg(lumen_tpu_linked)]
pub(crate) mod ffi {
    use std::ffi::{c_char, c_void};

    unsafe extern "C" {
        pub fn lumen_tpu_opened() -> i32;
        pub fn lumen_tpu_device_count() -> i32;
        pub fn lumen_tpu_error() -> *const c_char;
        pub fn lumen_tpu_alloc(index: i32, nbytes: usize, address: *mut usize) -> *mut c_void;
        pub fn lumen_tpu_free(buffer: *mut c_void);

        pub fn lumen_tpu_read(
            buffer: *mut c_void,
            size: usize,
            offset: usize,
            dst: *mut c_void,
            nbytes: usize,
        ) -> i32;

        pub fn lumen_tpu_compile(code: *const c_char, size: usize, index: i32) -> *mut c_void;

        pub fn lumen_tpu_run(
            executable: *mut c_void,
            index: i32,
            scalars: *const i32,
            count: usize,
            host: *const c_void,
            nbytes: usize,
            buffers: *mut *mut c_void,
            num_buffers: usize,
            num_written: usize,
        ) -> i32;

        pub fn lumen_tpu_address(buffer: *mut c_void) -> usize;
        pub fn lumen_tpu_wait(buffer: *mut c_void) -> i32;
        pub fn lumen_tpu_ready_event(buffer: *mut c_void) -> *mut c_void;

        pub fn lumen_tpu_on_ready(
            event: *mut c_void,
            done: unsafe extern "C" fn(*mut c_void, i32),
            user: *mut c_void,
        ) -> i32;

        pub fn lumen_tpu_event_free(event: *mut c_void);
        pub fn lumen_tpu_profiler_start() -> i32;
        pub fn lumen_tpu_profiler_stop(data: *mut *const u8, size: *mut usize) -> i32;
        pub fn lumen_tpu_profiler_free();

        #[cfg(test)]
        pub fn lumen_tpu_memory(index: i32, in_use: *mut i64, limit: *mut i64) -> i32;
    }
}

/// The message of the last failed TPU call.
#[cfg(lumen_tpu_linked)]
pub(crate) fn error() -> String {
    unsafe { std::ffi::CStr::from_ptr(ffi::lumen_tpu_error()) }
        .to_string_lossy()
        .into_owned()
}

/// The bytes in use and the memory limit of TPU `index`.
#[cfg(all(test, lumen_tpu_linked))]
pub(crate) fn memory(index: usize) -> Result<(usize, usize), String> {
    let (mut in_use, mut limit) = (0, 0);

    match unsafe { ffi::lumen_tpu_memory(index as i32, &mut in_use, &mut limit) } {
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
    /// The TPU allocators created so far, by device index.
    #[cfg(lumen_tpu_linked)]
    pub(crate) fn allocators() -> std::sync::MutexGuard<
        'static,
        std::collections::HashMap<usize, Arc<crate::allocator::tpu::TpuAllocator>>,
    > {
        use crate::allocator::tpu::TpuAllocator;
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};

        static ALLOCATORS: OnceLock<Mutex<HashMap<usize, Arc<TpuAllocator>>>> = OnceLock::new();

        let allocators = ALLOCATORS.get_or_init(Default::default);
        let allocators = allocators.lock();
        allocators.unwrap_or_else(|e| e.into_inner())
    }

    /// Whether the TPU runtime is open; always false without TPU support.
    pub fn opened(&self) -> bool {
        #[cfg(lumen_tpu_linked)]
        {
            unsafe { ffi::lumen_tpu_opened() != 0 }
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
            unsafe { ffi::lumen_tpu_device_count() }.max(0) as usize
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
        use crate::allocator::tpu::TpuAllocator;

        let mut allocators = Tpu::allocators();

        let allocator = allocators
            .entry(index)
            .or_insert_with(|| Arc::new(TpuAllocator::new(index)));

        Arc::clone(allocator) as Arc<dyn Allocator>
    }

    #[cfg(not(lumen_tpu_linked))]
    fn allocator(&self, _index: usize) -> Arc<dyn Allocator> {
        unreachable!("TPU is never available without its runtime")
    }
}
