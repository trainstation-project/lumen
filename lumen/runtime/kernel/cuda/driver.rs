use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use half::{bf16, f16};

use crate::{DType, Tensor};

#[derive(Debug, Clone, Copy)]
pub(crate) enum Value {
    Pointer(u64, DType),
    Int(i128),
    Float(f64),
    Bool(bool),
    /// By-value struct; only the first `.1` bytes are valid.
    Struct([u8; PARAM_BYTES], usize),
}

pub(crate) const PARAM_BYTES: usize = 40;

impl Value {
    pub(crate) fn of(t: &Tensor) -> Self {
        Value::Pointer(t.data_ptr() as u64, t.dtype())
    }

    /// Reads a 1-element host tensor as a launch scalar (f64 as raw bits).
    pub(crate) fn scalar(t: &Tensor) -> Self {
        fn read<T: Copy>(t: &Tensor) -> T {
            assert!(
                matches!(t.device(), crate::Device::Cpu(_)),
                "a by-value scalar lives on the host"
            );

            unsafe { std::ptr::read_unaligned(t.data_ptr().cast::<T>()) }
        }

        match t.dtype() {
            DType::F64 => Value::Int(read::<f64>(t).to_bits() as i64 as i128),
            DType::F32 => Value::Float(read::<f32>(t) as f64),
            DType::F16 => Value::Float(f64::from(read::<f16>(t))),
            DType::BF16 => Value::Float(f64::from(read::<bf16>(t))),
            DType::Bool => Value::Bool(read::<u8>(t) != 0),
            DType::I8 => Value::Int(read::<i8>(t) as i128),
            DType::I16 => Value::Int(read::<i16>(t) as i128),
            DType::I32 => Value::Int(read::<i32>(t) as i128),
            DType::I64 => Value::Int(read::<i64>(t) as i128),
            DType::U8 => Value::Int(read::<u8>(t) as i128),
            DType::U16 => Value::Int(read::<u16>(t) as i128),
            DType::U32 => Value::Int(read::<u32>(t) as i128),
            DType::U64 => Value::Int(read::<u64>(t) as i128),
            d => Value::Pointer(t.data_ptr() as u64, d),
        }
    }

    pub(crate) fn class(&self) -> Class {
        match *self {
            Value::Pointer(at, dtype) => Class::Pointer(dtype, at % 16 == 0),
            Value::Int(v) => {
                let width = match v {
                    v if i32::try_from(v).is_ok() => Width::I32,
                    v if i64::try_from(v).is_ok() => Width::I64,
                    _ => Width::U64,
                };

                Class::Int(width, v % 16 == 0, v == 1)
            }
            Value::Float(_) => Class::Float,
            Value::Bool(_) => Class::Bool,
            Value::Struct(_, len) => Class::Struct(len),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Width {
    I32,
    I64,
    U64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Class {
    /// `(dtype, 16-byte aligned)`.
    Pointer(DType, bool),
    /// `(width, divisible by 16, equals 1)`.
    Int(Width, bool, bool),
    Float,
    Bool,
    Struct(usize),
}

impl Class {
    fn name(self) -> String {
        match self {
            Class::Pointer(dtype, aligned) => {
                format!("*{}{}", dtype.name(), if aligned { "D" } else { "" })
            }
            Class::Int(width, div, one) => {
                let ty = match width {
                    Width::I32 => "i32",
                    Width::I64 => "i64",
                    Width::U64 => "u64",
                };

                format!(
                    "{ty}{}{}",
                    if div { "D" } else { "" },
                    if one { "1" } else { "" }
                )
            }
            Class::Float => "fp32".into(),
            Class::Bool => "i1".into(),
            Class::Struct(len) => format!("struct{len}"),
        }
    }
}

pub(crate) struct Compiled {
    /// Kept alive by Triton's cache.
    pub(crate) function: usize,
    pub(crate) warps: u32,
    pub(crate) shared: u32,
    pub(crate) plain: bool,
    pub(crate) cluster: u32,
    /// `constexpr` where Triton specialized the parameter away.
    pub(crate) types: Vec<String>,
}

pub(crate) fn key(identity: &str, device: usize, values: &[Value]) -> String {
    let classes: Vec<String> = values.iter().map(|v| v.class().name()).collect();
    format!("{identity}|cuda:{device}|{}", classes.join(","))
}

/// Compilation errors are not cached.
pub(crate) fn compiled(
    key: &str,
    compile: impl FnOnce() -> Result<Compiled, String>,
) -> Result<Arc<Compiled>, String> {
    static CACHE: Mutex<Option<HashMap<String, Arc<Compiled>>>> = Mutex::new(None);

    if let Some(c) = CACHE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get_or_insert_with(HashMap::new)
        .get(key)
    {
        return Ok(c.clone());
    }

    let c = Arc::new(compile()?);

    CACHE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get_or_insert_with(HashMap::new)
        .insert(key.to_owned(), c.clone());

    Ok(c)
}

const RTLD_NOW: c_int = 2;

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

pub(crate) type LaunchKernel = unsafe extern "C" fn(
    *mut c_void,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;

#[repr(C)]
pub(crate) struct LaunchAttribute {
    pub(crate) id: c_int,
    pub(crate) _pad: c_int,
    pub(crate) value: [u8; 64],
}

#[repr(C)]
pub(crate) struct LaunchConfig {
    pub(crate) grid_dim_x: c_uint,
    pub(crate) grid_dim_y: c_uint,
    pub(crate) grid_dim_z: c_uint,
    pub(crate) block_dim_x: c_uint,
    pub(crate) block_dim_y: c_uint,
    pub(crate) block_dim_z: c_uint,
    pub(crate) shared_mem_bytes: c_uint,
    pub(crate) _pad0: c_uint,
    pub(crate) stream: *mut c_void,
    pub(crate) attrs: *mut LaunchAttribute,
    pub(crate) num_attrs: c_uint,
    pub(crate) _pad1: c_uint,
}

pub(crate) const CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION: c_int = 4;

pub(crate) type LaunchKernelEx = unsafe extern "C" fn(
    *const LaunchConfig,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;

pub(crate) type ErrorString = unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int;

type CaptureInfo = unsafe extern "C" fn(
    *mut c_void,
    *mut c_int,
    *mut u64,
    *mut *mut c_void,
    *mut *const *mut c_void,
    *mut usize,
) -> c_int;

type GraphNodes = unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut usize) -> c_int;

type DeviceGet = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;

type DeviceAttribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;

const MULTIPROCESSOR_COUNT: c_int = 16;
const COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const COMPUTE_CAPABILITY_MINOR: c_int = 76;
const MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;

pub(crate) struct Driver {
    pub(crate) launch: LaunchKernel,
    pub(crate) launch_ex: Option<LaunchKernelEx>,
    pub(crate) error: ErrorString,
    capture_info: CaptureInfo,
    graph_nodes: GraphNodes,
    device_get: DeviceGet,
    device_attribute: DeviceAttribute,
}

pub(crate) fn driver() -> Result<&'static Driver, String> {
    static DRIVER: OnceLock<Result<Driver, String>> = OnceLock::new();

    DRIVER
        .get_or_init(|| {
            let name = CString::new("libcuda.so.1").expect("no NUL");
            let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };

            if handle.is_null() {
                let reason = unsafe { CStr::from_ptr(dlerror()) }.to_string_lossy();

                return Err(format!(
                    "loading the CUDA driver (libcuda.so.1) failed: {reason}"
                ));
            }

            let symbol = |name: &str| -> Result<*mut c_void, String> {
                let c = CString::new(name).expect("a symbol name has no NUL");
                let f = unsafe { dlsym(handle, c.as_ptr()) };

                match f.is_null() {
                    true => Err(format!("libcuda.so.1 has no {name}")),
                    false => Ok(f),
                }
            };

            // Each pointer is the named driver function, whose C signature the field's type spells out.
            unsafe {
                Ok(Driver {
                    launch: std::mem::transmute::<*mut c_void, LaunchKernel>(symbol(
                        "cuLaunchKernel",
                    )?),
                    launch_ex: {
                        let name = CString::new("cuLaunchKernelEx").expect("no NUL");
                        let f = dlsym(handle, name.as_ptr());
                        (!f.is_null())
                            .then(|| std::mem::transmute::<*mut c_void, LaunchKernelEx>(f))
                    },
                    error: std::mem::transmute::<*mut c_void, ErrorString>(symbol(
                        "cuGetErrorString",
                    )?),
                    capture_info: std::mem::transmute::<*mut c_void, CaptureInfo>(symbol(
                        "cuStreamGetCaptureInfo_v2",
                    )?),
                    graph_nodes: std::mem::transmute::<*mut c_void, GraphNodes>(symbol(
                        "cuGraphGetNodes",
                    )?),
                    device_get: std::mem::transmute::<*mut c_void, DeviceGet>(symbol(
                        "cuDeviceGet",
                    )?),
                    device_attribute: std::mem::transmute::<*mut c_void, DeviceAttribute>(symbol(
                        "cuDeviceGetAttribute",
                    )?),
                })
            }
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn device_attribute(device: usize, attribute: c_int, what: &str) -> Result<usize, String> {
    static VALUES: Mutex<Option<HashMap<(usize, c_int), usize>>> = Mutex::new(None);

    let mut values = VALUES.lock().unwrap_or_else(PoisonError::into_inner);
    let values = values.get_or_insert_with(HashMap::new);

    if let Some(&value) = values.get(&(device, attribute)) {
        return Ok(value);
    }

    let driver = driver()?;
    let (mut handle, mut value) = (0, 0);

    let read = unsafe {
        match (driver.device_get)(&mut handle, device as c_int) {
            0 => (driver.device_attribute)(&mut value, attribute, handle),
            e => e,
        }
    };

    match read {
        0 => Ok(*values.entry((device, attribute)).or_insert(value as usize)),
        e => Err(format!(
            "reading cuda:{device}'s {what} failed (CUDA driver error {e})"
        )),
    }
}

pub(crate) fn sm_count(device: usize) -> Result<usize, String> {
    device_attribute(device, MULTIPROCESSOR_COUNT, "SM count")
}

pub(crate) fn compute_capability(device: usize) -> Result<usize, String> {
    let major = device_attribute(device, COMPUTE_CAPABILITY_MAJOR, "compute capability major")?;
    let minor = device_attribute(device, COMPUTE_CAPABILITY_MINOR, "compute capability minor")?;
    Ok(major * 10 + minor)
}

pub(crate) fn max_shared_memory(device: usize) -> Result<usize, String> {
    device_attribute(
        device,
        MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        "max opt-in shared memory",
    )
}

fn captured_nodes() -> Option<usize> {
    let stream = crate::runtime::stream::cuda::launch_stream();

    if stream.is_null() {
        return None;
    }

    let driver = driver().ok()?;
    let (mut status, mut id, mut graph, mut count) = (0, 0, std::ptr::null_mut(), 0);

    let read = unsafe {
        (driver.capture_info)(
            stream,
            &mut status,
            &mut id,
            &mut graph,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };

    (read == 0
        && !graph.is_null()
        && unsafe { (driver.graph_nodes)(graph, std::ptr::null_mut(), &mut count) } == 0)
        .then_some(count)
}

pub(crate) fn counted<R>(step: &crate::plan::StepBase, run: impl FnOnce() -> R) -> R {
    let Some(before) = captured_nodes() else {
        return run();
    };

    let result = run();
    let after = captured_nodes().unwrap_or(before);

    crate::runtime::stream::cuda::captured(step.label, step.io_types(), before..after);
    result
}

pub(crate) fn bytes(ty: &str, value: Value) -> Result<Option<[u8; 8]>, String> {
    let mut out = [0u8; 8];

    let int = |v: Value| match v {
        Value::Int(i) => Ok(i),
        Value::Bool(b) => Ok(b as i128),
        v => Err(format!("a {ty} parameter got {v:?}")),
    };

    match ty {
        "constexpr" => return Ok(None),
        t if t.starts_with('*') => match value {
            Value::Pointer(at, _) => out = at.to_le_bytes(),
            v => return Err(format!("a pointer parameter got {v:?}")),
        },
        "i1" | "i8" | "u8" => out[0] = int(value)? as u8,
        "i16" | "u16" => out[..2].copy_from_slice(&(int(value)? as u16).to_le_bytes()),
        "i32" | "u32" => out[..4].copy_from_slice(&(int(value)? as u32).to_le_bytes()),
        "i64" | "u64" => out = (int(value)? as u64).to_le_bytes(),
        "fp32" => match value {
            Value::Float(f) => out[..4].copy_from_slice(&(f as f32).to_le_bytes()),
            v => return Err(format!("an fp32 parameter got {v:?}")),
        },
        "fp64" => match value {
            Value::Float(f) => out = f.to_le_bytes(),
            v => return Err(format!("an fp64 parameter got {v:?}")),
        },
        t => {
            return Err(format!(
                "a Triton parameter of type {t} has no direct launch"
            ));
        }
    }

    Ok(Some(out))
}
