use std::ffi::{CStr, c_char, c_uint, c_void};

use crate::codegen::devices::cuda::Cuda;
use crate::codegen::devices::triton::Triton;
use crate::runtime::kernel::Launch;

use super::driver::{
    CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, Compiled, LaunchAttribute, LaunchConfig, PARAM_BYTES,
    Value, bytes, driver,
};

pub(crate) struct CudaLaunch<'a> {
    pub(crate) kernel: &'a Compiled,
    pub(crate) grid: [usize; 3],
    pub(crate) values: &'a [Value],
}

impl Launch for Cuda {
    type Args<'a> = CudaLaunch<'a>;

    fn launch(args: CudaLaunch<'_>) -> Result<(), String> {
        let CudaLaunch {
            kernel,
            grid,
            values,
        } = args;

        if kernel.types.len() != values.len() {
            return Err(format!(
                "a Triton kernel of {} runtime parameters launched with {} values",
                kernel.types.len(),
                values.len()
            ));
        }

        let mut storage: Vec<[u8; PARAM_BYTES]> = Vec::with_capacity(values.len() + 2);

        for (ty, &value) in kernel.types.iter().zip(values) {
            let mut slot = [0u8; PARAM_BYTES];

            match (ty.as_str(), value) {
                ("tensor", Value::Struct(raw, _)) => slot = raw,
                ("tensor", v) => return Err(format!("a tensor parameter got {v:?}")),
                (ty, v) => match bytes(ty, v)? {
                    Some(b) => slot[..8].copy_from_slice(&b),
                    None => continue,
                },
            }

            storage.push(slot);
        }

        // Triton appends two null scratch pointers.
        storage.extend([[0u8; PARAM_BYTES]; 2]);
        let mut params: Vec<*mut c_void> =
            storage.iter_mut().map(|b| b.as_mut_ptr().cast()).collect();

        if grid.contains(&0) {
            return Ok(());
        }

        let driver = driver()?;
        let [x, y, z] = grid.map(|g| g as c_uint);

        let result = if kernel.cluster > 1 {
            let launch_ex = driver
                .launch_ex
                .ok_or("libcuda.so.1 has no cuLaunchKernelEx for cluster launch")?;

            let mut attr = LaunchAttribute {
                id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                _pad: 0,
                value: [0u8; 64],
            };

            attr.value[..4].copy_from_slice(&1u32.to_le_bytes());
            attr.value[4..8].copy_from_slice(&kernel.cluster.to_le_bytes());
            attr.value[8..12].copy_from_slice(&1u32.to_le_bytes());

            let config = LaunchConfig {
                grid_dim_x: x,
                grid_dim_y: y,
                grid_dim_z: z,
                block_dim_x: 32 * kernel.warps,
                block_dim_y: 1,
                block_dim_z: 1,
                shared_mem_bytes: kernel.shared,
                _pad0: 0,
                stream: crate::runtime::stream::cuda::launch_stream(),
                attrs: &mut attr,
                num_attrs: 1,
                _pad1: 0,
            };

            unsafe {
                launch_ex(
                    &config,
                    kernel.function as *mut c_void,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            }
        } else {
            unsafe {
                (driver.launch)(
                    kernel.function as *mut c_void,
                    x,
                    y,
                    z,
                    32 * kernel.warps,
                    1,
                    1,
                    kernel.shared,
                    crate::runtime::stream::cuda::launch_stream(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            }
        };

        match result {
            0 => Ok(()),
            e => {
                let mut message: *const c_char = std::ptr::null();

                unsafe { (driver.error)(e, &mut message) };

                let message = match message.is_null() {
                    true => "unknown".into(),
                    false => unsafe { CStr::from_ptr(message) }.to_string_lossy(),
                };

                Err(format!("cuLaunchKernel failed: {message} (error {e})"))
            }
        }
    }
}

impl Launch for Triton {
    type Args<'a> = CudaLaunch<'a>;

    fn launch(args: CudaLaunch<'_>) -> Result<(), String> {
        Cuda::launch(args)
    }
}
