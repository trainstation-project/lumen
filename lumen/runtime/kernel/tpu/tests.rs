
use std::ffi::c_void;

use super::{lumen_tpu_compile, lumen_tpu_run};
use crate::device::tpu::error;
use crate::device::tpu::tests::ONE_AT_A_TIME;

unsafe extern "C" {
    fn lumen_tpu_alloc(index: i32, rows: usize, lanes: usize) -> *mut c_void;
    fn lumen_tpu_free(buffer: *mut c_void);
    fn lumen_tpu_read(
        buffer: *mut c_void,
        size: usize,
        offset: usize,
        nbytes: usize,
        staging: *mut *mut c_void,
        at: *mut usize,
    ) -> *mut c_void;
    fn lumen_tpu_read_free(staging: *mut c_void);
    fn lumen_tpu_event_free(event: *mut c_void);
}

/// A program over two donated buffers writes one and passes the other through.
#[test]
fn a_program_updates_two_buffers_in_place() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let ty = "tensor<8x1x128xui32>";

    let first = unsafe { lumen_tpu_alloc(0, 8, 128) };
    let second = unsafe { lumen_tpu_alloc(0, 8, 128) };
    assert!(!first.is_null() && !second.is_null(), "{}", error());

    let code = format!(
        "module @lumen attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} {{\n  \
             func.func public @main(%arg0: tensor<1xi32>, %arg1: {ty} {{tf.aliasing_output = 0 : i32}}, \
             %arg2: {ty} {{tf.aliasing_output = 1 : i32}}) -> ({ty}, {ty}) {{\n    \
             %0 = stablehlo.constant dense<7> : {ty}\n    \
             return %0, %arg2 : {ty}, {ty}\n  }}\n}}\n"
    );

    let executable = unsafe { lumen_tpu_compile(code.as_ptr().cast(), code.len(), 0) };
    assert!(!executable.is_null(), "{}", error());

    let mut buffers: [*mut c_void; 2] = [first, second];
    let scalars = [0i32];

    let failed = unsafe {
        lumen_tpu_run(
            executable,
            0,
            scalars.as_ptr(),
            1,
            std::ptr::null(),
            0,
            128,
            buffers.as_mut_ptr(),
            2,
            2,
        )
    };

    assert_eq!(failed, 0, "{}", error());

    let (mut staging, mut at) = (std::ptr::null_mut(), 0);
    let read = unsafe { lumen_tpu_read(buffers[0], 8 * 512, 0, 8 * 512, &mut staging, &mut at) };
    assert!(!read.is_null(), "{}", error());

    let written = unsafe {
        lumen_tpu_event_free(read);
        let bytes = std::slice::from_raw_parts(staging.cast::<u8>().add(at), 8 * 512).to_vec();
        lumen_tpu_read_free(staging);
        bytes
    };

    assert!(
        written
            .chunks(4)
            .all(|w| u32::from_ne_bytes(w.try_into().unwrap()) == 7)
    );

    for buffer in buffers {
        unsafe { lumen_tpu_free(buffer) };
    }
}
