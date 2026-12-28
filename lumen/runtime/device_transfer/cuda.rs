use crate::Tensor;
use crate::device::Device;

const HOST_TO_DEVICE: i32 = 1;
const DEVICE_TO_HOST: i32 = 2;
const DEVICE_TO_DEVICE: i32 = 3;

pub(super) static TRANSFER: crate::device::cuda::Cuda = crate::device::cuda::Cuda;

impl super::DeviceTransfer for crate::device::cuda::Cuda {
    fn copy_d2d(&self, dst: &Tensor, src: &Tensor) {
        copy(dst.device(), dst, src, DEVICE_TO_DEVICE, false);
    }

    fn copy_d2h(&self, dst: &Tensor, src: &Tensor) {
        copy(src.device(), dst, src, DEVICE_TO_HOST, true);
    }

    fn copy_h2d(&self, dst: &Tensor, src: &Tensor) {
        copy(dst.device(), dst, src, HOST_TO_DEVICE, false);
    }
}

fn copy(device: Device, dst: &Tensor, src: &Tensor, kind: i32, wait: bool) {
    let Device::Cuda(index) = device else {
        unreachable!("the CUDA copy kernel runs on CUDA tensors")
    };

    let nbytes = dst.nbytes();
    let mut err = 0;

    crate::profiler::cupti::correlated(Device::Cuda(index), || {
        err = unsafe {
            crate::runtime::stream::cuda::ffi::cudaMemcpyAsync(
                dst.data_ptr().cast(),
                src.data_ptr().cast(),
                nbytes,
                kind,
                std::ptr::null_mut(),
            )
        };
    });

    assert_eq!(
        err, 0,
        "cudaMemcpyAsync of {nbytes} bytes (kind {kind}) on cuda:{index} failed (error {err})"
    );

    if wait {
        crate::runtime::stream::cuda::synchronize_external(index, 0);
    }
}

pub(super) fn copy_d2h_async(dst: &Tensor, src: &Tensor) -> Option<usize> {
    use crate::runtime::stream::cuda::{EVENT_DISABLE_TIMING, ffi};

    let Device::Cuda(index) = src.device() else {
        unreachable!("the CUDA copy kernel runs on CUDA tensors")
    };

    if !crate::allocator::cuda::pinned::is_pinned(dst.data_ptr()) {
        super::copy_d2h(dst, src);
        return None;
    }

    crate::device::cuda::CUDA.set_device(index);
    let _op = super::transfer("copy_d2h", dst, src, src.device());
    copy(src.device(), dst, src, DEVICE_TO_HOST, false);

    let mut event = std::ptr::null_mut();

    let made = unsafe { ffi::cudaEventCreateWithFlags(&mut event, EVENT_DISABLE_TIMING) };
    assert_eq!(
        made, 0,
        "cudaEventCreateWithFlags on cuda:{index} failed (error {made})"
    );

    let recorded = unsafe { ffi::cudaEventRecord(event, std::ptr::null_mut()) };
    assert_eq!(
        recorded, 0,
        "cudaEventRecord on cuda:{index} failed (error {recorded})"
    );

    Some(event as usize)
}

pub(super) fn wait_event(index: usize, event: usize) {
    use crate::runtime::stream::cuda::ffi;
    crate::device::cuda::CUDA.set_device(index);

    let waited = unsafe { ffi::cudaEventSynchronize(event as *mut std::ffi::c_void) };
    unsafe { ffi::cudaEventDestroy(event as *mut std::ffi::c_void) };

    assert_eq!(
        waited, 0,
        "waiting for a copy to the host on cuda:{index} failed (error {waited})"
    );
}
