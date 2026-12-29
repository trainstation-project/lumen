use super::pending::{self, Pending};
use crate::Tensor;
use crate::allocator::cuda::pinned::{is_pinned, pinned};
use crate::device::Device;
use crate::runtime::event::Event;

const HOST_TO_DEVICE: i32 = 1;
const DEVICE_TO_HOST: i32 = 2;
const DEVICE_TO_DEVICE: i32 = 3;

impl super::DeviceTransfer for crate::device::cuda::Cuda {
    fn copy_d2d(&self, dst: &Tensor, src: &Tensor) {
        copy(dst.device(), dst, src, DEVICE_TO_DEVICE);
    }

    fn h2d(&self, dst: &Tensor, src: &Tensor) {
        copy(dst.device(), dst, src, HOST_TO_DEVICE);

        if is_pinned(src.data_ptr()) {
            let keep = vec![src.clone(), dst.clone()];
            pending::add(Pending::new(src, recorded(dst.device()), keep));
        }
    }

    fn host_for(&self, src: &Tensor) -> Tensor {
        unsafe { Tensor::empty_with(src.shape(), src.dtype(), Device::Cpu(0), pinned()) }
    }

    fn d2h(&self, dst: &Tensor, src: &Tensor) -> Option<Pending> {
        let direct = is_pinned(dst.data_ptr());
        let to = if direct {
            dst.clone()
        } else {
            self.host_for(src)
        };

        copy(src.device(), &to, src, DEVICE_TO_HOST);
        let keep = vec![src.clone(), to.clone()];
        let copy = Pending::new(dst, recorded(src.device()), keep);

        Some(match direct {
            true => copy,
            false => {
                let dst = dst.clone();
                copy.then(move || unsafe {
                    std::ptr::copy_nonoverlapping(to.data_ptr(), dst.data_ptr(), dst.nbytes())
                })
            }
        })
    }
}

fn recorded(device: Device) -> Box<dyn Event> {
    device.check().unwrap_or_else(|e| panic!("{e}"));
    let mut event = device
        .backend()
        .event(device.index(), false)
        .unwrap_or_else(|e| panic!("{e}"));
    event.record().unwrap_or_else(|e| panic!("{e}"));
    event
}

fn copy(device: Device, dst: &Tensor, src: &Tensor, kind: i32) {
    let Device::Cuda(index) = device else {
        unreachable!("the CUDA copy kernel runs on CUDA tensors")
    };

    crate::device::cuda::CUDA.set_device(index);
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
}
