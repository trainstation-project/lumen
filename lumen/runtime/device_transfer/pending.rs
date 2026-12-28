use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use crate::device::Device;
use crate::{Tensor, TensorOptions};

enum Pending {
    /// A CUDA copy in flight: the event recorded after it on the default stream, with the source and destination
    /// kept alive until it completes.
    #[cfg(lumen_cuda_linked)]
    Event {
        device: usize,
        event: usize,
        _keep: [Tensor; 2],
    },
    /// A copy that runs when waited for.
    Deferred(Box<dyn FnOnce() + Send>),
}

/// Copies started and not yet waited for, by the host address they write.
static PENDING: Mutex<Option<HashMap<usize, Pending>>> = Mutex::new(None);

pub(crate) fn host_for(src: &Tensor) -> Tensor {
    #[cfg(lumen_cuda_linked)]
    if let Device::Cuda(_) = src.device()
        && src.is_contiguous()
    {
        let pinned = crate::allocator::cuda::pinned::pinned();
        return unsafe { Tensor::empty_with(src.shape(), src.dtype(), Device::Cpu(0), pinned) };
    }

    let options = TensorOptions::new()
        .dtype(src.dtype())
        .device(Device::Cpu(0));
    unsafe { Tensor::empty(src.shape(), options) }
}

pub(crate) fn to_host(src: &Tensor, dst: Tensor) -> Tensor {
    if src.device() == Device::Cpu(0) || src.numel() == 0 {
        return src.to(Device::Cpu(0));
    }

    let pending = start(src, &dst);

    PENDING
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get_or_insert_with(HashMap::new)
        .insert(dst.data_ptr().addr(), pending);

    dst
}

fn start(src: &Tensor, dst: &Tensor) -> Pending {
    #[cfg(lumen_cuda_linked)]
    if let Device::Cuda(index) = src.device()
        && src.is_contiguous()
    {
        let event = super::cuda::copy_d2h_async(dst, src);
        let keep = [src.clone(), dst.clone()];

        return match event {
            Some(event) => Pending::Event {
                device: index,
                event,
                _keep: keep,
            },
            None => Pending::Deferred(Box::new(|| {})),
        };
    }

    let (from, to) = (src.clone(), dst.clone());

    let copy = move || {
        to.copy_(&from.to(Device::Cpu(0)))
            .expect("a host copy of one shape");
    };

    Pending::Deferred(Box::new(copy))
}

pub(crate) fn wait(addr: usize) {
    let pending = PENDING
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_mut()
        .and_then(|p| p.remove(&addr));

    match pending {
        #[cfg(lumen_cuda_linked)]
        Some(Pending::Event { device, event, .. }) => super::cuda::wait_event(device, event),
        Some(Pending::Deferred(copy)) => copy(),
        None => {}
    }
}
