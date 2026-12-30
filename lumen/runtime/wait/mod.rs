mod cpu;
#[cfg(lumen_cuda_linked)]
mod cuda;
mod meta;
#[cfg(lumen_mps_linked)]
mod mps;
#[cfg(lumen_tpu_linked)]
mod tpu;

use crate::Tensor;
use crate::device::Device;
use crate::runtime::dispatch::{DispatchKey, Op};

pub trait DeviceWait: Sync {
    fn wait(&self, index: usize);
}

pub type WaitKernel = fn(&Tensor);
pub static WAIT: Op<WaitKernel> = Op::new(op_name!("wait"), kernels);

fn kernels(_key: DispatchKey) -> Option<WaitKernel> {
    Some(wait_backend)
}

fn wait_backend(t: &Tensor) {
    t.device().backend().wait().wait(t.device().index());
}

pub fn wait(t: &Tensor) {
    if t.device() == Device::Cpu(0) {
        return;
    }

    let mut op = crate::profiler::record_op(WAIT.name(), || vec![t.ty()]);
    op.outputs(|| vec![t.ty()]);
    WAIT.dispatch(t.device())(t);
}
