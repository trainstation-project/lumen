//! Backend-specific synchronization behind the `lumen::wait` op.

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

/// Backend implementation of a blocking device wait.
pub trait DeviceWait: Sync {
    /// Waits for work queued on backend device `index` to finish.
    fn wait(&self, index: usize);
}

/// Kernel that blocks until the device holding the tensor is idle.
pub type WaitKernel = fn(&Tensor);
/// The registered `lumen::wait` op.
pub static WAIT: Op<WaitKernel> = Op::new(op_name!("wait"), kernels);

/// Returns the backend-delegating wait kernel for every dispatch key.
fn kernels(_key: DispatchKey) -> Option<WaitKernel> {
    Some(wait_backend)
}

/// Waits through the tensor's device backend.
fn wait_backend(t: &Tensor) {
    t.device().backend().wait().wait(t.device().index());
}

/// Blocks until all work queued on `t`'s device has completed; a no-op on CPU.
pub fn wait(t: &Tensor) {
    if t.device() == Device::Cpu(0) {
        return;
    }

    let mut op = crate::profiler::record_op(WAIT.name(), || vec![t.ty()]);
    op.outputs(|| vec![t.ty()]);
    WAIT.dispatch(t.device())(t);
}
