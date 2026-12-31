use crate::graph_compiler::device::{Cuda, DeviceModule};

impl super::AttentionBackwards for DeviceModule<'_, Cuda> {
    fn supports(&self) -> impl Fn(&super::Backward) -> bool + 'static {
        |_| false
    }

    fn together(&self) -> impl Fn(&super::Backward) -> bool + 'static {
        |_| false
    }

    fn backward_kernel(&mut self) -> String {
        super::BACKWARD.into()
    }
}
