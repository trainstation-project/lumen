use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::allocator::cuda::graph_memory::GraphMemory;
use crate::device::cuda::CUDA;

pub(crate) mod ffi {
    use std::ffi::c_void;

    #[link(name = "cudart")]
    unsafe extern "C" {
        pub fn cudaDeviceSynchronize() -> i32;
        pub fn cudaHostAlloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> i32;
        pub fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: u32) -> i32;
        pub fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> i32;
        pub fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
        pub fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> i32;
        pub fn cudaStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: u32) -> i32;
        pub fn cudaEventDestroy(event: *mut c_void) -> i32;
        pub fn cudaEventQuery(event: *mut c_void) -> i32;
        pub fn cudaEventSynchronize(event: *mut c_void) -> i32;
        pub fn cudaEventElapsedTime(ms: *mut f32, start: *mut c_void, end: *mut c_void) -> i32;

        pub fn cudaMemsetAsync(
            ptr: *mut c_void,
            value: i32,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;

        pub fn cudaLaunchHostFunc(
            stream: *mut c_void,
            host: extern "C" fn(*mut c_void),
            data: *mut c_void,
        ) -> i32;

        pub fn cudaStreamDestroy(stream: *mut c_void) -> i32;
        pub fn cudaStreamBeginCapture(stream: *mut c_void, mode: i32) -> i32;
        pub fn cudaStreamEndCapture(stream: *mut c_void, graph: *mut *mut c_void) -> i32;

        pub fn cudaGraphInstantiateWithFlags(
            exec: *mut *mut c_void,
            graph: *mut c_void,
            flags: u64,
        ) -> i32;

        pub fn cudaGraphLaunch(exec: *mut c_void, stream: *mut c_void) -> i32;

        pub fn cudaMemcpyAsync(
            dst: *mut c_void,
            src: *const c_void,
            count: usize,
            kind: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn cudaGraphGetNodes(
            graph: *mut c_void,
            nodes: *mut *mut c_void,
            count: *mut usize,
        ) -> i32;
        pub fn cudaGraphNodeGetType(node: *mut c_void, kind: *mut i32) -> i32;
        pub fn cudaGraphDestroy(graph: *mut c_void) -> i32;
        pub fn cudaGraphExecDestroy(exec: *mut c_void) -> i32;
        pub fn cudaGetErrorString(err: i32) -> *const std::ffi::c_char;
    }
}

/// Default stream (null), or a graph's capture stream while capturing.
static LAUNCH_STREAM: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn launch_stream() -> *mut c_void {
    LAUNCH_STREAM.load(Ordering::Acquire) as *mut c_void
}

pub(crate) type Labelled = (&'static str, crate::profiler::IoTypes);

static CAPTURED: Mutex<Vec<(Labelled, std::ops::Range<usize>)>> = Mutex::new(Vec::new());

pub(crate) fn captured(
    label: &'static str,
    types: crate::profiler::IoTypes,
    nodes: std::ops::Range<usize>,
) {
    CAPTURED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(((label, types), nodes));
}

const CAPTURE_THREAD_LOCAL: i32 = 1;

fn checked(err: i32, call: &str) -> Result<(), String> {
    match err {
        0 => Ok(()),
        e => {
            let message = unsafe { std::ffi::CStr::from_ptr(ffi::cudaGetErrorString(e)) };

            Err(format!("{call} failed: {}", message.to_string_lossy()))
        }
    }
}

pub struct CudaGraph {
    device: usize,
    stream: usize,
    exec: usize,
    held: Vec<usize>,
    #[cfg_attr(not(lumen_cupti_linked), allow(dead_code))]
    labels: Vec<Option<Labelled>>,
}

impl CudaGraph {
    pub fn begin(device: usize) -> Result<CudaGraph, String> {
        CUDA.set_device(device);

        let mut stream = std::ptr::null_mut();

        checked(
            unsafe { ffi::cudaStreamCreateWithFlags(&mut stream, 0) },
            "cudaStreamCreateWithFlags",
        )?;

        if let Err(e) = checked(
            unsafe { ffi::cudaStreamBeginCapture(stream, CAPTURE_THREAD_LOCAL) },
            "cudaStreamBeginCapture",
        ) {
            unsafe { ffi::cudaStreamDestroy(stream) };

            return Err(e);
        }

        GraphMemory::begin(device);
        CAPTURED.lock().unwrap_or_else(|e| e.into_inner()).clear();
        LAUNCH_STREAM.store(stream as usize, Ordering::Release);

        Ok(CudaGraph {
            device,
            stream: stream as usize,
            exec: 0,
            held: Vec::new(),
            labels: Vec::new(),
        })
    }

    pub fn stream(&self) -> usize {
        self.stream
    }

    pub fn end(&mut self) -> Result<(), String> {
        LAUNCH_STREAM.store(0, Ordering::Release);
        self.held = GraphMemory::end(self.device);
        let steps = std::mem::take(&mut *CAPTURED.lock().unwrap_or_else(|e| e.into_inner()));

        let mut graph = std::ptr::null_mut();

        checked(
            unsafe { ffi::cudaStreamEndCapture(self.stream as *mut c_void, &mut graph) },
            "cudaStreamEndCapture",
        )?;

        let mut nodes = 0;

        unsafe { ffi::cudaGraphGetNodes(graph, std::ptr::null_mut(), &mut nodes) };
        let mut all_labels = vec![None; nodes];

        for (labelled, at) in steps {
            for node in at.filter(|&n| n < nodes) {
                all_labels[node] = Some(labelled.clone());
            }
        }

        // Only kernel, memcpy, and memset nodes emit CUPTI work records on replay;
        // drop non-work nodes (e.g. NCCL event/empty nodes) so replay counts match.
        let mut handles = vec![std::ptr::null_mut(); nodes];
        unsafe { ffi::cudaGraphGetNodes(graph, handles.as_mut_ptr(), &mut nodes) };
        self.labels = handles
            .into_iter()
            .zip(all_labels)
            .filter_map(|(node, label)| {
                let mut kind = -1i32;
                let ok = unsafe { ffi::cudaGraphNodeGetType(node, &mut kind) } == 0;
                (ok && matches!(kind, 0..=2)).then_some(label)
            })
            .collect();

        let mut exec = std::ptr::null_mut();
        let made = checked(
            unsafe { ffi::cudaGraphInstantiateWithFlags(&mut exec, graph, 0) },
            "cudaGraphInstantiateWithFlags",
        );

        unsafe { ffi::cudaGraphDestroy(graph) };
        made?;
        self.exec = exec as usize;

        Ok(())
    }

    pub fn stage(&self, dst: &crate::Tensor, src: &crate::Tensor) -> Result<(), String> {
        if !(dst.is_contiguous() && src.is_contiguous()) || dst.nbytes() != src.nbytes() {
            return Err("CudaGraph.stage copies between contiguous tensors of one size".into());
        }

        // cudaMemcpyHostToDevice or cudaMemcpyDeviceToDevice.
        let kind = match src.device() {
            crate::Device::Cpu(_) => 1,
            _ => 3,
        };

        CUDA.set_device(self.device);

        checked(
            unsafe {
                ffi::cudaMemcpyAsync(
                    dst.data_ptr().cast(),
                    src.data_ptr().cast_const().cast(),
                    src.nbytes(),
                    kind,
                    self.stream as *mut c_void,
                )
            },
            "cudaMemcpyAsync",
        )
    }

    pub fn replay(&self) -> Result<(), String> {
        if self.exec == 0 {
            return Err("the CUDA graph was never captured".into());
        }

        CUDA.set_device(self.device);

        let launch = || {
            checked(
                unsafe {
                    ffi::cudaGraphLaunch(self.exec as *mut c_void, self.stream as *mut c_void)
                },
                "cudaGraphLaunch",
            )
        };

        #[cfg(lumen_cupti_linked)]
        return crate::profiler::cupti::replayed(
            crate::Device::Cuda(self.device),
            &self.labels,
            launch,
        );

        #[cfg(not(lumen_cupti_linked))]
        launch()
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        CUDA.set_device(self.device);

        if LAUNCH_STREAM.load(Ordering::Acquire) == self.stream {
            LAUNCH_STREAM.store(0, Ordering::Release);
            self.held = GraphMemory::end(self.device);

            let mut graph = std::ptr::null_mut();

            unsafe { ffi::cudaStreamEndCapture(self.stream as *mut c_void, &mut graph) };

            if !graph.is_null() {
                unsafe { ffi::cudaGraphDestroy(graph) };
            }
        }

        // The graph's last replay finishes before it and its memory go.
        unsafe { ffi::cudaStreamSynchronize(self.stream as *mut c_void) };

        if self.exec != 0 {
            unsafe { ffi::cudaGraphExecDestroy(self.exec as *mut c_void) };
        }

        unsafe { ffi::cudaStreamDestroy(self.stream as *mut c_void) };
        GraphMemory::release(self.device, &self.held);
    }
}

pub struct CudaStream {
    pub index: usize,
}

impl super::Stream for CudaStream {
    fn synchronize(&self) {
        synchronize(self.index)
    }
}

impl CudaStream {
    pub fn wait(&self, stream: usize) {
        wait(self.index, stream)
    }
}

pub fn synchronize(device_index: usize) {
    crate::allocator::cuda::held_memory::HeldMemory::release_early(device_index);
    CUDA.set_device(device_index);

    unsafe { ffi::cudaDeviceSynchronize() };
}

pub fn synchronize_external(device_index: usize, stream: usize) {
    crate::allocator::cuda::held_memory::HeldMemory::release_early(device_index);
    CUDA.set_device(device_index);

    unsafe { ffi::cudaStreamSynchronize(stream as *mut c_void) };
}

pub(crate) const EVENT_DISABLE_TIMING: u32 = 2;

pub fn wait(device_index: usize, stream: usize) {
    CUDA.set_device(device_index);

    let mut event = std::ptr::null_mut();

    let check = |err: i32, call: &str| {
        assert_eq!(err, 0, "{call} on cuda:{device_index} failed (error {err})");
    };

    // CUDA defers freeing the destroyed event until the wait completes.
    unsafe {
        check(
            ffi::cudaEventCreateWithFlags(&mut event, EVENT_DISABLE_TIMING),
            "cudaEventCreateWithFlags",
        );

        check(
            ffi::cudaEventRecord(event, std::ptr::null_mut()),
            "cudaEventRecord",
        );

        check(
            ffi::cudaStreamWaitEvent(stream as *mut c_void, event, 0),
            "cudaStreamWaitEvent",
        );

        ffi::cudaEventDestroy(event);
    }
}

type Gate = (Mutex<bool>, Condvar);

extern "C" fn wait_for_release(data: *mut c_void) {
    let gate = unsafe { Arc::from_raw(data.cast_const().cast::<Gate>()) };
    let mut released = gate.0.lock().unwrap_or_else(|e| e.into_inner());

    while !*released {
        released = gate.1.wait(released).unwrap_or_else(|e| e.into_inner());
    }
}

pub(crate) fn hold(device_index: usize) -> Result<Box<dyn FnOnce() + Send>, String> {
    CUDA.set_device(device_index);
    let gate: Arc<Gate> = Arc::new((Mutex::new(false), Condvar::new()));
    let data = Arc::into_raw(gate.clone()).cast_mut().cast::<c_void>();
    let err = unsafe { ffi::cudaLaunchHostFunc(std::ptr::null_mut(), wait_for_release, data) };

    if err != 0 {
        // The host function never runs, so reclaim the reference handed to it.
        drop(unsafe { Arc::from_raw(data.cast_const().cast::<Gate>()) });

        return Err(format!(
            "cudaLaunchHostFunc on cuda:{device_index} failed (error {err})"
        ));
    }

    // The allocator defers frees, and breaks the hold before a cudaMalloc, while the gate is registered: both
    // drain the device, which the stalled queue cannot do until the gate opens.
    crate::allocator::cuda::held_memory::HeldMemory::begin(
        device_index,
        Box::new(move || {
            *gate.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
            gate.1.notify_all();
        }),
    );

    Ok(Box::new(move || {
        crate::allocator::cuda::held_memory::HeldMemory::end(device_index);
    }))
}
