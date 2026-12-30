//! CUDA streams: device and external-stream synchronization, cross-stream waits and
//! host-side holds, through the CUDA runtime.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::allocator::cuda::graph_memory::GraphMemory;
use crate::device::cuda::CUDA;

/// Bindings to the CUDA runtime calls used for streams and events.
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
        pub fn cudaGraphDestroy(graph: *mut c_void) -> i32;
        pub fn cudaGraphExecDestroy(exec: *mut c_void) -> i32;
        pub fn cudaGetErrorString(err: i32) -> *const std::ffi::c_char;
    }
}

/// The stream lumen's CUDA kernels launch on: the default stream (null), or a graph's capture stream
/// while it captures.
static LAUNCH_STREAM: AtomicUsize = AtomicUsize::new(0);

/// The stream to launch lumen's CUDA kernels on, as a `cudaStream_t`.
pub(crate) fn launch_stream() -> *mut c_void {
    LAUNCH_STREAM.load(Ordering::Acquire) as *mut c_void
}

/// A captured step as a profiled replay names its kernels: its label and its operands' and outputs' types.
pub(crate) type Labelled = (&'static str, crate::profiler::IoTypes);

/// The steps captured so far: each one's label and types and the nodes it added, by position in the graph.
static CAPTURED: Mutex<Vec<(Labelled, std::ops::Range<usize>)>> = Mutex::new(Vec::new());

/// Records that the capturing graph's nodes at `nodes` are the step labelled `label`'s, with `types`.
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

/// `cudaStreamCaptureModeThreadLocal`: only this thread's unsafe calls invalidate the capture.
const CAPTURE_THREAD_LOCAL: i32 = 1;

/// `call`'s error `err` as a message, or `Ok` when it succeeded.
fn checked(err: i32, call: &str) -> Result<(), String> {
    match err {
        0 => Ok(()),
        e => {
            let message = unsafe { std::ffi::CStr::from_ptr(ffi::cudaGetErrorString(e)) };

            Err(format!("{call} failed: {}", message.to_string_lossy()))
        }
    }
}

/// A CUDA graph of lumen's kernel launches on one device: `begin` redirects them to a capture stream
/// (blocking, so ordered with the default stream), `end` instantiates what was launched, and `replay`
/// launches it all again. Memory allocated while capturing stays the graph's until it is dropped;
/// `labels` names the step each node ran, with its types, in order (`None` for one launched outside a step).
pub struct CudaGraph {
    device: usize,
    stream: usize,
    exec: usize,
    held: Vec<usize>,
    #[cfg_attr(not(lumen_cupti_linked), allow(dead_code))]
    labels: Vec<Option<Labelled>>,
}

impl CudaGraph {
    /// Starts capturing device `device`'s launches into a new graph.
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

    /// The capture stream, as a `cudaStream_t` integer (for launchers that take one).
    pub fn stream(&self) -> usize {
        self.stream
    }

    /// Ends the capture and instantiates the graph; errors (and keeps nothing) if a launch while
    /// capturing could not be captured.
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
        self.labels = vec![None; nodes];

        for (labelled, at) in steps {
            for node in at.filter(|&n| n < nodes) {
                self.labels[node] = Some(labelled.clone());
            }
        }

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

    /// Copies `src` into `dst`, an input the graph reads, on the graph's stream: after its replays
    /// so far, without waiting for them (from the host, once `src` is staged). Both are contiguous
    /// and of one size; `src` is on the host or the graph's device.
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

    /// Launches the captured graph on its stream; profiled, its kernels are timed under the names (and
    /// types) of the steps that launched them while it captured.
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

/// Ends a capture still running, destroys the graph and its stream, and gives back the memory it held.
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

/// lumen's stream on CUDA device `index`, the device's default stream.
pub struct CudaStream {
    pub index: usize,
}

impl super::Stream for CudaStream {
    /// Blocks the host until all work on the device finishes.
    fn synchronize(&self) {
        synchronize(self.index)
    }
}

impl CudaStream {
    /// Makes external stream `stream` (a `cudaStream_t` as an integer) wait for the work
    /// queued so far on lumen's stream, without blocking the host.
    pub fn wait(&self, stream: usize) {
        wait(self.index, stream)
    }
}

/// Blocks the host until all work on CUDA device `device_index` finishes.
pub fn synchronize(device_index: usize) {
    crate::allocator::cuda::held_memory::HeldMemory::release_early(device_index);
    CUDA.set_device(device_index);

    unsafe { ffi::cudaDeviceSynchronize() };
}

/// Blocks the host until external stream `stream` (a `cudaStream_t` as an integer) drains.
pub fn synchronize_external(device_index: usize, stream: usize) {
    crate::allocator::cuda::held_memory::HeldMemory::release_early(device_index);
    CUDA.set_device(device_index);

    unsafe { ffi::cudaStreamSynchronize(stream as *mut c_void) };
}

/// `cudaEventDisableTiming`: the event only orders work, so skip recording timestamps.
pub(crate) const EVENT_DISABLE_TIMING: u32 = 2;

/// Makes external stream `stream` on device `device_index` wait for the work queued so far
/// on the default stream, without blocking the host; panics if a CUDA call fails.
pub fn wait(device_index: usize, stream: usize) {
    CUDA.set_device(device_index);

    let mut event = std::ptr::null_mut();

    let check = |err: i32, call: &str| {
        assert_eq!(err, 0, "{call} on cuda:{device_index} failed (error {err})");
    };

    // Record an event on the default stream and have the external stream wait on it; CUDA
    // defers freeing the destroyed event until that wait completes.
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

/// The release flag and its condvar, shared by the parked host function and the releaser.
type Gate = (Mutex<bool>, Condvar);

/// CUDA host function that parks the stream until its gate is released; `data` is an
/// `Arc<Gate>` handed over by `hold`, whose reference it takes ownership of.
extern "C" fn wait_for_release(data: *mut c_void) {
    let gate = unsafe { Arc::from_raw(data.cast_const().cast::<Gate>()) };
    let mut released = gate.0.lock().unwrap_or_else(|e| e.into_inner());

    while !*released {
        released = gate.1.wait(released).unwrap_or_else(|e| e.into_inner());
    }
}

/// Enqueues a host function that stalls device `device_index`'s default stream until the
/// returned closure is called.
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
