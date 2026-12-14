# allocator

Device memory for tensors. Every `Storage` (see `lumen/tensor`) owns a `DataPtr` taken from the allocator of its device; the plan (`lumen/plan`) and runtime (`lumen/runtime`) get their inputs, outputs and shared workspace from the same allocators.

## Files

- `mod.rs` holds the `Allocator` trait.
- `region/` holds `Region`, the first-fit sub-allocator the accelerator backends share.
- `data_ptr.rs` holds `DataPtr`, the owned buffer that gives its bytes back to its allocator when dropped.
- `config.rs` holds the process-wide size of the MPS and CUDA static regions (`static_allocator_bytes`, default 1 GiB), `ALIGNMENT`, the alignment and granularity of every region block (256 bytes), and `PINNED_ALLOCATOR_BYTES`, the CUDA pinned pool's size (256 MiB). Python reads and sets it through `lumen.config` (`lumen/config/python.rs`).
- `cpu/` is `CpuAllocator`: host heap memory at the requested alignment (at least 64 bytes), counting the bytes it holds and reporting each allocation and free to the memory profiler, like `Region`.
- `meta.rs` is `MetaAllocator`: dangling pointers for meta tensors, which never touch memory.
- `cuda/` is `CudaAllocator`: one `cudaMalloc`ed region per device, carved by `Region`. It also holds blocks taken while a CUDA graph captures (`hold`, `held`, `release`, used by `lumen/runtime/stream/cuda.rs`): a freed held block only returns to the region once its graph is dropped, because the graph still launches into it.
- `mps/mod.rs` is `MpsAllocator`: one shared `MTLBuffer` per process, reserved on first use; kernels bind a block as that buffer at the block's offset.
- `mps/mps.mm` is the Objective-C side: it allocates shared buffers and maps raw pointers back to the `MTLBuffer` that contains them.
- `pinned.rs` (CUDA only) is `PinnedAllocator`: host memory from one `cudaHostAlloc`ed range carved by `Region`, for asynchronous copies from the device (a copy into pageable memory blocks until it finishes); a block that doesn't fit comes from the host heap. `pinned()` returns it, `is_pinned(ptr)` tells its blocks apart.
- `tpu/` is `TpuAllocator`: each allocation is a PJRT runtime buffer of its own (`Buffer`), whole 512-byte rows (`ROW`), whose device address is its pointer. `find` maps a pointer to its buffer and offset, `locate` maps a launch's pointers to their buffers and rows, and `last` is a buffer the device's last run wrote, which the stream and events wait on.
- `tests.rs` tests `Device::allocator` across devices. Each of `cpu/`, `region/`, `cuda/`, `mps/` and `tpu/` keeps its own tests in a `tests.rs`; device tests return early when the device is missing.

## Key types

- `Allocator` (`allocate(nbytes, alignment)`, `deallocate(ptr, nbytes, alignment)`) is shared per device as `Arc<dyn Allocator>`; every allocator honors the alignment it is asked for (`Tensor` asks for `ALIGNMENT`, or a TPU layout's); `Device::allocator()` returns it (each device backend keeps its own, `DeviceBackend::allocator`) or an error when the device is unavailable.
- `DataPtr` records its size and alignment and gives its bytes back to its allocator when dropped.
- `Region` reserves one contiguous range lazily, hands out blocks first-fit (`take`, or `try_take` without panicking) at the requested alignment, at least `ALIGNMENT` (256 bytes), and coalesces freed neighbours. When nothing fits it calls the backend's `synchronize` and retries once, then panics with a message pointing at `static_allocator_bytes`.

## Conventions

- MPS and CUDA memory is one fixed static region per device; there is no growth. Changing `static_allocator_bytes` only affects allocators created afterwards.
- On MPS a tensor pointer is an offset into one device buffer; kernels address tensors through that shared buffer, so pointers must come from this region.
- On TPU a storage is one runtime buffer, a whole number of rows and of its alignment (see `lumen/device/tpu` for the tiled layout); views, workspace slots and packed weights are rows inside it. A run donates every buffer it reads or writes and gets its result back at the same address (`lumen/runtime/kernel/tpu.rs`).
- `deallocate` is `unsafe`: the pointer must come from the same allocator at the same size and alignment, unused after the call.
