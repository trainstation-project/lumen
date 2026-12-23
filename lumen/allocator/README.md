# allocator

Device memory for tensors. Every `Storage` (see `lumen/tensor`) owns a `DataPtr` taken from the allocator of its device; the plan (`lumen/plan`) and runtime (`lumen/runtime`) get their inputs, outputs and shared workspace from the same allocators.

## Files

- `mod.rs` holds the `Allocator` trait.
- `region/` holds `Region`, the first-fit sub-allocator the CUDA and pinned allocators share.
- `data_ptr.rs` holds `DataPtr`, the owned buffer that gives its bytes back to its allocator when dropped.
- `config.rs` holds `CHUNK_BYTES`, the first chunk a CUDA region reserves (64 MiB; each later chunk is as large as all before it, so the region doubles as it grows), `ALIGNMENT`, the alignment and granularity of every region block (256 bytes), and `PINNED_ALLOCATOR_BYTES`, the CUDA pinned pool's size (256 MiB).
- `cpu/` is `CpuAllocator`: host heap memory at the requested alignment (at least 64 bytes), counting the bytes it holds and reporting each allocation and free to the memory profiler, like `Region`.
- `meta.rs` is `MetaAllocator`: dangling pointers for meta tensors, which never touch memory.
- `cuda/` is `CudaAllocator`: a `Region` per device, each chunk one `cudaMalloc`. It also holds blocks taken while a CUDA graph captures (`hold`, `held`, `release`, used by `lumen/runtime/stream/cuda.rs`): a freed held block only returns to the region once its graph is dropped, because the graph still launches into it.
- `mps/mod.rs` is `MpsAllocator`: one shared `MTLBuffer` per allocation (none for zero bytes, whose pointer is a placeholder), freed when its tensor drops; a command buffer keeps the buffers it uses alive until it completes. When Metal refuses a buffer it synchronizes and tries once more, then panics.
- `mps/mps.mm` is the Objective-C side: it allocates shared buffers and maps raw pointers back to the `MTLBuffer` that contains them.
- `pinned.rs` (CUDA only) is `PinnedAllocator`: host memory from one `cudaHostAlloc`ed range carved by `Region`, for asynchronous copies from the device (a copy into pageable memory blocks until it finishes); a block that doesn't fit comes from the host heap. `pinned()` returns it, `is_pinned(ptr)` tells its blocks apart.
- `tpu/` is `TpuAllocator`: each allocation is a PJRT runtime buffer of its own (`buffer.rs`: `Buffer`, its handle and rows), whole 512-byte rows (`ROW`). Its pointer is an address lumen hands out, each buffer a range of its own; `buffer_of` maps a pointer to its buffer and offset. `tpu.c` allocates and frees through PJRT.
- `tests.rs` tests `Device::allocator` across devices. Each of `cpu/`, `region/`, `cuda/`, `mps/` and `tpu/` keeps its own tests in a `tests.rs`; device tests return early when the device is missing.

## Key types

- `Allocator` (`allocate(nbytes, alignment)`, `deallocate(ptr, nbytes, alignment)`) is shared per device as `Arc<dyn Allocator>`; every allocator honors the alignment it is asked for (`Tensor` asks for `ALIGNMENT`, or a TPU layout's); `Device::allocator()` returns it (each device backend keeps its own, `DeviceBackend::allocator`) or an error when the device is unavailable.
- `DataPtr` records its size and alignment and gives its bytes back to its allocator when dropped.
- `Region` hands out blocks first-fit from chunks it reserves as it needs them (`take`, or `try_take` without panicking) at the requested alignment, at least `ALIGNMENT` (256 bytes), and merges freed neighbours within a chunk. When nothing fits, `take` calls the backend's `synchronize` and looks again, then reserves a chunk as large as all before it (the first is its chunk size; a larger block gets one of its size), and panics only when the device refuses it. A region may have a limit: the pinned pool's is its one chunk.

## Conventions

- CUDA regions grow and never shrink: a chunk is freed when its allocator drops. CUDA keeps a region because a `cudaMalloc` or `cudaFree` while a graph captures invalidates the capture, and `cudaFree` synchronizes the device.
- On MPS a tensor pointer is an address in one of the allocator's buffers; kernels find that buffer and the offset in it (`lumen_mps_buffer`), so pointers must come from this allocator.
- On TPU a storage is one runtime buffer, a whole number of rows and of its alignment (see `lumen/device/tpu` for the tiled layout); views, workspace slots and packed weights are rows inside it. A run donates every buffer it reads or writes and gets its result back at the same address (`lumen/runtime/kernel/tpu.rs`).
- `deallocate` is `unsafe`: the pointer must come from the same allocator at the same size and alignment, unused after the call.
