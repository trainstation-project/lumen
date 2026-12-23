/// Byte alignment and granularity of every `Region` block.
pub const ALIGNMENT: usize = 256;

/// Bytes of page-locked host memory the CUDA pinned pool reserves on first use, for asynchronous transfers
/// between host and device; blocks that don't fit come from the regular host heap.
pub const PINNED_ALLOCATOR_BYTES: usize = 256 << 20;

/// Bytes of the first chunk an MPS or CUDA region reserves; each later one is at least as large as all before it, so
/// what it reserves doubles as it grows (a larger block gets a chunk of its size).
pub const CHUNK_BYTES: usize = 64 << 20;
