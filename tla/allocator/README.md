# allocator

Device memory. Each device implements `Allocator`; every buffer on it takes its memory from it.

- Running out of memory returns `AllocError`; allocators don't panic.
