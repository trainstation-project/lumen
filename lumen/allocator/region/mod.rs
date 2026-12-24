#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::ptr::NonNull;
use std::sync::Mutex;

use super::config::ALIGNMENT;
use crate::device::Device;

/// Device memory handed out in blocks of chunks it reserves as it needs them: the first `chunk` bytes, each later one
/// at least as large as all before it, all of them at most `limit`.
pub(crate) struct Region {
    device: Device,
    chunk: usize,
    limit: usize,
    state: Mutex<State>,
}

/// Bookkeeping of a `Region`, by address.
struct State {
    /// Reserved chunks as base address -> (base, bytes).
    chunks: BTreeMap<usize, (Base, usize)>,
    /// Free blocks as address -> length; freed neighbours merge within their chunk.
    free: BTreeMap<usize, usize>,
    /// Bytes handed out.
    live_bytes: usize,
}

/// Base pointer of a reserved chunk.
struct Base(NonNull<u8>);

unsafe impl Send for Base {}

impl State {
    /// Bytes reserved.
    fn reserved(&self) -> usize {
        self.chunks.values().map(|&(_, len)| len).sum()
    }

    /// A pointer to `addr`, derived from the base of the chunk holding it.
    fn ptr(&self, addr: usize) -> NonNull<u8> {
        let (&start, (base, _)) = self
            .chunks
            .range(..=addr)
            .next_back()
            .expect("an address in a chunk");
        NonNull::new(base.0.as_ptr().wrapping_add(addr - start)).expect("a chunk pointer")
    }
}

impl Region {
    /// Region on `device` whose first chunk is `chunk` bytes, at most `limit` in all; nothing is reserved yet.
    pub(crate) fn new(device: Device, chunk: usize, limit: usize) -> Self {
        Region {
            device,
            chunk,
            limit,
            state: Mutex::new(State {
                chunks: BTreeMap::new(),
                free: BTreeMap::new(),
                live_bytes: 0,
            }),
        }
    }

    /// Whether `ptr` points into one of the region's chunks.
    #[cfg_attr(not(lumen_cuda_linked), allow(dead_code))]
    pub(crate) fn contains(&self, ptr: NonNull<u8>) -> bool {
        let addr = ptr.as_ptr().addr();

        self.lock()
            .chunks
            .range(..=addr)
            .next_back()
            .is_some_and(|(&start, &(_, len))| addr < start + len)
    }

    #[cfg(test)]
    /// Bytes reserved.
    pub(crate) fn capacity(&self) -> usize {
        self.lock().reserved()
    }

    #[cfg(test)]
    /// Bytes from the first chunk's base to where its free tail starts, 0 when nothing in it is handed out.
    pub(crate) fn used(&self) -> usize {
        let state = self.lock();

        let Some((&start, &(_, len))) = state.chunks.iter().next() else {
            return 0;
        };

        match state.free.range(start..start + len).next_back() {
            Some((&addr, &free)) if addr + free == start + len => addr - start,
            _ => len,
        }
    }

    #[cfg(test)]
    /// Bytes currently handed out.
    pub(crate) fn live_bytes(&self) -> usize {
        self.lock().live_bytes
    }

    #[cfg_attr(not(test), allow(dead_code))]
    /// Takes `nbytes` at a multiple of `alignment`. When no block fits it calls `synchronize` (which may free blocks
    /// in-flight work held) and looks again, then reserves a chunk with `reserve`; it panics when that fails.
    pub(crate) fn take(
        &self,
        nbytes: usize,
        alignment: usize,
        reserve: impl Fn(usize) -> Option<NonNull<u8>>,
        synchronize: impl Fn(),
    ) -> NonNull<u8> {
        let taken = self.take_or_reserve(nbytes, alignment, None).or_else(|| {
            synchronize();
            self.take_or_reserve(nbytes, alignment, Some(&reserve))
        });

        taken.unwrap_or_else(|| {
            let state = self.lock();

            panic!(
                "{} out of memory: {nbytes} bytes requested, {} of {} reserved bytes in use",
                self.device,
                state.live_bytes,
                state.reserved(),
            )
        })
    }

    /// Takes the first free block that fits `nbytes` at `alignment`, reserving a chunk with `reserve` when none does;
    /// `None` when that would pass the limit or `reserve` fails. A zero-byte request takes no room.
    pub(crate) fn try_take(
        &self,
        nbytes: usize,
        alignment: usize,
        reserve: impl Fn(usize) -> Option<NonNull<u8>>,
    ) -> Option<NonNull<u8>> {
        self.take_or_reserve(nbytes, alignment, Some(&reserve))
    }

    /// Takes a block as `fit` does; when none fits and there is a `reserve`, reserves a chunk with it first.
    fn take_or_reserve(
        &self,
        nbytes: usize,
        alignment: usize,
        reserve: Option<&dyn Fn(usize) -> Option<NonNull<u8>>>,
    ) -> Option<NonNull<u8>> {
        let mut state = self.lock();
        let alignment = alignment.max(ALIGNMENT);

        let ptr = match self.fit(&mut state, nbytes, alignment) {
            Some(ptr) => ptr,
            None => {
                // As large as all chunks before it, so the region doubles as it grows.
                let bytes = (self.chunk.max(state.reserved()))
                    .max(self.block(nbytes) + alignment - ALIGNMENT);

                if state.reserved() + bytes > self.limit {
                    return None;
                }

                let base = reserve?(bytes)?;
                let addr = base.as_ptr().addr();
                state.chunks.insert(addr, (Base(base), bytes));
                state.free.insert(addr, bytes - bytes % ALIGNMENT);
                self.fit(&mut state, nbytes, alignment)?
            }
        };

        let (live_bytes, reserved) = (state.live_bytes, state.reserved());
        drop(state);
        let addr = ptr.as_ptr().addr();
        crate::profiler::report_memory(self.device, addr, nbytes as i64, live_bytes, reserved);
        Some(ptr)
    }

    /// Takes the first free block (by address) that fits `nbytes` at `alignment`, or `None`. A zero-byte request
    /// takes nothing and returns the first free block's start, or a chunk's base when none is free.
    fn fit(&self, state: &mut State, nbytes: usize, alignment: usize) -> Option<NonNull<u8>> {
        let block = self.block(nbytes);

        let (free, start, len) = match nbytes {
            0 => {
                let first = state.free.iter().next().map(|(&addr, _)| addr);
                let start = first.or_else(|| state.chunks.keys().next().copied())?;
                return Some(state.ptr(start));
            }
            // The aligned start must leave room for the whole rounded block.
            _ => state.free.iter().find_map(|(&addr, &len)| {
                let start = addr.next_multiple_of(alignment);
                (start + block <= addr + len).then_some((addr, start, len))
            })?,
        };

        // Split the free block into the alignment gap before and the tail after.
        state.free.remove(&free);

        if start > free {
            state.free.insert(free, start - free);
        }

        if free + len > start + block {
            state.free.insert(start + block, free + len - start - block);
        }

        state.live_bytes += nbytes;
        Some(state.ptr(start))
    }

    /// Returns a block from `take`, merging it with the free blocks beside it in its chunk.
    pub(crate) fn give(&self, ptr: NonNull<u8>, nbytes: usize) {
        if nbytes == 0 {
            return;
        }

        let mut state = self.lock();
        let addr = ptr.as_ptr().addr();
        state.live_bytes -= nbytes;
        let (mut start, mut len) = (addr, self.block(nbytes));

        // A neighbour across a chunk's start is another chunk's, however close its address.
        if !state.chunks.contains_key(&start)
            && let Some((&prev, &prev_len)) = state.free.range(..start).next_back()
            && prev + prev_len == start
        {
            state.free.remove(&prev);
            (start, len) = (prev, prev_len + len);
        }

        if !state.chunks.contains_key(&(start + len))
            && let Some(next_len) = state.free.remove(&(start + len))
        {
            len += next_len;
        }

        state.free.insert(start, len);
        let (live_bytes, reserved) = (state.live_bytes, state.reserved());
        drop(state);

        crate::profiler::report_memory(self.device, addr, -(nbytes as i64), live_bytes, reserved);
    }

    #[cfg_attr(not(test), allow(dead_code))]
    /// Takes every reserved chunk out, as (base, bytes), so the owning allocator can free them on drop.
    pub(crate) fn chunks(&mut self) -> Vec<(NonNull<u8>, usize)> {
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        state.free.clear();

        std::mem::take(&mut state.chunks)
            .into_values()
            .map(|(base, len)| (base.0, len))
            .collect()
    }

    /// Size of the block holding `nbytes`, rounded up to `ALIGNMENT`.
    fn block(&self, nbytes: usize) -> usize {
        nbytes.next_multiple_of(ALIGNMENT)
    }

    /// Locks the state, ignoring poisoning.
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}
