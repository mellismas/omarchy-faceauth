//! Memory for camera frames, reserved once and lent to one open camera at a
//! time.
//!
//! Asking the driver for buffers on every look makes the kernel find blocks
//! of up to hundreds of kilobytes each time. When free memory is in smaller
//! pieces, it kills another program to make room (issue #67). Frames in this
//! process's own memory need nothing larger than a page, and only once.

use anyhow::{anyhow, Context, Result};
use nix::sys::mman::{madvise, mlock, mmap_anonymous, munmap, MapFlags, MmapAdvise, ProtFlags};
use std::num::NonZeroUsize;
use std::ptr::NonNull;
use std::sync::{Mutex, PoisonError};

/// x86-64 and every other target this runs on has 4 KiB pages or a multiple;
/// frames are laid out at this boundary so that no two share a page.
fn page_size() -> usize {
    // SAFETY: sysconf reads a constant and takes no pointer.
    let n = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(n).unwrap_or(4096)
}

/// Bytes from one frame of `size` bytes to the next, and for `count` of them.
fn layout(count: usize, size: usize) -> Result<(usize, NonZeroUsize)> {
    let stride = size.checked_next_multiple_of(page_size());
    stride
        .and_then(|s| Some((s, NonZeroUsize::new(s.checked_mul(count)?)?)))
        .ok_or_else(|| anyhow!("no room for {count} frames of {size} bytes"))
}

/// Room for a camera's frames in this process's own memory.
#[derive(Debug)]
struct FrameMemory {
    start: NonNull<libc::c_void>,
    len: NonZeroUsize,
    stride: usize,
}

// SAFETY: the mapping belongs to this value alone and is not tied to the
// thread that made it.
unsafe impl Send for FrameMemory {}

impl FrameMemory {
    fn new(count: usize, size: usize) -> Result<Self> {
        let (stride, len) = layout(count, size)?;
        // SAFETY: a new private mapping at an address the kernel picks.
        let start = unsafe {
            mmap_anonymous(
                None,
                len,
                ProtFlags::PROT_READ | ProtFlags::PROT_WRITE,
                MapFlags::MAP_PRIVATE,
            )
        }
        .context("reserve frame memory")?;
        let memory = FrameMemory { start, len, stride };
        // The camera writes here while a look runs, so a forked child must not
        // share or copy it.
        // SAFETY: the range is the mapping just made.
        unsafe { madvise(start, len.get(), MmapAdvise::MADV_DONTFORK) }
            .context("keep frame memory out of child processes")?;
        // Locked, the pages stay allocated between looks and a face never
        // reaches swap. Without the lock a look still works.
        // SAFETY: as above.
        if let Err(e) = unsafe { mlock(start, len.get()) } {
            log::warn!("frame memory is not locked, so the kernel may swap it out: {e}");
        }
        Ok(memory)
    }

    /// Where frame `index` starts.
    fn frame(&self, index: usize) -> Option<NonNull<libc::c_void>> {
        let offset = index.checked_mul(self.stride)?;
        if offset.checked_add(self.stride)? > self.len.get() {
            return None;
        }
        // SAFETY: the offset was just checked to lie inside the mapping.
        Some(unsafe { self.start.byte_add(offset) })
    }

    fn clear(&mut self) {
        // SAFETY: the whole mapping is writable and nothing else holds it.
        unsafe { std::ptr::write_bytes(self.start.as_ptr().cast::<u8>(), 0, self.len.get()) };
    }
}

impl Drop for FrameMemory {
    fn drop(&mut self) {
        // SAFETY: the mapping made in `new`, unmapped once.
        if let Err(e) = unsafe { munmap(self.start, self.len.get()) } {
            log::warn!("frame memory was not released: {e}");
        }
    }
}

/// The memory kept between looks. One camera streams at a time in the daemon;
/// a second one open at once gets memory of its own.
struct Reserve(Mutex<Option<FrameMemory>>);

impl Reserve {
    const fn new() -> Self {
        Reserve(Mutex::new(None))
    }

    fn lend(&self, count: usize, size: usize) -> Result<FrameMemory> {
        let (stride, len) = layout(count, size)?;
        let kept = self.0.lock().unwrap_or_else(PoisonError::into_inner).take();
        match kept {
            Some(mut memory) if memory.len >= len => {
                memory.stride = stride;
                Ok(memory)
            }
            // None kept, or a camera with larger frames than the last one.
            _ => FrameMemory::new(count, size),
        }
    }

    fn give_back(&self, mut memory: FrameMemory) {
        // The last look's faces don't stay behind, and the next look can't
        // mistake them for its own.
        memory.clear();
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if kept.is_none() {
            *kept = Some(memory);
        }
    }
}

static RESERVE: Reserve = Reserve::new();

/// Set aside memory for `count` frames of `size` bytes before the first look.
/// Without this call the first look sets it aside.
pub fn reserve(count: usize, size: usize) -> Result<()> {
    let memory = RESERVE.lend(count, size)?;
    RESERVE.give_back(memory);
    Ok(())
}

/// Reserved memory on loan, wiped on drop. The camera must be closed by then,
/// so that the driver writes nothing more to it.
pub(crate) struct Lent {
    memory: Option<FrameMemory>,
    reusable: bool,
}

impl Lent {
    /// Where frame `index` starts.
    pub(crate) fn frame(&self, index: usize) -> Option<NonNull<libc::c_void>> {
        self.memory.as_ref()?.frame(index)
    }

    /// Unmap the memory after wiping it instead of lending it again, because
    /// the camera did not confirm that it stopped.
    pub(crate) fn retire(&mut self) {
        self.reusable = false;
    }
}

impl Drop for Lent {
    fn drop(&mut self) {
        match self.memory.take() {
            Some(memory) if self.reusable => RESERVE.give_back(memory),
            Some(mut memory) => memory.clear(),
            None => {}
        }
    }
}

/// Memory for `count` frames of `size` bytes, taken out of the reserve.
pub(crate) fn lend(count: usize, size: usize) -> Result<Lent> {
    Ok(Lent {
        memory: Some(RESERVE.lend(count, size)?),
        reusable: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small frame: tests run at once and share the limit on locked memory.
    const SIZE: usize = 5000;

    fn fill(memory: &FrameMemory, value: u8) {
        // SAFETY: the test owns the mapping.
        unsafe {
            std::ptr::write_bytes(memory.start.as_ptr().cast::<u8>(), value, memory.len.get())
        };
    }

    fn holds_only(memory: &FrameMemory, value: u8) -> bool {
        // SAFETY: as in `fill`; nothing writes during the read.
        let all = unsafe {
            std::slice::from_raw_parts(memory.start.as_ptr().cast::<u8>(), memory.len.get())
        };
        all.iter().all(|b| *b == value)
    }

    /// Issue #67: looks reuse one block of memory, and it comes back without
    /// the last look's pictures.
    #[test]
    fn looks_share_one_block_that_is_wiped_between_them() {
        let reserve = Reserve::new();
        let first = reserve.lend(6, SIZE).expect("memory");
        let start = first.start;
        fill(&first, 7);
        reserve.give_back(first);
        for _ in 0..3 {
            let next = reserve.lend(6, SIZE).expect("memory");
            assert_eq!(next.start, start);
            assert!(holds_only(&next, 0));
            reserve.give_back(next);
        }
    }

    /// The reserve is locked in memory, so it is still there for the next
    /// look when the machine is short of it.
    #[test]
    fn the_reserve_is_locked_in_memory() {
        let memory = FrameMemory::new(6, 399_360).expect("memory");
        let start = memory.start.as_ptr() as usize;
        // The kernel lists neighbouring mappings of one kind as one, so the
        // entry may start before this block.
        let covers = |line: &str| {
            let range = line.split(' ').next().and_then(|r| r.split_once('-'));
            range.is_some_and(|(from, to)| {
                let at = |s| usize::from_str_radix(s, 16);
                matches!((at(from), at(to)), (Ok(from), Ok(to)) if (from..to).contains(&start))
            })
        };
        let smaps = std::fs::read_to_string("/proc/self/smaps").expect("smaps");
        let flags = smaps
            .lines()
            .skip_while(|l| !covers(l))
            .find(|l| l.starts_with("VmFlags:"))
            .expect("the mapping's flags");
        assert!(flags.contains(" lo"), "not locked: {flags}");
        assert!(flags.contains(" dc"), "copied on fork: {flags}");
    }

    /// Frames don't overlap, start on a page and stay inside the block, also
    /// when a camera with larger frames follows.
    #[test]
    fn frames_fit_the_camera_that_borrows_them() {
        let reserve = Reserve::new();
        for (count, size) in [(6, SIZE), (6, 2 * SIZE), (4, SIZE)] {
            let memory = reserve.lend(count, size).expect("memory");
            let at = |i| memory.frame(i).expect("a frame").as_ptr() as usize;
            for i in 0..count {
                assert_eq!(at(i) % page_size(), 0);
                assert!(at(i) + size <= memory.start.as_ptr() as usize + memory.len.get());
                assert!(i == 0 || at(i) >= at(i - 1) + size);
            }
            reserve.give_back(memory);
        }
        let memory = reserve.lend(6, SIZE).expect("memory");
        assert!(memory.frame(usize::MAX).is_none());
        assert!(reserve.lend(6, 0).is_err());
        assert!(reserve.lend(usize::MAX, 4096).is_err());
    }

    /// Two cameras open at once never write to the same memory.
    #[test]
    fn a_second_camera_gets_memory_of_its_own() {
        let reserve = Reserve::new();
        let one = reserve.lend(6, SIZE).expect("memory");
        let two = reserve.lend(6, SIZE).expect("memory");
        assert_ne!(one.start, two.start);
        reserve.give_back(one);
        reserve.give_back(two);
    }
}
