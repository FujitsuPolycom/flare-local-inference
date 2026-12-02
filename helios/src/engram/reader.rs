/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded, direct-I/O row gathering into the same buffers used by resident tables.

use super::{Stats, cache::RowCache};
use crate::Result;
#[cfg(unix)]
use io_uring::{EnterFlags, IoUring, opcode, types};
use std::{
    fs::File,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Instant,
};

#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd};

#[cfg(test)]
use std::path::Path;

#[cfg(windows)]
mod windows;

const BLOCK: usize = 4096;
const CHUNK: usize = 64 << 10;
const DEPTH: usize = 128;
const LOAD_CHUNK: usize = 4 << 20;
const MAX_LOAD_THREADS: usize = 16;
#[cfg(unix)]
const POPULATE_CHUNK: usize = 256 << 20;
#[cfg(unix)]
const MIN_POPULATE_CHUNK: usize = 16 << 20;
#[cfg(unix)]
const POPULATE_SLICE_ALIGN: usize = 2 << 20;
const PARALLEL_GATHER_MIN_ROWS: usize = 2048;
const MAX_GATHER_THREADS: usize = 16;
const PREFETCH_DISTANCE: usize = 8;

/// Returns `(active_lanes, reads_per_lane)` when a read batch exceeds one lane's queue depth.
/// Each worker owns `DEPTH / lanes` slots, so fanning out once `reads > lane_depth` preserves
/// full multi-worker queue depth for batches up to `DEPTH` reads.
fn lane_fanout(reads: usize, lanes: usize) -> Option<(usize, usize)> {
    if lanes <= 1 {
        return None;
    }
    let lane_depth = DEPTH / lanes;
    if reads <= lane_depth {
        return None;
    }
    let active_lanes = reads.div_ceil(lane_depth).min(lanes);
    Some((active_lanes, reads.div_ceil(active_lanes)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plane {
    pub file: usize,
    pub offset: u64,
    pub nbytes: usize,
    pub row_bytes: usize,
}

impl Plane {
    pub(crate) fn resident_bytes(self) -> Result<usize> {
        ((self.offset % BLOCK as u64) as usize)
            .checked_add(self.nbytes)
            .and_then(|n| n.checked_add(BLOCK - 1))
            .map(|n| (n / BLOCK * BLOCK).max(BLOCK))
            .ok_or_else(|| "resident embedding allocation exceeds host range".into())
    }
}

#[derive(Clone, Copy)]
struct Fragment {
    file: usize,
    source: u64,
    destination: usize,
    nbytes: usize,
}

struct Read {
    file: usize,
    offset: u64,
    nbytes: usize,
    required: usize,
    fragments: std::ops::Range<usize>,
}

struct Aligned(usize, usize);
impl Aligned {
    fn new(nbytes: usize) -> Result<Self> {
        Ok(Self(
            crate::os::allocate_aligned(nbytes).map_err(|e| format!("Engram allocation: {e}"))?,
            nbytes,
        ))
    }
    fn at(&self, slot: usize) -> *mut u8 {
        (self.0 + slot * CHUNK) as *mut u8
    }
}

#[cfg(test)]
pub(super) fn open_file(path: &Path) -> Result<File> {
    crate::os::direct_file(path, false).map_err(|e| format!("open Engram core: {e}").into())
}

pub(crate) struct Resident {
    #[cfg(unix)]
    storage: ResidentMapping,
    #[cfg(windows)]
    storage: Aligned,
    #[cfg(unix)]
    file: File,
    skip: usize,
    nbytes: usize,
}

#[cfg(unix)]
struct ResidentMapping {
    address: usize,
    nbytes: usize,
}

#[cfg(unix)]
impl ResidentMapping {
    #[cfg(target_os = "linux")]
    fn open_readonly_view(file: &File) -> std::io::Result<File> {
        File::open(format!("/proc/self/fd/{}", file.as_raw_fd()))
    }

    fn map_fd(fd: std::os::fd::RawFd, nbytes: usize, protection: i32) -> std::io::Result<usize> {
        let address = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                nbytes,
                protection,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if address == libc::MAP_FAILED {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(address as usize)
        }
    }

    fn map_unpopulated(file: &File, nbytes: usize, writable: bool) -> Result<Self> {
        let protection = libc::PROT_READ | if writable { libc::PROT_WRITE } else { 0 };
        // Linux kernels prior to 6.7 refuse `MAP_SHARED | PROT_READ` on a write-sealed
        // memfd through an `O_RDWR` descriptor because the VMA retains `VM_MAYWRITE`.
        // Reopening `/proc/self/fd/<fd>` read-only yields a file description without
        // write permission so the mapping succeeds on every kernel while referencing
        // the same sealed backing pages.
        #[cfg(target_os = "linux")]
        let (readonly_view, reopen_error) = if !writable {
            match Self::open_readonly_view(file) {
                Ok(ro) => (Some(ro), None),
                Err(error) => (None, Some(error)),
            }
        } else {
            (None, None)
        };
        #[cfg(target_os = "linux")]
        let map_fd = readonly_view
            .as_ref()
            .map_or(file.as_raw_fd(), |ro| ro.as_raw_fd());
        #[cfg(not(target_os = "linux"))]
        let map_fd = file.as_raw_fd();

        let address = Self::map_fd(map_fd, nbytes, protection).map_err(|error| {
            #[cfg(target_os = "linux")]
            if !writable && error.raw_os_error() == Some(libc::EPERM) {
                return match &reopen_error {
                    Some(reopen) => format!(
                        "map resident embedding table: {error} (/proc/self/fd reopen failed: {reopen}; kernels older than 6.7 require a read-only fd to map a write-sealed memfd)"
                    ),
                    None => format!(
                        "map resident embedding table: {error} (kernels older than 6.7 require /proc/self/fd to map a write-sealed memfd read-only)"
                    ),
                };
            }
            format!("map resident embedding table: {error}")
        })?;
        Ok(Self { address, nbytes })
    }

    fn populate_range(&self, offset: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        debug_assert!(offset <= self.nbytes && len <= self.nbytes - offset);
        loop {
            // SAFETY: `[self.address + offset, self.address + offset + len)` lies inside
            // this active shared mapping and stays mapped while workers join.
            let rc = unsafe {
                libc::madvise(
                    (self.address + offset) as *mut libc::c_void,
                    len,
                    libc::MADV_POPULATE_READ,
                )
            };
            if rc == 0 {
                return Ok(());
            }
            let error = std::io::Error::last_os_error();
            if error.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(format!("populate resident embedding page tables: {error}").into());
        }
    }

    #[cfg(test)]
    fn new(file: &File, nbytes: usize, writable: bool) -> Result<Self> {
        let mapping = Self::map_unpopulated(file, nbytes, writable)?;
        // The sealed read-only remap has its own page tables, even after loading
        // populated the backing RAM. Prepare them before row delivery starts.
        if !writable {
            mapping.populate_range(0, nbytes)?;
        }
        Ok(mapping)
    }
}

#[cfg(unix)]
impl Drop for ResidentMapping {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.address as *mut libc::c_void, self.nbytes) };
    }
}

#[cfg(unix)]
const RESIDENT_SEALS: i32 =
    libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;

#[cfg(unix)]
fn seal_resident(file: &File) -> Result<()> {
    // The loading threads have joined and their writable mapping is gone.
    // Kernel-held page references can still make F_SEAL_WRITE temporarily busy.
    // Publish only after every required seal succeeds; persistent busy state fails.
    for attempt in 0..4 {
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, RESIDENT_SEALS) } == 0 {
            return Ok(());
        }
        let error = std::io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::EBUSY) || attempt == 3 {
            return Err(format!("seal resident embedding table: {error}").into());
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    unreachable!()
}

fn max_load_workers() -> usize {
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .clamp(1, MAX_LOAD_THREADS)
}

fn load_workers(work_items: usize) -> usize {
    work_items.min(max_load_workers())
}

#[cfg(unix)]
fn populate_chunk_bytes(total_bytes: usize, workers: usize) -> usize {
    if workers <= 1 {
        return POPULATE_CHUNK;
    }
    // Keep slice strides as 2 MiB multiples (divisible by 4 KiB, 16 KiB, and 64 KiB
    // base pages) so every `madvise` offset stays page-aligned across 4 KiB and 64 KiB
    // kernels while spreading page-table faults across workers.
    (total_bytes / (workers * 4))
        .next_multiple_of(POPULATE_SLICE_ALIGN)
        .clamp(MIN_POPULATE_CHUNK, POPULATE_CHUNK)
}

fn run_bounded_work<T: Sync>(
    items: &[T],
    thread_prefix: &str,
    work: impl Fn(&T) -> Result<()> + Sync,
) -> Result<()> {
    let workers = load_workers(items.len());
    if workers == 0 {
        return Ok(());
    }
    if workers == 1 {
        for item in items {
            work(item)?;
        }
        return Ok(());
    }
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let run_worker = || -> Result<()> {
        while !failed.load(Ordering::Acquire) {
            let index = next.fetch_add(1, Ordering::Relaxed);
            if index >= items.len() {
                break;
            }
            if let Err(error) = work(&items[index]) {
                failed.store(true, Ordering::Release);
                return Err(error);
            }
        }
        Ok(())
    };
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers - 1);
        let run_ref = &run_worker;
        for worker in 1..workers {
            match std::thread::Builder::new()
                .name(format!("{thread_prefix}-{worker}"))
                .spawn_scoped(scope, move || run_ref())
            {
                Ok(handle) => handles.push(handle),
                Err(error) => {
                    failed.store(true, Ordering::Release);
                    for handle in handles {
                        let _ = handle.join();
                    }
                    return Err(format!("start {thread_prefix}: {error}").into());
                }
            }
        }
        let mut result = run_worker();
        for handle in handles {
            let next_result = handle
                .join()
                .unwrap_or_else(|_| Err(format!("{thread_prefix} panicked").into()));
            if result.is_ok() {
                result = next_result;
            }
        }
        result
    })
}

#[cfg(unix)]
fn populate_read_mappings(residents: &[Resident]) -> Result<()> {
    let total_bytes: usize = residents.iter().map(|resident| resident.storage.nbytes).sum();
    if total_bytes == 0 {
        return Ok(());
    }
    let chunk = populate_chunk_bytes(total_bytes, max_load_workers());
    let mut slices = Vec::new();
    for (index, resident) in residents.iter().enumerate() {
        let nbytes = resident.storage.nbytes;
        // Step slice offsets by 2 MiB multiples from each page-aligned mapping base.
        for offset in (0..nbytes).step_by(chunk) {
            slices.push((index, offset, chunk.min(nbytes - offset)));
        }
    }
    run_bounded_work(&slices, "flare-table-fault", |&(index, offset, len)| {
        residents[index].storage.populate_range(offset, len)
    })
}

struct StagedPlane {
    #[cfg(unix)]
    backing: File,
    #[cfg(unix)]
    storage: ResidentMapping,
    #[cfg(windows)]
    storage: Aligned,
    plane: Plane,
    skip: usize,
    extent: usize,
    required: usize,
}

impl StagedPlane {
    fn address(&self) -> usize {
        #[cfg(unix)]
        {
            self.storage.address
        }
        #[cfg(windows)]
        {
            self.storage.0
        }
    }
}

struct LoadChunk<'a> {
    file: &'a File,
    source: u64,
    address: usize,
    nbytes: usize,
    required: usize,
    direct: bool,
}

fn fill_chunks(chunks: &[LoadChunk<'_>]) -> Result<()> {
    run_bounded_work(chunks, "flare-table-loader", |chunk| {
        let mut copied = 0usize;
        while copied < chunk.required {
            // SAFETY: Every chunk writes a disjoint writable byte range inside its
            // staged allocation, and `run_bounded_work` joins all threads before unmapping.
            let count = unsafe {
                crate::os::read_at_raw(
                    chunk.file,
                    (chunk.address + copied) as *mut u8,
                    chunk.nbytes - copied,
                    chunk.source + copied as u64,
                )
            }
            .map_err(|error| {
                if chunk.direct {
                    format!("resident Engram read at {}: {error}", chunk.source + copied as u64)
                } else {
                    format!("read embedding source segment: {error}")
                }
            })?;
            copied += count;
            // Never issue an unaligned continuation read on an O_DIRECT file.
            if count == 0 || (chunk.direct && copied < chunk.required && count % BLOCK != 0) {
                return Err(if chunk.direct {
                    format!(
                        "resident Engram read at {} returned {copied}, requires {} bytes",
                        chunk.source, chunk.required
                    )
                    .into()
                } else {
                    "embedding source segment ended before its declared size".into()
                });
            }
        }
        Ok(())
    })
}

impl Resident {
    #[cfg(test)]
    pub(super) fn load(file: &File, plane: Plane) -> Result<Self> {
        Ok(Self::load_many(&[(file, plane)])?.into_iter().next().unwrap())
    }

    pub(super) fn load_many(requests: &[(&File, Plane)]) -> Result<Vec<Self>> {
        let planes: Vec<Plane> = requests.iter().map(|&(_, plane)| plane).collect();
        Self::initialize_many(&planes, |staged| {
            let mut chunks = Vec::new();
            for (stage, &(file, plane)) in staged.iter().zip(requests) {
                let offset = plane.offset - stage.skip as u64;
                for begin in (0..stage.extent).step_by(LOAD_CHUNK) {
                    let nbytes = LOAD_CHUNK.min(stage.extent - begin);
                    let source = offset
                        .checked_add(begin as u64)
                        .ok_or("resident Engram file offset exceeds range")?;
                    chunks.push(LoadChunk {
                        file,
                        source,
                        address: stage.address() + begin,
                        nbytes,
                        required: nbytes.min(stage.required.saturating_sub(begin)),
                        direct: true,
                    });
                }
            }
            fill_chunks(&chunks)
        })
    }

    #[cfg(unix)]
    pub(super) fn load_segments_many(
        requests: &[(Plane, Vec<(&File, u64, usize)>)],
    ) -> Result<Vec<Self>> {
        let mut planes = Vec::with_capacity(requests.len());
        for (plane, segments) in requests {
            if plane.offset != 0 {
                return Err("assembled embedding planes must start at offset zero".into());
            }
            let mut destination = 0usize;
            for &(_, offset, nbytes) in segments {
                destination = destination
                    .checked_add(nbytes)
                    .filter(|&end| end <= plane.nbytes)
                    .ok_or("embedding source segments exceed their plane")?;
                offset
                    .checked_add(nbytes as u64)
                    .ok_or("resident Engram file offset exceeds range")?;
            }
            if destination != plane.nbytes {
                return Err("embedding source segments do not fill their plane".into());
            }
            planes.push(*plane);
        }
        Self::initialize_many(&planes, |staged| {
            let mut chunks = Vec::new();
            for (stage, (_, segments)) in staged.iter().zip(requests) {
                let mut destination = 0usize;
                for &(file, offset, nbytes) in segments {
                    let mut copied = 0usize;
                    while copied < nbytes {
                        let count = (nbytes - copied).min(LOAD_CHUNK);
                        chunks.push(LoadChunk {
                            file,
                            source: offset + copied as u64,
                            address: stage.address() + destination + copied,
                            nbytes: count,
                            required: count,
                            direct: false,
                        });
                        copied += count;
                    }
                    destination += nbytes;
                }
            }
            fill_chunks(&chunks)
        })
    }

    fn initialize_many(
        planes: &[Plane],
        fill: impl FnOnce(&[StagedPlane]) -> Result<()>,
    ) -> Result<Vec<Self>> {
        if planes.is_empty() {
            return Ok(Vec::new());
        }
        let mut staged = Vec::with_capacity(planes.len());
        for &plane in planes {
            let skip = (plane.offset % BLOCK as u64) as usize;
            let required = skip
                .checked_add(plane.nbytes)
                .ok_or("resident Engram plane exceeds host range")?;
            let extent = plane.resident_bytes()?;
            #[cfg(unix)]
            let backing = {
                // SAFETY: Static NUL-terminated name and valid memfd sealing flags.
                let descriptor = unsafe {
                    libc::memfd_create(
                        c"flare-embedding-table".as_ptr(),
                        libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
                    )
                };
                if descriptor < 0 {
                    return Err(format!(
                        "create resident embedding table: {}",
                        std::io::Error::last_os_error()
                    )
                    .into());
                }
                // SAFETY: The descriptor is newly created and owned exclusively until published.
                let backing = unsafe { File::from_raw_fd(descriptor) };
                backing
                    .set_len(extent as u64)
                    .map_err(|e| format!("size resident embedding table: {e}"))?;
                backing
            };
            #[cfg(unix)]
            let storage = ResidentMapping::map_unpopulated(&backing, extent, true)?;
            #[cfg(windows)]
            let storage = Aligned::new(extent)?;
            staged.push(StagedPlane {
                #[cfg(unix)]
                backing,
                storage,
                plane,
                skip,
                extent,
                required,
            });
        }
        fill(&staged)?;
        #[cfg(unix)]
        {
            // Drop every writable mapping and seal every descriptor before creating
            // read-only views so page-table population holds only shared read locks
            // on `mmap_lock` with zero concurrent writers or duplicate backing pages.
            let mut sealed = Vec::with_capacity(staged.len());
            for item in staged {
                drop(item.storage);
                seal_resident(&item.backing)?;
                sealed.push((item.backing, item.plane));
            }
            Self::from_shared_many(sealed)
        }
        #[cfg(windows)]
        {
            Ok(staged
                .into_iter()
                .map(|item| Self {
                    storage: item.storage,
                    skip: item.skip,
                    nbytes: item.plane.nbytes,
                })
                .collect())
        }
    }

    #[cfg(all(unix, test))]
    pub(super) fn from_shared(file: File, plane: Plane) -> Result<Self> {
        Ok(Self::from_shared_many(vec![(file, plane)])?
            .into_iter()
            .next()
            .unwrap())
    }

    #[cfg(unix)]
    pub(super) fn from_shared_many(planes: Vec<(File, Plane)>) -> Result<Vec<Self>> {
        let mut residents = Vec::with_capacity(planes.len());
        for (file, plane) in planes {
            // SAFETY: `file` owns an open descriptor and `F_GET_SEALS` takes no pointer.
            let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
            if seals < 0 || seals & RESIDENT_SEALS != RESIDENT_SEALS {
                return Err(
                    "resident embedding table must have immutable size and contents".into(),
                );
            }
            let skip = (plane.offset % BLOCK as u64) as usize;
            let extent = plane.resident_bytes()?;
            if file
                .metadata()
                .map_err(|e| format!("inspect resident embedding table: {e}"))?
                .len()
                != extent as u64
            {
                return Err("shared resident embedding table extent differs from its plane".into());
            }
            let storage = ResidentMapping::map_unpopulated(&file, extent, false)?;
            residents.push(Self {
                storage,
                file,
                skip,
                nbytes: plane.nbytes,
            });
        }
        populate_read_mappings(&residents)?;
        Ok(residents)
    }

    #[cfg(unix)]
    pub(super) fn descriptor(&self) -> i32 {
        self.file.as_raw_fd()
    }

    fn bytes(&self) -> &[u8] {
        #[cfg(unix)]
        let address = self.storage.address;
        #[cfg(windows)]
        let address = self.storage.0;
        // SAFETY: Every logical byte was initialized by successful reads, and
        // scoped readers joined before this immutable view becomes available.
        unsafe { std::slice::from_raw_parts((address + self.skip) as *const u8, self.nbytes) }
    }
}
impl Drop for Aligned {
    fn drop(&mut self) {
        unsafe { crate::os::free_aligned(self.0, self.1) };
    }
}

#[cfg(unix)]
struct UnixLane {
    // Drop the ring before releasing the registered staging allocation.
    ring: IoUring,
    staging: Aligned,
    free_slots: Vec<u16>,
    slot_read: Vec<usize>,
    in_flight: usize,
    /// Set after a hard `io_uring_enter` failure or a panic inside `read`. A
    /// broken lane is never reused, keeping unconsumed or kernel-held slots
    /// quarantined until `ring` drops before `staging`.
    broken: Option<String>,
}

#[cfg(unix)]
#[derive(Clone, Copy)]
struct UnixOutput {
    address: usize,
    len: usize,
}

#[cfg(unix)]
impl UnixOutput {
    // SAFETY: The planner assigns each destination byte to exactly one fragment,
    // and each read (with its fragments) belongs to one worker lane. The scoped
    // join finishes every worker before the caller accesses or releases output.
    unsafe fn copy(self, fragment: &Fragment, source: *const u8) {
        assert!(fragment.destination <= self.len);
        assert!(fragment.nbytes <= self.len - fragment.destination);
        unsafe {
            std::ptr::copy_nonoverlapping(
                source,
                (self.address as *mut u8).add(fragment.destination),
                fragment.nbytes,
            );
        }
    }
}

#[cfg(unix)]
impl Drop for UnixLane {
    fn drop(&mut self) {
        // Synchronously release registered fixed-buffer memlock accounting before
        // closing the ring fd so teardown does not queue locked pages behind
        // deferred io_uring exit work under RLIMIT_MEMLOCK.
        let _ = self.ring.submitter().unregister_buffers();
    }
}

#[cfg(unix)]
impl UnixLane {
    fn new(depth: usize, files: &[Arc<File>]) -> Result<Self> {
        let staging = Aligned::new(depth * CHUNK)?;
        let ring = IoUring::new(depth as u32).map_err(|e| format!("Engram io_uring: {e}"))?;
        let buffers: Vec<_> = (0..depth)
            .map(|i| libc::iovec {
                iov_base: staging.at(i).cast(),
                iov_len: CHUNK,
            })
            .collect();
        // SAFETY: Each descriptor addresses `CHUNK` bytes inside `staging`, which
        // is declared after `ring` so the kernel releases registered buffers first.
        unsafe { ring.submitter().register_buffers(&buffers) }
            .map_err(|e| format!("register Engram staging: {e}"))?;
        let raw_fds: Vec<_> = files.iter().map(|file| file.as_raw_fd()).collect();
        ring.submitter()
            .register_files(&raw_fds)
            .map_err(|e| format!("register Engram files: {e}"))?;
        Ok(Self {
            ring,
            staging,
            free_slots: (0..depth as u16).rev().collect(),
            slot_read: vec![0; depth],
            in_flight: 0,
            broken: None,
        })
    }

    fn gather(
        &mut self,
        reads: &[Read],
        fragments: &[Fragment],
        output: UnixOutput,
        stats: &Stats,
    ) -> Result<()> {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.read(reads, fragments, output, stats)
        }))
        .unwrap_or_else(|_| {
            let reason = "embedding read worker panicked".to_string();
            self.broken.get_or_insert_with(|| reason.clone());
            Err(reason.into())
        });
        if self.broken.is_some() {
            self.drain_held();
        }
        result
    }

    /// Wait for every completion already consumed by the kernel without
    /// resubmitting entries still sitting in the submission queue.
    fn drain_held(&mut self) {
        let unconsumed = self.ring.submission().len();
        let mut held = self.in_flight.saturating_sub(unconsumed);
        while held > 0 {
            let mut completed = 0usize;
            for entry in self.ring.completion() {
                self.in_flight = self.in_flight.saturating_sub(1);
                self.free_slots.push(entry.user_data() as u16);
                completed += 1;
            }
            held = held.saturating_sub(completed);
            if held == 0 {
                break;
            }
            // SAFETY: Submits nothing and passes no pointer; waits for one CQE.
            let waited = unsafe {
                self.ring.submitter().enter::<libc::sigset_t>(
                    0,
                    1,
                    EnterFlags::GETEVENTS.bits(),
                    None,
                )
            };
            if let Err(error) = waited {
                if matches!(
                    error.raw_os_error(),
                    Some(libc::EINTR | libc::EAGAIN | libc::EBUSY)
                ) {
                    std::thread::yield_now();
                } else {
                    break;
                }
            }
        }
    }

    fn read(
        &mut self,
        reads: &[Read],
        fragments: &[Fragment],
        output: UnixOutput,
        stats: &Stats,
    ) -> Result<()> {
        if let Some(reason) = &self.broken {
            return Err(format!("Engram io_uring lane failed earlier: {reason}").into());
        }
        let mut timing = DiskTimings {
            stats,
            plan: 0,
            submit: 0,
            wait: 0,
            complete: 0,
        };
        let mut next_read = 0usize;
        let mut queued_reads = 0u64;
        let mut queued_bytes = 0u64;
        let mut failure: Option<String> = None;

        while (failure.is_none() && next_read < reads.len()) || self.in_flight > 0 {
            let mut now = Instant::now();
            if failure.is_none() && next_read < reads.len() && !self.free_slots.is_empty() {
                {
                    let mut sq = self.ring.submission();
                    while next_read < reads.len() && !sq.is_full() {
                        let Some(slot) = self.free_slots.pop() else {
                            break;
                        };
                        let read = &reads[next_read];
                        let entry = opcode::ReadFixed::new(
                            types::Fixed(read.file as u32),
                            self.staging.at(slot as usize),
                            read.nbytes as u32,
                            slot,
                        )
                        .offset(read.offset)
                        .build()
                        .user_data(slot as u64);
                        // SAFETY: `slot` came from `free_slots`, so no in-flight read
                        // references its registered buffer.
                        if unsafe { sq.push(&entry) }.is_err() {
                            self.free_slots.push(slot);
                            failure = Some("Engram submission queue full".to_string());
                            break;
                        }
                        self.slot_read[slot as usize] = next_read;
                        next_read += 1;
                        self.in_flight += 1;
                        queued_reads += 1;
                        queued_bytes += read.nbytes as u64;
                    }
                }
                let after_submit = Instant::now();
                timing.submit += after_submit.duration_since(now).as_nanos() as u64;
                now = after_submit;
            }
            if self.in_flight == 0 {
                break;
            }
            let result = self.ring.submit_and_wait(1);
            let after_wait = Instant::now();
            timing.wait += after_wait.duration_since(now).as_nanos() as u64;
            match result {
                Ok(_) => {}
                Err(error)
                    if matches!(
                        error.raw_os_error(),
                        Some(libc::EINTR | libc::EAGAIN | libc::EBUSY)
                    ) =>
                {
                    std::thread::yield_now();
                    continue;
                }
                Err(error) => {
                    let reason = format!("submit Engram reads: {error}");
                    self.broken = Some(reason.clone());
                    stats.disk_reads.fetch_add(queued_reads, Ordering::Relaxed);
                    stats.disk_bytes.fetch_add(queued_bytes, Ordering::Relaxed);
                    return Err(reason.into());
                }
            }
            for entry in self.ring.completion() {
                self.in_flight -= 1;
                let slot = entry.user_data() as usize;
                let read = &reads[self.slot_read[slot]];
                let count = entry.result();
                if count < 0 || (count as usize) < read.required {
                    failure.get_or_insert_with(|| {
                        format!(
                            "Engram read at {} returned {count}, requires {} bytes",
                            read.offset, read.required
                        )
                    });
                } else if failure.is_none() {
                    for fragment in &fragments[read.fragments.clone()] {
                        // SAFETY: This lane exclusively owns each fragment; the
                        // staging slot stays untouched until returned to `free_slots`.
                        unsafe {
                            output.copy(
                                fragment,
                                self.staging
                                    .at(slot)
                                    .add((fragment.source - read.offset) as usize),
                            );
                        }
                    }
                }
                self.free_slots.push(slot as u16);
            }
            timing.complete += after_wait.elapsed().as_nanos() as u64;
        }
        // Flush once per lane to avoid cross-worker atomic contention while keeping
        // the metric aligned with armed direct-I/O requests.
        stats.disk_reads.fetch_add(queued_reads, Ordering::Relaxed);
        stats.disk_bytes.fetch_add(queued_bytes, Ordering::Relaxed);
        if let Some(error) = failure {
            return Err(error.into());
        }
        Ok(())
    }
}

pub(crate) struct DiskReader {
    // Destroying each lane drops its io_uring before its registered staging buffer
    // and backing file descriptors.
    #[cfg(unix)]
    lanes: Vec<UnixLane>,
    #[cfg(windows)]
    windows: windows::Readers,
    #[cfg(unix)]
    _files: Vec<Arc<File>>,
    fragments: Vec<Fragment>,
    reads: Vec<Read>,
    resident_scales: Option<Resident>,
    stats: Arc<Stats>,
}

// Accumulate locally so timing does not add atomic operations to each completion.
// Drop also records completed phases when a gather exits with an I/O error.
struct DiskTimings<'a> {
    stats: &'a Stats,
    plan: u64,
    submit: u64,
    wait: u64,
    complete: u64,
}

impl Drop for DiskTimings<'_> {
    fn drop(&mut self) {
        for (counter, value) in [
            (&self.stats.disk_plan_ns, self.plan),
            (&self.stats.disk_submit_ns, self.submit),
            (&self.stats.disk_wait_ns, self.wait),
            (&self.stats.disk_complete_ns, self.complete),
        ] {
            counter.fetch_add(value, Ordering::Relaxed);
        }
    }
}

impl DiskReader {
    fn from_files(files: &[Arc<File>], stats: Arc<Stats>, workers: usize) -> Result<Self> {
        if !matches!(workers, 1 | 2 | 4 | 8) {
            return Err("embedding table workers must be 1, 2, 4, or 8".into());
        }
        #[cfg(unix)]
        let lanes = {
            let depth = DEPTH / workers;
            let mut lanes = Vec::with_capacity(workers);
            for _ in 0..workers {
                lanes.push(UnixLane::new(depth, files)?);
            }
            lanes
        };
        #[cfg(windows)]
        let windows = windows::Readers::new(files, workers)?;
        Ok(Self {
            #[cfg(windows)]
            windows,
            #[cfg(unix)]
            lanes,
            #[cfg(unix)]
            _files: files.to_vec(),
            fragments: Vec::new(),
            reads: Vec::new(),
            resident_scales: None,
            stats,
        })
    }

    pub fn gather(&mut self, planes: &[Plane; 2], ids: &[i64], output: &mut [u8]) -> Result<()> {
        let mut timing = DiskTimings {
            stats: &self.stats,
            plan: 0,
            submit: 0,
            wait: 0,
            complete: 0,
        };
        let begin = Instant::now();
        self.fragments.clear();
        let mut base = 0;
        for (ordinal, plane) in planes.iter().enumerate() {
            if ordinal == 1 {
                if let Some(scales) = &self.resident_scales {
                    gather_resident(scales, plane.row_bytes, ids, &mut output[base..]);
                    base += ids.len() * plane.row_bytes;
                    continue;
                }
            }
            for (row, id) in ids.iter().copied().enumerate() {
                let destination = base + row * plane.row_bytes;
                if id < 0 {
                    output[destination..destination + plane.row_bytes].fill(0);
                    continue;
                }
                let source = plane.offset + id as u64 * plane.row_bytes as u64;
                let mut copied = 0;
                while copied < plane.row_bytes {
                    let address = source + copied as u64;
                    let nbytes = (plane.row_bytes - copied).min(BLOCK - address as usize % BLOCK);
                    self.fragments.push(Fragment {
                        file: plane.file,
                        source: address,
                        destination: destination + copied,
                        nbytes,
                    });
                    copied += nbytes;
                }
            }
            base += ids.len() * plane.row_bytes;
        }
        self.fragments.sort_unstable_by_key(|f| (f.file, f.source));
        self.reads.clear();
        for (i, fragment) in self.fragments.iter().enumerate() {
            let block = fragment.source / BLOCK as u64 * BLOCK as u64;
            if let Some(read) = self.reads.last_mut().filter(|r| {
                r.file == fragment.file
                    && block <= r.offset + r.nbytes as u64
                    && block + BLOCK as u64 <= r.offset + CHUNK as u64
            }) {
                read.nbytes = (block - read.offset) as usize + BLOCK;
                read.required = read
                    .required
                    .max((fragment.source - read.offset) as usize + fragment.nbytes);
                read.fragments.end = i + 1;
            } else {
                self.reads.push(Read {
                    file: fragment.file,
                    offset: block,
                    nbytes: BLOCK,
                    required: (fragment.source - block) as usize + fragment.nbytes,
                    fragments: i..i + 1,
                });
            }
        }
        timing.plan = begin.elapsed().as_nanos() as u64;
        #[cfg(unix)]
        {
            let output = UnixOutput {
                address: output.as_mut_ptr() as usize,
                len: output.len(),
            };
            if let Some((active_lanes, chunk)) = lane_fanout(self.reads.len(), self.lanes.len()) {
                let fragments = &self.fragments;
                let stats = &self.stats;
                std::thread::scope(|scope| {
                    let (local, helpers) = self.lanes[..active_lanes].split_first_mut().unwrap();
                    let mut jobs = self.reads.chunks(chunk);
                    let first = jobs.next().unwrap();
                    let mut joins = Vec::with_capacity(helpers.len());
                    for (index, (lane, reads)) in helpers.iter_mut().zip(jobs).enumerate() {
                        joins.push(
                            std::thread::Builder::new()
                                .name(format!("flare-table-io-{}", index + 1))
                                .spawn_scoped(scope, move || {
                                    lane.gather(reads, fragments, output, stats)
                                })
                                .map_err(|e| format!("start embedding read worker: {e}"))?,
                        );
                    }
                    let mut result = local.gather(first, fragments, output, stats);
                    for worker in joins {
                        let next = worker
                            .join()
                            .unwrap_or_else(|_| Err("embedding read worker panicked".into()));
                        if result.is_ok() {
                            result = next;
                        }
                    }
                    result
                })?;
            } else {
                self.lanes[0].gather(&self.reads, &self.fragments, output, &self.stats)?;
            }
        }
        #[cfg(windows)]
        self.windows
            .gather(&self.reads, &self.fragments, output, &self.stats)?;

        Ok(())
    }
}

#[inline]
fn prefetch_read(ptr: *const u8) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, readonly, preserves_flags)
        );
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = ptr;
}

fn gather_thread_count(work_items: usize) -> usize {
    if work_items < PARALLEL_GATHER_MIN_ROWS {
        return 1;
    }
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .clamp(1, MAX_GATHER_THREADS)
        .min(work_items.div_ceil(PARALLEL_GATHER_MIN_ROWS / 2))
}

struct CachedReader {
    disk: DiskReader,
    cache: RowCache,
    requests: Vec<(i64, usize)>,
    miss_ids: Vec<i64>,
    miss_groups: Vec<(usize, usize)>,
    hit_groups: Vec<(usize, usize, usize)>,
    miss_output: Vec<u8>,
    pending_commit: Option<[usize; 2]>,
    max_rows: usize,
}

fn copy_cached_hits_slice(
    hits: &[(usize, usize, usize)],
    requests: &[(i64, usize)],
    output_base: usize,
    scale_base: usize,
    weights: usize,
    scales: usize,
) {
    for (index, &(source, begin, end)) in hits.iter().enumerate() {
        if let Some(&(next_source, _, _)) = hits.get(index + PREFETCH_DISTANCE) {
            prefetch_read(next_source as *const u8);
        }
        // SAFETY: `source` addresses one immutable cached row of `weights + scales`
        // bytes while no thread mutates `RowCache`.
        let row = unsafe { std::slice::from_raw_parts(source as *const u8, weights + scales) };
        for &(_, target) in &requests[begin..end] {
            // SAFETY: Request groups partition `requests` by unique row ID, so each
            // `target` output row is written by at most one thread.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    row.as_ptr(),
                    (output_base + target * weights) as *mut u8,
                    weights,
                );
                std::ptr::copy_nonoverlapping(
                    row.as_ptr().add(weights),
                    (output_base + scale_base + target * scales) as *mut u8,
                    scales,
                );
            }
        }
    }
}

fn copy_cached_hits(
    hits: &[(usize, usize, usize)],
    requests: &[(i64, usize)],
    output: &mut [u8],
    weights: usize,
    scales: usize,
    total_rows: usize,
) {
    let scale_base = total_rows * weights;
    let output_base = output.as_mut_ptr() as usize;
    let threads = gather_thread_count(hits.len());
    if threads <= 1 {
        copy_cached_hits_slice(hits, requests, output_base, scale_base, weights, scales);
        return;
    }
    let chunk = hits.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let mut parts = hits.chunks(chunk);
        let first = parts.next().unwrap_or(&[]);
        for part in parts {
            scope.spawn(move || {
                copy_cached_hits_slice(part, requests, output_base, scale_base, weights, scales);
            });
        }
        copy_cached_hits_slice(first, requests, output_base, scale_base, weights, scales);
    });
}

impl CachedReader {
    fn new(disk: DiskReader, planes: &[Plane; 2], budget: usize, max_rows: usize) -> Result<Self> {
        if max_rows == 0 {
            return Err("embedding row cache requires a nonzero gather capacity".into());
        }
        let row_bytes = planes.iter().map(|plane| plane.row_bytes).sum::<usize>();
        let workspace = max_rows
            .checked_mul(
                size_of::<(i64, usize)>()
                    + size_of::<i64>()
                    + size_of::<(usize, usize)>()
                    + size_of::<(usize, usize, usize)>()
                    + row_bytes,
            )
            .and_then(|n| n.checked_add(size_of::<Self>()))
            .ok_or("embedding row cache workspace size overflow")?;
        let payload_budget = budget
            .checked_sub(workspace)
            .ok_or("embedding row cache budget cannot hold its bounded miss workspace")?;
        fn allocated<T: Copy>(len: usize, value: T) -> Result<Vec<T>> {
            let mut data = Vec::new();
            data.try_reserve_exact(len)
                .map_err(|e| format!("embedding row cache workspace: {e}"))?;
            data.resize(len, value);
            // Touch the entire workspace before KV sizing, including vectors
            // whose length is cleared after allocation.
            for index in (0..len).step_by((4096 / size_of::<T>()).max(1)) {
                unsafe { data.as_mut_ptr().add(index).write_volatile(data[index]) };
            }
            Ok(data)
        }
        let mut requests = allocated(max_rows, (0i64, 0usize))?;
        let mut miss_ids = allocated(max_rows, 0i64)?;
        let mut miss_groups = allocated(max_rows, (0usize, 0usize))?;
        let mut hit_groups = allocated(max_rows, (0usize, 0usize, 0usize))?;
        requests.clear();
        miss_ids.clear();
        miss_groups.clear();
        hit_groups.clear();
        let miss_output = allocated(max_rows * row_bytes, 0u8)?;
        let cache = RowCache::new(
            payload_budget,
            planes[0].nbytes / planes[0].row_bytes,
            row_bytes,
        )?;
        let bytes = cache.bytes() + workspace;
        disk.stats
            .capacity_rows
            .fetch_add(cache.capacity() as u64, Ordering::Relaxed);
        disk.stats
            .cache_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(Self {
            disk,
            cache,
            requests,
            miss_ids,
            miss_groups,
            hit_groups,
            miss_output,
            pending_commit: None,
            max_rows,
        })
    }

    fn clear_pending_commit(&mut self) {
        self.pending_commit = None;
        self.miss_ids.clear();
    }

    /// Populate `output` from cached hits and direct-I/O misses without inserting
    /// misses into the row cache yet. Returns `true` when [`Self::commit_misses`]
    /// must insert the fetched misses after the caller signals the consumer.
    fn gather_into_output(
        &mut self,
        planes: &[Plane; 2],
        ids: &[i64],
        output: &mut [u8],
    ) -> Result<bool> {
        self.clear_pending_commit();
        if ids.len() > self.max_rows {
            return Err("embedding gather exceeds the row cache workspace capacity".into());
        }
        let [weights, scales] = planes.map(|plane| plane.row_bytes);
        let scale_base = ids.len() * weights;
        self.requests.clear();
        self.miss_groups.clear();
        self.hit_groups.clear();
        for (row, &id) in ids.iter().enumerate() {
            if id < 0 {
                output[row * weights..(row + 1) * weights].fill(0);
                output[scale_base + row * scales..scale_base + (row + 1) * scales].fill(0);
            } else {
                self.requests.push((id, row));
            }
        }
        self.requests.sort_unstable_by_key(|&(id, _)| id);
        let mut begin = 0;
        let mut hits = 0;
        while begin < self.requests.len() {
            let id = self.requests[begin].0;
            let end = begin + self.requests[begin..].partition_point(|&(next, _)| next == id);
            if let Some(payload) = self.cache.get(id) {
                hits += 1;
                self.hit_groups
                    .push((payload.as_ptr() as usize, begin, end));
            } else {
                self.miss_ids.push(id);
                self.miss_groups.push((begin, end));
            }
            begin = end;
        }
        copy_cached_hits(
            &self.hit_groups,
            &self.requests,
            output,
            weights,
            scales,
            ids.len(),
        );
        self.disk.stats.hits.fetch_add(hits, Ordering::Relaxed);
        self.disk
            .stats
            .misses
            .fetch_add(self.miss_ids.len() as u64, Ordering::Relaxed);
        if self.miss_ids.is_empty() {
            return Ok(false);
        }
        let count = self.miss_ids.len();
        if let Err(error) = self.disk.gather(
            planes,
            &self.miss_ids,
            &mut self.miss_output[..count * (weights + scales)],
        ) {
            self.clear_pending_commit();
            return Err(error);
        }
        for (index, &(begin, end)) in self.miss_groups.iter().enumerate() {
            let w = &self.miss_output[index * weights..(index + 1) * weights];
            let s = &self.miss_output
                [count * weights + index * scales..count * weights + (index + 1) * scales];
            for &(_, row) in &self.requests[begin..end] {
                output[row * weights..(row + 1) * weights].copy_from_slice(w);
                output[scale_base + row * scales..scale_base + (row + 1) * scales]
                    .copy_from_slice(s);
            }
        }
        self.pending_commit = Some([weights, scales]);
        Ok(true)
    }

    /// Insert misses fetched by the preceding successful [`Self::gather_into_output`]
    /// into the row cache after the staging frame has been signaled.
    fn commit_misses(&mut self) {
        let Some([weights, scales]) = self.pending_commit.take() else {
            self.miss_ids.clear();
            return;
        };
        let count = self.miss_ids.len();
        if count == 0 {
            return;
        }
        let mut added = 0u64;
        let mut evicted = 0u64;
        for (index, &id) in self.miss_ids.iter().enumerate() {
            let w = &self.miss_output[index * weights..(index + 1) * weights];
            let s = &self.miss_output
                [count * weights + index * scales..count * weights + (index + 1) * scales];
            // Only complete successful disk gathers enter the immutable cache.
            let inserted = self.cache.insert(id, w, s);
            added += u64::from(inserted.added);
            evicted += u64::from(inserted.evicted);
        }
        self.miss_ids.clear();
        self.disk
            .stats
            .resident_rows
            .fetch_add(added, Ordering::Relaxed);
        self.disk
            .stats
            .evictions
            .fetch_add(evicted, Ordering::Relaxed);
    }

    fn warm(&mut self, planes: &[Plane; 2], ids: &[i64]) -> Result<usize> {
        self.clear_pending_commit();
        let [weights, scales] = planes.map(|plane| plane.row_bytes);
        let limit = planes[0].nbytes / weights;
        let mut total_loaded = 0usize;
        for chunk in ids.chunks(self.max_rows) {
            self.miss_ids.clear();
            for &id in chunk {
                if id >= 0 && (id as usize) < limit {
                    self.miss_ids.push(id);
                }
            }
            if self.miss_ids.is_empty() {
                continue;
            }
            self.miss_ids.sort_unstable();
            self.miss_ids.dedup();
            let mut misses = 0usize;
            for index in 0..self.miss_ids.len() {
                let id = self.miss_ids[index];
                if !self.cache.pin_if_present(id) {
                    self.miss_ids[misses] = id;
                    misses += 1;
                }
            }
            self.miss_ids.truncate(misses);
            if self.miss_ids.is_empty() {
                continue;
            }
            let count = self.miss_ids.len();
            if let Err(error) = self.disk.gather(
                planes,
                &self.miss_ids,
                &mut self.miss_output[..count * (weights + scales)],
            ) {
                self.miss_ids.clear();
                return Err(error);
            }
            let mut added = 0u64;
            let mut evicted = 0u64;
            for (index, &id) in self.miss_ids.iter().enumerate() {
                let w = &self.miss_output[index * weights..(index + 1) * weights];
                let s = &self.miss_output
                    [count * weights + index * scales..count * weights + (index + 1) * scales];
                let inserted = self.cache.insert_advisory(id, w, s);
                added += u64::from(inserted.added);
                evicted += u64::from(inserted.evicted);
            }
            self.miss_ids.clear();
            self.disk
                .stats
                .resident_rows
                .fetch_add(added, Ordering::Relaxed);
            self.disk
                .stats
                .evictions
                .fetch_add(evicted, Ordering::Relaxed);
            self.disk
                .stats
                .prefetch_rows_loaded
                .fetch_add(count as u64, Ordering::Relaxed);
            total_loaded += count;
        }
        Ok(total_loaded)
    }
}

enum Data {
    Disk(DiskReader),
    Ram([Arc<Resident>; 2]),
    Cached(Box<CachedReader>),
}

fn gather_resident_slice(data: &[u8], row_bytes: usize, ids: &[i64], output: &mut [u8]) {
    let base = data.as_ptr();
    for (row, &id) in ids.iter().enumerate() {
        if let Some(&next_id) = ids.get(row + PREFETCH_DISTANCE) {
            if next_id >= 0 {
                // SAFETY: Every nonnegative ID in `ids` was validated against the plane extent.
                prefetch_read(unsafe { base.add(next_id as usize * row_bytes) });
            }
        }
        let target = &mut output[row * row_bytes..(row + 1) * row_bytes];
        if id < 0 {
            target.fill(0);
        } else {
            let start = id as usize * row_bytes;
            target.copy_from_slice(&data[start..start + row_bytes]);
        }
    }
}

fn gather_resident(data: &Resident, row_bytes: usize, ids: &[i64], output: &mut [u8]) {
    let data = data.bytes();
    let threads = gather_thread_count(ids.len());
    if threads <= 1 {
        gather_resident_slice(data, row_bytes, ids, output);
        return;
    }
    let chunk_rows = ids.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let mut id_chunks = ids.chunks(chunk_rows);
        let mut out_chunks = output.chunks_mut(chunk_rows * row_bytes);
        let first_ids = id_chunks.next().unwrap_or(&[]);
        let first_out = out_chunks.next().unwrap_or(&mut []);
        for (id_chunk, out_chunk) in id_chunks.zip(out_chunks) {
            scope.spawn(move || gather_resident_slice(data, row_bytes, id_chunk, out_chunk));
        }
        gather_resident_slice(data, row_bytes, first_ids, first_out);
    });
}
pub(crate) struct Reader {
    data: Data,
    stats: Arc<Stats>,
}
impl Reader {
    #[cfg(test)]
    fn open(
        path: &Path,
        planes: &[Plane; 2],
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
    ) -> Result<Self> {
        Self::from_files(
            &[Arc::new(open_file(path)?)],
            planes,
            resident,
            cache_bytes,
            max_rows,
            stats,
            1,
            false,
        )
    }
    pub fn from_files_many(
        files: &[Arc<File>],
        tables: &[([Plane; 2], usize, usize)],
        resident: bool,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
    ) -> Result<Vec<Self>> {
        if resident && tables.iter().any(|&(_, cache_bytes, _)| cache_bytes != 0) {
            return Err("embedding row cache requires disk table storage".into());
        }
        if tables
            .iter()
            .flat_map(|(planes, _, _)| planes.iter())
            .any(|plane| plane.file >= files.len())
        {
            return Err("embedding plane references an unknown file".into());
        }
        if resident {
            let requests: Vec<(&File, Plane)> = tables
                .iter()
                .flat_map(|(planes, _, _)| {
                    planes
                        .iter()
                        .map(|&plane| (files[plane.file].as_ref(), plane))
                })
                .collect();
            let mut loaded = Resident::load_many(&requests)?.into_iter();
            return Ok(tables
                .iter()
                .map(|_| Self {
                    data: Data::Ram([
                        Arc::new(loaded.next().unwrap()),
                        Arc::new(loaded.next().unwrap()),
                    ]),
                    stats: stats.clone(),
                })
                .collect());
        }
        if !matches!(workers, 1 | 2 | 4 | 8) {
            return Err("embedding table workers must be 1, 2, 4, or 8".into());
        }
        // Load resident scale planes before allocating io_uring staging so scale
        // read failures never hold pinned memlock budgets across the batch.
        let mut scales = if resident_scales && !tables.is_empty() {
            let requests: Vec<_> = tables
                .iter()
                .map(|(planes, _, _)| (files[planes[1].file].as_ref(), planes[1]))
                .collect();
            Some(Resident::load_many(&requests)?.into_iter())
        } else {
            None
        };
        let mut scale_bytes = 0u64;
        let mut readers = Vec::with_capacity(tables.len());
        for (planes, cache_bytes, max_rows) in tables {
            let mut disk = DiskReader::from_files(files, stats.clone(), workers)?;
            if let Some(scale) = scales.as_mut().and_then(Iterator::next) {
                scale_bytes = scale_bytes
                    .checked_add(planes[1].resident_bytes()? as u64)
                    .ok_or("resident embedding allocation exceeds host range")?;
                disk.resident_scales = Some(scale);
            }
            let data = if *cache_bytes != 0 {
                Data::Cached(Box::new(CachedReader::new(
                    disk,
                    planes,
                    *cache_bytes,
                    *max_rows,
                )?))
            } else {
                Data::Disk(disk)
            };
            readers.push(Self {
                data,
                stats: stats.clone(),
            });
        }
        if scale_bytes != 0 {
            stats
                .resident_scale_bytes
                .fetch_add(scale_bytes, Ordering::Relaxed);
        }
        Ok(readers)
    }

    #[cfg(test)]
    pub fn from_files(
        files: &[Arc<File>],
        planes: &[Plane; 2],
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
    ) -> Result<Self> {
        Ok(Self::from_files_many(
            files,
            &[(*planes, cache_bytes, max_rows)],
            resident,
            stats,
            workers,
            resident_scales,
        )?
        .into_iter()
        .next()
        .unwrap())
    }
    #[cfg(unix)]
    pub(super) fn resident(data: [Arc<Resident>; 2], stats: Arc<Stats>) -> Self {
        Self {
            data: Data::Ram(data),
            stats,
        }
    }
    #[cfg(test)]
    pub fn gather(&mut self, planes: &[Plane; 2], ids: &[i64], output: &mut [u8]) -> Result<()> {
        if self.gather_into_output(planes, ids, output)? {
            self.commit_misses();
        }
        Ok(())
    }

    /// Gather rows into `output` without inserting row-cache misses yet.
    /// Records pre-signal staging duration in `flare_engram_gather_nanoseconds_total`;
    /// call [`Self::commit_misses`] after signaling the consumer when this returns `Ok(true)`.
    pub fn gather_into_output(
        &mut self,
        planes: &[Plane; 2],
        ids: &[i64],
        output: &mut [u8],
    ) -> Result<bool> {
        self.clear_pending_commit();
        if output.len() != ids.len() * planes.iter().map(|p| p.row_bytes).sum::<usize>() {
            return Err("Engram staging size differs from row count".into());
        }
        for plane in planes {
            if ids
                .iter()
                .any(|id| *id < -1 || (*id >= 0 && *id as usize >= plane.nbytes / plane.row_bytes))
            {
                return Err("Engram row exceeds its table".into());
            }
        }
        let begin = Instant::now();
        let result = match &mut self.data {
            Data::Disk(reader) => reader.gather(planes, ids, output).map(|()| false),
            Data::Cached(reader) => reader.gather_into_output(planes, ids, output),
            Data::Ram(data) => {
                let mut base = 0;
                for (plane, data) in planes.iter().zip(data) {
                    gather_resident(data, plane.row_bytes, ids, &mut output[base..]);
                    base += ids.len() * plane.row_bytes;
                }
                Ok(false)
            }
        };
        self.stats.gathers.fetch_add(1, Ordering::Relaxed);
        self.stats.gather_ns.fetch_add(
            begin.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
        result
    }

    /// Fetch missing advisory row IDs into the host row cache without staging GPU output.
    pub fn warm(&mut self, planes: &[Plane; 2], ids: &[i64]) -> Result<usize> {
        let Data::Cached(reader) = &mut self.data else {
            return Ok(0);
        };
        match reader.warm(planes, ids) {
            Ok(loaded) => Ok(loaded),
            Err(error) => {
                self.stats.prefetch_errors.fetch_add(1, Ordering::Relaxed);
                Err(error)
            }
        }
    }

    pub fn clear_pending_commit(&mut self) {
        if let Data::Cached(reader) = &mut self.data {
            reader.clear_pending_commit();
        }
    }

    /// Insert misses fetched by the preceding successful [`Self::gather_into_output`]
    /// into the host row cache without adding to `flare_engram_gather_nanoseconds_total`.
    pub fn commit_misses(&mut self) {
        if let Data::Cached(reader) = &mut self.data {
            reader.commit_misses();
        }
    }

    #[cfg(test)]
    pub(super) fn truncate_cache_payload_for_test(&mut self) {
        if let Data::Cached(reader) = &mut self.data {
            reader.cache.truncate_payload_for_test();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;

    #[test]
    fn resident_scales_preserve_bytes_and_cache_hits_without_reading_the_scale_file() {
        for (weight_row_bytes, scale_row_bytes) in [(256, 8), (80, 10)] {
            check_resident_scale_rows(weight_row_bytes, scale_row_bytes);
        }
    }

    fn check_resident_scale_rows(weight_row_bytes: usize, scale_row_bytes: usize) {
        let root = std::env::temp_dir().join(format!("helios-engram-scales-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let rows = 4097;
        let planes = [
            Plane { file: 0, offset: 4093, nbytes: rows * weight_row_bytes, row_bytes: weight_row_bytes },
            Plane { file: 1, offset: 4093, nbytes: rows * scale_row_bytes, row_bytes: scale_row_bytes },
        ];
        let row_bytes = weight_row_bytes + scale_row_bytes;
        let data: Vec<Vec<u8>> = planes.iter().map(|plane| {
            (0..plane.offset as usize + plane.nbytes).map(|i| (i * 19 + i / 257) as u8).collect()
        }).collect();
        for cache in [0, 65536] {
            let mut files = Vec::new();
            for (i, bytes) in data.iter().enumerate() {
                let path = root.join(i.to_string());
                std::fs::write(&path, bytes).unwrap();
                files.push(Arc::new(open_file(&path).unwrap()));
            }
            let stats = Arc::new(Stats::default());
            let mut reader = Reader::from_files(&files, &planes, false, cache, 8, stats.clone(), 1, true).unwrap();
            assert_eq!(stats.resident_scale_bytes.load(Ordering::Relaxed), planes[1].resident_bytes().unwrap() as u64);
            OpenOptions::new().write(true).open(root.join("1")).unwrap().set_len(0).unwrap();
            for ids in [vec![0, 4096, -1, 0], vec![4096, 0, -1, 0], vec![17, -1, 19]] {
                let mut expected = Vec::new();
                for (plane, bytes) in planes.iter().zip(&data) {
                    for &id in &ids {
                        if id < 0 {
                            expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                        } else {
                            let start = plane.offset as usize + id as usize * plane.row_bytes;
                            expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                        }
                    }
                }
                let mut output = vec![0xa5; expected.len()];
                reader.gather(&planes, &ids, &mut output).unwrap();
                assert_eq!(output, expected);
            }
            assert!(stats.disk_reads.load(Ordering::Relaxed) > 0);
            if cache > 0 {
                assert_eq!(stats.hits.load(Ordering::Relaxed), 2);
                assert_eq!(stats.misses.load(Ordering::Relaxed), 4);
                let reads = stats.disk_reads.load(Ordering::Relaxed);
                reader.gather(&planes, &[17, 19], &mut vec![0; row_bytes * 2]).unwrap();
                assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads);
            }
            assert!(reader.gather(&planes, &[rows as i64], &mut vec![0; row_bytes]).is_err());
            assert!(reader.gather(&planes, &[-2], &mut vec![0; row_bytes]).is_err());
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(target_os = "linux")]
    fn unsealed_resident_file() -> File {
        let descriptor = unsafe {
            libc::memfd_create(
                c"helios-resident-seal-test".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        assert!(descriptor >= 0);
        let file = unsafe { File::from_raw_fd(descriptor) };
        file.set_len(BLOCK as u64).unwrap();
        file
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn resident_sealing_waits_for_unmapped_pages_held_by_io() {
        use std::io::Read;
        use std::sync::mpsc::{self, RecvTimeoutError};
        use std::time::Duration;

        let file = unsealed_resident_file();
        let mapping = ResidentMapping::new(&file, BLOCK, true).unwrap();
        unsafe { std::ptr::write_bytes(mapping.address as *mut u8, 0x39, BLOCK) };
        let mut descriptors = [-1; 2];
        assert_eq!(
            unsafe { libc::pipe2(descriptors.as_mut_ptr(), libc::O_CLOEXEC) },
            0
        );
        let mut reader = unsafe { File::from_raw_fd(descriptors[0]) };
        let writer = unsafe { File::from_raw_fd(descriptors[1]) };
        let vector = libc::iovec {
            iov_base: mapping.address as *mut libc::c_void,
            iov_len: BLOCK,
        };
        assert_eq!(
            unsafe { libc::vmsplice(writer.as_raw_fd(), &vector, 1, 0) },
            BLOCK as isize
        );
        drop(mapping);
        assert_eq!(
            unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, RESIDENT_SEALS) },
            -1
        );
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EBUSY)
        );

        std::thread::scope(|scope| {
            let (send, receive) = mpsc::channel();
            let file = &file;
            scope.spawn(move || send.send(seal_resident(file)).unwrap());
            // The I/O reference remains live beyond the kernel's initial pin wait.
            assert!(matches!(
                receive.recv_timeout(Duration::from_millis(250)),
                Err(RecvTimeoutError::Timeout)
            ));
            let mut bytes = [0; BLOCK];
            reader.read_exact(&mut bytes).unwrap();
            assert_eq!(bytes, [0x39; BLOCK]);
            receive.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
        });
        assert_eq!(
            unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) } & RESIDENT_SEALS,
            RESIDENT_SEALS
        );
        assert!(file.set_len(1).is_err());
        let value = 0u8;
        assert_eq!(
            unsafe { libc::pwrite(file.as_raw_fd(), (&value as *const u8).cast(), 1, 0) },
            -1
        );
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EPERM)
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn resident_sealing_rejects_a_retained_writable_mapping() {
        let file = unsealed_resident_file();
        let initial_seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        let mapping = ResidentMapping::new(&file, BLOCK, true).unwrap();
        assert!(seal_resident(&file).is_err());
        assert_eq!(
            unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) },
            initial_seals
        );
        drop(mapping);
        seal_resident(&file).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn shared_resident_rows_are_readable_without_first_access_page_faults() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-populated-{}.bin",
            std::process::id()
        ));
        let rows = 65536;
        let second = rows * 256;
        let bytes: Vec<_> = (0..second + rows * 8)
            .map(|i| (i * 19 + i / 7) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: 0,
                nbytes: second,
                row_bytes: 256,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 8,
                row_bytes: 8,
            },
        ];
        let file = open_file(&path).unwrap();
        let original = planes.map(|plane| Arc::new(Resident::load(&file, plane).unwrap()));
        let shared = std::array::from_fn(|i| {
            Arc::new(
                Resident::from_shared(original[i].file.try_clone().unwrap(), planes[i]).unwrap(),
            )
        });
        std::fs::remove_file(path).unwrap();
        let ids: Vec<_> = (0..128).map(|i| ((i * 509 + 17) % rows) as i64).collect();
        let mut output = vec![0; ids.len() * 264];
        let mut expected = Vec::with_capacity(output.len());
        for plane in &planes {
            for &id in &ids {
                let first = plane.offset as usize + id as usize * plane.row_bytes;
                expected.extend_from_slice(&bytes[first..first + plane.row_bytes]);
            }
        }
        for data in [original, shared] {
            let mut reader = Reader::resident(data, Arc::default());
            // Prime the copy code and output storage without touching the selected table pages.
            reader.gather(&planes, &[0], &mut output[..264]).unwrap();
            output.fill(0xA5);
            let mut before = unsafe { std::mem::zeroed::<libc::rusage>() };
            let mut after = unsafe { std::mem::zeroed::<libc::rusage>() };
            assert_eq!(
                unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut before) },
                0
            );
            reader.gather(&planes, &ids, &mut output).unwrap();
            assert_eq!(
                unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut after) },
                0
            );
            assert_eq!(
                after.ru_minflt, before.ru_minflt,
                "row gathering faulted resident pages"
            );
            assert_eq!(after.ru_majflt, before.ru_majflt);
            assert_eq!(output, expected);
        }
    }

    #[test]
    #[cfg(unix)]
    fn shared_resident_plane_outlives_source_and_loader_and_rejects_mutation() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-shared-{}.bin", std::process::id()));
        let bytes: Vec<_> = (0..12345).map(|i| (i * 19 + i / 7) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let plane = Plane {
            file: 0,
            offset: 97,
            nbytes: 8192,
            row_bytes: 128,
        };
        let original = Resident::load(&open_file(&path).unwrap(), plane).unwrap();
        let peer = Resident::from_shared(original.file.try_clone().unwrap(), plane).unwrap();
        use std::os::unix::fs::MetadataExt;
        assert_eq!(
            original.file.metadata().unwrap().ino(),
            peer.file.metadata().unwrap().ino()
        );
        assert!(original.file.set_len(1).is_err());
        let value = 255u8;
        assert_eq!(
            unsafe { libc::pwrite(original.descriptor(), (&value as *const u8).cast(), 1, 97) },
            -1
        );
        let wrong = Plane {
            nbytes: plane.nbytes + BLOCK,
            ..plane
        };
        assert!(Resident::from_shared(original.file.try_clone().unwrap(), wrong).is_err());
        std::fs::remove_file(path).unwrap();
        drop(original);
        assert_eq!(peer.bytes(), &bytes[97..97 + 8192]);
    }

    #[test]
    fn resident_load_covers_parallel_chunks_and_rejects_truncated_planes() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-bulk-{}.bin", std::process::id()));
        let rows = LOAD_CHUNK * 5 / 80 + 1;
        let first = 123;
        let second = first + rows * 80 + 37;
        let bytes: Vec<_> = (0..second + rows * 10)
            .map(|i| (i * 13 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * 80,
                row_bytes: 80,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 10,
                row_bytes: 10,
            },
        ];
        let file = open_file(&path).unwrap();
        for plane in planes {
            let data = Resident::load(&file, plane).unwrap();
            let begin = plane.offset as usize;
            assert_eq!(data.bytes(), &bytes[begin..begin + plane.nbytes]);
        }
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len((first + LOAD_CHUNK + 17) as u64)
            .unwrap();
        assert!(
            Resident::load(&file, planes[0])
                .err()
                .unwrap()
                .to_string()
                .contains("requires")
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn warm_rows_avoid_disk_and_failed_misses_never_enter_the_cache() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-cache-{}.bin", std::process::id()));
        let rows = 128;
        let first = 4093;
        let second = first + rows * 80 + 7;
        let bytes: Vec<u8> = (0..second + rows * 10)
            .map(|i| (i * 13 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * 80,
                row_bytes: 80,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 10,
                row_bytes: 10,
            },
        ];
        let stats = Arc::new(Stats::default());
        let mut reader = Reader::open(&path, &planes, false, 65536, 32, stats.clone()).unwrap();
        assert!(stats.cache_bytes.load(Ordering::Relaxed) <= 65536);
        fn check(reader: &mut Reader, planes: &[Plane; 2], bytes: &[u8], ids: &[i64]) {
            let mut expected = Vec::new();
            for plane in planes {
                for &id in ids {
                    if id < 0 {
                        expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                    } else {
                        let start = plane.offset as usize + id as usize * plane.row_bytes;
                        expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                    }
                }
            }
            let mut output = vec![0xa5; ids.len() * 90];
            reader.gather(planes, ids, &mut output).unwrap();
            assert_eq!(output, expected);
        }
        check(&mut reader, &planes, &bytes, &[2, 9, 2, -1, 17]);
        assert_eq!(stats.misses.load(Ordering::Relaxed), 3);
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 3);
        let reads = stats.disk_reads.load(Ordering::Relaxed);
        assert!(reads > 0);
        check(&mut reader, &planes, &bytes, &[17, 9, -1, 2, 17]);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 3);
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads);
        assert!(reader.gather(&planes, &[128], &mut [0; 90]).is_err());
        assert!(reader.gather(&planes, &[-2], &mut [0; 90]).is_err());
        assert!(reader.gather(&planes, &[2; 33], &mut [0; 33 * 90]).is_err());
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        check(&mut reader, &planes, &bytes, &[9, 2]);
        assert!(reader.gather(&planes, &[20], &mut [0; 90]).is_err());
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 3);
        std::fs::write(&path, &bytes).unwrap();
        check(&mut reader, &planes, &bytes, &[20]);
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 4);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn disk_and_ram_gather_identical_rows_across_unaligned_planes() {
        let path = std::env::temp_dir().join(format!("helios-engram-{}.bin", std::process::id()));
        let rows = 4097;
        let first = 4093;
        let second = first + rows * 256 + 7;
        let bytes: Vec<_> = (0..second + rows * 8)
            .map(|i| (i * 13 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * 256,
                row_bytes: 256,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 8,
                row_bytes: 8,
            },
        ];
        let ids: Vec<_> = (0..8192)
            .map(|i| {
                if i % 19 == 0 {
                    -1
                } else {
                    (i * 101 % rows) as i64
                }
            })
            .collect();
        let mut expected = Vec::new();
        for plane in &planes {
            for id in &ids {
                if *id == -1 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let offset = plane.offset as usize + *id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[offset..offset + plane.row_bytes]);
                }
            }
        }
        for (resident, cache_bytes) in [(false, 0), (true, 0), (false, 3 << 20)] {
            let mut reader = Reader::open(
                &path,
                &planes,
                resident,
                cache_bytes,
                ids.len(),
                Arc::default(),
            )
            .unwrap();
            for _ in 0..3 {
                let mut actual = vec![0xA5; expected.len()];
                reader.gather(&planes, &ids, &mut actual).unwrap();
                assert_eq!(actual, expected);
            }
            assert!(
                reader
                    .gather(&planes, &[rows as i64], &mut [0; 264])
                    .is_err()
            );
        }
        let mut reader = Reader::open(&path, &planes, false, 0, ids.len(), Arc::default()).unwrap();
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(4096)
            .unwrap();
        assert!(reader.gather(&planes, &[100], &mut [0; 264]).is_err());
        std::fs::remove_file(&path).unwrap();
    }
    #[test]
    fn equal_offsets_in_separate_files_never_coalesce() {
        let root = std::env::temp_dir().join(format!("helios-engram-files-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: 4093,
                nbytes: 80 * 128,
                row_bytes: 80,
            },
            Plane {
                file: 1,
                offset: 4093,
                nbytes: 10 * 128,
                row_bytes: 10,
            },
        ];
        let mut files = Vec::new();
        for (i, plane) in planes.iter().enumerate() {
            let path = root.join(i.to_string());
            std::fs::write(
                &path,
                vec![i as u8 + 1; plane.offset as usize + plane.nbytes],
            )
            .unwrap();
            files.push(Arc::new(open_file(&path).unwrap()));
        }
        for (resident, cache) in [(false, 0), (false, 65536), (true, 0)] {
            let mut reader =
                Reader::from_files(&files, &planes, resident, cache, 16, Arc::default(), 1, false).unwrap();
            for _ in 0..3 {
                let mut output = vec![0xa5; 4 * 90];
                reader
                    .gather(&planes, &[17, 2, -1, 17], &mut output)
                    .unwrap();
                assert_eq!(&output[..80], &[1; 80]);
                assert_eq!(&output[160..240], &[0; 80]);
                assert_eq!(&output[320..340], &[2; 20]);
                assert_eq!(&output[340..350], &[0; 10]);
                assert_eq!(&output[350..360], &[2; 10]);
            }
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn parallel_resident_gather_matches_sequential_with_padding_rows() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-parallel-ram-{}.bin",
            std::process::id()
        ));
        let rows = 8192;
        let first = 123;
        let second = first + rows * 256 + 17;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 31 + i / 127) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * 256,
                row_bytes: 256,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 8,
                row_bytes: 8,
            },
        ];
        let ids: Vec<i64> = (0..PARALLEL_GATHER_MIN_ROWS * 3 + 77)
            .map(|i| {
                if i % 23 == 0 {
                    -1
                } else {
                    ((i * 197 + 13) % rows) as i64
                }
            })
            .collect();
        let mut expected = vec![0u8; ids.len() * 264];
        let file = open_file(&path).unwrap();
        let resident = planes.map(|plane| Arc::new(Resident::load(&file, plane).unwrap()));
        gather_resident_slice(
            resident[0].bytes(),
            256,
            &ids,
            &mut expected[..ids.len() * 256],
        );
        gather_resident_slice(
            resident[1].bytes(),
            8,
            &ids,
            &mut expected[ids.len() * 256..],
        );
        let mut reader = Reader::open(&path, &planes, true, 0, ids.len(), Arc::default()).unwrap();
        let mut actual = vec![0xA5u8; expected.len()];
        reader.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn parallel_cached_hit_gather_matches_disk_across_padding_and_duplicates() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-parallel-cache-{}.bin",
            std::process::id()
        ));
        let rows = 4096;
        let first = 4093;
        let second = first + rows * 256 + 11;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 17 + i / 131) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * 256,
                row_bytes: 256,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 8,
                row_bytes: 8,
            },
        ];
        // Exceed PARALLEL_GATHER_MIN_ROWS unique cached hits with duplicates and -1 padding.
        let ids: Vec<i64> = (0..PARALLEL_GATHER_MIN_ROWS * 2 + 113)
            .map(|i| {
                if i % 29 == 0 {
                    -1
                } else {
                    ((i * 37) % 3072) as i64
                }
            })
            .collect();
        let mut expected = Vec::with_capacity(ids.len() * 264);
        for plane in &planes {
            for &id in &ids {
                if id < 0 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let start = plane.offset as usize + id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                }
            }
        }
        let stats = Arc::new(Stats::default());
        let mut reader =
            Reader::open(&path, &planes, false, 64 << 20, ids.len(), stats.clone()).unwrap();
        // Warm cache on first pass so the follow-up gather exercises parallel copy_cached_hits.
        let mut warm = vec![0u8; expected.len()];
        reader.gather(&planes, &ids, &mut warm).unwrap();
        assert_eq!(warm, expected);
        let hits_before = stats.hits.load(Ordering::Relaxed);
        let mut actual = vec![0x5Au8; expected.len()];
        reader.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert!(
            stats.hits.load(Ordering::Relaxed) - hits_before >= PARALLEL_GATHER_MIN_ROWS as u64
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn parallel_unix_disk_workers_preserve_rows_and_propagate_truncation() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-unix-workers-{}.bin",
            std::process::id()
        ));
        // Space rows more than CHUNK (64 KiB) apart so reads cannot coalesce below DEPTH (128).
        let rows = 48000;
        let first = 4093;
        let second = first + rows * 256 + 7;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 19 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * 256,
                row_bytes: 256,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 8,
                row_bytes: 8,
            },
        ];
        // Stride 300 rows = 76.8 KiB (> 64 KiB CHUNK), producing 150+ distinct disk reads (> DEPTH).
        let ids: Vec<i64> = (0..160)
            .flat_map(|i| {
                let row = (i * 300) as i64;
                if i % 13 == 0 {
                    vec![-1, row, row]
                } else {
                    vec![row]
                }
            })
            .collect();
        let mut expected = Vec::with_capacity(ids.len() * 264);
        for plane in &planes {
            for &id in &ids {
                if id < 0 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let start = plane.offset as usize + id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                }
            }
        }
        let files = [Arc::new(open_file(&path).unwrap())];
        for workers in [1, 2, 4, 8] {
            let stats = Arc::new(Stats::default());
            let mut reader = Reader::from_files(
                &files,
                &planes,
                false,
                0,
                ids.len(),
                stats.clone(),
                workers,
                false,
            )
            .unwrap();
            let mut actual = vec![0xA5u8; expected.len()];
            reader.gather(&planes, &ids, &mut actual).unwrap();
            assert_eq!(actual, expected, "worker count {workers} corrupted rows");
            assert!(stats.disk_reads.load(Ordering::Relaxed) > DEPTH as u64);
        }
        assert!(Reader::from_files(&files, &planes, false, 0, ids.len(), Arc::default(), 3, false).is_err());
        let mut reader =
            Reader::from_files(&files, &planes, false, 0, ids.len(), Arc::default(), 4, false)
                .unwrap();
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(4096)
            .unwrap();
        assert!(reader.gather(&planes, &ids, &mut vec![0u8; expected.len()]).is_err());
        // A gather after the truncation error must return correct rows, exercising
        // slot reuse after the error drain.
        std::fs::write(&path, &bytes).unwrap();
        let mut recovered = vec![0xA5u8; expected.len()];
        reader.gather(&planes, &ids, &mut recovered).unwrap();
        assert_eq!(recovered, expected);
        reader.gather(&planes, &[], &mut []).unwrap();
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn unix_lane_fixed_files_and_mid_window_panic_drain_and_poison() {
        let root = std::env::temp_dir().join(format!(
            "helios-engram-unix-drain-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let paths: Vec<_> = (0..2).map(|i| root.join(format!("{i}.bin"))).collect();
        let data: Vec<Vec<u8>> = (0..2)
            .map(|file| {
                (0..64 * BLOCK)
                    .map(|i| ((i * 17 + file * 53) % 251) as u8)
                    .collect()
            })
            .collect();
        for (path, bytes) in paths.iter().zip(&data) {
            std::fs::write(path, bytes).unwrap();
        }
        let files: Vec<_> = paths
            .iter()
            .map(|p| Arc::new(open_file(p).unwrap()))
            .collect();
        let stats = Arc::new(Stats::default());
        let mut lane = UnixLane::new(8, &files).unwrap();
        let reads: Vec<Read> = (0..64)
            .map(|i| Read {
                file: i % 2,
                offset: (i * BLOCK) as u64,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: i..i + 1,
            })
            .collect();
        let fragments: Vec<Fragment> = (0..64)
            .map(|i| Fragment {
                file: i % 2,
                source: (i * BLOCK) as u64,
                destination: i * BLOCK,
                nbytes: BLOCK,
            })
            .collect();

        // First verify multi-file registered `types::Fixed` indices across > depth reads.
        let mut ok_out = vec![0u8; 64 * BLOCK];
        let output = UnixOutput {
            address: ok_out.as_mut_ptr() as usize,
            len: ok_out.len(),
        };
        lane.gather(&reads, &fragments, output, &stats).unwrap();
        for i in 0..64 {
            assert_eq!(
                &ok_out[i * BLOCK..(i + 1) * BLOCK],
                &data[i % 2][i * BLOCK..(i + 1) * BLOCK]
            );
        }
        assert_eq!(lane.in_flight, 0);
        assert_eq!(lane.free_slots.len(), 8);
        assert!(lane.broken.is_none());

        // Trigger a panic inside `output.copy` on the first completion while the
        // remaining 7 slots of the depth-8 window are still in flight in the kernel.
        let bad_output = UnixOutput {
            address: ok_out.as_mut_ptr() as usize,
            len: 0,
        };
        assert!(lane.gather(&reads, &fragments, bad_output, &stats).is_err());
        assert!(lane.broken.is_some());
        assert_eq!(lane.in_flight, 0);
        // A poisoned lane must refuse subsequent gathers instead of reusing slots.
        assert!(lane.gather(&reads, &fragments, output, &stats).is_err());

        // An unconsumed SQE left behind after a hard submit failure must not block
        // `drain_held` waiting for a completion the kernel never received.
        let entry = opcode::Nop::new().build().user_data(0);
        unsafe { lane.ring.submission().push(&entry) }.unwrap();
        lane.in_flight += 1;
        lane.drain_held();
        assert_eq!(lane.in_flight, 1);
        assert!(lane.gather(&reads, &fragments, output, &stats).is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn advisory_warm_populates_row_cache_and_swallows_disk_errors_without_poisoning() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-warm-{}.bin",
            std::process::id()
        ));
        let rows = 128;
        let first = 4093;
        let second = first + rows * 80 + 7;
        let bytes: Vec<u8> = (0..second + rows * 10)
            .map(|i| (i * 23 + i / 97) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * 80,
                row_bytes: 80,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 10,
                row_bytes: 10,
            },
        ];
        let stats = Arc::new(Stats::default());
        let mut reader = Reader::open(&path, &planes, false, 65536, 32, stats.clone()).unwrap();
        // Warm deduplicates, ignores out-of-range/negative sentinels, and loads misses into cache.
        let loaded = reader.warm(&planes, &[-1, 5, 19, 5, 999, 42]).unwrap();
        assert_eq!(loaded, 3);
        assert_eq!(stats.prefetch_rows_loaded.load(Ordering::Relaxed), 3);
        let reads_after_warm = stats.disk_reads.load(Ordering::Relaxed);
        assert!(reads_after_warm > 0);
        // Subsequent real gather hits 100% in RowCache with zero additional disk reads.
        let ids = [42, -1, 5, 19, 5];
        let mut expected = Vec::new();
        for plane in &planes {
            for &id in &ids {
                if id < 0 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let start = plane.offset as usize + id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                }
            }
        }
        let mut actual = vec![0x5Au8; expected.len()];
        reader.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_after_warm);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 3);
        // A truncated file fails warm and bumps prefetch_errors without dropping warmed rows.
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        assert!(reader.warm(&planes, &[77]).is_err());
        assert_eq!(stats.prefetch_errors.load(Ordering::Relaxed), 1);
        let mut still_warm = vec![0u8; expected.len()];
        reader.gather(&planes, &ids, &mut still_warm).unwrap();
        assert_eq!(still_warm, expected);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn advisory_warm_chunks_ids_exceeding_workspace_max_rows() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-warm-chunked-{}.bin",
            std::process::id()
        ));
        let rows = 64;
        let first = 4096;
        let second = first + rows * 80;
        let bytes: Vec<u8> = (0..second + rows * 10)
            .map(|i| (i * 29 + i / 61) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * 80,
                row_bytes: 80,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 10,
                row_bytes: 10,
            },
        ];
        let stats = Arc::new(Stats::default());
        // Workspace max_rows = 8, but warm receives 24 unique IDs (3 workspace chunks).
        let mut reader = Reader::open(&path, &planes, false, 128 << 10, 8, stats.clone()).unwrap();
        let ids: Vec<i64> = (0..24).collect();
        let loaded = reader.warm(&planes, &ids).unwrap();
        assert_eq!(loaded, 24);
        assert_eq!(stats.prefetch_rows_loaded.load(Ordering::Relaxed), 24);
        let reads_after_warm = stats.disk_reads.load(Ordering::Relaxed);
        for chunk in ids.chunks(8) {
            let mut output = vec![0u8; chunk.len() * 90];
            reader.gather(&planes, chunk, &mut output).unwrap();
        }
        // Every chunk after the first 8 rows must hit the cache with zero extra disk reads.
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_after_warm);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 24);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn lane_fanout_scales_workers_from_per_lane_depth() {
        assert_eq!(lane_fanout(0, 1), None);
        assert_eq!(lane_fanout(256, 1), None);
        assert_eq!(lane_fanout(64, 2), None);
        assert_eq!(lane_fanout(65, 2), Some((2, 33)));
        assert_eq!(lane_fanout(32, 4), None);
        assert_eq!(lane_fanout(33, 4), Some((2, 17)));
        assert_eq!(lane_fanout(65, 4), Some((3, 22)));
        assert_eq!(lane_fanout(128, 4), Some((4, 32)));
        assert_eq!(lane_fanout(16, 8), None);
        assert_eq!(lane_fanout(17, 8), Some((2, 9)));
        assert_eq!(lane_fanout(80, 8), Some((5, 16)));
        assert_eq!(lane_fanout(256, 8), Some((8, 32)));
    }

    #[test]
    #[cfg(unix)]
    fn unix_disk_reader_fans_out_when_reads_exceed_single_lane_depth_below_total_depth() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-qd-fanout-{}.bin",
            std::process::id()
        ));
        let rows = 28000;
        let first = 4096;
        let second = first + rows * 256;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 17 + i / 251) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * 256,
                row_bytes: 256,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 8,
                row_bytes: 8,
            },
        ];
        // Stride 300 rows = 76.8 KiB (> 64 KiB CHUNK). With resident scales, 80 IDs
        // produce 80 reads: above lane_depth = 32 (workers = 4) and 16 (workers = 8),
        // yet <= DEPTH (128).
        let ids: Vec<i64> = (0..80).map(|i| (i * 300) as i64).collect();
        let mut expected = Vec::with_capacity(ids.len() * 264);
        for plane in &planes {
            for &id in &ids {
                let start = plane.offset as usize + id as usize * plane.row_bytes;
                expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
            }
        }
        let files = [Arc::new(open_file(&path).unwrap())];
        for workers in [2, 4, 8] {
            let stats = Arc::new(Stats::default());
            let mut reader = Reader::from_files(
                &files,
                &planes,
                false,
                0,
                ids.len(),
                stats.clone(),
                workers,
                true,
            )
            .unwrap();
            let mut actual = vec![0xA5u8; expected.len()];
            reader.gather(&planes, &ids, &mut actual).unwrap();
            assert_eq!(actual, expected, "worker count {workers} corrupted rows");
            assert_eq!(stats.disk_reads.load(Ordering::Relaxed), 80);
            // Helper lanes must have executed reads (their slot_read table was populated).
            if let Data::Disk(disk) = &reader.data {
                let used_lanes = disk
                    .lanes
                    .iter()
                    .filter(|lane| lane.slot_read.iter().any(|&idx| idx > 0))
                    .count();
                let lane_depth = DEPTH / workers;
                let expected_lanes = 80usize.div_ceil(lane_depth).min(workers);
                assert_eq!(
                    used_lanes, expected_lanes,
                    "workers={workers} should fan out across {expected_lanes} lanes for 80 reads"
                );
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn sealed_resident_readonly_mapping_drops_write_capability_via_proc_reopen() {
        let file = unsealed_resident_file();
        {
            let writable = ResidentMapping::new(&file, BLOCK, true).unwrap();
            unsafe { std::ptr::write_bytes(writable.address as *mut u8, 0x5C, BLOCK) };
        }
        seal_resident(&file).unwrap();

        let ro = ResidentMapping::open_readonly_view(&file).unwrap();
        let flags = unsafe { libc::fcntl(ro.as_raw_fd(), libc::F_GETFL) };
        assert_eq!(flags & libc::O_ACCMODE, libc::O_RDONLY);

        let mapping = ResidentMapping::new(&file, BLOCK, false).unwrap();
        let slice = unsafe { std::slice::from_raw_parts(mapping.address as *const u8, BLOCK) };
        assert_eq!(slice, &[0x5C; BLOCK]);
        // Without VM_MAYWRITE, upgrading the mapping to PROT_WRITE fails with EACCES.
        let rc = unsafe {
            libc::mprotect(
                mapping.address as *mut libc::c_void,
                BLOCK,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        assert_eq!(rc, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EACCES)
        );
    }

    struct TempDirGuard(std::path::PathBuf);
    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let path = std::env::temp_dir().join(format!("{label}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn batch_ram_load_handles_unaligned_multichunk_tables_seals_and_gathers_exact_bytes() {
        let dir = TempDirGuard::new("helios-engram-batch-ram");
        let rows = LOAD_CHUNK * 3 / 128 + 19;
        let offsets = [123u64, 4093, 8195, 37];
        let scale_offsets = [517u64, 4111, 2001, 7999];
        let mut file_bytes = [Vec::new(), Vec::new(), Vec::new()];
        let mut tables = Vec::new();
        for t in 0..4 {
            let wf = t % 2;
            let sf = (t + 1) % 3;
            let w_off = file_bytes[wf].len() as u64 + offsets[t];
            let w_len = rows * 128;
            file_bytes[wf].resize(w_off as usize + w_len, 0);
            for i in 0..w_len {
                file_bytes[wf][w_off as usize + i] = ((i * 17 + t * 53 + i / 251) & 0xff) as u8;
            }
            let s_off = file_bytes[sf].len() as u64 + scale_offsets[t];
            let s_len = rows * 8;
            file_bytes[sf].resize(s_off as usize + s_len, 0);
            for i in 0..s_len {
                file_bytes[sf][s_off as usize + i] = ((i * 29 + t * 71 + i / 131) & 0xff) as u8;
            }
            tables.push((
                [
                    Plane { file: wf, offset: w_off, nbytes: w_len, row_bytes: 128 },
                    Plane { file: sf, offset: s_off, nbytes: s_len, row_bytes: 8 },
                ],
                0usize,
                0usize,
            ));
        }
        let files: Vec<Arc<File>> = file_bytes
            .iter()
            .enumerate()
            .map(|(i, bytes)| {
                let path = dir.0.join(format!("shard-{i}.bin"));
                std::fs::write(&path, bytes).unwrap();
                Arc::new(open_file(&path).unwrap())
            })
            .collect();
        let mut readers =
            Reader::from_files_many(&files, &tables, true, Arc::default(), 1, false).unwrap();
        let ids: Vec<i64> = (0..PARALLEL_GATHER_MIN_ROWS + 97)
            .map(|i| if i % 17 == 0 { -1 } else { ((i * 193 + 7) % rows) as i64 })
            .collect();
        let mut expected = vec![0u8; ids.len() * 136];
        let mut actual = vec![0xA5u8; ids.len() * 136];
        #[cfg(unix)]
        let fault_ids: Vec<i64> = (0..256).map(|i| ((i * 383 + 17) % rows) as i64).collect();
        #[cfg(unix)]
        let mut fault_expected = vec![0u8; fault_ids.len() * 136];
        #[cfg(unix)]
        let mut fault_actual = vec![0xA5u8; fault_ids.len() * 136];
        for (table_index, (reader, (planes, _, _))) in readers.iter_mut().zip(&tables).enumerate() {
            #[cfg(unix)]
            if let Data::Ram(pair) = &reader.data {
                for resident in pair {
                    let seals = unsafe { libc::fcntl(resident.descriptor(), libc::F_GET_SEALS) };
                    assert_eq!(seals & RESIDENT_SEALS, RESIDENT_SEALS);
                    let byte = 0u8;
                    assert_eq!(
                        unsafe {
                            libc::pwrite(resident.descriptor(), (&byte as *const u8).cast(), 1, 0)
                        },
                        -1
                    );
                }
            }
            #[cfg(unix)]
            {
                let mut f_base = 0usize;
                for plane in planes {
                    for (row, &id) in fault_ids.iter().enumerate() {
                        let start = plane.offset as usize + id as usize * plane.row_bytes;
                        fault_expected
                            [f_base + row * plane.row_bytes..f_base + (row + 1) * plane.row_bytes]
                            .copy_from_slice(&file_bytes[plane.file][start..start + plane.row_bytes]);
                    }
                    f_base += fault_ids.len() * plane.row_bytes;
                }
                // Prime single-thread gather code and fault `fault_actual` pages before measuring.
                reader.gather(planes, &[0], &mut fault_actual[..136]).unwrap();
                fault_actual.fill(0xA5);
                let mut before = unsafe { std::mem::zeroed::<libc::rusage>() };
                let mut after = unsafe { std::mem::zeroed::<libc::rusage>() };
                assert_eq!(unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut before) }, 0);
                reader.gather(planes, &fault_ids, &mut fault_actual).unwrap();
                assert_eq!(unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut after) }, 0);
                assert_eq!(
                    after.ru_minflt, before.ru_minflt,
                    "table {table_index} gather faulted resident pages"
                );
                assert_eq!(after.ru_majflt, before.ru_majflt);
                assert_eq!(
                    fault_actual, fault_expected,
                    "table {table_index} single-thread gather mismatch"
                );
            }
            expected.fill(0);
            let mut base = 0usize;
            for plane in planes {
                for (row, &id) in ids.iter().enumerate() {
                    if id >= 0 {
                        let start = plane.offset as usize + id as usize * plane.row_bytes;
                        expected[base + row * plane.row_bytes..base + (row + 1) * plane.row_bytes]
                            .copy_from_slice(&file_bytes[plane.file][start..start + plane.row_bytes]);
                    }
                }
                base += ids.len() * plane.row_bytes;
            }
            reader.gather(planes, &ids, &mut actual).unwrap();
            assert_eq!(actual, expected, "table {table_index} mismatch");
        }
        #[cfg(unix)]
        {
            assert_eq!(populate_chunk_bytes(200usize << 30, 16), POPULATE_CHUNK);
            assert_eq!(populate_chunk_bytes(4usize << 30, 16), 64 << 20);
            assert_eq!(populate_chunk_bytes(4096, 16), MIN_POPULATE_CHUNK);
            assert_eq!(populate_chunk_bytes(1usize << 30, 1), POPULATE_CHUNK);
            for total in [4096usize, 256 << 20, 4usize << 30, 200usize << 30] {
                let c = populate_chunk_bytes(total, 16);
                assert_eq!(c % POPULATE_SLICE_ALIGN, 0);
                assert_eq!(c % 65536, 0);
            }
        }
    }

    #[test]
    fn batch_disk_resident_scales_accounts_exact_bytes_and_gathers_after_scale_truncation() {
        let dir = TempDirGuard::new("helios-engram-batch-scales");
        let rows = LOAD_CHUNK / 8 + 31;
        let mut weights_bytes = Vec::new();
        let mut scales_bytes = Vec::new();
        let mut tables = Vec::new();
        let mut expected_scale_bytes = 0u64;
        for t in 0..2 {
            let w_off = weights_bytes.len() as u64 + 4093;
            let w_len = rows * 32;
            weights_bytes.resize(w_off as usize + w_len, 0);
            for i in 0..w_len {
                weights_bytes[w_off as usize + i] = ((i * 11 + t * 37) & 0xff) as u8;
            }
            let s_off = scales_bytes.len() as u64 + 137 + t as u64 * 17;
            let s_len = rows * 8;
            scales_bytes.resize(s_off as usize + s_len, 0);
            for i in 0..s_len {
                scales_bytes[s_off as usize + i] = ((i * 23 + t * 59) & 0xff) as u8;
            }
            let scale_plane = Plane { file: 1, offset: s_off, nbytes: s_len, row_bytes: 8 };
            expected_scale_bytes += scale_plane.resident_bytes().unwrap() as u64;
            let cache_bytes = if t % 2 == 0 { 0 } else { 65536 };
            tables.push((
                [
                    Plane { file: 0, offset: w_off, nbytes: w_len, row_bytes: 32 },
                    scale_plane,
                ],
                cache_bytes,
                16usize,
            ));
        }
        let w_path = dir.0.join("weights.bin");
        let s_path = dir.0.join("scales.bin");
        std::fs::write(&w_path, &weights_bytes).unwrap();
        std::fs::write(&s_path, &scales_bytes).unwrap();
        let files = [
            Arc::new(open_file(&w_path).unwrap()),
            Arc::new(open_file(&s_path).unwrap()),
        ];
        let stats = Arc::new(Stats::default());
        let mut readers =
            Reader::from_files_many(&files, &tables, false, stats.clone(), 2, true).unwrap();
        assert_eq!(stats.resident_scale_bytes.load(Ordering::Relaxed), expected_scale_bytes);
        // Truncate the scale file on disk to prove every table gathers scales from sealed RAM.
        OpenOptions::new().write(true).open(&s_path).unwrap().set_len(0).unwrap();
        let ids = [0i64, (rows - 1) as i64, -1, 17, (rows / 2) as i64, 17];
        for (reader, (planes, _, _)) in readers.iter_mut().zip(&tables) {
            let mut expected = Vec::with_capacity(ids.len() * 40);
            for (plane, src) in planes.iter().zip([&weights_bytes, &scales_bytes]) {
                for &id in &ids {
                    if id < 0 {
                        expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                    } else {
                        let start = plane.offset as usize + id as usize * plane.row_bytes;
                        expected.extend_from_slice(&src[start..start + plane.row_bytes]);
                    }
                }
            }
            for _ in 0..2 {
                let mut actual = vec![0x5Au8; expected.len()];
                reader.gather(planes, &ids, &mut actual).unwrap();
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn batch_ram_load_propagates_truncation_without_leaking_or_polluting_stats() {
        let dir = TempDirGuard::new("helios-engram-batch-err");
        let rows = LOAD_CHUNK * 2 / 64 + 7;
        let full_len = 123 + rows * 64;
        let full_bytes: Vec<u8> = (0..full_len).map(|i| ((i * 19 + i / 97) & 0xff) as u8).collect();
        let scale_len = 77 + rows * 8;
        let scale_bytes: Vec<u8> = (0..scale_len).map(|i| ((i * 31 + 3) & 0xff) as u8).collect();
        let paths: Vec<_> = (0..4)
            .map(|i| {
                let p = dir.0.join(format!("plane-{i}.bin"));
                std::fs::write(&p, &full_bytes).unwrap();
                p
            })
            .collect();
        let scale_path = dir.0.join("scales.bin");
        std::fs::write(&scale_path, &scale_bytes).unwrap();
        OpenOptions::new()
            .write(true)
            .open(&paths[2])
            .unwrap()
            .set_len((123 + LOAD_CHUNK + 17) as u64)
            .unwrap();
        let mut files: Vec<Arc<File>> = paths.iter().map(|p| Arc::new(open_file(p).unwrap())).collect();
        files.push(Arc::new(open_file(&scale_path).unwrap()));
        let tables: Vec<_> = (0..4)
            .map(|i| {
                (
                    [
                        Plane { file: i, offset: 123, nbytes: rows * 64, row_bytes: 64 },
                        Plane { file: 4, offset: 77, nbytes: rows * 8, row_bytes: 8 },
                    ],
                    0usize,
                    0usize,
                )
            })
            .collect();
        let err = match Reader::from_files_many(&files, &tables, true, Arc::default(), 1, false) {
            Ok(_) => panic!("truncated batch plane must fail"),
            Err(error) => error,
        };
        assert!(err.to_string().contains("requires"));

        // Verify resident_scales failure leaves stats.resident_scale_bytes at 0.
        OpenOptions::new().write(true).open(&scale_path).unwrap().set_len(4096).unwrap();
        let stats = Arc::new(Stats::default());
        let scale_err = match Reader::from_files_many(&files, &tables, false, stats.clone(), 2, true) {
            Ok(_) => panic!("truncated batch scale plane must fail"),
            Err(error) => error,
        };
        assert!(scale_err.to_string().contains("requires"));
        assert_eq!(stats.resident_scale_bytes.load(Ordering::Relaxed), 0);

        // Restoring the truncated files allows subsequent batch loading to succeed.
        std::fs::write(&paths[2], &full_bytes).unwrap();
        std::fs::write(&scale_path, &scale_bytes).unwrap();
        let readers = Reader::from_files_many(&files, &tables, true, Arc::default(), 1, false).unwrap();
        assert_eq!(readers.len(), 4);
    }

    #[cfg(unix)]
    fn baseline_load_serial_plane(file: &File, plane: Plane) -> Result<Resident> {
        let skip = (plane.offset % BLOCK as u64) as usize;
        let required = skip
            .checked_add(plane.nbytes)
            .ok_or("resident Engram plane exceeds host range")?;
        let extent = plane.resident_bytes()?;
        let descriptor = unsafe {
            libc::memfd_create(
                c"flare-embedding-table-baseline".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        if descriptor < 0 {
            return Err(format!("memfd_create: {}", std::io::Error::last_os_error()).into());
        }
        let backing = unsafe { File::from_raw_fd(descriptor) };
        backing.set_len(extent as u64).map_err(|e| format!("set_len: {e}"))?;
        let storage = ResidentMapping::map_unpopulated(&backing, extent, true)?;
        let address = storage.address;
        let offset = plane.offset - skip as u64;
        const BASELINE_LOAD_READERS: usize = 4;
        std::thread::scope(|scope| -> Result<()> {
            let mut workers = Vec::new();
            for reader in 0..BASELINE_LOAD_READERS.min(extent.div_ceil(LOAD_CHUNK)) {
                workers.push(
                    std::thread::Builder::new()
                        .name(format!("baseline-loader-{reader}"))
                        .spawn_scoped(scope, move || -> Result<()> {
                            for begin in (reader * LOAD_CHUNK..extent)
                                .step_by(BASELINE_LOAD_READERS * LOAD_CHUNK)
                            {
                                let nbytes = LOAD_CHUNK.min(extent - begin);
                                let source = offset + begin as u64;
                                let count = unsafe {
                                    crate::os::read_at_raw(
                                        file,
                                        (address + begin) as *mut u8,
                                        nbytes,
                                        source,
                                    )
                                }
                                .map_err(|e| format!("read: {e}"))?;
                                let needed = nbytes.min(required - begin);
                                if count < needed {
                                    return Err("short read".into());
                                }
                            }
                            Ok(())
                        })
                        .map_err(|e| format!("spawn: {e}"))?,
                );
            }
            for worker in workers {
                worker.join().map_err(|_| "panic")??;
            }
            Ok(())
        })?;
        drop(storage);
        seal_resident(&backing)?;
        Ok(Resident {
            storage: ResidentMapping::new(&backing, extent, false)?,
            file: backing,
            skip,
            nbytes: plane.nbytes,
        })
    }

    #[cfg(unix)]
    fn baseline_load_segments_serial(plane: Plane, segments: &[(&File, u64, usize)]) -> Result<Resident> {
        let extent = plane.resident_bytes()?;
        let descriptor = unsafe {
            libc::memfd_create(
                c"flare-embedding-seg-baseline".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        if descriptor < 0 {
            return Err(format!("memfd_create: {}", std::io::Error::last_os_error()).into());
        }
        let backing = unsafe { File::from_raw_fd(descriptor) };
        backing.set_len(extent as u64).map_err(|e| format!("set_len: {e}"))?;
        let storage = ResidentMapping::map_unpopulated(&backing, extent, true)?;
        let address = storage.address;
        let mut destination = 0usize;
        for &(file, offset, nbytes) in segments {
            let mut copied = 0usize;
            while copied < nbytes {
                let count = (nbytes - copied).min(LOAD_CHUNK);
                let read = unsafe {
                    crate::os::read_at_raw(
                        file,
                        (address + destination + copied) as *mut u8,
                        count,
                        offset + copied as u64,
                    )
                }
                .map_err(|e| format!("read: {e}"))?;
                if read == 0 {
                    return Err("unexpected EOF".into());
                }
                copied += read;
            }
            destination += nbytes;
        }
        drop(storage);
        seal_resident(&backing)?;
        Ok(Resident {
            storage: ResidentMapping::new(&backing, extent, false)?,
            file: backing,
            skip: 0,
            nbytes: plane.nbytes,
        })
    }

    #[test]
    #[cfg(unix)]
    #[ignore = "component Engram RAM load benchmark"]
    fn benchmark_resident_engram_batch_load() {
        use std::io::Write;
        fn summarize(label: &str, total_bytes: usize, base: &[f64], treat: &[f64]) {
            let mut b_sorted = base.to_vec();
            let mut t_sorted = treat.to_vec();
            b_sorted.sort_by(f64::total_cmp);
            t_sorted.sort_by(f64::total_cmp);
            let b_med = b_sorted[b_sorted.len() / 2];
            let t_med = t_sorted[t_sorted.len() / 2];
            let gib = total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            println!(
                "{label}: size={gib:.3} GiB | baseline med={b_med:.2} ms [{:.2}..{:.2}] ({:.2} GiB/s) | treatment med={t_med:.2} ms [{:.2}..{:.2}] ({:.2} GiB/s) | speedup={:.2}x",
                b_sorted[0],
                b_sorted[b_sorted.len() - 1],
                gib / (b_med / 1000.0),
                t_sorted[0],
                t_sorted[t_sorted.len() - 1],
                gib / (t_med / 1000.0),
                b_med / t_med,
            );
        }

        let dir = TempDirGuard::new("helios-engram-bench");
        let workers = max_load_workers();
        println!("benchmark_resident_engram_batch_load: bounded_workers={workers}");

        // Arm 1: 8 tables x (512 MiB weights + 16 MiB scales) = 4.125 GiB across 4 O_DIRECT files.
        let num_tables = 8usize;
        let w_bytes = 512usize << 20;
        let s_bytes = 16usize << 20;
        let w_row = 256usize;
        let s_row = 8usize;
        let mut pattern = vec![0u8; LOAD_CHUNK];
        for (i, b) in pattern.iter_mut().enumerate() {
            *b = ((i * 17 + i / 257) & 0xff) as u8;
        }
        let per_file = 2 * (w_bytes + s_bytes);
        let mut direct_files = Vec::new();
        for f in 0..4 {
            let path = dir.0.join(format!("direct-{f}.bin"));
            let mut out = File::create(&path).unwrap();
            let mut rem = per_file;
            while rem > 0 {
                let n = rem.min(pattern.len());
                out.write_all(&pattern[..n]).unwrap();
                rem -= n;
            }
            out.sync_all().unwrap();
            drop(out);
            direct_files.push(open_file(&path).unwrap());
        }
        let mut direct_requests = Vec::with_capacity(num_tables * 2);
        for t in 0..num_tables {
            let f = t / 2;
            let base = (t % 2) * (w_bytes + s_bytes);
            direct_requests.push((
                &direct_files[f],
                Plane { file: f, offset: base as u64, nbytes: w_bytes, row_bytes: w_row },
            ));
            direct_requests.push((
                &direct_files[f],
                Plane {
                    file: f,
                    offset: (base + w_bytes) as u64,
                    nbytes: s_bytes,
                    row_bytes: s_row,
                },
            ));
        }
        let arm1_bytes = num_tables * (w_bytes + s_bytes);
        let mut arm1_base = Vec::new();
        let mut arm1_treat = Vec::new();
        for trial in 0..=5 {
            let t0 = Instant::now();
            let base_res: Vec<Resident> = direct_requests
                .iter()
                .map(|&(file, plane)| baseline_load_serial_plane(file, plane).unwrap())
                .collect();
            let b_ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(base_res[0].bytes()[..4096], pattern[..4096]);
            drop(base_res);

            let t1 = Instant::now();
            let treat_res = Resident::load_many(&direct_requests).unwrap();
            let t_ms = t1.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(treat_res[0].bytes()[..4096], pattern[..4096]);
            drop(treat_res);

            if trial > 0 {
                arm1_base.push(b_ms);
                arm1_treat.push(t_ms);
            }
        }
        summarize("Arm1 O_DIRECT 8-table 16-plane load+populate", arm1_bytes, &arm1_base, &arm1_treat);
        drop(direct_requests);
        drop(direct_files);

        // Arm 2: Single 4 GiB sealed memfd read-only mmap + MADV_POPULATE_READ.
        let pop_bytes = 4usize << 30;
        let pop_plane = Plane { file: 0, offset: 0, nbytes: pop_bytes, row_bytes: 256 };
        let pop_fd = unsafe {
            libc::memfd_create(
                c"flare-bench-populate".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        assert!(pop_fd >= 0);
        let pop_file = unsafe { File::from_raw_fd(pop_fd) };
        pop_file.set_len(pop_bytes as u64).unwrap();
        {
            let writable = ResidentMapping::map_unpopulated(&pop_file, pop_bytes, true).unwrap();
            for off in (0..pop_bytes).step_by(4096) {
                unsafe {
                    ((writable.address + off) as *mut u8).write_volatile((off >> 12) as u8);
                }
            }
        }
        seal_resident(&pop_file).unwrap();
        let mut arm2_base = Vec::new();
        let mut arm2_treat = Vec::new();
        for trial in 0..=5 {
            let t0 = Instant::now();
            let base_map = ResidentMapping::new(&pop_file, pop_bytes, false).unwrap();
            let b_ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(unsafe { *(base_map.address as *const u8) }, 0);
            drop(base_map);

            let t1 = Instant::now();
            let treat_res = Resident::from_shared(pop_file.try_clone().unwrap(), pop_plane).unwrap();
            let t_ms = t1.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(treat_res.bytes()[0], 0);
            drop(treat_res);

            if trial > 0 {
                arm2_base.push(b_ms);
                arm2_treat.push(t_ms);
            }
        }
        summarize("Arm2 Sealed 4 GiB memfd MADV_POPULATE_READ", pop_bytes, &arm2_base, &arm2_treat);
        drop(pop_file);

        // Arm 3: 8 tables x (256 MiB weights + 8 MiB scales) = 2.0625 GiB buffered segments.
        let seg_w = 256usize << 20;
        let seg_s = 8usize << 20;
        let seg_path = dir.0.join("segments-src.bin");
        {
            let mut out = File::create(&seg_path).unwrap();
            let mut rem = seg_w + seg_s;
            while rem > 0 {
                let n = rem.min(pattern.len());
                out.write_all(&pattern[..n]).unwrap();
                rem -= n;
            }
            out.sync_all().unwrap();
        }
        let seg_files: Vec<File> = (0..num_tables)
            .map(|_| File::open(&seg_path).unwrap())
            .collect();
        let mut seg_requests = Vec::with_capacity(num_tables * 2);
        for file in &seg_files {
            seg_requests.push((
                Plane { file: 0, offset: 0, nbytes: seg_w, row_bytes: w_row },
                vec![
                    (file, 0u64, seg_w / 2),
                    (file, (seg_w / 2) as u64, seg_w / 2),
                ],
            ));
            seg_requests.push((
                Plane { file: 0, offset: 0, nbytes: seg_s, row_bytes: s_row },
                vec![(file, seg_w as u64, seg_s)],
            ));
        }
        let arm3_bytes = num_tables * (seg_w + seg_s);
        let mut arm3_base = Vec::new();
        let mut arm3_treat = Vec::new();
        for trial in 0..=5 {
            let t0 = Instant::now();
            let base_res: Vec<Resident> = seg_requests
                .iter()
                .map(|(plane, segs)| baseline_load_segments_serial(*plane, segs).unwrap())
                .collect();
            let b_ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(base_res[0].bytes()[..4096], pattern[..4096]);
            drop(base_res);

            let t1 = Instant::now();
            let treat_res = Resident::load_segments_many(&seg_requests).unwrap();
            let t_ms = t1.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(treat_res[0].bytes()[..4096], pattern[..4096]);
            drop(treat_res);

            if trial > 0 {
                arm3_base.push(b_ms);
                arm3_treat.push(t_ms);
            }
        }
        summarize("Arm3 Page-cache-hot buffered 8-table 16-plane segment load+populate", arm3_bytes, &arm3_base, &arm3_treat);
    }
}
