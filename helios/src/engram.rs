/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Host- or graph-produced n-gram requests and asynchronous compact-row delivery.

mod cache;
#[cfg(unix)]
mod prepared;
mod reader;
use crate::{
    Error, Result,
    cuda::{Event, PinnedHost, Stream},
    execution::{ExecutionManifest, GraphKind, Upload},
};
#[cfg(unix)]
pub use prepared::{PlaneSource, PreparedTables, SourceSegment, TableSource};
pub(crate) use reader::Plane;
#[cfg(feature = "server")]
use std::fmt::Write;
use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[derive(Default)]
pub(crate) struct Stats {
    gathers: AtomicU64,
    gather_ns: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    resident_rows: AtomicU64,
    capacity_rows: AtomicU64,
    cache_bytes: AtomicU64,
    resident_scale_bytes: AtomicU64,
    disk_reads: AtomicU64,
    disk_bytes: AtomicU64,
    disk_plan_ns: AtomicU64,
    disk_submit_ns: AtomicU64,
    disk_wait_ns: AtomicU64,
    disk_complete_ns: AtomicU64,
    prefetch_rows_loaded: AtomicU64,
    prefetch_errors: AtomicU64,
}

impl Stats {
    #[cfg(feature = "server")]
    pub(crate) fn render(&self, text: &mut String) {
        for (name, kind, help, counter) in [
            (
                "gathers_total",
                "counter",
                "Embedding row gathers, excluding the wait for GPU-produced IDs.",
                &self.gathers,
            ),
            (
                "gather_nanoseconds_total",
                "counter",
                "Wall time inside embedding row gathers.",
                &self.gather_ns,
            ),
            (
                "row_cache_hits_total",
                "counter",
                "Cached row hits; duplicate IDs within one gather count once.",
                &self.hits,
            ),
            (
                "row_cache_misses_total",
                "counter",
                "Cached row misses; duplicate IDs within one gather count once.",
                &self.misses,
            ),
            (
                "row_cache_evictions_total",
                "counter",
                "Resident rows replaced by other row IDs.",
                &self.evictions,
            ),
            (
                "row_cache_resident_rows",
                "gauge",
                "Rows held in the embedding row cache.",
                &self.resident_rows,
            ),
            (
                "row_cache_capacity_rows",
                "gauge",
                "Maximum rows held in the embedding row cache.",
                &self.capacity_rows,
            ),
            (
                "row_cache_bytes",
                "gauge",
                "Allocated embedding row payload, usage counters, index and bounded miss workspace bytes.",
                &self.cache_bytes,
            ),
            (
                "resident_scale_bytes",
                "gauge",
                "Resident scale-plane allocation bytes for disk-backed embedding tables, separate from the row cache.",
                &self.resident_scale_bytes,
            ),
            (
                "disk_reads_total",
                "counter",
                "Direct-I/O embedding read requests queued.",
                &self.disk_reads,
            ),
            (
                "disk_bytes_total",
                "counter",
                "Bytes requested by direct-I/O embedding reads.",
                &self.disk_bytes,
            ),
            (
                "disk_plan_nanoseconds_total",
                "counter",
                "Wall time building, sorting and coalescing disk row reads.",
                &self.disk_plan_ns,
            ),
            (
                "disk_submit_nanoseconds_total",
                "counter",
                "Cumulative worker wall time preparing and issuing disk read batches; Linux kernel submission is included in wait time.",
                &self.disk_submit_ns,
            ),
            (
                "disk_wait_nanoseconds_total",
                "counter",
                "Cumulative worker wall time in disk completion waits, including Linux io_uring submission.",
                &self.disk_wait_ns,
            ),
            (
                "disk_complete_nanoseconds_total",
                "counter",
                "Cumulative worker wall time processing disk completions and copying rows, excluding completion waits.",
                &self.disk_complete_ns,
            ),
            (
                "prefetch_rows_loaded_total",
                "counter",
                "Row-cache misses loaded from disk by advisory warming before a real gather requested them.",
                &self.prefetch_rows_loaded,
            ),
            (
                "prefetch_errors_total",
                "counter",
                "Disk errors ignored by advisory warming; real gathers still report storage failures.",
                &self.prefetch_errors,
            ),
        ] {
            let _ = writeln!(
                text,
                "# HELP flare_engram_{name} {help}\n# TYPE flare_engram_{name} {kind}\nflare_engram_{name} {}",
                counter.load(Ordering::Relaxed)
            );
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Storage {
    #[default]
    Disk,
    Ram,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Table {
    pub(crate) planes: [Plane; 2],
    pub(crate) heads: usize,
    pub(crate) weights: String,
    pub(crate) scales: String,
    pub(crate) hashes: String,
    pub(crate) event: String,
    pub(crate) request: Option<String>,
    pub(crate) prefetch: Option<(String, usize)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Index {
    pub(crate) tables: Vec<Table>,
}

impl Table {
    fn staging_payload_bytes(&self, max_tokens: usize) -> Result<usize> {
        self.planes.iter().try_fold(0usize, |total, plane| total.checked_add(plane.row_bytes))
            .and_then(|bytes| bytes.checked_mul(self.heads))
            .and_then(|bytes| bytes.checked_mul(max_tokens))
            .ok_or_else(|| "embedding staging exceeds host range".into())
    }
}

pub(crate) fn staging_bytes(index: &Index, max_tokens: usize) -> Result<u64> {
    index.tables.iter().try_fold(0u64, |total, table| {
        let payload = table.staging_payload_bytes(max_tokens)? as u64;
        payload.checked_add(4).and_then(|bytes| bytes.checked_mul(STAGING_FRAMES as u64))
            .and_then(|bytes| total.checked_add(bytes))
            .ok_or_else(|| "embedding staging exceeds the memory budget".into())
    })
}

pub(crate) fn prefetch_queue_bytes(index: &Index) -> Result<u64> {
    index.tables.iter().try_fold(0u64, |total, table| {
        let queue = table
            .prefetch
            .as_ref()
            .map_or(0u64, |&(_, cap)| cap as u64)
            .checked_mul(std::mem::size_of::<i64>() as u64)
            .ok_or("embedding prefetch queue exceeds the memory budget")?;
        total
            .checked_add(queue)
            .ok_or_else(|| "embedding prefetch queue exceeds the memory budget".into())
    })
}

struct Staging {
    data: PinnedHost,
    ready: PinnedHost,
    error: Mutex<Option<Error>>,
}
impl Staging {
    fn signal(&self, generation: u32) {
        unsafe { &*(self.ready.address() as *const AtomicU32) }
            .store(generation, Ordering::Release);
    }
}
#[derive(Clone, Copy)]
struct AdvisoryMailbox {
    address: usize,
    count: usize,
    flag: usize,
    max_rows: usize,
}

impl AdvisoryMailbox {
    /// Snapshot advisory row IDs published for `sequence` into `out`.
    ///
    /// Safety relies on the reader-thread serialization: this copy completes before
    /// `buffers.signal(job.generation)` releases the consuming graph, and every participating
    /// rank must retire that graph before the next submission can launch the producer and
    /// overwrite the mapped-host mailbox. The mailbox is not separately registered in
    /// `State::prepare`/`finish`; `CachedReader::warm` clamps every copied ID against plane
    /// bounds and drops negatives.
    fn snapshot(self, sequence: u64, out: &mut Vec<i64>) {
        out.clear();
        let ready = unsafe { &*(self.flag as *const AtomicU64) };
        if ready.load(Ordering::Acquire) != sequence {
            return;
        }
        let raw_count = unsafe { std::ptr::read_volatile(self.count as *const i64) };
        if raw_count <= 0 {
            return;
        }
        let count = (raw_count as usize).min(self.max_rows);
        let slice = unsafe { std::slice::from_raw_parts(self.address as *const i64, count) };
        out.extend_from_slice(slice);
    }
}

enum Requests {
    Host(Vec<i64>),
    Device {
        address: usize,
        flag: usize,
        sequence: u64,
        rows: usize,
        advisory: Option<AdvisoryMailbox>,
    },
}
impl Requests {
    fn rows(&self) -> usize {
        match self {
            Self::Host(ids) => ids.len(),
            Self::Device { rows, .. } => *rows,
        }
    }
    fn is_ready(&self, cancelled: &AtomicBool) -> bool {
        if cancelled.load(Ordering::Acquire) {
            return true;
        }
        match self {
            Self::Host(_) => true,
            Self::Device { flag, sequence, .. } => {
                let ready = unsafe { &*(*flag as *const AtomicU64) };
                ready.load(Ordering::Acquire) == *sequence
            }
        }
    }
    fn read(self, cancelled: &AtomicBool) -> Result<Vec<i64>> {
        match self {
            Self::Host(ids) => Ok(ids),
            Self::Device {
                address,
                flag,
                sequence,
                rows,
                ..
            } => {
                let ready = unsafe { &*(flag as *const AtomicU64) };
                while ready.load(Ordering::Acquire) != sequence {
                    if cancelled.load(Ordering::Acquire) {
                        return Err("n-gram request cancelled".into());
                    }
                    std::hint::spin_loop();
                }
                Ok(unsafe { std::slice::from_raw_parts(address as *const i64, rows) }.to_vec())
            }
        }
    }
}
const STAGING_FRAMES: usize = 2;
/// Rows warmed per advisory disk micro-batch before re-checking for a ready real gather.
const WARM_BATCH_ROWS: usize = 1024;

#[derive(Debug, PartialEq, Eq)]
enum ReaderAction {
    Gather,
    Warm,
    WaitReady,
    BlockRecv,
    Exit,
}

fn next_reader_action(
    held: &mut Option<Job>,
    receiver: &mpsc::Receiver<Job>,
    has_warm_work: bool,
    cancelled: &AtomicBool,
) -> ReaderAction {
    if held.is_none() {
        match receiver.try_recv() {
            Ok(job) => *held = Some(job),
            Err(mpsc::TryRecvError::Disconnected) => return ReaderAction::Exit,
            Err(mpsc::TryRecvError::Empty) => {}
        }
    }
    if held
        .as_ref()
        .is_some_and(|job| job.requests.is_ready(cancelled))
    {
        return ReaderAction::Gather;
    }
    if has_warm_work && !cancelled.load(Ordering::Acquire) {
        return ReaderAction::Warm;
    }
    if held.is_some() {
        ReaderAction::WaitReady
    } else {
        ReaderAction::BlockRecv
    }
}

/// Maximum time a later table (`ordinal > 0`) on the same backing storage device
/// yields demand disk I/O to table `0` before proceeding unconditionally.
const EARLY_IO_YIELD_MAX: Duration = Duration::from_millis(3);

#[derive(Default)]
struct PriorityState {
    resolved_sequence: u64,
    active_disk: usize,
    #[cfg(test)]
    waiters: usize,
}

/// Per-group priority gate ordering demand disk gathers between table `0` and
/// later tables sharing its backing storage device.
#[derive(Default)]
struct EarliestTableGate {
    state: Mutex<PriorityState>,
    cv: Condvar,
}

impl EarliestTableGate {
    fn finish_without_disk(&self, sequence: u64) {
        let mut state = self.state.lock().unwrap();
        if sequence > state.resolved_sequence {
            state.resolved_sequence = sequence;
        }
        self.cv.notify_all();
    }

    fn enter_disk(self: &Arc<Self>, sequence: u64) -> EarliestDiskGuard {
        let mut state = self.state.lock().unwrap();
        state.active_disk += 1;
        EarliestDiskGuard {
            gate: self.clone(),
            sequence,
        }
    }

    fn wait_for_earliest(&self, sequence: u64) {
        let deadline = Instant::now() + EARLY_IO_YIELD_MAX;
        let mut state = self.state.lock().unwrap();
        while state.resolved_sequence < sequence || state.active_disk > 0 {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return;
            };
            #[cfg(test)]
            {
                state.waiters += 1;
                self.cv.notify_all();
            }
            let (mut next, timeout) = self.cv.wait_timeout(state, remaining).unwrap();
            #[cfg(test)]
            {
                next.waiters -= 1;
                self.cv.notify_all();
            }
            state = next;
            if timeout.timed_out() {
                return;
            }
        }
    }

    #[cfg(test)]
    fn wait_until_waiters(&self, target: usize) {
        let mut state = self.state.lock().unwrap();
        while state.waiters < target {
            state = self.cv.wait(state).unwrap();
        }
    }
}

struct EarliestDiskGuard {
    gate: Arc<EarliestTableGate>,
    sequence: u64,
}

impl Drop for EarliestDiskGuard {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock().unwrap();
        state.active_disk = state.active_disk.saturating_sub(1);
        if self.sequence > state.resolved_sequence {
            state.resolved_sequence = self.sequence;
        }
        self.gate.cv.notify_all();
    }
}

fn table_device_ids(files: &[Arc<std::fs::File>], table: &Table) -> Vec<u64> {
    let mut ids = Vec::with_capacity(table.planes.len());
    for plane in &table.planes {
        #[cfg(unix)]
        let id = {
            use std::os::unix::fs::MetadataExt;
            files
                .get(plane.file)
                .and_then(|file| file.metadata().ok())
                .map_or(plane.file as u64, |meta| meta.dev())
        };
        #[cfg(not(unix))]
        let id = plane.file as u64;
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids
}

fn table_shares_storage_device(
    files: &[Arc<std::fs::File>],
    earliest: &Table,
    later: &Table,
) -> bool {
    let earliest_devs = table_device_ids(files, earliest);
    let later_devs = table_device_ids(files, later);
    later_devs.iter().any(|dev| earliest_devs.contains(dev))
}

struct Job {
    frame: usize,
    sequence: u64,
    generation: u32,
    requests: Requests,
}
#[derive(Clone, Copy, Default)]
struct State {
    sequence: u64,
    generation: u32,
    rows: usize,
    submitted: usize,
    completed: usize,
}
impl State {
    fn prepare(&mut self, rank: usize, sequence: u64, rows: usize, ranks: usize) -> Result<bool> {
        if sequence == 0 || rank >= ranks {
            return Err("invalid Engram submission identity".into());
        }
        let fresh = self.sequence != sequence;
        if fresh {
            if self.sequence > sequence
                || (self.sequence != 0 && self.completed != (1 << ranks) - 1)
            {
                return Err("Engram staging reused before all ranks completed".into());
            }
            *self = Self {
                sequence,
                generation: self.generation.wrapping_add(1),
                rows,
                submitted: 0,
                completed: 0,
            };
        }
        if self.rows != rows {
            return Err("ranks submitted different Engram row counts".into());
        }
        if self.submitted & (1 << rank) != 0 {
            return Err("rank submitted Engram generation twice".into());
        }
        self.submitted |= 1 << rank;
        Ok(fresh)
    }

    fn finish(&mut self, rank: usize, sequence: u64) -> Result<()> {
        if self.sequence != sequence || self.submitted & (1 << rank) == 0 {
            return Err("Engram completion does not match its submission".into());
        }
        if self.completed & (1 << rank) != 0 {
            return Err("rank completed Engram generation twice".into());
        }
        self.completed |= 1 << rank;
        Ok(())
    }
}

struct Layer {
    staging: Arc<[Staging; STAGING_FRAMES]>,
    sender: Option<mpsc::SyncSender<Job>>,
    worker: Option<JoinHandle<()>>,
    state: Mutex<[State; STAGING_FRAMES]>,
    cancelled: Arc<AtomicBool>,
}
impl Drop for Layer {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        self.sender.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

pub(crate) struct Shared {
    pub index: Arc<Index>,
    layers: Vec<Layer>,
    ranks: usize,
    max_tokens: usize,
    stats: Arc<Stats>,
}
impl Shared {
    #[cfg(test)]
    pub(crate) fn layout_fixture(index: Index, ranks: usize) -> Arc<Self> {
        Arc::new(Self {
            index: Arc::new(index),
            layers: Vec::new(),
            ranks,
            max_tokens: 4096,
            stats: Arc::new(Stats::default()),
        })
    }

    pub fn new(
        index: Index,
        files: &[Arc<std::fs::File>],
        ranks: usize,
        max_tokens: usize,
        context: usize,
        device: i32,
        storage: Storage,
        cache_bytes: u64,
        workers: usize,
        resident_scales: bool,
        prefetch: bool,
    ) -> Result<Arc<Self>> {
        if storage == Storage::Ram && cache_bytes != 0 {
            return Err("embedding row cache requires disk table storage".into());
        }
        let index = Arc::new(index);
        let stats = Arc::new(Stats::default());
        let table_bytes: u128 = index
            .tables
            .iter()
            .flat_map(|table| &table.planes)
            .map(|plane| plane.nbytes as u128)
            .sum();
        let readers = index
            .tables
            .iter()
            .map(|table| {
                let bytes: u128 = table.planes.iter().map(|plane| plane.nbytes as u128).sum();
                let budget = usize::try_from(cache_bytes as u128 * bytes / table_bytes)
                    .map_err(|_| "embedding row cache exceeds host address range")?;
                let rows = max_tokens
                    .checked_mul(table.heads)
                    .ok_or("embedding row capacity exceeds host range")?;
                reader::Reader::from_files(
                    files,
                    &table.planes,
                    storage == Storage::Ram,
                    budget,
                    rows,
                    stats.clone(),
                    workers,
                    resident_scales,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let shared_later_mask: Vec<bool> = if storage == Storage::Disk && index.tables.len() > 1 {
            let earliest = &index.tables[0];
            index
                .tables
                .iter()
                .enumerate()
                .map(|(ordinal, table)| {
                    ordinal > 0 && table_shares_storage_device(files, earliest, table)
                })
                .collect()
        } else {
            vec![false; index.tables.len()]
        };
        Self::with_readers_and_priority(
            index,
            readers,
            ranks,
            max_tokens,
            context,
            device,
            stats,
            prefetch,
            &shared_later_mask,
        )
    }

    fn with_readers(
        index: Arc<Index>,
        readers: Vec<reader::Reader>,
        ranks: usize,
        max_tokens: usize,
        context: usize,
        device: i32,
        stats: Arc<Stats>,
        prefetch: bool,
    ) -> Result<Arc<Self>> {
        let mask = vec![false; index.tables.len()];
        Self::with_readers_and_priority(
            index,
            readers,
            ranks,
            max_tokens,
            context,
            device,
            stats,
            prefetch,
            &mask,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_readers_and_priority(
        index: Arc<Index>,
        readers: Vec<reader::Reader>,
        ranks: usize,
        max_tokens: usize,
        context: usize,
        device: i32,
        stats: Arc<Stats>,
        prefetch: bool,
        later_yields_to_earliest: &[bool],
    ) -> Result<Arc<Self>> {
        if ranks == 0
            || ranks > 16
            || max_tokens == 0
            || readers.len() != index.tables.len()
            || later_yields_to_earliest.len() != index.tables.len()
        {
            return Err("invalid embedding delivery geometry".into());
        }
        let stream = Stream::open(context, device)?;
        let earliest_gate = later_yields_to_earliest
            .iter()
            .any(|&yields| yields)
            .then(|| Arc::new(EarliestTableGate::default()));
        let mut layers = Vec::new();
        for (ordinal, (table, mut reader)) in index.tables.iter().zip(readers).enumerate() {
            let staging_bytes = table.staging_payload_bytes(max_tokens)?;
            let mut staging = Vec::with_capacity(STAGING_FRAMES);
            for _ in 0..STAGING_FRAMES {
                staging.push(Staging {
                    data: stream.mapped_host_buffer(staging_bytes)?,
                    ready: stream.mapped_host_buffer(4)?,
                    error: Mutex::new(None),
                });
            }
            let staging: Arc<[Staging; STAGING_FRAMES]> = Arc::new(
                staging
                    .try_into()
                    .map_err(|_| "invalid Engram staging frame count")?,
            );
            let (sender, receiver) = mpsc::sync_channel::<Job>(STAGING_FRAMES);
            let buffers = staging.clone();
            let planes = table.planes;
            let row_bytes = planes.iter().map(|p| p.row_bytes).sum::<usize>();
            let cancelled = Arc::new(AtomicBool::new(false));
            let stop = cancelled.clone();
            let prefetch_cap = if prefetch {
                table.prefetch.as_ref().map_or(0, |&(_, cap)| cap)
            } else {
                0
            };
            let table_gate = if ordinal == 0 || later_yields_to_earliest[ordinal] {
                earliest_gate.clone()
            } else {
                None
            };
            let is_earliest_table = ordinal == 0;
            let worker = thread::Builder::new()
                .name(format!("flare-{}", table.event))
                .spawn(move || {
                    let mut held: Option<Job> = None;
                    let mut pending_warm: Vec<i64> = Vec::with_capacity(prefetch_cap);
                    let mut warm_cursor = 0usize;
                    loop {
                        match next_reader_action(
                            &mut held,
                            &receiver,
                            warm_cursor < pending_warm.len(),
                            &stop,
                        ) {
                            ReaderAction::Gather => {
                                let job = held.take().unwrap();
                                // Any unconsumed advisory tail from the previous step is superseded.
                                pending_warm.clear();
                                warm_cursor = 0;
                                // Each frame stays owned until every rank retires its consuming graph.
                                // The reader alone writes its data before publishing the ready flag.
                                let buffers = &buffers[job.frame];
                                let advisory = match job.requests {
                                    Requests::Device {
                                        sequence,
                                        advisory: Some(mailbox),
                                        ..
                                    } if prefetch_cap != 0 => Some((sequence, mailbox)),
                                    _ => None,
                                };
                                let output = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        buffers.data.address() as *mut u8,
                                        job.requests.rows() * row_bytes,
                                    )
                                };
                                let mut early_disk_guard = None;
                                let mut early_notified = false;
                                let result = std::panic::catch_unwind(
                                    std::panic::AssertUnwindSafe(|| {
                                        if stop.load(Ordering::Acquire) {
                                            return Err("n-gram request cancelled".into());
                                        }
                                        let ids = job.requests.read(&stop)?;
                                        let mut disk_hook = |needs_disk: bool| {
                                            if let Some(gate) = table_gate.as_ref() {
                                                if is_earliest_table {
                                                    early_notified = true;
                                                    if needs_disk {
                                                        early_disk_guard =
                                                            Some(gate.enter_disk(job.sequence));
                                                    } else {
                                                        gate.finish_without_disk(job.sequence);
                                                    }
                                                } else if needs_disk {
                                                    gate.wait_for_earliest(job.sequence);
                                                }
                                            }
                                        };
                                        let hook = table_gate
                                            .is_some()
                                            .then_some(&mut disk_hook as &mut dyn FnMut(bool));
                                        reader.gather_with_disk_hook(&planes, &ids, output, hook)
                                    }),
                                )
                                .unwrap_or_else(|_| Err("Engram reader panicked".into()));
                                if let Err(error) = result {
                                    output.fill(0);
                                    *buffers.error.lock().unwrap() = Some(error);
                                    stop.store(true, Ordering::Release);
                                } else if let Some((sequence, mailbox)) = advisory {
                                    // Snapshot the step's lookahead IDs before signalling the ready
                                    // flag so the GPU graph cannot advance and overwrite the mailbox.
                                    mailbox.snapshot(sequence, &mut pending_warm);
                                    warm_cursor = 0;
                                }
                                // Release failed reads too, so graph shutdown can drain before reporting the error.
                                buffers.signal(job.generation);
                                if early_disk_guard.is_some() {
                                    drop(early_disk_guard);
                                } else if is_earliest_table
                                    && !early_notified
                                    && let Some(gate) = table_gate.as_ref()
                                {
                                    gate.finish_without_disk(job.sequence);
                                }
                            }
                            ReaderAction::Warm => {
                                let end = (warm_cursor + WARM_BATCH_ROWS).min(pending_warm.len());
                                // Advisory warming is best-effort and never poisons a staging frame.
                                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                    || reader.warm(&planes, &pending_warm[warm_cursor..end]),
                                ));
                                warm_cursor = end;
                                if warm_cursor >= pending_warm.len() {
                                    pending_warm.clear();
                                    warm_cursor = 0;
                                }
                            }
                            ReaderAction::WaitReady => {
                                std::hint::spin_loop();
                            }
                            ReaderAction::BlockRecv => match receiver.recv() {
                                Ok(job) => held = Some(job),
                                Err(_) => break,
                            },
                            ReaderAction::Exit => break,
                        }
                    }
                })
                .map_err(|e| format!("start Engram reader: {e}"))?;
            layers.push(Layer {
                staging,
                cancelled,
                sender: Some(sender),
                worker: Some(worker),
                state: Mutex::new(std::array::from_fn(|_| State::default())),
            });
        }
        Ok(Arc::new(Self {
            index,
            layers,
            ranks,
            max_tokens,
            stats,
        }))
    }

    #[cfg(feature = "server")]
    pub(crate) fn stats(&self) -> Arc<Stats> {
        self.stats.clone()
    }

    pub(crate) fn cache_bytes(&self) -> u64 {
        self.stats.cache_bytes.load(Ordering::Relaxed)
    }
    fn validate_start(&self, table: usize, rank: usize, sequence: u64, rows: usize) -> Result<()> {
        if rows > self.max_tokens * self.index.tables[table].heads {
            return Err("Engram input exceeds staged capacity".into());
        }
        let layer = &self.layers[table];
        let states = layer.state.lock().unwrap();
        for staging in layer.staging.iter() {
            if let Some(error) = staging.error.lock().unwrap().as_ref() {
                return Err(error.clone());
            }
        }
        let mut state = states[sequence as usize % STAGING_FRAMES];
        state.prepare(rank, sequence, rows, self.ranks)?;
        Ok(())
    }

    fn start(
        &self,
        table: usize,
        rank: usize,
        sequence: u64,
        requests: Requests,
    ) -> Result<(usize, u32)> {
        let rows = requests.rows();
        if rows > self.max_tokens * self.index.tables[table].heads {
            return Err("Engram input exceeds staged capacity".into());
        }
        let layer = &self.layers[table];
        let mut states = layer.state.lock().unwrap();
        for staging in layer.staging.iter() {
            if let Some(error) = staging.error.lock().unwrap().as_ref() {
                return Err(error.clone());
            }
        }
        let frame = sequence as usize % STAGING_FRAMES;
        let mut state = states[frame];
        let fresh = state.prepare(rank, sequence, rows, self.ranks)?;
        if fresh {
            layer
                .sender
                .as_ref()
                .unwrap()
                .send(Job {
                    frame,
                    sequence,
                    generation: state.generation,
                    requests,
                })
                .map_err(|_| "Engram reader disconnected")?;
        }
        states[frame] = state;
        Ok((rows, state.generation))
    }
    fn finish(&self, rank: usize, sequence: u64) -> Result<()> {
        let mut error = None;
        for layer in &self.layers {
            let mut states = layer.state.lock().unwrap();
            let frame = sequence as usize % STAGING_FRAMES;
            states[frame].finish(rank, sequence)?;
            error = error.or_else(|| layer.staging[frame].error.lock().unwrap().clone());
        }
        error.map_or(Ok(()), Err)
    }
}

#[derive(Clone)]
pub struct Binding {
    pub(crate) shared: Arc<Shared>,
    pub(crate) rank: usize,
    pub(crate) events: Vec<usize>,
}
impl std::fmt::Debug for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngramBinding")
            .field("rank", &self.rank)
            .finish()
    }
}
struct Transfer {
    stream: Stream,
    flags: [usize; STAGING_FRAMES],
    weights: usize,
    scales: usize,
    event: usize,
    request: Option<(usize, usize)>,
    prefetch: Option<AdvisoryMailbox>,
}
pub(crate) struct Transfers {
    binding: Binding,
    layers: Vec<Transfer>,
}
impl Transfers {
    pub fn new(binding: Binding, manifest: &ExecutionManifest) -> Result<Self> {
        if let Some(buffer) = manifest
            .buffers
            .iter()
            .find(|buffer| buffer.name == "readiness_timestamps")
        {
            if buffer.shape[1] / 3 != binding.shared.index.tables.len() {
                return Err(
                    "readiness interval count differs from the embedding table catalog".into(),
                );
            }
        }
        let mut layers = Vec::new();
        for (i, table) in binding.shared.index.tables.iter().enumerate() {
            let stream = Stream::open(manifest.context, manifest.device)?;
            let mut flags = [0; STAGING_FRAMES];
            for (flag, staging) in flags
                .iter_mut()
                .zip(binding.shared.layers[i].staging.iter())
            {
                *flag = stream.mapped_address(&staging.ready)?;
            }
            let resolve_mailbox = |name: &str| -> Result<(usize, usize)> {
                let buffer = manifest.buffer(name)?;
                let address = stream.host_address(buffer.address, buffer.nbytes)?;
                Ok((address, buffer.nbytes))
            };
            let request = table
                .request
                .as_deref()
                .map(|name| {
                    let (address, nbytes) = resolve_mailbox(name)?;
                    Ok::<_, Error>((address, address + nbytes - 8))
                })
                .transpose()?;
            let prefetch = table
                .prefetch
                .as_ref()
                .map(|(name, max_rows)| {
                    let (address, nbytes) = resolve_mailbox(name)?;
                    Ok::<_, Error>(AdvisoryMailbox {
                        address,
                        count: address + nbytes - 16,
                        flag: address + nbytes - 8,
                        max_rows: *max_rows,
                    })
                })
                .transpose()?;
            layers.push(Transfer {
                stream,
                flags,
                weights: manifest.buffer(&table.weights)?.address,
                scales: manifest.buffer(&table.scales)?.address,
                event: binding.events[i],
                request,
                prefetch,
            });
        }
        Ok(Self { binding, layers })
    }
    pub fn validate(&self, sequence: u64, tokens: usize, uploads: &[Upload<'_>]) -> Result<()> {
        for (i, (transfer, table)) in self
            .layers
            .iter()
            .zip(&self.binding.shared.index.tables)
            .enumerate()
        {
            let rows = if transfer.request.is_some() {
                tokens
                    .checked_mul(table.heads)
                    .ok_or("Engram row count overflow")?
            } else {
                let upload = uploads
                    .iter()
                    .find(|u| u.buffer == table.hashes)
                    .ok_or("step lacks n-gram hash IDs")?;
                if upload.offset != 0 || upload.bytes.len() % (table.heads * 8) != 0 {
                    return Err("invalid n-gram hash upload".into());
                }
                upload.bytes.len() / 8
            };
            self.binding
                .shared
                .validate_start(i, self.binding.rank, sequence, rows)?;
        }
        Ok(())
    }

    pub fn enqueue(
        &self,
        sequence: u64,
        tokens: usize,
        uploads: &[Upload<'_>],
        inputs_ready: &Event,
    ) -> Result<()> {
        self.validate(sequence, tokens, uploads)?;
        for (i, (transfer, table)) in self
            .layers
            .iter()
            .zip(&self.binding.shared.index.tables)
            .enumerate()
        {
            let heads = table.heads;
            let requests = if let Some((address, flag)) = transfer.request {
                Requests::Device {
                    address,
                    flag,
                    sequence,
                    rows: tokens * heads,
                    advisory: transfer.prefetch,
                }
            } else {
                let upload = uploads
                    .iter()
                    .find(|u| u.buffer == table.hashes)
                    .ok_or("step lacks n-gram hash IDs")?;
                if upload.offset != 0 || upload.bytes.len() % (heads * 8) != 0 {
                    return Err("invalid n-gram hash upload".into());
                }
                Requests::Host(
                    upload
                        .bytes
                        .chunks_exact(8)
                        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                        .collect(),
                )
            };
            let (rows, generation) =
                self.binding
                    .shared
                    .start(i, self.binding.rank, sequence, requests)?;
            let frame = sequence as usize % STAGING_FRAMES;
            let staging = &self.binding.shared.layers[i].staging[frame];
            // The model stream records inputs_ready after the preceding graph, so DMA
            // cannot overwrite tables still consumed by that graph. Each graph waits for
            // its host gather before the following graph can overwrite the mailbox.
            transfer.stream.wait(inputs_ready)?;
            unsafe {
                transfer
                    .stream
                    .wait_value(transfer.flags[frame], generation)?;
                transfer.stream.upload(
                    transfer.weights,
                    &staging.data,
                    0,
                    rows * table.planes[0].row_bytes,
                )?;
                transfer.stream.upload(
                    transfer.scales,
                    &staging.data,
                    rows * table.planes[0].row_bytes,
                    rows * table.planes[1].row_bytes,
                )?;
                // The consumer is enqueued before a following submission re-records this event.
                transfer.stream.record_borrowed(transfer.event)?;
            }
        }
        Ok(())
    }
    pub fn finish(&self, sequence: u64) -> Result<()> {
        self.binding.shared.finish(self.binding.rank, sequence)
    }
    pub fn cancel(&self) {
        for layer in &self.binding.shared.layers {
            layer.cancelled.store(true, Ordering::Release);
        }
    }
    pub fn drain(&self) -> Result<()> {
        let mut error = None;
        for transfer in &self.layers {
            error = error.or(transfer.stream.synchronize().err());
        }
        error.map_or(Ok(()), Err)
    }
}

pub(crate) fn consumes(kind: GraphKind) -> bool {
    matches!(
        kind,
        GraphKind::Prefill
            | GraphKind::TerminalPrefill
            | GraphKind::ScoredPrefill
            | GraphKind::Decode
            | GraphKind::Speculative
            | GraphKind::Mixed
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_budget_covers_two_payloads_and_ready_flags_per_table() {
        let table = Table {
            planes: [Plane { file: 0, offset: 0, nbytes: 1024, row_bytes: 64 },
                Plane { file: 0, offset: 1024, nbytes: 128, row_bytes: 8 }],
            heads: 4, weights: "weights".into(), scales: "scales".into(),
            hashes: "hashes".into(), event: "ready".into(), request: None,
            prefetch: None,
        };
        let index = Index { tables: vec![table.clone(), table] };
        assert_eq!(staging_bytes(&index, 128).unwrap(), 2 * 2 * (128 * 4 * (64 + 8) + 4));
        assert!(staging_bytes(&index, usize::MAX).is_err());
    }

    #[test]
    fn two_frames_require_all_rank_retirement_before_reuse() {
        let mut states: [State; STAGING_FRAMES] = std::array::from_fn(|_| State::default());
        for sequence in 1..=2 {
            let state = &mut states[sequence as usize % STAGING_FRAMES];
            assert!(state.prepare(0, sequence, 24, 2).unwrap());
            assert!(!state.prepare(1, sequence, 24, 2).unwrap());
        }
        let first = &mut states[1];
        first.finish(0, 1).unwrap();
        assert!(first.prepare(0, 3, 48, 2).is_err());
        assert_eq!(first.sequence, 1);
        first.finish(1, 1).unwrap();
        assert!(first.prepare(0, 3, 48, 2).unwrap());
        assert_eq!(first.generation, 2);
        assert_eq!(first.rows, 48);
        assert_eq!(states[0].sequence, 2);
        assert_eq!(states[0].completed, 0);
    }

    #[test]
    fn frame_rejects_stale_duplicate_and_mismatched_rank_work() {
        let mut state = State::default();
        assert!(state.prepare(0, 0, 24, 2).is_err());
        assert!(state.prepare(2, 1, 24, 2).is_err());
        state.prepare(0, 1, 24, 2).unwrap();
        assert!(state.prepare(0, 1, 24, 2).is_err());
        assert!(state.prepare(1, 1, 48, 2).is_err());
        assert!(state.finish(1, 1).is_err());
        assert!(state.finish(0, 3).is_err());
        state.prepare(1, 1, 24, 2).unwrap();
        state.finish(0, 1).unwrap();
        assert!(state.finish(0, 1).is_err());
        state.finish(1, 1).unwrap();
        state.prepare(0, 3, 24, 2).unwrap();
        assert!(state.prepare(1, 1, 24, 2).is_err());
    }

    #[test]
    fn device_request_wait_observes_publication_and_cancellation() {
        let ids = [17i64, 31, 47];
        let flag = AtomicU64::new(0);
        let cancelled = AtomicBool::new(false);
        let request = || Requests::Device {
            address: ids.as_ptr() as usize,
            flag: &flag as *const AtomicU64 as usize,
            sequence: 7,
            rows: ids.len(),
            advisory: None,
        };
        thread::scope(|scope| {
            let worker = scope.spawn(|| request().read(&cancelled));
            flag.store(7, Ordering::Release);
            assert_eq!(worker.join().unwrap().unwrap(), ids);
        });
        flag.store(0, Ordering::Release);
        cancelled.store(true, Ordering::Release);
        assert!(request().read(&cancelled).is_err());
    }

    #[test]
    fn advisory_mailbox_snapshot_validates_sequence_and_clamps_row_count() {
        let storage = [11i64, 22, 33, 44, 3, 9];
        let mailbox = AdvisoryMailbox {
            address: storage.as_ptr() as usize,
            count: unsafe { storage.as_ptr().add(4) } as usize,
            flag: unsafe { storage.as_ptr().add(5) } as usize,
            max_rows: 4,
        };
        let mut out = vec![99];
        // Mismatched sequence yields empty snapshot.
        mailbox.snapshot(8, &mut out);
        assert!(out.is_empty());
        // Matching sequence copies exact count.
        mailbox.snapshot(9, &mut out);
        assert_eq!(out, vec![11, 22, 33]);
        // Excessive count is clamped to max_rows.
        unsafe { std::ptr::write_volatile(mailbox.count as *mut i64, 999) };
        mailbox.snapshot(9, &mut out);
        assert_eq!(out, vec![11, 22, 33, 44]);
        // Non-positive count yields empty snapshot.
        unsafe { std::ptr::write_volatile(mailbox.count as *mut i64, 0) };
        mailbox.snapshot(9, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn reader_action_prefers_ready_or_cancelled_gather_over_advisory_warming() {
        let ids = [3i64, 7];
        let flag = AtomicU64::new(0);
        let cancelled = AtomicBool::new(false);
        let (sender, receiver) = mpsc::sync_channel::<Job>(STAGING_FRAMES);
        let mut held = None;

        // Idle with advisory work warms immediately.
        assert_eq!(
            next_reader_action(&mut held, &receiver, true, &cancelled),
            ReaderAction::Warm
        );
        // Enqueue an unpublished device job: reader holds it and yields to warming.
        sender
            .send(Job {
                frame: 0,
                sequence: 1,
                generation: 1,
                requests: Requests::Device {
                    address: ids.as_ptr() as usize,
                    flag: &flag as *const AtomicU64 as usize,
                    sequence: 5,
                    rows: ids.len(),
                    advisory: None,
                },
            })
            .unwrap();
        assert_eq!(
            next_reader_action(&mut held, &receiver, true, &cancelled),
            ReaderAction::Warm
        );
        assert!(held.is_some());
        // Once published, the held gather immediately outranks warming.
        flag.store(5, Ordering::Release);
        assert_eq!(
            next_reader_action(&mut held, &receiver, true, &cancelled),
            ReaderAction::Gather
        );
        held = None;

        // An unpublished held job must still yield Gather when cancelled so its frame releases.
        flag.store(0, Ordering::Release);
        sender
            .send(Job {
                frame: 1,
                sequence: 2,
                generation: 2,
                requests: Requests::Device {
                    address: ids.as_ptr() as usize,
                    flag: &flag as *const AtomicU64 as usize,
                    sequence: 6,
                    rows: ids.len(),
                    advisory: None,
                },
            })
            .unwrap();
        assert_eq!(
            next_reader_action(&mut held, &receiver, false, &cancelled),
            ReaderAction::WaitReady
        );
        cancelled.store(true, Ordering::Release);
        assert_eq!(
            next_reader_action(&mut held, &receiver, true, &cancelled),
            ReaderAction::Gather
        );
        held = None;
        // Disconnecting with nothing held exits cleanly.
        drop(sender);
        assert_eq!(
            next_reader_action(&mut held, &receiver, true, &cancelled),
            ReaderAction::Exit
        );
    }

    #[test]
    fn earliest_table_gate_waits_deterministically_skips_cache_hits_and_isolates_groups() {
        // 1. Deterministic Condvar-synchronized wait and release (no wall-clock sleeps).
        let group_a = Arc::new(EarliestTableGate::default());
        let group_b = Arc::new(EarliestTableGate::default());
        let guard_a = group_a.enter_disk(5);

        let released = Arc::new(AtomicBool::new(false));
        let waiter_gate = group_a.clone();
        let waiter_released = released.clone();
        let waiter = thread::spawn(move || {
            waiter_gate.wait_for_earliest(5);
            waiter_released.store(true, Ordering::Release);
        });
        group_a.wait_until_waiters(1);
        assert!(!released.load(Ordering::Acquire));

        // An unrelated storage group does not share group_a's gate and completes immediately
        // once its own sequence is resolved without disk I/O.
        group_b.finish_without_disk(5);
        group_b.wait_for_earliest(5);
        assert!(!released.load(Ordering::Acquire));

        drop(guard_a);
        waiter.join().unwrap();
        assert!(released.load(Ordering::Acquire));
        assert_eq!(group_a.state.lock().unwrap().resolved_sequence, 5);

        // 2. Earliest-table cache hits resolve the sequence without entering active_disk,
        // and CachedReader/DiskReader report needs_disk=false on cache hits and padding.
        group_a.finish_without_disk(6);
        assert_eq!(group_a.state.lock().unwrap().active_disk, 0);
        group_a.wait_for_earliest(6);

        let path = std::env::temp_dir().join(format!(
            "helios-engram-priority-{}.bin",
            std::process::id()
        ));
        let rows = 32;
        let bytes: Vec<u8> = (0..rows * (80 + 10))
            .map(|i| ((i * 19 + 5) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: 0,
                nbytes: rows * 80,
                row_bytes: 80,
            },
            Plane {
                file: 0,
                offset: (rows * 80) as u64,
                nbytes: rows * 10,
                row_bytes: 10,
            },
        ];
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let mut cached = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            1 << 20,
            16,
            Arc::default(),
            1,
            false,
        )
        .unwrap();
        let ids = [2i64, 9, -1];
        let mut out = vec![0u8; ids.len() * 90];
        let mut decisions = Vec::new();
        {
            let mut hook = |needs_disk: bool| decisions.push(needs_disk);
            cached
                .gather_with_disk_hook(&planes, &ids, &mut out, Some(&mut hook))
                .unwrap();
            cached
                .gather_with_disk_hook(&planes, &ids, &mut out, Some(&mut hook))
                .unwrap();
        }
        assert_eq!(
            decisions,
            vec![true, false],
            "second gather is a cache hit and must not trigger the disk priority gate"
        );

        let mut uncached = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            0,
            16,
            Arc::default(),
            1,
            false,
        )
        .unwrap();
        let mut pad_decisions = Vec::new();
        let mut pad_out = vec![0xffu8; 90];
        {
            let mut hook = |needs_disk: bool| pad_decisions.push(needs_disk);
            uncached
                .gather_with_disk_hook(&planes, &[-1], &mut pad_out, Some(&mut hook))
                .unwrap();
            uncached
                .gather_with_disk_hook(&planes, &[2], &mut pad_out, Some(&mut hook))
                .unwrap();
        }
        assert_eq!(pad_decisions, vec![false, true]);
        assert!(table_shares_storage_device(
            std::slice::from_ref(&file),
            &Table {
                planes,
                heads: 1,
                weights: "w0".into(),
                scales: "s0".into(),
                hashes: "h0".into(),
                event: "e0".into(),
                request: None,
                prefetch: None,
            },
            &Table {
                planes,
                heads: 1,
                weights: "w1".into(),
                scales: "s1".into(),
                hashes: "h1".into(),
                event: "e1".into(),
                request: None,
                prefetch: None,
            }
        ));

        // 3. Unresolved sequence times out within EARLY_IO_YIELD_MAX without hanging.
        let begin = Instant::now();
        group_a.wait_for_earliest(99);
        assert!(begin.elapsed() >= EARLY_IO_YIELD_MAX.saturating_sub(Duration::from_millis(1)));
        assert!(begin.elapsed() < Duration::from_secs(1));

        std::fs::remove_file(path).unwrap();
    }
}
