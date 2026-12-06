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
pub(crate) use reader::{Plane, Planes};
#[cfg(feature = "server")]
use std::fmt::Write;
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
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
                "Wall time staging embedding row gathers before signaling readiness, excluding deferred row-cache insertion.",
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
    Mmap,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Table {
    pub(crate) planes: Planes,
    /// Owning partition rank (`None` for shared tables); keeps partitioned delivery groups distinct.
    pub(crate) partition: Option<usize>,
    pub(crate) heads: usize,
    pub(crate) weights: String,
    pub(crate) scales: Option<String>,
    pub(crate) hashes: String,
    pub(crate) event: String,
    pub(crate) request: Option<String>,
    pub(crate) prefetch: Option<(String, usize)>,
    /// Whether `GraphKind::Resume` consumes this table (declared via `GraphContract.embedding_tables`).
    pub(crate) consume_resume: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Index {
    pub(crate) tables: Vec<Table>,
}

impl Index {
    /// Two ranks share one delivery group only when every table matches in
    /// planes, bindings, and partition ownership (`Table::partition`).
    pub(crate) fn shares_delivery_with(&self, other: &Self) -> bool {
        self == other
    }

    pub(crate) fn consumes_kind(&self, kind: GraphKind) -> bool {
        self.tables
            .iter()
            .any(|table| consumes_kind(kind, table.consume_resume))
    }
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

struct WorkerFrame<'a> {
    data: usize,
    data_bytes: usize,
    ready: &'a AtomicU32,
    error: &'a Mutex<Option<Error>>,
}

impl Staging {
    fn worker_frame(&self, data_bytes: usize) -> WorkerFrame<'_> {
        WorkerFrame {
            data: self.data.address(),
            data_bytes,
            ready: unsafe { &*(self.ready.address() as *const AtomicU32) },
            error: &self.error,
        }
    }
}

impl WorkerFrame<'_> {
    fn signal(&self, generation: u32) {
        self.ready.store(generation, Ordering::Release);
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

struct Job {
    frame: usize,
    generation: u32,
    requests: Requests,
}

fn commit_gathered_misses(
    reader: &mut reader::Reader,
    buffers: &WorkerFrame<'_>,
    stop: &AtomicBool,
    pending_warm: &mut Vec<i64>,
    warm_cursor: &mut usize,
) {
    if stop.load(Ordering::Acquire) {
        reader.clear_pending_commit();
        return;
    }
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        reader.commit_misses();
    }))
    .is_err()
    {
        pending_warm.clear();
        *warm_cursor = 0;
        *buffers
            .error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
            Some("Engram reader panicked".into());
        stop.store(true, Ordering::Release);
    }
}

fn run_reader_worker(
    reader: &mut reader::Reader,
    planes: Planes,
    prefetch_cap: usize,
    warm_batch: usize,
    frames: [WorkerFrame<'_>; STAGING_FRAMES],
    receiver: &mpsc::Receiver<Job>,
    stop: &AtomicBool,
) {
    let row_bytes = planes.row_bytes();
    let warm_batch = warm_batch.max(1);
    let mut held: Option<Job> = None;
    let mut pending_warm: Vec<i64> = Vec::with_capacity(prefetch_cap);
    let mut warm_cursor = 0usize;
    loop {
        match next_reader_action(
            &mut held,
            receiver,
            warm_cursor < pending_warm.len(),
            stop,
        ) {
            ReaderAction::Gather => {
                let job = held.take().unwrap();
                // Any unconsumed advisory tail from the previous step is superseded.
                pending_warm.clear();
                warm_cursor = 0;
                // Each frame stays owned until every rank retires its consuming graph.
                // The reader alone writes its data before publishing the ready flag.
                let buffers = &frames[job.frame];
                let advisory = match job.requests {
                    Requests::Device {
                        sequence,
                        advisory: Some(mailbox),
                        ..
                    } if prefetch_cap != 0 => Some((sequence, mailbox)),
                    _ => None,
                };
                let output_bytes = job.requests.rows() * row_bytes;
                assert!(output_bytes <= buffers.data_bytes);
                let output = unsafe {
                    std::slice::from_raw_parts_mut(buffers.data as *mut u8, output_bytes)
                };
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if stop.load(Ordering::Acquire) {
                        return Err("n-gram request cancelled".into());
                    }
                    let ids = job.requests.read(stop)?;
                    reader.gather_into_output(&planes, &ids, output)
                }))
                .unwrap_or_else(|_| Err("Engram reader panicked".into()));
                let has_pending_misses = match result {
                    Ok(pending) => {
                        if let Some((sequence, mailbox)) = advisory {
                            // Copy advisory IDs before the consuming graph can
                            // advance and overwrite the mailbox.
                            mailbox.snapshot(sequence, &mut pending_warm);
                        }
                        pending
                    }
                    Err(error) => {
                        output.fill(0);
                        *buffers
                            .error
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(error);
                        stop.store(true, Ordering::Release);
                        false
                    }
                };
                // Release failed reads too, so shutdown can drain the graph.
                buffers.signal(job.generation);
                if has_pending_misses {
                    commit_gathered_misses(
                        reader,
                        buffers,
                        stop,
                        &mut pending_warm,
                        &mut warm_cursor,
                    );
                }
            }
            ReaderAction::Warm => {
                let end = (warm_cursor + warm_batch).min(pending_warm.len());
                // Advisory warming is best-effort and never poisons a staging frame.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    reader.warm(&planes, &pending_warm[warm_cursor..end])
                }));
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
        if storage != Storage::Disk && cache_bytes != 0 {
            return Err("embedding row cache requires disk table storage".into());
        }
        let index = Arc::new(index);
        let stats = Arc::new(Stats::default());
        let table_bytes: u128 = index
            .tables
            .iter()
            .map(|table| table.planes.total_nbytes())
            .sum();
        let readers = index
            .tables
            .iter()
            .map(|table| {
                let bytes = table.planes.total_nbytes();
                let budget = usize::try_from(cache_bytes as u128 * bytes / table_bytes)
                    .map_err(|_| "embedding row cache exceeds host address range")?;
                let rows = max_tokens
                    .checked_mul(table.heads)
                    .ok_or("embedding row capacity exceeds host range")?;
                reader::Reader::from_files(
                    files,
                    &table.planes,
                    storage,
                    budget,
                    rows,
                    stats.clone(),
                    workers,
                    resident_scales,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Self::with_readers(
            index,
            readers,
            ranks,
            max_tokens,
            context,
            device,
            stats,
            prefetch,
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
        if ranks == 0 || ranks > 16 || max_tokens == 0 || readers.len() != index.tables.len() {
            return Err("invalid embedding delivery geometry".into());
        }
        let stream = Stream::open(context, device)?;
        let mut layers = Vec::new();
        for (table, mut reader) in index.tables.iter().zip(readers) {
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
            let cancelled = Arc::new(AtomicBool::new(false));
            let stop = cancelled.clone();
            let prefetch_cap = if prefetch {
                table.prefetch.as_ref().map_or(0, |&(_, cap)| cap)
            } else {
                0
            };
            let warm_batch = WARM_BATCH_ROWS
                .min(max_tokens.saturating_mul(table.heads))
                .max(1);
            let worker = thread::Builder::new()
                .name(format!("flare-{}", table.event))
                .spawn(move || {
                    let frames = std::array::from_fn(|i| buffers[i].worker_frame(staging_bytes));
                    run_reader_worker(
                        &mut reader,
                        planes,
                        prefetch_cap,
                        warm_batch,
                        frames,
                        &receiver,
                        &stop,
                    );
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
                    generation: state.generation,
                    requests,
                })
                .map_err(|_| "Engram reader disconnected")?;
        }
        states[frame] = state;
        Ok((rows, state.generation))
    }
    fn finish(&self, rank: usize, kind: GraphKind, sequence: u64) -> Result<()> {
        let mut error = None;
        for (layer, table) in self.layers.iter().zip(&self.index.tables) {
            if !consumes_kind(kind, table.consume_resume) {
                continue;
            }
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
    scales: Option<usize>,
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
                    let required = binding
                        .shared
                        .max_tokens
                        .checked_mul(table.heads)
                        .and_then(|rows| rows.checked_add(1))
                        .and_then(|slots| slots.checked_mul(std::mem::size_of::<i64>()))
                        .ok_or("n-gram request mailbox exceeds host range")?;
                    if nbytes < required {
                        return Err("n-gram request mailbox is smaller than staged capacity".into());
                    }
                    Ok::<_, Error>((address, address + nbytes - 8))
                })
                .transpose()?;
            let prefetch = table
                .prefetch
                .as_ref()
                .map(|(name, max_rows)| {
                    let (address, nbytes) = resolve_mailbox(name)?;
                    let required = max_rows
                        .checked_add(2)
                        .and_then(|slots| slots.checked_mul(std::mem::size_of::<i64>()))
                        .ok_or("n-gram prefetch mailbox exceeds host range")?;
                    if nbytes < required {
                        return Err(
                            "n-gram prefetch mailbox is smaller than declared capacity".into(),
                        );
                    }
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
                scales: table
                    .scales
                    .as_deref()
                    .map(|name| Ok::<_, Error>(manifest.buffer(name)?.address))
                    .transpose()?,
                event: binding.events[i],
                request,
                prefetch,
            });
        }
        Ok(Self { binding, layers })
    }
    pub fn consumes(&self, kind: GraphKind) -> bool {
        self.binding.shared.index.consumes_kind(kind)
    }
    pub fn validate(
        &self,
        kind: GraphKind,
        sequence: u64,
        tokens: usize,
        uploads: &[Upload<'_>],
    ) -> Result<()> {
        for (i, (transfer, table)) in self
            .layers
            .iter()
            .zip(&self.binding.shared.index.tables)
            .enumerate()
        {
            if !consumes_kind(kind, table.consume_resume) {
                continue;
            }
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
        kind: GraphKind,
        sequence: u64,
        tokens: usize,
        uploads: &[Upload<'_>],
        inputs_ready: &Event,
    ) -> Result<()> {
        self.validate(kind, sequence, tokens, uploads)?;
        for (i, (transfer, table)) in self
            .layers
            .iter()
            .zip(&self.binding.shared.index.tables)
            .enumerate()
        {
            if !consumes_kind(kind, table.consume_resume) {
                continue;
            }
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
                    rows * table.planes.weights.row_bytes,
                )?;
                if let (Some(scales_dst), Some(scales_plane)) =
                    (transfer.scales, table.planes.scales)
                {
                    transfer.stream.upload(
                        scales_dst,
                        &staging.data,
                        rows * table.planes.weights.row_bytes,
                        rows * scales_plane.row_bytes,
                    )?;
                }
                // The consumer is enqueued before a following submission re-records this event.
                transfer.stream.record_borrowed(transfer.event)?;
            }
        }
        Ok(())
    }
    pub fn finish(&self, kind: GraphKind, sequence: u64) -> Result<()> {
        self.binding.shared.finish(self.binding.rank, kind, sequence)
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
    consumes_kind(kind, false)
}

pub(crate) fn consumes_kind(kind: GraphKind, consume_resume: bool) -> bool {
    matches!(
        kind,
        GraphKind::Prefill
            | GraphKind::TerminalPrefill
            | GraphKind::ScoredPrefill
            | GraphKind::Decode
            | GraphKind::Speculative
            | GraphKind::Mixed
    ) || (consume_resume && kind == GraphKind::Resume)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_budget_covers_two_payloads_and_ready_flags_per_table() {
        let table = Table {
            planes: Planes::two(
                Plane { file: 0, offset: 0, nbytes: 1024, row_bytes: 64 },
                Plane { file: 0, offset: 1024, nbytes: 128, row_bytes: 8 },
            ),
            partition: None,
            heads: 4, weights: "weights".into(), scales: Some("scales".into()),
            hashes: "hashes".into(), event: "ready".into(), request: None,
            prefetch: None,
            consume_resume: false,
        };
        let index = Index {
            tables: vec![table.clone(), table],
        };
        assert_eq!(staging_bytes(&index, 128).unwrap(), 2 * 2 * (128 * 4 * (64 + 8) + 4));
        assert!(staging_bytes(&index, usize::MAX).is_err());
    }

    #[test]
    fn per_table_consume_resume_filters_tables_independently() {
        let make = |consume_resume: bool| Table {
            planes: Planes::single(Plane { file: 0, offset: 0, nbytes: 1024, row_bytes: 64 }),
            partition: None,
            heads: 1,
            weights: "weights".into(),
            scales: None,
            hashes: "hashes".into(),
            event: "ready".into(),
            request: None,
            prefetch: None,
            consume_resume,
        };
        let mixed = Index {
            tables: vec![make(true), make(false)],
        };
        assert!(mixed.consumes_kind(GraphKind::Resume));
        assert!(mixed.consumes_kind(GraphKind::Prefill));
        assert!(!mixed.consumes_kind(GraphKind::Restore));
        let resume_active: Vec<bool> = mixed
            .tables
            .iter()
            .map(|table| consumes_kind(GraphKind::Resume, table.consume_resume))
            .collect();
        assert_eq!(resume_active, vec![true, false]);

        let legacy = Index {
            tables: vec![make(false), make(false)],
        };
        assert!(!legacy.consumes_kind(GraphKind::Resume));
        assert!(legacy.consumes_kind(GraphKind::Prefill));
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
    fn deferred_commit_populates_output_before_cache_insertion() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-deferred-{}.bin",
            std::process::id()
        ));
        let rows = 64;
        let bytes: Vec<u8> = (0..rows * (80 + 10))
            .map(|i| ((i * 29 + 7) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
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
        );
        let stats = Arc::new(Stats::default());
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let mut reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            Storage::Disk,
            4096,
            16,
            stats.clone(),
            1,
            false,
        )
        .unwrap();
        let mut reference = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            Storage::Disk,
            1 << 20,
            16,
            Arc::default(),
            1,
            false,
        )
        .unwrap();
        let ids = [3i64, 17, 3, -1];
        let mut output = vec![0xa5u8; ids.len() * 90];
        let pending = reader
            .gather_into_output(&planes, &ids, &mut output)
            .unwrap();
        assert!(pending);
        assert_eq!(stats.gathers.load(Ordering::Relaxed), 1);
        let gather_ns_before_commit = stats.gather_ns.load(Ordering::Relaxed);
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 0);
        let mut ref_output = vec![0x3cu8; ids.len() * 90];
        reference.gather(&planes, &ids, &mut ref_output).unwrap();
        assert_eq!(output, ref_output);
        drop(reference);
        assert_eq!(&output[..80], &bytes[3 * 80..4 * 80]);
        assert_eq!(&output[80..160], &bytes[17 * 80..18 * 80]);
        assert_eq!(&output[160..240], &bytes[3 * 80..4 * 80]);
        assert_eq!(&output[240..320], &[0u8; 80]);
        assert_eq!(&output[320..330], &bytes[rows * 80 + 3 * 10..rows * 80 + 4 * 10]);
        assert_eq!(&output[330..340], &bytes[rows * 80 + 17 * 10..rows * 80 + 18 * 10]);
        assert_eq!(&output[340..350], &bytes[rows * 80 + 3 * 10..rows * 80 + 4 * 10]);
        assert_eq!(&output[350..360], &[0u8; 10]);

        reader.commit_misses();
        assert_eq!(stats.gathers.load(Ordering::Relaxed), 1);
        assert_eq!(
            stats.gather_ns.load(Ordering::Relaxed),
            gather_ns_before_commit
        );
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 2);
        #[cfg(feature = "server")]
        {
            let mut rendered = String::new();
            stats.render(&mut rendered);
            assert!(rendered.contains(
                "# HELP flare_engram_gather_nanoseconds_total Wall time staging embedding row gathers before signaling readiness, excluding deferred row-cache insertion."
            ));
        }

        let reads_after_first = stats.disk_reads.load(Ordering::Relaxed);
        let mut second = vec![0x5au8; ids.len() * 90];
        assert!(
            !reader
                .gather_into_output(&planes, &ids, &mut second)
                .unwrap()
        );
        assert_eq!(second, output);
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_after_first);

        // Overflow the bounded 4-way sets across batches to verify batched added/evicted counts.
        let capacity = stats.capacity_rows.load(Ordering::Relaxed) as usize;
        assert!(capacity > 0 && capacity < rows);
        let mut sweep_out = vec![0u8; 16 * 90];
        for chunk in (0..rows as i64).collect::<Vec<_>>().chunks(16) {
            if reader
                .gather_into_output(&planes, chunk, &mut sweep_out[..chunk.len() * 90])
                .unwrap()
            {
                reader.commit_misses();
            }
        }
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), capacity as u64);
        assert!(stats.evictions.load(Ordering::Relaxed) > 0);
        drop(reader);

        let mut uncached = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            Storage::Disk,
            0,
            16,
            Arc::default(),
            1,
            false,
        )
        .unwrap();
        let mut padding_only = vec![0xffu8; 90];
        assert!(
            !uncached
                .gather_into_output(&planes, &[-1], &mut padding_only)
                .unwrap()
        );
        assert_eq!(padding_only, vec![0u8; 90]);
        let mut uncached_out = vec![0u8; ids.len() * 90];
        assert!(
            !uncached
                .gather_into_output(&planes, &ids, &mut uncached_out)
                .unwrap()
        );
        assert_eq!(uncached_out, output);

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn pending_commit_clears_across_validation_errors_disk_errors_and_warming() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-pending-commit-{}.bin",
            std::process::id()
        ));
        let rows = 64;
        let bytes: Vec<u8> = (0..rows * 90)
            .map(|i| ((i * 19 + 11) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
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
        );
        let stats = Arc::new(Stats::default());
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let mut reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            Storage::Disk,
            1 << 20,
            4,
            stats.clone(),
            1,
            false,
        )
        .unwrap();

        // 1. Staging size mismatch in Reader::gather_into_output clears prior pending_commit.
        let mut out = vec![0u8; 2 * 90];
        assert!(reader.gather_into_output(&planes, &[3, 17], &mut out).unwrap());
        assert!(reader.gather_into_output(&planes, &[3], &mut out).is_err());
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 0);

        // 2. Out-of-range row ID in Reader::gather_into_output clears prior pending_commit.
        assert!(reader.gather_into_output(&planes, &[3, 17], &mut out).unwrap());
        let mut one = vec![0u8; 90];
        assert!(
            reader
                .gather_into_output(&planes, &[rows as i64], &mut one)
                .is_err()
        );
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 0);

        // 3. Workspace max_rows overflow in CachedReader::gather_into_output clears prior pending_commit.
        assert!(reader.gather_into_output(&planes, &[3, 17], &mut out).unwrap());
        let mut five = vec![0u8; 5 * 90];
        assert!(
            reader
                .gather_into_output(&planes, &[1, 2, 3, 4, 5], &mut five)
                .is_err()
        );
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 0);

        // 4. Advisory warm (including multi-chunk batches past max_rows) clears prior
        // uncommitted misses and never leaves stale commit state.
        assert!(reader.gather_into_output(&planes, &[3, 17], &mut out).unwrap());
        assert_eq!(reader.warm(&planes, &[42, 43, 44, 45, 46]).unwrap(), 5);
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 5);
        assert_eq!(stats.prefetch_rows_loaded.load(Ordering::Relaxed), 5);
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 5);
        let reads_before_probe = stats.disk_reads.load(Ordering::Relaxed);
        assert!(!reader.gather_into_output(&planes, &[42, 46], &mut out).unwrap());
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_before_probe);
        assert!(reader.gather_into_output(&planes, &[3], &mut one).unwrap());
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 6);

        // 5. Disk read failures in gather_into_output and warm clear pending state so
        // truncated bytes never enter RowCache.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        assert!(reader.gather_into_output(&planes, &[25], &mut one).is_err());
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 6);
        assert!(reader.warm(&planes, &[26]).is_err());
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 6);

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn worker_catches_commit_panic_and_drains_pipelined_frame_or_skips_on_stop() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-commit-panic-{}.bin",
            std::process::id()
        ));
        let rows = 64;
        let bytes: Vec<u8> = (0..rows * 90)
            .map(|i| ((i * 37 + 5) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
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
        );
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());

        // Teardown path: when `stop` is already set after staging, `commit_gathered_misses`
        // skips `commit_misses` (even if `RowCache` payload is truncated) and clears state.
        let teardown_stats = Arc::new(Stats::default());
        let mut teardown_reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            Storage::Disk,
            1 << 20,
            8,
            teardown_stats.clone(),
            1,
            false,
        )
        .unwrap();
        let mut staged = vec![0u8; 2 * 90];
        assert!(
            teardown_reader
                .gather_into_output(&planes, &[3, 17], &mut staged)
                .unwrap()
        );
        teardown_reader.truncate_cache_payload_for_test();
        let teardown_ready = AtomicU32::new(0);
        let teardown_error = Mutex::new(None);
        let teardown_frame = WorkerFrame {
            data: staged.as_mut_ptr() as usize,
            data_bytes: staged.len(),
            ready: &teardown_ready,
            error: &teardown_error,
        };
        let teardown_stop = AtomicBool::new(true);
        let mut pending_warm = vec![19i64, 23];
        let mut warm_cursor = 0usize;
        commit_gathered_misses(
            &mut teardown_reader,
            &teardown_frame,
            &teardown_stop,
            &mut pending_warm,
            &mut warm_cursor,
        );
        assert!(teardown_error.lock().unwrap().is_none());
        assert_eq!(teardown_stats.resident_rows.load(Ordering::Relaxed), 0);
        teardown_reader.commit_misses();
        assert_eq!(teardown_stats.resident_rows.load(Ordering::Relaxed), 0);
        drop(teardown_reader);

        // Worker panic path (`STAGING_FRAMES = 2`): frame 0 stages misses and signals ready = 1,
        // then panics inside `commit_misses`. The worker must catch the panic, record the error,
        // set `stop = true`, and release pipelined frame 1 (whose device flag is still 0) instead
        // of unwinding and leaving frame 1 hung.
        let worker_stats = Arc::new(Stats::default());
        let mut worker_reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            Storage::Disk,
            1 << 20,
            8,
            worker_stats.clone(),
            1,
            false,
        )
        .unwrap();
        worker_reader.truncate_cache_payload_for_test();

        let mut frame0_bytes = vec![0xa5u8; 2 * 90];
        let mut frame1_bytes = vec![0x5au8; 2 * 90];
        let frame0_ptr = frame0_bytes.as_mut_ptr() as usize;
        let frame0_len = frame0_bytes.len();
        let frame1_ptr = frame1_bytes.as_mut_ptr() as usize;
        let frame1_len = frame1_bytes.len();
        let ready = [AtomicU32::new(0), AtomicU32::new(0)];
        let errors: [Mutex<Option<Error>>; STAGING_FRAMES] =
            std::array::from_fn(|_| Mutex::new(None));
        let stop = AtomicBool::new(false);

        let frame0_ids = [3i64, 17];
        let frame0_flag = AtomicU64::new(1);
        let advisory_storage = [19i64, 23, 2, 1];
        let advisory = AdvisoryMailbox {
            address: advisory_storage.as_ptr() as usize,
            count: unsafe { advisory_storage.as_ptr().add(2) } as usize,
            flag: unsafe { advisory_storage.as_ptr().add(3) } as usize,
            max_rows: 2,
        };
        let frame1_ids = [7i64, 11];
        let frame1_flag = AtomicU64::new(0);

        let (sender, receiver) = mpsc::sync_channel::<Job>(STAGING_FRAMES);
        sender
            .send(Job {
                frame: 0,
                generation: 1,
                requests: Requests::Device {
                    address: frame0_ids.as_ptr() as usize,
                    flag: &frame0_flag as *const AtomicU64 as usize,
                    sequence: 1,
                    rows: frame0_ids.len(),
                    advisory: Some(advisory),
                },
            })
            .unwrap();
        sender
            .send(Job {
                frame: 1,
                generation: 2,
                requests: Requests::Device {
                    address: frame1_ids.as_ptr() as usize,
                    flag: &frame1_flag as *const AtomicU64 as usize,
                    sequence: 2,
                    rows: frame1_ids.len(),
                    advisory: None,
                },
            })
            .unwrap();
        drop(sender);

        thread::scope(|scope| {
            let stop_ref = &stop;
            let frames = [
                WorkerFrame {
                    data: frame0_ptr,
                    data_bytes: frame0_len,
                    ready: &ready[0],
                    error: &errors[0],
                },
                WorkerFrame {
                    data: frame1_ptr,
                    data_bytes: frame1_len,
                    ready: &ready[1],
                    error: &errors[1],
                },
            ];
            let handle = scope.spawn(move || {
                run_reader_worker(&mut worker_reader, planes, 2, 2, frames, &receiver, stop_ref);
            });
            handle.join().unwrap();
        });

        assert!(stop.load(Ordering::Acquire));
        assert_eq!(ready[0].load(Ordering::Acquire), 1);
        assert_eq!(ready[1].load(Ordering::Acquire), 2);
        assert_eq!(&frame0_bytes[..80], &bytes[3 * 80..4 * 80]);
        assert_eq!(&frame0_bytes[80..160], &bytes[17 * 80..18 * 80]);
        assert_eq!(frame1_bytes, vec![0u8; 2 * 90]);
        assert!(
            errors[0]
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|e| e.to_string().contains("panicked"))
        );
        assert!(
            errors[1]
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|e| e.to_string().contains("cancelled"))
        );
        assert_eq!(worker_stats.prefetch_rows_loaded.load(Ordering::Relaxed), 0);

        std::fs::remove_file(path).unwrap();
    }
}
