/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! State machine and runtime engine coordinating post-READY deferred hydration of
//! `ExternalExtentTable` slabs across local ranks with unanimous SHA-256 verification,
//! dynamic OS page-aligned direct I/O, CUDA host registration, and between-step `ready_flag`
//! publication.

#[cfg(feature = "runtime-core")]
use std::{
    collections::BTreeMap,
    ffi::c_void,
    fs::File,
    io,
    path::PathBuf,
    ptr::null_mut,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
};

#[cfg(feature = "runtime-core")]
use crate::{
    Error, ExecutionError, Result,
    runtime_core::driver::{Driver, Handle},
};

/// Round `value` up to a power-of-two OS page size (`>= 4096`, supporting both 4 KiB x86_64 and
/// 64 KiB aarch64/Grace kernels), returning `None` on invalid page size or overflow.
pub fn align_up_page_size(value: u64, page_size: u64) -> Option<u64> {
    if page_size < 4096 || !page_size.is_power_of_two() {
        return None;
    }
    let mask = page_size - 1;
    Some(value.checked_add(mask)? & !mask)
}

/// Query the runtime OS page size (`sysconf(_SC_PAGESIZE)` on Unix, `GetSystemInfo` on Windows),
/// clamped to a valid power-of-two page size `>= 4096`.
pub fn runtime_page_size() -> u64 {
    let raw = crate::os::page_size() as u64;
    if raw >= 4096 && raw.is_power_of_two() {
        raw
    } else {
        4096
    }
}

/// True when a direct-I/O read `(dst_addr, file_offset, len)` satisfies runtime OS page alignment.
pub fn is_direct_io_aligned(
    dst_addr: usize,
    file_offset: u64,
    len: usize,
    page_size: u64,
) -> bool {
    if page_size < 4096 || !page_size.is_power_of_two() || len == 0 {
        return false;
    }
    let mask = page_size - 1;
    ((dst_addr as u64) & mask) == 0 && (file_offset & mask) == 0 && ((len as u64) & mask) == 0
}

/// Per-rank background hydration phase for one deferred `ExternalExtentTable`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RankHydrationPhase {
    Unloaded = 0,
    Reading = 1,
    Verifying = 2,
    Verified = 3,
    FailedClosed = 4,
}

impl RankHydrationPhase {
    #[cfg(feature = "runtime-core")]
    fn from_u8(value: u8) -> Self {
        match value {
            0 => Self::Unloaded,
            1 => Self::Reading,
            2 => Self::Verifying,
            3 => Self::Verified,
            _ => Self::FailedClosed,
        }
    }
}

/// Coordinator barrier phase governing between-step `ready_flag` publication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DeferredCoordPhase {
    Idle = 0,
    WaitingQuiesce = 1,
    Activating = 2,
    Active = 3,
    Aborted = 4,
    /// Permanent fail-closed poison entered when rolling back a partially published `ready_flag`
    /// fails. Blocks all subsequent step submissions so no step can execute on torn per-rank flags.
    Poisoned = 5,
}

/// Model-agnostic coordinator for unanimous post-READY `DeferredExtent` activation across
/// local ranks.
///
/// Enforces:
/// - `ready_flag` is never modified while any graph step is in flight (`pending > 0`);
/// - activation requires every local rank to reach `RankHydrationPhase::Verified` (a single
///   `FailedClosed` rank keeps `ready_flag == 0` permanently across all ranks);
/// - every in-flight graph step observes an identical `ready_flag` value across all ranks;
/// - a failed rollback during partial `ready_flag` publication poisons the coordinator and
///   permanently rejects subsequent step submissions;
/// - `target_allocation` cannot be unmapped while any step is in flight or any background reader
///   or verifier is active.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeferredExtentCoordinator {
    phases: Vec<RankHydrationPhase>,
    ready_flags: Vec<u8>,
    coord: DeferredCoordPhase,
    pending: usize,
    max_pending: usize,
    unmapped: bool,
}

impl DeferredExtentCoordinator {
    pub fn new(primary_ranks: usize, max_pending: usize) -> std::result::Result<Self, &'static str> {
        if primary_ranks == 0 || max_pending == 0 {
            return Err("deferred extent coordinator requires nonzero ranks and pending window");
        }
        Ok(Self {
            phases: vec![RankHydrationPhase::Unloaded; primary_ranks],
            ready_flags: vec![0; primary_ranks],
            coord: DeferredCoordPhase::Idle,
            pending: 0,
            max_pending,
            unmapped: false,
        })
    }

    pub fn rank_count(&self) -> usize {
        self.phases.len()
    }

    pub fn phase(&self, rank: usize) -> Option<RankHydrationPhase> {
        self.phases.get(rank).copied()
    }

    pub fn ready_flag(&self, rank: usize) -> Option<u32> {
        self.ready_flags.get(rank).map(|&flag| u32::from(flag))
    }

    pub fn coord_phase(&self) -> DeferredCoordPhase {
        self.coord
    }

    pub fn pending_steps(&self) -> usize {
        self.pending
    }

    pub fn is_unmapped(&self) -> bool {
        self.unmapped
    }

    pub fn all_verified(&self) -> bool {
        self.phases
            .iter()
            .all(|&phase| phase == RankHydrationPhase::Verified)
    }

    pub fn can_unmap(&self) -> bool {
        !self.unmapped
            && self.pending == 0
            && self.coord != DeferredCoordPhase::Activating
            && self.phases.iter().all(|&phase| {
                !matches!(
                    phase,
                    RankHydrationPhase::Reading | RankHydrationPhase::Verifying
                )
            })
    }

    /// Start background `O_DIRECT` reading on `rank`.
    pub fn begin_read(&mut self, rank: usize) -> std::result::Result<(), &'static str> {
        if self.unmapped || !matches!(self.coord, DeferredCoordPhase::Idle) {
            return Err("cannot begin deferred read in current coordinator state");
        }
        let slot = self.phases.get_mut(rank).ok_or("invalid rank")?;
        if *slot != RankHydrationPhase::Unloaded {
            return Err("rank already started deferred hydration");
        }
        *slot = RankHydrationPhase::Reading;
        Ok(())
    }

    /// Transition `rank` from reading to SHA-256 verification and host registration.
    pub fn begin_verify(&mut self, rank: usize) -> std::result::Result<(), &'static str> {
        let slot = self.phases.get_mut(rank).ok_or("invalid rank")?;
        if *slot != RankHydrationPhase::Reading {
            return Err("rank must be reading before verifying");
        }
        *slot = RankHydrationPhase::Verifying;
        Ok(())
    }

    /// Record successful SHA-256 verification and CUDA registration on `rank`.
    pub fn mark_verified(&mut self, rank: usize) -> std::result::Result<(), &'static str> {
        let slot = self.phases.get_mut(rank).ok_or("invalid rank")?;
        if *slot != RankHydrationPhase::Verifying {
            return Err("rank must be verifying before marking verified");
        }
        *slot = RankHydrationPhase::Verified;
        Ok(())
    }

    /// Fail closed on I/O error, SHA-256 mismatch, CUDA registration failure, or shutdown cancel.
    pub fn mark_failed_closed(&mut self, rank: usize) -> std::result::Result<(), &'static str> {
        let slot = self.phases.get_mut(rank).ok_or("invalid rank")?;
        if !matches!(
            *slot,
            RankHydrationPhase::Reading | RankHydrationPhase::Verifying
        ) {
            return Err("only reading or verifying rank can transition to failed-closed");
        }
        *slot = RankHydrationPhase::FailedClosed;
        if matches!(
            self.coord,
            DeferredCoordPhase::Idle | DeferredCoordPhase::WaitingQuiesce
        ) {
            self.coord = DeferredCoordPhase::Aborted;
        }
        Ok(())
    }

    /// Submit one graph step into the in-flight execution window.
    pub fn submit_step(&mut self) -> std::result::Result<(), &'static str> {
        if self.unmapped {
            return Err("cannot submit step after deferred storage unmap");
        }
        if matches!(
            self.coord,
            DeferredCoordPhase::WaitingQuiesce
                | DeferredCoordPhase::Activating
                | DeferredCoordPhase::Poisoned
        ) {
            return Err("cannot submit step during deferred-extent activation barrier or poison");
        }
        if self.pending >= self.max_pending {
            return Err("in-flight step window is full");
        }
        self.pending += 1;
        Ok(())
    }

    /// Retire one completed graph step.
    pub fn complete_step(&mut self) -> std::result::Result<(), &'static str> {
        if self.pending == 0 {
            return Err("no in-flight step to complete");
        }
        self.pending -= 1;
        Ok(())
    }

    /// Request a between-step quiesce barrier once every local rank is verified.
    pub fn request_quiesce(&mut self) -> std::result::Result<(), &'static str> {
        if self.unmapped || self.coord != DeferredCoordPhase::Idle {
            return Err("coordinator is not idle");
        }
        if !self.all_verified() {
            return Err("all primary ranks must be verified before requesting quiesce");
        }
        self.coord = DeferredCoordPhase::WaitingQuiesce;
        Ok(())
    }

    /// Enter `Activating` once every in-flight step has drained (`pending == 0`).
    pub fn begin_activate(&mut self) -> std::result::Result<(), &'static str> {
        if self.unmapped || self.coord != DeferredCoordPhase::WaitingQuiesce {
            return Err("coordinator must be waiting for quiesce");
        }
        if self.pending != 0 {
            return Err("cannot activate deferred extent while steps are in flight");
        }
        if !self.all_verified() {
            return Err("all primary ranks must remain verified to activate");
        }
        self.coord = DeferredCoordPhase::Activating;
        Ok(())
    }

    /// Publish `ready_flag = 1` on `rank` while the execution window is quiesced.
    pub fn publish_ready_flag(&mut self, rank: usize) -> std::result::Result<(), &'static str> {
        if self.unmapped || self.coord != DeferredCoordPhase::Activating {
            return Err("ready_flag can only be published during activation barrier");
        }
        if self.pending != 0 {
            return Err("ready_flag cannot flip while steps are in flight");
        }
        if !self.all_verified() {
            return Err("unanimous verification is required before publishing ready_flag");
        }
        let slot = self.ready_flags.get_mut(rank).ok_or("invalid rank")?;
        if *slot != 0 {
            return Err("ready_flag already published on rank");
        }
        *slot = 1;
        Ok(())
    }

    /// Finish the activation barrier once every local rank has published `ready_flag = 1`.
    pub fn finish_activate(&mut self) -> std::result::Result<(), &'static str> {
        if self.unmapped || self.coord != DeferredCoordPhase::Activating || self.pending != 0 {
            return Err("coordinator is not in quiesced activating state");
        }
        if !self.ready_flags.iter().all(|&flag| flag == 1) {
            return Err("every primary rank must publish ready_flag before resuming");
        }
        self.coord = DeferredCoordPhase::Active;
        Ok(())
    }

    /// Abort activation cleanly after rolling every rank's `ready_flag` back to `0`.
    pub fn abort_activate_rolled_back(&mut self) -> std::result::Result<(), &'static str> {
        if self.unmapped || self.coord != DeferredCoordPhase::Activating || self.pending != 0 {
            return Err("coordinator is not in quiesced activating state");
        }
        self.ready_flags.fill(0);
        self.coord = DeferredCoordPhase::Aborted;
        Ok(())
    }

    /// Poison the coordinator after a `ready_flag` rollback failure leaves per-rank flags torn.
    pub fn poison_torn_rollback(&mut self) -> std::result::Result<(), &'static str> {
        if self.unmapped || self.coord != DeferredCoordPhase::Activating || self.pending != 0 {
            return Err("coordinator is not in quiesced activating state");
        }
        if !self.ready_flags.iter().any(|&flag| flag == 1) {
            return Err("torn rollback poison requires at least one published ready_flag");
        }
        self.coord = DeferredCoordPhase::Poisoned;
        Ok(())
    }

    /// Unmap `target_allocation` on shutdown after confirming zero in-flight steps and zero
    /// active background hydration workers.
    pub fn unmap(&mut self) -> std::result::Result<(), &'static str> {
        if !self.can_unmap() {
            return Err("cannot unmap deferred extent while reading, verifying, or in flight");
        }
        self.unmapped = true;
        Ok(())
    }
}

#[cfg(feature = "runtime-core")]
const HYDRATE_CHUNK_BYTES: usize = 4 << 20;
#[cfg(feature = "runtime-core")]
const REGISTER_CHUNK_BYTES: usize = 512 << 20;

/// One authenticated backing extent slice hydrated sequentially into a deferred target buffer.
#[cfg(feature = "runtime-core")]
pub struct DeferredExtentSource {
    /// Direct-I/O file descriptor when opened with `O_DIRECT` (Linux) or unbuffered I/O.
    pub direct_file: Option<File>,
    /// Optional path used to open a buffered fallback descriptor when `O_DIRECT` is unsupported
    /// by the filesystem or when an extent offset/tail is not page-aligned.
    pub fallback_path: Option<PathBuf>,
    /// Optional pre-opened buffered file descriptor (used when no filesystem path is provided).
    pub fallback_file: Option<File>,
    /// Byte offset inside the backing file.
    pub offset: u64,
    /// Number of bytes to hydrate from this slice.
    pub nbytes: u64,
}

/// Target storage for a 4-byte little-endian `uint32` `ready_flag`.
#[cfg(feature = "runtime-core")]
pub enum DeferredFlagTarget {
    /// Fixed 4-byte aligned `Memory::MappedHost` virtual address.
    MappedHost(usize),
    /// Fixed 4-byte aligned `Memory::Device` virtual address updated via `cuMemcpyHtoD_v2`.
    Device {
        address: u64,
        driver: Arc<Driver>,
        context: Handle,
    },
    #[cfg(test)]
    TestHook(Arc<dyn Fn(u32) -> Result<()> + Send + Sync>),
}

// SAFETY: CUDA contexts and fixed allocation addresses remain valid for the owner lifetime
// enforced by `NativeResources` draining and joining deferred handles before teardown.
#[cfg(feature = "runtime-core")]
unsafe impl Send for DeferredFlagTarget {}
#[cfg(feature = "runtime-core")]
unsafe impl Sync for DeferredFlagTarget {}

#[cfg(feature = "runtime-core")]
impl DeferredFlagTarget {
    unsafe fn write_u32(&self, value: u32) -> Result<()> {
        match self {
            Self::MappedHost(addr) => {
                // SAFETY: Schema validation guarantees `*addr` is a 4-byte aligned, in-bounds
                // fixed `Memory::MappedHost` allocation live until teardown joins all workers.
                unsafe {
                    (*(*addr as *const AtomicU32)).store(value, Ordering::Release);
                }
                Ok(())
            }
            Self::Device {
                address,
                driver,
                context,
            } => {
                // SAFETY: Caller invokes this either during initialization before serving or at
                // a quiesced step boundary (`pending == 0`) while `context` and `address` are live.
                unsafe {
                    let mut prev = null_mut();
                    let had_prev = (driver.context_get)(&mut prev) == 0;
                    driver.check("cuCtxSetCurrent", (driver.context_set)(*context))?;
                    let status = (driver.upload)(
                        *address,
                        (&value as *const u32).cast::<c_void>(),
                        std::mem::size_of::<u32>(),
                    );
                    let sync_status = if status == 0 {
                        (driver.context_sync)()
                    } else {
                        status
                    };
                    if had_prev && prev != *context {
                        let _ = (driver.context_set)(prev);
                    }
                    driver.check("cuMemcpyHtoD_v2(deferred_ready_flag)", status)?;
                    driver.check("cuCtxSynchronize(deferred_ready_flag)", sync_status)?;
                }
                Ok(())
            }
            #[cfg(test)]
            Self::TestHook(hook) => hook(value),
        }
    }
}

/// CUDA registration contract for a deferred `Memory::MappedHost` target allocation.
#[cfg(feature = "runtime-core")]
pub struct DeferredCudaRegistration {
    pub driver: Arc<Driver>,
    pub context: Handle,
    /// True on integrated unified-memory GPUs (e.g., GB10/SM121) where `mlock` prevents GPU page faults.
    pub integrated: bool,
    /// True when `MappedHost` is backed by CUDA VMM (e.g., Windows WDDM) and already GPU-mapped.
    pub host_vmm: bool,
    /// `CU_MEMHOSTREGISTER_*` flags (`DEVICEMAP` or `DEVICEMAP | PORTABLE`).
    pub flags: u32,
}

// SAFETY: CUDA context handles can be bound across threads via `cuCtxSetCurrent`, and teardown
// joins the background loader and unregisters chunks before releasing `NativeResources`.
#[cfg(feature = "runtime-core")]
unsafe impl Send for DeferredCudaRegistration {}
#[cfg(feature = "runtime-core")]
unsafe impl Sync for DeferredCudaRegistration {}

/// Specification for one rank's deferred extent hydration worker.
#[cfg(feature = "runtime-core")]
pub struct DeferredExtentSpec {
    pub channel: String,
    pub rank: usize,
    pub target_address: usize,
    pub target_nbytes: usize,
    pub ready_flag: DeferredFlagTarget,
    pub host_ready_flag: Option<usize>,
    pub assembled_sha256: [u8; 32],
    pub sources: Vec<DeferredExtentSource>,
    pub cuda: Option<DeferredCudaRegistration>,
}

/// Lock-free telemetry snapshot for one deferred extent handle.
#[cfg(feature = "runtime-core")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeferredExtentSnapshot {
    pub channel: String,
    pub rank: usize,
    pub phase: RankHydrationPhase,
    pub ready_flag: u32,
    pub bytes_hydrated: u64,
    pub total_bytes: u64,
    pub error: Option<String>,
}

#[cfg(feature = "runtime-core")]
struct DeferredWorkerState {
    sources: Option<Vec<DeferredExtentSource>>,
    worker: Option<JoinHandle<()>>,
    registered_chunks: Vec<u64>,
    #[cfg(unix)]
    mlocked: bool,
    error: Option<String>,
}

/// Per-rank owner for post-READY asynchronous extent hydration, SHA-256 verification, CUDA host
/// registration, and clean cancel/join teardown.
#[cfg(feature = "runtime-core")]
pub struct DeferredExtentHandle {
    channel: String,
    rank: usize,
    target_address: usize,
    target_nbytes: usize,
    total_bytes: u64,
    ready_flag: DeferredFlagTarget,
    host_ready_flag: Option<usize>,
    assembled_sha256: [u8; 32],
    cuda: Option<DeferredCudaRegistration>,
    phase: AtomicU8,
    ready_published: AtomicU32,
    bytes_hydrated: AtomicU64,
    started: AtomicBool,
    cancel: AtomicBool,
    #[cfg(test)]
    inject_hydration_panic: AtomicBool,
    state: Mutex<DeferredWorkerState>,
    phase_cv: Condvar,
}

// SAFETY: `target_address`, `ready_flag`, and `host_ready_flag` remain valid until `stop_and_join`
// completes during `NativeResources` teardown before `munmap` / context destruction.
#[cfg(feature = "runtime-core")]
unsafe impl Send for DeferredExtentHandle {}
#[cfg(feature = "runtime-core")]
unsafe impl Sync for DeferredExtentHandle {}

#[cfg(feature = "runtime-core")]
impl DeferredExtentHandle {
    /// Validate bounds, initialize `ready_flag = 0` (and optional `host_ready_flag = 0`), and
    /// construct an unstarted handle ready for post-READY `start()`.
    ///
    /// # Safety
    /// `spec.target_address..spec.target_address + spec.target_nbytes`, `spec.ready_flag`, and
    /// `spec.host_ready_flag` must remain valid and unaliased until `stop_and_join` completes.
    pub unsafe fn new(spec: DeferredExtentSpec) -> Result<Arc<Self>> {
        let mut total_bytes = 0u64;
        for src in &spec.sources {
            total_bytes = total_bytes.checked_add(src.nbytes).ok_or_else(|| {
                Error::execution(ExecutionError::Manifest, "deferred extent size overflow")
            })?;
        }
        if total_bytes > spec.target_nbytes as u64 {
            return Err(Error::execution(
                ExecutionError::Manifest,
                format!(
                    "deferred extent channel {:?} total bytes ({total_bytes}) exceed target allocation ({})",
                    spec.channel, spec.target_nbytes
                ),
            ));
        }
        if spec.target_nbytes > 0 && spec.target_address == 0 {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "deferred extent target address must be non-null",
            ));
        }
        if let Some(host_flag) = spec.host_ready_flag
            && (host_flag == 0 || (host_flag % 4) != 0)
        {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "deferred extent host_ready_flag must be non-null and 4-byte aligned",
            ));
        }
        // Guarantee serving starts with ready_flag == 0 before any step launches.
        unsafe {
            spec.ready_flag.write_u32(0)?;
            if let Some(host_flag) = spec.host_ready_flag {
                (*(host_flag as *const AtomicU32)).store(0, Ordering::Release);
            }
        }
        Ok(Arc::new(Self {
            channel: spec.channel,
            rank: spec.rank,
            target_address: spec.target_address,
            target_nbytes: spec.target_nbytes,
            total_bytes,
            ready_flag: spec.ready_flag,
            host_ready_flag: spec.host_ready_flag,
            assembled_sha256: spec.assembled_sha256,
            cuda: spec.cuda,
            phase: AtomicU8::new(RankHydrationPhase::Unloaded as u8),
            ready_published: AtomicU32::new(0),
            bytes_hydrated: AtomicU64::new(0),
            started: AtomicBool::new(false),
            cancel: AtomicBool::new(false),
            #[cfg(test)]
            inject_hydration_panic: AtomicBool::new(false),
            state: Mutex::new(DeferredWorkerState {
                sources: Some(spec.sources),
                worker: None,
                registered_chunks: Vec::new(),
                #[cfg(unix)]
                mlocked: false,
                error: None,
            }),
            phase_cv: Condvar::new(),
        }))
    }

    pub fn channel(&self) -> &str {
        &self.channel
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn phase(&self) -> RankHydrationPhase {
        RankHydrationPhase::from_u8(self.phase.load(Ordering::Acquire))
    }

    pub fn ready_flag_published(&self) -> u32 {
        self.ready_published.load(Ordering::Acquire)
    }

    pub fn snapshot(&self) -> DeferredExtentSnapshot {
        let error = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .error
            .clone();
        DeferredExtentSnapshot {
            channel: self.channel.clone(),
            rank: self.rank,
            phase: self.phase(),
            ready_flag: self.ready_flag_published(),
            bytes_hydrated: self.bytes_hydrated.load(Ordering::Relaxed),
            total_bytes: self.total_bytes,
            error,
        }
    }

    /// Spawn the bounded background hydration thread after HTTP READY. Idempotent.
    ///
    /// Serialized with [`Self::cancel_and_join`] via `self.state` so a concurrent teardown can
    /// never miss a newly spawned worker thread before `munmap`.
    pub fn start(self: &Arc<Self>) -> Result<()> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.started.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        if self.cancel.load(Ordering::Acquire) {
            guard.sources = None;
            if guard.error.is_none() {
                guard.error = Some("deferred extent hydration cancelled before start".into());
            }
            self.phase
                .store(RankHydrationPhase::FailedClosed as u8, Ordering::Release);
            self.phase_cv.notify_all();
            return Ok(());
        }
        let sources = guard.sources.take().unwrap_or_default();
        self.phase
            .store(RankHydrationPhase::Reading as u8, Ordering::Release);
        let handle_ref = Arc::clone(self);
        let join = thread::Builder::new()
            .name(format!("flare-deferred-r{}", self.rank))
            .spawn(move || {
                handle_ref.run_hydration(sources);
            })
            .map_err(|e| {
                let message = format!("spawn deferred hydration thread failed: {e}");
                if guard.error.is_none() {
                    guard.error = Some(message.clone());
                }
                self.phase
                    .store(RankHydrationPhase::FailedClosed as u8, Ordering::Release);
                self.phase_cv.notify_all();
                Error::execution(ExecutionError::Manifest, message)
            })?;
        guard.worker = Some(join);
        Ok(())
    }

    /// Publish `ready_flag = 1` (and `host_ready_flag = 1` if declared).
    ///
    /// Called exclusively by [`DeferredExtentGate`] at a quiesced step boundary (`pending == 0`)
    /// after every rank in the channel reached [`RankHydrationPhase::Verified`].
    pub(crate) fn publish_ready_flag(&self) -> Result<()> {
        if self.phase() != RankHydrationPhase::Verified {
            return Err(Error::execution(
                ExecutionError::Manifest,
                format!(
                    "cannot publish deferred ready_flag on channel {:?} rank {} in phase {:?}",
                    self.channel,
                    self.rank,
                    self.phase()
                ),
            ));
        }
        // SAFETY: Called only while target buffer and flag storage are live and no steps are in flight.
        unsafe {
            self.ready_flag.write_u32(1)?;
            if let Some(host_flag) = self.host_ready_flag {
                (*(host_flag as *const AtomicU32)).store(1, Ordering::Release);
            }
        }
        self.ready_published.store(1, Ordering::Release);
        Ok(())
    }

    /// Join the hydration worker and release its registrations after every GPU consumer drains.
    /// The resource owner must retain the handle and its storage on an unconfirmed drain.
    pub fn stop_and_join(&self) {
        self.cancel_and_join();
        self.unregister_cuda_resources();
    }

    /// Stop host I/O without releasing registrations that outstanding GPU work may reference.
    pub(crate) fn cancel_and_join(&self) {
        self.cancel.store(true, Ordering::Release);
        let worker = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.sources = None;
            guard.worker.take()
        };
        if let Some(handle) = worker {
            let _ = handle.join();
        }
    }

    fn record_failure(&self, message: String) {
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.error.is_none() {
                guard.error = Some(message);
            }
            self.phase
                .store(RankHydrationPhase::FailedClosed as u8, Ordering::Release);
        }
        self.phase_cv.notify_all();
    }

    fn run_hydration(&self, sources: Vec<DeferredExtentSource>) {
        // RAII guard ensures any unexpected unwind transitions non-terminal phases to
        // FailedClosed, releases partial CUDA/mlock registrations, and wakes waiters.
        struct HydrationPanicGuard<'a>(&'a DeferredExtentHandle);
        impl Drop for HydrationPanicGuard<'_> {
            fn drop(&mut self) {
                if !matches!(
                    self.0.phase(),
                    RankHydrationPhase::Verified | RankHydrationPhase::FailedClosed
                ) {
                    self.0.unregister_cuda_resources();
                    self.0
                        .record_failure("deferred extent hydration thread panicked".into());
                }
            }
        }
        let _panic_guard = HydrationPanicGuard(self);

        // Lower background hydration priority so active serving latency stays unaffected.
        crate::os::lower_priority(10);
        #[cfg(test)]
        if self.inject_hydration_panic.load(Ordering::Acquire) {
            panic!("injected deferred hydration worker panic");
        }
        let page_size = runtime_page_size();
        let chunk_cap = align_up_page_size(HYDRATE_CHUNK_BYTES as u64, page_size)
            .unwrap_or(HYDRATE_CHUNK_BYTES as u64) as usize;

        let mut hasher = ring::digest::Context::new(&ring::digest::SHA256);
        let mut written = 0usize;

        for mut src in sources {
            let mut remaining = src.nbytes;
            let mut file_offset = src.offset;
            let mut cached_fallback: Option<File> = src.fallback_file.take();
            let mut direct_disabled = src.direct_file.is_none();

            while remaining > 0 {
                if self.cancel.load(Ordering::Acquire) {
                    self.record_failure("deferred extent hydration cancelled".into());
                    return;
                }
                let to_read = remaining.min(chunk_cap as u64) as usize;
                let Some(end) = written.checked_add(to_read) else {
                    self.record_failure("deferred extent write offset overflow".into());
                    return;
                };
                if end > self.target_nbytes {
                    self.record_failure(
                        "deferred extent bytes exceed target_allocation bounds".into(),
                    );
                    return;
                }
                let dst_addr = self.target_address + written;
                // SAFETY: `target_address..target_address + target_nbytes` is exclusively written
                // by this loader while `ready_flag == 0`, and teardown joins this thread before unmap.
                let dst_slice =
                    unsafe { std::slice::from_raw_parts_mut(dst_addr as *mut u8, to_read) };

                let mut read_done = false;
                if !direct_disabled
                    && is_direct_io_aligned(dst_addr, file_offset, to_read, page_size)
                    && let Some(df) = src.direct_file.as_ref()
                {
                    match read_exact_direct_at(df, dst_slice, file_offset, page_size) {
                        Ok(()) => {
                            read_done = true;
                        }
                        Err(err) if is_direct_alignment_error(&err) => {
                            direct_disabled = true;
                        }
                        Err(err) => {
                            self.record_failure(format!(
                                "deferred extent O_DIRECT read failed at offset {file_offset}: {err}"
                            ));
                            return;
                        }
                    }
                }

                if !read_done {
                    if cached_fallback.is_none()
                        && let Some(path) = src.fallback_path.as_ref()
                    {
                        match File::open(path) {
                            Ok(file) => cached_fallback = Some(file),
                            Err(err) => {
                                self.record_failure(format!(
                                    "open fallback extent file {} failed: {err}",
                                    path.display()
                                ));
                                return;
                            }
                        }
                    }
                    if let Some(fb) = cached_fallback.as_ref() {
                        if let Err(err) = read_exact_at(fb, dst_slice, file_offset) {
                            self.record_failure(format!(
                                "deferred extent buffered read failed at offset {file_offset}: {err}"
                            ));
                            return;
                        }
                        crate::os::release_page_cache_range(fb, file_offset, to_read as u64);
                    } else if let Some(df) = src.direct_file.as_ref() {
                        if let Err(err) =
                            read_direct_via_bounce(df, dst_slice, file_offset, page_size)
                        {
                            self.record_failure(format!(
                                "deferred extent direct bounce read failed at offset {file_offset}: {err}"
                            ));
                            return;
                        }
                    } else {
                        self.record_failure("deferred extent source has no readable file".into());
                        return;
                    }
                }

                hasher.update(dst_slice);
                written = end;
                remaining -= to_read as u64;
                let Some(next_offset) = file_offset.checked_add(to_read as u64) else {
                    self.record_failure("deferred extent file offset overflow".into());
                    return;
                };
                file_offset = next_offset;
                self.bytes_hydrated
                    .fetch_add(to_read as u64, Ordering::Relaxed);
            }
        }

        if self.cancel.load(Ordering::Acquire) {
            self.record_failure("deferred extent hydration cancelled".into());
            return;
        }
        if written as u64 != self.total_bytes {
            self.record_failure(format!(
                "deferred extent short read: hydrated {written} of {} bytes",
                self.total_bytes
            ));
            return;
        }

        self.phase
            .store(RankHydrationPhase::Verifying as u8, Ordering::Release);

        let actual = hasher.finish();
        if actual.as_ref() != self.assembled_sha256.as_slice() {
            self.record_failure(format!(
                "deferred extent SHA-256 mismatch on channel {:?} rank {}",
                self.channel, self.rank
            ));
            return;
        }

        if let Some(cuda) = self.cuda.as_ref()
            && let Err(err) = self.register_target_cuda(cuda)
        {
            self.record_failure(err);
            return;
        }

        if self.cancel.load(Ordering::Acquire) {
            self.unregister_cuda_resources();
            self.record_failure("deferred extent hydration cancelled before verify".into());
            return;
        }

        {
            let _guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            self.phase
                .store(RankHydrationPhase::Verified as u8, Ordering::Release);
        }
        self.phase_cv.notify_all();
    }

    fn register_target_cuda(&self, cuda: &DeferredCudaRegistration) -> std::result::Result<(), String> {
        if cuda.host_vmm || self.target_nbytes == 0 {
            return Ok(());
        }
        let result = (|| -> std::result::Result<(), String> {
            #[cfg(unix)]
            {
                if cuda.integrated {
                    let rc = unsafe {
                        libc::mlock(self.target_address as *const c_void, self.target_nbytes)
                    };
                    if rc != 0 {
                        let err = io::Error::last_os_error();
                        return Err(format!(
                            "deferred extent mlock({} bytes) failed: {err}; raise RLIMIT_MEMLOCK",
                            self.target_nbytes
                        ));
                    }
                    let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    guard.mlocked = true;
                }
            }
            let chunks = registration_chunks(self.target_address as u64, self.target_nbytes);
            unsafe {
                let mut prev = null_mut();
                let had_prev = (cuda.driver.context_get)(&mut prev) == 0;
                if let Err(err) = cuda
                    .driver
                    .check("cuCtxSetCurrent", (cuda.driver.context_set)(cuda.context))
                {
                    return Err(err.to_string());
                }
                let inner = (|| -> std::result::Result<(), String> {
                    for (chunk_addr, chunk_bytes) in chunks {
                        if self.cancel.load(Ordering::Acquire) {
                            return Err("deferred extent CUDA registration cancelled".into());
                        }
                        cuda.driver
                            .check(
                                "cuMemHostRegister_v2(deferred_extent)",
                                (cuda.driver.host_register)(
                                    chunk_addr as Handle,
                                    chunk_bytes,
                                    cuda.flags,
                                ),
                            )
                            .map_err(|e| e.to_string())?;
                        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        guard.registered_chunks.push(chunk_addr);
                    }
                    let mut gpu = 0u64;
                    cuda.driver
                        .check(
                            "cuMemHostGetDevicePointer_v2(deferred_extent)",
                            (cuda.driver.host_device)(&mut gpu, self.target_address as Handle, 0),
                        )
                        .map_err(|e| e.to_string())?;
                    if gpu != self.target_address as u64 {
                        return Err(format!(
                            "deferred extent mapped host device pointer {gpu:#x} differs from recorded address {:#x}",
                            self.target_address
                        ));
                    }
                    Ok(())
                })();
                if had_prev && prev != cuda.context {
                    let _ = (cuda.driver.context_set)(prev);
                }
                inner
            }
        })();
        if result.is_err() {
            self.unregister_cuda_resources();
        }
        result
    }

    fn unregister_cuda_resources(&self) {
        let (chunks, mlocked) = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let chunks = std::mem::take(&mut guard.registered_chunks);
            #[cfg(unix)]
            let mlocked = std::mem::replace(&mut guard.mlocked, false);
            #[cfg(not(unix))]
            let mlocked = false;
            (chunks, mlocked)
        };
        if !chunks.is_empty()
            && let Some(cuda) = self.cuda.as_ref()
        {
            unsafe {
                let mut prev = null_mut();
                let had_prev = (cuda.driver.context_get)(&mut prev) == 0;
                if (cuda.driver.context_set)(cuda.context) == 0 {
                    for chunk_addr in chunks.into_iter().rev() {
                        let _ = (cuda.driver.host_unregister)(chunk_addr as Handle);
                    }
                }
                if had_prev && prev != cuda.context {
                    let _ = (cuda.driver.context_set)(prev);
                }
            }
        }
        #[cfg(unix)]
        if mlocked && self.target_nbytes > 0 {
            unsafe {
                let _ = libc::munlock(self.target_address as *const c_void, self.target_nbytes);
            }
        }
        #[cfg(not(unix))]
        let _ = mlocked;
    }
}

#[cfg(feature = "runtime-core")]
impl Drop for DeferredExtentHandle {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

#[cfg(feature = "runtime-core")]
struct ChannelGateEntry {
    coord: DeferredExtentCoordinator,
    handles: Vec<Arc<DeferredExtentHandle>>,
}

/// Step-boundary activation gate coordinating unanimous `ready_flag` flips across all deferred
/// extent channels and local ranks.
#[cfg(feature = "runtime-core")]
pub struct DeferredExtentGate {
    quiescing: AtomicBool,
    all_terminal: AtomicBool,
    poisoned: AtomicBool,
    poison_error: Mutex<Option<String>>,
    channels: Mutex<Vec<ChannelGateEntry>>,
}

#[cfg(feature = "runtime-core")]
impl DeferredExtentGate {
    pub fn new(handles: Vec<Arc<DeferredExtentHandle>>, max_pending: usize) -> Result<Arc<Self>> {
        let mut grouped: BTreeMap<String, Vec<Arc<DeferredExtentHandle>>> = BTreeMap::new();
        for handle in handles {
            grouped
                .entry(handle.channel().to_string())
                .or_default()
                .push(handle);
        }
        let mut channels = Vec::with_capacity(grouped.len());
        for (_, mut group) in grouped {
            group.sort_by_key(|h| h.rank());
            let coord = DeferredExtentCoordinator::new(group.len(), max_pending.max(1))
                .map_err(|e| Error::execution(ExecutionError::Manifest, e))?;
            channels.push(ChannelGateEntry {
                coord,
                handles: group,
            });
        }
        let empty = channels.is_empty();
        Ok(Arc::new(Self {
            quiescing: AtomicBool::new(false),
            all_terminal: AtomicBool::new(empty),
            poisoned: AtomicBool::new(false),
            poison_error: Mutex::new(None),
            channels: Mutex::new(channels),
        }))
    }

    /// True if a torn `ready_flag` rollback failure permanently poisoned this gate.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    /// Lock-free check used by `RankExecutor::can_submit_step` to pause new step launches while
    /// draining in-flight steps for a deferred-extent activation barrier or after rollback poison.
    pub fn should_quiesce(&self) -> bool {
        self.quiescing.load(Ordering::Acquire) || self.poisoned.load(Ordering::Acquire)
    }

    /// Poll background hydration progress, synchronize pending step count, and publish
    /// `ready_flag = 1` unanimously across ranks only when `outstanding == 0`.
    ///
    /// Returns `Err(...)` and permanently poisons the gate if rolling back a partially published
    /// `ready_flag` fails, preventing the executor from resuming with asymmetric per-rank flags.
    pub fn poll_step_boundary(&self, outstanding: usize) -> Result<bool> {
        if self.poisoned.load(Ordering::Acquire) {
            let detail = self
                .poison_error
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
                .unwrap_or_else(|| "deferred extent gate poisoned by torn ready_flag rollback".into());
            return Err(Error::execution(ExecutionError::Manifest, detail));
        }
        if self.all_terminal.load(Ordering::Acquire) {
            return Ok(false);
        }
        let mut channels = self.channels.lock().unwrap_or_else(|e| e.into_inner());
        let mut any_activated = false;
        let mut any_quiescing = false;
        let mut every_terminal = true;

        for entry in channels.iter_mut() {
            // Reconcile coordinator pending count against live executor outstanding frames.
            while entry.coord.pending_steps() > outstanding {
                let _ = entry.coord.complete_step();
            }
            while entry.coord.pending_steps() < outstanding
                && !matches!(
                    entry.coord.coord_phase(),
                    DeferredCoordPhase::WaitingQuiesce
                        | DeferredCoordPhase::Activating
                        | DeferredCoordPhase::Poisoned
                )
            {
                if entry.coord.submit_step().is_err() {
                    break;
                }
            }

            // Mirror lock-free worker phases into the coordinator state machine.
            for (rank_idx, handle) in entry.handles.iter().enumerate() {
                let target = handle.phase();
                let current = entry
                    .coord
                    .phase(rank_idx)
                    .unwrap_or(RankHydrationPhase::Unloaded);
                if target == current {
                    continue;
                }
                match target {
                    RankHydrationPhase::Unloaded => {}
                    RankHydrationPhase::Reading => {
                        if current == RankHydrationPhase::Unloaded {
                            let _ = entry.coord.begin_read(rank_idx);
                        }
                    }
                    RankHydrationPhase::Verifying => {
                        if current == RankHydrationPhase::Unloaded {
                            let _ = entry.coord.begin_read(rank_idx);
                        }
                        let _ = entry.coord.begin_verify(rank_idx);
                    }
                    RankHydrationPhase::Verified => {
                        if current == RankHydrationPhase::Unloaded {
                            let _ = entry.coord.begin_read(rank_idx);
                        }
                        if matches!(
                            entry.coord.phase(rank_idx),
                            Some(RankHydrationPhase::Reading)
                        ) {
                            let _ = entry.coord.begin_verify(rank_idx);
                        }
                        let _ = entry.coord.mark_verified(rank_idx);
                    }
                    RankHydrationPhase::FailedClosed => {
                        if current == RankHydrationPhase::Unloaded {
                            let _ = entry.coord.begin_read(rank_idx);
                        }
                        let _ = entry.coord.mark_failed_closed(rank_idx);
                    }
                }
            }

            if entry.coord.coord_phase() == DeferredCoordPhase::Idle && entry.coord.all_verified() {
                let _ = entry.coord.request_quiesce();
            }

            if entry.coord.coord_phase() == DeferredCoordPhase::WaitingQuiesce
                && outstanding == 0
                && entry.coord.begin_activate().is_ok()
            {
                let mut publish_failed = false;
                let mut published_count = 0usize;
                for (rank_idx, handle) in entry.handles.iter().enumerate() {
                    if let Err(err) = handle.publish_ready_flag() {
                        handle.record_failure(format!("publish ready_flag failed: {err}"));
                        publish_failed = true;
                        break;
                    }
                    published_count = rank_idx + 1;
                    if entry.coord.publish_ready_flag(rank_idx).is_err() {
                        publish_failed = true;
                        break;
                    }
                }
                if publish_failed {
                    // Roll back every previously published rank's ready_flag before resuming steps.
                    let mut rollback_errors = Vec::new();
                    for handle in &entry.handles[..published_count] {
                        if let Err(rb_err) = unsafe { handle.ready_flag.write_u32(0) } {
                            handle.record_failure(format!("rollback ready_flag failed: {rb_err}"));
                            rollback_errors.push(format!(
                                "channel {:?} rank {}: {rb_err}",
                                handle.channel, handle.rank
                            ));
                        } else {
                            if let Some(host_flag) = handle.host_ready_flag {
                                unsafe {
                                    (*(host_flag as *const AtomicU32)).store(0, Ordering::Release);
                                }
                            }
                            handle.ready_published.store(0, Ordering::Release);
                        }
                    }
                    if !rollback_errors.is_empty() {
                        let _ = entry.coord.poison_torn_rollback();
                        let detail = format!(
                            "torn deferred-extent ready_flag rollback failed ({}); poisoning executor",
                            rollback_errors.join("; ")
                        );
                        *self.poison_error.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(detail.clone());
                        self.poisoned.store(true, Ordering::Release);
                        self.quiescing.store(true, Ordering::Release);
                        self.all_terminal.store(false, Ordering::Release);
                        return Err(Error::execution(ExecutionError::Manifest, detail));
                    }
                    let _ = entry.coord.abort_activate_rolled_back();
                } else if entry.coord.finish_activate().is_ok() {
                    any_activated = true;
                }
            }

            let phase = entry.coord.coord_phase();
            if matches!(
                phase,
                DeferredCoordPhase::WaitingQuiesce
                    | DeferredCoordPhase::Activating
                    | DeferredCoordPhase::Poisoned
            ) {
                any_quiescing = true;
            }
            if !matches!(phase, DeferredCoordPhase::Active | DeferredCoordPhase::Aborted) {
                every_terminal = false;
            }
        }

        self.quiescing.store(any_quiescing, Ordering::Release);
        self.all_terminal.store(every_terminal, Ordering::Release);
        Ok(any_activated)
    }

    /// Snapshot all deferred extent channels for Prometheus telemetry and health diagnostics.
    pub fn snapshots(&self) -> Vec<DeferredExtentSnapshot> {
        let channels = self.channels.lock().unwrap_or_else(|e| e.into_inner());
        channels
            .iter()
            .flat_map(|entry| entry.handles.iter().map(|h| h.snapshot()))
            .collect()
    }

    /// Release registrations only after coordinated GPU drain; otherwise retain every handle.
    /// The caller must also retain the allocation and context owners on failed drain.
    pub(crate) fn finish_shutdown(self: Arc<Self>, shutdown: &crate::Shutdown) {
        if shutdown.drained {
            self.stop_all();
        } else {
            std::mem::forget(self);
        }
    }

    /// Stop loaders and release registrations after all GPU consumers have drained.
    pub fn stop_all(&self) {
        let handles: Vec<Arc<DeferredExtentHandle>> = {
            let channels = self.channels.lock().unwrap_or_else(|e| e.into_inner());
            channels
                .iter()
                .flat_map(|entry| entry.handles.iter().cloned())
                .collect()
        };
        for handle in handles {
            handle.stop_and_join();
        }
        let mut channels = self.channels.lock().unwrap_or_else(|e| e.into_inner());
        for entry in channels.iter_mut() {
            while entry.coord.pending_steps() > 0 {
                let _ = entry.coord.complete_step();
            }
            for (rank_idx, handle) in entry.handles.iter().enumerate() {
                if handle.phase() == RankHydrationPhase::FailedClosed
                    && matches!(
                        entry.coord.phase(rank_idx),
                        Some(RankHydrationPhase::Reading | RankHydrationPhase::Verifying)
                    )
                {
                    let _ = entry.coord.mark_failed_closed(rank_idx);
                }
            }
            let _ = entry.coord.unmap();
        }
        self.quiescing.store(false, Ordering::Release);
        if !self.poisoned.load(Ordering::Acquire) {
            self.all_terminal.store(true, Ordering::Release);
        }
    }
}

#[cfg(feature = "runtime-core")]
fn registration_chunks(span_addr: u64, span_bytes: usize) -> Vec<(u64, usize)> {
    let mut chunks = Vec::new();
    let Some(span_end) = span_addr.checked_add(span_bytes as u64) else {
        return chunks;
    };
    let align = REGISTER_CHUNK_BYTES as u64;
    let mut cur = span_addr;
    while cur < span_end {
        let next_aligned = cur.saturating_add(align) & !(align - 1);
        let next = if next_aligned > cur {
            next_aligned.min(span_end)
        } else {
            span_end
        };
        chunks.push((cur, (next - cur) as usize));
        cur = next;
    }
    chunks
}

#[cfg(feature = "runtime-core")]
fn is_direct_alignment_error(err: &io::Error) -> bool {
    #[cfg(unix)]
    {
        err.raw_os_error() == Some(libc::EINVAL) || err.kind() == io::ErrorKind::InvalidInput
    }
    #[cfg(not(unix))]
    {
        err.kind() == io::ErrorKind::InvalidInput
    }
}

#[cfg(feature = "runtime-core")]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;

    while !buf.is_empty() {
        #[cfg(unix)]
        let n = file.read_at(buf, offset)?;
        #[cfg(windows)]
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF while reading deferred extent",
            ));
        }
        buf = &mut buf[n..];
        offset = offset.checked_add(n as u64).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "deferred extent read offset overflow",
            )
        })?;
    }
    Ok(())
}

/// Page-aligned direct read that never re-issues an unaligned `O_DIRECT` `pread` after a
/// sub-page short read; triggers caller fallback to buffered I/O via `InvalidInput`.
#[cfg(feature = "runtime-core")]
fn read_exact_direct_at(
    file: &File,
    mut buf: &mut [u8],
    mut offset: u64,
    page_size: u64,
) -> io::Result<()> {
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;

    let mask = page_size - 1;
    while !buf.is_empty() {
        #[cfg(unix)]
        let n = file.read_at(buf, offset)?;
        #[cfg(windows)]
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF while reading deferred extent",
            ));
        }
        if n < buf.len() && ((n as u64) & mask) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "sub-page O_DIRECT short read before target end",
            ));
        }
        buf = &mut buf[n..];
        offset = offset.checked_add(n as u64).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "deferred extent direct read offset overflow",
            )
        })?;
    }
    Ok(())
}

/// Read an unaligned slice from an `O_DIRECT` file using a runtime-page-aligned bounce allocation.
#[cfg(feature = "runtime-core")]
fn read_direct_via_bounce(
    file: &File,
    dst: &mut [u8],
    file_offset: u64,
    page_size: u64,
) -> io::Result<()> {
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;

    read_direct_via_bounce_with_reader(
        |slice, off| {
            #[cfg(unix)]
            {
                file.read_at(slice, off)
            }
            #[cfg(windows)]
            {
                file.seek_read(slice, off)
            }
        },
        dst,
        file_offset,
        page_size,
    )
}

#[cfg(feature = "runtime-core")]
fn read_direct_via_bounce_with_reader<R>(
    mut read_at: R,
    dst: &mut [u8],
    file_offset: u64,
    page_size: u64,
) -> io::Result<()>
where
    R: FnMut(&mut [u8], u64) -> io::Result<usize>,
{
    if page_size < 4096 || !page_size.is_power_of_two() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid page size for direct bounce read",
        ));
    }
    if dst.is_empty() {
        return Ok(());
    }
    let mask = page_size - 1;
    let aligned_start = file_offset & !mask;
    let lead = (file_offset - aligned_start) as usize;
    let end_offset = file_offset
        .checked_add(dst.len() as u64)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "aligned read offset overflow"))?;
    let aligned_end = align_up_page_size(end_offset, page_size)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "aligned read size overflow"))?;
    let total_aligned = usize::try_from(aligned_end - aligned_start)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "aligned read size too large"))?;
    let needed = lead
        .checked_add(dst.len())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "aligned bounce length overflow"))?;

    let bounce_addr = crate::os::allocate_aligned(total_aligned)?;
    struct AlignedFree(usize, usize);
    impl Drop for AlignedFree {
        fn drop(&mut self) {
            unsafe {
                crate::os::unmap_host(self.0, self.1);
            }
        }
    }
    let _guard = AlignedFree(bounce_addr, total_aligned);
    let bounce = unsafe { std::slice::from_raw_parts_mut(bounce_addr as *mut u8, total_aligned) };

    let mut read_total = 0usize;
    while read_total < needed {
        let next_off = aligned_start
            .checked_add(read_total as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "bounce offset overflow"))?;
        let slice = &mut bounce[read_total..];
        let n = read_at(slice, next_off)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF during aligned direct bounce read",
            ));
        }
        let Some(after) = read_total.checked_add(n) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "bounce read total overflow",
            ));
        };
        if after >= needed {
            let _ = after;
            break;
        }
        // Keep subsequent O_DIRECT reads page-aligned by rounding sub-page short reads down to
        // page boundaries; if fewer than one page was returned before `needed`, fail closed.
        let aligned_n = ((n as u64) & !mask) as usize;
        if aligned_n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "sub-page short read before target end during aligned direct bounce read",
            ));
        }
        read_total += aligned_n;
    }
    dst.copy_from_slice(&bounce[lead..needed]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn project_two_ranks(state: &DeferredExtentCoordinator, mid_step_flip: bool) -> [u64; 8] {
        [
            state.phases[0] as u64,
            state.phases[1] as u64,
            state.ready_flags[0] as u64,
            state.ready_flags[1] as u64,
            state.coord as u64,
            state.pending as u64,
            u64::from(state.unmapped),
            u64::from(mid_step_flip),
        ]
    }

    #[test]
    fn align_up_page_size_supports_4k_and_64k_pages() {
        // 4 KiB x86_64 pages.
        assert_eq!(align_up_page_size(0, 4096), Some(0));
        assert_eq!(align_up_page_size(1, 4096), Some(4096));
        assert_eq!(align_up_page_size(4096, 4096), Some(4096));
        assert_eq!(align_up_page_size(4097, 4096), Some(8192));
        // 64 KiB aarch64 / Grace pages.
        assert_eq!(align_up_page_size(0, 65536), Some(0));
        assert_eq!(align_up_page_size(1, 65536), Some(65536));
        assert_eq!(align_up_page_size(4096, 65536), Some(65536));
        assert_eq!(align_up_page_size(65536, 65536), Some(65536));
        assert_eq!(align_up_page_size(65537, 65536), Some(131072));
        // Invalid page sizes and overflow rejected.
        assert_eq!(align_up_page_size(1, 2048), None);
        assert_eq!(align_up_page_size(1, 6000), None);
        assert_eq!(align_up_page_size(u64::MAX, 65536), None);
        // Alignment predicate enforces runtime page size (4 KiB vs 64 KiB).
        assert!(is_direct_io_aligned(0x10000, 0x20000, 0x10000, 65536));
        assert!(!is_direct_io_aligned(0x1000, 0x20000, 0x10000, 65536));
        assert!(!is_direct_io_aligned(0x10000, 0x1000, 0x10000, 65536));
        assert!(!is_direct_io_aligned(0x10000, 0x20000, 0x1000, 65536));
        assert!(is_direct_io_aligned(0x1000, 0x2000, 0x1000, 4096));
    }

    #[test]
    fn deferred_extent_coordinator_matches_lifecycle_model() {
        let start = DeferredExtentCoordinator::new(2, 2).unwrap();
        let mut visited: BTreeSet<[u64; 8]> = BTreeSet::new();
        let mut queue: std::collections::VecDeque<DeferredExtentCoordinator> =
            std::collections::VecDeque::new();
        let mut edges: Vec<([u64; 8], [u64; 3], [u64; 8])> = Vec::new();
        let mut saw_poisoned = false;

        visited.insert(project_two_ranks(&start, false));
        queue.push_back(start);

        while let Some(state) = queue.pop_front() {
            let before = project_two_ranks(&state, false);

            // Runtime safety invariants matching `DeferredExtent.tla`.
            if state.coord_phase() == DeferredCoordPhase::Activating {
                assert_eq!(
                    state.pending_steps(),
                    0,
                    "activation barrier must require zero in-flight steps"
                );
            }
            if state.coord_phase() == DeferredCoordPhase::Poisoned {
                saw_poisoned = true;
                assert_eq!(
                    state.pending_steps(),
                    0,
                    "poisoned coordinator must have zero in-flight steps"
                );
                let mut probe = state.clone();
                assert!(
                    probe.submit_step().is_err(),
                    "submit_step must reject after torn rollback poison"
                );
            }
            let unanimously_verified =
                state.phase(0) == Some(RankHydrationPhase::Verified)
                    && state.phase(1) == Some(RankHydrationPhase::Verified);
            for r in 0..2 {
                if state.ready_flag(r) == Some(1) {
                    assert!(
                        unanimously_verified,
                        "ready_flag=1 requires unanimous SHA-256 verification across all primary ranks"
                    );
                }
            }
            if state.pending_steps() > 0 {
                assert_eq!(
                    state.ready_flag(0),
                    state.ready_flag(1),
                    "in-flight step must not observe torn ready_flag across ranks"
                );
            }
            if state.is_unmapped() {
                assert_eq!(state.pending_steps(), 0);
                for r in 0..2 {
                    assert!(
                        !matches!(
                            state.phase(r),
                            Some(RankHydrationPhase::Reading | RankHydrationPhase::Verifying)
                        ),
                        "unmap must wait for active readers and verifiers"
                    );
                }
            }

            // Negative rejection checks on the exact safety guards covered by mutations.
            if state.pending_steps() > 0 {
                let mut probe = state.clone();
                assert!(
                    probe.begin_activate().is_err(),
                    "begin_activate must reject while steps are in flight"
                );
                assert!(
                    probe.publish_ready_flag(0).is_err(),
                    "publish_ready_flag must reject while steps are in flight"
                );
                assert!(
                    probe.unmap().is_err(),
                    "unmap must reject while steps are in flight"
                );
            }
            if !unanimously_verified {
                let mut probe = state.clone();
                assert!(
                    probe.request_quiesce().is_err(),
                    "request_quiesce must require unanimous verification across all primary ranks"
                );
            }
            if (0..2).any(|r| {
                matches!(
                    state.phase(r),
                    Some(RankHydrationPhase::Reading | RankHydrationPhase::Verifying)
                )
            }) {
                let mut probe = state.clone();
                assert!(
                    probe.unmap().is_err(),
                    "unmap must reject while any rank is reading or verifying"
                );
            }

            let mut try_step =
                |action: [u64; 3], next: std::result::Result<DeferredExtentCoordinator, _>| {
                    if let Ok(after_state) = next {
                        let after = project_two_ranks(&after_state, false);
                        edges.push((before, action, after));
                        if visited.insert(after) {
                            queue.push_back(after_state);
                        }
                    }
                };

            for r in 0..2 {
                let mut s = state.clone();
                try_step([1, r as u64, 0], s.begin_read(r).map(|()| s));
                let mut s = state.clone();
                try_step([2, r as u64, 0], s.begin_verify(r).map(|()| s));
                let mut s = state.clone();
                try_step([3, r as u64, 0], s.mark_verified(r).map(|()| s));
                let mut s = state.clone();
                try_step([4, r as u64, 0], s.mark_failed_closed(r).map(|()| s));
                let mut s = state.clone();
                try_step([9, r as u64, 0], s.publish_ready_flag(r).map(|()| s));
            }
            let mut s = state.clone();
            try_step([5, 0, 0], s.submit_step().map(|()| s));
            let mut s = state.clone();
            try_step([6, 0, 0], s.complete_step().map(|()| s));
            let mut s = state.clone();
            try_step([7, 0, 0], s.request_quiesce().map(|()| s));
            let mut s = state.clone();
            try_step([8, 0, 0], s.begin_activate().map(|()| s));
            let mut s = state.clone();
            try_step([10, 0, 0], s.finish_activate().map(|()| s));
            let mut s = state.clone();
            try_step([11, 0, 0], s.unmap().map(|()| s));
            let mut s = state.clone();
            try_step([12, 0, 0], s.abort_activate_rolled_back().map(|()| s));
            let mut s = state.clone();
            try_step([13, 0, 0], s.poison_torn_rollback().map(|()| s));
        }

        assert!(
            saw_poisoned,
            "state exploration must reach torn-rollback Poisoned state"
        );
        assert!(
            edges.len() >= 200,
            "expected rich deferred-extent state exploration, got {} edges",
            edges.len()
        );
        for (before, action, after) in edges {
            println!("DEFERRED_EXTENT_EDGE [{before:?}, {action:?}, {after:?}]");
        }
    }

    #[cfg(feature = "runtime-core")]
    mod runtime_tests {
        use super::*;
        use std::io::Write;
        use std::sync::atomic::AtomicUsize;
        use std::time::{Duration, Instant};

        fn sha256_bytes(data: &[u8]) -> [u8; 32] {
            let digest = ring::digest::digest(&ring::digest::SHA256, data);
            digest.as_ref().try_into().unwrap()
        }

        fn make_temp_file(name: &str, payload: &[u8]) -> PathBuf {
            let dir = std::env::temp_dir().join(format!(
                "flare-deferred-test-{}-{}",
                std::process::id(),
                name
            ));
            let _ = std::fs::create_dir_all(&dir);
            let path = dir.join("extent.bin");
            let mut file = File::create(&path).unwrap();
            file.write_all(payload).unwrap();
            file.sync_all().unwrap();
            path
        }

        fn wait_until(timeout: Duration, mut pred: impl FnMut() -> bool) -> bool {
            let deadline = Instant::now() + timeout;
            while Instant::now() < deadline {
                if pred() {
                    return true;
                }
                thread::sleep(Duration::from_millis(2));
            }
            pred()
        }

        #[test]
        fn deferred_gate_poisons_and_returns_err_on_torn_ready_flag_rollback_failure() {
            let r0_writes = Arc::new(AtomicUsize::new(0));
            let r0_writes_clone = Arc::clone(&r0_writes);
            let h0 = unsafe {
                DeferredExtentHandle::new(DeferredExtentSpec {
                    channel: "torn".into(),
                    rank: 0,
                    target_address: 0,
                    target_nbytes: 0,
                    ready_flag: DeferredFlagTarget::TestHook(Arc::new(move |val| {
                        let call = r0_writes_clone.fetch_add(1, Ordering::SeqCst);
                        // call 0: init(0) -> Ok; call 1: publish(1) -> Ok; call 2: rollback(0) -> Err
                        if call == 2 && val == 0 {
                            Err(Error::execution(
                                ExecutionError::Manifest,
                                "simulated CUDA driver failure on ready_flag rollback",
                            ))
                        } else {
                            Ok(())
                        }
                    })),
                    host_ready_flag: None,
                    assembled_sha256: sha256_bytes(&[]),
                    sources: Vec::new(),
                    cuda: None,
                })
                .unwrap()
            };
            let h1 = unsafe {
                DeferredExtentHandle::new(DeferredExtentSpec {
                    channel: "torn".into(),
                    rank: 1,
                    target_address: 0,
                    target_nbytes: 0,
                    ready_flag: DeferredFlagTarget::TestHook(Arc::new(move |val| {
                        if val == 1 {
                            Err(Error::execution(
                                ExecutionError::Manifest,
                                "simulated CUDA driver failure on rank 1 publish",
                            ))
                        } else {
                            Ok(())
                        }
                    })),
                    host_ready_flag: None,
                    assembled_sha256: sha256_bytes(&[]),
                    sources: Vec::new(),
                    cuda: None,
                })
                .unwrap()
            };
            let gate = DeferredExtentGate::new(vec![h0.clone(), h1.clone()], 2).unwrap();
            h0.start().unwrap();
            h1.start().unwrap();
            assert!(wait_until(Duration::from_secs(5), || {
                h0.phase() == RankHydrationPhase::Verified
                    && h1.phase() == RankHydrationPhase::Verified
            }));

            let err = gate
                .poll_step_boundary(0)
                .expect_err("torn rollback failure must return Err instead of Ok(false)");
            assert!(
                err.to_string().contains("rollback failed"),
                "unexpected error: {err}"
            );
            assert!(gate.is_poisoned(), "gate must be permanently poisoned");
            assert!(
                gate.should_quiesce(),
                "poisoned gate must block new step submissions"
            );
            assert_eq!(h0.ready_flag_published(), 1);
            // Subsequent boundary polls continue returning Err rather than resuming.
            assert!(gate.poll_step_boundary(0).is_err());

            gate.stop_all();
        }

        #[test]
        fn deferred_gate_aborts_cleanly_when_ready_flag_rollback_succeeds() {
            let r0_flag = Arc::new(AtomicU32::new(99));
            let r0_flag_clone = Arc::clone(&r0_flag);
            let h0 = unsafe {
                DeferredExtentHandle::new(DeferredExtentSpec {
                    channel: "clean_rb".into(),
                    rank: 0,
                    target_address: 0,
                    target_nbytes: 0,
                    ready_flag: DeferredFlagTarget::TestHook(Arc::new(move |val| {
                        r0_flag_clone.store(val, Ordering::Release);
                        Ok(())
                    })),
                    host_ready_flag: None,
                    assembled_sha256: sha256_bytes(&[]),
                    sources: Vec::new(),
                    cuda: None,
                })
                .unwrap()
            };
            let h1 = unsafe {
                DeferredExtentHandle::new(DeferredExtentSpec {
                    channel: "clean_rb".into(),
                    rank: 1,
                    target_address: 0,
                    target_nbytes: 0,
                    ready_flag: DeferredFlagTarget::TestHook(Arc::new(move |val| {
                        if val == 1 {
                            Err(Error::execution(
                                ExecutionError::Manifest,
                                "simulated publish error on rank 1",
                            ))
                        } else {
                            Ok(())
                        }
                    })),
                    host_ready_flag: None,
                    assembled_sha256: sha256_bytes(&[]),
                    sources: Vec::new(),
                    cuda: None,
                })
                .unwrap()
            };
            let gate = DeferredExtentGate::new(vec![h0.clone(), h1.clone()], 2).unwrap();
            h0.start().unwrap();
            h1.start().unwrap();
            assert!(wait_until(Duration::from_secs(5), || {
                h0.phase() == RankHydrationPhase::Verified
                    && h1.phase() == RankHydrationPhase::Verified
            }));

            assert!(!gate.poll_step_boundary(0).unwrap());
            assert!(!gate.is_poisoned());
            assert!(!gate.should_quiesce());
            assert_eq!(r0_flag.load(Ordering::Acquire), 0);
            assert_eq!(h0.ready_flag_published(), 0);
            gate.stop_all();
        }

        #[test]
        fn deferred_handle_start_and_cancel_race_never_orphans_worker() {
            for _ in 0..32 {
                let flag = AtomicU32::new(0);
                let handle = unsafe {
                    DeferredExtentHandle::new(DeferredExtentSpec {
                        channel: "race".into(),
                        rank: 0,
                        target_address: 0,
                        target_nbytes: 0,
                        ready_flag: DeferredFlagTarget::MappedHost(
                            (&flag as *const AtomicU32) as usize,
                        ),
                        host_ready_flag: None,
                        assembled_sha256: sha256_bytes(&[]),
                        sources: Vec::new(),
                        cuda: None,
                    })
                    .unwrap()
                };
                let h_start = Arc::clone(&handle);
                let h_cancel = Arc::clone(&handle);
                let t1 = thread::spawn(move || {
                    let _ = h_start.start();
                });
                let t2 = thread::spawn(move || {
                    h_cancel.cancel_and_join();
                });
                t1.join().unwrap();
                t2.join().unwrap();
                // After both threads finish, stop_and_join guarantees zero live worker handles
                // and a terminal phase before any unmap.
                handle.stop_and_join();
                assert!(handle.state.lock().unwrap().worker.is_none());
                assert!(matches!(
                    handle.phase(),
                    RankHydrationPhase::Verified | RankHydrationPhase::FailedClosed
                ));
            }
        }

        #[test]
        fn deferred_hydration_panic_guard_transitions_failed_closed_and_allows_unmap() {
            let flag = AtomicU32::new(0);
            let handle = unsafe {
                DeferredExtentHandle::new(DeferredExtentSpec {
                    channel: "panic_guard".into(),
                    rank: 0,
                    target_address: 0,
                    target_nbytes: 0,
                    ready_flag: DeferredFlagTarget::MappedHost(
                        (&flag as *const AtomicU32) as usize,
                    ),
                    host_ready_flag: None,
                    assembled_sha256: sha256_bytes(&[]),
                    sources: Vec::new(),
                    cuda: None,
                })
                .unwrap()
            };
            handle.inject_hydration_panic.store(true, Ordering::Release);
            let gate = DeferredExtentGate::new(vec![handle.clone()], 2).unwrap();
            handle.start().unwrap();
            assert!(wait_until(Duration::from_secs(5), || {
                handle.phase() == RankHydrationPhase::FailedClosed
            }));
            let snap = handle.snapshot();
            assert_eq!(snap.phase, RankHydrationPhase::FailedClosed);
            assert!(
                snap.error.as_deref().is_some_and(|e| e.contains("panicked")),
                "unexpected panic error: {:?}",
                snap.error
            );
            assert!(!gate.poll_step_boundary(0).unwrap());
            assert!(gate.all_terminal.load(Ordering::Acquire));
            gate.stop_all();
            let channels = gate.channels.lock().unwrap();
            assert!(channels[0].coord.is_unmapped());
        }

        #[test]
        fn read_direct_via_bounce_handles_checked_overflow_and_subpage_short_reads() {
            let page = runtime_page_size();
            let mut dst = vec![0u8; 256];
            // Checked overflow on file_offset + dst.len().
            let err = read_direct_via_bounce_with_reader(
                |_buf, _off| Ok(0),
                &mut dst,
                u64::MAX - 16,
                page,
            )
            .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

            // Sub-page short read before needed end rounds down to page boundary so the next
            // O_DIRECT pread remains strictly page-aligned in both offset and slice pointer.
            let total_len = (page as usize) * 3 + 123;
            let file_bytes: Vec<u8> = (0..total_len).map(|i| ((i * 29 + 3) & 0xff) as u8).collect();
            let req_offset = 17u64;
            let req_len = (page as usize) * 2 + 500;
            let mut out = vec![0u8; req_len];
            let mut calls = 0usize;
            read_direct_via_bounce_with_reader(
                |buf, off| {
                    assert_eq!(off % page, 0, "O_DIRECT offset must stay page-aligned");
                    assert_eq!(
                        (buf.as_ptr() as u64) % page,
                        0,
                        "O_DIRECT buffer must stay page-aligned"
                    );
                    calls += 1;
                    let start = off as usize;
                    let avail = file_bytes.len().saturating_sub(start);
                    let to_copy = if calls == 1 {
                        // Return 1 full page + 333 trailing bytes (sub-page short read).
                        ((page as usize) + 333).min(buf.len()).min(avail)
                    } else {
                        buf.len().min(avail)
                    };
                    buf[..to_copy].copy_from_slice(&file_bytes[start..start + to_copy]);
                    Ok(to_copy)
                },
                &mut out,
                req_offset,
                page,
            )
            .unwrap();
            assert_eq!(calls, 2);
            assert_eq!(
                out,
                file_bytes[req_offset as usize..req_offset as usize + req_len]
            );

            // Sub-page short read smaller than one page before `needed` fails closed with EOF.
            let mut small_out = vec![0u8; (page as usize) + 100];
            let err = read_direct_via_bounce_with_reader(
                |buf, _off| {
                    buf[..128].fill(0xaa);
                    Ok(128)
                },
                &mut small_out,
                0,
                page,
            )
            .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
        }

        #[test]
        fn deferred_failed_drain_retains_gate_and_worker_until_confirmed_drain() {
            let flag = AtomicU32::new(0);
            let handle = unsafe {
                DeferredExtentHandle::new(DeferredExtentSpec {
                    channel: "retained".into(),
                    rank: 0,
                    target_address: 0,
                    target_nbytes: 0,
                    ready_flag: DeferredFlagTarget::MappedHost(
                        (&flag as *const AtomicU32) as usize,
                    ),
                    host_ready_flag: None,
                    assembled_sha256: sha256_bytes(&[]),
                    sources: Vec::new(),
                    cuda: None,
                })
                .unwrap()
            };
            let gate = DeferredExtentGate::new(vec![handle.clone()], 2).unwrap();
            handle.start().unwrap();
            assert!(wait_until(Duration::from_secs(5), || {
                handle.phase() == RankHydrationPhase::Verified
            }));
            assert!(!gate.poll_step_boundary(1).unwrap());
            let retained = Arc::as_ptr(&gate);
            let weak = Arc::downgrade(&gate);
            gate.finish_shutdown(&crate::Shutdown {
                drained: false,
                error: None,
            });
            assert_eq!(weak.strong_count(), 1, "failed drain must retain the gate");
            {
                let gate = weak.upgrade().unwrap();
                let channels = gate.channels.lock().unwrap();
                assert_eq!(channels[0].coord.pending_steps(), 1);
                assert!(!channels[0].coord.is_unmapped());
            }
            assert!(!handle.cancel.load(Ordering::Acquire));
            assert!(handle.state.lock().unwrap().worker.is_some());
            assert_eq!(flag.load(Ordering::Acquire), 0);

            // No GPU work exists in this CPU test. Reclaim the one retained Arc only after
            // checking failed-drain ownership, then exercise ordinary drained teardown.
            let gate = unsafe { Arc::from_raw(retained) };
            gate.finish_shutdown(&crate::Shutdown {
                drained: true,
                error: None,
            });
            assert!(weak.upgrade().is_none());
            assert!(handle.cancel.load(Ordering::Acquire));
            assert!(handle.state.lock().unwrap().worker.is_none());
        }

        #[test]
        fn deferred_hydration_valid_end_to_end_and_step_boundary_flip() {
            let page = runtime_page_size() as usize;
            let nbytes = (page * 4).max(256 * 1024);
            let payload: Vec<u8> = (0..nbytes)
                .map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xff) as u8)
                .collect();
            let digest = sha256_bytes(&payload);
            let path = make_temp_file("valid_e2e", &payload);

            // Real page-aligned mapped host buffer.
            let target_addr = crate::os::map_host(nbytes).unwrap();
            let flag_addr = crate::os::map_host(page).unwrap();
            let host_flag_addr = flag_addr + 64;

            // Pre-poison flags to prove DeferredExtentHandle::new initializes them to 0.
            unsafe {
                (*(flag_addr as *const AtomicU32)).store(99, Ordering::SeqCst);
                (*(host_flag_addr as *const AtomicU32)).store(99, Ordering::SeqCst);
            }

            let direct_file = crate::os::direct_file(&path, false).ok();
            let handle = unsafe {
                DeferredExtentHandle::new(DeferredExtentSpec {
                    channel: "warm_experts".into(),
                    rank: 0,
                    target_address: target_addr,
                    target_nbytes: nbytes,
                    ready_flag: DeferredFlagTarget::MappedHost(flag_addr),
                    host_ready_flag: Some(host_flag_addr),
                    assembled_sha256: digest,
                    sources: vec![DeferredExtentSource {
                        direct_file,
                        fallback_path: Some(path.clone()),
                        fallback_file: None,
                        offset: 0,
                        nbytes: nbytes as u64,
                    }],
                    cuda: None,
                })
                .unwrap()
            };

            let gate = DeferredExtentGate::new(vec![handle.clone()], 2).unwrap();
            // Before start: ready_flag == 0 and host_ready_flag == 0.
            unsafe {
                assert_eq!((*(flag_addr as *const AtomicU32)).load(Ordering::Acquire), 0);
                assert_eq!(
                    (*(host_flag_addr as *const AtomicU32)).load(Ordering::Acquire),
                    0
                );
            }

            // Simulate an in-flight step running using fallback while hydration starts & finishes.
            handle.start().unwrap();
            assert!(
                wait_until(Duration::from_secs(5), || {
                    handle.phase() == RankHydrationPhase::Verified
                }),
                "background hydration did not reach Verified: {:?}",
                handle.snapshot()
            );

            // While 1 step is in flight, step boundary MUST NOT flip ready_flag (NoMidStepActivation).
            assert!(!gate.poll_step_boundary(1).unwrap());
            assert!(gate.should_quiesce());
            unsafe {
                assert_eq!(
                    (*(flag_addr as *const AtomicU32)).load(Ordering::Acquire),
                    0,
                    "ready_flag must remain 0 while step is in flight"
                );
                assert_eq!(
                    (*(host_flag_addr as *const AtomicU32)).load(Ordering::Acquire),
                    0
                );
            }

            // Once outstanding drains to 0, step boundary flips ready_flag 0 -> 1.
            assert!(gate.poll_step_boundary(0).unwrap());
            assert!(!gate.should_quiesce());
            unsafe {
                assert_eq!((*(flag_addr as *const AtomicU32)).load(Ordering::Acquire), 1);
                assert_eq!(
                    (*(host_flag_addr as *const AtomicU32)).load(Ordering::Acquire),
                    1
                );
                let hydrated = std::slice::from_raw_parts(target_addr as *const u8, nbytes);
                assert_eq!(hydrated, payload.as_slice());
            }

            gate.stop_all();
            unsafe {
                crate::os::unmap_host(target_addr, nbytes);
                crate::os::unmap_host(flag_addr, page);
            }
            let _ = std::fs::remove_dir_all(path.parent().unwrap());
        }

        #[test]
        fn deferred_hydration_tampered_sha256_fails_closed() {
            let page = runtime_page_size() as usize;
            let nbytes = (page * 2).max(65536);
            let payload = vec![0x5au8; nbytes];
            let mut wrong_digest = sha256_bytes(&payload);
            wrong_digest[0] ^= 0xff;
            let path = make_temp_file("tampered_sha", &payload);

            let target_addr = crate::os::map_host(nbytes).unwrap();
            let flag_addr = crate::os::map_host(page).unwrap();
            let host_flag_addr = flag_addr + 64;

            let handle = unsafe {
                DeferredExtentHandle::new(DeferredExtentSpec {
                    channel: "warm_experts".into(),
                    rank: 0,
                    target_address: target_addr,
                    target_nbytes: nbytes,
                    ready_flag: DeferredFlagTarget::MappedHost(flag_addr),
                    host_ready_flag: Some(host_flag_addr),
                    assembled_sha256: wrong_digest,
                    sources: vec![DeferredExtentSource {
                        direct_file: crate::os::direct_file(&path, false).ok(),
                        fallback_path: Some(path.clone()),
                        fallback_file: None,
                        offset: 0,
                        nbytes: nbytes as u64,
                    }],
                    cuda: None,
                })
                .unwrap()
            };
            let gate = DeferredExtentGate::new(vec![handle.clone()], 2).unwrap();
            handle.start().unwrap();
            assert!(wait_until(Duration::from_secs(5), || {
                handle.phase() == RankHydrationPhase::FailedClosed
            }));

            assert!(!gate.poll_step_boundary(0).unwrap());
            assert!(!gate.should_quiesce());
            let snap = handle.snapshot();
            assert_eq!(snap.phase, RankHydrationPhase::FailedClosed);
            assert_eq!(snap.ready_flag, 0);
            assert!(
                snap.error
                    .as_deref()
                    .is_some_and(|m| m.contains("SHA-256 mismatch")),
                "unexpected error: {:?}",
                snap.error
            );
            unsafe {
                assert_eq!((*(flag_addr as *const AtomicU32)).load(Ordering::Acquire), 0);
                assert_eq!(
                    (*(host_flag_addr as *const AtomicU32)).load(Ordering::Acquire),
                    0
                );
            }

            gate.stop_all();
            unsafe {
                crate::os::unmap_host(target_addr, nbytes);
                crate::os::unmap_host(flag_addr, page);
            }
            let _ = std::fs::remove_dir_all(path.parent().unwrap());
        }

        #[test]
        fn deferred_hydration_multi_rank_fails_closed_when_one_rank_corrupt() {
            let page = runtime_page_size() as usize;
            let nbytes = (page * 2).max(65536);
            let payload = vec![0x3cu8; nbytes];
            let good_digest = sha256_bytes(&payload);
            let mut bad_digest = good_digest;
            bad_digest[31] ^= 0x01;
            let path = make_temp_file("multi_rank_fail_closed", &payload);

            let t0 = crate::os::map_host(nbytes).unwrap();
            let t1 = crate::os::map_host(nbytes).unwrap();
            let flags = crate::os::map_host(page).unwrap();

            let h0 = unsafe {
                DeferredExtentHandle::new(DeferredExtentSpec {
                    channel: "warm_experts".into(),
                    rank: 0,
                    target_address: t0,
                    target_nbytes: nbytes,
                    ready_flag: DeferredFlagTarget::MappedHost(flags),
                    host_ready_flag: None,
                    assembled_sha256: good_digest,
                    sources: vec![DeferredExtentSource {
                        direct_file: None,
                        fallback_path: Some(path.clone()),
                        fallback_file: None,
                        offset: 0,
                        nbytes: nbytes as u64,
                    }],
                    cuda: None,
                })
                .unwrap()
            };
            let h1 = unsafe {
                DeferredExtentHandle::new(DeferredExtentSpec {
                    channel: "warm_experts".into(),
                    rank: 1,
                    target_address: t1,
                    target_nbytes: nbytes,
                    ready_flag: DeferredFlagTarget::MappedHost(flags + 64),
                    host_ready_flag: None,
                    assembled_sha256: bad_digest,
                    sources: vec![DeferredExtentSource {
                        direct_file: None,
                        fallback_path: Some(path.clone()),
                        fallback_file: None,
                        offset: 0,
                        nbytes: nbytes as u64,
                    }],
                    cuda: None,
                })
                .unwrap()
            };

            let gate = DeferredExtentGate::new(vec![h0.clone(), h1.clone()], 2).unwrap();
            h0.start().unwrap();
            h1.start().unwrap();
            assert!(wait_until(Duration::from_secs(5), || {
                h0.phase() == RankHydrationPhase::Verified
                    && h1.phase() == RankHydrationPhase::FailedClosed
            }));

            assert!(!gate.poll_step_boundary(0).unwrap());
            assert!(!gate.should_quiesce());
            unsafe {
                assert_eq!((*(flags as *const AtomicU32)).load(Ordering::Acquire), 0);
                assert_eq!(
                    (*((flags + 64) as *const AtomicU32)).load(Ordering::Acquire),
                    0
                );
            }

            gate.stop_all();
            unsafe {
                crate::os::unmap_host(t0, nbytes);
                crate::os::unmap_host(t1, nbytes);
                crate::os::unmap_host(flags, page);
            }
            let _ = std::fs::remove_dir_all(path.parent().unwrap());
        }

        #[test]
        fn deferred_hydration_mid_read_abort_joins_cleanly() {
            let page = runtime_page_size() as usize;
            let chunk = (4 << 20).max(page);
            let nbytes = chunk * 4;
            let payload = vec![0xa5u8; nbytes];
            let digest = sha256_bytes(&payload);
            let path = make_temp_file("mid_read_abort", &payload);

            let target_addr = crate::os::map_host(nbytes).unwrap();
            let flag_addr = crate::os::map_host(page).unwrap();

            let handle = unsafe {
                DeferredExtentHandle::new(DeferredExtentSpec {
                    channel: "warm_experts".into(),
                    rank: 0,
                    target_address: target_addr,
                    target_nbytes: nbytes,
                    ready_flag: DeferredFlagTarget::MappedHost(flag_addr),
                    host_ready_flag: None,
                    assembled_sha256: digest,
                    sources: vec![DeferredExtentSource {
                        direct_file: crate::os::direct_file(&path, false).ok(),
                        fallback_path: Some(path.clone()),
                        fallback_file: None,
                        offset: 0,
                        nbytes: nbytes as u64,
                    }],
                    cuda: None,
                })
                .unwrap()
            };
            handle.start().unwrap();
            // Immediately cancel and join while loader may be mid-read or mid-verify.
            handle.stop_and_join();
            // Ready flag was never published because gate never ran activation.
            unsafe {
                assert_eq!((*(flag_addr as *const AtomicU32)).load(Ordering::Acquire), 0);
            }
            // Idempotent second stop_and_join before unmap.
            handle.stop_and_join();
            unsafe {
                crate::os::unmap_host(target_addr, nbytes);
                crate::os::unmap_host(flag_addr, page);
            }
            let _ = std::fs::remove_dir_all(path.parent().unwrap());
        }

        #[test]
        #[ignore = "requires an assigned CUDA GPU"]
        fn cuda_deferred_extent_hydration_and_device_flag_roundtrip() {
            let Ok(driver) = Driver::load() else {
                return;
            };
            let driver = Arc::new(driver);
            unsafe {
                if (driver.init)(0) != 0 {
                    return;
                }
                let mut device = 0;
                if (driver.device)(&mut device, 0) != 0 {
                    return;
                }
                let mut context = null_mut();
                if (driver.context_create)(&mut context, 0, device) != 0 {
                    return;
                }
                let mut integrated = 0;
                let _ = (driver.device_attribute)(
                    &mut integrated,
                    crate::runtime_core::driver::CU_DEVICE_ATTRIBUTE_INTEGRATED,
                    device,
                );
                let host_vmm =
                    crate::runtime_core::host::use_host_vmm(&driver, device).unwrap_or(false);

                let page = runtime_page_size() as usize;
                let nbytes = (page * 8).max(256 * 1024);
                let payload: Vec<u8> = (0..nbytes).map(|i| ((i * 7 + 13) & 0xff) as u8).collect();
                let digest = sha256_bytes(&payload);
                let path = make_temp_file("cuda_e2e", &payload);

                let target_addr = crate::os::map_host(nbytes).unwrap();
                let host_flag_addr = crate::os::map_host(page).unwrap();
                let mut dev_flag_addr = 0u64;
                let mut dev_copy_addr = 0u64;
                driver
                    .check(
                        "cuMemAlloc_v2(flag)",
                        (driver.allocate)(&mut dev_flag_addr, 256),
                    )
                    .unwrap();
                driver
                    .check(
                        "cuMemAlloc_v2(copy)",
                        (driver.allocate)(&mut dev_copy_addr, nbytes),
                    )
                    .unwrap();

                let handle = DeferredExtentHandle::new(DeferredExtentSpec {
                    channel: "cuda_warm".into(),
                    rank: 0,
                    target_address: target_addr,
                    target_nbytes: nbytes,
                    ready_flag: DeferredFlagTarget::Device {
                        address: dev_flag_addr,
                        driver: driver.clone(),
                        context,
                    },
                    host_ready_flag: Some(host_flag_addr),
                    assembled_sha256: digest,
                    sources: vec![DeferredExtentSource {
                        direct_file: crate::os::direct_file(&path, false).ok(),
                        fallback_path: Some(path.clone()),
                        fallback_file: None,
                        offset: 0,
                        nbytes: nbytes as u64,
                    }],
                    cuda: Some(DeferredCudaRegistration {
                        driver: driver.clone(),
                        context,
                        integrated: integrated != 0,
                        host_vmm,
                        flags: crate::runtime_core::driver::CU_MEMHOSTREGISTER_DEVICEMAP,
                    }),
                })
                .unwrap();

                // Before hydration: GPU-visible ready_flag is 0.
                let mut gpu_flag = 99u32;
                driver
                    .check(
                        "cuMemcpyDtoH_v2(flag_before)",
                        (driver.download)(
                            (&mut gpu_flag as *mut u32).cast(),
                            dev_flag_addr,
                            4,
                        ),
                    )
                    .unwrap();
                assert_eq!(gpu_flag, 0);

                let gate = DeferredExtentGate::new(vec![handle.clone()], 2).unwrap();
                handle.start().unwrap();
                assert!(
                    wait_until(Duration::from_secs(10), || {
                        handle.phase() == RankHydrationPhase::Verified
                    }),
                    "CUDA deferred hydration failed: {:?}",
                    handle.snapshot()
                );

                // While a step is in flight, device ready_flag stays 0.
                assert!(!gate.poll_step_boundary(1).unwrap());
                driver
                    .check(
                        "cuMemcpyDtoH_v2(flag_inflight)",
                        (driver.download)(
                            (&mut gpu_flag as *mut u32).cast(),
                            dev_flag_addr,
                            4,
                        ),
                    )
                    .unwrap();
                assert_eq!(gpu_flag, 0);

                // Step boundary with 0 pending flips device ready_flag -> 1 and host_ready_flag -> 1.
                assert!(gate.poll_step_boundary(0).unwrap());
                driver
                    .check(
                        "cuMemcpyDtoH_v2(flag_after)",
                        (driver.download)(
                            (&mut gpu_flag as *mut u32).cast(),
                            dev_flag_addr,
                            4,
                        ),
                    )
                    .unwrap();
                assert_eq!(gpu_flag, 1);
                assert_eq!(
                    (*(host_flag_addr as *const AtomicU32)).load(Ordering::Acquire),
                    1
                );

                let retained_gate = Arc::as_ptr(&gate);
                let registered = handle.state.lock().unwrap().registered_chunks.clone();
                if !host_vmm {
                    assert!(!registered.is_empty());
                }
                gate.clone().finish_shutdown(&crate::Shutdown {
                    drained: false,
                    error: None,
                });
                // Joining host I/O must also preserve GPU registrations until context drain.
                handle.cancel_and_join();
                assert_eq!(handle.state.lock().unwrap().registered_chunks, registered);

                // Verify GPU DMA visibility of the hydrated mapped-host target buffer (and
                // identity device pointer when backed by `cuMemHostRegister_v2`).
                let mut gpu_ptr = 0u64;
                if !host_vmm {
                    driver
                        .check(
                            "cuMemHostGetDevicePointer_v2",
                            (driver.host_device)(&mut gpu_ptr, target_addr as Handle, 0),
                        )
                        .unwrap();
                    assert_eq!(gpu_ptr, target_addr as u64);
                }
                driver
                    .check(
                        "cuMemcpyHtoD_v2(target)",
                        (driver.upload)(dev_copy_addr, target_addr as *const c_void, nbytes),
                    )
                    .unwrap();
                let mut roundtrip = vec![0u8; nbytes];
                driver
                    .check(
                        "cuMemcpyDtoH_v2(target)",
                        (driver.download)(roundtrip.as_mut_ptr().cast(), dev_copy_addr, nbytes),
                    )
                    .unwrap();
                assert_eq!(roundtrip, payload);

                // Real context drain permits reclaiming the Arc retained by the failed-drain
                // path. Both gate references then follow ordinary cleanup without leaking.
                driver.check("cuCtxSynchronize", (driver.context_sync)()).unwrap();
                let retained_gate = Arc::from_raw(retained_gate);
                retained_gate.finish_shutdown(&crate::Shutdown {
                    drained: true,
                    error: None,
                });
                assert!(handle.state.lock().unwrap().registered_chunks.is_empty());
                #[cfg(unix)]
                assert!(!handle.state.lock().unwrap().mlocked);
                drop(gate);
                drop(handle);
                let _ = (driver.free)(dev_copy_addr);
                let _ = (driver.free)(dev_flag_addr);
                crate::os::unmap_host(target_addr, nbytes);
                crate::os::unmap_host(host_flag_addr, page);
                let _ = (driver.context_destroy)(context);
                let _ = std::fs::remove_dir_all(path.parent().unwrap());
            }
        }
    }
}
