/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Zero-recapture CUDA VMM GPU sleep and wake across fixed virtual addresses.

use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    ptr::null_mut,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use super::{
    NativeResources,
    cache_memory::{ChunkTier, SharedCachePlan, subtract_zero_range},
    driver::{
        Access, AllocationProperties, CU_DEVICE_ATTRIBUTE_INTEGRATED, CU_STREAM_NON_BLOCKING,
        CUDA_ERROR_NOT_READY, Driver, Handle, Location, TensorMap,
    },
    format::{Memory, RelocationKind, invalid},
    memory::MemorySnapshot,
    payload::{self, DeviceLoadPlan},
    peer_access::{flag_mappings, grant_mappings_with_flags},
    persistent_worker::PersistentWorkerRuntime,
};
use crate::{
    AdmissionError, Error, ExecutionError, Result,
    async_transfer::{
        AsyncTransferRuntime, validate_channel_health, validate_channel_health_paused,
    },
    execution::{
        CacheCapacityVmmGeometry, CacheResizeVmmOutcome, ProgressivePromotionStatus,
        PromotionStepOutcome, SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeMode,
        WakeOutcome, validate_host_vmm_sleep_request, validate_progressive_chunk_bytes,
    },
};

/// Aggregate maximum time wake-time startup tuning graphs on one rank may run (covers large NVMe
/// pool pre-warm while staying below the 600 s multi-rank peer wake timeout).
const WAKE_TUNING_TIMEOUT: Duration = Duration::from_secs(540);
/// Bounded drain grace period after a failed or timed-out wake tuning graph before leaking handles.
const WAKE_TUNING_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
const WAKE_TUNING_POLL_INTERVAL: Duration = Duration::from_micros(50);
/// Chunk size per parallel host-backup page-fault work item during VMM sleep backup.
const BACKUP_PREFAULT_CHUNK_BYTES: usize = 64 << 20;
/// Smaller backups may share a glibc heap arena where advice splits the mapping.
const MIN_BACKUP_HUGEPAGE_ADVISE_BYTES: usize = 32 << 20;
/// Up to 16 local ranks share at most 16 prefault threads, including rank callers.
/// Above 16 ranks, each rank uses its calling thread and no helpers.
const MAX_BACKUP_PREFAULT_WORKERS: usize = 16;

/// Error returned by [`launch_and_drain_tuning_work`], distinguishing confirmed stream drain
/// from an undrained failure whose GPU handles and pinned status buffer must remain leaked.
pub(super) struct TuningLaunchError {
    pub(super) error: Error,
    pub(super) drained: bool,
}

/// Enqueue a startup or wake tuning workload on a fresh non-blocking stream bound to
/// `execution_context`, initialize its 4-byte status word to `-1`, poll completion against
/// `deadline`, and confirm status `0`.
///
/// On failure, waits up to `drain_timeout` for any accepted stream work to drain before releasing
/// temporary stream/event/pinned status resources; when drain cannot be confirmed, leaks those
/// handles and returns `drained: false` so callers never free backing VMM/module/executable
/// storage referenced by live GPU work.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn launch_and_drain_tuning_work(
    driver: &Driver,
    execution_context: Handle,
    rank: usize,
    graph_name: &str,
    status_address: u64,
    deadline: Instant,
    phase_label: &str,
    drain_timeout: Duration,
    mut health_check: impl FnMut() -> Result<()>,
    enqueue: impl FnOnce(Handle) -> Result<()>,
) -> std::result::Result<(), TuningLaunchError> {
    if remaining_wake_tuning_budget(deadline, Instant::now()).is_none() {
        return Err(TuningLaunchError {
            error: Error::execution(
                ExecutionError::Drain,
                format!(
                    "{phase_label} tuning graph {graph_name:?} on rank {rank} exceeded completion deadline"
                ),
            ),
            drained: true,
        });
    }
    unsafe {
        if let Err(error) = driver.check(
            "cuCtxSetCurrent(tuning)",
            (driver.context_set)(execution_context),
        ) {
            return Err(TuningLaunchError {
                error,
                drained: true,
            });
        }
        let mut d2h_tail_fence = 0u64;
        if crate::cuda::detect_pcie_relaxed_ordering_d2h_fence() {
            let mut device_ordinal = 0;
            if let Err(error) = driver.check(
                "cuCtxGetDevice(tuning)",
                (driver.context_device)(&mut device_ordinal),
            ) {
                return Err(TuningLaunchError {
                    error,
                    drained: true,
                });
            }
            let mut integrated = 0;
            if let Err(error) = driver.check(
                "cuDeviceGetAttribute(INTEGRATED, tuning)",
                (driver.device_attribute)(
                    &mut integrated,
                    CU_DEVICE_ATTRIBUTE_INTEGRATED,
                    device_ordinal,
                ),
            ) {
                return Err(TuningLaunchError {
                    error,
                    drained: true,
                });
            }
            if integrated == 0
                && let Err(error) = driver.check(
                    "cuMemAlloc_v2(tuning_d2h_fence)",
                    (driver.allocate)(&mut d2h_tail_fence, crate::cuda::D2H_TAIL_FENCE_BYTES),
                )
            {
                return Err(TuningLaunchError {
                    error,
                    drained: true,
                });
            }
        }
        let mut stream = null_mut();
        if let Err(error) = driver.check(
            "cuStreamCreate(tuning)",
            (driver.stream_create)(&mut stream, CU_STREAM_NON_BLOCKING),
        ) {
            if d2h_tail_fence != 0 {
                let _ = (driver.free)(d2h_tail_fence);
            }
            return Err(TuningLaunchError {
                error,
                drained: true,
            });
        }
        let mut completed = null_mut();
        if let Err(error) = driver.check(
            "cuEventCreate(tuning)",
            (driver.event_create)(&mut completed, 0x2),
        ) {
            let _ = (driver.stream_destroy)(stream);
            if d2h_tail_fence != 0 {
                let _ = (driver.free)(d2h_tail_fence);
            }
            return Err(TuningLaunchError {
                error,
                drained: true,
            });
        }
        // Allocate two adjacent 4-byte pinned words: bytes 0..4 hold the `-1` reset source for
        // `cuMemcpyHtoDAsync_v2` (supporting both `Device` and `MappedHost` status buffers
        // without alignment restrictions), and bytes 4..8 receive the terminal status readback.
        let mut status_host = null_mut();
        if let Err(error) = driver.check(
            "cuMemHostAlloc(tuning_status)",
            (driver.host_allocate)(&mut status_host, 8, 0),
        ) {
            let _ = (driver.event_destroy)(completed);
            let _ = (driver.stream_destroy)(stream);
            if d2h_tail_fence != 0 {
                let _ = (driver.free)(d2h_tail_fence);
            }
            return Err(TuningLaunchError {
                error,
                drained: true,
            });
        }
        let reset_ptr = status_host.cast::<i32>();
        let readback_ptr = status_host.cast::<u8>().add(4).cast::<i32>();
        std::ptr::write(reset_ptr, -1i32);
        std::ptr::write(readback_ptr, -1i32);
        let mut enqueued = false;
        let run_result = (|| -> Result<i32> {
            health_check()?;
            enqueued = true;
            driver.check(
                "cuMemcpyHtoDAsync_v2(tuning_status)",
                (driver.upload_async)(status_address, reset_ptr.cast(), 4, stream),
            )?;
            enqueue(stream)?;
            driver.check(
                "cuMemcpyDtoHAsync_v2(tuning_status)",
                (driver.download_async)(readback_ptr.cast(), status_address, 4, stream),
            )?;
            // Under discrete-Linux PCIe Relaxed Ordering, drain the 4-byte posted
            // D2H write with a same-stream non-posted H2D read before recording
            // `completed` so `cuEventQuery` cannot overtake the status word.
            if d2h_tail_fence != 0 {
                driver.check(
                    "cuMemcpyHtoDAsync_v2(tuning_d2h_fence)",
                    (driver.upload_async)(d2h_tail_fence, readback_ptr.cast(), 4, stream),
                )?;
            }
            driver.check(
                "cuEventRecord(tuning)",
                (driver.event_record)(completed, stream),
            )?;
            loop {
                let query = (driver.event_query)(completed);
                if query == 0 {
                    break;
                }
                if query != CUDA_ERROR_NOT_READY {
                    driver.check("cuEventQuery(tuning)", query)?;
                }
                if remaining_wake_tuning_budget(deadline, Instant::now()).is_none() {
                    return Err(Error::execution(
                        ExecutionError::Drain,
                        format!(
                            "{phase_label} tuning graph {graph_name:?} on rank {rank} exceeded completion deadline"
                        ),
                    ));
                }
                health_check()?;
                std::thread::sleep(WAKE_TUNING_POLL_INTERVAL);
            }
            health_check()?;
            Ok(std::ptr::read(readback_ptr))
        })();
        match run_result {
            Ok(status) => {
                let _ = (driver.host_free)(status_host);
                let _ = (driver.event_destroy)(completed);
                let _ = (driver.stream_destroy)(stream);
                if d2h_tail_fence != 0 {
                    let _ = (driver.free)(d2h_tail_fence);
                }
                if status != 0 {
                    return Err(TuningLaunchError {
                        error: Error::execution(
                            ExecutionError::Worker,
                            format!(
                                "{phase_label} tuning graph {graph_name:?} on rank {rank} failed with status {status}"
                            ),
                        ),
                        drained: true,
                    });
                }
                Ok(())
            }
            Err(error) => {
                let mut drained = !enqueued;
                if enqueued && (driver.event_record)(completed, stream) == 0 {
                    let drain_started = Instant::now();
                    while drain_started.elapsed() <= drain_timeout {
                        let query = (driver.event_query)(completed);
                        if query == 0 {
                            drained = true;
                            break;
                        }
                        if query != CUDA_ERROR_NOT_READY {
                            break;
                        }
                        std::thread::sleep(WAKE_TUNING_POLL_INTERVAL);
                    }
                }
                if drained {
                    let _ = (driver.host_free)(status_host);
                    let _ = (driver.event_destroy)(completed);
                    let _ = (driver.stream_destroy)(stream);
                    if d2h_tail_fence != 0 {
                        let _ = (driver.free)(d2h_tail_fence);
                    }
                }
                Err(TuningLaunchError { error, drained })
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn launch_and_drain_tuning_graph(
    driver: &Driver,
    execution_context: Handle,
    rank: usize,
    graph_name: &str,
    executable: Handle,
    status_address: u64,
    deadline: Instant,
    phase_label: &str,
    drain_timeout: Duration,
    health_check: impl FnMut() -> Result<()>,
) -> std::result::Result<(), TuningLaunchError> {
    unsafe {
        launch_and_drain_tuning_work(
            driver,
            execution_context,
            rank,
            graph_name,
            status_address,
            deadline,
            phase_label,
            drain_timeout,
            health_check,
            |stream| {
                driver.check(
                    "cuGraphLaunch(tuning)",
                    (driver.graph_launch)(executable, stream),
                )
            },
        )
    }
}

/// Host-only metadata captured before tearing down an early startup tuning graph so level-2
/// VMM cold wake can rebuild, execute, and immediately tear it down again before remapping
/// shared KV/state cache allocations (holding 0 B of GPU VRAM during steady-state serving).
pub(super) struct ColdWakeTuningGraph {
    pub(super) name: String,
    pub(super) status_address: u64,
    pub(super) graph_header: super::format::Graph,
    pub(super) graph_bytes: Vec<u8>,
    pub(super) functions: Vec<super::format::Function>,
    pub(super) exclusive_modules: Vec<(String, Arc<[u8]>)>,
}

/// One device-resident startup tuning output span tagged with its producer's cold-wake status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TuningOutputSpan {
    pub(super) address: u64,
    pub(super) nbytes: usize,
    /// True when the tuning graph producing this output completed early and replays during
    /// level-2 VMM cold wake (so level-2 sleep, L1->L2 downgrade, and level-2 wake skip backing
    /// up or restoring it, while leaving overlapping deferred tuning outputs untouched).
    pub(super) replayed_on_cold_wake: bool,
}

/// Host-RAM backup of one device-resident tuning output span across VMM sleep.
#[derive(Clone, Debug, PartialEq, Eq)]
struct TuningBackupEntry {
    address: u64,
    bytes: Vec<u8>,
    replayed_on_cold_wake: bool,
}

/// Host-only replay state attached to [`DeviceReloadPlan`] when one or more early startup tuning
/// graphs completed before cache planning and must replay on level-2 VMM cold wake.
pub(super) struct ColdWakeReplayPlan {
    pub(super) graphs: Vec<ColdWakeTuningGraph>,
    pub(super) reference_allocations: HashMap<String, super::ResolvedAllocation>,
    pub(super) host_vmm: bool,
    pub(super) compute_partition: Option<super::PartitionClusterContext>,
    pub(super) device_sms: u32,
}

/// Current physical backing residency of one progressive VMM chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkResidency {
    HostVmm,
    Device,
}

/// Planned granule-aligned chunk slice of a preserved `FixedVmmAllocation`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ProgressiveChunkSpec {
    allocation_name: String,
    address: u64,
    nbytes: usize,
}

/// One granule-aligned chunk backed by a retained host CUDA VMM physical allocation handle.
#[derive(Clone, Debug)]
struct HostVmmBackupChunk {
    allocation_name: String,
    address: u64,
    nbytes: usize,
    host_handle: u64,
    /// True during pre-unmap sleep staging when `host_handle` is still owned by
    /// `RankVmmState::progressive_chunks` until `unmap_vmm` commits.
    reused_from_progressive: bool,
}

#[derive(Clone, Debug)]
struct TrackedProgressiveChunk {
    allocation_name: String,
    address: u64,
    nbytes: usize,
    host_handle: Option<u64>,
    residency: ChunkResidency,
}

/// Per-rank state machine tracking progressive Host-VMM -> Device-VMM chunk promotion.
#[derive(Default, Debug)]
struct ProgressiveChunkTracker {
    chunks: Vec<TrackedProgressiveChunk>,
}

impl ProgressiveChunkTracker {
    fn from_host_chunks(chunks: Vec<HostVmmBackupChunk>) -> Self {
        Self {
            chunks: chunks
                .into_iter()
                .map(|c| TrackedProgressiveChunk {
                    allocation_name: c.allocation_name,
                    address: c.address,
                    nbytes: c.nbytes,
                    host_handle: Some(c.host_handle),
                    residency: ChunkResidency::HostVmm,
                })
                .collect(),
        }
    }

    fn is_active(&self) -> bool {
        self.chunks
            .iter()
            .any(|c| c.residency == ChunkResidency::HostVmm)
    }

    fn status(&self) -> ProgressivePromotionStatus {
        let mut device_chunks = 0usize;
        let mut host_chunks = 0usize;
        let mut device_bytes = 0u64;
        let mut host_bytes = 0u64;
        for chunk in &self.chunks {
            match chunk.residency {
                ChunkResidency::Device => {
                    device_chunks += 1;
                    device_bytes = device_bytes.saturating_add(chunk.nbytes as u64);
                }
                ChunkResidency::HostVmm => {
                    host_chunks += 1;
                    host_bytes = host_bytes.saturating_add(chunk.nbytes as u64);
                }
            }
        }
        ProgressivePromotionStatus {
            active: host_chunks > 0,
            total_chunks: self.chunks.len(),
            device_chunks,
            host_chunks,
            total_bytes: device_bytes.saturating_add(host_bytes),
            device_bytes,
            host_bytes,
        }
    }

    fn host_bytes(&self) -> u64 {
        self.chunks
            .iter()
            .filter(|c| c.residency == ChunkResidency::HostVmm)
            .fold(0u64, |acc, c| acc.saturating_add(c.nbytes as u64))
    }

    /// Select the next pending `HostVmm` chunk indices fitting within `budget_bytes`.
    /// When `budget_bytes > 0` and at least one `HostVmm` chunk remains, always selects at least
    /// one chunk so callers using a small budget never livelock.
    fn select_next_batch(&self, budget_bytes: usize) -> Vec<usize> {
        if budget_bytes == 0 {
            return Vec::new();
        }
        let mut selected = Vec::new();
        let mut acc = 0usize;
        for (idx, chunk) in self.chunks.iter().enumerate() {
            if chunk.residency != ChunkResidency::HostVmm {
                continue;
            }
            if !selected.is_empty() && acc.saturating_add(chunk.nbytes) > budget_bytes {
                continue;
            }
            selected.push(idx);
            acc = acc.saturating_add(chunk.nbytes);
            if acc >= budget_bytes {
                break;
            }
        }
        selected
    }

    fn mark_promoted(&mut self, index: usize) -> Option<u64> {
        let chunk = self.chunks.get_mut(index)?;
        chunk.residency = ChunkResidency::Device;
        chunk.host_handle.take()
    }

    fn take_all_host_handles(&mut self) -> Vec<u64> {
        let mut handles = Vec::new();
        for chunk in &mut self.chunks {
            if let Some(handle) = chunk.host_handle.take() {
                handles.push(handle);
            }
        }
        self.chunks.clear();
        handles
    }
}

struct StagedWake {
    names: Vec<String>,
    mappings: Vec<(usize, u64, usize)>,
    created_host_vmm: Vec<HostVmmBackupChunk>,
    used_existing_host_vmm: bool,
}

impl StagedWake {
    fn empty() -> Self {
        Self {
            names: Vec::new(),
            mappings: Vec::new(),
            created_host_vmm: Vec::new(),
            used_existing_host_vmm: false,
        }
    }

    fn push_mapping(&mut self, name: &str, address: u64, nbytes: usize) {
        let idx = if self.names.last().map(String::as_str) == Some(name) {
            self.names.len() - 1
        } else if let Some(pos) = self.names.iter().position(|n| n == name) {
            pos
        } else {
            let pos = self.names.len();
            self.names.push(name.to_owned());
            pos
        };
        self.mappings.push((idx, address, nbytes));
    }

    fn rollback(
        self,
        driver: &Driver,
        context: Handle,
        active_mappings: &mut HashMap<String, Vec<(u64, usize)>>,
    ) -> Result<()> {
        let mut result = unmap_staged_with(
            &self,
            active_mappings,
            || unsafe { driver.check("cuCtxSetCurrent", (driver.context_set)(context)) },
            |address, nbytes| unsafe {
                driver.check("cuMemUnmap(wake_rollback)", (driver.unmap)(address, nbytes))
            },
        );
        // Mapped ranges retain their own references even if an unmap fails. Only release
        // creation references from this wake, never the sleeping rank's backup handles.
        for chunk in self.created_host_vmm {
            let release = unsafe {
                driver.check(
                    "cuMemRelease(wake_rollback)",
                    (driver.physical_release)(chunk.host_handle),
                )
            };
            result = result.and(release);
        }
        result
    }
}

struct RankPromotionOutcome {
    promoted_chunks: usize,
    promoted_bytes: u64,
    remaining_chunks: usize,
    remaining_bytes: u64,
}

/// Scoped owner for a newly created CUDA VMM physical allocation handle (`cuMemCreate`).
/// Releases the handle automatically on early return unless explicitly defused on ownership transfer.
enum StagingWorkError {
    NotSubmitted(Error),
    UnconfirmedDrain(Error),
}

struct PhysicalHandleGuard {
    driver: Arc<Driver>,
    handle: Option<u64>,
}

impl PhysicalHandleGuard {
    fn new(driver: Arc<Driver>, handle: u64) -> Self {
        Self {
            driver,
            handle: Some(handle),
        }
    }

    fn handle(&self) -> u64 {
        self.handle.expect("PhysicalHandleGuard already defused")
    }

    fn defuse(mut self) -> u64 {
        self.handle.take().expect("PhysicalHandleGuard already defused")
    }
}

impl Drop for PhysicalHandleGuard {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            // SAFETY: Caller created `handle` and never transferred ownership.
            unsafe {
                let _ = (self.driver.physical_release)(handle);
            }
        }
    }
}

/// Reserved rank-private VA window used for staging Host-VMM <-> Device-VMM copies.
/// Tracks active mapped extent so a failed `cuMemUnmap` can never be mistaken for an empty VA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PromotionStaging {
    va: u64,
    reserved_bytes: usize,
    mapped_bytes: Option<usize>,
}

impl PromotionStaging {
    fn is_mapped(&self) -> bool {
        self.mapped_bytes.is_some()
    }

    fn can_reuse(&self, needed_bytes: usize) -> bool {
        self.mapped_bytes.is_none() && self.reserved_bytes >= needed_bytes
    }
}

/// Retained startup tuning graph executable and status buffer for post-wake pool re-initialization.
#[derive(Clone, Debug)]
pub(super) struct WakeTuningGraph {
    pub(super) name: String,
    pub(super) executable: Handle,
    pub(super) status_address: u64,
}

// SAFETY: `executable` is owned by `NativeResources` for the serving lifetime; direct callers of
// `NativeModel::sleep_controller()` must drain active sleep/wake transitions before dropping
// `NativeModel` (matching `context` and `execution_context`), and `destroy_execution_resources`
// poisons `RankVmmState` and clears `wake_tuning_graphs` under its mutex before destroying
// executables. Every CUDA launch binds `execution_context` under `RankVmmState`'s mutex.
unsafe impl Send for WakeTuningGraph {}

/// A device-allocation relocation whose target address is fixed for the life of the context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ResolvedDeviceRelocation {
    pub(super) destination_address: u64,
    pub(super) target_address: u64,
    pub(super) kind: RelocationKind,
}

/// Retained local-core reload metadata for level-2 VMM wake without re-opening or re-verifying.
pub(super) struct DeviceReloadPlan {
    pub(super) source_path: PathBuf,
    pub(super) device_plan: DeviceLoadPlan,
    pub(super) relocations: Vec<ResolvedDeviceRelocation>,
    pub(super) capacity_target: Option<(u64, [u64; 2])>,
    pub(super) tuning_output_spans: Vec<TuningOutputSpan>,
    pub(super) cold_wake: Option<ColdWakeReplayPlan>,
}

impl DeviceReloadPlan {
    /// Device tuning output spans produced by deferred (non-cold-wake) tuning graphs that must
    /// be backed up across level-2 sleep / L1->L2 downgrade and restored on level-2 wake.
    fn level2_backup_tuning_spans(&self) -> Vec<TuningOutputSpan> {
        self.tuning_output_spans
            .iter()
            .copied()
            .filter(|span| !span.replayed_on_cold_wake)
            .collect()
    }
}

/// One fixed VMM `Memory::Device` allocation (weights, scratch, `DEVICE_POOL`, or RoCE counters).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct FixedVmmAllocation {
    pub(super) name: String,
    pub(super) address: u64,
    pub(super) nbytes: usize,
    /// Kept physically mapped across sleep (for example, RoCE collective sequence counters).
    pub(super) pinned: bool,
    /// Copied to host RAM on level-1 sleep and restored verbatim on level-1 wake.
    pub(super) preserve_in_level1: bool,
    /// Zeroed on level-2 wake before payload reload (matches initial `allocate_device` zeroing).
    pub(super) zero_on_level2_wake: bool,
}

/// Active backing storage kind while a rank is sleeping at level 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level1Backing {
    HostRam,
    HostVmm,
}

fn validate_host_vmm_sleep_preconditions(
    any_multi_host: bool,
    all_sleeping_requested_level: bool,
    any_mismatched_l1_backing: bool,
    level: SleepLevel,
    host_vmm_requested: bool,
) -> Result<()> {
    if host_vmm_requested && any_multi_host {
        return Err(Error::admission(
            AdmissionError::Feature,
            "Host-VMM progressive sleep is unsupported on multi-host distributed clusters",
        ));
    }
    if all_sleeping_requested_level && level == SleepLevel::Level1 && any_mismatched_l1_backing {
        return Err(Error::admission(
            AdmissionError::Conflict,
            "server is already sleeping at level 1 with a different backing; wake before changing level-1 backing",
        ));
    }
    Ok(())
}

fn validate_progressive_wake_preconditions(
    any_multi_host: bool,
    all_sleeping_level1: bool,
    all_host_vmm_supported: bool,
) -> Result<()> {
    if any_multi_host {
        return Err(Error::admission(
            AdmissionError::Feature,
            "progressive Host-VMM wake is unsupported on multi-host distributed clusters",
        ));
    }
    if !all_sleeping_level1 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "mode=progressive wake is only supported when sleeping at level 1",
        ));
    }
    if !all_host_vmm_supported {
        return Err(Error::admission(
            AdmissionError::Feature,
            "mode=progressive wake requires CUDA Host-VMM support on all ranks",
        ));
    }
    Ok(())
}

/// One `ChunkTier::Device` KV VMM chunk eligible for zero-drain live ballooning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BalloonChunkDescriptor {
    pub(super) chunk_index: usize,
    /// Physical allocation size; every mapping aliases this allocation at offset zero.
    pub(super) bytes: u64,
    /// Virtual address aliases `(allocation_name, address, length)` of the physical allocation:
    /// the KV-plane mapping covering all `bytes` first, then at most one snapshot `STATE_ROWS`
    /// alias. Shrink unmaps every alias so the driver frees the physical allocation; grow maps
    /// one new allocation behind every alias.
    pub(super) mappings: Vec<(String, u64, usize)>,
    pub(super) first_page: u32,
    pub(super) end_page: u32,
}

/// Per-rank live KV cache resizing plan derived from `SharedCachePlan` and `CacheGeometry`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BalloonPlan {
    pub(super) max_device_pages: u32,
    /// Exclusive upper page bound of the balloonable band `[min_low_page..balloonable_device_end)`.
    /// Pages in `[balloonable_device_end..max_device_pages)` (for example, chunks whose second
    /// mapping is not a snapshot `STATE_ROWS` alias, or `2 MiB`-rounded boundary chunks of a
    /// two-tier KV cache) remain permanently mapped.
    pub(super) balloonable_device_end: u32,
    pub(super) active_device_pages: u32,
    pub(super) page_bytes: u64,
    pub(super) granule_pages: u32,
    /// Lowest page index where a balloon hole `[hole_start..balloonable_device_end)` may begin.
    /// Always covers page 0 (for captured graph padded page tables) and at least one full granule.
    pub(super) min_low_page: u32,
    /// Minimum achievable `active_device_pages` (`min_low_page + (max_device_pages - balloonable_device_end)`).
    pub(super) min_balloonable_page: u32,
    pub(super) max_device_bytes: u64,
    pub(super) chunks: Vec<BalloonChunkDescriptor>,
}

/// True when every snapshot row overlapping the `STATE_ROWS` byte range
/// `[row_offset..row_offset + len)` publishes a KV page range intersecting `pages`, so the
/// scheduler withholds each of those snapshots whenever a balloon hole covers `pages`.
/// Rows past `row_capacity` are allocation padding that no snapshot owns.
fn snapshot_rows_conflict_with_pages(
    cache: &flare_selene::CacheGeometry,
    execution_rows: u64,
    row_offset: u64,
    len: u64,
    pages: std::ops::Range<u32>,
) -> bool {
    let row_bytes = cache.row.unit_bytes;
    if row_bytes == 0 {
        return false;
    }
    let first_row = row_offset / row_bytes;
    let end_row = row_offset
        .saturating_add(len)
        .div_ceil(row_bytes)
        .min(cache.row_capacity);
    (first_row..end_row).all(|row| {
        row.checked_sub(execution_rows)
            .and_then(|snapshot| cache.snapshot_pages.get(snapshot as usize))
            .is_some_and(|range| {
                range.start < range.end && range.start < pages.end && pages.start < range.end
            })
    })
}

/// A lower boundary on one plane or rank can split a chunk on another. Repeat until the
/// exclusive end of the hole is a chunk boundary on every plane and rank.
fn lower_balloon_end<'a>(
    mut end: u32,
    chunks: impl Iterator<Item = &'a BalloonChunkDescriptor> + Clone,
) -> u32 {
    loop {
        let previous = end;
        for chunk in chunks.clone() {
            if chunk.first_page < end && end < chunk.end_page {
                end = chunk.first_page;
            }
        }
        if previous == end {
            return end;
        }
    }
}

impl BalloonPlan {
    pub(super) fn build(
        shared: &SharedCachePlan,
        cache: &flare_selene::CacheGeometry,
        local_device_pages: Option<u32>,
    ) -> Option<Self> {
        if cache.planes.is_empty() || cache.page_capacity == 0 {
            return None;
        }
        let plane_map: HashMap<&str, (u64, u64)> = cache
            .planes
            .iter()
            .map(|p| (p.name.as_str(), (p.address, p.unit_bytes)))
            .collect();
        let page_bytes: u64 = cache
            .planes
            .iter()
            .fold(0u64, |acc, p| acc.saturating_add(p.unit_bytes));
        if page_bytes == 0 {
            return None;
        }
        let page_cap_u32 = u32::try_from(cache.page_capacity).unwrap_or(u32::MAX);
        let device_cap = local_device_pages.unwrap_or(page_cap_u32).min(page_cap_u32);
        if device_cap == 0 {
            return None;
        }
        // Snapshot rows follow the execution rows in `STATE_ROWS`; only aliases starting inside
        // the snapshot rows may be unmapped, because execution rows stay live for every request.
        let execution_rows = cache
            .row_capacity
            .saturating_sub(cache.snapshot_pages.len() as u64);
        let snapshot_rows_start = cache
            .row
            .address
            .saturating_add(execution_rows.saturating_mul(cache.row.unit_bytes));

        let mut candidate_chunks = Vec::new();
        let mut max_device_pages = 0u32;
        let mut max_device_bytes = 0u64;
        let mut low_non_balloonable_end = 0u32;
        let mut balloonable_device_end = device_cap;

        for (chunk_index, chunk) in shared.chunks.iter().enumerate() {
            if chunk.tier != ChunkTier::Device || chunk.read_only {
                continue;
            }
            // Device KV chunks strictly within `[0..device_cap)` are balloonable when they carry
            // exactly one KV-plane mapping covering the whole physical allocation plus at most
            // one snapshot-row `STATE_ROWS` alias whose every row publishes a KV page range
            // intersecting the chunk. The scheduler withholds every snapshot whose alias page
            // range intersects the balloon hole, so unmapping both aliases never removes a row
            // a live snapshot owns. Fixed `STATE_ROWS` chunks, `pin_in_device`
            // host-range chunks (`end_page > device_cap`), and `2 MiB`-rounded device/host
            // straddlers stay permanently mapped.
            let mut kv_mapping: Option<(&str, u64, u64, u64, u64)> = None;
            let mut kv_mappings = 0usize;
            let mut snapshot_alias: Option<(u64, u64)> = None;
            let mut snapshot_aliases = 0usize;
            let mut other_mappings = 0usize;
            for (name, addr, len) in &chunk.mappings {
                if let Some(&(base, unit)) = plane_map.get(name.as_str())
                    && unit > 0
                    && *addr >= base
                {
                    kv_mappings += 1;
                    kv_mapping.get_or_insert((name.as_str(), *addr, *len, base, unit));
                } else if *name == cache.row.name
                    && *addr >= snapshot_rows_start
                    && *len <= chunk.bytes
                {
                    snapshot_aliases += 1;
                    snapshot_alias.get_or_insert((*addr, *len));
                } else {
                    other_mappings += 1;
                }
            }
            let Some((name, addr, len, base, unit)) = kv_mapping else {
                continue;
            };
            let unmappable_aliases = kv_mappings == 1
                && other_mappings == 0
                && snapshot_aliases <= 1
                && len == chunk.bytes
                && chunk.mappings[0].0 == name;
            let rel_start = addr - base;
            let rel_end = rel_start.saturating_add(len);
            let first_page = u32::try_from(rel_start / unit)
                .unwrap_or(page_cap_u32)
                .min(page_cap_u32);
            let end_page = u32::try_from(rel_end.div_ceil(unit))
                .unwrap_or(page_cap_u32)
                .min(page_cap_u32);
            if first_page >= device_cap {
                // `pin_in_device` chunk wholly in the host-tier page range `[device_cap..page_cap)`.
                continue;
            }
            let clamped_end = end_page.min(device_cap);
            max_device_pages = max_device_pages.max(clamped_end);
            let device_len = if end_page <= device_cap {
                len
            } else {
                ((clamped_end.saturating_sub(first_page)) as u64).saturating_mul(unit)
            };
            max_device_bytes = max_device_bytes.saturating_add(device_len);

            // The scheduler withholds a snapshot only while its published KV page range
            // intersects the hole. A row whose bytes in this chunk back only KV alignment
            // padding past `page_capacity` publishes no conflict with these pages, so
            // unmapping the chunk would strip a row a reservable snapshot owns.
            let aliased_rows_withheld = snapshot_alias.is_none_or(|(alias_addr, alias_len)| {
                snapshot_rows_conflict_with_pages(
                    cache,
                    execution_rows,
                    alias_addr - cache.row.address,
                    alias_len,
                    first_page..end_page,
                )
            });
            if unmappable_aliases
                && aliased_rows_withheld
                && end_page <= device_cap
                && end_page > first_page
            {
                candidate_chunks.push(BalloonChunkDescriptor {
                    chunk_index,
                    bytes: chunk.bytes,
                    mappings: chunk
                        .mappings
                        .iter()
                        .map(|(name, address, length)| (name.clone(), *address, *length as usize))
                        .collect(),
                    first_page,
                    end_page,
                });
            } else if first_page == 0 {
                // Low non-balloonable or boundary-straddling chunk covering page 0.
                low_non_balloonable_end = low_non_balloonable_end.max(clamped_end);
            } else {
                // High non-balloonable chunk or `device_cap` straddler: keep
                // `[first_page..max_device_pages)` permanently mapped.
                balloonable_device_end = balloonable_device_end.min(first_page);
            }
        }
        if candidate_chunks.is_empty() || max_device_pages == 0 {
            return None;
        }
        let balloonable_device_end = lower_balloon_end(
            balloonable_device_end.min(max_device_pages),
            candidate_chunks.iter(),
        );

        let chunks: Vec<BalloonChunkDescriptor> = candidate_chunks
            .into_iter()
            .filter(|c| c.end_page <= balloonable_device_end)
            .collect();
        if chunks.is_empty() {
            return None;
        }

        let granule_pages = chunks
            .iter()
            .map(|c| c.end_page.saturating_sub(c.first_page))
            .max()
            .unwrap_or(1)
            .max(1);
        let page0_end = chunks
            .iter()
            .filter(|c| c.first_page == 0)
            .map(|c| c.end_page)
            .max()
            .unwrap_or(1)
            .max(1);

        // Permanently protect page 0 (used as padded page-table target by captured CUDA graphs)
        // and at least one full granule so `writable_page_capacity()` never reaches zero.
        let mut min_low_page = low_non_balloonable_end
            .max(page0_end)
            .max(granule_pages)
            .min(balloonable_device_end);
        loop {
            let mut raised = min_low_page;
            for chunk in &chunks {
                if chunk.first_page < raised && chunk.end_page > raised {
                    raised = raised.max(chunk.end_page);
                }
            }
            if raised == min_low_page || raised >= balloonable_device_end {
                min_low_page = raised.min(balloonable_device_end);
                break;
            }
            min_low_page = raised;
        }

        let permanently_mapped_top = max_device_pages.saturating_sub(balloonable_device_end);
        let min_balloonable_page = min_low_page
            .saturating_add(permanently_mapped_top)
            .min(max_device_pages);

        Some(Self {
            max_device_pages,
            balloonable_device_end,
            active_device_pages: max_device_pages,
            page_bytes,
            granule_pages,
            min_low_page,
            min_balloonable_page,
            max_device_bytes,
            chunks,
        })
    }

    /// Round `hole_start` up to the lowest page index in `[min_low_page, balloonable_end]` that
    /// never splits any balloonable device VMM chunk across any KV plane.
    pub(super) fn align_hole_start(&self, hole_start: u32, balloonable_end: u32) -> u32 {
        let cap = balloonable_end.min(self.balloonable_device_end);
        let floor = self.min_low_page.min(cap);
        let mut aligned = hole_start.clamp(floor, cap);
        loop {
            let mut raised = aligned;
            for chunk in &self.chunks {
                if chunk.end_page <= cap && chunk.first_page < raised && chunk.end_page > raised {
                    raised = raised.max(chunk.end_page);
                }
            }
            if raised == aligned || raised >= cap {
                return raised.min(cap);
            }
            aligned = raised;
        }
    }

    /// Round `target_pages` (total active mapped device pages) up to the lowest aligned active
    /// device page count `>= target_pages` that never splits any balloonable device VMM chunk and
    /// never crosses below `min_balloonable_page`.
    #[cfg(test)]
    pub(super) fn align_pages(&self, target_pages: u32) -> u32 {
        let top = self.max_device_pages.saturating_sub(self.balloonable_device_end);
        let desired_hole = target_pages.min(self.max_device_pages).saturating_sub(top);
        let aligned_hole = self.align_hole_start(desired_hole, self.balloonable_device_end);
        aligned_hole.saturating_add(top).min(self.max_device_pages)
    }

    pub(super) fn mapped_bytes(&self, unmapped: &HashSet<usize>) -> u64 {
        let unmapped_bytes: u64 = self
            .chunks
            .iter()
            .filter(|c| unmapped.contains(&c.chunk_index))
            .map(|c| c.bytes)
            .sum();
        self.max_device_bytes.saturating_sub(unmapped_bytes)
    }

    pub(super) fn chunks_to_unmap(
        &self,
        aligned_hole_start: u32,
        balloonable_end: u32,
        unmapped: &HashSet<usize>,
    ) -> Vec<&BalloonChunkDescriptor> {
        let cap = balloonable_end.min(self.balloonable_device_end);
        self.chunks
            .iter()
            .filter(|c| {
                c.first_page >= aligned_hole_start
                    && c.end_page <= cap
                    && !unmapped.contains(&c.chunk_index)
            })
            .collect()
    }

    pub(super) fn chunks_to_remap(
        &self,
        aligned_hole_start: u32,
        unmapped: &HashSet<usize>,
    ) -> Vec<&BalloonChunkDescriptor> {
        self.chunks
            .iter()
            .filter(|c| c.first_page < aligned_hole_start && unmapped.contains(&c.chunk_index))
            .collect()
    }
}

/// Compact borrowed view of one rank's VMM state exposed to the adapter runtime.
pub(super) struct AdapterRankView<'a> {
    pub(super) driver: &'a Arc<Driver>,
    pub(super) context: Handle,
    pub(super) execution_context: Handle,
    pub(super) device: i32,
    pub(super) rank: usize,
    pub(super) integrated: bool,
    pub(super) host_vmm: bool,
    pub(super) compute_partition: Option<super::PartitionClusterContext>,
    pub(super) sleeping: bool,
    pub(super) poisoned: bool,
    pub(super) fixed_allocations: &'a [FixedVmmAllocation],
}

/// Per-rank CUDA VMM backing state shared between `NativeResources` teardown and `SleepController`.
pub(super) struct RankVmmState {
    driver: Arc<Driver>,
    context: Handle,
    execution_context: Handle,
    device: i32,
    rank: usize,
    integrated: bool,
    host_vmm: bool,
    compute_partition: Option<super::PartitionClusterContext>,
    multi_host: bool,
    peer_readers: HashMap<u64, Vec<(usize, i32)>>,
    persistent_worker: Option<Arc<PersistentWorkerRuntime>>,
    async_transfers: Vec<Arc<AsyncTransferRuntime>>,
    wake_tuning_graphs: Vec<WakeTuningGraph>,
    /// Surviving CUDA modules owned by `NativeResources` (shared with serving graphs or stateful),
    /// cleared in `take_teardown_mappings` before `destroy_execution_resources` unloads modules.
    surviving_modules: HashMap<String, Handle>,
    has_non_vmm_device_allocations: bool,
    fixed_allocations: Vec<FixedVmmAllocation>,
    shared_cache: Option<SharedCachePlan>,
    allocation_bases: HashMap<String, u64>,
    reload_plan: Option<DeviceReloadPlan>,
    /// Authoritative set of currently mapped VMM `(address, nbytes)` ranges per allocation name.
    active_mappings: HashMap<String, Vec<(u64, usize)>>,
    balloon_plan: Option<BalloonPlan>,
    unmapped_balloon_chunks: HashSet<usize>,
    sleeping_level: Option<SleepLevel>,
    sleeping_level1_backing: Option<Level1Backing>,
    poisoned: bool,
    undrained_wake_work: bool,
    reclaimed_bytes: u64,
    kept_mapped_bytes: u64,
    host_backup_bytes: u64,
    host_backups: Vec<(u64, Vec<u8>)>,
    host_vmm_backups: Vec<HostVmmBackupChunk>,
    host_vmm_location: Option<Location>,
    host_vmm_alignment: usize,
    progressive_chunks: ProgressiveChunkTracker,
    promotion_staging: Option<PromotionStaging>,
    tuning_backups: Vec<TuningBackupEntry>,
}

impl Drop for RankVmmState {
    fn drop(&mut self) {
        self.release_host_vmm_resources();
    }
}

// SAFETY: Every CUDA operation binds `self.context` or `self.execution_context`, and all state
// mutations are serialized by the enclosing `Mutex<RankVmmState>`.
unsafe impl Send for RankVmmState {}

impl RankVmmState {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_rank(
        rank: &NativeResources,
        multi_host: bool,
        pinned_allocations: &HashSet<String>,
        payload_backed_allocations: &HashSet<String>,
        zero_on_level2_allocations: &HashSet<String>,
        wake_tuning_graphs: Vec<WakeTuningGraph>,
        reload_plan: Option<DeviceReloadPlan>,
    ) -> Self {
        let shared_names: HashSet<&str> = rank
            .shared_cache_plan
            .as_ref()
            .map(|plan| plan.allocation_names.iter().map(String::as_str).collect())
            .unwrap_or_default();
        let mut has_non_vmm_device_allocations = false;
        let mut fixed_allocations = Vec::new();
        let mut allocation_bases = HashMap::new();
        let mut active_mappings = HashMap::new();
        for (name, storage) in &rank.allocations {
            if !matches!(storage.memory, Memory::Device) || storage.nbytes == 0 {
                continue;
            }
            if !storage.fixed {
                has_non_vmm_device_allocations = true;
                continue;
            }
            allocation_bases.insert(name.clone(), storage.address);
            active_mappings.insert(name.clone(), storage.mappings.clone());
            if shared_names.contains(name.as_str()) {
                continue;
            }
            let pinned = pinned_allocations.contains(name);
            let preserve_in_level1 = !pinned && payload_backed_allocations.contains(name);
            let zero_on_level2_wake = !pinned && zero_on_level2_allocations.contains(name);
            fixed_allocations.push(FixedVmmAllocation {
                name: name.clone(),
                address: storage.address,
                nbytes: storage.nbytes,
                pinned,
                preserve_in_level1,
                zero_on_level2_wake,
            });
        }
        fixed_allocations.sort_by(|a, b| a.name.cmp(&b.name));
        Self {
            driver: Arc::clone(&rank.driver),
            context: rank.context,
            execution_context: rank.execution_context(),
            device: rank.device,
            rank: rank.rank,
            integrated: rank.is_unified(),
            host_vmm: rank.host_vmm,
            compute_partition: rank.compute_partition_cluster(),
            multi_host,
            peer_readers: rank.peer_readers.clone(),
            persistent_worker: rank.persistent_worker.clone(),
            async_transfers: rank.async_transfers.clone(),
            wake_tuning_graphs,
            surviving_modules: rank.modules.iter().cloned().collect(),
            has_non_vmm_device_allocations,
            fixed_allocations,
            shared_cache: rank.shared_cache_plan.clone(),
            allocation_bases,
            reload_plan,
            active_mappings,
            balloon_plan: rank
                .shared_cache_plan
                .as_ref()
                .zip(rank.cache.as_ref())
                .and_then(|(shared, cache)| BalloonPlan::build(shared, cache, rank.device_pages)),
            unmapped_balloon_chunks: HashSet::new(),
            sleeping_level: None,
            sleeping_level1_backing: None,
            poisoned: false,
            undrained_wake_work: false,
            reclaimed_bytes: 0,
            kept_mapped_bytes: 0,
            host_backup_bytes: 0,
            host_backups: Vec::new(),
            host_vmm_backups: Vec::new(),
            host_vmm_location: None,
            host_vmm_alignment: 0,
            progressive_chunks: ProgressiveChunkTracker::default(),
            promotion_staging: None,
            tuning_backups: Vec::new(),
        }
    }

    pub(super) fn has_undrained_wake_work(&self) -> bool {
        self.undrained_wake_work
    }

    /// Poison sleep state, drop retained executable handles and host backups, and take every
    /// currently mapped VMM range during `NativeResources` teardown.
    pub(super) fn take_teardown_mappings(&mut self) -> Vec<(u64, usize)> {
        self.poisoned = true;
        self.wake_tuning_graphs.clear();
        self.surviving_modules.clear();
        if let Some(reload) = self.reload_plan.as_mut() {
            reload.cold_wake = None;
        }
        self.host_backups.clear();
        self.tuning_backups.clear();
        self.release_host_vmm_resources();
        let mut remaining = Vec::new();
        for (_, mappings) in self.active_mappings.drain() {
            remaining.extend(mappings);
        }
        remaining
    }

    fn device_vmm_properties(&self) -> AllocationProperties {
        AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location {
                kind: 1,
                device: self.device,
            },
            windows: null_mut(),
            flags: [0; 8],
        }
    }

    fn probe_host_vmm_support(&mut self) -> Result<Option<(Location, usize)>> {
        if let Some(location) = self.host_vmm_location
            && self.host_vmm_alignment > 0
        {
            return Ok(Some((location, self.host_vmm_alignment)));
        }
        if self.integrated {
            return Ok(None);
        }
        // SAFETY: `self.context` and `self.device` stay valid for `NativeResources` lifetime.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            let dev_props = self.device_vmm_properties();
            let mut dev_gran = 0usize;
            self.driver.check(
                "cuMemGetAllocationGranularity(device)",
                (self.driver.granularity)(&mut dev_gran, &dev_props, 0),
            )?;
            let Some((host_props, host_gran)) =
                super::host::host_vmm_properties(&self.driver, self.device)?
            else {
                return Ok(None);
            };
            let alignment = checked_lcm(dev_gran, host_gran).ok_or_else(|| {
                invalid(format!(
                    "invalid VMM alignment lcm(dev={dev_gran:#x}, host={host_gran:#x})"
                ))
            })?;
            self.host_vmm_location = Some(host_props.location);
            self.host_vmm_alignment = alignment;
            Ok(Some((host_props.location, alignment)))
        }
    }

    fn ensure_promotion_staging(&mut self, min_bytes: usize) -> Result<u64> {
        let alignment = self.host_vmm_alignment;
        if alignment == 0 {
            return Err(invalid("promotion staging requires probed host VMM alignment"));
        }
        if let Some(staging) = self.promotion_staging
            && staging.is_mapped()
        {
            self.poisoned = true;
            return Err(invalid(
                "promotion staging VA is still mapped after a prior unmap failure",
            ));
        }
        let needed = round_up_alignment(min_bytes.max(alignment), alignment)
            .ok_or_else(|| invalid("promotion staging size overflow"))?;
        if let Some(staging) = self.promotion_staging
            && staging.can_reuse(needed)
        {
            return Ok(staging.va);
        }
        if self.promotion_staging.is_some() {
            self.free_promotion_staging()?;
        }
        let mut va = 0u64;
        // SAFETY: `self.context` is valid; staging VA is tracked by `self.promotion_staging`.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver.check(
                "cuMemAddressReserve(promotion_staging)",
                (self.driver.reserve)(&mut va, needed, alignment, 0, 0),
            )?;
        }
        self.promotion_staging = Some(PromotionStaging {
            va,
            reserved_bytes: needed,
            mapped_bytes: None,
        });
        Ok(va)
    }

    fn free_promotion_staging(&mut self) -> Result<()> {
        let Some(staging) = self.promotion_staging else {
            return Ok(());
        };
        if staging.is_mapped() {
            self.poisoned = true;
            return Err(invalid(
                "cannot free promotion staging VA while a mapping is still active",
            ));
        }
        if self.context.is_null() {
            self.promotion_staging = None;
            return Ok(());
        }
        // SAFETY: `staging.mapped_bytes` is `None`; VA is unmapped.
        let free_res = unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver.check(
                "cuMemAddressFree(promotion_staging)",
                (self.driver.release_address)(staging.va, staging.reserved_bytes),
            )
        };
        if free_res.is_ok() {
            self.promotion_staging = None;
        }
        free_res
    }

    fn release_host_vmm_resources(&mut self) {
        let mut owned_handles: Vec<u64> = self
            .host_vmm_backups
            .drain(..)
            .filter(|chunk| !chunk.reused_from_progressive)
            .map(|chunk| chunk.host_handle)
            .collect();
        owned_handles.extend(self.progressive_chunks.take_all_host_handles());
        let staging = self.promotion_staging.take();
        if self.undrained_wake_work
            || (owned_handles.is_empty() && staging.is_none())
            || self.context.is_null()
        {
            // When unconfirmed GPU work may still be accessing staging/Host-VMM allocations,
            // retain handles and staging VA until process exit rather than freeing live DMA targets.
            return;
        }
        // SAFETY: Releasing retained physical handles while VAs remain mapped is legal in CUDA
        // VMM (mappings keep an internal reference until unmapped during teardown). Fail closed
        // without releasing if the dropping thread's context cannot be saved or `self.context`
        // cannot be bound.
        unsafe {
            let mut previous = null_mut();
            if (self.driver.context_get)(&mut previous) != 0 {
                return;
            }
            if (self.driver.context_set)(self.context) != 0 {
                return;
            }
            for handle in owned_handles {
                let _ = (self.driver.physical_release)(handle);
            }
            if let Some(staging) = staging {
                let unmap_ok = match staging.mapped_bytes {
                    Some(mapped_len) => (self.driver.unmap)(staging.va, mapped_len) == 0,
                    None => true,
                };
                if unmap_ok {
                    let _ = (self.driver.release_address)(staging.va, staging.reserved_bytes);
                }
            }
            if previous != self.context {
                let _ = (self.driver.context_set)(previous);
            }
        }
    }

    fn release_physical_handles(&self, handles: impl IntoIterator<Item = u64>) {
        let handles: Vec<u64> = handles.into_iter().collect();
        if handles.is_empty() || self.context.is_null() {
            return;
        }
        // SAFETY: `self.context` is a live CUDA context for this rank; bind it only when the
        // caller context can be saved and restored cleanly.
        unsafe {
            let mut previous = null_mut();
            if (self.driver.context_get)(&mut previous) != 0 {
                return;
            }
            if (self.driver.context_set)(self.context) != 0 {
                return;
            }
            for handle in handles {
                let _ = (self.driver.physical_release)(handle);
            }
            if previous != self.context {
                let _ = (self.driver.context_set)(previous);
            }
        }
    }

    fn release_created_host_vmm_handles(&self, chunks: &mut Vec<HostVmmBackupChunk>) {
        self.release_physical_handles(chunks.drain(..).map(|c| c.host_handle));
    }

    /// Release raw `cuMemCreate` Host-VMM handles directly without switching the caller thread's
    /// CUDA context, used as a spawn-failure fallback so unconsumed handles never leak until exit.
    fn release_raw_host_vmm_handles(&self, chunks: &mut Vec<HostVmmBackupChunk>) {
        for chunk in chunks.drain(..) {
            unsafe {
                let _ = (self.driver.physical_release)(chunk.host_handle);
            }
        }
    }

    /// Preflight free VRAM for the first pending chunk before pausing background workers so
    /// persistent VRAM shortfalls avoid tearing down and respawning worker threads.
    fn preflight_promotion_vram_for_budget(&self, budget_bytes: usize) -> Result<()> {
        if self.context.is_null() || budget_bytes == 0 {
            return Ok(());
        }
        let batch = self.progressive_chunks.select_next_batch(budget_bytes);
        let Some(&first_idx) = batch.first() else {
            return Ok(());
        };
        let required_bytes = self.progressive_chunks.chunks[first_idx].nbytes;
        if required_bytes == 0 {
            return Ok(());
        }
        let mut free_bytes = 0usize;
        let mut total_bytes = 0usize;
        // SAFETY: `self.context` is a live CUDA context for this rank; save/restore previous.
        let query_ok = unsafe {
            let mut previous = null_mut();
            if (self.driver.context_get)(&mut previous) != 0 {
                return Ok(());
            }
            if (self.driver.context_set)(self.context) != 0 {
                return Ok(());
            }
            let rc = (self.driver.memory_info)(&mut free_bytes, &mut total_bytes);
            if previous != self.context {
                let _ = (self.driver.context_set)(previous);
            }
            rc == 0
        };
        if query_ok {
            check_promotion_vram_headroom(free_bytes, required_bytes, self.rank)?;
        }
        Ok(())
    }

    fn grant_local_access(&self, address: u64, nbytes: usize) -> Result<()> {
        let access = Access {
            location: Location {
                kind: 1,
                device: self.device,
            },
            flags: 3,
        };
        // SAFETY: `address..address+nbytes` is currently mapped in `self.context`.
        unsafe {
            self.driver.check(
                "cuMemSetAccess(promotion_staging)",
                (self.driver.access)(address, nbytes, &access, 1),
            )
        }
    }

    /// Map `handle` onto the rank-private staging VA for `nbytes`, grant local access, run `op`,
    /// and unmap ONLY when no unconfirmed GPU copy remains in flight. If async GPU work was
    /// submitted and `cuCtxSynchronize` failed (`StagingWorkError::UnconfirmedDrain`), retains
    /// `mapped_bytes`, marks both `poisoned` and `undrained_wake_work`, and fails closed so neither
    /// the staging VA nor the underlying physical handle is unmapped or freed while DMA may run.
    fn with_staging_mapped(
        &mut self,
        label: &str,
        handle: u64,
        nbytes: usize,
        op: impl FnOnce(&Driver, u64) -> std::result::Result<(), StagingWorkError>,
    ) -> Result<()> {
        let staging_va = self.ensure_promotion_staging(nbytes)?;
        // SAFETY: `staging_va` is private to this rank and tracked in `self.promotion_staging`.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver.check(
                &format!("cuMemMap({label})"),
                (self.driver.map)(staging_va, nbytes, 0, handle, 0),
            )?;
        }
        if let Some(staging) = self.promotion_staging.as_mut() {
            staging.mapped_bytes = Some(nbytes);
        }
        let op_res = match self.grant_local_access(staging_va, nbytes) {
            Ok(()) => op(&self.driver, staging_va),
            Err(err) => Err(StagingWorkError::NotSubmitted(err)),
        };
        if let Err(StagingWorkError::UnconfirmedDrain(drain_err)) = op_res {
            self.poisoned = true;
            self.undrained_wake_work = true;
            return Err(invalid(format!(
                "{label} failed to confirm GPU copy drain (retaining staging mapping): {drain_err}"
            )));
        }
        let op_res = match op_res {
            Ok(()) => Ok(()),
            Err(StagingWorkError::NotSubmitted(err)) => Err(err),
            Err(StagingWorkError::UnconfirmedDrain(_)) => unreachable!(),
        };
        let unmap_res = unsafe {
            self.driver.check(
                &format!("cuMemUnmap({label})"),
                (self.driver.unmap)(staging_va, nbytes),
            )
        };
        match unmap_res {
            Ok(()) => {
                if let Some(staging) = self.promotion_staging.as_mut() {
                    staging.mapped_bytes = None;
                }
                op_res
            }
            Err(unmap_err) => {
                // Keep `mapped_bytes = Some(nbytes)` and poison the rank even if `op_res` also
                // failed so cleanup errors are never masked and occupied staging is never reused.
                self.poisoned = true;
                match op_res {
                    Ok(()) => Err(unmap_err),
                    Err(op_err) => Err(invalid(format!(
                        "{label} failed ({op_err}) and staging unmap failed: {unmap_err}"
                    ))),
                }
            }
        }
    }

    fn copy_via_staging_from_device_to_handle(
        &mut self,
        src_device_va: u64,
        dst_handle: u64,
        nbytes: usize,
    ) -> Result<()> {
        self.with_staging_mapped("staging_backup", dst_handle, nbytes, |driver, staging_va| {
            unsafe {
                driver
                    .check(
                        "cuMemcpyDtoD_v2(staging_backup)",
                        (driver.copy_dto_d)(staging_va, src_device_va, nbytes),
                    )
                    .map_err(StagingWorkError::NotSubmitted)?;
                driver
                    .check("cuCtxSynchronize(staging_backup)", (driver.context_sync)())
                    .map_err(StagingWorkError::UnconfirmedDrain)
            }
        })
    }

    fn copy_via_staging_from_handle_to_device(
        &mut self,
        dst_device_va: u64,
        src_handle: u64,
        nbytes: usize,
    ) -> Result<()> {
        self.with_staging_mapped("staging_restore", src_handle, nbytes, |driver, staging_va| {
            unsafe {
                driver
                    .check(
                        "cuMemcpyDtoD_v2(staging_restore)",
                        (driver.copy_dto_d)(dst_device_va, staging_va, nbytes),
                    )
                    .map_err(StagingWorkError::NotSubmitted)?;
                driver
                    .check("cuCtxSynchronize(staging_restore)", (driver.context_sync)())
                    .map_err(StagingWorkError::UnconfirmedDrain)
            }
        })
    }

    fn download_from_handle_via_staging(
        &mut self,
        src_handle: u64,
        chunk_nbytes: usize,
        offset: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        self.with_staging_mapped(
            "staging_download",
            src_handle,
            chunk_nbytes,
            |driver, staging_va| unsafe {
                driver
                    .check(
                        "cuMemcpyDtoH_v2(staging_download)",
                        (driver.download)(
                            dst.as_mut_ptr().cast(),
                            staging_va + offset as u64,
                            dst.len(),
                        ),
                    )
                    .map_err(StagingWorkError::NotSubmitted)?;
                driver
                    .check("cuCtxSynchronize(staging_download)", (driver.context_sync)())
                    .map_err(StagingWorkError::UnconfirmedDrain)
            },
        )
    }

    fn validate_sleepable(&self, level: SleepLevel) -> Result<()> {
        let has_unhealthy_async_transfers = self.async_transfers.iter().any(|channel| {
            validate_channel_health_paused(
                channel.name(),
                channel.rank(),
                channel.state(),
                channel.fatal_error(),
            )
            .is_err()
        });
        validate_sleepable_state(SleepValidationInput {
            poisoned: self.poisoned,
            has_non_vmm_device_allocations: self.has_non_vmm_device_allocations,
            integrated: self.integrated,
            has_async_transfers: !self.async_transfers.is_empty(),
            has_wake_tuning_graphs: !self.wake_tuning_graphs.is_empty(),
            has_unhealthy_async_transfers,
            sleeping_level: self.sleeping_level,
            has_reload_plan: self.reload_plan.is_some(),
            level,
        })
    }

    fn level1_backup_bytes(&self) -> u64 {
        let spans = self
            .reload_plan
            .as_ref()
            .map_or(&[][..], |reload| reload.tuning_output_spans.as_slice());
        planned_level1_backup_bytes(&self.fixed_allocations, spans)
    }

    pub(super) fn pause_workers(&self) -> Result<()> {
        if let Some(worker) = self.persistent_worker.as_ref() {
            worker.pause()?;
        }
        for channel in self.async_transfers.iter().rev() {
            channel.pause()?;
        }
        Ok(())
    }

    /// Resume workers after a pre-unmap sleep backup rollback or adapter switch where all device
    /// pools, completion slots, and directory tables stayed live and untouched.
    pub(super) fn resume_workers(&self) -> Result<()> {
        for channel in &self.async_transfers {
            channel.start()?;
        }
        if let Some(worker) = self.persistent_worker.as_ref() {
            worker.start()?;
        }
        Ok(())
    }

    /// Reset async-transfer rings and completions, start transfer workers, replay referenced
    /// startup tuning graphs on single-host deployments under one aggregate per-rank deadline,
    /// and start any persistent worker. On multi-host deployments, referenced tuning graphs
    /// replay over coordinated `TUNE`/`TUNED` after every host finishes VMM remap and channel
    /// startup so cross-host collectives inside tuning graphs run concurrently.
    fn wake_workers_and_tuning(&mut self) -> Result<()> {
        if !self.async_transfers.is_empty() {
            for channel in &self.async_transfers {
                channel.reset_control_for_wake()?;
                channel.start()?;
            }
            if !self.multi_host {
                let deadline = Instant::now() + WAKE_TUNING_TIMEOUT;
                for idx in 0..self.wake_tuning_graphs.len() {
                    let graph = self.wake_tuning_graphs[idx].clone();
                    self.replay_wake_tuning_graph(&graph, deadline)?;
                }
            }
        }
        if let Some(worker) = self.persistent_worker.as_ref() {
            worker.start()?;
        }
        Ok(())
    }

    fn replay_wake_tuning_graph(&mut self, graph: &WakeTuningGraph, deadline: Instant) -> Result<()> {
        // SAFETY: `self.execution_context` and `graph.executable` remain owned by
        // `NativeResources` for the serving lifetime, `destroy_execution_resources` poisons
        // `RankVmmState` before destroying executables, and all VMM mappings and async-transfer
        // workers are live before this call.
        let driver = Arc::clone(&self.driver);
        let execution_context = self.execution_context;
        let rank = self.rank;
        let async_transfers = &self.async_transfers;
        let result = unsafe {
            launch_and_drain_tuning_graph(
                &driver,
                execution_context,
                rank,
                &graph.name,
                graph.executable,
                graph.status_address,
                deadline,
                "wake",
                WAKE_TUNING_DRAIN_TIMEOUT,
                || {
                    for channel in async_transfers {
                        validate_channel_health(
                            channel.name(),
                            channel.rank(),
                            channel.state(),
                            channel.fatal_error(),
                        )?;
                    }
                    Ok(())
                },
            )
        };
        match result {
            Ok(()) => Ok(()),
            Err(err) => {
                if !err.drained {
                    self.undrained_wake_work = true;
                }
                Err(err.error)
            }
        }
    }

    /// Replay torn-down early startup tuning graphs on demand during level-2 VMM cold wake
    /// (after fixed allocations + payload reload + relocations, BEFORE remapping `shared_cache`),
    /// immediately destroying each temporary `CUgraphExec` and unloading its exclusive modules.
    fn replay_cold_wake_tuning_graphs(&mut self, deadline: Instant) -> Result<()> {
        let Some(plan) = self
            .reload_plan
            .as_ref()
            .and_then(|reload| reload.cold_wake.as_ref())
        else {
            return Ok(());
        };
        if plan.graphs.is_empty() {
            return Ok(());
        }
        let ctx = super::TuningReplayContext {
            driver: &self.driver,
            base_context: self.context,
            execution_context: self.execution_context,
            rank: self.rank,
            device_sms: plan.device_sms,
            partition_cluster: plan.compute_partition,
            reference_allocations: &plan.reference_allocations,
            host_vmm: plan.host_vmm,
            surviving_modules: &self.surviving_modules,
            deadline,
            phase_label: "cold-wake",
            drain_timeout: WAKE_TUNING_DRAIN_TIMEOUT,
            load_exclusive_modules: true,
        };
        let mut undrained = false;
        let replay_result = (|| -> Result<()> {
            for cold_graph in &plan.graphs {
                if let Err(err) =
                    unsafe { super::execute_cold_wake_tuning_graph(&ctx, cold_graph) }
                {
                    if !err.drained {
                        undrained = true;
                    }
                    return Err(err.error);
                }
            }
            Ok(())
        })();
        if undrained {
            self.undrained_wake_work = true;
            self.poisoned = true;
        }
        replay_result
    }

    fn sync_context(&self) -> Result<()> {
        // SAFETY: `self.context` stays alive for the lifetime of `NativeResources`.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver
                .check("cuCtxSynchronize", (self.driver.context_sync)())
        }
    }

    pub(super) fn adapter_view(&self) -> AdapterRankView<'_> {
        AdapterRankView {
            driver: &self.driver,
            context: self.context,
            execution_context: self.execution_context,
            device: self.device,
            rank: self.rank,
            integrated: self.integrated,
            host_vmm: self.host_vmm,
            compute_partition: self.compute_partition,
            sleeping: self.sleeping_level.is_some(),
            poisoned: self.poisoned,
            fixed_allocations: &self.fixed_allocations,
        }
    }

    #[cfg(test)]
    pub(super) fn test_for_adapter(
        driver: Arc<Driver>,
        context: Handle,
        execution_context: Handle,
        rank: usize,
        fixed_allocations: Vec<FixedVmmAllocation>,
        reload_plan: Option<DeviceReloadPlan>,
    ) -> Self {
        Self {
            driver,
            context,
            execution_context,
            device: 0,
            rank,
            integrated: false,
            host_vmm: false,
            compute_partition: None,
            multi_host: false,
            peer_readers: HashMap::new(),
            persistent_worker: None,
            async_transfers: Vec::new(),
            wake_tuning_graphs: Vec::new(),
            surviving_modules: HashMap::new(),
            has_non_vmm_device_allocations: false,
            fixed_allocations,
            shared_cache: None,
            allocation_bases: HashMap::new(),
            reload_plan,
            active_mappings: HashMap::new(),
            balloon_plan: None,
            unmapped_balloon_chunks: HashSet::new(),
            sleeping_level: None,
            sleeping_level1_backing: None,
            poisoned: false,
            undrained_wake_work: false,
            reclaimed_bytes: 0,
            kept_mapped_bytes: 0,
            host_backup_bytes: 0,
            host_backups: Vec::new(),
            host_vmm_backups: Vec::new(),
            host_vmm_location: None,
            host_vmm_alignment: 0,
            progressive_chunks: ProgressiveChunkTracker::default(),
            promotion_staging: None,
            tuning_backups: Vec::new(),
        }
    }

    #[cfg(test)]
    pub(super) fn test_set_sleeping(&mut self, level: Option<SleepLevel>) {
        self.sleeping_level = level;
    }

    #[cfg(test)]
    pub(super) fn test_set_poisoned(&mut self, poisoned: bool) {
        self.poisoned = poisoned;
    }

    #[cfg(test)]
    pub(super) fn test_set_persistent_worker(
        &mut self,
        worker: Option<Arc<PersistentWorkerRuntime>>,
    ) {
        self.persistent_worker = worker;
    }

    /// Reload clean base-core weights directly into mapped fixed-VA device allocations while
    /// persistent workers and async-transfer channels are already paused by the caller.
    ///
    /// When `dirty_ranges` is `Some(ranges)`, validates that every byte lies inside mapped
    /// non-pinned fixed allocations, zeros any sparse zero-initialized gaps or unwritten strided
    /// holes within `ranges`, and reloads only the overlapping payload slices and relocations
    /// (returning `Ok(0)` immediately when `ranges` is empty). When `None`, zeros uncovered sparse
    /// weight gaps in payload-backed (`!pinned && preserve_in_level1`) allocations while preserving
    /// runtime-published `capacity_target` and `tuning_output_spans`, then reloads every device
    /// payload chunk and relocation. Returns the total base bytes restored (payload plus zeroed).
    pub(super) fn reload_base_weights_in_place_paused(
        &mut self,
        dirty_ranges: Option<&[(u64, u64)]>,
    ) -> Result<u64> {
        if self.poisoned {
            return Err(Error::execution(
                ExecutionError::Drain,
                "cannot reload base weights on a poisoned rank",
            ));
        }
        if self.sleeping_level.is_some() {
            return Err(Error::admission(
                AdmissionError::Conflict,
                "cannot reload base weights while the rank is sleeping",
            ));
        }
        let reload = self
            .reload_plan
            .as_ref()
            .ok_or_else(|| invalid("base core lacks retained payload reload plan"))?;
        let merged_dirty =
            dirty_ranges.map(|ranges| crate::execution::merge_va_ranges(ranges.to_vec()));
        let (selective_plan, zero_ranges) = match merged_dirty.as_deref() {
            Some([]) => return Ok(0),
            Some(ranges) => {
                let mapped_fixed_ranges = crate::execution::merge_va_ranges(
                    self.fixed_allocations
                        .iter()
                        .filter(|alloc| !alloc.pinned && alloc.nbytes > 0)
                        .filter_map(|alloc| {
                            alloc
                                .address
                                .checked_add(alloc.nbytes as u64)
                                .map(|end| (alloc.address, end))
                        })
                        .collect(),
                );
                if !payload::subtract_va_ranges(ranges, &mapped_fixed_ranges).is_empty() {
                    return Err(invalid(
                        "dirty adapter base VA ranges extend outside mapped fixed allocations",
                    ));
                }
                let (plan, zeros) = reload.device_plan.subset_for_va_ranges(ranges)?;
                (Some(plan), zeros)
            }
            None => {
                let weight_alloc_ranges = crate::execution::merge_va_ranges(
                    self.fixed_allocations
                        .iter()
                        .filter(|alloc| !alloc.pinned && alloc.preserve_in_level1 && alloc.nbytes > 0)
                        .filter_map(|alloc| {
                            alloc
                                .address
                                .checked_add(alloc.nbytes as u64)
                                .map(|end| (alloc.address, end))
                        })
                        .collect(),
                );
                let mut preserved_runtime_spans =
                    Vec::with_capacity(reload.tuning_output_spans.len() + 1);
                if let Some((addr, _)) = reload.capacity_target {
                    preserved_runtime_spans.push((addr, addr.saturating_add(16)));
                }
                for span in &reload.tuning_output_spans {
                    if span.nbytes > 0 {
                        preserved_runtime_spans.push((
                            span.address,
                            span.address.saturating_add(span.nbytes as u64),
                        ));
                    }
                }
                let preserved_runtime_spans =
                    crate::execution::merge_va_ranges(preserved_runtime_spans);
                let raw_zeros = reload
                    .device_plan
                    .uncovered_va_ranges(&weight_alloc_ranges)?;
                let zeros = payload::subtract_va_ranges(&raw_zeros, &preserved_runtime_spans);
                (None, zeros)
            }
        };
        let active_plan = selective_plan.as_ref().unwrap_or(&reload.device_plan);
        let zero_bytes: u64 = zero_ranges
            .iter()
            .fold(0u64, |acc, &(s, e)| acc.saturating_add(e.saturating_sub(s)));
        let bytes_reloaded = active_plan.planned_bytes().saturating_add(zero_bytes);
        if bytes_reloaded == 0 && selective_plan.is_some() {
            return Ok(0);
        }
        // SAFETY: Serving work has drained and all base fixed-VA allocations remain backed.
        unsafe {
            self.driver.check(
                "cuCtxSetCurrent(adapter_base_reload)",
                (self.driver.context_set)(self.context),
            )?;
            self.driver.check(
                "cuCtxSynchronize(pre_adapter_base_reload)",
                (self.driver.context_sync)(),
            )?;
            for &(z_start, z_end) in &zero_ranges {
                let z_len = usize::try_from(z_end - z_start)
                    .map_err(|_| invalid("dirty zero-fill range exceeds address space"))?;
                self.driver.check(
                    "cuMemsetD8_v2(adapter_base_zero_gap)",
                    (self.driver.zero)(z_start, 0, z_len),
                )?;
            }
            if !zero_ranges.is_empty() {
                // `cuMemsetD8_v2` runs on the legacy default stream while
                // `load_device_plan_direct` copies on `CU_STREAM_NON_BLOCKING` streams.
                self.driver.check(
                    "cuCtxSynchronize(post_adapter_base_zero_gap)",
                    (self.driver.context_sync)(),
                )?;
            }
            payload::load_device_plan_direct(&self.driver, &reload.source_path, active_plan)?;
            for reloc in &reload.relocations {
                let apply = match merged_dirty.as_deref() {
                    None => true,
                    Some(ranges) => {
                        let reloc_len = match reloc.kind {
                            super::format::RelocationKind::Pointer => 8u64,
                            super::format::RelocationKind::TensorMap => 128u64,
                        };
                        let reloc_end = reloc.destination_address.saturating_add(reloc_len);
                        crate::execution::va_range_overlaps(
                            ranges,
                            reloc.destination_address,
                            reloc_end,
                        )
                    }
                };
                if apply {
                    apply_resolved_relocation(&self.driver, *reloc)?;
                }
            }
            self.driver.check(
                "cuCtxSynchronize(post_adapter_base_reload)",
                (self.driver.context_sync)(),
            )?;
        }
        Ok(bytes_reloaded)
    }

    fn backup_before_unmap(&mut self, level: SleepLevel, prefault_workers: usize) -> Result<()> {
        // SAFETY: Context is synchronized and current; every backed range is live.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            if level == SleepLevel::Level1 {
                let fixed_specs: Vec<(u64, usize)> = self
                    .fixed_allocations
                    .iter()
                    .filter(|alloc| alloc.preserve_in_level1 && alloc.nbytes > 0)
                    .map(|alloc| (alloc.address, alloc.nbytes))
                    .collect();
                // Only DtoH-copy tuning spans not already covered by `fixed_specs` (covered spans
                // are restored directly by `host_backups` on level-1 wake, or sliced out in host
                // RAM on level-1 -> level-2 downgrade).
                let tuning_specs: Vec<TuningOutputSpan> = self
                    .reload_plan
                    .as_ref()
                    .map(|reload| {
                        reload
                            .tuning_output_spans
                            .iter()
                            .copied()
                            .filter(|span| {
                                span.nbytes > 0
                                    && !span_covered_by_extents(
                                        &fixed_specs,
                                        span.address,
                                        span.nbytes,
                                    )
                            })
                            .collect()
                    })
                    .unwrap_or_default();

                let mut fixed_bufs: Vec<(u64, usize, Vec<u8>)> =
                    Vec::with_capacity(fixed_specs.len());
                for (address, nbytes) in fixed_specs {
                    fixed_bufs.push((address, nbytes, reserve_host_backup(nbytes)?));
                }
                let mut tuning_bufs: Vec<(TuningOutputSpan, Vec<u8>)> =
                    Vec::with_capacity(tuning_specs.len());
                for span in tuning_specs {
                    tuning_bufs.push((span, reserve_host_backup(span.nbytes)?));
                }

                // Fault reserved pages in parallel before issuing synchronous DtoH copies so
                // `cuMemcpyDtoH_v2` writes directly into resident pages without a single-threaded
                // zero-fill pass.
                let descriptors: Vec<(usize, usize)> = fixed_bufs
                    .iter_mut()
                    .map(|(_, nbytes, buf)| (buf.as_mut_ptr() as usize, *nbytes))
                    .chain(
                        tuning_bufs
                            .iter_mut()
                            .map(|(span, buf)| (buf.as_mut_ptr() as usize, span.nbytes)),
                    )
                    .collect();
                prefault_backup_descriptors(&descriptors, prefault_workers)?;

                let mut backups = Vec::with_capacity(fixed_bufs.len());
                let mut total_backup_bytes = 0u64;
                for (address, nbytes, mut bytes) in fixed_bufs {
                    self.driver.check(
                        "cuMemcpyDtoH_v2(sleep_backup)",
                        (self.driver.download)(bytes.as_mut_ptr().cast(), address, nbytes),
                    )?;
                    // SAFETY: `bytes` was reserved with capacity >= `nbytes` and synchronous
                    // `cuMemcpyDtoH_v2` succeeded, initializing all `nbytes` bytes.
                    bytes.set_len(nbytes);
                    total_backup_bytes = total_backup_bytes.saturating_add(nbytes as u64);
                    backups.push((address, bytes));
                }

                let tuning = self.download_tuning_backups(tuning_bufs)?;
                self.host_backups = backups;
                self.tuning_backups = tuning;
                self.host_backup_bytes = total_backup_bytes;
            } else if let Some(reload) = self.reload_plan.as_ref() {
                // Back up only deferred (non-cold-wake) tuning outputs: level-2 wake replays
                // early tuning graphs from scratch over freshly reloaded weights, then restores
                // deferred backups in original startup order (`early` -> `deferred`).
                let level2_spans: Vec<TuningOutputSpan> = reload
                    .level2_backup_tuning_spans()
                    .into_iter()
                    .filter(|span| span.nbytes > 0)
                    .collect();
                let mut tuning_bufs: Vec<(TuningOutputSpan, Vec<u8>)> =
                    Vec::with_capacity(level2_spans.len());
                for span in level2_spans {
                    tuning_bufs.push((span, reserve_host_backup(span.nbytes)?));
                }
                let descriptors: Vec<(usize, usize)> = tuning_bufs
                    .iter_mut()
                    .map(|(span, buf)| (buf.as_mut_ptr() as usize, span.nbytes))
                    .collect();
                prefault_backup_descriptors(&descriptors, prefault_workers)?;

                self.tuning_backups = self.download_tuning_backups(tuning_bufs)?;
                self.host_backup_bytes = 0;
            }
        }
        Ok(())
    }

    unsafe fn download_tuning_backups(
        &self,
        tuning_bufs: Vec<(TuningOutputSpan, Vec<u8>)>,
    ) -> Result<Vec<TuningBackupEntry>> {
        let mut tuning = Vec::with_capacity(tuning_bufs.len());
        for (span, mut bytes) in tuning_bufs {
            unsafe {
                self.driver.check(
                    "cuMemcpyDtoH_v2(tuning_backup)",
                    (self.driver.download)(bytes.as_mut_ptr().cast(), span.address, span.nbytes),
                )?;
                // SAFETY: `bytes` was reserved with capacity >= `span.nbytes` and synchronous
                // `cuMemcpyDtoH_v2` succeeded, initializing all `span.nbytes` bytes.
                bytes.set_len(span.nbytes);
            }
            tuning.push(TuningBackupEntry {
                address: span.address,
                bytes,
                replayed_on_cold_wake: span.replayed_on_cold_wake,
            });
        }
        Ok(tuning)
    }

    /// Back up level-1 preserved allocations into granule-aligned host CUDA VMM physical handles
    /// so a subsequent `WakeMode::ProgressiveHostVmm` wake can map them directly with zero copy.
    /// Any allocation already mid-promotion reuses its live `HostVmm` chunk handles without copying.
    fn backup_before_unmap_host_vmm(&mut self, chunk_bytes: usize) -> Result<()> {
        let Some((host_location, alignment)) = self.probe_host_vmm_support()? else {
            return Err(invalid(
                "host-backed CUDA VMM is unavailable on this device for progressive sleep backup",
            ));
        };
        let host_props = AllocationProperties {
            kind: 1,
            handles: 0,
            location: host_location,
            windows: null_mut(),
            flags: [0; 8],
        };
        let mut staged_chunks: Vec<HostVmmBackupChunk> = Vec::new();
        let mut fallback_backups: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut tuning = Vec::new();
        let mut total_backup_bytes = 0u64;

        let build_res = (|| -> Result<()> {
            // SAFETY: Context is synchronized and current; every live range is mapped.
            unsafe {
                self.driver
                    .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            }
            if self.progressive_chunks.is_active() {
                let chunk_count = self.progressive_chunks.chunks.len();
                let mut covered_allocs: HashSet<String> = HashSet::new();
                for idx in 0..chunk_count {
                    let (address, nbytes, residency, host_handle) = {
                        let c = &self.progressive_chunks.chunks[idx];
                        if !covered_allocs.contains(&c.allocation_name) {
                            covered_allocs.insert(c.allocation_name.clone());
                        }
                        (c.address, c.nbytes, c.residency, c.host_handle)
                    };
                    match residency {
                        ChunkResidency::HostVmm => {
                            let handle = host_handle.ok_or_else(|| {
                                invalid("progressive HostVmm chunk missing physical handle")
                            })?;
                            let name = self.progressive_chunks.chunks[idx].allocation_name.clone();
                            staged_chunks.push(HostVmmBackupChunk {
                                allocation_name: name,
                                address,
                                nbytes,
                                host_handle: handle,
                                reused_from_progressive: true,
                            });
                            total_backup_bytes = total_backup_bytes.saturating_add(nbytes as u64);
                        }
                        ChunkResidency::Device => {
                            let mut handle = 0u64;
                            let create_res = unsafe {
                                self.driver.check(
                                    "cuMemCreate(sleep_host_vmm)",
                                    (self.driver.physical_create)(
                                        &mut handle,
                                        nbytes,
                                        &host_props,
                                        0,
                                    ),
                                )
                            };
                            if let Err(err) = create_res {
                                return Err(map_non_poisoned_oom(
                                    err,
                                    self.poisoned,
                                    "insufficient host VMM memory for level-1 sleep backup",
                                    self.rank,
                                ));
                            }
                            let handle_guard =
                                PhysicalHandleGuard::new(Arc::clone(&self.driver), handle);
                            if let Err(err) =
                                self.copy_via_staging_from_device_to_handle(address, handle, nbytes)
                            {
                                if self.undrained_wake_work {
                                    let _ = handle_guard.defuse();
                                } else {
                                    drop(handle_guard);
                                }
                                return Err(map_non_poisoned_oom(
                                    err,
                                    self.poisoned,
                                    "insufficient memory staging level-1 sleep backup",
                                    self.rank,
                                ));
                            }
                            let handle = handle_guard.defuse();
                            let name = self.progressive_chunks.chunks[idx].allocation_name.clone();
                            staged_chunks.push(HostVmmBackupChunk {
                                allocation_name: name,
                                address,
                                nbytes,
                                host_handle: handle,
                                reused_from_progressive: false,
                            });
                            total_backup_bytes = total_backup_bytes.saturating_add(nbytes as u64);
                        }
                    }
                }
                for alloc in &self.fixed_allocations {
                    if alloc.pinned
                        || !alloc.preserve_in_level1
                        || alloc.nbytes == 0
                        || covered_allocs.contains(&alloc.name)
                    {
                        continue;
                    }
                    let mut bytes = allocate_host_backup(alloc.nbytes)?;
                    unsafe {
                        self.driver.check(
                            "cuMemcpyDtoH_v2(sleep_backup_fallback)",
                            (self.driver.download)(
                                bytes.as_mut_ptr().cast(),
                                alloc.address,
                                alloc.nbytes,
                            ),
                        )?;
                    }
                    total_backup_bytes = total_backup_bytes.saturating_add(alloc.nbytes as u64);
                    fallback_backups.push((alloc.address, bytes));
                }
            } else {
                let (specs, fallback_names) =
                    plan_progressive_chunks(&self.fixed_allocations, alignment, chunk_bytes)?;
                let fallback_set: HashSet<&str> =
                    fallback_names.iter().map(String::as_str).collect();
                for spec in specs {
                    let mut handle = 0u64;
                    let create_res = unsafe {
                        self.driver.check(
                            "cuMemCreate(sleep_host_vmm)",
                            (self.driver.physical_create)(&mut handle, spec.nbytes, &host_props, 0),
                        )
                    };
                    if let Err(err) = create_res {
                        return Err(map_non_poisoned_oom(
                            err,
                            self.poisoned,
                            "insufficient host VMM memory for level-1 sleep backup",
                            self.rank,
                        ));
                    }
                    let handle_guard =
                        PhysicalHandleGuard::new(Arc::clone(&self.driver), handle);
                    if let Err(err) = self.copy_via_staging_from_device_to_handle(
                        spec.address,
                        handle,
                        spec.nbytes,
                    ) {
                        if self.undrained_wake_work {
                            let _ = handle_guard.defuse();
                        } else {
                            drop(handle_guard);
                        }
                        return Err(map_non_poisoned_oom(
                            err,
                            self.poisoned,
                            "insufficient memory staging level-1 sleep backup",
                            self.rank,
                        ));
                    }
                    let handle = handle_guard.defuse();
                    staged_chunks.push(HostVmmBackupChunk {
                        allocation_name: spec.allocation_name,
                        address: spec.address,
                        nbytes: spec.nbytes,
                        host_handle: handle,
                        reused_from_progressive: false,
                    });
                    total_backup_bytes = total_backup_bytes.saturating_add(spec.nbytes as u64);
                }
                for alloc in &self.fixed_allocations {
                    if !fallback_set.contains(alloc.name.as_str()) {
                        continue;
                    }
                    let mut bytes = allocate_host_backup(alloc.nbytes)?;
                    unsafe {
                        self.driver.check(
                            "cuMemcpyDtoH_v2(sleep_backup_fallback)",
                            (self.driver.download)(
                                bytes.as_mut_ptr().cast(),
                                alloc.address,
                                alloc.nbytes,
                            ),
                        )?;
                    }
                    total_backup_bytes = total_backup_bytes.saturating_add(alloc.nbytes as u64);
                    fallback_backups.push((alloc.address, bytes));
                }
            }

            if let Some(reload) = self.reload_plan.as_ref() {
                let chunk_index = SortedChunkIndex::from_iter(
                    staged_chunks.iter().map(|c| (c.address, c.nbytes)),
                );
                for &TuningOutputSpan {
                    address,
                    nbytes,
                    replayed_on_cold_wake,
                } in &reload.tuning_output_spans
                {
                    if nbytes == 0
                        || slice_from_backups(&fallback_backups, address, nbytes).is_some()
                        || chunk_index.slice_range(address, nbytes).is_some()
                    {
                        continue;
                    }
                    let mut bytes = allocate_host_backup(nbytes)?;
                    unsafe {
                        self.driver.check(
                            "cuMemcpyDtoH_v2(tuning_backup)",
                            (self.driver.download)(bytes.as_mut_ptr().cast(), address, nbytes),
                        )?;
                    }
                    tuning.push(TuningBackupEntry {
                        address,
                        bytes,
                        replayed_on_cold_wake,
                    });
                }
            }
            Ok(())
        })();

        if let Err(err) = build_res {
            self.release_physical_handles(
                staged_chunks
                    .into_iter()
                    .filter(|chunk| !chunk.reused_from_progressive)
                    .map(|chunk| chunk.host_handle),
            );
            return Err(err);
        }

        self.host_vmm_backups = staged_chunks;
        self.host_backups = fallback_backups;
        self.tuning_backups = tuning;
        self.host_backup_bytes = total_backup_bytes;
        Ok(())
    }

    fn discard_pre_unmap_backups(&mut self) {
        if self.undrained_wake_work {
            return;
        }
        let owned: Vec<u64> = self
            .host_vmm_backups
            .drain(..)
            .filter(|chunk| !chunk.reused_from_progressive)
            .map(|chunk| chunk.host_handle)
            .collect();
        self.release_physical_handles(owned);
        self.host_backups.clear();
        self.tuning_backups.clear();
        self.host_backup_bytes = 0;
    }

    fn unmap_vmm(
        &mut self,
        level: SleepLevel,
        level1_backing: Option<Level1Backing>,
    ) -> Result<SleepOutcome> {
        let driver = &self.driver;
        let context = self.context;
        let host_vmm_ranges: HashSet<(u64, usize)> = self
            .progressive_chunks
            .chunks
            .iter()
            .filter(|c| c.residency == ChunkResidency::HostVmm)
            .map(|c| (c.address, c.nbytes))
            .collect();
        // SAFETY: All streams and workers on every rank have synchronized; VAs stay reserved.
        let (reclaimed_bytes, kept_mapped_bytes, unmapped_any, unmap_result) =
            unmap_vmm_mappings_with(
                &self.fixed_allocations,
                self.shared_cache.as_ref(),
                &self.unmapped_balloon_chunks,
                &mut self.active_mappings,
                &host_vmm_ranges,
                || unsafe { driver.check("cuCtxSetCurrent", (driver.context_set)(context)) },
                |op, address, nbytes| unsafe { driver.check(op, (driver.unmap)(address, nbytes)) },
            );
        if let Err(err) = unmap_result {
            if unmapped_any {
                self.poisoned = true;
            }
            return Err(err);
        }
        if !self.host_vmm_backups.is_empty() {
            // Reused handles from `progressive_chunks` now belong exclusively to
            // `host_vmm_backups`; drop the live tracker without releasing those handles.
            self.progressive_chunks.chunks.clear();
            for chunk in &mut self.host_vmm_backups {
                chunk.reused_from_progressive = false;
            }
        } else {
            // Classic sleep (L1 Vec<u8> or L2) while mid-promotion: release retained HostVmm
            // handles now that all VAs are unmapped, and release staging VA.
            let old_handles = self.progressive_chunks.take_all_host_handles();
            self.release_physical_handles(old_handles);
            let _ = self.free_promotion_staging();
        }
        self.sleeping_level = Some(level);
        self.sleeping_level1_backing = if level == SleepLevel::Level1 {
            level1_backing
        } else {
            None
        };
        self.reclaimed_bytes = reclaimed_bytes;
        self.kept_mapped_bytes = kept_mapped_bytes;
        Ok(SleepOutcome {
            level: level.as_u8(),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes: self.host_backup_bytes,
        })
    }

    fn prepare_downgrade_to_level2(&mut self) -> Result<Vec<TuningBackupEntry>> {
        self.validate_sleepable(SleepLevel::Level2)?;
        // Keep both level-1 backup sources intact until every rank has prepared its deferred outputs.
        let spans = self
            .reload_plan
            .as_ref()
            .map_or_else(Vec::new, DeviceReloadPlan::level2_backup_tuning_spans);
        let mut extracted =
            prepare_downgrade_tuning_spans(&spans, &self.tuning_backups, &self.host_backups)?;
        if self.host_vmm_backups.is_empty() || spans.is_empty() {
            return Ok(extracted);
        }
        let chunk_index = SortedChunkIndex::from_iter(
            self.host_vmm_backups.iter().map(|c| (c.address, c.nbytes)),
        );
        for span in spans {
            if !needs_downgrade_backup(span, &self.tuning_backups, &extracted) {
                continue;
            }
            let Some(slices) = chunk_index.slice_range(span.address, span.nbytes) else {
                continue;
            };
            let mut bytes = allocate_host_backup(span.nbytes)?;
            let mut cursor = 0;
            for (chunk_idx, offset, len) in slices {
                let chunk = &self.host_vmm_backups[chunk_idx];
                self.download_from_handle_via_staging(
                    chunk.host_handle,
                    chunk.nbytes,
                    offset,
                    &mut bytes[cursor..cursor + len],
                )?;
                cursor += len;
            }
            extracted.push(TuningBackupEntry {
                address: span.address,
                bytes,
                replayed_on_cold_wake: false,
            });
        }
        Ok(extracted)
    }

    fn commit_downgrade_to_level2(
        &mut self,
        extracted_tuning: Vec<TuningBackupEntry>,
    ) -> SleepOutcome {
        self.tuning_backups
            .retain(|entry| !entry.replayed_on_cold_wake);
        self.tuning_backups.extend(extracted_tuning);
        self.host_backups.clear();
        let handles: Vec<u64> = self
            .host_vmm_backups
            .drain(..)
            .map(|c| c.host_handle)
            .collect();
        if !self.undrained_wake_work {
            self.release_physical_handles(handles);
            let _ = self.free_promotion_staging();
        }
        self.host_backup_bytes = 0;
        self.sleeping_level = Some(SleepLevel::Level2);
        self.sleeping_level1_backing = None;
        SleepOutcome {
            level: SleepLevel::Level2.as_u8(),
            reclaimed_bytes: self.reclaimed_bytes,
            kept_mapped_bytes: self.kept_mapped_bytes,
            host_backup_bytes: 0,
        }
    }

    /// Grant access to the active mappings of allocation `name`. `shared_cache` is the cache plan
    /// whose shared host chunks back the allocation, or `None` for a fixed allocation, which no
    /// cache chunk maps.
    fn grant_access_for(&self, name: &str, shared_cache: Option<&SharedCachePlan>) -> Result<()> {
        let Some(mappings) = self.active_mappings.get(name) else {
            return Ok(());
        };
        self.grant_access_for_slices(name, mappings, shared_cache)
    }

    /// Grant access to `mappings` of allocation `name`, classifying them against `shared_cache`
    /// as in [`Self::grant_access_for`].
    fn grant_access_for_slices(
        &self,
        name: &str,
        mappings: &[(u64, usize)],
        shared_cache: Option<&SharedCachePlan>,
    ) -> Result<()> {
        if mappings.is_empty() {
            return Ok(());
        }
        let Some(&base) = self.allocation_bases.get(name) else {
            return Ok(());
        };
        let local = [(self.rank, self.device)];
        let readers = self
            .peer_readers
            .get(&base)
            .map_or(local.as_slice(), Vec::as_slice);
        let flagged = flag_mappings(shared_cache, name, mappings);
        grant_mappings_with_flags(
            self.rank,
            name,
            &flagged,
            readers,
            |operation, address, nbytes, access| unsafe {
                self.driver.check(
                    operation,
                    (self.driver.access)(address, nbytes, access.as_ptr(), access.len()),
                )
            },
        )
    }

    fn grant_access_for_range(&self, name: &str, address: u64, nbytes: usize) -> Result<()> {
        let Some(&base) = self.allocation_bases.get(name) else {
            return Ok(());
        };
        let local = [(self.rank, self.device)];
        let readers = self
            .peer_readers
            .get(&base)
            .map_or(local.as_slice(), Vec::as_slice);
        let flagged = flag_mappings(None, name, &[(address, nbytes)]);
        grant_mappings_with_flags(
            self.rank,
            name,
            &flagged,
            readers,
            |operation, addr, len, access| unsafe {
                self.driver.check(
                    operation,
                    (self.driver.access)(addr, len, access.as_ptr(), access.len()),
                )
            },
        )
    }

    /// Unmap upper balloonable KV chunks in `[aligned_hole_start, balloonable_end)` on this rank.
    /// Caller must have paused persistent/async workers and synchronized this rank's context first.
    fn balloon_shrink_rank(
        &mut self,
        aligned_active: u32,
        aligned_hole_start: u32,
        balloonable_end: u32,
    ) -> Result<u64> {
        let Some(plan) = self.balloon_plan.as_ref() else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "live KV cache resizing is unavailable on this rank",
            ));
        };
        let to_unmap: Vec<(usize, Vec<(String, u64, usize)>, u64)> = plan
            .chunks_to_unmap(
                aligned_hole_start,
                balloonable_end,
                &self.unmapped_balloon_chunks,
            )
            .into_iter()
            .map(|c| (c.chunk_index, c.mappings.clone(), c.bytes))
            .collect();
        if to_unmap.is_empty() {
            if let Some(plan) = self.balloon_plan.as_mut() {
                plan.active_device_pages = aligned_active;
            }
            return Ok(0);
        }
        let mut reclaimed = 0u64;
        // SAFETY: Persistent/async workers were paused and the context synchronized before this
        // call; the scheduler guaranteed that no live or cached page and no reserved snapshot
        // row references `[aligned_hole_start, balloonable_end)`. Every target chunk is a
        // `ChunkTier::Device` allocation whose handle was released immediately after `cuMemMap`,
        // so unmapping its KV-plane mapping and its optional snapshot-row alias frees it.
        let res = (|| -> Result<()> {
            unsafe {
                self.driver
                    .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
                for (chunk_idx, mappings, bytes) in to_unmap {
                    for (name, address, nbytes) in mappings.iter().rev() {
                        self.driver.check(
                            "cuMemUnmap(KV cache shrink)",
                            (self.driver.unmap)(*address, *nbytes),
                        )?;
                        if let Some(list) = self.active_mappings.get_mut(name)
                            && let Some(pos) =
                                list.iter().position(|&(a, b)| a == *address && b == *nbytes)
                        {
                            list.swap_remove(pos);
                        }
                    }
                    self.unmapped_balloon_chunks.insert(chunk_idx);
                    reclaimed = reclaimed.saturating_add(bytes);
                }
            }
            Ok(())
        })();
        if let Err(err) = res {
            self.poisoned = true;
            return Err(err);
        }
        if let Some(plan) = self.balloon_plan.as_mut() {
            plan.active_device_pages = aligned_active;
        }
        Ok(reclaimed)
    }

    /// Stage VMM remap, access grant (for newly mapped chunks only), and zeroing for balloon grow.
    /// Caller must have paused persistent/async workers and synchronized this rank's context first.
    /// Failures before DMA zeroing roll back cleanly so CUDA OOM remains retryable; failures once
    /// DMA zeroing starts poison the rank without unmapping unconfirmed GPU writes.
    fn balloon_grow_rank_staged(
        &mut self,
        aligned_hole_start: u32,
    ) -> Result<(u64, Vec<(usize, String, u64, usize)>)> {
        let Some(plan) = self.balloon_plan.as_ref() else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "live KV cache resizing is unavailable on this rank",
            ));
        };
        let to_remap: Vec<(usize, Vec<(String, u64, usize)>, u64)> = plan
            .chunks_to_remap(aligned_hole_start, &self.unmapped_balloon_chunks)
            .into_iter()
            .map(|c| (c.chunk_index, c.mappings.clone(), c.bytes))
            .collect();
        if to_remap.is_empty() {
            return Ok((0, Vec::new()));
        }
        let device_props = AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location {
                kind: 1,
                device: self.device,
            },
            windows: null_mut(),
            flags: [0; 8],
        };
        // One entry per mapped alias; a chunk with a snapshot-row alias contributes two entries.
        let mut staged: Vec<(usize, String, u64, usize)> = Vec::with_capacity(to_remap.len());
        let mut restored = 0u64;
        let mut staged_by_alloc: HashMap<String, Vec<(u64, usize)>> = HashMap::new();
        // Each chunk is zeroed once through its KV-plane mapping, which covers the whole
        // physical allocation and therefore every snapshot-row alias as well.
        let mut zero_targets: Vec<(u64, usize)> = Vec::with_capacity(to_remap.len());
        let mut zeroing_started = false;
        let res = (|| -> Result<()> {
            unsafe {
                self.driver
                    .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
                for (chunk_idx, mappings, bytes) in to_remap {
                    let mut physical = 0u64;
                    self.driver.check(
                        "cuMemCreate(KV cache growth)",
                        (self.driver.physical_create)(&mut physical, bytes as usize, &device_props, 0),
                    )?;
                    let map_res = (|| -> Result<()> {
                        for (name, address, nbytes) in &mappings {
                            self.driver.check(
                                "cuMemMap(KV cache growth)",
                                (self.driver.map)(*address, *nbytes, 0, physical, 0),
                            )?;
                            self.active_mappings
                                .entry(name.clone())
                                .or_default()
                                .push((*address, *nbytes));
                            staged.push((chunk_idx, name.clone(), *address, *nbytes));
                            staged_by_alloc
                                .entry(name.clone())
                                .or_default()
                                .push((*address, *nbytes));
                        }
                        Ok(())
                    })();
                    (self.driver.physical_release)(physical);
                    map_res?;
                    let (_, kv_address, _) = &mappings[0];
                    zero_targets.push((*kv_address, bytes as usize));
                    restored = restored.saturating_add(bytes);
                }
                for (name, slices) in &staged_by_alloc {
                    self.grant_access_for_slices(name, slices, self.shared_cache.as_ref())?;
                }
                zeroing_started = true;
                for &(address, nbytes) in &zero_targets {
                    self.driver.check(
                        "cuMemsetD8_v2(KV cache growth)",
                        (self.driver.zero)(address, 0, nbytes),
                    )?;
                }
                // Safe because persistent workers are paused across all ranks for this transition.
                self.driver
                    .check("cuCtxSynchronize(KV cache growth)", (self.driver.context_sync)())?;
            }
            Ok(())
        })();
        if let Err(err) = res {
            if zeroing_started {
                self.poisoned = true;
                self.undrained_wake_work = true;
                return Err(err);
            }
            let rollback = self.rollback_balloon_grow(&staged);
            if rollback.is_err() {
                self.poisoned = true;
                return Err(invalid(format!(
                    "KV cache growth failed ({err}) and partial rollback could not unmap staged device KV chunks"
                )));
            }
            return Err(if is_cuda_oom(&err) {
                Error::admission(
                    AdmissionError::Capacity,
                    format!("insufficient GPU memory to grow the KV cache: {err}"),
                )
            } else {
                self.poisoned = true;
                err
            });
        }
        Ok((restored, staged))
    }

    fn rollback_balloon_grow(&mut self, staged: &[(usize, String, u64, usize)]) -> Result<()> {
        let mut rollback = StagedWake::empty();
        for (_, name, address, nbytes) in staged {
            rollback.push_mapping(name, *address, *nbytes);
        }
        rollback.rollback(&self.driver, self.context, &mut self.active_mappings)
    }

    fn commit_balloon_grow_staged(
        &mut self,
        aligned_target: u32,
        staged: &[(usize, String, u64, usize)],
    ) {
        for &(chunk_idx, _, _, _) in staged {
            self.unmapped_balloon_chunks.remove(&chunk_idx);
        }
        if let Some(plan) = self.balloon_plan.as_mut() {
            plan.active_device_pages = aligned_target;
        }
    }

    /// Stage VMM remap and weight restoration without clearing host/tuning backups or
    /// `sleeping_level`. On failure, rolls back every newly mapped VA on this rank so
    /// a subsequent wake can retry cleanly (especially after CUDA OOM).
    fn wake_remap_and_restore_staged_with_mode(
        &mut self,
        shared_host_handles: &HashMap<usize, u64>,
        mode: WakeMode,
    ) -> Result<(WakeOutcome, StagedWake)> {
        if self.poisoned {
            return Err(invalid(
                "VMM sleep state is poisoned after an incomplete unmap or wake rollback",
            ));
        }
        let Some(level) = self.sleeping_level else {
            return Ok((WakeOutcome { restored_bytes: 0 }, StagedWake::empty()));
        };
        let progressive_setup = match mode {
            WakeMode::Blocking => None,
            WakeMode::ProgressiveHostVmm {
                upgrade_chunk_bytes,
            } => {
                if level != SleepLevel::Level1 {
                    return Err(crate::error::Error::Admission(
                        crate::error::AdmissionError::Feature(crate::error::Failure::new(
                            "progressive Host-VMM wake requires level-1 sleep",
                        )),
                    ));
                }
                let Some((host_location, alignment)) = self.probe_host_vmm_support()? else {
                    return Err(crate::error::Error::Admission(
                        crate::error::AdmissionError::Feature(crate::error::Failure::new(
                            "progressive Host-VMM wake is unsupported on this CUDA device",
                        )),
                    ));
                };
                Some((upgrade_chunk_bytes, host_location, alignment))
            }
        };

        let mut restored_bytes = 0u64;
        let mut staged = StagedWake::empty();
        let mut zeroed_fixed_any = false;
        let mut issued_gpu_work = false;
        let properties = self.device_vmm_properties();
        // SAFETY: Reserved VAs remain valid in `self.context`; we map physical handles, grant P2P
        // permissions, and restore contents before synchronizing. Any failure rolls back all newly
        // mapped ranges without losing pre-existing backups.
        let result = (|| -> Result<()> {
            unsafe {
                self.driver
                    .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
                let mut progressive_alloc_names: HashSet<String> = HashSet::new();

                if let Some((chunk_bytes, host_location, alignment)) = progressive_setup {
                    if !self.host_vmm_backups.is_empty() {
                        // Instant zero-copy wake: map pre-backed Host-VMM physical handles directly
                        // onto fixed VAs without cloning the backup vector or per-chunk strings.
                        let chunk_count = self.host_vmm_backups.len();
                        for idx in 0..chunk_count {
                            let (address, nbytes, host_handle) = {
                                let chunk = &self.host_vmm_backups[idx];
                                (chunk.address, chunk.nbytes, chunk.host_handle)
                            };
                            self.driver.check(
                                "cuMemMap(wake_progressive_host_vmm)",
                                (self.driver.map)(address, nbytes, 0, host_handle, 0),
                            )?;
                            let name = self.host_vmm_backups[idx].allocation_name.as_str();
                            if let Some(mappings) = self.active_mappings.get_mut(name) {
                                mappings.push((address, nbytes));
                            } else {
                                self.active_mappings
                                    .insert(name.to_owned(), vec![(address, nbytes)]);
                            }
                            staged.push_mapping(name, address, nbytes);
                            self.grant_access_for_range(name, address, nbytes)?;
                            if !progressive_alloc_names.contains(name) {
                                progressive_alloc_names.insert(name.to_owned());
                            }
                            restored_bytes = restored_bytes.saturating_add(nbytes as u64);
                        }
                        staged.used_existing_host_vmm = true;
                    } else {
                        // Upgrade-on-wake from classic `Vec<u8>` level-1 backups into Host-VMM.
                        let host_props = AllocationProperties {
                            kind: 1,
                            handles: 0,
                            location: host_location,
                            windows: null_mut(),
                            flags: [0; 8],
                        };
                        let (specs, _) = plan_progressive_chunks(
                            &self.fixed_allocations,
                            alignment,
                            chunk_bytes,
                        )?;
                        for spec in specs {
                            let Some(slice) =
                                slice_from_backups(&self.host_backups, spec.address, spec.nbytes)
                            else {
                                continue;
                            };
                            let mut raw_host_handle = 0u64;
                            self.driver.check(
                                "cuMemCreate(wake_progressive_host_vmm)",
                                (self.driver.physical_create)(
                                    &mut raw_host_handle,
                                    spec.nbytes,
                                    &host_props,
                                    0,
                                ),
                            )?;
                            // Guard immediately after cuMemCreate so any early map/access/upload
                            // failure releases the creation reference cleanly without leaking.
                            let host_guard = PhysicalHandleGuard::new(
                                Arc::clone(&self.driver),
                                raw_host_handle,
                            );
                            let host_handle = host_guard.handle();
                            self.driver.check(
                                "cuMemMap(wake_progressive_host_vmm)",
                                (self.driver.map)(spec.address, spec.nbytes, 0, host_handle, 0),
                            )?;
                            if let Some(mappings) =
                                self.active_mappings.get_mut(&spec.allocation_name)
                            {
                                mappings.push((spec.address, spec.nbytes));
                            } else {
                                self.active_mappings.insert(
                                    spec.allocation_name.clone(),
                                    vec![(spec.address, spec.nbytes)],
                                );
                            }
                            staged.push_mapping(&spec.allocation_name, spec.address, spec.nbytes);
                            self.grant_access_for_range(
                                &spec.allocation_name,
                                spec.address,
                                spec.nbytes,
                            )?;
                            issued_gpu_work = true;
                            self.driver.check(
                                "cuMemcpyHtoD_v2(wake_progressive_host_vmm)",
                                (self.driver.upload)(
                                    spec.address,
                                    slice.as_ptr().cast(),
                                    slice.len(),
                                ),
                            )?;
                            if !progressive_alloc_names.contains(&spec.allocation_name) {
                                progressive_alloc_names.insert(spec.allocation_name.clone());
                            }
                            restored_bytes = restored_bytes.saturating_add(spec.nbytes as u64);
                            staged.created_host_vmm.push(HostVmmBackupChunk {
                                allocation_name: spec.allocation_name,
                                address: spec.address,
                                nbytes: spec.nbytes,
                                host_handle: host_guard.defuse(),
                                reused_from_progressive: false,
                            });
                        }
                    }
                }

                let progressive_covered_bases: HashSet<u64> = if progressive_alloc_names.is_empty()
                {
                    HashSet::new()
                } else {
                    self.fixed_allocations
                        .iter()
                        .filter(|alloc| progressive_alloc_names.contains(&alloc.name))
                        .map(|alloc| alloc.address)
                        .collect()
                };

                let fixed_count = self.fixed_allocations.len();
                for idx in 0..fixed_count {
                    let (nbytes, address, preserve_in_level1, zero_on_level2_wake) = {
                        let alloc = &self.fixed_allocations[idx];
                        if alloc.pinned
                            || alloc.nbytes == 0
                            || progressive_alloc_names.contains(&alloc.name)
                        {
                            continue;
                        }
                        (
                            alloc.nbytes,
                            alloc.address,
                            alloc.preserve_in_level1,
                            alloc.zero_on_level2_wake,
                        )
                    };
                    let mut physical = 0;
                    self.driver.check(
                        "cuMemCreate(wake)",
                        (self.driver.physical_create)(&mut physical, nbytes, &properties, 0),
                    )?;
                    let mapped = (self.driver.map)(address, nbytes, 0, physical, 0);
                    (self.driver.physical_release)(physical);
                    self.driver.check("cuMemMap(wake)", mapped)?;
                    let name = self.fixed_allocations[idx].name.as_str();
                    if let Some(mappings) = self.active_mappings.get_mut(name) {
                        mappings.push((address, nbytes));
                    } else {
                        self.active_mappings
                            .insert(name.to_owned(), vec![(address, nbytes)]);
                    }
                    staged.push_mapping(name, address, nbytes);
                    self.grant_access_for(name, None)?;
                    let should_zero = match level {
                        SleepLevel::Level1 => !preserve_in_level1,
                        SleepLevel::Level2 => zero_on_level2_wake,
                    };
                    if should_zero {
                        issued_gpu_work = true;
                        zeroed_fixed_any = true;
                        self.driver.check(
                            "cuMemsetD8_v2(wake)",
                            (self.driver.zero)(address, 0, nbytes),
                        )?;
                    }
                    restored_bytes = restored_bytes.saturating_add(nbytes as u64);
                }

                let remap_shared_cache = |state: &mut Self,
                                          staged: &mut StagedWake,
                                          restored_bytes: &mut u64,
                                          issued_gpu_work: &mut bool|
                 -> Result<()> {
                    let Some(shared) = state.shared_cache.clone() else {
                        return Ok(());
                    };
                    let mut balloon_excluded = Vec::new();
                    for (chunk_idx, chunk) in shared.chunks.iter().enumerate() {
                        if state.unmapped_balloon_chunks.contains(&chunk_idx) {
                            for (_, address, length) in &chunk.mappings {
                                balloon_excluded.push(*address..address.saturating_add(*length));
                            }
                            continue;
                        }
                        let (physical, owns_handle) = if let Some(group_id) = chunk.shared_host_group
                            && let Some(&handle) = shared_host_handles.get(&group_id)
                        {
                            (handle, false)
                        } else {
                            let chunk_properties = shared_cache_chunk_properties(
                                chunk.tier,
                                &properties,
                                shared.host_location,
                            )?;
                            let mut handle = 0;
                            state.driver.check(
                                "cuMemCreate(wake_cache)",
                                (state.driver.physical_create)(
                                    &mut handle,
                                    chunk.bytes as usize,
                                    &chunk_properties,
                                    0,
                                ),
                            )?;
                            (handle, true)
                        };
                        let map_result = (|| -> Result<()> {
                            for (name, address, length) in &chunk.mappings {
                                state.driver.check(
                                    "cuMemMap(wake_cache)",
                                    (state.driver.map)(
                                        *address,
                                        *length as usize,
                                        0,
                                        physical,
                                        0,
                                    ),
                                )?;
                                state
                                    .active_mappings
                                    .entry(name.clone())
                                    .or_default()
                                    .push((*address, *length as usize));
                                staged.push_mapping(name, *address, *length as usize);
                            }
                            Ok(())
                        })();
                        if owns_handle {
                            (state.driver.physical_release)(physical);
                        }
                        map_result?;
                        if !chunk.read_only {
                            *restored_bytes = restored_bytes.saturating_add(chunk.bytes);
                        }
                    }
                    for name in &shared.allocation_names {
                        state.grant_access_for(name, Some(&shared))?;
                    }
                    let mut zero = |address, bytes| {
                        *issued_gpu_work = true;
                        state.driver.check(
                            "cuMemsetD8_v2(wake_cache)",
                            (state.driver.zero)(address, 0, bytes),
                        )
                    };
                    for &(address, bytes) in &shared.zero_ranges {
                        if balloon_excluded.is_empty() {
                            zero(address, bytes)?;
                        } else {
                            for (start, len) in subtract_zero_range(address, bytes, &balloon_excluded) {
                                zero(start, len)?;
                            }
                        }
                    }
                    Ok(())
                };

                match level {
                    SleepLevel::Level1 => {
                        // Level-1 wake restores post-tuning weights and tuning outputs verbatim
                        // from host backups; never re-run `cold_wake_tuning_graphs`.
                        remap_shared_cache(self, &mut staged, &mut restored_bytes, &mut issued_gpu_work)?;
                        for (address, bytes) in &self.host_backups {
                            if progressive_covered_bases.contains(address) {
                                continue;
                            }
                            issued_gpu_work = true;
                            self.driver.check(
                                "cuMemcpyHtoD_v2(wake_restore)",
                                (self.driver.upload)(*address, bytes.as_ptr().cast(), bytes.len()),
                            )?;
                        }
                        if progressive_setup.is_none() {
                            // Blocking wake copies Host-VMM chunks into the remapped device storage.
                            for idx in 0..self.host_vmm_backups.len() {
                                let chunk = &self.host_vmm_backups[idx];
                                issued_gpu_work = true;
                                self.copy_via_staging_from_handle_to_device(
                                    chunk.address,
                                    chunk.host_handle,
                                    chunk.nbytes,
                                )?;
                            }
                        }
                        for entry in &self.tuning_backups {
                            issued_gpu_work = true;
                            self.driver.check(
                                "cuMemcpyHtoD_v2(wake_tuning)",
                                (self.driver.upload)(
                                    entry.address,
                                    entry.bytes.as_ptr().cast(),
                                    entry.bytes.len(),
                                ),
                            )?;
                        }
                    }
                    SleepLevel::Level2 => {
                        sync_before_level2_reload(zeroed_fixed_any, || {
                            self.driver.check(
                                "cuCtxSynchronize(pre_level2_reload)",
                                (self.driver.context_sync)(),
                            )
                        })?;
                        let (has_cold_wake, capacity_target) = {
                            let reload = self.reload_plan.as_ref().ok_or_else(|| {
                                invalid("level-2 wake requires retained core reload metadata")
                            })?;
                            issued_gpu_work = true;
                            payload::load_device_plan_direct(
                                &self.driver,
                                &reload.source_path,
                                &reload.device_plan,
                            )?;
                            for reloc in &reload.relocations {
                                issued_gpu_work = true;
                                apply_resolved_relocation(&self.driver, *reloc)?;
                            }
                            (
                                reload.cold_wake.as_ref().is_some_and(|p| !p.graphs.is_empty()),
                                reload.capacity_target,
                            )
                        };
                        if has_cold_wake {
                            // Synchronize default-stream zeroing and direct weight reload before
                            // launching cold-wake tuning on a non-blocking stream, and tear down
                            // each tuning executable + exclusive cubin BEFORE remapping
                            // `shared_cache` so the startup KV VRAM budget fits without OOM.
                            self.driver.check(
                                "cuCtxSynchronize(pre_cold_wake_tuning)",
                                (self.driver.context_sync)(),
                            )?;
                            issued_gpu_work = true;
                            self.replay_cold_wake_tuning_graphs(
                                Instant::now() + WAKE_TUNING_TIMEOUT,
                            )?;
                            self.driver.check(
                                "cuCtxSetCurrent(post_cold_wake_tuning)",
                                (self.driver.context_set)(self.context),
                            )?;
                        }
                        remap_shared_cache(self, &mut staged, &mut restored_bytes, &mut issued_gpu_work)?;
                        if let Some((address, values)) = capacity_target {
                            issued_gpu_work = true;
                            self.driver.check(
                                "cuMemcpyHtoD_v2(wake_capacity)",
                                (self.driver.upload)(address, values.as_ptr().cast(), 16),
                            )?;
                        }
                        // Restore all remaining deferred tuning backups after `cold_wake` replay,
                        // reproducing exact startup order (`early` -> `deferred`) even when
                        // distinct tuning output buffers share or alias device byte ranges.
                        for entry in &self.tuning_backups {
                            if entry.replayed_on_cold_wake {
                                continue;
                            }
                            issued_gpu_work = true;
                            self.driver.check(
                                "cuMemcpyHtoD_v2(wake_tuning)",
                                (self.driver.upload)(
                                    entry.address,
                                    entry.bytes.as_ptr().cast(),
                                    entry.bytes.len(),
                                ),
                            )?;
                        }
                    }
                }
                // Zero VRAM async-transfer completion words after payload/backup restore so
                // reset channels and replayed tuning graphs observe fresh monotonic slot state.
                for channel in &self.async_transfers {
                    if let Some((address, nbytes)) = channel.device_completions_span() {
                        issued_gpu_work = true;
                        self.driver.check(
                            "cuMemsetD8_v2(wake_device_completions)",
                            (self.driver.zero)(address, 0, nbytes),
                        )?;
                    }
                }
                if let Err(err) = self
                    .driver
                    .check("cuCtxSynchronize(wake)", (self.driver.context_sync)())
                {
                    self.undrained_wake_work = true;
                    self.poisoned = true;
                    return Err(err);
                }
            }
            Ok(())
        })();
        if let Err(err) = result {
            let driver = &self.driver;
            let context = self.context;
            let active_mappings = &mut self.active_mappings;
            let rollback_result = rollback_failed_wake(
                &mut self.undrained_wake_work,
                &mut self.poisoned,
                issued_gpu_work,
                || unsafe {
                    driver.check(
                        "cuCtxSetCurrent(wake_rollback_drain)",
                        (driver.context_set)(context),
                    )?;
                    driver.check(
                        "cuCtxSynchronize(wake_rollback_drain)",
                        (driver.context_sync)(),
                    )
                },
                || staged.rollback(driver, context, active_mappings),
            );
            if self.poisoned && rollback_result.is_ok() {
                return Err(err);
            }
            return Err(classify_failed_wake_error(self.rank, err, rollback_result));
        }
        Ok((WakeOutcome { restored_bytes }, staged))
    }

    fn commit_wake_with_staged(&mut self, staged: StagedWake) {
        if staged.used_existing_host_vmm {
            let chunks = std::mem::take(&mut self.host_vmm_backups);
            self.progressive_chunks = ProgressiveChunkTracker::from_host_chunks(chunks);
        } else if !staged.created_host_vmm.is_empty() {
            self.progressive_chunks =
                ProgressiveChunkTracker::from_host_chunks(staged.created_host_vmm);
        } else {
            let handles: Vec<u64> = self
                .host_vmm_backups
                .drain(..)
                .map(|c| c.host_handle)
                .collect();
            self.release_physical_handles(handles);
            self.progressive_chunks.chunks.clear();
            let _ = self.free_promotion_staging();
        }
        self.host_backups.clear();
        self.tuning_backups.clear();
        self.host_backup_bytes = 0;
        self.sleeping_level = None;
        self.sleeping_level1_backing = None;
        self.reclaimed_bytes = 0;
        self.kept_mapped_bytes = 0;
    }

    fn remove_active_mapping(&mut self, name: &str, address: u64, nbytes: usize) {
        if let Some(mappings) = self.active_mappings.get_mut(name)
            && let Some(pos) = mappings
                .iter()
                .rposition(|&(a, len)| a == address && len == nbytes)
        {
            mappings.remove(pos);
        }
    }

    /// Promote up to `budget_bytes` of pending `HostVmm` chunks back to local `Device` VRAM on
    /// this rank while external graph launches are quiesced, background workers are paused, and
    /// `self.context` is synchronized.
    ///
    /// Chunks commit incrementally in order. Device OOM on any chunk leaves that chunk live on
    /// `HostVmm` without poisoning the rank; callers inspect `progressive_status()` after an error
    /// to observe any earlier chunks committed before the failure.
    fn promote_budget_bytes(&mut self, budget_bytes: usize) -> Result<RankPromotionOutcome> {
        if self.poisoned {
            return Err(invalid(
                "VMM sleep state is poisoned after an incomplete unmap or wake rollback",
            ));
        }
        if self.sleeping_level.is_some() {
            return Err(invalid(
                "cannot promote progressive VMM chunks while rank is sleeping",
            ));
        }
        let batch = self.progressive_chunks.select_next_batch(budget_bytes);
        if batch.is_empty() {
            let status = self.progressive_chunks.status();
            return Ok(RankPromotionOutcome {
                promoted_chunks: 0,
                promoted_bytes: 0,
                remaining_chunks: status.host_chunks,
                remaining_bytes: status.host_bytes,
            });
        }
        let dev_props = self.device_vmm_properties();
        let mut promoted_chunks = 0usize;
        let mut promoted_bytes = 0u64;

        for idx in batch {
            let (name, address, nbytes, host_handle) = {
                let chunk = &self.progressive_chunks.chunks[idx];
                let Some(handle) = chunk.host_handle else {
                    continue;
                };
                (chunk.allocation_name.clone(), chunk.address, chunk.nbytes, handle)
            };

            let mut raw_dev_handle = 0u64;
            // SAFETY: Context is synchronized, workers are paused, and launches are quiesced.
            let create_res = unsafe {
                self.driver
                    .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
                self.driver.check(
                    "cuMemCreate(promote_device)",
                    (self.driver.physical_create)(&mut raw_dev_handle, nbytes, &dev_props, 0),
                )
            };
            if let Err(err) = create_res {
                if is_cuda_oom(&err) {
                    return Err(Error::admission(
                        AdmissionError::Capacity,
                        format!(
                            "insufficient GPU memory to promote progressive chunk on rank {}: {err}",
                            self.rank
                        ),
                    ));
                }
                return Err(err);
            }
            // RAII owner ensures `dev_handle` can NEVER leak on any staging/copy/sync/unmap error.
            let dev_guard = PhysicalHandleGuard::new(Arc::clone(&self.driver), raw_dev_handle);
            let dev_handle = dev_guard.handle();

            // Copy live bytes from `address` (currently Host-VMM) into `dev_handle` via staging.
            if let Err(err) = self.with_staging_mapped(
                "promote_staging",
                dev_handle,
                nbytes,
                |driver, staging_va| unsafe {
                    driver
                        .check(
                            "cuMemcpyDtoD_v2(promote_staging)",
                            (driver.copy_dto_d)(staging_va, address, nbytes),
                        )
                        .map_err(StagingWorkError::NotSubmitted)?;
                    driver
                        .check("cuCtxSynchronize(promote_staging)", (driver.context_sync)())
                        .map_err(StagingWorkError::UnconfirmedDrain)
                },
            ) {
                if self.undrained_wake_work {
                    let _ = dev_guard.defuse();
                } else {
                    drop(dev_guard);
                }
                return Err(map_non_poisoned_oom(
                    err,
                    self.poisoned,
                    "insufficient GPU memory during progressive chunk copy",
                    self.rank,
                ));
            }

            // Atomic fixed-VA swap between idle-stream boundaries: unmap Host-VMM, map Device,
            // restore P2P access grants, and sync. On post-unmap error, roll back to `host_handle`.
            unsafe {
                if let Err(err) = self
                    .driver
                    .check("cuMemUnmap(promote_swap)", (self.driver.unmap)(address, nbytes))
                {
                    drop(dev_guard);
                    self.poisoned = true;
                    return Err(err);
                }
                let map_code = (self.driver.map)(address, nbytes, 0, dev_guard.defuse(), 0);
                // Once `cuMemMap` runs, release our creation reference regardless of outcome
                // (on success the live mapping holds an internal reference).
                let _ = (self.driver.physical_release)(dev_handle);
                if let Err(err) = self.driver.check("cuMemMap(promote_swap)", map_code) {
                    let rollback_map = self.driver.check(
                        "cuMemMap(promote_rollback)",
                        (self.driver.map)(address, nbytes, 0, host_handle, 0),
                    );
                    if let Err(rb_err) = rollback_map {
                        // Range is now physically unmapped; remove from active_mappings before poison.
                        self.remove_active_mapping(&name, address, nbytes);
                        self.poisoned = true;
                        return Err(invalid(format!(
                            "progressive chunk promotion map failed ({err}) and Host-VMM rollback map failed: {rb_err}"
                        )));
                    }
                    let rollback_finish = (|| -> Result<()> {
                        self.grant_access_for_range(&name, address, nbytes)?;
                        self.driver.check(
                            "cuCtxSynchronize(promote_rollback)",
                            (self.driver.context_sync)(),
                        )
                    })();
                    if let Err(rb_err) = rollback_finish {
                        self.poisoned = true;
                        return Err(invalid(format!(
                            "progressive chunk promotion map failed ({err}) and Host-VMM rollback access/sync failed: {rb_err}"
                        )));
                    }
                    if is_cuda_oom(&err) {
                        return Err(Error::admission(
                            AdmissionError::Capacity,
                            format!(
                                "insufficient GPU memory to map promoted chunk on rank {}: {err}",
                                self.rank
                            ),
                        ));
                    }
                    return Err(err);
                }
                let finalize_res = (|| -> Result<()> {
                    self.grant_access_for_range(&name, address, nbytes)?;
                    self.driver.check(
                        "cuCtxSynchronize(promote_swap)",
                        (self.driver.context_sync)(),
                    )
                })();
                if let Err(err) = finalize_res {
                    let rb_unmap = self.driver.check(
                        "cuMemUnmap(promote_rollback)",
                        (self.driver.unmap)(address, nbytes),
                    );
                    if let Err(rb_err) = rb_unmap {
                        self.poisoned = true;
                        return Err(invalid(format!(
                            "progressive chunk promotion access grant failed ({err}) and rollback unmap failed: {rb_err}"
                        )));
                    }
                    let rb_map = self.driver.check(
                        "cuMemMap(promote_rollback)",
                        (self.driver.map)(address, nbytes, 0, host_handle, 0),
                    );
                    if let Err(rb_err) = rb_map {
                        self.remove_active_mapping(&name, address, nbytes);
                        self.poisoned = true;
                        return Err(invalid(format!(
                            "progressive chunk promotion access grant failed ({err}) and Host-VMM rollback map failed: {rb_err}"
                        )));
                    }
                    let rb_finish = (|| -> Result<()> {
                        self.grant_access_for_range(&name, address, nbytes)?;
                        self.driver.check(
                            "cuCtxSynchronize(promote_rollback)",
                            (self.driver.context_sync)(),
                        )
                    })();
                    if let Err(rb_err) = rb_finish {
                        self.poisoned = true;
                        return Err(invalid(format!(
                            "progressive chunk promotion access grant failed ({err}) and Host-VMM rollback access/sync failed: {rb_err}"
                        )));
                    }
                    return Err(map_non_poisoned_oom(
                        err,
                        self.poisoned,
                        "insufficient device VRAM during progressive chunk access/sync",
                        self.rank,
                    ));
                }
            }

            if let Some(old_host_handle) = self.progressive_chunks.mark_promoted(idx) {
                unsafe {
                    let _ = (self.driver.physical_release)(old_host_handle);
                }
            }
            promoted_chunks += 1;
            promoted_bytes = promoted_bytes.saturating_add(nbytes as u64);
        }

        if !self.progressive_chunks.is_active() {
            let _ = self.free_promotion_staging();
        }
        let status = self.progressive_chunks.status();
        Ok(RankPromotionOutcome {
            promoted_chunks,
            promoted_bytes,
            remaining_chunks: status.host_chunks,
            remaining_bytes: status.host_bytes,
        })
    }
}

fn shared_cache_chunk_properties(
    tier: ChunkTier,
    device_properties: &AllocationProperties,
    host_location: Option<Location>,
) -> Result<AllocationProperties> {
    let location = match tier {
        ChunkTier::Device => device_properties.location,
        ChunkTier::Host => host_location.ok_or_else(|| {
            invalid("host-tier shared cache chunk missing host VMM allocation location")
        })?,
    };
    Ok(AllocationProperties {
        kind: device_properties.kind,
        handles: device_properties.handles,
        location,
        windows: null_mut(),
        flags: device_properties.flags,
    })
}

fn checked_gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn checked_lcm(a: usize, b: usize) -> Option<usize> {
    if a == 0 || b == 0 {
        return None;
    }
    let g = checked_gcd(a, b);
    (a / g).checked_mul(b)
}

fn round_up_alignment(value: usize, alignment: usize) -> Option<usize> {
    if alignment == 0 {
        return None;
    }
    let rem = value % alignment;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(alignment - rem)
    }
}

/// Partition aligned level-1 preserved allocations into granule-aligned progressive chunks.
/// Unaligned allocations are returned by name so callers fall back cleanly to classic host buffers.
fn plan_progressive_chunks(
    allocations: &[FixedVmmAllocation],
    alignment: usize,
    requested_chunk_bytes: usize,
) -> Result<(Vec<ProgressiveChunkSpec>, Vec<String>)> {
    if alignment == 0 {
        return Err(invalid("progressive VMM alignment must be non-zero"));
    }
    if requested_chunk_bytes == 0 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "progressive VMM chunk_bytes must be non-zero",
        ));
    }
    let requested = requested_chunk_bytes;
    let chunk_size = round_up_alignment(requested, alignment).ok_or_else(|| {
        Error::admission(
            AdmissionError::Invalid,
            format!("progressive VMM chunk_bytes ({requested}) overflows alignment ({alignment})"),
        )
    })?;
    let align_u64 = alignment as u64;
    let mut chunks = Vec::new();
    let mut fallbacks = Vec::new();
    for alloc in allocations {
        if alloc.pinned || !alloc.preserve_in_level1 || alloc.nbytes == 0 {
            continue;
        }
        if alloc.address % align_u64 != 0 || alloc.nbytes % alignment != 0 {
            fallbacks.push(alloc.name.clone());
            continue;
        }
        let mut offset = 0usize;
        while offset < alloc.nbytes {
            let len = (alloc.nbytes - offset).min(chunk_size);
            let address = alloc
                .address
                .checked_add(offset as u64)
                .ok_or_else(|| invalid("progressive VMM chunk address overflow"))?;
            chunks.push(ProgressiveChunkSpec {
                allocation_name: alloc.name.clone(),
                address,
                nbytes: len,
            });
            offset += len;
        }
    }
    Ok((chunks, fallbacks))
}

/// Resolve a byte span `[address, address + nbytes)` across one or more contiguous chunks in
/// `O(log C + k)` time via binary search (`partition_point`).
/// Returns `Some(vec![(chunk_index, offset_in_chunk, slice_len), ...])` if completely covered.
/// Pre-sorted chunk address index enabling O(log C + k) span slicing across a batch of spans.
struct SortedChunkIndex {
    entries: Vec<(u64, usize, usize)>,
}

impl SortedChunkIndex {
    fn from_iter(chunks: impl IntoIterator<Item = (u64, usize)>) -> Self {
        let mut entries: Vec<(u64, usize, usize)> = chunks
            .into_iter()
            .enumerate()
            .map(|(orig_idx, (base, len))| (base, len, orig_idx))
            .collect();
        entries.sort_unstable_by_key(|&(base, _, _)| base);
        Self { entries }
    }

    fn slice_range(&self, address: u64, nbytes: usize) -> Option<Vec<(usize, usize, usize)>> {
        if nbytes == 0 {
            return Some(Vec::new());
        }
        let end = address.checked_add(nbytes as u64)?;
        if self.entries.is_empty() {
            return None;
        }
        let mut cursor = address;
        let mut slices = Vec::new();
        let mut idx = self.entries.partition_point(|&(base, _, _)| base <= cursor);
        if idx == 0 {
            return None;
        }
        idx -= 1;
        while cursor < end {
            if idx >= self.entries.len() {
                return None;
            }
            let (base, len, orig_idx) = self.entries[idx];
            let chunk_end = base.checked_add(len as u64)?;
            if cursor < base || cursor >= chunk_end {
                return None;
            }
            let offset = (cursor - base) as usize;
            let take = (chunk_end.min(end) - cursor) as usize;
            if take == 0 {
                return None;
            }
            slices.push((orig_idx, offset, take));
            cursor += take as u64;
            idx += 1;
        }
        Some(slices)
    }
}

#[cfg(test)]
fn slice_ranges_in_chunks(
    chunks: &[(u64, usize)],
    address: u64,
    nbytes: usize,
) -> Option<Vec<(usize, usize, usize)>> {
    SortedChunkIndex::from_iter(chunks.iter().copied()).slice_range(address, nbytes)
}

fn host_vmm_backup_plan_bytes(base_backup_bytes: u64, reusable_host_vmm_bytes: u64) -> u64 {
    base_backup_bytes.saturating_sub(reusable_host_vmm_bytes)
}

/// Only count device-backed mappings as reclaimed GPU VRAM during sleep unmapping; unmapping
/// live `HostVmm` progressive chunks frees zero device VRAM.
fn reclaimed_device_bytes_for_mapping(
    address: u64,
    nbytes: usize,
    host_vmm_ranges: &HashSet<(u64, usize)>,
) -> u64 {
    if host_vmm_ranges.contains(&(address, nbytes)) {
        0
    } else {
        nbytes as u64
    }
}

/// Ensure any poisoned multi-rank transition ALWAYS returns a non-retryable fatal error
/// (`ExecutionError::Invalid`) rather than a retryable `AdmissionError::Capacity` from another rank.
fn finalize_multi_rank_transition_error(
    phase: &str,
    err: Option<Error>,
    any_poisoned: bool,
) -> Error {
    if any_poisoned {
        match err {
            Some(cause) => invalid(format!(
                "VMM {phase} poisoned rank state (non-retryable): {cause}"
            )),
            None => invalid(format!("VMM {phase} poisoned rank state (non-retryable)")),
        }
    } else {
        err.unwrap_or_else(|| invalid(format!("VMM {phase} failed")))
    }
}

fn aggregate_progressive_status(
    statuses: impl IntoIterator<Item = ProgressivePromotionStatus>,
) -> ProgressivePromotionStatus {
    let mut agg = ProgressivePromotionStatus::default();
    for s in statuses {
        agg.total_chunks = agg.total_chunks.saturating_add(s.total_chunks);
        agg.device_chunks = agg.device_chunks.saturating_add(s.device_chunks);
        agg.host_chunks = agg.host_chunks.saturating_add(s.host_chunks);
        agg.total_bytes = agg.total_bytes.saturating_add(s.total_bytes);
        agg.device_bytes = agg.device_bytes.saturating_add(s.device_bytes);
        agg.host_bytes = agg.host_bytes.saturating_add(s.host_bytes);
    }
    agg.active = agg.host_chunks > 0;
    agg
}

fn remaining_wake_tuning_budget(deadline: Instant, now: Instant) -> Option<Duration> {
    deadline.checked_duration_since(now).filter(|d| !d.is_zero())
}

#[derive(Clone, Copy, Debug)]
struct SleepValidationInput {
    poisoned: bool,
    has_non_vmm_device_allocations: bool,
    integrated: bool,
    has_async_transfers: bool,
    has_wake_tuning_graphs: bool,
    has_unhealthy_async_transfers: bool,
    sleeping_level: Option<SleepLevel>,
    has_reload_plan: bool,
    level: SleepLevel,
}

fn validate_sleepable_state(input: SleepValidationInput) -> Result<()> {
    if input.poisoned {
        return Err(invalid(
            "VMM sleep state is poisoned after an incomplete unmap or wake rollback",
        ));
    }
    if input.has_non_vmm_device_allocations {
        return Err(Error::admission(
            AdmissionError::Feature,
            "GPU sleep requires fixed-address CUDA VMM device allocations; non-VMM cuMemAlloc_v2 allocations are unsupported",
        ));
    }
    if input.has_async_transfers && !input.has_wake_tuning_graphs {
        return Err(Error::admission(
            AdmissionError::Feature,
            "GPU sleep for cores declaring Execution.async_transfers requires referenced Execution.tuning_graphs to rebuild pool directories on wake",
        ));
    }
    if input.has_unhealthy_async_transfers {
        return Err(Error::execution(
            ExecutionError::Worker,
            "cannot enter GPU sleep while an Execution.async_transfers channel is faulted or stopped",
        ));
    }
    if input.integrated && input.level == SleepLevel::Level1 {
        return Err(Error::admission(
            AdmissionError::Feature,
            "level-1 GPU sleep is unsupported on unified-memory integrated GPUs because host backups share the same physical DRAM; use level-2 sleep (level=2) to release physical memory and reload from local core files on wake",
        ));
    }
    if matches!(input.sleeping_level, Some(SleepLevel::Level2))
        && input.level == SleepLevel::Level1
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "server is already sleeping at level 2; wake before sleeping at level 1",
        ));
    }
    if input.level == SleepLevel::Level2 && !input.has_reload_plan {
        return Err(Error::admission(
            AdmissionError::Feature,
            "level-2 GPU sleep requires retained local core reload metadata",
        ));
    }
    Ok(())
}

/// Exact host-RAM backup bytes required for level-1 sleep on one rank.
fn planned_level1_backup_bytes(
    fixed_allocations: &[FixedVmmAllocation],
    tuning_output_spans: &[TuningOutputSpan],
) -> u64 {
    let mut total = 0u64;
    for alloc in fixed_allocations {
        if alloc.preserve_in_level1 {
            total = total.saturating_add(alloc.nbytes as u64);
        }
    }
    for &span in tuning_output_spans {
        if span.nbytes == 0 {
            continue;
        }
        let covered = fixed_allocations.iter().any(|alloc| {
            alloc.preserve_in_level1
                && span.address >= alloc.address
                && span
                    .address
                    .checked_add(span.nbytes as u64)
                    .zip(alloc.address.checked_add(alloc.nbytes as u64))
                    .is_some_and(|(end, alloc_end)| end <= alloc_end)
        });
        if !covered {
            total = total.saturating_add(span.nbytes as u64);
        }
    }
    total
}

/// Preflight discrete-GPU level-1 host-RAM headroom before draining requests, evicting caches,
/// or faulting large backup vectors under Linux overcommit. Fails closed when host RAM cannot be
/// queried and nonzero backup bytes are required.
fn validate_level1_host_headroom(
    required_backup_bytes: u64,
    host_ram: Option<MemorySnapshot>,
) -> Result<()> {
    if required_backup_bytes == 0 {
        return Ok(());
    }
    let Some(snapshot) = host_ram else {
        let req_gib = required_backup_bytes as f64 / (1u64 << 30) as f64;
        return Err(Error::admission(
            AdmissionError::Capacity,
            format!(
                "cannot verify available host RAM for level-1 GPU sleep backup \
                 (requires {req_gib:.2} GiB plus host headroom); use level-2 sleep (level=2) instead"
            ),
        ));
    };
    let headroom = flare_selene::offload::host_service_headroom_bytes(snapshot.total);
    let needed = required_backup_bytes.saturating_add(headroom);
    if snapshot.free < needed {
        let req_gib = required_backup_bytes as f64 / (1u64 << 30) as f64;
        let avail_gib = snapshot.free as f64 / (1u64 << 30) as f64;
        let headroom_mib = headroom / (1u64 << 20);
        return Err(Error::admission(
            AdmissionError::Capacity,
            format!(
                "insufficient available host RAM for level-1 GPU sleep backup \
                 (requires {req_gib:.2} GiB plus {headroom_mib} MiB host headroom, \
                 available {avail_gib:.2} GiB); use level-2 sleep (level=2) instead"
            ),
        ));
    }
    Ok(())
}

fn validate_ranks_host_headroom(
    ranks: impl IntoIterator<Item = (Option<SleepLevel>, u64)>,
    level: SleepLevel,
    host_ram: Option<MemorySnapshot>,
) -> Result<()> {
    if level != SleepLevel::Level1 {
        return Ok(());
    }
    let mut saw_any = false;
    let mut all_sleeping_level1 = true;
    let mut total_backup_bytes = 0u64;
    for (sleeping_level, backup_bytes) in ranks {
        saw_any = true;
        if sleeping_level != Some(SleepLevel::Level1) {
            all_sleeping_level1 = false;
        }
        total_backup_bytes = total_backup_bytes.saturating_add(backup_bytes);
    }
    if saw_any && all_sleeping_level1 {
        return Ok(());
    }
    validate_level1_host_headroom(total_backup_bytes, host_ram)
}

fn validate_host_headroom_for_ranks(
    states: &[std::sync::MutexGuard<'_, RankVmmState>],
    level: SleepLevel,
) -> Result<()> {
    validate_ranks_host_headroom(
        states
            .iter()
            .map(|s| (s.sleeping_level, s.level1_backup_bytes())),
        level,
        super::memory::host_ram_bytes(),
    )
}

fn needs_downgrade_backup(
    span: TuningOutputSpan,
    existing: &[TuningBackupEntry],
    extracted: &[TuningBackupEntry],
) -> bool {
    !span.replayed_on_cold_wake
        && span.nbytes != 0
        && !existing.iter().chain(extracted).any(|entry| {
            !entry.replayed_on_cold_wake
                && entry.address == span.address
                && entry.bytes.len() == span.nbytes
        })
}

fn prepare_downgrade_tuning_spans(
    tuning_output_spans: &[TuningOutputSpan],
    existing_tuning: &[TuningBackupEntry],
    host_backups: &[(u64, Vec<u8>)],
) -> Result<Vec<TuningBackupEntry>> {
    let mut extracted = Vec::new();
    for &span in tuning_output_spans {
        if !needs_downgrade_backup(span, existing_tuning, &extracted) {
            continue;
        }
        if let Some(slice) = slice_from_backups(host_backups, span.address, span.nbytes) {
            let mut copy = reserve_host_backup(span.nbytes)?;
            copy.extend_from_slice(slice);
            extracted.push(TuningBackupEntry {
                address: span.address,
                bytes: copy,
                replayed_on_cold_wake: false,
            });
        }
    }
    Ok(extracted)
}

fn aggregate_rank_sleep_status(
    ranks: impl IntoIterator<Item = (Option<SleepLevel>, u64, u64, u64)>,
) -> SleepStatus {
    let mut first_level: Option<Option<SleepLevel>> = None;
    let mut mixed = false;
    let mut any_sleeping = false;
    let mut reclaimed_bytes = 0u64;
    let mut kept_mapped_bytes = 0u64;
    let mut host_backup_bytes = 0u64;
    for (rank_level, reclaimed, kept, backup) in ranks {
        if rank_level.is_some() {
            any_sleeping = true;
        }
        match first_level {
            None => first_level = Some(rank_level),
            Some(expected) if expected != rank_level => mixed = true,
            Some(_) => {}
        }
        reclaimed_bytes = reclaimed_bytes.saturating_add(reclaimed);
        kept_mapped_bytes = kept_mapped_bytes.saturating_add(kept);
        host_backup_bytes = host_backup_bytes.saturating_add(backup);
    }
    let (is_sleeping, level) = if mixed {
        // Fail closed when ranks disagree: never report awake and never fabricate a single level.
        (true, None)
    } else if any_sleeping {
        (true, first_level.flatten().map(SleepLevel::as_u8))
    } else {
        (false, None)
    };
    SleepStatus {
        is_sleeping,
        level,
        reclaimed_bytes,
        kept_mapped_bytes,
        host_backup_bytes,
        warm_sleep_prefixes: 0,
    }
}

fn is_cuda_oom(err: &Error) -> bool {
    matches!(
        err,
        Error::Execution(ExecutionError::Driver(crate::CudaError { code: 2, .. }))
    )
}

fn span_covered_by_extents(extents: &[(u64, usize)], address: u64, nbytes: usize) -> bool {
    let Some(end) = address.checked_add(nbytes as u64) else {
        return false;
    };
    extents.iter().any(|&(base, len)| {
        base.checked_add(len as u64)
            .is_some_and(|backup_end| address >= base && end <= backup_end)
    })
}

fn slice_from_backups(backups: &[(u64, Vec<u8>)], address: u64, nbytes: usize) -> Option<&[u8]> {
    let end = address.checked_add(nbytes as u64)?;
    for (base, bytes) in backups {
        let backup_end = base.checked_add(bytes.len() as u64)?;
        if address >= *base && end <= backup_end {
            let offset = (address - *base) as usize;
            return Some(&bytes[offset..offset + nbytes]);
        }
    }
    None
}

fn reserve_host_backup(nbytes: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(nbytes).map_err(|_| {
        Error::admission(
            AdmissionError::Capacity,
            format!("cannot allocate {nbytes} host bytes for level-1 GPU sleep backup"),
        )
    })?;
    Ok(bytes)
}

fn allocate_host_backup(nbytes: usize) -> Result<Vec<u8>> {
    let mut bytes = reserve_host_backup(nbytes)?;
    bytes.resize(nbytes, 0);
    Ok(bytes)
}

fn backup_prefault_worker_budget_for(cpus: usize, ranks: usize) -> usize {
    // Each rank already owns one thread, even when ranks outnumber the shared budget.
    let total = cpus.clamp(1, MAX_BACKUP_PREFAULT_WORKERS);
    (total / ranks.max(1)).max(1)
}

fn backup_prefault_worker_budget(ranks: usize) -> usize {
    let cpus = std::thread::available_parallelism().map_or(4, usize::from);
    backup_prefault_worker_budget_for(cpus, ranks)
}

/// Partition `[start, start + len)` into disjoint work slices of at most `chunk_bytes` bytes,
/// placing every internal split boundary on a `page_size` multiple so worker threads never share
/// boundary pages and interior slices stay page-aligned for `MADV_POPULATE_WRITE`.
fn push_prefault_slices(
    slices: &mut Vec<(usize, usize)>,
    start: usize,
    len: usize,
    chunk_bytes: usize,
    page_size: usize,
) {
    if len == 0 {
        return;
    }
    let ps = page_size.max(1);
    let chunk = chunk_bytes.max(ps);
    let end = start
        .checked_add(len)
        .expect("reserved host backup range fits in address space");
    let mut cur = start;
    while cur < end {
        let raw_next = cur.saturating_add(chunk).min(end);
        let next = if raw_next < end {
            let aligned = (raw_next / ps) * ps;
            if aligned > cur { aligned } else { raw_next }
        } else {
            end
        };
        slices.push((cur, next - cur));
        cur = next;
    }
}

fn plan_backup_prefault(
    descriptors: &[(usize, usize)],
    page_size: usize,
    advice_is_nonblocking: impl FnOnce() -> bool,
    mut advise: impl FnMut(usize, usize),
) -> Vec<(usize, usize)> {
    let allowed = std::cell::LazyCell::new(advice_is_nonblocking);
    let mut slices = Vec::new();
    for &(addr, len) in descriptors {
        if len >= MIN_BACKUP_HUGEPAGE_ADVISE_BYTES
            && let Some((start, bytes)) = crate::os::page_aligned_interior(addr, len, page_size)
            && bytes >= MIN_BACKUP_HUGEPAGE_ADVISE_BYTES
            && *allowed
        {
            advise(start, bytes);
        }
        push_prefault_slices(
            &mut slices,
            addr,
            len,
            BACKUP_PREFAULT_CHUNK_BYTES,
            page_size,
        );
    }
    slices
}

/// Request non-blocking huge pages for large buffer interiors and fault all reserved
/// host-backup buffers into resident RAM across up to `max_workers` scoped threads.
///
/// # Safety
///
/// Every `(addr, len)` descriptor must identify a disjoint writable byte range `[addr, addr + len)`
/// that remains valid and unaliased for the duration of this call.
unsafe fn prefault_backup_descriptors(
    descriptors: &[(usize, usize)],
    max_workers: usize,
) -> Result<()> {
    let slices = plan_backup_prefault(
        descriptors,
        crate::os::page_size().max(1),
        || crate::os::hugepage_advice_is_nonblocking(false),
        |start, bytes| {
            // SAFETY: The aligned interior lies within the caller's live reserved buffer.
            unsafe { crate::os::advise_hugepage(start, bytes) };
        },
    );
    prefault_slices_with(&slices, max_workers, |addr, len| unsafe {
        crate::os::prefault_writable_range(addr as *mut u8, len)
    })
}

fn prefault_io_error(len: usize, err: std::io::Error) -> Error {
    let is_oom = err.kind() == std::io::ErrorKind::OutOfMemory || {
        #[cfg(unix)]
        {
            err.raw_os_error() == Some(libc::ENOMEM)
        }
        #[cfg(not(unix))]
        {
            false
        }
    };
    if is_oom {
        Error::admission(
            AdmissionError::Capacity,
            format!("cannot fault {len} host bytes for GPU sleep backup: {err}"),
        )
    } else {
        Error::execution(
            ExecutionError::Worker,
            format!("failed to fault {len} host bytes for GPU sleep backup: {err}"),
        )
    }
}

fn prefault_slices_with<F>(
    slices: &[(usize, usize)],
    max_workers: usize,
    prefault_one: F,
) -> Result<()>
where
    F: Fn(usize, usize) -> std::io::Result<()> + Sync,
{
    if slices.is_empty() {
        return Ok(());
    }
    let workers = max_workers
        .clamp(1, MAX_BACKUP_PREFAULT_WORKERS)
        .min(slices.len());
    if workers <= 1 {
        for &(addr, len) in slices {
            prefault_one(addr, len).map_err(|err| prefault_io_error(len, err))?;
        }
        return Ok(());
    }
    let next_index = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let first_error: Mutex<Option<Error>> = Mutex::new(None);
    let record_error = |err| {
        failed.store(true, Ordering::Release);
        first_error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get_or_insert(err);
    };
    let drain_slices = || {
        while !failed.load(Ordering::Acquire) {
            let idx = next_index.fetch_add(1, Ordering::Relaxed);
            let Some(&(addr, len)) = slices.get(idx) else {
                break;
            };
            if let Err(err) = prefault_one(addr, len) {
                record_error(prefault_io_error(len, err));
                break;
            }
        }
    };
    std::thread::scope(|scope| {
        // The rank caller drains slices alongside any helpers that start successfully.
        let helper_count = workers - 1;
        let mut handles = Vec::with_capacity(helper_count);
        for worker_idx in 0..helper_count {
            let spawned = std::thread::Builder::new()
                .name(format!("flare-sleep-prefault-{worker_idx}"))
                .spawn_scoped(scope, drain_slices);
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(_) => break,
            }
        }
        drain_slices();
        for handle in handles {
            if handle.join().is_err() {
                record_error(Error::execution(
                    ExecutionError::Worker,
                    "GPU sleep prefault worker thread panicked",
                ));
            }
        }
    });
    if let Some(err) = first_error
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
    {
        return Err(err);
    }
    Ok(())
}

/// Unmap all unpinned fixed and shared-cache VMM ranges, popping each mapping from
/// `active_mappings` only after `unmap` succeeds so failed unmaps retain teardown bookkeeping.
fn unmap_vmm_mappings_with(
    fixed_allocations: &[FixedVmmAllocation],
    shared_cache: Option<&SharedCachePlan>,
    unmapped_balloon_chunks: &HashSet<usize>,
    active_mappings: &mut HashMap<String, Vec<(u64, usize)>>,
    host_vmm_ranges: &HashSet<(u64, usize)>,
    mut set_context: impl FnMut() -> Result<()>,
    mut unmap: impl FnMut(&'static str, u64, usize) -> Result<()>,
) -> (u64, u64, bool, Result<()>) {
    let mut reclaimed_bytes = 0u64;
    let mut kept_mapped_bytes = 0u64;
    let mut unmapped_any = false;
    let result = (|| -> Result<()> {
        set_context()?;
        for alloc in fixed_allocations {
            if alloc.pinned {
                kept_mapped_bytes = kept_mapped_bytes.saturating_add(alloc.nbytes as u64);
                continue;
            }
            if let Some(mappings) = active_mappings.get_mut(&alloc.name) {
                while let Some(&(address, nbytes)) = mappings.last() {
                    unmap("cuMemUnmap(sleep)", address, nbytes)?;
                    mappings.pop();
                    unmapped_any = true;
                    reclaimed_bytes = reclaimed_bytes.saturating_add(
                        reclaimed_device_bytes_for_mapping(address, nbytes, host_vmm_ranges),
                    );
                }
            }
        }
        if let Some(shared) = shared_cache {
            for name in &shared.allocation_names {
                if let Some(mappings) = active_mappings.get_mut(name) {
                    while let Some(&(address, nbytes)) = mappings.last() {
                        unmap("cuMemUnmap(sleep_cache)", address, nbytes)?;
                        mappings.pop();
                        unmapped_any = true;
                    }
                }
            }
            for (chunk_idx, chunk) in shared.chunks.iter().enumerate() {
                if !chunk.read_only && !unmapped_balloon_chunks.contains(&chunk_idx) {
                    reclaimed_bytes = reclaimed_bytes.saturating_add(chunk.bytes);
                }
            }
        }
        Ok(())
    })();
    (reclaimed_bytes, kept_mapped_bytes, unmapped_any, result)
}

/// Unmap staged wake ranges in reverse order inside a fallible closure so callers observe every
/// error and poison state reliably.
fn unmap_staged_with(
    staged: &StagedWake,
    active_mappings: &mut HashMap<String, Vec<(u64, usize)>>,
    mut set_context: impl FnMut() -> Result<()>,
    mut unmap: impl FnMut(u64, usize) -> Result<()>,
) -> Result<()> {
    if staged.mappings.is_empty() && staged.created_host_vmm.is_empty() {
        return Ok(());
    }
    set_context()?;
    let mut first_err = None;
    for &(name_idx, address, nbytes) in staged.mappings.iter().rev() {
        if let Err(err) = unmap(address, nbytes) {
            first_err.get_or_insert(err);
            continue;
        }
        if let Some(mappings) = active_mappings.get_mut(&staged.names[name_idx])
            && let Some(pos) = mappings.iter().rposition(|&range| range == (address, nbytes))
        {
            mappings.remove(pos);
        }
    }
    first_err.map_or(Ok(()), Err)
}

/// Synchronize default-stream `cuMemsetD8_v2(wake)` zeroing before `load_device_plan_direct`
/// enqueues async uploads on its `CU_STREAM_NON_BLOCKING` staging stream, matching startup's
/// `allocate_device` barrier.
fn sync_before_level2_reload(
    zeroed_fixed_any: bool,
    sync_context: impl FnOnce() -> Result<()>,
) -> Result<()> {
    if zeroed_fixed_any {
        sync_context()?;
    }
    Ok(())
}

/// Drain any GPU work submitted during a failed wake before unmapping staged VMM ranges; when
/// drain or unmap fails, poison and return the rollback error (retaining staged mappings on an
/// unconfirmed drain until process exit).
fn rollback_failed_wake(
    undrained_wake_work: &mut bool,
    poisoned: &mut bool,
    issued_gpu_work: bool,
    drain_context: impl FnOnce() -> Result<()>,
    unmap_staged: impl FnOnce() -> Result<()>,
) -> Result<()> {
    if *undrained_wake_work {
        *poisoned = true;
        return Err(Error::execution(
            ExecutionError::Worker,
            "prior undrained wake work already poisoned this rank",
        ));
    }
    if issued_gpu_work
        && let Err(drain_err) = drain_context()
    {
        *undrained_wake_work = true;
        *poisoned = true;
        return Err(drain_err);
    }
    if let Err(unmap_err) = unmap_staged() {
        *poisoned = true;
        return Err(unmap_err);
    }
    Ok(())
}

fn classify_failed_wake_error(rank: usize, primary: Error, rollback: Result<()>) -> Error {
    if let Err(rollback_err) = rollback {
        return Error::execution(
            ExecutionError::Worker,
            format!(
                "wake failed on rank {rank} ({primary}) and rollback failed ({rollback_err}); instance is poisoned and requires restart"
            ),
        );
    }
    if is_cuda_oom(&primary) {
        return Error::admission(
            AdmissionError::Capacity,
            format!("insufficient GPU memory to wake rank {rank}: {primary}"),
        );
    }
    primary
}

pub(super) unsafe fn apply_resolved_relocation(
    driver: &Driver,
    reloc: ResolvedDeviceRelocation,
) -> Result<()> {
    let width = match reloc.kind {
        RelocationKind::Pointer => 8,
        RelocationKind::TensorMap => 128,
    };
    let mut bytes = vec![0u8; width];
    unsafe {
        driver.check(
            "cuMemcpyDtoH_v2(wake_reloc)",
            (driver.download)(bytes.as_mut_ptr().cast(), reloc.destination_address, width),
        )?;
        match reloc.kind {
            RelocationKind::Pointer => {
                bytes[..8].copy_from_slice(&reloc.target_address.to_le_bytes());
            }
            RelocationKind::TensorMap => {
                let mut descriptor = TensorMap(bytes[..128].try_into().unwrap());
                driver.check(
                    "cuTensorMapReplaceAddress(wake_reloc)",
                    (driver.tensor_map_replace)(&mut descriptor, reloc.target_address as Handle),
                )?;
                bytes[..128].copy_from_slice(&descriptor.0);
            }
        }
        driver.check(
            "cuMemcpyHtoD_v2(wake_reloc)",
            (driver.upload)(reloc.destination_address, bytes.as_ptr().cast(), width),
        )
    }
}

/// Hook for releasing and reallocating non-VMM GPU KV codec device scratch buffers inside
/// [`ModelSleepController`] while persistent workers are paused and VMM mappings are unmapped.
pub(crate) trait CodecSleepController: Send + Sync {
    fn release_device_buffers(&self) -> Result<u64>;
    fn reallocate_device_buffers(&self) -> Result<u64>;
}

impl CodecSleepController for crate::offload::GpuCodecSleepHandle {
    fn release_device_buffers(&self) -> Result<u64> {
        Self::release_device_buffers(self)
    }

    fn reallocate_device_buffers(&self) -> Result<u64> {
        Self::reallocate_device_buffers(self)
    }
}

/// Multi-rank coordinator implementing [`SleepController`] over weak references to `NativeModel`'s
/// per-rank VMM state so `DrainGuard` ownership lifetimes remain unchanged.
pub(super) struct ModelSleepController {
    ranks: Vec<Weak<Mutex<RankVmmState>>>,
    codecs: Option<Arc<dyn CodecSleepController>>,
    codec_reclaimed_bytes: AtomicU64,
    transition: Mutex<()>,
    undrained_work: AtomicBool,
}

impl ModelSleepController {
    #[cfg(test)]
    pub(super) fn new(ranks: Vec<Weak<Mutex<RankVmmState>>>) -> Arc<Self> {
        Self::new_with_codecs(ranks, None)
    }

    pub(super) fn new_with_codecs(
        ranks: Vec<Weak<Mutex<RankVmmState>>>,
        codecs: Option<Arc<dyn CodecSleepController>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            ranks,
            codecs,
            codec_reclaimed_bytes: AtomicU64::new(0),
            transition: Mutex::new(()),
            undrained_work: AtomicBool::new(false),
        })
    }

    /// A failed wake or balloon grow can leave GPU writes in flight. Retain every peer's
    /// mappings and keep the drain failure visible even after a rank owner is dropped.
    fn poison_failed_transition(&self, states: &mut [std::sync::MutexGuard<'_, RankVmmState>]) {
        let any_undrained = states.iter().any(|s| s.undrained_wake_work);
        if any_undrained {
            self.undrained_work.store(true, Ordering::Release);
        }
        for state in states {
            state.poisoned = true;
            state.undrained_wake_work = any_undrained;
        }
    }

    fn upgrade_ranks(&self) -> Result<Vec<Arc<Mutex<RankVmmState>>>> {
        if self.ranks.is_empty() {
            return Err(Error::admission(
                AdmissionError::Feature,
                "VMM sleep controller has no managed GPU ranks",
            ));
        }
        self.ranks
            .iter()
            .map(|weak| {
                weak.upgrade().ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Closed,
                        "prepared model resources have already been released",
                    )
                })
            })
            .collect()
    }

    /// Snapshot aggregate progressive Host-VMM -> Device-VMM promotion status across all ranks
    /// while holding all rank locks in `0..N` order so cross-rank snapshots are never torn.
    fn progressive_status_impl(&self) -> ProgressivePromotionStatus {
        let Ok(ranks) = self.upgrade_ranks() else {
            return ProgressivePromotionStatus::default();
        };
        let mut states = Vec::with_capacity(ranks.len());
        for rank in &ranks {
            states.push(rank.lock().unwrap_or_else(|e| e.into_inner()));
        }
        aggregate_progressive_status(states.iter().map(|state| state.progressive_chunks.status()))
    }

    /// Promote up to `budget_bytes_per_rank` of pending `HostVmm` chunks per rank in parallel
    /// between idle-stream boundaries. Always promotes at least one chunk per rank with pending
    /// work when `budget_bytes_per_rank > 0`.
    ///
    /// Precondition: just like `SleepController::sleep` and `wake`, the caller must quiesce new
    /// graph submissions across all ranks before invoking promotion; this method pauses internal
    /// background workers and synchronizes every rank context before swapping any VA mapping.
    ///
    /// Chunks commit incrementally in order. On non-poisoning device OOM (`AdmissionError::Capacity`),
    /// earlier chunks remain promoted on device VRAM, the OOM chunk stays live on Host-VMM, and
    /// callers should inspect `progressive_status()` to observe remaining work.
    fn promote_budget_bytes_impl(
        &self,
        budget_bytes_per_rank: usize,
    ) -> Result<PromotionStepOutcome> {
        let _guard = self.transition.lock().unwrap_or_else(|e| e.into_inner());
        let ranks = self.upgrade_ranks()?;
        let mut states = Vec::with_capacity(ranks.len());
        for rank in &ranks {
            states.push(rank.lock().unwrap_or_else(|e| e.into_inner()));
        }
        if states.iter().any(|s| s.poisoned) {
            return Err(invalid(
                "VMM sleep state is poisoned after an incomplete unmap or wake rollback",
            ));
        }
        if states.iter().any(|s| s.sleeping_level.is_some()) {
            return Err(invalid(
                "cannot promote progressive VMM chunks while model is sleeping",
            ));
        }
        let initial = aggregate_progressive_status(
            states.iter().map(|s| s.progressive_chunks.status()),
        );
        if budget_bytes_per_rank == 0 || !initial.active {
            return Ok(PromotionStepOutcome {
                promoted_chunks: 0,
                promoted_bytes: 0,
                remaining_chunks: initial.host_chunks,
                remaining_bytes: initial.host_bytes,
                complete: initial.host_chunks == 0,
            });
        }

        // Preflight free VRAM on all ranks before pausing workers so persistent OOM never
        // tears down and respawns background transfer threads unnecessarily.
        run_across_ranks(&mut states, |state| {
            state.preflight_promotion_vram_for_budget(budget_bytes_per_rank)
        })?;

        // Fence barrier: pause workers and sync every rank before unmapping/remapping any fixed VA.
        if let Err(err) = run_across_ranks(&mut states, |state| {
            state.pause_workers()?;
            state.sync_context()
        }) {
            let resume_res = run_across_ranks(&mut states, |state| state.resume_workers());
            if resume_res.is_err() {
                for state in &mut states {
                    state.poisoned = true;
                }
            }
            return Err(err);
        }

        let promote_res = run_across_ranks_collect(&mut states, |state| {
            state.promote_budget_bytes(budget_bytes_per_rank)
        });
        let any_poisoned = states.iter().any(|s| s.poisoned);
        if any_poisoned {
            for state in &mut states {
                state.poisoned = true;
            }
            return Err(finalize_multi_rank_transition_error(
                "progressive promotion",
                promote_res.err(),
                true,
            ));
        }

        let resume_res = run_across_ranks(&mut states, |state| state.resume_workers());
        match (promote_res, resume_res) {
            (Ok(outcomes), Ok(())) => {
                let mut promoted_chunks = 0usize;
                let mut promoted_bytes = 0u64;
                let mut remaining_chunks = 0usize;
                let mut remaining_bytes = 0u64;
                for o in outcomes {
                    promoted_chunks = promoted_chunks.saturating_add(o.promoted_chunks);
                    promoted_bytes = promoted_bytes.saturating_add(o.promoted_bytes);
                    remaining_chunks = remaining_chunks.saturating_add(o.remaining_chunks);
                    remaining_bytes = remaining_bytes.saturating_add(o.remaining_bytes);
                }
                if remaining_chunks == 0 {
                    for state in &mut states {
                        state.progressive_chunks.chunks.clear();
                    }
                }
                Ok(PromotionStepOutcome {
                    promoted_chunks,
                    promoted_bytes,
                    remaining_chunks,
                    remaining_bytes,
                    complete: remaining_chunks == 0,
                })
            }
            (Ok(_), Err(resume_err)) => {
                for state in &mut states {
                    state.poisoned = true;
                }
                Err(invalid(format!(
                    "progressive VMM promotion succeeded but worker resume failed: {resume_err}"
                )))
            }
            (Err(err), resume_result) => {
                let (final_err, poison) =
                    finalize_backup_rollback("progressive promotion", err, resume_result);
                if poison {
                    for state in &mut states {
                        state.poisoned = true;
                    }
                }
                Err(final_err)
            }
        }
    }

    fn sleep_impl(
        &self,
        level: SleepLevel,
        host_vmm_chunk_bytes: Option<usize>,
    ) -> Result<SleepOutcome> {
        let _guard = self.transition.lock().unwrap_or_else(|e| e.into_inner());
        let ranks = self.upgrade_ranks()?;
        let mut states = Vec::with_capacity(ranks.len());
        for rank in &ranks {
            states.push(rank.lock().unwrap_or_else(|e| e.into_inner()));
        }
        // Phase 0: Validate every rank before pausing any worker or mutating any mapping.
        let requested_backing = if host_vmm_chunk_bytes.is_some() {
            Level1Backing::HostVmm
        } else {
            Level1Backing::HostRam
        };
        let all_sleeping_level = states.iter().all(|s| s.sleeping_level == Some(level));
        let any_mismatched_l1_backing = states
            .iter()
            .any(|s| s.sleeping_level1_backing != Some(requested_backing));
        validate_host_vmm_sleep_preconditions(
            states.iter().any(|s| s.multi_host),
            all_sleeping_level,
            any_mismatched_l1_backing,
            level,
            host_vmm_chunk_bytes.is_some(),
        )?;
        for state in &states {
            state.validate_sleepable(level)?;
        }
        if all_sleeping_level {
            let reclaimed_bytes = states
                .iter()
                .fold(0u64, |acc, s| acc.saturating_add(s.reclaimed_bytes))
                .saturating_add(self.codec_reclaimed_bytes.load(Ordering::Acquire));
            let kept_mapped_bytes = states
                .iter()
                .fold(0u64, |acc, s| acc.saturating_add(s.kept_mapped_bytes));
            let host_backup_bytes = states
                .iter()
                .fold(0u64, |acc, s| acc.saturating_add(s.host_backup_bytes));
            return Ok(SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes,
                kept_mapped_bytes,
                host_backup_bytes,
            });
        }
        // Fail closed when Host-VMM backing was explicitly requested but any rank lacks support.
        let use_host_vmm_chunk_bytes = if let Some(chunk_bytes) = host_vmm_chunk_bytes
            && level == SleepLevel::Level1
        {
            probe_all_ranks_host_vmm(&mut states)?;
            Some(chunk_bytes)
        } else {
            None
        };
        if use_host_vmm_chunk_bytes.is_some() {
            validate_ranks_host_headroom(
                states.iter().map(|s| {
                    (
                        s.sleeping_level,
                        host_vmm_backup_plan_bytes(
                            s.level1_backup_bytes(),
                            s.progressive_chunks.host_bytes(),
                        ),
                    )
                }),
                level,
                super::memory::host_ram_bytes(),
            )?;
        } else {
            validate_host_headroom_for_ranks(&states, level)?;
        }
        // Level-1 -> Level-2 downgrade while already sleeping: run preparation and commit on scoped
        // rank threads so the caller thread-local CUDA context is never clobbered in same-process TP,
        // and prepare across every rank before committing any rank so a host OOM leaves L1 intact.
        if level == SleepLevel::Level2
            && states
                .iter()
                .all(|s| s.sleeping_level == Some(SleepLevel::Level1))
        {
            let prep_res =
                run_across_ranks_collect(&mut states, RankVmmState::prepare_downgrade_to_level2);
            if states.iter().any(|s| s.poisoned) {
                for state in &mut states {
                    state.poisoned = true;
                }
                return Err(finalize_multi_rank_transition_error(
                    "level-1 -> level-2 downgrade preparation",
                    prep_res.err(),
                    true,
                ));
            }
            let prepared = prep_res?;
            let outcomes = {
                let mut rank_refs: Vec<&mut RankVmmState> =
                    states.iter_mut().map(|guard| &mut **guard).collect();
                let mut payloads: Vec<Option<Vec<TuningBackupEntry>>> =
                    prepared.into_iter().map(Some).collect();
                run_payloads_across_ranks_with(
                    &mut rank_refs,
                    &mut payloads,
                    "flare-vmm-l2-commit",
                    |state, extracted| Ok(state.commit_downgrade_to_level2(extracted)),
                    |_rank_idx, name, scope, f| {
                        std::thread::Builder::new().name(name).spawn_scoped(scope, f)
                    },
                )
            };
            let outcomes = match outcomes {
                Ok(outcomes) => outcomes,
                Err(err) => {
                    for state in &mut states {
                        state.poisoned = true;
                    }
                    return Err(err);
                }
            };
            let mut reclaimed_bytes = self.codec_reclaimed_bytes.load(Ordering::Acquire);
            let mut kept_mapped_bytes = 0u64;
            for outcome in outcomes {
                reclaimed_bytes = reclaimed_bytes.saturating_add(outcome.reclaimed_bytes);
                kept_mapped_bytes = kept_mapped_bytes.saturating_add(outcome.kept_mapped_bytes);
            }
            return Ok(SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes,
                kept_mapped_bytes,
                host_backup_bytes: 0,
            });
        }
        if states.iter().any(|s| s.sleeping_level.is_some()) {
            for state in &mut states {
                state.poisoned = true;
            }
            return Err(invalid(
                "VMM sleep ranks have inconsistent sleep states before entering sleep",
            ));
        }
        // Phase 1 barrier: pause background workers and synchronize every rank BEFORE any unmap.
        if let Err(err) = run_across_ranks(&mut states, |state| {
            state.pause_workers()?;
            state.sync_context()
        }) {
            for state in &mut states {
                state.poisoned = true;
            }
            return Err(err);
        }
        // Phase 2: copy host backups before unmapping any rank so host OOM rolls back cleanly.
        let prefault_workers = backup_prefault_worker_budget(states.len());
        if let Err(err) = run_across_ranks(&mut states, |state| match use_host_vmm_chunk_bytes {
            Some(chunk_bytes) => state.backup_before_unmap_host_vmm(chunk_bytes),
            None => state.backup_before_unmap(level, prefault_workers),
        }) {
            for state in &mut states {
                state.discard_pre_unmap_backups();
            }
            let any_poisoned = states.iter().any(|s| s.poisoned);
            if any_poisoned {
                for state in &mut states {
                    state.poisoned = true;
                }
                return Err(finalize_multi_rank_transition_error(
                    "sleep backup",
                    Some(err),
                    true,
                ));
            }
            let resume_result = run_across_ranks(&mut states, |state| state.resume_workers());
            let (final_err, poison) =
                finalize_backup_rollback("sleep backup", err, resume_result);
            if poison {
                for state in &mut states {
                    state.poisoned = true;
                }
            }
            return Err(final_err);
        }
        // Phase 3: unmap unpinned VMM physical backing across all ranks.
        let level1_backing = (level == SleepLevel::Level1).then_some(
            if use_host_vmm_chunk_bytes.is_some() {
                Level1Backing::HostVmm
            } else {
                Level1Backing::HostRam
            },
        );
        let outcomes = match run_across_ranks_collect(&mut states, |state| {
            state.unmap_vmm(level, level1_backing)
        }) {
            Ok(outcomes) => outcomes,
            Err(err) => {
                for state in &mut states {
                    state.poisoned = true;
                }
                return Err(err);
            }
        };
        // Phase 4: release non-VMM GPU KV codec device scratch AFTER persistent workers are paused
        // and VMM physical backing has been unmapped, so synchronous `cuMemFree_v2` can never
        // deadlock against a resident persistent worker and sleep rejections never need codec
        // rollback. Any failure here fails closed by poisoning every rank.
        let codec_freed_bytes = if let Some(codecs) = &self.codecs {
            match run_on_scoped_thread(|| codecs.release_device_buffers()) {
                Ok(bytes) => bytes,
                Err(err) => {
                    for state in &mut states {
                        state.poisoned = true;
                    }
                    return Err(match err {
                        Error::Execution(_) => err,
                        other => Error::execution(
                            ExecutionError::Worker,
                            format!(
                                "failed to release GPU KV codec buffers after VMM unmap: {other}"
                            ),
                        ),
                    });
                }
            }
        } else {
            0
        };
        self.codec_reclaimed_bytes
            .store(codec_freed_bytes, Ordering::Release);
        let mut reclaimed_bytes = codec_freed_bytes;
        let mut kept_mapped_bytes = 0u64;
        let mut host_backup_bytes = 0u64;
        for outcome in outcomes {
            reclaimed_bytes = reclaimed_bytes.saturating_add(outcome.reclaimed_bytes);
            kept_mapped_bytes = kept_mapped_bytes.saturating_add(outcome.kept_mapped_bytes);
            host_backup_bytes = host_backup_bytes.saturating_add(outcome.host_backup_bytes);
        }
        Ok(SleepOutcome {
            level: level.as_u8(),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
        })
    }

    fn wake_impl(&self, mode: WakeMode) -> Result<WakeOutcome> {
        let _guard = self.transition.lock().unwrap_or_else(|e| e.into_inner());
        let ranks = self.upgrade_ranks()?;
        let mut states = Vec::with_capacity(ranks.len());
        for rank in &ranks {
            states.push(rank.lock().unwrap_or_else(|e| e.into_inner()));
        }
        if states.iter().any(|s| s.poisoned) {
            return Err(invalid(
                "VMM sleep state is poisoned after an incomplete unmap or wake rollback",
            ));
        }
        if states.iter().all(|s| s.sleeping_level.is_none()) {
            return Ok(WakeOutcome { restored_bytes: 0 });
        }
        // Progressive Host-VMM wake requires single-host level-1 sleep and CUDA Host-VMM support.
        let effective_mode = if let WakeMode::ProgressiveHostVmm {
            upgrade_chunk_bytes,
        } = mode
        {
            let any_multi_host = states.iter().any(|s| s.multi_host);
            let all_sleeping_l1 = states
                .iter()
                .all(|s| s.sleeping_level == Some(SleepLevel::Level1));
            validate_progressive_wake_preconditions(any_multi_host, all_sleeping_l1, true)?;
            let probes =
                run_across_ranks_collect(&mut states, |state| state.probe_host_vmm_support())?;
            validate_progressive_wake_preconditions(
                any_multi_host,
                all_sleeping_l1,
                probes.iter().all(Option::is_some),
            )?;
            // Classic-to-progressive upgrade allocates Host-VMM chunks only for aligned
            // classic backups while retaining the original Vec<u8> backups until commit;
            // preflight the exact incremental Host-VMM peak across ranks.
            let mut upgrade_bytes = 0u64;
            for (s, probe) in states.iter().zip(probes.iter()) {
                if s.host_vmm_backups.is_empty() && !s.host_backups.is_empty() {
                    let (_, alignment) = probe.expect("checked all probes are Some");
                    let (specs, _) = plan_progressive_chunks(
                        &s.fixed_allocations,
                        alignment,
                        upgrade_chunk_bytes,
                    )?;
                    for spec in specs {
                        if slice_from_backups(&s.host_backups, spec.address, spec.nbytes)
                            .is_some()
                        {
                            upgrade_bytes = upgrade_bytes.saturating_add(spec.nbytes as u64);
                        }
                    }
                }
            }
            if upgrade_bytes > 0 {
                validate_ranks_host_headroom(
                    [(None, upgrade_bytes)],
                    SleepLevel::Level1,
                    super::memory::host_ram_bytes(),
                )?;
            }
            mode
        } else {
            WakeMode::Blocking
        };

        // Phase 0.5: reallocate non-VMM GPU KV codec scratch and re-upload plan tables BEFORE
        // remapping VMM slabs or restarting persistent workers, so synchronous allocations/copies
        // run while persistent workers are paused and codec OOM leaves VMM and backups untouched.
        let codec_restored_bytes = if let Some(codecs) = &self.codecs {
            match run_on_scoped_thread(|| codecs.reallocate_device_buffers()) {
                Ok(bytes) => bytes,
                Err(err) => {
                    if !matches!(err, Error::Admission(_)) {
                        for state in &mut states {
                            state.poisoned = true;
                        }
                    }
                    return Err(err);
                }
            }
        } else {
            0
        };
        // Phase 1a: allocate any cross-rank shared physical host-VMM chunks once on rank 0 on a
        // scoped thread (never clobbering the caller serving thread's CUDA context) so every
        // local rank maps the identical physical host handles during wake.
        let mut shared_host_handles: HashMap<usize, u64> = HashMap::new();
        let needs_shared_host_wake = states.first().is_some_and(|rank0| {
            rank0
                .shared_cache
                .as_ref()
                .is_some_and(|shared| shared.chunks.iter().any(|c| c.shared_host_group.is_some()))
        });
        if needs_shared_host_wake {
            let create_res: Result<HashMap<usize, u64>> = {
                let rank0 = &states[0];
                let shared = rank0.shared_cache.as_ref().unwrap();
                let driver = Arc::clone(&rank0.driver);
                let context_addr = rank0.context as usize;
                let device = rank0.device;
                run_on_scoped_thread(|| {
                    let device_props = AllocationProperties {
                        kind: 1,
                        handles: 0,
                        location: Location { kind: 1, device },
                        windows: null_mut(),
                        flags: [0; 8],
                    };
                    let mut created: HashMap<usize, u64> = HashMap::new();
                    let res = (|| -> Result<()> {
                        unsafe {
                            driver.check("cuCtxSetCurrent", (driver.context_set)(context_addr as Handle))?;
                        }
                        for chunk in &shared.chunks {
                            let Some(group_id) = chunk.shared_host_group else {
                                continue;
                            };
                            if created.contains_key(&group_id) {
                                continue;
                            }
                            let chunk_props = shared_cache_chunk_properties(
                                chunk.tier,
                                &device_props,
                                shared.host_location,
                            )?;
                            let mut handle = 0u64;
                            unsafe {
                                driver.check(
                                    "cuMemCreate(wake_shared_host_kv)",
                                    (driver.physical_create)(
                                        &mut handle,
                                        chunk.bytes as usize,
                                        &chunk_props,
                                        0,
                                    ),
                                )?;
                            }
                            created.insert(group_id, handle);
                        }
                        Ok(())
                    })();
                    if let Err(err) = res {
                        let mut release_failed = None;
                        for (_, handle) in created.drain() {
                            let rc = unsafe { (driver.physical_release)(handle) };
                            if let Err(rel_err) = driver.check("cuMemRelease(shared_host_kv)", rc) {
                                release_failed.get_or_insert(rel_err);
                            }
                        }
                        if let Some(rel_err) = release_failed {
                            return Err(invalid(format!(
                                "shared host KV wake allocation failed ({err}) and failed to release temporary host handle ({rel_err})"
                            )));
                        }
                        return Err(err);
                    }
                    Ok(created)
                })
            };
            match create_res {
                Ok(handles) => shared_host_handles = handles,
                Err(err) => {
                    let codec_rollback_ok = match &self.codecs {
                        Some(codecs) => {
                            run_on_scoped_thread(|| codecs.release_device_buffers()).is_ok()
                        }
                        None => true,
                    };
                    if !codec_rollback_ok {
                        for state in &mut states {
                            state.poisoned = true;
                        }
                        return Err(invalid(format!(
                            "shared host KV wake failed ({err}) and GPU KV codec rollback could not restore sleeping state"
                        )));
                    }
                    let err = if is_cuda_oom(&err) {
                        Error::admission(
                            AdmissionError::Capacity,
                            format!("insufficient host memory to wake shared KV cache: {err}"),
                        )
                    } else {
                        for state in &mut states {
                            state.poisoned = true;
                        }
                        err
                    };
                    return Err(err);
                }
            }
        }
        // Phase 1b: stage VMM physical backing, multi-VA aliases, P2P grants, and weight restore
        // across every rank on fallible scoped threads. Keep backups and `sleeping_level` intact
        // until every rank succeeds so a CUDA OOM or thread-spawn failure on any rank rolls back
        // all already-started ranks cleanly.
        let shared_ref = &shared_host_handles;
        let staged_results: Vec<Result<(WakeOutcome, StagedWake)>> = {
            let mut rank_refs: Vec<&mut RankVmmState> =
                states.iter_mut().map(|guard| &mut **guard).collect();
            run_indexed_across_ranks(
                &mut rank_refs,
                "flare-vmm-wake",
                |state| state.wake_remap_and_restore_staged_with_mode(shared_ref, effective_mode),
                |rank_idx, name, scope, f| {
                    let _ = rank_idx;
                    std::thread::Builder::new().name(name).spawn_scoped(scope, f)
                },
            )
        };
        let mut release_err: Option<Error> = None;
        if !shared_host_handles.is_empty()
            && let Some(rank0) = states.first()
        {
            let driver = Arc::clone(&rank0.driver);
            let context_addr = rank0.context as usize;
            let handles_to_release: Vec<u64> = shared_host_handles.drain().map(|(_, h)| h).collect();
            let release_handles = |driver: &Driver, context_addr: usize, handles: &[u64]| -> Result<()> {
                unsafe {
                    driver.check(
                        "cuCtxSetCurrent(shared_host_kv_release)",
                        (driver.context_set)(context_addr as Handle),
                    )?;
                    let mut first_rel_err: Option<Error> = None;
                    for &handle in handles {
                        let rc = (driver.physical_release)(handle);
                        if let Err(err) = driver.check("cuMemRelease(shared_host_kv)", rc) {
                            first_rel_err.get_or_insert(err);
                        }
                    }
                    if let Some(err) = first_rel_err {
                        return Err(err);
                    }
                }
                Ok(())
            };
            let res = std::thread::scope(|scope| {
                let driver_ref = &driver;
                let handles_ref = &handles_to_release;
                match std::thread::Builder::new()
                    .name("flare-vmm-helper".into())
                    .spawn_scoped(scope, move || {
                        release_handles(driver_ref, context_addr, handles_ref)
                    }) {
                    Ok(handle) => handle.join().unwrap_or_else(|_| {
                        Err(Error::execution(
                            ExecutionError::Worker,
                            "VMM sleep/wake helper thread panicked",
                        ))
                    }),
                    Err(spawn_err) => {
                        // Fall back to releasing raw VMM handles directly so a thread-spawn
                        // failure never leaks physical allocations until process exit.
                        for &handle in handles_ref {
                            unsafe {
                                let _ = (driver_ref.physical_release)(handle);
                            }
                        }
                        Err(Error::execution(
                            ExecutionError::Worker,
                            format!(
                                "failed to spawn VMM sleep/wake helper thread to release shared host KV handles: {spawn_err}"
                            ),
                        ))
                    }
                }
            });
            if let Err(err) = res {
                release_err = Some(err);
            }
        }
        let mut first_admission_err: Option<Error> = None;
        let mut first_non_retryable_err: Option<Error> = None;
        let mut first_poisoned_rank_err: Option<Error> = None;
        let mut first_undrained_rank_err: Option<Error> = None;
        let mut restored_bytes = 0u64;
        let mut staged_per_rank: Vec<Option<StagedWake>> = Vec::with_capacity(states.len());
        for (rank_idx, res) in staged_results.into_iter().enumerate() {
            match res {
                Ok((outcome, staged)) => {
                    restored_bytes = restored_bytes.saturating_add(outcome.restored_bytes);
                    staged_per_rank.push(Some(staged));
                }
                Err(err) => {
                    staged_per_rank.push(None);
                    if states[rank_idx].undrained_wake_work {
                        first_undrained_rank_err.get_or_insert(err);
                    } else if states[rank_idx].poisoned {
                        first_poisoned_rank_err.get_or_insert(err);
                    } else if matches!(err, Error::Admission(_)) {
                        first_admission_err.get_or_insert(err);
                    } else {
                        first_non_retryable_err.get_or_insert(err);
                    }
                }
            }
        }
        // Unrecoverable rollback/drain errors outrank ordinary rank errors, and any rank's
        // non-retryable error outranks a shared handle release or retryable admission error.
        if let Some(err) = release_err {
            first_non_retryable_err.get_or_insert(err);
        }
        let first_err = first_undrained_rank_err
            .or(first_poisoned_rank_err)
            .or(first_non_retryable_err)
            .or(first_admission_err);
        if let Some(err) = first_err {
            let any_undrained = states.iter().any(|s| s.undrained_wake_work);
            if any_undrained {
                self.undrained_work.store(true, Ordering::Release);
                for state in &mut states {
                    state.poisoned = true;
                    state.undrained_wake_work = true;
                }
                return Err(err);
            }
            // Roll back any rank that succeeded in Phase 1 and release reallocated GPU codec
            // scratch while persistent workers remain paused, so the entire model remains cleanly
            // sleeping with all host/tuning backups preserved for a retry.
            let rollback_result = {
                let mut rank_refs: Vec<&mut RankVmmState> =
                    states.iter_mut().map(|guard| &mut **guard).collect();
                let res = rollback_staged_ranks_with(
                    &mut rank_refs,
                    &mut staged_per_rank,
                    "flare-vmm-wake-rollback",
                    |state, staged| {
                        staged.rollback(&state.driver, state.context, &mut state.active_mappings)
                    },
                    |_rank_idx, name, scope, f| {
                        std::thread::Builder::new().name(name).spawn_scoped(scope, f)
                    },
                );
                // If thread spawning failed for any rank, release its unconsumed Host-VMM
                // physical handles directly so they never leak until process exit.
                for (state, remaining) in rank_refs.iter().zip(staged_per_rank.iter_mut()) {
                    if let Some(staged) = remaining.as_mut() {
                        state.release_raw_host_vmm_handles(&mut staged.created_host_vmm);
                    }
                }
                res
            };
            let codec_rollback_result = match &self.codecs {
                Some(codecs) => run_on_scoped_thread(|| codecs.release_device_buffers().map(|_| ())),
                None => Ok(()),
            };
            if let Err(rollback_err) = rollback_result.and(codec_rollback_result) {
                for state in &mut states {
                    state.poisoned = true;
                }
                return Err(Error::execution(
                    ExecutionError::Worker,
                    format!(
                        "wake failed ({err}) and partial rollback could not restore sleeping state across all ranks and GPU KV codecs ({rollback_err}); instance is poisoned and requires restart"
                    ),
                ));
            }
            if states.iter().any(|s| s.poisoned) {
                for state in &mut states {
                    state.poisoned = true;
                }
                return Err(finalize_multi_rank_transition_error("wake", Some(err), true));
            }
            if !matches!(err, Error::Admission(_)) {
                for state in &mut states {
                    state.poisoned = true;
                }
            }
            return Err(err);
        }
        // Phase 2: reset and restart async-transfer workers, replay startup tuning graphs to
        // rebuild pool directories, and start persistent workers once every rank mappings and
        // peer grants are live.
        if let Err(err) = run_across_ranks(&mut states, |state| state.wake_workers_and_tuning()) {
            // Release any newly created temporary host-VMM creation handles on scoped rank threads
            // without unmapping live VAs that workers/tuning graphs may still be touching.
            let mut host_vmm_per_rank: Vec<Option<Vec<HostVmmBackupChunk>>> = staged_per_rank
                .into_iter()
                .map(|staged| {
                    staged.and_then(|st| {
                        (!st.created_host_vmm.is_empty()).then_some(st.created_host_vmm)
                    })
                })
                .collect();
            {
                let mut rank_refs: Vec<&mut RankVmmState> =
                    states.iter_mut().map(|guard| &mut **guard).collect();
                let _ = rollback_staged_ranks_with(
                    &mut rank_refs,
                    &mut host_vmm_per_rank,
                    "flare-vmm-wake-cleanup",
                    |state, mut created_host_vmm| {
                        state.release_created_host_vmm_handles(&mut created_host_vmm);
                        Ok(())
                    },
                    |_rank_idx, name, scope, f| {
                        std::thread::Builder::new().name(name).spawn_scoped(scope, f)
                    },
                );
                // Fall back to releasing raw physical handles directly for any rank whose
                // cleanup thread failed to spawn.
                for (state, remaining) in rank_refs.iter().zip(host_vmm_per_rank.iter_mut()) {
                    if let Some(chunks) = remaining.as_mut() {
                        state.release_raw_host_vmm_handles(chunks);
                    }
                }
            }
            self.poison_failed_transition(&mut states);
            return Err(err);
        }
        // Phase 3: commit wake across all ranks on scoped threads so caller-thread CUDA context
        // is never clobbered when releasing blocking-wake Host-VMM handles or staging VA.
        let mut commit_payloads: Vec<Option<StagedWake>> = staged_per_rank
            .into_iter()
            .map(|staged| Some(staged.unwrap_or_else(StagedWake::empty)))
            .collect();
        let commit_res = {
            let mut rank_refs: Vec<&mut RankVmmState> =
                states.iter_mut().map(|guard| &mut **guard).collect();
            run_payloads_across_ranks_with(
                &mut rank_refs,
                &mut commit_payloads,
                "flare-vmm-wake-commit",
                |state, staged| {
                    state.commit_wake_with_staged(staged);
                    Ok(())
                },
                |_rank_idx, name, scope, f| {
                    std::thread::Builder::new().name(name).spawn_scoped(scope, f)
                },
            )
        };
        if let Err(err) = commit_res {
            for (state, remaining) in states.iter_mut().zip(commit_payloads.iter_mut()) {
                if let Some(staged) = remaining.as_mut() {
                    state.release_raw_host_vmm_handles(&mut staged.created_host_vmm);
                }
                state.poisoned = true;
            }
            return Err(err);
        }
        self.codec_reclaimed_bytes.store(0, Ordering::Release);
        Ok(WakeOutcome {
            restored_bytes: restored_bytes.saturating_add(codec_restored_bytes),
        })
    }
}

impl SleepController for ModelSleepController {
    fn validate(&self, level: SleepLevel) -> Result<()> {
        self.validate_with_backing(level, None)
    }

    fn validate_with_backing(
        &self,
        level: SleepLevel,
        host_vmm_chunk_bytes: Option<usize>,
    ) -> Result<()> {
        if let Some(chunk_bytes) = host_vmm_chunk_bytes {
            validate_host_vmm_sleep_request(level, chunk_bytes)?;
        }
        let _guard = self.transition.lock().unwrap_or_else(|e| e.into_inner());
        let ranks = self.upgrade_ranks()?;
        let mut states = Vec::with_capacity(ranks.len());
        for rank in &ranks {
            states.push(rank.lock().unwrap_or_else(|e| e.into_inner()));
        }
        let requested_backing = if host_vmm_chunk_bytes.is_some() {
            Level1Backing::HostVmm
        } else {
            Level1Backing::HostRam
        };
        let all_sleeping_level = states.iter().all(|s| s.sleeping_level == Some(level));
        let any_mismatched_l1_backing = states
            .iter()
            .any(|s| s.sleeping_level1_backing != Some(requested_backing));
        validate_host_vmm_sleep_preconditions(
            states.iter().any(|s| s.multi_host),
            all_sleeping_level,
            any_mismatched_l1_backing,
            level,
            host_vmm_chunk_bytes.is_some(),
        )?;
        for state in &states {
            state.validate_sleepable(level)?;
        }
        if host_vmm_chunk_bytes.is_some() && level == SleepLevel::Level1 {
            if !all_sleeping_level {
                probe_all_ranks_host_vmm(&mut states)?;
            }
            validate_ranks_host_headroom(
                states.iter().map(|s| {
                    (
                        s.sleeping_level,
                        host_vmm_backup_plan_bytes(
                            s.level1_backup_bytes(),
                            s.progressive_chunks.host_bytes(),
                        ),
                    )
                }),
                level,
                super::memory::host_ram_bytes(),
            )?;
        } else {
            validate_host_headroom_for_ranks(&states, level)?;
        }
        Ok(())
    }

    fn default_sleep_level(&self) -> SleepLevel {
        let Ok(ranks) = self.upgrade_ranks() else {
            return SleepLevel::Level1;
        };
        let integrated = ranks
            .iter()
            .any(|rank| rank.lock().unwrap_or_else(|e| e.into_inner()).integrated);
        SleepLevel::for_memory_topology(integrated)
    }

    fn status(&self) -> SleepStatus {
        let Ok(ranks) = self.upgrade_ranks() else {
            return SleepStatus::default();
        };
        let mut status = aggregate_rank_sleep_status(ranks.iter().map(|rank| {
            let state = rank.lock().unwrap_or_else(|e| e.into_inner());
            (
                state.sleeping_level,
                state.reclaimed_bytes,
                state.kept_mapped_bytes,
                state.host_backup_bytes,
            )
        }));
        if status.is_sleeping {
            status.reclaimed_bytes = status
                .reclaimed_bytes
                .saturating_add(self.codec_reclaimed_bytes.load(Ordering::Acquire));
        }
        status
    }

    fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
        self.sleep_impl(level, None)
    }

    fn wake(&self) -> Result<WakeOutcome> {
        self.wake_impl(WakeMode::Blocking)
    }

    fn sleep_with_host_vmm(
        &self,
        level: SleepLevel,
        chunk_bytes: usize,
    ) -> Result<SleepOutcome> {
        validate_host_vmm_sleep_request(level, chunk_bytes)?;
        self.sleep_impl(level, Some(chunk_bytes))
    }

    fn wake_with_mode(&self, mode: WakeMode) -> Result<WakeOutcome> {
        if let WakeMode::ProgressiveHostVmm { upgrade_chunk_bytes } = mode {
            validate_progressive_chunk_bytes("upgrade_chunk_bytes", upgrade_chunk_bytes)?;
        }
        self.wake_impl(mode)
    }

    fn progressive_status(&self) -> ProgressivePromotionStatus {
        self.progressive_status_impl()
    }

    fn promote_budget_bytes(&self, budget_bytes_per_rank: usize) -> Result<PromotionStepOutcome> {
        self.promote_budget_bytes_impl(budget_bytes_per_rank)
    }

    fn defers_wake_tuning(&self) -> bool {
        let Ok(ranks) = self.upgrade_ranks() else {
            return false;
        };
        ranks.iter().any(|rank| {
            let state = rank.lock().unwrap_or_else(|e| e.into_inner());
            state.multi_host && !state.async_transfers.is_empty()
        })
    }

    fn has_undrained_work(&self) -> bool {
        if self.undrained_work.load(Ordering::Acquire) {
            return true;
        }
        let Ok(ranks) = self.upgrade_ranks() else {
            return false;
        };
        ranks.iter().any(|rank| {
            rank.lock()
                .unwrap_or_else(|e| e.into_inner())
                .has_undrained_wake_work()
        })
    }

    fn cache_capacity_geometry(&self) -> Option<CacheCapacityVmmGeometry> {
        let ranks = self.upgrade_ranks().ok()?;
        let mut states = Vec::with_capacity(ranks.len());
        let mut granule_pages = 1u32;
        let mut total_page_bytes = 0u64;
        let mut total_max_bytes = 0u64;
        let mut total_active_bytes = 0u64;
        for rank in &ranks {
            let state = rank.lock().unwrap_or_else(|e| e.into_inner());
            if state.poisoned || state.integrated {
                return None;
            }
            let plan = state.balloon_plan.as_ref()?;
            granule_pages = granule_pages.max(plan.granule_pages);
            total_page_bytes = total_page_bytes.saturating_add(plan.page_bytes);
            total_max_bytes = total_max_bytes.saturating_add(plan.max_device_bytes);
            total_active_bytes =
                total_active_bytes.saturating_add(plan.mapped_bytes(&state.unmapped_balloon_chunks));
            states.push(state);
        }
        let floor =
            resolve_balloon_target(states.iter().filter_map(|s| s.balloon_plan.as_ref()), 0)?;
        Some(CacheCapacityVmmGeometry {
            max_device_pages: floor.max_pages,
            resizable_device_end: floor.balloonable_end,
            active_device_pages: floor.current_pages,
            page_bytes: total_page_bytes,
            granule_pages,
            min_device_pages: floor.aligned,
            max_device_bytes: total_max_bytes,
            active_device_bytes: total_active_bytes,
        })
    }

    fn align_cache_capacity_pages(&self, target_device_pages: u32) -> Result<u32> {
        let ranks = self.upgrade_ranks()?;
        let states: Vec<_> = ranks
            .iter()
            .map(|r| r.lock().unwrap_or_else(|e| e.into_inner()))
            .collect();
        Ok(balloon_target(&states, target_device_pages)?.aligned)
    }

    fn align_cache_capacity_bytes(&self, target_device_bytes: u64) -> Result<u32> {
        let ranks = self.upgrade_ranks()?;
        let states: Vec<_> = ranks
            .iter()
            .map(|r| r.lock().unwrap_or_else(|e| e.into_inner()))
            .collect();
        Ok(balloon_target_bytes(&states, target_device_bytes)?.aligned)
    }

    fn cache_capacity_bytes_at_pages(&self, target_device_pages: u32) -> Result<u64> {
        let ranks = self.upgrade_ranks()?;
        let states: Vec<_> = ranks
            .iter()
            .map(|r| r.lock().unwrap_or_else(|e| e.into_inner()))
            .collect();
        let resolved = balloon_target(&states, target_device_pages)?;
        Ok(mapped_bytes_at_hole(
            states.iter().filter_map(|s| s.balloon_plan.as_ref()),
            resolved.aligned_hole,
            resolved.balloonable_end,
        ))
    }

    fn resize_device_kv(&self, target_device_pages: u32) -> Result<CacheResizeVmmOutcome> {
        let _guard = self.transition.lock().unwrap_or_else(|e| e.into_inner());
        let ranks = self.upgrade_ranks()?;
        let mut states: Vec<_> = ranks
            .iter()
            .map(|r| r.lock().unwrap_or_else(|e| e.into_inner()))
            .collect();
        let ResolvedBalloonTarget {
            current_pages,
            balloonable_end,
            aligned_hole,
            aligned,
            ..
        } = balloon_target(&states, target_device_pages)?;
        let mut reclaimed_bytes = 0u64;
        let mut restored_bytes = 0u64;
        if aligned != current_pages {
            // Pause persistent GPU workers and async-transfer channels before synchronizing each
            // rank's context so `cuCtxSynchronize` can never deadlock on a spinning persistent
            // worker kernel and no GPU engine touches VMM PTEs during unmap/remap.
            if let Err(err) = run_across_ranks(&mut states, |state| {
                state.pause_workers()?;
                state.sync_context()
            }) {
                for state in &mut states {
                    state.poisoned = true;
                }
                return Err(err);
            }
        }
        if aligned < current_pages {
            // Shrink across all local ranks on scoped threads so the serving thread's CUDA
            // context is never clobbered.
            match run_across_ranks_collect(&mut states, |state| {
                state.balloon_shrink_rank(aligned, aligned_hole, balloonable_end)
            }) {
                Ok(bytes_per_rank) => {
                    for bytes in bytes_per_rank {
                        reclaimed_bytes = reclaimed_bytes.saturating_add(bytes);
                    }
                }
                Err(err) => {
                    for state in &mut states {
                        state.poisoned = true;
                    }
                    return Err(err);
                }
            }
            if let Err(err) = run_across_ranks(&mut states, |state| state.resume_workers()) {
                for state in &mut states {
                    state.poisoned = true;
                }
                return Err(err);
            }
        } else if aligned > current_pages {
            // Grow across all local ranks on fallible scoped threads with atomic OOM rollback.
            let results: Vec<Result<(u64, Vec<(usize, String, u64, usize)>)>> = {
                let mut rank_refs: Vec<&mut RankVmmState> =
                    states.iter_mut().map(|guard| &mut **guard).collect();
                run_indexed_across_ranks(
                    &mut rank_refs,
                    "flare-vmm-balloon-grow",
                    |state| state.balloon_grow_rank_staged(aligned_hole),
                    |_rank_idx, name, scope, f| {
                        std::thread::Builder::new().name(name).spawn_scoped(scope, f)
                    },
                )
            };
            let (grown_bytes, staged_per_rank) = finalize_balloon_grow_results(
                &mut states,
                results,
                |state| state.undrained_wake_work,
                |state| state.poisoned,
                |states| self.poison_failed_transition(states),
                |states, mut staged_per_rank| {
                    let mut rank_refs: Vec<&mut RankVmmState> =
                        states.iter_mut().map(|guard| &mut **guard).collect();
                    rollback_staged_ranks_with(
                        &mut rank_refs,
                        &mut staged_per_rank,
                        "flare-vmm-balloon-rollback",
                        |state, staged| state.rollback_balloon_grow(&staged),
                        |_rank_idx, name, scope, f| {
                            std::thread::Builder::new().name(name).spawn_scoped(scope, f)
                        },
                    )
                },
                |states| run_across_ranks(states, |state| state.resume_workers()),
            )?;
            restored_bytes = restored_bytes.saturating_add(grown_bytes);
            for (state, staged) in states.iter_mut().zip(staged_per_rank.iter()) {
                if let Some(staged) = staged.as_deref() {
                    state.commit_balloon_grow_staged(aligned, staged);
                }
            }
            if let Err(err) = run_across_ranks(&mut states, |state| state.resume_workers()) {
                for state in &mut states {
                    state.poisoned = true;
                }
                return Err(err);
            }
        }
        let active_device_bytes: u64 = states
            .iter()
            .filter_map(|s| {
                s.balloon_plan
                    .as_ref()
                    .map(|p| p.mapped_bytes(&s.unmapped_balloon_chunks))
            })
            .sum();
        Ok(CacheResizeVmmOutcome {
            active_device_pages: aligned,
            active_device_bytes,
            reclaimed_bytes,
            restored_bytes,
        })
    }
}

/// Cross-rank balloon transition target resolved from every local rank's `BalloonPlan`.
struct ResolvedBalloonTarget {
    max_pages: u32,
    /// Smallest active device page count across ranks.
    current_pages: u32,
    /// Exclusive upper page bound of the band every rank can unmap.
    balloonable_end: u32,
    /// Hole start that splits no balloonable chunk on any rank.
    aligned_hole: u32,
    /// Active device pages after the transition: `aligned_hole` plus the permanently mapped pages
    /// in `[balloonable_end, max_device_pages)`.
    aligned: u32,
}

/// Validates that every local rank can execute a live KV capacity transition and returns
/// their aggregate maximum device KV bytes.
fn validate_balloon_states<S: std::ops::Deref<Target = RankVmmState>>(states: &[S]) -> Result<u64> {
    let mut total_max_bytes = 0u64;
    for state in states {
        if state.poisoned {
            return Err(invalid("VMM controller is poisoned"));
        }
        if state.integrated {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "live KV cache resizing requires discrete GPUs",
            ));
        }
        if state.sleeping_level.is_some() {
            return Err(Error::admission(
                AdmissionError::Conflict,
                "cannot resize the KV cache while the server is sleeping",
            ));
        }
        let Some(plan) = state.balloon_plan.as_ref() else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "model core has no device KV cache planes eligible for live resizing",
            ));
        };
        total_max_bytes = total_max_bytes.saturating_add(plan.max_device_bytes);
    }
    Ok(total_max_bytes)
}

struct CommonBalloonBand {
    max_pages: u32,
    current_pages: u32,
    balloonable_end: u32,
    floor: u32,
}

fn align_hole_across_plans<'a>(
    plans: impl Iterator<Item = &'a BalloonPlan> + Clone,
    balloonable_end: u32,
    mut start: u32,
) -> u32 {
    loop {
        let next = plans.clone().fold(start, |next, plan| {
            plan.align_hole_start(next, balloonable_end)
        });
        if next == start {
            return start;
        }
        start = next;
    }
}

fn resolve_common_balloon_band<'a>(
    plans: impl Iterator<Item = &'a BalloonPlan> + Clone,
) -> Option<CommonBalloonBand> {
    let mut current_pages = u32::MAX;
    let mut max_pages = u32::MAX;
    let mut balloonable_end = u32::MAX;
    let mut min_low_page = 0;
    for plan in plans.clone() {
        current_pages = current_pages.min(plan.active_device_pages);
        max_pages = max_pages.min(plan.max_device_pages);
        balloonable_end = balloonable_end.min(plan.balloonable_device_end);
        min_low_page = min_low_page.max(plan.min_low_page);
    }
    if max_pages == 0 || max_pages == u32::MAX {
        return None;
    }
    let balloonable_end = lower_balloon_end(
        balloonable_end.min(max_pages),
        plans.clone().flat_map(|plan| &plan.chunks),
    );
    let floor = align_hole_across_plans(plans.clone(), balloonable_end, min_low_page);
    if floor >= balloonable_end
        || !plans.clone().all(|plan| {
            plan.chunks
                .iter()
                .any(|c| floor <= c.first_page && c.end_page <= balloonable_end)
        })
    {
        return None;
    }
    Some(CommonBalloonBand {
        max_pages,
        current_pages: current_pages.min(max_pages),
        balloonable_end,
        floor,
    })
}

/// Validates that every rank can balloon and rounds `target_device_pages` up to the lowest
/// active device page count whose hole start splits no balloonable chunk on any rank.
fn balloon_target<S: std::ops::Deref<Target = RankVmmState>>(
    states: &[S],
    target_device_pages: u32,
) -> Result<ResolvedBalloonTarget> {
    let _ = validate_balloon_states(states)?;
    resolve_balloon_target(
        states.iter().filter_map(|s| s.balloon_plan.as_ref()),
        target_device_pages,
    )
    .ok_or_else(|| {
        Error::admission(
            AdmissionError::Invalid,
            "no device KV cache chunks can be unmapped across all local ranks",
        )
    })
}

fn balloon_target_bytes<S: std::ops::Deref<Target = RankVmmState>>(
    states: &[S],
    target_device_bytes: u64,
) -> Result<ResolvedBalloonTarget> {
    let total_max_bytes = validate_balloon_states(states)?;
    if target_device_bytes > total_max_bytes {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "target_kv_bytes ({target_device_bytes}) exceeds max device KV bytes ({total_max_bytes})"
            ),
        ));
    }
    resolve_balloon_target_bytes(
        states.iter().filter_map(|s| s.balloon_plan.as_ref()),
        target_device_bytes,
    )
    .ok_or_else(|| {
        Error::admission(
            AdmissionError::Invalid,
            "no device KV cache chunks can be unmapped across all local ranks",
        )
    })
}

/// Resolve the smallest common attainable chunk boundary across local ranks whose physical mapped
/// KV bytes is at least `target_device_bytes`.
fn resolve_balloon_target_bytes<'a>(
    plans: impl Iterator<Item = &'a BalloonPlan> + Clone,
    target_device_bytes: u64,
) -> Option<ResolvedBalloonTarget> {
    let band = resolve_common_balloon_band(plans.clone())?;
    let mut raw_edges = Vec::new();
    for plan in plans.clone() {
        for chunk in &plan.chunks {
            if chunk.end_page <= band.balloonable_end {
                if chunk.first_page > band.floor {
                    raw_edges.push(chunk.first_page);
                }
                if chunk.end_page > band.floor && chunk.end_page < band.balloonable_end {
                    raw_edges.push(chunk.end_page);
                }
            }
        }
    }
    raw_edges.sort_unstable();
    raw_edges.dedup();
    let mut boundaries = Vec::with_capacity(raw_edges.len() + 2);
    boundaries.push(band.floor);
    boundaries.push(band.balloonable_end);
    for edge in raw_edges {
        boundaries.push(align_hole_across_plans(
            plans.clone(),
            band.balloonable_end,
            edge,
        ));
    }
    boundaries.sort_unstable();
    boundaries.dedup();
    let idx = boundaries.partition_point(|&h| {
        mapped_bytes_at_hole(plans.clone(), h, band.balloonable_end) < target_device_bytes
    });
    let aligned_hole = boundaries.get(idx).copied().unwrap_or(band.balloonable_end);
    let permanently_mapped_top = band.max_pages - band.balloonable_end;
    Some(ResolvedBalloonTarget {
        max_pages: band.max_pages,
        current_pages: band.current_pages,
        balloonable_end: band.balloonable_end,
        aligned_hole,
        aligned: aligned_hole + permanently_mapped_top,
    })
}

fn mapped_bytes_at_hole<'a>(
    plans: impl Iterator<Item = &'a BalloonPlan>,
    hole_start: u32,
    balloonable_end: u32,
) -> u64 {
    plans
        .map(|plan| {
            let unmapped_bytes: u64 = plan
                .chunks
                .iter()
                .filter(|c| c.first_page >= hole_start && c.end_page <= balloonable_end)
                .map(|c| c.bytes)
                .sum();
            plan.max_device_bytes.saturating_sub(unmapped_bytes)
        })
        .fold(0u64, u64::saturating_add)
}

/// Resolve both hole boundaries from the same rank plans for status, scheduling, and VMM.
fn resolve_balloon_target<'a>(
    plans: impl Iterator<Item = &'a BalloonPlan> + Clone,
    target_device_pages: u32,
) -> Option<ResolvedBalloonTarget> {
    let band = resolve_common_balloon_band(plans.clone())?;
    let permanently_mapped_top = band.max_pages - band.balloonable_end;
    let desired = target_device_pages
        .min(band.max_pages)
        .saturating_sub(permanently_mapped_top);
    let aligned_hole = if desired <= band.floor {
        band.floor
    } else {
        align_hole_across_plans(plans, band.balloonable_end, desired)
    };
    Some(ResolvedBalloonTarget {
        max_pages: band.max_pages,
        current_pages: band.current_pages,
        balloonable_end: band.balloonable_end,
        aligned_hole,
        aligned: aligned_hole + permanently_mapped_top,
    })
}

fn run_on_scoped_thread<T: Send>(op: impl FnOnce() -> Result<T> + Send) -> Result<T> {
    std::thread::scope(|scope| {
        let handle = std::thread::Builder::new()
            .name("flare-vmm-helper".into())
            .spawn_scoped(scope, op)
            .map_err(|err| {
                Error::execution(
                    ExecutionError::Worker,
                    format!("failed to spawn VMM sleep/wake helper thread: {err}"),
                )
            })?;
        handle.join().unwrap_or_else(|_| {
            Err(Error::execution(
                ExecutionError::Worker,
                "VMM sleep/wake helper thread panicked",
            ))
        })
    })
}

/// Spawn one fallible scoped thread per rank, preserving every started rank's indexed result
/// even if spawning a later rank fails so callers can roll back all started ranks cleanly.
fn run_indexed_across_ranks<S, T, Op, Spawn>(
    states: &mut [S],
    thread_prefix: &str,
    op: Op,
    mut spawn_rank: Spawn,
) -> Vec<Result<T>>
where
    S: Send,
    T: Send,
    Op: Fn(&mut S) -> Result<T> + Sync,
    Spawn: for<'scope, 'env> FnMut(
        usize,
        String,
        &'scope std::thread::Scope<'scope, 'env>,
        Box<dyn FnOnce() -> Result<T> + Send + 'scope>,
    ) -> std::io::Result<std::thread::ScopedJoinHandle<'scope, Result<T>>>,
{
    let total = states.len();
    std::thread::scope(|scope| {
        let op = &op;
        let mut handles = Vec::with_capacity(total);
        let mut spawn_err: Option<(usize, Error)> = None;
        for (rank_idx, state) in states.iter_mut().enumerate() {
            let name = format!("{thread_prefix}-{rank_idx}");
            match spawn_rank(rank_idx, name, scope, Box::new(move || op(state))) {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    spawn_err = Some((
                        rank_idx,
                        Error::execution(
                            ExecutionError::Worker,
                            format!(
                                "failed to spawn {thread_prefix} worker thread for rank {rank_idx}: {err}"
                            ),
                        ),
                    ));
                    break;
                }
            }
        }
        let mut results = Vec::with_capacity(total);
        for handle in handles {
            results.push(handle.join().unwrap_or_else(|_| {
                Err(Error::execution(
                    ExecutionError::Worker,
                    format!("{thread_prefix} rank worker thread panicked"),
                ))
            }));
        }
        if let Some((failed_idx, err)) = spawn_err {
            results.push(Err(err));
            for rank_idx in (failed_idx + 1)..total {
                results.push(Err(Error::execution(
                    ExecutionError::Worker,
                    format!(
                        "skipped {thread_prefix} rank {rank_idx} after thread spawn failure on rank {failed_idx}"
                    ),
                )));
            }
        }
        results
    })
}

/// Classify staged balloon-grow results across ranks, guarding peer-accessible mappings whenever
/// any rank left GPU zeroing writes undrained before attempting any rollback.
fn finalize_balloon_grow_results<S, Staged>(
    states: &mut [S],
    results: Vec<Result<(u64, Staged)>>,
    is_undrained: impl Fn(&S) -> bool,
    is_poisoned: impl Fn(&S) -> bool,
    mut poison_all: impl FnMut(&mut [S]),
    mut rollback: impl FnMut(&mut [S], Vec<Option<Staged>>) -> Result<()>,
    mut resume: impl FnMut(&mut [S]) -> Result<()>,
) -> Result<(u64, Vec<Option<Staged>>)> {
    let mut restored_bytes = 0u64;
    let mut first_undrained_rank_err: Option<Error> = None;
    let mut first_poisoned_rank_err: Option<Error> = None;
    let mut first_non_retryable_err: Option<Error> = None;
    let mut first_admission_err: Option<Error> = None;
    let mut staged_per_rank: Vec<Option<Staged>> = Vec::with_capacity(states.len());
    for (rank_idx, res) in results.into_iter().enumerate() {
        match res {
            Ok((bytes, staged)) => {
                restored_bytes = restored_bytes.saturating_add(bytes);
                staged_per_rank.push(Some(staged));
            }
            Err(err) => {
                staged_per_rank.push(None);
                if is_undrained(&states[rank_idx]) {
                    first_undrained_rank_err.get_or_insert(err);
                } else if is_poisoned(&states[rank_idx]) {
                    first_poisoned_rank_err.get_or_insert(err);
                } else if matches!(err, Error::Admission(_)) {
                    first_admission_err.get_or_insert(err);
                } else {
                    first_non_retryable_err.get_or_insert(err);
                }
            }
        }
    }
    let first_err = first_undrained_rank_err
        .or(first_poisoned_rank_err)
        .or(first_non_retryable_err)
        .or(first_admission_err);
    if let Some(err) = first_err {
        // A rank that failed after DMA zeroing started may still have GPU writes in flight;
        // retain every peer's staged mappings instead of unmapping them.
        if states.iter().any(&is_undrained) {
            poison_all(states);
            return Err(err);
        }
        let rollback_ok = rollback(states, staged_per_rank).is_ok();
        let any_poisoned = states.iter().any(&is_poisoned);
        if !rollback_ok || any_poisoned || !matches!(err, Error::Admission(_)) {
            poison_all(states);
            if matches!(err, Error::Admission(_)) {
                return Err(invalid(format!(
                    "KV cache growth failed ({err}) and partial rollback could not restore consistent VMM state across all ranks"
                )));
            }
            return Err(err);
        }
        if let Err(resume_err) = resume(states) {
            poison_all(states);
            return Err(resume_err);
        }
        return Err(err);
    }
    Ok((restored_bytes, staged_per_rank))
}

/// Run `op` across every rank whose payload slot is `Some(...)` on fallible scoped threads.
/// Each slot is taken inside the closure only after `spawn_rank` succeeds, so any rank that
/// fails to spawn (or is skipped when `stop_on_spawn_error` is true) retains `Some(payload)`
/// for direct caller cleanup. Joins all started threads before returning.
fn run_optional_payloads_across_ranks_with<S, P, T, Op, Spawn>(
    states: &mut [S],
    payloads: &mut [Option<P>],
    thread_prefix: &str,
    stop_on_spawn_error: bool,
    op: Op,
    mut spawn_rank: Spawn,
) -> Result<Vec<T>>
where
    S: Send,
    P: Send,
    T: Send,
    Op: Fn(&mut S, P) -> Result<T> + Sync,
    Spawn: for<'scope, 'env> FnMut(
        usize,
        String,
        &'scope std::thread::Scope<'scope, 'env>,
        Box<dyn FnOnce() -> Result<T> + Send + 'scope>,
    ) -> std::io::Result<std::thread::ScopedJoinHandle<'scope, Result<T>>>,
{
    debug_assert_eq!(states.len(), payloads.len());
    std::thread::scope(|scope| {
        let op = &op;
        let mut handles = Vec::with_capacity(states.len());
        let mut first_err: Option<Error> = None;
        for (rank_idx, (state, slot)) in states.iter_mut().zip(payloads.iter_mut()).enumerate() {
            if slot.is_none() {
                continue;
            }
            let name = format!("{thread_prefix}-{rank_idx}");
            match spawn_rank(
                rank_idx,
                name,
                scope,
                Box::new(move || {
                    let payload = slot.take().expect("payload slot checked Some before spawn");
                    op(state, payload)
                }),
            ) {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    first_err.get_or_insert_with(|| {
                        Error::execution(
                            ExecutionError::Worker,
                            format!(
                                "failed to spawn {thread_prefix} worker thread for rank {rank_idx}: {err}"
                            ),
                        )
                    });
                    if stop_on_spawn_error {
                        break;
                    }
                }
            }
        }
        let mut results = Vec::with_capacity(handles.len());
        for handle in handles {
            let outcome = handle.join().unwrap_or_else(|_| {
                Err(Error::execution(
                    ExecutionError::Worker,
                    format!("{thread_prefix} rank worker thread panicked"),
                ))
            });
            match outcome {
                Ok(value) => results.push(value),
                Err(err) => {
                    first_err.get_or_insert(err);
                }
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(results),
        }
    })
}

/// Spawn one fallible scoped thread per `(state, payload)` pair, stopping on the first spawn
/// error and leaving unspawned slots as `Some(payload)` for direct caller cleanup.
fn run_payloads_across_ranks_with<S, P, T, Op, Spawn>(
    states: &mut [S],
    payloads: &mut [Option<P>],
    thread_prefix: &str,
    op: Op,
    spawn_rank: Spawn,
) -> Result<Vec<T>>
where
    S: Send,
    P: Send,
    T: Send,
    Op: Fn(&mut S, P) -> Result<T> + Sync,
    Spawn: for<'scope, 'env> FnMut(
        usize,
        String,
        &'scope std::thread::Scope<'scope, 'env>,
        Box<dyn FnOnce() -> Result<T> + Send + 'scope>,
    ) -> std::io::Result<std::thread::ScopedJoinHandle<'scope, Result<T>>>,
{
    run_optional_payloads_across_ranks_with(states, payloads, thread_prefix, true, op, spawn_rank)
}

/// Roll back staged mappings across every rank with `Some(staged)` on fallible scoped threads,
/// attempting every remaining rank even if one fails to spawn, joining all started threads, and
/// leaving unspawned slots as `Some(staged)` for direct caller cleanup.
fn rollback_staged_ranks_with<S, Staged, Op, Spawn>(
    states: &mut [S],
    staged_per_rank: &mut [Option<Staged>],
    thread_prefix: &str,
    op: Op,
    spawn_rank: Spawn,
) -> Result<()>
where
    S: Send,
    Staged: Send,
    Op: Fn(&mut S, Staged) -> Result<()> + Sync,
    Spawn: for<'scope, 'env> FnMut(
        usize,
        String,
        &'scope std::thread::Scope<'scope, 'env>,
        Box<dyn FnOnce() -> Result<()> + Send + 'scope>,
    ) -> std::io::Result<std::thread::ScopedJoinHandle<'scope, Result<()>>>,
{
    let _ = run_optional_payloads_across_ranks_with(
        states,
        staged_per_rank,
        thread_prefix,
        false,
        op,
        spawn_rank,
    )?;
    Ok(())
}

fn run_across_ranks(
    states: &mut [std::sync::MutexGuard<'_, RankVmmState>],
    op: impl Fn(&mut RankVmmState) -> Result<()> + Sync,
) -> Result<()> {
    let _ = run_across_ranks_collect(states, op)?;
    Ok(())
}

fn run_across_ranks_collect<T: Send>(
    states: &mut [std::sync::MutexGuard<'_, RankVmmState>],
    op: impl Fn(&mut RankVmmState) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    std::thread::scope(|scope| {
        let op = &op;
        let mut handles = Vec::with_capacity(states.len());
        let mut chosen_err = None;
        for (rank_idx, guard) in states.iter_mut().enumerate() {
            let state: &mut RankVmmState = &mut **guard;
            match std::thread::Builder::new()
                .name(format!("flare-vmm-rank-{rank_idx}"))
                .spawn_scoped(scope, move || op(state))
            {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    chosen_err = Some(Error::execution(
                        ExecutionError::Worker,
                        format!(
                            "failed to spawn VMM sleep/wake worker thread for rank {rank_idx}: {err}"
                        ),
                    ));
                    break;
                }
            }
        }
        let mut results = Vec::with_capacity(handles.len());
        for handle in handles {
            let outcome = handle.join().unwrap_or_else(|_| {
                Err(Error::execution(
                    ExecutionError::Worker,
                    "VMM sleep/wake rank worker thread panicked",
                ))
            });
            match outcome {
                Ok(value) => results.push(value),
                Err(err) => {
                    chosen_err = select_cross_rank_error(chosen_err, err);
                }
            }
        }
        if let Some(err) = chosen_err {
            return Err(err);
        }
        Ok(results)
    })
}

fn check_promotion_vram_headroom(
    free_bytes: usize,
    required_bytes: usize,
    rank: usize,
) -> Result<()> {
    if free_bytes < required_bytes {
        return Err(Error::admission(
            AdmissionError::Capacity,
            format!(
                "insufficient free GPU VRAM ({free_bytes} B free < {required_bytes} B needed) to promote progressive chunk on rank {rank}"
            ),
        ));
    }
    Ok(())
}

fn probe_all_ranks_host_vmm(
    states: &mut [std::sync::MutexGuard<'_, RankVmmState>],
) -> Result<Vec<(Location, usize)>> {
    let probes = run_across_ranks_collect(states, |state| state.probe_host_vmm_support())?;
    if !probes.iter().all(Option::is_some) {
        return Err(Error::admission(
            AdmissionError::Feature,
            "backing=host_vmm sleep requires CUDA Host-VMM support on all ranks",
        ));
    }
    Ok(probes.into_iter().map(Option::unwrap).collect())
}

fn cross_rank_error_severity(err: &Error) -> u8 {
    match err {
        Error::Execution(_) => 3,
        Error::Admission(AdmissionError::Capacity(_)) => 1,
        Error::Admission(_) => 2,
        _ => 3,
    }
}

/// Give fatal execution errors highest precedence, followed by non-retryable admission errors
/// (`Feature`/`Invalid`/`Conflict`/`Unavailable`) over retryable `Capacity` errors across ranks.
fn select_cross_rank_error(current: Option<Error>, next: Error) -> Option<Error> {
    match current {
        None => Some(next),
        Some(prev) => {
            if cross_rank_error_severity(&next) > cross_rank_error_severity(&prev) {
                Some(next)
            } else {
                Some(prev)
            }
        }
    }
}

fn map_non_poisoned_oom(err: Error, poisoned: bool, context: &str, rank: usize) -> Error {
    if !poisoned && is_cuda_oom(&err) {
        Error::admission(
            AdmissionError::Capacity,
            format!("{context} on rank {rank}: {err}"),
        )
    } else {
        err
    }
}

fn finalize_backup_rollback(
    phase: &str,
    phase_err: Error,
    resume_result: Result<()>,
) -> (Error, bool) {
    match resume_result {
        Ok(()) => (phase_err, false),
        Err(resume_err) => (
            invalid(format!(
                "{phase} failed ({phase_err}) and worker resume rollback failed: {resume_err}"
            )),
            true,
        ),
    }
}

/// Pure helper classifying whether `address..address+nbytes` overlaps `roce_range`.
pub(super) fn range_overlaps(start: u64, nbytes: u64, other_start: u64, other_nbytes: u64) -> bool {
    if nbytes == 0 || other_nbytes == 0 {
        return false;
    }
    let end = start.saturating_add(nbytes);
    let other_end = other_start.saturating_add(other_nbytes);
    start < other_end && other_start < end
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::DEFAULT_PROGRESSIVE_CHUNK_BYTES;

    #[test]
    fn range_overlap_identifies_roce_counter_allocations() {
        assert!(range_overlaps(0x1000, 0x2000, 0x1800, 64));
        assert!(range_overlaps(0x1000, 0x2000, 0x1000, 0x2000));
        assert!(!range_overlaps(0x1000, 0x2000, 0x3000, 64));
        assert!(!range_overlaps(0x1000, 0x2000, 0x1800, 0));
        assert!(!range_overlaps(0x1000, 0, 0x1000, 64));
    }

    #[test]
    fn sleep_level_parsing_accepts_only_one_and_two() {
        assert_eq!(SleepLevel::from_u8(1).unwrap(), SleepLevel::Level1);
        assert_eq!(SleepLevel::from_u8(2).unwrap(), SleepLevel::Level2);
        assert!(SleepLevel::from_u8(0).is_err());
        assert!(SleepLevel::from_u8(3).is_err());
    }

    #[test]
    fn slice_from_backups_extracts_covered_tuning_spans_without_duplicate_copy() {
        let backups = vec![(0x1000, vec![10, 11, 12, 13, 14, 15, 16, 17])];
        assert_eq!(
            slice_from_backups(&backups, 0x1002, 4),
            Some(&[12, 13, 14, 15][..])
        );
        assert!(slice_from_backups(&backups, 0x1006, 4).is_none());
        assert_eq!(slice_from_backups(&backups, 0x2000, 4), None);
    }

    #[test]
    fn host_oom_and_cuda_oom_classify_as_recoverable_capacity() {
        let host_err = reserve_host_backup(usize::MAX).unwrap_err();
        assert!(matches!(
            host_err,
            Error::Admission(AdmissionError::Capacity(_))
        ));
        let cuda_oom = Error::Execution(ExecutionError::Driver(crate::CudaError {
            operation: "cuMemCreate(wake)".into(),
            code: 2,
            name: "CUDA_ERROR_OUT_OF_MEMORY".into(),
            description: "out of memory".into(),
        }));
        assert!(is_cuda_oom(&cuda_oom));
        let cuda_other = Error::Execution(ExecutionError::Driver(crate::CudaError {
            operation: "cuMemCreate(wake)".into(),
            code: 700,
            name: "CUDA_ERROR_ILLEGAL_ADDRESS".into(),
            description: "illegal address".into(),
        }));
        assert!(!is_cuda_oom(&cuda_other));
    }

    #[test]
    fn prefault_slicing_partitions_unaligned_buffers_on_page_boundaries_and_bounds_workers() {
        let ps = 4096usize;
        let chunk = 16 * ps;
        // Simulate glibc malloc-header offset (ptr % 4096 == 16) spanning >2 chunks.
        let start = ps + 16;
        let len = chunk * 2 + 1234;
        let mut slices = Vec::new();
        push_prefault_slices(&mut slices, start, len, chunk, ps);
        assert_eq!(slices.len(), 3);
        let mut cursor = start;
        for (idx, &(s_addr, s_len)) in slices.iter().enumerate() {
            assert_eq!(s_addr, cursor);
            assert!(s_len > 0);
            assert!(s_len <= chunk);
            if idx > 0 {
                assert_eq!(
                    s_addr % ps,
                    0,
                    "internal split boundary {idx} must be page-aligned"
                );
            }
            if idx + 1 < slices.len() {
                assert_eq!(
                    (s_addr + s_len) % ps,
                    0,
                    "internal split end {idx} must be page-aligned"
                );
            }
            cursor += s_len;
        }
        assert_eq!(cursor, start + len);

        // Zero-length buffer emits no slices; tiny cross-page buffer emits one slice.
        let mut tiny = Vec::new();
        push_prefault_slices(&mut tiny, ps - 4, 0, chunk, ps);
        assert!(tiny.is_empty());
        push_prefault_slices(&mut tiny, ps - 4, 8, chunk, ps);
        assert_eq!(tiny, vec![(ps - 4, 8)]);

        assert_eq!(backup_prefault_worker_budget_for(28, 1), 16);
        assert_eq!(backup_prefault_worker_budget_for(28, 2), 8);
        assert_eq!(backup_prefault_worker_budget_for(28, 4), 4);
        assert_eq!(backup_prefault_worker_budget_for(28, 16), 1);
        assert_eq!(backup_prefault_worker_budget_for(28, 17), 1);
        assert_eq!(backup_prefault_worker_budget_for(28, 32), 1);
        assert_eq!(backup_prefault_worker_budget_for(4, 1), 4);
        assert_eq!(backup_prefault_worker_budget_for(0, 0), 1);
    }

    #[test]
    fn backup_prefault_skips_thp_policy_without_large_aligned_interiors() {
        let descriptors = [(4096, 0), (8192, 4096), (16384 + 16, 32 << 20)];
        let slices = plan_backup_prefault(
            &descriptors,
            4096,
            || panic!("no eligible backup requires a policy check"),
            |_, _| panic!("small interiors must not receive huge page advice"),
        );
        assert_eq!(slices, descriptors[1..]);
    }

    #[test]
    fn backup_prefault_checks_thp_policy_once_per_eligible_batch() {
        let mib = 1 << 20;
        let descriptors = [
            (mib, 32 * mib - 4096),
            (40 * mib, 32 * mib),
            (80 * mib + 16, 33 * mib + 4096),
        ];
        for allowed in [true, false] {
            let mut checks = 0;
            let mut advised = Vec::new();
            let slices = plan_backup_prefault(
                &descriptors,
                4096,
                || {
                    checks += 1;
                    allowed
                },
                |start, bytes| advised.push((start, bytes)),
            );
            assert_eq!(checks, 1);
            assert_eq!(slices, descriptors);
            if allowed {
                assert_eq!(advised, [(40 * mib, 32 * mib), (80 * mib + 4096, 33 * mib)]);
            } else {
                assert!(advised.is_empty());
            }
        }
    }

    #[test]
    fn parallel_prefault_populates_reserved_buffers_and_propagates_errors_cleanly() {
        let mut a = reserve_host_backup(32_768 + 17).unwrap();
        let mut b = reserve_host_backup(65_536 + 3).unwrap();
        let mut empty = reserve_host_backup(0).unwrap();
        assert_eq!(a.len(), 0);
        assert_eq!(b.len(), 0);
        assert!(a.capacity() >= 32_768 + 17);
        assert!(b.capacity() >= 65_536 + 3);

        // Planned-extent coverage detects spans inside reserved-but-length-0 fixed buffers.
        let planned = [(0x1000u64, 32_768 + 17), (0x20_0000u64, 65_536 + 3)];
        assert!(span_covered_by_extents(&planned, 0x1004, 16));
        assert!(!span_covered_by_extents(&planned, 0x1000 + 32_768, 32));
        assert!(!span_covered_by_extents(&planned, u64::MAX - 4, 16));

        let descriptors = [
            (a.as_mut_ptr() as usize, 32_768 + 17),
            (b.as_mut_ptr() as usize, 65_536 + 3),
            (empty.as_mut_ptr() as usize, 0),
        ];
        unsafe {
            prefault_backup_descriptors(&descriptors, 4).unwrap();
        }
        // Simulate synchronous DtoH write followed by set_len only after completion.
        unsafe {
            std::ptr::write_bytes(a.as_mut_ptr(), 0x5A, 32_768 + 17);
            a.set_len(32_768 + 17);
            std::ptr::write_bytes(b.as_mut_ptr(), 0x3C, 65_536 + 3);
            b.set_len(65_536 + 3);
        }
        assert!(a.iter().all(|&byte| byte == 0x5A));
        assert!(b.iter().all(|&byte| byte == 0x3C));
        assert!(empty.is_empty());

        // Multi-worker parallel execution visits every slice exactly once.
        let slices: Vec<(usize, usize)> = (0..12).map(|i| (i * 4096, 4096)).collect();
        let visited = Arc::new(Mutex::new(Vec::new()));
        let visited_ref = Arc::clone(&visited);
        prefault_slices_with(&slices, 4, move |addr, len| {
            visited_ref.lock().unwrap().push((addr, len));
            Ok(())
        })
        .unwrap();
        let mut seen = visited.lock().unwrap().clone();
        seen.sort_unstable();
        assert_eq!(seen, slices);

        // OOM from any worker maps to recoverable AdmissionError::Capacity, while non-OOM OS
        // errors map to ExecutionError::Worker.
        let err = prefault_slices_with(&slices, 4, |addr, _len| {
            if addr == 4 * 4096 {
                Err(std::io::Error::new(
                    std::io::ErrorKind::OutOfMemory,
                    "injected prefault OOM",
                ))
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Capacity(_))));
        let exec_err = prefault_slices_with(&slices, 4, |addr, _len| {
            if addr == 2 * 4096 {
                Err(std::io::Error::new(
                    std::io::ErrorKind::Other,
                    "injected prefault I/O error",
                ))
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert!(matches!(exec_err, Error::Execution(ExecutionError::Worker(_))));
    }

    #[test]
    fn unmap_vmm_and_staged_preserve_failed_mappings_and_poison_reliably() {
        let fixed = vec![
            FixedVmmAllocation {
                name: "a".into(),
                address: 0x1000,
                nbytes: 4096,
                pinned: false,
                preserve_in_level1: true,
                zero_on_level2_wake: false,
            },
            FixedVmmAllocation {
                name: "b".into(),
                address: 0x2000,
                nbytes: 8192,
                pinned: false,
                preserve_in_level1: true,
                zero_on_level2_wake: false,
            },
            FixedVmmAllocation {
                name: "pinned".into(),
                address: 0x4000,
                nbytes: 2048,
                pinned: true,
                preserve_in_level1: false,
                zero_on_level2_wake: false,
            },
        ];

        // Failure on the very first unmap leaves `unmapped_any == false` and keeps all mappings.
        let mut active_first_fail = HashMap::from([
            ("a".to_string(), vec![(0x1000, 4096)]),
            ("b".to_string(), vec![(0x2000, 8192)]),
            ("pinned".to_string(), vec![(0x4000, 2048)]),
        ]);
        let (_, _, unmapped_any, res) = unmap_vmm_mappings_with(
            &fixed,
            None,
            &HashSet::new(),
            &mut active_first_fail,
            &HashSet::new(),
            || Ok(()),
            |_, _, _| Err(invalid("first unmap failed")),
        );
        assert!(res.is_err());
        assert!(!unmapped_any);
        assert_eq!(active_first_fail["a"], vec![(0x1000, 4096)]);
        assert_eq!(active_first_fail["b"], vec![(0x2000, 8192)]);

        // Partial failure after unmapping "a" sets `unmapped_any == true` and retains "b".
        let mut active_partial = HashMap::from([
            ("a".to_string(), vec![(0x1000, 4096)]),
            ("b".to_string(), vec![(0x2000, 8192)]),
            ("pinned".to_string(), vec![(0x4000, 2048)]),
        ]);
        let (reclaimed, kept, unmapped_any, res) = unmap_vmm_mappings_with(
            &fixed,
            None,
            &HashSet::new(),
            &mut active_partial,
            &HashSet::new(),
            || Ok(()),
            |_, addr, _| {
                if addr == 0x2000 {
                    Err(invalid("second unmap failed"))
                } else {
                    Ok(())
                }
            },
        );
        assert!(res.is_err());
        assert!(unmapped_any);
        assert_eq!(reclaimed, 4096);
        assert_eq!(kept, 0);
        assert!(active_partial["a"].is_empty());
        assert_eq!(active_partial["b"], vec![(0x2000, 8192)]);

        // `unmap_staged_with` returns errors cleanly instead of bypassing caller poison flags.
        let mut staged = StagedWake::empty();
        staged.push_mapping("a", 0x1000, 4096);
        staged.push_mapping("b", 0x2000, 8192);
        let mut active_staged = HashMap::from([
            ("a".to_string(), vec![(0x1000, 4096)]),
            ("b".to_string(), vec![(0x2000, 8192)]),
        ]);
        let staged_res = unmap_staged_with(
            &staged,
            &mut active_staged,
            || Ok(()),
            |addr, _| {
                if addr == 0x1000 {
                    Err(invalid("staged unmap failed"))
                } else {
                    Ok(())
                }
            },
        );
        assert!(staged_res.is_err());
        assert!(active_staged["b"].is_empty());
        assert_eq!(active_staged["a"], vec![(0x1000, 4096)]);
    }

    #[test]
    fn level2_pre_reload_sync_and_wake_rollback_drain_enforce_ordering() {
        let mut synced = false;
        sync_before_level2_reload(false, || {
            synced = true;
            Ok(())
        })
        .unwrap();
        assert!(!synced);
        sync_before_level2_reload(true, || {
            synced = true;
            Ok(())
        })
        .unwrap();
        assert!(synced);

        // When GPU work was issued during a failed wake, drain runs before unmap_staged.
        let events = std::cell::RefCell::new(Vec::new());
        let mut undrained = false;
        let mut poisoned = false;
        let res = rollback_failed_wake(
            &mut undrained,
            &mut poisoned,
            true,
            || {
                events.borrow_mut().push("drain");
                Ok(())
            },
            || {
                events.borrow_mut().push("unmap");
                Ok(())
            },
        );
        assert!(res.is_ok());
        assert!(!undrained);
        assert!(!poisoned);
        assert_eq!(*events.borrow(), vec!["drain", "unmap"]);

        // Clean rollback after CUDA OOM maps to retryable AdmissionError::Capacity.
        let make_cuda_oom = || {
            Error::Execution(ExecutionError::Driver(crate::CudaError {
                operation: "cuMemCreate(wake)".into(),
                code: 2,
                name: "CUDA_ERROR_OUT_OF_MEMORY".into(),
                description: "out of memory".into(),
            }))
        };
        let oom_retryable = classify_failed_wake_error(1, make_cuda_oom(), Ok(()));
        assert!(matches!(
            oom_retryable,
            Error::Admission(AdmissionError::Capacity(_))
        ));

        // When unmap_staged fails after drain succeeds, rollback poisons the rank and
        // preserves both the primary allocation error, rollback cause, and rank index.
        let mut unmap_fail_undrained = false;
        let mut unmap_fail_poisoned = false;
        let res = rollback_failed_wake(
            &mut unmap_fail_undrained,
            &mut unmap_fail_poisoned,
            true,
            || Ok(()),
            || Err(invalid("unmap rollback failed")),
        );
        assert!(res.is_err());
        assert!(!unmap_fail_undrained);
        assert!(unmap_fail_poisoned);
        let unmap_outward = classify_failed_wake_error(2, make_cuda_oom(), res);
        assert!(!matches!(unmap_outward, Error::Admission(_)));
        let unmap_msg = unmap_outward.to_string();
        assert!(unmap_msg.contains("rank 2"), "{unmap_msg}");
        assert!(unmap_msg.contains("CUDA_ERROR_OUT_OF_MEMORY"), "{unmap_msg}");
        assert!(unmap_msg.contains("unmap rollback failed"), "{unmap_msg}");

        // When drain fails, rollback retains staged mappings, poisons the rank fail-closed,
        // and preserves both causes plus rank in the fatal outward error.
        let mut unmap_called = false;
        let res = rollback_failed_wake(
            &mut undrained,
            &mut poisoned,
            true,
            || Err(invalid("context sync failed")),
            || {
                unmap_called = true;
                Ok(())
            },
        );
        assert!(res.is_err());
        assert!(undrained);
        assert!(poisoned);
        assert!(!unmap_called);
        let drain_outward = classify_failed_wake_error(0, make_cuda_oom(), res);
        assert!(!matches!(drain_outward, Error::Admission(_)));
        let drain_msg = drain_outward.to_string();
        assert!(drain_msg.contains("rank 0"), "{drain_msg}");
        assert!(drain_msg.contains("CUDA_ERROR_OUT_OF_MEMORY"), "{drain_msg}");
        assert!(drain_msg.contains("context sync failed"), "{drain_msg}");
    }

    #[test]
    fn wake_thread_spawn_failure_preserves_started_rank_results_and_runs_rollback() {
        #[derive(Default)]
        struct FakeRank {
            id: usize,
            staged: bool,
            rolled_back: bool,
        }

        // Inject a spawn failure on rank 1 after rank 0 stages cleanly.
        let mut ranks = vec![
            FakeRank { id: 0, ..Default::default() },
            FakeRank { id: 1, ..Default::default() },
            FakeRank { id: 2, ..Default::default() },
        ];
        let results = run_indexed_across_ranks(
            &mut ranks,
            "flare-vmm-wake",
            |r| {
                r.staged = true;
                Ok(vec![r.id])
            },
            |rank_idx, name, scope, f| {
                if rank_idx == 1 {
                    return Err(std::io::Error::other("injected EAGAIN on rank 1"));
                }
                std::thread::Builder::new().name(name).spawn_scoped(scope, f)
            },
        );
        assert_eq!(results.len(), 3);
        assert!(ranks[0].staged);
        assert!(!ranks[1].staged);
        assert!(!ranks[2].staged);
        let mut staged_per_rank: Vec<Option<Vec<usize>>> = Vec::new();
        let mut first_err: Option<Error> = None;
        for r in results {
            match r {
                Ok(v) => staged_per_rank.push(Some(v)),
                Err(e) => {
                    staged_per_rank.push(None);
                    first_err.get_or_insert(e);
                }
            }
        }
        assert!(first_err
            .as_ref()
            .is_some_and(|e| e.to_string().contains("injected EAGAIN on rank 1")));
        assert_eq!(staged_per_rank, vec![Some(vec![0]), None, None]);

        // Phase 1b rollback must clean up rank 0's staged state cleanly.
        rollback_staged_ranks_with(
            &mut ranks,
            &mut staged_per_rank,
            "flare-vmm-wake-rollback",
            |r, staged| {
                assert_eq!(staged, vec![0]);
                r.rolled_back = true;
                Ok(())
            },
            |_rank_idx, name, scope, f| {
                std::thread::Builder::new().name(name).spawn_scoped(scope, f)
            },
        )
        .unwrap();
        assert!(ranks[0].rolled_back);
        assert!(staged_per_rank.iter().all(Option::is_none));

        // If rollback thread spawning itself fails, rollback returns an explicit error,
        // still rolls back any rank whose rollback thread started, and preserves the unspawned
        // rank's payload slot so the caller can release raw VMM handles directly.
        let mut rb_ranks = vec![
            FakeRank { id: 0, staged: true, rolled_back: false },
            FakeRank { id: 1, staged: true, rolled_back: false },
        ];
        let mut rb_staged = vec![Some(vec![0usize]), Some(vec![1usize])];
        let rb_err = rollback_staged_ranks_with(
            &mut rb_ranks,
            &mut rb_staged,
            "flare-vmm-wake-rollback",
            |r, _| {
                r.rolled_back = true;
                Ok(())
            },
            |rank_idx, name, scope, f| {
                if rank_idx == 1 {
                    return Err(std::io::Error::other("injected rollback EAGAIN on rank 1"));
                }
                std::thread::Builder::new().name(name).spawn_scoped(scope, f)
            },
        )
        .unwrap_err();
        assert!(rb_ranks[0].rolled_back);
        assert!(!rb_ranks[1].rolled_back);
        assert_eq!(rb_staged, vec![None, Some(vec![1usize])]);
        assert!(rb_err.to_string().contains("injected rollback EAGAIN on rank 1"));
    }

    #[test]
    fn balloon_grow_retains_peer_mappings_when_any_rank_has_undrained_zeroing() {
        #[derive(Default)]
        struct FakeGrowRank {
            poisoned: bool,
            undrained: bool,
            unmapped: usize,
        }

        // Case 1: rank 0 stages cleanly and rank 1 fails after DMA zeroing started;
        // rollback must NOT unmap rank 0's peer-accessible mappings, and all ranks must be
        // poisoned with undrained_wake_work propagated.
        let mut ranks = vec![
            FakeGrowRank::default(),
            FakeGrowRank {
                poisoned: true,
                undrained: true,
                unmapped: 0,
            },
        ];
        let mut rollback_calls = 0usize;
        let mut resume_calls = 0usize;
        let err = finalize_balloon_grow_results(
            &mut ranks,
            vec![
                Ok((2 << 20, vec![0usize])),
                Err(invalid("cuCtxSynchronize(KV cache growth) failed")),
            ],
            |r| r.undrained,
            |r| r.poisoned,
            |rs| {
                let any_undrained = rs.iter().any(|r| r.undrained);
                for r in rs {
                    r.poisoned = true;
                    r.undrained = any_undrained;
                }
            },
            |rs, staged| {
                rollback_calls += 1;
                for (r, s) in rs.iter_mut().zip(staged) {
                    if s.is_some() {
                        r.unmapped += 1;
                    }
                }
                Ok(())
            },
            |_| {
                resume_calls += 1;
                Ok(())
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("cuCtxSynchronize"), "{err}");
        assert_eq!(rollback_calls, 0, "undrained DMA failure must not unmap peers");
        assert_eq!(resume_calls, 0, "undrained DMA failure must not resume workers");
        assert_eq!(ranks[0].unmapped, 0);
        assert!(ranks.iter().all(|r| r.poisoned && r.undrained));

        // Case 2: rank 0 hits retryable OOM and rank 2 hits undrained zeroing failure;
        // the undrained failure outranks the admission error and blocks rollback of rank 1.
        let mut ranks = vec![
            FakeGrowRank::default(),
            FakeGrowRank::default(),
            FakeGrowRank {
                poisoned: true,
                undrained: true,
                unmapped: 0,
            },
        ];
        let mut rollback_calls = 0usize;
        let err = finalize_balloon_grow_results(
            &mut ranks,
            vec![
                Err(Error::admission(AdmissionError::Capacity, "rank 0 OOM")),
                Ok((2 << 20, vec![1usize])),
                Err(invalid("rank 2 cuMemsetD8_v2 failed")),
            ],
            |r| r.undrained,
            |r| r.poisoned,
            |rs| {
                let any_undrained = rs.iter().any(|r| r.undrained);
                for r in rs {
                    r.poisoned = true;
                    r.undrained = any_undrained;
                }
            },
            |_, _| {
                rollback_calls += 1;
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap_err();
        assert!(err.to_string().contains("cuMemsetD8_v2"), "{err}");
        assert_eq!(rollback_calls, 0);
        assert!(ranks.iter().all(|r| r.poisoned && r.undrained));

        // Case 3: clean OOM before DMA zeroing rolls back peer mappings and resumes workers
        // without poisoning any rank.
        let mut ranks = vec![FakeGrowRank::default(), FakeGrowRank::default()];
        let mut resume_calls = 0usize;
        let err = finalize_balloon_grow_results(
            &mut ranks,
            vec![
                Ok((2 << 20, vec![0usize])),
                Err(Error::admission(AdmissionError::Capacity, "rank 1 OOM")),
            ],
            |r| r.undrained,
            |r| r.poisoned,
            |rs| {
                for r in rs {
                    r.poisoned = true;
                }
            },
            |rs, staged| {
                for (r, s) in rs.iter_mut().zip(staged) {
                    if s.is_some() {
                        r.unmapped += 1;
                    }
                }
                Ok(())
            },
            |_| {
                resume_calls += 1;
                Ok(())
            },
        )
        .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Capacity(_))));
        assert_eq!(ranks[0].unmapped, 1);
        assert_eq!(resume_calls, 1);
        assert!(ranks.iter().all(|r| !r.poisoned && !r.undrained));

        // Case 4: rollback failure on OOM poisons all ranks and skips worker resume.
        let mut ranks = vec![FakeGrowRank::default(), FakeGrowRank::default()];
        let mut resume_calls = 0usize;
        let err = finalize_balloon_grow_results(
            &mut ranks,
            vec![
                Ok((2 << 20, vec![0usize])),
                Err(Error::admission(AdmissionError::Capacity, "rank 1 OOM")),
            ],
            |r| r.undrained,
            |r| r.poisoned,
            |rs| {
                for r in rs {
                    r.poisoned = true;
                }
            },
            |_, _| Err(Error::execution(ExecutionError::Worker, "rollback spawn EAGAIN")),
            |_| {
                resume_calls += 1;
                Ok(())
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("partial rollback"), "{err}");
        assert_eq!(resume_calls, 0);
        assert!(ranks.iter().all(|r| r.poisoned && !r.undrained));
    }

    #[test]
    fn payload_rank_fanout_returns_spawn_error_without_panicking() {
        let mut ranks = vec![0usize, 0usize, 0usize];
        let mut payloads = vec![Some(10usize), Some(20usize), Some(30usize)];
        let outputs = run_payloads_across_ranks_with(
            &mut ranks,
            &mut payloads,
            "flare-vmm-commit",
            |state, payload| {
                *state = payload;
                Ok(payload + 1)
            },
            |_rank_idx, name, scope, f| {
                std::thread::Builder::new().name(name).spawn_scoped(scope, f)
            },
        )
        .unwrap();
        assert_eq!(ranks, vec![10, 20, 30]);
        assert_eq!(outputs, vec![11, 21, 31]);
        assert!(payloads.iter().all(Option::is_none));

        // Inject a spawn failure on rank 1: rank 0 joins cleanly and consumes its payload,
        // rank 1 & 2 do not run and retain Some(payload) so the caller can release raw VMM
        // handles directly without leaking, and an ExecutionError::Worker is returned.
        let mut ranks = vec![0usize, 0usize, 0usize];
        let mut payloads = vec![Some(10usize), Some(20usize), Some(30usize)];
        let err = run_payloads_across_ranks_with(
            &mut ranks,
            &mut payloads,
            "flare-vmm-commit",
            |state, payload| {
                *state = payload;
                Ok(payload)
            },
            |rank_idx, name, scope, f| {
                if rank_idx == 1 {
                    return Err(std::io::Error::other("injected EAGAIN on rank 1"));
                }
                std::thread::Builder::new().name(name).spawn_scoped(scope, f)
            },
        )
        .unwrap_err();
        assert_eq!(ranks, vec![10, 0, 0]);
        assert_eq!(payloads, vec![None, Some(20), Some(30)]);
        assert!(
            err.to_string().contains("injected EAGAIN on rank 1"),
            "{err}"
        );
    }

    fn base_validation_input(level: SleepLevel) -> SleepValidationInput {
        SleepValidationInput {
            poisoned: false,
            has_non_vmm_device_allocations: false,
            integrated: false,
            has_async_transfers: false,
            has_wake_tuning_graphs: false,
            has_unhealthy_async_transfers: false,
            sleeping_level: None,
            has_reload_plan: true,
            level,
        }
    }

    #[test]
    fn validate_sleepable_gates_async_transfers_integrated_l1_and_poisoned_states() {
        // Non-VMM device allocations reject both levels.
        let err = validate_sleepable_state(SleepValidationInput {
            has_non_vmm_device_allocations: true,
            ..base_validation_input(SleepLevel::Level1)
        })
        .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));

        // Async transfers without referenced startup tuning graphs stay rejected at both levels.
        for level in [SleepLevel::Level1, SleepLevel::Level2] {
            let err = validate_sleepable_state(SleepValidationInput {
                has_async_transfers: true,
                has_wake_tuning_graphs: false,
                ..base_validation_input(level)
            })
            .unwrap_err();
            assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));
        }

        // Async transfers WITH referenced startup tuning graphs are sleepable at both levels on
        // discrete GPUs (single-host and multi-host), and at level 2 on integrated GPUs.
        assert!(
            validate_sleepable_state(SleepValidationInput {
                has_async_transfers: true,
                has_wake_tuning_graphs: true,
                ..base_validation_input(SleepLevel::Level1)
            })
            .is_ok()
        );
        assert!(
            validate_sleepable_state(SleepValidationInput {
                has_async_transfers: true,
                has_wake_tuning_graphs: true,
                ..base_validation_input(SleepLevel::Level2)
            })
            .is_ok()
        );
        assert!(
            validate_sleepable_state(SleepValidationInput {
                integrated: true,
                has_async_transfers: true,
                has_wake_tuning_graphs: true,
                ..base_validation_input(SleepLevel::Level2)
            })
            .is_ok()
        );

        // Faulted or stopped async-transfer channels block sleep entry cleanly.
        let err = validate_sleepable_state(SleepValidationInput {
            has_async_transfers: true,
            has_wake_tuning_graphs: true,
            has_unhealthy_async_transfers: true,
            ..base_validation_input(SleepLevel::Level2)
        })
        .unwrap_err();
        assert!(matches!(err, Error::Execution(ExecutionError::Worker(_))));

        // Unified-memory integrated GPUs (GB10 / Jetson) reject level-1 sleep and point to level-2.
        let err = validate_sleepable_state(SleepValidationInput {
            integrated: true,
            ..base_validation_input(SleepLevel::Level1)
        })
        .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));
        assert!(err.to_string().contains("level=2"), "{err}");
        let err = validate_sleepable_state(SleepValidationInput {
            integrated: true,
            has_async_transfers: true,
            has_wake_tuning_graphs: true,
            ..base_validation_input(SleepLevel::Level1)
        })
        .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));
        assert!(err.to_string().contains("level=2"), "{err}");
        assert!(
            validate_sleepable_state(SleepValidationInput {
                integrated: true,
                ..base_validation_input(SleepLevel::Level2)
            })
            .is_ok()
        );

        // Sleeping at level 2 rejects level-1 upgrade with Invalid while allowing idempotent level 2.
        let err = validate_sleepable_state(SleepValidationInput {
            sleeping_level: Some(SleepLevel::Level2),
            ..base_validation_input(SleepLevel::Level1)
        })
        .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Invalid(_))));
        assert!(
            validate_sleepable_state(SleepValidationInput {
                sleeping_level: Some(SleepLevel::Level2),
                ..base_validation_input(SleepLevel::Level2)
            })
            .is_ok()
        );

        // Missing reload metadata rejects level 2 while allowing level 1 on discrete GPUs.
        let err = validate_sleepable_state(SleepValidationInput {
            has_reload_plan: false,
            ..base_validation_input(SleepLevel::Level2)
        })
        .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));
        assert!(
            validate_sleepable_state(SleepValidationInput {
                has_reload_plan: false,
                ..base_validation_input(SleepLevel::Level1)
            })
            .is_ok()
        );

        // Poisoned state fails closed on any sleep level.
        let err = validate_sleepable_state(SleepValidationInput {
            poisoned: true,
            ..base_validation_input(SleepLevel::Level1)
        })
        .unwrap_err();
        assert!(matches!(err, Error::Execution(_)));
        assert!(validate_sleepable_state(base_validation_input(SleepLevel::Level1)).is_ok());
        assert!(validate_sleepable_state(base_validation_input(SleepLevel::Level2)).is_ok());
    }

    #[test]
    fn level1_host_headroom_check_guards_discrete_backups_and_points_to_level2() {
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        // Zero backup bytes pass even without a host RAM snapshot; nonzero backup bytes fail closed
        // when the host RAM snapshot is unavailable.
        assert!(
            validate_level1_host_headroom(0, Some(MemorySnapshot { free: 0, total: 64 * gib }))
                .is_ok()
        );
        assert!(validate_level1_host_headroom(0, None).is_ok());
        let unavailable_err = validate_level1_host_headroom(100 * gib, None).unwrap_err();
        assert!(matches!(
            unavailable_err,
            Error::Admission(AdmissionError::Capacity(_))
        ));
        assert!(
            unavailable_err.to_string().contains("100.00 GiB")
                && unavailable_err.to_string().contains("level=2"),
            "{unavailable_err}"
        );

        // On a 128 GiB host, headroom is 2 GiB (min(2 GiB, total / 32)).
        let total = 128 * gib;
        let headroom = flare_selene::offload::host_service_headroom_bytes(total);
        assert_eq!(headroom, 2 * gib);
        let req = 40 * gib;
        assert!(
            validate_level1_host_headroom(
                req,
                Some(MemorySnapshot {
                    free: req + headroom,
                    total,
                }),
            )
            .is_ok()
        );
        let err = validate_level1_host_headroom(
            req,
            Some(MemorySnapshot {
                free: req + headroom - 1,
                total,
            }),
        )
        .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Capacity(_))));
        assert!(err.to_string().contains("level=2"), "{err}");
        assert!(err.to_string().contains("40.00 GiB"), "{err}");
        assert!(err.to_string().contains("2048 MiB"), "{err}");

        let err = validate_level1_host_headroom(
            req,
            Some(MemorySnapshot {
                free: 41 * gib,
                total,
            }),
        )
        .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Capacity(_))));
        assert!(
            err.to_string()
                .contains("requires 40.00 GiB plus 2048 MiB host headroom, available 41.00 GiB"),
            "{err}"
        );

        // Small host (<= 16 GiB) uses 64 MiB headroom.
        let small_total = 16 * gib;
        assert_eq!(
            flare_selene::offload::host_service_headroom_bytes(small_total),
            64 * mib
        );
        assert!(
            validate_level1_host_headroom(
                4 * gib,
                Some(MemorySnapshot {
                    free: 4 * gib + 64 * mib,
                    total: small_total,
                }),
            )
            .is_ok()
        );
        assert!(matches!(
            validate_level1_host_headroom(
                4 * gib,
                Some(MemorySnapshot {
                    free: 4 * gib + 64 * mib - 1,
                    total: small_total,
                }),
            ),
            Err(Error::Admission(AdmissionError::Capacity(_)))
        ));

        // Overflowing backup request returns Capacity error instead of panicking.
        assert!(matches!(
            validate_level1_host_headroom(
                u64::MAX,
                Some(MemorySnapshot {
                    free: total,
                    total,
                }),
            ),
            Err(Error::Admission(AdmissionError::Capacity(_)))
        ));
    }

    #[test]
    fn planned_level1_backup_bytes_excludes_device_pool_and_avoids_double_counting_tuning_spans() {
        let fixed = vec![
            FixedVmmAllocation {
                name: "weights".into(),
                address: 0x10_0000,
                nbytes: 4096,
                pinned: false,
                preserve_in_level1: true,
                zero_on_level2_wake: false,
            },
            FixedVmmAllocation {
                name: "tiered_moe_device_pool".into(),
                address: 0x20_0000,
                nbytes: 16 << 20,
                pinned: false,
                preserve_in_level1: false,
                zero_on_level2_wake: true,
            },
            FixedVmmAllocation {
                name: "roce_counters".into(),
                address: 0x30_0000,
                nbytes: 4096,
                pinned: true,
                preserve_in_level1: false,
                zero_on_level2_wake: false,
            },
        ];
        // First span is inside `weights` (not double-counted); second is uncovered (+256 bytes).
        let tuning_spans = [
            TuningOutputSpan {
                address: 0x10_0100,
                nbytes: 128,
                replayed_on_cold_wake: false,
            },
            TuningOutputSpan {
                address: 0x40_0000,
                nbytes: 256,
                replayed_on_cold_wake: false,
            },
            TuningOutputSpan {
                address: 0x50_0000,
                nbytes: 0,
                replayed_on_cold_wake: false,
            },
        ];
        assert_eq!(planned_level1_backup_bytes(&fixed, &tuning_spans), 4096 + 256);
    }

    #[test]
    fn validate_ranks_host_headroom_skips_level2_and_idempotent_level1_and_sums_ranks() {
        let gib = 1u64 << 30;
        let total = 128 * gib;
        let headroom = flare_selene::offload::host_service_headroom_bytes(total);
        // Level 2 never requires host backups, even with zero free RAM or missing snapshot.
        assert!(
            validate_ranks_host_headroom([(None, 40 * gib)], SleepLevel::Level2, None).is_ok()
        );
        // Already sleeping at level 1 across all ranks skips preflight (idempotent L1 sleep).
        assert!(
            validate_ranks_host_headroom(
                [
                    (Some(SleepLevel::Level1), 40 * gib),
                    (Some(SleepLevel::Level1), 40 * gib),
                ],
                SleepLevel::Level1,
                Some(MemorySnapshot { free: 0, total }),
            )
            .is_ok()
        );
        // Mixed sleep states do NOT skip preflight.
        assert!(matches!(
            validate_ranks_host_headroom(
                [(Some(SleepLevel::Level1), 25 * gib), (None, 25 * gib)],
                SleepLevel::Level1,
                Some(MemorySnapshot {
                    free: 40 * gib,
                    total,
                }),
            ),
            Err(Error::Admission(AdmissionError::Capacity(_)))
        ));
        // Awake multi-rank backup requirements sum across ranks and fail closed on None.
        assert!(matches!(
            validate_ranks_host_headroom(
                [(None, 25 * gib), (None, 25 * gib)],
                SleepLevel::Level1,
                Some(MemorySnapshot {
                    free: 50 * gib + headroom - 1,
                    total,
                }),
            ),
            Err(Error::Admission(AdmissionError::Capacity(_)))
        ));
        assert!(
            validate_ranks_host_headroom(
                [(None, 25 * gib), (None, 25 * gib)],
                SleepLevel::Level1,
                Some(MemorySnapshot {
                    free: 50 * gib + headroom,
                    total,
                }),
            )
            .is_ok()
        );
        assert!(matches!(
            validate_ranks_host_headroom(
                [(None, 25 * gib), (None, 25 * gib)],
                SleepLevel::Level1,
                None,
            ),
            Err(Error::Admission(AdmissionError::Capacity(_)))
        ));
    }

    #[test]
    fn remaining_wake_tuning_budget_enforces_aggregate_deadline() {
        let now = Instant::now();
        let future = now + Duration::from_secs(12);
        assert_eq!(
            remaining_wake_tuning_budget(future, now),
            Some(Duration::from_secs(12))
        );
        assert_eq!(remaining_wake_tuning_budget(now, now), None);
        assert_eq!(remaining_wake_tuning_budget(now, future), None);
    }

    #[test]
    fn prepare_downgrade_tuning_spans_extracts_missing_spans_without_mutating_inputs() {
        let backups = vec![(0x1000, vec![1, 2, 3, 4, 5, 6, 7, 8])];
        let existing = vec![TuningBackupEntry {
            address: 0x1000,
            bytes: vec![1, 2],
            replayed_on_cold_wake: false,
        }];
        let spans = vec![
            TuningOutputSpan {
                address: 0x1000,
                nbytes: 2,
                replayed_on_cold_wake: false,
            },
            TuningOutputSpan {
                address: 0x1004,
                nbytes: 4,
                replayed_on_cold_wake: false,
            },
            TuningOutputSpan {
                address: 0x1004,
                nbytes: 4,
                replayed_on_cold_wake: false,
            },
            TuningOutputSpan {
                address: 0x2000,
                nbytes: 4,
                replayed_on_cold_wake: false,
            },
        ];
        let extracted = prepare_downgrade_tuning_spans(&spans, &existing, &backups).unwrap();
        assert_eq!(
            extracted,
            vec![TuningBackupEntry {
                address: 0x1004,
                bytes: vec![5, 6, 7, 8],
                replayed_on_cold_wake: false,
            }]
        );
        // Original backups and existing tuning slices remain untouched until commit.
        assert_eq!(backups[0].1.len(), 8);
        assert_eq!(existing.len(), 1);
    }

    #[test]
    fn aggregate_rank_sleep_status_fails_closed_on_mixed_rank_levels() {
        let awake = aggregate_rank_sleep_status([(None, 0, 0, 0), (None, 0, 0, 0)]);
        assert!(!awake.is_sleeping);
        assert_eq!(awake.level, None);

        let l1 = aggregate_rank_sleep_status([
            (Some(SleepLevel::Level1), 100, 10, 50),
            (Some(SleepLevel::Level1), 200, 20, 60),
        ]);
        assert!(l1.is_sleeping);
        assert_eq!(l1.level, Some(1));
        assert_eq!(l1.reclaimed_bytes, 300);
        assert_eq!(l1.kept_mapped_bytes, 30);
        assert_eq!(l1.host_backup_bytes, 110);

        let mixed_levels = aggregate_rank_sleep_status([
            (Some(SleepLevel::Level2), 100, 10, 0),
            (Some(SleepLevel::Level1), 200, 20, 60),
        ]);
        assert!(mixed_levels.is_sleeping);
        assert_eq!(mixed_levels.level, None);

        let mixed_awake = aggregate_rank_sleep_status([
            (Some(SleepLevel::Level1), 100, 10, 50),
            (None, 0, 0, 0),
        ]);
        assert!(mixed_awake.is_sleeping);
        assert_eq!(mixed_awake.level, None);
    }

    #[test]
    fn empty_rank_controller_rejects_sleep_and_wake() {
        let controller = ModelSleepController::new(Vec::new());
        assert!(!controller.status().is_sleeping);
        assert!(!controller.has_undrained_work());
        assert!(matches!(
            controller.validate(SleepLevel::Level1),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            controller.sleep(SleepLevel::Level1),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            controller.wake(),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
    }

    #[test]
    fn backup_rollback_poisons_and_fails_closed_when_worker_resume_fails() {
        let oom = Error::admission(AdmissionError::Capacity, "host backup OOM");
        let (err, poison) = finalize_backup_rollback("sleep backup", oom.clone(), Ok(()));
        assert!(!poison);
        assert!(matches!(err, Error::Admission(AdmissionError::Capacity(_))));

        let resume_err = invalid("cuGraphLaunch(persistent_worker) failed");
        let (err, poison) =
            finalize_backup_rollback("sleep backup", oom.clone(), Err(resume_err.clone()));
        assert!(poison);
        assert!(matches!(err, Error::Execution(_)));
        assert!(err.to_string().contains("sleep backup failed"));
        assert!(err.to_string().contains("worker resume rollback failed"));

        let (promo_err, promo_poison) =
            finalize_backup_rollback("progressive promotion", oom, Err(resume_err));
        assert!(promo_poison);
        assert!(promo_err.to_string().contains("progressive promotion failed"));
        assert!(!promo_err.to_string().contains("sleep backup failed"));

        // Non-poisoned CUDA OOM maps to retryable Capacity; poisoned OOM stays fatal.
        let cuda_oom = Error::Execution(ExecutionError::Driver(crate::error::CudaError {
            operation: "cuMemSetAccess".to_owned(),
            code: crate::runtime_core::driver::CUDA_ERROR_OUT_OF_MEMORY,
            name: "CUDA_ERROR_OUT_OF_MEMORY".to_owned(),
            description: "out of memory".to_owned(),
        }));
        assert!(matches!(
            map_non_poisoned_oom(cuda_oom.clone(), false, "staging backup", 0),
            Error::Admission(AdmissionError::Capacity(_))
        ));
        assert!(matches!(
            map_non_poisoned_oom(cuda_oom, true, "staging backup", 0),
            Error::Execution(ExecutionError::Driver(_))
        ));
    }

    #[test]
    fn shared_cache_chunk_properties_selects_tier_location_and_rejects_missing_host_location() {
        let device_props = AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location { kind: 1, device: 2 },
            windows: null_mut(),
            flags: [0; 8],
        };
        let host_loc = Location { kind: 3, device: 1 };

        let dev = shared_cache_chunk_properties(ChunkTier::Device, &device_props, Some(host_loc))
            .unwrap();
        assert_eq!(dev.location, device_props.location);
        assert_eq!(dev.kind, 1);

        let host = shared_cache_chunk_properties(ChunkTier::Host, &device_props, Some(host_loc))
            .unwrap();
        assert_eq!(host.location, host_loc);
        assert_eq!(host.kind, 1);

        let missing = shared_cache_chunk_properties(ChunkTier::Host, &device_props, None)
            .err()
            .expect("host chunk without host_location must fail");
        assert!(matches!(missing, Error::Execution(_)));
    }

    #[test]
    fn producer_tagged_level2_tuning_backups_preserve_overlapping_deferred_outputs_in_both_directions()
    {
        // Exercise all three overlap geometries between an early cold-wake producer and a
        // deferred producer sharing fixed device allocations:
        // 1. Partial overlap (`early` narrower than `deferred`): early=(0x1008, 8), deferred=(0x1000, 16)
        // 2. Contained overlap (`deferred` inside `early`): early=(0x2000, 16), deferred=(0x2008, 8)
        // 3. Exact alias (`early` and `deferred` identical span): early=(0x3000, 8), deferred=(0x3000, 8)
        let all_tuning_spans = vec![
            TuningOutputSpan {
                address: 0x1008,
                nbytes: 8,
                replayed_on_cold_wake: true,
            },
            TuningOutputSpan {
                address: 0x1000,
                nbytes: 16,
                replayed_on_cold_wake: false,
            },
            TuningOutputSpan {
                address: 0x2000,
                nbytes: 16,
                replayed_on_cold_wake: true,
            },
            TuningOutputSpan {
                address: 0x2008,
                nbytes: 8,
                replayed_on_cold_wake: false,
            },
            TuningOutputSpan {
                address: 0x3000,
                nbytes: 8,
                replayed_on_cold_wake: true,
            },
            TuningOutputSpan {
                address: 0x3000,
                nbytes: 8,
                replayed_on_cold_wake: false,
            },
        ];
        let fixed_allocs = vec![
            FixedVmmAllocation {
                name: "weights".into(),
                address: 0x1000,
                nbytes: 0x1000,
                pinned: false,
                preserve_in_level1: true,
                zero_on_level2_wake: false,
            },
            FixedVmmAllocation {
                name: "scratch_only".into(),
                address: 0x2000,
                nbytes: 0x2000,
                pinned: false,
                preserve_in_level1: false,
                zero_on_level2_wake: true,
            },
        ];

        // Level-1 backup accounts for `weights` (0x1000, covering 0x1000..0x2000) plus all
        // uncovered tuning spans in `scratch_only` (16 + 8 + 8 + 8 = 40 B), because level-1 wake
        // restores verbatim without re-running `cold_wake` graphs.
        assert_eq!(
            planned_level1_backup_bytes(&fixed_allocs, &all_tuning_spans),
            0x1000 + 16 + 8 + 8 + 8
        );

        let reload_plan = DeviceReloadPlan {
            source_path: PathBuf::new(),
            device_plan: DeviceLoadPlan::empty(),
            relocations: Vec::new(),
            capacity_target: None,
            tuning_output_spans: all_tuning_spans.clone(),
            cold_wake: None,
        };
        // Level-2 backup selection retains EVERY deferred span regardless of overlap/aliasing
        // with early cold-wake spans, and omits every early span.
        let level2_spans = reload_plan.level2_backup_tuning_spans();
        assert_eq!(
            level2_spans,
            vec![
                TuningOutputSpan {
                    address: 0x1000,
                    nbytes: 16,
                    replayed_on_cold_wake: false,
                },
                TuningOutputSpan {
                    address: 0x2008,
                    nbytes: 8,
                    replayed_on_cold_wake: false,
                },
                TuningOutputSpan {
                    address: 0x3000,
                    nbytes: 8,
                    replayed_on_cold_wake: false,
                },
            ]
        );

        // Simulate L1 -> L2 downgrade:
        // - `host_backups` covers 0x1000..0x2000 (0x1000..0x1010 has distinct deferred bytes)
        // - `existing_tuning` already holds the uncovered spans from `scratch_only`, including an
        //   early entry at (0x3000, 8) that aliases a deferred entry at (0x3000, 8), plus a
        //   deferred entry at (0x2008, 8) contained inside early (0x2000, 16).
        let mut weights_backup = vec![0u8; 0x1000];
        for (i, b) in weights_backup[..16].iter_mut().enumerate() {
            *b = 0xD0 + i as u8;
        }
        let host_backups = vec![(0x1000u64, weights_backup), (0x3000u64, vec![0xE7; 8])];
        let mut existing_tuning = vec![
            TuningBackupEntry {
                address: 0x2000,
                bytes: vec![0x11; 16],
                replayed_on_cold_wake: true,
            },
            TuningBackupEntry {
                address: 0x2008,
                bytes: vec![0x22; 8],
                replayed_on_cold_wake: false,
            },
            TuningBackupEntry {
                address: 0x3000,
                bytes: vec![0x33; 8],
                replayed_on_cold_wake: true,
            },
        ];

        // Even when passed unfiltered `all_tuning_spans`, `prepare_downgrade_tuning_spans` skips
        // `replayed_on_cold_wake == true`, does not let the early `(0x3000, 8)` shadow extraction
        // of the deferred `(0x3000, 8)`, and skips already-backed-up deferred `(0x2008, 8)`.
        let extracted =
            prepare_downgrade_tuning_spans(&all_tuning_spans, &existing_tuning, &host_backups)
                .unwrap();
        assert_eq!(
            extracted,
            vec![
                TuningBackupEntry {
                    address: 0x1000,
                    bytes: (0xD0u8..0xE0u8).collect(),
                    replayed_on_cold_wake: false,
                },
                TuningBackupEntry {
                    address: 0x3000,
                    bytes: vec![0xE7; 8],
                    replayed_on_cold_wake: false,
                },
            ]
        );

        // Commit L1->L2 downgrade: drop early entries by producer tag, append extracted deferred
        // entries — all three deferred outputs survive intact for post-cold-wake restore.
        existing_tuning.retain(|entry| !entry.replayed_on_cold_wake);
        existing_tuning.extend(extracted);
        assert_eq!(existing_tuning.len(), 3);
        assert!(existing_tuning.iter().all(|e| !e.replayed_on_cold_wake));
        assert_eq!(existing_tuning[0].address, 0x2008);
        assert_eq!(existing_tuning[0].bytes, vec![0x22; 8]);
        assert_eq!(existing_tuning[1].address, 0x1000);
        assert_eq!(existing_tuning[1].bytes, (0xD0u8..0xE0u8).collect::<Vec<_>>());
        assert_eq!(existing_tuning[2].address, 0x3000);
        assert_eq!(existing_tuning[2].bytes, vec![0xE7; 8]);

        // Deduplication in `prepare_downgrade_tuning_spans` matches exact `(address, nbytes)`:
        // neither same-address/different-length nor different-address/same-length spans are
        // conflated, while exact duplicates are extracted once.
        let dedup_spans = vec![
            TuningOutputSpan {
                address: 0x1000,
                nbytes: 16,
                replayed_on_cold_wake: false,
            },
            TuningOutputSpan {
                address: 0x1000,
                nbytes: 8,
                replayed_on_cold_wake: false,
            },
            TuningOutputSpan {
                address: 0x1020,
                nbytes: 16,
                replayed_on_cold_wake: false,
            },
            TuningOutputSpan {
                address: 0x1000,
                nbytes: 16,
                replayed_on_cold_wake: false,
            },
        ];
        let dedup_extracted =
            prepare_downgrade_tuning_spans(&dedup_spans, &[], &host_backups).unwrap();
        assert_eq!(dedup_extracted.len(), 3);
        assert_eq!(dedup_extracted[0].address, 0x1000);
        assert_eq!(dedup_extracted[0].bytes.len(), 16);
        assert_eq!(dedup_extracted[1].address, 0x1000);
        assert_eq!(dedup_extracted[1].bytes.len(), 8);
        assert_eq!(dedup_extracted[2].address, 0x1020);
        assert_eq!(dedup_extracted[2].bytes.len(), 16);
    }

    #[test]
    fn live_cuda_vmm_sleep_wake_async_transfer_replays_tuning_graph_and_resets_channel() {
        use std::io::Write;
        use std::sync::atomic::{AtomicU64, Ordering};

        use crate::async_transfer::{
            BOUNCE_HOST_OFFSET, ChannelConfig, ChannelState, ControlHeader, ExtentEntry,
            HEADER_BYTES, Opcode, Priority, TransferCommand, host_completions_offset,
            required_control_bytes,
        };
        use crate::runtime_core::driver::{
            Access, CU_DEVICE_ATTRIBUTE_INTEGRATED, CU_MEMHOSTREGISTER_DEVICEMAP, MemsetParams,
        };

        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        let mut device = 0i32;
        let mut context = null_mut();
        let mut integrated_attr = 0i32;
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(INTEGRATED)",
                    (driver.device_attribute)(
                        &mut integrated_attr,
                        CU_DEVICE_ATTRIBUTE_INTEGRATED,
                        device,
                    ),
                )
                .unwrap();
            driver
                .check("cuCtxCreate_v2", (driver.context_create)(&mut context, 0, device))
                .unwrap();
        }
        let integrated = integrated_attr != 0;

        // Allocate aligned fixed-VA CUDA VMM slabs:
        // - `weights` (preserve_in_level1 = true): static payload + device_completions + status_buffer
        // - `device_pool` (preserve_in_level1 = false, zero_on_level2_wake = true): reloadable pool
        let props = AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location { kind: 1, device },
            windows: null_mut(),
            flags: [0; 8],
        };
        let mut gran = 0usize;
        unsafe {
            driver
                .check(
                    "cuMemGetAllocationGranularity",
                    (driver.granularity)(&mut gran, &props, 1),
                )
                .unwrap();
        }
        let weights_bytes = gran.max(2 << 20);
        let pool_bytes = weights_bytes * 2;
        let total_va = weights_bytes + pool_bytes;
        let mut base_va = 0u64;
        unsafe {
            driver
                .check(
                    "cuMemAddressReserve",
                    (driver.reserve)(&mut base_va, total_va, gran, 0, 0),
                )
                .unwrap();
        }
        let weights_va = base_va;
        let pool_va = base_va + weights_bytes as u64;
        let dev_comp_va = weights_va + 4096;
        let status_va = weights_va + 8192;

        let map_slab = |va: u64, nbytes: usize| unsafe {
            let mut physical = 0u64;
            driver
                .check(
                    "cuMemCreate(test)",
                    (driver.physical_create)(&mut physical, nbytes, &props, 0),
                )
                .unwrap();
            let mapped = (driver.map)(va, nbytes, 0, physical, 0);
            (driver.physical_release)(physical);
            driver.check("cuMemMap(test)", mapped).unwrap();
            let access = Access {
                location: Location { kind: 1, device },
                flags: 3,
            };
            driver
                .check(
                    "cuMemSetAccess(test)",
                    (driver.access)(va, nbytes, &access, 1),
                )
                .unwrap();
            driver
                .check("cuMemsetD8_v2(test)", (driver.zero)(va, 0, nbytes))
                .unwrap();
        };
        map_slab(weights_va, weights_bytes);
        map_slab(pool_va, pool_bytes);

        // Write a known static payload pattern at `weights_va..weights_va + 4096`.
        let static_pattern: Vec<u8> = (0..4096usize).map(|i| ((i * 37) ^ 0x5A) as u8).collect();
        unsafe {
            driver
                .check(
                    "cuMemcpyHtoD_v2(static_pattern)",
                    (driver.upload)(weights_va, static_pattern.as_ptr().cast(), static_pattern.len()),
                )
                .unwrap();
            driver.check("cuCtxSynchronize", (driver.context_sync)()).unwrap();
        }

        // Create a real O_DIRECT extent file with two 64 KiB extents.
        let dir = std::env::temp_dir().join(format!("flare-vmm-sleep-async-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("extents.bin");
        let extent_bytes = 64 * 1024usize;
        let ext0: Vec<u8> = (0..extent_bytes).map(|i| (0x11u8).wrapping_add(i as u8)).collect();
        let ext1: Vec<u8> = (0..extent_bytes).map(|i| (0x99u8).wrapping_add(i as u8)).collect();
        {
            let mut f = std::fs::File::create(&file_path).unwrap();
            f.write_all(&ext0).unwrap();
            f.write_all(&ext1).unwrap();
            f.sync_all().unwrap();
        }
        let opened_file = {
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::fs::OpenOptionsExt;
                std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(&file_path)
                    .unwrap()
            }
            #[cfg(not(target_os = "linux"))]
            {
                std::fs::File::open(&file_path).unwrap()
            }
        };
        let io_backend =
            crate::async_transfer::io_backend::from_direct_files(vec![opened_file]).unwrap();

        // Map and CUDA-register the AsyncTransfer control region.
        let ring_capacity = 32u32;
        let completion_slots = 16u32;
        let ctrl_bytes = required_control_bytes(ring_capacity, completion_slots).unwrap() as usize;
        let ctrl_alloc_bytes = ctrl_bytes.next_multiple_of(4096);
        let ctrl_addr = crate::os::map_host(ctrl_alloc_bytes).unwrap();
        unsafe {
            driver
                .check(
                    "cuMemHostRegister_v2(ctrl)",
                    (driver.host_register)(
                        ctrl_addr as Handle,
                        ctrl_alloc_bytes,
                        CU_MEMHOSTREGISTER_DEVICEMAP,
                    ),
                )
                .unwrap();
        }
        let channel = unsafe {
            AsyncTransferRuntime::new(
                ChannelConfig {
                    name: "test_pool".into(),
                    rank: 0,
                    device_pool_base: pool_va,
                    device_pool_bytes: pool_bytes as u64,
                    host_pool_bytes: 0,
                    control_address: ctrl_addr,
                    control_bytes: ctrl_bytes,
                    device_completions_base: dev_comp_va,
                    completion_slots,
                    ring_capacity,
                    alignment: 4096,
                    extents: vec![
                        ExtentEntry {
                            file_index: 0,
                            offset: 0,
                            nbytes: extent_bytes as u64,
                        },
                        ExtentEntry {
                            file_index: 0,
                            offset: extent_bytes as u64,
                            nbytes: extent_bytes as u64,
                        },
                    ],
                },
                Arc::clone(&driver),
                context,
                device,
                io_backend,
            )
            .unwrap()
        };
        channel.start().unwrap();

        // Build real CUDA graph executables with `cuGraphAddMemsetNode`:
        // - `good_exec`: writes `0` to `status_va` (device) and fills `pool_va..+4096` with `0xA5`.
        // - `mapped_host_exec`: writes `0` to an unaligned `MappedHost` status word (proving
        //   `cuMemcpyHtoDAsync_v2`/`cuMemcpyDtoHAsync_v2` support non-device, unaligned statuses
        //   and multi-graph aggregate-deadline replay).
        // - `bad_exec`: writes `7` to `status_va`.
        let status_host_va = crate::os::map_host(4096).unwrap();
        unsafe {
            driver
                .check(
                    "cuMemHostRegister_v2(status_host)",
                    (driver.host_register)(
                        status_host_va as Handle,
                        4096,
                        CU_MEMHOSTREGISTER_DEVICEMAP,
                    ),
                )
                .unwrap();
        }
        let unaligned_host_status_va = (status_host_va as u64) + 2;
        let build_memset_graph =
            |dest_status_va: u64, status_val: u32, byte_memset: bool, write_pool_marker: bool| -> Handle {
                unsafe {
                    let mut graph = null_mut();
                    driver
                        .check("cuGraphCreate", (driver.graph_create)(&mut graph, 0))
                        .unwrap();
                    let mut status_node = null_mut();
                    let status_params = if byte_memset {
                        MemsetParams {
                            destination: dest_status_va,
                            pitch: 4,
                            value: status_val,
                            element_size: 1,
                            width: 4,
                            height: 1,
                        }
                    } else {
                        MemsetParams {
                            destination: dest_status_va,
                            pitch: 4,
                            value: status_val,
                            element_size: 4,
                            width: 1,
                            height: 1,
                        }
                    };
                    driver
                        .check(
                            "cuGraphAddMemsetNode(status)",
                            (driver.graph_memset)(
                                &mut status_node,
                                graph,
                                std::ptr::null(),
                                0,
                                &status_params,
                                context,
                            ),
                        )
                        .unwrap();
                    if write_pool_marker {
                        let mut marker_node = null_mut();
                        let marker_params = MemsetParams {
                            destination: pool_va,
                            pitch: 4096,
                            value: 0xA5,
                            element_size: 1,
                            width: 4096,
                            height: 1,
                        };
                        driver
                            .check(
                                "cuGraphAddMemsetNode(marker)",
                                (driver.graph_memset)(
                                    &mut marker_node,
                                    graph,
                                    std::ptr::null(),
                                    0,
                                    &marker_params,
                                    context,
                                ),
                            )
                            .unwrap();
                    }
                    let mut exec = null_mut();
                    driver
                        .check(
                            "cuGraphInstantiateWithFlags",
                            (driver.graph_instantiate)(&mut exec, graph, 0),
                        )
                        .unwrap();
                    driver
                        .check("cuGraphDestroy", (driver.graph_destroy)(graph))
                        .unwrap();
                    exec
                }
            };
        let good_exec = build_memset_graph(status_va, 0, false, true);
        let mapped_host_exec = build_memset_graph(unaligned_host_status_va, 0, true, false);
        let bad_exec = build_memset_graph(status_va, 7, false, false);

        let mut active_mappings = HashMap::new();
        active_mappings.insert("weights".into(), vec![(weights_va, weights_bytes)]);
        active_mappings.insert("device_pool".into(), vec![(pool_va, pool_bytes)]);
        let mut allocation_bases = HashMap::new();
        allocation_bases.insert("weights".into(), weights_va);
        allocation_bases.insert("device_pool".into(), pool_va);

        let vmm = Arc::new(Mutex::new(RankVmmState {
            driver: Arc::clone(&driver),
            context,
            execution_context: context,
            device,
            rank: 0,
            integrated,
            host_vmm: false,
            compute_partition: None,
            multi_host: false,
            peer_readers: HashMap::new(),
            persistent_worker: None,
            async_transfers: vec![Arc::clone(&channel)],
            wake_tuning_graphs: vec![
                WakeTuningGraph {
                    name: "test_pool_init".into(),
                    executable: good_exec,
                    status_address: status_va,
                },
                WakeTuningGraph {
                    name: "test_host_status_init".into(),
                    executable: mapped_host_exec,
                    status_address: unaligned_host_status_va,
                },
            ],
            surviving_modules: HashMap::new(),
            has_non_vmm_device_allocations: false,
            fixed_allocations: vec![
                FixedVmmAllocation {
                    name: "device_pool".into(),
                    address: pool_va,
                    nbytes: pool_bytes,
                    pinned: false,
                    preserve_in_level1: false,
                    zero_on_level2_wake: true,
                },
                FixedVmmAllocation {
                    name: "weights".into(),
                    address: weights_va,
                    nbytes: weights_bytes,
                    pinned: false,
                    preserve_in_level1: true,
                    zero_on_level2_wake: false,
                },
            ],
            shared_cache: None,
            balloon_plan: None,
            unmapped_balloon_chunks: HashSet::new(),
            allocation_bases,
            reload_plan: if integrated {
                let weights_path = dir.join("weights.bin");
                {
                    let mut wf = std::fs::File::create(&weights_path).unwrap();
                    wf.write_all(&static_pattern).unwrap();
                    wf.sync_all().unwrap();
                }
                let wf = std::sync::Arc::new(std::fs::File::open(&weights_path).unwrap());
                let mut device_plan =
                    payload::test_device_load_plan(wf, 0, weights_va, static_pattern.len());
                device_plan.rebind_to_direct().unwrap();
                Some(DeviceReloadPlan {
                    source_path: weights_path,
                    device_plan,
                    relocations: Vec::new(),
                    capacity_target: None,
                    tuning_output_spans: Vec::new(),
                    cold_wake: None,
                })
            } else {
                None
            },
            active_mappings,
            sleeping_level: None,
            sleeping_level1_backing: None,
            poisoned: false,
            undrained_wake_work: false,
            reclaimed_bytes: 0,
            kept_mapped_bytes: 0,
            host_backup_bytes: 0,
            host_backups: Vec::new(),
            host_vmm_backups: Vec::new(),
            host_vmm_location: None,
            host_vmm_alignment: 0,
            progressive_chunks: ProgressiveChunkTracker::default(),
            promotion_staging: None,
            tuning_backups: Vec::new(),
        }));
        let controller = ModelSleepController::new(vec![Arc::downgrade(&vmm)]);
        assert!(!controller.has_undrained_work());

        let host_comp_off = host_completions_offset(ring_capacity).unwrap() as usize;
        let read_host_comp = |slot: u32| -> u64 {
            unsafe {
                let p = (ctrl_addr + host_comp_off) as *const AtomicU64;
                (*p.add(slot as usize)).load(Ordering::Acquire)
            }
        };
        let read_dev_comp = |slot: u32| -> u64 {
            let mut raw = [0u8; 8];
            unsafe {
                driver
                    .check("cuCtxSetCurrent", (driver.context_set)(context))
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH_v2(dev_comp)",
                        (driver.download)(raw.as_mut_ptr().cast(), dev_comp_va + u64::from(slot) * 8, 8),
                    )
                    .unwrap();
            }
            u64::from_le_bytes(raw)
        };
        let push_cmd = |cmd: TransferCommand| unsafe {
            let hdr = &*(ctrl_addr as *const ControlHeader);
            let tail = hdr.cmd_tail.load(Ordering::Relaxed);
            let slot_ptr = ((ctrl_addr + HEADER_BYTES) as *mut TransferCommand)
                .add((tail & (ring_capacity as u64 - 1)) as usize);
            std::ptr::write_volatile(slot_ptr, cmd);
            hdr.cmd_tail.store(tail + 1, Ordering::Release);
        };

        if integrated {
            // Integrated GPUs must reject level-1 sleep up front without mutating state.
            let err = controller.validate(SleepLevel::Level1).unwrap_err();
            assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));
            assert!(err.to_string().contains("level=2"), "{err}");
            assert!(controller.sleep(SleepLevel::Level1).is_err());
        }
        let active_level = if integrated {
            SleepLevel::Level2
        } else {
            SleepLevel::Level1
        };
        {
            // 1. Pre-sleep demand transfer into DEVICE_POOL with cookie 500 and epoch 5.
            unsafe {
                let hdr = &*(ctrl_addr as *const ControlHeader);
                hdr.active_epoch.store(5, Ordering::Release);
            }
            push_cmd(TransferCommand {
                opcode: Opcode::DiskToDev as u32,
                priority: Priority::Demand as u32,
                extent_id: 0,
                completion_slot: 1,
                host_offset: BOUNCE_HOST_OFFSET,
                device_offset: 65536,
                nbytes: extent_bytes as u64,
                epoch: 5,
                signal_value: 500,
                _reserved: 0,
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while read_host_comp(1) < 500 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_micros(50));
            }
            assert_eq!(read_host_comp(1), 500);
            assert_eq!(read_dev_comp(1), 500);

            // 2. Sleep: level 1 on discrete GPUs (host backup of weights only), level 2 on
            //    unified-memory integrated GPUs (zero host backup, direct-I/O reload on wake).
            let slept = controller.sleep(active_level).unwrap();
            assert_eq!(slept.level, active_level.as_u8());
            assert_eq!(
                slept.host_backup_bytes,
                if integrated { 0 } else { weights_bytes as u64 }
            );
            assert_eq!(slept.reclaimed_bytes, (weights_bytes + pool_bytes) as u64);
            assert_eq!(channel.state(), ChannelState::Idle);

            // 3. Wake: remaps VMM, restores static weights, zeroes DEVICE_POOL + device_completions,
            //    resets ControlHeader ring/epoch/host_completions, restarts channel, and replays
            //    `test_pool_init` (writing 0xA5 into pool_va..+4096 and status = 0).
            let woke = controller.wake().unwrap();
            assert_eq!(woke.restored_bytes, (weights_bytes + pool_bytes) as u64);
            assert_eq!(channel.state(), ChannelState::Running);

            unsafe {
                let hdr = &*(ctrl_addr as *const ControlHeader);
                assert_eq!(hdr.cmd_tail.load(Ordering::Acquire), 0);
                assert_eq!(hdr.cmd_head.load(Ordering::Acquire), 0);
                assert_eq!(hdr.active_epoch.load(Ordering::Acquire), 0);
            }
            assert_eq!(read_host_comp(1), 0);
            assert_eq!(read_dev_comp(1), 0);
            assert_eq!(channel.snapshot().completed_cmds, 1);

            // Verify static weights survived, pool marker was written by replayed tuning graph,
            // and the prior extent region at offset 65536 was zeroed on wake.
            let mut weights_readback = vec![0u8; static_pattern.len()];
            let mut marker_readback = vec![0u8; 4096];
            let mut zero_readback = vec![1u8; extent_bytes];
            unsafe {
                driver
                    .check("cuCtxSetCurrent", (driver.context_set)(context))
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH_v2(weights)",
                        (driver.download)(
                            weights_readback.as_mut_ptr().cast(),
                            weights_va,
                            weights_readback.len(),
                        ),
                    )
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH_v2(marker)",
                        (driver.download)(
                            marker_readback.as_mut_ptr().cast(),
                            pool_va,
                            marker_readback.len(),
                        ),
                    )
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH_v2(pool_zero)",
                        (driver.download)(
                            zero_readback.as_mut_ptr().cast(),
                            pool_va + 65536,
                            zero_readback.len(),
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(weights_readback, static_pattern);
            assert!(marker_readback.iter().all(|&b| b == 0xA5));
            assert!(zero_readback.iter().all(|&b| b == 0));

            // 4. Post-wake demand transfer with LOWER cookie (42 < 500) and LOWER epoch (1 < 5)
            //    must complete cleanly and write extent 1 bytes into remapped DEVICE_POOL.
            push_cmd(TransferCommand {
                opcode: Opcode::DiskToDev as u32,
                priority: Priority::Prefetch as u32,
                extent_id: 1,
                completion_slot: 1,
                host_offset: BOUNCE_HOST_OFFSET,
                device_offset: 65536,
                nbytes: extent_bytes as u64,
                epoch: 1,
                signal_value: 42,
                _reserved: 0,
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while read_host_comp(1) < 42 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_micros(50));
            }
            assert_eq!(read_host_comp(1), 42);
            assert_eq!(read_dev_comp(1), 42);
            assert_eq!(channel.snapshot().completed_cmds, 2);
            assert_eq!(channel.snapshot().canceled_cmds, 0);

            let mut ext1_readback = vec![0u8; extent_bytes];
            unsafe {
                driver
                    .check("cuCtxSetCurrent", (driver.context_set)(context))
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH_v2(ext1)",
                        (driver.download)(
                            ext1_readback.as_mut_ptr().cast(),
                            pool_va + 65536,
                            ext1_readback.len(),
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(ext1_readback, ext1);

            // 5. Nonzero wake tuning status fails wake cleanly and poisons the controller.
            vmm.lock().unwrap().wake_tuning_graphs[0].executable = bad_exec;
            controller.sleep(active_level).unwrap();
            let err = controller.wake().unwrap_err();
            assert!(matches!(err, Error::Execution(ExecutionError::Worker(_))));
            assert!(err.to_string().contains("failed with status 7"), "{err}");
            assert!(controller.validate(active_level).is_err());
            assert!(controller.wake().is_err());
        }

        // Verify undrained wake work propagates through `ModelSleepController::has_undrained_work`.
        assert!(!controller.has_undrained_work());
        vmm.lock().unwrap().undrained_wake_work = true;
        assert!(controller.has_undrained_work());
        vmm.lock().unwrap().undrained_wake_work = false;
        assert!(!controller.has_undrained_work());

        // Clean teardown in strict order: stop channel -> invalidate control -> detach VMM -> unmap -> destroy.
        channel.stop().unwrap();
        channel.invalidate_control();
        let remaining = vmm.lock().unwrap().take_teardown_mappings();
        assert!(vmm.lock().unwrap().poisoned);
        assert!(vmm.lock().unwrap().wake_tuning_graphs.is_empty());
        unsafe {
            driver
                .check("cuCtxSetCurrent", (driver.context_set)(context))
                .unwrap();
            for (addr, len) in remaining {
                let _ = (driver.unmap)(addr, len);
            }
            let _ = (driver.executable_destroy)(bad_exec);
            let _ = (driver.executable_destroy)(mapped_host_exec);
            let _ = (driver.executable_destroy)(good_exec);
            let _ = (driver.release_address)(base_va, total_va);
            let _ = (driver.host_unregister)(status_host_va as Handle);
            crate::os::unmap_host(status_host_va, 4096);
            let _ = (driver.host_unregister)(ctrl_addr as Handle);
            crate::os::unmap_host(ctrl_addr, ctrl_alloc_bytes);
            let _ = (driver.context_destroy)(context);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_cuda_vmm_sleep_wake_multihost_async_transfers_roundtrip() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        use crate::async_transfer::{
            BOUNCE_HOST_OFFSET, ChannelConfig, ChannelState, ControlHeader, ExtentEntry,
            HEADER_BYTES, Opcode, Priority, TransferCommand, host_completions_offset,
            required_control_bytes,
        };
        use crate::execution::{
            AsyncTransferHealth, BufferDescriptor, CollectiveHandle, CollectiveTransport, Dtype,
            ExecutionManifest, GraphDescriptor, GraphKind, InputBinding, RankStream, SamplingMode,
            TensorParallelExecutor, TunedBinding, TuningGraphDescriptor, serve_rank_with_sleep,
        };
        use crate::runtime_core::driver::{
            Access, CU_DEVICE_ATTRIBUTE_INTEGRATED, CU_MEMHOSTREGISTER_DEVICEMAP,
            CU_MEMHOSTREGISTER_PORTABLE, KernelParams,
        };
        use std::ffi::CString;
        use std::io::Write;
        use std::sync::atomic::{AtomicU64, AtomicUsize};

        // Real cross-GPU collective PTX kernels executed inside captured CUDA graphs:
        // - `collective_tune_allreduce` reads the rank's remapped VMM weights, synchronizes with
        //   the peer GPU over a `.sys` release/acquire epoch barrier, sums both ranks' weight
        //   words, writes the epoch-mixed result into remapped VMM `device_pool`, and signals 0.
        // - `collective_decode_step` reads the post-wake tuning output at `pool[0]` and the
        //   post-wake AsyncTransfer payload at `pool[65536]`, performs a cross-GPU `.sys` barrier
        //   and allreduce with the peer GPU, and stamps the live completion record slot.
        const COLLECTIVE_PTX: &str = "\
.version 7.0
.target sm_80
.address_size 64
.visible .entry collective_tune_allreduce(
    .param .u64 p_weights,
    .param .u64 p_pool,
    .param .u64 p_status,
    .param .u64 p_my_slot,
    .param .u64 p_peer_slot,
    .param .u32 p_barrier
) {
    .reg .pred %p, %use_bar;
    .reg .u32 %w, %ep, %peer_ep, %peer_val, %sum, %bar;
    .reg .u64 %weights, %pool, %status, %my, %peer;
    ld.param.u64 %weights, [p_weights];
    ld.param.u64 %pool, [p_pool];
    ld.param.u64 %status, [p_status];
    ld.param.u64 %my, [p_my_slot];
    ld.param.u64 %peer, [p_peer_slot];
    ld.param.u32 %bar, [p_barrier];

    ld.global.u32 %w, [%weights];
    ld.acquire.sys.global.u32 %ep, [%my];
    add.u32 %ep, %ep, 1;
    st.relaxed.sys.global.u32 [%my + 4], %w;
    st.release.sys.global.u32 [%my], %ep;

    setp.ne.u32 %use_bar, %bar, 0;
    @!%use_bar bra skip_wait;
wait_peer:
    ld.acquire.sys.global.u32 %peer_ep, [%peer];
    setp.lt.u32 %p, %peer_ep, %ep;
    @%p bra wait_peer;
    ld.relaxed.sys.global.u32 %peer_val, [%peer + 4];
    add.u32 %sum, %w, %peer_val;
    bra write_out;
skip_wait:
    mov.u32 %sum, %w;
write_out:
    xor.b32 %sum, %sum, %ep;
    st.global.u32 [%pool], %sum;
    st.global.u32 [%status], 0;
    ret;
}

.visible .entry collective_decode_step(
    .param .u64 p_pool,
    .param .u64 p_frame_idx,
    .param .u64 p_seq,
    .param .u64 p_records,
    .param .u64 p_slot_bytes,
    .param .u64 p_my_slot,
    .param .u64 p_peer_slot,
    .param .u32 p_barrier
) {
    .reg .pred %p, %use_bar;
    .reg .u32 %tuned, %xfer, %mix, %ep, %peer_ep, %peer_mix, %comb, %bar, %slot;
    .reg .u64 %pool, %fi, %sp, %rp, %sbytes, %my, %peer, %seq, %slot64, %off, %base, %tok, %zero, %one, %neg1;
    ld.param.u64 %pool, [p_pool];
    ld.param.u64 %fi, [p_frame_idx];
    ld.param.u64 %sp, [p_seq];
    ld.param.u64 %rp, [p_records];
    ld.param.u64 %sbytes, [p_slot_bytes];
    ld.param.u64 %my, [p_my_slot];
    ld.param.u64 %peer, [p_peer_slot];
    ld.param.u32 %bar, [p_barrier];

    ld.global.u32 %tuned, [%pool];
    ld.global.u32 %xfer, [%pool + 65536];
    xor.b32 %mix, %tuned, %xfer;

    ld.acquire.sys.global.u32 %ep, [%my];
    add.u32 %ep, %ep, 1;
    st.relaxed.sys.global.u32 [%my + 4], %mix;
    st.release.sys.global.u32 [%my], %ep;

    setp.ne.u32 %use_bar, %bar, 0;
    @!%use_bar bra skip_wait;
wait_peer:
    ld.acquire.sys.global.u32 %peer_ep, [%peer];
    setp.lt.u32 %p, %peer_ep, %ep;
    @%p bra wait_peer;
    ld.relaxed.sys.global.u32 %peer_mix, [%peer + 4];
    add.u32 %comb, %mix, %peer_mix;
    bra stamp;
skip_wait:
    mov.u32 %comb, %mix;
stamp:
    and.b32 %comb, %comb, 0x7fffffff;
    cvt.u64.u32 %tok, %comb;
    ld.global.u32 %slot, [%fi];
    ld.global.u64 %seq, [%sp];
    cvt.u64.u32 %slot64, %slot;
    mul.lo.u64 %off, %slot64, %sbytes;
    add.u64 %base, %rp, %off;
    mov.u64 %zero, 0;
    mov.u64 %one, 1;
    mov.u64 %neg1, 0xffffffffffffffff;
    st.global.u64 [%base + 0], %one;
    st.global.u64 [%base + 8], %seq;
    st.global.u64 [%base + 16], %one;
    st.global.u64 [%base + 24], %one;
    st.global.u64 [%base + 32], %tok;
    st.global.u64 [%base + 40], %one;
    st.global.u64 [%base + 48], %zero;
    st.global.u64 [%base + 56], %zero;
    st.global.u64 [%base + 64], %one;
    st.global.u64 [%base + 72], %zero;
    st.global.u64 [%base + 80], %zero;
    st.global.u64 [%base + 88], %zero;
    st.global.u64 [%base + 96], %zero;
    st.global.u64 [%base + 104], %zero;
    st.global.u64 [%base + 112], %zero;
    st.global.u64 [%base + 120], %one;
    st.global.u64 [%base + 128], %tok;
    st.global.u64 [%base + 136], %neg1;
    st.global.u64 [%base + 144], %neg1;
    st.global.u64 [%base + 152], %neg1;
    st.global.u64 [%base + 160], %neg1;
    st.global.u64 [%base + 168], %neg1;
    st.global.u64 [%base + 176], %neg1;
    st.global.u64 [%base + 184], %neg1;
    ret;
}
";

        struct TrackingCollectives {
            check_running_calls: AtomicUsize,
            health_calls: AtomicUsize,
        }
        impl CollectiveTransport for TrackingCollectives {
            fn check_running(&self) -> Result<()> {
                self.check_running_calls.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
            fn health(&self) -> Result<()> {
                self.health_calls.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
        }

        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        let mut device_count = 0i32;
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver
                .check("cuDeviceGetCount", (driver.device_count)(&mut device_count))
                .unwrap();
        }
        assert!(device_count >= 1);
        let two_gpu_collective = device_count >= 2;
        if std::env::var_os("FLARE_RUN_TP_CUDA_TESTS").as_deref()
            == Some(std::ffi::OsStr::new("1"))
        {
            assert!(
                two_gpu_collective,
                "FLARE_RUN_TP_CUDA_TESTS=1 requires >= 2 visible CUDA devices"
            );
        }
        let coll_addr = crate::os::map_host(4096).unwrap();
        unsafe {
            std::ptr::write_bytes(coll_addr as *mut u8, 0, 4096);
        }

        let dir = std::env::temp_dir().join(format!(
            "flare-vmm-sleep-multihost-async-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("extents.bin");
        let extent_bytes = 64 * 1024usize;
        let ext0: Vec<u8> = (0..extent_bytes).map(|i| (0x11u8).wrapping_add(i as u8)).collect();
        let ext1: Vec<u8> = (0..extent_bytes).map(|i| (0x99u8).wrapping_add(i as u8)).collect();
        {
            let mut f = std::fs::File::create(&file_path).unwrap();
            f.write_all(&ext0).unwrap();
            f.write_all(&ext1).unwrap();
            f.sync_all().unwrap();
        }

        struct RankFixture {
            driver: Arc<Driver>,
            context: Handle,
            integrated: bool,
            base_va: u64,
            total_va: usize,
            weights_va: u64,
            pool_va: u64,
            ctrl_addr: usize,
            ctrl_alloc_bytes: usize,
            ring_capacity: u32,
            module: Handle,
            tuning_exec: Handle,
            decode_exec: Handle,
            channel: Arc<AsyncTransferRuntime>,
            vmm: Arc<Mutex<RankVmmState>>,
            controller: Arc<ModelSleepController>,
            collectives: Arc<TrackingCollectives>,
            manifest: ExecutionManifest,
            static_pattern: Vec<u8>,
        }

        let build_rank = |rank: usize| -> RankFixture {
            let ordinal = if device_count >= 2 { rank as i32 } else { 0 };
            let mut device = 0i32;
            let mut context = null_mut();
            let mut integrated_attr = 0i32;
            unsafe {
                driver
                    .check("cuDeviceGet", (driver.device)(&mut device, ordinal))
                    .unwrap();
                driver
                    .check(
                        "cuDeviceGetAttribute(INTEGRATED)",
                        (driver.device_attribute)(
                            &mut integrated_attr,
                            CU_DEVICE_ATTRIBUTE_INTEGRATED,
                            device,
                        ),
                    )
                    .unwrap();
                driver
                    .check(
                        "cuCtxCreate_v2",
                        (driver.context_create)(&mut context, 0, device),
                    )
                    .unwrap();
            }
            let integrated = integrated_attr != 0;
            let props = AllocationProperties {
                kind: 1,
                handles: 0,
                location: Location { kind: 1, device },
                windows: null_mut(),
                flags: [0; 8],
            };
            let mut gran = 0usize;
            unsafe {
                driver
                    .check(
                        "cuMemGetAllocationGranularity",
                        (driver.granularity)(&mut gran, &props, 1),
                    )
                    .unwrap();
            }
            let weights_bytes = gran.max(2 << 20);
            let pool_bytes = weights_bytes;
            let total_va = weights_bytes + pool_bytes;
            let mut base_va = 0u64;
            unsafe {
                driver
                    .check(
                        "cuMemAddressReserve",
                        (driver.reserve)(&mut base_va, total_va, gran, 0, 0),
                    )
                    .unwrap();
            }
            let weights_va = base_va;
            let pool_va = base_va + weights_bytes as u64;
            let dev_comp_va = weights_va + 4096;
            let status_va = weights_va + 8192;
            let choice_va = weights_va + 12288;
            let completion_va = weights_va + 16384;
            let frame_index_va = weights_va + 24576;
            let submission_seq_va = weights_va + 28672;

            let map_slab = |va: u64, nbytes: usize| unsafe {
                let mut physical = 0u64;
                driver
                    .check(
                        "cuMemCreate(test)",
                        (driver.physical_create)(&mut physical, nbytes, &props, 0),
                    )
                    .unwrap();
                let mapped = (driver.map)(va, nbytes, 0, physical, 0);
                (driver.physical_release)(physical);
                driver.check("cuMemMap(test)", mapped).unwrap();
                let access = Access {
                    location: Location { kind: 1, device },
                    flags: 3,
                };
                driver
                    .check(
                        "cuMemSetAccess(test)",
                        (driver.access)(va, nbytes, &access, 1),
                    )
                    .unwrap();
                driver
                    .check("cuMemsetD8_v2(test)", (driver.zero)(va, 0, nbytes))
                    .unwrap();
            };
            map_slab(weights_va, weights_bytes);
            map_slab(pool_va, pool_bytes);

            let static_pattern: Vec<u8> = (0..4096usize)
                .map(|i| ((i * 37 + rank * 13) ^ 0x5A) as u8)
                .collect();
            unsafe {
                driver
                    .check(
                        "cuMemcpyHtoD_v2(static)",
                        (driver.upload)(
                            weights_va,
                            static_pattern.as_ptr().cast(),
                            static_pattern.len(),
                        ),
                    )
                    .unwrap();
                driver.check("cuCtxSynchronize", (driver.context_sync)()).unwrap();
            }

            let opened_file = {
                #[cfg(target_os = "linux")]
                {
                    use std::os::unix::fs::OpenOptionsExt;
                    std::fs::OpenOptions::new()
                        .read(true)
                        .custom_flags(libc::O_DIRECT)
                        .open(&file_path)
                        .unwrap()
                }
                #[cfg(not(target_os = "linux"))]
                {
                    std::fs::File::open(&file_path).unwrap()
                }
            };
            let io_backend =
                crate::async_transfer::io_backend::from_direct_files(vec![opened_file]).unwrap();
            let ring_capacity = 32u32;
            let completion_slots = 16u32;
            let ctrl_bytes = required_control_bytes(ring_capacity, completion_slots).unwrap() as usize;
            let ctrl_alloc_bytes = ctrl_bytes.next_multiple_of(4096);
            let ctrl_addr = crate::os::map_host(ctrl_alloc_bytes).unwrap();
            unsafe {
                driver
                    .check(
                        "cuMemHostRegister_v2(ctrl)",
                        (driver.host_register)(
                            ctrl_addr as Handle,
                            ctrl_alloc_bytes,
                            CU_MEMHOSTREGISTER_DEVICEMAP,
                        ),
                    )
                    .unwrap();
            }
            let channel = unsafe {
                AsyncTransferRuntime::new(
                    ChannelConfig {
                        name: "test_pool".into(),
                        rank,
                        device_pool_base: pool_va,
                        device_pool_bytes: pool_bytes as u64,
                        host_pool_bytes: 0,
                        control_address: ctrl_addr,
                        control_bytes: ctrl_bytes,
                        device_completions_base: dev_comp_va,
                        completion_slots,
                        ring_capacity,
                        alignment: 4096,
                        extents: vec![
                            ExtentEntry {
                                file_index: 0,
                                offset: 0,
                                nbytes: extent_bytes as u64,
                            },
                            ExtentEntry {
                                file_index: 0,
                                offset: extent_bytes as u64,
                                nbytes: extent_bytes as u64,
                            },
                        ],
                    },
                    Arc::clone(&driver),
                    context,
                    device,
                    io_backend,
                )
                .unwrap()
            };
            channel.start().unwrap();

            let mut coll_dev = 0u64;
            let mut module = null_mut();
            let mut tune_fn = null_mut();
            let mut decode_fn = null_mut();
            let ptx_c = CString::new(COLLECTIVE_PTX).unwrap();
            let tune_c = CString::new("collective_tune_allreduce").unwrap();
            let decode_c = CString::new("collective_decode_step").unwrap();
            unsafe {
                if rank == 0 {
                    driver
                        .check(
                            "cuMemHostRegister_v2(coll)",
                            (driver.host_register)(
                                coll_addr as Handle,
                                4096,
                                CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP,
                            ),
                        )
                        .unwrap();
                }
                driver
                    .check(
                        "cuMemHostGetDevicePointer_v2(coll)",
                        (driver.host_device)(&mut coll_dev, coll_addr as Handle, 0),
                    )
                    .unwrap();
                driver
                    .check(
                        "cuModuleLoadData(collective)",
                        (driver.module_load)(&mut module, ptx_c.as_ptr().cast()),
                    )
                    .unwrap();
                driver
                    .check(
                        "cuModuleGetFunction(collective_tune_allreduce)",
                        (driver.function)(&mut tune_fn, module, tune_c.as_ptr()),
                    )
                    .unwrap();
                driver
                    .check(
                        "cuModuleGetFunction(collective_decode_step)",
                        (driver.function)(&mut decode_fn, module, decode_c.as_ptr()),
                    )
                    .unwrap();
            }

            let completion_fields = crate::execution::DEFAULT_COMPLETION_TOKEN_CAPACITY
                + crate::execution::COMPLETION_METADATA_FIELDS;
            let slot_bytes = (completion_fields * 8) as u64;
            let my_tune_slot = coll_dev + (rank as u64) * 8;
            let peer_tune_slot = coll_dev + ((1 - rank) as u64) * 8;
            let my_decode_slot = coll_dev + 64 + (rank as u64) * 8;
            let peer_decode_slot = coll_dev + 64 + ((1 - rank) as u64) * 8;
            let barrier_flag: u32 = u32::from(two_gpu_collective);

            let tuning_exec = unsafe {
                let mut graph = null_mut();
                driver
                    .check("cuGraphCreate(tune)", (driver.graph_create)(&mut graph, 0))
                    .unwrap();
                let mut a_weights = weights_va;
                let mut a_pool = pool_va;
                let mut a_status = status_va;
                let mut a_my = my_tune_slot;
                let mut a_peer = peer_tune_slot;
                let mut a_bar = barrier_flag;
                let mut args: [Handle; 6] = [
                    (&mut a_weights as *mut u64).cast(),
                    (&mut a_pool as *mut u64).cast(),
                    (&mut a_status as *mut u64).cast(),
                    (&mut a_my as *mut u64).cast(),
                    (&mut a_peer as *mut u64).cast(),
                    (&mut a_bar as *mut u32).cast(),
                ];
                let kparams = KernelParams {
                    function: tune_fn,
                    grid: [1, 1, 1],
                    block: [1, 1, 1],
                    shared: 0,
                    arguments: args.as_mut_ptr(),
                    extra: null_mut(),
                    kernel: null_mut(),
                    context: null_mut(),
                };
                let mut node = null_mut();
                driver
                    .check(
                        "cuGraphAddKernelNode_v2(tune)",
                        (driver.graph_kernel)(&mut node, graph, std::ptr::null(), 0, &kparams),
                    )
                    .unwrap();
                let mut exec = null_mut();
                driver
                    .check(
                        "cuGraphInstantiateWithFlags(tune)",
                        (driver.graph_instantiate)(&mut exec, graph, 0),
                    )
                    .unwrap();
                driver
                    .check("cuGraphDestroy(tune)", (driver.graph_destroy)(graph))
                    .unwrap();
                exec
            };

            let decode_exec = unsafe {
                let mut graph = null_mut();
                driver
                    .check("cuGraphCreate(decode)", (driver.graph_create)(&mut graph, 0))
                    .unwrap();
                let mut a_pool = pool_va;
                let mut a_fi = frame_index_va;
                let mut a_seq = submission_seq_va;
                let mut a_rec = completion_va;
                let mut a_sbytes = slot_bytes;
                let mut a_my = my_decode_slot;
                let mut a_peer = peer_decode_slot;
                let mut a_bar = barrier_flag;
                let mut args: [Handle; 8] = [
                    (&mut a_pool as *mut u64).cast(),
                    (&mut a_fi as *mut u64).cast(),
                    (&mut a_seq as *mut u64).cast(),
                    (&mut a_rec as *mut u64).cast(),
                    (&mut a_sbytes as *mut u64).cast(),
                    (&mut a_my as *mut u64).cast(),
                    (&mut a_peer as *mut u64).cast(),
                    (&mut a_bar as *mut u32).cast(),
                ];
                let kparams = KernelParams {
                    function: decode_fn,
                    grid: [1, 1, 1],
                    block: [1, 1, 1],
                    shared: 0,
                    arguments: args.as_mut_ptr(),
                    extra: null_mut(),
                    kernel: null_mut(),
                    context: null_mut(),
                };
                let mut node = null_mut();
                driver
                    .check(
                        "cuGraphAddKernelNode_v2(decode)",
                        (driver.graph_kernel)(&mut node, graph, std::ptr::null(), 0, &kparams),
                    )
                    .unwrap();
                let mut exec = null_mut();
                driver
                    .check(
                        "cuGraphInstantiateWithFlags(decode)",
                        (driver.graph_instantiate)(&mut exec, graph, 0),
                    )
                    .unwrap();
                driver
                    .check("cuGraphDestroy(decode)", (driver.graph_destroy)(graph))
                    .unwrap();
                exec
            };

            let mut active_mappings = HashMap::new();
            active_mappings.insert("weights".into(), vec![(weights_va, weights_bytes)]);
            active_mappings.insert("device_pool".into(), vec![(pool_va, pool_bytes)]);
            let mut allocation_bases = HashMap::new();
            allocation_bases.insert("weights".into(), weights_va);
            allocation_bases.insert("device_pool".into(), pool_va);

            let vmm = Arc::new(Mutex::new(RankVmmState {
                driver: Arc::clone(&driver),
                context,
                execution_context: context,
                device,
                rank,
                integrated,
                host_vmm: false,
                compute_partition: None,
                multi_host: true,
                peer_readers: HashMap::new(),
                persistent_worker: None,
                async_transfers: vec![Arc::clone(&channel)],
                wake_tuning_graphs: vec![WakeTuningGraph {
                    name: "test_pool_init".into(),
                    executable: tuning_exec,
                    status_address: status_va,
                }],
                surviving_modules: HashMap::new(),
                has_non_vmm_device_allocations: false,
                fixed_allocations: vec![
                    FixedVmmAllocation {
                        name: "device_pool".into(),
                        address: pool_va,
                        nbytes: pool_bytes,
                        pinned: false,
                        preserve_in_level1: false,
                        zero_on_level2_wake: true,
                    },
                    FixedVmmAllocation {
                        name: "weights".into(),
                        address: weights_va,
                        nbytes: weights_bytes,
                        pinned: false,
                        preserve_in_level1: true,
                        zero_on_level2_wake: false,
                    },
                ],
                shared_cache: None,
                allocation_bases,
                reload_plan: None,
                active_mappings,
                balloon_plan: None,
                unmapped_balloon_chunks: HashSet::new(),
                sleeping_level: None,
                sleeping_level1_backing: None,
                poisoned: false,
                undrained_wake_work: false,
                reclaimed_bytes: 0,
                kept_mapped_bytes: 0,
                host_backup_bytes: 0,
                host_backups: Vec::new(),
                host_vmm_backups: Vec::new(),
                host_vmm_location: None,
                host_vmm_alignment: 0,
                progressive_chunks: ProgressiveChunkTracker::default(),
                promotion_staging: None,
                tuning_backups: Vec::new(),
            }));
            let controller = ModelSleepController::new(vec![Arc::downgrade(&vmm)]);
            let collectives = Arc::new(TrackingCollectives {
                check_running_calls: AtomicUsize::new(0),
                health_calls: AtomicUsize::new(0),
            });
            let health_channel = Arc::clone(&channel);
            let async_health = AsyncTransferHealth::with_pause_mode(Arc::new(move |allow_paused| {
                if allow_paused {
                    validate_channel_health_paused(
                        health_channel.name(),
                        health_channel.rank(),
                        health_channel.state(),
                        health_channel.fatal_error(),
                    )
                } else {
                    validate_channel_health(
                        health_channel.name(),
                        health_channel.rank(),
                        health_channel.state(),
                        health_channel.fatal_error(),
                    )
                }
            }));

            let completion_fields = crate::execution::DEFAULT_COMPLETION_TOKEN_CAPACITY
                + crate::execution::COMPLETION_METADATA_FIELDS;
            let manifest = ExecutionManifest {
                abi_version: crate::execution::ABI_VERSION,
                context: context as usize,
                device,
                completion_token_capacity: crate::execution::DEFAULT_COMPLETION_TOKEN_CAPACITY,
                max_active: 1,
                input_frame_bytes: 64,
                buffers: vec![
                    BufferDescriptor {
                        name: "completion_records".into(),
                        dtype: Dtype::Int64,
                        shape: vec![2, 1, completion_fields],
                        strides: vec![completion_fields, completion_fields, 1],
                        nbytes: 2 * completion_fields * 8,
                        address: completion_va as usize,
                    },
                    BufferDescriptor {
                        name: "frame_index".into(),
                        dtype: Dtype::Int32,
                        shape: vec![1],
                        strides: vec![1],
                        nbytes: 4,
                        address: frame_index_va as usize,
                    },
                    BufferDescriptor {
                        name: "submission_sequence".into(),
                        dtype: Dtype::Int64,
                        shape: vec![1],
                        strides: vec![1],
                        nbytes: 8,
                        address: submission_seq_va as usize,
                    },
                    BufferDescriptor {
                        name: "tuning_status".into(),
                        dtype: Dtype::Int32,
                        shape: vec![1],
                        strides: vec![1],
                        nbytes: 4,
                        address: status_va as usize,
                    },
                    BufferDescriptor {
                        name: "choice".into(),
                        dtype: Dtype::Int32,
                        shape: vec![1],
                        strides: vec![1],
                        nbytes: 4,
                        address: choice_va as usize,
                    },
                ],
                graphs: vec![GraphDescriptor {
                    name: "decode".into(),
                    kind: GraphKind::Decode,
                    batch_capacity: 1,
                    token_capacity: 1,
                    draft_tokens: 0,
                    confidence_width: 0,
                    packed_token_capacity: 0,
                    prefill_capacity: 0,
                    estimated_duration_ns: 1_000_000,
                    handle: decode_exec as usize,
                    input_bindings: vec![
                        InputBinding {
                            buffer_name: "frame_index".into(),
                            host_offset: 0,
                            nbytes: 4,
                        },
                        InputBinding {
                            buffer_name: "submission_sequence".into(),
                            host_offset: 8,
                            nbytes: 8,
                        },
                    ],
                    output_bindings: vec![],
                    tuned_bindings: vec![TunedBinding {
                        buffer: "choice".into(),
                        tuning_graph: "test_pool_init".into(),
                    }],
                    sampling_mode: SamplingMode::General,
                    grammar_delivery: false,
                }],
                tuning_graphs: vec![TuningGraphDescriptor {
                    name: "test_pool_init".into(),
                    handle: tuning_exec as usize,
                    outputs: vec!["choice".into()],
                    status_buffer: "tuning_status".into(),
                    completed: false,
                }],
                persistent_workers: vec![],
                engram: None,
                grammar_delivery: None,
                collectives: Some(CollectiveHandle::new(collectives.clone())),
                async_transfers: Some(async_health),
                async_transfer_channels: 1,
                queued_upload_module: None,
                cache: None,
                shared_host_kv: None,
                copy_gate: None,
                peer_copy_graphs: vec![],
                video_outputs: vec![],
                audio_output_graphs: vec![],
                stream_priority: Default::default(),
                engram_graphs: None,
                offload: None,
            };
            manifest.validate().unwrap();

            RankFixture {
                driver: Arc::clone(&driver),
                context,
                integrated,
                base_va,
                total_va,
                weights_va,
                pool_va,
                ctrl_addr,
                ctrl_alloc_bytes,
                ring_capacity,
                module,
                tuning_exec,
                decode_exec,
                channel,
                vmm,
                controller,
                collectives,
                manifest,
                static_pattern,
            }
        };

        let teardown_ranks = |ranks: [RankFixture; 2]| {
            // Phase 1: stop all AsyncTransfer channels and drop all owners while every CUDA
            // context is still alive.
            let mut deferred = Vec::with_capacity(2);
            for r in ranks {
                let RankFixture {
                    driver,
                    context,
                    base_va,
                    total_va,
                    ctrl_addr,
                    ctrl_alloc_bytes,
                    module,
                    tuning_exec,
                    decode_exec,
                    channel,
                    vmm,
                    controller,
                    manifest,
                    ..
                } = r;
                channel.stop().unwrap();
                channel.invalidate_control();
                let rem = vmm.lock().unwrap().take_teardown_mappings();
                drop(manifest);
                drop(controller);
                drop(vmm);
                drop(channel);
                deferred.push((
                    driver,
                    context,
                    base_va,
                    total_va,
                    ctrl_addr,
                    ctrl_alloc_bytes,
                    module,
                    tuning_exec,
                    decode_exec,
                    rem,
                ));
            }
            // Phase 2: unmap VMM ranges, release handles, and destroy contexts on scoped threads
            // so stacked thread-local contexts on the main thread cannot dangle across ranks.
            for (
                idx,
                (
                    driver,
                    context,
                    base_va,
                    total_va,
                    ctrl_addr,
                    ctrl_alloc_bytes,
                    module,
                    tuning_exec,
                    decode_exec,
                    rem,
                ),
            ) in deferred.into_iter().enumerate()
            {
                let ctx_addr = context as usize;
                let mod_addr = module as usize;
                let tuning_addr = tuning_exec as usize;
                let decode_addr = decode_exec as usize;
                let _ = run_on_scoped_thread(move || {
                    unsafe {
                        let _ = (driver.context_set)(ctx_addr as Handle);
                        for (a, l) in rem {
                            let _ = (driver.unmap)(a, l);
                        }
                        let _ = (driver.executable_destroy)(tuning_addr as Handle);
                        let _ = (driver.executable_destroy)(decode_addr as Handle);
                        let _ = (driver.module_unload)(mod_addr as Handle);
                        let _ = (driver.release_address)(base_va, total_va);
                        let _ = (driver.host_unregister)(ctrl_addr as Handle);
                        crate::os::unmap_host(ctrl_addr, ctrl_alloc_bytes);
                        if idx == 0 {
                            let _ = (driver.host_unregister)(coll_addr as Handle);
                        }
                        let _ = (driver.context_destroy)(ctx_addr as Handle);
                    }
                    Ok(())
                });
            }
            unsafe {
                crate::os::unmap_host(coll_addr, 4096);
            }
        };

        let r0 = build_rank(0);
        let r1 = build_rank(1);
        if r0.integrated || r1.integrated {
            // Level-1 sleep is rejected on unified-memory integrated GPUs; skip L1 round-trip.
            teardown_ranks([r0, r1]);
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }

        let read_device = |r: &RankFixture, va: u64, len: usize| -> Vec<u8> {
            let driver = Arc::clone(&r.driver);
            let ctx_addr = r.context as usize;
            run_on_scoped_thread(move || {
                let mut out = vec![0u8; len];
                unsafe {
                    driver
                        .check("cuCtxSetCurrent", (driver.context_set)(ctx_addr as Handle))
                        .unwrap();
                    driver
                        .check(
                            "cuMemcpyDtoH_v2",
                            (driver.download)(out.as_mut_ptr().cast(), va, len),
                        )
                        .unwrap();
                }
                Ok(out)
            })
            .unwrap()
        };

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = std::net::TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        client.set_nodelay(true).unwrap();
        server.set_nodelay(true).unwrap();
        let root_stream = RankStream::Tcp(server);
        let peer_stream = RankStream::Tcp(client);
        let peer_manifest = r1.manifest.clone();
        let peer_controller: Arc<dyn SleepController> = r1.controller.clone();
        let peer_thread = std::thread::spawn(move || unsafe {
            serve_rank_with_sleep(peer_manifest, peer_stream, 1, 2, Some(peer_controller))
        });

        let mut executor =
            unsafe { TensorParallelExecutor::new(r0.manifest.clone(), vec![root_stream]).unwrap() };

        let w0 = u32::from_le_bytes(r0.static_pattern[0..4].try_into().unwrap());
        let w1 = u32::from_le_bytes(r1.static_pattern[0..4].try_into().unwrap());
        let expected_tune = |rank_w: u32, epoch: u32| -> u32 {
            let base = if two_gpu_collective {
                w0.wrapping_add(w1)
            } else {
                rank_w
            };
            base ^ epoch
        };
        let read_u32 = |r: &RankFixture, va: u64| -> u32 {
            u32::from_le_bytes(read_device(r, va, 4).try_into().unwrap())
        };

        // Startup tuning executed the collective kernel (epoch 1) across both ranks.
        assert_eq!(read_u32(&r0, r0.pool_va), expected_tune(w0, 1));
        assert_eq!(read_u32(&r1, r1.pool_va), expected_tune(w1, 1));

        // 1. Validate + Sleep both ranks (level 1).
        r0.controller.validate(SleepLevel::Level1).unwrap();
        executor.validate_peers_sleep(SleepLevel::Level1).unwrap();
        executor
            .sleep_peers(SleepLevel::Level1, Duration::from_secs(30))
            .unwrap();
        r0.controller.sleep(SleepLevel::Level1).unwrap();
        assert_eq!(r0.channel.state(), ChannelState::Idle);
        assert_eq!(r1.channel.state(), ChannelState::Idle);

        // 2. Phase 1 cross-host VMM remap + channel start barrier:
        //    both ranks restore weights, zero device_pool, and restart async_transfers WITHOUT
        //    running tuning graphs yet (pool_va..+4096 must still be 0x00).
        executor
            .wake_peers(SleepLevel::Level1, Duration::from_secs(60))
            .unwrap();
        r0.controller.wake().unwrap();
        assert_eq!(r0.channel.state(), ChannelState::Running);
        assert_eq!(r1.channel.state(), ChannelState::Running);
        assert_eq!(read_device(&r0, r0.weights_va, 4096), r0.static_pattern);
        assert_eq!(read_device(&r1, r1.weights_va, 4096), r1.static_pattern);
        assert!(read_device(&r0, r0.pool_va, 4096).iter().all(|&b| b == 0));
        assert!(read_device(&r1, r1.pool_va, 4096).iter().all(|&b| b == 0));

        // 3. Phase 2 cross-host TUNE/TUNED replay executes the cross-GPU collective tuning kernel
        //    (epoch 2) concurrently across both GPUs with collective health polling and writes the
        //    fresh epoch-2 allreduce output into remapped VMM device_pool.
        let r0_health_before = r0.collectives.health_calls.load(Ordering::Acquire);
        let r1_health_before = r1.collectives.health_calls.load(Ordering::Acquire);
        executor.replay_wake_tuning(Duration::from_secs(60)).unwrap();
        let post_wake_tune0 = expected_tune(w0, 2);
        let post_wake_tune1 = expected_tune(w1, 2);
        assert_eq!(read_u32(&r0, r0.pool_va), post_wake_tune0);
        assert_eq!(read_u32(&r1, r1.pool_va), post_wake_tune1);
        assert!(r0.collectives.health_calls.load(Ordering::Acquire) > r0_health_before);
        assert!(r1.collectives.health_calls.load(Ordering::Acquire) > r1_health_before);

        // 4. Post-wake DiskToDev transfer into remapped device_pool works on both ranks.
        for r in [&r0, &r1] {
            let host_comp_off = host_completions_offset(r.ring_capacity).unwrap() as usize;
            unsafe {
                let hdr = &*(r.ctrl_addr as *const ControlHeader);
                let tail = hdr.cmd_tail.load(Ordering::Relaxed);
                let slot_ptr = ((r.ctrl_addr + HEADER_BYTES) as *mut TransferCommand)
                    .add((tail & (r.ring_capacity as u64 - 1)) as usize);
                std::ptr::write_volatile(
                    slot_ptr,
                    TransferCommand {
                        opcode: Opcode::DiskToDev as u32,
                        priority: Priority::Demand as u32,
                        extent_id: 1,
                        completion_slot: 1,
                        host_offset: BOUNCE_HOST_OFFSET,
                        device_offset: 65536,
                        nbytes: extent_bytes as u64,
                        epoch: 0,
                        signal_value: 7,
                        _reserved: 0,
                    },
                );
                hdr.cmd_tail.store(tail + 1, Ordering::Release);
            }
            let mut completed_val = 0u64;
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                completed_val = unsafe {
                    let p = (r.ctrl_addr + host_comp_off) as *const AtomicU64;
                    (*p.add(1)).load(Ordering::Acquire)
                };
                if completed_val >= 7 {
                    break;
                }
                std::thread::sleep(Duration::from_micros(50));
            }
            assert_eq!(
                completed_val,
                7,
                "post-wake async transfer did not complete: state={:?}, fatal={:?}, snap={:?}",
                r.channel.state(),
                r.channel.fatal_error(),
                r.channel.snapshot()
            );
            assert_eq!(read_device(r, r.pool_va + 65536, extent_bytes), ext1);
        }

        // 5. Post-wake forward decode step executes a real cross-GPU collective kernel reading
        //    both the post-wake tuning output (`pool_va[0]`) and the post-wake AsyncTransfer
        //    extent (`pool_va[65536]`) and verifies cross-rank completion agreement.
        let xfer_word = u32::from_le_bytes(ext1[0..4].try_into().unwrap());
        let mix0 = post_wake_tune0 ^ xfer_word;
        let mix1 = post_wake_tune1 ^ xfer_word;
        let expected_token = if two_gpu_collective {
            (mix0.wrapping_add(mix1) & 0x7fff_ffff) as i64
        } else {
            (mix0 & 0x7fff_ffff) as i64
        };
        let fence = executor.submit(0, &[], false).unwrap().unwrap();
        let step_deadline = Instant::now() + Duration::from_secs(10);
        let completion = loop {
            if let Some(done) = executor.poll().unwrap() {
                break done;
            }
            assert!(
                Instant::now() < step_deadline,
                "post-wake collective decode step timed out"
            );
            std::thread::sleep(Duration::from_micros(50));
        };
        assert_eq!(completion.fence, fence);
        assert_eq!(completion.records[0].submission_sequence, fence.0 as i64);
        assert_eq!(completion.records[0].token_id, expected_token);

        let shutdown0 = executor.close();
        drop(executor);
        let shutdown1 = peer_thread.join().unwrap();
        assert!(shutdown0.drained && shutdown0.error.is_none(), "{shutdown0:?}");
        assert!(shutdown1.drained && shutdown1.error.is_none(), "{shutdown1:?}");

        teardown_ranks([r0, r1]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plan_progressive_chunks_partitions_aligned_and_falls_back_on_unaligned() {
        let gran = 2usize << 20;
        let allocs = vec![
            FixedVmmAllocation {
                name: "pinned_roce".into(),
                address: 0x1000_0000,
                nbytes: 4 << 20,
                pinned: true,
                preserve_in_level1: true,
                zero_on_level2_wake: false,
            },
            FixedVmmAllocation {
                name: "scratch".into(),
                address: 0x2000_0000,
                nbytes: 8 << 20,
                pinned: false,
                preserve_in_level1: false,
                zero_on_level2_wake: true,
            },
            FixedVmmAllocation {
                name: "weights_aligned".into(),
                address: 0x4000_0000,
                nbytes: 40 << 20,
                pinned: false,
                preserve_in_level1: true,
                zero_on_level2_wake: false,
            },
            FixedVmmAllocation {
                name: "weights_unaligned_size".into(),
                address: 0x8000_0000,
                nbytes: (2 << 20) + 4096,
                pinned: false,
                preserve_in_level1: true,
                zero_on_level2_wake: false,
            },
            FixedVmmAllocation {
                name: "weights_unaligned_addr".into(),
                address: 0x9000_1000,
                nbytes: 4 << 20,
                pinned: false,
                preserve_in_level1: true,
                zero_on_level2_wake: false,
            },
        ];

        // Request 15 MiB -> rounds up to 16 MiB (multiple of 2 MiB alignment); 40 MiB splits into 16 + 16 + 8 MiB.
        let (chunks, fallbacks) = plan_progressive_chunks(&allocs, gran, 15 << 20).unwrap();
        assert_eq!(fallbacks, vec!["weights_unaligned_size", "weights_unaligned_addr"]);
        assert_eq!(chunks.len(), 3);
        assert_eq!(
            chunks[0],
            ProgressiveChunkSpec {
                allocation_name: "weights_aligned".into(),
                address: 0x4000_0000,
                nbytes: 16 << 20,
            }
        );
        assert_eq!(
            chunks[1],
            ProgressiveChunkSpec {
                allocation_name: "weights_aligned".into(),
                address: 0x4000_0000 + (16u64 << 20),
                nbytes: 16 << 20,
            }
        );
        assert_eq!(
            chunks[2],
            ProgressiveChunkSpec {
                allocation_name: "weights_aligned".into(),
                address: 0x4000_0000 + (32u64 << 20),
                nbytes: 8 << 20,
            }
        );
        assert!(plan_progressive_chunks(&allocs, 0, 16 << 20).is_err());
        assert!(matches!(
            plan_progressive_chunks(&allocs, gran, 0),
            Err(Error::Admission(AdmissionError::Invalid(_)))
        ));
        assert_eq!(checked_lcm(2 << 20, 4 << 20), Some(4 << 20));
        assert_eq!(checked_lcm(0, 2 << 20), None);
    }

    #[test]
    fn progressive_chunk_tracker_budget_selection_conservation_and_anti_livelock() {
        let chunks = vec![
            HostVmmBackupChunk {
                allocation_name: "w".into(),
                address: 0x1000_0000,
                nbytes: 16 << 20,
                host_handle: 101,
                reused_from_progressive: false,
            },
            HostVmmBackupChunk {
                allocation_name: "w".into(),
                address: 0x1100_0000,
                nbytes: 16 << 20,
                host_handle: 102,
                reused_from_progressive: false,
            },
            HostVmmBackupChunk {
                allocation_name: "w".into(),
                address: 0x1200_0000,
                nbytes: 8 << 20,
                host_handle: 103,
                reused_from_progressive: false,
            },
        ];
        let mut tracker = ProgressiveChunkTracker::from_host_chunks(chunks);
        let s0 = tracker.status();
        assert!(s0.active);
        assert_eq!(s0.total_chunks, 3);
        assert_eq!(s0.host_chunks, 3);
        assert_eq!(s0.device_chunks, 0);
        assert_eq!(s0.host_bytes, 40 << 20);
        assert_eq!(s0.device_bytes + s0.host_bytes, s0.total_bytes);

        // Zero budget selects nothing.
        assert!(tracker.select_next_batch(0).is_empty());

        // Tiny budget (1 byte < 16 MiB chunk) still selects 1 chunk to prevent livelock.
        assert_eq!(tracker.select_next_batch(1), vec![0]);
        assert_eq!(tracker.mark_promoted(0), Some(101));
        let s1 = tracker.status();
        assert!(s1.active);
        assert_eq!(s1.device_chunks, 1);
        assert_eq!(s1.host_chunks, 2);
        assert_eq!(s1.device_bytes, 16 << 20);
        assert_eq!(s1.host_bytes, 24 << 20);
        assert_eq!(s1.device_bytes + s1.host_bytes, s1.total_bytes);

        // 24 MiB budget packs remaining 16 MiB + 8 MiB exactly.
        assert_eq!(tracker.select_next_batch(24 << 20), vec![1, 2]);

        // Smaller tail chunk packs into leftover fence budget when middle chunk exceeds remainder.
        let tail_tracker = ProgressiveChunkTracker::from_host_chunks(vec![
            HostVmmBackupChunk {
                allocation_name: "w".into(),
                address: 0x2000_0000,
                nbytes: 40 << 20,
                host_handle: 201,
                reused_from_progressive: false,
            },
            HostVmmBackupChunk {
                allocation_name: "w".into(),
                address: 0x2280_0000,
                nbytes: 40 << 20,
                host_handle: 202,
                reused_from_progressive: false,
            },
            HostVmmBackupChunk {
                allocation_name: "w".into(),
                address: 0x2500_0000,
                nbytes: 20 << 20,
                host_handle: 203,
                reused_from_progressive: false,
            },
        ]);
        assert_eq!(tail_tracker.select_next_batch(64 << 20), vec![0, 2]);

        // VRAM headroom preflight rejects shortfalls as retryable Capacity before worker pause.
        assert!(check_promotion_vram_headroom(64 << 20, 64 << 20, 0).is_ok());
        assert!(matches!(
            check_promotion_vram_headroom((16 << 20) - 1, 16 << 20, 0),
            Err(Error::Admission(AdmissionError::Capacity(_)))
        ));
        assert_eq!(tracker.mark_promoted(1), Some(102));
        assert_eq!(tracker.mark_promoted(2), Some(103));
        let s2 = tracker.status();
        assert!(!s2.active);
        assert_eq!(s2.device_chunks, 3);
        assert_eq!(s2.host_chunks, 0);
        assert_eq!(s2.device_bytes, 40 << 20);
        assert_eq!(s2.host_bytes, 0);
        assert!(tracker.select_next_batch(64 << 20).is_empty());
    }

    #[test]
    fn progressive_chunk_tracker_preserves_handles_on_partial_promotion_and_teardown() {
        let chunks = vec![
            HostVmmBackupChunk {
                allocation_name: "w".into(),
                address: 0x2000_0000,
                nbytes: 16 << 20,
                host_handle: 201,
                reused_from_progressive: false,
            },
            HostVmmBackupChunk {
                allocation_name: "w".into(),
                address: 0x2100_0000,
                nbytes: 16 << 20,
                host_handle: 202,
                reused_from_progressive: false,
            },
            HostVmmBackupChunk {
                allocation_name: "w".into(),
                address: 0x2200_0000,
                nbytes: 16 << 20,
                host_handle: 203,
                reused_from_progressive: false,
            },
        ];
        let mut tracker = ProgressiveChunkTracker::from_host_chunks(chunks);
        // Simulate chunk 0 promoted, chunk 1 hits OOM (so chunk 1 and 2 remain HostVmm).
        assert_eq!(tracker.mark_promoted(0), Some(201));
        assert_eq!(tracker.select_next_batch(16 << 20), vec![1]);
        assert_eq!(tracker.host_bytes(), 32 << 20);

        // Teardown drains only the still-owned HostVmm handles (202, 203), never double-releasing 201.
        let drained = tracker.take_all_host_handles();
        assert_eq!(drained, vec![202, 203]);
        assert!(!tracker.is_active());
        assert!(tracker.take_all_host_handles().is_empty());
    }

    #[test]
    fn slice_ranges_in_chunks_handles_single_straddling_and_gapped_spans() {
        let chunks = vec![
            (0x1000_0000u64, 16usize << 20),
            (0x1100_0000u64, 16usize << 20),
            (0x1300_0000u64, 16usize << 20), // intentional 16 MiB gap before chunk 2
        ];
        // Single-chunk interior span
        assert_eq!(
            slice_ranges_in_chunks(&chunks, 0x1000_1000, 4096),
            Some(vec![(0, 0x1000, 4096)])
        );
        // Span straddling boundary between chunk 0 and chunk 1
        let boundary = 0x1100_0000u64;
        assert_eq!(
            slice_ranges_in_chunks(&chunks, boundary - 2048, 4096),
            Some(vec![(0, (16 << 20) - 2048, 2048), (1, 0, 2048)])
        );
        // Span crossing the gap into chunk 2 fails closed
        assert_eq!(
            slice_ranges_in_chunks(&chunks, 0x11FF_F000, 0x100_2000),
            None
        );
        // Zero-length span succeeds vacuously
        assert_eq!(slice_ranges_in_chunks(&chunks, 0, 0), Some(Vec::new()));

        // Unsorted chunks preserve original indices via O(log C + k) path
        let unsorted = vec![
            (0x1200_0000, 16 << 20),
            (0x1000_0000, 16 << 20),
            (0x1100_0000, 16 << 20),
        ];
        assert_eq!(
            slice_ranges_in_chunks(&unsorted, 0x10FF_F000, 0x2000),
            Some(vec![(1, (16 << 20) - 0x1000, 0x1000), (2, 0, 0x1000)])
        );

        // Large 4096-chunk allocation slices cleanly in O(log C + k)
        let many: Vec<(u64, usize)> = (0..4096u64)
            .map(|i| (0x4000_0000 + i * (16 << 20), 16 << 20))
            .collect();
        let all = slice_ranges_in_chunks(&many, 0x4000_0000, 4096 * (16 << 20)).unwrap();
        assert_eq!(all.len(), 4096);
        assert_eq!(all[0], (0, 0, 16 << 20));
        assert_eq!(all[4095], (4095, 0, 16 << 20));
    }

    #[test]
    fn progressive_wake_headroom_discount_and_aggregation() {
        // Mid-promotion re-sleep headroom discounts already-held Host-VMM chunks.
        assert_eq!(host_vmm_backup_plan_bytes(64 << 20, 32 << 20), 32 << 20);
        assert_eq!(host_vmm_backup_plan_bytes(64 << 20, 96 << 20), 0);

        let agg = aggregate_progressive_status([
            ProgressivePromotionStatus {
                active: true,
                total_chunks: 4,
                device_chunks: 1,
                host_chunks: 3,
                total_bytes: 64 << 20,
                device_bytes: 16 << 20,
                host_bytes: 48 << 20,
            },
            ProgressivePromotionStatus {
                active: false,
                total_chunks: 4,
                device_chunks: 4,
                host_chunks: 0,
                total_bytes: 64 << 20,
                device_bytes: 64 << 20,
                host_bytes: 0,
            },
        ]);
        assert!(agg.active);
        assert_eq!(agg.total_chunks, 8);
        assert_eq!(agg.device_chunks, 5);
        assert_eq!(agg.host_chunks, 3);
        assert_eq!(agg.total_bytes, 128 << 20);
        assert_eq!(agg.device_bytes, 80 << 20);
        assert_eq!(agg.host_bytes, 48 << 20);
    }

    #[test]
    fn reclaimed_device_bytes_excludes_host_vmm_chunks_and_staging_blocks_mapped_reuse() {
        let mut host_vmm_ranges = HashSet::new();
        host_vmm_ranges.insert((0x1000_0000, 16 << 20));
        host_vmm_ranges.insert((0x1100_0000, 16 << 20));
        // Host-VMM chunks free 0 GPU VRAM bytes on re-sleep; Device chunks report their full size.
        assert_eq!(
            reclaimed_device_bytes_for_mapping(0x1000_0000, 16 << 20, &host_vmm_ranges),
            0
        );
        assert_eq!(
            reclaimed_device_bytes_for_mapping(0x1200_0000, 16 << 20, &host_vmm_ranges),
            16 << 20
        );

        let unmapped = PromotionStaging {
            va: 0x5000_0000,
            reserved_bytes: 16 << 20,
            mapped_bytes: None,
        };
        assert!(!unmapped.is_mapped());
        assert!(unmapped.can_reuse(16 << 20));
        assert!(!unmapped.can_reuse(32 << 20));

        let stuck_mapped = PromotionStaging {
            va: 0x5000_0000,
            reserved_bytes: 16 << 20,
            mapped_bytes: Some(16 << 20),
        };
        assert!(stuck_mapped.is_mapped());
        assert!(!stuck_mapped.can_reuse(16 << 20));

        // Poisoned rank MUST override another rank retryable AdmissionError::Capacity OOM.
        let oom = Error::admission(AdmissionError::Capacity, "rank 0 OOM");
        let poisoned_err =
            finalize_multi_rank_transition_error("progressive promotion", Some(oom), true);
        assert!(!matches!(poisoned_err, Error::Admission(AdmissionError::Capacity(_))));
        assert!(poisoned_err.to_string().contains("non-retryable"));
        assert!(poisoned_err.to_string().contains("rank 0 OOM"));

        // Non-poisoned OOM preserves AdmissionError::Capacity so callers can retry.
        let retryable = finalize_multi_rank_transition_error(
            "progressive promotion",
            Some(Error::admission(AdmissionError::Capacity, "rank 0 OOM")),
            false,
        );
        assert!(matches!(retryable, Error::Admission(AdmissionError::Capacity(_))));
    }

    #[test]
    fn empty_rank_controller_rejects_progressive_sleep_wake_and_promote() {
        let controller = ModelSleepController::new(Vec::new());
        assert!(matches!(
            controller.sleep_with_host_vmm(SleepLevel::Level1, 0),
            Err(Error::Admission(AdmissionError::Invalid(_)))
        ));
        assert!(matches!(
            controller.sleep_with_host_vmm(SleepLevel::Level2, DEFAULT_PROGRESSIVE_CHUNK_BYTES),
            Err(Error::Admission(AdmissionError::Invalid(_)))
        ));
        // Overflowing chunk_bytes must return AdmissionError::Invalid (HTTP 400), never fatal ExecutionError.
        assert!(matches!(
            plan_progressive_chunks(&[], 2 * 1024 * 1024, usize::MAX),
            Err(Error::Admission(AdmissionError::Invalid(_)))
        ));
        // Fatal ExecutionError must always take precedence over retryable AdmissionError across ranks.
        let cap = Error::admission(AdmissionError::Capacity, "rank 0 oom");
        let exec = Error::execution(ExecutionError::Worker, "rank 1 fatal");
        let chosen = select_cross_rank_error(select_cross_rank_error(None, cap.clone()), exec.clone());
        assert!(matches!(chosen, Some(Error::Execution(_))));
        let chosen_rev = select_cross_rank_error(select_cross_rank_error(None, exec), cap);
        assert!(matches!(chosen_rev, Some(Error::Execution(_))));
        assert!(matches!(
            controller.wake_with_mode(WakeMode::ProgressiveHostVmm {
                upgrade_chunk_bytes: 0,
            }),
            Err(Error::Admission(AdmissionError::Invalid(_)))
        ));
        assert!(matches!(
            controller.sleep_with_host_vmm(SleepLevel::Level1, DEFAULT_PROGRESSIVE_CHUNK_BYTES),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            controller.wake_with_mode(WakeMode::ProgressiveHostVmm {
                upgrade_chunk_bytes: DEFAULT_PROGRESSIVE_CHUNK_BYTES,
            }),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            controller.promote_budget_bytes(1),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert_eq!(
            controller.progressive_status(),
            ProgressivePromotionStatus::default()
        );
        // Non-retryable admission errors take precedence over retryable Capacity across ranks.
        let cap2 = Error::admission(AdmissionError::Capacity, "rank 0 oom");
        let feat = Error::admission(AdmissionError::Feature, "rank 1 unsupported");
        let picked = select_cross_rank_error(select_cross_rank_error(None, cap2.clone()), feat.clone());
        assert!(matches!(picked, Some(Error::Admission(AdmissionError::Feature(_)))));
        let picked_rev = select_cross_rank_error(select_cross_rank_error(None, feat), cap2);
        assert!(matches!(picked_rev, Some(Error::Admission(AdmissionError::Feature(_)))));
    }

    #[test]
    fn sleep_controller_default_trait_methods_fail_closed_for_host_vmm_and_progressive() {
        struct ClassicOnlyController;
        impl SleepController for ClassicOnlyController {
            fn validate(&self, _level: SleepLevel) -> Result<()> {
                Ok(())
            }
            fn status(&self) -> SleepStatus {
                SleepStatus::default()
            }
            fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
                Ok(SleepOutcome {
                    level: level.as_u8(),
                    reclaimed_bytes: 0,
                    kept_mapped_bytes: 0,
                    host_backup_bytes: 0,
                })
            }
            fn wake(&self) -> Result<WakeOutcome> {
                Ok(WakeOutcome { restored_bytes: 0 })
            }
        }
        let ctrl = ClassicOnlyController;
        assert!(ctrl.validate_with_backing(SleepLevel::Level1, None).is_ok());
        assert!(matches!(
            ctrl.validate_with_backing(SleepLevel::Level1, Some(DEFAULT_PROGRESSIVE_CHUNK_BYTES)),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            ctrl.validate_with_backing(SleepLevel::Level2, Some(DEFAULT_PROGRESSIVE_CHUNK_BYTES)),
            Err(Error::Admission(AdmissionError::Invalid(_)))
        ));
        assert!(matches!(
            ctrl.sleep_with_host_vmm(SleepLevel::Level1, DEFAULT_PROGRESSIVE_CHUNK_BYTES),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(ctrl.wake_with_mode(WakeMode::Blocking).is_ok());
        assert!(matches!(
            ctrl.wake_with_mode(WakeMode::ProgressiveHostVmm {
                upgrade_chunk_bytes: DEFAULT_PROGRESSIVE_CHUNK_BYTES,
            }),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
    }

    #[test]
    fn multi_host_mismatched_backing_and_unsupported_host_vmm_preconditions_fail_closed() {
        // SF1: multi-host rejects Host-VMM sleep and progressive wake before any state transition.
        assert!(matches!(
            validate_host_vmm_sleep_preconditions(true, false, false, SleepLevel::Level1, true),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(validate_host_vmm_sleep_preconditions(true, false, false, SleepLevel::Level1, false).is_ok());
        assert!(matches!(
            validate_progressive_wake_preconditions(true, true, true),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));

        // SF2: mismatched L1 backing re-sleep returns Conflict; matching L1 re-sleep stays Ok.
        assert!(matches!(
            validate_host_vmm_sleep_preconditions(false, true, true, SleepLevel::Level1, true),
            Err(Error::Admission(AdmissionError::Conflict(_)))
        ));
        assert!(matches!(
            validate_host_vmm_sleep_preconditions(false, true, true, SleepLevel::Level1, false),
            Err(Error::Admission(AdmissionError::Conflict(_)))
        ));
        assert!(validate_host_vmm_sleep_preconditions(false, true, false, SleepLevel::Level1, true).is_ok());
        assert!(validate_host_vmm_sleep_preconditions(false, true, false, SleepLevel::Level1, false).is_ok());

        // SF3: progressive wake fails closed on non-L1 or unsupported Host-VMM (never silently downgrades).
        assert!(matches!(
            validate_progressive_wake_preconditions(false, false, true),
            Err(Error::Admission(AdmissionError::Invalid(_)))
        ));
        assert!(matches!(
            validate_progressive_wake_preconditions(false, true, false),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(validate_progressive_wake_preconditions(false, true, true).is_ok());
    }

    #[test]
    #[ignore]
    fn live_cuda_vmm_morph_progressive_wake_replay_and_promote() {
        use std::ptr::null;

        use crate::runtime_core::driver::{
            CU_DEVICE_ATTRIBUTE_INTEGRATED, CU_MEMORYTYPE_DEVICE, CopyEndpoint, CopyParams,
        };

        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        let mut device = 0i32;
        let mut context = null_mut();
        let mut integrated_attr = 0i32;
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(INTEGRATED)",
                    (driver.device_attribute)(
                        &mut integrated_attr,
                        CU_DEVICE_ATTRIBUTE_INTEGRATED,
                        device,
                    ),
                )
                .unwrap();
            driver
                .check("cuCtxCreate_v2", (driver.context_create)(&mut context, 0, device))
                .unwrap();
        }
        let integrated = integrated_attr != 0;
        if integrated {
            unsafe {
                let _ = (driver.context_destroy)(context);
            }
            return;
        }

        let dev_props = AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location { kind: 1, device },
            windows: null_mut(),
            flags: [0; 8],
        };
        let mut dev_gran = 0usize;
        unsafe {
            driver
                .check(
                    "cuMemGetAllocationGranularity(dev)",
                    (driver.granularity)(&mut dev_gran, &dev_props, 0),
                )
                .unwrap();
        }
        let host_probe = unsafe { super::super::host::host_vmm_properties(&driver, device) }
            .expect("probe host_vmm_properties");
        let Some((_, host_gran)) = host_probe else {
            unsafe {
                let _ = (driver.context_destroy)(context);
            }
            return;
        };
        let alignment = checked_lcm(dev_gran, host_gran).unwrap();
        let chunk_bytes = round_up_alignment(16 << 20, alignment).unwrap();
        let weights_bytes = chunk_bytes * 4; // 64 MiB (4 chunks of 16 MiB)
        let output_bytes = weights_bytes;
        let total_va = weights_bytes + output_bytes;
        let mut base_va = 0u64;
        unsafe {
            driver
                .check(
                    "cuMemAddressReserve",
                    (driver.reserve)(&mut base_va, total_va, alignment, 0, 0),
                )
                .unwrap();
        }
        let weights_va = base_va;
        let output_va = base_va + weights_bytes as u64;

        let map_device_slab = |va: u64, nbytes: usize| unsafe {
            let mut physical = 0u64;
            driver
                .check(
                    "cuMemCreate(morph_test)",
                    (driver.physical_create)(&mut physical, nbytes, &dev_props, 0),
                )
                .unwrap();
            let rc = (driver.map)(va, nbytes, 0, physical, 0);
            let _ = (driver.physical_release)(physical);
            driver.check("cuMemMap(morph_test)", rc).unwrap();
            let access = Access {
                location: Location { kind: 1, device },
                flags: 3,
            };
            driver
                .check("cuMemSetAccess(morph_test)", (driver.access)(va, nbytes, &access, 1))
                .unwrap();
        };
        map_device_slab(weights_va, weights_bytes);
        map_device_slab(output_va, output_bytes);

        // Fill `weights` with deterministic pattern covering every chunk and boundary.
        let expected: Vec<u8> = (0..weights_bytes)
            .map(|i| (((i.wrapping_mul(131)) ^ (i >> 11) ^ 0xA7) & 0xFF) as u8)
            .collect();
        unsafe {
            driver
                .check(
                    "cuMemcpyHtoD_v2(weights)",
                    (driver.upload)(weights_va, expected.as_ptr().cast(), expected.len()),
                )
                .unwrap();
            driver.check("cuCtxSynchronize", (driver.context_sync)()).unwrap();
        }

        // Build a single pre-captured CUDA graph copying `weights_va -> output_va` (zero recapture).
        let mut stream = null_mut();
        let mut graph = null_mut();
        let mut graph_exec = null_mut();
        unsafe {
            driver
                .check("cuStreamCreate", (driver.stream_create)(&mut stream, 0))
                .unwrap();
            driver
                .check("cuGraphCreate", (driver.graph_create)(&mut graph, 0))
                .unwrap();
            let mut node = null_mut();
            let params = CopyParams {
                source: CopyEndpoint {
                    memory_type: CU_MEMORYTYPE_DEVICE as i32,
                    device: weights_va,
                    pitch: weights_bytes,
                    height: 1,
                    ..CopyEndpoint::default()
                },
                destination: CopyEndpoint {
                    memory_type: CU_MEMORYTYPE_DEVICE as i32,
                    device: output_va,
                    pitch: output_bytes,
                    height: 1,
                    ..CopyEndpoint::default()
                },
                width: weights_bytes,
                height: 1,
                depth: 1,
            };
            driver
                .check(
                    "cuGraphAddMemcpyNode",
                    (driver.graph_copy)(&mut node, graph, null(), 0, &params, context),
                )
                .unwrap();
            driver
                .check(
                    "cuGraphInstantiateWithFlags",
                    (driver.graph_instantiate)(&mut graph_exec, graph, 0),
                )
                .unwrap();
            driver
                .check("cuGraphUpload", (driver.graph_upload)(graph_exec, stream))
                .unwrap();
            driver.check("cuStreamSynchronize", (driver.stream_sync)(stream)).unwrap();
            let _ = (driver.graph_destroy)(graph);
        }

        let replay_and_verify = |label: &str| {
            let mut actual = vec![0u8; weights_bytes];
            unsafe {
                driver
                    .check("cuCtxSetCurrent", (driver.context_set)(context))
                    .unwrap();
                driver
                    .check("cuMemsetD8_v2(clear_out)", (driver.zero)(output_va, 0, output_bytes))
                    .unwrap();
                driver
                    .check("cuCtxSynchronize(clear)", (driver.context_sync)())
                    .unwrap();
                driver
                    .check("cuGraphLaunch", (driver.graph_launch)(graph_exec, stream))
                    .unwrap();
                driver
                    .check("cuStreamSynchronize", (driver.stream_sync)(stream))
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH_v2(verify)",
                        (driver.download)(actual.as_mut_ptr().cast(), output_va, actual.len()),
                    )
                    .unwrap();
                driver
                    .check("cuCtxSynchronize(verify)", (driver.context_sync)())
                    .unwrap();
            }
            assert_eq!(actual, expected, "bit-exact graph replay mismatch at {label}");
        };

        // Include a tuning span that straddles chunk 0 / chunk 1 boundary to test L1->L2 downgrade.
        let straddle_va = weights_va + chunk_bytes as u64 - 2048;
        let straddle_len = 4096usize;
        let expected_straddle = expected[(chunk_bytes - 2048)..(chunk_bytes + 2048)].to_vec();

        let mut allocation_bases = HashMap::new();
        allocation_bases.insert("weights".into(), weights_va);
        allocation_bases.insert("output".into(), output_va);
        let mut active_mappings = HashMap::new();
        active_mappings.insert("weights".into(), vec![(weights_va, weights_bytes)]);
        active_mappings.insert("output".into(), vec![(output_va, output_bytes)]);
        let vmm = Arc::new(Mutex::new(RankVmmState {
            driver: Arc::clone(&driver),
            context,
            execution_context: context,
            device,
            rank: 0,
            integrated,
            host_vmm: false,
            compute_partition: None,
            multi_host: false,
            peer_readers: HashMap::new(),
            persistent_worker: None,
            async_transfers: Vec::new(),
            wake_tuning_graphs: Vec::new(),
            surviving_modules: HashMap::new(),
            has_non_vmm_device_allocations: false,
            fixed_allocations: vec![
                FixedVmmAllocation {
                    name: "weights".into(),
                    address: weights_va,
                    nbytes: weights_bytes,
                    pinned: false,
                    preserve_in_level1: true,
                    zero_on_level2_wake: false,
                },
                FixedVmmAllocation {
                    name: "output".into(),
                    address: output_va,
                    nbytes: output_bytes,
                    pinned: false,
                    preserve_in_level1: false,
                    zero_on_level2_wake: true,
                },
            ],
            shared_cache: None,
            allocation_bases,
            reload_plan: None,
            active_mappings,
            balloon_plan: None,
            unmapped_balloon_chunks: HashSet::new(),
            sleeping_level: None,
            sleeping_level1_backing: None,
            poisoned: false,
            undrained_wake_work: false,
            reclaimed_bytes: 0,
            kept_mapped_bytes: 0,
            host_backup_bytes: 0,
            host_backups: Vec::new(),
            host_vmm_backups: Vec::new(),
            host_vmm_location: None,
            host_vmm_alignment: 0,
            progressive_chunks: ProgressiveChunkTracker::default(),
            promotion_staging: None,
            tuning_backups: Vec::new(),
        }));
        let controller = ModelSleepController::new(vec![Arc::downgrade(&vmm)]);

        // 0. Baseline replay parity.
        replay_and_verify("baseline");

        // 1. Measure baseline blocking Level-1 wake latency.
        controller.sleep(SleepLevel::Level1).unwrap();
        let t_block = Instant::now();
        controller.wake().unwrap();
        let blocking_wake_ms = t_block.elapsed().as_secs_f64() * 1000.0;
        replay_and_verify("after_blocking_wake");

        // 2. MORPH-VMM: sleep into Host-VMM handles and wake instantaneously.
        let sleep_out = controller
            .sleep_with_host_vmm(SleepLevel::Level1, chunk_bytes)
            .unwrap();
        assert_eq!(sleep_out.host_backup_bytes, weights_bytes as u64);

        let t_morph = Instant::now();
        controller
            .wake_with_mode(WakeMode::ProgressiveHostVmm { upgrade_chunk_bytes: chunk_bytes })
            .unwrap();
        let morph_wake_ms = t_morph.elapsed().as_secs_f64() * 1000.0;

        let st0 = controller.progressive_status();
        assert!(st0.active);
        assert_eq!(st0.total_chunks, 4);
        assert_eq!(st0.host_chunks, 4);
        assert_eq!(st0.device_chunks, 0);
        assert_eq!(st0.host_bytes, weights_bytes as u64);

        // Immediate pre-captured graph replay while 100% Host-VMM backed (zero recapture!).
        let t_replay = Instant::now();
        replay_and_verify("morph_100pct_host_vmm");
        let first_replay_ms = t_replay.elapsed().as_secs_f64() * 1000.0;

        // 3. Promote 2 chunks (50% Device GDDR7 / 50% Host-VMM) and verify mixed-residency replay.
        let t_prom = Instant::now();
        let step1 = controller.promote_budget_bytes(1).unwrap();
        let promote_one_chunk_ms = t_prom.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(step1.promoted_chunks, 1);
        assert_eq!(step1.remaining_chunks, 3);
        assert!(!step1.complete);

        let step2 = controller.promote_budget_bytes(1).unwrap();
        assert_eq!(step2.promoted_chunks, 1);
        assert_eq!(step2.remaining_chunks, 2);
        let st_mid = controller.progressive_status();
        assert_eq!(st_mid.device_chunks, 2);
        assert_eq!(st_mid.host_chunks, 2);
        replay_and_verify("morph_50pct_mixed_residency");

        // 4. Mid-promotion re-sleep (reuses the 2 live Host-VMM chunks zero-copy) -> instant wake.
        //    Verify `reclaimed_bytes` counts ONLY Device VRAM freed (2 promoted weight chunks +
        //    output slab), NOT the 2 chunks still resident in Host-VMM!
        let mid_sleep = controller
            .sleep_with_host_vmm(SleepLevel::Level1, chunk_bytes)
            .unwrap();
        assert_eq!(mid_sleep.host_backup_bytes, weights_bytes as u64);
        assert_eq!(
            mid_sleep.reclaimed_bytes,
            (chunk_bytes * 2 + output_bytes) as u64
        );
        controller
            .wake_with_mode(WakeMode::ProgressiveHostVmm { upgrade_chunk_bytes: chunk_bytes })
            .unwrap();
        assert_eq!(controller.progressive_status().host_chunks, 4);
        replay_and_verify("morph_after_mid_promotion_resleep");

        // 5. Promote remaining 64 MiB in 32 MiB budgets until 100% Device GDDR7.
        let b1 = controller.promote_budget_bytes(chunk_bytes * 2).unwrap();
        assert_eq!(b1.promoted_chunks, 2);
        assert_eq!(b1.remaining_chunks, 2);
        let b2 = controller.promote_budget_bytes(chunk_bytes * 2).unwrap();
        assert_eq!(b2.promoted_chunks, 2);
        assert_eq!(b2.remaining_chunks, 0);
        assert!(b2.complete);
        assert!(!controller.progressive_status().active);
        replay_and_verify("morph_100pct_device_promoted");

        // 6a. Cross-mode: Host-VMM sleep -> Blocking wake -> replay parity. Unbind the caller
        //     thread context (null) before invoking the controller so any accidental caller-thread
        //     `cuCtxSetCurrent(rank_ctx)` would be caught immediately.
        unsafe {
            driver
                .check("cuCtxSetCurrent(unbind_caller)", (driver.context_set)(null_mut()))
                .unwrap();
        }
        controller
            .sleep_with_host_vmm(SleepLevel::Level1, chunk_bytes)
            .unwrap();
        controller.wake().unwrap();
        let mut caller_ctx_after = context;
        unsafe {
            driver
                .check("cuCtxGetCurrent(after)", (driver.context_get)(&mut caller_ctx_after))
                .unwrap();
        }
        assert!(
            caller_ctx_after.is_null(),
            "controller transition must not bind rank context onto caller thread"
        );
        unsafe {
            driver
                .check("cuCtxSetCurrent(rebind_test)", (driver.context_set)(context))
                .unwrap();
        }
        assert!(!controller.progressive_status().active);
        replay_and_verify("cross_mode_blocking_wake_from_host_vmm");

        // 6b. Cross-mode upgrade-on-wake: classic Vec<u8> L1 sleep -> ProgressiveHostVmm wake ->
        //     replay -> promote 1 chunk -> classic L1 sleep mid-promotion -> blocking wake.
        controller.sleep(SleepLevel::Level1).unwrap();
        controller
            .wake_with_mode(WakeMode::ProgressiveHostVmm { upgrade_chunk_bytes: chunk_bytes })
            .unwrap();
        assert_eq!(controller.progressive_status().host_chunks, 4);
        replay_and_verify("cross_mode_classic_l1_to_progressive_wake");
        controller.promote_budget_bytes(1).unwrap();
        let classic_mid = controller.sleep(SleepLevel::Level1).unwrap();
        assert_eq!(
            classic_mid.reclaimed_bytes,
            (chunk_bytes + output_bytes) as u64
        );
        controller.wake().unwrap();
        assert!(!controller.progressive_status().active);
        replay_and_verify("cross_mode_classic_sleep_mid_promotion");

        // 7. L1 -> L2 downgrade via ModelSleepController::sleep(SleepLevel::Level2) exercises the
        //    scoped-thread path, extracts the boundary-straddling tuning span from Host-VMM backups,
        //    and releases all Host-VMM physical handles cleanly.
        controller
            .sleep_with_host_vmm(SleepLevel::Level1, chunk_bytes)
            .unwrap();
        {
            let mut guard = vmm.lock().unwrap();
            guard.reload_plan = Some(DeviceReloadPlan {
                source_path: PathBuf::new(),
                device_plan: DeviceLoadPlan::empty(),
                relocations: Vec::new(),
                capacity_target: None,
                tuning_output_spans: vec![
                    TuningOutputSpan {
                        address: weights_va,
                        nbytes: 4,
                        replayed_on_cold_wake: true,
                    },
                    TuningOutputSpan {
                        address: straddle_va,
                        nbytes: straddle_len,
                        replayed_on_cold_wake: false,
                    },
                ],
                cold_wake: None,
            });
        }
        let l2 = controller.sleep(SleepLevel::Level2).unwrap();
        assert_eq!(l2.level, 2);
        assert_eq!(l2.host_backup_bytes, 0);
        {
            let guard = vmm.lock().unwrap();
            assert!(guard.host_vmm_backups.is_empty());
            assert_eq!(guard.tuning_backups.len(), 1);
            assert_eq!(guard.tuning_backups[0].address, straddle_va);
            assert_eq!(guard.tuning_backups[0].bytes, expected_straddle);
            assert!(!guard.tuning_backups[0].replayed_on_cold_wake);
        }

        eprintln!(
            "MORPH-VMM 64 MiB SM120 proof: blocking_wake={blocking_wake_ms:.3} ms,              morph_wake={morph_wake_ms:.3} ms ({:.1}x faster wake),              first_replay={first_replay_ms:.3} ms, promote_16mib_chunk={promote_one_chunk_ms:.3} ms",
            blocking_wake_ms / morph_wake_ms.max(1e-6),
        );

        // Clean teardown.
        let remaining = vmm.lock().unwrap().take_teardown_mappings();
        unsafe {
            driver
                .check("cuCtxSetCurrent", (driver.context_set)(context))
                .unwrap();
            for (addr, len) in remaining {
                let _ = (driver.unmap)(addr, len);
            }
            let _ = (driver.executable_destroy)(graph_exec);
            let _ = (driver.stream_destroy)(stream);
            let _ = (driver.release_address)(base_va, total_va);
            let _ = (driver.context_destroy)(context);
        }
    }


    #[test]
    fn live_cuda_vmm_sleep_wake_releases_gpu_codec_with_persistent_worker_and_preserves_downgrade_bytes() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        use crate::runtime_core::driver::{
            Access, CU_DEVICE_ATTRIBUTE_INTEGRATED, CU_MEMHOSTREGISTER_DEVICEMAP, KernelParams,
        };
        use crate::runtime_core::persistent_worker::PersistentWorkerRuntime;
        use flare_selene::shared::{
            codec::{Encoding, Field, Plan},
            gpu_codec::{DeviceSpan, GpuPlan},
            wire::{PackedUnit, packed_unit::Representation},
        };
        use std::sync::atomic::AtomicU64;

        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        let mut device = 0i32;
        let mut context = null_mut();
        let mut major = 0i32;
        let mut minor = 0i32;
        let mut integrated_attr = 0i32;
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(MAJOR)",
                    (driver.device_attribute)(&mut major, 75, device),
                )
                .unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(MINOR)",
                    (driver.device_attribute)(&mut minor, 76, device),
                )
                .unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(INTEGRATED)",
                    (driver.device_attribute)(
                        &mut integrated_attr,
                        CU_DEVICE_ATTRIBUTE_INTEGRATED,
                        device,
                    ),
                )
                .unwrap();
            driver
                .check("cuCtxCreate_v2", (driver.context_create)(&mut context, 0, device))
                .unwrap();
        }
        let integrated = integrated_attr != 0;

        let nvcc = ["/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc"]
            .into_iter()
            .find(|p| std::path::Path::new(p).exists())
            .unwrap_or("nvcc");
        let arch = if (major, minor) == (10, 3) {
            format!("-arch=sm_{major}{minor}a")
        } else {
            format!("-arch=sm_{major}{minor}")
        };
        let unique = format!(
            "flare-vmm-codec-worker-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        )
        .replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_");

        // 1. Compile the real GPU KV codec cubin and a spinning persistent worker kernel.
        let codec_cu = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../ignition/preparation/kv_codec_gpu.cu");
        let codec_cubin_path = std::env::temp_dir().join(format!("{unique}-codec.cubin"));
        let codec_compile = std::process::Command::new(nvcc)
            .args([
                "-cubin",
                "-O3",
                &arch,
                codec_cu.to_str().unwrap(),
                "-o",
                codec_cubin_path.to_str().unwrap(),
            ])
            .output()
            .expect("execute nvcc for kv_codec_gpu.cu");
        assert!(
            codec_compile.status.success(),
            "nvcc failed on kv_codec_gpu.cu: {}",
            String::from_utf8_lossy(&codec_compile.stderr)
        );
        let codec_cubin = std::fs::read(&codec_cubin_path).unwrap();
        let _ = std::fs::remove_file(&codec_cubin_path);

        let worker_src = r#"
extern "C" __global__ void worker_spin(const unsigned int* stop_flag, unsigned long long* metrics) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        unsigned long long iters = 0;
        while (true) {
            unsigned int stop = 0;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(stop) : "l"(stop_flag) : "memory");
            if (stop != 0u) break;
            ++iters;
            asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(metrics), "l"(iters) : "memory");
            asm volatile("nanosleep.u32 500;");
        }
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(metrics + 1), "l"(1ULL) : "memory");
    }
}
"#;
        let worker_cu = std::env::temp_dir().join(format!("{unique}-worker.cu"));
        let worker_cubin_path = std::env::temp_dir().join(format!("{unique}-worker.cubin"));
        std::fs::write(&worker_cu, worker_src).unwrap();
        let worker_compile = std::process::Command::new(nvcc)
            .args([
                "-cubin",
                "-O3",
                &arch,
                worker_cu.to_str().unwrap(),
                "-o",
                worker_cubin_path.to_str().unwrap(),
            ])
            .output()
            .expect("execute nvcc for worker_spin");
        assert!(
            worker_compile.status.success(),
            "nvcc failed on worker_spin: {}",
            String::from_utf8_lossy(&worker_compile.stderr)
        );
        let worker_cubin = std::fs::read(&worker_cubin_path).unwrap();
        let _ = std::fs::remove_file(&worker_cu);
        let _ = std::fs::remove_file(&worker_cubin_path);

        // 2. Allocate one VMM slab, mapped-host persistent worker control/metrics, and persistent
        //    worker graph, plus a live `GpuRankCodec` BEFORE starting the persistent worker.
        let props = AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location { kind: 1, device },
            windows: null_mut(),
            flags: [0; 8],
        };
        let mut gran = 0usize;
        unsafe {
            driver
                .check(
                    "cuMemGetAllocationGranularity",
                    (driver.granularity)(&mut gran, &props, 1),
                )
                .unwrap();
        }
        let slab_bytes = gran.max(2 << 20);
        let mut slab_va = 0u64;
        unsafe {
            driver
                .check(
                    "cuMemAddressReserve",
                    (driver.reserve)(&mut slab_va, slab_bytes, gran, 0, 0),
                )
                .unwrap();
            let mut physical = 0u64;
            driver
                .check(
                    "cuMemCreate",
                    (driver.physical_create)(&mut physical, slab_bytes, &props, 0),
                )
                .unwrap();
            let mapped = (driver.map)(slab_va, slab_bytes, 0, physical, 0);
            (driver.physical_release)(physical);
            driver.check("cuMemMap", mapped).unwrap();
            let access = Access {
                location: Location { kind: 1, device },
                flags: 3,
            };
            driver
                .check("cuMemSetAccess", (driver.access)(slab_va, slab_bytes, &access, 1))
                .unwrap();
            driver
                .check("cuMemsetD8_v2", (driver.zero)(slab_va, 0, slab_bytes))
                .unwrap();
        }
        let pattern: Vec<u8> = (0..4096usize).map(|i| ((i * 29) ^ 0xA3) as u8).collect();
        unsafe {
            driver
                .check(
                    "cuMemcpyHtoD_v2",
                    (driver.upload)(slab_va, pattern.as_ptr().cast(), pattern.len()),
                )
                .unwrap();
        }

        // Initialize GpuRankCodec BEFORE starting the spinning persistent worker (matching
        // ModelRuntime startup ordering).
        let codec_stream = crate::cuda::Stream::open_lowest_priority(context as usize, 0).unwrap();
        let codec_event = codec_stream.blocking_event().unwrap();
        let page_fields = [
            Field {
                offset: 0,
                length: 32_768,
                encoding: Encoding::Fp8Page512,
            },
            Field {
                offset: 32_768,
                length: 4096,
                encoding: Encoding::Bfloat16,
            },
        ];
        let page_total = 36_864usize.next_multiple_of(4096);
        let page_plan = Plan::new(page_total, &page_fields).unwrap();
        let page_gplan = GpuPlan::from_plan(&page_plan).unwrap();
        let codec = Arc::new(Mutex::new(
            crate::offload::GpuRankCodec::new(
                &page_gplan,
                &page_gplan,
                4,
                &codec_cubin,
                &codec_stream,
                &codec_event,
            )
            .unwrap(),
        ));
        let codec_bytes = codec.lock().unwrap().allocated_device_bytes();
        assert!(codec_bytes > 0);
        let shared_codecs: crate::offload::transfer::SharedGpuCodecs =
            Arc::new(Mutex::new(HashMap::new()));
        shared_codecs
            .lock()
            .unwrap()
            .insert((context as usize, 0), Arc::downgrade(&codec));
        let codec_handle = crate::offload::GpuCodecSleepHandle::from_shared(shared_codecs);

        let mut src_mem = codec_stream.mapped_host_buffer(page_total).unwrap();
        let mut dst_mem = codec_stream.mapped_host_buffer(page_total).unwrap();
        for (i, b) in src_mem.bytes_mut().iter_mut().enumerate() {
            *b = (((i * 5) / 11) % 31) as u8;
        }
        let src_addr = codec_stream.mapped_address(&src_mem).unwrap() as u64;
        let dst_addr = codec_stream.mapped_address(&dst_mem).unwrap() as u64;
        let src_spans = [DeviceSpan {
            device: src_addr,
            offset: 0,
            length: page_total,
        }];
        let dst_spans = [DeviceSpan {
            device: dst_addr,
            offset: 0,
            length: page_total,
        }];
        let profile = [0x71u8; 32];

        // Start a real spinning PersistentWorkerRuntime on a non-blocking stream in the same context.
        let worker_ctrl_host = crate::os::map_host(4096).unwrap();
        let mut worker_ctrl_dev = 0u64;
        let mut worker_module = null_mut();
        let mut worker_fn = null_mut();
        let mut worker_stream = null_mut();
        let mut worker_exec = null_mut();
        unsafe {
            driver
                .check("cuCtxSetCurrent", (driver.context_set)(context))
                .unwrap();
            driver
                .check(
                    "cuMemHostRegister_v2(worker_ctrl)",
                    (driver.host_register)(
                        worker_ctrl_host as Handle,
                        4096,
                        CU_MEMHOSTREGISTER_DEVICEMAP,
                    ),
                )
                .unwrap();
            driver
                .check(
                    "cuMemHostGetDevicePointer_v2(worker_ctrl)",
                    (driver.host_device)(&mut worker_ctrl_dev, worker_ctrl_host as Handle, 0),
                )
                .unwrap();
            driver
                .check(
                    "cuModuleLoadData(worker)",
                    (driver.module_load)(&mut worker_module, worker_cubin.as_ptr().cast()),
                )
                .unwrap();
            driver
                .check(
                    "cuModuleGetFunction(worker_spin)",
                    (driver.function)(&mut worker_fn, worker_module, c"worker_spin".as_ptr()),
                )
                .unwrap();
            driver
                .check(
                    "cuStreamCreate(worker)",
                    (driver.stream_create)(&mut worker_stream, CU_STREAM_NON_BLOCKING),
                )
                .unwrap();
            let mut graph = null_mut();
            driver
                .check("cuGraphCreate(worker)", (driver.graph_create)(&mut graph, 0))
                .unwrap();
            let mut stop_ptr = worker_ctrl_dev;
            let mut metrics_ptr = worker_ctrl_dev + 64;
            let mut args: [Handle; 2] = [
                (&mut stop_ptr as *mut u64).cast(),
                (&mut metrics_ptr as *mut u64).cast(),
            ];
            let params = KernelParams {
                function: worker_fn,
                grid: [1, 1, 1],
                block: [32, 1, 1],
                shared: 0,
                arguments: args.as_mut_ptr(),
                extra: null_mut(),
                kernel: null_mut(),
                context: null_mut(),
            };
            let mut node = null_mut();
            driver
                .check(
                    "cuGraphAddKernelNode_v2(worker)",
                    (driver.graph_kernel)(&mut node, graph, std::ptr::null(), 0, &params),
                )
                .unwrap();
            driver
                .check(
                    "cuGraphInstantiateWithFlags(worker)",
                    (driver.graph_instantiate)(&mut worker_exec, graph, 0),
                )
                .unwrap();
            driver
                .check("cuGraphDestroy(worker)", (driver.graph_destroy)(graph))
                .unwrap();
        }
        let persistent_worker = PersistentWorkerRuntime::new(
            "test-worker".into(),
            1,
            Arc::clone(&driver),
            context,
            worker_stream,
            worker_exec,
            worker_ctrl_host,
            worker_ctrl_host + 64,
            2,
        );
        persistent_worker.start().unwrap();
        let read_iters = || unsafe { (*((worker_ctrl_host + 64) as *const AtomicU64)).load(Ordering::Acquire) };
        let spin_deadline = Instant::now() + Duration::from_secs(5);
        while read_iters() == 0 && Instant::now() < spin_deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(read_iters() > 0, "persistent worker should be actively spinning");

        // Pre-sleep encode while persistent worker is resident.
        let (pre_u, pre_pkt) = codec
            .lock()
            .unwrap()
            .encode_from_device_with(
                &page_gplan,
                PackedUnit::default(),
                &profile,
                &src_spans,
                &codec_stream,
                &codec_event,
                |u, b| (u, b.to_vec()),
            )
            .unwrap();
        assert_eq!(pre_u.representation, Representation::Packet as i32);

        let mut active_mappings = HashMap::new();
        active_mappings.insert("weights".into(), vec![(slab_va, slab_bytes)]);
        let mut allocation_bases = HashMap::new();
        allocation_bases.insert("weights".into(), slab_va);
        let vmm = Arc::new(Mutex::new(RankVmmState {
            driver: Arc::clone(&driver),
            context,
            execution_context: context,
            device,
            rank: 0,
            integrated,
            host_vmm: false,
            compute_partition: None,
            multi_host: false,
            peer_readers: HashMap::new(),
            persistent_worker: Some(Arc::clone(&persistent_worker)),
            async_transfers: Vec::new(),
            wake_tuning_graphs: Vec::new(),
            surviving_modules: HashMap::new(),
            has_non_vmm_device_allocations: false,
            fixed_allocations: vec![FixedVmmAllocation {
                name: "weights".into(),
                address: slab_va,
                nbytes: slab_bytes,
                pinned: false,
                preserve_in_level1: true,
                zero_on_level2_wake: false,
            }],
            shared_cache: None,
            balloon_plan: None,
            unmapped_balloon_chunks: HashSet::new(),
            allocation_bases,
            reload_plan: None,
            active_mappings,
            sleeping_level: None,
            sleeping_level1_backing: None,
            poisoned: false,
            undrained_wake_work: false,
            reclaimed_bytes: 0,
            kept_mapped_bytes: 0,
            host_backup_bytes: 0,
            host_backups: Vec::new(),
            host_vmm_backups: Vec::new(),
            host_vmm_location: None,
            host_vmm_alignment: 0,
            progressive_chunks: ProgressiveChunkTracker::default(),
            promotion_staging: None,
            tuning_backups: Vec::new(),
        }));
        let controller = ModelSleepController::new_with_codecs(
            vec![Arc::downgrade(&vmm)],
            Some(Arc::new(codec_handle.clone())),
        );

        // 3. Sleep pauses persistent worker BEFORE freeing GpuRankCodec buffers (zero deadlock)
        //    and accounts for VMM + codec reclaimed bytes.
        let sleep_level = if integrated {
            SleepLevel::Level2
        } else {
            SleepLevel::Level1
        };
        let slept = controller.sleep(sleep_level).unwrap();
        assert_eq!(codec.lock().unwrap().allocated_device_bytes(), 0);
        assert_eq!(slept.reclaimed_bytes, slab_bytes as u64 + codec_bytes);
        assert_eq!(
            controller.status().reclaimed_bytes,
            slab_bytes as u64 + codec_bytes
        );

        // Idempotent sleep preserves codec_bytes in reclaimed_bytes.
        let idempotent = controller.sleep(sleep_level).unwrap();
        assert_eq!(idempotent.reclaimed_bytes, slab_bytes as u64 + codec_bytes);

        // 4. Wake reallocates GpuRankCodec buffers BEFORE restarting persistent worker (zero
        //    deadlock), restores weights, and restarts persistent worker cleanly.
        let woken = controller.wake().unwrap();
        assert_eq!(codec.lock().unwrap().allocated_device_bytes(), codec_bytes);
        assert_eq!(woken.restored_bytes, slab_bytes as u64 + codec_bytes);
        assert!(!controller.status().is_sleeping);
        let iters_after_wake = read_iters();
        let resume_deadline = Instant::now() + Duration::from_secs(5);
        while read_iters() <= iters_after_wake && Instant::now() < resume_deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            read_iters() > iters_after_wake,
            "persistent worker must resume spinning after wake"
        );

        // Verify post-wake codec encode/decode is bit-exact while persistent worker is active.
        dst_mem.bytes_mut().fill(0x5A);
        let (post_u, post_pkt) = codec
            .lock()
            .unwrap()
            .encode_from_device_with(
                &page_gplan,
                PackedUnit::default(),
                &profile,
                &src_spans,
                &codec_stream,
                &codec_event,
                |u, b| (u, b.to_vec()),
            )
            .unwrap();
        assert_eq!(post_u.stored_crc, pre_u.stored_crc);
        assert_eq!(post_u.original_crc, pre_u.original_crc);
        assert_eq!(post_pkt, pre_pkt);
        codec
            .lock()
            .unwrap()
            .decode_to_device(
                &page_gplan,
                &[&post_pkt],
                &dst_spans,
                post_u.stored_crc,
                post_u.original_crc,
                &codec_stream,
                &codec_event,
            )
            .unwrap();
        assert_eq!(dst_mem.bytes(), src_mem.bytes());

        // 5. Verify Level 1 -> Level 2 downgrade preserves codec_reclaimed_bytes and simulated
        //    codec OOM on wake leaves VMM sleeping without re-backing up weights.
        if !integrated {
            let dir = std::env::temp_dir().join(format!("{unique}-reload"));
            std::fs::create_dir_all(&dir).unwrap();
            let reload_file = dir.join("weights.bin");
            let mut reload_bytes = vec![0u8; slab_bytes];
            reload_bytes[..pattern.len()].copy_from_slice(&pattern);
            std::fs::write(&reload_file, &reload_bytes).unwrap();
            vmm.lock().unwrap().reload_plan = Some(DeviceReloadPlan {
                source_path: reload_file,
                device_plan: DeviceLoadPlan::empty(),
                relocations: Vec::new(),
                capacity_target: None,
                tuning_output_spans: Vec::new(),
                cold_wake: None,
            });

            let l1 = controller.sleep(SleepLevel::Level1).unwrap();
            assert_eq!(l1.reclaimed_bytes, slab_bytes as u64 + codec_bytes);
            let l2 = controller.sleep(SleepLevel::Level2).unwrap();
            assert_eq!(l2.reclaimed_bytes, slab_bytes as u64 + codec_bytes);
            assert_eq!(
                controller.status().reclaimed_bytes,
                slab_bytes as u64 + codec_bytes
            );

            // Simulate recoverable CUDA OOM during codec reallocation on wake: VMM stays
            // sleeping (no remap/re-backup) and a retry with the real codec succeeds cleanly.
            struct OomCodec;
            impl CodecSleepController for OomCodec {
                fn release_device_buffers(&self) -> Result<u64> {
                    Ok(0)
                }
                fn reallocate_device_buffers(&self) -> Result<u64> {
                    Err(Error::admission(
                        AdmissionError::Capacity,
                        "simulated GPU codec OOM on wake",
                    ))
                }
            }
            let oom_controller = ModelSleepController::new_with_codecs(
                vec![Arc::downgrade(&vmm)],
                Some(Arc::new(OomCodec)),
            );
            let oom_err = oom_controller.wake().unwrap_err();
            assert!(matches!(oom_err, Error::Admission(AdmissionError::Capacity(_))));
            assert!(vmm.lock().unwrap().sleeping_level == Some(SleepLevel::Level2));
            assert!(!vmm.lock().unwrap().poisoned);

            let retried = controller.wake().unwrap();
            assert_eq!(retried.restored_bytes, slab_bytes as u64 + codec_bytes);
            assert_eq!(codec.lock().unwrap().allocated_device_bytes(), codec_bytes);
            let _ = std::fs::remove_dir_all(&dir);
        }

        // Strict teardown order: stop persistent worker -> drop codec/stream -> detach VMM -> destroy.
        persistent_worker.stop().unwrap();
        persistent_worker.invalidate_metrics();
        drop(src_mem);
        drop(dst_mem);
        drop(codec);
        drop(codec_event);
        drop(codec_stream);
        let remaining = vmm.lock().unwrap().take_teardown_mappings();
        unsafe {
            driver
                .check("cuCtxSetCurrent", (driver.context_set)(context))
                .unwrap();
            for (addr, len) in remaining {
                let _ = (driver.unmap)(addr, len);
            }
            let _ = (driver.executable_destroy)(worker_exec);
            let _ = (driver.stream_destroy)(worker_stream);
            let _ = (driver.module_unload)(worker_module);
            let _ = (driver.release_address)(slab_va, slab_bytes);
            let _ = (driver.host_unregister)(worker_ctrl_host as Handle);
            crate::os::unmap_host(worker_ctrl_host, 4096);
            let _ = (driver.context_destroy)(context);
        }
    }

    #[cfg(feature = "server")]
    #[test]
    fn live_cuda_vmm_pure_diffusion_runtime_sleep_wake_roundtrip() {
        use crate::runtime_core::driver::{Access, CU_DEVICE_ATTRIBUTE_INTEGRATED, MemsetParams};
        use crate::scheduler::DiffusionPolicyConfig;
        use crate::server::diffusion_runtime::{
            DiffusionEvent, DiffusionRequest, DiffusionRuntime,
            tests::{MockDiffusionExecutor, test_diffusion_manifest_and_config},
        };
        use std::collections::BTreeMap;

        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }

        struct CudaSleepTestGuard {
            driver: Arc<Driver>,
            context: Handle,
            stream: Handle,
            graph_exec: Handle,
            vmm: Option<Arc<Mutex<RankVmmState>>>,
            weights_va: u64,
            weights_bytes: usize,
            checked: bool,
        }

        impl CudaSleepTestGuard {
            fn cleanup_checked(&mut self) -> Result<()> {
                self.checked = true;
                unsafe {
                    self.driver
                        .check("cuCtxSetCurrent(cleanup)", (self.driver.context_set)(self.context))?;
                    let undrained = self
                        .vmm
                        .as_ref()
                        .is_some_and(|v| v.lock().unwrap().undrained_wake_work);
                    if !undrained {
                        if let Some(vmm) = self.vmm.take() {
                            let remaining = vmm.lock().unwrap().take_teardown_mappings();
                            for (addr, len) in remaining {
                                self.driver
                                    .check("cuMemUnmap(cleanup)", (self.driver.unmap)(addr, len))?;
                            }
                        }
                        if self.weights_va != 0 {
                            self.driver.check(
                                "cuMemAddressFree(cleanup)",
                                (self.driver.release_address)(self.weights_va, self.weights_bytes),
                            )?;
                            self.weights_va = 0;
                        }
                    }
                    if !self.graph_exec.is_null() {
                        self.driver.check(
                            "cuGraphExecDestroy(cleanup)",
                            (self.driver.executable_destroy)(self.graph_exec),
                        )?;
                        self.graph_exec = null_mut();
                    }
                    if !self.stream.is_null() {
                        self.driver.check(
                            "cuStreamDestroy(cleanup)",
                            (self.driver.stream_destroy)(self.stream),
                        )?;
                        self.stream = null_mut();
                    }
                    if !self.context.is_null() {
                        self.driver.check(
                            "cuCtxDestroy(cleanup)",
                            (self.driver.context_destroy)(self.context),
                        )?;
                        self.context = null_mut();
                    }
                }
                Ok(())
            }
        }

        impl Drop for CudaSleepTestGuard {
            fn drop(&mut self) {
                if self.checked {
                    return;
                }
                let _ = self.cleanup_checked();
            }
        }

        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        let mut device = 0i32;
        let mut context = null_mut();
        let mut stream = null_mut();
        let mut integrated_attr = 0i32;
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(INTEGRATED)",
                    (driver.device_attribute)(
                        &mut integrated_attr,
                        CU_DEVICE_ATTRIBUTE_INTEGRATED,
                        device,
                    ),
                )
                .unwrap();
            driver
                .check("cuCtxCreate_v2", (driver.context_create)(&mut context, 0, device))
                .unwrap();
            driver
                .check("cuStreamCreate", (driver.stream_create)(&mut stream, 0))
                .unwrap();
        }
        let mut guard = CudaSleepTestGuard {
            driver: Arc::clone(&driver),
            context,
            stream,
            graph_exec: null_mut(),
            vmm: None,
            weights_va: 0,
            weights_bytes: 0,
            checked: false,
        };

        let integrated = integrated_attr != 0;
        let props = AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location { kind: 1, device },
            windows: null_mut(),
            flags: [0; 8],
        };
        let mut gran = 0usize;
        unsafe {
            driver
                .check(
                    "cuMemGetAllocationGranularity",
                    (driver.granularity)(&mut gran, &props, 1),
                )
                .unwrap();
        }
        let weights_bytes = gran.max(2 << 20);
        let access = Access {
            location: Location { kind: 1, device },
            flags: 3,
        };
        let mut weights_va = 0u64;
        unsafe {
            driver
                .check(
                    "cuMemAddressReserve",
                    (driver.reserve)(&mut weights_va, weights_bytes, gran, 0, 0),
                )
                .unwrap();
            guard.weights_va = weights_va;
            guard.weights_bytes = weights_bytes;
            let mut physical = 0u64;
            driver
                .check(
                    "cuMemCreate",
                    (driver.physical_create)(&mut physical, weights_bytes, &props, 0),
                )
                .unwrap();
            let mapped = (driver.map)(weights_va, weights_bytes, 0, physical, 0);
            (driver.physical_release)(physical);
            driver.check("cuMemMap", mapped).unwrap();
            driver
                .check(
                    "cuMemSetAccess",
                    (driver.access)(weights_va, weights_bytes, &access, 1),
                )
                .unwrap();
        }

        // Capture a real CUDA graph executable targeting the tail of the fixed-VA allocation
        // BEFORE sleep so post-wake replay proves zero-recapture execution at the same VA.
        let marker_va = weights_va + (weights_bytes - 4096) as u64;
        unsafe {
            let mut graph = null_mut();
            driver.check("cuGraphCreate", (driver.graph_create)(&mut graph, 0)).unwrap();
            let mut node = null_mut();
            let params = MemsetParams {
                destination: marker_va,
                pitch: 4096,
                value: 0x5A,
                element_size: 1,
                width: 4096,
                height: 1,
            };
            driver
                .check(
                    "cuGraphAddMemsetNode",
                    (driver.graph_memset)(&mut node, graph, std::ptr::null(), 0, &params, context),
                )
                .unwrap();
            let mut exec = null_mut();
            driver
                .check(
                    "cuGraphInstantiateWithFlags",
                    (driver.graph_instantiate)(&mut exec, graph, 0),
                )
                .unwrap();
            let _ = (driver.graph_destroy)(graph);
            guard.graph_exec = exec;
        }

        let expected_weights: Vec<u8> = (0..weights_bytes)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xff) as u8)
            .collect();
        unsafe {
            driver
                .check(
                    "cuMemcpyHtoD_v2",
                    (driver.upload)(weights_va, expected_weights.as_ptr().cast(), weights_bytes),
                )
                .unwrap();
        }

        let mut allocation_bases = HashMap::new();
        allocation_bases.insert("weights".to_owned(), weights_va);
        let mut active_mappings = HashMap::new();
        active_mappings.insert("weights".to_owned(), vec![(weights_va, weights_bytes)]);
        let vmm = Arc::new(Mutex::new(RankVmmState {
            driver: Arc::clone(&driver),
            context,
            execution_context: context,
            device,
            rank: 0,
            integrated,
            host_vmm: false,
            compute_partition: None,
            multi_host: false,
            peer_readers: HashMap::new(),
            persistent_worker: None,
            async_transfers: Vec::new(),
            wake_tuning_graphs: Vec::new(),
            surviving_modules: HashMap::new(),
            has_non_vmm_device_allocations: false,
            fixed_allocations: vec![FixedVmmAllocation {
                name: "weights".into(),
                address: weights_va,
                nbytes: weights_bytes,
                pinned: false,
                preserve_in_level1: true,
                zero_on_level2_wake: false,
            }],
            shared_cache: None,
            allocation_bases,
            reload_plan: None,
            active_mappings,
            balloon_plan: None,
            unmapped_balloon_chunks: HashSet::new(),
            sleeping_level: None,
            sleeping_level1_backing: None,
            poisoned: false,
            undrained_wake_work: false,
            reclaimed_bytes: 0,
            kept_mapped_bytes: 0,
            host_backup_bytes: 0,
            host_backups: Vec::new(),
            host_vmm_backups: Vec::new(),
            host_vmm_location: None,
            host_vmm_alignment: 0,
            progressive_chunks: ProgressiveChunkTracker::default(),
            promotion_staging: None,
            tuning_backups: Vec::new(),
        }));
        guard.vmm = Some(Arc::clone(&vmm));
        let controller = ModelSleepController::new(vec![Arc::downgrade(&vmm)]);

        let (manifest, config) = test_diffusion_manifest_and_config(Vec::new());
        let exec_manifest = manifest.clone();
        let runtime = DiffusionRuntime::start_with_executor(
            &manifest,
            config,
            8,
            32,
            DiffusionPolicyConfig::default(),
            move || {
                Ok(MockDiffusionExecutor::new(
                    exec_manifest,
                    Arc::new(|w, h, seed| vec![(seed & 0xff) as u8; (w * h * 3) as usize]),
                ))
            },
        )
        .unwrap();
        runtime.attach_sleep_controller(controller);

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let run_one = |seed: u64| {
            let mut gens = runtime
                .generate(vec![DiffusionRequest {
                    prompt_tokens: vec![1, 2, 3],
                    prompt_positions: Vec::new(),
                    vision_token_indices: Vec::new(),
                    vision_images: Vec::new(),
                    resolution_index: 0,
                    total_steps: 2,
                    seed,
                    core_parameters: BTreeMap::new(),
                    partial_images: 0,
                    cohort: crate::execution::AdapterCohort::base(),
                }])
                .unwrap();
            rt.block_on(async {
                while let Some(ev) = gens[0].events.recv().await {
                    if let DiffusionEvent::Completed(img) = ev {
                        return img.bytes;
                    }
                }
                panic!("expected completed diffusion image");
            })
        };

        assert_eq!(run_one(7), vec![7u8; 16 * 16 * 3]);

        if integrated {
            let err = runtime
                .sleep(SleepLevel::Level1, std::time::Duration::from_secs(5))
                .unwrap_err();
            assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));
        } else {
            let sleep_report = runtime
                .sleep(SleepLevel::Level1, std::time::Duration::from_secs(5))
                .unwrap();
            assert_eq!(sleep_report.level, 1);
            assert_eq!(sleep_report.reclaimed_bytes, weights_bytes as u64);
            assert_eq!(sleep_report.host_backup_bytes, weights_bytes as u64);
            assert!(runtime.sleep_status().is_sleeping);

            let wake_report = runtime.wake_up().unwrap();
            assert_eq!(wake_report.restored_bytes, weights_bytes as u64);
            assert!(!runtime.sleep_status().is_sleeping);

            // Verify Level 1 host backup restored the exact fixed-VA weight bytes.
            let mut actual_weights = vec![0u8; weights_bytes];
            unsafe {
                driver
                    .check("cuCtxSetCurrent", (driver.context_set)(context))
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH_v2",
                        (driver.download)(
                            actual_weights.as_mut_ptr().cast(),
                            weights_va,
                            weights_bytes,
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(actual_weights, expected_weights);

            // Replay the EXACT pre-sleep CUDA graph executable without recapturing and verify
            // it writes 0x5A into the remapped fixed-VA tail.
            let mut marker_readback = vec![0u8; 4096];
            unsafe {
                driver
                    .check(
                        "cuGraphLaunch(post-wake)",
                        (driver.graph_launch)(guard.graph_exec, stream),
                    )
                    .unwrap();
                driver
                    .check("cuStreamSynchronize(post-wake)", (driver.stream_sync)(stream))
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH_v2(marker)",
                        (driver.download)(marker_readback.as_mut_ptr().cast(), marker_va, 4096),
                    )
                    .unwrap();
            }
            assert_eq!(marker_readback, vec![0x5Au8; 4096]);
            assert_eq!(run_one(9), vec![9u8; 16 * 16 * 3]);
        }

        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
        guard.cleanup_checked().unwrap();
    }

    #[cfg(feature = "server")]
    #[test]
    fn live_cuda_vmm_pure_diffusion_http_idle_sleep_and_wake_on_request_roundtrip() {
        use crate::runtime_core::driver::{Access, CU_DEVICE_ATTRIBUTE_INTEGRATED, MemsetParams};
        use crate::scheduler::DiffusionPolicyConfig;
        use crate::server::diffusion_runtime::{
            DiffusionRuntime,
            tests::{MockDiffusionExecutor, test_diffusion_manifest_and_config},
        };
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }

        struct CudaIdleSleepTestGuard {
            driver: Arc<Driver>,
            context: Handle,
            stream: Handle,
            graph_exec: Handle,
            vmm: Option<Arc<Mutex<RankVmmState>>>,
            weights_va: u64,
            weights_bytes: usize,
            checked: bool,
        }

        impl CudaIdleSleepTestGuard {
            fn cleanup_checked(&mut self) -> Result<()> {
                self.checked = true;
                unsafe {
                    self.driver.check(
                        "cuCtxSetCurrent(cleanup)",
                        (self.driver.context_set)(self.context),
                    )?;
                    let undrained = self
                        .vmm
                        .as_ref()
                        .is_some_and(|v| v.lock().unwrap().undrained_wake_work);
                    if !undrained {
                        if let Some(vmm) = self.vmm.take() {
                            let remaining = vmm.lock().unwrap().take_teardown_mappings();
                            for (addr, len) in remaining {
                                self.driver
                                    .check("cuMemUnmap(cleanup)", (self.driver.unmap)(addr, len))?;
                            }
                        }
                        if self.weights_va != 0 {
                            self.driver.check(
                                "cuMemAddressFree(cleanup)",
                                (self.driver.release_address)(self.weights_va, self.weights_bytes),
                            )?;
                            self.weights_va = 0;
                        }
                    }
                    if !self.graph_exec.is_null() {
                        self.driver.check(
                            "cuGraphExecDestroy(cleanup)",
                            (self.driver.executable_destroy)(self.graph_exec),
                        )?;
                        self.graph_exec = null_mut();
                    }
                    if !self.stream.is_null() {
                        self.driver.check(
                            "cuStreamDestroy(cleanup)",
                            (self.driver.stream_destroy)(self.stream),
                        )?;
                        self.stream = null_mut();
                    }
                    if !self.context.is_null() {
                        self.driver.check(
                            "cuCtxDestroy(cleanup)",
                            (self.driver.context_destroy)(self.context),
                        )?;
                        self.context = null_mut();
                    }
                }
                Ok(())
            }
        }

        impl Drop for CudaIdleSleepTestGuard {
            fn drop(&mut self) {
                if !self.checked {
                    let _ = self.cleanup_checked();
                }
            }
        }

        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        let mut device = 0i32;
        let mut context = null_mut();
        let mut stream = null_mut();
        let mut integrated_attr = 0i32;
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(INTEGRATED)",
                    (driver.device_attribute)(
                        &mut integrated_attr,
                        CU_DEVICE_ATTRIBUTE_INTEGRATED,
                        device,
                    ),
                )
                .unwrap();
            driver
                .check("cuCtxCreate_v2", (driver.context_create)(&mut context, 0, device))
                .unwrap();
            driver
                .check("cuStreamCreate", (driver.stream_create)(&mut stream, 0))
                .unwrap();
        }
        let mut guard = CudaIdleSleepTestGuard {
            driver: Arc::clone(&driver),
            context,
            stream,
            graph_exec: null_mut(),
            vmm: None,
            weights_va: 0,
            weights_bytes: 0,
            checked: false,
        };

        let integrated = integrated_attr != 0;
        if integrated {
            // Level-2 reload requires a backing file reload plan; this test validates discrete
            // Level-1 Auto idle sleep and zero-recapture wake-on-request.
            guard.cleanup_checked().unwrap();
            return;
        }

        let props = AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location { kind: 1, device },
            windows: null_mut(),
            flags: [0; 8],
        };
        let mut gran = 0usize;
        unsafe {
            driver
                .check(
                    "cuMemGetAllocationGranularity",
                    (driver.granularity)(&mut gran, &props, 1),
                )
                .unwrap();
        }
        let weights_bytes = gran.max(2 << 20);
        let access = Access {
            location: Location { kind: 1, device },
            flags: 3,
        };
        let mut weights_va = 0u64;
        unsafe {
            driver
                .check(
                    "cuMemAddressReserve",
                    (driver.reserve)(&mut weights_va, weights_bytes, gran, 0, 0),
                )
                .unwrap();
            guard.weights_va = weights_va;
            guard.weights_bytes = weights_bytes;
            let mut physical = 0u64;
            driver
                .check(
                    "cuMemCreate",
                    (driver.physical_create)(&mut physical, weights_bytes, &props, 0),
                )
                .unwrap();
            let mapped = (driver.map)(weights_va, weights_bytes, 0, physical, 0);
            (driver.physical_release)(physical);
            driver.check("cuMemMap", mapped).unwrap();
            driver
                .check(
                    "cuMemSetAccess",
                    (driver.access)(weights_va, weights_bytes, &access, 1),
                )
                .unwrap();
        }

        let marker_va = weights_va + (weights_bytes - 4096) as u64;
        unsafe {
            let mut graph = null_mut();
            driver.check("cuGraphCreate", (driver.graph_create)(&mut graph, 0)).unwrap();
            let mut node = null_mut();
            let params = MemsetParams {
                destination: marker_va,
                pitch: 4096,
                value: 0x3C,
                element_size: 1,
                width: 4096,
                height: 1,
            };
            driver
                .check(
                    "cuGraphAddMemsetNode",
                    (driver.graph_memset)(&mut node, graph, std::ptr::null(), 0, &params, context),
                )
                .unwrap();
            let mut exec = null_mut();
            driver
                .check(
                    "cuGraphInstantiateWithFlags",
                    (driver.graph_instantiate)(&mut exec, graph, 0),
                )
                .unwrap();
            let _ = (driver.graph_destroy)(graph);
            guard.graph_exec = exec;
        }

        let expected_weights: Vec<u8> = (0..weights_bytes)
            .map(|i| ((i.wrapping_mul(17) ^ (i >> 5)) & 0xff) as u8)
            .collect();
        unsafe {
            driver
                .check(
                    "cuMemcpyHtoD_v2",
                    (driver.upload)(weights_va, expected_weights.as_ptr().cast(), weights_bytes),
                )
                .unwrap();
        }

        let mut allocation_bases = HashMap::new();
        allocation_bases.insert("weights".to_owned(), weights_va);
        let mut active_mappings = HashMap::new();
        active_mappings.insert("weights".to_owned(), vec![(weights_va, weights_bytes)]);
        let vmm = Arc::new(Mutex::new(RankVmmState {
            driver: Arc::clone(&driver),
            context,
            execution_context: context,
            device,
            rank: 0,
            integrated,
            host_vmm: false,
            compute_partition: None,
            multi_host: false,
            peer_readers: HashMap::new(),
            persistent_worker: None,
            async_transfers: Vec::new(),
            wake_tuning_graphs: Vec::new(),
            surviving_modules: HashMap::new(),
            has_non_vmm_device_allocations: false,
            fixed_allocations: vec![FixedVmmAllocation {
                name: "weights".into(),
                address: weights_va,
                nbytes: weights_bytes,
                pinned: false,
                preserve_in_level1: true,
                zero_on_level2_wake: false,
            }],
            shared_cache: None,
            allocation_bases,
            reload_plan: None,
            active_mappings,
            balloon_plan: None,
            unmapped_balloon_chunks: HashSet::new(),
            sleeping_level: None,
            sleeping_level1_backing: None,
            poisoned: false,
            undrained_wake_work: false,
            reclaimed_bytes: 0,
            kept_mapped_bytes: 0,
            host_backup_bytes: 0,
            host_backups: Vec::new(),
            host_vmm_backups: Vec::new(),
            host_vmm_location: None,
            host_vmm_alignment: 0,
            progressive_chunks: ProgressiveChunkTracker::default(),
            promotion_staging: None,
            tuning_backups: Vec::new(),
        }));
        guard.vmm = Some(Arc::clone(&vmm));
        let controller = ModelSleepController::new(vec![Arc::downgrade(&vmm)]);

        let (manifest, config) = test_diffusion_manifest_and_config(Vec::new());
        let exec_manifest = manifest.clone();
        let runtime = Arc::new(
            DiffusionRuntime::start_with_executor(
                &manifest,
                config,
                8,
                32,
                DiffusionPolicyConfig::default(),
                move || {
                    Ok(MockDiffusionExecutor::new(
                        exec_manifest,
                        Arc::new(|w, h, seed| vec![(seed & 0xff) as u8; (w * h * 3) as usize]),
                    ))
                },
            )
            .unwrap(),
        );
        runtime.attach_sleep_controller(controller);

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let (shutdown_tx, _) = tokio::sync::watch::channel(false);
            let capabilities = Arc::new(runtime.capabilities().clone());
            let response_model = runtime.config().model_id.clone();
            let state = Arc::new(crate::server::test_pure_diffusion_http_state(
                runtime.clone(),
                capabilities,
                response_model,
                Some(Duration::from_millis(80)),
                crate::execution::IdleSleepLevel::Auto,
                true,
                shutdown_tx.clone(),
            ));
            let idle_state = state.clone();
            let idle_task = tokio::spawn(async move {
                crate::server::idle_sleep_loop(idle_state, Duration::from_millis(80)).await;
            });
            let app = crate::server::router(state.clone(), &[], 1024 * 1024);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let serving = tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });

            // 1. Wait for automatic VMM idle sleep to reclaim physical GPU backing.
            let deadline = Instant::now() + Duration::from_secs(5);
            while !runtime.sleep_status().is_sleeping && Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
            let sleeping = runtime.sleep_status();
            assert!(sleeping.is_sleeping, "pure-diffusion server must auto-sleep on idle");
            assert_eq!(sleeping.level, Some(1));
            assert_eq!(sleeping.reclaimed_bytes, weights_bytes as u64);

            // 2. Arriving POST /v1/images/generations wakes VMM transparently and serves HTTP 200.
            let body = r#"{"prompt":"wake test","size":"16x16","num_inference_steps":2,"seed":11}"#;
            let mut stream_tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
            let req = format!(
                "POST /v1/images/generations HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream_tcp.write_all(req.as_bytes()).await.unwrap();
            let mut resp = Vec::new();
            stream_tcp.read_to_end(&mut resp).await.unwrap();
            let text = String::from_utf8_lossy(&resp);
            assert!(text.starts_with("HTTP/1.1 200"), "unexpected response: {text}");
            assert!(!runtime.sleep_status().is_sleeping);

            let _ = shutdown_tx.send(true);
            let _ = idle_task.await;
            serving.abort();
            let _ = serving.await;
            let _ = AtomicBool::new(false);
        });

        // 3. Verify weights restored verbatim and pre-sleep CUgraphExec replays without recapture.
        let mut actual_weights = vec![0u8; weights_bytes];
        let mut marker_readback = vec![0u8; 4096];
        unsafe {
            driver
                .check("cuCtxSetCurrent", (driver.context_set)(context))
                .unwrap();
            driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (driver.download)(
                        actual_weights.as_mut_ptr().cast(),
                        weights_va,
                        weights_bytes,
                    ),
                )
                .unwrap();
            driver
                .check(
                    "cuGraphLaunch(post-auto-wake)",
                    (driver.graph_launch)(guard.graph_exec, stream),
                )
                .unwrap();
            driver
                .check(
                    "cuStreamSynchronize(post-auto-wake)",
                    (driver.stream_sync)(stream),
                )
                .unwrap();
            driver
                .check(
                    "cuMemcpyDtoH_v2(marker)",
                    (driver.download)(marker_readback.as_mut_ptr().cast(), marker_va, 4096),
                )
                .unwrap();
        }
        assert_eq!(actual_weights, expected_weights);
        assert_eq!(marker_readback, vec![0x3Cu8; 4096]);

        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
        guard.cleanup_checked().unwrap();
    }

    #[test]
    fn live_cuda_early_tuning_direct_dyn_smem_fallback_and_exclusive_module_l2_wake() {
        use std::io::Write as _;
        use crate::runtime_core::{
            Memory, ResolvedAllocation, TuningReplayContext,
            driver::{Access, CU_DEVICE_ATTRIBUTE_INTEGRATED},
            execute_cold_wake_tuning_graph,
            format::{CU_STREAM_MEM_OP_WRITE_VALUE_32, Function, Graph},
            payload::DeviceLoadPlan,
            protobuf::wire,
        };

        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        let mut device = 0i32;
        let mut context = null_mut();
        let mut integrated_attr = 0i32;
        let mut sm_count = 0i32;
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(INTEGRATED)",
                    (driver.device_attribute)(
                        &mut integrated_attr,
                        CU_DEVICE_ATTRIBUTE_INTEGRATED,
                        device,
                    ),
                )
                .unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)",
                    (driver.device_attribute)(&mut sm_count, 16, device),
                )
                .unwrap();
            driver
                .check("cuCtxCreate_v2", (driver.context_create)(&mut context, 0, device))
                .unwrap();
        }
        let integrated = integrated_attr != 0;
        let device_sms = sm_count.max(1) as u32;

        // PTX module (tuning-exclusive, stateless) that reads a 32-bit raw weight from `src`,
        // exercises the top word of a 64 KiB (> 48 KiB default) dynamic shared-memory window,
        // writes `raw ^ 0xA5A51234` to `dst`, and writes terminal status `0` to `status`.
        let ptx_module: Arc<[u8]> = Arc::from(
            concat!(
                ".version 8.0\n",
                ".target sm_80\n",
                ".address_size 64\n",
                ".extern .shared .align 4 .b8 dyn_smem[];\n",
                ".visible .entry repack_dyn_smem(\n",
                "    .param .u64 p_src,\n",
                "    .param .u64 p_dst,\n",
                "    .param .u64 p_status\n",
                ")\n",
                "{\n",
                "    .reg .u64 %rd<4>;\n",
                "    .reg .u32 %r<4>;\n",
                "    ld.param.u64 %rd0, [p_src];\n",
                "    ld.param.u64 %rd1, [p_dst];\n",
                "    ld.param.u64 %rd2, [p_status];\n",
                "    ld.global.u32 %r0, [%rd0];\n",
                "    xor.b32 %r1, %r0, 0xA5A51234;\n",
                "    mov.u64 %rd3, dyn_smem;\n",
                "    add.u64 %rd3, %rd3, 65532;\n",
                "    st.shared.u32 [%rd3], %r1;\n",
                "    bar.sync 0;\n",
                "    ld.shared.u32 %r2, [%rd3];\n",
                "    st.global.u32 [%rd1], %r2;\n",
                "    mov.u32 %r3, 0;\n",
                "    st.global.u32 [%rd2], %r3;\n",
                "    ret;\n",
                "}\n\0",
            )
            .as_bytes()
            .to_vec(),
        );

        let props = AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location { kind: 1, device },
            windows: null_mut(),
            flags: [0; 8],
        };
        let mut gran = 0usize;
        unsafe {
            driver
                .check(
                    "cuMemGetAllocationGranularity",
                    (driver.granularity)(&mut gran, &props, 1),
                )
                .unwrap();
        }
        let weights_bytes = gran.max(2 << 20);
        let cache_bytes = weights_bytes;
        let total_va = weights_bytes + cache_bytes;
        let mut base_va = 0u64;
        unsafe {
            driver
                .check(
                    "cuMemAddressReserve",
                    (driver.reserve)(&mut base_va, total_va, gran, 0, 0),
                )
                .unwrap();
        }
        let weights_va = base_va;
        let cache_va = base_va + weights_bytes as u64;
        let dst_offset = 4096usize;
        let status_offset = 8192usize;
        let marker_offset = 12288usize;
        let dst_va = weights_va + dst_offset as u64;
        let status_va = weights_va + status_offset as u64;
        let marker_va = weights_va + marker_offset as u64;

        let map_slab = |va: u64, nbytes: usize| unsafe {
            let mut physical = 0u64;
            driver
                .check(
                    "cuMemCreate(test)",
                    (driver.physical_create)(&mut physical, nbytes, &props, 0),
                )
                .unwrap();
            driver
                .check("cuMemMap(test)", (driver.map)(va, nbytes, 0, physical, 0))
                .unwrap();
            driver
                .check("cuMemRelease(test)", (driver.physical_release)(physical))
                .unwrap();
            let access = Access {
                location: Location { kind: 1, device },
                flags: 3,
            };
            driver
                .check("cuMemSetAccess(test)", (driver.access)(va, nbytes, &access, 1))
                .unwrap();
            driver
                .check("cuMemsetD8_v2(test)", (driver.zero)(va, 0, nbytes))
                .unwrap();
        };
        map_slab(weights_va, weights_bytes);
        map_slab(cache_va, cache_bytes);

        let raw_word = 0x1122_3344u32;
        let expected_repacked = raw_word ^ 0xA5A5_1234u32;

        // Write a tiny local weight payload file for Level-2 direct-I/O reload.
        let mut payload_bytes = vec![0u8; 4096];
        payload_bytes[..4].copy_from_slice(&raw_word.to_le_bytes());
        let reload_path = std::env::temp_dir().join(format!(
            "flare_early_tuning_l2_test_{}.bin",
            std::process::id()
        ));
        {
            let mut file = std::fs::File::create(&reload_path).unwrap();
            file.write_all(&payload_bytes).unwrap();
            file.sync_all().unwrap();
        }
        unsafe {
            driver
                .check(
                    "cuMemcpyHtoD_v2(seed_raw)",
                    (driver.upload)(weights_va, raw_word.to_le_bytes().as_ptr().cast(), 4),
                )
                .unwrap();
            driver
                .check("cuCtxSynchronize(seed_raw)", (driver.context_sync)())
                .unwrap();
        }

        fn encode_record<M: prost::Message>(msg: &M, out: &mut Vec<u8>) {
            let body = msg.encode_to_vec();
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(&body);
        }
        let ptr_arg = |offset: u64| wire::Blob {
            data: vec![0u8; 8],
            relocations: vec![wire::Relocation {
                offset: 0,
                target: Some(wire::Reference {
                    allocation: "weights".into(),
                    offset,
                }),
                kind: 0,
            }],
        };
        let kernel_node = wire::Node {
            operation: Some(wire::node::Operation::Kernel(wire::Kernel {
                function: 0,
                grid: vec![1, 1, 1],
                block: vec![32, 1, 1],
                // 64 KiB > 48 KiB default forces on-demand cuFuncSetAttribute(8, 65536).
                shared: 65_536,
                arguments: vec![
                    ptr_arg(0),
                    ptr_arg(dst_offset as u64),
                    ptr_arg(status_offset as u64),
                ],
                attributes: vec![],
                cooperative_grid_policy: 0,
                reserve_sms: 0,
                min_compute_sms: 0,
            })),
        };

        // 1. Direct-launch tuning graph (1 kernel node with 64 KiB dynamic shared memory).
        let mut direct_bytes = Vec::new();
        encode_record(&kernel_node, &mut direct_bytes);
        let direct_cold_graph = ColdWakeTuningGraph {
            name: "repack_direct".into(),
            status_address: status_va,
            graph_header: Graph {
                name: "repack_direct".into(),
                resource: "g_direct".into(),
                node_count: 1,
                edge_count: 0,
                flags: 0,
                functions: vec![0],
                min_compute_sms: 1,
                max_cluster_size: 0,
            },
            graph_bytes: direct_bytes,
            functions: vec![Function {
                id: 0,
                module: "mod_exclusive_repack".into(),
                symbol: "repack_dyn_smem".into(),
                parameter_sizes: vec![8, 8, 8],
                attributes: vec![],
            }],
            exclusive_modules: vec![("mod_exclusive_repack".into(), Arc::clone(&ptx_module))],
        };

        // 2. Fallback CUgraphExec tuning graph (kernel -> BatchMemOp Write32 marker).
        let mut fallback_bytes = Vec::new();
        encode_record(&kernel_node, &mut fallback_bytes);
        let batch_marker_node = wire::Node {
            operation: Some(wire::node::Operation::BatchMemOp(wire::BatchMemOp {
                ops: vec![wire::BatchMemOpEntry {
                    operation: CU_STREAM_MEM_OP_WRITE_VALUE_32,
                    address: Some(wire::Reference {
                        allocation: "weights".into(),
                        offset: marker_offset as u64,
                    }),
                    value: 0xCAFE_BABEu64,
                    flags: 0,
                }],
                flags: 0,
            })),
        };
        encode_record(&batch_marker_node, &mut fallback_bytes);
        let edge_0_to_1 = wire::Edge {
            source: 0,
            destination: 1,
            data: vec![0u8; 8],
        };
        encode_record(&edge_0_to_1, &mut fallback_bytes);
        let fallback_cold_graph = ColdWakeTuningGraph {
            name: "repack_fallback".into(),
            status_address: status_va,
            graph_header: Graph {
                name: "repack_fallback".into(),
                resource: "g_fallback".into(),
                node_count: 2,
                edge_count: 1,
                flags: 0,
                functions: vec![0],
                min_compute_sms: 1,
                max_cluster_size: 0,
            },
            graph_bytes: fallback_bytes,
            functions: vec![Function {
                id: 0,
                module: "mod_exclusive_repack".into(),
                symbol: "repack_dyn_smem".into(),
                parameter_sizes: vec![8, 8, 8],
                attributes: vec![],
            }],
            exclusive_modules: vec![("mod_exclusive_repack".into(), Arc::clone(&ptx_module))],
        };

        let reference_allocations = HashMap::from([(
            "weights".to_string(),
            ResolvedAllocation {
                address: weights_va,
                nbytes: weights_bytes,
                memory: Memory::Device,
            },
        )]);
        let empty_surviving: HashMap<String, Handle> = HashMap::new();
        let read_u32 = |va: u64| -> u32 {
            let mut buf = [0u8; 4];
            unsafe {
                driver.check("cuCtxSetCurrent", (driver.context_set)(context)).unwrap();
                driver
                    .check("cuMemcpyDtoH_v2", (driver.download)(buf.as_mut_ptr().cast(), va, 4))
                    .unwrap();
            }
            u32::from_le_bytes(buf)
        };

        // Verify hoisted SM-bounds check rejects oversized `min_compute_sms` on the fallback path
        // before touching GPU state.
        let mut oversized_fallback = ColdWakeTuningGraph {
            name: fallback_cold_graph.name.clone(),
            status_address: fallback_cold_graph.status_address,
            graph_header: fallback_cold_graph.graph_header.clone(),
            graph_bytes: fallback_cold_graph.graph_bytes.clone(),
            functions: fallback_cold_graph.functions.clone(),
            exclusive_modules: fallback_cold_graph.exclusive_modules.clone(),
        };
        oversized_fallback.graph_header.min_compute_sms = device_sms + 100;
        let sm_ctx = TuningReplayContext {
            driver: &driver,
            base_context: context,
            execution_context: context,
            rank: 0,
            device_sms,
            partition_cluster: None,
            reference_allocations: &reference_allocations,
            host_vmm: false,
            surviving_modules: &empty_surviving,
            deadline: Instant::now() + Duration::from_secs(30),
            phase_label: "test-sm-bounds",
            drain_timeout: Duration::from_secs(5),
            load_exclusive_modules: true,
        };
        let sm_err = unsafe { execute_cold_wake_tuning_graph(&sm_ctx, &oversized_fallback) }
            .expect_err("oversized min_compute_sms on fallback path must fail closed");
        assert!(sm_err.drained);

        // Run direct-launch path (64 KiB dyn shared mem raised on demand + exclusive module load/unload).
        let direct_ctx = TuningReplayContext {
            driver: &driver,
            base_context: context,
            execution_context: context,
            rank: 0,
            device_sms,
            partition_cluster: None,
            reference_allocations: &reference_allocations,
            host_vmm: false,
            surviving_modules: &empty_surviving,
            deadline: Instant::now() + Duration::from_secs(30),
            phase_label: "test-direct",
            drain_timeout: Duration::from_secs(5),
            load_exclusive_modules: true,
        };
        unsafe { execute_cold_wake_tuning_graph(&direct_ctx, &direct_cold_graph) }
            .map_err(|e| e.error)
            .expect("direct-launch 64 KiB dyn-smem tuning graph must succeed");
        assert_eq!(read_u32(dst_va), expected_repacked);
        assert_eq!(read_u32(status_va), 0);

        // Zero dst/marker/status and exercise the fallback CUgraphExec path (`BatchMemOp`).
        unsafe {
            driver.check("cuMemsetD8_v2(reset)", (driver.zero)(dst_va, 0, 12288)).unwrap();
            driver.check("cuCtxSynchronize(reset)", (driver.context_sync)()).unwrap();
        }
        let fallback_ctx = TuningReplayContext {
            driver: &driver,
            base_context: context,
            execution_context: context,
            rank: 0,
            device_sms,
            partition_cluster: None,
            reference_allocations: &reference_allocations,
            host_vmm: false,
            surviving_modules: &empty_surviving,
            deadline: Instant::now() + Duration::from_secs(30),
            phase_label: "test-fallback",
            drain_timeout: Duration::from_secs(5),
            load_exclusive_modules: true,
        };
        unsafe { execute_cold_wake_tuning_graph(&fallback_ctx, &fallback_cold_graph) }
            .map_err(|e| e.error)
            .expect("fallback CUgraphExec 64 KiB dyn-smem + BatchMemOp graph must succeed");
        assert_eq!(read_u32(dst_va), expected_repacked);
        assert_eq!(read_u32(marker_va), 0xCAFE_BABE);
        assert_eq!(read_u32(status_va), 0);

        // Now run a full Level-2 VMM sleep + cold wake via `ModelSleepController` verifying that:
        // 1. VMM weights & shared_cache are unmapped on Level-2 sleep,
        // 2. On Level-2 wake, weights are zeroed + raw payload reloaded from disk,
        // 3. `cold_wake` reloads the exclusive stateless cubin on demand and replays the 64 KiB
        //    dynamic-shared-memory tuning graph BEFORE `shared_cache` is remapped, then unloads
        //    the exclusive cubin again,
        // 4. Post-wake device memory contains exact repacked output and status 0.
        let mut active_mappings = HashMap::new();
        active_mappings.insert("weights".to_string(), vec![(weights_va, weights_bytes)]);
        active_mappings.insert("shared_cache".to_string(), vec![(cache_va, cache_bytes)]);
        let mut allocation_bases = HashMap::new();
        allocation_bases.insert("weights".to_string(), weights_va);
        allocation_bases.insert("shared_cache".to_string(), cache_va);

        // Seed a deferred tuning word at `dst_va + 4` that overlaps an 8-byte early output span
        // `(dst_va, 8)` so Level-2 sleep/wake and L1->L2 downgrade both verify producer-tagged
        // ordering (`early` replay -> `deferred` restore) under byte-range overlap on real GPU memory.
        let overlap_deferred_word: u32 = 0x5566_7788;
        unsafe {
            driver
                .check(
                    "cuMemcpyHtoD_v2(overlap_deferred)",
                    (driver.upload)(
                        dst_va + 4,
                        (&overlap_deferred_word as *const u32).cast(),
                        std::mem::size_of::<u32>(),
                    ),
                )
                .unwrap();
            driver
                .check("cuCtxSynchronize(overlap_deferred)", (driver.context_sync)())
                .unwrap();
        }

        let reload_file = Arc::new(std::fs::File::open(&reload_path).unwrap());
        let device_plan = DeviceLoadPlan::single_contiguous_for_test(reload_file, weights_va, 4096);
        let reload_plan = DeviceReloadPlan {
            source_path: reload_path.clone(),
            device_plan,
            relocations: Vec::new(),
            capacity_target: None,
            tuning_output_spans: vec![
                TuningOutputSpan {
                    address: dst_va,
                    nbytes: 8,
                    replayed_on_cold_wake: true,
                },
                // Contained overlapping deferred output inside `(dst_va, 8)` plus a separate
                // deferred output at `marker_va`: both must survive Level-2 sleep and L1->L2
                // downgrade and be restored after `repack_direct` replays on Level-2 wake.
                TuningOutputSpan {
                    address: dst_va + 4,
                    nbytes: 4,
                    replayed_on_cold_wake: false,
                },
                TuningOutputSpan {
                    address: marker_va,
                    nbytes: 4,
                    replayed_on_cold_wake: false,
                },
            ],
            cold_wake: Some(ColdWakeReplayPlan {
                graphs: vec![direct_cold_graph],
                reference_allocations,
                host_vmm: false,
                compute_partition: None,
                device_sms,
            }),
        };
        let state = RankVmmState {
            driver: Arc::clone(&driver),
            context,
            execution_context: context,
            device,
            rank: 0,
            integrated,
            host_vmm: false,
            compute_partition: None,
            multi_host: false,
            peer_readers: HashMap::new(),
            persistent_worker: None,
            async_transfers: Vec::new(),
            wake_tuning_graphs: Vec::new(),
            surviving_modules: HashMap::new(),
            has_non_vmm_device_allocations: false,
            fixed_allocations: vec![FixedVmmAllocation {
                name: "weights".into(),
                address: weights_va,
                nbytes: weights_bytes,
                pinned: false,
                preserve_in_level1: true,
                zero_on_level2_wake: true,
            }],
            shared_cache: Some(SharedCachePlan {
                chunks: vec![crate::runtime_core::cache_memory::PhysicalChunkPlan {
                    bytes: cache_bytes as u64,
                    tier: ChunkTier::Device,
                    mappings: vec![("shared_cache".into(), cache_va, cache_bytes as u64)],
                    shared_host_group: None,
                    read_only: false,
                }],
                allocation_names: vec!["shared_cache".into()],
                zero_ranges: vec![(cache_va, cache_bytes)],
                host_location: None,
                shared_host_kv: None,
            }),
            allocation_bases,
            active_mappings,
            balloon_plan: None,
            unmapped_balloon_chunks: HashSet::new(),
            reload_plan: Some(reload_plan),
            sleeping_level: None,
            sleeping_level1_backing: None,
            host_backups: Vec::new(),
            host_vmm_backups: Vec::new(),
            host_vmm_location: None,
            host_vmm_alignment: 0,
            progressive_chunks: ProgressiveChunkTracker::default(),
            promotion_staging: None,
            tuning_backups: Vec::new(),
            host_backup_bytes: 0,
            reclaimed_bytes: 0,
            kept_mapped_bytes: 0,
            poisoned: false,
            undrained_wake_work: false,
        };
        let state_arc = Arc::new(Mutex::new(state));
        let controller = ModelSleepController::new(vec![Arc::downgrade(&state_arc)]);

        let l2_sleep = controller.sleep(SleepLevel::Level2).unwrap();
        assert_eq!(l2_sleep.level, 2);
        assert_eq!(l2_sleep.host_backup_bytes, 0);
        assert_eq!(l2_sleep.reclaimed_bytes, (weights_bytes + cache_bytes) as u64);

        let l2_wake = controller.wake().unwrap();
        assert_eq!(l2_wake.restored_bytes, (weights_bytes + cache_bytes) as u64);
        assert_eq!(read_u32(weights_va), raw_word);
        assert_eq!(read_u32(dst_va), expected_repacked);
        assert_eq!(read_u32(dst_va + 4), overlap_deferred_word);
        assert_eq!(read_u32(marker_va), 0xCAFE_BABE);
        assert_eq!(read_u32(status_va), 0);

        // Also exercise Level-1 sleep -> Level-2 downgrade -> Level-2 cold wake on the same
        // overlapping early + deferred spans.
        let l1_sleep = controller.sleep(SleepLevel::Level1).unwrap();
        assert_eq!(l1_sleep.level, 1);
        assert_eq!(l1_sleep.host_backup_bytes, weights_bytes as u64);
        let l1_to_l2 = controller.sleep(SleepLevel::Level2).unwrap();
        assert_eq!(l1_to_l2.level, 2);
        assert_eq!(l1_to_l2.host_backup_bytes, 0);
        let l2_wake_after_downgrade = controller.wake().unwrap();
        assert_eq!(
            l2_wake_after_downgrade.restored_bytes,
            (weights_bytes + cache_bytes) as u64
        );
        assert_eq!(read_u32(weights_va), raw_word);
        assert_eq!(read_u32(dst_va), expected_repacked);
        assert_eq!(read_u32(dst_va + 4), overlap_deferred_word);
        assert_eq!(read_u32(marker_va), 0xCAFE_BABE);
        assert_eq!(read_u32(status_va), 0);

        // Clean up VMM mappings, VA reservation, temp payload file, and CUDA context.
        let remaining = state_arc.lock().unwrap().take_teardown_mappings();
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(context)).unwrap();
            for (addr, len) in remaining {
                let _ = (driver.unmap)(addr, len);
            }
            let _ = (driver.release_address)(base_va, total_va);
            let _ = (driver.context_destroy)(context);
        }
        let _ = std::fs::remove_file(&reload_path);
    }

    // Each rank has 20 device pages; pages above the last boundary stay permanently mapped.
    fn balloon_rank_plan(boundaries: &[u32]) -> BalloonPlan {
        let end = *boundaries.last().unwrap();
        let floor = boundaries[1];
        BalloonPlan {
            max_device_pages: 20,
            balloonable_device_end: end,
            active_device_pages: 20,
            page_bytes: 1,
            granule_pages: floor,
            min_low_page: floor,
            min_balloonable_page: floor + (20 - end),
            max_device_bytes: 20,
            chunks: boundaries
                .windows(2)
                .enumerate()
                .map(|(chunk_index, pair)| BalloonChunkDescriptor {
                    chunk_index,
                    bytes: u64::from(pair[1] - pair[0]),
                    mappings: Vec::new(),
                    first_page: pair[0],
                    end_page: pair[1],
                })
                .collect(),
        }
    }

    #[test]
    fn balloon_ranks_align_both_hole_boundaries_and_reclaim_only_whole_chunks() {
        let a = balloon_rank_plan(&[0, 4, 8, 12, 16, 20]);
        let b = balloon_rank_plan(&[0, 3, 5, 8, 10, 12, 15, 18]);
        // The upper bound moves 18 -> 16 -> 15 -> 12, and the floor moves 4 -> 5 -> 8.
        for plans in [[&a, &b], [&b, &a]] {
            let floor = resolve_balloon_target(plans.into_iter(), 0).unwrap();
            assert_eq!((floor.aligned_hole, floor.balloonable_end), (8, 12));
            assert_eq!(floor.aligned, 16);
            for plan in plans {
                let unmapped = plan.chunks_to_unmap(8, 12, &HashSet::new());
                assert_eq!(unmapped.iter().map(|chunk| chunk.bytes).sum::<u64>(), 4);
            }
            let grow = resolve_balloon_target(plans.into_iter(), 17).unwrap();
            assert_eq!((grow.aligned_hole, grow.balloonable_end), (12, 12));
            assert_eq!(grow.aligned, 20);
        }
    }

    #[test]
    fn balloon_ranks_reject_a_collapsed_band_even_for_a_full_capacity_target() {
        let a = balloon_rank_plan(&[0, 4, 8, 12, 16, 20]);
        let b = balloon_rank_plan(&[0, 3, 5, 8, 10, 13, 15, 18]);
        for target in [0, 20] {
            assert!(resolve_balloon_target([&a, &b].into_iter(), target).is_none());
        }
    }

    #[test]
    fn resolve_balloon_target_bytes_handles_padded_top_chunk_roundtrip_and_one_chunk_shrink() {
        const MIB: u64 = 1024 * 1024;
        const CHUNK_BYTES: u64 = 2 * MIB;
        const PAGE_BYTES: u64 = 64 * 1024;
        // 1,000 logical pages (64 KiB each) split into 31 full 32-page (2 MiB) chunks covering
        // [0..992) plus one permanently mapped padded top chunk covering [992..1000) (8 logical
        // pages occupying a full 2 MiB physical VMM allocation).
        let chunks: Vec<BalloonChunkDescriptor> = (0..31u32)
            .map(|idx| BalloonChunkDescriptor {
                chunk_index: idx as usize,
                bytes: CHUNK_BYTES,
                mappings: Vec::new(),
                first_page: idx * 32,
                end_page: (idx + 1) * 32,
            })
            .collect();
        let padded = BalloonPlan {
            max_device_pages: 1000,
            balloonable_device_end: 992,
            active_device_pages: 40,
            page_bytes: PAGE_BYTES,
            granule_pages: 32,
            min_low_page: 32,
            min_balloonable_page: 40,
            max_device_bytes: 32 * CHUNK_BYTES,
            chunks,
        };
        // Keeping chunk 0 [0..32) + padded top [992..1000) gives 40 active pages and 4 MiB mapped.
        // Posting that exact 4 MiB must stay at 40 pages (not grow to 72 pages / 6 MiB).
        let stay = resolve_balloon_target_bytes([&padded].into_iter(), 4 * MIB).unwrap();
        assert_eq!((stay.aligned_hole, stay.aligned), (32, 40));

        // 72 active pages (chunks 0, 1 + padded top) = 6 MiB mapped.
        let six_mib = resolve_balloon_target_bytes([&padded].into_iter(), 6 * MIB).unwrap();
        assert_eq!((six_mib.aligned_hole, six_mib.aligned), (64, 72));

        // Subtracting one chunk (-2 MiB from 6 MiB -> 4 MiB) must step down to 40 pages / 4 MiB.
        let shrink_one = resolve_balloon_target_bytes([&padded].into_iter(), 6 * MIB - CHUNK_BYTES)
            .unwrap();
        assert_eq!((shrink_one.aligned_hole, shrink_one.aligned), (32, 40));

        // Requesting 0 bytes clamps cleanly to the floor (40 pages / 4 MiB).
        let floor = resolve_balloon_target_bytes([&padded].into_iter(), 0).unwrap();
        assert_eq!((floor.aligned_hole, floor.aligned), (32, 40));

        // Multi-rank TP=2 sum across two identical padded ranks: 8 MiB -> 40 pages, 12 MiB -> 72.
        let tp2_stay =
            resolve_balloon_target_bytes([&padded, &padded].into_iter(), 8 * MIB).unwrap();
        assert_eq!((tp2_stay.aligned_hole, tp2_stay.aligned), (32, 40));
        let tp2_grow =
            resolve_balloon_target_bytes([&padded, &padded].into_iter(), 12 * MIB).unwrap();
        assert_eq!((tp2_grow.aligned_hole, tp2_grow.aligned), (64, 72));
    }

    fn balloon_rank_state(driver: &Arc<Driver>, rank: usize, plan: BalloonPlan) -> RankVmmState {
        RankVmmState {
            driver: Arc::clone(driver),
            context: null_mut(),
            execution_context: null_mut(),
            device: 0,
            rank,
            integrated: false,
            host_vmm: false,
            compute_partition: None,
            multi_host: false,
            peer_readers: HashMap::new(),
            persistent_worker: None,
            async_transfers: Vec::new(),
            wake_tuning_graphs: Vec::new(),
            surviving_modules: HashMap::new(),
            has_non_vmm_device_allocations: false,
            fixed_allocations: Vec::new(),
            shared_cache: None,
            allocation_bases: HashMap::new(),
            reload_plan: None,
            active_mappings: HashMap::new(),
            balloon_plan: Some(plan),
            unmapped_balloon_chunks: HashSet::new(),
            sleeping_level: None,
            sleeping_level1_backing: None,
            poisoned: false,
            undrained_wake_work: false,
            reclaimed_bytes: 0,
            kept_mapped_bytes: 0,
            host_backup_bytes: 0,
            host_backups: Vec::new(),
            host_vmm_backups: Vec::new(),
            host_vmm_location: None,
            host_vmm_alignment: 0,
            progressive_chunks: ProgressiveChunkTracker::default(),
            promotion_staging: None,
            tuning_backups: Vec::new(),
        }
    }

    #[test]
    fn balloon_controller_preserves_undrained_peer_work_after_rank_drop() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        let rank = |index, boundaries: &[u32]| {
            Arc::new(Mutex::new(balloon_rank_state(
                &driver,
                index,
                balloon_rank_plan(boundaries),
            )))
        };
        for undrained in [false, true] {
            let a = rank(0, &[0, 4, 8, 12, 16, 20]);
            let b = rank(1, &[0, 3, 5, 8, 10, 12, 15, 18]);
            let controller = ModelSleepController::new(vec![Arc::downgrade(&a), Arc::downgrade(&b)]);
            let geometry = controller.cache_capacity_geometry().unwrap();
            assert_eq!(geometry.resizable_device_end, 12);
            assert_eq!(geometry.min_device_pages, 16);
            assert_eq!(controller.align_cache_capacity_pages(0).unwrap(), 16);
            {
                let mut states = [a.lock().unwrap(), b.lock().unwrap()];
                states[1].undrained_wake_work = undrained;
                controller.poison_failed_transition(&mut states);
            }
            drop(b);
            assert_eq!(controller.has_undrained_work(), undrained);
            let peer = a.lock().unwrap();
            assert!(peer.poisoned);
            assert_eq!(peer.has_undrained_wake_work(), undrained);
        }
    }

    #[test]
    fn balloon_plan_aligns_heterogeneous_planes_and_keeps_execution_row_aliases_mapped() {
        use super::super::cache_memory::{Chunk, Layout, PhysicalChunkPlan};
        use flare_selene::geometry::{CacheGeometry, Plane};

        let align = 2u64 << 20;
        let cache = CacheGeometry {
            page_tokens: 128,
            page_capacity: 64,
            row_capacity: 4,
            row: Plane {
                name: "state".into(),
                address: 0x1000_0000,
                unit_bytes: 2 << 20,
            },
            planes: vec![
                Plane {
                    name: "kv_big".into(),
                    address: 0x2000_0000,
                    unit_bytes: 1 << 20, // 2 pages per 2 MiB granule
                },
                Plane {
                    name: "kv_small".into(),
                    address: 0x3000_0000,
                    unit_bytes: 256 << 10, // 8 pages per 2 MiB granule
                },
            ],
            snapshot_pages: vec![],
            codec_fields: vec![],
            placement: Default::default(),
        };
        let mut layout = Layout::new(&cache, 4, &[align, align], align).unwrap();
        layout.split_balloon_granules(&cache, cache.page_capacity, 64);
        layout.verify_physical_invariants(&cache, 4);
        let plane_nbytes = vec![
            ("state".to_owned(), (8 << 20) as usize),
            ("kv_big".to_owned(), (64 << 20) as usize),
            ("kv_small".to_owned(), (16 << 20) as usize),
        ];
        let mut plan_sc = layout.physical_plan(&cache, &plane_nbytes, None);
        // Alias pages [0..8) on kv_small into execution row 0. Execution rows stay live for every
        // request, so the chunk must never be unmapped.
        for chunk in &mut plan_sc.chunks {
            if chunk.mappings.len() == 1
                && chunk.mappings[0].0 == "kv_small"
                && chunk.mappings[0].1 == 0x3000_0000
            {
                chunk
                    .mappings
                    .push(("state".to_owned(), 0x1000_0000, chunk.bytes));
                break;
            }
        }
        let bp = BalloonPlan::build(&plan_sc, &cache, None).expect("expected balloon plan");
        assert_eq!(bp.max_device_pages, 64);
        assert_eq!(bp.balloonable_device_end, 64);
        assert!(
            bp.chunks
                .iter()
                .all(|c| c.mappings.len() == 1 && c.mappings[0].0 != "state")
        );
        // Pages [0..8) alias an execution row on kv_small, so min_balloonable_page == 8.
        assert_eq!(bp.min_balloonable_page, 8);
        // Requesting 17 pages aligns up to 24 (multiple of kv_small's 8-page 2 MiB granule!).
        assert_eq!(bp.align_pages(17), 24);
        // Requesting below min_balloonable_page clamps cleanly to 8.
        assert_eq!(bp.align_pages(0), 8);

        let mut unmapped = HashSet::new();
        let to_unmap = bp.chunks_to_unmap(24, bp.balloonable_device_end, &unmapped);
        assert!(!to_unmap.is_empty());
        assert!(to_unmap.iter().all(|c| c.first_page >= 24));
        for c in &to_unmap {
            unmapped.insert(c.chunk_index);
        }
        // Reclaimed bytes equal exact 40 pages * (1 MiB + 256 KiB) = 50 MiB!
        let reclaimed = bp.max_device_bytes - bp.mapped_bytes(&unmapped);
        assert_eq!(reclaimed, 40 * ((1 << 20) + (256 << 10)));

        // Growing from 24 -> 40 remaps exactly [24..40) = 16 pages * 1.25 MiB = 20 MiB!
        let to_remap = bp.chunks_to_remap(40, &unmapped);
        let restored: u64 = to_remap.iter().map(|c| c.bytes).sum();
        assert_eq!(restored, 16 * ((1 << 20) + (256 << 10)));
        assert!(to_remap.iter().all(|c| c.first_page >= 24 && c.end_page <= 40));

        // Verify unused import warning avoided
        let _ = std::mem::size_of::<Chunk>();
        let _ = std::mem::size_of::<PhysicalChunkPlan>();
    }

    #[test]
    fn balloon_plan_unmaps_top_snapshot_aliases_and_preserves_page0_and_extend_pinned_planes() {
        use super::super::cache_memory::Layout;
        use flare_selene::geometry::{CacheGeometry, Plane};

        let align = 2u64 << 20;
        // 1. Top snapshot-aliased layout (real Layout::new with execution < row_capacity):
        //    8 rows, execution = 4, so 4 snapshot rows alias the top device pages.
        let mut cache = CacheGeometry {
            page_tokens: 128,
            page_capacity: 64,
            row_capacity: 8,
            row: Plane {
                name: "state".into(),
                address: 0x1000_0000,
                unit_bytes: 2 << 20,
            },
            planes: vec![
                Plane {
                    name: "kv_big".into(),
                    address: 0x2000_0000,
                    unit_bytes: 1 << 20,
                },
                Plane {
                    name: "kv_small".into(),
                    address: 0x3000_0000,
                    unit_bytes: 256 << 10,
                },
            ],
            snapshot_pages: vec![],
            codec_fields: vec![],
            placement: Default::default(),
        };
        let mut layout = Layout::new(&cache, 4, &[align, align], align).unwrap();
        layout.split_balloon_granules(&cache, cache.page_capacity, 64);
        layout.verify_physical_invariants(&cache, 4);
        // Runtime geometry publishes one alias page range per snapshot row.
        cache.snapshot_pages = layout.aliases.clone();
        assert!(cache.snapshot_pages.iter().all(|r| r.start >= 48 && r.end <= 64));
        let plane_nbytes = vec![
            ("state".to_owned(), (16 << 20) as usize),
            ("kv_big".to_owned(), (64 << 20) as usize),
            ("kv_small".to_owned(), (16 << 20) as usize),
        ];
        let plan_sc = layout.physical_plan(&cache, &plane_nbytes, None);
        let aliased: Vec<usize> = plan_sc
            .chunks
            .iter()
            .enumerate()
            .filter(|(_, c)| c.mappings.len() == 2 && c.mappings[0].0 != "state")
            .map(|(idx, _)| idx)
            .collect();
        assert!(!aliased.is_empty());
        let bp = BalloonPlan::build(&plan_sc, &cache, Some(64)).expect("expected balloon plan");
        assert_eq!(bp.max_device_pages, 64);
        assert_eq!(
            bp.balloonable_device_end, 64,
            "snapshot-aliased top band must be balloonable"
        );
        // Every snapshot-aliased chunk is balloonable with its KV mapping first and its
        // snapshot-row alias second, inside the snapshot rows above execution rows [0..4).
        let snapshot_rows_start = cache.row.address + 4 * cache.row.unit_bytes;
        for idx in &aliased {
            let chunk = bp
                .chunks
                .iter()
                .find(|c| c.chunk_index == *idx)
                .expect("snapshot-aliased chunk must be balloonable");
            assert_eq!(chunk.bytes, plan_sc.chunks[*idx].bytes);
            assert_eq!(chunk.mappings.len(), 2);
            assert_ne!(chunk.mappings[0].0, "state");
            assert_eq!(chunk.mappings[0].2 as u64, chunk.bytes);
            assert_eq!(chunk.mappings[1].0, "state");
            assert!(chunk.mappings[1].1 >= snapshot_rows_start);
            assert!(chunk.mappings[1].2 as u64 <= chunk.bytes);
            assert!(chunk.first_page >= 48);
        }
        // Page 0 and at least one full granule stay permanently mapped even for target=0.
        assert!(bp.min_low_page >= 8);
        assert!(bp.align_pages(0) >= bp.min_balloonable_page);
        assert!(bp.min_balloonable_page < bp.max_device_pages);
        let unmapped_all = bp.chunks_to_unmap(bp.min_low_page, bp.balloonable_device_end, &HashSet::new());
        assert!(unmapped_all.iter().all(|c| c.first_page >= bp.min_low_page && c.end_page <= bp.balloonable_device_end));
        for idx in &aliased {
            assert!(
                unmapped_all.iter().any(|c| c.chunk_index == *idx),
                "shrinking to the floor must unmap snapshot-aliased chunk {idx}"
            );
        }
        let mut unmapped: HashSet<usize> = unmapped_all.iter().map(|c| c.chunk_index).collect();
        let reclaimed = bp.max_device_bytes - bp.mapped_bytes(&unmapped);
        assert_eq!(reclaimed, unmapped_all.iter().map(|c| c.bytes).sum::<u64>());
        // Growing back to the full device ceiling remaps every snapshot-aliased chunk.
        let remapped = bp.chunks_to_remap(bp.balloonable_device_end, &unmapped);
        for idx in &aliased {
            assert!(remapped.iter().any(|c| c.chunk_index == *idx));
        }
        unmapped.clear();
        assert_eq!(bp.mapped_bytes(&unmapped), bp.max_device_bytes);

        // Without published snapshot ranges every row alias is treated as an execution row and
        // the aliased top band stays permanently mapped.
        let unpublished = CacheGeometry {
            snapshot_pages: vec![],
            ..cache.clone()
        };
        let kept = BalloonPlan::build(&plan_sc, &unpublished, Some(64)).expect("expected balloon plan");
        assert!(kept.balloonable_device_end < 64 && kept.balloonable_device_end >= 48);
        assert!(kept.chunks.iter().all(|c| c.mappings.len() == 1));

        // 2. Two-tier `--kv-cache-extend` with `pin_in_device` plane:
        //    total pages = 96, local_device_pages = 48, kv_small pinned in device across all 96.
        let ext_cache = CacheGeometry {
            page_capacity: 96,
            row_capacity: 4,
            snapshot_pages: vec![],
            ..cache.clone()
        };
        let mut ext_layout = Layout::new(&ext_cache, 4, &[align, align], align).unwrap();
        ext_layout
            .split_host_tier_with_pins(&ext_cache, 48, &[false, true])
            .unwrap();
        ext_layout.split_balloon_granules(&ext_cache, 48, 64);
        let ext_nbytes = vec![
            ("state".to_owned(), (8 << 20) as usize),
            ("kv_big".to_owned(), (96 << 20) as usize),
            ("kv_small".to_owned(), (24 << 20) as usize),
        ];
        let ext_sc = ext_layout.physical_plan(&ext_cache, &ext_nbytes, None);
        let ext_bp = BalloonPlan::build(&ext_sc, &ext_cache, Some(48)).expect("expected two-tier balloon plan");
        assert_eq!(ext_bp.max_device_pages, 48);
        assert!(ext_bp.balloonable_device_end <= 48);
        assert!(ext_bp.chunks.iter().all(|c| c.end_page <= 48));
        assert!(ext_bp.align_pages(0) >= 8 && ext_bp.align_pages(0) < 48);
    }

    #[test]
    fn balloon_plan_keeps_chunks_aliasing_snapshot_rows_without_kv_conflicts_mapped() {
        use super::super::cache_memory::{ChunkTier, Layout, PhysicalChunkPlan};
        use flare_selene::geometry::{CacheGeometry, Plane};

        // kv_big's 62.5 MiB plane rounds up to 64 MiB, and some snapshot rows land only in
        // that alignment padding, so they publish no KV conflict range.
        let align = 2u64 << 20;
        let execution = 8u64;
        let mut cache = CacheGeometry {
            page_tokens: 128,
            page_capacity: 1000,
            row_capacity: execution + 16,
            row: Plane {
                name: "state".into(),
                address: 0x1000_0000,
                unit_bytes: 256 << 10,
            },
            planes: vec![
                Plane {
                    name: "kv_big".into(),
                    address: 0x2000_0000,
                    unit_bytes: 64 << 10,
                },
                Plane {
                    name: "kv_small".into(),
                    address: 0x3000_0000,
                    unit_bytes: 4 << 10,
                },
            ],
            snapshot_pages: vec![],
            codec_fields: vec![],
            placement: Default::default(),
        };
        let mut layout = Layout::new(&cache, execution, &[align, align], align).unwrap();
        layout.split_balloon_granules(&cache, cache.page_capacity, 64);
        layout.verify_physical_invariants(&cache, execution);
        cache.snapshot_pages = layout.aliases.clone();
        let plane_nbytes = vec![
            ("state".to_owned(), (6 << 20) as usize),
            ("kv_big".to_owned(), (64 << 20) as usize),
            ("kv_small".to_owned(), (4 << 20) as usize),
        ];
        let plan = layout.physical_plan(&cache, &plane_nbytes, None);
        let snapshot_rows_start = cache.row.address + execution * cache.row.unit_bytes;
        let kv_pages = |mapping: &(String, u64, u64)| {
            let plane = cache.planes.iter().find(|p| p.name == mapping.0).unwrap();
            let rel = mapping.1 - plane.address;
            let first = (rel / plane.unit_bytes) as u32;
            let end = (rel + mapping.2)
                .div_ceil(plane.unit_bytes)
                .min(cache.page_capacity) as u32;
            first..end
        };
        let rows_withheld = |chunk: &PhysicalChunkPlan| {
            let pages = kv_pages(&chunk.mappings[0]);
            let (_, addr, len) = &chunk.mappings[1];
            let first_row = (addr - cache.row.address) / cache.row.unit_bytes;
            let end_row = (addr - cache.row.address + len)
                .div_ceil(cache.row.unit_bytes)
                .min(cache.row_capacity);
            (first_row..end_row).all(|row| {
                let range = &cache.snapshot_pages[(row - execution) as usize];
                !range.is_empty() && range.start < pages.end && pages.start < range.end
            })
        };
        let aliased: Vec<usize> = plan
            .chunks
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                c.tier == ChunkTier::Device
                    && c.mappings.len() == 2
                    && c.mappings[0].0 != "state"
                    && c.mappings[0].2 == c.bytes
                    && c.mappings[1].0 == "state"
                    && c.mappings[1].1 >= snapshot_rows_start
            })
            .map(|(idx, _)| idx)
            .collect();
        let padded: Vec<usize> = aliased
            .into_iter()
            .filter(|&idx| !rows_withheld(&plan.chunks[idx]))
            .collect();
        assert!(
            !padded.is_empty(),
            "fixture must alias a snapshot row that has no conflict with the chunk's KV pages"
        );

        let bp = BalloonPlan::build(&plan, &cache, None).expect("expected balloon plan");
        for idx in &padded {
            assert!(
                bp.chunks.iter().all(|c| c.chunk_index != *idx),
                "chunk {idx} aliases a snapshot row the scheduler would never withhold"
            );
        }
        for chunk in bp.chunks.iter().filter(|c| c.mappings.len() == 2) {
            assert!(rows_withheld(&plan.chunks[chunk.chunk_index]));
        }
    }

    #[test]
    fn live_cuda_balloon_unmaps_and_remaps_snapshot_row_aliases_coherently() {
        use super::super::cache_memory::Layout;
        use crate::runtime_core::driver::{Access, CU_DEVICE_ATTRIBUTE_INTEGRATED};
        use flare_selene::geometry::{CacheGeometry, Plane};

        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        let mut device = 0i32;
        let mut context = null_mut();
        let mut integrated_attr = 0i32;
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(INTEGRATED)",
                    (driver.device_attribute)(
                        &mut integrated_attr,
                        CU_DEVICE_ATTRIBUTE_INTEGRATED,
                        device,
                    ),
                )
                .unwrap();
            driver
                .check("cuCtxCreate_v2", (driver.context_create)(&mut context, 0, device))
                .unwrap();
        }
        if integrated_attr != 0 {
            unsafe {
                let _ = (driver.context_destroy)(context);
            }
            return;
        }
        let props = AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location { kind: 1, device },
            windows: null_mut(),
            flags: [0; 8],
        };
        let mut gran = 0usize;
        unsafe {
            driver
                .check(
                    "cuMemGetAllocationGranularity",
                    (driver.granularity)(&mut gran, &props, 1),
                )
                .unwrap();
        }
        let align = (gran as u64).max(2 << 20);
        assert_eq!(align % gran as u64, 0);

        // One 64-page KV plane with one alignment granule per page and six 4-granule
        // continuation rows: two execution rows and four snapshot rows aliasing the top pages.
        let pages = 64u64;
        let rows = 6u64;
        let execution = 2u64;
        let row_unit = 4 * align;
        let kv_bytes = pages * align;
        let row_bytes = rows * row_unit;
        let mut kv_va = 0u64;
        let mut row_va = 0u64;
        unsafe {
            driver
                .check(
                    "cuMemAddressReserve(kv)",
                    (driver.reserve)(&mut kv_va, kv_bytes as usize, align as usize, 0, 0),
                )
                .unwrap();
            driver
                .check(
                    "cuMemAddressReserve(rows)",
                    (driver.reserve)(&mut row_va, row_bytes as usize, align as usize, 0, 0),
                )
                .unwrap();
        }
        let mut cache = CacheGeometry {
            page_tokens: 64,
            page_capacity: pages,
            row_capacity: rows,
            row: Plane {
                name: "state".into(),
                address: row_va,
                unit_bytes: row_unit,
            },
            planes: vec![Plane {
                name: "kv".into(),
                address: kv_va,
                unit_bytes: align,
            }],
            snapshot_pages: vec![],
            codec_fields: vec![],
            placement: Default::default(),
        };
        let mut layout = Layout::new(&cache, execution, &[align], align).unwrap();
        layout.split_balloon_granules(&cache, cache.page_capacity, 64);
        layout.verify_physical_invariants(&cache, execution);
        cache.snapshot_pages = layout.aliases.clone();
        let plane_nbytes = vec![
            ("state".to_owned(), row_bytes as usize),
            ("kv".to_owned(), kv_bytes as usize),
        ];
        let plan = layout.physical_plan(&cache, &plane_nbytes, None);

        // Back every chunk exactly as `allocate_shared_cache` does: one physical allocation per
        // chunk mapped at offset zero behind every alias, then the handle is released.
        let mut active_mappings: HashMap<String, Vec<(u64, usize)>> = HashMap::new();
        let access = Access {
            location: Location { kind: 1, device },
            flags: 3,
        };
        unsafe {
            for chunk in &plan.chunks {
                let mut physical = 0u64;
                driver
                    .check(
                        "cuMemCreate(test)",
                        (driver.physical_create)(&mut physical, chunk.bytes as usize, &props, 0),
                    )
                    .unwrap();
                for (name, address, length) in &chunk.mappings {
                    driver
                        .check(
                            "cuMemMap(test)",
                            (driver.map)(*address, *length as usize, 0, physical, 0),
                        )
                        .unwrap();
                    active_mappings
                        .entry(name.clone())
                        .or_default()
                        .push((*address, *length as usize));
                }
                (driver.physical_release)(physical);
                for (_, address, length) in &chunk.mappings {
                    driver
                        .check(
                            "cuMemSetAccess(test)",
                            (driver.access)(*address, *length as usize, &access, 1),
                        )
                        .unwrap();
                }
            }
            for &(address, bytes) in &plan.zero_ranges {
                driver
                    .check("cuMemsetD8_v2(test)", (driver.zero)(address, 0, bytes))
                    .unwrap();
            }
            driver.check("cuCtxSynchronize", (driver.context_sync)()).unwrap();
        }

        let balloon_plan = BalloonPlan::build(&plan, &cache, None).expect("balloon plan");
        assert_eq!(balloon_plan.balloonable_device_end, pages as u32);
        let aliased: Vec<BalloonChunkDescriptor> = balloon_plan
            .chunks
            .iter()
            .filter(|c| c.mappings.len() == 2)
            .cloned()
            .collect();
        assert!(!aliased.is_empty(), "layout must alias snapshot rows onto KV pages");
        let aliased_bytes: u64 = aliased.iter().map(|c| c.bytes).sum();
        let low = balloon_plan
            .chunks
            .iter()
            .find(|c| c.first_page == 0)
            .cloned()
            .expect("page-zero chunk");
        let mut allocation_bases = HashMap::new();
        allocation_bases.insert("state".to_owned(), row_va);
        allocation_bases.insert("kv".to_owned(), kv_va);
        let initial_mappings = active_mappings.clone();
        let mut state = balloon_rank_state(&driver, 0, balloon_plan);
        state.context = context;
        state.execution_context = context;
        state.device = device;
        state.shared_cache = Some(plan.clone());
        state.allocation_bases = allocation_bases;
        state.active_mappings = active_mappings;
        let vmm = Arc::new(Mutex::new(state));
        let controller = ModelSleepController::new(vec![Arc::downgrade(&vmm)]);

        let upload = |address: u64, bytes: &[u8]| unsafe {
            driver
                .check("cuCtxSetCurrent", (driver.context_set)(context))
                .unwrap();
            driver
                .check(
                    "cuMemcpyHtoD_v2(test)",
                    (driver.upload)(address, bytes.as_ptr().cast(), bytes.len()),
                )
                .unwrap();
        };
        let download = |address: u64, len: usize| -> Vec<u8> {
            let mut out = vec![0u8; len];
            unsafe {
                driver
                    .check("cuCtxSetCurrent", (driver.context_set)(context))
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH_v2(test)",
                        (driver.download)(out.as_mut_ptr().cast(), address, len),
                    )
                    .unwrap();
            }
            out
        };
        let is_mapped = |address: u64| -> bool {
            let mut handle = 0u64;
            unsafe {
                driver
                    .check("cuCtxSetCurrent", (driver.context_set)(context))
                    .unwrap();
                let status = (driver.physical_retain)(&mut handle, address as *mut _);
                if status == 0 {
                    (driver.physical_release)(handle);
                }
                status == 0
            }
        };
        let free_bytes = || -> usize {
            let (mut free, mut total) = (0usize, 0usize);
            unsafe {
                driver
                    .check("cuCtxSetCurrent", (driver.context_set)(context))
                    .unwrap();
                driver
                    .check("cuMemGetInfo_v2", (driver.memory_info)(&mut free, &mut total))
                    .unwrap();
            }
            free
        };
        let pattern = |seed: u8, len: usize| -> Vec<u8> {
            (0..len).map(|i| (i as u8).wrapping_mul(31) ^ seed).collect()
        };

        // Before ballooning, bytes written through either alias are visible through the other.
        let (_, low_kv, _) = &low.mappings[0];
        let low_bytes = pattern(0x3C, 4096);
        upload(*low_kv, &low_bytes);
        for (idx, chunk) in aliased.iter().enumerate() {
            let (_, kv, _) = &chunk.mappings[0];
            let (_, row, row_len) = &chunk.mappings[1];
            let bytes = pattern(idx as u8, *row_len);
            upload(*row, &bytes);
            assert_eq!(download(*kv, *row_len), bytes);
        }

        let floor = controller.align_cache_capacity_pages(0).unwrap();
        assert!(floor <= aliased.iter().map(|c| c.first_page).min().unwrap());
        let free_before = free_bytes();
        let shrunk = controller.resize_device_kv(floor).unwrap();
        let free_after_shrink = free_bytes();
        assert_eq!(shrunk.active_device_pages, floor);
        assert!(shrunk.reclaimed_bytes >= aliased_bytes);
        {
            let state = vmm.lock().unwrap();
            assert!(!state.poisoned);
            for chunk in &aliased {
                assert!(state.unmapped_balloon_chunks.contains(&chunk.chunk_index));
                for (name, address, length) in &chunk.mappings {
                    assert!(
                        !state.active_mappings[name].contains(&(*address, *length)),
                        "{name} alias at {address:#x} must leave active_mappings"
                    );
                }
            }
        }
        for chunk in &aliased {
            for (name, address, _) in &chunk.mappings {
                assert!(!is_mapped(*address), "{name} alias at {address:#x} must be unmapped");
            }
        }
        // Unmapping both aliases releases the physical allocation, so free device memory grows by
        // the reclaimed bytes; a surviving row alias would keep every aliased chunk resident.
        let released = free_after_shrink.saturating_sub(free_before) as u64;
        eprintln!(
            "BALLOON_ALIAS_RECLAIM reclaimed={} aliased={} free_delta={released}",
            shrunk.reclaimed_bytes, aliased_bytes
        );
        assert!(
            released + aliased_bytes / 2 >= shrunk.reclaimed_bytes,
            "free device memory grew by {released} bytes for {} reclaimed bytes",
            shrunk.reclaimed_bytes
        );
        assert_eq!(download(*low_kv, low_bytes.len()), low_bytes);

        let grown = controller.resize_device_kv(pages as u32).unwrap();
        assert_eq!(grown.active_device_pages, pages as u32);
        assert_eq!(grown.restored_bytes, shrunk.reclaimed_bytes);
        {
            let state = vmm.lock().unwrap();
            assert!(!state.poisoned);
            assert!(state.unmapped_balloon_chunks.is_empty());
            for (name, expected) in &initial_mappings {
                let mut actual = state.active_mappings[name].clone();
                let mut expected = expected.clone();
                actual.sort_unstable();
                expected.sort_unstable();
                assert_eq!(actual, expected, "{name} mappings must be restored");
            }
        }
        // Regrown chunks are zeroed through the KV mapping and both aliases share one new
        // physical allocation in either write direction.
        for (idx, chunk) in aliased.iter().enumerate() {
            let (_, kv, kv_len) = &chunk.mappings[0];
            let (_, row, row_len) = &chunk.mappings[1];
            assert!(is_mapped(*kv) && is_mapped(*row));
            assert!(download(*row, *row_len).iter().all(|&b| b == 0));
            assert!(download(*kv, *kv_len).iter().all(|&b| b == 0));
            let through_kv = pattern(0x80 | idx as u8, *row_len);
            upload(*kv, &through_kv);
            assert_eq!(download(*row, *row_len), through_kv);
            let through_row = pattern(0x40 | idx as u8, *row_len);
            upload(*row, &through_row);
            assert_eq!(download(*kv, *row_len), through_row);
        }
        assert_eq!(download(*low_kv, low_bytes.len()), low_bytes);

        drop(controller);
        let mappings = std::mem::take(&mut vmm.lock().unwrap().active_mappings);
        unsafe {
            for (address, length) in mappings.into_values().flatten() {
                driver
                    .check("cuMemUnmap(test)", (driver.unmap)(address, length))
                    .unwrap();
            }
            let _ = (driver.release_address)(kv_va, kv_bytes as usize);
            let _ = (driver.release_address)(row_va, row_bytes as usize);
            let _ = (driver.context_destroy)(context);
        }
    }

    #[test]
    fn reload_base_weights_in_place_guards_poisoned_sleeping_and_empty_dirty() {
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

        static CONTEXT_SYNC_CALLS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn count_sync() -> std::ffi::c_int {
            CONTEXT_SYNC_CALLS.fetch_add(1, AtomicOrdering::SeqCst);
            0
        }

        let mut stub = Driver::test_stub();
        stub.context_sync = count_sync;
        let driver = Arc::new(stub);

        // 1. Poisoned rank fails closed with ExecutionError::Drain before touching driver.
        let mut rank = RankVmmState::test_for_adapter(
            Arc::clone(&driver),
            null_mut(),
            null_mut(),
            0,
            Vec::new(),
            None,
        );
        rank.test_set_poisoned(true);
        let before = CONTEXT_SYNC_CALLS.load(AtomicOrdering::SeqCst);
        let err = rank.reload_base_weights_in_place_paused(None).unwrap_err();
        assert!(matches!(err, Error::Execution(ExecutionError::Drain(_))));
        assert_eq!(CONTEXT_SYNC_CALLS.load(AtomicOrdering::SeqCst), before);

        // 2. Sleeping rank fails with AdmissionError::Conflict without mutating state.
        rank.test_set_poisoned(false);
        rank.test_set_sleeping(Some(SleepLevel::Level1));
        let err = rank.reload_base_weights_in_place_paused(None).unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Conflict(_))));
        assert_eq!(CONTEXT_SYNC_CALLS.load(AtomicOrdering::SeqCst), before);

        // 3. Missing reload plan rejects cleanly.
        rank.test_set_sleeping(None);
        let err = rank.reload_base_weights_in_place_paused(None).unwrap_err();
        assert!(matches!(err, Error::Execution(ExecutionError::Manifest(_))));

        // 4. Attached reload plan: empty dirty slice is a zero-byte no-op; uncovered dirty VA fails
        //    closed; full reload (`None`) invokes pre/post context sync and returns planned bytes.
        let mut rank_with_plan = RankVmmState::test_for_adapter(
            Arc::clone(&driver),
            null_mut(),
            null_mut(),
            0,
            Vec::new(),
            Some(DeviceReloadPlan {
                source_path: PathBuf::from("/nonexistent"),
                device_plan: DeviceLoadPlan::empty(),
                relocations: Vec::new(),
                capacity_target: None,
                tuning_output_spans: Vec::new(),
                cold_wake: None,
            }),
        );
        let before = CONTEXT_SYNC_CALLS.load(AtomicOrdering::SeqCst);
        assert_eq!(
            rank_with_plan
                .reload_base_weights_in_place_paused(Some(&[]))
                .unwrap(),
            0
        );
        assert_eq!(CONTEXT_SYNC_CALLS.load(AtomicOrdering::SeqCst), before);

        // Uncovered dirty range fails closed before touching CUDA driver.
        assert!(
            rank_with_plan
                .reload_base_weights_in_place_paused(Some(&[(0x1000, 0x2000)]))
                .is_err()
        );
        assert_eq!(CONTEXT_SYNC_CALLS.load(AtomicOrdering::SeqCst), before);

        // Full reload (`None`) succeeds with 0 planned bytes and runs pre + post context sync.
        assert_eq!(
            rank_with_plan
                .reload_base_weights_in_place_paused(None)
                .unwrap(),
            0
        );
        assert_eq!(CONTEXT_SYNC_CALLS.load(AtomicOrdering::SeqCst), before + 2);
    }

    #[test]
    fn reload_base_weights_in_place_zeros_sparse_gaps_and_preserves_runtime_spans() {
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

        static SYNC_CALLS: AtomicUsize = AtomicUsize::new(0);
        static ZERO_CALLS: Mutex<Vec<(u64, u8, usize)>> = Mutex::new(Vec::new());

        unsafe extern "C" fn record_sync() -> std::ffi::c_int {
            SYNC_CALLS.fetch_add(1, AtomicOrdering::SeqCst);
            0
        }
        unsafe extern "C" fn record_zero(dst: u64, val: u8, nbytes: usize) -> std::ffi::c_int {
            ZERO_CALLS.lock().unwrap().push((dst, val, nbytes));
            0
        }

        let mut stub = Driver::test_stub();
        stub.context_sync = record_sync;
        stub.zero = record_zero;
        let driver = Arc::new(stub);

        // Allocation layout:
        //   - "weights" [0x10000..0x14000): preserve_in_level1=true, zero_on_level2_wake=true
        //       payload covers nothing in this empty-plan test; capacity_target at [0x11000..0x11010)
        //       and tuning_output_spans at [0x12000..0x12100) must be excluded on full reload.
        //   - "scratch" [0x20000..0x22000): preserve_in_level1=false (never zeroed on full reload).
        //   - "roce"    [0x30000..0x31000): pinned=true (rejected on selective, skipped on full).
        let mut rank = RankVmmState::test_for_adapter(
            Arc::clone(&driver),
            null_mut(),
            null_mut(),
            0,
            vec![
                FixedVmmAllocation {
                    name: "weights".into(),
                    address: 0x10000,
                    nbytes: 0x4000,
                    pinned: false,
                    preserve_in_level1: true,
                    zero_on_level2_wake: true,
                },
                FixedVmmAllocation {
                    name: "scratch".into(),
                    address: 0x20000,
                    nbytes: 0x2000,
                    pinned: false,
                    preserve_in_level1: false,
                    zero_on_level2_wake: true,
                },
                FixedVmmAllocation {
                    name: "roce".into(),
                    address: 0x30000,
                    nbytes: 0x1000,
                    pinned: true,
                    preserve_in_level1: false,
                    zero_on_level2_wake: false,
                },
            ],
            Some(DeviceReloadPlan {
                source_path: PathBuf::from("/nonexistent"),
                device_plan: DeviceLoadPlan::empty(),
                relocations: Vec::new(),
                capacity_target: Some((0x11000, [1, 2])),
                tuning_output_spans: vec![TuningOutputSpan {
                    address: 0x12000,
                    nbytes: 0x100,
                    replayed_on_cold_wake: false,
                }],
                cold_wake: None,
            }),
        );

        // 1. Selective reload rejects pinned and out-of-bounds ranges before touching CUDA.
        ZERO_CALLS.lock().unwrap().clear();
        let sync_before = SYNC_CALLS.load(AtomicOrdering::SeqCst);
        assert!(
            rank.reload_base_weights_in_place_paused(Some(&[(0x30000, 0x30100)]))
                .is_err()
        );
        assert!(
            rank.reload_base_weights_in_place_paused(Some(&[(0x13800, 0x14800)]))
                .is_err()
        );
        assert_eq!(SYNC_CALLS.load(AtomicOrdering::SeqCst), sync_before);
        assert!(ZERO_CALLS.lock().unwrap().is_empty());

        // 2. Selective reload inside mapped fixed allocation zeros the exact sparse zero gap and
        //    executes pre-reload, post-zero, and post-reload context syncs (3 total).
        let restored = rank
            .reload_base_weights_in_place_paused(Some(&[(0x10200, 0x10600)]))
            .unwrap();
        assert_eq!(restored, 0x400);
        assert_eq!(SYNC_CALLS.load(AtomicOrdering::SeqCst), sync_before + 3);
        assert_eq!(
            *ZERO_CALLS.lock().unwrap(),
            vec![(0x10200, 0, 0x400)]
        );

        // 3. Full reload (`None`) zeros only uncovered gaps inside `!pinned && preserve_in_level1`
        //    allocations, skips scratch and pinned allocations, and excludes `capacity_target` and
        //    `tuning_output_spans`.
        ZERO_CALLS.lock().unwrap().clear();
        let sync_before = SYNC_CALLS.load(AtomicOrdering::SeqCst);
        let full_restored = rank.reload_base_weights_in_place_paused(None).unwrap();
        assert_eq!(full_restored, 0x4000 - 0x10 - 0x100);
        assert_eq!(SYNC_CALLS.load(AtomicOrdering::SeqCst), sync_before + 3);
        assert_eq!(
            *ZERO_CALLS.lock().unwrap(),
            vec![
                (0x10000, 0, 0x1000),
                (0x11010, 0, 0x0ff0),
                (0x12100, 0, 0x1f00),
            ]
        );
    }
}
