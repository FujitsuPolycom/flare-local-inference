/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! External rank-wedge watchdog shared by threaded and socket tensor-parallel executors.

use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use super::ExecutionManifest;
use crate::{Error, ExecutionError, Result, cache::Fence, engram};

pub(super) const WATCHDOG_GRACE: Duration = Duration::from_secs(30);
pub(super) const WATCHDOG_POLL: Duration = Duration::from_secs(1);
const ENGRAM_CEILING_MULTIPLIER: u32 = 5;
const DISK_PROGRESS_REPORT_DIVISOR: u32 = 8;
const DISK_PROGRESS_REPORT_CAP: Duration = Duration::from_secs(1);

pub(super) fn disk_progress_report_interval(timeout: Duration) -> Duration {
    (timeout / DISK_PROGRESS_REPORT_DIVISOR).min(DISK_PROGRESS_REPORT_CAP)
}

#[repr(align(64))]
pub(super) struct CacheAligned<T>(pub(super) T);

fn invalid(message: impl Into<String>) -> Error {
    Error::execution(ExecutionError::Worker, message)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum WedgeReason {
    /// A peer rank exited while the coordinator remained outside teardown past `peer_exit_grace`.
    PeerExitedWithoutRecovery {
        #[allow(dead_code)]
        elapsed: Duration,
    },
    /// Rank remained busy or held in-flight frames with no forward progress past `stall_timeout`.
    CoordinatorStalled {
        #[allow(dead_code)]
        elapsed: Duration,
    },
    /// Rank entered teardown (`close()`) and failed to return within `stall_timeout`.
    CloseStalled {
        #[allow(dead_code)]
        elapsed: Duration,
    },
}

#[derive(Debug, Eq, PartialEq)]
pub(super) enum RenewOutcome {
    Renewed,
    Expired,
    Ineligible,
}

/// Queue time counts toward wall time, but only the head consumes its stall and total budgets.
pub(super) struct GraphDeadline {
    pub(super) dispatched: Instant,
    pub(super) active_since: Instant,
    last_progress: Duration,
    reads: Option<u64>,
}

impl GraphDeadline {
    pub(super) fn new(dispatched: Instant) -> Self {
        Self { dispatched, active_since: dispatched, last_progress: Duration::ZERO, reads: None }
    }

    pub(super) fn promote(&mut self, now: Instant, watchdog: &WatchdogState) {
        self.active_since = self.active_since.max(now);
        self.last_progress = Duration::ZERO;
        if self.reads.is_some() {
            self.reads = Some(watchdog.disk_progress());
        }
    }

    /// Snapshot before submission, not during preparation or on the first poll.
    pub(super) fn arm(&mut self, consumes_engram: bool, watchdog: &WatchdogState) {
        self.reads = consumes_engram.then(|| watchdog.disk_progress());
    }

    pub(super) fn stalled(&self, now: Instant) -> Duration {
        now.saturating_duration_since(self.active_since).saturating_sub(self.last_progress)
    }

    pub(super) fn expired(&self, now: Instant, timeout: Duration) -> bool {
        now.saturating_duration_since(self.active_since)
            >= timeout.saturating_mul(ENGRAM_CEILING_MULTIPLIER)
            || self.stalled(now) >= timeout
    }

    pub(super) fn observe_disk_and_expired(
        &mut self,
        now: Instant,
        timeout: Duration,
        watchdog: &WatchdogState,
    ) -> bool {
        self.observe_disk(now, timeout, watchdog);
        self.expired(now, timeout)
    }

    pub(super) fn format_peer_deadline_error(
        &self,
        base: &str,
        fence: Fence,
        graph: usize,
        now: Instant,
    ) -> String {
        format!(
            "{base} fence={} graph={} elapsed_ms={} stall_ms={}",
            fence.0,
            graph,
            now.saturating_duration_since(self.dispatched).as_millis(),
            self.stalled(now).as_millis(),
        )
    }

    pub(super) fn observe_disk(
        &mut self,
        now: Instant,
        timeout: Duration,
        watchdog: &WatchdogState,
    ) -> bool {
        let Some(previous) = self.reads else { return false };
        let reads = watchdog.disk_progress();
        if reads <= previous || self.renew(now, timeout, watchdog) != RenewOutcome::Renewed {
            return false;
        }
        self.reads = Some(reads);
        true
    }

    /// Only a fresh local completion or a validated rank report may renew a live frame.
    pub(super) fn renew(
        &mut self,
        now: Instant,
        timeout: Duration,
        watchdog: &WatchdogState,
    ) -> RenewOutcome {
        if self.reads.is_none() {
            return RenewOutcome::Ineligible;
        }
        if self.expired(now, timeout) {
            return RenewOutcome::Expired;
        }
        self.last_progress = self.last_progress.max(now.saturating_duration_since(self.active_since));
        watchdog.record_progress();
        RenewOutcome::Renewed
    }
}

/// Lock-free heartbeat state observed by [`RankWedgeWatchdog`].
pub(super) struct WatchdogState {
    engram: Vec<Arc<engram::Stats>>,
    #[cfg(test)]
    pub(super) graph_clock: std::sync::OnceLock<Arc<Mutex<Instant>>>,
    pub(super) activity: CacheAligned<AtomicU64>,
    busy: CacheAligned<AtomicBool>,
    closing: CacheAligned<AtomicBool>,
    stopped: CacheAligned<AtomicBool>,
    wake_lock: Mutex<()>,
    wake: Condvar,
}

impl WatchdogState {
    #[cfg(test)]
    pub(super) fn new() -> Self {
        Self::for_ranks([])
    }

    pub(super) fn for_ranks<'a>(ranks: impl IntoIterator<Item = &'a ExecutionManifest>) -> Self {
        Self {
            engram: engram::local_stats(ranks),
            #[cfg(test)]
            graph_clock: std::sync::OnceLock::new(),
            activity: CacheAligned(AtomicU64::new(0)),
            busy: CacheAligned(AtomicBool::new(false)),
            closing: CacheAligned(AtomicBool::new(false)),
            stopped: CacheAligned(AtomicBool::new(false)),
            wake_lock: Mutex::new(()),
            wake: Condvar::new(),
        }
    }

    pub(super) fn graph_now(&self) -> Instant {
        #[cfg(test)]
        if let Some(clock) = self.graph_clock.get() {
            return *clock.lock().unwrap();
        }
        Instant::now()
    }

    fn disk_progress(&self) -> u64 {
        self.engram.iter().fold(0u64, |sum, stats| sum.saturating_add(stats.disk_progress()))
    }

    pub(super) fn wake(&self) {
        let _guard = self.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.wake.notify_all();
    }

    pub(super) fn mark_busy(&self) {
        if !self.busy.0.swap(true, Ordering::AcqRel) {
            self.wake();
        }
    }

    pub(super) fn mark_idle(&self) {
        self.busy.0.store(false, Ordering::Release);
    }

    #[cfg(test)]
    pub(super) fn is_busy(&self) -> bool {
        self.busy.0.load(Ordering::Acquire)
    }

    pub(super) fn record_progress(&self) {
        self.activity.0.fetch_add(1, Ordering::Release);
    }

    pub(super) fn begin_close(&self) {
        self.closing.0.store(true, Ordering::Release);
        self.activity.0.fetch_add(1, Ordering::Release);
        self.wake();
    }

    pub(super) fn stop(&self) {
        self.stopped.0.store(true, Ordering::Release);
        self.wake();
    }
}

pub(super) struct WatchdogCallGuard {
    state: Arc<WatchdogState>,
    pub(super) keep_busy: bool,
}

impl WatchdogCallGuard {
    pub(super) fn enter(state: &Arc<WatchdogState>, keep_busy: bool) -> Self {
        state.mark_busy();
        Self {
            state: Arc::clone(state),
            keep_busy,
        }
    }
}

impl Drop for WatchdogCallGuard {
    fn drop(&mut self) {
        if !self.keep_busy {
            self.state.mark_idle();
        }
    }
}

/// Background monitor that detects unrecoverable CUDA or network wedges when cooperative
/// software deadlines cannot execute because the rank thread is blocked in native I/O or CUDA.
pub(super) struct RankWedgeWatchdog {
    state: Arc<WatchdogState>,
    thread: Option<JoinHandle<()>>,
}

impl RankWedgeWatchdog {
    pub(super) fn spawn(
        thread_name: &str,
        peer_exited: impl Fn() -> bool + Send + 'static,
        state: Arc<WatchdogState>,
        stall_timeout: Duration,
        peer_exit_grace: Duration,
        poll_interval: Duration,
        on_wedge: impl FnOnce(WedgeReason) + Send + 'static,
    ) -> Result<Self> {
        let thread_state = state.clone();
        let thread = thread::Builder::new()
            .name(thread_name.into())
            .spawn(move || {
                let mut last_activity = thread_state.activity.0.load(Ordering::Acquire);
                let mut stall_since: Option<Instant> = None;
                let mut peer_exit_since: Option<Instant> = None;
                let mut close_since: Option<Instant> = None;
                let mut on_wedge = Some(on_wedge);
                loop {
                    if thread_state.stopped.0.load(Ordering::Acquire) {
                        break;
                    }
                    let busy = thread_state.busy.0.load(Ordering::Acquire);
                    let closing = thread_state.closing.0.load(Ordering::Acquire);
                    let exited = peer_exited();
                    if !busy && !closing && !exited {
                        stall_since = None;
                        peer_exit_since = None;
                        close_since = None;
                        let guard = thread_state
                            .wake_lock
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        drop(thread_state.wake.wait_while(guard, |_| {
                            !thread_state.stopped.0.load(Ordering::Acquire)
                                && !thread_state.busy.0.load(Ordering::Acquire)
                                && !thread_state.closing.0.load(Ordering::Acquire)
                                && !peer_exited()
                        }));
                        continue;
                    }
                    let now = Instant::now();
                    if closing {
                        let current = thread_state.activity.0.load(Ordering::Acquire);
                        if current != last_activity {
                            last_activity = current;
                            close_since = Some(now);
                        } else {
                            let since = *close_since.get_or_insert(now);
                            let elapsed = now.saturating_duration_since(since);
                            if elapsed >= stall_timeout {
                                if let Some(fire) = on_wedge.take() {
                                    fire(WedgeReason::CloseStalled { elapsed });
                                }
                                break;
                            }
                        }
                    } else {
                        close_since = None;
                        if exited {
                            let since = *peer_exit_since.get_or_insert(now);
                            let elapsed = now.saturating_duration_since(since);
                            if elapsed >= peer_exit_grace {
                                if let Some(fire) = on_wedge.take() {
                                    fire(WedgeReason::PeerExitedWithoutRecovery { elapsed });
                                }
                                break;
                            }
                        } else {
                            peer_exit_since = None;
                        }
                        if busy {
                            let current = thread_state.activity.0.load(Ordering::Acquire);
                            if current != last_activity {
                                last_activity = current;
                                stall_since = Some(now);
                            } else {
                                let since = *stall_since.get_or_insert(now);
                                let elapsed = now.saturating_duration_since(since);
                                if elapsed >= stall_timeout {
                                    if let Some(fire) = on_wedge.take() {
                                        fire(WedgeReason::CoordinatorStalled { elapsed });
                                    }
                                    break;
                                }
                            }
                        } else {
                            stall_since = None;
                        }
                    }
                    let guard = thread_state
                        .wake_lock
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if thread_state.stopped.0.load(Ordering::Acquire) {
                        break;
                    }
                    let _ = thread_state.wake.wait_timeout(guard, poll_interval);
                }
            })
            .map_err(|e| invalid(format!("cannot start rank wedge watchdog: {e}")))?;
        Ok(Self {
            state,
            thread: Some(thread),
        })
    }
}

impl Drop for RankWedgeWatchdog {
    fn drop(&mut self) {
        self.state.stop();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engram::{Binding, Index, Shared};

    fn watchdog_fixture(
        mut manifest: ExecutionManifest,
    ) -> (ExecutionManifest, Arc<engram::Stats>, WatchdogState) {
        let shared = Shared::layout_fixture(Index { tables: vec![] }, 1);
        let stats = shared.stats();
        manifest.engram = Some(Binding { shared, rank: 0, events: vec![] });
        let watchdog = WatchdogState::for_ranks([&manifest]);
        (manifest, stats, watchdog)
    }

    #[test]
    fn promotion_starts_fresh_stall_and_ceiling_windows_without_replaying_reads() {
        let (_manifest, stats, watchdog) = watchdog_fixture(crate::execution::tests::manifest());
        let timeout = Duration::from_millis(100);
        let start = Instant::now();
        let mut tail = GraphDeadline::new(start);
        tail.arm(true, &watchdog);
        stats.record_disk_progress(1);
        assert!(tail.observe_disk(start + timeout / 2, timeout, &watchdog));
        stats.record_disk_progress(1);
        let head = start + timeout * 3;
        tail.promote(head, &watchdog);
        assert_eq!(tail.dispatched, start);
        assert_eq!(tail.stalled(head + timeout / 2), timeout / 2);
        assert!(!tail.observe_disk(head + timeout / 2, timeout, &watchdog));
        assert!(tail.expired(head + timeout, timeout));
        for tick in 1..10 {
            stats.record_disk_progress(1);
            assert!(tail.observe_disk(head + timeout * tick / 2, timeout, &watchdog));
        }
        assert!(!tail.expired(head + timeout * 5 - Duration::from_millis(1), timeout));
        assert!(tail.expired(head + timeout * 5, timeout));
    }

    #[test]
    fn only_fresh_disk_completions_renew_a_live_graph() {
        let (_manifest, stats, watchdog) = watchdog_fixture(crate::execution::tests::manifest());
        let activity = || watchdog.activity.0.load(Ordering::Acquire);
        let start = Instant::now();
        let timeout = Duration::from_millis(100);
        let at = |ms| start + Duration::from_millis(ms);
        let mut deadline = GraphDeadline::new(start);
        stats.record_disk_progress(50);
        assert!(!deadline.observe_disk(at(1), timeout, &watchdog));
        deadline.arm(true, &watchdog);
        assert!(!deadline.observe_disk(at(2), timeout, &watchdog));
        assert_eq!(activity(), 0);
        stats.record_disk_progress(1);
        assert!(deadline.observe_disk(at(90), timeout, &watchdog));
        assert_eq!(activity(), 1);
        assert!(!deadline.observe_disk(at(180), timeout, &watchdog));
        assert!(!deadline.expired(at(189), timeout));
        assert!(deadline.expired(at(190), timeout));
        stats.record_disk_progress(1);
        assert!(!deadline.observe_disk(at(191), timeout, &watchdog));
        assert_eq!(activity(), 1);

        let mut continuous = GraphDeadline::new(start);
        continuous.arm(true, &watchdog);
        for tick in 1..10 {
            stats.record_disk_progress(1);
            assert!(continuous.observe_disk(at(50 * tick), timeout, &watchdog));
        }
        let before = activity();
        assert!(!continuous.expired(at(499), timeout));
        assert!(continuous.expired(at(500), timeout));
        stats.record_disk_progress(1);
        assert!(!continuous.observe_disk(at(500), timeout, &watchdog));
        assert_eq!(continuous.renew(at(501), timeout, &watchdog), RenewOutcome::Expired);
        assert_eq!(activity(), before);
    }

    #[test]
    fn graph_deadline_arms_disk_progress_per_graph_for_diffusion_and_omni() {
        let (mut manifest, stats, watchdog) =
            watchdog_fixture(crate::execution::tests::omni_manifest());

        let start = Instant::now();
        let timeout = Duration::from_millis(100);
        let at = |ms| start + Duration::from_millis(ms);

        // Legacy text-Engram Omni (engram_graphs = None): Prefill renews, DiffusionEncode does not.
        let mut legacy_encode = GraphDeadline::new(start);
        legacy_encode.arm(manifest.graph_consumes_engram(1), &watchdog);
        stats.record_disk_progress(1);
        assert!(!legacy_encode.observe_disk(at(60), timeout, &watchdog));
        assert_eq!(legacy_encode.renew(at(60), timeout, &watchdog), RenewOutcome::Ineligible);

        // Explicit DiffusionEncode-Engram: only DiffusionEncode renews; Prefill/Denoise/Decode do not.
        manifest.engram_graphs = Some(vec![1]);
        let mut active_encode = GraphDeadline::new(start);
        active_encode.arm(manifest.graph_consumes_engram(1), &watchdog);
        stats.record_disk_progress(1);
        assert!(active_encode.observe_disk(at(60), timeout, &watchdog));
        assert!(!active_encode.expired(at(120), timeout));

        for graph_idx in [0, 2, 3] {
            let mut deadline = GraphDeadline::new(start);
            deadline.arm(manifest.graph_consumes_engram(graph_idx), &watchdog);
            stats.record_disk_progress(1);
            assert!(!deadline.observe_disk(at(60), timeout, &watchdog));
            assert_eq!(deadline.renew(at(60), timeout, &watchdog), RenewOutcome::Ineligible);
        }
    }
}
