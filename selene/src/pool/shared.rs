/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! State shared between the model worker and the pool's I/O thread: bounded
//! queues in both directions, the status, and the lookup registry.

use crate::shared::Tier;
use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU32, Ordering},
    },
    time::{Duration, Instant},
};

use tokio::sync::Notify;

use crate::{Error, ExportChain, ExportId, ExportRefusal, PageId, PrefixKey, Result, StateSlotId};

use super::{
    exporter::{HostPin, PutBytes},
    lookup::{Answer, LookupState, LookupTicket, TicketInner},
    types::{PoolCandidate, SourceRef},
};

/// Commands the worker may queue before new lookups and fetches are refused.
pub const COMMAND_BOUND: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PoolStatus {
    /// No session: not connected yet, or the manager was lost and drained.
    Local,
    /// Hello, open or the first snapshot is in progress.
    Connecting,
    /// Session open, snapshot installed and the manager READY.
    Ready,
    /// The manager is not READY: no lookups or claims; notices still flow.
    NotReady,
    /// Permanently off for this process (version or encryption mismatch).
    Disabled(String),
}

/// An export request for the model worker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportRequest {
    pub export: ExportId,
    /// The tier asked to serve it: the GPU's is answered by the model worker,
    /// a host tier's by the store.
    pub tier: Tier,
    pub key: PrefixKey,
    pub begin_tokens: u64,
    pub want_row: bool,
    /// When the manager stops waiting for the answer.
    pub deadline: Instant,
    /// Bytes of staging the manager reserved for the whole export.
    pub reserved_bytes: u64,
}

/// Why a pool restore failed, for the caller that may try another source.
#[derive(Clone, Debug)]
pub struct FetchFailure {
    pub error: Error,
    /// The source of the restore.
    pub source: Option<(SourceRef, Tier)>,
    /// The source refused because pinning would not leave it enough room: skip
    /// it for a moment and try another source for the same endpoint.
    pub no_headroom: bool,
}

#[derive(Debug)]
pub enum PoolEvent {
    /// A GPU-tier export for the model worker.
    Export(ExportRequest),
    /// A pool restore finished and every destination write drained.
    Fetched {
        id: u64,
        result: std::result::Result<u64, FetchFailure>,
        /// Non-overlapping copier wait excluded from active transfer pricing
        /// (worker queue wait, execution-gate wait, and host poll delay).
        excluded_wait: Duration,
    },
    /// No copy still reads this export's pages: release its pin, once. Never
    /// produced for an export that is quarantined.
    ExportEnded {
        export: ExportId,
    },
    /// A put ended, after every copy that read its source drained.
    Put {
        id: u64,
        outcome: PutOutcome,
    },
    Status(PoolStatus),
}

/// Where a put's bytes come from.
pub enum PutSource {
    /// Bytes from a host tier.
    Host(Box<dyn PutBytes>),
    /// Bytes copied directly from GPU device memory into the manager's pool
    /// windows (eliminates the private capture slab pool and double-copy in
    /// uncompressed pool-only mode).
    Gpu {
        pages: Vec<PageId>,
        slot: StateSlotId,
    },
}

/// A record to write into the manager's store. The writer drops its own copy
/// only when the put ends `Stored` or `Present`.
pub struct PutRequest {
    pub key: PrefixKey,
    /// The key of the previous record in the chain, if any.
    pub parent: Option<PrefixKey>,
    /// Candidate ancestors whose pages the manager can reuse, deepest first.
    pub ancestor_keys: Vec<PrefixKey>,
    pub bucket: [u8; 16],
    /// Pages of the whole chain up to `key`.
    pub chain_pages: u64,
    /// Pages the record owns, counted from its published parent.
    pub tail_pages: u64,
    pub capture_role: crate::CaptureRole,
    pub child_paths: u32,
    pub descendant_row: bool,
    pub next_child: Option<PrefixKey>,
    pub row: bool,
    pub packed: Option<crate::shared::wire::PackedOffer>,
    pub source: PutSource,
}

/// Why the manager did not store a record. None of them is retried in a loop:
/// the record moves to the next tier or is dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PutRefusal {
    /// A put for the same key is running.
    Inflight,
    /// Out of write budget or full.
    Budget,
    /// The record can never fit.
    Oversize,
    /// The metadata did not match what was accepted.
    Invalid,
    /// No held ancestor could supply the missing pages.
    Unlinked,
    /// The manager has as many puts open as it allows.
    Queue,
    /// A manager device error.
    Io,
    /// The manager is not serving puts yet.
    NotReady,
}

#[derive(Debug)]
pub enum PutOutcome {
    /// Committed and indexed in the manager's store.
    Stored {
        bytes: u64,
        /// Pages this put carried: the chain minus those of the record the
        /// manager linked it under.
        pages: u64,
        /// The record the manager linked the put under, if any.
        linked: Option<PrefixKey>,
    },
    /// Already stored there: a successful deduplication, nothing moved.
    Present,
    Refused(PutRefusal),
    /// Cancelled by the caller or by closing before it was committed.
    Cancelled,
    /// The put could not be carried out (session lost, copy failed, bad answer).
    Failed(Error),
}

/// One part of a pool restore.
#[derive(Clone, Debug)]
pub struct FetchPart {
    pub candidate: PoolCandidate,
    /// The planner's part: begin, end, first page, page count and row.
    pub part: crate::plan::Part,
    /// Destination pages of this part, in order.
    pub pages: Vec<PageId>,
    /// The state slot that receives the row when this part carries it.
    pub slot: Option<StateSlotId>,
}

/// A restore the pool performs.
#[derive(Clone, Debug)]
pub struct PoolFetch {
    pub id: u64,
    pub page_tokens: u64,
    pub part: FetchPart,
}

pub(crate) struct LookupSend {
    pub id: u64,
    pub boundaries: Vec<PrefixKey>,
    pub before: u64,
    pub resident: u64,
}

pub(crate) enum Command {
    Lookup(LookupSend),
    CancelLookup(u64),
    Fetch(PoolFetch),
    Put {
        id: u64,
        request: PutRequest,
    },
    PutCancel(u64),
    ExportPinned {
        export: ExportId,
        chain: ExportChain,
    },
    HostPinned {
        export: ExportId,
        pin: Box<dyn HostPin>,
    },
    ExportRefused {
        export: ExportId,
        reason: ExportRefusal,
    },
}

#[derive(Default)]
struct Registry {
    next_wire: u64,
    entries: HashMap<u64, Arc<TicketInner>>,
}

pub(crate) struct Shared {
    pub(crate) wake: Arc<Notify>,
    status: Mutex<PoolStatus>,
    events: Mutex<VecDeque<PoolEvent>>,
    event_ready: Condvar,
    commands: Mutex<VecDeque<Command>>,
    registry: Mutex<Registry>,
    /// Lookups the manager accepts at once; 0 until the manager states it.
    max_lookups: AtomicU32,
    lookup_grace: Mutex<std::time::Duration>,
    /// No lookups start before this instant after a refusal or timeout.
    paused_until: Mutex<Option<Instant>>,
    quarantined: std::sync::atomic::AtomicBool,
    #[cfg(test)]
    on_status_event_lock: Mutex<Option<Box<dyn FnMut() + Send>>>,
    #[cfg(test)]
    on_lookup_registered: Mutex<Option<Box<dyn FnMut() + Send>>>,
}

impl Shared {
    pub(crate) fn new(wake: Arc<Notify>) -> Arc<Self> {
        Arc::new(Self {
            wake,
            status: Mutex::new(PoolStatus::Connecting),
            events: Mutex::new(VecDeque::new()),
            event_ready: Condvar::new(),
            commands: Mutex::new(VecDeque::new()),
            registry: Mutex::new(Registry::default()),
            max_lookups: AtomicU32::new(0),
            lookup_grace: Mutex::new(super::lookup::LOOKUP_GRACE),
            paused_until: Mutex::new(None),
            quarantined: std::sync::atomic::AtomicBool::new(false),
            #[cfg(test)]
            on_status_event_lock: Mutex::new(None),
            #[cfg(test)]
            on_lookup_registered: Mutex::new(None),
        })
    }

    pub(crate) fn status(&self) -> PoolStatus {
        self.status.lock().unwrap().clone()
    }

    /// Record a status and tell the worker if it changed.
    pub(crate) fn set_status(&self, status: PoolStatus) {
        let mut held = self.status.lock().unwrap();
        if *held != status {
            *held = status.clone();
            let mut events = self.events.lock().unwrap();
            events.retain(|e| !matches!(e, PoolEvent::Status(_)));
            events.push_back(PoolEvent::Status(status));
            #[cfg(test)]
            if let Some(hook) = self.on_status_event_lock.lock().unwrap().as_mut() {
                hook();
            }
            self.event_ready.notify_all();
        }
    }

    pub(crate) fn push_event(&self, event: PoolEvent) {
        self.events.lock().unwrap().push_back(event);
        self.event_ready.notify_all();
    }

    pub(crate) fn drain_events(&self, out: &mut Vec<PoolEvent>) {
        out.extend(self.events.lock().unwrap().drain(..));
    }

    /// Block up to `timeout` until an event is queued or the pool enters quarantine.
    pub(crate) fn wait_events(&self, timeout: Duration) -> bool {
        let events = self.events.lock().unwrap();
        if !events.is_empty() || self.quarantined() || timeout.is_zero() {
            return !events.is_empty() || self.quarantined();
        }
        let (events, _) = self
            .event_ready
            .wait_timeout_while(events, timeout, |queue| {
                queue.is_empty() && !self.quarantined()
            })
            .unwrap();
        !events.is_empty() || self.quarantined()
    }

    /// An export request the worker has not taken yet, withdrawn.
    pub(crate) fn withdraw_export(&self, export: ExportId) -> bool {
        let mut events = self.events.lock().unwrap();
        let before = events.len();
        events.retain(|e| !matches!(e, PoolEvent::Export(r) if r.export == export));
        events.len() != before
    }

    /// Queue a command. `false` when the queue is full.
    pub(crate) fn push_command(&self, command: Command, force: bool) -> bool {
        let mut queue = self.commands.lock().unwrap();
        if !force && queue.len() >= COMMAND_BOUND {
            return false;
        }
        queue.push_back(command);
        drop(queue);
        self.wake.notify_one();
        true
    }

    pub(crate) fn take_commands(&self) -> Vec<Command> {
        self.commands.lock().unwrap().drain(..).collect()
    }

    /// TCP Hello measures the control round trip before the first request. Use
    /// four round trips for jitter, bounded by the wire lookup timeout.
    pub(crate) fn set_lookup_rtt(&self, rtt: std::time::Duration) {
        *self.lookup_grace.lock().unwrap() = rtt
            .saturating_mul(4)
            .max(super::lookup::LOOKUP_GRACE)
            .min(super::engine::LOOKUP_TIMEOUT);
    }

    pub(crate) fn set_max_lookups(&self, max: u32) {
        self.max_lookups.store(max, Ordering::Relaxed);
    }

    pub(crate) fn set_quarantined(&self) {
        self.quarantined.store(true, Ordering::SeqCst);
        // Synchronize with waiters checking `quarantined()` under `self.events`
        // before entering `Condvar::wait_timeout_while` so no wakeup is lost.
        let _events = self.events.lock().unwrap();
        self.event_ready.notify_all();
    }

    pub(crate) fn quarantined(&self) -> bool {
        self.quarantined.load(Ordering::SeqCst)
    }

    pub(crate) fn pause_lookups(&self, until: Instant) {
        let mut paused = self.paused_until.lock().unwrap();
        *paused = Some(paused.map_or(until, |existing| existing.max(until)));
    }

    /// Start one wire lookup for this ticket. The ticket
    /// has no answer when the pool is not ready, lookups are paused or full.
    pub(crate) fn begin_lookup(
        self: &Arc<Self>,
        now: Instant,
        boundaries: Vec<PrefixKey>,
        before: u64,
        resident: u64,
    ) -> LookupTicket {
        if boundaries.is_empty() {
            return LookupTicket::none();
        }
        let status = self.status.lock().unwrap();
        if *status != PoolStatus::Ready {
            return LookupTicket::none();
        }
        let paused = self.paused_until.lock().unwrap();
        if paused.is_some_and(|until| now < until) {
            return LookupTicket::none();
        }
        let inner = TicketInner::new(LookupState::Pending);
        let mut registry = self.registry.lock().unwrap();
        let limit = self.max_lookups.load(Ordering::Relaxed) as usize;
        if registry.entries.len() >= limit {
            return LookupTicket::none();
        }
        let Some(wire) = registry.next_wire.checked_add(1) else {
            return LookupTicket::none();
        };
        if !self.push_command(
            Command::Lookup(LookupSend {
                id: wire,
                boundaries,
                before,
                resident,
            }),
            false,
        ) {
            return LookupTicket::none();
        }
        registry.next_wire = wire;
        registry.entries.insert(wire, inner.clone());
        #[cfg(test)]
        if let Some(hook) = self.on_lookup_registered.lock().unwrap().as_mut() {
            hook();
        }
        drop(registry);
        drop(paused);
        drop(status);
        let shared = self.clone();
        LookupTicket::new(
            inner,
            Box::new(move || shared.withdraw_lookup(wire)),
            *self.lookup_grace.lock().unwrap(),
            resident,
        )
    }

    fn withdraw_lookup(&self, wire: u64) {
        if self
            .registry
            .lock()
            .unwrap()
            .entries
            .remove(&wire)
            .is_some()
        {
            self.push_command(Command::CancelLookup(wire), true);
        }
    }

    pub(crate) fn complete_lookup(&self, wire: u64, candidates: Option<Vec<PoolCandidate>>) {
        if let Some(ticket) = self.registry.lock().unwrap().entries.remove(&wire) {
            ticket.set(match candidates {
                Some(candidates) => LookupState::Ready(Arc::new(Answer { candidates })),
                None => LookupState::None,
            });
        }
    }

    /// Every lookup still waiting ends with no answer.
    pub(crate) fn fail_lookups(&self) {
        let tickets: Vec<Arc<TicketInner>> = self
            .registry
            .lock()
            .unwrap()
            .entries
            .drain()
            .map(|(_, ticket)| ticket)
            .collect();
        for ticket in tickets {
            ticket.set(LookupState::None);
        }
    }

    /// Wire lookups currently registered, for tests.
    #[cfg(test)]
    pub(crate) fn live_lookups(&self) -> usize {
        self.registry.lock().unwrap().entries.len()
    }
}

pub(crate) fn require_ready(status: &PoolStatus) -> Result<()> {
    match status {
        PoolStatus::Ready => Ok(()),
        other => Err(Error::new(format!("pool is not ready ({other:?})"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: u64) -> PrefixKey {
        PrefixKey {
            consumed_tokens: n * 64,
            digest: [n as u8; 16],
        }
    }

    fn ready() -> Arc<Shared> {
        let shared = Shared::new(Arc::new(Notify::new()));
        shared.set_status(PoolStatus::Ready);
        shared.set_max_lookups(8);
        shared
    }

    #[test]
    fn lookup_grace_uses_remote_rtt_and_stays_bounded() {
        use std::time::Duration;
        let shared = ready();
        assert_eq!(lookup(&shared, 1).grace(), Duration::from_millis(2));
        shared.set_lookup_rtt(Duration::from_millis(8));
        assert_eq!(lookup(&shared, 1).grace(), Duration::from_millis(32));
        shared.set_lookup_rtt(Duration::from_secs(1));
        assert_eq!(
            lookup(&shared, 1).grace(),
            super::super::engine::LOOKUP_TIMEOUT
        );
        shared.set_lookup_rtt(Duration::from_micros(100));
        assert_eq!(lookup(&shared, 1).grace(), Duration::from_millis(2));
    }

    fn lookup(shared: &Arc<Shared>, n: u64) -> LookupTicket {
        shared.begin_lookup(
            Instant::now(),
            vec![key(0), key(n)],
            key(n).consumed_tokens + 64,
            0,
        )
    }

    #[test]
    fn identical_prefixes_have_independent_lookups_and_cancellation() {
        let shared = ready();
        let a = lookup(&shared, 3);
        let b = lookup(&shared, 3);
        let commands = shared.take_commands();
        assert_eq!(commands.len(), 2);
        let Command::Lookup(sent) = &commands[0] else {
            panic!("expected a lookup")
        };
        drop(a);
        assert!(matches!(shared.take_commands()[..], [Command::CancelLookup(id)] if id == sent.id));
        let Command::Lookup(other) = &commands[1] else {
            panic!()
        };
        shared.complete_lookup(other.id, Some(Vec::new()));
        assert!(matches!(b.state(), LookupState::Ready(_)));
        assert_eq!(shared.live_lookups(), 0);
    }

    #[test]
    fn dropping_the_last_ticket_cancels_and_a_late_reply_is_discarded() {
        let shared = ready();
        let ticket = lookup(&shared, 3);
        let Command::Lookup(sent) = shared.take_commands().remove(0) else {
            panic!()
        };
        drop(ticket);
        let commands = shared.take_commands();
        assert!(matches!(commands[..], [Command::CancelLookup(id)] if id == sent.id));
        shared.complete_lookup(sent.id, Some(Vec::new()));
        assert_eq!(shared.live_lookups(), 0);
    }

    #[test]
    fn a_pool_that_is_not_ready_or_is_paused_gives_tickets_without_answers() {
        let shared = ready();
        shared.set_status(PoolStatus::NotReady);
        assert!(matches!(lookup(&shared, 1).state(), LookupState::None));
        shared.set_status(PoolStatus::Ready);
        shared.pause_lookups(Instant::now() + std::time::Duration::from_secs(5));
        assert!(matches!(lookup(&shared, 1).state(), LookupState::None));
        assert!(shared.take_commands().is_empty());
    }

    #[test]
    fn concurrent_wire_lookups_are_bounded() {
        let shared = ready();
        shared.set_max_lookups(2);
        let tickets: Vec<_> = (1..=3).map(|n| lookup(&shared, n)).collect();
        assert!(matches!(tickets[0].state(), LookupState::Pending));
        assert!(matches!(tickets[2].state(), LookupState::None));
        assert_eq!(shared.take_commands().len(), 2);
    }

    #[test]
    fn wait_events_wakes_on_push_status_and_quarantine() {
        let shared = ready();
        let mut drained = Vec::new();
        shared.drain_events(&mut drained);
        assert!(!shared.wait_events(Duration::ZERO));
        assert!(!shared.wait_events(Duration::from_millis(5)));

        // Wake on push_event from another thread.
        let producer = Arc::clone(&shared);
        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            producer.push_event(PoolEvent::Put {
                id: 7,
                outcome: PutOutcome::Present,
            });
        });
        let started = Instant::now();
        assert!(shared.wait_events(Duration::from_secs(5)));
        assert!(started.elapsed() < Duration::from_millis(500));
        handle.join().unwrap();
        drained.clear();
        shared.drain_events(&mut drained);
        assert_eq!(drained.len(), 1);

        // Wake on status change.
        let producer = Arc::clone(&shared);
        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            producer.set_status(PoolStatus::NotReady);
        });
        let started = Instant::now();
        assert!(shared.wait_events(Duration::from_secs(5)));
        assert!(started.elapsed() < Duration::from_millis(500));
        handle.join().unwrap();
        drained.clear();
        shared.drain_events(&mut drained);
        assert!(matches!(
            drained.as_slice(),
            [PoolEvent::Status(PoolStatus::NotReady)]
        ));

        // Wake on quarantine even when the event queue is empty.
        let producer = Arc::clone(&shared);
        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            producer.set_quarantined();
        });
        let started = Instant::now();
        assert!(shared.wait_events(Duration::from_secs(5)));
        assert!(started.elapsed() < Duration::from_millis(500));
        handle.join().unwrap();
    }

    #[test]
    fn zero_max_lookups_and_empty_boundaries_admit_nothing() {
        let shared = Shared::new(Arc::new(Notify::new()));
        shared.set_status(PoolStatus::Ready);
        assert!(matches!(lookup(&shared, 1).state(), LookupState::None));
        assert_eq!(shared.live_lookups(), 0);
        assert!(shared.take_commands().is_empty());

        shared.set_max_lookups(4);
        let empty = shared.begin_lookup(Instant::now(), Vec::new(), 64, 0);
        assert!(matches!(empty.state(), LookupState::None));
        assert_eq!(shared.live_lookups(), 0);
        assert!(shared.take_commands().is_empty());
    }

    #[test]
    fn pause_lookups_keeps_longer_deadline_and_allows_at_exact_expiry() {
        let shared = ready();
        let base = Instant::now();
        let long = base + Duration::from_secs(10);
        let short = base + Duration::from_secs(1);

        shared.pause_lookups(long);
        shared.pause_lookups(short);

        let mid = shared.begin_lookup(base + Duration::from_secs(5), vec![key(0), key(1)], 128, 0);
        assert!(matches!(mid.state(), LookupState::None));
        assert!(shared.take_commands().is_empty());

        let exact = shared.begin_lookup(long, vec![key(0), key(1)], 128, 0);
        assert!(matches!(exact.state(), LookupState::Pending));
        assert_eq!(shared.live_lookups(), 1);
        assert_eq!(shared.take_commands().len(), 1);
        drop(exact);
        let _ = shared.take_commands();

        let longer = base + Duration::from_secs(20);
        shared.pause_lookups(longer);
        let still_paused =
            shared.begin_lookup(base + Duration::from_secs(15), vec![key(0), key(2)], 192, 0);
        assert!(matches!(still_paused.state(), LookupState::None));
        assert!(shared.take_commands().is_empty());
    }

    #[test]
    fn wire_id_exhaustion_and_full_command_queue_refuse_without_advancing_wire_id() {
        let shared = ready();
        for i in 0..COMMAND_BOUND {
            assert!(shared.push_command(Command::PutCancel(i as u64), false));
        }
        let refused_full = lookup(&shared, 1);
        assert!(matches!(refused_full.state(), LookupState::None));
        assert_eq!(shared.live_lookups(), 0);
        assert_eq!(shared.registry.lock().unwrap().next_wire, 0);
        assert_eq!(shared.take_commands().len(), COMMAND_BOUND);

        let first_after_drain = lookup(&shared, 1);
        assert!(matches!(first_after_drain.state(), LookupState::Pending));
        assert_eq!(shared.registry.lock().unwrap().next_wire, 1);
        let commands = shared.take_commands();
        assert!(matches!(commands.as_slice(), [Command::Lookup(sent)] if sent.id == 1));
        drop(first_after_drain);
        let _ = shared.take_commands();

        shared.registry.lock().unwrap().next_wire = u64::MAX - 1;
        let last_valid = lookup(&shared, 2);
        assert!(matches!(last_valid.state(), LookupState::Pending));
        assert_eq!(shared.registry.lock().unwrap().next_wire, u64::MAX);
        let commands = shared.take_commands();
        assert!(matches!(commands.as_slice(), [Command::Lookup(sent)] if sent.id == u64::MAX));
        drop(last_valid);
        let _ = shared.take_commands();

        let refused_max = lookup(&shared, 3);
        assert!(matches!(refused_max.state(), LookupState::None));
        assert_eq!(shared.live_lookups(), 0);
        assert_eq!(shared.registry.lock().unwrap().next_wire, u64::MAX);
        assert!(shared.take_commands().is_empty());
    }

    #[test]
    fn fail_lookups_drains_all_pending_tickets() {
        let shared = ready();
        let a = lookup(&shared, 1);
        let b = lookup(&shared, 2);
        let commands = shared.take_commands();
        let Command::Lookup(first) = &commands[0] else {
            panic!("expected a lookup")
        };
        assert_eq!(shared.live_lookups(), 2);
        shared.fail_lookups();
        assert_eq!(shared.live_lookups(), 0);
        assert!(matches!(a.state(), LookupState::None));
        assert!(matches!(b.state(), LookupState::None));

        shared.complete_lookup(first.id, Some(Vec::new()));
        assert_eq!(shared.live_lookups(), 0);
        assert!(matches!(a.state(), LookupState::None));
    }

    #[test]
    fn set_status_holds_status_lock_until_event_is_queued() {
        use std::sync::{TryLockError, atomic::AtomicBool};

        let shared = ready();
        let mut drained = Vec::new();
        shared.drain_events(&mut drained);

        let observed = Arc::new(AtomicBool::new(false));
        let hook_shared = Arc::clone(&shared);
        let hook_observed = Arc::clone(&observed);
        *shared.on_status_event_lock.lock().unwrap() = Some(Box::new(move || {
            assert!(
                matches!(hook_shared.status.try_lock(), Err(TryLockError::WouldBlock)),
                "set_status must hold status lock after pushing status event"
            );
            hook_observed.store(true, Ordering::SeqCst);
        }));

        shared.set_status(PoolStatus::NotReady);
        assert!(observed.load(Ordering::SeqCst));
        *shared.on_status_event_lock.lock().unwrap() = None;

        drained.clear();
        shared.drain_events(&mut drained);
        assert_eq!(shared.status(), PoolStatus::NotReady);
        assert!(matches!(
            drained.as_slice(),
            [PoolEvent::Status(PoolStatus::NotReady)]
        ));
    }

    #[test]
    fn begin_lookup_holds_status_lock_across_registry_insertion() {
        use std::sync::{TryLockError, atomic::AtomicBool};

        let shared = ready();
        let observed = Arc::new(AtomicBool::new(false));
        let hook_shared = Arc::clone(&shared);
        let hook_observed = Arc::clone(&observed);
        *shared.on_lookup_registered.lock().unwrap() = Some(Box::new(move || {
            assert!(
                matches!(hook_shared.status.try_lock(), Err(TryLockError::WouldBlock)),
                "begin_lookup must hold status lock through registry insertion"
            );
            assert!(
                matches!(
                    hook_shared.paused_until.try_lock(),
                    Err(TryLockError::WouldBlock)
                ),
                "begin_lookup must hold paused_until lock through registry insertion"
            );
            assert!(
                matches!(
                    hook_shared.registry.try_lock(),
                    Err(TryLockError::WouldBlock)
                ),
                "begin_lookup must hold registry lock through registry insertion"
            );
            hook_observed.store(true, Ordering::SeqCst);
        }));

        let ticket = lookup(&shared, 1);
        assert!(observed.load(Ordering::SeqCst));
        *shared.on_lookup_registered.lock().unwrap() = None;

        assert!(matches!(ticket.state(), LookupState::Pending));
        assert_eq!(shared.live_lookups(), 1);
    }
}
