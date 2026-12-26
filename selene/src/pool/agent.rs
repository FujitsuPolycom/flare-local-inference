/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The rank agent: the part of a multi-process instance that runs in each peer rank.
//!
//! Rank 0 of such an instance decides everything. A peer rank runs a [`RankAgent`], which
//! decides nothing: it is told, over the rank link, which of this rank's GPU pages to copy
//! to or from which window of the manager, does that for its own slice of each window
//! (shared memory in place, or its own data channel), and says when it has drained.
//!
//! Every transfer is bound to the manager incarnation and attachment generation this agent
//! reported to rank 0, and keeps the mapping it was opened against until it ends, so a
//! delayed command can never resolve against a newer mapping. A transfer ends with exactly
//! one `Done`, sent after exact coverage and after every accepted copy drained (and, for a
//! channel, the socket closed). What this agent may still be touching is its own
//! obligation to the manager: it attests it with a `RankFence` of its own.

use rustls::pki_types::ServerName;
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};
use tokio_rustls::TlsConnector;

use tokio::sync::{Notify, mpsc};
use tokio_stream::wrappers::ReceiverStream;

use crate::{
    CLOSE_TIMEOUT, Direction, Error, HostRegistrar, Job, JobId, PageId, PrefixKey, Result,
    SharedCopier, StateSlotId, slab::WINDOW_PAGES,
};

use super::conn::{Attempt, BUSY_TICK, FIRST_BACKOFF, IDLE_TICK, MAX_BACKOFF};
use super::{
    Checksums,
    client::PoolAddress,
    codec, conn,
    engine::{
        self,
        coverage::Coverage,
        hostfill::{FillJob, FillOwner, HostFiller},
        requester::ExpectedRecord,
    },
    identity::Scope,
    net::{self, Channel, Dial, Event, Id, Staging},
    rank::{self as rank, Incoming, Msg, RankLink},
    shared::PoolStatus,
    shm::Regions,
    slice::{SliceLayout, SliceSums},
    startup::{Approve, RegisteredRegion, Startup},
    wire::{self, rank_client_message as rc, rank_server_message as rs},
};

const ATTACH_TIMEOUT: Duration = Duration::from_secs(5);
/// This rank's record files, for the host-tier exports and puts of a multi-process instance
/// whose local tier is sharded: every rank keeps the slices of every record in its own files,
/// and rank 0's index holds them for all ranks.
pub trait RankRecords: Send + 'static {
    /// This rank's slices of pages `first_page..first_page + pages` of the host record
    /// `key` (record-relative pages), then its slice of the row when `row`,
    /// packed into `dst`, with the persisted slice checksums (never hashes of what was just
    /// read). Blocks on the device: it runs on the agent's one reader thread, so at most one
    /// read is in flight.
    fn read(
        &mut self,
        key: PrefixKey,
        first_page: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<Checksums>;

    /// The same for a put: this rank's slices of pages `first_page..` of the chain being
    /// published, `key` naming the record the put commits (`first_page` counts from the
    /// chain's start, as a single process's `PutBytes::fill` does).
    fn fill(
        &mut self,
        key: PrefixKey,
        first_page: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<Checksums>;

    /// Inspect this rank's record file for `key` and return `(is_v4, Option<PackedOffer>)`
    /// covering `first_page..first_page + pages` (and its row when `row`), synthesizing
    /// `Literal` units with persisted checksums for raw v3 files. A raw-only provider that
    /// does not support packed metadata returns `Ok((false, None))`, allowing all-raw exports
    /// to proceed while failing closed if another rank requires a mixed packed merge.
    fn packed_offer(
        &mut self,
        _key: PrefixKey,
        _first_page: u32,
        _pages: u32,
        _row: bool,
    ) -> Result<(bool, Option<wire::PackedOffer>)> {
        Ok((false, None))
    }

    /// Read this rank's packed (or raw-literal) bytes for record-relative
    /// `first_page..first_page + pages` (and its row when `row`) of `key` into `dst`.
    fn read_packed(
        &mut self,
        _key: PrefixKey,
        _first_page: u32,
        _pages: u32,
        _row: bool,
        _dst: &mut [u8],
    ) -> Result<usize> {
        Err(Error::new("rank records do not support packed reads"))
    }

    /// Read this rank's packed (or raw-literal) bytes for chain-relative
    /// `first_page..first_page + pages` (and its row when `row`) ending at `key` into `dst`.
    fn fill_packed(
        &mut self,
        _key: PrefixKey,
        _first_page: u32,
        _pages: u32,
        _row: bool,
        _dst: &mut [u8],
    ) -> Result<usize> {
        Err(Error::new("rank records do not support packed fills"))
    }

    /// Release cached open record handles once no host transfer is active.
    fn clear_cache(&mut self) {}
}

/// What a peer rank's agent is built from. The pool address and CA are this
/// process's own flags; `scope` is the instance's, identical to rank 0's.
pub struct AgentConfig {
    pub address: PoolAddress,
    pub ca: Option<PathBuf>,
    pub cert: Option<PathBuf>,
    pub key: Option<PathBuf>,
    pub token_file: Option<PathBuf>,
    pub scope: Scope,
    pub rank: usize,
    pub world: usize,
    /// The link to rank 0.
    pub link: RankLink,
    /// This rank's page copier, built for its own one-rank geometry.
    pub copier: SharedCopier,
    pub registrar: Arc<dyn HostRegistrar + Send + Sync>,
    /// The device context made current when registering memory.
    pub registration_context: usize,
    pub gpu_uuid: [u8; 16],
    /// This rank's record files, when its local tier is sharded.
    pub records: Option<Box<dyn RankRecords>>,
    /// Called once at startup with everything this agent is about to register (the manager's
    /// shared files and/or its own data-channel staging), after the manager's first Hello and
    /// before any registration. `Err(reason)` registers nothing and fails startup.
    /// `None` approves.
    pub approve: Option<Approve>,
}

/// A running agent.
pub struct RankAgent {
    stop: Arc<AtomicBool>,
    wake: Arc<Notify>,
    status: Arc<Mutex<PoolStatus>>,
    thread: Option<JoinHandle<Result<()>>>,
    registered: Vec<RegisteredRegion>,
}

impl RankAgent {
    /// Start the agent's thread and wait for registration and manager attachment.
    pub fn start(config: AgentConfig) -> Result<RankAgent> {
        Self::start_with(config, super::net::Roots::System)
    }

    pub(crate) fn start_with(config: AgentConfig, roots: net::Roots) -> Result<RankAgent> {
        let layout = Arc::new(SliceLayout::new(&config.scope.geometry)?);
        if config.world != layout.world() || config.rank == 0 || config.rank >= config.world {
            return Err(Error::new("the rank does not fit the scope's rank count"));
        }
        {
            let copier = config.copier.lock().unwrap();
            let mine = layout.rank(config.rank);
            if copier.layout().page_record_bytes != mine.page_len
                || copier.layout().row_record_bytes != mine.row_len
            {
                return Err(Error::new(
                    "the pool scope does not match the copier's layout for this rank",
                ));
            }
        }
        let (client_identity, auth_token) = super::options::validate_network_auth(
            &config.address,
            config.ca.as_deref(),
            config.cert.as_deref(),
            config.key.as_deref(),
            config.token_file.as_deref(),
        )?;
        let wake = Arc::new(Notify::new());
        let stop = Arc::new(AtomicBool::new(false));
        let startup = Arc::new(Startup::new());
        let status = Arc::new(Mutex::new(PoolStatus::Connecting));
        let end = config.link;
        let agent = Agent {
            address: config.address,
            ca: config.ca,
            client_identity,
            auth_token,
            roots,
            page_tokens: config.scope.geometry.page_tokens,
            fingerprint: config.scope.layout_fingerprint,
            layout,
            rank: config.rank,
            world: config.world,
            gpu_uuid: config.gpu_uuid,
            context: config.registration_context,
            copier: config.copier,
            registrar: config.registrar,
            startup: startup.clone(),
            approve: config.approve,
            shared: None,
            wake: wake.clone(),
            stop: stop.clone(),
            status: status.clone(),
            end,
            agent_nonce: super::identity::process_nonce()?,
            bound: None,
            att: None,
            staging: None,
            net_events: net::Events::new(wake.clone()),
            dial: None,
            xfers: HashMap::new(),
            high: 0,
            jobs: HashMap::new(),
            pending: VecDeque::new(),
            next_job: 0,
            owed: Vec::new(),
            quarantined: false,
            closing: false,
            records: config.records.map(|records| Arc::new(Mutex::new(records))),
            clear_records_cache: false,
            worker: None,
            query_worker: None,
        };
        let thread = std::thread::Builder::new()
            .name("selene-rank-agent".into())
            .spawn(move || run(agent))
            .map_err(|e| Error::caused_by("cannot start the rank agent thread", e))?;
        let mut agent = RankAgent {
            stop,
            wake,
            status,
            thread: Some(thread),
            registered: Vec::new(),
        };
        agent.registered = match startup.wait_with_opening(super::client::STARTUP_WAIT, None) {
            Ok(registered) => registered,
            Err(error) => {
                if let Err(close_error) = agent.close() {
                    eprintln!("warning: cannot close the failed rank agent: {close_error}");
                }
                return Err(error);
            }
        };
        Ok(agent)
    }

    pub fn status(&self) -> PoolStatus {
        self.status.lock().unwrap().clone()
    }

    /// The ranges registered before the manager accepted this agent.
    pub fn registered_regions(&self) -> &[RegisteredRegion] {
        &self.registered
    }

    /// Stop, drain every transfer, attest it to the manager and end. `Err` means copies
    /// may still be running: the caller must keep the memory they touch.
    pub fn close(&mut self) -> Result<()> {
        self.stop.store(true, Ordering::SeqCst);
        self.wake.notify_one();
        match self.thread.take() {
            Some(thread) => thread
                .join()
                .map_err(|_| Error::new("the rank agent thread panicked"))?,
            None => Ok(()),
        }
    }
}

impl Drop for RankAgent {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

// ----------------------------------------------------------------------------------

/// The manager attachment of the running session.
struct Att {
    incarnation: u64,
    generation: u64,
    mode: wire::RankMode,
    regions: Option<Arc<Regions>>,
    tx: mpsc::Sender<wire::RankClientMessage>,
}

struct Bound {
    rank0_nonce: Vec<u8>,
    secret: Vec<u8>,
    instance_id: Vec<u8>,
}

/// One window of a transfer.
struct Win {
    jobs_left: u32,
    spec: wire::WindowSpec,
    /// The staging slot a channel window lives in.
    slot: Option<u32>,
    /// The persisted checksums of a host window's slices, once its read is in.
    persisted: Option<Checksums>,
    /// Copier wait tracker scoped to this window's inbound jobs.
    copier_wait: crate::copier::CopierWaitTracker,
}

struct Xfer {
    /// The bytes are this rank's record files', not GPU pages.
    host: bool,
    /// The records the transfer covers, for the reader.
    records: Vec<wire::Record>,
    /// A put's first page in its chain.
    chain_first: u64,
    out: bool,
    kind: i32,
    fence_id: u64,
    coverage: Coverage,
    pages: Vec<PageId>,
    slot: Option<StateSlotId>,
    shared: bool,
    channel: Option<Channel>,
    channel_open: bool,
    ended: bool,
    windows: BTreeMap<u32, Win>,
    jobs_outstanding: u32,
    failed: Option<String>,
    cancelled: bool,
    page_bytes: u64,
    row_bytes: u64,
    copier_wait: crate::copier::CopierWaitTracker,
}

impl Xfer {
    fn packed_jobs(
        &mut self,
        spec: &wire::WindowSpec,
        manifest: &wire::PackedWindow,
        bytes: &[u8],
        dest: usize,
        rank: usize,
        slot: Option<u32>,
    ) -> Vec<Job> {
        let jobs = restore_packets(
            spec,
            manifest,
            bytes,
            &self.pages[dest..],
            self.slot,
            Some(rank as u32),
        );
        self.windows.insert(
            spec.index,
            Win {
                jobs_left: 0,
                spec: spec.clone(),
                slot,
                persisted: None,
                copier_wait: crate::copier::CopierWaitTracker::default(),
            },
        );
        jobs
    }
}

struct Agent {
    /// Background workers are declared before mapped regions and record stores
    /// so normal drops (including unwinds) join them before releasing any mapping.
    worker: Option<HostFiller>,
    query_worker: Option<QueryWorker>,
    page_tokens: u64,
    address: PoolAddress,
    ca: Option<PathBuf>,
    client_identity: Option<net::ClientIdentity>,
    auth_token: Option<net::AuthToken>,
    roots: net::Roots,
    fingerprint: [u8; 16],
    layout: Arc<SliceLayout>,
    rank: usize,
    world: usize,
    gpu_uuid: [u8; 16],
    context: usize,
    copier: SharedCopier,
    registrar: Arc<dyn HostRegistrar + Send + Sync>,
    startup: Arc<Startup>,
    approve: Option<Approve>,
    /// The manager's shared files as they were when mapped and registered at startup.
    shared: Option<(wire::SharedMemory, Arc<Regions>)>,
    wake: Arc<Notify>,
    stop: Arc<AtomicBool>,
    status: Arc<Mutex<PoolStatus>>,
    end: RankLink,
    agent_nonce: [u8; 16],
    bound: Option<Bound>,
    att: Option<Att>,
    staging: Option<Arc<Staging>>,
    net_events: Arc<net::Events>,
    dial: Option<Arc<dyn Dial>>,
    xfers: HashMap<u64, Xfer>,
    /// Transfers at or below this have been opened; a lower id is a replay.
    high: u64,
    jobs: HashMap<JobId, (u64, u32)>,
    pending: VecDeque<(Job, (u64, u32))>,
    next_job: u64,
    /// Fences for the manager not yet delivered: (kind, id, drained).
    owed: Vec<(i32, u64, bool)>,
    quarantined: bool,
    closing: bool,
    /// The rank's record files, retained by queued host reads.
    records: Option<Arc<Mutex<Box<dyn RankRecords>>>>,
    /// Deferred cache clear requested once all host transfers finish (executed via
    /// `try_lock` so the agent event loop never blocks behind `QueryWorker` disk I/O).
    clear_records_cache: bool,
}

struct QueryJob {
    query: u64,
    records: Vec<wire::Record>,
    store: Arc<Mutex<Box<dyn RankRecords>>>,
}

const MAX_QUEUED_QUERIES: usize = 64;

struct QueryDone {
    query: u64,
    result: Result<Vec<(bool, Option<wire::PackedOffer>)>>,
}

struct QueryWorker {
    jobs: Option<std::sync::mpsc::SyncSender<QueryJob>>,
    done: std::sync::mpsc::Receiver<QueryDone>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl QueryWorker {
    fn start(wake: Arc<Notify>) -> std::io::Result<Self> {
        let (jobs, rx) = std::sync::mpsc::sync_channel::<QueryJob>(MAX_QUEUED_QUERIES);
        let (tx, done) = std::sync::mpsc::channel::<QueryDone>();
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = stop.clone();
        let thread = std::thread::Builder::new()
            .name("selene-rank-query".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    if worker_stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut store = job
                            .store
                            .lock()
                            .map_err(|_| Error::new("rank record store lock poisoned"))?;
                        let mut entries = Vec::with_capacity(job.records.len());
                        for rec in &job.records {
                            let key = rec
                                .key
                                .as_ref()
                                .and_then(codec::key_from)
                                .ok_or_else(|| Error::new("a packed query record names no key"))?;
                            let (packed, offer) =
                                store.packed_offer(key, rec.first_page, rec.pages, rec.row)?;
                            entries.push((packed, offer));
                        }
                        Ok(entries)
                    }))
                    .unwrap_or_else(|_| Err(Error::new("packed query worker panicked")));
                    let _ = tx.send(QueryDone {
                        query: job.query,
                        result,
                    });
                    wake.notify_one();
                }
            })?;
        Ok(Self {
            jobs: Some(jobs),
            done,
            stop,
            thread: Some(thread),
        })
    }

    fn submit(&self, job: QueryJob) -> bool {
        self.jobs
            .as_ref()
            .is_some_and(|tx| tx.try_send(job).is_ok())
    }

    fn collect(&self, out: &mut Vec<QueryDone>) {
        while let Ok(done) = self.done.try_recv() {
            out.push(done);
        }
    }

    fn join(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.jobs.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }

    fn abandon(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.jobs.take();
        self.thread.take();
    }
}

impl Drop for QueryWorker {
    fn drop(&mut self) {
        self.join();
    }
}

fn run(mut agent: Agent) -> Result<()> {
    let _startup = super::startup::StartupGuard(agent.startup.clone());
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| Error::caused_by("cannot start the rank agent runtime", e))?;
    runtime.block_on(async {
        let result = agent.serve().await;
        agent.startup.close();
        agent.finish().await;
        let status = agent.status.clone();
        let mut status = status.lock().unwrap();
        if !matches!(*status, PoolStatus::Disabled(_)) {
            *status = PoolStatus::Disabled("the agent stopped".into());
        }
        result
    })
}

fn parse_attached_mode(mode: i32) -> std::result::Result<wire::RankMode, String> {
    match wire::RankMode::try_from(mode) {
        Ok(mode @ (wire::RankMode::RankShared | wire::RankMode::RankChannel)) => Ok(mode),
        _ => Err(format!(
            "the manager gave an unsupported attachment mode ({mode})"
        )),
    }
}

impl Agent {
    fn send_rank_or_fail(&mut self, message: Msg) {
        if !self.end.send_rank(message) && !self.end.failed() {
            self.end
                .fail(Error::new("rank link frame exceeds size limit"));
        }
    }

    fn send_packed_reply(
        &mut self,
        query: u64,
        result: Result<Vec<(bool, Option<wire::PackedOffer>)>>,
    ) {
        match result {
            Ok(entries) => {
                if !self.end.send_rank(Msg::PackedReply {
                    query,
                    ok: true,
                    error: String::new(),
                    entries,
                }) && !self.end.failed()
                {
                    self.send_rank_or_fail(Msg::PackedReply {
                        query,
                        ok: false,
                        error: "packed reply exceeds rank link frame limit".into(),
                        entries: Vec::new(),
                    });
                }
            }
            Err(error) => {
                self.send_rank_or_fail(Msg::PackedReply {
                    query,
                    ok: false,
                    error: error.to_string(),
                    entries: Vec::new(),
                });
            }
        }
    }

    fn set_status(&mut self, status: PoolStatus) {
        if let PoolStatus::Disabled(reason) = &status {
            self.startup.fail(reason.clone());
            // All ranks use the pool or none do: rank 0 hears it.
            self.send_rank_or_fail(Msg::Disabled {
                reason: reason.clone(),
            });
        }
        *self.status.lock().unwrap() = status;
    }

    fn stopping(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    async fn serve(&mut self) -> Result<()> {
        if !self.prepare().await {
            return Ok(());
        }
        if !self.greet().await {
            return Ok(());
        }
        let mut backoff = FIRST_BACKOFF;
        let mut warned = false;
        loop {
            if self.stopping() {
                return Ok(());
            }
            if self.end.failed() {
                self.startup
                    .fail("the rank links closed before pool attachment completed");
                return Ok(());
            }
            let started = Instant::now();
            match self.attempt().await {
                Attempt::Disabled(why) => {
                    if self.startup.is_open() {
                        eprintln!("warning: rank {}: {why}", self.rank);
                    }
                    self.set_status(PoolStatus::Disabled(why));
                    return Ok(());
                }
                Attempt::Retry(why) => {
                    self.startup.retry(why.clone());
                    if self.startup.is_open() && !warned {
                        warned = true;
                        eprintln!(
                            "warning: rank {}: cannot attach to the pool manager ({why}); retrying the existing attachment",
                            self.rank
                        );
                    }
                }
                Attempt::Ended => {
                    warned = false;
                    if started.elapsed() > MAX_BACKOFF {
                        backoff = FIRST_BACKOFF;
                    }
                }
            }
            // Whatever the attachment was doing is cancelled and drained before the next one.
            self.cancel_all();
            if !self.drain().await {
                return Err(Error::new("the rank agent could not drain its transfers"));
            }
            if self.att.take().is_some() {
                self.send_rank_or_fail(Msg::Detached {
                    reason: "the manager attachment ended".into(),
                });
            }
            if self.stopping() {
                return Ok(());
            }
            if self.end.failed() {
                self.startup
                    .fail("the rank links closed before pool attachment completed");
                return Ok(());
            }
            self.set_status(PoolStatus::Local);
            let until = Instant::now() + backoff;
            while Instant::now() < until && !self.stopping() && !self.end.failed() {
                self.events();
                let _ = tokio::time::timeout(IDLE_TICK, self.wake.notified()).await;
            }
            backoff = (backoff * 2).min(MAX_BACKOFF);
        }
    }

    /// The last act: the link says goodbye.
    async fn finish(&mut self) {
        if let Some(worker) = &mut self.query_worker {
            worker.join();
        }
        if let Some(worker) = &mut self.worker {
            worker.join();
        }
        if !self.quarantined
            && let Some(records) = &self.records
            && let Ok(mut guard) = records.lock()
        {
            guard.clear_cache();
        }
        self.clear_records_cache = false;
        self.send_rank_or_fail(Msg::Close);
        tokio::time::sleep(Duration::from_millis(20)).await;
        let _ = self.end.drain_outgoing(CLOSE_TIMEOUT);
        self.end.fail(Error::new("rank agent closed"));
    }

    /// Stop work: cancel, drain, attest to the manager what was touched, and, if
    /// `goodbye`, say whether everything stopped. The stream must still be open.
    async fn wind_down(&mut self, goodbye: bool) {
        self.cancel_all();
        let drained = self.drain().await;
        self.deliver_owed();
        if goodbye && let Some(att) = &self.att {
            let quiesced = drained && self.xfers.is_empty() && !self.quarantined;
            let _ = tokio::time::timeout(
                Duration::from_secs(2),
                att.tx.send(wire::RankClientMessage {
                    m: Some(rc::M::Goodbye(wire::RankGoodbye { quiesced })),
                }),
            )
            .await;
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// The link handshake with rank 0: our hello, theirs, then the secret.
    async fn greet(&mut self) -> bool {
        self.send_rank_or_fail(Msg::AgentHello {
            rank: self.rank as u32,
            world: self.world as u32,
            agent_nonce: self.agent_nonce.to_vec(),
            layout: self.fingerprint.to_vec(),
            gpu_uuid: self.gpu_uuid.to_vec(),
        });
        let mut hello = None;
        while !self.stopping() {
            let mut incoming = Vec::new();
            self.end.poll_rank(&mut incoming);
            for item in incoming {
                match item {
                    Incoming::Closed(why) => {
                        self.set_status(PoolStatus::Disabled(format!(
                            "the rank link failed: {why}"
                        )));
                        return false;
                    }
                    Incoming::Message(Msg::Hello {
                        rank,
                        world,
                        rank0_nonce,
                        layout,
                    }) if hello.is_none() => hello = Some((rank, world, rank0_nonce, layout)),
                    Incoming::Message(Msg::Bind {
                        rank_secret,
                        instance_id,
                    }) => {
                        let Some((rank, world, rank0_nonce, layout)) = hello.take() else {
                            self.set_status(PoolStatus::Disabled("bind before hello".into()));
                            return false;
                        };
                        let fine = rank as usize == self.rank
                            && world as usize == self.world
                            && layout == self.fingerprint
                            && rank_secret.len() == 32;
                        if !fine {
                            self.set_status(PoolStatus::Disabled(
                                "rank 0 disagrees about the instance".into(),
                            ));
                            return false;
                        }
                        self.bound = Some(Bound {
                            rank0_nonce,
                            secret: rank_secret,
                            instance_id,
                        });
                        return true;
                    }
                    Incoming::Message(Msg::Close) => {
                        self.set_status(PoolStatus::Disabled(
                            "rank 0 is not using the pool".into(),
                        ));
                        return false;
                    }
                    Incoming::Message(_) => {}
                }
            }
            let _ = tokio::time::timeout(IDLE_TICK, self.wake.notified()).await;
        }
        false
    }

    fn link(&self) -> conn::Link {
        conn::Link {
            address: self.address.clone(),
            ca: self.ca.clone(),
            client_identity: self.client_identity.clone(),
            auth_token: self.auth_token.clone(),
            roots: self.roots.clone(),
            wake: self.wake.clone(),
            stop: self.stop.clone(),
            startup: self.startup.clone(),
            approve: self.approve.clone(),
        }
    }

    /// Startup: the one time this agent registers memory. On the first Hello it maps and
    /// registers the manager's shared files, when it offers them, and its own data-channel
    /// staging, when the manager has a data listener; which of the two a rank then uses is
    /// the manager's decision at attach. The registration window closes behind it. `false`
    /// when the agent is not going to attach at all.
    async fn prepare(&mut self) -> bool {
        let link = self.link();
        let mut backoff = FIRST_BACKOFF;
        loop {
            if self.stopping() {
                return false;
            }
            if self.end.failed() {
                self.startup
                    .fail("the rank links closed before pool attachment completed");
                return false;
            }
            if self.startup.is_closed() {
                self.set_status(PoolStatus::Disabled(
                    "the pool manager did not answer at startup".into(),
                ));
                return false;
            }
            match conn::reach(&link, ATTACH_TIMEOUT).await {
                Ok((_client, hello, _tls, _observed)) => {
                    if !self.startup.begin() {
                        return false;
                    }
                    let staging = (!hello.data_transports.is_empty())
                        .then(|| (self.staging_slots(&hello), self.slot_bytes(&hello)));
                    let prepared = conn::register_memory_blocking(
                        hello.shared_memory.clone(),
                        staging,
                        self.registrar.clone(),
                        self.context,
                        self.approve.clone(),
                    )
                    .await;
                    let (regions, staging, registered) = match prepared {
                        Ok(prepared) => prepared,
                        Err(error) => {
                            self.registrar = Arc::new(super::startup::ClosedRegistrar);
                            self.set_status(PoolStatus::Disabled(error.to_string()));
                            return false;
                        }
                    };
                    self.shared = regions
                        .map(|regions| (hello.shared_memory.clone().expect("mapped"), regions));
                    self.staging = staging;
                    self.registrar = Arc::new(super::startup::ClosedRegistrar);
                    self.startup.registered(registered);
                    return true;
                }
                Err(Attempt::Disabled(why)) => {
                    self.set_status(PoolStatus::Disabled(why));
                    return false;
                }
                Err(Attempt::Retry(why)) => {
                    self.startup.retry(why);
                    let until = Instant::now() + backoff;
                    while Instant::now() < until && !self.stopping() {
                        let _ = tokio::time::timeout(IDLE_TICK, self.wake.notified()).await;
                    }
                    backoff = (backoff * 2).min(MAX_BACKOFF);
                }
                Err(Attempt::Ended) => return false,
            }
        }
    }

    /// Reach the manager, attach, and serve until the attachment ends.
    async fn attempt(&mut self) -> Attempt {
        let link = self.link();
        let (mut client, hello, tls, observed_alert) = match conn::reach(&link, ATTACH_TIMEOUT).await
        {
            Ok(reached) => reached,
            Err(attempt) => return attempt,
        };
        if let Some((registered, _)) = &self.shared
            && hello.shared_memory.as_ref() != Some(registered)
        {
            return Attempt::Disabled(conn::regions_changed(
                registered,
                hello.shared_memory.as_ref(),
            ));
        }
        let Some(bound) = self.bound.as_ref() else {
            return Attempt::Disabled("not bound to rank 0".into());
        };
        let (tx, rx) = mpsc::channel::<wire::RankClientMessage>(256);
        let profiles = self.copier.lock().unwrap().codec_receive_profiles();
        let caps = crate::codec_copy::reader_caps_many(&profiles);
        let attach = wire::RankAttach {
            codec: (!caps.receive_profiles.is_empty()).then_some(caps),
            manager_incarnation: hello.manager_incarnation,
            instance_id: bound.instance_id.clone(),
            rank0_nonce: bound.rank0_nonce.clone(),
            rank: self.rank as u32,
            agent_nonce: self.agent_nonce.to_vec(),
            rank_secret: bound.secret.clone(),
        };
        let _ = tx
            .send(wire::RankClientMessage {
                m: Some(rc::M::Attach(attach)),
            })
            .await;
        let response = tokio::time::timeout(
            ATTACH_TIMEOUT,
            client.rank(conn::authorized(
                ReceiverStream::new(rx),
                self.auth_token.as_ref(),
            )),
        )
        .await;
        let mut stream = match response {
            Ok(Ok(response)) => response.into_inner(),
            Ok(Err(status)) => {
                return conn::status_attempt("attach failed", status, Some(&observed_alert));
            }
            Err(_) => return Attempt::Retry("attaching timed out".into()),
        };
        let attached = match tokio::time::timeout(ATTACH_TIMEOUT, stream.message()).await {
            Ok(Ok(Some(wire::RankServerMessage {
                m: Some(rs::M::Attached(attached)),
            }))) => attached,
            Ok(Ok(other)) => return Attempt::Retry(format!("unexpected answer {other:?}")),
            Ok(Err(status)) => {
                return conn::status_attempt("attach failed", status, Some(&observed_alert));
            }
            Err(_) => return Attempt::Retry("the manager did not answer the attach".into()),
        };
        use wire::RankAttachStatus as S;
        match S::try_from(attached.status) {
            Ok(S::RankOk) => {}
            Ok(S::RankNoSession | S::RankStaleManager) => {
                return Attempt::Retry("rank 0 has no session yet".into());
            }
            Ok(S::RankNoDataListener) => {
                return Attempt::Disabled(
                    "the manager has no data listener this rank can reach".into(),
                );
            }
            other => {
                return Attempt::Disabled(format!("the manager refused the attach ({other:?})"));
            }
        }
        let mode = match parse_attached_mode(attached.mode) {
            Ok(mode) => mode,
            Err(why) => return Attempt::Disabled(why),
        };
        let regions = match (mode, &self.shared) {
            (wire::RankMode::RankShared, Some((_, regions))) => Some(regions.clone()),
            (wire::RankMode::RankShared, None) => {
                return Attempt::Disabled(
                    "the manager gave shared mode but no shared memory was registered at startup"
                        .into(),
                );
            }
            _ => None,
        };
        if mode == wire::RankMode::RankChannel
            && let Err(error) = self.make_dial(tls, &hello)
        {
            return Attempt::Disabled(format!("cannot use the pool's data channel: {error}"));
        }
        self.att = Some(Att {
            incarnation: hello.manager_incarnation,
            generation: attached.generation,
            mode,
            regions,
            tx,
        });
        self.set_status(PoolStatus::Ready);
        self.startup.opened();
        self.deliver_owed();
        self.send_rank_or_fail(Msg::Attached {
            manager_incarnation: hello.manager_incarnation,
            generation: attached.generation,
            mode: mode as i32,
        });
        self.attached_loop(&mut stream).await;
        Attempt::Ended
    }

    /// Slots for claims, puts and exports, each with the stated window credits.
    fn staging_slots(&self, hello: &wire::HelloReply) -> u32 {
        let limits = conn::checked_limits(hello.limits);
        super::limits::staging_slots(
            &limits,
            limits.max_claims_in_flight,
            limits.max_export_slots,
        )
    }

    /// The size of one slot of the data-channel staging.
    fn slot_bytes(&self, hello: &wire::HelloReply) -> u64 {
        let limits = conn::checked_limits(hello.limits);
        let mine = self.layout.rank(self.rank);
        limits.max_window_bytes.max(mine.page_len).max(mine.row_len)
    }

    fn make_dial(
        &mut self,
        tls: Option<(TlsConnector, ServerName<'static>)>,
        hello: &wire::HelloReply,
    ) -> Result<()> {
        let limits = conn::checked_limits(hello.limits);
        let address = match &self.address {
            PoolAddress::Tcp(address) | PoolAddress::TcpPlaintext(address) => address.as_str(),
            PoolAddress::Unix(_) => "127.0.0.1",
        };
        let Some(staging) = self.staging.as_ref() else {
            return Err(Error::new(
                "no data-channel staging was registered at startup",
            ));
        };
        if staging.slot_bytes() < limits.max_window_bytes {
            return Err(Error::new(
                "the manager now allows larger windows than the staging registered at startup",
            ));
        }
        self.dial = Some(conn::dial(
            tls,
            address,
            staging.clone(),
            self.net_events.clone(),
            Arc::default(),
            hello
                .data_transports
                .contains(&(wire::DataTransport::Rdma as i32)),
        ));
        Ok(())
    }

    /// Serve the link, the channel tasks and the copier while the attachment lasts.
    async fn attached_loop(&mut self, stream: &mut tonic::Streaming<wire::RankServerMessage>) {
        loop {
            self.events();
            if self.stopping() || self.end.failed() {
                self.wind_down(true).await;
                return;
            }
            let tick = if self.busy() { BUSY_TICK } else { IDLE_TICK };
            tokio::select! {
                message = stream.message() => match message {
                    Ok(Some(wire::RankServerMessage { m: Some(rs::M::Closing(closing)) })) => {
                        eprintln!(
                            "warning: rank {}: the manager closed the attachment: {}",
                            self.rank, closing.detail
                        );
                        self.wind_down(true).await;
                        return;
                    }
                    Ok(Some(_)) => {}
                    Ok(None) | Err(_) => return,
                },
                _ = self.wake.notified() => {}
                _ = tokio::time::sleep(tick) => {}
            }
        }
    }

    fn busy(&self) -> bool {
        !self.jobs.is_empty() || !self.pending.is_empty() || !self.xfers.is_empty()
    }

    /// One non-blocking pass: the link, the channel tasks, the copier.
    fn events(&mut self) {
        let mut incoming = Vec::new();
        self.end.poll_rank(&mut incoming);
        for item in incoming {
            match item {
                Incoming::Closed(why) => {
                    eprintln!("warning: rank {}: the rank link failed ({why})", self.rank);
                    self.closing = true;
                    self.cancel_all();
                }
                Incoming::Message(message) => self.on_link(message),
            }
        }
        for event in self.net_events.take() {
            self.on_net(event);
        }
        self.poll_copier();
        self.poll_records();
        self.poll_queries();
        self.submit_pending();
        let ids: Vec<u64> = self.xfers.keys().copied().collect();
        for xfer in ids {
            self.drive(xfer);
        }
    }

    // ---- link ---------------------------------------------------------------------

    fn on_link(&mut self, message: Msg) {
        match message {
            Msg::Open(open) => self.on_open(open),
            Msg::Window(window) => self.on_window(window),
            Msg::Cancel { xfer } => self.cancel(xfer),
            Msg::PackedQuery { query, records } => self.on_packed_query(query, records),
            Msg::Close => {
                self.closing = true;
                self.cancel_all();
            }
            _ => {}
        }
    }

    fn reject(&mut self, xfer: u64, why: &str) {
        self.send_rank_or_fail(Msg::Done {
            xfer,
            ok: false,
            error: why.into(),
            quarantined: false,
            excluded_wait: Duration::ZERO,
        });
    }

    fn on_open(&mut self, open: rank::Open) {
        let xfer = open.xfer;
        let bound = self.att.as_ref().is_some_and(|att| {
            att.incarnation == open.manager_incarnation && att.generation == open.generation
        });
        if !bound {
            return self.reject(xfer, "the transfer is bound to another attachment");
        }
        if xfer <= self.high || self.xfers.contains_key(&xfer) {
            return self.reject(xfer, "the transfer id was already used");
        }
        if self.closing || self.quarantined {
            return self.reject(xfer, "the agent is closing");
        }
        self.high = xfer;
        let (shared, out) = (open.channel.is_none(), open.out);
        let att = self.att.as_ref().expect("bound");
        if shared != (att.mode == wire::RankMode::RankShared) {
            return self.reject(xfer, "the transfer's mode is not this attachment's");
        }
        let mut expected = Vec::new();
        for record in &open.records {
            let Some(key) = record.key.as_ref().and_then(codec::key_from) else {
                return self.reject(xfer, "a record names no key");
            };
            expected.push(ExpectedRecord {
                key,
                first_page: record.first_page,
                pages: record.pages,
                row: record.row,
            });
        }
        let total: u64 = expected.iter().map(|r| u64::from(r.pages)).sum();
        if open.host {
            if !out || self.records.is_none() {
                return self.reject(xfer, "this agent has no record files to serve");
            }
            if self.worker.is_none() {
                match HostFiller::start(self.wake.clone()) {
                    Ok(worker) => self.worker = Some(worker),
                    Err(error) => return self.reject(xfer, &error.to_string()),
                }
            }
            if expected.is_empty() || !open.pages.is_empty() {
                return self.reject(xfer, "a host transfer names records, not pages");
            }
        } else if expected.is_empty() || total != open.pages.len() as u64 {
            return self.reject(xfer, "the transfer's pages do not match its records");
        }
        if open.page_bytes != self.layout.page_record_bytes()
            || open.row_bytes != self.layout.row_record_bytes()
        {
            return self.reject(xfer, "the transfer's record sizes are not this instance's");
        }
        let mut coverage = Coverage::new(expected);
        coverage.channel_rank = (!shared).then_some(self.rank as u32);
        coverage.outbound = out;
        let rank_sizes = || {
            (0..self.world)
                .map(|r| {
                    let s = self.layout.rank(r);
                    crate::record::RankSizes {
                        planes: vec![s.page_len],
                        row_bytes: s.row_len,
                    }
                })
                .collect()
        };
        let selected = if out {
            coverage.select_packed_outbound(&open.records, self.page_tokens, rank_sizes)
        } else {
            let caps = crate::codec_copy::reader_caps_many(
                &self.copier.lock().unwrap().codec_receive_profiles(),
            );
            coverage.select_packed(&open.records, Some(&caps), self.page_tokens, rank_sizes)
        };
        if let Err(why) = selected {
            return self.reject(xfer, why);
        }
        let mut run = Xfer {
            host: open.host,
            records: open.records.clone(),
            chain_first: open.chain_first,
            out,
            kind: open.kind,
            fence_id: open.fence_id,
            coverage,
            pages: open.pages.iter().map(|id| PageId(*id)).collect(),
            slot: open.has_slot.then_some(StateSlotId(open.slot)),
            shared,
            channel: None,
            channel_open: false,
            ended: false,
            windows: BTreeMap::new(),
            jobs_outstanding: 0,
            failed: None,
            cancelled: false,
            page_bytes: open.page_bytes,
            row_bytes: open.row_bytes,
            copier_wait: crate::copier::CopierWaitTracker::default(),
        };
        if let Some(reference) = &open.channel {
            let id = if out {
                Id::Export(xfer)
            } else {
                Id::Claim(xfer)
            };
            match self.open_channel(id, reference) {
                Ok(channel) => {
                    run.channel = Some(channel);
                    run.channel_open = true;
                }
                Err(error) => return self.reject(xfer, &error.to_string()),
            }
        }
        self.xfers.insert(xfer, run);
    }

    fn open_channel(&self, id: Id, reference: &wire::DataChannelRef) -> Result<Channel> {
        let dial = self
            .dial
            .as_ref()
            .ok_or_else(|| Error::new("this agent has no data channel"))?;
        dial.open(net::Open {
            id,
            reference: reference.clone(),
        })
        .map_err(|e| Error::caused_by("cannot open the data channel", e))
    }

    /// A shared window of a transfer.
    fn on_window(&mut self, window: rank::Window) {
        let xfer = window.xfer;
        let Some(spec) = window.spec else { return };
        let Some(run) = self.xfers.get_mut(&xfer) else {
            return;
        };
        if !run.shared || run.cancelled || run.failed.is_some() {
            return;
        }
        let dest = match run.coverage.accept(&spec, run.page_bytes, run.row_bytes) {
            Ok(dest) => dest as usize,
            Err(why) => return self.fail(xfer, why),
        };
        let Some(region) = self
            .shared
            .as_ref()
            .and_then(|(_, regions)| regions.get(spec.region()))
        else {
            return self.fail(xfer, "window in an unknown region".into());
        };
        let Some(base) = region.address(spec.offset, spec.length) else {
            return self.fail(xfer, "window outside its region".into());
        };
        let (count, row) = (spec.page_count as usize, spec.row);
        let rank = self.rank;
        if let Some(manifest) = &spec.packed {
            if run.out {
                if !run.host {
                    return self.fail(xfer, "packed GPU exports are not supported".into());
                }
                let record = spec.record as usize;
                return self.read_window(xfer, spec, record, base, None);
            }
            let bytes = region.bytes(spec.offset, spec.length).expect("checked");
            let jobs = run.packed_jobs(&spec, manifest, bytes, dest, rank, None);
            return self.queue(xfer, spec.index, jobs);
        }
        if !run.out {
            // Verify this rank's slices against the transfer checksums before copying.
            let Some(sums) = window.sums else {
                return self.fail(xfer, "a window arrived without checksums".into());
            };
            let bytes = region
                .bytes(spec.offset, spec.length)
                .expect("checked above");
            if sums.pages.len() != count || sums.row.is_some() != row {
                return self.fail(xfer, "window checksums do not match its pages".into());
            }
            let mine = match self.layout.slice_sums(rank, bytes, count as u32, row) {
                Ok(mine) => mine,
                Err(why) => return self.fail(xfer, why.to_string()),
            };
            let bad = mine.pages != sums.pages || mine.row != sums.row;
            if bad {
                return self.fail(xfer, "a page or row failed its checksum".into());
            }
        }
        if run.host {
            let record = spec.record as usize;
            return self.read_window(xfer, spec, record, base, None);
        }
        let layout = self.layout.clone();
        let pages = run.pages.clone();
        let slot = run.slot;
        let direction = if run.out {
            Direction::Out
        } else {
            Direction::In
        };
        run.windows.insert(
            spec.index,
            Win {
                jobs_left: 0,
                spec: spec.clone(),
                slot: None,
                persisted: None,
                copier_wait: crate::copier::CopierWaitTracker::default(),
            },
        );
        let jobs = jobs_of(
            direction,
            spec.index,
            count,
            row,
            |i| pages[dest + i],
            slot,
            |i| base + layout.page_at(rank, i as u32) as usize,
            base + layout.row_at(rank, count as u32) as usize,
        );
        self.queue(xfer, spec.index, jobs);
    }

    /// Hand one window of a host transfer to the reader thread.
    fn read_window(
        &mut self,
        xfer: u64,
        spec: wire::WindowSpec,
        record: usize,
        address: usize,
        slot: Option<u32>,
    ) {
        let Some(run) = self.xfers.get_mut(&xfer) else {
            return;
        };
        let Some(wanted) = run.records.get(record) else {
            return self.fail(xfer, "a window names no record".into());
        };
        let Some(key) = wanted.key.as_ref().and_then(codec::key_from) else {
            return self.fail(xfer, "a record names no key".into());
        };
        let put = run.kind == wire::rank_fence::Kind::Put as i32;
        let page_offset = if spec.page_count == 0 && spec.row {
            u64::from(wanted.first_page) + u64::from(wanted.pages)
        } else {
            u64::from(spec.first_page)
        };
        let first = if put {
            (run.chain_first + page_offset) as u32
        } else {
            page_offset as u32
        };
        let records = self
            .records
            .as_ref()
            .expect("host transfer has records")
            .clone();
        let scatter = slot.is_none().then(|| (self.layout.clone(), self.rank));
        let rank = self.rank;
        let packed_manifest = spec.packed.clone();
        let job = FillJob {
            owner: FillOwner::Export(xfer),
            window: spec.index,
            work: Box::new(move || {
                let window_len = usize::try_from(spec.length)
                    .ok()
                    .filter(|&len| len <= isize::MAX as usize)
                    .ok_or_else(|| Error::new("agent window length exceeds address space"))?;
                if window_len > 0 && address == 0 {
                    return Err(Error::new("agent window address is null"));
                }
                let mut records = records
                    .lock()
                    .map_err(|_| Error::new("rank record store lock poisoned"))?;
                if let Some(manifest) = &packed_manifest {
                    let mut read_packed = |bytes: &mut [u8]| {
                        let written = if put {
                            records.fill_packed(key, first, spec.page_count, spec.row, bytes)?
                        } else {
                            records.read_packed(key, first, spec.page_count, spec.row, bytes)?
                        };
                        if written != bytes.len() {
                            return Err(Error::new(format!(
                                "packed rank read wrote {written} bytes, expected {}",
                                bytes.len()
                            )));
                        }
                        Ok(())
                    };
                    if scatter.is_some() {
                        let mine_len = usize::try_from(crate::shared::packed::owner_leg_bytes(
                            manifest,
                            Some(rank as u32),
                        )?)
                        .map_err(|_| Error::new("packed leg length exceeds address space"))?;
                        if mine_len > window_len {
                            return Err(Error::new("packed leg length exceeds agent window"));
                        }
                        if mine_len > 0 {
                            let mut local = vec![0u8; mine_len];
                            read_packed(&mut local)?;
                            // SAFETY: the transfer retains the shared window until fenced, `local`
                            // is a distinct allocation, and each rank writes only its disjoint owned units.
                            unsafe {
                                crate::shared::packed::scatter_leg_disjoint(
                                    manifest,
                                    rank as u32,
                                    address as *mut u8,
                                    window_len,
                                    &local,
                                )?;
                            }
                        }
                    } else if window_len > 0 {
                        // SAFETY: the transfer retains its privately owned staging slot until this read completes.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(address as *mut u8, window_len)
                        };
                        read_packed(dst)?;
                    }
                    return Ok(Checksums {
                        pages: Vec::new(),
                        row: None,
                    });
                }
                let mut read = |bytes: &mut [u8]| {
                    if put {
                        records.fill(key, first, spec.page_count, spec.row, bytes)
                    } else {
                        records.read(key, first, spec.page_count, spec.row, bytes)
                    }
                };
                match scatter {
                    Some((layout, rank)) => {
                        let expected_window = layout
                            .checked_window_bytes(spec.page_count, spec.row)
                            .ok_or_else(|| Error::new("agent window byte length overflow"))?;
                        if expected_window != spec.length {
                            return Err(Error::new("agent window length disagrees with layout"));
                        }
                        let slice_len = layout
                            .checked_slice_bytes(rank, spec.page_count, spec.row)
                            .and_then(|len| usize::try_from(len).ok())
                            .ok_or_else(|| Error::new("agent slice length overflows"))?;
                        if slice_len > window_len {
                            return Err(Error::new("agent slice length exceeds window"));
                        }
                        let mut packed = vec![0u8; slice_len];
                        let sums = read(&mut packed)?;
                        let dst = if window_len == 0 {
                            std::ptr::NonNull::<u8>::dangling().as_ptr()
                        } else {
                            address as *mut u8
                        };
                        // SAFETY: the transfer retains the shared window until fenced, `dst` is
                        // valid for `window_len` bytes (dangling only when `window_len == 0`), and
                        // `scatter_disjoint` writes only this rank's disjoint slices without
                        // forming a mutable reference over other ranks' concurrently written regions.
                        unsafe {
                            layout.scatter_disjoint(
                                rank,
                                dst,
                                window_len,
                                spec.page_count,
                                spec.row,
                                &packed,
                            )?;
                        }
                        Ok(sums)
                    }
                    None => {
                        if window_len == 0 {
                            return read(&mut []);
                        }
                        // SAFETY: the transfer retains its privately owned staging slot until this
                        // read completes, `address` is non-null, and `window_len <= isize::MAX`.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(address as *mut u8, window_len)
                        };
                        read(dst)
                    }
                }
            }),
        };
        run.jobs_outstanding += 1;
        run.windows.insert(
            spec.index,
            Win {
                jobs_left: 1,
                spec: spec.clone(),
                slot,
                persisted: None,
                copier_wait: crate::copier::CopierWaitTracker::default(),
            },
        );
        let sent = self
            .worker
            .as_ref()
            .is_some_and(|worker| worker.submit(job));
        if !sent {
            self.job_done((xfer, spec.index), Err("the record reader is gone".into()));
        }
    }

    /// Collect the reads the reader thread finished.
    fn poll_records(&mut self) {
        let mut done = Vec::new();
        if let Some(worker) = &self.worker {
            worker.collect(&mut done);
        }
        for engine::hostfill::FillDone {
            owner,
            window: index,
            result,
        } in done
        {
            let FillOwner::Export(xfer) = owner else {
                unreachable!()
            };
            let owner = (xfer, index);
            match result {
                Ok(sums) => {
                    if let Some(win) = self
                        .xfers
                        .get_mut(&xfer)
                        .and_then(|run| run.windows.get_mut(&index))
                    {
                        win.persisted = Some(sums);
                    }
                    self.job_done(owner, Ok(()));
                }
                Err(error) => self.job_done(owner, Err(error.to_string())),
            }
        }
    }

    fn on_packed_query(&mut self, query: u64, records: Vec<wire::Record>) {
        let Some(store) = self.records.clone() else {
            self.send_rank_or_fail(Msg::PackedReply {
                query,
                ok: false,
                error: "this agent has no record files to inspect".into(),
                entries: Vec::new(),
            });
            return;
        };
        if self.query_worker.is_none() {
            match QueryWorker::start(self.wake.clone()) {
                Ok(worker) => self.query_worker = Some(worker),
                Err(error) => {
                    self.send_rank_or_fail(Msg::PackedReply {
                        query,
                        ok: false,
                        error: error.to_string(),
                        entries: Vec::new(),
                    });
                    return;
                }
            }
        }
        let submitted = self
            .query_worker
            .as_ref()
            .is_some_and(|w| w.submit(QueryJob { query, records, store }));
        if !submitted {
            self.send_rank_or_fail(Msg::PackedReply {
                query,
                ok: false,
                error: "the packed query queue is full or stopped".into(),
                entries: Vec::new(),
            });
        }
    }

    fn poll_queries(&mut self) {
        let mut done = Vec::new();
        if let Some(worker) = &self.query_worker {
            worker.collect(&mut done);
        }
        let query_done = !done.is_empty();
        for QueryDone { query, result } in done {
            self.send_packed_reply(query, result);
        }
        if query_done {
            self.try_clear_records_cache();
        }
    }

    fn queue(&mut self, xfer: u64, window: u32, jobs: Vec<Job>) {
        if let Some(run) = self.xfers.get_mut(&xfer) {
            run.jobs_outstanding += jobs.len() as u32;
            if let Some(win) = run.windows.get_mut(&window) {
                win.jobs_left = jobs.len() as u32;
            }
            if !run.out {
                for _ in 0..jobs.len() {
                    run.copier_wait.on_submit();
                    if let Some(win) = run.windows.get_mut(&window) {
                        win.copier_wait.on_submit();
                    }
                }
            }
        }
        for job in jobs {
            engine::queue_job(&mut self.next_job, &mut self.pending, job, (xfer, window));
        }
    }

    // ---- channel ------------------------------------------------------------------

    fn on_net(&mut self, event: Event) {
        match event {
            Event::Window {
                claim,
                window,
                slot,
            } => self.on_net_window(claim, window, slot),
            Event::End { claim } => {
                if let Some(run) = self.xfers.get_mut(&claim) {
                    run.ended = true;
                    if !run.coverage.complete() && run.failed.is_none() && !run.cancelled {
                        self.fail(
                            claim,
                            "the data channel ended before every window arrived".into(),
                        );
                    }
                }
            }
            Event::Granted { id, shape, slot } => match id {
                Id::Export(xfer) => self.on_net_grant(xfer, shape, slot),
                _ => self.release_slot(slot),
            },
            Event::Sent { id, index, slot } => {
                self.release_slot(slot);
                if let Id::Export(xfer) = id
                    && let Some(run) = self.xfers.get_mut(&xfer)
                {
                    run.windows.remove(&index);
                }
            }
            Event::Failed { id, error } => {
                let (Id::Claim(xfer) | Id::Export(xfer) | Id::Put(xfer)) = id;
                if self.xfers.contains_key(&xfer) {
                    self.fail(xfer, error);
                }
            }
            Event::Closed { id } => {
                let (Id::Claim(xfer) | Id::Export(xfer) | Id::Put(xfer)) = id;
                if let Some(run) = self.xfers.get_mut(&xfer) {
                    run.channel = None;
                    run.channel_open = false;
                    let finished = run.coverage.complete()
                        && (!run.out || run.windows.is_empty())
                        && (run.ended || run.out);
                    if !finished && run.failed.is_none() && !run.cancelled {
                        self.fail(
                            xfer,
                            "the data channel closed before the transfer was complete".into(),
                        );
                    }
                }
            }
        }
    }

    fn release_slot(&self, slot: u32) {
        if let Some(staging) = &self.staging {
            staging.release(slot);
        }
    }

    /// A window of an incoming claim arrived whole in a slot of this agent's staging.
    fn on_net_window(
        &mut self,
        xfer: u64,
        window: super::frame::Window,
        slot: u32,
    ) {
        let Some(staging) = self.staging.clone() else {
            return;
        };
        let rank = self.rank;
        let mine = *self.layout.rank(rank);
        let Some(run) = self.xfers.get_mut(&xfer) else {
            return self.release_slot(slot);
        };
        if run.shared || run.out || run.cancelled || run.failed.is_some() {
            return self.release_slot(slot);
        }
        let shape = window.shape;
        let spec = wire::WindowSpec {
            packed: window.packed,
            index: shape.index,
            region: wire::Region::Staging as i32,
            offset: staging.offset(slot),
            length: shape.length,
            record: shape.record,
            first_page: shape.first_page,
            page_count: shape.page_count,
            row: shape.row,
        };
        let dest = match run.coverage.accept(&spec, mine.page_len, mine.row_len) {
            Ok(dest) => dest as usize,
            Err(why) => {
                self.release_slot(slot);
                return self.fail(xfer, why);
            }
        };
        let (count, row) = (spec.page_count as usize, spec.row);
        let bytes = staging
            .region()
            .bytes(spec.offset, spec.length)
            .expect("a slot of the staging");
        if let Some(manifest) = &spec.packed {
            let jobs = run.packed_jobs(&spec, manifest, bytes, dest, rank, Some(slot));
            return self.queue(xfer, spec.index, jobs);
        }
        let page_len = mine.page_len as usize;
        let sums = self.layout.packed_sums(rank, bytes, count as u32, row);
        let bad = sums.map_or(true, |sums| {
            sums.pages != window.page_xxh3 || sums.row != row.then_some(window.row_xxh3)
        });
        if bad {
            self.release_slot(slot);
            return self.fail(xfer, "a page or row failed its checksum".into());
        }
        let base = staging
            .region()
            .address(spec.offset, spec.length)
            .expect("a slot of the staging");
        let pages = run.pages.clone();
        let rowslot = run.slot;
        run.windows.insert(
            spec.index,
            Win {
                jobs_left: 0,
                spec: spec.clone(),
                slot: Some(slot),
                persisted: None,
                copier_wait: crate::copier::CopierWaitTracker::default(),
            },
        );
        let jobs = jobs_of(
            Direction::In,
            spec.index,
            count,
            row,
            |i| pages[dest + i],
            rowslot,
            |i| base + i * page_len,
            base + count * page_len,
        );
        self.queue(xfer, spec.index, jobs);
    }

    /// The manager granted a window of an outgoing transfer; its slice is copied into a slot.
    fn on_net_grant(&mut self, xfer: u64, shape: super::frame::Shape, slot: u32) {
        let Some(staging) = self.staging.clone() else {
            return;
        };
        let mine = *self.layout.rank(self.rank);
        let Some(run) = self.xfers.get_mut(&xfer) else {
            return self.release_slot(slot);
        };
        if run.shared || !run.out || run.cancelled || run.failed.is_some() {
            return self.release_slot(slot);
        }
        let mut spec = wire::WindowSpec {
            packed: None,
            index: shape.index,
            region: wire::Region::Staging as i32,
            offset: staging.offset(slot),
            length: shape.length,
            record: shape.record,
            first_page: shape.first_page,
            page_count: shape.page_count,
            row: shape.row,
        };
        if let Some(units) = run.coverage.pinned_units(&spec) {
            spec.packed = Some(wire::PackedWindow { units });
        }
        let dest = match run.coverage.accept(&spec, mine.page_len, mine.row_len) {
            Ok(dest) => dest as usize,
            Err(why) => {
                self.release_slot(slot);
                return self.fail(xfer, why);
            }
        };
        let (count, row) = (spec.page_count as usize, spec.row);
        let base = staging
            .region()
            .address(spec.offset, spec.length)
            .expect("a slot of the staging");
        if run.host {
            let record = spec.record as usize;
            return self.read_window(xfer, spec, record, base, Some(slot));
        }
        let page_len = mine.page_len as usize;
        let pages = run.pages.clone();
        let rowslot = run.slot;
        run.windows.insert(
            spec.index,
            Win {
                jobs_left: 0,
                spec: spec.clone(),
                slot: Some(slot),
                persisted: None,
                copier_wait: crate::copier::CopierWaitTracker::default(),
            },
        );
        let jobs = jobs_of(
            Direction::Out,
            spec.index,
            count,
            row,
            |i| pages[dest + i],
            rowslot,
            |i| base + i * page_len,
            base + count * page_len,
        );
        self.queue(xfer, spec.index, jobs);
    }

    // ---- copier -------------------------------------------------------------------

    fn submit_pending(&mut self) {
        for (owner, result) in
            engine::submit_pending(&self.copier, &mut self.pending, &mut self.jobs)
        {
            if let Some(run) = self.xfers.get_mut(&owner.0)
                && !run.out
            {
                run.copier_wait.on_reply(false, None);
                if let Some(win) = run.windows.get_mut(&owner.1) {
                    win.copier_wait.on_reply(false, None);
                }
            }
            self.job_done(owner, result.map_err(|e| e.to_string()));
        }
    }

    fn poll_copier(&mut self) {
        for (owner, result, active_elapsed) in engine::poll_jobs(&self.copier, &mut self.jobs) {
            if let Some(run) = self.xfers.get_mut(&owner.0)
                && !run.out
            {
                run.copier_wait.on_reply(result.is_ok(), active_elapsed);
                if let Some(win) = run.windows.get_mut(&owner.1) {
                    win.copier_wait.on_reply(result.is_ok(), active_elapsed);
                }
            }
            self.job_done(owner, result.map_err(|e| e.to_string()));
        }
    }

    fn job_done(&mut self, (xfer, window): (u64, u32), result: std::result::Result<(), String>) {
        let Some(run) = self.xfers.get_mut(&xfer) else {
            return;
        };
        run.jobs_outstanding = run.jobs_outstanding.saturating_sub(1);
        let Some(win) = run.windows.get_mut(&window) else {
            return;
        };
        win.jobs_left = win.jobs_left.saturating_sub(1);
        let finished = win.jobs_left == 0;
        if let Err(why) = result {
            return self.fail(xfer, why);
        }
        if !finished {
            return;
        }
        self.window_drained(xfer, window);
    }

    /// Every copy of one window drained.
    fn window_drained(&mut self, xfer: u64, index: u32) {
        let rank = self.rank;
        let Some(run) = self.xfers.get(&xfer) else {
            return;
        };
        let Some(win) = run.windows.get(&index) else {
            return;
        };
        let (spec, slot) = (win.spec.clone(), win.slot);
        let persisted = win.persisted.clone();
        let win_excluded_wait = win.copier_wait.excluded_wait();
        let (count, row) = (spec.page_count as usize, spec.row);
        let over = run.failed.is_some() || run.cancelled;
        let (shared, out) = (run.shared, run.out);
        if over {
            // Nothing is reported for a window of a transfer that is already over; the
            // slot, if any, goes back.
            if let Some(slot) = slot {
                self.release_slot(slot);
            }
            if let Some(run) = self.xfers.get_mut(&xfer) {
                run.windows.remove(&index);
            }
            return;
        }
        match (shared, out) {
            (true, false) => {
                self.send_rank_or_fail(Msg::WindowDone {
                    xfer,
                    index,
                    ok: true,
                    error: String::new(),
                    sums: None,
                    excluded_wait: win_excluded_wait,
                });
                self.forget_window(xfer, index);
            }
            (true, true) => {
                // Packed shared windows carry per-unit CRCs/XXH3 and must not borrow
                // the whole shared window while other ranks may still be writing disjoint units.
                let sums = if spec.packed.is_some() {
                    SliceSums {
                        pages: Vec::new(),
                        row: None,
                    }
                } else if let Some(persisted) = persisted {
                    SliceSums {
                        pages: persisted.pages,
                        row: persisted.row,
                    }
                } else {
                    let region = self
                        .shared
                        .as_ref()
                        .and_then(|(_, regions)| regions.get(spec.region()));
                    let Some(bytes) = region.and_then(|r| r.bytes(spec.offset, spec.length)) else {
                        return self.fail(xfer, "window outside its region".into());
                    };
                    match self.layout.slice_sums(rank, bytes, count as u32, row) {
                        Ok(sums) => sums,
                        Err(why) => return self.fail(xfer, why.to_string()),
                    }
                };
                self.send_rank_or_fail(Msg::WindowDone {
                    xfer,
                    index,
                    ok: true,
                    error: String::new(),
                    sums: Some(SliceSums {
                        pages: sums.pages,
                        row: sums.row,
                    }),
                    excluded_wait: Duration::ZERO,
                });
                self.forget_window(xfer, index);
            }
            (false, false) => {
                // A channel window leaves its slot once the copy drained.
                if let Some(slot) = slot {
                    self.release_slot(slot);
                }
                self.forget_window(xfer, index);
            }
            (false, true) => {
                // The filled slot goes to the manager; `Sent` returns it.
                let Some(slot) = slot else { return };
                let Some(staging) = self.staging.clone() else {
                    return;
                };
                let (page_xxh3, row_xxh3) = if spec.packed.is_some() {
                    (Vec::new(), None)
                } else {
                    match persisted {
                        Some(sums) => (sums.pages, sums.row),
                        None => {
                            let bytes = staging
                                .region()
                                .bytes(spec.offset, spec.length)
                                .expect("a slot of the staging");
                            match self.layout.packed_sums(rank, bytes, count as u32, row) {
                                Ok(sums) => (sums.pages, sums.row),
                                Err(why) => return self.fail(xfer, why.to_string()),
                            }
                        }
                    }
                };
                let sent = run.channel.as_ref().is_some_and(|channel| {
                    channel.send(net::Filled {
                        index,
                        row_xxh3,
                        page_xxh3,
                        slot,
                        length: spec.length,
                    })
                });
                if !sent {
                    self.release_slot(slot);
                    self.forget_window(xfer, index);
                    self.fail(xfer, "the data channel is gone".into());
                }
            }
        }
    }

    fn forget_window(&mut self, xfer: u64, index: u32) {
        if let Some(run) = self.xfers.get_mut(&xfer) {
            run.windows.remove(&index);
        }
    }

    // ---- ending a transfer -----------------------------------------------------------

    fn fail(&mut self, xfer: u64, why: String) {
        let Some(run) = self.xfers.get_mut(&xfer) else {
            return;
        };
        if run.failed.is_none() {
            eprintln!("warning: rank {}: transfer {xfer} failed: {why}", self.rank);
            run.failed = Some(why);
        }
        if let Some(channel) = &run.channel {
            channel.stop();
        }
    }

    fn cancel(&mut self, xfer: u64) {
        let Some(run) = self.xfers.get_mut(&xfer) else {
            return;
        };
        run.cancelled = true;
        if let Some(channel) = &run.channel {
            channel.stop();
        }
    }

    fn cancel_all(&mut self) {
        let ids: Vec<u64> = self.xfers.keys().copied().collect();
        for xfer in ids {
            self.cancel(xfer);
        }
    }

    /// Send `Done` for a transfer when it is over and drained.
    fn drive(&mut self, xfer: u64) {
        let Some(run) = self.xfers.get_mut(&xfer) else {
            return;
        };
        // An outgoing channel transfer whose last window was sent ends its task.
        if run.out
            && !run.shared
            && run.coverage.complete()
            && run.windows.is_empty()
            && let Some(channel) = &run.channel
        {
            channel.stop();
        }
        if run.jobs_outstanding > 0 || run.channel_open {
            return;
        }
        let over = run.failed.is_some()
            || run.cancelled
            || (run.coverage.complete()
                && run.windows.is_empty()
                && (run.shared || run.out || run.ended));
        if !over {
            return;
        }
        // A cancelled or failed transfer waits for its slots and queued jobs as well.
        if self.pending.iter().any(|(_, (x, _))| *x == xfer) {
            return;
        }
        let run = self.xfers.remove(&xfer).expect("present");
        let was_host = run.host;
        for win in run.windows.values() {
            if let Some(slot) = win.slot {
                self.release_slot(slot);
            }
        }
        let ok = run.failed.is_none() && !run.cancelled && run.coverage.complete();
        let error = match (&run.failed, run.cancelled) {
            (Some(why), _) => why.clone(),
            (None, true) => "cancelled".into(),
            (None, false) if !ok => "the transfer did not cover its records".into(),
            _ => String::new(),
        };
        let excluded_wait = if ok && !run.out {
            run.copier_wait.excluded_wait()
        } else {
            Duration::ZERO
        };
        self.send_rank_or_fail(Msg::Done {
            xfer,
            ok,
            error,
            quarantined: false,
            excluded_wait,
        });
        self.attest(run.kind, run.fence_id, true);
        if was_host && !self.xfers.values().any(|x| x.host) {
            self.clear_records_cache = true;
            self.try_clear_records_cache();
        }
    }

    fn try_clear_records_cache(&mut self) {
        if !self.clear_records_cache || self.xfers.values().any(|x| x.host) {
            return;
        }
        let Some(records) = &self.records else {
            self.clear_records_cache = false;
            return;
        };
        match records.try_lock() {
            Ok(mut guard) => {
                guard.clear_cache();
                self.clear_records_cache = false;
            }
            Err(std::sync::TryLockError::Poisoned(_)) => {
                self.clear_records_cache = false;
            }
            Err(std::sync::TryLockError::WouldBlock) => {}
        }
    }

    /// Tell the manager this agent stopped touching a transfer's memory.
    fn attest(&mut self, kind: i32, id: u64, drained: bool) {
        self.owed.push((kind, id, drained));
        self.deliver_owed();
    }

    fn deliver_owed(&mut self) {
        let Some(att) = &self.att else { return };
        let mut kept = Vec::new();
        for (kind, id, drained) in std::mem::take(&mut self.owed) {
            let fence = wire::RankFence {
                kind,
                id,
                outcome: if drained {
                    wire::FenceOutcome::Drained
                } else {
                    wire::FenceOutcome::Quarantined
                } as i32,
            };
            if att
                .tx
                .try_send(wire::RankClientMessage {
                    m: Some(rc::M::Fence(fence)),
                })
                .is_err()
            {
                kept.push((kind, id, drained));
            }
        }
        self.owed = kept;
    }

    /// Wait for every transfer to end. `false` when stop was requested or the time ran
    /// out; in the latter case the agent cannot show its copies stopped.
    async fn drain(&mut self) -> bool {
        let started = Instant::now();
        loop {
            self.events();
            if self.xfers.is_empty() && self.jobs.is_empty() && self.pending.is_empty() {
                return true;
            }
            if started.elapsed() > CLOSE_TIMEOUT {
                self.quarantine();
                return false;
            }
            let _ = tokio::time::timeout(BUSY_TICK, self.wake.notified()).await;
        }
    }

    /// Drain cannot be shown: keep every mapping and registration for the life of the
    /// process and say so.
    fn quarantine(&mut self) {
        if self.quarantined {
            return;
        }
        self.quarantined = true;
        if let Some(worker) = self.worker.as_mut() {
            worker.abandon();
        }
        if let Some(query_worker) = self.query_worker.as_mut() {
            query_worker.abandon();
        }
        self.jobs.clear();
        self.pending.clear();
        let ids: Vec<u64> = self.xfers.keys().copied().collect();
        for xfer in ids {
            if let Some(run) = self.xfers.remove(&xfer) {
                self.send_rank_or_fail(Msg::Done {
                    xfer,
                    ok: false,
                    error: "the agent could not drain".into(),
                    quarantined: true,
                    excluded_wait: Duration::ZERO,
                });
                self.owed.push((run.kind, run.fence_id, false));
                std::mem::forget(run);
            }
        }
        self.deliver_owed();
        if let Some(att) = &self.att {
            std::mem::forget(att.regions.clone());
        }
        if let Some((_, regions)) = self.shared.take() {
            std::mem::forget(regions);
        }
        if let Some(staging) = self.staging.take() {
            std::mem::forget(staging);
        }
        self.set_status(PoolStatus::Disabled(
            "a copy could not be drained; memory is quarantined".into(),
        ));
    }
}

pub(crate) fn restore_packets(
    spec: &wire::WindowSpec,
    manifest: &wire::PackedWindow,
    bytes: &[u8],
    pages: &[PageId],
    slot: Option<StateSlotId>,
    local_rank: Option<u32>,
) -> Vec<Job> {
    // Coverage::accept checked the manifest against the pinned selection and window length.
    let expected = &manifest.units;
    // The window remains leased until all these copier jobs have fenced.
    let mut offset = 0;
    let mut packets: Vec<_> = expected
        .iter()
        .map(|unit| {
            let length = unit.stored_length as usize;
            let address = bytes[offset..].as_ptr() as usize;
            offset += length;
            crate::codec_copy::PinnedPacket {
                unit: unit.clone(),
                spans: vec![(address, length)],
            }
        })
        .collect();
    if let Some(rank) = local_rank {
        packets.retain(|p| p.unit.stored_rank == rank || p.unit.replicas.contains(&rank));
        for p in &mut packets {
            p.unit.stored_rank = 0;
            p.unit.replicas.clear();
        }
    }
    let mut first = expected
        .iter()
        .find(|u| u.kind == 0)
        .map_or(0, |u| u.logical_index);
    let mut jobs = jobs_of(
        Direction::In,
        spec.index,
        spec.page_count as usize,
        spec.row,
        |i| pages[i],
        slot,
        |_| 0,
        0,
    );
    for j in &mut jobs {
        let end = first + j.pages.len() as u64;
        let selected = packets
            .iter()
            .filter(|p| {
                if p.unit.kind == 1 {
                    j.row.is_some()
                } else {
                    (first..end).contains(&p.unit.logical_index)
                }
            })
            .cloned()
            .collect();
        j.codec = Some(crate::codec_copy::Window::restore_pinned(first, selected));
        first = end;
    }
    jobs
}

/// Copier jobs for one window: pages and then the row, at most [`WINDOW_PAGES`] pages each.
#[allow(clippy::too_many_arguments)]
pub(crate) fn jobs_of(
    direction: Direction,
    window: u32,
    count: usize,
    row: bool,
    page_id: impl Fn(usize) -> PageId,
    slot: Option<StateSlotId>,
    slot_address: impl Fn(usize) -> usize,
    row_address: usize,
) -> Vec<Job> {
    let mut jobs = Vec::new();
    let mut first = 0;
    while first < count || (count == 0 && jobs.is_empty()) {
        let end = (first + WINDOW_PAGES).min(count);
        let pages = (first..end)
            .map(|i| (page_id(i), slot_address(i)))
            .collect();
        let last = end == count;
        let row = (last && row).then(|| {
            (
                slot.expect("a window with a row has a slot"),
                vec![row_address],
            )
        });
        jobs.push(Job {
            codec: None,
            replication: Default::default(),
            id: JobId(0),
            window,
            direction,
            pages,
            row,
        });
        first = end;
        if count == 0 {
            break;
        }
    }
    jobs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::rank::memory_links;
    use crate::shared::{Geometry, RankPlanes};
    use crate::testing::{SimulatedGpu, geometry};

    struct Reg;
    impl crate::Registration for Reg {
        fn device_address(&self) -> u64 {
            0
        }
    }
    struct NoopRegistrar;
    impl HostRegistrar for NoopRegistrar {
        fn register(&self, _: usize, _: usize, _: usize) -> Result<Box<dyn crate::Registration>> {
            Ok(Box::new(Reg))
        }
        fn map_split(&self, _: &[(usize, i32, usize)]) -> Result<Box<dyn crate::SplitMapping>> {
            Err("not used".into())
        }
    }

    #[test]
    fn failed_channel_send_releases_staging_slot_once() {
        let g = geometry(64, &[("kv", 4096)], 4096);
        let slice_layout = Arc::new(
            SliceLayout::new(&Geometry {
                page_tokens: 64,
                ranks: vec![
                    RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096,
                    };
                    2
                ],
                page_record_bytes: 8192,
                row_record_bytes: 8192,
            })
            .unwrap(),
        );
        let registrar = Arc::new(NoopRegistrar);
        let staging = Arc::new(Staging::new(registrar.as_ref(), 0, 2, 4096).unwrap());
        let taken = staging.take_now().unwrap();
        assert_eq!(staging.free_slots(), 1);
        let (_zero, end) = memory_links();
        let (copier, _gpu) = SimulatedGpu::shared(&[g]).unwrap();
        let wake = Arc::new(Notify::new());
        let (channel, rx) = Channel::detached(true);
        // Drop the receiver so channel.send(...) returns false.
        drop(rx);
        let mut agent = Agent {
            page_tokens: 64,
            address: PoolAddress::Unix(PathBuf::from("/dev/null")),
            ca: None,
            client_identity: None,
            auth_token: None,
            roots: net::Roots::System,
            fingerprint: [0; 16],
            layout: slice_layout,
            rank: 1,
            world: 2,
            gpu_uuid: [0; 16],
            context: 0,
            copier,
            registrar,
            startup: Arc::new(Startup::new()),
            approve: None,
            shared: None,
            wake: wake.clone(),
            stop: Arc::new(AtomicBool::new(false)),
            status: Arc::new(Mutex::new(PoolStatus::Connecting)),
            end,
            agent_nonce: [1; 16],
            bound: None,
            att: None,
            staging: Some(staging.clone()),
            net_events: net::Events::new(wake),
            dial: None,
            xfers: HashMap::new(),
            high: 0,
            jobs: HashMap::new(),
            pending: VecDeque::new(),
            next_job: 0,
            owed: Vec::new(),
            quarantined: false,
            closing: false,
            records: None,
            clear_records_cache: false,
            worker: None,
            query_worker: None,
        };
        let mut windows = BTreeMap::new();
        windows.insert(
            0,
            Win {
                jobs_left: 0,
                spec: wire::WindowSpec {
                    index: 0,
                    region: wire::Region::Staging as i32,
                    offset: staging.offset(taken),
                    length: 4096,
                    record: 0,
                    first_page: 0,
                    page_count: 1,
                    row: false,
                    packed: None,
                },
                slot: Some(taken),
                persisted: None,
                copier_wait: crate::copier::CopierWaitTracker::default(),
            },
        );
        agent.xfers.insert(
            1,
            Xfer {
                host: false,
                records: Vec::new(),
                chain_first: 0,
                out: true,
                kind: wire::rank_fence::Kind::Export as i32,
                fence_id: 1,
                coverage: Coverage::new(Vec::new()),
                pages: Vec::new(),
                slot: None,
                shared: false,
                channel: Some(channel),
                channel_open: false,
                ended: false,
                windows,
                jobs_outstanding: 0,
                failed: None,
                cancelled: false,
                page_bytes: 4096,
                row_bytes: 4096,
                copier_wait: crate::copier::CopierWaitTracker::default(),
            },
        );

        agent.window_drained(1, 0);
        assert_eq!(
            staging.free_slots(),
            2,
            "failed channel send must release the staging slot immediately"
        );
        assert!(
            !agent.xfers[&1].windows.contains_key(&0),
            "failed channel send must forget the window so drive() does not double-release the slot"
        );

        agent.drive(1);
        assert!(!agent.xfers.contains_key(&1));
        assert_eq!(
            staging.free_slots(),
            2,
            "drive() must not double-release a slot already released on failed send"
        );
    }

    #[test]
    fn outbound_cancelled_and_failed_transfers_report_zero_excluded_wait() {
        let g = geometry(64, &[("kv", 4096)], 4096);
        let slice_layout = Arc::new(
            SliceLayout::new(&Geometry {
                page_tokens: 64,
                ranks: vec![
                    RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096,
                    };
                    2
                ],
                page_record_bytes: 8192,
                row_record_bytes: 8192,
            })
            .unwrap(),
        );
        let (mut peer_end, end) = memory_links();
        let (copier, _gpu) = SimulatedGpu::shared(&[g]).unwrap();
        let registrar: Arc<dyn HostRegistrar + Send + Sync> = Arc::new(NoopRegistrar);
        let wake = Arc::new(Notify::new());
        let mut agent = Agent {
            page_tokens: 16,
            address: PoolAddress::Unix(PathBuf::from("/tmp/unused.sock")),
            ca: None,
            client_identity: None,
            auth_token: None,
            roots: net::Roots::System,
            fingerprint: [0; 16],
            layout: slice_layout,
            rank: 1,
            world: 2,
            gpu_uuid: [0; 16],
            context: 0,
            copier,
            registrar,
            startup: Arc::new(Startup::new()),
            approve: None,
            shared: None,
            wake: wake.clone(),
            stop: Arc::new(AtomicBool::new(false)),
            status: Arc::new(Mutex::new(PoolStatus::Connecting)),
            end,
            agent_nonce: [1; 16],
            bound: None,
            att: None,
            staging: None,
            net_events: net::Events::new(wake),
            dial: None,
            xfers: HashMap::new(),
            high: 0,
            jobs: HashMap::new(),
            pending: VecDeque::new(),
            next_job: 0,
            owed: Vec::new(),
            quarantined: false,
            closing: false,
            records: None,
            clear_records_cache: false,
            worker: None,
            query_worker: None,
        };

        let make_wait = || {
            let mut tracker = crate::copier::CopierWaitTracker::default();
            tracker.on_submit();
            std::thread::sleep(Duration::from_millis(15));
            tracker.on_reply(true, Some(Duration::from_millis(1)));
            assert!(tracker.excluded_wait() >= Duration::from_millis(5));
            tracker
        };
        for (xfer, out, failed, cancelled) in [
            (1, true, None, false),
            (2, false, Some("copy failed".to_string()), false),
            (3, false, None, true),
        ] {
            agent.xfers.insert(
                xfer,
                Xfer {
                    host: false,
                    records: Vec::new(),
                    chain_first: 0,
                    out,
                    kind: wire::rank_fence::Kind::Claim as i32,
                    fence_id: xfer,
                    coverage: Coverage::new(Vec::new()),
                    pages: Vec::new(),
                    slot: None,
                    shared: true,
                    channel: None,
                    channel_open: false,
                    ended: true,
                    windows: BTreeMap::new(),
                    jobs_outstanding: 0,
                    failed,
                    cancelled,
                    page_bytes: 4096,
                    row_bytes: 4096,
                    copier_wait: make_wait(),
                },
            );
            agent.drive(xfer);
        }

        let mut got = Vec::new();
        for _ in 0..200 {
            peer_end.poll_rank(&mut got);
            if got.len() >= 3 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(got.len(), 3);
        for item in got {
            match item {
                Incoming::Message(Msg::Done { excluded_wait, .. }) => {
                    assert_eq!(excluded_wait, Duration::ZERO);
                }
                other => panic!("unexpected {other:?}"),
            }
        }
    }

    #[test]
    fn pending_queue_backpressure_counts_as_excluded_wait_on_agent() {
        struct BackpressuredCopier {
            layout: crate::Layout,
            reject: bool,
            in_flight: Vec<Job>,
            active_elapsed: Duration,
        }
        impl crate::copier::PageCopier for BackpressuredCopier {
            fn layout(&self) -> &crate::Layout {
                &self.layout
            }
            fn submit(&mut self, job: Job) -> crate::Result<()> {
                if self.reject {
                    return Err("copier queue full".into());
                }
                self.in_flight.push(job);
                Ok(())
            }
            fn poll(&mut self, out: &mut Vec<crate::copier::Reply>) {
                if self.reject {
                    return;
                }
                for job in self.in_flight.drain(..) {
                    out.push(crate::copier::Reply {
                        id: job.id,
                        window: job.window,
                        direction: job.direction,
                        result: Ok(()),
                        bytes: 4096,
                        elapsed: self.active_elapsed,
                        active_elapsed: Some(self.active_elapsed),
                    });
                }
            }
            fn in_flight(&self) -> usize {
                self.in_flight.len()
            }
            fn close(&mut self) -> crate::Result<()> {
                Ok(())
            }
        }

        let g = geometry(64, &[("kv", 4096)], 4096);
        let layout = crate::Layout::new(&[g]).unwrap();
        let slice_layout = Arc::new(
            SliceLayout::new(&Geometry {
                page_tokens: 64,
                ranks: vec![
                    RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096,
                    };
                    2
                ],
                page_record_bytes: 8192,
                row_record_bytes: 8192,
            })
            .unwrap(),
        );
        let raw_copier = Arc::new(Mutex::new(BackpressuredCopier {
            layout,
            reject: false,
            in_flight: Vec::new(),
            active_elapsed: Duration::from_millis(1),
        }));
        let copier: crate::SharedCopier = raw_copier.clone();
        let (mut peer_end, end) = memory_links();
        let wake = Arc::new(Notify::new());
        let mut agent = Agent {
            page_tokens: 64,
            address: PoolAddress::Unix(PathBuf::from("/dev/null")),
            ca: None,
            client_identity: None,
            auth_token: None,
            roots: net::Roots::System,
            fingerprint: [0; 16],
            layout: slice_layout,
            rank: 1,
            world: 2,
            gpu_uuid: [0; 16],
            context: 0,
            copier,
            registrar: Arc::new(NoopRegistrar),
            startup: Arc::new(Startup::new()),
            approve: None,
            shared: None,
            wake: wake.clone(),
            stop: Arc::new(AtomicBool::new(false)),
            status: Arc::new(Mutex::new(PoolStatus::Connecting)),
            end,
            agent_nonce: [1; 16],
            bound: None,
            att: None,
            staging: None,
            net_events: net::Events::new(wake),
            dial: None,
            xfers: HashMap::new(),
            high: 0,
            jobs: HashMap::new(),
            pending: VecDeque::new(),
            next_job: 0,
            owed: Vec::new(),
            quarantined: false,
            closing: false,
            records: None,
            clear_records_cache: false,
            worker: None,
            query_worker: None,
        };

        let mut coverage = Coverage::new(vec![crate::pool::engine::requester::ExpectedRecord {
            key: crate::PrefixKey {
                consumed_tokens: 128,
                digest: [1; 16],
            },
            first_page: 0,
            pages: 2,
            row: false,
        }]);
        let mut windows = BTreeMap::new();
        for idx in 0..2u32 {
            let spec = wire::WindowSpec {
                index: idx,
                region: 0,
                record: 0,
                first_page: idx,
                page_count: 1,
                row: false,
                offset: idx as u64 * 4096,
                length: 4096,
                packed: None,
            };
            coverage.accept(&spec, 4096, 4096).unwrap();
            windows.insert(
                idx,
                Win {
                    jobs_left: 0,
                    spec,
                    slot: None,
                    persisted: None,
                    copier_wait: crate::copier::CopierWaitTracker::default(),
                },
            );
        }
        agent.xfers.insert(
            1,
            Xfer {
                host: false,
                records: Vec::new(),
                chain_first: 0,
                out: false,
                kind: wire::rank_fence::Kind::Claim as i32,
                fence_id: 1,
                coverage,
                pages: vec![PageId(0), PageId(1)],
                slot: None,
                shared: true,
                channel: None,
                channel_open: false,
                ended: true,
                windows,
                jobs_outstanding: 0,
                failed: None,
                cancelled: false,
                page_bytes: 4096,
                row_bytes: 4096,
                copier_wait: crate::copier::CopierWaitTracker::default(),
            },
        );
        let mk_job = |window: u32, page: u32| Job {
            id: JobId(0),
            window,
            codec: None,
            direction: Direction::In,
            replication: crate::record::Replication::default(),
            pages: vec![(PageId(page), 0x1000)],
            row: None,
        };
        // Window 0 enters the copier; then the copier saturates so window 1 waits in
        // `agent.pending`.
        agent.queue(1, 0, vec![mk_job(0, 0)]);
        agent.submit_pending();
        raw_copier.lock().unwrap().reject = true;
        agent.queue(1, 1, vec![mk_job(1, 1)]);
        agent.submit_pending();
        assert_eq!(
            agent.pending.len(),
            1,
            "window 1 must wait in agent.pending"
        );

        // Hold backpressure for 50 ms, then release and drain both windows.
        std::thread::sleep(Duration::from_millis(50));
        raw_copier.lock().unwrap().reject = false;
        agent.poll_copier();
        agent.submit_pending();
        agent.poll_copier();
        agent.drive(1);

        let mut got = Vec::new();
        for _ in 0..200 {
            peer_end.poll_rank(&mut got);
            if got.len() >= 3 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(got.len(), 3);
        let mut win1_wait = None;
        let mut done_wait = None;
        for item in got {
            match item {
                Incoming::Message(Msg::WindowDone {
                    index: 1,
                    ok: true,
                    excluded_wait,
                    ..
                }) => win1_wait = Some(excluded_wait),
                Incoming::Message(Msg::Done {
                    ok: true,
                    excluded_wait,
                    ..
                }) => done_wait = Some(excluded_wait),
                _ => {}
            }
        }
        assert!(
            win1_wait.is_some_and(|w| w >= Duration::from_millis(30)),
            "window 1 queued in agent.pending must report backpressure wait, got {win1_wait:?}"
        );
        assert!(
            done_wait.is_some_and(|w| w >= Duration::from_millis(30)),
            "claim Done must include backpressure wait, got {done_wait:?}"
        );
    }


    #[test]
    fn agent_packed_query_and_shared_and_channel_outbound_windows_serve_v4_slices() {
        use super::super::{DeferredRecords, shm::Region};
        use crate::{
            record::{self, Header},
            shared::{
                packed::{self, crc32},
                wire::{
                    PackedOffer, PackedUnit,
                    packed_unit::{Kind, Representation},
                },
            },
        };

        let dir = std::env::temp_dir().join(format!(
            "selene-agent-packed-out-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let g = geometry(64, &[("kv", 4096)], 4096);
        let fp1 = crate::geometry::shard_fingerprint(&g, 1, 2);
        let k = PrefixKey {
            consumed_tokens: 64,
            digest: [0x55; 16],
        };
        let r1_p0 = b"agent-rank1-page0-packed";
        let r1_row = b"agent-rank1-row-packed!";
        let r0_p0 = b"r0-p0-bytes";
        let r0_row = b"r0-row";
        let mk = |kind: Kind, rank: u32, data: &[u8]| PackedUnit {
            kind: kind as i32,
            logical_index: 0,
            stored_rank: rank,
            representation: Representation::Packet as i32,
            profile: vec![0x33; 32],
            original_length: 4096,
            stored_length: data.len() as u64,
            replicas: Vec::new(),
            stored_crc: crc32(data),
            original_crc: 12,
            raw_xxh3: 0,
        };
        let local_offer = PackedOffer {
            first_page: 0,
            units: vec![mk(Kind::Page, 0, r1_p0), mk(Kind::Row, 0, r1_row)],
        };
        let h1 = Header::new(
            std::slice::from_ref(&g),
            [1; 32],
            fp1,
            k,
            None,
            [4; 16],
            1,
            std::time::SystemTime::now(),
        )
        .unwrap()
        .with_packed(local_offer)
        .unwrap();
        let mut fbytes = h1.packed_metadata().unwrap();
        fbytes.extend_from_slice(r1_p0);
        fbytes.extend_from_slice(r1_row);
        std::fs::write(dir.join(record::file_name(&k)), fbytes).unwrap();

        let records = DeferredRecords::default();
        records
            .bind(
                dir.clone(),
                [1; 32],
                fp1,
                vec![g.clone()],
                crate::testing::directory_lock(&dir).unwrap(),
            )
            .unwrap();

        let world_offer = PackedOffer {
            first_page: 0,
            units: vec![
                mk(Kind::Page, 0, r0_p0),
                mk(Kind::Page, 1, r1_p0),
                mk(Kind::Row, 0, r0_row),
                mk(Kind::Row, 1, r1_row),
            ],
        };
        let slice_layout = Arc::new(
            SliceLayout::new(&Geometry {
                page_tokens: 64,
                ranks: vec![
                    RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096,
                    };
                    2
                ],
                page_record_bytes: 8192,
                row_record_bytes: 8192,
            })
            .unwrap(),
        );
        let registrar = Arc::new(NoopRegistrar);
        let staging = Arc::new(Staging::new(registrar.as_ref(), 0, 2, 4096).unwrap());
        let regions = Arc::new(Regions {
            arena: Region::heap(1 << 20),
            staging: Region::heap(1 << 20),
        });
        let (mut zero, end) = memory_links();
        let (copier, _gpu) = SimulatedGpu::shared(&[g]).unwrap();
        let wake = Arc::new(Notify::new());
        let (att_tx, _att_rx) = mpsc::channel(8);
        let mut agent = Agent {
            page_tokens: 64,
            address: PoolAddress::Unix(PathBuf::from("/dev/null")),
            ca: None,
            client_identity: None,
            auth_token: None,
            roots: net::Roots::System,
            fingerprint: [0; 16],
            layout: slice_layout,
            rank: 1,
            world: 2,
            gpu_uuid: [0; 16],
            context: 0,
            copier,
            registrar,
            startup: Arc::new(Startup::new()),
            approve: None,
            shared: Some((wire::SharedMemory::default(), regions.clone())),
            wake: wake.clone(),
            stop: Arc::new(AtomicBool::new(false)),
            status: Arc::new(Mutex::new(PoolStatus::Ready)),
            end,
            agent_nonce: [1; 16],
            bound: None,
            att: Some(Att {
                incarnation: 1,
                generation: 1,
                mode: wire::RankMode::RankShared,
                regions: Some(regions.clone()),
                tx: att_tx,
            }),
            staging: Some(staging.clone()),
            net_events: net::Events::new(wake),
            dial: None,
            xfers: HashMap::new(),
            high: 0,
            jobs: HashMap::new(),
            pending: VecDeque::new(),
            next_job: 0,
            owed: Vec::new(),
            quarantined: false,
            closing: false,
            records: Some(Arc::new(Mutex::new(Box::new(records)))),
            clear_records_cache: false,
            worker: None,
            query_worker: None,
        };

        // 1. PackedQuery -> QueryWorker -> PackedReply
        agent.on_packed_query(
            9,
            vec![wire::Record {
                packed: None,
                key: Some(codec::key_to(k)),
                first_page: 0,
                pages: 1,
                row: true,
            }],
        );
        let mut reply = None;
        for _ in 0..100 {
            agent.events();
            let mut got = Vec::new();
            zero.poll_rank(&mut got);
            for item in got {
                if let Incoming::Message(Msg::PackedReply {
                    query: 9,
                    ok,
                    entries,
                    ..
                }) = item
                {
                    reply = Some((ok, entries));
                }
            }
            if reply.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let (ok, entries) = reply.expect("expected PackedReply");
        assert!(ok);
        assert_eq!(entries.len(), 1);
        assert!(entries[0].0);
        assert_eq!(entries[0].1.as_ref().unwrap().units.len(), 2);

        // 2. Shared-memory outbound packed Put: rank 0 pre-fills its own units, agent scatters rank 1.
        let win_len: u64 = world_offer.units.iter().map(|u| u.stored_length).sum();
        let manifest = wire::PackedWindow {
            units: world_offer.units.clone(),
        };
        let r0_combined = [r0_p0.as_slice(), r0_row].concat();
        let base_ptr = regions.staging.address(0, win_len).unwrap() as *mut u8;
        unsafe {
            packed::scatter_leg_disjoint(&manifest, 0, base_ptr, win_len as usize, &r0_combined)
                .unwrap();
        }
        agent.on_open(rank::Open {
            xfer: 1,
            manager_incarnation: 1,
            generation: 1,
            out: true,
            kind: wire::rank_fence::Kind::Put as i32,
            fence_id: 10,
            records: vec![wire::Record {
                packed: Some(world_offer.clone()),
                key: Some(codec::key_to(k)),
                first_page: 0,
                pages: 1,
                row: true,
            }],
            pages: Vec::new(),
            has_slot: false,
            slot: 0,
            channel: None,
            page_bytes: 8192,
            row_bytes: 8192,
            host: true,
            chain_first: 0,
        });
        agent.on_window(rank::Window {
            xfer: 1,
            spec: Some(wire::WindowSpec {
                packed: Some(manifest.clone()),
                index: 0,
                region: wire::Region::Staging as i32,
                offset: 0,
                length: win_len,
                record: 0,
                first_page: 0,
                page_count: 1,
                row: true,
            }),
            sums: None,
        });
        let mut window_done = None;
        for _ in 0..100 {
            agent.events();
            let mut got = Vec::new();
            zero.poll_rank(&mut got);
            for item in got {
                if let Incoming::Message(Msg::WindowDone {
                    xfer: 1,
                    index: 0,
                    ok,
                    sums,
                    ..
                }) = item
                {
                    window_done = Some((ok, sums));
                }
            }
            if window_done.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let (wd_ok, wd_sums) = window_done.expect("expected WindowDone");
        assert!(wd_ok);
        let wd_sums = wd_sums.expect("sums present");
        assert!(wd_sums.pages.is_empty() && wd_sums.row.is_none());
        let assembled = regions.staging.bytes(0, win_len).unwrap();
        packed::verify_units(&world_offer.units, assembled)
            .expect("agent scattered rank 1 packed units alongside rank 0");

        // 3. Data-channel outbound packed grant fills staging slot and sends empty raw sums.
        let (channel, mut ch_rx) = Channel::detached(true);
        let mut ch_cov = Coverage::new(vec![ExpectedRecord {
            key: k,
            first_page: 0,
            pages: 1,
            row: true,
        }]);
        ch_cov.channel_rank = Some(1);
        ch_cov.outbound = true;
        ch_cov
            .select_packed_outbound(
                &[wire::Record {
                    packed: Some(world_offer.clone()),
                    key: Some(codec::key_to(k)),
                    first_page: 0,
                    pages: 1,
                    row: true,
                }],
                64,
                || {
                    vec![
                        crate::record::RankSizes {
                            planes: vec![4096],
                            row_bytes: 4096,
                        };
                        2
                    ]
                },
            )
            .unwrap();
        agent.xfers.insert(
            2,
            Xfer {
                host: true,
                records: vec![wire::Record {
                    packed: Some(world_offer),
                    key: Some(codec::key_to(k)),
                    first_page: 0,
                    pages: 1,
                    row: true,
                }],
                chain_first: 0,
                out: true,
                kind: wire::rank_fence::Kind::Put as i32,
                fence_id: 11,
                coverage: ch_cov,
                pages: Vec::new(),
                slot: None,
                shared: false,
                channel: Some(channel),
                channel_open: true,
                ended: false,
                windows: BTreeMap::new(),
                jobs_outstanding: 0,
                failed: None,
                cancelled: false,
                page_bytes: 8192,
                row_bytes: 8192,
                copier_wait: crate::copier::CopierWaitTracker::default(),
            },
        );
        let slot = staging.take_now().unwrap();
        let r1_len = (r1_p0.len() + r1_row.len()) as u64;
        agent.on_net_grant(
            2,
            super::super::frame::Shape {
                index: 0,
                record: 0,
                first_page: 0,
                page_count: 1,
                row: true,
                length: r1_len,
            },
            slot,
        );
        let mut ch_filled = None;
        for _ in 0..100 {
            agent.events();
            if let Ok(filled) = ch_rx.as_mut().unwrap().try_recv() {
                ch_filled = Some(filled);
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let ch_filled = ch_filled.expect("expected channel net::Filled");
        assert!(ch_filled.page_xxh3.is_empty());
        assert!(ch_filled.row_xxh3.is_none());
        assert_eq!(ch_filled.length, r1_len);
        let slot_bytes = staging
            .region()
            .bytes(staging.offset(slot), r1_len)
            .unwrap();
        assert_eq!(slot_bytes, [r1_p0.as_slice(), r1_row].concat().as_slice());

        if let Some(w) = &mut agent.query_worker {
            w.join();
        }
        if let Some(w) = &mut agent.worker {
            w.join();
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn agent_row_only_packed_grant_uses_record_end_not_page_zero() {
        use super::super::{DeferredRecords, shm::Region};
        use crate::{
            record::{self, Header},
            shared::packed::{self, crc32},
            shared::wire::{
                PackedOffer, PackedUnit,
                packed_unit::{Kind, Representation},
            },
        };

        let dir = std::env::temp_dir().join(format!(
            "selene-agent-row-only-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let single_geo = vec![geometry(64, &[("kv", 4096)], 4096)];
        let fp1 = crate::geometry::shard_fingerprint(&single_geo[0], 1, 2);
        let k = PrefixKey {
            consumed_tokens: 128,
            digest: [0x61; 16],
        };
        let p0 = b"r1-page0-pkt";
        let p1 = b"r1-page1-pkt";
        let row = b"r1-row-only-pkt";
        let r1_offer = PackedOffer {
            first_page: 0,
            units: vec![
                PackedUnit {
                    kind: Kind::Page as i32,
                    logical_index: 0,
                    stored_rank: 0,
                    representation: Representation::Packet as i32,
                    profile: vec![0x88; 32],
                    original_length: 4096,
                    stored_length: p0.len() as u64,
                    replicas: Vec::new(),
                    stored_crc: crc32(p0),
                    original_crc: 1,
                    raw_xxh3: 0,
                },
                PackedUnit {
                    kind: Kind::Page as i32,
                    logical_index: 1,
                    stored_rank: 0,
                    representation: Representation::Packet as i32,
                    profile: vec![0x88; 32],
                    original_length: 4096,
                    stored_length: p1.len() as u64,
                    replicas: Vec::new(),
                    stored_crc: crc32(p1),
                    original_crc: 2,
                    raw_xxh3: 0,
                },
                PackedUnit {
                    kind: Kind::Row as i32,
                    logical_index: 0,
                    stored_rank: 0,
                    representation: Representation::Packet as i32,
                    profile: vec![0x88; 32],
                    original_length: 4096,
                    stored_length: row.len() as u64,
                    replicas: Vec::new(),
                    stored_crc: crc32(row),
                    original_crc: 3,
                    raw_xxh3: 0,
                },
            ],
        };
        let header = Header::new(
            &single_geo,
            [1; 32],
            fp1,
            k,
            None,
            [4; 16],
            2,
            std::time::SystemTime::now(),
        )
        .unwrap()
        .with_packed(r1_offer)
        .unwrap();
        let mut bytes = header.packed_metadata().unwrap();
        bytes.extend_from_slice(p0);
        bytes.extend_from_slice(p1);
        bytes.extend_from_slice(row);
        std::fs::write(dir.join(record::file_name(&k)), bytes).unwrap();

        let world_offer = PackedOffer {
            first_page: 0,
            units: vec![
                PackedUnit {
                    kind: Kind::Page as i32,
                    logical_index: 0,
                    stored_rank: 0,
                    representation: Representation::Packet as i32,
                    profile: vec![0x88; 32],
                    original_length: 4096,
                    stored_length: 4,
                    replicas: Vec::new(),
                    stored_crc: crc32(b"r0p0"),
                    original_crc: 10,
                    raw_xxh3: 0,
                },
                PackedUnit {
                    kind: Kind::Page as i32,
                    logical_index: 0,
                    stored_rank: 1,
                    representation: Representation::Packet as i32,
                    profile: vec![0x88; 32],
                    original_length: 4096,
                    stored_length: p0.len() as u64,
                    replicas: Vec::new(),
                    stored_crc: crc32(p0),
                    original_crc: 1,
                    raw_xxh3: 0,
                },
                PackedUnit {
                    kind: Kind::Page as i32,
                    logical_index: 1,
                    stored_rank: 0,
                    representation: Representation::Packet as i32,
                    profile: vec![0x88; 32],
                    original_length: 4096,
                    stored_length: 4,
                    replicas: Vec::new(),
                    stored_crc: crc32(b"r0p1"),
                    original_crc: 11,
                    raw_xxh3: 0,
                },
                PackedUnit {
                    kind: Kind::Page as i32,
                    logical_index: 1,
                    stored_rank: 1,
                    representation: Representation::Packet as i32,
                    profile: vec![0x88; 32],
                    original_length: 4096,
                    stored_length: p1.len() as u64,
                    replicas: Vec::new(),
                    stored_crc: crc32(p1),
                    original_crc: 2,
                    raw_xxh3: 0,
                },
                PackedUnit {
                    kind: Kind::Row as i32,
                    logical_index: 0,
                    stored_rank: 0,
                    representation: Representation::Packet as i32,
                    profile: vec![0x88; 32],
                    original_length: 4096,
                    stored_length: 5,
                    replicas: Vec::new(),
                    stored_crc: crc32(b"r0row"),
                    original_crc: 12,
                    raw_xxh3: 0,
                },
                PackedUnit {
                    kind: Kind::Row as i32,
                    logical_index: 0,
                    stored_rank: 1,
                    representation: Representation::Packet as i32,
                    profile: vec![0x88; 32],
                    original_length: 4096,
                    stored_length: row.len() as u64,
                    replicas: Vec::new(),
                    stored_crc: crc32(row),
                    original_crc: 3,
                    raw_xxh3: 0,
                },
            ],
        };

        let records = DeferredRecords::default();
        records
            .bind(
                dir.clone(),
                [1; 32],
                fp1,
                single_geo.clone(),
                crate::testing::directory_lock(&dir).unwrap(),
            )
            .unwrap();
        let slice_layout = Arc::new(
            SliceLayout::new(&Geometry {
                page_tokens: 64,
                ranks: vec![
                    RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096,
                    };
                    2
                ],
                page_record_bytes: 8192,
                row_record_bytes: 8192,
            })
            .unwrap(),
        );
        let registrar = Arc::new(NoopRegistrar);
        let staging = Arc::new(Staging::new(registrar.as_ref(), 0, 2, 4096).unwrap());
        let regions = Arc::new(Regions {
            arena: Region::heap(1 << 20),
            staging: Region::heap(1 << 20),
        });
        let (mut zero, end) = memory_links();
        let (copier, _gpu) = SimulatedGpu::shared(&single_geo).unwrap();
        let wake = Arc::new(Notify::new());
        let (att_tx, _att_rx) = mpsc::channel(8);
        let mut agent = Agent {
            page_tokens: 64,
            address: PoolAddress::Unix(PathBuf::from("/dev/null")),
            ca: None,
            client_identity: None,
            auth_token: None,
            roots: net::Roots::System,
            fingerprint: [0; 16],
            layout: slice_layout,
            rank: 1,
            world: 2,
            gpu_uuid: [0; 16],
            context: 0,
            copier,
            registrar,
            startup: Arc::new(Startup::new()),
            approve: None,
            shared: Some((wire::SharedMemory::default(), regions.clone())),
            wake: wake.clone(),
            stop: Arc::new(AtomicBool::new(false)),
            status: Arc::new(Mutex::new(PoolStatus::Ready)),
            end,
            agent_nonce: [1; 16],
            bound: None,
            att: Some(Att {
                incarnation: 1,
                generation: 1,
                mode: wire::RankMode::RankShared,
                regions: Some(regions.clone()),
                tx: att_tx,
            }),
            staging: Some(staging),
            net_events: net::Events::new(wake),
            dial: None,
            xfers: HashMap::new(),
            high: 0,
            jobs: HashMap::new(),
            pending: VecDeque::new(),
            next_job: 0,
            owed: Vec::new(),
            quarantined: false,
            closing: false,
            records: Some(Arc::new(Mutex::new(Box::new(records)))),
            clear_records_cache: false,
            worker: None,
            query_worker: None,
        };

        // Test both Put (fill_packed) and Export (read_packed) split into a pages window
        // (window 0) followed by a row-only window (window 1: page_count=0, row=true, first_page=0).
        for (xfer_id, kind) in [
            (10u64, wire::rank_fence::Kind::Put as i32),
            (11u64, wire::rank_fence::Kind::Export as i32),
        ] {
            agent.on_open(rank::Open {
                xfer: xfer_id,
                manager_incarnation: 1,
                generation: 1,
                out: true,
                kind,
                fence_id: xfer_id,
                records: vec![wire::Record {
                    packed: Some(world_offer.clone()),
                    key: Some(codec::key_to(k)),
                    first_page: 0,
                    pages: 2,
                    row: true,
                }],
                pages: Vec::new(),
                has_slot: false,
                slot: 0,
                channel: None,
                page_bytes: 8192,
                row_bytes: 8192,
                host: true,
                chain_first: 0,
            });

            // Window 0: pages 0..2 only (row = false).
            let page_units = world_offer.units[..4].to_vec();
            let page_len: u64 = page_units.iter().map(|u| u.stored_length).sum();
            let page_manifest = wire::PackedWindow { units: page_units };
            let r0_pages = [b"r0p0".as_slice(), b"r0p1".as_slice()].concat();
            unsafe {
                packed::scatter_leg_disjoint(
                    &page_manifest,
                    0,
                    regions.staging.address(0, page_len).unwrap() as *mut u8,
                    page_len as usize,
                    &r0_pages,
                )
                .unwrap();
            }
            agent.on_window(rank::Window {
                xfer: xfer_id,
                spec: Some(wire::WindowSpec {
                    packed: Some(page_manifest.clone()),
                    index: 0,
                    region: wire::Region::Staging as i32,
                    offset: 0,
                    length: page_len,
                    record: 0,
                    first_page: 0,
                    page_count: 2,
                    row: false,
                }),
                sums: None,
            });

            // Window 1: row-only grant with first_page == 0 (matching manager planner wire format).
            let row_units = world_offer.units[4..].to_vec();
            let row_len: u64 = row_units.iter().map(|u| u.stored_length).sum();
            let row_manifest = wire::PackedWindow { units: row_units };
            let row_off = 4096u64;
            unsafe {
                packed::scatter_leg_disjoint(
                    &row_manifest,
                    0,
                    regions.staging.address(row_off, row_len).unwrap() as *mut u8,
                    row_len as usize,
                    b"r0row",
                )
                .unwrap();
            }
            agent.on_window(rank::Window {
                xfer: xfer_id,
                spec: Some(wire::WindowSpec {
                    packed: Some(row_manifest.clone()),
                    index: 1,
                    region: wire::Region::Staging as i32,
                    offset: row_off,
                    length: row_len,
                    record: 0,
                    first_page: 0,
                    page_count: 0,
                    row: true,
                }),
                sums: None,
            });

            let mut done = [false; 2];
            for _ in 0..100 {
                agent.events();
                let mut got = Vec::new();
                zero.poll_rank(&mut got);
                for item in got {
                    if let Incoming::Message(Msg::WindowDone {
                        xfer,
                        index,
                        ok,
                        ..
                    }) = item
                        && xfer == xfer_id
                    {
                        assert!(ok, "xfer {xfer_id} window {index} must succeed");
                        done[index as usize] = true;
                    }
                }
                if done == [true, true] {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(done, [true, true], "both page and row-only windows must complete");
            packed::verify_units(
                &page_manifest.units,
                regions.staging.bytes(0, page_len).unwrap(),
            )
            .unwrap();
            packed::verify_units(
                &row_manifest.units,
                regions.staging.bytes(row_off, row_len).unwrap(),
            )
            .unwrap();
        }

        if let Some(w) = &mut agent.query_worker {
            w.join();
        }
        if let Some(w) = &mut agent.worker {
            w.join();
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn minimal_test_agent(end: crate::shard::Link) -> Agent {
        let g = geometry(64, &[("kv", 4096)], 4096);
        let slice_layout = Arc::new(
            SliceLayout::new(&Geometry {
                page_tokens: 64,
                ranks: vec![
                    RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096,
                    };
                    2
                ],
                page_record_bytes: 8192,
                row_record_bytes: 8192,
            })
            .unwrap(),
        );
        let registrar = Arc::new(NoopRegistrar);
        let (copier, _gpu) = SimulatedGpu::shared(&[g]).unwrap();
        let wake = Arc::new(Notify::new());
        Agent {
            worker: None,
            query_worker: None,
            page_tokens: 64,
            address: PoolAddress::Unix(PathBuf::from("/dev/null")),
            ca: None,
            client_identity: None,
            auth_token: None,
            roots: net::Roots::System,
            fingerprint: [0; 16],
            layout: slice_layout,
            rank: 1,
            world: 2,
            gpu_uuid: [0; 16],
            context: 0,
            copier,
            registrar,
            startup: Arc::new(Startup::new()),
            approve: None,
            shared: None,
            wake: wake.clone(),
            stop: Arc::new(AtomicBool::new(false)),
            status: Arc::new(Mutex::new(PoolStatus::Connecting)),
            end,
            agent_nonce: [1; 16],
            bound: None,
            att: None,
            staging: None,
            net_events: net::Events::new(wake),
            dial: None,
            xfers: HashMap::new(),
            high: 0,
            jobs: HashMap::new(),
            pending: VecDeque::new(),
            next_job: 0,
            owed: Vec::new(),
            quarantined: false,
            closing: false,
            records: None,
            clear_records_cache: false,
        }
    }

    fn wait_incoming_n(link: &mut crate::shard::Link, expected: usize) -> Vec<Incoming> {
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut got = Vec::new();
        while got.len() < expected && Instant::now() < deadline {
            link.poll_rank(&mut got);
            if got.len() < expected {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        assert_eq!(
            got.len(),
            expected,
            "expected {expected} rank link event(s)"
        );
        got
    }

    fn wait_incoming(link: &mut crate::shard::Link) -> Incoming {
        wait_incoming_n(link, 1).into_iter().next().unwrap()
    }

    #[test]
    fn oversized_packed_reply_falls_back_to_compact_error_on_live_link() {
        let (mut zero, end) = memory_links();
        let mut agent = minimal_test_agent(end);

        // Each offer is a production-valid PackedOffer within MAX_UNITS (16,384) and
        // MAX_DIRECTORY (2 MiB), while the combined 12-record reply exceeds MAX_RANK_PAYLOAD.
        let tail = 16_000u32;
        let single_offer = wire::PackedOffer {
            first_page: 0,
            units: (0..u64::from(tail))
                .map(|page| wire::PackedUnit {
                    kind: wire::packed_unit::Kind::Page as i32,
                    logical_index: page,
                    stored_rank: 0,
                    representation: wire::packed_unit::Representation::Packet as i32,
                    profile: vec![1u8; 32],
                    original_length: 4096,
                    stored_length: 2048,
                    replicas: Vec::new(),
                    stored_crc: 1,
                    original_crc: 2,
                    raw_xxh3: 0,
                })
                .collect(),
        };
        let rank_sizes = [crate::record::RankSizes {
            planes: vec![4096],
            row_bytes: 4096,
        }];
        crate::shared::packed::Layout::new(single_offer.clone(), &rank_sizes, 0, tail)
            .expect("each individual PackedOffer must satisfy packed::Layout::new");
        let offer_len = prost::Message::encoded_len(&single_offer);
        assert!(
            offer_len <= crate::shared::packed::MAX_DIRECTORY,
            "each individual PackedOffer should stay within MAX_DIRECTORY"
        );
        assert!(
            offer_len * 12 > rank::MAX_RANK_PAYLOAD,
            "combined 12-record reply should exceed MAX_RANK_PAYLOAD"
        );
        let oversized_entries = vec![(true, Some(single_offer)); 12];
        agent.send_packed_reply(42, Ok(oversized_entries));
        assert!(
            !agent.end.failed(),
            "oversized packed reply should fall back to compact error without breaking the link"
        );
        assert!(matches!(
            wait_incoming(&mut zero),
            Incoming::Message(Msg::PackedReply {
                query: 42,
                ok: false,
                ref error,
                ref entries,
            }) if error == "packed reply exceeds rank link frame limit" && entries.is_empty()
        ));

        // Link stays healthy for subsequent replies.
        agent.send_packed_reply(43, Ok(Vec::new()));
        assert!(matches!(
            wait_incoming(&mut zero),
            Incoming::Message(Msg::PackedReply {
                query: 43,
                ok: true,
                ref error,
                ref entries,
            }) if error.is_empty() && entries.is_empty()
        ));

        // Ordinary error replies still deliver over the link.
        agent.send_packed_reply(44, Err(Error::new("record read failed")));
        assert!(matches!(
            wait_incoming(&mut zero),
            Incoming::Message(Msg::PackedReply {
                query: 44,
                ok: false,
                ref error,
                ref entries,
            }) if error == "record read failed" && entries.is_empty()
        ));

        // Oversized error replies fail the link instead of dropping silently.
        agent.send_packed_reply(45, Err(Error::new("e".repeat(rank::MAX_RANK_PAYLOAD + 1))));
        assert!(agent.end.failed());
        assert!(matches!(wait_incoming(&mut zero), Incoming::Closed(_)));
    }

    #[test]
    fn oversized_non_packed_rank_frame_fails_link_instead_of_dropping() {
        let (mut zero, end) = memory_links();
        let mut agent = minimal_test_agent(end);

        agent.send_rank_or_fail(Msg::Done {
            xfer: 7,
            ok: false,
            error: "x".repeat(rank::MAX_RANK_PAYLOAD + 1),
            quarantined: false,
            excluded_wait: Duration::ZERO,
        });
        assert!(agent.end.failed());
        assert!(matches!(wait_incoming(&mut zero), Incoming::Closed(_)));

        // Already-failed links preserve their original transport error on both helpers.
        let (_zero2, mut end2) = memory_links();
        end2.fail(Error::new("transport boom"));
        let mut failed_agent = minimal_test_agent(end2);
        failed_agent.send_packed_reply(99, Ok(Vec::new()));
        failed_agent.send_rank_or_fail(Msg::Done {
            xfer: 8,
            ok: false,
            error: "x".repeat(rank::MAX_RANK_PAYLOAD + 1),
            quarantined: false,
            excluded_wait: Duration::ZERO,
        });
        assert!(
            failed_agent
                .end
                .fail(Error::new("probe"))
                .to_string()
                .contains("transport boom")
        );
    }

    #[test]
    fn parse_attached_mode_rejects_unspecified_and_unknown_modes() {
        assert_eq!(
            parse_attached_mode(wire::RankMode::RankShared as i32),
            Ok(wire::RankMode::RankShared)
        );
        assert_eq!(
            parse_attached_mode(wire::RankMode::RankChannel as i32),
            Ok(wire::RankMode::RankChannel)
        );
        let unspec = parse_attached_mode(wire::RankMode::Unspecified as i32).unwrap_err();
        assert!(unspec.contains("unsupported attachment mode"));
        let unknown = parse_attached_mode(99).unwrap_err();
        assert!(unknown.contains("unsupported attachment mode"));
    }

    #[test]
    fn agent_control_send_paths_emit_rank_messages() {
        let (mut zero, end) = memory_links();
        let mut agent = minimal_test_agent(end);

        agent.set_status(PoolStatus::Disabled("disabled by test".into()));
        assert!(matches!(
            wait_incoming(&mut zero),
            Incoming::Message(Msg::Disabled { ref reason }) if reason == "disabled by test"
        ));

        agent.reject(17, "bad open");
        assert!(matches!(
            wait_incoming(&mut zero),
            Incoming::Message(Msg::Done {
                xfer: 17,
                ok: false,
                ref error,
                quarantined: false,
                ..
            }) if error == "bad open"
        ));

        agent.on_packed_query(55, Vec::new());
        assert!(matches!(
            wait_incoming(&mut zero),
            Incoming::Message(Msg::PackedReply {
                query: 55,
                ok: false,
                ref error,
                ref entries,
            }) if error == "this agent has no record files to inspect" && entries.is_empty()
        ));

        agent.xfers.insert(
            91,
            Xfer {
                host: false,
                records: Vec::new(),
                chain_first: 0,
                out: true,
                kind: wire::rank_fence::Kind::Export as i32,
                fence_id: 1,
                coverage: Coverage::new(Vec::new()),
                pages: Vec::new(),
                slot: None,
                shared: false,
                channel: None,
                channel_open: false,
                ended: false,
                windows: BTreeMap::new(),
                jobs_outstanding: 0,
                failed: None,
                cancelled: false,
                page_bytes: 4096,
                row_bytes: 4096,
                copier_wait: crate::copier::CopierWaitTracker::default(),
            },
        );
        agent.quarantine();
        assert!(agent.quarantined);
        let events = wait_incoming_n(&mut zero, 2);
        assert!(matches!(
            events[0],
            Incoming::Message(Msg::Done {
                xfer: 91,
                ok: false,
                quarantined: true,
                ..
            })
        ));
        assert!(matches!(
            events[1],
            Incoming::Message(Msg::Disabled { ref reason }) if reason.contains("quarantined")
        ));
    }

    #[test]
    fn agent_raw_shared_window_disjoint_scatter_poison_recovery_and_drop_order() {
        use super::super::shm::Region;
        use std::sync::{Barrier, Weak, mpsc as std_mpsc};

        let layout = Arc::new(
            SliceLayout::new(&Geometry {
                page_tokens: 64,
                ranks: vec![
                    RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096,
                    },
                    RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096,
                    },
                ],
                page_record_bytes: 8192,
                row_record_bytes: 8192,
            })
            .unwrap(),
        );
        let regions = Arc::new(Regions {
            arena: Region::heap(65536),
            staging: Region::heap(65536),
        });
        let registrar: Arc<dyn HostRegistrar + Send + Sync> = Arc::new(NoopRegistrar);
        let staging = Arc::new(Staging::new(registrar.as_ref(), 0, 2, 32768).unwrap());

        let k_ok = PrefixKey {
            consumed_tokens: 128,
            digest: [0x11; 16],
        };
        let k_panic = PrefixKey {
            consumed_tokens: 128,
            digest: [0x22; 16],
        };
        let k_after = PrefixKey {
            consumed_tokens: 128,
            digest: [0x33; 16],
        };
        let barrier = Arc::new(Barrier::new(2));

        struct ScriptedRecords {
            k_ok: PrefixKey,
            k_panic: PrefixKey,
            barrier: Arc<Barrier>,
            r1_p0: Vec<u8>,
            r1_p1: Vec<u8>,
            r1_row: Vec<u8>,
            gate: Option<(std_mpsc::SyncSender<()>, std_mpsc::Receiver<()>)>,
            weak: Option<Weak<Regions>>,
            observed_alive: Option<std_mpsc::SyncSender<bool>>,
        }

        impl RankRecords for ScriptedRecords {
            fn read(
                &mut self,
                key: PrefixKey,
                _first_page: u32,
                page_count: u32,
                row: bool,
                dst: &mut [u8],
            ) -> Result<Checksums> {
                if let Some((started_tx, gate_rx)) = self.gate.take() {
                    started_tx.send(()).unwrap();
                    let _ = gate_rx.recv();
                    if let (Some(weak), Some(obs_tx)) = (&self.weak, self.observed_alive.take()) {
                        obs_tx.send(weak.upgrade().is_some()).unwrap();
                    }
                    dst.fill(0x77);
                    return Ok(Checksums {
                        pages: vec![crate::record::checksum(&dst[..4096]); page_count as usize],
                        row: row.then(|| crate::record::checksum(&dst[..4096])),
                    });
                }
                if key == self.k_panic {
                    panic!("simulated rank record reader panic");
                }
                assert_eq!(key, self.k_ok);
                // Synchronize with rank 0's concurrent disjoint scatter on the same window.
                self.barrier.wait();
                assert_eq!(page_count, 2);
                assert!(row);
                dst[..4096].copy_from_slice(&self.r1_p0);
                dst[4096..8192].copy_from_slice(&self.r1_p1);
                dst[8192..12288].copy_from_slice(&self.r1_row);
                Ok(Checksums {
                    pages: vec![
                        crate::record::checksum(&self.r1_p0),
                        crate::record::checksum(&self.r1_p1),
                    ],
                    row: Some(crate::record::checksum(&self.r1_row)),
                })
            }

            fn fill(
                &mut self,
                key: PrefixKey,
                first_page: u32,
                page_count: u32,
                row: bool,
                dst: &mut [u8],
            ) -> Result<Checksums> {
                self.read(key, first_page, page_count, row, dst)
            }
        }

        let r0_p0 = vec![0xA1u8; 4096];
        let r0_p1 = vec![0xA2u8; 4096];
        let r0_row = vec![0xA3u8; 4096];
        let r1_p0 = vec![0xB1u8; 4096];
        let r1_p1 = vec![0xB2u8; 4096];
        let r1_row = vec![0xB3u8; 4096];

        let (mut zero, end) = memory_links();
        let (att_tx, _att_rx) = mpsc::channel(32);
        let wake = Arc::new(Notify::new());
        let (copier, _gpu) = SimulatedGpu::shared(&[geometry(64, &[("k", 4096)], 4096)]).unwrap();

        let records = ScriptedRecords {
            k_ok,
            k_panic,
            barrier: Arc::clone(&barrier),
            r1_p0: r1_p0.clone(),
            r1_p1: r1_p1.clone(),
            r1_row: r1_row.clone(),
            gate: None,
            weak: None,
            observed_alive: None,
        };

        let mut agent = Agent {
            worker: None,
            query_worker: None,
            page_tokens: 64,
            address: PoolAddress::Unix(PathBuf::from("/tmp/selene-agent-unused.sock")),
            ca: None,
            client_identity: None,
            auth_token: None,
            roots: net::Roots::System,
            fingerprint: [0; 16],
            layout: Arc::clone(&layout),
            rank: 1,
            world: 2,
            gpu_uuid: [0; 16],
            context: 1,
            copier,
            registrar: Arc::clone(&registrar),
            startup: Arc::new(Startup::new()),
            approve: None,
            shared: Some((wire::SharedMemory::default(), Arc::clone(&regions))),
            wake: Arc::clone(&wake),
            stop: Arc::new(AtomicBool::new(false)),
            status: Arc::new(Mutex::new(PoolStatus::Ready)),
            end,
            agent_nonce: [2; 16],
            bound: None,
            att: Some(Att {
                incarnation: 1,
                generation: 1,
                mode: wire::RankMode::RankShared,
                regions: Some(Arc::clone(&regions)),
                tx: att_tx,
            }),
            staging: Some(Arc::clone(&staging)),
            net_events: net::Events::new(wake),
            dial: None,
            xfers: HashMap::new(),
            high: 0,
            jobs: HashMap::new(),
            pending: VecDeque::new(),
            next_job: 0,
            owed: Vec::new(),
            quarantined: false,
            closing: false,
            records: Some(Arc::new(Mutex::new(Box::new(records)))),
            clear_records_cache: false,
        };

        // 1. Concurrent raw shared-window disjoint scatter from rank 0 and peer rank 1
        //    (`Agent::read_window` with `slot=None`) into the exact same shared staging window.
        let win_len = layout.window_bytes(2, true);
        let win_addr = regions.staging.address(0, win_len).unwrap();
        let spec = wire::WindowSpec {
            packed: None,
            index: 0,
            region: wire::Region::Staging as i32,
            offset: 0,
            length: win_len,
            record: 0,
            first_page: 0,
            page_count: 2,
            row: true,
        };

        let r0_layout = Arc::clone(&layout);
        let r0_barrier = Arc::clone(&barrier);
        let r0_packed = [r0_p0.as_slice(), r0_p1.as_slice(), r0_row.as_slice()].concat();
        let r0_thread = std::thread::spawn(move || {
            r0_barrier.wait();
            // SAFETY: `win_addr` points to `win_len` bytes retained by `regions`, and rank 0's
            // slices are disjoint from peer rank 1's concurrently written slices.
            unsafe {
                r0_layout
                    .scatter_disjoint(
                        0,
                        win_addr as *mut u8,
                        win_len as usize,
                        2,
                        true,
                        &r0_packed,
                    )
                    .unwrap();
            }
        });

        agent.on_open(rank::Open {
            xfer: 1,
            manager_incarnation: 1,
            generation: 1,
            out: true,
            kind: wire::rank_fence::Kind::Export as i32,
            fence_id: 1,
            records: vec![wire::Record {
                packed: None,
                key: Some(codec::key_to(k_ok)),
                first_page: 0,
                pages: 2,
                row: true,
            }],
            pages: Vec::new(),
            has_slot: false,
            slot: 0,
            channel: None,
            page_bytes: 8192,
            row_bytes: 8192,
            host: true,
            chain_first: 0,
        });
        agent.on_window(rank::Window {
            xfer: 1,
            spec: Some(spec.clone()),
            sums: None,
        });

        r0_thread.join().unwrap();

        let mut r1_done = false;
        for _ in 0..200 {
            agent.events();
            let mut got = Vec::new();
            zero.poll_rank(&mut got);
            for item in got {
                if let Incoming::Message(Msg::WindowDone {
                    xfer: 1,
                    index: 0,
                    ok,
                    ..
                }) = item
                {
                    assert!(ok, "rank 1 disjoint raw window fill must succeed");
                    r1_done = true;
                }
            }
            if r1_done {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(r1_done, "rank 1 window fill did not complete");

        let shared_bytes = regions.staging.bytes(0, win_len).unwrap();
        assert_eq!(&shared_bytes[0..4096], r0_p0.as_slice());
        assert_eq!(&shared_bytes[4096..8192], r1_p0.as_slice());
        assert_eq!(&shared_bytes[8192..12288], r0_p1.as_slice());
        assert_eq!(&shared_bytes[12288..16384], r1_p1.as_slice());
        assert_eq!(&shared_bytes[16384..20480], r0_row.as_slice());
        assert_eq!(&shared_bytes[20480..24576], r1_row.as_slice());

        // 2. A panicking rank-record read poisons the records mutex; the worker stays alive,
        //    an independent subsequent transfer returns a clean poison error, and agent.finish()
        //    completes without panicking and sends Msg::Close.
        for (xfer_id, key) in [(2u64, k_panic), (3u64, k_after)] {
            agent.on_open(rank::Open {
                xfer: xfer_id,
                manager_incarnation: 1,
                generation: 1,
                out: true,
                kind: wire::rank_fence::Kind::Export as i32,
                fence_id: xfer_id,
                records: vec![wire::Record {
                    packed: None,
                    key: Some(codec::key_to(key)),
                    first_page: 0,
                    pages: 2,
                    row: true,
                }],
                pages: Vec::new(),
                has_slot: false,
                slot: 0,
                channel: None,
                page_bytes: 8192,
                row_bytes: 8192,
                host: true,
                chain_first: 0,
            });
            agent.on_window(rank::Window {
                xfer: xfer_id,
                spec: Some(spec.clone()),
                sums: None,
            });
            let mut failed_err = None;
            for _ in 0..200 {
                agent.events();
                let mut got = Vec::new();
                zero.poll_rank(&mut got);
                for item in got {
                    if let Incoming::Message(Msg::Done {
                        xfer, ok, error, ..
                    }) = item
                        && xfer == xfer_id
                    {
                        assert!(!ok);
                        failed_err = Some(error);
                    }
                }
                if failed_err.is_some() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            let err = failed_err.expect("transfer must fail cleanly");
            if xfer_id == 3 {
                assert!(
                    err.contains("poisoned"),
                    "subsequent transfer should report poisoned store, got: {err}"
                );
            }
        }

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        rt.block_on(agent.finish());
        let mut saw_close = false;
        let mut got = Vec::new();
        zero.poll_rank(&mut got);
        for item in got {
            if matches!(item, Incoming::Message(Msg::Close)) {
                saw_close = true;
            }
        }
        assert!(
            saw_close,
            "agent.finish() must send Msg::Close even when records mutex is poisoned"
        );
        drop(agent);

        // 3. Normal Agent drop joins an in-flight host worker before unmapping `Regions`.
        let regions2 = Arc::new(Regions {
            arena: Region::heap(65536),
            staging: Region::heap(65536),
        });
        let weak_regions = Arc::downgrade(&regions2);
        let (started_tx, started_rx) = std_mpsc::sync_channel::<()>(1);
        let (gate_tx, gate_rx) = std_mpsc::sync_channel::<()>(1);
        let (obs_tx, obs_rx) = std_mpsc::sync_channel::<bool>(1);

        let (_zero2, end2) = memory_links();
        let (att_tx2, _att_rx2) = mpsc::channel(32);
        let wake2 = Arc::new(Notify::new());
        let (copier2, _gpu2) = SimulatedGpu::shared(&[geometry(64, &[("k", 4096)], 4096)]).unwrap();
        let gated_records = ScriptedRecords {
            k_ok,
            k_panic,
            barrier: Arc::new(Barrier::new(1)),
            r1_p0,
            r1_p1,
            r1_row,
            gate: Some((started_tx, gate_rx)),
            weak: Some(Weak::clone(&weak_regions)),
            observed_alive: Some(obs_tx),
        };
        let mut agent2 = Agent {
            worker: None,
            query_worker: None,
            page_tokens: 64,
            address: PoolAddress::Unix(PathBuf::from("/tmp/selene-agent-unused2.sock")),
            ca: None,
            client_identity: None,
            auth_token: None,
            roots: net::Roots::System,
            fingerprint: [0; 16],
            layout: Arc::clone(&layout),
            rank: 1,
            world: 2,
            gpu_uuid: [0; 16],
            context: 1,
            copier: copier2,
            registrar,
            startup: Arc::new(Startup::new()),
            approve: None,
            shared: Some((wire::SharedMemory::default(), Arc::clone(&regions2))),
            wake: Arc::clone(&wake2),
            stop: Arc::new(AtomicBool::new(false)),
            status: Arc::new(Mutex::new(PoolStatus::Ready)),
            end: end2,
            agent_nonce: [3; 16],
            bound: None,
            att: Some(Att {
                incarnation: 1,
                generation: 1,
                mode: wire::RankMode::RankShared,
                regions: Some(regions2),
                tx: att_tx2,
            }),
            staging: Some(Arc::clone(&staging)),
            net_events: net::Events::new(wake2),
            dial: None,
            xfers: HashMap::new(),
            high: 0,
            jobs: HashMap::new(),
            pending: VecDeque::new(),
            next_job: 0,
            owed: Vec::new(),
            quarantined: false,
            closing: false,
            records: Some(Arc::new(Mutex::new(Box::new(gated_records)))),
            clear_records_cache: false,
        };
        agent2.on_open(rank::Open {
            xfer: 1,
            manager_incarnation: 1,
            generation: 1,
            out: true,
            kind: wire::rank_fence::Kind::Export as i32,
            fence_id: 1,
            records: vec![wire::Record {
                packed: None,
                key: Some(codec::key_to(k_ok)),
                first_page: 0,
                pages: 1,
                row: false,
            }],
            pages: Vec::new(),
            has_slot: false,
            slot: 0,
            channel: None,
            page_bytes: 8192,
            row_bytes: 8192,
            host: true,
            chain_first: 0,
        });
        agent2.on_window(rank::Window {
            xfer: 1,
            spec: Some(wire::WindowSpec {
                packed: None,
                index: 0,
                region: wire::Region::Staging as i32,
                offset: 0,
                length: layout.window_bytes(1, false),
                record: 0,
                first_page: 0,
                page_count: 1,
                row: false,
            }),
            sums: None,
        });
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("agent worker must start gated read");

        let (drop_tx, drop_rx) = std_mpsc::sync_channel::<()>(1);
        let dropper = std::thread::spawn(move || {
            drop(agent2);
            drop_tx.send(()).unwrap();
        });
        assert!(matches!(
            drop_rx.recv_timeout(Duration::from_millis(50)),
            Err(std_mpsc::RecvTimeoutError::Timeout)
        ));
        assert!(
            weak_regions.upgrade().is_some(),
            "Agent regions mapping dropped before worker joined"
        );
        gate_tx.send(()).unwrap();
        assert!(
            obs_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("gated read must report regions liveness"),
            "Agent regions must stay alive until worker finishes"
        );
        drop_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("Agent drop must complete after worker finishes");
        dropper.join().unwrap();
        assert!(weak_regions.upgrade().is_none());

        // 4. Quarantined Agent::finish() must not hang on `worker.join()` or `records.lock()`
        //    while an abandoned host read is still gated holding `records`.
        let regions3 = Arc::new(Regions {
            arena: Region::heap(65536),
            staging: Region::heap(65536),
        });
        let weak_regions3 = Arc::downgrade(&regions3);
        let (started3_tx, started3_rx) = std_mpsc::sync_channel::<()>(1);
        let (gate3_tx, gate3_rx) = std_mpsc::sync_channel::<()>(1);
        let (obs3_tx, obs3_rx) = std_mpsc::sync_channel::<bool>(1);
        let (mut zero3, end3) = memory_links();
        let (att_tx3, _att_rx3) = mpsc::channel(32);
        let wake3 = Arc::new(Notify::new());
        let (copier3, _gpu3) = SimulatedGpu::shared(&[geometry(64, &[("k", 4096)], 4096)]).unwrap();
        let gated_records3 = ScriptedRecords {
            k_ok,
            k_panic,
            barrier: Arc::new(Barrier::new(1)),
            r1_p0: vec![0xB1; 4096],
            r1_p1: vec![0xB2; 4096],
            r1_row: vec![0xB3; 4096],
            gate: Some((started3_tx, gate3_rx)),
            weak: Some(Weak::clone(&weak_regions3)),
            observed_alive: Some(obs3_tx),
        };
        let mut agent3 = Agent {
            worker: None,
            query_worker: None,
            page_tokens: 64,
            address: PoolAddress::Unix(PathBuf::from("/tmp/selene-agent-unused3.sock")),
            ca: None,
            client_identity: None,
            auth_token: None,
            roots: net::Roots::System,
            fingerprint: [0; 16],
            layout: Arc::clone(&layout),
            rank: 1,
            world: 2,
            gpu_uuid: [0; 16],
            context: 1,
            copier: copier3,
            registrar: Arc::new(NoopRegistrar),
            startup: Arc::new(Startup::new()),
            approve: None,
            shared: Some((wire::SharedMemory::default(), Arc::clone(&regions3))),
            wake: Arc::clone(&wake3),
            stop: Arc::new(AtomicBool::new(false)),
            status: Arc::new(Mutex::new(PoolStatus::Ready)),
            end: end3,
            agent_nonce: [4; 16],
            bound: None,
            att: Some(Att {
                incarnation: 1,
                generation: 1,
                mode: wire::RankMode::RankShared,
                regions: Some(regions3),
                tx: att_tx3,
            }),
            staging: Some(staging),
            net_events: net::Events::new(wake3),
            dial: None,
            xfers: HashMap::new(),
            high: 0,
            jobs: HashMap::new(),
            pending: VecDeque::new(),
            next_job: 0,
            owed: Vec::new(),
            quarantined: false,
            closing: false,
            records: Some(Arc::new(Mutex::new(Box::new(gated_records3)))),
            clear_records_cache: false,
        };
        agent3.on_open(rank::Open {
            xfer: 1,
            manager_incarnation: 1,
            generation: 1,
            out: true,
            kind: wire::rank_fence::Kind::Export as i32,
            fence_id: 1,
            records: vec![wire::Record {
                packed: None,
                key: Some(codec::key_to(k_ok)),
                first_page: 0,
                pages: 1,
                row: false,
            }],
            pages: Vec::new(),
            has_slot: false,
            slot: 0,
            channel: None,
            page_bytes: 8192,
            row_bytes: 8192,
            host: true,
            chain_first: 0,
        });
        agent3.on_window(rank::Window {
            xfer: 1,
            spec: Some(wire::WindowSpec {
                packed: None,
                index: 0,
                region: wire::Region::Staging as i32,
                offset: 0,
                length: layout.window_bytes(1, false),
                record: 0,
                first_page: 0,
                page_count: 1,
                row: false,
            }),
            sums: None,
        });
        started3_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("agent3 worker must start gated read");
        let (fin_tx, fin_rx) = std_mpsc::sync_channel::<()>(1);
        let finisher = std::thread::spawn(move || {
            agent3.quarantine();
            let rt3 = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .unwrap();
            rt3.block_on(agent3.finish());
            drop(agent3);
            fin_tx.send(()).unwrap();
        });
        fin_rx.recv_timeout(Duration::from_secs(2)).expect(
            "quarantined Agent::finish and drop must not block on gated worker or records mutex",
        );
        finisher.join().unwrap();
        let mut saw_close3 = false;
        let mut got3 = Vec::new();
        zero3.poll_rank(&mut got3);
        for item in got3 {
            if matches!(item, Incoming::Message(Msg::Close)) {
                saw_close3 = true;
            }
        }
        assert!(
            saw_close3,
            "quarantined Agent::finish must still send Msg::Close"
        );
        assert!(weak_regions3.upgrade().is_some());
        gate3_tx.send(()).unwrap();
        assert!(
            obs3_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("abandoned agent3 read should finish once released")
        );
    }
}
