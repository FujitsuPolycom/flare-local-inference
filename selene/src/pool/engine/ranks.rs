/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Rank 0's side of a multi-process instance: the links to the peer ranks' agents and the
//! transfers it fans out over them.
//!
//! Rank 0 decides; an agent only moves its own slice. Every transfer is bound to the
//! manager incarnation and attachment generation the agent last reported, and an agent
//! ends each transfer with exactly one `Done` after it has drained. Nothing is released on
//! rank 0 (destination pages, pins) until every rank's `Done` is in: a rank whose drain can
//! never be established is quarantined and stops the pool instead.

use std::{
    collections::{BTreeSet, HashMap},
    sync::Arc,
    time::Duration,
};

use crate::{Error, Result};

use super::super::{
    rank::{self as rank, Incoming, Msg, RankLink, RankSet},
    slice::{SliceLayout, SliceSums},
    wire,
};

/// What the agents say that the engine acts on.
#[derive(Debug)]
pub(crate) enum RankEvent {
    WindowDone {
        rank: usize,
        xfer: u64,
        index: u32,
        result: std::result::Result<(), String>,
        sums: Option<SliceSums>,
        excluded_wait: Duration,
    },
    Done {
        rank: usize,
        xfer: u64,
        result: std::result::Result<(), String>,
        quarantined: bool,
        excluded_wait: Duration,
    },
    /// The rank's agent will not use the pool (for instance its registration was not
    /// approved).
    Disabled { rank: usize, reason: String },
    /// The rank attached to the manager.
    Attached,
    /// The attachment of a rank changed or ended; its open transfers are cancelled by the
    /// agent and their `Done` follow.
    Detached,
    /// The link failed: nothing more will come from this rank, drained or not.
    Lost { rank: usize, reason: String },
    /// A peer answered a packed-metadata inspection query.
    PackedReply {
        rank: usize,
        query: u64,
        result: std::result::Result<Vec<(bool, Option<wire::PackedOffer>)>, String>,
    },
}

/// A peer rank's part of a claim.
pub(crate) struct PeerPart {
    pub(crate) rank: usize,
    pub(crate) xfer: u64,
    pub(crate) shared: bool,
    /// The agent's `Done`: the rank has drained and covered its slice (or failed).
    pub(crate) done: Option<std::result::Result<(), String>>,
    /// Instant rank 0 observed this peer's `Done`.
    pub(crate) done_at: Option<std::time::Instant>,
    /// Copier wait reported by this peer on successful `Done`.
    pub(crate) excluded_wait: std::time::Duration,
    /// The agent could not prove it drained.
    pub(crate) quarantined: bool,
    pub(crate) cancelled: bool,
}

/// A window shared peers have not all drained, and the slice checksums of those that did.
pub(crate) struct PeerWindow {
    pub(crate) left: std::collections::BTreeSet<usize>,
    pub(crate) sums: Vec<(usize, crate::shared::SliceSums)>,
}

#[derive(Default)]
pub(super) struct PeerSet {
    pub parts: Vec<PeerPart>,
    pub windows: HashMap<u32, PeerWindow>,
}

impl PeerSet {
    pub fn take_uncancelled(&mut self) -> Vec<u64> {
        self.parts
            .iter_mut()
            .filter(|p| p.done.is_none() && !p.cancelled)
            .map(|p| {
                p.cancelled = true;
                p.xfer
            })
            .collect()
    }

    pub fn window_done(
        &mut self,
        index: u32,
        rank: usize,
        result: std::result::Result<(), String>,
        sums: Option<SliceSums>,
    ) -> Option<std::result::Result<(), String>> {
        let window = self.windows.get_mut(&index)?;
        if !window.left.remove(&rank) {
            return None;
        }
        Some(match (result, sums) {
            (Ok(()), Some(sums)) => {
                window.sums.push((rank, sums));
                Ok(())
            }
            (Err(why), _) => Err(why),
            (Ok(()), None) => Err("the rank stated no checksums".into()),
        })
    }

    pub fn done(
        &mut self,
        rank: usize,
        result: &std::result::Result<(), String>,
        quarantined: bool,
    ) {
        if let Some(peer) = self
            .parts
            .iter_mut()
            .find(|p| p.rank == rank && p.done.is_none())
        {
            peer.done = Some(result.clone());
            peer.quarantined = quarantined;
        }
    }
}

/// Who a transfer belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum XferOwner {
    Claim(u64),
    Export(u64),
    Put(u64),
}

#[derive(Debug)]
enum State {
    /// Hello sent, waiting for the agent's.
    Greeting,
    /// Bound; waiting for the agent's attachment to the manager.
    Bound,
    Attached {
        incarnation: u64,
        generation: u64,
        mode: wire::RankMode,
    },
    Detached,
    Lost,
}

struct Peer {
    end: RankLink,
    state: State,
}

/// What rank 0 tells its peers about the instance.
pub(crate) struct Identity {
    pub secret: [u8; 32],
    pub nonce: [u8; 16],
    pub fingerprint: [u8; 16],
    /// The GPUs of the instance; an agent's must be one of them.
    pub gpus: Vec<[u8; 16]>,
}

pub(crate) struct Ranks {
    pub layout: Arc<SliceLayout>,
    secret: [u8; 32],
    instance_id: Option<[u8; 16]>,
    fingerprint: [u8; 16],
    /// The GPUs of the instance; an agent's must be one of them.
    gpus: Vec<[u8; 16]>,
    peers: Vec<Peer>,
    next_xfer: u64,
    /// Open transfers: owner and rank.
    xfers: HashMap<u64, (XferOwner, usize)>,
    next_query: u64,
    /// In-flight packed inspection queries: query id -> (owner, ranks still expected to reply).
    queries: HashMap<u64, (XferOwner, BTreeSet<usize>)>,
    /// Terminal events queued synchronously (e.g., Bind send failure) for delivery on next `poll()`.
    pending_events: Vec<RankEvent>,
}

impl Ranks {
    pub(super) fn open_peers(
        &mut self,
        owner: XferOwner,
        channels: &[wire::RankChannel],
        template: rank::Open,
        opened: &mut Vec<PeerPart>,
    ) -> std::result::Result<(), String> {
        let start = opened.len();
        let rollback = |ranks: &mut Self, opened: &mut Vec<PeerPart>| {
            for peer in &mut opened[start..] {
                ranks.cancel(peer.xfer);
                peer.cancelled = true;
            }
        };
        for rank in 1..self.world() {
            let channel = channels
                .iter()
                .find(|c| c.rank as usize == rank)
                .and_then(|c| c.channel.clone());
            let shared = channel.is_none();
            let expected = if shared {
                wire::RankMode::RankShared
            } else {
                wire::RankMode::RankChannel
            };
            if self.mode(rank) != Some(expected) {
                rollback(self, opened);
                return Err(format!("rank {rank} is not attached in the granted mode"));
            }
            if self.next_xfer == u64::MAX {
                rollback(self, opened);
                return Err("transfer identifiers exhausted".into());
            }
            let mut open = template.clone();
            open.channel = channel;
            let Some(xfer) = self.open(rank, owner, open) else {
                rollback(self, opened);
                return Err(format!("failed to send open to rank {rank}"));
            };
            opened.push(PeerPart {
                rank,
                xfer,
                shared,
                done: None,
                done_at: None,
                excluded_wait: std::time::Duration::ZERO,
                quarantined: false,
                cancelled: false,
            });
        }
        Ok(())
    }

    /// Start the links. `set[i]` reaches rank `i + 1`; Hello goes out at once.
    pub(crate) fn new(set: RankSet, layout: Arc<SliceLayout>, who: Identity) -> Result<Self> {
        let Identity {
            secret,
            nonce,
            fingerprint,
            gpus,
        } = who;
        let world = set.len() + 1;
        if layout.world() != world {
            return Err(Error::new(
                "the scope's rank count does not match the rank links",
            ));
        }
        let wire_world = u32::try_from(world)
            .map_err(|_| Error::new("the scope's rank count exceeds the wire format"))?;
        let mut peers = Vec::with_capacity(set.len());
        for (index, link) in set.into_iter().enumerate() {
            let mut end = link;
            let rank = u32::try_from(index + 1)
                .map_err(|_| Error::new("rank index exceeds the wire format"))?;
            if !end.send_rank(Msg::Hello {
                rank,
                world: wire_world,
                rank0_nonce: nonce.to_vec(),
                layout: fingerprint.to_vec(),
            }) {
                return Err(Error::new(format!("failed to send hello to rank {rank}")));
            }
            peers.push(Peer {
                end,
                state: State::Greeting,
            });
        }
        Ok(Self {
            layout,
            secret,
            instance_id: None,
            fingerprint,
            gpus,
            peers,
            next_xfer: 0,
            xfers: HashMap::new(),
            next_query: 0,
            queries: HashMap::new(),
            pending_events: Vec::new(),
        })
    }

    pub(crate) fn bind(&mut self, instance_id: [u8; 16]) {
        if self.instance_id.is_some() {
            return;
        }
        self.instance_id = Some(instance_id);
        for index in 0..self.peers.len() {
            if matches!(self.peers[index].state, State::Bound)
                && !self.peers[index].end.send_rank(Msg::Bind {
                    rank_secret: self.secret.to_vec(),
                    instance_id: instance_id.to_vec(),
                })
            {
                let rank = index + 1;
                self.peers[index].state = State::Lost;
                self.pending_events.push(RankEvent::Lost {
                    rank,
                    reason: format!("failed to send bind to rank {rank}"),
                });
            }
        }
    }

    pub(crate) fn world(&self) -> usize {
        self.peers.len() + 1
    }

    /// Every peer is attached to the manager incarnation `incarnation`.
    pub(crate) fn attached(&self, incarnation: u64) -> bool {
        self.peers.iter().all(
            |peer| matches!(peer.state, State::Attached { incarnation: i, .. } if i == incarnation),
        )
    }

    /// The mode the manager gave `rank`'s agent, once attached.
    pub(crate) fn mode(&self, rank: usize) -> Option<wire::RankMode> {
        match self.peers.get(rank.checked_sub(1)?)?.state {
            State::Attached { mode, .. } => Some(mode),
            _ => None,
        }
    }

    /// Query every peer rank (`1..world`) for its packed-record offers covering `records`.
    pub(crate) fn send_packed_query(
        &mut self,
        owner: XferOwner,
        records: Vec<wire::Record>,
    ) -> std::result::Result<u64, String> {
        for rank in 1..self.world() {
            if !matches!(self.peers[rank - 1].state, State::Attached { .. }) {
                return Err(format!("rank {rank} is not attached"));
            }
        }
        let query = self
            .next_query
            .checked_add(1)
            .ok_or_else(|| "packed query identifiers exhausted".to_string())?;
        self.next_query = query;
        for rank in 1..self.world() {
            if !self.peers[rank - 1].end.send_rank(Msg::PackedQuery {
                query,
                records: records.clone(),
            }) {
                return Err(format!("failed to send packed query to rank {rank}"));
            }
        }
        let pending_ranks: BTreeSet<usize> = (1..self.world()).collect();
        self.queries.insert(query, (owner, pending_ranks));
        Ok(query)
    }

    pub(crate) fn query_owner(&self, query: u64) -> Option<XferOwner> {
        self.queries.get(&query).map(|(owner, _)| *owner)
    }

    pub(crate) fn finish_query(&mut self, query: u64) {
        self.queries.remove(&query);
    }

    /// Start a transfer on `rank`: the next id, bound to the agent's current attachment.
    /// `None` when the rank is not attached.
    pub(crate) fn open(
        &mut self,
        rank: usize,
        owner: XferOwner,
        mut open: rank::Open,
    ) -> Option<u64> {
        let peer = self.peers.get(rank.checked_sub(1)?)?;
        let State::Attached {
            incarnation,
            generation,
            ..
        } = peer.state
        else {
            return None;
        };
        let xfer = self.next_xfer.checked_add(1)?;
        self.next_xfer = xfer;
        open.xfer = xfer;
        open.manager_incarnation = incarnation;
        open.generation = generation;
        if !self.peers[rank - 1].end.send_rank(Msg::Open(open)) {
            return None;
        }
        self.xfers.insert(xfer, (owner, rank));
        Some(xfer)
    }

    pub(crate) fn send_window(&mut self, rank: usize, window: rank::Window) -> bool {
        if !matches!(self.xfers.get(&window.xfer), Some((_, r)) if *r == rank) {
            return false;
        }
        rank.checked_sub(1)
            .and_then(|index| self.peers.get_mut(index))
            .is_some_and(|peer| peer.end.send_rank(Msg::Window(window)))
    }

    pub(crate) fn cancel(&mut self, xfer: u64) {
        if let Some((_, rank)) = self.xfers.get(&xfer)
            && let Some(peer) = rank
                .checked_sub(1)
                .and_then(|index| self.peers.get_mut(index))
        {
            let _ = peer.end.send_rank(Msg::Cancel { xfer });
        }
    }

    /// The transfer is over (its `Done` arrived or its rank is lost).
    pub(crate) fn forget(&mut self, xfer: u64) {
        self.xfers.remove(&xfer);
    }

    pub(crate) fn owner(&self, xfer: u64) -> Option<(XferOwner, usize)> {
        self.xfers.get(&xfer).copied()
    }

    /// Open transfers of `rank`.
    pub(crate) fn open_on(&self, rank: usize) -> Vec<u64> {
        self.xfers
            .iter()
            .filter(|(_, (_, r))| *r == rank)
            .map(|(x, _)| *x)
            .collect()
    }

    /// Every open transfer, on any rank.
    /// Tell every agent the pool is off for this instance.
    pub(crate) fn close_all(&mut self) {
        for peer in &mut self.peers {
            let _ = peer.end.send_rank(Msg::Close);
        }
    }

    pub(crate) fn idle(&self) -> bool {
        self.xfers.is_empty()
    }

    /// Collect what the links delivered since the last call.
    pub(crate) fn poll(&mut self) -> Vec<RankEvent> {
        let mut events = std::mem::take(&mut self.pending_events);
        for index in 0..self.peers.len() {
            let mut incoming = Vec::new();
            self.peers[index].end.poll_rank(&mut incoming);
            self.process_incoming(index, incoming, &mut events);
        }
        events
    }

    fn process_incoming(
        &mut self,
        index: usize,
        incoming: Vec<Incoming>,
        events: &mut Vec<RankEvent>,
    ) {
        let mut done_xfers = BTreeSet::new();
        for item in incoming {
            if matches!(self.peers[index].state, State::Lost) {
                break;
            }
            match item {
                Incoming::Closed(reason) => {
                    self.lose(index, reason, events);
                    break;
                }
                Incoming::Message(message) => {
                    self.message_in_batch(index, message, &mut done_xfers, events);
                }
            }
        }
    }

    fn lose(&mut self, index: usize, reason: String, events: &mut Vec<RankEvent>) {
        if matches!(self.peers[index].state, State::Lost) {
            return;
        }
        self.peers[index].state = State::Lost;
        events.push(RankEvent::Lost {
            rank: index + 1,
            reason,
        });
    }

    #[cfg(test)]
    fn message(&mut self, index: usize, message: Msg, events: &mut Vec<RankEvent>) {
        let mut done_xfers = BTreeSet::new();
        self.message_in_batch(index, message, &mut done_xfers, events);
    }

    fn message_in_batch(
        &mut self,
        index: usize,
        message: Msg,
        done_xfers: &mut BTreeSet<u64>,
        events: &mut Vec<RankEvent>,
    ) {
        if matches!(self.peers[index].state, State::Lost) {
            return;
        }
        let rank = index + 1;
        match message {
            Msg::AgentHello {
                rank: offered_rank,
                world,
                layout,
                gpu_uuid,
                agent_nonce,
            } => {
                let fine = matches!(self.peers[index].state, State::Greeting)
                    && offered_rank as usize == rank
                    && world as usize == self.world()
                    && layout == self.fingerprint
                    && agent_nonce.len() == 16
                    && self
                        .gpus
                        .iter()
                        .any(|gpu| gpu.as_slice() == gpu_uuid.as_slice());
                if !fine {
                    return self.lose(
                        index,
                        format!("rank {rank}'s agent disagrees about the instance"),
                        events,
                    );
                }
                self.peers[index].state = State::Bound;
                if let Some(instance_id) = self.instance_id
                    && !self.peers[index].end.send_rank(Msg::Bind {
                        rank_secret: self.secret.to_vec(),
                        instance_id: instance_id.to_vec(),
                    })
                {
                    self.lose(index, format!("failed to send bind to rank {rank}"), events);
                }
            }
            Msg::Attached {
                manager_incarnation,
                generation,
                mode,
            } => {
                if self.instance_id.is_none() || matches!(self.peers[index].state, State::Greeting)
                {
                    return self.lose(
                        index,
                        format!("rank {rank} attached before its hello"),
                        events,
                    );
                }
                let Ok(mode @ (wire::RankMode::RankShared | wire::RankMode::RankChannel)) =
                    wire::RankMode::try_from(mode)
                else {
                    return self.lose(
                        index,
                        format!("rank {rank} reported an unsupported attachment mode"),
                        events,
                    );
                };
                self.peers[index].state = State::Attached {
                    incarnation: manager_incarnation,
                    generation,
                    mode,
                };
                events.push(RankEvent::Attached);
            }
            Msg::Disabled { reason } => {
                self.peers[index].state = State::Lost;
                events.push(RankEvent::Disabled { rank, reason });
            }
            Msg::Detached { .. } => {
                if self.instance_id.is_none() || matches!(self.peers[index].state, State::Greeting)
                {
                    return self.lose(index, format!("rank {rank} detached before bind"), events);
                }
                if !matches!(self.peers[index].state, State::Detached) {
                    self.peers[index].state = State::Detached;
                    events.push(RankEvent::Detached);
                }
            }
            // A peer's close is final: the link ends right after it. Keep an idle
            // close quiet, but if open transfers or pending packed queries remain
            // without completion in this batch, surface Lost so rank 0 does not
            // lose drain or gather accounting.
            Msg::Close => {
                let open = self.open_on(rank);
                let has_undrained_xfer = open.iter().any(|xfer| !done_xfers.contains(xfer));
                let has_pending_query = self
                    .queries
                    .values()
                    .any(|(_, pending)| pending.contains(&rank));
                if has_undrained_xfer || has_pending_query {
                    self.lose(
                        index,
                        format!("rank {rank} closed while work was open"),
                        events,
                    );
                } else {
                    self.peers[index].state = State::Lost;
                }
            }
            Msg::WindowDone {
                xfer,
                index,
                ok,
                error,
                sums,
                excluded_wait,
            } => {
                if !matches!(self.xfers.get(&xfer), Some((_, r)) if *r == rank) {
                    return;
                }
                if done_xfers.contains(&xfer) {
                    return;
                }
                let result = if ok { Ok(()) } else { Err(error) };
                events.push(RankEvent::WindowDone {
                    rank,
                    xfer,
                    index,
                    result,
                    sums,
                    excluded_wait,
                });
            }
            Msg::Done {
                xfer,
                ok,
                error,
                quarantined,
                excluded_wait,
            } => {
                if !matches!(self.xfers.get(&xfer), Some((_, r)) if *r == rank) {
                    return;
                }
                if !done_xfers.insert(xfer) {
                    return;
                }
                events.push(RankEvent::Done {
                    rank,
                    xfer,
                    result: if ok { Ok(()) } else { Err(error) },
                    quarantined,
                    excluded_wait,
                });
            }
            Msg::PackedReply {
                query,
                ok,
                error,
                entries,
            } => {
                let Some((_, pending)) = self.queries.get_mut(&query) else {
                    return;
                };
                if !pending.remove(&rank) {
                    return;
                }
                let result = if ok { Ok(entries) } else { Err(error) };
                events.push(RankEvent::PackedReply {
                    rank,
                    query,
                    result,
                });
            }
            _ => self.lose(
                index,
                format!("rank {rank} sent a message only rank 0 may"),
                events,
            ),
        }
    }
}

fn collect_export_pages(
    records: &[wire::Record],
    chain: Option<&crate::ExportChain>,
) -> std::result::Result<Vec<u32>, String> {
    let mut pages = Vec::new();
    if let Some(chain) = chain {
        if chain.nodes.len() != records.len() {
            return Err("export chain and record counts differ".into());
        }
        for (index, (node, record)) in chain.nodes.iter().zip(records).enumerate() {
            let first = if index == 0 { chain.skip_pages } else { 0 } as usize;
            let count = record.pages as usize;
            let Some(slice) = node.pages.get(first..).and_then(|tail| tail.get(..count)) else {
                return Err("a chain node has fewer pages than its record".into());
            };
            pages.extend(slice.iter().map(|page| page.0));
        }
    }
    Ok(pages)
}

impl super::Engine {
    /// Start every peer rank's part of an export about to be pinned. The pages are the
    /// chain's, in the order the records are covered.
    pub(super) fn open_export_peers(
        &mut self,
        id: u64,
        records: &[wire::Record],
        chain: Option<&crate::ExportChain>,
        rank_channels: &[wire::RankChannel],
    ) -> std::result::Result<(), String> {
        let Some(ranks) = self.ranks.as_mut() else {
            return Ok(());
        };
        if self.source.outbound(id).is_none() {
            return Err("export is no longer active".into());
        }
        // `None`: a host-tier export, whose peers read their own record files.
        let pages = collect_export_pages(records, chain)?;
        let (page_bytes, row_bytes) = (self.st.page_record_bytes(), self.st.row_record_bytes());
        let mut opened: Vec<PeerPart> = Vec::new();
        let open = rank::Open {
            out: true,
            kind: wire::rank_fence::Kind::Export as i32,
            fence_id: id,
            records: records.to_vec(),
            pages: pages.clone(),
            has_slot: chain.is_some_and(|c| c.row.is_some()),
            slot: chain.and_then(|c| c.row).map_or(0, |slot| slot.0),
            page_bytes,
            row_bytes,
            host: chain.is_none(),
            ..Default::default()
        };
        let result = ranks.open_peers(XferOwner::Export(id), rank_channels, open, &mut opened);
        if let Some(out) = self.source.outbound(id) {
            out.peers.parts = opened;
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        pool::rank::memory_links,
        shared::{Geometry, RankPlanes},
    };

    #[test]
    fn an_agent_is_bound_only_after_hello_names_the_pool() {
        let (zero, mut agent) = memory_links();
        let layout = Arc::new(
            SliceLayout::new(&Geometry {
                page_tokens: 64,
                ranks: vec![
                    RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096
                    };
                    2
                ],
                page_record_bytes: 8192,
                row_record_bytes: 8192,
            })
            .unwrap(),
        );
        let mut ranks = Ranks::new(
            vec![zero],
            layout,
            Identity {
                secret: [1; 32],
                nonce: [2; 16],
                fingerprint: [3; 16],
                gpus: vec![[4; 16]],
            },
        )
        .unwrap();
        agent.expect(12, Duration::from_secs(2)).unwrap(); // Rank-zero Hello.
        let mut events = Vec::new();
        ranks.message(
            0,
            Msg::AgentHello {
                rank: 1,
                world: 2,
                layout: vec![3; 16],
                gpu_uuid: vec![4; 16],
                agent_nonce: vec![5; 16],
            },
            &mut events,
        );
        assert!(events.is_empty());
        assert!(agent.receive().unwrap().is_none());
        ranks.bind([6; 16]);
        let mut incoming = Vec::new();
        for _ in 0..200 {
            agent.poll_rank(&mut incoming);
            if !incoming.is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let Incoming::Message(bound) = incoming.remove(0) else {
            panic!("link failed")
        };
        assert!(matches!(bound, Msg::Bind { instance_id, .. } if instance_id == vec![6; 16]));
    }

    fn make_two_rank_layout() -> Arc<SliceLayout> {
        Arc::new(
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
        )
    }

    fn make_three_rank_layout() -> Arc<SliceLayout> {
        Arc::new(
            SliceLayout::new(&Geometry {
                page_tokens: 64,
                ranks: vec![
                    RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096,
                    };
                    3
                ],
                page_record_bytes: 12288,
                row_record_bytes: 12288,
            })
            .unwrap(),
        )
    }

    fn attach_peer(ranks: &mut Ranks, index: usize, mode: wire::RankMode) {
        let mut events = Vec::new();
        ranks.message(
            index,
            Msg::AgentHello {
                rank: (index + 1) as u32,
                world: ranks.world() as u32,
                layout: vec![3; 16],
                gpu_uuid: vec![4; 16],
                agent_nonce: vec![5; 16],
            },
            &mut events,
        );
        assert!(events.is_empty());
        ranks.bind([6; 16]);
        ranks.message(
            index,
            Msg::Attached {
                manager_incarnation: 1,
                generation: 1,
                mode: mode as i32,
            },
            &mut events,
        );
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], RankEvent::Attached));
    }

    fn recv_messages(link: &mut RankLink, expected: usize) -> Vec<Incoming> {
        let mut incoming = Vec::new();
        for _ in 0..200 {
            link.poll_rank(&mut incoming);
            if incoming.len() >= expected {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            incoming.len() >= expected,
            "timed out waiting for {expected} messages (got {})",
            incoming.len()
        );
        incoming
    }

    #[test]
    fn bind_is_one_shot_reports_send_failure_and_new_rejects_failed_hello() {
        let (mut failed_zero, _dead_agent) = memory_links();
        failed_zero.fail(Error::new("broken link"));
        let err = Ranks::new(
            vec![failed_zero],
            make_two_rank_layout(),
            Identity {
                secret: [1; 32],
                nonce: [2; 16],
                fingerprint: [3; 16],
                gpus: vec![[4; 16]],
            },
        )
        .err()
        .expect("new must fail when initial Hello cannot be sent");
        assert!(err.to_string().contains("hello"));

        // bind() is strictly one-shot: a second bind([9; 16]) does not overwrite [6; 16].
        let (zero, mut agent) = memory_links();
        let mut ranks = Ranks::new(
            vec![zero],
            make_two_rank_layout(),
            Identity {
                secret: [1; 32],
                nonce: [2; 16],
                fingerprint: [3; 16],
                gpus: vec![[4; 16]],
            },
        )
        .unwrap();
        agent.expect(12, Duration::from_secs(2)).unwrap();
        ranks.bind([6; 16]);
        ranks.bind([9; 16]);
        let mut events = Vec::new();
        ranks.message(
            0,
            Msg::AgentHello {
                rank: 1,
                world: 2,
                layout: vec![3; 16],
                gpu_uuid: vec![4; 16],
                agent_nonce: vec![5; 16],
            },
            &mut events,
        );
        assert!(events.is_empty());
        let mut incoming = recv_messages(&mut agent, 1);
        assert!(matches!(
            incoming.remove(0),
            Incoming::Message(Msg::Bind { instance_id, .. }) if instance_id == vec![6; 16]
        ));

        // Failed Bind send during bind() (already-greeted peer) queues Lost for next poll().
        let (zero, _agent) = memory_links();
        let mut ranks = Ranks::new(
            vec![zero],
            make_two_rank_layout(),
            Identity {
                secret: [1; 32],
                nonce: [2; 16],
                fingerprint: [3; 16],
                gpus: vec![[4; 16]],
            },
        )
        .unwrap();
        let mut events = Vec::new();
        ranks.message(
            0,
            Msg::AgentHello {
                rank: 1,
                world: 2,
                layout: vec![3; 16],
                gpu_uuid: vec![4; 16],
                agent_nonce: vec![5; 16],
            },
            &mut events,
        );
        assert!(events.is_empty());
        ranks.peers[0].end.fail(Error::new("broken before bind"));
        ranks.bind([7; 16]);
        let polled = ranks.poll();
        assert!(matches!(
            polled.as_slice(),
            [RankEvent::Lost { rank: 1, reason }] if reason.contains("bind")
        ));

        // Failed Bind send during AgentHello (bind already set) emits Lost immediately.
        let (zero, _agent) = memory_links();
        let mut ranks = Ranks::new(
            vec![zero],
            make_two_rank_layout(),
            Identity {
                secret: [1; 32],
                nonce: [2; 16],
                fingerprint: [3; 16],
                gpus: vec![[4; 16]],
            },
        )
        .unwrap();
        ranks.bind([8; 16]);
        ranks.peers[0].end.fail(Error::new("broken before hello"));
        let mut events = Vec::new();
        ranks.message(
            0,
            Msg::AgentHello {
                rank: 1,
                world: 2,
                layout: vec![3; 16],
                gpu_uuid: vec![4; 16],
                agent_nonce: vec![5; 16],
            },
            &mut events,
        );
        assert!(matches!(
            events.as_slice(),
            [RankEvent::Lost { rank: 1, reason }] if reason.contains("bind")
        ));
    }

    #[test]
    fn send_window_and_open_peers_enforce_ownership_bounds_and_scoped_rollback() {
        let (zero1, mut agent1) = memory_links();
        let (zero2, _agent2) = memory_links();
        let mut ranks = Ranks::new(
            vec![zero1, zero2],
            make_three_rank_layout(),
            Identity {
                secret: [1; 32],
                nonce: [2; 16],
                fingerprint: [3; 16],
                gpus: vec![[4; 16]],
            },
        )
        .unwrap();
        agent1.expect(12, Duration::from_secs(2)).unwrap();
        attach_peer(&mut ranks, 0, wire::RankMode::RankShared);
        attach_peer(&mut ranks, 1, wire::RankMode::RankShared);
        let _ = recv_messages(&mut agent1, 1); // Bind

        let xfer1 = ranks
            .open(1, XferOwner::Put(1), rank::Open::default())
            .unwrap();
        let _ = recv_messages(&mut agent1, 1); // Open(xfer1)

        // rank 0 must not panic; wrong rank or unknown xfer must return false.
        assert!(!ranks.send_window(
            0,
            rank::Window {
                xfer: xfer1,
                spec: None,
                sums: None,
            },
        ));
        assert!(!ranks.send_window(
            2,
            rank::Window {
                xfer: xfer1,
                spec: None,
                sums: None,
            },
        ));
        assert!(!ranks.send_window(
            1,
            rank::Window {
                xfer: 999,
                spec: None,
                sums: None,
            },
        ));
        assert!(ranks.send_window(
            1,
            rank::Window {
                xfer: xfer1,
                spec: None,
                sums: None,
            },
        ));
        let _ = recv_messages(&mut agent1, 1); // Window

        // Exhausting xfer / query counters returns None / Err without wrapping.
        ranks.next_xfer = u64::MAX;
        assert!(
            ranks
                .open(1, XferOwner::Put(2), rank::Open::default())
                .is_none()
        );
        let mut opened_exhausted = Vec::new();
        let err = ranks
            .open_peers(
                XferOwner::Put(2),
                &[],
                rank::Open::default(),
                &mut opened_exhausted,
            )
            .unwrap_err();
        assert!(err.contains("exhausted"), "unexpected error: {err}");
        ranks.next_xfer = 10;
        ranks.next_query = u64::MAX;
        assert!(
            ranks
                .send_packed_query(XferOwner::Put(2), Vec::new())
                .is_err()
        );
        ranks.next_query = 0;

        // Attachment-mode mismatch rolls back rank 1 and sends Cancel over the wire.
        let mut opened_mode = Vec::new();
        let channels = vec![wire::RankChannel {
            rank: 2,
            channel: Some(wire::DataChannelRef::default()),
        }];
        let err = ranks
            .open_peers(
                XferOwner::Put(4),
                &channels,
                rank::Open::default(),
                &mut opened_mode,
            )
            .unwrap_err();
        assert!(
            err.contains("not attached in the granted mode"),
            "unexpected error: {err}"
        );
        assert_eq!(opened_mode.len(), 1);
        assert!(opened_mode[0].cancelled);
        let rolled_xfer = opened_mode[0].xfer;
        let msgs = recv_messages(&mut agent1, 2);
        assert!(matches!(msgs[0], Incoming::Message(Msg::Open(_))));
        assert!(matches!(
            msgs[1],
            Incoming::Message(Msg::Cancel { xfer }) if xfer == rolled_xfer
        ));

        // Scoped rollback on open_peers preserves caller's pre-existing PeerPart entries,
        // sends Cancel for newly opened rank 1, and distinguishes send failure from mode mismatch.
        let preexisting = PeerPart {
            rank: 9,
            xfer: 999,
            shared: true,
            done: None,
            done_at: None,
            excluded_wait: Duration::ZERO,
            quarantined: false,
            cancelled: false,
        };
        let mut opened = vec![preexisting];
        ranks.peers[1].end.fail(Error::new("broken link"));
        let err = ranks
            .open_peers(XferOwner::Put(3), &[], rank::Open::default(), &mut opened)
            .unwrap_err();
        assert!(
            err.contains("failed to send open"),
            "unexpected error: {err}"
        );
        assert!(
            !opened[0].cancelled,
            "pre-existing entry must not be cancelled"
        );
        assert!(
            opened[1].cancelled,
            "newly opened rank 1 must be rolled back"
        );
        let cancelled_xfer = opened[1].xfer;
        let msgs = recv_messages(&mut agent1, 2);
        assert!(matches!(msgs[0], Incoming::Message(Msg::Open(_))));
        assert!(matches!(
            msgs[1],
            Incoming::Message(Msg::Cancel { xfer }) if xfer == cancelled_xfer
        ));

        // close_all delivers Msg::Close to healthy peer links.
        ranks.close_all();
        let close_msgs = recv_messages(&mut agent1, 1);
        assert!(matches!(close_msgs[0], Incoming::Message(Msg::Close)));
    }

    #[test]
    fn lifecycle_guards_handle_close_with_open_work_terminal_suppression_and_filtering() {
        let (zero, _agent) = memory_links();
        let mut ranks = Ranks::new(
            vec![zero],
            make_two_rank_layout(),
            Identity {
                secret: [1; 32],
                nonce: [2; 16],
                fingerprint: [3; 16],
                gpus: vec![[4; 16]],
            },
        )
        .unwrap();

        // Attached while bound on rank 0 (instance_id is Some) but peer still Greeting -> Lost.
        let (z_early, _a_early) = memory_links();
        let mut early = Ranks::new(
            vec![z_early],
            make_two_rank_layout(),
            Identity {
                secret: [1; 32],
                nonce: [2; 16],
                fingerprint: [3; 16],
                gpus: vec![[4; 16]],
            },
        )
        .unwrap();
        early.bind([9; 16]);
        let mut early_events = Vec::new();
        early.message(
            0,
            Msg::Attached {
                manager_incarnation: 1,
                generation: 1,
                mode: wire::RankMode::RankShared as i32,
            },
            &mut early_events,
        );
        assert!(matches!(
            early_events.as_slice(),
            [RankEvent::Lost { rank: 1, .. }]
        ));

        // Detached before Hello is a protocol error -> Lost.
        let mut events = Vec::new();
        ranks.message(
            0,
            Msg::Detached {
                reason: "early".into(),
            },
            &mut events,
        );
        assert!(matches!(
            events.as_slice(),
            [RankEvent::Lost { rank: 1, .. }]
        ));
        // Subsequent messages after Lost are completely suppressed.
        events.clear();
        ranks.message(
            0,
            Msg::Disabled {
                reason: "late".into(),
            },
            &mut events,
        );
        ranks.lose(0, "dup".into(), &mut events);
        assert!(events.is_empty());

        // Detached after AgentHello but before bind() is also a protocol error -> Lost.
        let (zero, _agent) = memory_links();
        let mut ranks = Ranks::new(
            vec![zero],
            make_two_rank_layout(),
            Identity {
                secret: [1; 32],
                nonce: [2; 16],
                fingerprint: [3; 16],
                gpus: vec![[4; 16]],
            },
        )
        .unwrap();
        let mut events = Vec::new();
        ranks.message(
            0,
            Msg::AgentHello {
                rank: 1,
                world: 2,
                layout: vec![3; 16],
                gpu_uuid: vec![4; 16],
                agent_nonce: vec![5; 16],
            },
            &mut events,
        );
        assert!(events.is_empty());
        ranks.message(
            0,
            Msg::Detached {
                reason: "pre-bind".into(),
            },
            &mut events,
        );
        assert!(matches!(
            events.as_slice(),
            [RankEvent::Lost { rank: 1, .. }]
        ));

        // Unsupported attachment mode transitions to Lost.
        let (zero, _agent) = memory_links();
        let mut ranks = Ranks::new(
            vec![zero],
            make_two_rank_layout(),
            Identity {
                secret: [1; 32],
                nonce: [2; 16],
                fingerprint: [3; 16],
                gpus: vec![[4; 16]],
            },
        )
        .unwrap();
        let mut events = Vec::new();
        ranks.message(
            0,
            Msg::AgentHello {
                rank: 1,
                world: 2,
                layout: vec![3; 16],
                gpu_uuid: vec![4; 16],
                agent_nonce: vec![5; 16],
            },
            &mut events,
        );
        ranks.bind([6; 16]);
        ranks.message(
            0,
            Msg::Attached {
                manager_incarnation: 1,
                generation: 1,
                mode: wire::RankMode::Unspecified as i32,
            },
            &mut events,
        );
        assert!(matches!(
            events.as_slice(),
            [RankEvent::Lost { rank: 1, .. }]
        ));

        // Multi-rank filtering: wrong-rank completion, unknown xfer/query, duplicate Done,
        // WindowDone-after-Done, duplicate PackedReply, and Close with pending query.
        let (zero1, _agent1) = memory_links();
        let (zero2, _agent2) = memory_links();
        let mut ranks = Ranks::new(
            vec![zero1, zero2],
            make_three_rank_layout(),
            Identity {
                secret: [1; 32],
                nonce: [2; 16],
                fingerprint: [3; 16],
                gpus: vec![[4; 16]],
            },
        )
        .unwrap();
        attach_peer(&mut ranks, 0, wire::RankMode::RankShared);
        attach_peer(&mut ranks, 1, wire::RankMode::RankShared);
        let xfer1 = ranks
            .open(1, XferOwner::Put(1), rank::Open::default())
            .unwrap();
        let xfer1b = ranks
            .open(1, XferOwner::Put(2), rank::Open::default())
            .unwrap();
        let query = ranks
            .send_packed_query(XferOwner::Put(1), Vec::new())
            .unwrap();
        let mut events = Vec::new();

        // Wrong-rank completion (rank 2 claiming rank 1's xfer1) and unknown xfer/query filtered.
        ranks.message(
            1,
            Msg::WindowDone {
                xfer: xfer1,
                index: 0,
                ok: true,
                error: String::new(),
                sums: None,
                excluded_wait: Duration::ZERO,
            },
            &mut events,
        );
        ranks.message(
            1,
            Msg::Done {
                xfer: xfer1,
                ok: true,
                error: String::new(),
                quarantined: false,
                excluded_wait: Duration::ZERO,
            },
            &mut events,
        );
        ranks.message(
            0,
            Msg::PackedReply {
                query: 999,
                ok: true,
                error: String::new(),
                entries: Vec::new(),
            },
            &mut events,
        );
        assert!(events.is_empty());

        // First PackedReply from rank 1 passes; duplicate from rank 1 is ignored.
        ranks.message(
            0,
            Msg::PackedReply {
                query,
                ok: true,
                error: String::new(),
                entries: Vec::new(),
            },
            &mut events,
        );
        ranks.message(
            0,
            Msg::PackedReply {
                query,
                ok: true,
                error: String::new(),
                entries: Vec::new(),
            },
            &mut events,
        );
        assert_eq!(events.len(), 1);
        assert!(matches!(
            events[0],
            RankEvent::PackedReply {
                rank: 1,
                query: q,
                ..
            } if q == query
        ));
        events.clear();

        // Rank 2 closes while `query` is still pending for rank 2 -> surfaces Lost!
        ranks.message(1, Msg::Close, &mut events);
        assert!(matches!(
            events.as_slice(),
            [RankEvent::Lost { rank: 2, reason }] if reason.contains("work was open")
        ));
        events.clear();

        // Repeated Detached emits exactly one Detached event.
        ranks.message(
            0,
            Msg::Detached {
                reason: "d1".into(),
            },
            &mut events,
        );
        ranks.message(
            0,
            Msg::Detached {
                reason: "d2".into(),
            },
            &mut events,
        );
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], RankEvent::Detached));
        events.clear();

        // Partially drained multi-transfer batch: Done(xfer1), duplicate Done(xfer1),
        // WindowDone-after-Done(xfer1), then Close while xfer1b is still open -> emits Done(xfer1)
        // once plus Lost, suppressing duplicate Done and post-Done WindowDone.
        ranks.process_incoming(
            0,
            vec![
                Incoming::Message(Msg::Done {
                    xfer: xfer1,
                    ok: true,
                    error: String::new(),
                    quarantined: false,
                    excluded_wait: Duration::ZERO,
                }),
                Incoming::Message(Msg::Done {
                    xfer: xfer1,
                    ok: true,
                    error: String::new(),
                    quarantined: false,
                    excluded_wait: Duration::ZERO,
                }),
                Incoming::Message(Msg::WindowDone {
                    xfer: xfer1,
                    index: 0,
                    ok: true,
                    error: String::new(),
                    sums: None,
                    excluded_wait: Duration::ZERO,
                }),
                Incoming::Message(Msg::Close),
                // Any message after Close/Lost in the same batch is suppressed.
                Incoming::Message(Msg::Done {
                    xfer: xfer1b,
                    ok: true,
                    error: String::new(),
                    quarantined: false,
                    excluded_wait: Duration::ZERO,
                }),
            ],
            &mut events,
        );
        assert_eq!(events.len(), 2);
        assert!(matches!(events[0], RankEvent::Done { xfer, .. } if xfer == xfer1));
        assert!(matches!(
            &events[1],
            RankEvent::Lost { rank: 1, reason } if reason.contains("work was open")
        ));

        // Deterministic same-batch idle Close followed by a trailing Disabled message stays quiet
        // and suppresses the trailing message in the same batch.
        let (zero, _agent) = memory_links();
        let mut ranks = Ranks::new(
            vec![zero],
            make_two_rank_layout(),
            Identity {
                secret: [1; 32],
                nonce: [2; 16],
                fingerprint: [3; 16],
                gpus: vec![[4; 16]],
            },
        )
        .unwrap();
        attach_peer(&mut ranks, 0, wire::RankMode::RankShared);
        let mut batch_events = Vec::new();
        ranks.process_incoming(
            0,
            vec![
                Incoming::Message(Msg::Close),
                Incoming::Message(Msg::Disabled {
                    reason: "after-close".into(),
                }),
            ],
            &mut batch_events,
        );
        assert!(matches!(ranks.peers[0].state, State::Lost));
        assert!(
            batch_events.is_empty(),
            "idle Close must stay quiet: {batch_events:?}"
        );

        // Deterministic same-batch Done + Close for every open transfer stays quiet.
        let (zero, _agent) = memory_links();
        let mut ranks = Ranks::new(
            vec![zero],
            make_two_rank_layout(),
            Identity {
                secret: [1; 32],
                nonce: [2; 16],
                fingerprint: [3; 16],
                gpus: vec![[4; 16]],
            },
        )
        .unwrap();
        attach_peer(&mut ranks, 0, wire::RankMode::RankShared);
        let xfer = ranks
            .open(1, XferOwner::Put(5), rank::Open::default())
            .unwrap();
        let mut batch_events = Vec::new();
        ranks.process_incoming(
            0,
            vec![
                Incoming::Message(Msg::Done {
                    xfer,
                    ok: true,
                    error: String::new(),
                    quarantined: false,
                    excluded_wait: Duration::ZERO,
                }),
                Incoming::Message(Msg::Close),
            ],
            &mut batch_events,
        );
        assert!(matches!(ranks.peers[0].state, State::Lost));
        assert_eq!(batch_events.len(), 1);
        assert!(matches!(batch_events[0], RankEvent::Done { xfer: x, .. } if x == xfer));

        // Split delivery across real Ranks::poll() calls with normal forget(xfer) bookkeeping:
        // Done arrives and is forgotten, then Close arrives quietly on a subsequent poll.
        let (zero, mut agent) = memory_links();
        let mut ranks = Ranks::new(
            vec![zero],
            make_two_rank_layout(),
            Identity {
                secret: [1; 32],
                nonce: [2; 16],
                fingerprint: [3; 16],
                gpus: vec![[4; 16]],
            },
        )
        .unwrap();
        attach_peer(&mut ranks, 0, wire::RankMode::RankShared);
        let xfer = ranks
            .open(1, XferOwner::Put(6), rank::Open::default())
            .unwrap();
        assert!(agent.send_rank(Msg::Done {
            xfer,
            ok: true,
            error: String::new(),
            quarantined: false,
            excluded_wait: Duration::ZERO,
        }));
        let mut saw_done = false;
        for _ in 0..200 {
            for ev in ranks.poll() {
                if matches!(ev, RankEvent::Done { xfer: x, .. } if x == xfer) {
                    ranks.forget(xfer);
                    saw_done = true;
                }
            }
            if saw_done {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(saw_done);
        assert!(agent.send_rank(Msg::Close));
        let mut close_events = Vec::new();
        for _ in 0..200 {
            close_events.extend(ranks.poll());
            if matches!(ranks.peers[0].state, State::Lost) {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(matches!(ranks.peers[0].state, State::Lost));
        assert!(close_events.is_empty());
    }

    #[test]
    fn collect_export_pages_validates_cardinality_skip_and_bounds() {
        let make_rec = |pages: u32| wire::Record {
            pages,
            ..Default::default()
        };
        let make_node = |ids: &[u32]| crate::ExportNode {
            key: crate::PrefixKey {
                consumed_tokens: 64,
                digest: [1; 16],
            },
            pages: ids.iter().copied().map(crate::PageId).collect(),
        };

        // Host-tier export (`chain = None`) returns an empty page list regardless of records.
        assert_eq!(collect_export_pages(&[make_rec(2)], None).unwrap(), vec![]);

        // Multi-node chain skips `skip_pages` ONLY on node 0, never on subsequent nodes.
        let chain = crate::ExportChain {
            nodes: vec![make_node(&[10, 11, 12]), make_node(&[20, 21])],
            skip_pages: 1,
            row: None,
        };
        let records = [make_rec(2), make_rec(2)];
        assert_eq!(
            collect_export_pages(&records, Some(&chain)).unwrap(),
            vec![11, 12, 20, 21]
        );

        // Node/record cardinality mismatch fails closed (both directions).
        assert!(
            collect_export_pages(&[make_rec(2)], Some(&chain))
                .unwrap_err()
                .contains("counts differ")
        );
        assert!(
            collect_export_pages(&[make_rec(2), make_rec(2), make_rec(1)], Some(&chain))
                .unwrap_err()
                .contains("counts differ")
        );

        // Insufficient pages on a node (including overflow-safe skip + count) fails closed.
        let short_records = [make_rec(2), make_rec(3)];
        assert!(
            collect_export_pages(&short_records, Some(&chain))
                .unwrap_err()
                .contains("fewer pages")
        );
        let overflow_chain = crate::ExportChain {
            nodes: vec![make_node(&[10])],
            skip_pages: u32::MAX,
            row: None,
        };
        assert!(
            collect_export_pages(&[make_rec(u32::MAX)], Some(&overflow_chain))
                .unwrap_err()
                .contains("fewer pages")
        );
    }
}
