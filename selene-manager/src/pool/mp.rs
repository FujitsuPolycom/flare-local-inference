/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Multi-process instances in claims: peer participants, their data-channel legs, the
//! assembly pass and the in-order delivery of windows.
//!
//! The bookkeeping that is the same for every claim stays in `claims.rs`; what a rank adds
//! lives here. A claim whose requester is a multi-process instance has one *leg* per peer
//! rank in channel mode, which carries only that rank's slices, and one *participant* per
//! peer rank in shared mode, which reads its slices out of the manager's windows in place
//! and answers for itself under its own process identity.

use super::{
    claims::{Channel, ClaimKey, Owner, Participant, Party, Phase, attest, party_state},
    core::{ChanOwner, Core, Event, ProcKey},
    pass::{PassError, PassJob, PassOut},
};
use crate::{
    data::channel,
    proto::v2::{self, server_message::M},
};
use flare_selene::shared::region::Region;
use flare_selene::shared::{SliceLayout, SliceSums};
use std::{collections::BTreeMap, sync::Arc, time::Instant};

/// A peer rank that reads or writes the manager's windows in place.
pub struct MpPeer {
    pub rank: u32,
    /// The agent's own identity: what it may still be touching is its own obligation.
    pub proc: ProcKey,
    pub shared: bool,
}

/// One side (requester or source) of a claim that is a multi-process instance.
pub struct MpSide {
    pub layout: Arc<SliceLayout>,
    /// Ranks `1..world`, in order.
    pub peers: Vec<MpPeer>,
}

pub fn rank_sums(sums: Vec<v2::RankSums>) -> Vec<(usize, SliceSums)> {
    sums.into_iter()
        .map(|s| {
            (
                s.rank as usize,
                SliceSums {
                    pages: s.page_xxh3,
                    row: s.has_row.then_some(s.row_xxh3),
                },
            )
        })
        .collect()
}

pub fn accept_parts(
    stated: &mut Vec<Option<SliceSums>>,
    writers: &mut u64,
    parts: Vec<(usize, SliceSums)>,
    slot: u32,
    pages: u32,
    row: bool,
) -> Result<Option<Vec<SliceSums>>, ()> {
    let bit = 1u64.checked_shl(slot).ok_or(())?;
    if *writers & bit == 0 {
        return Ok(None);
    }
    // Validate the entire batch and final coverage before mutating `stated` or `writers`.
    let mut seen_ranks = std::collections::BTreeSet::new();
    for (rank, sums) in &parts {
        if sums.pages.len() != pages as usize || sums.row.is_some() != row {
            return Err(());
        }
        if !matches!(stated.get(*rank), Some(None)) || !seen_ranks.insert(*rank) {
            return Err(());
        }
    }
    let next_writers = *writers & !bit;
    if next_writers == 0 {
        let missing = stated.iter().filter(|entry| entry.is_none()).count();
        if seen_ranks.len() != missing {
            return Err(());
        }
    }
    for (rank, sums) in parts {
        stated[rank] = Some(sums);
    }
    *writers = next_writers;
    if *writers != 0 {
        return Ok(None);
    }
    stated
        .drain(..)
        .collect::<Option<Vec<_>>>()
        .map(Some)
        .ok_or(())
}

/// One root or peer data-channel leg, on the source or requester side.
pub struct Leg {
    pub rank: u32,
    /// The leg of the claim's source (a put-kind transfer) rather than its requester.
    pub source: bool,
    pub ch: Channel,
}

/// Windows are delivered in index order whatever order their passes finish in.
#[derive(Default)]
pub struct Delivery {
    pub next: u32,
    pub ready: BTreeMap<u32, Vec<SliceSums>>,
}

/// What a claim tracks for multi-process instances.
pub struct MpState {
    pub req: MpSide,
    pub src: MpSide,
    pub deliver: Delivery,
    /// Passes running on the claim's windows: they read manager memory, so the windows are
    /// not reclaimed until they are over.
    pub passes: u32,
}

impl MpSide {
    pub fn whole(layout: &SliceLayout) -> Self {
        Self {
            layout: Arc::new(layout.whole()),
            peers: Vec::new(),
        }
    }
}

impl MpState {
    pub fn new(req: MpSide, src: MpSide) -> Self {
        Self {
            req,
            src,
            deliver: Delivery::default(),
            passes: 0,
        }
    }
}

impl Core {
    /// The multi-process side of a claim for the session `sid`: one participant per peer
    /// rank, and a leg opened for each that is in channel mode.
    pub(super) fn mp_side(
        &mut self,
        sid: u64,
        owner: &dyn Fn(usize) -> ChanOwner,
        kind: channel::Kind,
        legs: &mut Vec<Leg>,
    ) -> Result<MpSide, v2::ClaimReason> {
        let Some(session) = self.sessions.get(&sid) else {
            return Err(v2::ClaimReason::RanksDetached);
        };
        let world = session.ranks.as_ref().map_or(1, |r| r.world);
        if world > u64::BITS {
            return Err(v2::ClaimReason::NoWindows);
        }
        let (instance, rank0) = (session.instance, session.nonce);
        let layout = self.requester_slices(sid);
        let initial_legs = legs.len();
        let mut peers = Vec::new();
        for rank in 1..world {
            let Some(agent) = self.agents.values().find(|a| {
                a.instance == instance && a.rank0 == rank0 && a.rank == rank && !a.drain_only
            }) else {
                self.discard_legs(legs.drain(initial_legs..).map(|l| l.ch));
                return Err(v2::ClaimReason::RanksDetached);
            };
            let shared = agent.mode == v2::RankMode::RankShared;
            let proc = agent.proc();
            if !shared {
                match self.open_leg(kind, layout.clone(), rank as usize) {
                    Ok(ch) => {
                        self.channels.insert(ch.transfer, owner(legs.len()));
                        legs.push(Leg {
                            rank,
                            source: kind == channel::Kind::Put,
                            ch,
                        });
                    }
                    Err(_) => {
                        self.discard_legs(legs.drain(initial_legs..).map(|l| l.ch));
                        return Err(v2::ClaimReason::NoWindows);
                    }
                }
            }
            peers.push(MpPeer { rank, proc, shared });
        }
        Ok(MpSide { layout, peers })
    }

    /// Drop legs that no one has connected to.
    pub(super) fn discard_legs(&mut self, legs: impl IntoIterator<Item = Channel>) {
        for leg in legs {
            self.channels.remove(&leg.transfer);
            if let Some(hub) = &self.cfg.channel {
                hub.stop(leg.transfer);
                hub.forget(leg.transfer);
            }
        }
    }

    /// The channels the requester's peers in channel mode dial, for `ClaimGranted`.
    pub(super) fn rank_channels(&self, key: ClaimKey) -> Vec<v2::RankChannel> {
        self.rank_channels_of(key, false)
    }

    /// The channels the peers of the requester (`source` false) or of the source (true) dial.
    pub(super) fn rank_channels_of(&self, key: ClaimKey, source: bool) -> Vec<v2::RankChannel> {
        let (Some(claim), Some(hub)) = (self.claims.get(&key), self.cfg.channel.as_ref()) else {
            return Vec::new();
        };
        claim
            .legs
            .iter()
            .filter(|leg| leg.rank != 0)
            .filter(|leg| leg.source == source)
            .map(|leg| v2::RankChannel {
                rank: leg.rank,
                channel: Some(super::channel_ref(hub, &leg.ch.token)),
            })
            .collect()
    }

    /// A window is whole in the manager's memory and its source has stated its checksums.
    /// Single-rank windows enter ordered delivery directly; multi-process raw windows run
    /// through the assembly pass first.
    pub(super) fn window_arrived(&mut self, key: ClaimKey, index: usize, stated: Vec<SliceSums>) {
        let Some(claim) = self.claims.get_mut(&key) else {
            return;
        };
        if claim.is_terminal() {
            return;
        }
        let Some(window) = claim.windows.get(index) else {
            return self.finish(key, v2::ClaimState::Failed, v2::ClaimReason::CopyError);
        };
        let Ok(index_u32) = u32::try_from(index) else {
            return self.finish(key, v2::ClaimState::Failed, v2::ClaimReason::CopyError);
        };
        if index_u32 < claim.mp.deliver.next || claim.mp.deliver.ready.contains_key(&index_u32) {
            return;
        }
        claim.last_progress = Instant::now();
        let single_rank = claim.mp.req.layout.world() == 1 && claim.mp.src.layout.world() == 1;
        if window.packed.is_some() {
            let sums = vec![
                SliceSums {
                    pages: vec![],
                    row: None,
                };
                claim.mp.req.layout.world()
            ];
            claim.mp.deliver.ready.insert(index_u32, sums);
            return self.drain_deliver(key);
        }
        if single_rank {
            claim.mp.deliver.ready.insert(index_u32, stated);
            return self.drain_deliver(key);
        }
        let Some(regions) = self.cfg.regions.clone() else {
            eprintln!("selene: a multi-process claim needs the manager's regions");
            return self.finish(key, v2::ClaimState::Failed, v2::ClaimReason::CopyError);
        };
        let Some(region) = u8::try_from(window.region).ok().and_then(Region::from_u8) else {
            return self.finish(key, v2::ClaimState::Failed, v2::ClaimReason::CopyError);
        };
        let Some(next_passes) = claim.mp.passes.checked_add(1) else {
            return self.finish(key, v2::ClaimState::Failed, v2::ClaimReason::CopyError);
        };
        let layout = if claim.mp.req.layout.world() > 1 {
            &claim.mp.req.layout
        } else {
            &claim.mp.src.layout
        }
        .clone();
        let (pages, row) = (window.plan.page_count, window.plan.row);
        let (stated_slices, stated_whole) = if claim.mp.src.layout.world() > 1 {
            (Some(stated), None)
        } else {
            (None, stated.into_iter().next())
        };
        let job = PassJob {
            regions,
            region,
            offset: window.offset,
            pages,
            row,
            layout,
            stated_slices,
            stated_whole,
        };
        claim.mp.passes = next_passes;
        let events = self.self_tx.clone();
        tokio::task::spawn_blocking(move || {
            let result = super::pass::run(job);
            let _ = events.blocking_send(Event::Pass {
                key,
                index: index_u32,
                result,
            });
        });
    }

    /// Each accessor states its rank slices once, for both exports and puts.
    pub(super) fn window_parts(
        &mut self,
        owner: ChanOwner,
        index: u32,
        parts: Vec<(usize, SliceSums)>,
        slot: u32,
    ) {
        let fields = match owner {
            ChanOwner::Source(key) => self.claims.get_mut(&key).and_then(|c| {
                let w = c.windows.get_mut(index as usize)?;
                let packed = w.packed.is_some();
                (w.phase == Phase::SourceWrite).then_some((
                    &mut w.stated,
                    &mut w.writers,
                    &mut w.arrived,
                    if packed { 0 } else { w.plan.page_count },
                    if packed { false } else { w.plan.row },
                ))
            }),
            ChanOwner::Put(key) => self.puts.get_mut(&key).and_then(|r| {
                if r.phase != super::store_bridge::PutPhase::Open {
                    return None;
                }
                let packed = r.packed;
                let w = r.mp.windows.get_mut(&index)?;
                Some((
                    &mut w.stated,
                    &mut w.writers,
                    &mut w.arrived,
                    if packed { 0 } else { w.pages },
                    if packed { false } else { w.row },
                ))
            }),
            _ => None,
        };
        let Some((stated, writers, arrived, pages, row)) = fields else {
            return;
        };
        if *arrived {
            return;
        }
        let sums = match accept_parts(stated, writers, parts, slot, pages, row) {
            Ok(Some(sums)) => sums,
            Ok(None) => return,
            Err(()) => {
                return match owner {
                    ChanOwner::Source(key) => {
                        self.finish(key, v2::ClaimState::Failed, v2::ClaimReason::CopyError)
                    }
                    ChanOwner::Put(key) => self.put_fail_by_key(
                        key,
                        v2::Reason::Invalid,
                        "a rank's slice checksums do not fit its window",
                    ),
                    _ => unreachable!(),
                };
            }
        };
        *arrived = true;
        match owner {
            ChanOwner::Source(key) => {
                let claim = self.claims.get(&key).unwrap();
                if claim.is_terminal() {
                    // Keep the window in SourceWrite so reclaim() releases its extent only
                    // after every source holder and in-flight pass has drained.
                    self.reclaim(key);
                } else {
                    self.window_arrived(key, index as usize, sums);
                }
            }
            ChanOwner::Put(key) => self.put_window_arrived(key, index, sums),
            _ => unreachable!(),
        }
    }

    /// A pass finished.
    pub(super) fn pass_done(
        &mut self,
        key: ClaimKey,
        index: u32,
        result: Result<PassOut, PassError>,
    ) {
        let Some(claim) = self.claims.get_mut(&key) else {
            return;
        };
        claim.mp.passes = claim.mp.passes.saturating_sub(1);
        if claim.is_terminal() {
            // Nobody wants the window now; its memory is free once the pass is over.
            return self.reclaim(key);
        }
        match result {
            Ok(out) => {
                if index < claim.mp.deliver.next || claim.mp.deliver.ready.contains_key(&index) {
                    return;
                }
                claim.last_progress = Instant::now();
                let sums = if claim.mp.req.layout.world() == 1 {
                    vec![out.whole]
                } else {
                    out.slices
                };
                claim.mp.deliver.ready.insert(index, sums);
            }
            Err(PassError::Mismatch(why)) => {
                eprintln!("selene: claim {}: {why}", key.2);
                return self.finish(key, v2::ClaimState::Failed, v2::ClaimReason::Checksum);
            }
            Err(PassError::Io(why)) => {
                eprintln!("selene: claim {}: the assembly pass failed: {why}", key.2);
                return self.finish(key, v2::ClaimState::Failed, v2::ClaimReason::CopyError);
            }
        }
        self.drain_deliver(key);
    }

    /// Release completed windows (raw and packed alike) strictly in window-index order.
    fn drain_deliver(&mut self, key: ClaimKey) {
        loop {
            let Some(claim) = self.claims.get_mut(&key) else {
                return;
            };
            if claim.is_terminal() {
                return;
            }
            let next = claim.mp.deliver.next;
            let Some(sums) = claim.mp.deliver.ready.remove(&next) else {
                return;
            };
            let Some(next_after) = next.checked_add(1) else {
                return self.finish(key, v2::ClaimState::Failed, v2::ClaimReason::CopyError);
            };
            claim.mp.deliver.next = next_after;
            self.deliver(key, next as usize, sums);
        }
    }

    /// Deliver a filled window through the requester's session and rank channels.
    pub(super) fn deliver(&mut self, key: ClaimKey, index: usize, sums: Vec<SliceSums>) {
        let Some(claim) = self.claims.get_mut(&key) else {
            return;
        };
        if index >= claim.windows.len() {
            return self.finish(key, v2::ClaimState::Failed, v2::ClaimReason::CopyError);
        }
        let layout = claim.mp.req.layout.clone();
        let shared_ranks: Vec<_> = std::iter::once(0)
            .chain(
                claim
                    .mp
                    .req
                    .peers
                    .iter()
                    .filter(|p| p.shared)
                    .map(|p| p.rank),
            )
            .collect();
        let spec = claim.spec(index);
        let Some(region) = u8::try_from(spec.region).ok().and_then(Region::from_u8) else {
            return self.finish(key, v2::ClaimState::Failed, v2::ClaimReason::CopyError);
        };
        let mut leg_windows = Vec::new();
        if self.cfg.channel.is_some() {
            for leg in claim.legs.iter().filter(|leg| !leg.source) {
                let rank = leg.rank as usize;
                let Ok(shape) = super::claims::shape_for(&spec, &layout, rank, false) else {
                    return self.finish(key, v2::ClaimState::Failed, v2::ClaimReason::CopyError);
                };
                if sums.get(rank).is_none() {
                    return self.finish(key, v2::ClaimState::Failed, v2::ClaimReason::CopyError);
                }
                leg_windows.push((leg.ch.transfer, rank, shape));
            }
        }
        let channel = claim.channel().is_some();
        if !channel {
            let sums_ok = if layout.world() > 1 {
                shared_ranks
                    .iter()
                    .all(|&rank| sums.get(rank as usize).is_some())
            } else {
                !sums.is_empty()
            };
            if !sums_ok {
                return self.finish(key, v2::ClaimState::Failed, v2::ClaimReason::CopyError);
            }
        }
        let window = &mut claim.windows[index];
        window.phase = Phase::RequesterRead;
        window.readers = 1 | leg_readers(&claim.legs);
        window.arrived = true;
        claim.state = v2::ClaimState::Granted;
        claim.last_progress = Instant::now();
        let sid = claim.requester_sid;
        if let Some(hub) = &self.cfg.channel {
            for (transfer, rank, shape) in leg_windows {
                hub.push_window(
                    transfer,
                    channel::WindowOut {
                        packed: spec.packed.clone(),
                        shape,
                        page_xxh3: sums[rank].pages.clone(),
                        row_xxh3: sums[rank].row.unwrap_or(0),
                        region,
                        offset: spec.offset,
                    },
                );
            }
        }
        if !channel {
            let mut message = v2::WindowReady {
                claim_id: key.2,
                window: Some(spec),
                ..Default::default()
            };
            if layout.world() > 1 {
                message.rank_sums = shared_ranks
                    .into_iter()
                    .map(|rank| v2::RankSums {
                        rank,
                        page_xxh3: sums[rank as usize].pages.clone(),
                        row_xxh3: sums[rank as usize].row.unwrap_or(0),
                        has_row: sums[rank as usize].row.is_some(),
                    })
                    .collect();
            } else {
                let whole = sums.into_iter().next().unwrap();
                message.page_xxh3 = whole.pages;
                message.row_xxh3 = whole.row.unwrap_or(0);
                message.has_row = whole.row.is_some();
            }
            self.send(sid, M::WindowReady(message));
        }
        self.finish_req_legs_if_delivered(key);
    }

    /// Once every window is on its way, each leg ends its transfer after the ones queued.
    pub(super) fn finish_req_legs_if_delivered(&mut self, key: ClaimKey) {
        let Some(claim) = self.claims.get(&key) else {
            return;
        };
        if claim.is_terminal() {
            return;
        }
        let all = claim
            .windows
            .iter()
            .all(|w| !matches!(w.phase, Phase::Unissued | Phase::SourceWrite));
        // The store may drain before its windows' assembly passes finish.
        let store_pending = claim.manager.is_some()
            && party_state(&claim.parties, Owner::Store) != Party::Drained;
        if !all || claim.windows.is_empty() || store_pending {
            return;
        }
        if let Some(hub) = &self.cfg.channel {
            for leg in claim.legs.iter().filter(|leg| !leg.source) {
                hub.finish(leg.ch.transfer);
            }
        }
    }
}

/// A window of a put, while its ranks fill it.
pub struct PutWin {
    pub region: Region,
    /// The record-relative page this window's pages start at.
    pub first_page: u32,
    pub offset: u64,
    pub pages: u32,
    pub row: bool,
    /// Writers still to report, one bit per accessor like a claim window's.
    pub writers: u64,
    pub stated: Vec<Option<SliceSums>>,
    pub arrived: bool,
}

/// What a put adds when its writer is a multi-process instance.
pub struct PutMp {
    pub layout: Arc<SliceLayout>,
    pub peers: Vec<MpPeer>,
    pub windows: BTreeMap<u32, PutWin>,
    /// Passes running on the put's windows.
    pub passes: u32,
    /// The whole-page checksums the passes computed, by record page, and the row's: what
    /// the record keeps, whatever the ranks' own checksums were.
    pub whole: Vec<Option<u64>>,
    pub row: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        arena::Arena,
        pool::{
            PoolConfig,
            claims::{Claim, Win},
            core::OpenPeer,
            windows::PlannedWindow,
        },
    };
    use flare_selene::shared::{Geometry, RankPlanes};
    use std::time::Duration;
    use tokio::sync::mpsc;

    fn test_layout(world: usize) -> Arc<SliceLayout> {
        Arc::new(
            SliceLayout::new(&Geometry {
                page_tokens: 64,
                ranks: vec![
                    RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096,
                    };
                    world
                ],
                page_record_bytes: (world * 4096) as u64,
                row_record_bytes: (world * 4096) as u64,
            })
            .unwrap(),
        )
    }

    fn open_core_and_session(
        world: u32,
    ) -> (
        Core,
        u64,
        mpsc::Receiver<v2::ServerMessage>,
        Arc<SliceLayout>,
    ) {
        let (mut core, _handle, _events) = Core::new(
            PoolConfig::default(),
            v2::SharedMemory::default(),
            Arena::new(1 << 20).unwrap(),
            None,
        );
        let (tx, mut rx) = mpsc::channel(64);
        let sid = core
            .open(
                OpenPeer {
                    unix: true,
                    pid: std::process::id(),
                    uid: core.euid,
                    gid: core.egid,
                    pidfd: None,
                },
                v2::OpenSession {
                    manager_incarnation: core.incarnation,
                    instance_id: vec![1; 16],
                    process_nonce: vec![2; 16],
                    scope: Some(v2::Scope {
                        model_identity: vec![3; 32],
                        layout_fingerprint: vec![4; 16],
                        geometry: Some(v2::Geometry {
                            page_tokens: 64,
                            ranks: vec![
                                v2::RankPlanes {
                                    plane_bytes: vec![4096],
                                    row_bytes: 4096,
                                };
                                world as usize
                            ],
                            page_record_bytes: u64::from(world) * 4096,
                            row_record_bytes: u64::from(world) * 4096,
                        }),
                    }),
                    rank_secret: if world > 1 { vec![9; 32] } else { Vec::new() },
                    ..Default::default()
                },
                tx,
            )
            .unwrap();
        assert!(matches!(rx.try_recv().unwrap().m, Some(M::Opened(_))));
        let layout = test_layout(world as usize);
        (core, sid, rx, layout)
    }

    fn test_window(index: u32, writers: u64, world: usize) -> Win {
        Win {
            packed: None,
            plan: PlannedWindow {
                index,
                record: 0,
                length: (world * 4096) as u64,
                first_page: index,
                page_count: 1,
                row: false,
            },
            region: v2::Region::Staging as i32,
            offset: u64::from(index) * 4096,
            phase: Phase::SourceWrite,
            extent: None,
            readers: 0,
            writers,
            stated: vec![None; world],
            arrived: false,
        }
    }

    #[test]
    fn duplicate_rank_statements_cannot_complete_a_window() {
        let sums = SliceSums {
            pages: vec![7],
            row: None,
        };
        let mut stated = vec![None];
        let mut writers = 1;
        assert!(
            accept_parts(
                &mut stated,
                &mut writers,
                vec![(0, sums.clone()), (0, sums)],
                0,
                1,
                false
            )
            .is_err()
        );
        assert_eq!(writers, 1, "a rejected batch must not discharge its writer");
        assert_eq!(
            stated,
            vec![None],
            "a rejected batch must not partially mutate stated checksums"
        );
    }

    #[test]
    fn accept_parts_is_atomic_on_partial_batch_error_and_incomplete_final_writer() {
        let good = SliceSums {
            pages: vec![11],
            row: None,
        };
        let bad_pages = SliceSums {
            pages: vec![11, 22],
            row: None,
        };

        // Partial batch with valid rank 0 followed by malformed rank 1 must not mutate stated[0].
        let mut stated = vec![None, None];
        let mut writers = 0b11u64;
        assert!(
            accept_parts(
                &mut stated,
                &mut writers,
                vec![(0, good.clone()), (1, bad_pages)],
                0,
                1,
                false,
            )
            .is_err()
        );
        assert_eq!(stated, vec![None, None]);
        assert_eq!(writers, 0b11);

        // Final writer that leaves rank 1 uncovered must neither clear writers nor drain stated.
        let mut final_stated = vec![None, None];
        let mut final_writers = 0b01u64;
        assert!(
            accept_parts(
                &mut final_stated,
                &mut final_writers,
                vec![(0, good.clone())],
                0,
                1,
                false,
            )
            .is_err()
        );
        assert_eq!(final_stated, vec![None, None]);
        assert_eq!(final_writers, 0b01);

        // Out-of-range writer slot fails closed without mutating state.
        assert!(accept_parts(&mut final_stated, &mut final_writers, vec![], 64, 1, false).is_err());
        assert_eq!(final_writers, 0b01);

        // Already-cleared writer bit is a no-op returning Ok(None).
        assert_eq!(
            accept_parts(&mut final_stated, &mut final_writers, vec![], 1, 1, false),
            Ok(None)
        );

        // Valid multi-writer completion populates both ranks and drains stated on the last writer.
        let mut ok_stated = vec![None, None];
        let mut ok_writers = 0b11u64;
        assert_eq!(
            accept_parts(
                &mut ok_stated,
                &mut ok_writers,
                vec![(0, good.clone())],
                0,
                1,
                false,
            ),
            Ok(None)
        );
        assert_eq!(ok_writers, 0b10);
        let done = accept_parts(
            &mut ok_stated,
            &mut ok_writers,
            vec![(1, good.clone())],
            1,
            1,
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(done, vec![good.clone(), good]);
        assert_eq!(ok_writers, 0);
    }

    #[test]
    fn terminal_claim_window_parts_preserves_source_write_until_source_drains() {
        let (mut core, sid, _rx, layout) = open_core_and_session(1);
        let key: ClaimKey = ([1; 16], [2; 16], 10);
        let mut claim = Claim::new_for_test(
            key,
            sid,
            MpState::new(MpSide::whole(&layout), MpSide::whole(&layout)),
            &core.cfg.limits,
        );
        let source_proc = (core.sessions[&sid].instance, core.sessions[&sid].nonce);
        claim.state = v2::ClaimState::Failed;
        claim.parties.push(Participant {
            owner: Owner::Proc(source_proc),
            source: true,
            memory: true,
            state: Party::Pending,
            quarantine_logged: false,
        });
        let mut win = test_window(0, 1, 1);
        let ext = core.staging.allocate(4096).unwrap();
        win.extent = Some(crate::store::WindowHold::new(Arc::new(ext)));
        claim.windows.push(win);
        core.claims.insert(key, claim);

        // A late source window completion on a terminal claim must leave the window in
        // SourceWrite with its extent retained while the source holder is still unfenced.
        core.window_parts(
            ChanOwner::Source(key),
            0,
            vec![(
                0,
                SliceSums {
                    pages: vec![42],
                    row: None,
                },
            )],
            0,
        );
        let after_parts = &core.claims[&key];
        assert_eq!(after_parts.windows[0].phase, Phase::SourceWrite);
        assert!(
            after_parts.windows[0].extent.is_some(),
            "terminal window_parts must not bypass source fencing"
        );

        // Once the source participant drains, reclaim() frees the window and its extent.
        let claim = core.claims.get_mut(&key).unwrap();
        attest(
            &mut claim.parties,
            Owner::Proc(source_proc),
            Party::Drained,
            false,
        );
        core.reclaim(key);
        let after_drain = &core.claims[&key];
        assert_eq!(after_drain.windows[0].phase, Phase::Free);
        assert!(after_drain.windows[0].extent.is_none());
    }

    #[test]
    fn single_rank_windows_deliver_strictly_in_index_order_and_advance_progress() {
        let (mut core, sid, mut rx, layout) = open_core_and_session(1);
        let key: ClaimKey = ([1; 16], [2; 16], 20);
        let mut claim = Claim::new_for_test(
            key,
            sid,
            MpState::new(MpSide::whole(&layout), MpSide::whole(&layout)),
            &core.cfg.limits,
        );
        let old = Instant::now() - Duration::from_secs(30);
        claim.last_progress = old;
        claim.windows.push(test_window(0, 1, 1));
        claim.windows.push(test_window(1, 1, 1));
        core.claims.insert(key, claim);

        // Window 1 arrives before window 0: must be buffered (not delivered out of order)
        // while still advancing last_progress.
        core.window_arrived(
            key,
            1,
            vec![SliceSums {
                pages: vec![101],
                row: None,
            }],
        );
        assert!(core.claims[&key].last_progress > old);
        assert!(rx.try_recv().is_err(), "window 1 must wait for window 0");
        assert_eq!(core.claims[&key].mp.deliver.next, 0);
        assert!(core.claims[&key].mp.deliver.ready.contains_key(&1));

        // Window 0 arrives via window_parts: both windows are delivered in strict index order [0, 1].
        core.window_parts(
            ChanOwner::Source(key),
            0,
            vec![(
                0,
                SliceSums {
                    pages: vec![100],
                    row: None,
                },
            )],
            0,
        );
        let first = match rx.try_recv().unwrap().m {
            Some(M::WindowReady(w)) => w,
            other => panic!("expected first WindowReady, got {other:?}"),
        };
        let second = match rx.try_recv().unwrap().m {
            Some(M::WindowReady(w)) => w,
            other => panic!("expected second WindowReady, got {other:?}"),
        };
        assert_eq!(first.window.unwrap().index, 0);
        assert_eq!(first.page_xxh3, vec![100]);
        assert_eq!(second.window.unwrap().index, 1);
        assert_eq!(second.page_xxh3, vec![101]);
        assert_eq!(core.claims[&key].mp.deliver.next, 2);
        assert!(core.claims[&key].mp.deliver.ready.is_empty());

        // pass_done buffering a later window also advances last_progress and ignores stale indices.
        let before_pass = Instant::now() - Duration::from_secs(20);
        let claim = core.claims.get_mut(&key).unwrap();
        claim.last_progress = before_pass;
        claim.windows.push(test_window(2, 1, 1));
        claim.windows.push(test_window(3, 1, 1));
        claim.mp.passes = 4;
        core.pass_done(
            key,
            3,
            Ok(PassOut {
                whole: SliceSums {
                    pages: vec![103],
                    row: None,
                },
                slices: Vec::new(),
            }),
        );
        assert!(core.claims[&key].last_progress > before_pass);
        assert!(core.claims[&key].mp.deliver.ready.contains_key(&3));
        // Stale window_arrived and pass_done (< deliver.next == 2) or duplicate buffered
        // indices (index == 3 already in deliver.ready) must neither advance last_progress
        // nor overwrite buffered checksums.
        let stale_ts = Instant::now() - Duration::from_secs(15);
        core.claims.get_mut(&key).unwrap().last_progress = stale_ts;
        core.window_arrived(
            key,
            0,
            vec![SliceSums {
                pages: vec![888],
                row: None,
            }],
        );
        assert_eq!(core.claims[&key].last_progress, stale_ts);
        assert!(!core.claims[&key].mp.deliver.ready.contains_key(&0));
        core.window_arrived(
            key,
            3,
            vec![SliceSums {
                pages: vec![777],
                row: None,
            }],
        );
        assert_eq!(core.claims[&key].last_progress, stale_ts);
        assert_eq!(core.claims[&key].mp.deliver.ready[&3][0].pages, vec![103]);
        core.pass_done(
            key,
            0,
            Ok(PassOut {
                whole: SliceSums {
                    pages: vec![999],
                    row: None,
                },
                slices: Vec::new(),
            }),
        );
        assert_eq!(core.claims[&key].last_progress, stale_ts);
        assert!(!core.claims[&key].mp.deliver.ready.contains_key(&0));
        assert_eq!(core.claims[&key].mp.passes, 2);
        core.pass_done(
            key,
            3,
            Ok(PassOut {
                whole: SliceSums {
                    pages: vec![666],
                    row: None,
                },
                slices: Vec::new(),
            }),
        );
        assert_eq!(core.claims[&key].last_progress, stale_ts);
        assert_eq!(core.claims[&key].mp.deliver.ready[&3][0].pages, vec![103]);
        assert_eq!(core.claims[&key].mp.passes, 1);

        // Completing the exact next window (index == deliver.next == 2) drains both 2 and 3.
        core.pass_done(
            key,
            2,
            Ok(PassOut {
                whole: SliceSums {
                    pages: vec![102],
                    row: None,
                },
                slices: Vec::new(),
            }),
        );
        let third = match rx.try_recv().unwrap().m {
            Some(M::WindowReady(w)) => w,
            other => panic!("expected third WindowReady, got {other:?}"),
        };
        let fourth = match rx.try_recv().unwrap().m {
            Some(M::WindowReady(w)) => w,
            other => panic!("expected fourth WindowReady, got {other:?}"),
        };
        assert_eq!(third.window.unwrap().index, 2);
        assert_eq!(third.page_xxh3, vec![102]);
        assert_eq!(fourth.window.unwrap().index, 3);
        assert_eq!(fourth.page_xxh3, vec![103]);
        assert_eq!(core.claims[&key].mp.passes, 0);
        assert_eq!(core.claims[&key].mp.deliver.next, 4);
    }

    #[test]
    fn deliver_fails_closed_without_partial_mutation_and_high_ranks_are_guarded() {
        let (mut core, sid, mut rx, layout) = open_core_and_session(1);
        let key: ClaimKey = ([1; 16], [2; 16], 30);
        let source_proc = (core.sessions[&sid].instance, core.sessions[&sid].nonce);
        let mut claim = Claim::new_for_test(
            key,
            sid,
            MpState::new(MpSide::whole(&layout), MpSide::whole(&layout)),
            &core.cfg.limits,
        );
        claim.parties.push(Participant {
            owner: Owner::Proc(source_proc),
            source: true,
            memory: true,
            state: Party::Pending,
            quarantine_logged: false,
        });
        claim.windows.push(test_window(0, 1, 1));
        core.claims.insert(key, claim);

        // Missing checksum vector fails closed without panicking, sending WindowReady, or
        // transitioning the window to RequesterRead.
        core.deliver(key, 0, Vec::new());
        let failed = &core.claims[&key];
        assert_eq!(failed.state, v2::ClaimState::Failed);
        assert_eq!(failed.reason, v2::ClaimReason::CopyError);
        assert_eq!(failed.windows[0].phase, Phase::SourceWrite);
        assert!(matches!(
            rx.try_recv().unwrap().m,
            Some(M::ClaimTerminal(_))
        ));

        // Out-of-bounds window index in window_arrived fails closed without panicking.
        let key2: ClaimKey = ([1; 16], [2; 16], 31);
        let claim2 = Claim::new_for_test(
            key2,
            sid,
            MpState::new(MpSide::whole(&layout), MpSide::whole(&layout)),
            &core.cfg.limits,
        );
        core.claims.insert(key2, claim2);
        core.window_arrived(key2, 5, Vec::new());
        assert_eq!(core.claims[&key2].state, v2::ClaimState::Failed);
        assert_eq!(core.claims[&key2].reason, v2::ClaimReason::CopyError);

        // Multi-rank shared delivery rejects missing peer rank sums and delivers complete rank_sums.
        let (mut core_mr, sid_mr, mut rx_mr, layout_mr) = open_core_and_session(2);
        let key_mr_bad: ClaimKey = ([1; 16], [2; 16], 32);
        let req_side_bad = MpSide {
            layout: layout_mr.clone(),
            peers: vec![MpPeer {
                rank: 1,
                proc: ([5; 16], [6; 16]),
                shared: true,
            }],
        };
        let mut claim_mr_bad = Claim::new_for_test(
            key_mr_bad,
            sid_mr,
            MpState::new(req_side_bad, MpSide::whole(&layout_mr)),
            &core_mr.cfg.limits,
        );
        claim_mr_bad.windows.push(test_window(0, 1, 2));
        core_mr.claims.insert(key_mr_bad, claim_mr_bad);
        core_mr.deliver(
            key_mr_bad,
            0,
            vec![SliceSums {
                pages: vec![1],
                row: None,
            }],
        );
        assert_eq!(core_mr.claims[&key_mr_bad].state, v2::ClaimState::Failed);
        assert_eq!(
            core_mr.claims[&key_mr_bad].reason,
            v2::ClaimReason::CopyError
        );
        assert!(matches!(
            rx_mr.try_recv().unwrap().m,
            Some(M::ClaimTerminal(_))
        ));

        let key_mr_ok: ClaimKey = ([1; 16], [2; 16], 33);
        let req_side_ok = MpSide {
            layout: layout_mr.clone(),
            peers: vec![MpPeer {
                rank: 1,
                proc: ([5; 16], [6; 16]),
                shared: true,
            }],
        };
        let mut claim_mr_ok = Claim::new_for_test(
            key_mr_ok,
            sid_mr,
            MpState::new(req_side_ok, MpSide::whole(&layout_mr)),
            &core_mr.cfg.limits,
        );
        claim_mr_ok.windows.push(test_window(0, 1, 2));
        core_mr.claims.insert(key_mr_ok, claim_mr_ok);
        core_mr.deliver(
            key_mr_ok,
            0,
            vec![
                SliceSums {
                    pages: vec![10],
                    row: None,
                },
                SliceSums {
                    pages: vec![20],
                    row: None,
                },
            ],
        );
        match rx_mr.try_recv().unwrap().m {
            Some(M::WindowReady(ready)) => {
                assert_eq!(ready.rank_sums.len(), 2);
                assert_eq!(ready.rank_sums[0].page_xxh3, vec![10]);
                assert_eq!(ready.rank_sums[1].page_xxh3, vec![20]);
            }
            other => panic!("expected multi-rank WindowReady, got {other:?}"),
        }

        // leg_readers ignores out-of-range ranks >= 64 without panicking or aliasing rank 0,
        // and uses bitwise OR so repeated ranks stay set.
        let legs = vec![
            Leg {
                rank: 64,
                source: false,
                ch: Channel {
                    transfer: 1,
                    token: [0; flare_selene::shared::frame::TOKEN_BYTES],
                },
            },
            Leg {
                rank: 2,
                source: false,
                ch: Channel {
                    transfer: 2,
                    token: [0; flare_selene::shared::frame::TOKEN_BYTES],
                },
            },
            Leg {
                rank: 2,
                source: false,
                ch: Channel {
                    transfer: 4,
                    token: [0; flare_selene::shared::frame::TOKEN_BYTES],
                },
            },
            Leg {
                rank: 1,
                source: true,
                ch: Channel {
                    transfer: 3,
                    token: [0; flare_selene::shared::frame::TOKEN_BYTES],
                },
            },
        ];
        assert_eq!(leg_readers(&legs), 1u64 << 2);

        // mp_side failure preserves pre-existing legs passed in by the caller, allows world == 64
        // to proceed to peer lookup (RanksDetached), and rejects world > 64 as NoWindows.
        let (mut core_mp, sid_mp, _rx_mp, _layout_mp) = open_core_and_session(2);
        let mut existing = vec![Leg {
            rank: 1,
            source: false,
            ch: Channel {
                transfer: 99,
                token: [7; flare_selene::shared::frame::TOKEN_BYTES],
            },
        }];
        let err = core_mp.mp_side(
            sid_mp,
            &|i| ChanOwner::ClaimRank(([1; 16], [2; 16], 40), i),
            channel::Kind::Get,
            &mut existing,
        );
        assert_eq!(err.err(), Some(v2::ClaimReason::RanksDetached));
        assert_eq!(existing.len(), 1);
        assert_eq!(existing[0].ch.transfer, 99);

        core_mp
            .sessions
            .get_mut(&sid_mp)
            .unwrap()
            .ranks
            .as_mut()
            .unwrap()
            .world = 64;
        assert_eq!(
            core_mp
                .mp_side(
                    sid_mp,
                    &|i| ChanOwner::ClaimRank(([1; 16], [2; 16], 41), i),
                    channel::Kind::Get,
                    &mut existing,
                )
                .err(),
            Some(v2::ClaimReason::RanksDetached)
        );
        core_mp
            .sessions
            .get_mut(&sid_mp)
            .unwrap()
            .ranks
            .as_mut()
            .unwrap()
            .world = 65;
        assert_eq!(
            core_mp
                .mp_side(
                    sid_mp,
                    &|i| ChanOwner::ClaimRank(([1; 16], [2; 16], 42), i),
                    channel::Kind::Get,
                    &mut existing,
                )
                .err(),
            Some(v2::ClaimReason::NoWindows)
        );
    }
}

/// Rank zero's channels precede the peer legs; peer indices are bound after assembly.
pub fn join_legs(requester: Option<Channel>, source: Option<Channel>, peers: Vec<Leg>) -> Vec<Leg> {
    [
        requester.map(|ch| Leg {
            rank: 0,
            source: false,
            ch,
        }),
        source.map(|ch| Leg {
            rank: 0,
            source: true,
            ch,
        }),
    ]
    .into_iter()
    .flatten()
    .chain(peers)
    .collect()
}
pub fn root(legs: &[Leg], source: bool) -> Option<&Channel> {
    legs.iter()
        .take(2)
        .find(|leg| leg.rank == 0 && leg.source == source)
        .map(|leg| &leg.ch)
}
pub fn leg_readers(legs: &[Leg]) -> u64 {
    legs.iter().filter(|leg| !leg.source).fold(0, |mask, leg| {
        mask | 1u64.checked_shl(leg.rank).unwrap_or(0)
    })
}
/// Stop every channel through the same handler-exit fence.
pub fn stop_legs(
    legs: &[Leg],
    parties: &mut [Participant],
    hub: Option<&channel::Hub>,
    owners: &mut std::collections::HashMap<u64, ChanOwner>,
) {
    for leg in legs {
        if super::claims::party_state(parties, Owner::Leg(leg.ch.transfer)) != Party::Drained
            && hub.is_none_or(|hub| hub.stop(leg.ch.transfer))
        {
            attest(parties, Owner::Leg(leg.ch.transfer), Party::Drained, false);
            owners.remove(&leg.ch.transfer);
        }
    }
}
