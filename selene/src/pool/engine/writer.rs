/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The writer role: spilling a record into the manager's store.
//!
//! A put asks the manager to accept a record, fills the windows the manager
//! grants from bytes a store supplies on the host copy thread, reports each
//! window's checksums after the copy drained, and commits the record's header
//! and checksum segment. The
//! writer's own copy may be dropped only when the put ends `Stored` or
//! `Present`. A put ends, and reports once, only after every copy that read
//! its source has drained; windows left unfilled stay leased to it until the
//! fence acknowledgment that follows a refusal, a cancel or a failure.

use prost::Message as _;
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime},
};

use crate::{Direction, Error, PageId, PrefixKey, StateSlotId, record::Header};

use super::{
    super::{
        codec,
        exporter::{Checksums, PutBytes},
        frame,
        net::Id,
        shared::{PoolEvent, PutOutcome, PutRefusal, PutRequest, PutSource},
        wire::{self, client_message::M as Out},
    },
    Engine, Owner,
    coverage::Coverage,
    hostfill::{FillOwner, MetaJob, MetaOwner},
    outbound::{Outbound, PackedGather},
    requester::ExpectedRecord,
};

/// A put that has not ended by then is abandoned.
pub const PUT_DEADLINE: Duration = Duration::from_secs(30);

#[derive(PartialEq, Eq)]
enum Phase {
    GatheringPacked,
    /// Ready to emit `PutBegin`, waiting behind an earlier client put ID in `begin_order`.
    WaitingBegin,
    Begun,
    Accepted,
    Committed,
}

struct GatherPut {
    core: PackedGather,
    begin: wire::PutBegin,
    suffix_records: Vec<(usize, crate::pool::HostRecord)>,
}

enum Source {
    Host(Arc<Mutex<Box<dyn PutBytes>>>),
    Gpu {
        pages: Vec<PageId>,
        slot: StateSlotId,
    },
}

struct Put {
    capture_role: crate::CaptureRole,
    child_paths: u32,
    key: PrefixKey,
    bucket: [u8; 16],
    chain_pages: u64,
    row: bool,
    packed_offer: Option<wire::PackedOffer>,
    packed_accepted: bool,
    min_first_page: u64,
    source: Source,
    phase: Phase,
    first_page: u64,
    parent: Option<PrefixKey>,
    coverage: Option<Coverage>,
    /// Checksums of the accepted record's pages, in order, and of its row.
    sums: Vec<u64>,
    row_sum: Option<u64>,
    /// Windows granted and not yet reported filled, with the claim-order index
    /// of their first page.
    windows: HashMap<u32, (wire::WindowSpec, u64)>,
    failed: Option<Error>,
    cancelled: bool,
    cancel_sent: bool,
    refused: Option<PutOutcome>,
    stored: Option<u64>,
    fence_sent: bool,
    deadline: Instant,
    /// Windows go to the manager over the data channel (no shared memory).
    via_channel: bool,
    gather: Option<GatherPut>,
    pending_begin: Option<wire::PutBegin>,
    out: Outbound,
}

#[derive(Default)]
pub(crate) struct State {
    puts: HashMap<u64, Put>,
    /// Preserves increasing client put-ID order when emitting `PutBegin` across async gathers.
    begin_order: VecDeque<u64>,
}

impl State {
    pub(super) fn outbound(&mut self, id: u64) -> Option<&mut Outbound> {
        self.puts.get_mut(&id).map(|put| &mut put.out)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.puts.is_empty()
    }

    pub(crate) fn busy(&self) -> bool {
        self.puts.values().any(|p| {
            p.out.jobs_outstanding > 0 || p.gather.as_ref().is_some_and(|g| g.core.local_pending)
        })
    }
}

fn refusal(reason: i32, detail: &str) -> PutOutcome {
    use wire::Reason as R;
    match R::try_from(reason) {
        Ok(R::Present) => PutOutcome::Present,
        Ok(R::Inflight) => PutOutcome::Refused(PutRefusal::Inflight),
        Ok(R::Budget) => PutOutcome::Refused(PutRefusal::Budget),
        Ok(R::Oversize) => PutOutcome::Refused(PutRefusal::Oversize),
        Ok(R::Invalid) if detail == crate::shared::PUT_UNLINKED => {
            PutOutcome::Refused(PutRefusal::Unlinked)
        }
        Ok(R::Invalid) => PutOutcome::Refused(PutRefusal::Invalid),
        Ok(R::Queue) => PutOutcome::Refused(PutRefusal::Queue),
        Ok(R::Io) => PutOutcome::Refused(PutRefusal::Io),
        Ok(R::PutNotReady) => PutOutcome::Refused(PutRefusal::NotReady),
        _ => PutOutcome::Failed(Error::new("the manager refused the put without a reason")),
    }
}

impl Engine {
    /// Start every peer rank's part of an accepted put. The record's pages are the writer's
    /// chain pages from the first the manager needs.
    pub(super) fn open_put_peers(
        &mut self,
        id: u64,
        pages: u32,
        packed: Option<wire::PackedOffer>,
        rank_channels: &[wire::RankChannel],
    ) -> std::result::Result<(), String> {
        let Some(put) = self.writer.puts.get(&id) else {
            return Err("the put's source cannot be set up for the peer ranks".into());
        };
        let Some(ranks) = self.ranks.as_mut() else {
            return Ok(());
        };
        let (page_bytes, row_bytes) = (self.st.page_record_bytes(), self.st.row_record_bytes());
        let mut opened = Vec::new();
        let open = super::super::rank::Open {
            out: true,
            kind: wire::rank_fence::Kind::Put as i32,
            fence_id: id,
            records: vec![wire::Record {
                packed,
                key: Some(codec::key_to(put.key)),
                first_page: 0,
                pages,
                row: put.row,
            }],
            page_bytes,
            row_bytes,
            host: true,
            chain_first: put.first_page,
            ..Default::default()
        };
        let result = ranks.open_peers(
            super::ranks::XferOwner::Put(id),
            rank_channels,
            open,
            &mut opened,
        );
        if let Some(out) = self.writer.outbound(id) {
            out.peers.parts = opened;
        }
        result
    }
    pub(crate) fn start_put(&mut self, now: Instant, id: u64, request: PutRequest) {
        if self.writer.puts.contains_key(&id) {
            return;
        }
        let fail = |engine: &Engine, why: &str| {
            engine.event(PoolEvent::Put {
                id,
                outcome: PutOutcome::Failed(Error::new(why)),
            })
        };
        if !self.ready() || self.closing || self.quarantined() {
            return fail(self, "the pool is not ready");
        }
        if self.memory().is_none() {
            return fail(
                self,
                "this session has neither shared memory nor a data channel to write through",
            );
        }
        if request.tail_pages > request.chain_pages {
            return fail(self, "the put does not describe a consistent record");
        }
        let (min_first_page, source) = match request.source {
            PutSource::Host(bytes) => {
                (bytes.min_first_page(), Source::Host(Arc::new(Mutex::new(bytes))))
            }
            PutSource::Gpu { pages, slot } => {
                if self.ranks.is_some() {
                    return fail(self, "direct gpu puts are single-host only");
                }
                if request.packed.is_some() {
                    return fail(self, "direct gpu puts do not carry packed offers");
                }
                if pages.len() as u64 != request.chain_pages {
                    return fail(self, "gpu put page list does not match chain_pages");
                }
                (0, Source::Gpu { pages, slot })
            }
        };
        let begin = wire::PutBegin {
            put_id: id,
            key: Some(codec::key_to(request.key)),
            chain_pages: request.chain_pages,
            capture_role: request.capture_role as i32,
            child_paths: request.child_paths,
            descendant_row: request.descendant_row,
            next_child: request.next_child.map(codec::key_to),
            row: request.row,
            has_published_parent: request.parent.is_some(),
            published_parent: request.parent.map(codec::key_to),
            ancestor_keys: request
                .ancestor_keys
                .iter()
                .copied()
                .map(codec::key_to)
                .collect(),
            bucket: request.bucket.to_vec(),
            published_tail_pages: request.tail_pages,
            mode: if self.dial.is_some() {
                wire::CopyMode::DataChannel
            } else {
                wire::CopyMode::SharedWindows
            } as i32,
            packed: request.packed.clone(),
        };
        let world_ranks: Vec<_> = self
            .st
            .scope
            .geometry
            .ranks
            .iter()
            .map(|r| crate::record::RankSizes {
                planes: r.plane_bytes.clone(),
                row_bytes: r.row_bytes,
            })
            .collect();
        let session_codec = self.sess.as_ref().is_some_and(|s| s.codec.is_some());
        if request.packed.is_some() && !session_codec {
            return fail(
                self,
                "cannot submit a packed put on a session without negotiated codec support",
            );
        }
        let already_world_packed = request.packed.as_ref().is_some_and(|offer| {
            let replica_free =
                self.ranks.is_none() || offer.units.iter().all(|u| u.replicas.is_empty());
            let Some(tail) = request
                .chain_pages
                .checked_sub(offer.first_page)
                .and_then(|n| u32::try_from(n).ok())
            else {
                return false;
            };
            replica_free
                && crate::shared::packed::Layout::new(
                    offer.clone(),
                    &world_ranks,
                    offer.first_page,
                    tail,
                )
                .is_ok_and(|layout| request.row == (layout.row_bytes() != 0))
        });
        let want_peer_query = self.ranks.is_some() && !already_world_packed && session_codec;
        let chain_records = match (&source, want_peer_query) {
            (Source::Host(bytes), true) => bytes.lock().unwrap().chain_records(),
            _ => None,
        };
        if let Some(chain_records) = chain_records {
            let Source::Host(bytes) = &source else {
                unreachable!("chain_records is only populated for Source::Host");
            };
            let page_tokens = self.st.scope.geometry.page_tokens;
            if page_tokens == 0 {
                return fail(self, "invalid pool geometry page_tokens");
            }
            let mut suffix_records = Vec::new();
            let mut rank0_entries = Vec::new();
            let mut query_records = Vec::new();
            let last_idx = chain_records.len().saturating_sub(1);
            for (idx, mut rec) in chain_records.into_iter().enumerate() {
                let rec_pages = u64::from(rec.pages);
                let rec_end = rec.key.consumed_tokens / page_tokens;
                let Some(rec_base) = rec_end.checked_sub(rec_pages) else {
                    return fail(self, "invalid packed put record page offset");
                };
                if rec_end > min_first_page || (request.row && idx == last_idx) {
                    if rec_base < min_first_page && min_first_page < rec_end {
                        return fail(
                            self,
                            "packed put suffix boundary must align with a record boundary",
                        );
                    }
                    rec.row = request.row && idx == last_idx;
                    match bytes.lock().unwrap().record_packed_offer(idx) {
                        Some(mut offer) => {
                            if !rec.row {
                                offer.units.retain(|u| {
                                    u.kind != wire::packed_unit::Kind::Row as i32
                                });
                            }
                            rank0_entries.push((true, Some(offer)));
                        }
                        None => rank0_entries.push((false, None)),
                    }
                    query_records.push(wire::Record {
                        packed: None,
                        key: Some(codec::key_to(rec.key)),
                        first_page: rec.first_page,
                        pages: rec.pages,
                        row: rec.row,
                    });
                    suffix_records.push((idx, rec));
                }
            }
            if !suffix_records.is_empty() {
                let world = self.ranks.as_ref().unwrap().world();
                let query = match self
                    .ranks
                    .as_mut()
                    .unwrap()
                    .send_packed_query(super::ranks::XferOwner::Put(id), query_records)
                {
                    Ok(query) => query,
                    Err(why) => return fail(self, &why),
                };
                let gather = GatherPut {
                    core: PackedGather::new(query, world, rank0_entries),
                    begin,
                    suffix_records,
                };
                let put = Self::make_put(
                    request.capture_role,
                    request.child_paths,
                    request.key,
                    request.bucket,
                    request.chain_pages,
                    request.row,
                    None,
                    min_first_page,
                    source,
                    Phase::GatheringPacked,
                    now,
                    self.dial.is_some(),
                    Some(gather),
                    None,
                );
                self.writer.puts.insert(id, put);
                self.writer.begin_order.push_back(id);
                return;
            }
        }
        let queued = !self.writer.begin_order.is_empty();
        let (phase, pending_begin, immediate_begin) = if queued {
            (Phase::WaitingBegin, Some(begin), None)
        } else {
            (Phase::Begun, None, Some(begin))
        };
        let put = Self::make_put(
            request.capture_role,
            request.child_paths,
            request.key,
            request.bucket,
            request.chain_pages,
            request.row,
            request.packed,
            min_first_page,
            source,
            phase,
            now,
            self.dial.is_some(),
            None,
            pending_begin,
        );
        self.writer.puts.insert(id, put);
        if let Some(begin) = immediate_begin {
            self.emit(Out::PutBegin(begin));
        } else {
            self.writer.begin_order.push_back(id);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_put(
        capture_role: crate::CaptureRole,
        child_paths: u32,
        key: PrefixKey,
        bucket: [u8; 16],
        chain_pages: u64,
        row: bool,
        packed_offer: Option<wire::PackedOffer>,
        min_first_page: u64,
        source: Source,
        phase: Phase,
        now: Instant,
        via_channel: bool,
        gather: Option<GatherPut>,
        pending_begin: Option<wire::PutBegin>,
    ) -> Put {
        Put {
            capture_role,
            child_paths,
            key,
            bucket,
            chain_pages,
            row,
            packed_offer,
            packed_accepted: false,
            min_first_page,
            source,
            phase,
            first_page: 0,
            parent: None,
            coverage: None,
            sums: Vec::new(),
            row_sum: None,
            windows: HashMap::new(),
            failed: None,
            cancelled: false,
            cancel_sent: false,
            refused: None,
            stored: None,
            fence_sent: false,
            deadline: now + PUT_DEADLINE,
            via_channel,
            gather,
            pending_begin,
            out: Outbound::default(),
        }
    }

    fn flush_put_begins(&mut self) {
        while let Some(&front) = self.writer.begin_order.front() {
            let Some(put) = self.writer.puts.get_mut(&front) else {
                self.writer.begin_order.pop_front();
                continue;
            };
            if put.cancelled || put.failed.is_some() {
                self.writer.begin_order.pop_front();
                continue;
            }
            match put.phase {
                Phase::GatheringPacked => break,
                Phase::WaitingBegin => {
                    self.writer.begin_order.pop_front();
                    if let Some(begin) = put.pending_begin.take() {
                        put.phase = Phase::Begun;
                        self.emit(Out::PutBegin(begin));
                    }
                }
                Phase::Begun | Phase::Accepted | Phase::Committed => {
                    self.writer.begin_order.pop_front();
                }
            }
        }
    }

    pub(crate) fn on_put_packed_reply(
        &mut self,
        id: u64,
        rank: usize,
        query: u64,
        result: std::result::Result<Vec<(bool, Option<wire::PackedOffer>)>, String>,
    ) {
        let Some(put) = self.writer.puts.get_mut(&id) else {
            return;
        };
        if put.phase != Phase::GatheringPacked || put.cancelled || put.failed.is_some() {
            return;
        }
        let Some(gather) = put.gather.as_mut() else {
            return;
        };
        let Some(step) = gather.core.record_peer_reply(rank, query, result) else {
            return;
        };
        match step {
            Ok(false) => return,
            Ok(true) => {}
            Err(why) => {
                if let Some(ranks) = &mut self.ranks {
                    ranks.finish_query(query);
                }
                return self.fail_put(id, Error::new(why));
            }
        }
        if let Some(ranks) = &mut self.ranks {
            ranks.finish_query(query);
        }
        let world = self.st.scope.geometry.ranks.len();
        let put = self.writer.puts.get_mut(&id).expect("present");
        let gather = put.gather.as_mut().expect("gather present");
        let missing = gather.core.missing_rank0_indices(world, true);
        if !missing.is_empty() {
            let Source::Host(source) = &put.source else {
                self.fail_put(id, Error::new("packed gather requires a host source"));
                return;
            };
            let source = source.clone();
            let pin_indices: Vec<(usize, usize, bool)> = missing
                .into_iter()
                .map(|i| (i, gather.suffix_records[i].0, gather.suffix_records[i].1.row))
                .collect();
            gather.core.local_pending = true;
            let job = MetaJob {
                owner: MetaOwner::Put(id),
                query,
                work: Box::new(move || {
                    let mut guard = source.lock().unwrap();
                    let mut offers = Vec::with_capacity(pin_indices.len());
                    for (i, pin_idx, row) in pin_indices {
                        let mut offer = guard
                            .record_literal_offer(pin_idx)?
                            .ok_or_else(|| Error::new("rank 0 lacks a packed offer"))?;
                        // Raw-v3 literal synthesis follows the stored record's row, but the
                        // merge negotiates the put's requested row: strip `Kind::Row` when
                        // the put does not carry it, as the packed-offer path above does.
                        if !row {
                            offer
                                .units
                                .retain(|u| u.kind != wire::packed_unit::Kind::Row as i32);
                        }
                        offers.push((i, offer));
                    }
                    Ok(offers)
                }),
            };
            if !self.submit_meta_job(job) {
                if let Some(put) = self.writer.puts.get_mut(&id)
                    && let Some(gather) = put.gather.as_mut()
                {
                    gather.core.local_pending = false;
                }
                return self.fail_put(
                    id,
                    Error::new("rank zero packed metadata worker could not accept job"),
                );
            }
            return;
        }
        self.finish_put_gather(id);
    }

    pub(super) fn on_put_meta_done(
        &mut self,
        id: u64,
        query: u64,
        result: crate::Result<Vec<(usize, wire::PackedOffer)>>,
    ) {
        let Some(put) = self.writer.puts.get_mut(&id) else {
            return;
        };
        let Some(gather) = put.gather.as_mut() else {
            return;
        };
        if gather.core.query != query || !gather.core.local_pending {
            return;
        }
        gather.core.local_pending = false;
        if put.phase != Phase::GatheringPacked
            || put.cancelled
            || put.failed.is_some()
            || put.refused.is_some()
            || put.stored.is_some()
        {
            self.drive_put(id);
            return;
        }
        match result {
            Ok(offers) => gather.core.apply_rank0_literals(offers),
            Err(error) => return self.fail_put(id, error),
        }
        self.finish_put_gather(id);
    }

    fn finish_put_gather(&mut self, id: u64) {
        let put = self.writer.puts.get_mut(&id).expect("present");
        let gather = put.gather.take().expect("gather present");
        let put_row = put.row;
        let chain_pages = put.chain_pages;
        let world_ranks: Vec<_> = self
            .st
            .scope
            .geometry
            .ranks
            .iter()
            .map(|r| crate::record::RankSizes {
                planes: r.plane_bytes.clone(),
                row_bytes: r.row_bytes,
            })
            .collect();
        let world = world_ranks.len();
        let world_offer = if !gather.core.any_packed(world) {
            None
        } else {
            let page_tokens = self.st.scope.geometry.page_tokens;
            if page_tokens == 0 {
                return self.fail_put(id, Error::new("invalid pool geometry page_tokens"));
            }
            let mut kept_rev: Vec<(u64, wire::PackedOffer)> = Vec::new();
            let mut cum_units = 0usize;
            let mut cum_encoded = wire::PackedOffer {
                first_page: 0,
                units: Vec::new(),
            }
            .encoded_len();
            // Walk from leaf toward root so if a multi-record chain exceeds MAX_UNITS or
            // MAX_DIRECTORY, we still offer the longest fitting child suffix for spilling.
            for (i, (_, rec)) in gather.suffix_records.iter().enumerate().rev() {
                let Some(first_page) = (rec.key.consumed_tokens / page_tokens)
                    .checked_sub(u64::from(rec.pages))
                else {
                    return self.fail_put(id, Error::new("invalid packed put page offset"));
                };
                let rec_units = (rec.pages as usize)
                    .saturating_add(usize::from(rec.row))
                    .saturating_mul(world);
                if !crate::shared::packed::fits_units(rec.pages as usize, rec.row, world)
                    || cum_units.saturating_add(rec_units) > crate::shared::packed::MAX_UNITS
                {
                    if kept_rev.is_empty() {
                        return self.fail_put(
                            id,
                            Error::new("packed put record exceeds MAX_UNITS"),
                        );
                    }
                    break;
                }
                let merged = match gather.core.merge_record(
                    i,
                    &world_ranks,
                    first_page,
                    rec.pages,
                    rec.row,
                ) {
                    Ok(offer) => offer,
                    Err(error) => return self.fail_put(id, error),
                };
                let offer_encoded = merged.encoded_len();
                if cum_encoded.saturating_add(offer_encoded) > crate::shared::packed::MAX_DIRECTORY {
                    if kept_rev.is_empty() {
                        return self.fail_put(
                            id,
                            Error::new("packed put record exceeds MAX_DIRECTORY"),
                        );
                    }
                    break;
                }
                cum_units += rec_units;
                cum_encoded += offer_encoded;
                kept_rev.push((first_page, merged));
            }
            kept_rev.reverse();
            let suffix_first = kept_rev.first().map_or(0, |(fp, _)| *fp);
            let mut combined_units = Vec::with_capacity(cum_units);
            for (_, offer) in kept_rev {
                combined_units.extend(offer.units);
            }
            let combined = wire::PackedOffer {
                first_page: suffix_first,
                units: combined_units,
            };
            let Some(tail) = chain_pages
                .checked_sub(suffix_first)
                .and_then(|n| u32::try_from(n).ok())
            else {
                return self.fail_put(id, Error::new("packed put page count exceeds wire limit"));
            };
            let validated = match crate::shared::packed::Layout::new(
                combined,
                &world_ranks,
                suffix_first,
                tail,
            )
            .and_then(|layout| {
                if put_row == (layout.row_bytes() != 0) {
                    Ok(layout.into_offer())
                } else {
                    Err(Error::new("merged packed put disagrees on row presence"))
                }
            }) {
                Ok(offer) => offer,
                Err(error) => return self.fail_put(id, error),
            };
            Some(validated)
        };
        let suffix_floor = world_offer.as_ref().map(|o| o.first_page);
        let mut begin = gather.begin;
        begin.packed = world_offer.clone();
        let put = self.writer.puts.get_mut(&id).expect("present");
        if let Some(floor) = suffix_floor {
            put.min_first_page = put.min_first_page.max(floor);
        }
        put.packed_offer = world_offer;
        put.pending_begin = Some(begin);
        put.phase = Phase::WaitingBegin;
        self.flush_put_begins();
    }

    pub(crate) fn abort_gathering_puts(&mut self) {
        let gathering: Vec<u64> = self
            .writer
            .puts
            .iter()
            .filter(|(_, p)| p.phase == Phase::GatheringPacked)
            .map(|(&id, _)| id)
            .collect();
        for id in gathering {
            self.fail_put(id, Error::new("a peer rank detached"));
        }
    }

    /// Stop a put that has not been committed. It ends `Cancelled` once its
    /// copies drained; one already committed runs to the manager's answer.
    pub(crate) fn cancel_put(&mut self, id: u64) {
        let Some(put) = self.writer.puts.get_mut(&id) else {
            return;
        };
        put.cancelled = true;
        self.send_cancel(id);
        self.drive_put(id);
    }

    fn send_cancel(&mut self, id: u64) {
        let Some(put) = self.writer.puts.get_mut(&id) else {
            return;
        };
        if !matches!(put.phase, Phase::GatheringPacked | Phase::WaitingBegin | Phase::Committed) && !put.cancel_sent {
            put.cancel_sent = true;
            self.emit(Out::PutCancel(wire::PutCancel { put_id: id }));
        }
    }

    pub(super) fn fail_put(&mut self, id: u64, error: Error) {
        let Some(put) = self.writer.puts.get_mut(&id) else {
            return;
        };
        put.failed.get_or_insert(error);
        self.send_cancel(id);
        self.drive_put(id);
    }

    /// The record the manager accepted, as a header and a checksum segment.
    fn put_header(&self, put: &Put) -> crate::Result<Header> {
        let scope = &self.st.scope;
        let pages = put
            .chain_pages
            .checked_sub(put.first_page)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| Error::new("put page count exceeds wire limit"))?;
        let header = Header::new(
            &scope.record_geometry(),
            scope.model_identity,
            scope.layout_fingerprint,
            put.key,
            put.parent,
            put.bucket,
            pages,
            SystemTime::now(),
        )
        .map(|header| header.with_capture_role(put.capture_role))?;
        if put.packed_accepted
            && let Some(offer) = &put.packed_offer
        {
            let first = put.first_page;
            let end = put.chain_pages;
            let units: Vec<_> = offer
                .units
                .iter()
                .filter(|u| match wire::packed_unit::Kind::try_from(u.kind) {
                    Ok(wire::packed_unit::Kind::Page) => {
                        u.logical_index >= first && u.logical_index < end
                    }
                    Ok(wire::packed_unit::Kind::Row) => put.row,
                    Err(_) => false,
                })
                .cloned()
                .collect();
            return header.with_packed(wire::PackedOffer {
                first_page: first,
                units,
            });
        }
        Ok(header)
    }

    pub(crate) fn on_put_accept(&mut self, accept: wire::PutAccept) {
        let id = accept.put_id;
        let Some(put) = self.writer.puts.get_mut(&id) else {
            // The put was cancelled or timed out locally before PutAccept arrived;
            // send PutCancel + FenceAck(Drained) so the manager frees its put slot
            // and any pipelined window grant.
            self.emit(Out::PutCancel(wire::PutCancel { put_id: id }));
            self.emit(Out::FenceAck(wire::FenceAck {
                subject: Some(wire::fence_ack::Subject::PutId(id)),
                outcome: wire::FenceOutcome::Drained as i32,
            }));
            return;
        };
        if put.phase != Phase::Begun || put.cancelled || put.failed.is_some() {
            return;
        }
        // The manager accepted the put (and may pipeline a shared-window grant),
        // so any subsequent local rejection must transition through `Accepted`
        // and emit `FenceAck(Drained)` when driving the put to completion.
        put.phase = Phase::Accepted;
        let pages = put
            .chain_pages
            .checked_sub(accept.first_page)
            .and_then(|n| u32::try_from(n).ok());
        let parent = if accept.has_parent {
            match accept.parent.as_ref().and_then(codec::key_from) {
                Some(key) => Some(key),
                None => {
                    return self.fail_put(
                        id,
                        Error::new("the manager accepted a put with a malformed parent key"),
                    );
                }
            }
        } else {
            None
        };
        let via_channel = put.via_channel;
        let Some(pages) = pages.filter(|_| accept.channel.is_some() == via_channel) else {
            return self.fail_put(
                id,
                Error::new("the manager accepted a put this client cannot carry out"),
            );
        };
        let offered_row = put.row;
        let role = accept.capture_role();
        let can_send_pages_only = parent.is_some()
            && put.capture_role == crate::CaptureRole::Endpoint
            && role == crate::CaptureRole::Endpoint
            && put.child_paths < 2;
        let put = self.writer.puts.get_mut(&id).expect("present");
        if accept.first_page < put.min_first_page {
            // The manager forced a root/suffix that crosses a mixed raw/packed boundary on
            // this host chain. Because the manager has already accepted (and may have
            // pipelined a shared-window grant), transition out of Begun so drive_put emits
            // FenceAck(Drained) after PutCancel and the manager releases any leased window.
            put.phase = Phase::Accepted;
            put.refused = Some(PutOutcome::Refused(PutRefusal::Invalid));
            self.send_cancel(id);
            self.drive_put(id);
            return;
        }
        if put.packed_offer.is_some() && !accept.packed {
            return self.fail_put(
                id,
                Error::new("the manager rejected packed storage for a compressed host record"),
            );
        }
        if put.packed_offer.is_none() && accept.packed {
            return self.fail_put(
                id,
                Error::new("the manager accepted packed storage for an uncompressed host record"),
            );
        }
        put.capture_role = role;
        put.first_page = accept.first_page;
        put.parent = parent;
        put.packed_accepted = accept.packed;
        let header = match self.put_header(&self.writer.puts[&id]) {
            Ok(header) => header,
            Err(error) => return self.fail_put(id, error),
        };
        let expected = header.length(offered_row);
        let (row, final_header) = if accept.record_bytes == expected {
            (offered_row, header)
        } else if offered_row && can_send_pages_only {
            let put = self.writer.puts.get_mut(&id).expect("present");
            put.row = false;
            let page_only_header = match self.put_header(&self.writer.puts[&id]) {
                Ok(h) => h,
                Err(error) => return self.fail_put(id, error),
            };
            if accept.record_bytes == page_only_header.row_segment {
                (false, page_only_header)
            } else {
                return self.fail_put(
                    id,
                    Error::new(format!(
                        "the manager expects a {}-byte record, this client writes {expected}",
                        accept.record_bytes
                    )),
                );
            }
        } else {
            return self.fail_put(
                id,
                Error::new(format!(
                    "the manager expects a {}-byte record, this client writes {expected}",
                    accept.record_bytes
                )),
            );
        };
        if pages == 0 && !row {
            return self.fail_put(
                id,
                Error::new("the manager accepted a put with nothing to write"),
            );
        }
        let put = self.writer.puts.get_mut(&id).expect("present");
        put.row = row;
        let mut coverage = Coverage::new(vec![ExpectedRecord {
            key: put.key,
            first_page: 0,
            pages,
            row: put.row,
        }]);
        coverage.outbound = true;
        coverage.channel_rank = (put.via_channel && self.ranks.is_some()).then_some(0);
        let peer_packed = if put.packed_accepted
            && let Some(layout) = final_header.packed
        {
            let offer = layout.offer().clone();
            coverage.set_packed_layout(0, (*layout).clone());
            Some(offer)
        } else {
            None
        };
        let put = self.writer.puts.get_mut(&id).expect("present");
        put.coverage = Some(coverage);
        put.sums = vec![0; pages as usize];
        put.phase = Phase::Accepted;
        if self.ranks.is_some()
            && let Err(why) = self.open_put_peers(id, pages, peer_packed, &accept.rank_channels)
        {
            return self.fail_put(id, Error::new(why));
        }
        if let Some(reference) = &accept.channel {
            match self.open_channel(Id::Put(id), reference) {
                Ok(channel) => {
                    let put = self.writer.puts.get_mut(&id).expect("present");
                    put.out.channel = Some(channel);
                    put.out.channel_open = true;
                }
                Err(error) => self.fail_put(id, error),
            }
        }
    }

    pub(crate) fn on_put_grant(&mut self, grant: wire::PutGrant) {
        let Some(spec) = grant.window else {
            return;
        };
        self.put_window(grant.put_id, spec, None);
    }

    /// The manager granted a window over the data channel; its bytes go in `slot`.
    pub(crate) fn on_net_grant(&mut self, put: u64, shape: frame::Shape, slot: u32) {
        let Some(staging) = self.net.clone() else {
            return;
        };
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
        if let Some(units) = self
            .writer
            .puts
            .get(&put)
            .and_then(|run| run.coverage.as_ref())
            .and_then(|cov| cov.pinned_units(&spec))
        {
            spec.packed = Some(wire::PackedWindow { units });
        }
        if !self.put_window(put, spec, Some(slot)) {
            self.free_slot(slot);
        }
    }

    /// A window of a put to fill. `false` when it was not taken up and its slot,
    /// if any, is still the caller's.
    fn put_window(&mut self, id: u64, spec: wire::WindowSpec, slot: Option<u32>) -> bool {
        let (page_bytes, row_bytes) = self.window_shape(slot.is_some());
        let memory = self.memory();
        let Some(put) = self.writer.puts.get_mut(&id) else {
            return false;
        };
        if put.phase != Phase::Accepted || put.cancelled || put.failed.is_some() {
            return false;
        }
        let dest = match put
            .coverage
            .as_mut()
            .expect("accepted")
            .accept(&spec, page_bytes, row_bytes)
        {
            Ok(dest) => dest,
            Err(why) => {
                self.fail_put(id, Error::new(why));
                return false;
            }
        };
        let address = memory
            .as_ref()
            .and_then(|m| m.region(spec.region()))
            .and_then(|region| region.address(spec.offset, spec.length));
        let Some(address) = address else {
            self.fail_put(id, Error::new("the granted window lies outside its region"));
            return false;
        };
        let put = self.writer.puts.get_mut(&id).expect("present");
        if put.windows.contains_key(&spec.index)
            || (slot.is_some() && put.out.slots.contains_key(&spec.index))
        {
            self.fail_put(id, Error::new("duplicate put window index"));
            return false;
        }
        let Some(first) = put.first_page.checked_add(dest) else {
            self.fail_put(id, Error::new("granted put window page offset overflows"));
            return false;
        };
        match &put.source {
            Source::Host(bytes) => {
                let bytes = bytes.clone();
                let is_packed = put.packed_accepted;
                if let Some(slot) = slot {
                    put.out.slots.insert(spec.index, slot);
                }
                put.windows.insert(spec.index, (spec.clone(), dest));
                let job = put.out.fill_host(
                    FillOwner::Put(id),
                    spec.clone(),
                    address,
                    slot,
                    self.ranks.as_ref(),
                    Box::new(move |dst| {
                        if is_packed {
                            let written = bytes
                                .lock()
                                .unwrap()
                                .fill_packed(first, spec.page_count, spec.row, dst)?;
                            if written != dst.len() {
                                return Err(Error::new(format!(
                                    "packed put wrote {written} bytes, expected {}",
                                    dst.len()
                                )));
                            }
                            Ok(Checksums {
                                pages: Vec::new(),
                                row: None,
                            })
                        } else {
                            bytes
                                .lock()
                                .unwrap()
                                .fill(first, spec.page_count, spec.row, dst)
                        }
                    }),
                );
                if !self.submit_fill(job) {
                    let put = self.writer.puts.get_mut(&id).expect("present");
                    put.out.jobs_outstanding = put.out.jobs_outstanding.saturating_sub(1);
                    put.out.host_filling.remove(&spec.index);
                    put.windows.remove(&spec.index);
                    put.out.slots.remove(&spec.index);
                    self.fail_put(id, Error::new("the host copy thread cannot start"));
                    return false;
                }
                let put = self.writer.puts.get_mut(&id).expect("present");
                if let Err(error) = put.out.fan_out(self.ranks.as_mut(), spec.clone()) {
                    self.fail_put(id, error);
                }
            }
            Source::Gpu {
                pages,
                slot: row_slot,
            } => {
                let Some(first_idx) = usize::try_from(first).ok() else {
                    self.fail_put(
                        id,
                        Error::new("granted put window exceeds GPU checkpoint page list"),
                    );
                    return false;
                };
                let count = spec.page_count as usize;
                let Some(page_bytes_usize) = usize::try_from(page_bytes).ok() else {
                    self.fail_put(id, Error::new("put page size overflows host address space"));
                    return false;
                };
                let Some(row_offset) = count.checked_mul(page_bytes_usize) else {
                    self.fail_put(id, Error::new("granted put window address overflows"));
                    return false;
                };
                let Some(row_address) = address.checked_add(row_offset) else {
                    self.fail_put(id, Error::new("granted put window address overflows"));
                    return false;
                };
                if first_idx
                    .checked_add(count)
                    .is_none_or(|end| end > pages.len())
                {
                    self.fail_put(
                        id,
                        Error::new("granted put window exceeds GPU checkpoint page list"),
                    );
                    return false;
                }
                let row_slot = *row_slot;
                let jobs = super::super::agent::jobs_of(
                    Direction::Out,
                    spec.index,
                    count,
                    spec.row,
                    |i| pages[first_idx + i],
                    spec.row.then_some(row_slot),
                    |i| address + i * page_bytes_usize,
                    row_address,
                );
                let Some(new_outstanding) = u32::try_from(jobs.len())
                    .ok()
                    .and_then(|n| put.out.jobs_outstanding.checked_add(n))
                else {
                    self.fail_put(id, Error::new("put job count overflows"));
                    return false;
                };
                if let Some(slot) = slot {
                    put.out.slots.insert(spec.index, slot);
                }
                put.windows.insert(spec.index, (spec.clone(), dest));
                put.out.jobs_outstanding = new_outstanding;
                for job in jobs {
                    self.queue_job(
                        job,
                        Owner::Put {
                            put: id,
                            window: spec.index,
                        },
                    );
                }
            }
        }
        true
    }

    /// Whether another GPU D2H job of the same put window is still queued or running.
    fn put_window_still_running(&self, id: u64, window: u32) -> bool {
        let owner_is = |o: &Owner| {
            matches!(o, Owner::Put { put, window: w } if *put == id && *w == window)
        };
        self.jobs.values().any(owner_is)
            || self.pending.iter().any(|(_, o)| owner_is(o))
            || self
                .writer
                .puts
                .get(&id)
                .is_some_and(|p| p.out.running(window))
    }

    /// A direct GPU D2H job for a put window drained.
    pub(crate) fn on_put_job(&mut self, id: u64, window: u32, result: crate::Result<()>) {
        let abort_only = {
            let Some(put) = self.writer.puts.get_mut(&id) else {
                return;
            };
            put.out.jobs_outstanding = put.out.jobs_outstanding.saturating_sub(1);
            put.failed.is_some()
                || put.cancelled
                || put.refused.is_some()
                || put.stored.is_some()
        };
        if let Err(error) = result {
            self.fail_put(id, error);
            return;
        }
        if abort_only {
            self.drive_put(id);
            return;
        }
        if self.put_window_still_running(id, window) {
            return;
        }
        let spec_and_chan = self.writer.puts.get(&id).and_then(|put| {
            put.windows
                .get(&window)
                .map(|(spec, _)| (spec.clone(), put.via_channel))
        });
        if let Some((spec, via_channel)) = spec_and_chan {
            match self.window_sums(spec, via_channel) {
                Ok(sums) => self.window_filled(id, window, Some(sums)),
                Err(error) => {
                    self.fail_put(id, error);
                    return;
                }
            }
        }
        self.drive_put(id);
    }

    /// After a shared peer reported a window: finish the window if its other copies are in.
    pub(super) fn put_after_peer_window(&mut self, id: u64, window: u32) {
        let Some(put) = self.writer.puts.get_mut(&id) else {
            return;
        };
        if put.failed.is_some() {
            self.send_cancel(id);
        } else if !put.out.running(window) && put.windows.contains_key(&window) {
            let sums = put.out.host_sums.remove(&window);
            self.window_filled(id, window, sums);
        }
        self.drive_put(id);
    }

    /// The window's bytes are in place: report its persisted checksums.
    fn window_filled(&mut self, id: u64, window: u32, supplied: Option<Checksums>) {
        let Some(put) = self.writer.puts.get_mut(&id) else {
            return;
        };
        if put.failed.is_some() || put.cancelled || put.refused.is_some() || put.stored.is_some() {
            return;
        }
        let Some((spec, dest)) = put.windows.remove(&window) else {
            return;
        };
        let sums = if put.packed_accepted {
            Checksums {
                pages: Vec::new(),
                row: None,
            }
        } else {
            let Some(sums) = supplied.filter(|s| {
                s.pages.len() == spec.page_count as usize && s.row.is_some() == spec.row
            }) else {
                return self.fail_put(id, Error::new("a window's checksums are missing"));
            };
            // A multi-process writer cannot state whole-page checksums; the manager computes the
            // ones the record keeps.
            if self.ranks.is_none() {
                let Some(dest_idx) = usize::try_from(dest).ok() else {
                    return self.fail_put(id, Error::new("window checksum offset overflows"));
                };
                if dest_idx
                    .checked_add(sums.pages.len())
                    .is_none_or(|end| end > put.sums.len())
                {
                    return self.fail_put(
                        id,
                        Error::new("window checksums exceed accepted put page range"),
                    );
                }
                for (i, sum) in sums.pages.iter().enumerate() {
                    put.sums[dest_idx + i] = *sum;
                }
                if spec.row {
                    put.row_sum = sums.row;
                }
            }
            sums
        };
        let result = put
            .out
            .filled(spec, sums, put.via_channel, self.ranks.is_some());
        match result {
            Ok(Some((sums, rank_sums))) => self.emit(Out::PutFilled(wire::PutFilled {
                put_id: id,
                index: window,
                page_xxh3: sums.pages,
                row_xxh3: sums.row.unwrap_or(0),
                has_row: sums.row.is_some(),
                rank_sums,
            })),
            Ok(None) => {}
            Err(error) => self.fail_put(id, error),
        }
    }

    /// A put's transfer failed.
    pub(crate) fn net_put_failed(&mut self, put: u64, error: String) {
        if self.writer.puts.contains_key(&put) {
            self.fail_put(put, Error::new(error));
        }
    }

    /// A put's task is gone and its connection closed.
    pub(crate) fn net_put_closed(&mut self, put: u64) {
        let Some(open) = self.writer.puts.get_mut(&put) else {
            return;
        };
        open.out.channel = None;
        open.out.channel_open = false;
        // Nothing sends from a slot any more.
        open.out.sends_outstanding = 0;
        let early = open.stored.is_none()
            && open.refused.is_none()
            && open.failed.is_none()
            && !open.cancelled
            && open.phase != Phase::Committed;
        if early {
            self.fail_put(
                put,
                Error::new("the data channel closed before the put was committed"),
            );
        }
        self.drive_put(put);
    }

    pub(crate) fn on_stored(&mut self, stored: wire::Stored) {
        if let Some(put) = self.writer.puts.get_mut(&stored.put_id) {
            if put.phase != Phase::Committed
                || put.failed.is_some()
                || put.cancelled
                || put.refused.is_some()
                || put.stored.is_some()
            {
                return;
            }
            put.stored = Some(stored.bytes);
            self.drive_put(stored.put_id);
        }
    }

    pub(crate) fn on_put_refused(&mut self, refused: wire::PutRefused) {
        if let Some(put) = self.writer.puts.get_mut(&refused.put_id) {
            if matches!(put.phase, Phase::GatheringPacked | Phase::WaitingBegin)
                || put.stored.is_some()
            {
                return;
            }
            put.refused
                .get_or_insert(refusal(refused.reason, &refused.detail));
            self.drive_put(refused.put_id);
        }
    }

    /// Commit when every window is filled; end the put when it is over and its
    /// source is no longer read.
    pub(super) fn drive_put(&mut self, id: u64) {
        let Some(put) = self.writer.puts.get_mut(&id) else {
            return;
        };
        put.out.release_slots(self.net.as_deref());
        let over =
            put.stored.is_some() || put.refused.is_some() || put.failed.is_some() || put.cancelled;
        if !over {
            let ready = put.phase == Phase::Accepted
                && put.coverage.as_ref().is_some_and(|c| c.complete())
                && put.windows.is_empty()
                && put.out.peers.windows.is_empty()
                && put.out.jobs_outstanding == 0
                && put.out.sends_outstanding == 0;
            if ready {
                return self.commit_put(id);
            }
            return;
        }
        // The put is over: the task stops, and nothing is acknowledged or freed
        // while a copy or metadata worker reads its source or may still use a slot.
        if let Some(channel) = &put.out.channel {
            channel.stop();
        }
        let meta_pending = put.gather.as_ref().is_some_and(|g| g.core.local_pending);
        if put.out.jobs_outstanding > 0 || put.out.channel_open || meta_pending {
            return;
        }
        // The peer ranks end their parts too: after their copies drained.
        self.cancel_outbound_peers(super::ranks::XferOwner::Put(id));
        let put = self.writer.puts.get_mut(&id).expect("present");
        if put.out.peers.parts.iter().any(|peer| peer.done.is_none()) {
            return;
        }
        if let Some(gather) = put.gather.take()
            && let Some(ranks) = &mut self.ranks
        {
            ranks.finish_query(gather.core.query);
        }
        let put = self.writer.puts.get_mut(&id).expect("present");
        let fenced = put.stored.is_some()
            || matches!(put.phase, Phase::GatheringPacked | Phase::WaitingBegin | Phase::Begun)
            || put.fence_sent;
        if !fenced {
            put.fence_sent = true;
            self.emit(Out::FenceAck(wire::FenceAck {
                subject: Some(wire::fence_ack::Subject::PutId(id)),
                outcome: wire::FenceOutcome::Drained as i32,
            }));
        }
        let put = self.writer.puts.remove(&id).expect("present");
        self.flush_put_begins();
        let outcome = if let Some(bytes) = put.stored {
            PutOutcome::Stored {
                bytes,
                pages: put.chain_pages.saturating_sub(put.first_page),
                linked: put.parent,
            }
        } else if let Some(outcome) = put.refused {
            outcome
        } else if put.cancelled {
            PutOutcome::Cancelled
        } else {
            PutOutcome::Failed(put.failed.unwrap_or_else(|| Error::new("the put failed")))
        };
        self.event(PoolEvent::Put { id, outcome });
    }

    fn commit_put(&mut self, id: u64) {
        let put = &self.writer.puts[&id];
        let metadata = self.put_header(put).and_then(|mut header| {
            if header.packed.is_some() {
                return header.packed_metadata();
            }
            header.row_checksum = put.row_sum.unwrap_or(0);
            let mut bytes = header.encode()?.to_vec();
            let mut sums = vec![0u8; header.checksum_bytes() as usize];
            for (i, sum) in put.sums.iter().enumerate() {
                sums[i * 8..i * 8 + 8].copy_from_slice(&sum.to_le_bytes());
            }
            bytes.extend(sums);
            Ok(bytes)
        });
        match metadata {
            Err(error) => self.fail_put(id, error),
            Ok(metadata) => {
                self.writer.puts.get_mut(&id).expect("present").phase = Phase::Committed;
                self.emit(Out::PutCommit(wire::PutCommit {
                    put_id: id,
                    metadata_offset: 0,
                    metadata,
                }));
            }
        }
    }

    pub(crate) fn writer_tick(&mut self, now: Instant) {
        let late: Vec<u64> = self
            .writer
            .puts
            .iter()
            .filter(|(_, p)| {
                now >= p.deadline && p.failed.is_none() && p.stored.is_none() && p.refused.is_none()
            })
            .map(|(id, _)| *id)
            .collect();
        for id in late {
            self.fail_put(id, Error::new("the put ran out of time"));
        }
    }

    /// The session is gone: every put fails once its copies drained, and the
    /// fence for its windows is owed to the next session.
    pub(crate) fn writer_lost(&mut self) {
        let ids: Vec<u64> = self.writer.puts.keys().copied().collect();
        for id in ids {
            self.fail_put(id, Error::new("the pool session was lost"));
        }
    }

    pub(crate) fn writer_close(&mut self) {
        // Clear the begin queue first so cancelling an earlier gather never flushes a
        // later waiting put just to emit PutBegin followed immediately by PutCancel.
        self.writer.begin_order.clear();
        let ids: Vec<u64> = self.writer.puts.keys().copied().collect();
        for id in ids {
            self.cancel_put(id);
        }
    }

    pub(crate) fn writer_quarantine(&mut self) {
        let ids: Vec<u64> = self.writer.puts.keys().copied().collect();
        for id in ids {
            self.emit(Out::FenceAck(wire::FenceAck {
                subject: Some(wire::fence_ack::Subject::PutId(id)),
                outcome: wire::FenceOutcome::Quarantined as i32,
            }));
        }
        self.writer.begin_order.clear();
        std::mem::forget(std::mem::take(&mut self.writer.puts));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::{
        engine::tests::{PAGE, ROW, Rig, host_put, key, puts, record_len},
        shared::Command,
        wire::server_message::M as In,
    };

    struct MissingRowChecksumBytes;

    impl PutBytes for MissingRowChecksumBytes {
        fn fill(
            &mut self,
            _first_page: u64,
            page_count: u32,
            _row: bool,
            dst: &mut [u8],
        ) -> crate::Result<Checksums> {
            dst.fill(0x5a);
            Ok(Checksums {
                pages: vec![0x11; page_count as usize],
                row: None,
            })
        }
    }

    #[test]
    fn duplicate_active_put_id_is_ignored_without_overwriting_or_double_completing() {
        let mut rig = Rig::new();
        rig.open();

        let out1 = rig.command(Command::Put {
            id: 42,
            request: host_put(None),
        });
        assert_eq!(
            out1.iter()
                .filter(|m| matches!(m.m, Some(Out::PutBegin(_))))
                .count(),
            1
        );

        let out2 = rig.command(Command::Put {
            id: 42,
            request: host_put(None),
        });
        assert!(
            !out2.iter().any(|m| matches!(m.m, Some(Out::PutBegin(_)))),
            "duplicate active put_id must not emit PutBegin"
        );
        assert!(
            rig.events().is_empty(),
            "duplicate active put_id must not emit a premature terminal Put event"
        );

        // Even while closing, a duplicate command for an active put must be silently ignored
        // rather than emitting a premature "pool is not ready" failure for the active ID.
        rig.engine.closing = true;
        let out_closing = rig.command(Command::Put {
            id: 42,
            request: host_put(None),
        });
        assert!(out_closing.is_empty());
        assert!(
            rig.events().is_empty(),
            "duplicate active put_id during closing must not emit a premature failure"
        );
        rig.engine.closing = false;

        // Original active put 42 stays intact and completes with exactly one terminal outcome.
        let _ = rig.send(In::PutAccept(wire::PutAccept {
            put_id: 42,
            first_page: 0,
            has_parent: false,
            parent: None,
            record_bytes: record_len(3),
            channel: None,
            ..Default::default()
        }));
        let _ = rig.send(In::PutGrant(wire::PutGrant {
            put_id: 42,
            window: Some(wire::WindowSpec {
                packed: None,
                index: 0,
                region: wire::Region::Staging as i32,
                offset: 0,
                length: 3 * PAGE + ROW,
                record: 0,
                first_page: 0,
                page_count: 3,
                row: true,
            }),
        }));
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut committed = false;
        while !committed && Instant::now() < deadline {
            rig.engine.pump(rig.now);
            let out = rig.engine.take_out();
            if out.iter().any(|m| matches!(m.m, Some(Out::PutCommit(_)))) {
                committed = true;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(committed);
        let _ = rig.send(In::Stored(wire::Stored {
            put_id: 42,
            bytes: record_len(3),
        }));
        assert!(!rig.engine.writer.puts.contains_key(&42));
        let events = puts(&rig.events());
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, 42);
        assert!(events[0].1.starts_with("Stored {"), "{:?}", events[0]);
    }

    #[test]
    fn put_accept_rejects_u32_page_overflow_and_malformed_parent_with_fence_ack() {
        let mut rig = Rig::new();
        rig.open();

        // 1. Page count exceeding u32::MAX (which would truncate via `as u32` to 2 and match
        //    key(128, 2) + record_len(2)) fails closed with PutCancel + FenceAck(Drained).
        let mut huge = host_put(None);
        huge.key = key(128, 2);
        huge.chain_pages = u64::from(u32::MAX) + 3;
        huge.tail_pages = 0;
        let _ = rig.command(Command::Put {
            id: 101,
            request: huge,
        });
        let out = rig.send(In::PutAccept(wire::PutAccept {
            put_id: 101,
            first_page: 0,
            has_parent: false,
            parent: None,
            record_bytes: record_len(2),
            channel: None,
            ..Default::default()
        }));
        assert!(out.iter().any(|m| matches!(m.m, Some(Out::PutCancel(_)))));
        assert!(out.iter().any(|m| matches!(
            &m.m,
            Some(Out::FenceAck(f))
                if f.subject == Some(wire::fence_ack::Subject::PutId(101))
                    && f.outcome == wire::FenceOutcome::Drained as i32
        )));
        let ev = puts(&rig.events());
        assert_eq!(ev.len(), 1);
        assert!(
            ev[0].1.contains("cannot carry out"),
            "expected u32 page-count rejection, got {:?}",
            ev[0]
        );

        // 2. has_parent=true with missing or malformed parent digest fails closed with FenceAck.
        for (id, bad_parent) in [
            (102, None),
            (
                103,
                Some(wire::PrefixKey {
                    consumed_tokens: 64,
                    digest: vec![1, 2, 3],
                }),
            ),
        ] {
            let _ = rig.command(Command::Put {
                id,
                request: host_put(Some(key(64, 1))),
            });
            let out = rig.send(In::PutAccept(wire::PutAccept {
                put_id: id,
                first_page: 0,
                has_parent: true,
                parent: bad_parent,
                record_bytes: record_len(3),
                channel: None,
                ..Default::default()
            }));
            assert!(out.iter().any(|m| matches!(m.m, Some(Out::PutCancel(_)))));
            assert!(out.iter().any(|m| matches!(
                &m.m,
                Some(Out::FenceAck(f))
                    if f.subject == Some(wire::fence_ack::Subject::PutId(id))
                        && f.outcome == wire::FenceOutcome::Drained as i32
            )));
            let ev = puts(&rig.events());
            assert_eq!(ev.len(), 1);
            assert!(
                ev[0].1.contains("malformed parent key"),
                "put {id}: {:?}",
                ev[0]
            );
        }
    }

    #[test]
    fn unsolicited_stored_and_pre_begin_refused_are_ignored() {
        let mut rig = Rig::new();
        rig.open();

        let _ = rig.command(Command::Put {
            id: 50,
            request: host_put(None),
        });
        // Put 50 is still in Phase::Begun (not Committed): Stored must be ignored.
        let _ = rig.send(In::Stored(wire::Stored {
            put_id: 50,
            bytes: 12345,
        }));
        assert!(rig.events().is_empty());
        assert!(rig.engine.writer.puts.contains_key(&50));

        // Put 50 in Phase::WaitingBegin has not emitted PutBegin: PutRefused must be ignored.
        rig.engine.writer.puts.get_mut(&50).unwrap().phase = Phase::WaitingBegin;
        let _ = rig.send(In::PutRefused(wire::PutRefused {
            put_id: 50,
            reason: wire::Reason::Budget as i32,
            detail: String::new(),
        }));
        assert!(rig.events().is_empty());
        assert!(rig.engine.writer.puts.contains_key(&50));

        // Duplicate Stored while Committed put is waiting on channel drain must keep first bytes.
        {
            let put = rig.engine.writer.puts.get_mut(&50).unwrap();
            put.phase = Phase::Committed;
            put.out.channel_open = true;
        }
        let _ = rig.send(In::Stored(wire::Stored {
            put_id: 50,
            bytes: 12345,
        }));
        let _ = rig.send(In::Stored(wire::Stored {
            put_id: 50,
            bytes: 99999,
        }));
        assert!(rig.events().is_empty());
        rig.engine.net_put_closed(50);
        let ev = puts(&rig.events());
        assert_eq!(ev.len(), 1);
        assert!(
            ev[0].1.contains("bytes: 12345"),
            "duplicate Stored overwrote first byte count: {:?}",
            ev[0]
        );
    }

    #[test]
    fn missing_row_checksum_and_oob_window_fail_put_cleanly() {
        let mut rig = Rig::new();
        rig.open();

        // 1. Out-of-region window grant fails put with PutCancel + FenceAck(Drained).
        let _ = rig.command(Command::Put {
            id: 60,
            request: host_put(None),
        });
        let _ = rig.send(In::PutAccept(wire::PutAccept {
            put_id: 60,
            first_page: 0,
            has_parent: false,
            parent: None,
            record_bytes: record_len(3),
            channel: None,
            ..Default::default()
        }));
        let out = rig.send(In::PutGrant(wire::PutGrant {
            put_id: 60,
            window: Some(wire::WindowSpec {
                packed: None,
                index: 0,
                region: wire::Region::Staging as i32,
                offset: u64::MAX - 8,
                length: 3 * PAGE + ROW,
                record: 0,
                first_page: 0,
                page_count: 3,
                row: true,
            }),
        }));
        assert!(out.iter().any(|m| matches!(m.m, Some(Out::PutCancel(_)))));
        assert!(out.iter().any(|m| matches!(
            &m.m,
            Some(Out::FenceAck(f))
                if f.subject == Some(wire::fence_ack::Subject::PutId(60))
                    && f.outcome == wire::FenceOutcome::Drained as i32
        )));
        let ev = puts(&rig.events());
        assert_eq!(ev.len(), 1);
        assert!(ev[0].1.contains("outside its region"), "{:?}", ev[0]);

        // 2. Host source omitting row checksum for a row-bearing window fails put cleanly.
        let mut req = host_put(None);
        req.key = key(64, 2);
        req.chain_pages = 1;
        req.tail_pages = 1;
        req.source = PutSource::Host(Box::new(MissingRowChecksumBytes));
        let _ = rig.command(Command::Put {
            id: 61,
            request: req,
        });
        let _ = rig.send(In::PutAccept(wire::PutAccept {
            put_id: 61,
            first_page: 0,
            has_parent: false,
            parent: None,
            record_bytes: record_len(1),
            channel: None,
            ..Default::default()
        }));
        let _ = rig.send(In::PutGrant(wire::PutGrant {
            put_id: 61,
            window: Some(wire::WindowSpec {
                packed: None,
                index: 0,
                region: wire::Region::Staging as i32,
                offset: 0,
                length: PAGE + ROW,
                record: 0,
                first_page: 0,
                page_count: 1,
                row: true,
            }),
        }));
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut all_out = Vec::new();
        while rig.engine.writer.puts.contains_key(&61) && Instant::now() < deadline {
            rig.engine.pump(rig.now);
            all_out.extend(rig.engine.take_out());
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(!rig.engine.writer.puts.contains_key(&61));
        assert!(
            !all_out
                .iter()
                .any(|m| matches!(m.m, Some(Out::PutCommit(_)))),
            "missing row checksum must never emit PutCommit"
        );
        let ev = puts(&rig.events());
        assert_eq!(ev.len(), 1);
        assert!(ev[0].1.contains("checksums are missing"), "{:?}", ev[0]);
    }

    #[test]
    fn cancel_put_during_pending_meta_job_waits_for_drain_before_reporting() {
        let mut rig = Rig::new();
        rig.open();

        let req = host_put(None);
        let PutSource::Host(bytes) = req.source else {
            unreachable!();
        };
        let mut core = PackedGather::new(77, 2, vec![(false, None)]);
        core.pending.clear();
        core.local_pending = true;
        let begin = wire::PutBegin {
            put_id: 70,
            key: Some(codec::key_to(req.key)),
            chain_pages: req.chain_pages,
            ..Default::default()
        };
        let put = Engine::make_put(
            req.capture_role,
            req.child_paths,
            req.key,
            req.bucket,
            req.chain_pages,
            req.row,
            None,
            0,
            Source::Host(Arc::new(Mutex::new(bytes))),
            Phase::GatheringPacked,
            rig.now,
            false,
            Some(GatherPut {
                core,
                begin,
                suffix_records: Vec::new(),
            }),
            None,
        );
        rig.engine.writer.puts.insert(70, put);
        rig.engine.writer.begin_order.push_back(70);

        // Cancelling while MetaJob is still running must keep the put alive and busy.
        rig.engine.cancel_put(70);
        assert!(rig.engine.writer.puts.contains_key(&70));
        assert!(rig.engine.writer.busy());
        assert!(
            rig.events().is_empty(),
            "put must not report Cancelled before MetaJob drains"
        );

        // Stale query ID must be ignored.
        rig.engine.on_put_meta_done(70, 999, Ok(Vec::new()));
        assert!(rig.engine.writer.puts.contains_key(&70));
        assert!(rig.engine.writer.busy());

        // Matching MetaJob completion drains local_pending and reports Cancelled once.
        rig.engine.on_put_meta_done(70, 77, Ok(Vec::new()));
        assert!(!rig.engine.writer.puts.contains_key(&70));
        assert!(!rig.engine.writer.busy());
        let ev = puts(&rig.events());
        assert_eq!(ev, vec![(70, "Cancelled".to_string())]);
    }
}
