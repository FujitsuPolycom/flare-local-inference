/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Window copying shared by exports and puts.
use std::collections::{HashMap, HashSet};

use super::{
    super::{
        exporter::Checksums,
        net::{Channel, Filled},
        wire,
    },
    Engine, Ranks,
    hostfill::{FillJob, FillOwner},
    ranks::{PeerSet, PeerWindow, XferOwner},
};
use crate::{Error, Result};

#[derive(Default)]
pub(super) struct Outbound {
    pub channel: Option<Channel>,
    pub channel_open: bool,
    pub slots: HashMap<u32, u32>,
    pub sends_outstanding: u32,
    pub peers: PeerSet,
    pub host_filling: HashSet<u32>,
    pub host_sums: HashMap<u32, Checksums>,
    pub jobs_outstanding: u32,
}

impl Outbound {
    pub fn release_slots(&mut self, staging: Option<&super::super::net::Staging>) {
        if self.channel_open || self.jobs_outstanding != 0 {
            return;
        }
        if let Some(staging) = staging {
            for (_, slot) in self.slots.drain() {
                staging.release(slot);
            }
        }
    }

    pub fn running(&self, index: u32) -> bool {
        self.host_filling.contains(&index)
            || self
                .peers
                .windows
                .get(&index)
                .is_some_and(|w| !w.left.is_empty())
    }

    pub fn fill_host(
        &mut self,
        owner: FillOwner,
        spec: wire::WindowSpec,
        address: usize,
        slot: Option<u32>,
        ranks: Option<&Ranks>,
        work: Box<dyn FnOnce(&mut [u8]) -> Result<Checksums> + Send>,
    ) -> FillJob {
        self.jobs_outstanding += 1;
        self.host_filling.insert(spec.index);
        let scatter = ranks.filter(|_| slot.is_none()).map(|r| r.layout.clone());
        FillJob {
            owner,
            window: spec.index,
            work: Box::new(move || {
                let window_len = usize::try_from(spec.length)
                    .ok()
                    .filter(|&len| len <= isize::MAX as usize)
                    .ok_or_else(|| Error::new("outbound window length exceeds address space"))?;
                if window_len > 0 && address == 0 {
                    return Err(Error::new("outbound window address is null"));
                }
                if let (Some(_), Some(manifest)) = (&scatter, spec.packed.as_ref()) {
                    let mine_len =
                        usize::try_from(crate::shared::packed::owner_leg_bytes(manifest, Some(0))?)
                            .map_err(|_| Error::new("packed leg length exceeds address space"))?;
                    if mine_len == 0 {
                        return Ok(Checksums {
                            pages: Vec::new(),
                            row: None,
                        });
                    }
                    if mine_len > window_len {
                        return Err(Error::new("packed leg length exceeds outbound window"));
                    }
                    let mut local = vec![0u8; mine_len];
                    let sums = work(&mut local)?;
                    // SAFETY: the transfer retains the shared window until fenced and rank 0
                    // writes only its disjoint owned units.
                    unsafe {
                        crate::shared::packed::scatter_leg_disjoint(
                            manifest,
                            0,
                            address as *mut u8,
                            window_len,
                            &local,
                        )?;
                    }
                    return Ok(sums);
                }
                if spec.packed.is_some() && window_len == 0 {
                    return Ok(Checksums {
                        pages: Vec::new(),
                        row: None,
                    });
                }
                if let Some(layout) = scatter {
                    let expected_window = layout
                        .checked_window_bytes(spec.page_count, spec.row)
                        .ok_or_else(|| Error::new("outbound window byte length overflow"))?;
                    if expected_window != spec.length {
                        return Err(Error::new("outbound window length disagrees with layout"));
                    }
                    let slice_len = layout
                        .checked_slice_bytes(0, spec.page_count, spec.row)
                        .and_then(|len| usize::try_from(len).ok())
                        .ok_or_else(|| Error::new("outbound slice length overflows"))?;
                    if slice_len > window_len {
                        return Err(Error::new("outbound slice length exceeds window"));
                    }
                    let mut packed = vec![0u8; slice_len];
                    let sums = work(&mut packed)?;
                    let dst = if window_len == 0 {
                        std::ptr::NonNull::<u8>::dangling().as_ptr()
                    } else {
                        address as *mut u8
                    };
                    // SAFETY: the transfer retains the shared window until fenced, `dst` is
                    // valid for `window_len` bytes (dangling only when `window_len == 0`), and
                    // `scatter_disjoint` writes only rank 0's disjoint slices without forming a
                    // mutable reference over peer ranks' concurrently written regions.
                    unsafe {
                        layout.scatter_disjoint(
                            0,
                            dst,
                            window_len,
                            spec.page_count,
                            spec.row,
                            &packed,
                        )?;
                    }
                    return Ok(sums);
                }
                if window_len == 0 {
                    return work(&mut []);
                }
                // SAFETY: the transfer keeps the mapped window until this completion is collected,
                // `address` is non-null, and `window_len <= isize::MAX`.
                let dst = unsafe { std::slice::from_raw_parts_mut(address as *mut u8, window_len) };
                work(dst)
            }),
        }
    }

    pub fn fan_out(&mut self, mut ranks: Option<&mut Ranks>, spec: wire::WindowSpec) -> Result<()> {
        let shared: Vec<_> = self
            .peers
            .parts
            .iter()
            .filter(|p| p.shared && p.done.is_none())
            .map(|p| (p.rank, p.xfer))
            .collect();
        let mut dispatched = std::collections::BTreeSet::new();
        let mut failed_rank = None;
        for (rank, xfer) in shared {
            if ranks.as_mut().is_some_and(|ranks| {
                ranks.send_window(
                    rank,
                    super::super::rank::Window {
                        xfer,
                        spec: Some(spec.clone()),
                        sums: None,
                    },
                )
            }) {
                dispatched.insert(rank);
            } else {
                failed_rank = Some(rank);
                break;
            }
        }
        if !dispatched.is_empty() {
            self.peers.windows.insert(
                spec.index,
                PeerWindow {
                    left: dispatched,
                    sums: Vec::new(),
                },
            );
        }
        if let Some(rank) = failed_rank {
            return Err(Error::new(format!("rank {rank}'s link is down")));
        }
        Ok(())
    }

    pub fn filled(
        &mut self,
        spec: wire::WindowSpec,
        sums: Checksums,
        channel: bool,
        ranked: bool,
    ) -> Result<Option<(Checksums, Vec<wire::RankSums>)>> {
        if channel {
            let sent = self.slots.get(&spec.index).is_some_and(|slot| {
                self.channel.as_ref().is_some_and(|channel| {
                    channel.send(Filled {
                        index: spec.index,
                        row_xxh3: sums.row,
                        page_xxh3: sums.pages.clone(),
                        slot: *slot,
                        length: spec.length,
                    })
                })
            });
            if !sent {
                return Err(Error::new("the data channel is gone"));
            }
            self.sends_outstanding += 1;
            return Ok(None);
        }
        let mut rank_sums = Vec::new();
        if ranked {
            if let Some(peer_window) = self.peers.windows.get(&spec.index) {
                if !peer_window.left.is_empty() {
                    return Err(Error::new(
                        "shared window completed before every peer rank reported done",
                    ));
                }
                if peer_window
                    .sums
                    .iter()
                    .any(|(rank, _)| u32::try_from(*rank).is_err())
                {
                    return Err(Error::new("peer rank exceeds wire limit"));
                }
            }
            let peers = self.peers.windows.remove(&spec.index);
            if spec.packed.is_some() {
                return Ok(Some((
                    Checksums {
                        pages: Vec::new(),
                        row: None,
                    },
                    Vec::new(),
                )));
            }
            for (rank, sums) in
                std::iter::once((0, sums)).chain(peers.into_iter().flat_map(|p| p.sums))
            {
                let rank =
                    u32::try_from(rank).map_err(|_| Error::new("peer rank exceeds wire limit"))?;
                rank_sums.push(wire::RankSums {
                    rank,
                    page_xxh3: sums.pages,
                    row_xxh3: sums.row.unwrap_or(0),
                    has_row: sums.row.is_some(),
                });
            }
            return Ok(Some((
                Checksums {
                    pages: Vec::new(),
                    row: None,
                },
                rank_sums,
            )));
        }
        Ok(Some((sums, rank_sums)))
    }
}

impl Engine {
    pub(super) fn collect_outbound_fills(&mut self) {
        for done in self.collect_fills() {
            let owner = match done.owner {
                FillOwner::Export(id) => XferOwner::Export(id),
                FillOwner::Put(id) => XferOwner::Put(id),
            };
            let Some(out) = self.outbound(owner) else {
                continue;
            };
            out.jobs_outstanding = out.jobs_outstanding.saturating_sub(1);
            out.host_filling.remove(&done.window);
            match done.result {
                Ok(sums) => {
                    out.host_sums.insert(done.window, sums);
                }
                Err(error) => self.fail_outbound(owner, error),
            }
            self.drive_outbound(owner, Some(done.window));
        }
    }

    pub(super) fn window_shape(&self, channel: bool) -> (u64, u64) {
        match &self.ranks {
            Some(ranks) if channel => (ranks.layout.rank(0).page_len, ranks.layout.rank(0).row_len),
            _ => (self.st.page_record_bytes(), self.st.row_record_bytes()),
        }
    }

    pub(super) fn window_sums(&self, spec: wire::WindowSpec, channel: bool) -> Result<Checksums> {
        let memory = self.memory();
        let bytes = memory
            .as_ref()
            .and_then(|m| m.region(spec.region()))
            .and_then(|r| r.bytes(spec.offset, spec.length))
            .ok_or_else(|| Error::new("window outside its region"))?;
        let layout = super::super::slice::SliceLayout::new(&self.st.scope.geometry)?;
        let sums = match (&self.ranks, channel) {
            (Some(_), true) => layout.packed_sums(0, bytes, spec.page_count, spec.row)?,
            (Some(_), false) => layout.slice_sums(0, bytes, spec.page_count, spec.row)?,
            (None, _) => layout.whole_sums(bytes, spec.page_count, spec.row)?,
        };
        Ok(sums)
    }

    pub(super) fn outbound_sent(&mut self, owner: XferOwner, index: u32, slot: u32) {
        if let Some(out) = self.outbound(owner) {
            out.sends_outstanding = out.sends_outstanding.saturating_sub(1);
            if out.slots.get(&index) == Some(&slot) {
                out.slots.remove(&index);
                self.free_slot(slot);
            }
        }
        self.drive_outbound(owner, None);
    }

    pub(super) fn outbound(&mut self, owner: XferOwner) -> Option<&mut Outbound> {
        match owner {
            XferOwner::Export(id) => self.source.outbound(id),
            XferOwner::Put(id) => self.writer.outbound(id),
            XferOwner::Claim(_) => None,
        }
    }

    pub(super) fn cancel_outbound_peers(&mut self, owner: XferOwner) {
        let cancels = self
            .outbound(owner)
            .map(|out| out.peers.take_uncancelled())
            .unwrap_or_default();
        if let Some(ranks) = &mut self.ranks {
            for xfer in cancels {
                ranks.cancel(xfer);
            }
        }
    }

    pub(super) fn fail_outbound(&mut self, owner: XferOwner, error: Error) {
        match owner {
            XferOwner::Export(id) => {
                self.source_failed(id, error);
            }
            XferOwner::Put(id) => self.fail_put(id, error),
            XferOwner::Claim(_) => unreachable!(),
        }
    }

    pub(super) fn drive_outbound(&mut self, owner: XferOwner, index: Option<u32>) {
        match owner {
            XferOwner::Export(id) => {
                if let Some(index) = index {
                    self.export_after_peer_window(id, index);
                }
                self.drive_export(id);
            }
            XferOwner::Put(id) => {
                if let Some(index) = index {
                    self.put_after_peer_window(id, index);
                }
                self.drive_put(id);
            }
            XferOwner::Claim(_) => unreachable!(),
        }
    }
}

/// Shared packed-query bookkeeping and per-record world offer assembly used by both
/// puts (`writer.rs`) and host-tier exports (`source.rs`).
pub(super) struct PackedGather {
    pub query: u64,
    pub rank0_entries: Vec<(bool, Option<wire::PackedOffer>)>,
    pub pending: std::collections::BTreeSet<usize>,
    pub peer_replies: HashMap<usize, Vec<(bool, Option<wire::PackedOffer>)>>,
    pub local_pending: bool,
}

impl PackedGather {
    pub fn new(
        query: u64,
        world: usize,
        rank0_entries: Vec<(bool, Option<wire::PackedOffer>)>,
    ) -> Self {
        Self {
            query,
            rank0_entries,
            pending: (1..world).collect(),
            peer_replies: HashMap::new(),
            local_pending: false,
        }
    }

    /// Record one peer rank's reply. Returns `None` for stale/duplicate replies,
    /// `Some(Ok(all_peers_done))` on valid replies, or `Some(Err(reason))` on error.
    pub fn record_peer_reply(
        &mut self,
        rank: usize,
        query: u64,
        result: std::result::Result<Vec<(bool, Option<wire::PackedOffer>)>, String>,
    ) -> Option<std::result::Result<bool, String>> {
        if self.query != query || !self.pending.contains(&rank) {
            return None;
        }
        let expected_len = self.rank0_entries.len();
        match result {
            Ok(entries) if entries.len() == expected_len => {
                self.pending.remove(&rank);
                self.peer_replies.insert(rank, entries);
                Some(Ok(self.pending.is_empty()))
            }
            Ok(_) => Some(Err(format!("rank {rank} sent a malformed packed reply"))),
            Err(why) => Some(Err(format!("rank {rank}: {why}"))),
        }
    }

    pub fn record_is_packed(&self, index: usize, world: usize) -> bool {
        self.rank0_entries.get(index).is_some_and(|e| e.0)
            || (1..world).any(|r| {
                self.peer_replies
                    .get(&r)
                    .and_then(|entries| entries.get(index))
                    .is_some_and(|e| e.0)
            })
    }

    pub fn any_packed(&self, world: usize) -> bool {
        (0..self.rank0_entries.len()).any(|i| self.record_is_packed(i, world))
    }

    /// Record indices that need rank 0's local raw v3 literal offer synthesized off-loop.
    pub fn missing_rank0_indices(&self, world: usize, all_if_any: bool) -> Vec<usize> {
        if all_if_any {
            if !self.any_packed(world) {
                return Vec::new();
            }
            (0..self.rank0_entries.len())
                .filter(|&i| self.rank0_entries[i].1.is_none())
                .collect()
        } else {
            (0..self.rank0_entries.len())
                .filter(|&i| self.record_is_packed(i, world) && self.rank0_entries[i].1.is_none())
                .collect()
        }
    }

    pub fn apply_rank0_literals(&mut self, offers: Vec<(usize, wire::PackedOffer)>) {
        for (i, offer) in offers {
            if let Some(slot) = self.rank0_entries.get_mut(i) {
                slot.1 = Some(offer);
            }
        }
    }

    pub fn merge_record(
        &self,
        index: usize,
        world_ranks: &[crate::record::RankSizes],
        first_page: u64,
        pages: u32,
        row: bool,
    ) -> Result<wire::PackedOffer> {
        let world = world_ranks.len();
        if world == 0 {
            return Err(Error::new("merged packed offer requires at least one rank"));
        }
        let pages_usize =
            usize::try_from(pages).map_err(|_| Error::new("merged packed offer page overflow"))?;
        if !crate::shared::packed::fits_units(pages_usize, row, world) {
            return Err(Error::new("merged packed offer exceeds MAX_UNITS"));
        }
        let mut per_rank: Vec<&wire::PackedOffer> = Vec::with_capacity(world);
        let r0 = self
            .rank0_entries
            .get(index)
            .and_then(|entry| entry.1.as_ref())
            .ok_or_else(|| Error::new("missing rank 0 packed offer"))?;
        per_rank.push(r0);
        for r in 1..world {
            let offer = self
                .peer_replies
                .get(&r)
                .and_then(|v| v.get(index))
                .and_then(|e| e.1.as_ref())
                .ok_or_else(|| Error::new(format!("rank {r} omitted a packed offer")))?;
            per_rank.push(offer);
        }
        crate::shared::packed::merge_rank_offers(&per_rank, world_ranks, first_page, pages, row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        pool::{
            engine::ranks::{Identity, PeerPart},
            rank::memory_links,
            slice::{SliceLayout, SliceSums},
        },
        shared::{Geometry, RankPlanes},
    };
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    fn layout_for_ranks(world: usize) -> Arc<SliceLayout> {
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

    fn one_peer_ranks() -> (Ranks, crate::pool::rank::RankLink) {
        let (zero, agent) = memory_links();
        let ranks = Ranks::new(
            vec![zero],
            layout_for_ranks(2),
            Identity {
                secret: [1; 32],
                nonce: [2; 16],
                fingerprint: [3; 16],
                gpus: vec![[4; 16]],
            },
        )
        .unwrap();
        (ranks, agent)
    }

    fn two_peer_ranks() -> (
        Ranks,
        crate::pool::rank::RankLink,
        crate::pool::rank::RankLink,
    ) {
        let (zero1, agent1) = memory_links();
        let (zero2, agent2) = memory_links();
        let ranks = Ranks::new(
            vec![zero1, zero2],
            layout_for_ranks(3),
            Identity {
                secret: [1; 32],
                nonce: [2; 16],
                fingerprint: [3; 16],
                gpus: vec![[4; 16], [5; 16]],
            },
        )
        .unwrap();
        (ranks, agent1, agent2)
    }

    fn shared_peer(rank: usize, xfer: u64) -> PeerPart {
        PeerPart {
            rank,
            xfer,
            shared: true,
            done: None,
            done_at: None,
            excluded_wait: std::time::Duration::ZERO,
            quarantined: false,
            cancelled: false,
        }
    }

    fn test_spec(index: u32, length: u64, pages: u32, row: bool) -> wire::WindowSpec {
        wire::WindowSpec {
            index,
            length,
            page_count: pages,
            row,
            ..Default::default()
        }
    }

    #[test]
    fn fill_host_scatters_disjoint_slices_and_rejects_invalid_bounds() {
        let (ranks, _agent) = one_peer_ranks();
        let mut out = Outbound::default();

        // 1. Multi-rank raw shared window writes only rank 0's disjoint slice without touching
        //    peer rank 1's bytes.
        let mut shared_buf = vec![0xCCu8; 8192];
        let job = out.fill_host(
            FillOwner::Put(1),
            test_spec(0, 8192, 1, false),
            shared_buf.as_mut_ptr() as usize,
            None,
            Some(&ranks),
            Box::new(|dst| {
                assert_eq!(dst.len(), 4096);
                dst.fill(0xAA);
                Ok(Checksums {
                    pages: vec![7],
                    row: None,
                })
            }),
        );
        let sums = (job.work)().unwrap();
        assert_eq!(sums.pages, vec![7]);
        assert!(shared_buf[..4096].iter().all(|&b| b == 0xAA));
        assert!(shared_buf[4096..].iter().all(|&b| b == 0xCC));

        // 2. Multi-rank packed disjoint scatter writes only rank 0's unit; exact-fit
        //    `mine_len == window_len` succeeds, oversized `mine_len > window_len` fails closed,
        //    and nonzero windows with a null address fail closed even when rank 0 owns zero bytes.
        let mut packed_buf = vec![0xDDu8; 8192];
        let mut spec_packed = test_spec(1, 8192, 1, false);
        spec_packed.packed = Some(wire::PackedWindow {
            units: vec![
                wire::PackedUnit {
                    stored_rank: 0,
                    stored_length: 4096,
                    original_length: 4096,
                    ..Default::default()
                },
                wire::PackedUnit {
                    stored_rank: 1,
                    stored_length: 4096,
                    original_length: 4096,
                    ..Default::default()
                },
            ],
        });
        let job = out.fill_host(
            FillOwner::Export(2),
            spec_packed.clone(),
            packed_buf.as_mut_ptr() as usize,
            None,
            Some(&ranks),
            Box::new(|dst| {
                assert_eq!(dst.len(), 4096);
                dst.fill(0x55);
                Ok(Checksums {
                    pages: Vec::new(),
                    row: None,
                })
            }),
        );
        (job.work)().unwrap();
        assert!(packed_buf[..4096].iter().all(|&b| b == 0x55));
        assert!(packed_buf[4096..].iter().all(|&b| b == 0xDD));

        // Exact-fit packed leg (`mine_len == window_len`) succeeds and fills the window.
        let mut exact_packed_buf = vec![0x00u8; 4096];
        let mut exact_packed = test_spec(29, 4096, 1, false);
        exact_packed.packed = Some(wire::PackedWindow {
            units: vec![wire::PackedUnit {
                stored_rank: 0,
                stored_length: 4096,
                original_length: 4096,
                ..Default::default()
            }],
        });
        let job = out.fill_host(
            FillOwner::Export(29),
            exact_packed,
            exact_packed_buf.as_mut_ptr() as usize,
            None,
            Some(&ranks),
            Box::new(|dst| {
                assert_eq!(dst.len(), 4096);
                dst.fill(0x66);
                Ok(Checksums {
                    pages: Vec::new(),
                    row: None,
                })
            }),
        );
        (job.work)().unwrap();
        assert!(exact_packed_buf.iter().all(|&b| b == 0x66));

        // Packed leg exceeding window_len fails closed before allocation or calling work.
        let mut oversized_packed = spec_packed.clone();
        oversized_packed.length = 2048;
        let job = out.fill_host(
            FillOwner::Export(30),
            oversized_packed,
            packed_buf.as_mut_ptr() as usize,
            None,
            Some(&ranks),
            Box::new(|_| unreachable!("work must not run when packed leg exceeds window")),
        );
        assert!((job.work)().is_err());

        // Null address on packed disjoint scatter with non-zero rank 0 leg fails closed.
        let job = out.fill_host(
            FillOwner::Export(3),
            spec_packed,
            0,
            None,
            Some(&ranks),
            Box::new(|_| unreachable!("work must not run on null address")),
        );
        assert!((job.work)().is_err());

        // Packed disjoint window with no rank 0 units returns empty checksums on a valid buffer
        // without touching peer bytes, and rejects null address when window_len > 0.
        let mut peer_only_buf = vec![0xEEu8; 4096];
        let mut peer_only_packed = test_spec(2, 4096, 1, false);
        peer_only_packed.packed = Some(wire::PackedWindow {
            units: vec![wire::PackedUnit {
                stored_rank: 1,
                stored_length: 4096,
                original_length: 4096,
                ..Default::default()
            }],
        });
        let job = out.fill_host(
            FillOwner::Export(4),
            peer_only_packed.clone(),
            peer_only_buf.as_mut_ptr() as usize,
            None,
            Some(&ranks),
            Box::new(|_| unreachable!("work must not run when rank 0 owns zero bytes")),
        );
        let sums = (job.work)().unwrap();
        assert!(sums.pages.is_empty() && sums.row.is_none());
        assert!(peer_only_buf.iter().all(|&b| b == 0xEE));

        let job = out.fill_host(
            FillOwner::Export(34),
            peer_only_packed,
            0,
            None,
            Some(&ranks),
            Box::new(|_| unreachable!("work must not run on null address for nonzero window")),
        );
        assert!((job.work)().is_err());

        // 3. Raw multi-rank scatter rejects oversized slice_len > window_len before allocation,
        //    rejects null address for any nonzero window (even if local slice_len == 0), and
        //    executes work cleanly on a zero-length empty window at address 0.
        let job = out.fill_host(
            FillOwner::Put(31),
            test_spec(31, 8192, u32::MAX, false),
            shared_buf.as_mut_ptr() as usize,
            None,
            Some(&ranks),
            Box::new(|_| unreachable!("work must not run when slice exceeds window")),
        );
        assert!((job.work)().is_err());
        let job = out.fill_host(
            FillOwner::Put(32),
            test_spec(32, 4096, 0, false),
            0,
            None,
            Some(&ranks),
            Box::new(|_| unreachable!("work must not run when nonzero window address is null")),
        );
        assert!((job.work)().is_err());
        let job = out.fill_host(
            FillOwner::Put(5),
            test_spec(3, 8192, 1, false),
            0,
            None,
            Some(&ranks),
            Box::new(|_| unreachable!("work must not run on null address")),
        );
        assert!((job.work)().is_err());
        let raw_zero_called = Arc::new(AtomicBool::new(false));
        let mark_raw = Arc::clone(&raw_zero_called);
        let job = out.fill_host(
            FillOwner::Put(6),
            test_spec(4, 0, 0, false),
            0,
            None,
            Some(&ranks),
            Box::new(move |dst| {
                assert!(dst.is_empty());
                mark_raw.store(true, Ordering::SeqCst);
                Ok(Checksums {
                    pages: vec![99],
                    row: None,
                })
            }),
        );
        assert_eq!((job.work)().unwrap().pages, vec![99]);
        assert!(raw_zero_called.load(Ordering::SeqCst));

        // 4. Non-shared path handles valid slice, zero-length packed window at address 0,
        //    zero-length raw window at address 0, and rejects null address or > isize::MAX length.
        let mut single_buf = vec![0u8; 64];
        let job = out.fill_host(
            FillOwner::Put(7),
            test_spec(5, 64, 1, false),
            single_buf.as_mut_ptr() as usize,
            Some(0),
            None,
            Box::new(|dst| {
                dst.fill(0x77);
                Ok(Checksums {
                    pages: vec![12],
                    row: None,
                })
            }),
        );
        assert_eq!((job.work)().unwrap().pages, vec![12]);
        assert!(single_buf.iter().all(|&b| b == 0x77));

        let mut non_shared_packed_zero = test_spec(33, 0, 0, false);
        non_shared_packed_zero.packed = Some(wire::PackedWindow { units: Vec::new() });
        let job = out.fill_host(
            FillOwner::Export(33),
            non_shared_packed_zero,
            0,
            Some(0),
            None,
            Box::new(|_| unreachable!("work must not run on zero-length packed window")),
        );
        let sums = (job.work)().unwrap();
        assert!(sums.pages.is_empty() && sums.row.is_none());

        let non_shared_zero_called = Arc::new(AtomicBool::new(false));
        let mark_single = Arc::clone(&non_shared_zero_called);
        let job = out.fill_host(
            FillOwner::Put(8),
            test_spec(6, 0, 0, false),
            0,
            Some(0),
            None,
            Box::new(move |dst| {
                assert!(dst.is_empty());
                mark_single.store(true, Ordering::SeqCst);
                Ok(Checksums {
                    pages: vec![88],
                    row: None,
                })
            }),
        );
        assert_eq!((job.work)().unwrap().pages, vec![88]);
        assert!(non_shared_zero_called.load(Ordering::SeqCst));

        let job = out.fill_host(
            FillOwner::Put(9),
            test_spec(7, 64, 1, false),
            0,
            Some(0),
            None,
            Box::new(|_| unreachable!("work must not run on null address")),
        );
        assert!((job.work)().is_err());

        let job = out.fill_host(
            FillOwner::Put(10),
            test_spec(8, u64::MAX, 1, false),
            single_buf.as_mut_ptr() as usize,
            Some(0),
            None,
            Box::new(|_| unreachable!("work must not run on oversized length")),
        );
        assert!((job.work)().is_err());
    }

    #[test]
    fn fan_out_tracks_only_dispatched_peers_on_partial_or_total_failure() {
        // Total failure (ranks = None): no PeerWindow entry is left behind.
        let mut out_none = Outbound::default();
        out_none.peers.parts.push(shared_peer(1, 10));
        out_none.peers.parts.push(shared_peer(2, 11));
        assert!(
            out_none
                .fan_out(None, test_spec(0, 8192, 1, false))
                .is_err()
        );
        assert!(out_none.peers.windows.is_empty());
        assert!(!out_none.running(0));

        // Partial failure: rank 1 succeeds, missing rank 3 fails, and live rank 2 after it is
        // never contacted. Only rank 1 is recorded in PeerWindow.left so draining rank 1 clears
        // running(0), while rank 2's live link receives zero Window messages.
        let (mut ranks, mut agent1, mut agent2) = two_peer_ranks();
        ranks.bind([6; 16]);
        for (rank, gpu, nonce, agent) in [
            (1u32, vec![4; 16], vec![11; 16], &mut agent1),
            (2u32, vec![5; 16], vec![12; 16], &mut agent2),
        ] {
            assert!(agent.send_rank(crate::pool::rank::Msg::AgentHello {
                rank,
                world: 3,
                layout: vec![3; 16],
                gpu_uuid: gpu,
                agent_nonce: nonce,
            }));
            assert!(agent.send_rank(crate::pool::rank::Msg::Attached {
                manager_incarnation: 1,
                generation: 1,
                mode: wire::RankMode::RankShared as i32,
            }));
        }
        for _ in 0..50 {
            let _ = ranks.poll();
            if ranks.attached(1) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(ranks.attached(1), "both peer ranks must attach");
        let xfer1 = ranks
            .open(1, XferOwner::Put(1), Default::default())
            .expect("open rank 1 transfer");
        let xfer2 = ranks
            .open(2, XferOwner::Put(1), Default::default())
            .expect("open rank 2 transfer");

        let mut out = Outbound::default();
        out.peers.parts.push(shared_peer(1, xfer1));
        out.peers.parts.push(shared_peer(3, 11));
        out.peers.parts.push(shared_peer(2, xfer2));
        let err = out
            .fan_out(Some(&mut ranks), test_spec(0, 8192, 1, false))
            .unwrap_err()
            .to_string();
        assert!(err.contains("rank 3"), "unexpected error: {err}");
        let mut rank1_msgs = Vec::new();
        for _ in 0..50 {
            agent1.poll_rank(&mut rank1_msgs);
            if rank1_msgs.iter().any(|m| {
                matches!(
                    m,
                    crate::pool::rank::Incoming::Message(crate::pool::rank::Msg::Window(_))
                )
            }) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(
            rank1_msgs.iter().any(|m| matches!(
                m,
                crate::pool::rank::Incoming::Message(crate::pool::rank::Msg::Window(w))
                    if w.xfer == xfer1
            )),
            "rank 1 must receive its dispatched Window message"
        );
        let mut rank2_msgs = Vec::new();
        agent2.poll_rank(&mut rank2_msgs);
        assert!(
            rank2_msgs.iter().all(|m| !matches!(
                m,
                crate::pool::rank::Incoming::Message(crate::pool::rank::Msg::Window(_))
            )),
            "live rank 2 must not receive a Window message after rank 3 failed"
        );
        let win = out.peers.windows.get(&0).expect("rank 1 tracked");
        assert_eq!(win.left.iter().copied().collect::<Vec<_>>(), vec![1]);
        assert!(out.running(0));
        out.peers
            .window_done(
                0,
                1,
                Ok(()),
                Some(SliceSums {
                    pages: vec![1],
                    row: None,
                }),
            )
            .unwrap()
            .unwrap();
        assert!(!out.running(0));

        // Full success: rank 1 tracked cleanly.
        let xfer_ok = ranks
            .open(1, XferOwner::Put(2), Default::default())
            .expect("open second rank 1 transfer");
        let mut out_ok = Outbound::default();
        out_ok.peers.parts.push(shared_peer(1, xfer_ok));
        out_ok
            .fan_out(Some(&mut ranks), test_spec(7, 8192, 1, false))
            .unwrap();
        assert_eq!(
            out_ok.peers.windows[&7]
                .left
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec![1]
        );
    }

    #[test]
    fn filled_rejects_premature_completion_without_dropping_peer_tracking_for_raw_and_packed() {
        let mut out = Outbound::default();
        // Raw ranked window with rank 1 still pending.
        out.peers.windows.insert(
            0,
            PeerWindow {
                left: [1].into_iter().collect(),
                sums: Vec::new(),
            },
        );
        let r0_sums = Checksums {
            pages: vec![11],
            row: Some(22),
        };
        assert!(
            out.filled(test_spec(0, 8192, 1, true), r0_sums.clone(), false, true)
                .is_err()
        );
        assert!(out.peers.windows.contains_key(&0));
        assert!(out.running(0));

        // Once rank 1 finishes, raw ranked filled() succeeds and includes both ranks' checksums.
        out.peers
            .window_done(
                0,
                1,
                Ok(()),
                Some(SliceSums {
                    pages: vec![33],
                    row: Some(44),
                }),
            )
            .unwrap()
            .unwrap();
        let (_, rank_sums) = out
            .filled(test_spec(0, 8192, 1, true), r0_sums, false, true)
            .unwrap()
            .unwrap();
        assert_eq!(rank_sums.len(), 2);
        assert_eq!(rank_sums[0].rank, 0);
        assert_eq!(rank_sums[0].page_xxh3, vec![11]);
        assert_eq!(rank_sums[1].rank, 1);
        assert_eq!(rank_sums[1].page_xxh3, vec![33]);
        assert!(!out.peers.windows.contains_key(&0));

        // Packed ranked window with rank 1 still pending also rejects without dropping tracking.
        out.peers.windows.insert(
            1,
            PeerWindow {
                left: [1].into_iter().collect(),
                sums: Vec::new(),
            },
        );
        let mut packed_spec = test_spec(1, 8192, 1, false);
        packed_spec.packed = Some(wire::PackedWindow { units: Vec::new() });
        assert!(
            out.filled(
                packed_spec.clone(),
                Checksums {
                    pages: Vec::new(),
                    row: None,
                },
                false,
                true,
            )
            .is_err()
        );
        assert!(out.peers.windows.contains_key(&1));
        out.peers
            .window_done(
                1,
                1,
                Ok(()),
                Some(SliceSums {
                    pages: Vec::new(),
                    row: None,
                }),
            )
            .unwrap()
            .unwrap();
        let (sums, rank_sums) = out
            .filled(
                packed_spec,
                Checksums {
                    pages: Vec::new(),
                    row: None,
                },
                false,
                true,
            )
            .unwrap()
            .unwrap();
        assert!(sums.pages.is_empty() && sums.row.is_none());
        assert!(rank_sums.is_empty());

        // Rank exceeding u32::MAX fails closed without removing the peer window entry or its sums
        // for both raw and packed ranked windows.
        #[cfg(target_pointer_width = "64")]
        {
            let overflow_rank = usize::try_from(u32::MAX).unwrap() + 1;
            out.peers.windows.insert(
                2,
                PeerWindow {
                    left: std::collections::BTreeSet::new(),
                    sums: vec![(
                        overflow_rank,
                        SliceSums {
                            pages: vec![55],
                            row: None,
                        },
                    )],
                },
            );
            let err = out
                .filled(
                    test_spec(2, 8192, 1, false),
                    Checksums {
                        pages: vec![11],
                        row: None,
                    },
                    false,
                    true,
                )
                .unwrap_err()
                .to_string();
            assert!(err.contains("wire limit"), "unexpected error: {err}");
            let preserved = out
                .peers
                .windows
                .get(&2)
                .expect("raw peer window preserved");
            assert_eq!(preserved.sums.len(), 1);
            assert_eq!(preserved.sums[0].0, overflow_rank);
            assert_eq!(preserved.sums[0].1.pages, vec![55]);

            out.peers.windows.insert(
                3,
                PeerWindow {
                    left: std::collections::BTreeSet::new(),
                    sums: vec![(
                        overflow_rank,
                        SliceSums {
                            pages: vec![66],
                            row: None,
                        },
                    )],
                },
            );
            let mut overflow_packed = test_spec(3, 8192, 1, false);
            overflow_packed.packed = Some(wire::PackedWindow { units: Vec::new() });
            let err = out
                .filled(
                    overflow_packed,
                    Checksums {
                        pages: Vec::new(),
                        row: None,
                    },
                    false,
                    true,
                )
                .unwrap_err()
                .to_string();
            assert!(err.contains("wire limit"), "unexpected error: {err}");
            let preserved_packed = out
                .peers
                .windows
                .get(&3)
                .expect("packed peer window preserved");
            assert_eq!(preserved_packed.sums.len(), 1);
            assert_eq!(preserved_packed.sums[0].0, overflow_rank);
            assert_eq!(preserved_packed.sums[0].1.pages, vec![66]);
        }
    }

    #[test]
    fn packed_gather_preserves_pending_on_error_and_handles_missing_or_oob_safely() {
        let mut gather = PackedGather::new(5, 3, vec![(false, None)]);
        // Wrong query ID is ignored.
        assert!(
            gather
                .record_peer_reply(1, 99, Ok(vec![(false, None)]))
                .is_none()
        );

        // Malformed reply from rank 1 returns Err without removing rank 1 from pending.
        assert!(
            gather
                .record_peer_reply(1, 5, Ok(Vec::new()))
                .unwrap()
                .is_err()
        );
        assert!(gather.pending.contains(&1));

        // Valid reply from rank 2 must report Ok(false) because rank 1 is still pending.
        assert_eq!(
            gather.record_peer_reply(2, 5, Ok(vec![(false, None)])),
            Some(Ok(false))
        );
        // Querying record_is_packed / any_packed while rank 1 is absent must not panic.
        assert!(!gather.record_is_packed(0, 3));
        assert!(!gather.any_packed(3));
        assert!(!gather.record_is_packed(99, 3));

        // Error reply from rank 1 keeps rank 1 in pending.
        assert!(
            gather
                .record_peer_reply(1, 5, Err("disk read failed".into()))
                .unwrap()
                .is_err()
        );
        assert!(gather.pending.contains(&1));

        // Valid packed reply from rank 1 completes the gather.
        assert_eq!(
            gather.record_peer_reply(1, 5, Ok(vec![(true, None)])),
            Some(Ok(true))
        );
        assert!(gather.pending.is_empty());
        assert!(gather.record_is_packed(0, 3));
        assert!(gather.any_packed(3));
        assert!(
            gather
                .record_peer_reply(1, 5, Ok(vec![(true, None)]))
                .is_none()
        );

        // Populate rank 0's offer so merge_record specifically exercises the empty-world guard
        // and out-of-bounds index rejection without tripping on missing rank 0 offer.
        gather.apply_rank0_literals(vec![(0, wire::PackedOffer::default())]);
        let empty_world_err = gather
            .merge_record(0, &[], 0, 1, false)
            .unwrap_err()
            .to_string();
        assert!(
            empty_world_err.contains("at least one rank"),
            "unexpected error: {empty_world_err}"
        );
        let ranks = vec![crate::record::RankSizes {
            planes: vec![4096],
            row_bytes: 4096,
        }];
        let oob_err = gather
            .merge_record(99, &ranks, 0, 1, false)
            .unwrap_err()
            .to_string();
        assert!(
            oob_err.contains("missing rank 0 packed offer"),
            "unexpected error: {oob_err}"
        );
    }

    #[test]
    fn fill_host_rejects_raw_window_overflow_and_length_mismatch_before_callback() {
        let huge_layout = Arc::new(
            SliceLayout::new(&Geometry {
                page_tokens: 64,
                ranks: vec![
                    RankPlanes {
                        plane_bytes: vec![1u64 << 32],
                        row_bytes: 4096,
                    },
                    RankPlanes {
                        plane_bytes: vec![1u64 << 32],
                        row_bytes: 4096,
                    },
                ],
                page_record_bytes: 1u64 << 33,
                row_record_bytes: 8192,
            })
            .unwrap(),
        );
        let (zero, _agent) = memory_links();
        let huge_ranks = Ranks::new(
            vec![zero],
            huge_layout,
            Identity {
                secret: [1; 32],
                nonce: [2; 16],
                fingerprint: [3; 16],
                gpus: vec![[4; 16]],
            },
        )
        .unwrap();

        let called = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let called_flag = Arc::clone(&called);
        let mut outbound = Outbound::default();
        let overflow_spec = wire::WindowSpec {
            index: 0,
            length: 0,
            page_count: 1u32 << 31,
            row: false,
            packed: None,
            ..Default::default()
        };
        let job = outbound.fill_host(
            FillOwner::Put(1),
            overflow_spec,
            0x1000,
            None,
            Some(&huge_ranks),
            Box::new(move |_| {
                called_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(Checksums {
                    pages: Vec::new(),
                    row: None,
                })
            }),
        );
        let err = (job.work)().unwrap_err().to_string();
        assert!(err.contains("overflow"), "unexpected error: {err}");
        assert!(!called.load(std::sync::atomic::Ordering::SeqCst));

        // Non-overflowing raw window whose spec.length disagrees with the layout must fail
        // before running the fill callback.
        let (normal_ranks, _agent2) = one_peer_ranks();
        let called2 = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let called2_flag = Arc::clone(&called2);
        let mut buf = vec![0u8; 12288];
        let mismatch_spec = wire::WindowSpec {
            index: 1,
            length: buf.len() as u64,
            page_count: 1,
            row: false,
            packed: None,
            ..Default::default()
        };
        let job2 = outbound.fill_host(
            FillOwner::Put(2),
            mismatch_spec,
            buf.as_mut_ptr() as usize,
            None,
            Some(&normal_ranks),
            Box::new(move |_| {
                called2_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(Checksums {
                    pages: Vec::new(),
                    row: None,
                })
            }),
        );
        let err2 = (job2.work)().unwrap_err().to_string();
        assert!(err2.contains("disagrees"), "unexpected error: {err2}");
        assert!(!called2.load(std::sync::atomic::Ordering::SeqCst));
    }
}
