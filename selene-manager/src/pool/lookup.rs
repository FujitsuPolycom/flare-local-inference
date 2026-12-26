/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Lookup (PROTOCOL.md section 4): candidates from the index, never from a source.

use flare_selene::shared::Tier;

use super::{
    Checked, Violation,
    core::Core,
    index::{Entry, SourceId, walk_chain_budgeted},
    key_from, key_to, tier_to,
};
use crate::{
    Key,
    proto::v2::{self, server_message::M},
};
use std::collections::VecDeque;

/// Entries scanned per lookup at most, so one lookup cannot hold the actor.
const SCAN_BUDGET: usize = 65_536;
/// Cumulative chain-walk steps budgeted across one lookup, bounding actor CPU
/// and memory even when thousands of distinct endpoints share deep ancestor chains.
const WALK_STEP_BUDGET: usize = 65_536;
/// Lookups answered per pass of the clock.
const PER_PASS: usize = 64;
/// Retry hint in milliseconds for transient not-ready or overloaded lookup replies.
/// Clients clamp non-OK lookup pauses to at least 100 ms.
const LOOKUP_RETRY_AFTER_MS: u32 = 50;

#[cfg(test)]
thread_local! {
    static RANKS_READY_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) struct Queued {
    pub sid: u64,
    pub request: v2::LookupRequest,
}

fn rank(order: &[v2::Level], level: v2::Level) -> i32 {
    if level == v2::Level::ThisGpu {
        return -1;
    }
    order
        .iter()
        .position(|candidate| *candidate == level)
        .map_or(i32::MAX, |position| position as i32)
}

impl Core {
    pub(super) fn lookup(&mut self, sid: u64, request: v2::LookupRequest) -> Checked<()> {
        let limits = self.cfg.limits.clone();
        let Some(session) = self.sessions.get(&sid) else {
            return Ok(());
        };
        if !self.ready() {
            self.lookup_reply(
                sid,
                request.lookup_id,
                v2::LookupStatus::LookupNotReady,
                vec![],
                LOOKUP_RETRY_AFTER_MS,
            );
            return Ok(());
        }
        if session.lookups.contains(&request.lookup_id) {
            return Err(Violation::new("lookup_id reused while live"));
        }
        if session.lookups.len() >= limits.max_concurrent_lookups as usize {
            self.lookup_reply(
                sid,
                request.lookup_id,
                v2::LookupStatus::LookupOverloaded,
                vec![],
                LOOKUP_RETRY_AFTER_MS,
            );
            return Ok(());
        }
        let session = self.sessions.get_mut(&sid).expect("checked above");
        session.lookups.insert(request.lookup_id);
        self.lookup_queue.push_back(Queued { sid, request });
        Ok(())
    }

    pub(super) fn lookup_cancel(&mut self, sid: u64, lookup_id: u64) {
        let before = self.lookup_queue.len();
        self.lookup_queue
            .retain(|queued| !(queued.sid == sid && queued.request.lookup_id == lookup_id));
        if self.lookup_queue.len() != before {
            if let Some(session) = self.sessions.get_mut(&sid) {
                session.lookups.remove(&lookup_id);
            }
        }
    }

    /// Answers queued lookups. Called from the clock, so a burst arriving within one
    /// pass sees the concurrency bound.
    pub(super) fn lookup_pass(&mut self) {
        for _ in 0..PER_PASS {
            let Some(Queued { sid, request }) = self.lookup_queue.pop_front() else {
                break;
            };
            let Some(session) = self.sessions.get_mut(&sid) else {
                continue;
            };
            session.lookups.remove(&request.lookup_id);
            let lookup_id = request.lookup_id;
            let (status, candidates) = self.answer_lookup(sid, request);
            let retry_after_ms = if status == v2::LookupStatus::LookupOverloaded {
                LOOKUP_RETRY_AFTER_MS
            } else {
                0
            };
            self.lookup_reply(sid, lookup_id, status, candidates, retry_after_ms);
        }
    }

    fn lookup_reply(
        &mut self,
        sid: u64,
        lookup_id: u64,
        status: v2::LookupStatus,
        candidates: Vec<v2::Candidate>,
        retry_after_ms: u32,
    ) {
        self.count("lookups_total", format!("status=\"{status:?}\""));
        self.send(
            sid,
            M::LookupReply(v2::LookupReply {
                lookup_id,
                status: status as i32,
                candidates,
                retry_after_ms,
            }),
        );
    }

    fn answer_lookup(
        &mut self,
        sid: u64,
        request: v2::LookupRequest,
    ) -> (v2::LookupStatus, Vec<v2::Candidate>) {
        use v2::LookupStatus as S;
        let limits = &self.cfg.limits;
        let Some(session) = self.sessions.get(&sid) else {
            return (S::LookupInvalid, vec![]);
        };
        let Some(state) = self.scopes.get(&session.scope) else {
            return (S::LookupInvalid, vec![]);
        };
        let geometry = &state.valid.descriptor;

        // Validation.
        if request.boundaries.len() > limits.max_boundaries as usize {
            return (S::LookupInvalid, vec![]);
        }
        let mut boundaries: Vec<Key> = Vec::with_capacity(request.boundaries.len());
        for boundary in &request.boundaries {
            let Ok(key) = key_from(Some(boundary)) else {
                return (S::LookupInvalid, vec![]);
            };
            if boundaries
                .last()
                .is_some_and(|previous| previous.consumed_tokens >= key.consumed_tokens)
            {
                return (S::LookupInvalid, vec![]);
            }
            boundaries.push(key);
        }
        let order = [
            v2::Level::NeighbourGpu,
            v2::Level::HostDram,
            v2::Level::HostNvme,
            v2::Level::RemoteNvme,
        ];
        let max = limits.max_candidates as usize;
        if max == 0 {
            return (S::LookupOk, vec![]);
        }
        let Some(base_min_tokens) = request.resident_tokens.checked_add(1) else {
            return (S::LookupOk, vec![]);
        };

        // Candidates: scan deepest boundaries first so a crowded root bucket cannot
        // exhaust `SCAN_BUDGET` before deeper prompt-specific buckets are checked.
        // Within each bucket, slice directly to eligible token counts in `O(log N)`
        // and iterate highest-token entries first (`rev()`) across all sources so
        // entries outside `(resident_tokens, before_tokens)` never consume budget and
        // longer matches fill top-K before shorter ancestors are walked.
        let mut scanned = 0usize;
        let mut step_budget = WALK_STEP_BUDGET;
        let mut selected: Vec<Selected> = Vec::with_capacity(max.min(64));
        let mut seen = std::collections::HashSet::new();
        let mut ranks_ready_cache = std::collections::HashMap::new();
        'scan: for boundary in boundaries.iter().rev() {
            // Unrelated prompts share the root bucket. A page can span several hash
            // blocks, so later buckets can still supply row-only matches.
            let min_tokens = if boundary.consumed_tokens == 0 && boundaries.len() > 1 {
                base_min_tokens.max(geometry.page_tokens)
            } else {
                base_min_tokens
            };
            for (source, key, tier) in state
                .index
                .in_bucket_tokens(&boundary.digest, min_tokens, request.before_tokens)
                .rev()
            {
                if scanned >= SCAN_BUDGET || step_budget == 0 {
                    break 'scan;
                }
                if selected.len() == max
                    && selected[max - 1].entry.key.consumed_tokens > key.consumed_tokens
                {
                    break;
                }
                scanned += 1;
                if !seen.insert((source, key, tier)) {
                    continue;
                }
                let Some(entry) = state.index.get(source, key, tier) else {
                    continue;
                };
                if !entry.row {
                    continue;
                }
                let Some((mut level, source_ref)) = self.reach_cached(
                    session.shm,
                    session.instance,
                    source,
                    tier,
                    &mut ranks_ready_cache,
                ) else {
                    continue;
                };
                let begin = request.resident_tokens;
                // Lower bound on the final sort key: a manager HostDram entry can only
                // worsen to HostNvme if an ancestor is on disk, never improve.
                let optimistic_key = (
                    std::cmp::Reverse(entry.key.consumed_tokens),
                    rank(&order, level),
                    source,
                    tier,
                );
                if selected.len() == max && selected[max - 1].sort_key() <= optimistic_key {
                    continue;
                }
                let start_page = begin / geometry.page_tokens;
                let Some(walk) = walk_chain_budgeted(
                    &state.index,
                    source,
                    entry,
                    geometry.page_tokens,
                    start_page,
                    limits.max_chain_nodes as usize,
                    &mut step_budget,
                ) else {
                    continue;
                };
                let Some(bytes) = candidate_bytes(entry, &walk, geometry) else {
                    continue;
                };
                let source_sid = match source {
                    SourceId::Manager => None,
                    SourceId::Instance(_) => Some(source_ref.session_incarnation),
                };
                let packed_caps = super::core::packed_caps(&self.sessions, sid, source_sid);
                if walk.nodes.iter().any(|n| {
                    !flare_selene::shared::packed::permits_holding(
                        packed_caps,
                        n.packed,
                        &n.required_profiles,
                    )
                }) {
                    *self
                        .counters
                        .entry(("codec_incompatible_total", "action=\"lookup\"".into()))
                        .or_default() += 1;
                    continue;
                }
                if source == SourceId::Manager
                    && level == v2::Level::HostDram
                    && walk
                        .nodes
                        .iter()
                        .any(|node| state.index.get(source, node.key, Tier::Dram).is_none())
                {
                    level = v2::Level::HostNvme;
                }
                let item = Selected {
                    level_rank: rank(&order, level),
                    tokens: std::cmp::Reverse(entry.key.consumed_tokens),
                    source,
                    tier,
                    entry: entry.clone(),
                    level,
                    source_ref,
                    walk,
                    bytes,
                };
                let pos =
                    selected.partition_point(|existing| existing.sort_key() <= item.sort_key());
                if pos < max {
                    if selected.len() == max {
                        selected.pop();
                    }
                    selected.insert(pos, item);
                }
            }
        }
        // When either work bound (`SCAN_BUDGET` or `WALK_STEP_BUDGET`) was reached and no
        // usable candidate was found, report `LookupOverloaded` so the requester backs off
        // instead of treating an incomplete scan as an empty miss. Already-selected deeper
        // candidates are still returned as `LookupOk`.
        if selected.is_empty() && (scanned >= SCAN_BUDGET || step_budget == 0) {
            return (S::LookupOverloaded, vec![]);
        }
        let begin = request.resident_tokens;
        let candidates = selected
            .into_iter()
            .map(|item| {
                candidate(
                    &item.entry,
                    item.level,
                    item.source_ref,
                    begin,
                    &item.walk,
                    item.bytes,
                )
            })
            .collect();
        (S::LookupOk, candidates)
    }

    /// The level a source's entry has for a requester, and the reference a claim
    /// names. `None` when the requester cannot use that source.
    #[cfg(test)]
    pub(super) fn reach(
        &self,
        requester_shm: bool,
        requester: super::index::InstanceId,
        source: SourceId,
        tier: Tier,
    ) -> Option<(v2::Level, v2::SourceRef)> {
        let mut cache = std::collections::HashMap::new();
        self.reach_cached(requester_shm, requester, source, tier, &mut cache)
    }

    fn reach_cached(
        &self,
        requester_shm: bool,
        requester: super::index::InstanceId,
        source: SourceId,
        tier: Tier,
        ranks_ready_cache: &mut std::collections::HashMap<u64, bool>,
    ) -> Option<(v2::Level, v2::SourceRef)> {
        match source {
            SourceId::Instance(id) => {
                if id == requester {
                    return None;
                }
                let sid = self.instances.get(&id)?.current?;
                let ready = *ranks_ready_cache.entry(sid).or_insert_with(|| {
                    #[cfg(test)]
                    RANKS_READY_PROBES.with(|count| count.set(count.get() + 1));
                    self.ranks_ready(sid)
                });
                if !ready {
                    return None;
                }
                let source_session = self.sessions.get(&sid)?;
                if source_session.export_slots == 0 {
                    return None;
                }
                // Without shared memory on either end the bytes go through the manager's
                // data channel; a manager with none cannot relay.
                if (!requester_shm || !source_session.shm) && self.cfg.channel.is_none() {
                    return None;
                }
                let level = match tier {
                    Tier::Gpu => v2::Level::NeighbourGpu,
                    Tier::Dram => v2::Level::HostDram,
                    Tier::Nvme => v2::Level::HostNvme,
                };
                Some((
                    level,
                    v2::SourceRef {
                        instance_id: id.to_vec(),
                        session_incarnation: sid,
                    },
                ))
            }
            SourceId::Manager => {
                if !requester_shm && self.cfg.channel.is_none() {
                    return None;
                }
                let level = match (requester_shm, tier) {
                    (_, Tier::Gpu) => return None,
                    (true, Tier::Dram) => v2::Level::HostDram,
                    (true, Tier::Nvme) => v2::Level::HostNvme,
                    (false, _) => v2::Level::RemoteNvme,
                };
                Some((
                    level,
                    v2::SourceRef {
                        instance_id: Vec::new(),
                        session_incarnation: 0,
                    },
                ))
            }
        }
    }
}

fn candidate_bytes(
    entry: &Entry,
    walk: &super::index::ChainWalk,
    geometry: &crate::record::Descriptor,
) -> Option<u64> {
    let page_bytes = walk.pages.checked_mul(geometry.page_bytes())?;
    let row_bytes = if entry.row { geometry.row_bytes() } else { 0 };
    page_bytes.checked_add(row_bytes)
}

fn candidate(
    entry: &Entry,
    level: v2::Level,
    source: v2::SourceRef,
    begin: u64,
    walk: &super::index::ChainWalk,
    bytes: u64,
) -> v2::Candidate {
    v2::Candidate {
        level: level as i32,
        tier: tier_to(entry.tier) as i32,
        source: Some(source),
        key: Some(key_to(entry.key)),
        begin_tokens: begin,
        pages: walk.pages,
        bytes,
        row: entry.row,
        nodes: walk
            .nodes
            .iter()
            .map(|node| v2::ChainNode {
                key: Some(key_to(node.key)),
                tail_pages: node.tail_pages,
                row: node.row,
            })
            .collect(),
        skip_pages: walk.skip_pages,
    }
}

/// A selected top-K candidate kept in rank order before wire serialization.
struct Selected {
    level_rank: i32,
    tokens: std::cmp::Reverse<u64>,
    source: SourceId,
    tier: Tier,
    entry: Entry,
    level: v2::Level,
    source_ref: v2::SourceRef,
    walk: super::index::ChainWalk,
    bytes: u64,
}

impl Selected {
    fn sort_key(&self) -> (std::cmp::Reverse<u64>, i32, SourceId, Tier) {
        (self.tokens, self.level_rank, self.source, self.tier)
    }
}

pub(super) type LookupQueue = VecDeque<Queued>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        arena::Arena,
        pool::core::{OpenPeer, PoolConfig},
    };
    use tokio::sync::mpsc;

    fn open_session(page_tokens: u64) -> (Core, u64) {
        let (mut core, _handle, _events) = Core::new(
            PoolConfig::default(),
            v2::SharedMemory::default(),
            Arena::new(1 << 20).unwrap(),
            None,
        );
        let (tx, _rx) = mpsc::channel(64);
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
                        model_identity: vec![1; 32],
                        layout_fingerprint: vec![2; 16],
                        geometry: Some(v2::Geometry {
                            page_tokens,
                            ranks: vec![v2::RankPlanes {
                                plane_bytes: vec![4096],
                                row_bytes: 4096,
                            }],
                            page_record_bytes: 4096,
                            row_record_bytes: 4096,
                        }),
                    }),
                    ..Default::default()
                },
                tx,
            )
            .unwrap();
        (core, sid)
    }

    #[test]
    fn row_only_endpoints_match_non_root_hash_buckets_before_the_first_full_page() {
        use flare_selene::{History, testing::TestHistory};

        let (mut core, sid) = open_session(128);
        let mut history = TestHistory::new([1; 32]);
        history.append(&[7; 112], &[]).unwrap();
        let key = |tokens| history.key_at(tokens).unwrap();
        let scope = core.sessions[&sid].scope;
        let index = &mut core.scopes.get_mut(&scope).unwrap().index;
        for tokens in [32, 64, 96] {
            index.upsert(
                SourceId::Manager,
                Entry {
                    key: key(tokens),
                    parent: None,
                    bucket: history.bucket_at(tokens).unwrap(),
                    tail_pages: 0,
                    row: true,
                    tier: Tier::Dram,
                    bytes: 4096,
                    packed: false,
                    required_profiles: Vec::new(),
                },
            );
        }

        for (before_tokens, expected) in [(48, &[32][..]), (112, &[96, 64][..])] {
            let boundaries = std::iter::once(key(0))
                .chain(history.aligned_boundaries().iter().copied())
                .take_while(|b| b.consumed_tokens < before_tokens)
                .map(key_to)
                .collect();
            let (status, candidates) = core.answer_lookup(
                sid,
                v2::LookupRequest {
                    boundaries,
                    before_tokens,
                    ..Default::default()
                },
            );
            assert_eq!(status, v2::LookupStatus::LookupOk);
            let tokens: Vec<_> = candidates
                .iter()
                .map(|c| c.key.as_ref().unwrap().consumed_tokens)
                .collect();
            assert_eq!(tokens, expected);
            for candidate in candidates {
                assert!(candidate.row);
                assert_eq!((candidate.pages, candidate.bytes), (0, 4096));
            }
        }
    }

    #[test]
    fn a_manager_chain_with_disk_pages_is_priced_as_nvme() {
        let (mut core, sid) = open_session(64);
        let parent = Key {
            consumed_tokens: 128,
            digest: [3; 16],
        };
        let child = Key {
            consumed_tokens: 256,
            digest: [4; 16],
        };
        let scope = core.sessions[&sid].scope;
        let index = &mut core.scopes.get_mut(&scope).unwrap().index;
        for (key, parent, tier) in [
            (parent, None, Tier::Nvme),
            (child, Some(parent), Tier::Dram),
        ] {
            index.upsert(
                SourceId::Manager,
                Entry {
                    packed: false,
                    required_profiles: Default::default(),
                    key,
                    parent,
                    bucket: [9; 16],
                    tail_pages: 2,
                    row: true,
                    tier,
                    bytes: 3 * 4096,
                },
            );
        }
        let (status, candidates) = core.answer_lookup(
            sid,
            v2::LookupRequest {
                boundaries: vec![v2::PrefixKey {
                    consumed_tokens: 0,
                    digest: vec![9; 16],
                }],
                before_tokens: 257,
                ..Default::default()
            },
        );
        assert_eq!(status, v2::LookupStatus::LookupOk);
        let candidate = &candidates[0];
        assert_eq!(candidate.key, Some(key_to(child)));
        assert_eq!(candidate.nodes.len(), 2);
        assert_eq!(candidate.level, v2::Level::HostNvme as i32);
        assert_eq!(candidate.tier, v2::Tier::Dram as i32);
    }

    #[test]
    fn candidate_byte_overflow_is_skipped_without_panicking_or_wrapping() {
        let (mut core, _handle, _events) = Core::new(
            PoolConfig::default(),
            v2::SharedMemory::default(),
            Arena::new(1 << 20).unwrap(),
            None,
        );
        let (tx, _rx) = mpsc::channel(64);
        let page_bytes = 1u64 << 40;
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
                        model_identity: vec![1; 32],
                        layout_fingerprint: vec![2; 16],
                        geometry: Some(v2::Geometry {
                            page_tokens: 1,
                            ranks: vec![v2::RankPlanes {
                                plane_bytes: vec![page_bytes],
                                row_bytes: 4096,
                            }],
                            page_record_bytes: page_bytes,
                            row_record_bytes: 4096,
                        }),
                    }),
                    ..Default::default()
                },
                tx,
            )
            .unwrap();

        let scope = core.sessions[&sid].scope;
        let index = &mut core.scopes.get_mut(&scope).unwrap().index;
        // Two contiguous 2^23-page records total 2^24 pages; 2^24 * 2^40 == 2^64 (overflows u64).
        let half_pages: u32 = 1 << 23;
        let p1 = Key {
            consumed_tokens: u64::from(half_pages),
            digest: [10; 16],
        };
        let p2 = Key {
            consumed_tokens: u64::from(half_pages) * 2,
            digest: [11; 16],
        };
        let valid_short = Key {
            consumed_tokens: 4,
            digest: [12; 16],
        };
        index.upsert(
            SourceId::Manager,
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: p1,
                parent: None,
                bucket: [9; 16],
                tail_pages: half_pages,
                row: true,
                tier: Tier::Dram,
                bytes: u64::from(half_pages) * page_bytes + 4096,
            },
        );
        index.upsert(
            SourceId::Manager,
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: p2,
                parent: Some(p1),
                bucket: [9; 16],
                tail_pages: half_pages,
                row: true,
                tier: Tier::Dram,
                bytes: u64::from(half_pages) * page_bytes + 4096,
            },
        );
        index.upsert(
            SourceId::Manager,
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: valid_short,
                parent: None,
                bucket: [9; 16],
                tail_pages: 4,
                row: true,
                tier: Tier::Dram,
                bytes: 4 * page_bytes + 4096,
            },
        );

        let (status, candidates) = core.answer_lookup(
            sid,
            v2::LookupRequest {
                boundaries: vec![v2::PrefixKey {
                    consumed_tokens: 0,
                    digest: vec![9; 16],
                }],
                before_tokens: u64::MAX,
                ..Default::default()
            },
        );
        assert_eq!(status, v2::LookupStatus::LookupOk);
        // p2 overflows u64 and is skipped; p1 (2^23 * 2^40 + 4096) and valid_short succeed.
        let tokens: Vec<u64> = candidates
            .iter()
            .map(|c| c.key.as_ref().unwrap().consumed_tokens)
            .collect();
        assert_eq!(tokens, vec![u64::from(half_pages), 4]);
        assert_eq!(
            candidates[0].bytes,
            u64::from(half_pages) * page_bytes + 4096
        );
        assert_eq!(candidates[1].bytes, 4 * page_bytes + 4096);

        // Addition-only overflow: page bytes fit in u64, adding row_bytes overflows u64.
        let desc = crate::record::Descriptor {
            identity: [1; 32],
            fingerprint: [2; 16],
            page_tokens: 1,
            ranks: vec![flare_selene::shared::record::RankSizes {
                planes: vec![1u64 << 40],
                row_bytes: 4096,
            }],
            pool_name: "default".into(),
        };
        let mut add_overflow_entry = Entry {
            packed: false,
            required_profiles: Default::default(),
            key: p1,
            parent: None,
            bucket: [9; 16],
            tail_pages: 1,
            row: true,
            tier: Tier::Dram,
            bytes: 0,
        };
        let near_max_walk = crate::pool::index::ChainWalk {
            nodes: Vec::new(),
            skip_pages: 0,
            pages: (1u64 << 24) - 1,
        };
        // (2^24 - 1) * 2^40 = 2^64 - 2^40 (fits in u64), + 4096 still fits.
        assert!(candidate_bytes(&add_overflow_entry, &near_max_walk, &desc).is_some());
        let max_row_desc = crate::record::Descriptor {
            identity: [1; 32],
            fingerprint: [2; 16],
            page_tokens: 1,
            ranks: vec![flare_selene::shared::record::RankSizes {
                planes: vec![u64::MAX - 4095],
                row_bytes: 4096,
            }],
            pool_name: "default".into(),
        };
        let one_page_walk = crate::pool::index::ChainWalk {
            nodes: Vec::new(),
            skip_pages: 0,
            pages: 1,
        };
        assert!(candidate_bytes(&add_overflow_entry, &one_page_walk, &max_row_desc).is_none());
        add_overflow_entry.row = false;
        assert_eq!(
            candidate_bytes(&add_overflow_entry, &one_page_walk, &max_row_desc),
            Some(u64::MAX - 4095)
        );
    }

    #[test]
    fn detached_peer_ranks_and_untransportable_manager_are_unreachable() {
        let (mut core, req_sid) = open_session(64);
        let scope_msg = v2::Scope {
            model_identity: vec![1; 32],
            layout_fingerprint: vec![2; 16],
            geometry: Some(v2::Geometry {
                page_tokens: 64,
                ranks: vec![
                    v2::RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096,
                    },
                    v2::RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096,
                    },
                ],
                page_record_bytes: 8192,
                row_record_bytes: 8192,
            }),
        };

        // Open a 2-rank requester and a 2-rank source (rank 1 not attached on source).
        let (tx_r, _rx_r) = mpsc::channel(64);
        let mp_req = core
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
                    instance_id: vec![2; 16],
                    process_nonce: vec![2; 16],
                    scope: Some(scope_msg.clone()),
                    rank_secret: vec![7; 32],
                    ..Default::default()
                },
                tx_r,
            )
            .unwrap();
        let (tx_s, _rx_s) = mpsc::channel(64);
        let mp_src = core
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
                    instance_id: vec![3; 16],
                    process_nonce: vec![3; 16],
                    scope: Some(scope_msg),
                    export_slots: 2,
                    rank_secret: vec![8; 32],
                    ..Default::default()
                },
                tx_s,
            )
            .unwrap();
        assert!(!core.ranks_ready(mp_src));
        assert!(
            core.reach(true, [2; 16], SourceId::Instance([3; 16]), Tier::Gpu)
                .is_none(),
            "source with detached peer ranks must not be offered"
        );
        // Manager source is reachable for SHM requester, unreachable for non-SHM requester when
        // no data channel is configured.
        assert!(
            core.reach(true, [1; 16], SourceId::Manager, Tier::Dram)
                .is_some()
        );
        assert!(
            core.reach(true, [1; 16], SourceId::Manager, Tier::Nvme)
                .is_some()
        );
        assert!(
            core.reach(false, [1; 16], SourceId::Manager, Tier::Dram)
                .is_none()
        );
        assert!(
            core.reach(false, [1; 16], SourceId::Manager, Tier::Nvme)
                .is_none()
        );
        let _ = (req_sid, mp_req);
    }

    #[test]
    fn deeper_boundaries_beat_crowded_root_bucket_and_bounded_top_k_preserves_order() {
        let (mut core, sid) = open_session(64);
        core.cfg.limits.max_candidates = 2;
        let scope = core.sessions[&sid].scope;
        let index = &mut core.scopes.get_mut(&scope).unwrap().index;

        // Crowd the root bucket beyond SCAN_BUDGET with in-range non-row page entries,
        // plus one valid row at the lowest digest (visited after SCAN_BUDGET under `.rev()`)
        // so exceeding SCAN_BUDGET while `step_budget > 0` must stop scanning and report
        // LookupOverloaded instead of continuing past the budget.
        index.upsert(
            SourceId::Manager,
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: Key {
                    consumed_tokens: 64,
                    digest: [0; 16],
                },
                parent: None,
                bucket: [1; 16],
                tail_pages: 1,
                row: true,
                tier: Tier::Dram,
                bytes: 4096,
            },
        );
        for i in 1..=(SCAN_BUDGET as u64 + 16) {
            let mut digest = [0u8; 16];
            digest[..8].copy_from_slice(&i.to_le_bytes());
            index.upsert(
                SourceId::Manager,
                Entry {
                    packed: false,
                    required_profiles: Default::default(),
                    key: Key {
                        consumed_tokens: 64,
                        digest,
                    },
                    parent: None,
                    bucket: [1; 16],
                    tail_pages: 1,
                    row: false,
                    tier: Tier::Dram,
                    bytes: 4096,
                },
            );
        }

        // Place deep checkpoints in a deeper prompt-specific bucket.
        let p1 = Key {
            consumed_tokens: 64,
            digest: [20; 16],
        };
        let p2 = Key {
            consumed_tokens: 128,
            digest: [21; 16],
        };
        let p3 = Key {
            consumed_tokens: 192,
            digest: [22; 16],
        };
        for (k, parent, bucket) in [
            (p1, None, [2; 16]),
            (p2, Some(p1), [2; 16]),
            (p3, Some(p2), [2; 16]),
        ] {
            index.upsert(
                SourceId::Manager,
                Entry {
                    packed: false,
                    required_profiles: Default::default(),
                    key: k,
                    parent,
                    bucket,
                    tail_pages: 1,
                    row: true,
                    tier: Tier::Dram,
                    bytes: 8192,
                },
            );
        }

        let (status, candidates) = core.answer_lookup(
            sid,
            v2::LookupRequest {
                boundaries: vec![
                    v2::PrefixKey {
                        consumed_tokens: 0,
                        digest: vec![1; 16],
                    },
                    v2::PrefixKey {
                        consumed_tokens: 64,
                        digest: vec![2; 16],
                    },
                ],
                before_tokens: 256,
                ..Default::default()
            },
        );
        assert_eq!(status, v2::LookupStatus::LookupOk);
        let tokens: Vec<u64> = candidates
            .iter()
            .map(|c| c.key.as_ref().unwrap().consumed_tokens)
            .collect();
        assert_eq!(tokens, vec![192, 128]);

        // When scan budget is exhausted with zero candidates found, report LookupOverloaded
        // (and lookup_pass emits the 50 ms retry_after_ms hint) instead of an empty LookupOk.
        let (ov_status, ov_candidates) = core.answer_lookup(
            sid,
            v2::LookupRequest {
                boundaries: vec![
                    v2::PrefixKey {
                        consumed_tokens: 0,
                        digest: vec![1; 16],
                    },
                    v2::PrefixKey {
                        consumed_tokens: 64,
                        digest: vec![99; 16],
                    },
                ],
                before_tokens: 256,
                ..Default::default()
            },
        );
        assert_eq!(ov_status, v2::LookupStatus::LookupOverloaded);
        assert!(ov_candidates.is_empty());

        // Exact-limit exhaustion (exactly SCAN_BUDGET filtered entries) also reports
        // LookupOverloaded consistently with SCAN_BUDGET + 16, and lookup_pass sets retry_after_ms.
        let (mut exact_core, _eh, _ee) = Core::new(
            PoolConfig::default(),
            v2::SharedMemory::default(),
            Arena::new(1 << 20).unwrap(),
            None,
        );
        let (tx_exact, mut rx_exact) = mpsc::channel(64);
        let exact_sid = exact_core
            .open(
                OpenPeer {
                    unix: true,
                    pid: std::process::id(),
                    uid: exact_core.euid,
                    gid: exact_core.egid,
                    pidfd: None,
                },
                v2::OpenSession {
                    manager_incarnation: exact_core.incarnation,
                    instance_id: vec![5; 16],
                    process_nonce: vec![5; 16],
                    scope: Some(v2::Scope {
                        model_identity: vec![1; 32],
                        layout_fingerprint: vec![2; 16],
                        geometry: Some(v2::Geometry {
                            page_tokens: 64,
                            ranks: vec![v2::RankPlanes {
                                plane_bytes: vec![4096],
                                row_bytes: 4096,
                            }],
                            page_record_bytes: 4096,
                            row_record_bytes: 4096,
                        }),
                    }),
                    ..Default::default()
                },
                tx_exact,
            )
            .unwrap();
        assert!(matches!(rx_exact.try_recv().unwrap().m, Some(M::Opened(_))));
        let exact_scope = exact_core.sessions[&exact_sid].scope;
        let exact_index = &mut exact_core.scopes.get_mut(&exact_scope).unwrap().index;
        for i in 0..SCAN_BUDGET as u64 {
            let mut digest = [0u8; 16];
            digest[..8].copy_from_slice(&i.to_le_bytes());
            exact_index.upsert(
                SourceId::Manager,
                Entry {
                    packed: false,
                    required_profiles: Default::default(),
                    key: Key {
                        consumed_tokens: 64,
                        digest,
                    },
                    parent: None,
                    bucket: [6; 16],
                    tail_pages: 1,
                    row: false,
                    tier: Tier::Dram,
                    bytes: 4096,
                },
            );
        }
        exact_core
            .lookup(
                exact_sid,
                v2::LookupRequest {
                    lookup_id: 91,
                    boundaries: vec![
                        v2::PrefixKey {
                            consumed_tokens: 0,
                            digest: vec![6; 16],
                        },
                        v2::PrefixKey {
                            consumed_tokens: 64,
                            digest: vec![98; 16],
                        },
                    ],
                    before_tokens: 256,
                    ..Default::default()
                },
            )
            .unwrap();
        exact_core.lookup_pass();
        match rx_exact.try_recv().unwrap().m {
            Some(M::LookupReply(reply)) => {
                assert_eq!(reply.lookup_id, 91);
                assert_eq!(reply.status, v2::LookupStatus::LookupOverloaded as i32);
                assert!(reply.candidates.is_empty());
                assert_eq!(reply.retry_after_ms, 50);
            }
            other => panic!("expected LookupOverloaded reply, got {other:?}"),
        }

        // Equal sort keys preserve stable insertion order under top-K truncation, and a
        // manager Dram entry downgraded to Nvme by a disk ancestor does not wrongly evict
        // an equal-length pure-Dram entry.
        let (mut core2, sid2) = open_session(64);
        core2.cfg.limits.max_candidates = 2;
        let scope2 = core2.sessions[&sid2].scope;
        let idx2 = &mut core2.scopes.get_mut(&scope2).unwrap().index;
        let a = Key {
            consumed_tokens: 128,
            digest: [1; 16],
        };
        let b = Key {
            consumed_tokens: 128,
            digest: [2; 16],
        };
        let c = Key {
            consumed_tokens: 192,
            digest: [3; 16],
        };
        for (k, tail) in [(a, 2), (b, 2), (c, 3)] {
            idx2.upsert(
                SourceId::Manager,
                Entry {
                    packed: false,
                    required_profiles: Default::default(),
                    key: k,
                    parent: None,
                    bucket: [7; 16],
                    tail_pages: tail,
                    row: true,
                    tier: Tier::Dram,
                    bytes: 4096,
                },
            );
        }
        let (st2, cands2) = core2.answer_lookup(
            sid2,
            v2::LookupRequest {
                boundaries: vec![v2::PrefixKey {
                    consumed_tokens: 0,
                    digest: vec![7; 16],
                }],
                before_tokens: 256,
                ..Default::default()
            },
        );
        assert_eq!(st2, v2::LookupStatus::LookupOk);
        let digests: Vec<[u8; 16]> = cands2
            .iter()
            .map(|cand| {
                cand.key
                    .as_ref()
                    .unwrap()
                    .digest
                    .as_slice()
                    .try_into()
                    .unwrap()
            })
            .collect();
        // `c` (192) ranks first; between equal-key `a` ([1;16]) and `b` ([2;16]), reverse
        // bucket scan encounters `b` ([2;16]) before `a` ([1;16]) and retains the first-seen
        // equal-key entry stably without displacing it on equal keys.
        assert_eq!(digests, vec![[3; 16], [2; 16]]);

        // Downgraded Dram->Nvme candidate vs pure-Dram candidate with max_candidates == 1.
        let (mut core3, sid3) = open_session(64);
        core3.cfg.limits.max_candidates = 1;
        let scope3 = core3.sessions[&sid3].scope;
        let idx3 = &mut core3.scopes.get_mut(&scope3).unwrap().index;
        let disk_parent = Key {
            consumed_tokens: 64,
            digest: [10; 16],
        };
        // Reverse bucket iteration visits higher digests first, so `[2; 16]` enters
        // `selected` first (downgraded to HostNvme) and is then displaced by `[1; 16]`
        // (pure HostDram).
        let mixed_child = Key {
            consumed_tokens: 128,
            digest: [2; 16],
        };
        let pure_dram = Key {
            consumed_tokens: 128,
            digest: [1; 16],
        };
        idx3.upsert(
            SourceId::Manager,
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: disk_parent,
                parent: None,
                bucket: [8; 16],
                tail_pages: 1,
                row: false,
                tier: Tier::Nvme,
                bytes: 4096,
            },
        );
        idx3.upsert(
            SourceId::Manager,
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: mixed_child,
                parent: Some(disk_parent),
                bucket: [8; 16],
                tail_pages: 1,
                row: true,
                tier: Tier::Dram,
                bytes: 4096,
            },
        );
        idx3.upsert(
            SourceId::Manager,
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: pure_dram,
                parent: None,
                bucket: [8; 16],
                tail_pages: 2,
                row: true,
                tier: Tier::Dram,
                bytes: 4096,
            },
        );
        let (st3, cands3) = core3.answer_lookup(
            sid3,
            v2::LookupRequest {
                boundaries: vec![v2::PrefixKey {
                    consumed_tokens: 0,
                    digest: vec![8; 16],
                }],
                before_tokens: 256,
                ..Default::default()
            },
        );
        assert_eq!(st3, v2::LookupStatus::LookupOk);
        assert_eq!(cands3.len(), 1);
        assert_eq!(cands3[0].key, Some(key_to(pure_dram)));
        assert_eq!(cands3[0].level, v2::Level::HostDram as i32);
    }

    #[test]
    fn closed_session_queued_lookups_do_not_starve_live_session_in_lookup_pass() {
        let (mut core, _handle, _events) = Core::new(
            PoolConfig::default(),
            v2::SharedMemory::default(),
            Arena::new(1 << 20).unwrap(),
            None,
        );
        let scope = v2::Scope {
            model_identity: vec![1; 32],
            layout_fingerprint: vec![2; 16],
            geometry: Some(v2::Geometry {
                page_tokens: 64,
                ranks: vec![v2::RankPlanes {
                    plane_bytes: vec![4096],
                    row_bytes: 4096,
                }],
                page_record_bytes: 4096,
                row_record_bytes: 4096,
            }),
        };
        let (tx_live, mut rx_live) = mpsc::channel(64);
        let live_sid = core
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
                    instance_id: vec![9; 16],
                    process_nonce: vec![9; 16],
                    scope: Some(scope.clone()),
                    ..Default::default()
                },
                tx_live,
            )
            .unwrap();
        // Drain the initial SessionOpened message sent by `core.open`.
        assert!(matches!(rx_live.try_recv().unwrap().m, Some(M::Opened(_))));

        // Open dead sessions that enqueue more than PER_PASS lookups total, enqueue a live
        // session lookup behind them, and then close the dead sessions via session_lost.
        // Session teardown must purge only the closed sessions' queued lookups so lookup_pass
        // stays strictly bounded to PER_PASS while answering the live session on its first pass.
        let mut dead_sids = Vec::new();
        for s in 0..9u8 {
            let (tx_dead, _rx_dead) = mpsc::channel(64);
            let dead_sid = core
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
                        instance_id: vec![20 + s; 16],
                        process_nonce: vec![20 + s; 16],
                        scope: Some(scope.clone()),
                        ..Default::default()
                    },
                    tx_dead,
                )
                .unwrap();
            for i in 0..8u64 {
                core.lookup(
                    dead_sid,
                    v2::LookupRequest {
                        lookup_id: i,
                        ..Default::default()
                    },
                )
                .unwrap();
            }
            dead_sids.push(dead_sid);
        }
        // Enqueue the live lookup behind the 72 dead-session lookups, then close every dead
        // session via `session_lost`. Teardown must purge only the closed sessions' lookups and
        // preserve the live session's queued lookup so `lookup_pass` answers it on the first pass.
        core.lookup(
            live_sid,
            v2::LookupRequest {
                lookup_id: 77,
                boundaries: vec![v2::PrefixKey {
                    consumed_tokens: 0,
                    digest: vec![9; 16],
                }],
                before_tokens: 128,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(core.lookup_queue.len(), 73);
        for dead_sid in dead_sids {
            core.session_lost(dead_sid);
        }
        assert_eq!(
            core.lookup_queue.len(),
            1,
            "session_lost must purge closed sessions' lookups while retaining live sessions"
        );

        core.lookup_pass();
        let reply = rx_live
            .try_recv()
            .expect("live lookup must be answered in the first pass after closed-session teardown");
        match reply.m {
            Some(M::LookupReply(r)) => {
                assert_eq!(r.lookup_id, 77);
                assert_eq!(r.status, v2::LookupStatus::LookupOk as i32);
            }
            other => panic!("expected LookupReply, got {other:?}"),
        }
    }

    #[test]
    fn post_walk_codec_rejection_on_final_step_reports_overloaded() {
        let (mut core, sid) = open_session(64);
        core.cfg.limits.max_chain_nodes = 2;
        let scope = core.sessions[&sid].scope;
        let index = &mut core.scopes.get_mut(&scope).unwrap().index;

        // Shared ancestor in a separate bucket so scanning bucket [4; 16] visits only
        // WALK_STEP_BUDGET / 2 entries (strictly below SCAN_BUDGET) while consuming all
        // WALK_STEP_BUDGET walk steps across 2-node walks rejected post-walk for codec
        // incompatibility.
        let shared_root = Key {
            consumed_tokens: 64,
            digest: [0xEE; 16],
        };
        index.upsert(
            SourceId::Manager,
            Entry {
                packed: false,
                required_profiles: Vec::new(),
                key: shared_root,
                parent: None,
                bucket: [5; 16],
                tail_pages: 1,
                row: false,
                tier: Tier::Dram,
                bytes: 4096,
            },
        );
        for i in 0..(WALK_STEP_BUDGET / 2) as u64 {
            let mut digest = [0u8; 16];
            digest[..8].copy_from_slice(&i.to_le_bytes());
            index.upsert(
                SourceId::Manager,
                Entry {
                    packed: true,
                    required_profiles: vec![vec![0xAB; 32]],
                    key: Key {
                        consumed_tokens: 128,
                        digest,
                    },
                    parent: Some(shared_root),
                    bucket: [4; 16],
                    tail_pages: 1,
                    row: true,
                    tier: Tier::Dram,
                    bytes: 4096,
                },
            );
        }

        let (status, candidates) = core.answer_lookup(
            sid,
            v2::LookupRequest {
                boundaries: vec![v2::PrefixKey {
                    consumed_tokens: 0,
                    digest: vec![4; 16],
                }],
                before_tokens: 256,
                ..Default::default()
            },
        );
        assert_eq!(status, v2::LookupStatus::LookupOverloaded);
        assert!(candidates.is_empty());
    }

    #[test]
    fn entries_above_before_tokens_do_not_starve_eligible_shorter_endpoints() {
        let (mut core, sid) = open_session(64);
        let scope = core.sessions[&sid].scope;
        let index = &mut core.scopes.get_mut(&scope).unwrap().index;

        let valid_64 = Key {
            consumed_tokens: 64,
            digest: [0x11; 16],
        };
        index.upsert(
            SourceId::Manager,
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: valid_64,
                parent: None,
                bucket: [6; 16],
                tail_pages: 1,
                row: true,
                tier: Tier::Dram,
                bytes: 4096,
            },
        );
        // Fill the same bucket with SCAN_BUDGET distinct endpoints above `before_tokens`.
        for i in 0..SCAN_BUDGET as u64 {
            let mut digest = [0u8; 16];
            digest[..8].copy_from_slice(&i.to_le_bytes());
            index.upsert(
                SourceId::Manager,
                Entry {
                    packed: false,
                    required_profiles: Default::default(),
                    key: Key {
                        consumed_tokens: 127,
                        digest,
                    },
                    parent: None,
                    bucket: [6; 16],
                    tail_pages: 1,
                    row: true,
                    tier: Tier::Dram,
                    bytes: 4096,
                },
            );
        }

        let (status, candidates) = core.answer_lookup(
            sid,
            v2::LookupRequest {
                boundaries: vec![v2::PrefixKey {
                    consumed_tokens: 0,
                    digest: vec![6; 16],
                }],
                before_tokens: 65,
                ..Default::default()
            },
        );
        assert_eq!(status, v2::LookupStatus::LookupOk);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].key, Some(key_to(valid_64)));

        // Saturated `resident_tokens` returns an empty OK reply without overflowing.
        let (sat_status, sat_candidates) = core.answer_lookup(
            sid,
            v2::LookupRequest {
                boundaries: vec![v2::PrefixKey {
                    consumed_tokens: 0,
                    digest: vec![6; 16],
                }],
                resident_tokens: u64::MAX,
                before_tokens: u64::MAX,
                ..Default::default()
            },
        );
        assert_eq!(sat_status, v2::LookupStatus::LookupOk);
        assert!(sat_candidates.is_empty());

        // `max_candidates == 0` returns empty OK on valid requests and still validates boundaries.
        core.cfg.limits.max_candidates = 0;
        let (zero_ok, zero_cands) = core.answer_lookup(
            sid,
            v2::LookupRequest {
                boundaries: vec![v2::PrefixKey {
                    consumed_tokens: 0,
                    digest: vec![6; 16],
                }],
                before_tokens: 256,
                ..Default::default()
            },
        );
        assert_eq!(zero_ok, v2::LookupStatus::LookupOk);
        assert!(zero_cands.is_empty());
        let (zero_invalid, _) = core.answer_lookup(
            sid,
            v2::LookupRequest {
                boundaries: vec![v2::PrefixKey {
                    consumed_tokens: 0,
                    digest: vec![1; 3],
                }],
                before_tokens: 256,
                ..Default::default()
            },
        );
        assert_eq!(zero_invalid, v2::LookupStatus::LookupInvalid);
    }

    #[test]
    fn early_bucket_break_and_optimistic_pruning_preserve_budgets() {
        // Case A: early break on strictly shorter tokens in the deeper bucket preserves
        // `SCAN_BUDGET` for an earlier bucket carrying a longer match.
        let (mut core, sid) = open_session(64);
        core.cfg.limits.max_candidates = 1;
        let scope = core.sessions[&sid].scope;
        let index = &mut core.scopes.get_mut(&scope).unwrap().index;
        let longer_earlier = Key {
            consumed_tokens: 192,
            digest: [0x22; 16],
        };
        index.upsert(
            SourceId::Manager,
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: longer_earlier,
                parent: None,
                bucket: [0xA1; 16],
                tail_pages: 3,
                row: true,
                tier: Tier::Dram,
                bytes: 4096,
            },
        );
        index.upsert(
            SourceId::Manager,
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: Key {
                    consumed_tokens: 128,
                    digest: [0x33; 16],
                },
                parent: None,
                bucket: [0xA2; 16],
                tail_pages: 2,
                row: true,
                tier: Tier::Dram,
                bytes: 4096,
            },
        );
        for i in 0..SCAN_BUDGET as u64 {
            let mut digest = [0u8; 16];
            digest[..8].copy_from_slice(&i.to_le_bytes());
            index.upsert(
                SourceId::Manager,
                Entry {
                    packed: false,
                    required_profiles: Default::default(),
                    key: Key {
                        consumed_tokens: 64,
                        digest,
                    },
                    parent: None,
                    bucket: [0xA2; 16],
                    tail_pages: 1,
                    row: true,
                    tier: Tier::Dram,
                    bytes: 4096,
                },
            );
        }
        let (st_a, cands_a) = core.answer_lookup(
            sid,
            v2::LookupRequest {
                boundaries: vec![
                    v2::PrefixKey {
                        consumed_tokens: 0,
                        digest: vec![0xA1; 16],
                    },
                    v2::PrefixKey {
                        consumed_tokens: 64,
                        digest: vec![0xA2; 16],
                    },
                ],
                before_tokens: 256,
                ..Default::default()
            },
        );
        assert_eq!(st_a, v2::LookupStatus::LookupOk);
        assert_eq!(cands_a.len(), 1);
        assert_eq!(cands_a[0].key, Some(key_to(longer_earlier)));

        // Non-zero `resident_tokens` computes `start_page = resident_tokens / page_tokens`
        // (192 total tokens - 64 resident tokens = 2 remaining pages of 64 tokens each).
        let (st_res, cands_res) = core.answer_lookup(
            sid,
            v2::LookupRequest {
                boundaries: vec![v2::PrefixKey {
                    consumed_tokens: 0,
                    digest: vec![0xA1; 16],
                }],
                resident_tokens: 64,
                before_tokens: 256,
                ..Default::default()
            },
        );
        assert_eq!(st_res, v2::LookupStatus::LookupOk);
        assert_eq!(cands_res.len(), 1);
        assert_eq!(cands_res[0].key, Some(key_to(longer_earlier)));
        assert_eq!(cands_res[0].pages, 2);

        // Case B: optimistic key pruning skips equal-or-worse HostNvme chains without
        // burning `WALK_STEP_BUDGET`, leaving budget to reach a lower-digest HostDram match.
        let (mut core_b, sid_b) = open_session(64);
        core_b.cfg.limits.max_candidates = 1;
        let scope_b = core_b.sessions[&sid_b].scope;
        let idx_b = &mut core_b.scopes.get_mut(&scope_b).unwrap().index;
        let nvme_root = Key {
            consumed_tokens: 64,
            digest: [0xEE; 16],
        };
        idx_b.upsert(
            SourceId::Manager,
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: nvme_root,
                parent: None,
                bucket: [0xB9; 16],
                tail_pages: 1,
                row: false,
                tier: Tier::Nvme,
                bytes: 4096,
            },
        );
        idx_b.upsert(
            SourceId::Manager,
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: Key {
                    consumed_tokens: 128,
                    digest: [0xFF; 16],
                },
                parent: Some(nvme_root),
                bucket: [0xB1; 16],
                tail_pages: 1,
                row: true,
                tier: Tier::Nvme,
                bytes: 4096,
            },
        );
        for i in 0..(WALK_STEP_BUDGET / 2) as u64 {
            let mut digest = [0x80u8; 16];
            digest[8..16].copy_from_slice(&i.to_le_bytes());
            idx_b.upsert(
                SourceId::Manager,
                Entry {
                    packed: false,
                    required_profiles: Default::default(),
                    key: Key {
                        consumed_tokens: 128,
                        digest,
                    },
                    parent: Some(nvme_root),
                    bucket: [0xB1; 16],
                    tail_pages: 1,
                    row: true,
                    tier: Tier::Nvme,
                    bytes: 4096,
                },
            );
        }
        let dram_winner = Key {
            consumed_tokens: 128,
            digest: [0x00; 16],
        };
        idx_b.upsert(
            SourceId::Manager,
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: dram_winner,
                parent: None,
                bucket: [0xB1; 16],
                tail_pages: 2,
                row: true,
                tier: Tier::Dram,
                bytes: 4096,
            },
        );
        let (st_b, cands_b) = core_b.answer_lookup(
            sid_b,
            v2::LookupRequest {
                boundaries: vec![v2::PrefixKey {
                    consumed_tokens: 0,
                    digest: vec![0xB1; 16],
                }],
                before_tokens: 256,
                ..Default::default()
            },
        );
        assert_eq!(st_b, v2::LookupStatus::LookupOk);
        assert_eq!(cands_b.len(), 1);
        assert_eq!(cands_b[0].key, Some(key_to(dram_winner)));
        assert_eq!(cands_b[0].level, v2::Level::HostDram as i32);
    }

    #[test]
    fn reach_cached_reuses_per_session_ranks_ready_result_across_entries() {
        let (mut core, _req_sid) = open_session(64);
        let scope_msg = v2::Scope {
            model_identity: vec![7; 32],
            layout_fingerprint: vec![8; 16],
            geometry: Some(v2::Geometry {
                page_tokens: 64,
                ranks: vec![
                    v2::RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096,
                    },
                    v2::RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096,
                    },
                ],
                page_record_bytes: 8192,
                row_record_bytes: 8192,
            }),
        };
        let (tx_r, _rx_r) = mpsc::channel(64);
        let mp_req = core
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
                    instance_id: vec![2; 16],
                    process_nonce: vec![2; 16],
                    scope: Some(scope_msg.clone()),
                    rank_secret: vec![7; 32],
                    ..Default::default()
                },
                tx_r,
            )
            .unwrap();
        let (tx_s, _rx_s) = mpsc::channel(64);
        let mp_src = core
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
                    instance_id: vec![3; 16],
                    process_nonce: vec![3; 16],
                    scope: Some(scope_msg.clone()),
                    export_slots: 2,
                    rank_secret: vec![8; 32],
                    ..Default::default()
                },
                tx_s,
            )
            .unwrap();
        let (tx_ok, _rx_ok) = mpsc::channel(64);
        let ready_src = core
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
                    instance_id: vec![4; 16],
                    process_nonce: vec![4; 16],
                    scope: Some(scope_msg),
                    export_slots: 2,
                    rank_secret: vec![9; 32],
                    ..Default::default()
                },
                tx_ok,
            )
            .unwrap();
        let (tx_agent, _rx_agent) = mpsc::channel(64);
        let _aid = core
            .rank_open(
                OpenPeer {
                    unix: true,
                    pid: std::process::id(),
                    uid: core.euid,
                    gid: core.egid,
                    pidfd: None,
                },
                v2::RankAttach {
                    manager_incarnation: core.incarnation,
                    instance_id: vec![4; 16],
                    rank0_nonce: vec![4; 16],
                    agent_nonce: vec![44; 16],
                    rank: 1,
                    rank_secret: vec![9; 32],
                    ..Default::default()
                },
                tx_agent,
            )
            .unwrap();

        let mut cache = std::collections::HashMap::new();
        // Detached-rank peer is rejected and cached as `false`.
        assert!(
            core.reach_cached(
                true,
                [2; 16],
                SourceId::Instance([3; 16]),
                Tier::Gpu,
                &mut cache
            )
            .is_none()
        );
        assert_eq!(cache.get(&mp_src), Some(&false));

        // Cached value is authoritative within a lookup (avoids re-scanning `self.agents`).
        cache.insert(mp_src, true);
        let (lvl, sref) = core
            .reach_cached(
                true,
                [2; 16],
                SourceId::Instance([3; 16]),
                Tier::Gpu,
                &mut cache,
            )
            .expect("cached true bypasses repeated agent scans");
        assert_eq!(lvl, v2::Level::NeighbourGpu);
        assert_eq!(sref.session_incarnation, mp_src);

        // Ready multi-process peer caches as `true`, and a `false` cache entry short-circuits.
        assert!(
            core.reach_cached(
                true,
                [2; 16],
                SourceId::Instance([4; 16]),
                Tier::Dram,
                &mut cache
            )
            .is_some()
        );
        assert_eq!(cache.get(&ready_src), Some(&true));
        cache.insert(ready_src, false);
        assert!(
            core.reach_cached(
                true,
                [2; 16],
                SourceId::Instance([4; 16]),
                Tier::Dram,
                &mut cache
            )
            .is_none()
        );

        // In `answer_lookup`, many entries from the detached-rank peer are skipped while the
        // reachable peer's entry is still returned.
        let scope = core.sessions[&mp_req].scope;
        let idx = &mut core.scopes.get_mut(&scope).unwrap().index;
        for i in 0..128u64 {
            let mut digest = [0xAAu8; 16];
            digest[8..16].copy_from_slice(&i.to_le_bytes());
            idx.upsert(
                SourceId::Instance([3; 16]),
                Entry {
                    packed: false,
                    required_profiles: Default::default(),
                    key: Key {
                        consumed_tokens: 128,
                        digest,
                    },
                    parent: None,
                    bucket: [0xC1; 16],
                    tail_pages: 2,
                    row: true,
                    tier: Tier::Gpu,
                    bytes: 4096,
                },
            );
        }
        let good_key = Key {
            consumed_tokens: 64,
            digest: [0x55; 16],
        };
        idx.upsert(
            SourceId::Instance([4; 16]),
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: good_key,
                parent: None,
                bucket: [0xC1; 16],
                tail_pages: 1,
                row: true,
                tier: Tier::Dram,
                bytes: 4096,
            },
        );
        RANKS_READY_PROBES.with(|count| count.set(0));
        let (status, cands) = core.answer_lookup(
            mp_req,
            v2::LookupRequest {
                boundaries: vec![v2::PrefixKey {
                    consumed_tokens: 0,
                    digest: vec![0xC1; 16],
                }],
                before_tokens: 256,
                ..Default::default()
            },
        );
        assert_eq!(status, v2::LookupStatus::LookupOk);
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].key, Some(key_to(good_key)));
        assert_eq!(
            cands[0].source.as_ref().unwrap().session_incarnation,
            ready_src
        );
        assert_eq!(
            RANKS_READY_PROBES.with(|count| count.get()),
            2,
            "ranks_ready must be evaluated once per distinct source session during a lookup"
        );
    }

    #[test]
    fn downgraded_tied_manager_entry_at_top_k_boundary_does_not_displace_or_panic() {
        let (mut core, sid) = open_session(64);
        core.cfg.limits.max_candidates = 1;
        let scope = core.sessions[&sid].scope;
        let idx = &mut core.scopes.get_mut(&scope).unwrap().index;
        let nvme_root = Key {
            consumed_tokens: 64,
            digest: [0xD0; 16],
        };
        idx.upsert(
            SourceId::Manager,
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: nvme_root,
                parent: None,
                bucket: [0xD1; 16],
                tail_pages: 1,
                row: false,
                tier: Tier::Nvme,
                bytes: 4096,
            },
        );
        let first_downgraded = Key {
            consumed_tokens: 128,
            digest: [0xFF; 16],
        };
        let second_downgraded = Key {
            consumed_tokens: 128,
            digest: [0x00; 16],
        };
        for key in [first_downgraded, second_downgraded] {
            idx.upsert(
                SourceId::Manager,
                Entry {
                    packed: false,
                    required_profiles: Default::default(),
                    key,
                    parent: Some(nvme_root),
                    bucket: [0xD1; 16],
                    tail_pages: 1,
                    row: true,
                    tier: Tier::Dram,
                    bytes: 4096,
                },
            );
        }
        // Reverse bucket iteration visits `first_downgraded` first, downgrades it to
        // `HostNvme`, and inserts it at slot 0. `second_downgraded` passes optimistic
        // `HostDram` pruning, also downgrades to `HostNvme`, and yields `pos == max == 1`.
        let (status, cands) = core.answer_lookup(
            sid,
            v2::LookupRequest {
                boundaries: vec![v2::PrefixKey {
                    consumed_tokens: 0,
                    digest: vec![0xD1; 16],
                }],
                before_tokens: 256,
                ..Default::default()
            },
        );
        assert_eq!(status, v2::LookupStatus::LookupOk);
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].key, Some(key_to(first_downgraded)));
        assert_eq!(cands[0].level, v2::Level::HostNvme as i32);
    }
}
