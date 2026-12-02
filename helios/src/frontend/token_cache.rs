/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded bit-exact caches for span and prompt-prefix tokenization.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::mem::size_of;
use std::sync::{Arc, Mutex};

use blake2::{Blake2b, Digest, digest::consts::U32};

pub(super) const SPAN_CACHE_MIN_BYTES: usize = 256;
const SPAN_CACHE_MAX_SPAN_BYTES: usize = 2 * 1024 * 1024;
const SPAN_CACHE_MAX_BYTES: usize = 32 * 1024 * 1024;
const SPAN_CACHE_MAX_ENTRY_BYTES: usize = 4 * 1024 * 1024;
const ENTRY_OVERHEAD: usize = 320;

pub(super) const PREFIX_CACHE_MIN_BYTES: usize = 1024;
const PREFIX_CACHE_MAX_ENTRIES: usize = 32;
const PREFIX_CACHE_MAX_BYTES: usize = 32 * 1024 * 1024;
const PREFIX_CACHE_MAX_ENTRY_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct SpanKey {
    digest: [u8; 32],
    len: usize,
    allow_special: bool,
}

impl SpanKey {
    pub(super) fn from_span(text: &str, allow_special: bool) -> Option<Self> {
        let len = text.len();
        (SPAN_CACHE_MIN_BYTES..=SPAN_CACHE_MAX_SPAN_BYTES).contains(&len).then(|| Self {
            digest: Blake2b::<U32>::digest(text.as_bytes()).into(),
            len,
            allow_special,
        })
    }
}

#[derive(Clone)]
pub(super) struct CachedSpan {
    pub(super) ids: Arc<[u32]>,
    pub(super) offsets: Arc<[(u32, u32)]>,
    bytes: usize,
}

impl CachedSpan {
    pub(super) fn from_encoded(span_len: usize, ids: &[u32], offsets: &[(usize, usize)]) -> Option<Self> {
        u32::try_from(span_len).ok()?;
        let bytes = ids.len().saturating_mul(size_of::<u32>())
            .saturating_add(offsets.len().saturating_mul(size_of::<(u32, u32)>()))
            .saturating_add(ENTRY_OVERHEAD);
        (bytes <= SPAN_CACHE_MAX_ENTRY_BYTES).then(|| Self {
            ids: Arc::from(ids),
            offsets: offsets.iter().map(|&(a, b)| (a as u32, b as u32)).collect::<Vec<_>>().into(),
            bytes,
        })
    }
}

struct SpanState {
    entries: HashMap<SpanKey, (CachedSpan, u64)>,
    lru: BTreeMap<u64, SpanKey>,
    clock: u64,
    used: usize,
    max_bytes: usize,
}

pub(super) struct SpanTokenCache(Mutex<SpanState>);

impl Default for SpanTokenCache {
    fn default() -> Self {
        Self::with_capacity_bytes(SPAN_CACHE_MAX_BYTES)
    }
}

impl SpanTokenCache {
    pub(super) fn with_capacity_bytes(max_bytes: usize) -> Self {
        Self(Mutex::new(SpanState {
            entries: HashMap::new(), lru: BTreeMap::new(), clock: 0, used: 0, max_bytes,
        }))
    }

    pub(super) fn get_batch(&self, keys: &[Option<SpanKey>]) -> Vec<Option<CachedSpan>> {
        if !keys.iter().any(Option::is_some) {
            return vec![None; keys.len()];
        }
        let mut s = self.0.lock().unwrap_or_else(|e| e.into_inner());
        keys.iter().map(|k| {
            let key = (*k)?;
            s.clock += 1;
            let stamp = s.clock;
            let (span, prev) = s.entries.get_mut(&key)?;
            let old = std::mem::replace(prev, stamp);
            let hit = span.clone();
            s.lru.remove(&old);
            s.lru.insert(stamp, key);
            Some(hit)
        }).collect()
    }

    pub(super) fn insert_batch(&self, items: Vec<(SpanKey, CachedSpan)>) {
        if items.is_empty() { return; }
        let mut s = self.0.lock().unwrap_or_else(|e| e.into_inner());
        for (key, span) in items {
            if span.bytes > s.max_bytes { continue; }
            if let Some((old, stamp)) = s.entries.remove(&key) {
                s.lru.remove(&stamp);
                s.used -= old.bytes;
            }
            while s.used.saturating_add(span.bytes) > s.max_bytes {
                let Some((_, victim)) = s.lru.pop_first() else { break };
                if let Some((removed, _)) = s.entries.remove(&victim) { s.used -= removed.bytes; }
            }
            s.clock += 1;
            let stamp = s.clock;
            s.used += span.bytes;
            s.lru.insert(stamp, key);
            s.entries.insert(key, (span, stamp));
        }
    }

    #[cfg(test)]
    pub(super) fn stats(&self) -> (usize, usize) {
        let s = self.0.lock().unwrap_or_else(|e| e.into_inner());
        (s.entries.len(), s.used)
    }
}

#[derive(Clone)]
pub(super) struct CachedPrefix {
    pub(super) text: Arc<str>,
    pub(super) ids: Arc<[u32]>,
    pub(super) offsets: Arc<[(u32, u32)]>,
    bytes: usize,
}

struct PrefixState {
    entries: VecDeque<CachedPrefix>,
    used: usize,
    max_entries: usize,
    max_bytes: usize,
}

pub(super) struct PrefixTokenCache(Mutex<PrefixState>);

impl Default for PrefixTokenCache {
    fn default() -> Self {
        Self::with_limits(PREFIX_CACHE_MAX_ENTRIES, PREFIX_CACHE_MAX_BYTES)
    }
}

impl PrefixTokenCache {
    pub(super) fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self(Mutex::new(PrefixState {
            entries: VecDeque::with_capacity(max_entries.min(PREFIX_CACHE_MAX_ENTRIES)),
            used: 0, max_entries, max_bytes,
        }))
    }

    pub(super) fn find_longest_prefix(&self, text: &str) -> Option<(CachedPrefix, usize)> {
        if text.len() < PREFIX_CACHE_MIN_BYTES { return None; }
        let snapshot: Vec<CachedPrefix> = {
            let s = self.0.lock().unwrap_or_else(|e| e.into_inner());
            if s.entries.is_empty() { return None; }
            s.entries.iter().cloned().collect()
        };
        let (target, probe) = (text.as_bytes(), &text.as_bytes()[..64]);
        let mut best: Option<(usize, usize, bool)> = None;
        for (idx, entry) in snapshot.iter().enumerate() {
            let cand = entry.text.as_bytes();
            if cand.len() < 64 || &cand[..64] != probe { continue; }
            let lcp = common_prefix_len(cand, target);
            if lcp < PREFIX_CACHE_MIN_BYTES { continue; }
            let exact = lcp == target.len() && lcp == cand.len();
            if best.is_none_or(|(_, bl, be)| lcp > bl || (lcp == bl && (exact || !be))) {
                best = Some((idx, lcp, exact));
            }
        }
        let (idx, lcp, exact) = best?;
        let chosen = snapshot[idx].clone();
        // Promote only on exact match; partial hits insert a successor, avoiding multi-session thrash.
        if exact {
            let mut s = self.0.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = s.entries.iter().position(|e| Arc::ptr_eq(&e.text, &chosen.text))
                && pos + 1 < s.entries.len()
                && let Some(entry) = s.entries.remove(pos)
            {
                s.entries.push_back(entry);
            }
        }
        Some((chosen, lcp))
    }

    pub(super) fn insert(&self, text: &str, ids: &[u32], offsets: &[(usize, usize)]) {
        if text.len() < PREFIX_CACHE_MIN_BYTES || u32::try_from(text.len()).is_err() { return; }
        let bytes = text.len().saturating_add(ids.len().saturating_mul(size_of::<u32>()))
            .saturating_add(offsets.len().saturating_mul(size_of::<(u32, u32)>()))
            .saturating_add(ENTRY_OVERHEAD);
        if bytes > PREFIX_CACHE_MAX_ENTRY_BYTES { return; }
        let entry = CachedPrefix {
            text: Arc::from(text),
            ids: Arc::from(ids),
            offsets: offsets.iter().map(|&(a, b)| (a as u32, b as u32)).collect::<Vec<_>>().into(),
            bytes,
        };
        let mut s = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if bytes > s.max_bytes || s.max_entries == 0 { return; }
        if let Some(pos) = s.entries.iter().position(|e| *e.text == *entry.text) {
            if let Some(old) = s.entries.remove(pos) { s.used -= old.bytes; }
        }
        while s.entries.len() >= s.max_entries || s.used.saturating_add(bytes) > s.max_bytes {
            let Some(victim) = s.entries.pop_front() else { break };
            s.used -= victim.bytes;
        }
        s.used += bytes;
        s.entries.push_back(entry);
    }

    #[cfg(test)]
    pub(super) fn stats(&self) -> (usize, usize) {
        let s = self.0.lock().unwrap_or_else(|e| e.into_inner());
        (s.entries.len(), s.used)
    }
}

fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let len = a.len().min(b.len());
    let mut offset = 0;
    for (ca, cb) in a[..len].chunks_exact(64).zip(b[..len].chunks_exact(64)) {
        if ca != cb { break; }
        offset += 64;
    }
    while offset < len && a[offset] == b[offset] { offset += 1; }
    offset
}
