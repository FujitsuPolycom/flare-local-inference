/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Mutually exclusive ownership of snapshot aliases and KV page ids.

use super::*;

#[cfg(test)]
thread_local! {
    pub(super) static STORAGE_SIMULATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SnapshotQuote {
    pub(super) snapshots: Vec<SnapshotId>,
    victims: Vec<CheckpointId>,
    planned_rows: usize,
    witness: Vec<SnapshotId>,
    keep_pages: usize,
    rank: crate::cache::RetentionRank,
    protected_token_budget: Option<u64>,
}

// Counts pages visited by select_snapshots; read only by the work-bound test.
#[cfg(test)]
thread_local! {
    static SNAPSHOT_PAGE_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Minimizes free-page backing for one or two aliases, with lowest-id ties.
/// Larger selections retain the greedy feasible witness used for future captures.
fn select_snapshots(
    backing: &[bool],
    protected_refs: &[u32],
    ranges: &[std::ops::Range<u32>],
    candidates: &BTreeSet<SnapshotId>,
    keep_pages: usize,
    count: usize,
) -> Option<Vec<SnapshotId>> {
    let available = backing.iter().filter(|free| **free).count();
    if available < keep_pages {
        return None;
    }
    if count == 0 {
        return Some(Vec::new());
    }
    if candidates.len() < count {
        return None;
    }
    let budget = available - keep_pages;
    let mut free = vec![0u32; backing.len() + 1];
    let mut blocked = vec![0u32; backing.len() + 1];
    // Aliases are contiguous ranges. Prefix sums count free pages and detect pages
    // occupied by KV rather than protected snapshot backing in constant time per range.
    for page in 0..backing.len() {
        #[cfg(test)]
        SNAPSHOT_PAGE_VISITS.set(SNAPSHOT_PAGE_VISITS.get() + 1);
        free[page + 1] = free[page] + u32::from(backing[page]);
        blocked[page + 1] = blocked[page] + u32::from(!backing[page] && protected_refs[page] == 0);
    }
    let span = |sum: &[u32], r: &std::ops::Range<u32>| {
        (sum[r.end as usize] - sum[r.start as usize]) as usize
    };
    let candidates: Vec<(SnapshotId, std::ops::Range<u32>, usize)> = candidates
        .iter()
        .filter_map(|&id| {
            let range = ranges.get(id.0 as usize).cloned().unwrap_or(0..0);
            (span(&blocked, &range) == 0).then(|| {
                let cost = span(&free, &range);
                (id, range, cost)
            })
        })
        .collect();
    if candidates.len() < count {
        return None;
    }
    if count == 1 {
        let mut best: Option<(usize, SnapshotId)> = None;
        for &(id, _, cost) in &candidates {
            if best.is_some_and(|(best_cost, _)| cost >= best_cost) || cost > budget {
                continue;
            }
            best = Some((cost, id));
            if cost == 0 {
                break;
            }
        }
        return best.map(|(_, id)| vec![id]);
    }
    if count > 2 {
        let mut selected = BTreeSet::<SnapshotId>::new();
        let mut excluded = vec![false; backing.len()];
        let mut excluded_pages = 0usize;
        let mut open = free.clone();
        for _ in 0..count {
            let (id, range, _) = candidates
                .iter()
                .filter(|(id, _, _)| !selected.contains(id))
                .min_by_key(|(id, range, _)| (span(&open, range), *id))?;
            for page in range.clone() {
                #[cfg(test)]
                SNAPSHOT_PAGE_VISITS.set(SNAPSHOT_PAGE_VISITS.get() + 1);
                if backing[page as usize] && !excluded[page as usize] {
                    excluded[page as usize] = true;
                    excluded_pages += 1;
                }
            }
            if excluded_pages > budget {
                return None;
            }
            selected.insert(*id);
            for page in 0..backing.len() {
                #[cfg(test)]
                SNAPSHOT_PAGE_VISITS.set(SNAPSHOT_PAGE_VISITS.get() + 1);
                open[page + 1] = open[page] + u32::from(backing[page] && !excluded[page]);
            }
        }
        return Some(selected.into_iter().collect());
    }
    // The union costs |A| + |B| - |A ∩ B|; the intersection is another range.
    // Any pair with empty intersection costs |A| + |B| and cannot beat the two
    // lowest-(cost, id) candidates, so only that baseline and overlapping
    // intervals need evaluation.
    let pair_cost = |a: usize, b: usize| {
        let (_, range_a, cost_a) = &candidates[a];
        let (_, range_b, cost_b) = &candidates[b];
        let (lo, hi) = (
            range_a.start.max(range_b.start),
            range_a.end.min(range_b.end),
        );
        let shared = if lo < hi {
            (free[hi as usize] - free[lo as usize]) as usize
        } else {
            0
        };
        cost_a + cost_b - shared
    };
    let mut best: Option<(usize, usize, usize)> = None;
    let consider = |u: usize, v: usize, best: &mut Option<(usize, usize, usize)>| {
        let (a, b) = (u.min(v), u.max(v));
        let union = pair_cost(a, b);
        if union <= budget && best.is_none_or(|(cost, ba, bb)| (union, a, b) < (cost, ba, bb)) {
            *best = Some((union, a, b));
        }
    };
    let (mut first, mut second) = (0usize, 1usize);
    if (candidates[1].2, 1usize) < (candidates[0].2, 0usize) {
        std::mem::swap(&mut first, &mut second);
    }
    for idx in 2..candidates.len() {
        let key = (candidates[idx].2, idx);
        if key < (candidates[first].2, first) {
            second = first;
            first = idx;
        } else if key < (candidates[second].2, second) {
            second = idx;
        }
    }
    consider(first, second, &mut best);
    if best.is_some_and(|(cost, _, _)| cost == 0) {
        return best.map(|(_, a, b)| vec![candidates[a].0, candidates[b].0]);
    }
    let mut by_start: Vec<usize> = (0..candidates.len())
        .filter(|&idx| candidates[idx].1.start < candidates[idx].1.end)
        .collect();
    by_start.sort_by_key(|&idx| (candidates[idx].1.start, idx));
    for (pos, &u) in by_start.iter().enumerate() {
        let (_, range_u, cost_u) = &candidates[u];
        if *cost_u > budget
            || best.is_some_and(|(cost, ba, bb)| {
                *cost_u > cost || (*cost_u == cost && (ba, bb) == (0, 1))
            })
        {
            continue;
        }
        for &v in &by_start[pos + 1..] {
            let (_, range_v, cost_v) = &candidates[v];
            if range_v.start >= range_u.end {
                break;
            }
            let (a, b) = (u.min(v), u.max(v));
            let lower = (*cost_u).max(*cost_v);
            if lower > budget
                || best.is_some_and(|(cost, ba, bb)| (lower, a, b) >= (cost, ba, bb))
            {
                continue;
            }
            consider(a, b, &mut best);
        }
        if best.is_some_and(|(cost, _, _)| cost == 0) {
            break;
        }
    }
    best.map(|(_, a, b)| vec![candidates[a].0, candidates[b].0])
}

/// Populates `scratch` with a prefix sum of pages having zero non-evictable (blocked)
/// snapshot owners so `page_pressure_victim_priority` tests any candidate's snapshot span
/// in O(1) without allocating per victim or cloning `page_snapshot_refs`. Returns `false`
/// when every owned snapshot is either evictable or already retiring (zero pages are
/// blocked anywhere in the pool).
fn fill_freeable_page_prefix(
    scratch: &mut Vec<i32>,
    snapshot_pages: &[std::ops::Range<u32>],
    page_snapshot_refs: &[u32],
    total_owned_snapshots: usize,
    evictable_count: usize,
    evictable_snapshots: impl IntoIterator<Item = SnapshotId>,
    retiring_count: usize,
    retiring_snapshots: impl IntoIterator<Item = SnapshotId>,
) -> bool {
    if evictable_count.saturating_add(retiring_count) >= total_owned_snapshots {
        return false;
    }
    let num_pages = page_snapshot_refs.len();
    scratch.clear();
    scratch.resize(num_pages + 1, 0);
    for snapshot in evictable_snapshots.into_iter().chain(retiring_snapshots) {
        if let Some(range) = snapshot_pages.get(snapshot.0 as usize)
            && range.start < range.end
        {
            scratch[range.start as usize] += 1;
            scratch[range.end as usize] -= 1;
        }
    }
    let mut unblocked_refs = 0i32;
    let mut freeable_count = 0i32;
    for (page, &total_refs) in page_snapshot_refs.iter().enumerate() {
        unblocked_refs += scratch[page];
        scratch[page] = freeable_count;
        if total_refs as i32 <= unblocked_refs {
            freeable_count += 1;
        }
    }
    scratch[num_pages] = freeable_count;
    true
}

/// Under page pressure, prefer victims that can release at least one usable KV page
/// (leaf tail pages, or snapshot-backing pages not held by any non-evictable owner)
/// over rows whose entire backing span is blocked by non-evictable owners. Among
/// candidates with equal page-release potential, preserve reuse protection and demand
/// recency (`use_epoch`), and within the same protection tier and epoch prefer
/// role-preserving single-child compactions that retain all KV pages.
fn page_pressure_victim_priority(
    snapshot_pages: &[std::ops::Range<u32>],
    freeable_prefix: Option<&[i32]>,
    node: &crate::cache::Checkpoint,
    role_preserving_compaction: bool,
) -> (bool, bool, u64, bool) {
    let can_free_page = (node.child_count() == 0 && !node.tail_pages().is_empty())
        || snapshot_pages
            .get(node.snapshot().0 as usize)
            .is_some_and(|range| {
                range.start < range.end
                    && freeable_prefix.is_none_or(|prefix| {
                        prefix[range.end as usize] - prefix[range.start as usize] > 0
                    })
            });
    (
        !can_free_page,
        node.is_protected(),
        node.retention_rank().use_epoch,
        !role_preserving_compaction,
    )
}

impl RequestScheduler {
    pub fn share_snapshot_pages(&mut self, ranges: &[std::ops::Range<u32>]) -> Result<()> {
        if self.submitted != Fence(0)
            || self.slots.iter().any(|s| s.request.is_some())
            || ranges.len() != self.limits.snapshots as usize
            || ranges
                .iter()
                .any(|r| r.start > r.end || r.end > self.limits.pages)
        {
            return Err(
                "snapshot aliases must cover valid KV ids and be configured before admission"
                    .into(),
            );
        }
        self.snapshot_pages = ranges.to_vec();
        Ok(())
    }

    pub(super) fn available_snapshot(&self, keep_pages: usize) -> Option<SnapshotId> {
        let backing = self.free_backing();
        select_snapshots(
            &backing,
            &self.page_snapshot_refs,
            &self.snapshot_pages,
            &self.free_snapshots,
            keep_pages,
            1,
        )
        .and_then(|ids| ids.first().copied())
    }

    fn reserve_snapshot_id(&mut self, id: SnapshotId) {
        assert!(self.free_snapshots.remove(&id));
        if let Some(range) = self.snapshot_pages.get(id.0 as usize) {
            for page in range.clone() {
                self.free_pages.remove(&PageId(page));
                if self.page_snapshot_refs[page as usize] == 0 {
                    self.stats.snapshot_backing_pages += 1;
                }
                self.page_snapshot_refs[page as usize] += 1;
            }
        }
    }

    pub(super) fn reserve_snapshot(&mut self, keep_pages: usize) -> Option<SnapshotId> {
        let id = self.available_snapshot(keep_pages)?;
        self.reserve_snapshot_id(id);
        Some(id)
    }

    pub(super) fn quote_snapshots(
        &self,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
    ) -> Option<SnapshotQuote> {
        self.quote_snapshots_with_budget(rows, keep_pages, rank, None)
    }

    pub(super) fn quote_snapshots_with_budget(
        &self,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
    ) -> Option<SnapshotQuote> {
        self.quote_snapshots_preserving_with_budget(
            rows,
            rows,
            keep_pages,
            rank,
            protected_token_budget,
        )
    }

    #[cfg(test)]
    pub(super) fn quote_snapshots_preserving(
        &self,
        rows: usize,
        planned_rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
    ) -> Option<SnapshotQuote> {
        self.quote_snapshots_preserving_with_budget(rows, planned_rows, keep_pages, rank, None)
    }

    pub(super) fn quote_snapshots_preserving_with_budget(
        &self,
        rows: usize,
        planned_rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
    ) -> Option<SnapshotQuote> {
        if rows > planned_rows {
            return None;
        }
        if rows == planned_rows {
            return self.simulate_snapshot_quote(
                rows,
                keep_pages,
                rank,
                protected_token_budget,
                None,
            );
        }
        let future = self.simulate_snapshot_quote(
            planned_rows,
            keep_pages,
            rank,
            protected_token_budget,
            None,
        )?;
        let candidates = future.snapshots.iter().copied().collect();
        let mut current = self.simulate_snapshot_quote(
            rows,
            keep_pages,
            rank,
            protected_token_budget,
            Some(&candidates),
        )?;
        current.planned_rows = planned_rows;
        current.witness = future.snapshots;
        Some(current)
    }

    fn simulate_snapshot_quote(
        &self,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
        allowed: Option<&BTreeSet<SnapshotId>>,
    ) -> Option<SnapshotQuote> {
        #[cfg(test)]
        STORAGE_SIMULATIONS.set(STORAGE_SIMULATIONS.get() + 1);
        let keep_pages = keep_pages.max(self.decode_growth_pages());
        let mut cache = self.cache.clone();
        let mut backing = self.free_backing();
        let mut available_pages = self.free_pages.len();
        let mut free_snapshots = self.free_snapshots.clone();
        let mut refs = self.page_snapshot_refs.clone();
        let mut victims = Vec::new();
        let mut remaining_budget = protected_token_budget;
        let mut scratch = self.freeable_prefix_scratch.borrow_mut();
        let mut prefix_state: Option<bool> = None;
        loop {
            let candidates =
                allowed.map(|allowed| free_snapshots.intersection(allowed).copied().collect());
            let active_candidates = candidates.as_ref().unwrap_or(&free_snapshots);
            if available_pages >= keep_pages
                && active_candidates.len() >= rows
                && let Some(snapshots) = select_snapshots(
                    &backing,
                    &refs,
                    &self.snapshot_pages,
                    active_candidates,
                    keep_pages,
                    rows,
                )
            {
                return Some(SnapshotQuote {
                    witness: snapshots.clone(),
                    snapshots,
                    victims,
                    planned_rows: rows,
                    keep_pages,
                    rank,
                    protected_token_budget,
                });
            }
            let page_pressure = !self.snapshot_pages.is_empty() && available_pages < keep_pages;
            let (id, spent) = if page_pressure {
                let has_prefix = match prefix_state {
                    Some(has_prefix) => has_prefix,
                    None => {
                        let evictable_count = cache
                            .evictable_snapshots(Some(rank), true, remaining_budget)
                            .count();
                        if evictable_count == 0 {
                            return None;
                        }
                        let total_owned =
                            (self.limits.snapshots as usize).saturating_sub(free_snapshots.len());
                        let built = fill_freeable_page_prefix(
                            &mut scratch,
                            &self.snapshot_pages,
                            &refs,
                            total_owned,
                            evictable_count,
                            cache.evictable_snapshots(Some(rank), true, remaining_budget),
                            0,
                            std::iter::empty(),
                        );
                        prefix_state = Some(built);
                        built
                    }
                };
                let freeable_prefix = has_prefix.then_some(scratch.as_slice());
                cache.eviction_candidate_with_priority(
                    Some(rank),
                    true,
                    remaining_budget,
                    |node, role_preserving| {
                        page_pressure_victim_priority(
                            &self.snapshot_pages,
                            freeable_prefix,
                            node,
                            role_preserving,
                        )
                    },
                )?
            } else {
                cache.eviction_candidate_within_budget(Some(rank), true, remaining_budget)?
            };
            let (evicted_snapshot, invalidates_prefix) = {
                let node = cache.checkpoint(id).ok()?;
                let parent_count = node
                    .parent()
                    .and_then(|parent| cache.checkpoint(parent).ok())
                    .map_or(0, |parent| parent.child_count());
                let child_evictable = node
                    .only_child()
                    .and_then(|child| cache.checkpoint(child).ok())
                    .is_some_and(|child| child.pin_count() == 0 && child.ready());
                // Retiring an already-evictable victim never changes blocked snapshot refs
                // unless another checkpoint enters or leaves the evictable set:
                // - Leaf retirement lowering a parent's child_count from 2 -> 1 can make
                //   the parent newly evictable.
                // - Under a protected-token budget, spending budget, turning a 1-child
                //   parent into a leaf, or compacting into an already-evictable child
                //   can alter other checkpoints' budget eligibility (compacting above a
                //   pinned/unready child leaves that child non-evictable).
                let invalidates = (node.child_count() == 0 && parent_count == 2)
                    || (remaining_budget.is_some()
                        && (spent > 0
                            || (node.child_count() != 0 && child_evictable)
                            || (node.child_count() == 0 && parent_count == 1)));
                (node.snapshot(), invalidates)
            };
            if invalidates_prefix {
                prefix_state = None;
            }
            if let Some(budget) = remaining_budget.as_mut() {
                *budget = budget.saturating_sub(spent);
            }
            cache.evict_checkpoint(id).ok()?;
            victims.push(id);
            let update = cache.advance_completed(self.completed).ok()?;
            if !update.published.is_empty()
                || update.reusable.snapshots.len() != 1
                || update.reusable.snapshots[0] != evicted_snapshot
            {
                prefix_state = None;
            }
            let reusable = update.reusable;
            // Eviction only ever returns pages, so the array and free count stay exact
            // and no per-round rescan of `backing` is needed.
            for page in reusable.pages {
                if let Some(slot) = backing.get_mut(page.0 as usize)
                    && !*slot
                {
                    *slot = true;
                    available_pages += 1;
                }
            }
            for snapshot in reusable.snapshots {
                free_snapshots.insert(snapshot);
                if let Some(range) = self.snapshot_pages.get(snapshot.0 as usize) {
                    for page in range.clone() {
                        refs[page as usize] -= 1;
                        if refs[page as usize] == 0
                            && let Some(slot) = backing.get_mut(page as usize)
                            && !*slot
                        {
                            *slot = true;
                            available_pages += 1;
                        }
                    }
                }
            }
        }
    }

    /// `backing[page]` is true exactly where the free set holds that id. Filling from the
    /// set takes one pass over the free pages; asking the set about every id takes a tree
    /// search per page, which grows with the pool.
    fn free_backing(&self) -> Vec<bool> {
        let mut backing = vec![false; self.limits.pages as usize];
        for page in &self.free_pages {
            if let Some(slot) = backing.get_mut(page.0 as usize) {
                *slot = true;
            }
        }
        backing
    }

    pub(super) fn apply_snapshot_quote(
        &mut self,
        quote: &SnapshotQuote,
    ) -> Result<Option<Vec<SnapshotId>>> {
        if self
            .quote_snapshots_preserving_with_budget(
                quote.snapshots.len(),
                quote.planned_rows,
                quote.keep_pages,
                quote.rank,
                quote.protected_token_budget,
            )
            .as_ref()
            != Some(quote)
        {
            return Ok(None);
        }
        let mut report = EvictionReport::default();
        for id in &quote.victims {
            let retired = self.cache.evict_checkpoint(*id)?;
            report.pages_scheduled += retired.pages.len();
            report.snapshots_scheduled += 1;
            report.retired.push(retired);
        }
        self.record_evictions(&report);
        self.stats.snapshot_evictions += report.retired.len() as u64;
        let update = self.cache.advance_completed(self.completed)?;
        self.apply_completion(update);
        for id in &quote.snapshots {
            self.reserve_snapshot_id(*id);
        }
        Ok(Some(quote.snapshots.clone()))
    }

    /// Atomically reserve an immediately usable snapshot row for early finish or
    /// preemption. Evictions use `immediate = true` and enforce the caller's
    /// retention rank and protected-anchor budget on a simulated cache clone so
    /// in-flight checkpoints and aliased KV backing never trigger fruitless evictions.
    pub(super) fn retain_snapshot(
        &mut self,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
    ) -> Result<Option<SnapshotId>> {
        if self.snapshot_pages.is_empty() {
            if let Some(id) = self.reserve_snapshot(0) {
                return Ok(Some(id));
            }
        }
        let Some(quote) = self.quote_snapshots_with_budget(1, 0, rank, protected_token_budget)
        else {
            return Ok(None);
        };
        Ok(self
            .apply_snapshot_quote(&quote)?
            .and_then(|rows| rows.first().copied()))
    }

    /// Backing that is free or becomes free once every retired owner and `extra` reaches
    /// its fence, with the snapshots those owners release.
    pub(super) fn pending_backing(&self, extra: &Reclaimable) -> (Vec<bool>, Vec<SnapshotId>) {
        let mut available = vec![false; self.limits.pages as usize];
        let mut retiring_refs = vec![0; available.len()];
        let mut snapshots = extra.snapshots.clone();
        for page in self.free_pages.iter().chain(&extra.pages) {
            available[page.0 as usize] = true;
        }
        for retirement in self.cache.pending_retirement() {
            for page in &retirement.pages {
                available[page.0 as usize] = true;
            }
            snapshots.push(retirement.snapshot);
        }
        for retirement in &self.retired {
            for page in &retirement.pages {
                available[page.0 as usize] = true;
            }
            snapshots.extend(retirement.snapshots.iter().flatten().copied());
        }
        for snapshot in &snapshots {
            if let Some(range) = self.snapshot_pages.get(snapshot.0 as usize) {
                for page in range.clone() {
                    retiring_refs[page as usize] += 1;
                }
            }
        }
        for (page, refs) in retiring_refs.into_iter().enumerate() {
            if refs > 0 && refs == self.page_snapshot_refs[page] {
                available[page] = true;
            }
        }
        (available, snapshots)
    }

    /// Project free backing after every already-retired owner reaches its fence.
    pub(super) fn pending_page_count(&self) -> usize {
        if self.cache.pending_retirement().is_empty() && self.retired.is_empty() {
            return self.free_pages.len();
        }
        let (available, _) = self.pending_backing(&Reclaimable::default());
        available.into_iter().filter(|free| *free).count()
    }

    pub(super) fn pending_resources(&self, pages: usize, snapshots: usize) -> bool {
        if self.cache.pending_retirement().is_empty() && self.retired.is_empty() {
            return false;
        }
        let (backing, retiring) = self.pending_backing(&Reclaimable::default());
        self.projected_fits(&backing, &retiring, pages, snapshots)
    }

    /// Whether `pages` pages and `snapshots` snapshot ids are obtainable once `backing` is
    /// free and the `retiring` snapshots are released, honouring snapshot aliases.
    pub(super) fn projected_fits(
        &self,
        backing: &[bool],
        retiring: &[SnapshotId],
        pages: usize,
        snapshots: usize,
    ) -> bool {
        let mut candidates = self.free_snapshots.clone();
        let mut refs = self.page_snapshot_refs.clone();
        let retiring: BTreeSet<_> = retiring.iter().copied().collect();
        for snapshot in retiring {
            candidates.insert(snapshot);
            if let Some(range) = self.snapshot_pages.get(snapshot.0 as usize) {
                for page in range.clone() {
                    refs[page as usize] -= 1;
                }
            }
        }
        select_snapshots(
            backing,
            &refs,
            &self.snapshot_pages,
            &candidates,
            pages,
            snapshots,
        )
        .is_some()
    }

    /// Retire cache entries for mandatory execution resources, preferring victims that
    /// can release usable KV pages under page pressure (`need_pages > 0`) while preserving
    /// reuse protection, demand recency, direct vs inherited pins, retirement fences, and
    /// heir notices.
    #[cfg(test)]
    pub(super) fn evict_for_pressure(
        &mut self,
        need_pages: usize,
        need_snapshots: usize,
        backing_pressure: bool,
    ) -> EvictionReport {
        let mut prefix_state = None;
        self.evict_for_pressure_cached(
            need_pages,
            need_snapshots,
            backing_pressure,
            &mut prefix_state,
        )
    }

    /// Single-victim variant of `evict_for_pressure` that reuses `self.freeable_prefix_scratch`
    /// and caches whether the prefix sum remains valid across iterations of a caller's
    /// eviction loop (`None` = rebuild, `Some(false)` = zero blocked snapshots,
    /// `Some(true)` = `self.freeable_prefix_scratch` holds the current prefix).
    pub(super) fn evict_for_pressure_cached(
        &mut self,
        need_pages: usize,
        need_snapshots: usize,
        backing_pressure: bool,
        prefix_state: &mut Option<bool>,
    ) -> EvictionReport {
        let page_pressure = !self.snapshot_pages.is_empty() && need_pages > 0 && backing_pressure;
        if !page_pressure {
            *prefix_state = None;
            return self.evict(EvictionTarget {
                pages: need_pages,
                snapshots: need_snapshots,
            });
        }
        let has_prefix = match *prefix_state {
            Some(has_prefix) => has_prefix,
            None => {
                let evictable_count = self.cache.evictable_snapshots(None, false, None).count();
                if evictable_count == 0 {
                    return EvictionReport::default();
                }
                let retiring: BTreeSet<SnapshotId> =
                    if self.cache.pending_retirement().is_empty() && self.retired.is_empty() {
                        BTreeSet::new()
                    } else {
                        self.cache
                            .pending_retirement()
                            .iter()
                            .map(|retirement| retirement.snapshot)
                            .chain(self.retired.iter().flat_map(|retirement| {
                                retirement.snapshots.iter().flatten().copied()
                            }))
                            .collect()
                    };
                let total_owned =
                    (self.limits.snapshots as usize).saturating_sub(self.free_snapshots.len());
                let scratch = self.freeable_prefix_scratch.get_mut();
                let built = fill_freeable_page_prefix(
                    scratch,
                    &self.snapshot_pages,
                    &self.page_snapshot_refs,
                    total_owned,
                    evictable_count,
                    self.cache.evictable_snapshots(None, false, None),
                    retiring.len(),
                    retiring.iter().copied(),
                );
                *prefix_state = Some(built);
                built
            }
        };
        let freeable_prefix =
            has_prefix.then_some(self.freeable_prefix_scratch.get_mut().as_slice());
        let Some((id, _)) = self.cache.eviction_candidate_with_priority(
            None,
            false,
            None,
            |node, role_preserving| {
                page_pressure_victim_priority(
                    &self.snapshot_pages,
                    freeable_prefix,
                    node,
                    role_preserving,
                )
            },
        ) else {
            return EvictionReport::default();
        };
        // Retiring a leaf whose parent drops from 2 -> 1 children can make the parent newly
        // evictable, shrinking the set of blocked snapshot owners.
        if self.cache.checkpoint(id).is_ok_and(|node| {
            node.child_count() == 0
                && node
                    .parent()
                    .and_then(|parent| self.cache.checkpoint(parent).ok())
                    .is_some_and(|parent| parent.child_count() == 2)
        }) {
            *prefix_state = None;
        }
        let retired = self.cache.evict_checkpoint(id).unwrap();
        let mut report = EvictionReport::default();
        report.pages_scheduled += retired.pages.len();
        report.snapshots_scheduled += 1;
        report.retired.push(retired);
        self.record_evictions(&report);
        report
    }

    /// Detaches one exclusively-pinned, GPU-ready leaf prefix checkpoint whose
    /// owning request has already completed its initial `Restore`, transferring
    /// its tail KV pages to the request's private pages while retiring only its
    /// snapshot behind the checkpoint's ordered GPU fence.
    ///
    /// Only invoked after all unpinned cache evictions and ancestor compactions
    /// have been exhausted, and only selects a candidate that can release a
    /// needed snapshot slot (`need_slot`) or at least one unblocked aliased KV
    /// backing page (`need_backing`).
    pub(super) fn detach_prefix_snapshot_for_pressure(
        &mut self,
        need_slot: bool,
        need_backing: bool,
    ) -> Result<bool> {
        let need_backing = need_backing && !self.snapshot_pages.is_empty();
        if !need_slot && !need_backing {
            return Ok(false);
        }
        let mut candidates: Vec<(RequestHandle, CheckpointId, SnapshotId)> = Vec::new();
        for slot in &self.slots {
            let Some(request) = slot.request.as_ref() else {
                continue;
            };
            if matches!(
                request.phase,
                RequestPhase::Initialize | RequestPhase::Inbound | RequestPhase::Restore
            ) || request.epoch == u64::MAX
            {
                continue;
            }
            let Some(id) = request.prefix else {
                continue;
            };
            let Ok(node) = self.cache.checkpoint(id) else {
                continue;
            };
            if !node.ready()
                || node.child_count() != 0
                || node.direct_pin_count() != 1
                || node.retire_after() > self.completed.max(request.last_use)
            {
                continue;
            }
            candidates.push((request.handle, id, node.snapshot()));
        }
        if candidates.is_empty() {
            return Ok(false);
        }
        let has_prefix = if need_backing {
            let retiring: BTreeSet<SnapshotId> =
                if self.cache.pending_retirement().is_empty() && self.retired.is_empty() {
                    BTreeSet::new()
                } else {
                    self.cache
                        .pending_retirement()
                        .iter()
                        .map(|retirement| retirement.snapshot)
                        .chain(self.retired.iter().flat_map(|retirement| {
                            retirement.snapshots.iter().flatten().copied()
                        }))
                        .collect()
                };
            let total_owned =
                (self.limits.snapshots as usize).saturating_sub(self.free_snapshots.len());
            let scratch = self.freeable_prefix_scratch.get_mut();
            fill_freeable_page_prefix(
                scratch,
                &self.snapshot_pages,
                &self.page_snapshot_refs,
                total_owned,
                candidates.len(),
                candidates.iter().map(|&(_, _, snapshot)| snapshot),
                retiring.len(),
                retiring.iter().copied(),
            )
        } else {
            false
        };
        let freeable_prefix =
            has_prefix.then_some(self.freeable_prefix_scratch.get_mut().as_slice());
        let can_free_page = |snapshot: SnapshotId| -> bool {
            self.snapshot_pages
                .get(snapshot.0 as usize)
                .is_some_and(|range| {
                    range.start < range.end
                        && freeable_prefix.is_none_or(|prefix| {
                            prefix[range.end as usize] - prefix[range.start as usize] > 0
                        })
                })
        };
        let selected = candidates
            .into_iter()
            .filter(|&(_, _, snapshot)| need_slot || can_free_page(snapshot))
            .min_by_key(|&(handle, id, snapshot)| {
                let node = self.cache.checkpoint(id).unwrap();
                (
                    need_backing && !can_free_page(snapshot),
                    self.cache.eviction_key(node),
                    handle.slot,
                )
            });
        let Some((handle, id, _)) = selected else {
            return Ok(false);
        };
        let parent = self.cache.checkpoint(id)?.parent();
        let (parent_tokens, parent_snapshot) = match parent {
            Some(parent_id) => {
                let parent_node = self.cache.checkpoint(parent_id)?;
                (
                    parent_node.prefix().consumed_tokens,
                    Some(parent_node.snapshot()),
                )
            }
            None => (0, None),
        };
        if let Some(parent_id) = parent {
            self.cache.pin(parent_id)?;
        }
        self.cache.unpin(id)?;
        let (mut pages, retired) = self.cache.detach_leaf(id)?;
        {
            let request = self.request_mut(handle)?;
            let keep_shared = request.shared_pages.len() - pages.len();
            debug_assert_eq!(&request.shared_pages[keep_shared..], pages.as_slice());
            request.shared_pages.truncate(keep_shared);
            pages.append(&mut request.private_pages);
            request.private_pages = pages;
            request.prefix = parent;
            request.prefix_tokens = parent_tokens;
            request.prefix_snapshot = parent_snapshot;
        }
        let mut report = EvictionReport::default();
        report.snapshots_scheduled = 1;
        report.retired.push(retired);
        self.record_evictions(&report);
        self.stats.snapshot_evictions += 1;
        let update = self.cache.advance_completed(self.completed)?;
        self.apply_completion(update);
        Ok(true)
    }

    /// Projects free backing after retiring owners and any exclusively-pinned,
    /// post-`Restore` leaf prefix checkpoint whose detachment is waiting only on
    /// an in-flight GPU read fence from another request.
    pub(super) fn pending_page_count_with_fenced_detach(&self) -> usize {
        if self.snapshot_pages.is_empty() || self.submissions.is_empty() {
            return self.pending_page_count();
        }
        let mut extra = Reclaimable::default();
        for slot in &self.slots {
            let Some(request) = slot.request.as_ref() else {
                continue;
            };
            if matches!(
                request.phase,
                RequestPhase::Initialize | RequestPhase::Inbound | RequestPhase::Restore
            ) {
                continue;
            }
            if let Some(id) = request.prefix
                && let Ok(node) = self.cache.checkpoint(id)
                && node.ready()
                && node.child_count() == 0
                && node.direct_pin_count() == 1
                && node.retire_after() > self.completed.max(request.last_use)
            {
                extra.snapshots.push(node.snapshot());
            }
        }
        if extra.snapshots.is_empty() {
            return self.pending_page_count();
        }
        let (available, _) = self.pending_backing(&extra);
        available.into_iter().filter(|free| *free).count()
    }

    pub(super) fn release_snapshot(&mut self, id: SnapshotId) {
        assert!(self.free_snapshots.insert(id), "snapshot released twice");
        if let Some(range) = self.snapshot_pages.get(id.0 as usize) {
            for page in range.clone() {
                let count = &mut self.page_snapshot_refs[page as usize];
                *count = count.checked_sub(1).expect("snapshot alias ownership");
                if *count == 0 {
                    self.stats.snapshot_backing_pages -= 1;
                    assert!(self.free_pages.insert(PageId(page)));
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn capture_rank() -> crate::cache::RetentionRank {
        crate::cache::RetentionRank { use_epoch: 2, role: crate::cache::RetentionRole::Message, consumed_tokens: 2 }
    }

    #[test]
    fn snapshot_selection_minimizes_newly_excluded_pages_before_id() {
        let mut s = super::super::tests::scheduler(1, 4, 2);
        s.share_snapshot_pages(&[0..3, 2..3]).unwrap();
        assert_eq!(s.reserve_snapshot(1), Some(SnapshotId(1)));
        assert_eq!(s.free_page_count(), 3);
    }

    #[test]
    fn joint_snapshot_quote_checks_union_cost_without_evicting_impossible_pairs() {
        let mut s = super::super::tests::scheduler(1, 4, 2);
        s.share_snapshot_pages(&[0..3, 1..4]).unwrap();
        let (backing, retiring) = s.pending_backing(&Reclaimable::default());
        assert!(s.projected_fits(&backing, &retiring, 1, 1));
        assert!(!s.projected_fits(&backing, &retiring, 1, 2));
        assert!(s.quote_snapshots(2, 1, capture_rank()).is_none());
        assert_eq!(s.free_page_count(), 4);
        assert_eq!(s.free_snapshot_count(), 2);
    }

    #[test]
    fn impossible_quote_preserves_removable_checkpoints_and_aliases() {
        let mut s = super::super::tests::scheduler(1, 4, 2);
        s.share_snapshot_pages(&[0..2, 2..4]).unwrap();
        let a = s.reserve_snapshot(0).unwrap();
        let b = s.reserve_snapshot(0).unwrap();
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&[1, 2], &[]).unwrap();
        let mut parent = None;
        for (endpoint, snapshot) in [(1, a), (2, b)] {
            parent = Some(s.cache.publish(&history, &Publication {
                parent, consumed_tokens: endpoint, tail_pages: Vec::new(),
                snapshot: StateSnapshot { id: snapshot, consumed_tokens: endpoint }, ready_after: Fence(0),
            }).unwrap().id());
        }
        assert!(s.quote_snapshots(2, 1, capture_rank()).is_none());
        assert_eq!(s.cache.stats().published_checkpoints, 2);
        assert_eq!(s.free_page_count(), 0);
        assert_eq!(s.stats().snapshot_backing_pages, 4);
    }

    #[test]
    fn large_future_capture_witness_reserves_only_the_immediate_pair() {
        let mut s = super::super::tests::scheduler(1, 64, 64);
        s.share_snapshot_pages(&(0..64).map(|page| page..page + 1).collect::<Vec<_>>()).unwrap();
        let quote = s.quote_snapshots_preserving(2, 20, 44, capture_rank()).unwrap();
        assert_eq!(quote.snapshots, [SnapshotId(0), SnapshotId(1)]);
        assert_eq!(quote.witness.len(), 20);
        assert_eq!(s.apply_snapshot_quote(&quote).unwrap(), Some(vec![SnapshotId(0), SnapshotId(1)]));
        assert_eq!(s.free_page_count(), 62);
        assert_eq!(s.free_snapshot_count(), 62);
    }

    #[test]
    fn future_capture_witness_does_not_evict_checkpoints_needed_only_by_future_rows() {
        let mut s = super::super::tests::scheduler(1, 4, 3);
        let snapshot = SnapshotId(2);
        s.reserve_snapshot_id(snapshot);
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&[1], &[]).unwrap();
        let id = s.cache.publish(&history, &Publication {
            parent: None, consumed_tokens: 1, tail_pages: Vec::new(),
            snapshot: StateSnapshot { id: snapshot, consumed_tokens: 1 }, ready_after: Fence(0),
        }).unwrap().id();
        let quote = s.quote_snapshots_preserving(2, 3, 4, capture_rank()).unwrap();
        assert_eq!(quote.snapshots, [SnapshotId(0), SnapshotId(1)]);
        assert!(quote.victims.is_empty());
        s.apply_snapshot_quote(&quote).unwrap().unwrap();
        assert!(s.cache.checkpoint(id).is_ok());
        assert_eq!(s.stats().snapshot_evictions, 0);
    }

    #[test]
    fn future_capture_witness_is_revalidated_before_any_current_eviction() {
        let mut s = super::super::tests::scheduler(1, 4, 3);
        let snapshot = SnapshotId(2);
        s.reserve_snapshot_id(snapshot);
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&[1], &[]).unwrap();
        let id = s.cache.publish(&history, &Publication {
            parent: None, consumed_tokens: 1, tail_pages: Vec::new(),
            snapshot: StateSnapshot { id: snapshot, consumed_tokens: 1 }, ready_after: Fence(0),
        }).unwrap().id();
        let quote = s.quote_snapshots_preserving(1, 3, 4, capture_rank()).unwrap();
        s.cache.pin(id).unwrap();
        assert!(s.apply_snapshot_quote(&quote).unwrap().is_none());
        assert_eq!(s.free_snapshot_count(), 2);
        assert!(s.cache.checkpoint(id).is_ok());
    }

    #[test]
    fn optional_quote_revalidates_live_decode_headroom_before_reserving_aliases() {
        let mut s = super::super::tests::scheduler(1, 4, 1);
        s.share_snapshot_pages(&[3..4]).unwrap();
        let mut admission = super::super::tests::spec(60, 400);
        admission.growable_output = true;
        let handle = s.admit(admission).unwrap();
        let quote = s.quote_snapshots(1, 0, capture_rank()).unwrap();
        let request = s.request_mut(handle).unwrap();
        request.phase = RequestPhase::Decode;
        request.scheduled_consumed = 191;
        assert!(s.apply_snapshot_quote(&quote).unwrap().is_none());
        assert_eq!(s.free_page_count(), 2);
        assert_eq!(s.free_snapshot_count(), 1);
        assert_eq!(s.stats().snapshot_backing_pages, 0);
    }

    #[test]
    fn joint_quote_reserves_overlapping_rows_and_rejects_stale_ownership() {
        let mut s = super::super::tests::scheduler(1, 4, 3);
        s.share_snapshot_pages(&[0..3, 2..3, 2..3]).unwrap();
        let quote = s.quote_snapshots(2, 3, capture_rank()).unwrap();
        assert_eq!(quote.snapshots, [SnapshotId(1), SnapshotId(2)]);
        assert_eq!(s.apply_snapshot_quote(&quote).unwrap().unwrap(), quote.snapshots);
        assert_eq!(s.free_page_count(), 3);
        assert!(s.apply_snapshot_quote(&quote).unwrap().is_none());
        s.release_snapshot(SnapshotId(1));
        assert_eq!(s.free_page_count(), 3);
        s.release_snapshot(SnapshotId(2));
        assert_eq!(s.free_page_count(), 4);
    }

    #[test]
    fn optional_quote_cannot_wait_for_gpu_reads_or_replace_higher_demand_rank() {
        for (use_epoch, fence) in [(1, Fence(3)), (3, Fence(0)), (1, Fence(0))] {
            let mut s = super::super::tests::scheduler(1, 4, 1);
            let snapshot = s.reserve_snapshot(0).unwrap();
            let mut history = PrefixHistory::new([9; 32]);
            history.append(&[1], &[]).unwrap();
            let id = s.cache.publish_with_retention(&history, &Publication {
                parent: None, consumed_tokens: 1, tail_pages: Vec::new(),
                snapshot: StateSnapshot { id: snapshot, consumed_tokens: 1 }, ready_after: Fence(0),
            }, crate::cache::RetentionRole::Endpoint, use_epoch).unwrap().id();
            s.cache.mark_used(id, fence).unwrap();
            let quote = s.quote_snapshots(1, 4, capture_rank());
            if use_epoch == 1 && fence == Fence(0) {
                let quote = quote.unwrap();
                assert!(s.cache.checkpoint(id).is_ok());
                s.cache.pin(id).unwrap();
                assert!(s.apply_snapshot_quote(&quote).unwrap().is_none());
                assert!(s.cache.checkpoint(id).is_ok());
                s.cache.unpin(id).unwrap();
                assert_eq!(s.apply_snapshot_quote(&quote).unwrap(), Some(vec![snapshot]));
                assert!(s.cache.checkpoint(id).is_err());
            } else {
                assert!(quote.is_none());
                assert!(s.cache.checkpoint(id).is_ok());
            }
        }
    }

    #[test]
    fn all_two_snapshot_alias_layouts_preserve_page_ownership_and_reservation_budget() {
        fn check(s: &RequestScheduler, ranges: &[std::ops::Range<u32>; 2], live: &[bool; 2]) {
            let refs: Vec<_> = (0..4)
                .map(|page| (0..2).filter(|&id| live[id] && ranges[id].contains(&page)).count())
                .collect();
            for (page, &count) in refs.iter().enumerate() {
                assert_eq!(s.page_snapshot_refs[page] as usize, count);
                assert_eq!(s.free_pages.contains(&PageId(page as u32)), count == 0);
            }
            assert_eq!(s.stats().snapshot_backing_pages as usize,
                refs.iter().filter(|&&count| count != 0).count());
            for (id, &allocated) in live.iter().enumerate() {
                assert_eq!(s.free_snapshots.contains(&SnapshotId(id as u32)), !allocated);
            }
        }

        fn reserve(s: &mut RequestScheduler, ranges: &[std::ops::Range<u32>; 2],
                   live: &mut [bool; 2], keep: usize) {
            let eligible: Vec<_> = (0..2).filter(|&id| {
                !live[id] && (0..4).filter(|page| {
                    !ranges[id].contains(page)
                        && !(0..2).any(|owner| live[owner] && ranges[owner].contains(page))
                }).count() >= keep
            }).collect();
            match s.reserve_snapshot(keep) {
                Some(id) => {
                    assert!(eligible.contains(&(id.0 as usize)));
                    live[id.0 as usize] = true;
                    assert!(s.free_page_count() >= keep);
                }
                None => assert!(eligible.is_empty()),
            }
            check(s, ranges, live);
        }

        let ranges: Vec<_> = (0..=4).flat_map(|start| (start..=4).map(move |end| start..end)).collect();
        for a in &ranges {
            for b in &ranges {
                let aliases = [a.clone(), b.clone()];
                for first_keep in 0..=5 {
                    for second_keep in 0..=5 {
                        for release_first in 0..2 {
                            let mut s = super::super::tests::scheduler(1, 4, 2);
                            s.share_snapshot_pages(&aliases).unwrap();
                            let mut live = [false; 2];
                            reserve(&mut s, &aliases, &mut live, first_keep);
                            reserve(&mut s, &aliases, &mut live, second_keep);
                            if live[release_first] {
                                s.release_snapshot(SnapshotId(release_first as u32));
                                live[release_first] = false;
                                check(&s, &aliases, &live);
                            }
                            reserve(&mut s, &aliases, &mut live, first_keep);
                            for id in [1 - release_first, release_first] {
                                if live[id] {
                                    s.release_snapshot(SnapshotId(id as u32));
                                    live[id] = false;
                                    check(&s, &aliases, &live);
                                }
                            }
                            assert_eq!(s.free_page_count(), 4);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn snapshots_in_execution_alignment_padding_do_not_exclude_pages() {
        let mut s = super::super::tests::scheduler(1, 16, 1);
        s.share_snapshot_pages(&[0..0]).unwrap();
        let snapshot = s.reserve_snapshot(16).unwrap();
        assert_eq!(s.free_page_count(), 16);
        assert_eq!(s.stats().snapshot_backing_pages, 0);
        s.release_snapshot(snapshot);
        assert_eq!(s.free_page_count(), 16);
    }

    #[test]
    fn overlapping_snapshot_aliases_release_pages_only_after_the_last_owner() {
        let mut s = super::super::tests::scheduler(2, 16, 2);
        s.share_snapshot_pages(&[8..12, 10..14]).unwrap();
        let a = s.reserve_snapshot(0).unwrap();
        let b = s.reserve_snapshot(0).unwrap();
        assert_eq!(s.free_page_count(), 10);
        assert_eq!(s.stats().snapshot_backing_pages, 6);
        s.release_snapshot(a);
        assert_eq!(s.free_page_count(), 12);
        assert_eq!(s.stats().snapshot_backing_pages, 4);
        assert!(!s.free_pages.contains(&PageId(10)));
        s.release_snapshot(b);
        assert_eq!(s.free_page_count(), 16);
        assert_eq!(s.stats().snapshot_backing_pages, 0);
    }

    #[test]
    fn request_page_reservations_exclude_snapshot_aliases() {
        let mut s = super::super::tests::scheduler(2, 16, 2);
        s.share_snapshot_pages(&[0..8, 8..16]).unwrap();
        let handle = s.admit(super::super::tests::spec(64 * 12, 1)).unwrap();
        assert_eq!(s.free_snapshot_count(), 2);
        assert!(s.reserve_snapshot(0).is_none());
        s.cancel(handle).unwrap();
        assert!(s.reserve_snapshot(8).is_some());
        assert!(s.reserve_snapshot(1).is_none());
    }

    #[test]
    fn cancellation_keeps_snapshot_backing_until_the_last_gpu_fence() {
        let mut s = super::super::tests::scheduler(1, 16, 1);
        s.share_snapshot_pages(&[8..16]).unwrap();
        let handle = s.admit(super::super::tests::spec(64, 1)).unwrap();
        let snapshot = s.reserve_snapshot(0).unwrap();
        s.request_mut(handle).unwrap().terminal_snapshot = Some(snapshot);
        let step = s.plan().unwrap();
        s.commit(&step, Fence(1)).unwrap();
        s.cancel(handle).unwrap();
        assert_eq!(s.stats().snapshot_backing_pages, 8);
        assert!(s.reserve_snapshot(0).is_none());
        s.complete(
            Fence(1),
            &vec![CompletionRecord::default(); REQUEST_LANES],
            Default::default(),
        )
        .unwrap();
        assert_eq!(s.stats().snapshot_backing_pages, 0);
        assert_eq!(s.free_page_count(), 16);
        assert_eq!(s.free_snapshot_count(), 1);
    }
    #[test]
    fn page_pressure_compacts_aliases_with_free_snapshot_ids_and_preserves_fences() {
        for delayed in [false, true] {
            let mut s = super::super::tests::scheduler(2, 16, 4);
            s.share_snapshot_pages(&[8..12, 10..14, 0..0, 0..0])
                .unwrap();
            let mut history = PrefixHistory::new([9; 32]);
            history.append(&(0..128).collect::<Vec<_>>(), &[]).unwrap();
            let (a, b) = (SnapshotId(0), SnapshotId(1));
            s.reserve_snapshot_id(a);
            s.reserve_snapshot_id(b);
            let mut parent = None;
            for (endpoint, page, snapshot) in [(64, 0, a), (128, 1, b)] {
                s.free_pages.remove(&PageId(page));
                parent = Some(
                    s.cache
                        .publish(
                            &history,
                            &Publication {
                                parent,
                                consumed_tokens: endpoint,
                                tail_pages: vec![PageId(page)],
                                snapshot: StateSnapshot {
                                    id: snapshot,
                                    consumed_tokens: endpoint,
                                },
                                ready_after: Fence(0),
                            },
                        )
                        .unwrap()
                        .id(),
                );
            }
            let child = parent.unwrap();
            s.cache.pin(child).unwrap();
            if delayed {
                s.cache.mark_used(child, Fence(7)).unwrap();
            }
            let held = std::mem::take(&mut s.free_pages);
            assert_eq!(s.free_snapshot_count(), 2);
            let mut admission = super::super::tests::spec(64, 1);
            admission.prompt.fill(99);
            let result = s.admit(admission);
            if delayed {
                assert!(result.is_err());
                assert_eq!(s.free_page_count(), 0);
                assert_eq!(s.pending_page_count(), 2);
                assert_eq!(s.stats().snapshot_backing_pages, 6);
                let update = s.cache.advance_completed(Fence(7)).unwrap();
                s.apply_completion(update);
            } else {
                s.cancel(result.unwrap()).unwrap();
            }
            assert_eq!(s.free_page_count(), 2);
            assert_eq!(s.stats().snapshot_backing_pages, 4);
            assert_eq!(s.page_snapshot_refs[10], 1);
            assert_eq!(s.cache.page_chain(child).unwrap(), [PageId(0), PageId(1)]);
            s.free_pages.extend(held);
        }
    }

    #[test]
    fn decoder_growth_waits_for_pending_alias_reclamation() {
        let mut s = super::super::tests::scheduler(1, 16, 4);
        s.share_snapshot_pages(&[8..12, 10..14, 0..0, 0..0])
            .unwrap();
        let mut spec = super::super::tests::spec(60, 400);
        spec.growable_output = true;
        let handle = s.admit(spec).unwrap();
        let request = s.request_mut(handle).unwrap();
        request.phase = RequestPhase::Decode;
        request.scheduled_consumed = 127;
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&vec![7; 128], &[]).unwrap();
        let (a, b) = (SnapshotId(0), SnapshotId(1));
        s.reserve_snapshot_id(a);
        s.reserve_snapshot_id(b);
        let mut parent = None;
        for (endpoint, page, snapshot) in [(64, 2, a), (128, 3, b)] {
            s.free_pages.remove(&PageId(page));
            parent = Some(
                s.cache
                    .publish(
                        &history,
                        &Publication {
                            parent,
                            consumed_tokens: endpoint,
                            tail_pages: vec![PageId(page)],
                            snapshot: StateSnapshot {
                                id: snapshot,
                                consumed_tokens: endpoint,
                            },
                            ready_after: Fence(0),
                        },
                    )
                    .unwrap()
                    .id(),
            );
        }
        let child = parent.unwrap();
        s.cache.pin(child).unwrap();
        s.cache.mark_used(child, Fence(7)).unwrap();
        let held = std::mem::take(&mut s.free_pages);
        s.refill_reservations().unwrap();
        assert_eq!(s.stats().preemptions, 0);
        assert!(!s.fits_next_rounds(s.request(handle).unwrap()));
        assert_eq!(s.free_page_count(), 0);
        assert_eq!(s.pending_page_count(), 2);
        let update = s.cache.advance_completed(Fence(7)).unwrap();
        s.apply_completion(update);
        s.refill_reservations().unwrap();
        assert!(s.fits_next_rounds(s.request(handle).unwrap()));
        assert_eq!(s.stats().preemptions, 0);
        s.free_pages.extend(held);
    }

    // ------------------------------------------------------------ quote parity
    //
    // Independent implementations of the selection and quote rules, written in the direct
    // form: clone the free-page set, ask it about every page id, and enumerate candidate
    // subsets. The tests below compare the scheduler's results against these, because
    // `apply_snapshot_quote` re-quotes a stored quote and compares it, so agreement with
    // the selection rule is a runtime contract, not only a test convenience.

    fn reference_select(
        backing: &[bool],
        protected_refs: &[u32],
        ranges: &[std::ops::Range<u32>],
        candidates: &BTreeSet<SnapshotId>,
        keep_pages: usize,
        count: usize,
    ) -> Option<Vec<SnapshotId>> {
        let available = backing.iter().filter(|free| **free).count();
        if available < keep_pages {
            return None;
        }
        if count == 0 {
            return Some(Vec::new());
        }
        let candidates: Vec<_> = candidates
            .iter()
            .copied()
            .filter_map(|id| {
                let mut cost = Vec::new();
                if let Some(range) = ranges.get(id.0 as usize) {
                    for page in range.clone() {
                        if backing[page as usize] {
                            cost.push(page as usize);
                        } else if protected_refs[page as usize] == 0 {
                            return None;
                        }
                    }
                }
                Some((id, cost))
            })
            .collect();
        if count > 2 {
            let mut selected = BTreeSet::<SnapshotId>::new();
            let mut excluded = BTreeSet::<usize>::new();
            for _ in 0..count {
                let (id, pages) = candidates
                    .iter()
                    .filter(|(id, _)| !selected.contains(id))
                    .min_by_key(|(id, pages)| {
                        (
                            pages
                                .iter()
                                .filter(|page| !excluded.contains(*page))
                                .count(),
                            *id,
                        )
                    })?;
                excluded.extend(pages);
                if excluded.len() > available - keep_pages {
                    return None;
                }
                selected.insert(*id);
            }
            return Some(selected.into_iter().collect());
        }
        fn choose(
            candidates: &[(SnapshotId, Vec<usize>)],
            start: usize,
            count: usize,
            selected: &mut Vec<SnapshotId>,
            excluded: &BTreeSet<usize>,
            budget: usize,
            best: &mut Option<(usize, Vec<SnapshotId>)>,
        ) {
            if excluded.len() > budget {
                return;
            }
            if best.as_ref().is_some_and(|best| best.0 == 0) {
                return;
            }
            if count == 0 {
                let candidate = (excluded.len(), selected.clone());
                if best.as_ref().is_none_or(|best| candidate < *best) {
                    *best = Some(candidate);
                }
                return;
            }
            if candidates.len().saturating_sub(start) < count {
                return;
            }
            for index in start..=candidates.len() - count {
                let (id, pages) = &candidates[index];
                let mut union = excluded.clone();
                union.extend(pages);
                if best.as_ref().is_some_and(|best| union.len() > best.0) {
                    continue;
                }
                selected.push(*id);
                choose(
                    candidates,
                    index + 1,
                    count - 1,
                    selected,
                    &union,
                    budget,
                    best,
                );
                selected.pop();
            }
        }
        let mut best = None;
        choose(
            &candidates,
            0,
            count,
            &mut Vec::new(),
            &BTreeSet::new(),
            available - keep_pages,
            &mut best,
        );
        best.map(|(_, selected)| selected)
    }

    fn reference_simulate(
        s: &RequestScheduler,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        allowed: Option<&BTreeSet<SnapshotId>>,
    ) -> Option<SnapshotQuote> {
        let keep_pages = keep_pages.max(s.decode_growth_pages());
        let mut cache = s.cache.clone();
        let mut free_pages = s.free_pages.clone();
        let mut free_snapshots = s.free_snapshots.clone();
        let mut refs = s.page_snapshot_refs.clone();
        let mut victims = Vec::new();
        loop {
            let backing: Vec<_> = (0..s.limits.pages)
                .map(|page| free_pages.contains(&PageId(page)))
                .collect();
            let candidates =
                allowed.map(|allowed| free_snapshots.intersection(allowed).copied().collect());
            let active_candidates = candidates.as_ref().unwrap_or(&free_snapshots);
            if let Some(snapshots) = reference_select(
                &backing,
                &refs,
                &s.snapshot_pages,
                active_candidates,
                keep_pages,
                rows,
            ) {
                return Some(SnapshotQuote {
                    witness: snapshots.clone(),
                    snapshots,
                    victims,
                    planned_rows: rows,
                    keep_pages,
                    rank,
                    protected_token_budget: None,
                });
            }
            let page_pressure = !s.snapshot_pages.is_empty() && free_pages.len() < keep_pages;
            let id = if page_pressure {
                let evictable: BTreeSet<SnapshotId> = cache
                    .evictable_snapshots(Some(rank), true, None)
                    .collect();
                if evictable.is_empty() {
                    return None;
                }
                // Count non-evictable (blocked) snapshot owners directly per page
                // without calling production prefix or victim-priority helpers.
                let mut blocked_owners = vec![0usize; s.limits.pages as usize];
                for snap_idx in 0..s.limits.snapshots {
                    let snap = SnapshotId(snap_idx);
                    if free_snapshots.contains(&snap) || evictable.contains(&snap) {
                        continue;
                    }
                    if let Some(range) = s.snapshot_pages.get(snap_idx as usize) {
                        for page in range.clone() {
                            blocked_owners[page as usize] += 1;
                        }
                    }
                }
                cache
                    .eviction_candidate_with_priority(
                        Some(rank),
                        true,
                        None,
                        |node, role_preserving| {
                            let can_free_page = (node.child_count() == 0
                                && !node.tail_pages().is_empty())
                                || s.snapshot_pages
                                    .get(node.snapshot().0 as usize)
                                    .is_some_and(|range| {
                                        (range.start..range.end)
                                            .any(|page| blocked_owners[page as usize] == 0)
                                    });
                            (
                                !can_free_page,
                                node.is_protected(),
                                node.retention_rank().use_epoch,
                                !role_preserving,
                            )
                        },
                    )?
                    .0
            } else {
                cache.eviction_candidate(Some(rank), true)?
            };
            cache.evict_checkpoint(id).ok()?;
            victims.push(id);
            let reusable = cache.advance_completed(s.completed).ok()?.reusable;
            free_pages.extend(reusable.pages);
            for snapshot in reusable.snapshots {
                free_snapshots.insert(snapshot);
                if let Some(range) = s.snapshot_pages.get(snapshot.0 as usize) {
                    for page in range.clone() {
                        refs[page as usize] -= 1;
                        if refs[page as usize] == 0 {
                            free_pages.insert(PageId(page));
                        }
                    }
                }
            }
        }
    }

    fn reference_quote_preserving(
        s: &RequestScheduler,
        rows: usize,
        planned_rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
    ) -> Option<SnapshotQuote> {
        if rows > planned_rows {
            return None;
        }
        if rows == planned_rows {
            return reference_simulate(s, rows, keep_pages, rank, None);
        }
        let future = reference_simulate(s, planned_rows, keep_pages, rank, None)?;
        let candidates = future.snapshots.iter().copied().collect();
        let mut current = reference_simulate(s, rows, keep_pages, rank, Some(&candidates))?;
        current.planned_rows = planned_rows;
        current.witness = future.snapshots;
        Some(current)
    }

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 33
    }

    /// Every quote must match the reference implementation, including states with an empty
    /// free set, a full cache, and fragmented free pages, and including quotes that evict.
    #[test]
    fn snapshot_quote_matches_reference() {
        let rng = &mut 0x5eed_1234_9abc_def0u64;
        let (mut quoted, mut evicted, mut compared) = (0u32, 0u32, 0u32);
        for case in 0..120 {
            let pages = if case % 3 == 0 { 4_096u32 } else { 256 };
            let snapshots = if case % 3 == 0 { 32u32 } else { 6 };
            let mut s = super::super::tests::scheduler(1, pages, snapshots);
            let aliases: Vec<_> = (0..snapshots)
                .map(|_| {
                    let start = (lcg(rng) % u64::from(pages)) as u32;
                    let width = (lcg(rng) % 40) as u32;
                    start..(start + width).min(pages)
                })
                .collect();
            s.share_snapshot_pages(&aliases).unwrap();
            let mut history = PrefixHistory::new([9; 32]);
            history
                .append(&(0..512u32).collect::<Vec<_>>(), &[])
                .unwrap();
            let mut parent = None;
            for step in 0..(lcg(rng) % 4) {
                let free: Vec<_> = s.free_snapshots.iter().copied().collect();
                if free.is_empty() {
                    break;
                }
                let pick = free[(lcg(rng) as usize) % free.len()];
                s.reserve_snapshot_id(pick);
                let endpoint = (step + 1) * 64;
                parent = Some(
                    s.cache
                        .publish(
                            &history,
                            &Publication {
                                parent,
                                consumed_tokens: endpoint,
                                tail_pages: vec![PageId(step as u32 % pages)],
                                snapshot: StateSnapshot {
                                    id: pick,
                                    consumed_tokens: endpoint,
                                },
                                ready_after: Fence(0),
                            },
                        )
                        .unwrap()
                        .id(),
                );
            }
            let taken: Vec<PageId> = s
                .free_pages
                .iter()
                .copied()
                .filter(|_| lcg(rng) % 7 == 0)
                .collect();
            for page in &taken {
                s.free_pages.remove(page);
            }
            for _ in 0..(lcg(rng) % 8) {
                let page = PageId((lcg(rng) % u64::from(pages)) as u32);
                s.free_pages.insert(page);
            }
            if case % 11 == 0 {
                s.free_pages.clear();
            }
            if case % 13 == 0 {
                s.free_snapshots.clear();
                s.free_pages.clear();
            }
            for rows in 0..=4usize {
                for planned in [rows, rows + 1] {
                    for keep in [0usize, 1, 4] {
                        let rank = crate::cache::RetentionRank {
                            use_epoch: 3,
                            role: crate::cache::RetentionRole::Message,
                            consumed_tokens: 64,
                        };
                        let actual = s.quote_snapshots_preserving(rows, planned, keep, rank);
                        let reference = reference_quote_preserving(&s, rows, planned, keep, rank);
                        assert_eq!(
                            actual, reference,
                            "case {case} rows {rows} planned {planned} keep {keep}"
                        );
                        compared += 1;
                        if let Some(quote) = &actual {
                            quoted += 1;
                            evicted += u32::from(!quote.victims.is_empty());
                        }
                    }
                }
            }
        }
        println!(
            "SNAPSHOT_QUOTE_PARITY compared={compared} quoted={quoted} with_victims={evicted}"
        );
        assert!(
            quoted > compared / 10,
            "too few successful quotes to prove equality"
        );
        assert!(evicted > 0, "no state exercised the eviction path");
    }

    /// The selection paths alone, on random pools, against the enumerating reference.
    #[test]
    fn snapshot_selection_matches_reference() {
        let rng = &mut 0xfeed_0bad_c0de_0001u64;
        let (mut compared, mut picked) = (0u32, 0u32);
        for case in 0..300 {
            let pages = 1 + (lcg(rng) % 300) as usize;
            let snapshots = 1 + (lcg(rng) % 12) as usize;
            let backing: Vec<bool> = (0..pages).map(|_| lcg(rng) % 3 != 0).collect();
            let refs: Vec<u32> = (0..pages).map(|_| (lcg(rng) % 3) as u32).collect();
            let ranges: Vec<std::ops::Range<u32>> = (0..snapshots)
                .map(|_| {
                    let start = (lcg(rng) % pages as u64) as u32;
                    start..(start + (lcg(rng) % 40) as u32).min(pages as u32)
                })
                .collect();
            let candidates: BTreeSet<SnapshotId> = (0..snapshots)
                .filter(|_| lcg(rng) % 4 != 0)
                .map(|id| SnapshotId(id as u32))
                .collect();
            for count in 0..=4usize {
                for keep in [0usize, 1, 7, pages] {
                    let actual =
                        select_snapshots(&backing, &refs, &ranges, &candidates, keep, count);
                    let reference =
                        reference_select(&backing, &refs, &ranges, &candidates, keep, count);
                    assert_eq!(actual, reference, "case {case} count {count} keep {keep}");
                    compared += 1;
                    picked += u32::from(actual.as_ref().is_some_and(|ids| !ids.is_empty()));
                }
            }
        }
        println!("SNAPSHOT_SELECT_PARITY compared={compared} picked={picked}");
        assert!(picked > compared / 20);
    }

    /// Two rows on pools where candidates' alias windows overlap heavily.
    #[test]
    fn two_row_selection_matches_reference() {
        let rng = &mut 0x00d2_c0de_1234_5678u64;
        let (mut compared, mut picked) = (0u32, 0u32);
        for case in 0..30 {
            let pages = 200 + (lcg(rng) % 800) as usize;
            let snapshots = 40 + (lcg(rng) % 160) as usize;
            let backing: Vec<bool> = (0..pages).map(|_| lcg(rng) % 4 != 0).collect();
            let refs: Vec<u32> = (0..pages).map(|_| (lcg(rng) % 2) as u32).collect();
            let stride = 1 + (lcg(rng) % 12) as u32;
            let ranges: Vec<std::ops::Range<u32>> = (0..snapshots)
                .map(|row| {
                    let start = (row as u32 * stride) % pages as u32;
                    start..(start + 8 + (lcg(rng) % 24) as u32).min(pages as u32)
                })
                .collect();
            let candidates: BTreeSet<SnapshotId> = (0..snapshots)
                .filter(|_| lcg(rng) % 5 != 0)
                .map(|id| SnapshotId(id as u32))
                .collect();
            for keep in [0usize, 1, 40, 200, pages] {
                let actual = select_snapshots(&backing, &refs, &ranges, &candidates, keep, 2);
                let reference = reference_select(&backing, &refs, &ranges, &candidates, keep, 2);
                assert_eq!(actual, reference, "case {case} keep {keep}");
                compared += 1;
                picked += u32::from(actual.is_some());
            }
        }
        println!("SNAPSHOT_TWO_ROW_PARITY compared={compared} picked={picked}");
        assert!(
            picked > compared / 4,
            "too few two-row selections to prove equality"
        );
    }

    #[test]
    fn overlapping_snapshot_selection_matches_reference() {
        let rng = &mut 0x51ec_7100_abc0_1234u64;
        let mut compared = 0;
        for case in 0..500 {
            let pages = (lcg(rng) % 25) as usize;
            let snapshots = (lcg(rng) % 10) as usize;
            let backing: Vec<bool> = (0..pages)
                .map(|_| lcg(rng) % 3 != 0 || case % 3 == 0)
                .collect();
            let refs: Vec<u32> = (0..pages).map(|_| (lcg(rng) % 3) as u32).collect();
            let ranges: Vec<_> = (0..snapshots)
                .map(|_| {
                    let start = (lcg(rng) % (pages + 1) as u64) as u32;
                    let end = (lcg(rng) % (pages + 1) as u64) as u32;
                    start.min(end)..start.max(end)
                })
                .collect();
            // Missing ranges represent rows with no shared page backing.
            let candidates: BTreeSet<_> = (0..snapshots + case % 3)
                .filter(|_| lcg(rng) % 4 != 0)
                .map(|id| SnapshotId(id as u32))
                .collect();
            for count in 0..=5 {
                for keep in 0..=pages + 1 {
                    assert_eq!(
                        select_snapshots(&backing, &refs, &ranges, &candidates, keep, count),
                        reference_select(&backing, &refs, &ranges, &candidates, keep, count),
                        "case {case} count {count} keep {keep}"
                    );
                    compared += 1;
                }
            }
        }
        println!("OVERLAPPING_SNAPSHOT_PARITY compared={compared}");
    }

    #[test]
    fn nested_snapshot_selection_bounds_page_visits() {
        const PAGES: usize = 256;
        const ALIASES: usize = 128;
        let backing = vec![true; PAGES];
        let refs = vec![0; PAGES];
        let ranges: Vec<_> = (0..ALIASES).map(|id| id as u32..PAGES as u32).collect();
        let candidates = (0..ALIASES).map(|id| SnapshotId(id as u32)).collect();
        for count in [2, 4] {
            SNAPSHOT_PAGE_VISITS.set(0);
            let selected = select_snapshots(&backing, &refs, &ranges, &candidates, 0, count);
            let visits = SNAPSHOT_PAGE_VISITS.get();
            let expected = (ALIASES - count..ALIASES)
                .map(|id| SnapshotId(id as u32))
                .collect();
            assert_eq!(selected, Some(expected));
            // One prefix scan, then at most one selected range and one pool scan per
            // greedy row. Page work must not grow with the sum of pairwise overlaps.
            let bound = PAGES * (1 + 2 * count);
            println!("NESTED_SNAPSHOT_WORK count={count} visits={visits} bound={bound}");
            assert!(
                visits <= bound,
                "count {count}: {visits} page visits exceed {bound}"
            );
        }
    }

    #[test]
    fn large_overlapping_alias_pool_selects_lowest_ids() {
        const ALIASES: u32 = 65_537;
        const PAGES: u32 = 65_536;
        let backing = vec![true; PAGES as usize];
        let refs = vec![0; PAGES as usize];
        let ranges = vec![0..PAGES; ALIASES as usize];
        let candidates = (0..ALIASES).map(SnapshotId).collect();
        assert!(u64::from(ALIASES) * u64::from(PAGES) > u64::from(u32::MAX));
        assert_eq!(
            select_snapshots(&backing, &refs, &ranges, &candidates, 0, 2),
            Some(vec![SnapshotId(0), SnapshotId(1)])
        );
    }

    #[test]
    fn two_row_selection_scales_to_large_snapshot_pools() {
        const SNAPSHOTS: u32 = 250_000;
        const PAGES: u32 = SNAPSHOTS * 8;
        let backing = vec![true; PAGES as usize];
        let refs = vec![0u32; PAGES as usize];
        let ranges: Vec<_> = (0..SNAPSHOTS)
            .map(|row| {
                let start = row * 8;
                start..(start + 12).min(PAGES)
            })
            .collect();
        let candidates: BTreeSet<_> = (0..SNAPSHOTS).map(SnapshotId).collect();
        let selected = select_snapshots(&backing, &refs, &ranges, &candidates, 0, 2);
        // The tail pair (249_998, 249_999) spans 16 pages (249_998*8..250_000*8),
        // beating every interior 12-page adjacent pair (union 20).
        assert_eq!(
            selected,
            Some(vec![SnapshotId(SNAPSHOTS - 2), SnapshotId(SNAPSHOTS - 1)])
        );
    }

    #[test]
    fn two_row_selection_matches_exhaustive_pair_search_on_large_pool() {
        const SNAPSHOTS: usize = 1_024;
        const PAGES: usize = 8_192;
        let rng = &mut 0x9e37_79b9_7f4a_7c15u64;
        for case in 0..4 {
            let backing: Vec<bool> = (0..PAGES).map(|_| lcg(rng) % 5 != 0).collect();
            let refs: Vec<u32> = (0..PAGES).map(|_| (lcg(rng) % 2) as u32).collect();
            let ranges: Vec<std::ops::Range<u32>> = (0..SNAPSHOTS)
                .map(|row| {
                    if case == 1 && row == 512 {
                        // Single empty (padding-backed) alias alongside non-empty intervals.
                        return 0..0;
                    }
                    let start = (row as u32 * 8) % PAGES as u32;
                    let width = match case {
                        // Disjoint equal-stride intervals with cost ties.
                        0 => 4,
                        // Mixed widths with partial neighbor overlaps.
                        1 => 4 + (lcg(rng) % 16) as u32,
                        // Scattered intervals that create non-adjacent overlaps.
                        _ => 2 + (lcg(rng) % 24) as u32,
                    };
                    let base = if case >= 2 {
                        (lcg(rng) % PAGES as u64) as u32
                    } else {
                        start
                    };
                    base..(base + width).min(PAGES as u32)
                })
                .collect();
            let candidates: BTreeSet<SnapshotId> = (0..SNAPSHOTS)
                .filter(|_| lcg(rng) % 10 != 0)
                .map(|id| SnapshotId(id as u32))
                .collect();
            let available = backing.iter().filter(|free| **free).count();
            let mut free = vec![0u32; PAGES + 1];
            let mut blocked = vec![0u32; PAGES + 1];
            for page in 0..PAGES {
                free[page + 1] = free[page] + u32::from(backing[page]);
                blocked[page + 1] =
                    blocked[page] + u32::from(!backing[page] && refs[page] == 0);
            }
            let eligible: Vec<(SnapshotId, std::ops::Range<u32>, usize)> = candidates
                .iter()
                .filter_map(|&id| {
                    let r = ranges[id.0 as usize].clone();
                    let blk = blocked[r.end as usize] - blocked[r.start as usize];
                    (blk == 0).then(|| {
                        let cost = (free[r.end as usize] - free[r.start as usize]) as usize;
                        (id, r, cost)
                    })
                })
                .collect();
            for keep in [0usize, available.saturating_sub(12), available] {
                let budget = available.saturating_sub(keep);
                let mut expected: Option<(usize, SnapshotId, SnapshotId)> = None;
                for a in 0..eligible.len() {
                    let (id_a, range_a, cost_a) = &eligible[a];
                    for b in a + 1..eligible.len() {
                        let (id_b, range_b, cost_b) = &eligible[b];
                        let (lo, hi) = (
                            range_a.start.max(range_b.start),
                            range_a.end.min(range_b.end),
                        );
                        let shared = if lo < hi {
                            (free[hi as usize] - free[lo as usize]) as usize
                        } else {
                            0
                        };
                        let union = cost_a + cost_b - shared;
                        if union <= budget
                            && expected.is_none_or(|best| (union, *id_a, *id_b) < best)
                        {
                            expected = Some((union, *id_a, *id_b));
                        }
                    }
                }
                let expected = expected.map(|(_, a, b)| vec![a, b]);
                let actual = select_snapshots(&backing, &refs, &ranges, &candidates, keep, 2);
                assert_eq!(actual, expected, "case {case} keep {keep}");
            }
        }
    }

    /// Cache benchmark fixture: 202,183 pages of 128 KV tokens and 2,457 snapshot rows.
    /// Aliases use contiguous windows with a 32-page overlap between neighbours,
    /// matching the layout shape constructed by `Layout`.
    const FIXTURE_PAGES: u32 = 202_183;
    const FIXTURE_SNAPSHOTS: u32 = 2_457;

    fn fixture_scheduler() -> RequestScheduler {
        let mut scheduler = RequestScheduler::new(
            [7; 32],
            SchedulerLimits {
                request_slots: 16,
                max_active: 1,
                max_sequence_tokens: 1_048_576,
                prefill_chunk_size: 8192,
                pages: FIXTURE_PAGES,
                snapshots: FIXTURE_SNAPSHOTS,
            },
            SchedulerCapabilities {
                completion_token_capacity: 16,
                vocabulary: 248_320,
                page_tokens: 128,
                vision: crate::model::VisionCapabilities {
                    feature_slots: 4,
                    features_per_request: 16384,
                    max_images: 4,
                    patches_per_feature: 4,
                    patch_capacities: vec![256, 1024, 4096, 16384],
                },
                draft_pages_per_request: 1,
                completion_inputs: vec![],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        scheduler
            .measured_graph_durations(&super::super::tests::duration_graphs(1))
            .unwrap();
        let stride = FIXTURE_PAGES / FIXTURE_SNAPSHOTS;
        let aliases: Vec<_> = (0..FIXTURE_SNAPSHOTS)
            .map(|row| {
                let start = row * stride;
                start..(start + stride + 32).min(FIXTURE_PAGES)
            })
            .collect();
        scheduler.share_snapshot_pages(&aliases).unwrap();
        scheduler
    }

    /// Time quote and admission operations at the 202,183-page, 2,457-row fixture.
    /// Report medians of five optimized samples and one timed reference call per operation.
    /// Run explicitly in release mode with output enabled:
    /// `cargo test -p flare-helios --release --lib -- --ignored --nocapture snapshot_quote_cost`
    #[test]
    #[ignore = "measures cost; run explicitly in release"]
    fn snapshot_quote_cost_at_production_geometry() {
        let mut scheduler = fixture_scheduler();
        scheduler.reserve_snapshot(0).expect("anchor snapshot");
        assert_eq!(scheduler.free_page_count() + 114, FIXTURE_PAGES as usize);
        let rank = crate::cache::RetentionRank {
            use_epoch: 3,
            role: crate::cache::RetentionRole::Anchor,
            consumed_tokens: 16_213,
        };
        let rounds = 5;
        let median = |mut samples: Vec<std::time::Duration>| {
            samples.sort_unstable();
            samples[samples.len() / 2]
        };
        let mut clones = Vec::new();
        let mut scans = Vec::new();
        let mut single = Vec::new();
        let mut pair = Vec::new();
        let mut triple = Vec::new();
        let mut available = Vec::new();
        for _ in 0..rounds {
            let start = std::time::Instant::now();
            let copy = scheduler.free_pages.clone();
            clones.push(start.elapsed());
            std::hint::black_box(copy);

            let start = std::time::Instant::now();
            let backing: Vec<_> = (0..scheduler.limits.pages)
                .map(|page| scheduler.free_pages.contains(&PageId(page)))
                .collect();
            scans.push(start.elapsed());
            std::hint::black_box(backing);

            let start = std::time::Instant::now();
            let quote = scheduler.quote_snapshots_preserving(1, 1, 0, rank);
            single.push(start.elapsed());
            assert!(quote.is_some());

            let start = std::time::Instant::now();
            let quote = scheduler.quote_snapshots_preserving(1, 2, 0, rank);
            pair.push(start.elapsed());
            assert!(quote.is_some());

            let start = std::time::Instant::now();
            let quote = scheduler.quote_snapshots_preserving(1, 3, 0, rank);
            triple.push(start.elapsed());
            assert!(quote.is_some());

            let start = std::time::Instant::now();
            let id = scheduler.available_snapshot(0);
            available.push(start.elapsed());
            assert!(id.is_some());
        }
        let us = |duration: std::time::Duration| duration.as_secs_f64() * 1e6;
        println!(
            "SNAPSHOT_QUOTE_COST pages={} snapshots={} free_pages={}\n\
             free_pages.clone   median {:9.1} us\n\
             full backing scan  median {:9.1} us\n\
             quote rows=1/1     median {:9.1} us\n\
             quote rows=1/2     median {:9.1} us\n\
             quote rows=1/3     median {:9.1} us\n\
             available_snapshot median {:9.1} us",
            scheduler.limits.pages,
            scheduler.limits.snapshots,
            scheduler.free_page_count(),
            us(median(clones)),
            us(median(scans)),
            us(median(single)),
            us(median(pair)),
            us(median(triple)),
            us(median(available)),
        );

        // The same calls through the reference implementation, once each, for comparison.
        // Its two-row search takes seconds at this geometry.
        let start = std::time::Instant::now();
        assert!(reference_quote_preserving(&scheduler, 1, 1, 0, rank).is_some());
        let reference_single = start.elapsed();
        let start = std::time::Instant::now();
        assert!(reference_quote_preserving(&scheduler, 1, 2, 0, rank).is_some());
        let reference_pair = start.elapsed();
        let start = std::time::Instant::now();
        assert!(reference_quote_preserving(&scheduler, 1, 3, 0, rank).is_some());
        let reference_triple = start.elapsed();
        let start = std::time::Instant::now();
        let backing: Vec<_> = (0..scheduler.limits.pages)
            .map(|page| scheduler.free_pages.contains(&PageId(page)))
            .collect();
        let id = reference_select(
            &backing,
            &scheduler.page_snapshot_refs,
            &scheduler.snapshot_pages,
            &scheduler.free_snapshots,
            0,
            1,
        );
        let reference_available = start.elapsed();
        assert!(id.is_some());
        println!(
            "SNAPSHOT_QUOTE_REFERENCE quote rows=1/1 {:9.1} us\n\
             quote rows=1/2     {:9.1} us\n\
             quote rows=1/3     {:9.1} us\n\
             available_snapshot {:9.1} us",
            us(reference_single),
            us(reference_pair),
            us(reference_triple),
            us(reference_available),
        );
    }

    /// The quoted results themselves at production geometry, against the reference
    /// implementation. Ignored because the reference pair search takes seconds here.
    #[test]
    #[ignore = "reference search takes seconds at production geometry"]
    fn production_geometry_quote_matches_reference() {
        let mut scheduler = fixture_scheduler();
        scheduler.reserve_snapshot(0).expect("anchor snapshot");
        let rank = crate::cache::RetentionRank {
            use_epoch: 3,
            role: crate::cache::RetentionRole::Anchor,
            consumed_tokens: 16_213,
        };
        for (rows, planned) in [(1usize, 1usize), (1, 2), (1, 3)] {
            assert_eq!(
                scheduler.quote_snapshots_preserving(rows, planned, 0, rank),
                reference_quote_preserving(&scheduler, rows, planned, 0, rank),
                "rows {rows} planned {planned}"
            );
        }
        let backing = scheduler.free_backing();
        assert_eq!(
            scheduler.available_snapshot(0),
            reference_select(
                &backing,
                &scheduler.page_snapshot_refs,
                &scheduler.snapshot_pages,
                &scheduler.free_snapshots,
                0,
                1,
            )
            .and_then(|ids| ids.first().copied())
        );
    }

    fn publish_at(
        s: &mut RequestScheduler,
        history: &PrefixHistory,
        parent: Option<CheckpointId>,
        consumed_tokens: u64,
        tail_pages: Vec<PageId>,
        snapshot: SnapshotId,
        role: crate::cache::RetentionRole,
        epoch: u64,
    ) -> CheckpointId {
        s.cache
            .publish_with_retention(
                history,
                &Publication {
                    parent,
                    consumed_tokens,
                    tail_pages,
                    snapshot: StateSnapshot {
                        id: snapshot,
                        consumed_tokens,
                    },
                    ready_after: Fence(0),
                },
                role,
                epoch,
            )
            .unwrap()
            .id()
    }

    #[test]
    fn admission_recomputes_a_prefix_when_its_snapshot_displaces_the_prompt() {
        use crate::cache::RetentionRole;
        use super::super::tests::{scheduler, spec};

        let mut s = scheduler(1, 16, 1);
        s.share_snapshot_pages(&[8..16]).unwrap();
        let request = spec(640, 1);
        let history = s.plan_admission(&request).unwrap().history;
        s.reserve_snapshot_id(SnapshotId(0));
        publish_at(&mut s, &history, None, 13, Vec::new(), SnapshotId(0),
                   RetentionRole::Message, 1);
        assert_eq!(s.plan_admission(&request).unwrap().resident_tokens(), 13);

        let handle = s.admit(request).unwrap();
        assert_eq!(s.request(handle).unwrap().consumed_tokens, 0);
        assert_eq!(s.stats().snapshot_backing_pages, 0);
    }

    fn history_fill(token: u32, len: usize) -> PrefixHistory {
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&vec![token; len], &[]).unwrap();
        history
    }

    /// Two pinned two-node chains sharing snapshots 0..4 and pages 0..4:
    /// - Chain A (epoch 1): `anc_a` (s0, p0) -> pinned `child_a` (s1, p1)
    /// - Chain B (epoch 2): `anc_b` (s2, p2) -> pinned `child_b` (s3, p3)
    fn two_overlapping_chains(
        aliases: &[std::ops::Range<u32>],
    ) -> (RequestScheduler, CheckpointId, CheckpointId, CheckpointId) {
        let mut s = super::super::tests::scheduler(2, 16, aliases.len() as u32);
        s.share_snapshot_pages(aliases).unwrap();
        for snap in 0..4u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
            assert!(s.free_pages.remove(&PageId(snap)));
        }
        let hist_a = history_fill(1, 128);
        let anc_a = publish_at(
            &mut s,
            &hist_a,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            crate::cache::RetentionRole::Endpoint,
            1,
        );
        let child_a = publish_at(
            &mut s,
            &hist_a,
            Some(anc_a),
            128,
            vec![PageId(1)],
            SnapshotId(1),
            crate::cache::RetentionRole::Endpoint,
            1,
        );
        s.cache.pin(child_a).unwrap();

        let hist_b = history_fill(2, 128);
        let anc_b = publish_at(
            &mut s,
            &hist_b,
            None,
            64,
            vec![PageId(2)],
            SnapshotId(2),
            crate::cache::RetentionRole::Endpoint,
            2,
        );
        let child_b = publish_at(
            &mut s,
            &hist_b,
            Some(anc_b),
            128,
            vec![PageId(3)],
            SnapshotId(3),
            crate::cache::RetentionRole::Endpoint,
            2,
        );
        s.cache.pin(child_b).unwrap();
        (s, anc_a, anc_b, child_b)
    }

    #[test]
    fn retain_snapshot_preserves_in_flight_and_protected_checkpoints_on_early_finish_and_preempt() {
        for preempted in [false, true] {
            let mut s = super::super::tests::scheduler(2, 16, 3);
            s.enable_evictions();
            let mut ids = Vec::new();
            for (index, fill) in [(0usize, 10u32), (1, 20), (2, 30)] {
                let history = history_fill(fill, 128);
                let pages = vec![
                    s.free_pages.pop_first().unwrap(),
                    s.free_pages.pop_first().unwrap(),
                ];
                let snapshot = s.reserve_snapshot(0).unwrap();
                let epoch = s.cache.new_use_epoch().unwrap();
                let id = publish_at(
                    &mut s,
                    &history,
                    None,
                    128,
                    pages,
                    snapshot,
                    crate::cache::RetentionRole::Anchor,
                    epoch,
                );
                // Mark the two unpinned checkpoints as still in flight past completed Fence(0).
                if index < 2 {
                    s.cache.mark_used(id, Fence(1)).unwrap();
                }
                ids.push(id);
            }
            let mut spec = super::super::tests::spec(128, 128);
            spec.prompt.fill(30);
            spec.growable_output = true;
            let handle = s.admit(spec).unwrap();
            assert_eq!(s.request(handle).unwrap().prefix, Some(ids[2]));
            let req = s.request_mut(handle).unwrap();
            req.phase = RequestPhase::Decode;
            req.consumed_tokens = 128 + 64;
            req.scheduled_consumed = 128 + 64;
            let page = req.reserved_pages.pop().unwrap();
            req.private_pages.push(page);

            if preempted {
                s.preempt_newest().unwrap();
            } else {
                s.finish_early(handle, false).unwrap();
            }
            assert!(
                s.request(handle).unwrap().terminal_snapshot.is_none(),
                "in-flight checkpoints must not be evicted to retain a terminal snapshot"
            );
            assert_eq!(s.request(handle).unwrap().phase, RequestPhase::Finishing);
            assert_eq!(s.stats().checkpoint_skip_storage, 1);
            assert!(
                s.take_evictions().is_empty(),
                "in-flight checkpoints must not be evicted to retain a terminal snapshot"
            );
            assert!(s.cache.pending_retirement().is_empty());
            for id in &ids {
                assert!(
                    s.cache.checkpoint(*id).is_ok(),
                    "in-flight prefix checkpoint {id:?} must survive retain_snapshot"
                );
            }
        }
    }

    #[test]
    fn retain_snapshot_skips_in_flight_older_victim_and_evicts_only_reclaimable_row() {
        let mut s = super::super::tests::scheduler(2, 16, 3);
        s.enable_evictions();
        let mut ids = Vec::new();
        for (index, fill) in [(0usize, 11u32), (1, 22), (2, 33)] {
            let history = history_fill(fill, 128);
            let pages = vec![
                s.free_pages.pop_first().unwrap(),
                s.free_pages.pop_first().unwrap(),
            ];
            let snapshot = s.reserve_snapshot(0).unwrap();
            let epoch = s.cache.new_use_epoch().unwrap();
            let id = publish_at(
                &mut s,
                &history,
                None,
                128,
                pages,
                snapshot,
                crate::cache::RetentionRole::Anchor,
                epoch,
            );
            if index == 0 {
                s.cache.mark_used(id, Fence(1)).unwrap();
            }
            ids.push(id);
        }
        let mut spec = super::super::tests::spec(128, 128);
        spec.prompt.fill(33);
        let handle = s.admit(spec).unwrap();
        let req = s.request_mut(handle).unwrap();
        req.phase = RequestPhase::Decode;
        req.consumed_tokens = 128 + 64;
        req.scheduled_consumed = 128 + 64;

        s.finish_early(handle, false).unwrap();
        assert_eq!(s.request(handle).unwrap().terminal_snapshot, Some(SnapshotId(1)));
        assert!(s.cache.checkpoint(ids[0]).is_ok());
        assert!(s.cache.checkpoint(ids[1]).is_err());
        assert!(s.cache.checkpoint(ids[2]).is_ok());
        assert!(s.cache.pending_retirement().is_empty());
        assert_eq!(s.take_evictions().len(), 1);
    }

    #[test]
    fn retain_snapshot_preserves_checkpoints_when_aliased_pages_are_held_by_live_kv() {
        let mut s = super::super::tests::scheduler(2, 6, 2);
        s.enable_evictions();
        // Row 0 aliases pages 0..2; row 1 aliases pages 4..6.
        s.share_snapshot_pages(&[0..2, 4..6]).unwrap();
        let row1 = s.reserve_snapshot(0).unwrap();
        assert_eq!(row1, SnapshotId(0));
        let history = history_fill(7, 64);
        let tail_page = s.free_pages.pop_first().unwrap();
        let cached = publish_at(
            &mut s,
            &history,
            None,
            64,
            vec![tail_page],
            row1,
            crate::cache::RetentionRole::Anchor,
            1,
        );
        // Move the admitted pages into live private KV so finish_early cannot free them
        // into row 1's alias range, and mark row 0's cached checkpoint in flight so neither
        // row is immediately usable.
        let mut spec = super::super::tests::spec(128, 1);
        spec.prompt.fill(8);
        let handle = s.admit(spec).unwrap();
        s.cache.mark_used(cached, Fence(1)).unwrap();
        let req = s.request_mut(handle).unwrap();
        let live_pages = std::mem::take(&mut req.reserved_pages);
        req.private_pages.extend(live_pages);
        req.phase = RequestPhase::Decode;
        req.consumed_tokens = 192;
        req.scheduled_consumed = 192;

        s.finish_early(handle, false).unwrap();
        assert!(s.request(handle).unwrap().terminal_snapshot.is_none());
        assert_eq!(s.stats().checkpoint_skip_storage, 1);
        assert!(s.take_evictions().is_empty());
        assert!(s.cache.checkpoint(cached).is_ok());
    }

    #[test]
    fn page_pressure_skips_zero_release_overlapping_ancestor_for_page_releasing_victim() {
        // Snapshots 0 and 1 share exact pages 8..12 (overlapping row releases 0 pages while
        // the partner is pinned); snapshot 2 uniquely holds 12..16; snapshot 3 is unconflicted.
        let (mut s, anc_a, anc_b, child_b) = two_overlapping_chains(&[8..12, 8..12, 12..16, 0..0]);
        s.enable_evictions();

        // Drain remaining free pages and trigger page-pressure eviction.
        let held = std::mem::take(&mut s.free_pages);
        let evicted = s.evict_for_pressure(2, 0, true);
        assert_eq!(evicted.retired.len(), 1);
        assert_eq!(
            evicted.retired[0].checkpoint, anc_b,
            "must compact anc_b (releases 4 unique pages) rather than overlapping anc_a (releases 0 pages)"
        );
        assert_eq!(evicted.retired[0].heir, Some(child_b));
        assert!(s.cache.checkpoint(anc_a).is_ok());
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);
        assert_eq!(s.free_page_count(), 4);
        assert_eq!(s.cache.page_chain(child_b).unwrap(), [PageId(2), PageId(3)]);
        assert_eq!(s.take_evictions().len(), 1);
        s.free_pages.extend(held);
    }

    #[test]
    fn page_pressure_preserves_recency_and_prefers_role_preserving_compaction_within_epoch() {
        use crate::cache::RetentionRole;
        let mut s = super::super::tests::scheduler(2, 16, 4);
        s.share_snapshot_pages(&[8..10, 10..12, 12..14, 0..0])
            .unwrap();
        for snap in 0..4u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
            s.free_pages.remove(&PageId(snap));
        }

        // Older epoch 1 leaf (s0, releases 2 backing pages + 1 tail page) vs newer epoch 2
        // role-preserving compaction (s1, releases 2 backing pages): completion recency MUST win.
        let hist_old = history_fill(1, 64);
        let old_leaf = publish_at(
            &mut s,
            &hist_old,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );

        let hist_new = history_fill(2, 128);
        let new_parent = publish_at(
            &mut s,
            &hist_new,
            None,
            64,
            vec![PageId(1)],
            SnapshotId(1),
            RetentionRole::Message,
            2,
        );
        let new_child = publish_at(
            &mut s,
            &hist_new,
            Some(new_parent),
            128,
            vec![PageId(2)],
            SnapshotId(3),
            RetentionRole::Anchor,
            2,
        );
        s.cache.pin(new_child).unwrap();

        // Same-epoch (epoch 2) Endpoint leaf (s2, releases 2 backing pages + 1 tail page).
        let hist_same = history_fill(3, 64);
        let same_epoch_leaf = publish_at(
            &mut s,
            &hist_same,
            None,
            64,
            vec![PageId(3)],
            SnapshotId(2),
            RetentionRole::Endpoint,
            2,
        );

        let held = std::mem::take(&mut s.free_pages);
        // Step 1: older epoch 1 leaf must be evicted before epoch 2 entries (recency preserved).
        let first = s.evict_for_pressure(1, 0, true);
        assert_eq!(first.retired[0].checkpoint, old_leaf);
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);

        // Step 2: within epoch 2, role-preserving compaction (Message -> Anchor) releasing
        // unique backing pages is preferred over destroying same_epoch_leaf's KV pages.
        let second = s.evict_for_pressure(1, 0, true);
        assert_eq!(second.retired[0].checkpoint, new_parent);
        assert_eq!(second.retired[0].heir, Some(new_child));
        assert!(s.cache.checkpoint(same_epoch_leaf).is_ok());
        assert_eq!(
            s.cache.page_chain(new_child).unwrap(),
            [PageId(1), PageId(2)]
        );
        s.free_pages.extend(held);
    }

    #[test]
    fn page_pressure_still_makes_progress_when_only_overlapping_pair_remains() {
        let mut s = super::super::tests::scheduler(2, 16, 2);
        // Both snapshots share exact pages 8..12 so each individually releases 0 backing pages.
        s.share_snapshot_pages(&[8..12, 8..12]).unwrap();
        for (fill, snap, epoch) in [(1, SnapshotId(0), 1), (2, SnapshotId(1), 2)] {
            s.reserve_snapshot_id(snap);
            let hist = history_fill(fill, 32);
            publish_at(
                &mut s,
                &hist,
                None,
                32,
                Vec::new(),
                snap,
                crate::cache::RetentionRole::Endpoint,
                epoch,
            );
        }
        let held = std::mem::take(&mut s.free_pages);
        // First eviction reduces refcount 2 -> 1 (0 pages freed yet); second frees all 4 pages.
        for expected_free in [0, 4] {
            let report = s.evict_for_pressure(4, 0, true);
            assert_eq!(report.retired.len(), 1);
            let update = s.cache.advance_completed(s.completed).unwrap();
            s.apply_completion(update);
            assert_eq!(s.free_page_count(), expected_free);
        }
        s.free_pages.extend(held);
    }

    #[test]
    fn page_pressure_evicts_cold_unpinned_overlapping_pair_before_hot_anchor() {
        use crate::cache::RetentionRole;
        let mut s = super::super::tests::scheduler(2, 16, 3);
        // Two cold unpinned checkpoints share backing band 8..12 with no pinned owner;
        // a hot Anchor leaf holds its own tail page and backing band 12..14.
        s.share_snapshot_pages(&[8..12, 8..12, 12..14]).unwrap();
        for snap in 0..3u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
        }
        assert!(s.free_pages.remove(&PageId(0)));
        let cold1 = publish_at(
            &mut s,
            &history_fill(1, 32),
            None,
            32,
            Vec::new(),
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );
        let cold2 = publish_at(
            &mut s,
            &history_fill(2, 32),
            None,
            32,
            Vec::new(),
            SnapshotId(1),
            RetentionRole::Endpoint,
            2,
        );
        let hot_anchor = publish_at(
            &mut s,
            &history_fill(3, 64),
            None,
            64,
            vec![PageId(0)],
            SnapshotId(2),
            RetentionRole::Anchor,
            10_000,
        );
        let held = std::mem::take(&mut s.free_pages);

        // First eviction retires cold1 (epoch 1); second retires cold2 (epoch 2) and frees
        // the entire 4-page band 8..12 without ever touching the hot Anchor leaf.
        let first = s.evict_for_pressure(4, 0, true);
        assert_eq!(first.retired.len(), 1);
        assert_eq!(first.retired[0].checkpoint, cold1);
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);
        assert_eq!(s.free_page_count(), 0);
        assert!(s.cache.checkpoint(hot_anchor).is_ok());

        let second = s.evict_for_pressure(4, 0, true);
        assert_eq!(second.retired.len(), 1);
        assert_eq!(second.retired[0].checkpoint, cold2);
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);
        assert_eq!(s.free_page_count(), 4);
        assert!(
            s.cache.checkpoint(hot_anchor).is_ok(),
            "hot Anchor leaf must survive eviction of colder unpinned overlapping checkpoints"
        );
        s.free_pages.extend(held);
    }

    #[test]
    fn page_pressure_preserves_reuse_protection_before_recency() {
        use crate::cache::RetentionRole;
        let mut s = super::super::tests::scheduler(2, 16, 2);
        s.share_snapshot_pages(&[8..10, 10..12]).unwrap();
        for snap in 0..2u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
            assert!(s.free_pages.remove(&PageId(snap)));
        }
        // Older reused/protected Anchor (epoch 10) vs newer un-reused Endpoint (epoch 20).
        let protected_anchor = publish_at(
            &mut s,
            &history_fill(1, 64),
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Anchor,
            10,
        );
        s.cache.touch_hit(protected_anchor, 10).unwrap();
        let newer_endpoint = publish_at(
            &mut s,
            &history_fill(2, 64),
            None,
            64,
            vec![PageId(1)],
            SnapshotId(1),
            RetentionRole::Endpoint,
            20,
        );
        let held = std::mem::take(&mut s.free_pages);

        let report = s.evict_for_pressure(2, 0, true);
        assert_eq!(report.retired.len(), 1);
        assert_eq!(
            report.retired[0].checkpoint, newer_endpoint,
            "page-pressure eviction must retire un-reused endpoint before older protected anchor"
        );
        assert!(s.cache.checkpoint(protected_anchor).is_ok());
        s.free_pages.extend(held);
    }

    #[test]
    fn backing_conflict_with_sufficient_free_pages_preserves_hot_leaf_and_reclaims_cold_snapshot() {
        use crate::cache::RetentionRole;
        // s0 & s1 overlap on 8..12 (s1 is pinned). s2 is a hot Anchor leaf on 12..16.
        // s3 is free and aliases 4..8 (all 4 currently free pages).
        let mut s = super::super::tests::scheduler(2, 16, 4);
        s.share_snapshot_pages(&[8..12, 8..12, 12..16, 4..8])
            .unwrap();
        for snap in 0..3u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
            assert!(s.free_pages.remove(&PageId(snap)));
        }
        assert!(s.free_pages.remove(&PageId(3)));
        let hist_cold = history_fill(1, 128);
        let cold_anc = publish_at(
            &mut s,
            &hist_cold,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );
        let pinned_child = publish_at(
            &mut s,
            &hist_cold,
            Some(cold_anc),
            128,
            vec![PageId(1)],
            SnapshotId(1),
            RetentionRole::Endpoint,
            1,
        );
        s.cache.pin(pinned_child).unwrap();
        let hot_leaf = publish_at(
            &mut s,
            &history_fill(2, 128),
            None,
            128,
            vec![PageId(2), PageId(3)],
            SnapshotId(2),
            RetentionRole::Anchor,
            10_000,
        );

        // Four free pages (4..8) >= 2 requested (`need_pages == 0`) and one free snapshot
        // (`s3`), yet `available_snapshot(2)` fails because `s3` aliases all 4 free pages.
        assert_eq!(s.free_page_count(), 4);
        assert_eq!(s.free_snapshot_count(), 1);
        assert!(s.available_snapshot(2).is_none());

        s.ensure_resources(2, 1).unwrap();
        assert!(
            s.cache.checkpoint(cold_anc).is_err(),
            "need_pages == 0 backing conflict should reclaim coldest snapshot in normal order"
        );
        assert!(
            s.cache.checkpoint(hot_leaf).is_ok(),
            "unrelated hot Anchor leaf must not be evicted when free KV pages already suffice"
        );
        assert_eq!(s.free_page_count(), 4);
        assert_eq!(s.available_snapshot(2), Some(SnapshotId(0)));
    }

    #[test]
    fn backing_conflict_with_page_shortfall_skips_pinned_blocked_ancestor() {
        // s0 & s1 overlap on 8..12 (s1 is pinned, blocking page release for s0).
        // s2 uniquely holds 12..16 (evicting s2 frees 4 backing pages).
        // s4 is free and aliases 4..7 (all 3 currently free pages after holding page 7).
        let (mut s, anc_a, anc_b, child_b) =
            two_overlapping_chains(&[8..12, 8..12, 12..16, 0..0, 4..7]);
        // Hold page 7 (outside s4's alias range) so free_pages = 3 < 4 requested (`need_pages == 1 > 0`).
        assert!(s.free_pages.remove(&PageId(7)));
        assert_eq!(s.free_page_count(), 3);
        assert_eq!(s.free_snapshot_count(), 1);
        assert!(s.available_snapshot(4).is_none());

        s.ensure_resources(4, 1).unwrap();
        assert!(
            s.cache.checkpoint(anc_a).is_ok(),
            "pinned-blocked overlapping ancestor must be skipped when need_pages > 0"
        );
        assert!(
            s.cache.checkpoint(anc_b).is_err(),
            "unique-backing ancestor must be compacted to satisfy need_pages > 0"
        );
        assert_eq!(s.free_page_count(), 7);
        assert_eq!(s.available_snapshot(4), Some(SnapshotId(4)));
        assert_eq!(
            s.cache.page_chain(child_b).unwrap(),
            [PageId(2), PageId(3)]
        );
    }

    #[test]
    fn simultaneous_page_and_snapshot_exhaustion_skips_pinned_blocked_ancestor() {
        use crate::cache::RetentionRole;
        // 16 pages, 3 snapshots, all 3 owned (`free_snapshot_count() == 0`):
        // - s0 (older epoch 1 ancestor) and s1 (pinned child) share alias 8..12 so evicting
        //   s0 frees zero pages.
        // - s2 (newer epoch 2 leaf) holds tail PageId(2) and alias 12..14 so evicting s2
        //   supplies both a snapshot row and usable KV pages in a single eviction.
        let mut s = super::super::tests::scheduler(2, 16, 3);
        s.share_snapshot_pages(&[8..12, 8..12, 12..14]).unwrap();
        for snap in 0..3u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
            assert!(s.free_pages.remove(&PageId(snap)));
        }
        let hist_a = history_fill(1, 128);
        let anc_a = publish_at(
            &mut s,
            &hist_a,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );
        let pinned_child = publish_at(
            &mut s,
            &hist_a,
            Some(anc_a),
            128,
            vec![PageId(1)],
            SnapshotId(1),
            RetentionRole::Endpoint,
            1,
        );
        s.cache.pin(pinned_child).unwrap();
        let leaf_b = publish_at(
            &mut s,
            &history_fill(2, 64),
            None,
            64,
            vec![PageId(2)],
            SnapshotId(2),
            RetentionRole::Endpoint,
            2,
        );

        // Leave exactly 3 free pages (4, 5, 6) and 0 free snapshots so ensure_resources(4, 1)
        // hits simultaneous page + snapshot exhaustion (`need_pages == 1`, `need_snapshots == 1`,
        // `free_snapshots == 0`).
        for page in [3u32, 7, 14, 15] {
            assert!(s.free_pages.remove(&PageId(page)));
        }
        assert_eq!(s.free_page_count(), 3);
        assert_eq!(s.free_snapshot_count(), 0);
        assert!(s.available_snapshot(4).is_none());

        s.ensure_resources(4, 1).unwrap();
        assert_eq!(
            s.stats().snapshot_evictions,
            1,
            "single eviction of leaf_b must satisfy both page and snapshot exhaustion"
        );
        assert!(
            s.cache.checkpoint(anc_a).is_ok(),
            "older pinned-blocked ancestor must be skipped when need_pages > 0 even with 0 free snapshots"
        );
        assert!(s.cache.checkpoint(leaf_b).is_err());
        assert_eq!(s.free_snapshot_count(), 1);
        assert_eq!(s.free_page_count(), 6);
        assert_eq!(s.available_snapshot(4), Some(SnapshotId(2)));
    }

    #[test]
    fn page_pressure_reuses_prefix_scratch_and_invalidates_on_parent_unblock() {
        use crate::cache::RetentionRole;
        // 16 pages, 5 snapshots:
        // - s0 (epoch 5): 2-child root (initially non-evictable), aliases 8..10.
        // - s1 (epoch 2): leaf child A of s0, aliases 0..0, tail PageId(1).
        // - s2 (epoch 6): leaf child B of s0 (pinned), aliases 0..0, tail PageId(2).
        // - s3 (epoch 1): older leaf sharing 8..10 with s0, no tail pages.
        // - s4 (epoch 10): newer leaf with tail PageId(4) and unique alias 12..14.
        // While s0 has 2 children, s0 blocks 8..10 so s3 frees 0 pages and s1 (epoch 2) is
        // evicted first. Retiring s1 lowers s0's child_count from 2 -> 1 so s0 becomes newly
        // evictable, unblocking 8..10: the next victim must then be s3 (epoch 1) ahead of s4!
        let mut s = super::super::tests::scheduler(2, 16, 5);
        s.share_snapshot_pages(&[8..10, 0..0, 0..0, 8..10, 12..14])
            .unwrap();
        for snap in 0..5u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
        }
        for page in [0u32, 1, 2, 4] {
            assert!(s.free_pages.remove(&PageId(page)));
        }
        let mut h1 = PrefixHistory::new([9; 32]);
        h1.append(&[1; 64], &[]).unwrap();
        let mut h2 = h1.clone();
        h1.append(&[2; 64], &[]).unwrap();
        h2.append(&[3; 64], &[]).unwrap();
        let root = publish_at(
            &mut s,
            &h1,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            5,
        );
        let child_a = publish_at(
            &mut s,
            &h1,
            Some(root),
            128,
            vec![PageId(1)],
            SnapshotId(1),
            RetentionRole::Endpoint,
            2,
        );
        let child_b = publish_at(
            &mut s,
            &h2,
            Some(root),
            128,
            vec![PageId(2)],
            SnapshotId(2),
            RetentionRole::Endpoint,
            6,
        );
        s.cache.pin(child_b).unwrap();
        let older_shared = publish_at(
            &mut s,
            &history_fill(4, 32),
            None,
            32,
            Vec::new(),
            SnapshotId(3),
            RetentionRole::Endpoint,
            1,
        );
        let newer_leaf = publish_at(
            &mut s,
            &history_fill(5, 64),
            None,
            64,
            vec![PageId(4)],
            SnapshotId(4),
            RetentionRole::Endpoint,
            10,
        );

        let held = std::mem::take(&mut s.free_pages);
        // Prime scratch once and record its backing allocation pointer & capacity.
        let mut prefix_state = None;
        let first = s.evict_for_pressure_cached(4, 0, true, &mut prefix_state);
        assert_eq!(first.retired[0].checkpoint, child_a);
        assert!(
            prefix_state.is_none(),
            "retiring a leaf whose parent drops 2 -> 1 children must invalidate cached prefix"
        );
        let (ptr_after_first, cap_after_first) = {
            let scratch = s.freeable_prefix_scratch.borrow();
            (scratch.as_ptr(), scratch.capacity())
        };
        assert!(cap_after_first >= s.limits.pages as usize + 1);
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);

        // Next eviction must observe s0 is now evictable (8..10 unblocked), so older_shared
        // (epoch 1) is chosen before newer_leaf (epoch 10) while reusing the exact same scratch.
        let second = s.evict_for_pressure_cached(4, 0, true, &mut prefix_state);
        assert_eq!(second.retired[0].checkpoint, older_shared);
        assert_eq!(
            prefix_state,
            Some(true),
            "retiring a root leaf must keep the cached prefix valid for the next victim"
        );
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);

        // Third eviction hits the cached prefix directly and compacts root (epoch 5, freeing
        // 8..10) ahead of newer_leaf (epoch 10), still reusing the exact same scratch buffer.
        let third = s.evict_for_pressure_cached(4, 0, true, &mut prefix_state);
        assert_eq!(third.retired[0].checkpoint, root);
        assert!(s.cache.checkpoint(newer_leaf).is_ok());
        {
            let scratch = s.freeable_prefix_scratch.borrow();
            assert_eq!(
                scratch.as_ptr(),
                ptr_after_first,
                "prefix scratch buffer must be reused in place without heap reallocation"
            );
            assert_eq!(scratch.capacity(), cap_after_first);
        }
        s.free_pages.extend(held);
    }

    fn step_once(s: &mut RequestScheduler, fence: u64, eos: bool) -> ScheduledStep {
        let plan = s.plan().unwrap();
        let step = plan.step.clone();
        s.commit(&plan, Fence(fence)).unwrap();
        complete_step(s, &step, fence, eos);
        step
    }

    fn complete_step(s: &mut RequestScheduler, step: &ScheduledStep, fence: u64, eos: bool) {
        let mut records = vec![CompletionRecord::default(); s.limits.request_capacity()];
        for (row, lane) in step.lanes.iter().enumerate() {
            let kind = step.lane_kind(row);
            let Ok(request) = s.request(lane.request) else {
                continue;
            };
            records[lane.request.slot as usize] = if matches!(
                kind,
                GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision
            ) {
                CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: fence as i64,
                    consumed_tokens: request.consumed_tokens as i64,
                    generated_tokens: request.generated_tokens as i64,
                    token_id: -1,
                    status: 1,
                    ..Default::default()
                }
            } else {
                let emitted = i64::from(!kind.is_prefill());
                CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: fence as i64,
                    consumed_tokens: (lane.start_position + lane.tokens as u64) as i64,
                    generated_tokens: request.generated_tokens as i64 + emitted,
                    token_id: if emitted > 0 { 100 } else { -1 },
                    status: if eos && !kind.is_prefill() { 2 } else { 1 },
                    ..Default::default()
                }
            };
        }
        s.complete(Fence(fence), &records, Default::default()).unwrap();
    }

    #[test]
    fn solo_decoder_reclaims_post_restore_prefix_snapshot_under_pressure_to_reach_full_pool() {
        use crate::cache::RetentionRole;
        // 16 KV pages (1024 tokens), 2 snapshots aliasing 4 pages each (25% of pool).
        // Using 16 pages leaves plenty of headroom below `limits.pages - backing` (12 pages)
        // to verify the pinned prefix checkpoint stays warm until the pool is actually full.
        let mut s = super::super::tests::scheduler(1, 16, 2);
        s.share_snapshot_pages(&[12..16, 8..12]).unwrap();
        s.reserve_snapshot_id(SnapshotId(0));
        assert!(s.free_pages.remove(&PageId(0)));
        assert!(s.free_pages.remove(&PageId(1)));
        let prefix_tokens: Vec<u32> = (0..128).collect();
        let mut h = PrefixHistory::new([9; 32]);
        h.append(&prefix_tokens, &[]).unwrap();
        let cached = publish_at(
            &mut s,
            &h,
            None,
            128,
            vec![PageId(0), PageId(1)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );

        let mut prompt = prefix_tokens;
        prompt.extend(std::iter::repeat_n(42u32, 12));
        let handle = s
            .admit(RequestSpec {
                prompt,
                growable_output: true,
                ..super::super::tests::spec(1, 1200)
            })
            .unwrap();
        assert_eq!(s.request(handle).unwrap().prefix(), Some(cached));
        assert_eq!(s.request(handle).unwrap().phase, RequestPhase::Restore);

        // Step through Restore, Prefill, and Resume into Decode.
        let mut fence = 1u64;
        while s.request(handle).unwrap().phase != RequestPhase::Decode {
            step_once(&mut s, fence, false);
            fence += 1;
        }
        // Record whichever prefix checkpoint the request pins at Decode entry (either the
        // restored checkpoint or a prompt-anchor child published at prompt end).
        let decode_prefix = s.request(handle).unwrap().prefix().unwrap();
        // Below the pool - backing boundary, the pinned prefix checkpoint stays warm.
        while s.request(handle).unwrap().consumed_tokens < 6 * 64 {
            step_once(&mut s, fence, false);
            fence += 1;
        }
        assert!(
            s.cache.checkpoint(decode_prefix).is_ok(),
            "prefix checkpoint must stay warm when free pages have not been exhausted"
        );
        assert_eq!(s.request(handle).unwrap().prefix(), Some(decode_prefix));
        assert!(s.stats().snapshot_backing_pages >= 4);

        // Continue past limits.pages - backing (12 pages) all the way to full limits.pages (16 pages).
        while s.request(handle).unwrap().phase == RequestPhase::Decode {
            step_once(&mut s, fence, false);
            fence += 1;
            assert!(fence < 2000, "solo decoder stalled");
            assert!(
                !s.request(handle).unwrap().preempted(),
                "solo decoder must not self-preempt when its post-Restore prefix snapshot can be detached"
            );
        }
        let req = s.request(handle).unwrap();
        assert_eq!(req.phase, RequestPhase::Finishing);
        assert!(!req.preempted());
        assert_eq!(req.prefix(), None);
        assert_eq!(s.stats().preemptions, 0);
        assert_eq!(s.stats().snapshot_backing_pages, 0);
        assert!(
            req.consumed_tokens + 2 > 16 * 64 - 64,
            "solo decoder should reach full 16-page capacity after detaching backing, got {} tokens",
            req.consumed_tokens
        );
        let prefix_pages: Vec<_> = req.pages().take(2).collect();
        assert_eq!(
            prefix_pages,
            vec![PageId(0), PageId(1)],
            "detaching prefix snapshot must preserve exact ordered KV prefix page IDs"
        );

        s.finish(handle).unwrap();
        let stats = s.stats();
        assert_eq!(
            stats.free_pages + stats.cached_pages + stats.snapshot_backing_pages,
            16
        );
        assert_eq!(stats.free_pages, 16);
        assert_eq!(stats.free_snapshots, 2);
        assert_eq!(s.cache.stats().owned_pages, 0);
        assert_eq!(s.cache.stats().owned_snapshots, 0);
    }

    #[test]
    fn prefix_snapshot_not_released_before_restore_or_in_flight_gpu_fence_completes() {
        use crate::cache::RetentionRole;
        // (a) While R1 is in RequestPhase::Restore (before and during in-flight Restore),
        // pressure from R2 must NOT detach R1's prefix checkpoint.
        let mut s = super::super::tests::scheduler(2, 10, 2);
        s.share_snapshot_pages(&[6..10, 0..0]).unwrap();
        s.reserve_snapshot_id(SnapshotId(0));
        assert!(s.free_pages.remove(&PageId(0)));
        let base: Vec<u32> = (0..64).collect();
        let mut h = PrefixHistory::new([9; 32]);
        h.append(&base, &[]).unwrap();
        let cached = publish_at(
            &mut s,
            &h,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );
        let mut p1 = base.clone();
        p1.extend(std::iter::repeat_n(11u32, 8));
        let r1 = s
            .admit(RequestSpec {
                prompt: p1,
                growable_output: true,
                ..super::super::tests::spec(1, 100)
            })
            .unwrap();
        assert_eq!(s.request(r1).unwrap().phase, RequestPhase::Restore);
        // R1 holds 1 shared + 2 reserved + 4 backing = 7 pages; 3 free.
        // R2 needs 5 pages -> cannot succeed unless R1's pre-Restore snapshot were illegally detached.
        let mut cold = super::super::tests::spec(64 * 4, 1);
        cold.prompt.fill(77);
        assert!(s.admit(cold.clone()).is_err());
        assert!(s.cache.checkpoint(cached).is_ok());
        assert_eq!(s.stats().snapshot_backing_pages, 4);

        // Submit Restore at Fence(1) without completing it yet: still must NOT detach!
        let restore_plan = s.plan().unwrap();
        assert_eq!(restore_plan.kind, GraphKind::Restore);
        s.commit(&restore_plan, Fence(1)).unwrap();
        assert!(s.admit(cold.clone()).is_err());
        assert!(s.cache.checkpoint(cached).is_ok());
        assert_eq!(s.stats().snapshot_backing_pages, 4);

        // Complete Restore at Fence(1): R1 enters Prefill (post-Restore), so R2 can now reclaim
        // the 4 backing pages and admit cleanly.
        complete_step(&mut s, &restore_plan.step, 1, false);
        assert_eq!(s.request(r1).unwrap().phase, RequestPhase::Prefill);
        let r2 = s.admit(cold).unwrap();
        assert!(s.cache.checkpoint(cached).is_err());
        assert_eq!(s.stats().snapshot_backing_pages, 0);
        assert_eq!(s.request(r1).unwrap().prefix(), None);
        s.cancel(r2).unwrap();
        s.cancel(r1).unwrap();
        assert_eq!(s.free_page_count(), 10);
        assert_eq!(s.free_snapshot_count(), 2);

        // (b) Peer cancellation fence safety: R1 (post-Restore) and R2 both pin `cached`.
        // R2 submits Restore at Fence(F2) and cancels while F2 is still in flight (`cached.last_use = F2 > completed`).
        // Detaching `cached` for R1 MUST wait until F2 completes so F2 never reads freed snapshot/KV pages!
        let mut s = super::super::tests::scheduler(2, 10, 1);
        s.share_snapshot_pages(&[6..10]).unwrap();
        s.reserve_snapshot_id(SnapshotId(0));
        assert!(s.free_pages.remove(&PageId(0)));
        let cached = publish_at(
            &mut s,
            &h,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );
        let mut p1 = base.clone();
        p1.extend(std::iter::repeat_n(11u32, 8));
        let r1 = s
            .admit(RequestSpec {
                prompt: p1,
                growable_output: true,
                ..super::super::tests::spec(1, 700)
            })
            .unwrap();
        let mut fence = 1u64;
        while s.request(r1).unwrap().phase != RequestPhase::Decode {
            step_once(&mut s, fence, false);
            fence += 1;
        }
        assert_eq!(s.request(r1).unwrap().prefix(), Some(cached));
        // Admit R2 on the same cached prefix and submit R2's Restore without completing it.
        let mut p2 = base;
        p2.extend(std::iter::repeat_n(22u32, 8));
        let r2 = s
            .admit(RequestSpec {
                prompt: p2,
                growable_output: true,
                ..super::super::tests::spec(1, 64)
            })
            .unwrap();
        assert_eq!(s.request(r2).unwrap().prefix(), Some(cached));
        let r2_restore = s.plan().unwrap();
        assert_eq!(r2_restore.kind, GraphKind::Restore);
        let r2_fence = fence;
        s.commit(&r2_restore, Fence(r2_fence)).unwrap();
        fence += 1;
        // Cancel R2 while its Restore at r2_fence is STILL in flight on GPU!
        // `cached.direct_pins` drops 2 -> 1, while `cached.last_use == r2_fence > completed`.
        s.cancel(r2).unwrap();
        assert!(
            s.ensure_resources(s.free_page_count() + 3, 0).is_err(),
            "pressure must not detach a prefix checkpoint whose last_use exceeds completed and owner last_use"
        );
        assert!(
            s.cache.checkpoint(cached).is_ok(),
            "cached prefix with in-flight cancelled peer Restore must not be detached early"
        );
        assert_eq!(s.stats().snapshot_backing_pages, 4);
        assert!(!s.request(r1).unwrap().preempted());
        // Complete R2's cancelled Restore fence: now `completed >= r2_fence`, so R1 can detach
        // `cached` when pressure hits and decode all the way to 10 pages without preemption.
        s.complete(
            Fence(r2_fence),
            &vec![CompletionRecord::default(); s.limits.request_capacity()],
            Default::default(),
        )
        .unwrap();
        while s.request(r1).unwrap().phase == RequestPhase::Decode {
            step_once(&mut s, fence, false);
            fence += 1;
            assert!(fence < 1000);
            assert!(!s.request(r1).unwrap().preempted());
        }
        assert_eq!(s.stats().preemptions, 0);
        assert_eq!(s.stats().snapshot_backing_pages, 0);
        assert!(s.request(r1).unwrap().consumed_tokens + 2 > 10 * 64 - 64);
        s.finish(r1).unwrap();
        assert_eq!(s.free_page_count(), 10);
        assert_eq!(s.free_snapshot_count(), 1);

        // (c) Pipelined decode fence safety: when R1 itself has an in-flight decode step at F
        // (`cached.last_use == R1.last_use == F > completed`), detaching `cached` must keep
        // `cached.snapshot` in `cache.pending_retirement()` until Fence(F) completes.
        let mut s = super::super::tests::scheduler(1, 10, 1);
        s.share_snapshot_pages(&[6..10]).unwrap();
        s.reserve_snapshot_id(SnapshotId(0));
        assert!(s.free_pages.remove(&PageId(0)));
        let cached = publish_at(
            &mut s,
            &h,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );
        let mut p1: Vec<u32> = (0..64).collect();
        p1.extend(std::iter::repeat_n(11u32, 8));
        let r1 = s
            .admit(RequestSpec {
                prompt: p1,
                growable_output: true,
                ..super::super::tests::spec(1, 700)
            })
            .unwrap();
        let mut fence = 1u64;
        while s.request(r1).unwrap().phase != RequestPhase::Decode {
            step_once(&mut s, fence, false);
            fence += 1;
        }
        assert_eq!(s.request(r1).unwrap().prefix(), Some(cached));
        // Submit one decode step without completing it so `cached.last_use == r1.last_use == fence > completed`.
        let decode_plan = s.plan().unwrap();
        assert_eq!(decode_plan.kind, GraphKind::Decode);
        let inflight_fence = fence;
        s.commit(&decode_plan, Fence(inflight_fence)).unwrap();
        fence += 1;
        assert!(s.detach_prefix_snapshot_for_pressure(false, true).unwrap());
        assert_eq!(s.request(r1).unwrap().prefix(), None);
        assert_eq!(
            s.cache.pending_retirement().len(),
            1,
            "detached snapshot must remain pending retirement while owner decode step is in flight"
        );
        assert_eq!(s.cache.pending_retirement()[0].retire_after, Fence(inflight_fence));
        assert_eq!(
            s.stats().snapshot_backing_pages,
            4,
            "backing pages must stay reserved until the in-flight fence completes"
        );
        complete_step(&mut s, &decode_plan.step, inflight_fence, false);
        assert!(s.cache.pending_retirement().is_empty());
        assert_eq!(
            s.stats().snapshot_backing_pages,
            0,
            "backing pages must be reclaimed once the in-flight fence completes"
        );
        while s.request(r1).unwrap().phase == RequestPhase::Decode {
            step_once(&mut s, fence, false);
            fence += 1;
            assert!(fence < 1000);
            assert!(!s.request(r1).unwrap().preempted());
        }
        assert_eq!(s.stats().preemptions, 0);
        assert!(s.request(r1).unwrap().consumed_tokens + 2 > 10 * 64 - 64);
        s.finish(r1).unwrap();
        assert_eq!(s.free_page_count(), 10);
        assert_eq!(s.free_snapshot_count(), 1);
    }

    #[test]
    fn prefix_snapshot_not_released_while_second_request_export_or_child_pins_it() {
        use crate::cache::RetentionRole;
        let base: Vec<u32> = (0..64).collect();
        let mut h = PrefixHistory::new([9; 32]);
        h.append(&base, &[]).unwrap();

        // (a) Second active request also pinning `cached` (`direct_pins == 2`).
        let mut s = super::super::tests::scheduler(2, 10, 2);
        s.share_snapshot_pages(&[6..10, 0..0]).unwrap();
        s.reserve_snapshot_id(SnapshotId(0));
        assert!(s.free_pages.remove(&PageId(0)));
        let cached = publish_at(
            &mut s,
            &h,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );
        let mut p1 = base.clone();
        p1.extend(std::iter::repeat_n(11u32, 8));
        let mut p2 = base.clone();
        p2.extend(std::iter::repeat_n(22u32, 8));
        let r1 = s
            .admit(RequestSpec {
                prompt: p1,
                growable_output: true,
                ..super::super::tests::spec(1, 200)
            })
            .unwrap();
        let r2 = s
            .admit(RequestSpec {
                prompt: p2,
                growable_output: true,
                ..super::super::tests::spec(1, 200)
            })
            .unwrap();
        let mut fence = 1u64;
        while s.request(r1).unwrap().phase == RequestPhase::Restore
            || s.request(r2).unwrap().phase == RequestPhase::Restore
        {
            step_once(&mut s, fence, false);
            fence += 1;
        }
        assert!(s.ensure_resources(10, 0).is_err());
        assert!(
            s.cache.checkpoint(cached).is_ok(),
            "shared prefix with direct_pins == 2 must not be detached"
        );
        s.cancel(r2).unwrap();
        s.cancel(r1).unwrap();

        // (b) External host-store export pin (`pin_checkpoint`, `direct_pins == 2`).
        let mut s = super::super::tests::scheduler(2, 10, 2);
        s.share_snapshot_pages(&[6..10, 0..0]).unwrap();
        s.reserve_snapshot_id(SnapshotId(0));
        assert!(s.free_pages.remove(&PageId(0)));
        let cached = publish_at(
            &mut s,
            &h,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );
        let mut p1 = base.clone();
        p1.extend(std::iter::repeat_n(11u32, 8));
        let r1 = s
            .admit(RequestSpec {
                prompt: p1,
                growable_output: true,
                ..super::super::tests::spec(1, 200)
            })
            .unwrap();
        step_once(&mut s, 1, false); // Restore completes
        s.pin_checkpoint(cached).unwrap();
        assert!(s.ensure_resources(6, 0).is_err());
        assert!(
            s.cache.checkpoint(cached).is_ok(),
            "export-pinned prefix checkpoint must not be detached"
        );
        s.unpin_checkpoint(cached).unwrap();
        s.ensure_resources(6, 0).unwrap();
        assert!(s.cache.checkpoint(cached).is_err());
        s.cancel(r1).unwrap();
        assert_eq!(s.free_page_count(), 10);

        // (c) Unready child checkpoint (`child_count == 1`).
        let mut s = super::super::tests::scheduler(2, 10, 2);
        s.share_snapshot_pages(&[6..10, 0..0]).unwrap();
        s.reserve_snapshot_id(SnapshotId(0));
        s.reserve_snapshot_id(SnapshotId(1));
        assert!(s.free_pages.remove(&PageId(0)));
        assert!(s.free_pages.remove(&PageId(1)));
        let mut h2 = h.clone();
        h2.append(&vec![33u32; 64], &[]).unwrap();
        let cached = publish_at(
            &mut s,
            &h2,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );
        let unready_child = s
            .cache
            .publish(
                &h2,
                &Publication {
                    parent: Some(cached),
                    consumed_tokens: 128,
                    tail_pages: vec![PageId(1)],
                    snapshot: StateSnapshot {
                        id: SnapshotId(1),
                        consumed_tokens: 128,
                    },
                    ready_after: Fence(5),
                },
            )
            .unwrap()
            .id();
        let mut p1 = base;
        p1.extend(std::iter::repeat_n(11u32, 8));
        let r1 = s
            .admit(RequestSpec {
                prompt: p1,
                growable_output: true,
                ..super::super::tests::spec(1, 200)
            })
            .unwrap();
        step_once(&mut s, 1, false); // Restore completes (completed = 1 < 5)
        assert!(s.ensure_resources(6, 0).is_err());
        assert!(
            s.cache.checkpoint(cached).is_ok(),
            "prefix checkpoint with an unready child must not be detached"
        );
        assert!(s.cache.checkpoint(unready_child).is_ok());
        // Once Fence(5) makes the child ready, pressure evicts the child and then detaches `cached`.
        let update = s.cache.advance_completed(Fence(5)).unwrap();
        s.apply_completion(update);
        s.completed = Fence(5);
        s.ensure_resources(6, 0).unwrap();
        assert!(s.cache.checkpoint(unready_child).is_err());
        assert!(s.cache.checkpoint(cached).is_err());
        s.cancel(r1).unwrap();
        assert_eq!(s.free_page_count(), 10);
        assert_eq!(s.free_snapshot_count(), 2);
    }

    #[test]
    fn detached_prefix_supports_cancel_and_deeper_endpoint_publication() {
        use crate::cache::RetentionRole;
        // 12 pages, 2 snapshots aliasing 3 pages each (9..12 and 6..9).
        // Turn 1 caches C (2 KV pages + 3 backing = 5 pages). Turn 2 decodes until
        // page pressure detaches C, then triggers EOS and publishes a deeper root checkpoint.
        let mut s = super::super::tests::scheduler(1, 12, 2);
        s.share_snapshot_pages(&[9..12, 6..9]).unwrap();
        s.reserve_snapshot_id(SnapshotId(0));
        assert!(s.free_pages.remove(&PageId(0)));
        assert!(s.free_pages.remove(&PageId(1)));
        let prefix_tokens: Vec<u32> = (0..128).collect();
        let mut h = PrefixHistory::new([9; 32]);
        h.append(&prefix_tokens, &[]).unwrap();
        let cached = publish_at(
            &mut s,
            &h,
            None,
            128,
            vec![PageId(0), PageId(1)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );

        let mut prompt = prefix_tokens.clone();
        prompt.extend(std::iter::repeat_n(42u32, 12));
        let r1 = s
            .admit(RequestSpec {
                prompt: prompt.clone(),
                growable_output: true,
                ..super::super::tests::spec(1, 900)
            })
            .unwrap();
        let mut fence = 1u64;
        while s.request(r1).unwrap().phase != RequestPhase::Decode {
            step_once(&mut s, fence, false);
            fence += 1;
        }
        // Decode until C detaches (at 8 pages held + 1 wanted = 9 > 12 - 3, or 9 pages held + 1 > 9).
        while s.request(r1).unwrap().prefix().is_some() {
            step_once(&mut s, fence, false);
            fence += 1;
            assert!(fence < 1000, "prefix never detached under pressure");
        }
        assert!(s.cache.checkpoint(cached).is_err());
        assert_eq!(s.stats().snapshot_backing_pages, 0);

        // Trigger EOS right after detachment while returning unused reservation pages
        // leaves at least 3 free pages for a new endpoint snapshot.
        step_once(&mut s, fence, true);
        fence += 1;
        // If terminal snapshot was allocated, execute Snapshot graph and publish deeper root checkpoint!
        assert_eq!(
            s.request(r1).unwrap().phase,
            RequestPhase::Snapshot,
            "EOS right after detachment should allocate a terminal snapshot using freed reservation pages"
        );
        step_once(&mut s, fence, false);
        fence += 1;
        let new_cp = s
            .finish(r1)
            .unwrap()
            .expect("finishing after detachment and Snapshot must publish deeper root checkpoint");
        let chain = s.cache.page_chain(new_cp).unwrap();
        assert_eq!(
            &chain[..2],
            &[PageId(0), PageId(1)],
            "deeper endpoint checkpoint must retain original detached prefix KV pages"
        );
        assert!(chain.len() >= 6);
        let stats = s.stats();
        assert_eq!(
            stats.free_pages + stats.cached_pages + stats.snapshot_backing_pages,
            12
        );
        // Evict the new checkpoint and confirm zero leak.
        let report = s.evict(EvictionTarget {
            pages: 12,
            snapshots: 2,
        });
        assert_eq!(report.retired.len(), 1);
        let update = s.cache.advance_completed(Fence(fence)).unwrap();
        s.apply_completion(update);
        assert_eq!(s.free_page_count(), 12);
        assert_eq!(s.free_snapshot_count(), 2);
        assert_eq!(s.stats().snapshot_backing_pages, 0);
        assert_eq!(s.cache.stats().owned_pages, 0);
        assert_eq!(s.cache.stats().owned_snapshots, 0);

        // Cancel immediately after detach also leaks zero pages and zero snapshots.
        s.reserve_snapshot_id(SnapshotId(0));
        assert!(s.free_pages.remove(&PageId(0)));
        assert!(s.free_pages.remove(&PageId(1)));
        let _cached2 = publish_at(
            &mut s,
            &h,
            None,
            128,
            vec![PageId(0), PageId(1)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            2,
        );
        let r2 = s
            .admit(RequestSpec {
                prompt,
                growable_output: true,
                ..super::super::tests::spec(1, 900)
            })
            .unwrap();
        while s.request(r2).unwrap().prefix().is_some() {
            step_once(&mut s, fence, false);
            fence += 1;
            assert!(fence < 2000);
        }
        s.cancel(r2).unwrap();
        assert_eq!(s.free_page_count(), 12);
        assert_eq!(s.free_snapshot_count(), 2);
        assert_eq!(s.stats().snapshot_backing_pages, 0);
        assert_eq!(s.cache.stats().owned_pages, 0);
        assert_eq!(s.cache.stats().owned_snapshots, 0);
    }

    #[test]
    fn multi_turn_shared_ancestor_and_overlapping_snapshot_ranges_detach_cleanly() {
        use crate::cache::RetentionRole;
        // 16 pages, 2 overlapping snapshots: s0 = 10..14 (4 pages), s1 = 12..16 (4 pages),
        // union = 10..16 (6 backing pages, overlap on 12..14).
        let mut s = super::super::tests::scheduler(2, 16, 2);
        s.share_snapshot_pages(&[10..14, 12..16]).unwrap();
        s.reserve_snapshot_id(SnapshotId(0));
        s.reserve_snapshot_id(SnapshotId(1));
        assert!(s.free_pages.remove(&PageId(0)));
        assert!(s.free_pages.remove(&PageId(1)));
        let base_128: Vec<u32> = (0..128).collect();
        let mut h = PrefixHistory::new([9; 32]);
        h.append(&base_128, &[]).unwrap();
        let anc_a = publish_at(
            &mut s,
            &h,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );
        let child_b = publish_at(
            &mut s,
            &h,
            Some(anc_a),
            128,
            vec![PageId(1)],
            SnapshotId(1),
            RetentionRole::Endpoint,
            2,
        );
        assert_eq!(s.stats().snapshot_backing_pages, 6);

        // R1 restores from child_b (A -> B); R2 restores from anc_a (A).
        let mut p1 = base_128;
        p1.extend(std::iter::repeat_n(11u32, 8));
        let mut p2: Vec<u32> = (0..64).collect();
        p2.extend(std::iter::repeat_n(22u32, 8));
        let r1 = s
            .admit(RequestSpec {
                prompt: p1,
                growable_output: true,
                ..super::super::tests::spec(1, 500)
            })
            .unwrap();
        let r2 = s
            .admit(RequestSpec {
                prompt: p2,
                growable_output: true,
                ..super::super::tests::spec(1, 500)
            })
            .unwrap();
        let mut fence = 1u64;
        while s.request(r1).unwrap().phase == RequestPhase::Restore
            || s.request(r2).unwrap().phase == RequestPhase::Restore
        {
            step_once(&mut s, fence, false);
            fence += 1;
        }
        let r1_pages_before: Vec<_> = s.request(r1).unwrap().pages().collect();

        // Trigger pressure: child_b (direct_pins == 1, child_count == 0) detaches from R1,
        // reparenting R1 to anc_a (direct_pins == 2, child_count == 0) and freeing non-overlapping
        // pages 14..16 while keeping overlapping pages 12..14 pinned by anc_a's s0.
        let need = s.free_page_count() + 2;
        s.ensure_resources(need, 0).unwrap();
        assert!(s.cache.checkpoint(child_b).is_err());
        assert!(s.cache.checkpoint(anc_a).is_ok());
        assert_eq!(s.request(r1).unwrap().prefix(), Some(anc_a));
        assert_eq!(s.request(r1).unwrap().prefix_snapshot(), Some(SnapshotId(0)));
        assert_eq!(s.request(r1).unwrap().pages().collect::<Vec<_>>(), r1_pages_before);
        assert_eq!(s.stats().snapshot_backing_pages, 4);
        assert_eq!(s.page_snapshot_refs[12], 1);
        assert_eq!(s.page_snapshot_refs[13], 1);
        assert_eq!(s.page_snapshot_refs[14], 0);
        assert_eq!(s.page_snapshot_refs[15], 0);

        // While R2 still pins anc_a (`direct_pins == 2`), anc_a MUST NOT be detached.
        assert!(s.ensure_resources(s.free_page_count() + 1, 0).is_err());
        assert!(s.cache.checkpoint(anc_a).is_ok());

        // Cancel R2 (`anc_a.direct_pins` drops 2 -> 1): now pressure detaches anc_a from R1,
        // freeing the remaining 4 backing pages (10..14)!
        s.cancel(r2).unwrap();
        let need = s.free_page_count() + 4;
        s.ensure_resources(need, 0).unwrap();
        assert!(s.cache.checkpoint(anc_a).is_err());
        assert_eq!(s.request(r1).unwrap().prefix(), None);
        assert_eq!(s.request(r1).unwrap().prefix_snapshot(), None);
        assert_eq!(s.request(r1).unwrap().pages().collect::<Vec<_>>(), r1_pages_before);
        assert_eq!(s.stats().snapshot_backing_pages, 0);

        s.cancel(r1).unwrap();
        assert_eq!(s.free_page_count(), 16);
        assert_eq!(s.free_snapshot_count(), 2);
        assert_eq!(s.stats().snapshot_backing_pages, 0);
        assert_eq!(s.cache.stats().owned_pages, 0);
        assert_eq!(s.cache.stats().owned_snapshots, 0);
    }
}
