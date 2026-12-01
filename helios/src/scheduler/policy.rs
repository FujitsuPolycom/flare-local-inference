/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Expected useful value per time over prepared physical execution shapes.

use super::{
    utility::{LaneValue, ServicePrice, ValueRate, best_cohort, best_two_stage_cohort},
    *,
};

#[derive(Clone, Copy, Debug)]
pub struct PolicyConfig {
    pub output_token_value: f64,
    pub token_fairness: f64,
    pub delivery_fairness: f64,
    pub decode_age_price: f64,
    pub terminal_value: f64,
    pub terminal_age_price: f64,
    pub adaptation_ms: f64,
    pub estimate_ttl_ns: u64,
    pub adaptive_verification_alpha: f64,
    pub checkpoint_extra_work_fraction: f64,
    pub coalescing_horizon_tokens: f64,
    pub decode_rate_floor_tok_s: f64,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            output_token_value: 64.0,
            token_fairness: 16.0,
            delivery_fairness: 4.0,
            decode_age_price: 0.1,
            terminal_value: 256.0,
            terminal_age_price: 1.0,
            adaptation_ms: 100.0,
            estimate_ttl_ns: 30_000_000_000,
            checkpoint_extra_work_fraction: 0.05,
            adaptive_verification_alpha: 1.0,
            coalescing_horizon_tokens: 64.0,
            decode_rate_floor_tok_s: 20.0,
        }
    }
}

impl PolicyConfig {
    /// Prefer token throughput with token-service fairness, without pricing
    /// the frequency of output bursts or their age separately.
    pub fn throughput() -> Self {
        Self {
            delivery_fairness: 0.0,
            decode_age_price: 0.0,
            decode_rate_floor_tok_s: 0.0,
            ..Self::default()
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RequestAccounting {
    pub arrival_ns: u64,
    pub last_progress_ns: u64,
    pub last_output_ns: Option<u64>,
    pub terminal_since_ns: Option<u64>,
    pub last_output_fence: Option<Fence>,
    pub published_deliveries: u64,
    pub committed_prefill_tokens: u64,
    pub committed_output_tokens: u64,
    pub(super) pending_publication_fence: Option<Fence>,
    pub(super) service: service::ServiceAccounting,
}

impl RequestAccounting {
    pub(super) fn credit(&mut self, prefill: u64, output: u32, now: u64) {
        self.committed_prefill_tokens += prefill;
        self.committed_output_tokens += u64::from(output);
        if prefill != 0 || output != 0 {
            self.last_progress_ns = now;
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Candidate {
    pub draft_tokens: usize,
    pub kind: GraphKind,
    pub mask: u64,
    pub batch: usize,
    pub capacity: usize,
    pub packed_token_capacity: usize,
    pub prefill_capacity: usize,
    pub prefill_slot: Option<usize>,
    pub work: usize,
    pub duration_ns: u64,
    pub rate: ValueRate,
    pub feedback: bool,
    pub host_lengths: Option<[usize; REQUEST_LANES]>,
}

impl Candidate {
    pub(super) fn cost_key(self) -> cost::Key {
        cost::Key { drafts: self.draft_tokens,
            kind: self.kind,
            batch: self.batch,
            tokens: self.capacity,
            prefill: self.prefill_capacity,
            packed: self.packed_token_capacity,
        }
    }
}

const MAX_COALESCING_BUCKETS: usize = 32;
const MAX_DP_STEPS: usize = 512;

#[derive(Clone, Copy, Debug, Default)]
struct ResolvedPrefillEntry {
    capacity: usize,
    in_terminal: bool,
    prefill: Option<cost::PrefillPredictor>,
    terminal: Option<cost::PrefillPredictor>,
}

/// Snapshot of measured prefill predictors resolved once per planning scope.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ResolvedPrefillCatalog {
    pure: [ResolvedPrefillEntry; MAX_COALESCING_BUCKETS],
    pure_len: usize,
    mixed: [(usize, f64); MAX_COALESCING_BUCKETS],
    mixed_len: usize,
}

impl ResolvedPrefillCatalog {
    fn max_prefill_ms(&self) -> f64 {
        let mut max_ms = 0.0f64;
        for entry in &self.pure[..self.pure_len] {
            for pred in [entry.prefill, entry.terminal].into_iter().flatten() {
                let aff = pred.full_chunk_affine();
                let intercept_ms = aff.intercept_ns.max(0.0) / 1e6;
                let ms = if intercept_ms > 0.0 {
                    intercept_ms
                } else {
                    let slope_ms = aff.slope_per_pos_ns.max(0.0) / 1e6;
                    if slope_ms > 0.0 {
                        slope_ms * entry.capacity as f64
                    } else {
                        0.0
                    }
                };
                if ms.is_finite() && ms > max_ms {
                    max_ms = ms;
                }
            }
        }
        if max_ms == 0.0 {
            for &(_, ms) in &self.mixed[..self.mixed_len] {
                if ms.is_finite() && ms > max_ms {
                    max_ms = ms;
                }
            }
        }
        max_ms
    }

    /// Returns true if any relevant measured predictor in the catalog has a
    /// positive context-position slope, independent of any specific `ref_pos`.
    fn has_context_scaling(&self, requires_terminal: bool) -> bool {
        for entry in &self.pure[..self.pure_len] {
            if let Some(pred) = entry.prefill {
                let slope_ms = pred.full_chunk_affine().slope_per_pos_ns.max(0.0) / 1e6;
                if slope_ms.is_finite() && slope_ms > 0.0 {
                    return true;
                }
            }
            if requires_terminal
                && entry.in_terminal
                && let Some(pred) = entry.terminal
            {
                let slope_ms = pred.full_chunk_affine().slope_per_pos_ns.max(0.0) / 1e6;
                if slope_ms.is_finite() && slope_ms > 0.0 {
                    return true;
                }
            }
        }
        false
    }
}

/// Hardware-self-calibrating cohort QoS state active only under mixed
/// decode + prefill load when `decode_rate_floor_tok_s > 0`.
#[derive(Clone, Copy, Debug)]
pub(super) struct CohortQosState {
    #[cfg(test)]
    pub r_floor_tok_ms: f64,
    pub r_solo_tok_ms: f64,
    pub floor_budget_ms: f64,
    pub guard_budget_ms: f64,
    pub phi_cohort: f64,
}

#[inline]
fn log_add_exp(a: f64, b: f64) -> f64 {
    match (a.is_finite(), b.is_finite()) {
        (true, true) => {
            let m = a.max(b);
            m + ((a - m).exp() + (b - m).exp()).ln()
        }
        (true, false) => a,
        (false, true) => b,
        (false, false) => f64::NEG_INFINITY,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum CachedModelState {
    #[default]
    Unpopulated,
    /// Non-context-scaled model and remainder DP table cached for this planning scope.
    Ready,
    /// Catalog has no measurable prefill model for the cached `(requires_terminal, allow_mixed)`.
    None,
    /// Catalog has context-scaled predictors and must be evaluated per request `ref_pos`.
    ContextScaled,
}

/// Planning-scope cache for the resolved prefill catalog and (when predictors
/// are not context-scaled) the built `PrefillTimeModel` and its remainder DP
/// table. Boxed once at `RequestScheduler` construction so the scheduler stays
/// compact while avoiding per-`select_plan` heap allocation or DP rebuilds.
#[derive(Clone, Copy, Debug)]
pub(super) struct CoalescingScopeCache {
    active: bool,
    catalog_valid: bool,
    model_state: CachedModelState,
    model_requires_terminal: bool,
    model_allow_mixed: bool,
    catalog: ResolvedPrefillCatalog,
    model: PrefillTimeModel,
    step: usize,
    limit: usize,
    dp: [f64; MAX_DP_STEPS + 1],
}

impl Default for CoalescingScopeCache {
    fn default() -> Self {
        Self {
            active: false,
            catalog_valid: false,
            model_state: CachedModelState::Unpopulated,
            model_requires_terminal: false,
            model_allow_mixed: false,
            catalog: ResolvedPrefillCatalog::default(),
            model: PrefillTimeModel::default(),
            step: 1,
            limit: 0,
            dp: [0.0; MAX_DP_STEPS + 1],
        }
    }
}

impl CoalescingScopeCache {
    pub(super) fn enter(&mut self) {
        self.active = true;
        self.catalog_valid = false;
        self.model_state = CachedModelState::Unpopulated;
    }

    pub(super) fn exit(&mut self) {
        self.active = false;
        self.catalog_valid = false;
        self.model_state = CachedModelState::Unpopulated;
    }
}

fn usize_gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Stack-allocated monotone minimal-time curve for prefill coalescing at a
/// request's fixed reference context (`admission_reused_tokens`).
///
/// Full chunks of the highest-throughput non-terminal bucket (`chunk_cap`) sum
/// analytically in `O(1)` via `FullChunkAffine`; sub-chunk remainders `< chunk_cap`
/// are solved at `ref_pos + full_chunks * chunk_cap` by a bounded, strictly
/// monotone 1D DP (`MAX_DP_STEPS = 512`, exact whenever `chunk_cap / gcd <= 512`
/// and conservatively quantized downward with exact single-launch remainder
/// pricing on coarser grids). When the core declares `TerminalPrefill` graphs,
/// the potential composes non-terminal prefix work with one final terminal chunk
/// so `T_min` stays phase-invariant across the entire request lifetime.
#[derive(Clone, Copy, Debug, Default)]
struct PrefillTimeModel {
    buckets: [(usize, f64, f64); MAX_COALESCING_BUCKETS],
    len: usize,
    gcd: usize,
    chunk_cap: usize,
    chunk_intercept_ms: f64,
    chunk_slope_per_pos_ms: f64,
    has_context_scaling: bool,
    terminal_context_scaling: bool,
    terminal_buckets: [(usize, f64, f64); MAX_COALESCING_BUCKETS],
    terminal_len: usize,
    requires_terminal: bool,
    ref_pos: u64,
}

impl PrefillTimeModel {
    fn from_catalog(
        catalog: &ResolvedPrefillCatalog,
        ref_pos: u64,
        requires_terminal: bool,
        allow_mixed: bool,
    ) -> Option<Self> {
        let mut raw = [(0usize, 0.0f64, 0.0f64, 0.0f64); MAX_COALESCING_BUCKETS];
        let mut raw_len = 0usize;
        let mut has_context_scaling = false;
        let mut terminal_context_scaling = false;
        let mut terminal_buckets = [(0usize, 0.0f64, 0.0f64); MAX_COALESCING_BUCKETS];
        let mut terminal_len = 0usize;

        for entry in &catalog.pure[..catalog.pure_len] {
            if let Some(pred) = entry.prefill {
                let aff = pred.full_chunk_affine();
                let intercept_ms = aff.intercept_ns / 1e6;
                let slope_ms = aff.slope_per_pos_ns.max(0.0) / 1e6;
                has_context_scaling |= slope_ms.is_finite() && slope_ms > 0.0;
                let full_ms = intercept_ms + slope_ms * ref_pos as f64;
                if full_ms.is_finite() && full_ms > 0.0 && raw_len < MAX_COALESCING_BUCKETS {
                    raw[raw_len] = (entry.capacity, full_ms, intercept_ms, slope_ms);
                    raw_len += 1;
                }
            }
            if requires_terminal
                && entry.in_terminal
                && let Some(pred) = entry.terminal
            {
                let aff = pred.full_chunk_affine();
                let intercept_ms = aff.intercept_ns / 1e6;
                let slope_ms = aff.slope_per_pos_ns.max(0.0) / 1e6;
                terminal_context_scaling |= slope_ms.is_finite() && slope_ms > 0.0;
                let full_ms = intercept_ms + slope_ms * ref_pos as f64;
                if full_ms.is_finite() && full_ms > 0.0 && terminal_len < MAX_COALESCING_BUCKETS {
                    terminal_buckets[terminal_len] = (entry.capacity, intercept_ms, slope_ms);
                    terminal_len += 1;
                }
            }
        }
        if requires_terminal && terminal_len == 0 {
            return None;
        }
        // Include unscaled Mixed shapes only when no TerminalPrefill requirement and no
        // context-scaled prefill predictor are active (so constant Mixed durations cannot
        // undercut context-scaled Prefill at deep context or shift across deferred_prefill).
        if !requires_terminal && allow_mixed && !has_context_scaling {
            for &(cap, ms) in &catalog.mixed[..catalog.mixed_len] {
                if !ms.is_finite() || ms <= 0.0 {
                    continue;
                }
                if let Some(slot) = raw[..raw_len].iter_mut().find(|r| r.0 == cap) {
                    if ms < slot.1 {
                        *slot = (cap, ms, ms, 0.0);
                    }
                } else if raw_len < MAX_COALESCING_BUCKETS {
                    raw[raw_len] = (cap, ms, ms, 0.0);
                    raw_len += 1;
                }
            }
            raw[..raw_len].sort_unstable_by_key(|r| r.0);
        }
        if raw_len == 0 && !requires_terminal {
            return None;
        }

        let mut buckets = [(0usize, 0.0f64, 0.0f64); MAX_COALESCING_BUCKETS];
        let mut len = 0usize;
        let mut gcd = 1usize;
        let mut chunk_cap = 0usize;
        let mut chunk_intercept_ms = 0.0f64;
        let mut chunk_slope_per_pos_ms = 0.0f64;

        if raw_len > 0 {
            let mut pruned = [(0usize, 0.0f64, 0.0f64, 0.0f64); MAX_COALESCING_BUCKETS];
            let mut pruned_len = 0usize;
            if has_context_scaling {
                pruned[..raw_len].copy_from_slice(&raw[..raw_len]);
                pruned_len = raw_len;
            } else {
                // Drop strictly dominated smaller buckets whose duration is >= a larger bucket.
                let mut min_larger_ms = f64::INFINITY;
                for i in (0..raw_len).rev() {
                    if raw[i].1 < min_larger_ms {
                        pruned[pruned_len] = raw[i];
                        pruned_len += 1;
                        min_larger_ms = raw[i].1;
                    }
                }
                pruned[..pruned_len].reverse();
            }
            let mut best_idx = 0usize;
            let mut best_rate = pruned[0].0 as f64 / pruned[0].1;
            for i in 1..pruned_len {
                let rate = pruned[i].0 as f64 / pruned[i].1;
                if rate > best_rate || (rate == best_rate && pruned[i].0 > pruned[best_idx].0) {
                    best_idx = i;
                    best_rate = rate;
                }
            }
            len = best_idx + 1;
            let mut step_gcd = 0usize;
            for i in 0..len {
                let (cap, _, intercept_ms, slope_ms) = pruned[i];
                buckets[i] = (cap, intercept_ms, slope_ms);
                step_gcd = usize_gcd(step_gcd, cap);
            }
            gcd = step_gcd.max(1);
            let (c_cap, _, c_intercept, c_slope) = pruned[best_idx];
            chunk_cap = c_cap;
            chunk_intercept_ms = c_intercept;
            chunk_slope_per_pos_ms = c_slope;
        }

        Some(Self {
            buckets,
            len,
            gcd,
            chunk_cap,
            chunk_intercept_ms,
            chunk_slope_per_pos_ms,
            has_context_scaling,
            terminal_context_scaling,
            terminal_buckets,
            terminal_len,
            requires_terminal,
            ref_pos,
        })
    }

    fn is_context_scaled(&self) -> bool {
        self.has_context_scaling || self.terminal_context_scaling
    }

    fn dp_grid(&self) -> (usize, usize) {
        let c_best = self.chunk_cap;
        let step = if c_best / self.gcd <= MAX_DP_STEPS {
            self.gcd
        } else {
            c_best.div_ceil(MAX_DP_STEPS)
        };
        let limit = c_best.div_ceil(step).min(MAX_DP_STEPS);
        (step, limit)
    }

    fn fill_remainder_dp(&self, rem_pos: u64, step: usize, limit: usize, dp: &mut [f64]) {
        dp[0] = 0.0;
        dp[1..=limit].fill(f64::INFINITY);
        for &(cap, intercept_ms, slope_ms) in &self.buckets[..self.len] {
            let ms = intercept_ms + slope_ms * rem_pos as f64;
            if !ms.is_finite() || ms <= 0.0 {
                continue;
            }
            // Feasible conservative downward quantization: every DP transition
            // covers at least `w * step` tokens without crediting phantom tokens,
            // guaranteeing `(w * step) / cost <= cap / ms <= chunk_cap / chunk_ms`
            // and `dp[limit] == chunk_ms` on coarse grids (`step > gcd`).
            let (w, cost) = if cap >= self.chunk_cap {
                (limit, ms)
            } else if cap >= step {
                ((cap / step).min(limit), ms)
            } else {
                (1, step.div_ceil(cap) as f64 * ms)
            };
            for s in 0..limit {
                let base = dp[s];
                if base.is_finite() {
                    let next = (s + w).min(limit);
                    let cand = base + cost;
                    if cand < dp[next] {
                        dp[next] = cand;
                    }
                }
            }
        }
        for s in (0..limit).rev() {
            if dp[s + 1] < dp[s] {
                dp[s] = dp[s + 1];
            }
        }
    }

    fn single_launch_ms(&self, rem: usize, rem_pos: u64) -> f64 {
        let mut best = f64::INFINITY;
        for &(cap, intercept_ms, slope_ms) in &self.buckets[..self.len] {
            if cap >= rem {
                let ms = intercept_ms + slope_ms * rem_pos as f64;
                if ms.is_finite() && ms > 0.0 && ms < best {
                    best = ms;
                }
            }
        }
        best
    }

    fn remainder_from_dp(
        &self,
        rem: usize,
        rem_pos: u64,
        step: usize,
        limit: usize,
        dp: &[f64],
    ) -> f64 {
        let idx = rem.div_ceil(step).min(limit);
        let ms = dp[idx];
        // On coarse grids (`step > gcd`), allow exact single-launch pricing for
        // remainders `rem <= cap` (including `rem <= cap < step`). Both `dp[idx]`
        // and `single_launch_ms(rem)` are monotone non-decreasing in `rem`.
        if step > self.gcd {
            ms.min(self.single_launch_ms(rem, rem_pos))
        } else {
            ms
        }
    }

    fn min_remainder_ms(&self, rem: usize, rem_pos: u64) -> f64 {
        let (step, limit) = self.dp_grid();
        if limit <= 64 {
            let mut dp = [0.0f64; 65];
            self.fill_remainder_dp(rem_pos, step, limit, &mut dp);
            self.remainder_from_dp(rem, rem_pos, step, limit, &dp)
        } else {
            let mut dp = [0.0f64; MAX_DP_STEPS + 1];
            self.fill_remainder_dp(rem_pos, step, limit, &mut dp);
            self.remainder_from_dp(rem, rem_pos, step, limit, &dp)
        }
    }

    fn non_terminal_min_time_ms(
        &self,
        tokens: usize,
        fixed_dp: Option<(&[f64], usize, usize)>,
        dp_cache: Option<(&mut Option<u64>, &mut [f64; MAX_DP_STEPS + 1])>,
    ) -> Option<f64> {
        if tokens == 0 {
            return Some(0.0);
        }
        if self.len == 0 || self.chunk_cap == 0 {
            return None;
        }
        let full_chunks = tokens / self.chunk_cap;
        let rem = tokens % self.chunk_cap;
        let full_ms = if full_chunks == 0 {
            0.0
        } else {
            let m = full_chunks as f64;
            m * self.chunk_intercept_ms
                + self.chunk_slope_per_pos_ms
                    * (m * self.ref_pos as f64 + self.chunk_cap as f64 * (m * (m - 1.0) * 0.5))
        };
        let rem_ms = if rem == 0 {
            0.0
        } else {
            let rem_pos = if self.has_context_scaling {
                self.ref_pos
                    .saturating_add((full_chunks as u64).saturating_mul(self.chunk_cap as u64))
            } else {
                self.ref_pos
            };
            if let Some((dp, step, limit)) = fixed_dp {
                self.remainder_from_dp(rem, rem_pos, step, limit, dp)
            } else if let Some((cached_pos, dp)) = dp_cache {
                let (step, limit) = self.dp_grid();
                if *cached_pos != Some(rem_pos) {
                    self.fill_remainder_dp(rem_pos, step, limit, dp);
                    *cached_pos = Some(rem_pos);
                }
                self.remainder_from_dp(rem, rem_pos, step, limit, dp)
            } else {
                self.min_remainder_ms(rem, rem_pos)
            }
        };
        let total = full_ms + rem_ms;
        (total.is_finite() && total > 0.0).then_some(total)
    }

    #[cfg(test)]
    fn min_time_ms(&self, tokens: usize) -> Option<f64> {
        self.min_time_ms_with_dp(tokens, None)
    }

    fn min_terminal_time_ms(
        &self,
        tokens: usize,
        mut prefix_cost: impl FnMut(usize) -> Option<f64>,
    ) -> Option<f64> {
        let mut best = f64::INFINITY;
        for &(t_cap, t_intercept, t_slope) in &self.terminal_buckets[..self.terminal_len] {
            let prefix = tokens.saturating_sub(t_cap);
            let prefix_ms = if prefix == 0 {
                0.0
            } else if let Some(ms) = prefix_cost(prefix) {
                ms
            } else {
                continue;
            };
            let term_pos = self.ref_pos.saturating_add(prefix as u64);
            let term_ms = t_intercept + t_slope * term_pos as f64;
            let total = prefix_ms + term_ms;
            if total.is_finite() && total > 0.0 && total < best {
                best = total;
            }
        }
        (best.is_finite() && best > 0.0).then_some(best)
    }

    fn min_time_ms_with_dp(
        &self,
        tokens: usize,
        fixed_dp: Option<(&[f64], usize, usize)>,
    ) -> Option<f64> {
        if tokens == 0 {
            return Some(0.0);
        }
        if !self.requires_terminal {
            return self.non_terminal_min_time_ms(tokens, fixed_dp, None);
        }
        if fixed_dp.is_some() {
            return self.min_terminal_time_ms(tokens, |prefix| {
                self.non_terminal_min_time_ms(prefix, fixed_dp, None)
            });
        }
        let mut cached_pos = None;
        let mut dp_buf = [0.0f64; MAX_DP_STEPS + 1];
        self.min_terminal_time_ms(tokens, |prefix| {
            self.non_terminal_min_time_ms(prefix, None, Some((&mut cached_pos, &mut dp_buf)))
        })
    }
}

#[cfg(test)]
pub(super) fn test_min_prefill_time_ms(buckets: &[(usize, u64)], tokens: usize) -> Option<f64> {
    let mut pure = [ResolvedPrefillEntry::default(); MAX_COALESCING_BUCKETS];
    let mut pure_len = 0usize;
    for &(cap, nanos) in buckets.iter().take(MAX_COALESCING_BUCKETS) {
        pure[pure_len] = ResolvedPrefillEntry {
            capacity: cap,
            in_terminal: false,
            prefill: Some(cost::PrefillPredictor::constant(cap, nanos)),
            terminal: None,
        };
        pure_len += 1;
    }
    let catalog = ResolvedPrefillCatalog {
        pure,
        pure_len,
        mixed: [(0, 0.0); MAX_COALESCING_BUCKETS],
        mixed_len: 0,
    };
    PrefillTimeModel::from_catalog(&catalog, 0, false, false)?.min_time_ms(tokens)
}

impl RequestScheduler {
    #[cfg(test)]
    pub(super) fn dominates_padding(&self, smaller: Candidate, larger: Candidate) -> bool {
        self.dominates_padding_with(&smaller, &larger,
            || self.candidate_round_lengths(&smaller), || self.candidate_round_lengths(&larger))
    }

    fn candidate_round_lengths(&self, candidate: &Candidate) -> [usize; REQUEST_LANES] {
        candidate.host_lengths.unwrap_or_else(||
            self.round_lengths(candidate.mask, candidate.batch, candidate.draft_tokens,
                candidate.capacity, candidate.packed_token_capacity))
    }

    fn dominates_padding_with(&self, smaller: &Candidate, larger: &Candidate,
        short: impl FnOnce() -> [usize; REQUEST_LANES], long: impl FnOnce() -> [usize; REQUEST_LANES]) -> bool {
        let rows = |candidate: &Candidate| {
            if candidate.packed_token_capacity != 0 {
                candidate.packed_token_capacity
            } else if candidate.kind == GraphKind::Mixed {
                candidate.prefill_capacity + (candidate.batch - 1) * candidate.capacity
            } else {
                candidate.batch * candidate.capacity
            }
        };
        let physical = |candidate: &Candidate| [candidate.batch, candidate.capacity,
            candidate.prefill_capacity, rows(candidate), candidate.draft_tokens];
        let left = physical(smaller);
        let right = physical(larger);
        if smaller.kind != larger.kind || smaller.mask != larger.mask
            || smaller.prefill_slot != larger.prefill_slot
            || left == right || left.iter().zip(right).any(|(a, b)| *a > b) {
            return false;
        }
        if smaller.kind == GraphKind::Speculative {
            let short = short();
            let long = long();
            let gpu = self.gpu_prefix_allocation(smaller.batch, smaller.draft_tokens, smaller.capacity,
                smaller.packed_token_capacity);
            if gpu && smaller.packed_token_capacity != larger.packed_token_capacity
                && short.iter().sum::<usize>() > smaller.packed_token_capacity { return false; }
            return short == long;
        }
        if smaller.kind.is_prefill() {
            return smaller.work == larger.work;
        }
        if smaller.capacity == larger.capacity && smaller.prefill_capacity == larger.prefill_capacity {
            return true;
        }
        bits(smaller.mask).all(|slot| {
            let request = self.slots[slot].request.as_ref().unwrap();
            if smaller.prefill_slot == Some(slot) {
                self.prefill_work(request, smaller.prefill_capacity)
                    == self.prefill_work(request, larger.prefill_capacity)
            } else {
                let kind = if smaller.kind == GraphKind::Mixed {
                    if self.speculative_widths.is_empty() { GraphKind::Decode } else { GraphKind::Speculative }
                } else { smaller.kind };
                self.lane_tokens(request, kind, smaller.capacity)
                    == self.lane_tokens(request, kind, larger.capacity)
            }
        })
    }

    pub(super) fn prune_padding(&self, candidates: &mut [Candidate]) -> usize {
        // Only candidates with the same kind, cohort, and prefill row can dominate one
        // another. Domination does not depend on candidate order, and each candidate's
        // round lengths are estimated at most once.
        let dominated = {
            let candidates = &*candidates;
            let group = |index: &usize| {
                let candidate = &candidates[*index];
                (candidate.kind as u8, candidate.mask, candidate.prefill_slot)
            };
            let mut order: Vec<_> = (0..candidates.len()).collect();
            order.sort_unstable_by_key(group);
            let lengths: Vec<std::cell::OnceCell<[usize; REQUEST_LANES]>> =
                candidates.iter().map(|_| Default::default()).collect();
            let length = |index: usize| *lengths[index].get_or_init(|| self.candidate_round_lengths(&candidates[index]));
            let mut dominated = vec![false; candidates.len()];
            for peers in order.chunk_by(|a, b| group(a) == group(b)) {
                for &index in peers {
                    dominated[index] = peers.iter().any(|&other| self.dominates_padding_with(
                        &candidates[other], &candidates[index], || length(other), || length(index)));
                }
            }
            dominated
        };
        let mut retained = 0;
        for (index, dominated) in dominated.into_iter().enumerate() {
            if !dominated {
                candidates.swap(index, retained);
                retained += 1;
            }
        }
        // Keep dominated candidates in the tail for funded cost-refresh probes.
        retained
    }

    pub fn configure_policy(&mut self, policy: PolicyConfig) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("scheduling policy must be configured before admission".into());
        }
        if !policy.checkpoint_extra_work_fraction.is_finite()
            || !(0.0..=1.0).contains(&policy.checkpoint_extra_work_fraction) {
            return Err("checkpoint extra work fraction must be finite and within 0..=1".into());
        }
        if !policy.adaptive_verification_alpha.is_finite() || policy.adaptive_verification_alpha <= 0.0 {
            return Err("adaptive verification alpha must be finite and greater than zero".into());
        }
        if !policy.output_token_value.is_finite()
            || policy.output_token_value <= 0.0
            || !policy.adaptation_ms.is_finite()
            || policy.adaptation_ms <= 0.0
            || policy.estimate_ttl_ns == 0
            || [
                policy.token_fairness,
                policy.delivery_fairness,
                policy.decode_age_price,
                policy.terminal_value,
                policy.terminal_age_price,
                policy.coalescing_horizon_tokens,
                policy.decode_rate_floor_tok_s,
            ]
            .into_iter()
            .any(|v| !v.is_finite() || v < 0.0)
        {
            return Err("invalid scheduler utility coefficients or estimation intervals".into());
        }
        self.policy = policy;
        self.costs.advance_to(self.now_ns, policy.estimate_ttl_ns);
        Ok(())
    }

    pub fn advance_to(&mut self, now_ns: u64) -> Result<()> {
        if now_ns < self.now_ns {
            return Err("scheduler clock must be monotonic".into());
        }
        self.now_ns = now_ns;
        self.costs.advance_to(now_ns, self.policy.estimate_ttl_ns);
        Ok(())
    }

    pub fn set_arrival(&mut self, handle: RequestHandle, arrival_ns: u64) -> Result<()> {
        let request = self.request(handle)?;
        if arrival_ns > self.now_ns || request.last_use != Fence(0) {
            return Err("arrival must precede admission and be assigned before dispatch".into());
        }
        let request = self.slots[handle.slot as usize].request.as_mut().unwrap();
        request.accounting.arrival_ns = arrival_ns;
        request.accounting.last_progress_ns = arrival_ns;
        Ok(())
    }

    pub fn published_output(&mut self, handle: RequestHandle, fence: Fence) -> Result<()> {
        if fence != self.completed {
            return Err("output publication must be reported before the next completion".into());
        }
        if self.request(handle)?.accounting.pending_publication_fence != Some(fence) {
            return Err(
                "output publication must name the request's latest output completion".into(),
            );
        }
        let accounting = &mut self.slots[handle.slot as usize]
            .request
            .as_mut()
            .unwrap()
            .accounting;
        if accounting.last_output_fence != Some(fence) {
            accounting.published_deliveries += 1;
            accounting.last_output_fence = Some(fence);
            accounting.service.publish(fence, self.policy.adaptation_ms);
        }
        accounting.last_output_ns = Some(self.now_ns);
        Ok(())
    }

    pub(super) fn accounting(&self) -> RequestAccounting {
        RequestAccounting {
            arrival_ns: self.now_ns,
            last_progress_ns: self.now_ns,
            ..Default::default()
        }
    }
    pub(super) fn request_kind(&self, request: &LiveRequest) -> Option<GraphKind> {
        Some(match request.phase {
            RequestPhase::Initialize => GraphKind::Init,
            RequestPhase::Restore => GraphKind::Restore,
            RequestPhase::Vision => GraphKind::Vision,
            RequestPhase::Prefill => request.prefill_kind(),
            RequestPhase::Resume => GraphKind::Resume,
            RequestPhase::Decode if self.speculative_widths.is_empty() => GraphKind::Decode,
            RequestPhase::Decode => GraphKind::Speculative,
            RequestPhase::Snapshot => GraphKind::Snapshot,
            _ => return None,
        })
    }

    pub(super) fn eligible(&self, request: &LiveRequest) -> bool {
        if request.window_snapshot_ready
            || self.request_kind(request).is_none()
            || (request.phase == RequestPhase::Vision && !request.conditioned_inputs_ready)
        {
            return false;
        }
        if request.pending > 0
            && !((request.phase == RequestPhase::Decode
                || (request.phase == RequestPhase::Prefill
                    && !request.prompt_logprobs
                    && request.checkpoint_capture.is_none()
                    && request.scheduled_consumed < request.prefill_limit() as u64
                    && request.scheduled_consumed < request.prompt_tokens as u64))
                && request.pending < 2
                && !request.grammar_constrained)
        {
            return false;
        }
        if request.phase == RequestPhase::Decode {
            request.scheduled_consumed < self.limits.max_sequence_tokens as u64
                && request.generated_tokens as usize + self.pending_ceiling(request)
                    < request.max_new_tokens as usize
                && self.fits_next_rounds(request)
        } else {
            true
        }
    }

    fn prefill_catalog(&self, kind: GraphKind) -> &[usize] {
        match kind {
            GraphKind::ScoredPrefill => &self.scored_prefill_catalog,
            GraphKind::TerminalPrefill => &self.terminal_prefill_catalog,
            _ => &self.prefill_catalog,
        }
    }

    fn effective_prefill_catalog(
        &self,
        request: &LiveRequest,
        kind: GraphKind,
        cut: Option<usize>,
    ) -> &[usize] {
        if kind == GraphKind::ScoredPrefill {
            &self.scored_prefill_catalog
        } else if self.prefill_requires_terminal_completion(request, cut) {
            &self.terminal_prefill_catalog
        } else {
            &self.prefill_catalog
        }
    }

    pub(super) fn prefill_work(&self, request: &LiveRequest, capacity: usize) -> usize {
        self.prefill_work_through(request, capacity, self.estimated_checkpoint_cut(request))
    }

    pub(super) fn prefill_work_through(&self, request: &LiveRequest, capacity: usize, cut: Option<usize>) -> usize {
        self.prefill_work_from(request, Self::prefill_cursor(request), capacity, cut)
    }

    pub(super) fn prefill_work_from(
        &self,
        request: &LiveRequest,
        start: usize,
        capacity: usize,
        cut: Option<usize>,
    ) -> usize {
        let mut end = cut
            .unwrap_or(request.prompt_tokens)
            .min(start.saturating_add(capacity))
            .min(request.prefill_limit());
        if let Some(span) = request
            .prefill_spans
            .iter()
            .find(|s| s.start < end && end < s.end)
        {
            end = span.start;
        }
        end.saturating_sub(start)
    }

    /// Smallest registered catalog capacity that achieves the maximum single-step
    /// prefill work through `cut`, respecting atomic spans and terminal completion.
    /// Unmeasured pure prefill graphs only participate in cold discovery at this
    /// capacity so smaller unmeasured shapes do not preempt larger fitting graphs.
    fn natural_fit_prefill_capacity(
        &self,
        request: &LiveRequest,
        catalog: &[usize],
        cut: Option<usize>,
    ) -> Option<usize> {
        let terminal_only = self.prefill_requires_terminal_completion(request, cut);
        let mut best: Option<(usize, usize)> = None;
        for &capacity in catalog {
            let work = self.prefill_work_through(request, capacity, cut);
            if work == 0 {
                continue;
            }
            let resolved = self.resolve_prefill_kind(request, capacity, work, cut);
            if terminal_only && resolved == GraphKind::Prefill {
                continue;
            }
            if self.costs.duration(resolved, 1, capacity).is_none() {
                continue;
            }
            if best.is_none_or(|(_, best_work)| work > best_work) {
                best = Some((capacity, work));
            }
        }
        best.map(|(capacity, _)| capacity)
    }

    pub fn submission_window_available(&self, duration_ns: u64) -> bool {
        self.submissions.len() < 2
            && !self.submissions.values().any(|s| s.requires_feedback)
            && (self.submissions.is_empty() || duration_ns > 0)
            && self.window_remaining().is_some()
    }

    pub(super) fn window_remaining(&self) -> Option<u64> {
        let Some((_, first)) = self.submissions.first_key_value() else {
            return Some(0);
        };
        if self.now_ns >= first.expected_finish_ns {
            return None;
        }
        Some(
            self.submissions
                .last_key_value()
                .unwrap()
                .1
                .expected_finish_ns
                .saturating_sub(self.now_ns),
        )
    }

    fn populate_prefill_catalog(&self, out: &mut ResolvedPrefillCatalog) {
        let mut pure_len = 0usize;
        let mut i = self.prefill_catalog.len();
        let mut j = self.terminal_prefill_catalog.len();
        // Walk descending so if a core ever exceeds MAX_COALESCING_BUCKETS, the
        // largest (highest-throughput) capacities are retained rather than dropped.
        while (i > 0 || j > 0) && pure_len < MAX_COALESCING_BUCKETS {
            let p_cap = i.checked_sub(1).map(|idx| self.prefill_catalog[idx]);
            let t_cap = j.checked_sub(1).map(|idx| self.terminal_prefill_catalog[idx]);
            let capacity = match (p_cap, t_cap) {
                (Some(p), Some(t)) => p.max(t),
                (Some(p), None) => p,
                (None, Some(t)) => t,
                (None, None) => break,
            };
            let in_prefill = p_cap == Some(capacity);
            let in_terminal = t_cap == Some(capacity);
            i -= usize::from(in_prefill);
            j -= usize::from(in_terminal);
            let prefill = in_prefill
                .then(|| self.costs.prefill_predictor(GraphKind::Prefill, capacity))
                .flatten();
            let terminal = in_terminal
                .then(|| self.costs.prefill_predictor(GraphKind::TerminalPrefill, capacity))
                .flatten();
            out.pure[pure_len] = ResolvedPrefillEntry {
                capacity,
                in_terminal,
                prefill,
                terminal,
            };
            pure_len += 1;
        }
        out.pure[..pure_len].reverse();
        out.pure_len = pure_len;
        let mut mixed_len = 0usize;
        for &(batch, width, prefill) in &self.mixed_catalog {
            let Some(ns) = self
                .costs
                .shape_duration(GraphKind::Mixed, batch, width, prefill)
                .filter(|&n| n > 0)
            else {
                continue;
            };
            let ms = ns as f64 / 1e6;
            if let Some(slot) = out.mixed[..mixed_len].iter_mut().find(|(c, _)| *c == prefill) {
                slot.1 = slot.1.min(ms);
            } else if mixed_len < MAX_COALESCING_BUCKETS {
                out.mixed[mixed_len] = (prefill, ms);
                mixed_len += 1;
            } else if let Some(min_slot) =
                out.mixed[..mixed_len].iter_mut().min_by_key(|(c, _)| *c)
                && prefill > min_slot.0
            {
                *min_slot = (prefill, ms);
            }
        }
        out.mixed[..mixed_len].sort_unstable_by_key(|&(cap, _)| cap);
        out.mixed_len = mixed_len;
    }

    fn with_prefill_model<R>(
        &self,
        r: &LiveRequest,
        f: impl FnOnce(&PrefillTimeModel, Option<(&[f64], usize, usize)>) -> R,
    ) -> Option<R> {
        let requires_terminal = !self.terminal_prefill_catalog.is_empty() && !r.prompt_logprobs;
        let allow_mixed = !r.prompt_logprobs && !requires_terminal;
        let active = {
            let cache = self.coalescing_catalog.borrow();
            if cache.active
                && cache.model_state != CachedModelState::Unpopulated
                && cache.model_requires_terminal == requires_terminal
                && cache.model_allow_mixed == allow_mixed
            {
                return match cache.model_state {
                    CachedModelState::Ready => Some(f(
                        &cache.model,
                        Some((&cache.dp[..=cache.limit], cache.step, cache.limit)),
                    )),
                    CachedModelState::None => None,
                    CachedModelState::ContextScaled => {
                        let model = PrefillTimeModel::from_catalog(
                            &cache.catalog,
                            r.admission_reused_tokens,
                            requires_terminal,
                            allow_mixed,
                        )?;
                        Some(f(&model, None))
                    }
                    CachedModelState::Unpopulated => unreachable!(),
                };
            }
            cache.active
        };
        if active {
            let mut cache_guard = self.coalescing_catalog.borrow_mut();
            let cache = &mut **cache_guard;
            if !cache.catalog_valid {
                self.populate_prefill_catalog(&mut cache.catalog);
                cache.catalog_valid = true;
            }
            let model_opt = PrefillTimeModel::from_catalog(
                &cache.catalog,
                r.admission_reused_tokens,
                requires_terminal,
                allow_mixed,
            );
            if cache.model_state == CachedModelState::Unpopulated {
                cache.model_requires_terminal = requires_terminal;
                cache.model_allow_mixed = allow_mixed;
                if cache.catalog.has_context_scaling(requires_terminal) {
                    cache.model_state = CachedModelState::ContextScaled;
                    return model_opt.map(|model| f(&model, None));
                }
                return match model_opt {
                    None => {
                        cache.model_state = CachedModelState::None;
                        None
                    }
                    Some(model) if !model.is_context_scaled() => {
                        let (step, limit) = if model.len > 0 && model.chunk_cap > 0 {
                            let (step, limit) = model.dp_grid();
                            model.fill_remainder_dp(0, step, limit, &mut cache.dp);
                            (step, limit)
                        } else {
                            (1, 0)
                        };
                        cache.model = model;
                        cache.step = step;
                        cache.limit = limit;
                        cache.model_state = CachedModelState::Ready;
                        Some(f(
                            &cache.model,
                            Some((&cache.dp[..=limit], step, limit)),
                        ))
                    }
                    Some(model) => {
                        cache.model_state = CachedModelState::ContextScaled;
                        Some(f(&model, None))
                    }
                };
            }
            return model_opt.map(|model| f(&model, None));
        }
        let mut catalog = ResolvedPrefillCatalog::default();
        self.populate_prefill_catalog(&mut catalog);
        let model = PrefillTimeModel::from_catalog(
            &catalog,
            r.admission_reused_tokens,
            requires_terminal,
            allow_mixed,
        )?;
        Some(f(&model, None))
    }

    pub(super) fn prefill_coalescing_delta_ms(
        &self,
        r: &LiveRequest,
        start_position: u64,
        work: usize,
        value: LaneValue,
    ) -> f64 {
        if value.coalesce_per_ms <= 0.0 || work == 0 {
            return 0.0;
        }
        let rem = r.prompt_tokens.saturating_sub(start_position as usize);
        if rem == 0 {
            return 0.0;
        }
        let rem_after = rem.saturating_sub(work);
        let cached_before =
            (start_position == r.scheduled_consumed && value.coalesce_before_ms > 0.0)
                .then_some(value.coalesce_before_ms);
        if rem_after == 0
            && let Some(before) = cached_before
        {
            return before;
        }
        self.with_prefill_model(r, |model, fixed_dp| {
            let Some(before) =
                cached_before.or_else(|| model.min_time_ms_with_dp(rem, fixed_dp))
            else {
                return 0.0;
            };
            let Some(after) = model.min_time_ms_with_dp(rem_after, fixed_dp) else {
                return 0.0;
            };
            (before - after).max(0.0)
        })
        .unwrap_or(0.0)
    }

    /// Returns the maximum measured pure-prefill chunk duration in milliseconds,
    /// falling back to mixed prefill durations only when no pure prefill
    /// predictor has a positive duration.
    pub(super) fn max_prefill_ms(&self) -> f64 {
        let active = {
            let cache = self.coalescing_catalog.borrow();
            if cache.active && cache.catalog_valid {
                return cache.catalog.max_prefill_ms();
            }
            cache.active
        };
        if active {
            let mut cache_guard = self.coalescing_catalog.borrow_mut();
            let cache = &mut **cache_guard;
            if !cache.catalog_valid {
                self.populate_prefill_catalog(&mut cache.catalog);
                cache.catalog_valid = true;
            }
            return cache.catalog.max_prefill_ms();
        }
        let mut catalog = ResolvedPrefillCatalog::default();
        self.populate_prefill_catalog(&mut catalog);
        catalog.max_prefill_ms()
    }

    /// Unscaled coalescing continuation values (in log form) pricing the
    /// steady-state decode-batch efficiency gain (`K -> K + m`) unlocked over a
    /// bounded cohort-averaged output horizon when queued prefills join an
    /// under-batched active decode cohort.
    ///
    /// Returns `(token_bonus_log, time_bonus_log)`. When prefill durations are
    /// measured, the surplus is normalized by the request's monotone minimal
    /// prefill time `T_min(initial_prefill)` at its fixed reference context
    /// (`admission_reused_tokens`) into `time_bonus_log` and credited via the
    /// telescoping potential reduction `max(0, T_min(rem) - T_min(rem - work))`,
    /// so total credit telescopes to `<= 1x`, suboptimal tail-creating splits
    /// are penalized, and residual tails retain their full unlock rate into
    /// decode. When prefill durations are not yet measured, falls back to
    /// per-token `token_bonus_log`.
    #[cfg(test)]
    pub(super) fn coalescing_prefill_log_bonus(
        &self,
    ) -> ([f64; REQUEST_LANES], [f64; REQUEST_LANES]) {
        let (token_bonus_log, time_bonus_log, _, _, _, _) = self.mixed_load_terms(
            0,
            &[None; REQUEST_LANES],
            &[LaneValue::default(); REQUEST_LANES],
            false,
        );
        (token_bonus_log, time_bonus_log)
    }

    #[cfg(test)]
    pub(super) fn cohort_qos_state(&self, window_ns: u64) -> Option<CohortQosState> {
        let (_, _, _, qos) = self.lane_values_with_qos(window_ns);
        qos
    }

    fn mixed_load_terms(
        &self,
        window_ns: u64,
        decoder_rates: &[Option<f64>; REQUEST_LANES],
        values: &[LaneValue; REQUEST_LANES],
        include_qos: bool,
    ) -> (
        [f64; REQUEST_LANES],
        [f64; REQUEST_LANES],
        [f64; REQUEST_LANES],
        Option<CohortQosState>,
        [usize; REQUEST_LANES],
        usize,
    ) {
        let mut token_bonus_log = [f64::NEG_INFINITY; REQUEST_LANES];
        let mut time_bonus_log = [f64::NEG_INFINITY; REQUEST_LANES];
        let mut before_ms = [0.0f64; REQUEST_LANES];
        let mut decoder_slots = [0usize; REQUEST_LANES];
        let coalesce_enabled = self.policy.coalescing_horizon_tokens > 0.0;
        let qos_enabled = include_qos && self.policy.decode_rate_floor_tok_s > 0.0;
        if !coalesce_enabled && !qos_enabled {
            return (token_bonus_log, time_bonus_log, before_ms, None, decoder_slots, 0);
        }
        let mut decoder_rem = [0usize; REQUEST_LANES];
        let mut decoder_count = 0usize;
        let mut prefillers = [(0usize, 0usize, 0usize); REQUEST_LANES];
        let mut prefiller_count = 0usize;
        let mut decode_bound_prefillers = 0usize;
        for (slot, entry) in self.slots.iter().enumerate() {
            let Some(r) = entry
                .request
                .as_ref()
                .filter(|r| self.request_kind(r).is_some() && !terminal_cleanup(r))
            else {
                continue;
            };
            if r.consumed_tokens >= r.prompt_tokens as u64 {
                if r.generated_tokens > 0 {
                    let rem = (r.max_new_tokens.saturating_sub(r.generated_tokens) as usize)
                        .min(self.limits.max_sequence_tokens.saturating_sub(r.scheduled_consumed as usize));
                    if rem > 0 {
                        decoder_slots[decoder_count] = slot;
                        decoder_rem[decoder_count] = rem;
                        decoder_count += 1;
                    }
                }
            } else if !r.prompt_logprobs && r.scheduled_consumed < r.prompt_tokens as u64 {
                let initial_prefill = r
                    .prompt_tokens
                    .saturating_sub(r.admission_reused_tokens as usize)
                    .max(1);
                // The final prefill step emits the first output token; only additional tokens
                // (`max_new_tokens - 1`, capped by sequence length) execute in decode batches.
                let post_prefill = (r.max_new_tokens as usize)
                    .min(self.limits.max_sequence_tokens.saturating_sub(r.prompt_tokens))
                    .saturating_sub(1);
                if post_prefill > 0 {
                    decode_bound_prefillers += 1;
                }
                if post_prefill > 0 || qos_enabled {
                    prefillers[prefiller_count] = (slot, initial_prefill, post_prefill);
                    prefiller_count += 1;
                }
            }
        }
        if decoder_count == 0 || prefiller_count == 0 {
            return (token_bonus_log, time_bonus_log, before_ms, None, decoder_slots, decoder_count);
        }
        let max_drafts = self.capabilities.completion_token_capacity.saturating_sub(1);
        let mut decoder_curves: Vec<Vec<f64>> = Vec::new();
        if !self.speculative_widths.is_empty() && max_drafts > 0 {
            decoder_curves.reserve(decoder_count);
            for &slot in &decoder_slots[..decoder_count] {
                let r = self.slots[slot].request.as_ref().unwrap();
                decoder_curves.push(self.powered_curve(r, false));
            }
        }
        let expected_for_curve = |curve: &[f64], eff_width: f64| -> f64 {
            if eff_width <= 1.0 || curve.is_empty() {
                return 1.0;
            }
            let drafts = eff_width - 1.0;
            let full = (drafts.floor() as usize).min(curve.len());
            let frac = (drafts - full as f64).clamp(0.0, 1.0);
            let mut sum = 1.0 + curve[..full].iter().sum::<f64>();
            if full < curve.len() {
                sum += frac * curve[full];
            }
            sum
        };
        let mean_capped_output = |eff_width: f64| -> f64 {
            let sum: f64 = decoder_rem[..decoder_count]
                .iter()
                .enumerate()
                .map(|(i, &rem)| {
                    let expected = decoder_curves
                        .get(i)
                        .map_or(1.0, |curve| expected_for_curve(curve, eff_width));
                    expected.min(rem as f64)
                })
                .sum();
            (sum / decoder_count as f64).max(1.0)
        };
        let mut decode_shapes = [(0usize, 0.0f64); REQUEST_LANES];
        let mut decode_shape_len = 0usize;
        let mut spec_shapes: Vec<(usize, usize, f64)> = Vec::new();
        let mut saw_packed = false;
        if self.speculative_widths.is_empty() {
            for &batch in self.costs.batches(GraphKind::Decode) {
                if decode_shape_len < REQUEST_LANES
                    && let Some(ns) = self.costs.duration(GraphKind::Decode, batch, 1).filter(|&n| n > 0)
                {
                    decode_shapes[decode_shape_len] = (batch, ns as f64 / 1e6);
                    decode_shape_len += 1;
                }
            }
        } else {
            saw_packed = self.costs.packed_round_shapes().next().is_some();
            if !saw_packed {
                for &(batch, ref widths) in &self.speculative_catalog {
                    for &width in widths {
                        if let Some(ns) = self
                            .costs
                            .duration(GraphKind::Speculative, batch, width)
                            .filter(|&n| n > 0)
                        {
                            spec_shapes.push((batch, width, ns as f64 / 1e6));
                        }
                    }
                }
            }
        }
        let best_decode_stats = |n_streams: usize| -> (f64, f64, f64, usize) {
            let mut best = (0.0f64, 0.0f64, 1.0f64, 1usize);
            if self.speculative_widths.is_empty() {
                for &(batch, ms) in &decode_shapes[..decode_shape_len] {
                    let served = n_streams.min(batch);
                    let rate = served as f64 / ms;
                    if rate > best.0 {
                        best = (rate, ms, 1.0, batch);
                    }
                }
            } else if saw_packed {
                for shape in self.costs.packed_round_shapes() {
                    if shape.nanos == 0
                        || shape.batch > self.limits.request_slots
                        || !self.speculative_widths_for(shape.batch).contains(&shape.width)
                    {
                        continue;
                    }
                    let served = n_streams.min(shape.batch);
                    let max_per_lane = (shape.drafts + 1).min(shape.width) as f64;
                    let packed_per_lane = if shape.tokens > 0 {
                        shape.tokens as f64 / served as f64
                    } else {
                        max_per_lane
                    };
                    let eff_width = max_per_lane.min(packed_per_lane).max(1.0);
                    let mean_out = mean_capped_output(eff_width);
                    let ms = shape.nanos as f64 / 1e6;
                    let rate = served as f64 * mean_out / ms;
                    if rate > best.0 {
                        best = (rate, ms, mean_out, shape.batch);
                    }
                }
            } else {
                for &(batch, width, ms) in &spec_shapes {
                    let served = n_streams.min(batch);
                    let mean_out = mean_capped_output(width as f64);
                    let rate = served as f64 * mean_out / ms;
                    if rate > best.0 {
                        best = (rate, ms, mean_out, batch);
                    }
                }
            }
            best
        };
        let (base_rate, t_opt, o_bar, b_opt) = best_decode_stats(decoder_count);
        if base_rate <= 0.0 || !t_opt.is_finite() || t_opt <= 0.0 {
            return (token_bonus_log, time_bonus_log, before_ms, None, decoder_slots, decoder_count);
        }
        let mut best_surplus_per_horizon = 0.0f64;
        if coalesce_enabled {
            for added in 1..=decode_bound_prefillers {
                let next_rate = best_decode_stats(decoder_count + added).0;
                if next_rate > base_rate {
                    let total = (decoder_count + added) as f64;
                    let multiplier = (total / added as f64) * (1.0 - base_rate / next_rate);
                    // Value the unlocked batch-efficiency throughput surplus at intrinsic
                    // `output_token_value` so coalescing never amplifies low-rate fairness
                    // prices into starving active decoders during long prefills.
                    best_surplus_per_horizon =
                        best_surplus_per_horizon.max(self.policy.output_token_value * multiplier);
                }
            }
        }
        let cohort_qos = if qos_enabled {
            let eff_share = (b_opt.min(decoder_count) as f64 / decoder_count as f64).min(1.0);
            let t_step = t_opt / eff_share;
            let r_solo = o_bar / t_step;
            let r_floor = (self.policy.decode_rate_floor_tok_s / 1000.0).min(0.72 * r_solo);
            if r_floor.is_finite() && r_floor > 0.0 {
                let b_guard = (2.5 * t_step).max(o_bar / r_floor).min(4.5 * t_step);
                let mut rates = [0.0f64; REQUEST_LANES];
                let mut rate_count = 0usize;
                let mut max_age_ms = 0.0f64;
                for &slot in &decoder_slots[..decoder_count] {
                    if let Some(rate) = decoder_rates[slot]
                        && rate.is_finite()
                        && rate >= 0.0
                    {
                        rates[rate_count] = rate;
                        rate_count += 1;
                    }
                    if values[slot].age_ms.is_finite() {
                        max_age_ms = max_age_ms.max(values[slot].age_ms);
                    }
                }
                let x_ref = if rate_count > 0 {
                    rates[..rate_count].sort_unstable_by(f64::total_cmp);
                    rates[rate_count / 4]
                } else {
                    f64::INFINITY
                };
                if b_guard.is_finite() && b_guard > 0.0 && x_ref.is_finite() {
                    let h = x_ref / r_floor;
                    let phi_rate = if h > 1.0 {
                        1.0 / (1.0 + 3.0 * (h - 1.0).powi(2))
                    } else {
                        1.0
                    };
                    let u_max = max_age_ms / b_guard;
                    let phi_cohort = if u_max > 0.8 {
                        1.0
                    } else {
                        phi_rate.clamp(1e-12, 1.0)
                    };
                    let floor_budget_ms = o_bar / r_floor;
                    Some(CohortQosState {
                        #[cfg(test)]
                        r_floor_tok_ms: r_floor,
                        r_solo_tok_ms: r_solo,
                        floor_budget_ms: if floor_budget_ms.is_finite() && floor_budget_ms > 0.0 {
                            floor_budget_ms
                        } else {
                            0.0
                        },
                        guard_budget_ms: b_guard,
                        phi_cohort,
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        if best_surplus_per_horizon <= 0.0 && cohort_qos.is_none() {
            return (token_bonus_log, time_bonus_log, before_ms, cohort_qos, decoder_slots, decoder_count);
        }
        let headroom = cohort_qos
            .map(|qos| (1.0 - qos.phi_cohort).max(0.0))
            .unwrap_or(0.0);
        let t_prefill_max = if headroom > 0.0 {
            self.max_prefill_ms()
        } else {
            0.0
        };
        let plan_now_ns = self.now_ns.saturating_add(window_ns);
        for &(slot, initial_prefill, post_prefill) in &prefillers[..prefiller_count] {
            let r = self.slots[slot].request.as_ref().unwrap();
            let rem = r.prompt_tokens.saturating_sub(r.scheduled_consumed as usize);
            let want_coal = best_surplus_per_horizon > 0.0 && post_prefill > 0;
            let want_srpt = headroom > 0.0 && t_prefill_max > 0.0 && rem > 0;
            let horizon = if want_coal {
                let prefill_horizon = self
                    .policy
                    .coalescing_horizon_tokens
                    .min(post_prefill as f64);
                decoder_rem[..decoder_count]
                    .iter()
                    .map(|&drem| prefill_horizon.min(drem as f64))
                    .sum::<f64>()
                    / decoder_count as f64
            } else {
                0.0
            };
            let need_init = horizon > 0.0;
            let mut coal_per_ms = 0.0f64;
            let mut srpt_per_ms = 0.0f64;
            let mut rem_ms_cached: Option<f64> = None;
            if need_init || want_srpt {
                let times = self.with_prefill_model(r, |model, fixed_dp| {
                    let init_ms = if need_init {
                        model.min_time_ms_with_dp(initial_prefill, fixed_dp)
                    } else {
                        None
                    };
                    let rem_ms = if rem == initial_prefill && init_ms.is_some() {
                        init_ms
                    } else if init_ms.is_some() || want_srpt {
                        model.min_time_ms_with_dp(rem, fixed_dp)
                    } else {
                        None
                    };
                    (init_ms, rem_ms)
                });
                if let Some((init_ms, rem_ms)) = times {
                    if let Some(init_ms) = init_ms {
                        let unlock_value = best_surplus_per_horizon * horizon;
                        let per_ms = unlock_value / init_ms;
                        if per_ms.is_finite() && per_ms > 0.0 {
                            coal_per_ms = per_ms;
                            rem_ms_cached = rem_ms;
                        }
                    } else if need_init {
                        let unlock_value = best_surplus_per_horizon * horizon;
                        let per_token = unlock_value / initial_prefill as f64;
                        if per_token.is_finite() && per_token > 0.0 {
                            token_bonus_log[slot] = per_token.ln();
                        }
                    }
                    if want_srpt
                        && let Some(rem_ms) = rem_ms
                        && rem_ms.is_finite()
                        && rem_ms > 0.0
                    {
                        rem_ms_cached = Some(rem_ms);
                        let wait_ms =
                            plan_now_ns.saturating_sub(r.accounting.arrival_ns) as f64 / 1e6;
                        let age_ratio = (wait_ms / (4.0 * t_prefill_max)).min(1e6);
                        let age_sq = age_ratio * age_ratio;
                        let priority = (1.0 + age_sq) / (1.0 + rem_ms / t_prefill_max + age_sq);
                        let per_ms = self.policy.output_token_value
                            * 8.0
                            * headroom
                            * priority
                            / t_prefill_max;
                        if per_ms.is_finite() && per_ms > 0.0 {
                            srpt_per_ms = per_ms;
                        }
                    }
                } else if need_init {
                    let unlock_value = best_surplus_per_horizon * horizon;
                    let per_token = unlock_value / initial_prefill as f64;
                    if per_token.is_finite() && per_token > 0.0 {
                        token_bonus_log[slot] = per_token.ln();
                    }
                }
            }
            let total_per_ms = coal_per_ms + srpt_per_ms;
            if total_per_ms.is_finite() && total_per_ms > 0.0 {
                time_bonus_log[slot] = total_per_ms.ln();
                before_ms[slot] = rem_ms_cached.unwrap_or(0.0);
            }
        }
        (
            token_bonus_log,
            time_bonus_log,
            before_ms,
            cohort_qos,
            decoder_slots,
            decoder_count,
        )
    }

    pub(super) fn lane_values(&self, window_ns: u64) -> ([LaneValue; REQUEST_LANES], f64, f64) {
        let (values, age_price, scale, _) = self.lane_values_with_qos(window_ns);
        (values, age_price, scale)
    }

    fn lane_values_with_qos(
        &self,
        window_ns: u64,
    ) -> ([LaneValue; REQUEST_LANES], f64, f64, Option<CohortQosState>) {
        let mut values = [LaneValue::default(); REQUEST_LANES];
        let count = self
            .slots
            .iter()
            .filter_map(|s| s.request.as_ref())
            .filter(|r| self.request_kind(r).is_some())
            .count()
            .max(1);
        let mut token_log = [f64::NEG_INFINITY; REQUEST_LANES];
        let mut delivery_log = token_log;
        let mut decoder_rates = [None; REQUEST_LANES];
        let rates: [_; REQUEST_LANES] = std::array::from_fn(|slot| {
            self.slots
                .get(slot)
                .and_then(|s| s.request.as_ref())
                .filter(|r| self.request_kind(r).is_some())
                .map(|r| self.service_rates(r))
                .unwrap_or_default()
        });
        let references = self.delivery_references(&rates.map(|(_, d)| d));
        for (slot, entry) in self.slots.iter().enumerate() {
            let Some(r) = entry
                .request
                .as_ref()
                .filter(|r| self.request_kind(r).is_some())
            else {
                continue;
            };
            let (tokens, deliveries) = rates[slot];
            if terminal_cleanup(r) {
                values[slot].terminal = self.policy.terminal_value;
                values[slot].age_ms = self.now_ns.saturating_add(window_ns).saturating_sub(
                    r.accounting.terminal_since_ns.expect("terminal retirement has a start time"),
                ) as f64 / 1e6;
                if let Some(reference) = references[slot] {
                    values[slot].reference_delivery_ms = reference.excluded_wait_ms;
                    values[slot].age_price = self.policy.terminal_age_price;
                }
                continue;
            }
            let service = self.projected_service(r);
            if let Some(rate) = tokens {
                let mut price = service
                    .tokens
                    .unwrap_or_else(|| ServicePrice::initial(rate / count as f64));
                if let Some(previous) = service.prefill_rate {
                    if r.consumed_tokens < r.prompt_tokens as u64 {
                        price.rebase(previous, rate);
                    } else {
                        price.rebase_upward(previous, rate);
                    }
                }
                if r.consumed_tokens >= r.prompt_tokens as u64 && r.generated_tokens > 0 {
                    decoder_rates[slot] = Some(price.rate_per_ms());
                }
                token_log[slot] = price.log_price(self.policy.token_fairness);
            }
            if let Some(reference) = references[slot].filter(|_| deliveries.is_some()) {
                delivery_log[slot] = service
                    .deliveries
                    .unwrap_or_else(|| ServicePrice::initial(reference.served_share))
                    .log_price(self.policy.delivery_fairness);
                values[slot].reference_delivery_ms = reference.excluded_wait_ms;
                values[slot].age_price = self.policy.decode_age_price;
                let last_delivery = self.submissions.values().filter(|submission|
                    matches!(submission.kind, GraphKind::Decode | GraphKind::Speculative)
                    && submission.lanes.iter().any(|lane| lane.request == r.handle))
                    .map(|submission| submission.expected_finish_ns).max()
                    .unwrap_or_else(|| r.accounting.last_output_ns.unwrap_or(r.accounting.last_progress_ns));
                values[slot].age_ms = self.now_ns.saturating_add(window_ns)
                    .saturating_sub(last_delivery) as f64 / 1e6;
            }
        }
        let (
            coalesce_token_log,
            coalesce_time_log,
            coalesce_before_ms,
            cohort_qos,
            decoder_slots,
            decoder_count,
        ) = self.mixed_load_terms(window_ns, &decoder_rates, &values, true);
        let mut relaxed_fairness_log = [f64::NEG_INFINITY; REQUEST_LANES];
        if let Some(qos) = cohort_qos {
            let phi_log = qos.phi_cohort.ln();
            let headroom = (1.0 - qos.phi_cohort).max(0.0);
            for &slot in &decoder_slots[..decoder_count] {
                if headroom > 0.0
                    && qos.floor_budget_ms > 0.0
                    && self.policy.decode_age_price > 0.0
                    && values[slot].age_price > 0.0
                {
                    let tok_log = if token_log[slot].is_finite()
                        && qos.r_solo_tok_ms.is_finite()
                        && qos.r_solo_tok_ms > 0.0
                    {
                        token_log[slot] + qos.r_solo_tok_ms.ln()
                    } else {
                        f64::NEG_INFINITY
                    };
                    let sum_log = log_add_exp(tok_log, delivery_log[slot]);
                    if sum_log.is_finite() {
                        relaxed_fairness_log[slot] = headroom.ln() + sum_log;
                        values[slot].floor_budget_ms = qos.floor_budget_ms;
                    }
                }
                if token_log[slot].is_finite() {
                    token_log[slot] += phi_log;
                }
                if delivery_log[slot].is_finite() {
                    delivery_log[slot] += phi_log;
                }
                if self.policy.decode_age_price > 0.0 && values[slot].age_price > 0.0 {
                    values[slot].guard_budget_ms = qos.guard_budget_ms;
                }
            }
        }
        let mut scale = 0.0f64
            .max(self.policy.output_token_value.ln())
            .max(self.policy.decode_age_price.ln())
            .max(self.policy.terminal_value.ln())
            .max(self.policy.terminal_age_price.ln());
        for slot in 0..REQUEST_LANES {
            scale = scale
                .max(token_log[slot])
                .max(delivery_log[slot])
                .max(coalesce_token_log[slot])
                .max(coalesce_time_log[slot])
                .max(relaxed_fairness_log[slot]);
        }
        let unit = (-scale).exp();
        let mut age_price = 0.0;
        for (slot, value) in values.iter_mut().enumerate() {
            value.prefill_token =
                unit + (token_log[slot] - scale).exp() + (coalesce_token_log[slot] - scale).exp();
            value.coalesce_per_ms = (coalesce_time_log[slot] - scale).exp();
            value.coalesce_before_ms = coalesce_before_ms[slot];
            value.output_token =
                self.policy.output_token_value * unit + (token_log[slot] - scale).exp();
            value.delivery = (delivery_log[slot] - scale).exp();
            value.relaxed_fairness_per_ms = (relaxed_fairness_log[slot] - scale).exp();
            value.terminal *= unit;
            value.age_price *= unit;
            age_price += value.age_price;
        }
        (values, age_price, scale, cohort_qos)
    }

    fn next_progress(&self, r: &LiveRequest, value: LaneValue) -> Option<(u64, f64)> {
        let mut best: Option<(ValueRate, f64)> = None;
        let mut consider = |ns, work| {
            let rate = ValueRate::new(ns, work, 0.0);
            if best.is_none_or(|(old, _)| rate.compare(old).is_gt()) {
                best = Some((rate, work));
            }
        };
        if r.consumed_tokens < r.prompt_tokens as u64 {
            let cut = self.estimated_checkpoint_cut(r);
            let terminal_only = self.prefill_requires_terminal_completion(r, cut);
            let catalog = self.effective_prefill_catalog(r, r.prefill_kind(), cut);
            let mut natural_fit = None;
            for &capacity in catalog {
                let work = self.prefill_work_through(r, capacity, cut);
                if work == 0 {
                    continue;
                }
                let kind = self.resolve_prefill_kind(r, capacity, work, cut);
                if terminal_only && kind == GraphKind::Prefill {
                    continue;
                }
                if let Some(ns) = self.costs.prefill_duration(kind, capacity, work, r.scheduled_consumed) {
                    if ns == 0
                        && *natural_fit
                            .get_or_insert_with(|| self.natural_fit_prefill_capacity(r, catalog, cut))
                            != Some(capacity)
                    {
                        continue;
                    }
                    let delta_ms = self.prefill_coalescing_delta_ms(
                        r,
                        r.scheduled_consumed,
                        work,
                        value,
                    );
                    consider(
                        ns,
                        value.prefill_with_coalescing(
                            work,
                            r.scheduled_consumed + work as u64 == r.prompt_tokens as u64,
                            delta_ms,
                        ),
                    );
                }
            }
        } else {
            let mut curve = None;
            if r.generated_tokens == 0 || self.speculative_widths.is_empty() {
                let kind = if r.generated_tokens == 0 {
                    GraphKind::Resume
                } else {
                    GraphKind::Decode
                };
                for &batch in self.costs.batches(kind) {
                    if let Some(ns) = self.costs.duration(kind, batch, 1) {
                        consider(ns, value.decode(1.0, ns as f64 / 1e6));
                    }
                }
            } else {
                for &(batch, ref widths) in &self.speculative_catalog {
                    for &width in widths {
                        if let Some(ns) = self.speculative_duration(r, batch, width) {
                            let curve = curve.get_or_insert_with(|| self.powered_curve(r, false));
                            let expected = super::rounds::forecast_tokens(curve, self.speculative_tokens(r, width));
                            consider(ns, value.decode(expected, ns as f64 / 1e6));
                        }
                    }
                }
            }
        }
        let mut mixed_curve = None;
        for &(batch, width, prefill) in &self.mixed_catalog {
            let Some(ns) = self
                .costs
                .shape_duration(GraphKind::Mixed, batch, width, prefill)
            else {
                continue;
            };
            if r.consumed_tokens < r.prompt_tokens as u64
                && !r.prompt_logprobs
                && !r.deferred_prefill
            {
                let cut = self.estimated_checkpoint_cut(r);
                if self.prefill_requires_terminal_completion(r, cut) {
                    continue;
                }
                let work = self.prefill_work_through(r, prefill, cut);
                if work > 0 {
                    let delta_ms = self.prefill_coalescing_delta_ms(
                        r,
                        r.scheduled_consumed,
                        work,
                        value,
                    );
                    consider(
                        ns,
                        value.prefill_with_coalescing(
                            work,
                            r.scheduled_consumed + work as u64 == r.prompt_tokens as u64,
                            delta_ms,
                        ),
                    );
                }
            } else if r.consumed_tokens >= r.prompt_tokens as u64 && r.generated_tokens > 0 {
                let tokens = self.speculative_tokens(r, width);
                let expected = if self.speculative_widths.is_empty() {
                    1.0
                } else {
                    let curve = mixed_curve.get_or_insert_with(|| self.powered_curve(r, false));
                    super::rounds::forecast_tokens(curve, tokens)
                };
                consider(ns, value.decode(expected, ns as f64 / 1e6));
            }
        }
        best.map(|(rate, value)| (rate.duration_ns, value))
    }

    fn prerequisite_value(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        duration_ns: u64,
        value: LaneValue,
    ) -> f64 {
        if terminal_cleanup(r) {
            let ms = duration_ns as f64 / 1e6;
            return value.finish(ms, ms);
        }
        let Some((mut following, work)) = self.next_progress(r, value) else {
            return 0.0;
        };
        if duration_ns == 0 || following == 0 {
            return work;
        }
        let next_window = r.following_conditioned_window();
        if next_window.is_some() {
            let restore = self
                .costs
                .batches(GraphKind::Restore)
                .iter()
                .copied()
                .filter_map(|batch| self.costs.duration(GraphKind::Restore, batch, 1))
                .min()
                .unwrap_or(0);
            if restore == 0 {
                return work;
            }
            following = following.saturating_add(restore);
        }
        let patches = next_window.map_or(&r.vision_patches, |window| &window.patches);
        let skip = usize::from(kind == GraphKind::Vision);
        for patches in patches.iter().skip(skip) {
            let cost = self
                .capabilities
                .vision
                .patch_capacities
                .iter()
                .filter(|n| *n >= patches)
                .filter_map(|n| self.costs.duration(GraphKind::Vision, 1, *n))
                .min()
                .unwrap_or(0);
            if cost == 0 {
                return work;
            }
            following = following.saturating_add(cost);
        }
        work * duration_ns as f64 / duration_ns.saturating_add(following) as f64
    }

    fn following_kind(&self, r: &LiveRequest, kind: GraphKind) -> Option<GraphKind> {
        let phase = match kind {
            GraphKind::Snapshot => r.boundary_capture?.resume,
            GraphKind::Init | GraphKind::Restore | GraphKind::Vision => {
                if r.vision_patches.len() > usize::from(kind == GraphKind::Vision) {
                    return None;
                }
                if r.consumed_tokens == r.prompt_tokens as u64 {
                    RequestPhase::Resume
                } else {
                    RequestPhase::Prefill
                }
            }
            _ => return None,
        };
        match phase {
            RequestPhase::Prefill => Some(r.prefill_kind()),
            RequestPhase::Resume => Some(GraphKind::Resume),
            RequestPhase::Decode if self.speculative_widths.is_empty() => Some(GraphKind::Decode),
            RequestPhase::Decode => Some(GraphKind::Speculative),
            _ => None,
        }
    }

    fn continuation_candidate(
        &self,
        kind: GraphKind,
        capacity: usize,
        duration_ns: u64,
        first_offers: &[(usize, f64)],
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
    ) -> Option<(u64, ValueRate)> {
        if !matches!(
            kind,
            GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision
        ) {
            return None;
        }
        let mask = first_offers
            .iter()
            .fold(0, |mask, (slot, _)| mask | (1 << slot));
        let fill = |selected: u64| {
            let count = selected.count_ones() as usize;
            if count == capacity {
                return selected;
            }
            let mut remaining = [(0, 0.0); REQUEST_LANES];
            let mut n = 0;
            for &offer in first_offers {
                if selected & (1 << offer.0) == 0 {
                    remaining[n] = offer;
                    n += 1;
                }
            }
            selected | best_cohort::<REQUEST_LANES>(&remaining[..n], capacity - count)
        };
        let mut best: Option<(u64, ValueRate)> = None;
        let mut consider = |following: GraphKind, batch, width, prefill| {
            if following.is_prefill() {
                let Some(predictor) = self.costs.prefill_entry(following, width) else {
                    return;
                };
                let first_ms = duration_ns as f64 / 1e6;
                for (slot, entry) in self.slots.iter().enumerate() {
                    let Some(request) = entry.request.as_ref() else {
                        continue;
                    };
                    if mask & (1 << slot) == 0 || terminal_cleanup(request) {
                        continue;
                    }
                    let Some(promoted_kind) = self.following_kind(request, kind) else {
                        continue;
                    };
                    let matches_kind = if following == GraphKind::TerminalPrefill {
                        promoted_kind == GraphKind::Prefill
                    } else {
                        promoted_kind == following
                    };
                    if !matches_kind {
                        continue;
                    }
                    let cut = self.estimated_checkpoint_cut(request);
                    let work = self.prefill_work_through(request, width, cut);
                    if work == 0
                        || (matches!(following, GraphKind::Prefill | GraphKind::TerminalPrefill)
                            && (self.resolve_prefill_kind(request, width, work, cut) != following
                                || (following == GraphKind::Prefill
                                    && self.prefill_requires_terminal_completion(request, cut))))
                        || (predictor.is_none()
                            && self.natural_fit_prefill_capacity(
                                request,
                                self.effective_prefill_catalog(request, following, cut),
                                cut,
                            ) != Some(width))
                    {
                        continue;
                    }
                    let ns = predictor.map_or(0, |p| p.predict(work, request.scheduled_consumed));
                    let horizon = if ns == 0 || duration_ns == 0 {
                        0
                    } else {
                        ns.saturating_add(duration_ns)
                    };
                    let total_ms = horizon as f64 / 1e6;
                    let mut value =
                        self.lane_value_for_tokens(request, following, work, horizon, values[slot]);
                    let mut selected = 1u64 << slot;
                    if capacity > 1 {
                        let mut finishing = [(0usize, 0.0); REQUEST_LANES];
                        let mut f = 0;
                        for (other_slot, other_entry) in self.slots.iter().enumerate() {
                            if other_slot == slot || mask & (1 << other_slot) == 0 {
                                continue;
                            }
                            if other_entry.request.as_ref().is_some_and(terminal_cleanup) {
                                finishing[f] = (other_slot, values[other_slot].finish(first_ms, total_ms));
                                f += 1;
                            }
                        }
                        if f > 0 {
                            let extra = best_cohort::<REQUEST_LANES>(&finishing[..f], capacity - 1);
                            selected |= extra;
                            value += finishing[..f]
                                .iter()
                                .filter(|(s, _)| extra & (1 << s) != 0)
                                .map(|(_, v)| *v)
                                .sum::<f64>();
                        }
                    }
                    let rate = ValueRate::score_with(horizon, value, age_price, values);
                    if best.is_none_or(|(_, old)| rate.compare(old).is_gt()) {
                        best = Some((fill(selected), rate));
                    }
                }
                return;
            }
            let ns = if following == GraphKind::Speculative {
                // The full B x W graph is already included in the packed round aggregate.
                self.costs.packed_round_duration(batch, width)
            } else {
                self.costs.shape_duration(following, batch, width, prefill)
            };
            let Some(ns) = ns else {
                return;
            };
            let horizon = if ns == 0 || duration_ns == 0 {
                0
            } else {
                ns.saturating_add(duration_ns)
            };
            let total_ms = horizon as f64 / 1e6;
            let first_ms = duration_ns as f64 / 1e6;
            let mut preparing = [(0, 0.0); REQUEST_LANES];
            let mut ready = preparing;
            let mut finishing = preparing;
            let mut prompts: [Option<(usize, f64)>; 2] = [None, None];
            let (mut p, mut r, mut f) = (0, 0, 0);
            let mixed = following == GraphKind::Mixed;
            let decode = if self.speculative_widths.is_empty() {
                GraphKind::Decode
            } else {
                GraphKind::Speculative
            };
            for (slot, entry) in self.slots.iter().enumerate() {
                let Some(request) = entry.request.as_ref() else {
                    continue;
                };
                let offered = mask & (1 << slot) != 0;
                if offered && terminal_cleanup(request) {
                    finishing[f] = (slot, values[slot].finish(first_ms, total_ms));
                    f += 1;
                    continue;
                }
                let promoted_kind = offered
                    .then(|| self.following_kind(request, kind))
                    .flatten();
                let ready_kind = self
                    .eligible(request)
                    .then(|| self.request_kind(request))
                    .flatten();
                let accepts = |k: GraphKind| {
                    if mixed {
                        (k == GraphKind::Prefill && !request.deferred_prefill) || k == decode
                    } else {
                        k == following
                    }
                };
                let (role, promoted) = if let Some(k) = promoted_kind.filter(|k| accepts(*k)) {
                    (k, true)
                } else if let Some(k) = ready_kind.filter(|k| accepts(*k)) {
                    (k, false)
                } else {
                    continue;
                };
                let extent = if mixed && role == GraphKind::Prefill {
                    prefill
                } else {
                    width
                };
                if role.is_prefill() {
                    let cut = self.estimated_checkpoint_cut(request);
                    if self.prefill_work_through(request, extent, cut) == 0 {
                        continue;
                    }
                }
                let preceding = if horizon == 0 { 0 } else { duration_ns };
                let offer = (
                    slot,
                    self.lane_value_within(request, role, extent, preceding, horizon, values[slot]),
                );
                if mixed && role == GraphKind::Prefill {
                    let best = &mut prompts[usize::from(promoted)];
                    if best.is_none_or(|(_, value)| offer.1 > value) {
                        *best = Some(offer);
                    }
                    continue;
                }
                if promoted {
                    preparing[p] = offer;
                    p += 1;
                } else {
                    ready[r] = offer;
                    r += 1;
                }
            }
            for prompt in std::iter::once(None).chain(prompts.into_iter().enumerate().filter_map(
                |(promoted, offer)| offer.map(|(slot, value)| Some((slot, value, promoted == 1))),
            )) {
                let preparing_prompt = usize::from(prompt.is_some_and(|(_, _, promoted)| promoted));
                let Some((selected, _, mut value)) = best_two_stage_cohort::<REQUEST_LANES>(
                    &preparing[..p],
                    &ready[..r],
                    &finishing[..f],
                    capacity - preparing_prompt,
                    batch - usize::from(prompt.is_some()),
                    1 - preparing_prompt,
                ) else {
                    continue;
                };
                let mut selected = selected;
                if let Some((slot, work, promoted)) = prompt {
                    value += work;
                    if promoted {
                        selected |= 1 << slot;
                    }
                }
                let rate = ValueRate::score_with(horizon, value, age_price, values);
                if best.is_none_or(|(_, old)| rate.compare(old).is_gt()) {
                    best = Some((fill(selected), rate));
                }
            }
        };
        for &width in &self.prefill_catalog {
            consider(GraphKind::Prefill, 1, width, 0);
        }
        for &width in &self.terminal_prefill_catalog {
            consider(GraphKind::TerminalPrefill, 1, width, 0);
        }
        for &width in &self.scored_prefill_catalog {
            consider(GraphKind::ScoredPrefill, 1, width, 0);
        }
        for &batch in self.costs.batches(GraphKind::Resume) {
            consider(GraphKind::Resume, batch, 1, 0);
        }
        if self.speculative_widths.is_empty() {
            for &batch in self.costs.batches(GraphKind::Decode) {
                consider(GraphKind::Decode, batch, 1, 0);
            }
        } else {
            for &(batch, ref widths) in &self.speculative_catalog {
                for &width in widths {
                    consider(GraphKind::Speculative, batch, width, 0);
                }
            }
        }
        for &(batch, width, prefill) in &self.mixed_catalog {
            consider(GraphKind::Mixed, batch, width, prefill);
        }
        let mut terminal = [(0, 0.0); REQUEST_LANES];
        let mut count = 0;
        for slot in
            bits(mask).filter(|s| terminal_cleanup(self.slots[*s].request.as_ref().unwrap()))
        {
            let ms = duration_ns as f64 / 1e6;
            terminal[count] = (slot, values[slot].finish(ms, ms));
            count += 1;
        }
        if count > 0 {
            let selected = best_cohort::<REQUEST_LANES>(&terminal[..count], capacity);
            let immediate = terminal[..count]
                .iter()
                .filter(|(s, _)| selected & (1 << s) != 0)
                .map(|(_, v)| v)
                .sum();
            let rate = ValueRate::score_with(duration_ns, immediate, age_price, values);
            if best.is_none_or(|(_, old)| rate.compare(old).is_gt()) {
                best = Some((fill(selected), rate));
            }
        }
        best
    }

    fn lane_tokens(&self, r: &LiveRequest, kind: GraphKind, capacity: usize) -> usize {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => self.prefill_work(r, capacity),
            GraphKind::Decode => 1,
            GraphKind::Speculative => {
                self.speculative_tokens(r, capacity)
            }
            _ => 0,
        }
    }

    fn lane_value(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        capacity: usize,
        duration_ns: u64,
        value: LaneValue,
    ) -> f64 {
        self.lane_value_within(r, kind, capacity, 0, duration_ns, value)
    }

    fn lane_value_within(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        capacity: usize,
        preceding_ns: u64,
        horizon_ns: u64,
        value: LaneValue,
    ) -> f64 {
        self.lane_value_for_tokens_within(
            r,
            kind,
            self.lane_tokens(r, kind, capacity),
            preceding_ns,
            horizon_ns,
            value,
        )
    }

    fn lane_value_for_tokens(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        tokens: usize,
        duration_ns: u64,
        value: LaneValue,
    ) -> f64 {
        self.lane_value_for_tokens_within(r, kind, tokens, 0, duration_ns, value)
    }

    fn lane_value_for_tokens_within(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        tokens: usize,
        preceding_ns: u64,
        horizon_ns: u64,
        value: LaneValue,
    ) -> f64 {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => {
                let delta_ms = self.prefill_coalescing_delta_ms(
                    r,
                    r.scheduled_consumed,
                    tokens,
                    value,
                );
                value.prefill_with_coalescing(
                    tokens,
                    r.scheduled_consumed + tokens as u64 == r.prompt_tokens as u64,
                    delta_ms,
                )
            }
            GraphKind::Decode | GraphKind::Speculative => value.decode_within(
                self.expected_speculative_tokens(r, tokens),
                preceding_ns as f64 / 1e6,
                horizon_ns as f64 / 1e6,
            ),
            GraphKind::Resume => {
                value.decode_within(1.0, preceding_ns as f64 / 1e6, horizon_ns as f64 / 1e6)
            }
            _ => self.prerequisite_value(r, kind, horizon_ns, value),
        }
    }

    fn add_candidate(
        &self,
        output: &mut Vec<Candidate>,
        kind: GraphKind,
        batch: usize,
        capacity: usize,
        mask: u64,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
    ) {
        if kind.is_prefill() {
            let Some(predictor) = self.costs.prefill_entry(kind, capacity) else {
                return;
            };
            let mut winner: Option<(usize, usize, u64, ValueRate)> = None;
            for slot in bits(mask) {
                let r = self.slots[slot].request.as_ref().unwrap();
                let cut = self.estimated_checkpoint_cut(r);
                let catalog = self.effective_prefill_catalog(r, kind, cut);
                let work = self.prefill_work_through(r, capacity, cut);
                let resolved = self.resolve_prefill_kind(r, capacity, work, cut);
                // Restrict unmeasured pure prefill discovery to the natural-fit capacity
                // so smaller unmeasured shapes do not preempt larger fitting graphs and
                // larger padded shapes that consume no additional tokens are skipped.
                if work == 0
                    || resolved != kind
                    || (kind == GraphKind::Prefill
                        && self.prefill_requires_terminal_completion(r, cut))
                    || (predictor.is_none()
                        && self.natural_fit_prefill_capacity(r, catalog, cut) != Some(capacity))
                {
                    continue;
                }
                let slot_ns = predictor.map_or(0, |p| p.predict(work, r.scheduled_consumed));
                let expected = self.lane_value_for_tokens(r, kind, work, slot_ns, values[slot]);
                let rate = ValueRate::score_with(slot_ns, expected, age_price, values);
                if winner.is_none_or(|(best_slot, _, _, best_rate)| {
                    match rate.compare(best_rate) {
                        std::cmp::Ordering::Greater => true,
                        std::cmp::Ordering::Equal => slot < best_slot,
                        std::cmp::Ordering::Less => false,
                    }
                }) {
                    winner = Some((slot, work, slot_ns, rate));
                }
            }
            let Some((slot, work, duration_ns, rate)) = winner else {
                return;
            };
            let selected = 1u64 << slot;
            // `materialize` computes the authoritative `plan_requires_feedback` after
            // checkpoint cuts and any prefill resizing are resolved.
            let feedback = !kind.pipelines();
            output.push(Candidate {
                host_lengths: None,
                draft_tokens: 0,
                packed_token_capacity: 0,
                kind,
                mask: selected,
                batch,
                capacity,
                prefill_capacity: 0,
                prefill_slot: None,
                work,
                duration_ns,
                rate,
                feedback,
            });
            return;
        }
        let Some(duration_ns) = self.costs.duration(kind, batch, capacity) else {
            return;
        };
        let mut offers = [(0usize, 0.0); REQUEST_LANES];
        let mut count = 0;
        for slot in bits(mask) {
            let r = self.slots[slot].request.as_ref().unwrap();
            if kind == GraphKind::Vision && capacity < r.vision_patches[0] {
                continue;
            }
            offers[count] = (
                slot,
                self.lane_value(r, kind, capacity, duration_ns, values[slot]),
            );
            count += 1;
        }
        if count == 0 {
            return;
        }
        let selected = best_cohort::<REQUEST_LANES>(&offers[..count], batch);
        let expected = offers[..count]
            .iter()
            .filter(|(s, _)| selected & (1 << s) != 0)
            .map(|(_, v)| v)
            .sum();
        let drafts = if kind == GraphKind::Speculative { capacity - 1 } else { 0 };
        let packed = if kind == GraphKind::Speculative { batch * capacity } else { 0 };
        let feedback = !self.costs.is_fresh(cost::Key { drafts,
            kind, batch, tokens: capacity, prefill: 0, packed,
        })
            || !kind.pipelines()
            || bits(selected).any(|slot| {
                self.slots[slot].request.as_ref().unwrap().grammar_constrained
            });
        let (selected, rate) = self
            .continuation_candidate(
                kind,
                batch,
                duration_ns,
                &offers[..count],
                values,
                age_price,
            )
            .unwrap_or_else(|| (selected, ValueRate::score_with(duration_ns, expected, age_price, values)));
        output.push(Candidate { host_lengths: None, draft_tokens: drafts, packed_token_capacity: packed,
            kind,
            mask: selected,
            batch,
            capacity,
            prefill_capacity: 0,
            prefill_slot: None,
            work: 0,
            duration_ns,
            rate,
            feedback,
        });
    }

    pub(super) fn candidates(
        &self,
        output: &mut Vec<Candidate>,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
    ) {
        output.clear();
        self.mixed_candidates(output, values, age_price, false);
        self.packed_round_candidates(output, values, age_price, false);
        for kind in [
            GraphKind::Prefill,
            GraphKind::TerminalPrefill,
            GraphKind::ScoredPrefill,
            GraphKind::Vision,
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Snapshot,
            GraphKind::Resume,
            GraphKind::Decode,
        ] {
            let expected = if kind == GraphKind::TerminalPrefill {
                GraphKind::Prefill
            } else {
                kind
            };
            let mask = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(slot, entry)| {
                    entry
                        .request
                        .as_ref()
                        .filter(|r| self.eligible(r) && self.request_kind(r) == Some(expected))
                        .map(|_| 1u64 << slot)
                })
                .fold(0, |a, b| a | b);
            if mask == 0 {
                continue;
            }
            if kind.is_prefill() {
                for &capacity in self.prefill_catalog(kind) {
                    self.add_candidate(output, kind, 1, capacity, mask, values, age_price);
                }
            } else if kind == GraphKind::Vision {
                for &capacity in &self.capabilities.vision.patch_capacities {
                    self.add_candidate(output, kind, 1, capacity, mask, values, age_price);
                }
            } else if kind == GraphKind::Speculative {
                for &(batch, ref widths) in &self.speculative_catalog {
                    for &capacity in widths {
                        self.add_candidate(
                            output, kind, batch, capacity, mask, values, age_price,
                        );
                    }
                }
            } else {
                for &batch in self.costs.batches(kind) {
                    self.add_candidate(output, kind, batch, 1, mask, values, age_price);
                }
            }
        }
    }

    pub(super) fn mixed_candidates(
        &self,
        output: &mut Vec<Candidate>,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
        optimistic: bool,
    ) {
        let decode = if self.speculative_widths.is_empty() {
            GraphKind::Decode
        } else {
            GraphKind::Speculative
        };
        for &(batch, width, prefill) in &self.mixed_catalog {
            let Some(duration_ns) =
                self.costs
                    .shape_duration(GraphKind::Mixed, batch, width, prefill)
            else {
                continue;
            };
            let mut decoders = [(0usize, 0.0); REQUEST_LANES];
            let mut count = 0;
            let mut prompt: Option<(usize, f64)> = None;
            for (slot, entry) in self.slots.iter().enumerate() {
                let Some(r) = entry.request.as_ref().filter(|r| self.eligible(r)) else {
                    continue;
                };
                let kind = self.request_kind(r);
                match kind {
                    Some(GraphKind::Prefill)
                        if !r.deferred_prefill && self.prefill_work(r, prefill) > 0 =>
                    {
                        if duration_ns == 0 && self.mixed_catalog.iter().any(|&(b, w, smaller)| {
                            b == batch && w == width && smaller < prefill
                                && self.prefill_work(r, smaller) == self.prefill_work(r, prefill)
                        }) {
                            continue;
                        }
                        let value = self.lane_value(
                            r,
                            GraphKind::Prefill,
                            prefill,
                            duration_ns,
                            values[slot],
                        );
                        if prompt.is_none_or(|(_, best)| value > best) {
                            prompt = Some((slot, value));
                        }
                    }
                    Some(kind) if kind == decode => {
                        decoders[count] = (
                            slot,
                            if optimistic { values[slot].decode(self.optimistic_tokens(r, self.speculative_tokens(r, width)), duration_ns as f64 / 1e6) }
                            else { self.lane_value(r, decode, width, duration_ns, values[slot]) },
                        );
                        count += 1;
                    }
                    _ => {}
                }
            }
            for prompt in std::iter::once(None).chain(prompt.map(Some)) {
                if prompt.is_none() && duration_ns == 0
                    && self.mixed_catalog.iter().any(|&(b, w, smaller)| {
                        b == batch && w == width && smaller < prefill
                    })
                {
                    continue;
                }
                let mut mask = best_cohort::<REQUEST_LANES>(
                    &decoders[..count],
                    batch - usize::from(prompt.is_some()),
                );
                let mut expected = decoders[..count]
                    .iter()
                    .filter(|(s, _)| mask & (1 << s) != 0)
                    .map(|(_, v)| v)
                    .sum::<f64>();
                if let Some((slot, value)) = prompt {
                    mask |= 1 << slot;
                    expected += value;
                }
                if mask == 0 {
                    continue;
                }
                output.push(Candidate { host_lengths: None, draft_tokens: 0, packed_token_capacity: 0,
                    kind: GraphKind::Mixed,
                    mask,
                    batch,
                    capacity: width,
                    prefill_capacity: prefill,
                    prefill_slot: prompt.map(|(s, _)| s),
                    work: 0,
                    duration_ns,
                    rate: ValueRate::score_with(duration_ns, expected, age_price, values),
                    feedback: true,
                });
            }
        }
    }

    pub(super) fn select_plan(&self) -> Option<ScheduledPlan> {
        let _checkpoint_selections = self.checkpoint_planning_scope();
        if self.submissions.len() >= 2 || self.submissions.values().any(|s| s.requires_feedback) {
            return None;
        }
        let window = self.window_remaining()?;
        let (values, age_price, log_scale) = self.lane_values(window);
        let mut candidates = self.candidates.borrow_mut();
        self.candidates(&mut candidates, &values, age_price);
        let ordinary_count = self.prune_padding(&mut candidates);
        let compare = |a: &Candidate, b: &Candidate| {
            let last = |c: &Candidate| {
                bits(c.mask)
                    .map(|s| self.slots[s].request.as_ref().unwrap().last_use.0 as u128)
                    .sum::<u128>()
            };
            a.rate
                .compare(b.rate)
                .then(a.mask.count_ones().cmp(&b.mask.count_ones()))
                .then(last(b).cmp(&last(a)))
                .then(b.batch.cmp(&a.batch))
                .then(b.capacity.cmp(&a.capacity))
                .then(b.draft_tokens.cmp(&a.draft_tokens))
                .then_with(|| if a.packed_token_capacity != 0 && b.packed_token_capacity != 0 {
                    b.packed_token_capacity.cmp(&a.packed_token_capacity)
                } else { std::cmp::Ordering::Equal })
                .then(b.prefill_capacity.cmp(&a.prefill_capacity))
                .then(b.mask.cmp(&a.mask))
        };
        let ordinary = *candidates[..ordinary_count].iter().max_by(|a, b| compare(a, b))?;
        if ordinary.rate.duration_ns == 0 {
            return self.available_plan(ordinary, &values, age_price, log_scale, PlanOrigin::Discovery);
        }
        if self.refresh_ready() {
            let mut targets: Vec<_> = self.costs.stale_keys().filter(|key| *key != ordinary.cost_key())
                .map(|key| (self.costs.refresh_order(key), key)).collect();
            targets.sort_by_key(|(order, _)| *order);
            let mut best: Option<(u64, cost::Key, Candidate)> = None;
            let mut choices = Vec::new();
            for (order, target) in targets {
                if best.is_some_and(|(best_order, _, _)| best_order < order) { break; }
                choices.clear();
                choices.extend(candidates.iter().copied().filter(|candidate| {
                    if candidate.cost_key() != target {
                        return false;
                    }
                    if candidate.kind == GraphKind::Prefill {
                        let slot = bits(candidate.mask).next().unwrap();
                        let request = self.slots[slot].request.as_ref().unwrap();
                        let cut = self.checkpoint_cut(request);
                        let work = self.prefill_work_through(request, candidate.capacity, cut);
                        if self.resolve_prefill_kind(request, candidate.capacity, work, cut)
                            != GraphKind::Prefill
                            || self.prefill_requires_terminal_completion(request, cut)
                        {
                            return false;
                        }
                    }
                    true
                }));
                if let Some(candidate) = choices.iter().copied().max_by(compare) {
                    if best.is_none_or(|(_, _, previous)| compare(&candidate, &previous).is_gt()) {
                        best = Some((order, target, candidate));
                    }
                }
            }
            if let Some((_, target, candidate)) = best {
                return self.available_plan(candidate, &values, age_price, log_scale, PlanOrigin::RefreshStart(target));
            }
        }
        if self.refresh.acceptance_ready() && self.speculative_fixed_width.is_none() {
            if let Some(candidate) = self.acceptance_probe(ordinary, &values, age_price) {
                return self.available_plan(candidate, &values, age_price, log_scale, PlanOrigin::AcceptanceStart);
            }
        }
        self.available_plan(ordinary, &values, age_price, log_scale, PlanOrigin::Ordinary)
    }

    pub(super) fn available_plan(
        &self,
        mut candidate: Candidate,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
        log_scale: f64,
        mut origin: PlanOrigin,
    ) -> Option<ScheduledPlan> {
        if (candidate.kind.is_prefill() || candidate.prefill_slot.is_some())
            && matches!(origin, PlanOrigin::Ordinary | PlanOrigin::Discovery)
        {
            let slot = candidate.prefill_slot.unwrap_or_else(|| bits(candidate.mask).next().unwrap());
            let request = self.slots[slot].request.as_ref().unwrap();
            let (capacity, work) = if candidate.kind == GraphKind::Mixed {
                (candidate.prefill_capacity, self.prefill_work(request, candidate.prefill_capacity))
            } else {
                (candidate.capacity, candidate.work)
            };
            let cut = self.checkpoint_cut(request);
            let actual_work = self.prefill_work_through(request, capacity, cut);
            let kind_changed = candidate.kind != GraphKind::Mixed
                && (self.resolve_prefill_kind(request, capacity, actual_work, cut) != candidate.kind
                    || (candidate.kind == GraphKind::Prefill
                        && self.prefill_requires_terminal_completion(request, cut)));
            if actual_work != work || kind_changed {
                if let Some(resized) =
                    self.resize_prefill(candidate, request, cut, values, age_price)
                {
                    candidate = resized;
                    origin = if candidate.duration_ns == 0 {
                        PlanOrigin::Discovery
                    } else {
                        PlanOrigin::Ordinary
                    };
                }
            }
        }
        let plan = self.materialize(candidate, log_scale, origin);
        // A winning feedback operation drains the queue instead of yielding to
        // lower-value work that would keep its execution window occupied.
        if self.checkpoint_anchor_waiting(&plan.checkpoint_plans)
            || (self.plan_requires_feedback(&plan) && !self.submissions.is_empty()) {
            return None;
        }
        Some(plan)
    }

    fn resize_prefill(
        &self,
        mut candidate: Candidate,
        request: &LiveRequest,
        cut: Option<usize>,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
    ) -> Option<Candidate> {
        let mixed = candidate.kind == GraphKind::Mixed;
        let (kind, capacity, prefill, work) = if mixed {
            let catalog = self.mixed_catalog.iter()
                .filter(|&&(batch, width, _)| batch == candidate.batch && width == candidate.capacity)
                .map(|&(_, _, prefill)| prefill);
            let work = self.prefill_work_through(request, catalog.clone().max()?, cut);
            let prefill = catalog.filter(|&capacity| capacity >= work).min()?;
            (candidate.kind, candidate.capacity, prefill, work)
        } else {
            let catalog = self.effective_prefill_catalog(request, request.prefill_kind(), cut);
            let work = self.prefill_work_through(request, *catalog.last()?, cut);
            let capacity = *catalog.iter().find(|&&capacity| capacity >= work)?;
            let kind = self.resolve_prefill_kind(request, capacity, work, cut);
            (kind, capacity, 0, work)
        };
        let duration_ns = if mixed {
            self.costs.shape_duration(kind, candidate.batch, capacity, prefill)?
        } else {
            self.costs.prefill_duration(kind, capacity, work, request.scheduled_consumed)?
        };
        candidate.kind = kind;
        candidate.capacity = capacity;
        candidate.prefill_capacity = prefill;
        candidate.work = work;
        candidate.duration_ns = duration_ns;
        candidate.feedback = !kind.pipelines();
        let slot = request.handle.slot as usize;
        let kind = if mixed { GraphKind::Prefill } else { candidate.kind };
        let mut expected = self.lane_value_for_tokens(request, kind, work, duration_ns, values[slot]);
        if mixed {
            let decode = if self.speculative_widths.is_empty() { GraphKind::Decode } else { GraphKind::Speculative };
            expected += bits(candidate.mask & !(1 << slot)).map(|slot| {
                self.lane_value(self.slots[slot].request.as_ref().unwrap(), decode,
                    candidate.capacity, duration_ns, values[slot])
            }).sum::<f64>();
        }
        candidate.rate = ValueRate::score_with(
            duration_ns,
            expected,
            age_price,
            values,
        );
        Some(candidate)
    }

    fn materialize(
        &self,
        candidate: Candidate,
        log_scale: f64,
        origin: PlanOrigin,
    ) -> ScheduledPlan {
        let lengths = (candidate.packed_token_capacity != 0).then(||
            candidate.host_lengths.unwrap_or_else(||
                self.round_lengths_optimistic(candidate.mask, candidate.batch, candidate.draft_tokens,
                    candidate.capacity, candidate.packed_token_capacity, origin.is_acceptance())));
        let mut lanes = Vec::with_capacity(candidate.mask.count_ones() as usize);
        let mut epochs = Vec::with_capacity(lanes.capacity());
        for slot in bits(candidate.mask) {
            let r = self.slots[slot].request.as_ref().unwrap();
            let kind = if candidate.kind != GraphKind::Mixed {
                candidate.kind
            } else if candidate.prefill_slot == Some(slot) {
                GraphKind::Prefill
            } else if self.speculative_widths.is_empty() {
                GraphKind::Decode
            } else {
                GraphKind::Speculative
            };
            epochs.push(r.epoch);
            lanes.push(ScheduledLane {
                request: r.handle,
                start_position: r.scheduled_consumed,
                tokens: if kind.is_prefill() {
                    let capacity = if candidate.kind == GraphKind::Mixed {
                        candidate.prefill_capacity
                    } else {
                        candidate.capacity
                    };
                    let cut = self.checkpoint_cut(r);
                    self.prefill_work_through(r, capacity, cut)
                } else {
                    if candidate.packed_token_capacity != 0 {
                        lengths.as_ref().unwrap()[slot]
                    } else { self.lane_tokens(r, kind, candidate.capacity) }
                },
            });
        }
        let mut plan = ScheduledPlan {
            checkpoint_plans: Vec::new(),
            origin,
            selected_cost: self.selected_cost(candidate.cost_key()),
            owner: self.plan_owner.clone(),
            epochs,
            estimated_duration_ns: candidate.duration_ns,
            selection_value_rate: candidate.rate.score,
            selection_log_scale: log_scale,
            step: ScheduledStep { draft_tokens: candidate.draft_tokens, packed_token_capacity: candidate.packed_token_capacity,
                kind: candidate.kind,
                batch_capacity: candidate.batch,
                token_capacity: candidate.capacity,
                mixed: (candidate.kind == GraphKind::Mixed).then(|| MixedStep {
                    prefill_capacity: candidate.prefill_capacity,
                    prefill_row: candidate
                        .prefill_slot
                        .map(|s| (candidate.mask & ((1u64 << s) - 1)).count_ones() as usize),
                    speculative: !self.speculative_widths.is_empty(),
                }),
                lanes,
                requires_feedback: candidate.feedback,
            },
        };
        plan.checkpoint_plans = self.plan_checkpoints(&plan.step);
        plan.step.requires_feedback = self.plan_requires_feedback(&plan);
        plan
    }

    #[cfg(test)]
    pub(crate) fn phase_plan(
        &self,
        kind: GraphKind,
        request: Option<RequestHandle>,
    ) -> ScheduledPlan {
        let _checkpoint_selections = self.checkpoint_planning_scope();
        let (values, age_price, scale) = self.lane_values(0);
        let expected = if kind == GraphKind::TerminalPrefill {
            GraphKind::Prefill
        } else {
            kind
        };
        let mask = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(slot, entry)| {
                entry
                    .request
                    .as_ref()
                    .filter(|r| {
                        self.eligible(r)
                            && self.request_kind(r) == Some(expected)
                            && request.is_none_or(|h| h == r.handle)
                    })
                    .map(|_| 1u64 << slot)
            })
            .fold(0, |a, b| a | b);
        let mut candidates = Vec::new();
        if kind.is_prefill() {
            for &capacity in self.prefill_catalog(kind) {
                self.add_candidate(&mut candidates, kind, 1, capacity, mask, &values, age_price);
            }
        } else {
            for &batch in self.costs.batches(kind) {
                self.add_candidate(&mut candidates, kind, batch, 1, mask, &values, age_price);
            }
        }
        let candidate = *candidates
            .iter()
            .max_by(|a, b| {
                a.rate
                    .compare(b.rate)
                    .then(a.mask.count_ones().cmp(&b.mask.count_ones()))
                    .then(b.batch.cmp(&a.batch))
            })
            .expect("requested lifecycle operation must be feasible");
        let origin = if candidate.rate.duration_ns == 0 { PlanOrigin::Discovery } else { PlanOrigin::Ordinary };
        self.materialize(candidate, scale, origin)
    }
}

pub(super) fn terminal_cleanup(request: &LiveRequest) -> bool {
    request.phase == RequestPhase::Snapshot
        && request.boundary_capture.is_none_or(|capture| {
            matches!(
                capture.resume,
                RequestPhase::Snapshot | RequestPhase::Finishing
            )
        })
}

pub(super) fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let slot = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(slot)
    })
}

pub(super) fn scratch() -> std::cell::RefCell<Vec<Candidate>> {
    std::cell::RefCell::new(Vec::new())
}
