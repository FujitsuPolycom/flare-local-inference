/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Useful-work rates, proportional-fair service prices, and decode-age value.

/// Marginal service price divided by its fairness coefficient, in log form.
#[derive(Clone, Copy, Debug)]
pub(super) struct ServicePrice {
    log_inverse_rate: f64,
}

impl ServicePrice {
    pub fn initial(rate: f64) -> Self {
        assert!(rate.is_finite() && rate > 0.0);
        Self {
            log_inverse_rate: -rate.ln(),
        }
    }

    pub fn log_price(&self, coefficient: f64) -> f64 {
        debug_assert!(coefficient >= 0.0);
        coefficient.ln() + self.log_inverse_rate
    }

    /// Smoothed physical service rate (`exp(-log_inverse_rate)`), in units per ms.
    pub fn rate_per_ms(&self) -> f64 {
        (-self.log_inverse_rate).exp()
    }

    /// Rescales a stored physical price when a request's feasible rate changes
    /// across prefill chunks, preserving its normalized GPU-time share `p * m`.
    pub fn rebase(&mut self, previous_rate: f64, current_rate: f64) {
        debug_assert!(previous_rate.is_finite() && previous_rate > 0.0);
        debug_assert!(current_rate.is_finite() && current_rate > 0.0);
        if current_rate != previous_rate {
            self.log_inverse_rate += (previous_rate / current_rate).ln();
        }
    }

    /// Caps a stored physical price when feasible rate increases across a phase
    /// boundary (such as a short padded prefill tail entering decode), preventing
    /// normalized GPU-time share `p * m` from inflating above its pre-transition value.
    pub fn rebase_upward(&mut self, previous_rate: f64, current_rate: f64) {
        debug_assert!(previous_rate.is_finite() && previous_rate > 0.0);
        debug_assert!(current_rate.is_finite() && current_rate > 0.0);
        if current_rate > previous_rate {
            self.log_inverse_rate += (previous_rate / current_rate).ln();
        }
    }

    /// Integrate dp/dt = (f - p*y)/(m*tau) for physical service rate y.
    /// An unserved request's price grows linearly with occupied elapsed time.
    pub fn observe(
        &mut self,
        duration_ms: f64,
        delivered: f64,
        maximum_rate: f64,
        adaptation_ms: f64,
    ) {
        debug_assert!(duration_ms.is_finite() && duration_ms > 0.0);
        debug_assert!(delivered.is_finite() && delivered >= 0.0);
        debug_assert!(maximum_rate.is_finite() && maximum_rate > 0.0);
        debug_assert!(adaptation_ms.is_finite() && adaptation_ms > 0.0);
        let mut previous = self.log_inverse_rate;
        let incoming = if delivered > 0.0 {
            let normalized = delivered / maximum_rate;
            let decay = normalized / adaptation_ms;
            previous -= decay;
            (-(-decay).exp_m1()).ln() + duration_ms.ln() - delivered.ln()
        } else {
            duration_ms.ln() - adaptation_ms.ln() - maximum_rate.ln()
        };
        let maximum = previous.max(incoming);
        self.log_inverse_rate =
            maximum + ((previous - maximum).exp() + (incoming - maximum).exp()).ln();
    }
}

/// Values share one positive scaling factor across all candidates in a plan.
/// `delivery` is a served-time fairness price (value per served millisecond);
/// `reference_delivery_ms` is the expected excluded wait per served round `sigma_i`.
/// Analytical integral of the cubic overshoot guard over `[start_age_ms, end_age_ms]`:
/// `0.6 * B^2 * (max(0, end/B - 1)^4 - max(0, start/B - 1)^4) / 4`.
#[inline]
pub(super) fn cubic_overshoot_integral(
    start_age_ms: f64,
    end_age_ms: f64,
    guard_budget_ms: f64,
) -> f64 {
    if !guard_budget_ms.is_finite() || guard_budget_ms <= 0.0 || end_age_ms <= start_age_ms {
        return 0.0;
    }
    let u0 = (start_age_ms / guard_budget_ms - 1.0).max(0.0);
    let u1 = (end_age_ms / guard_budget_ms - 1.0).max(0.0);
    if u1 <= u0 {
        return 0.0;
    }
    let integral = 0.6 * guard_budget_ms * guard_budget_ms * (u1.powi(4) - u0.powi(4)) / 4.0;
    if integral.is_finite() { integral } else { 0.0 }
}

/// Milliseconds of `[start_age_ms, end_age_ms]` spent past `budget_ms`:
/// `max(0, end - budget) - max(0, start - budget)`.
#[inline]
pub(super) fn linear_overshoot_ms(
    start_age_ms: f64,
    end_age_ms: f64,
    budget_ms: f64,
) -> f64 {
    if !start_age_ms.is_finite()
        || !end_age_ms.is_finite()
        || !budget_ms.is_finite()
        || budget_ms <= 0.0
        || end_age_ms <= start_age_ms
    {
        return 0.0;
    }
    let o0 = (start_age_ms - budget_ms).max(0.0);
    let o1 = (end_age_ms - budget_ms).max(0.0);
    let ms = o1 - o0;
    if ms.is_finite() && ms > 0.0 { ms } else { 0.0 }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct LaneValue {
    pub prefill_token: f64,
    pub coalesce_per_ms: f64,
    pub coalesce_before_ms: f64,
    pub output_token: f64,
    pub delivery: f64,
    pub terminal: f64,
    pub age_price: f64,
    pub age_ms: f64,
    pub reference_delivery_ms: f64,
    pub guard_budget_ms: f64,
    pub floor_budget_ms: f64,
    pub relaxed_fairness_per_ms: f64,
}

impl LaneValue {
    pub fn prefill(&self, consumed: usize, first_output: bool) -> f64 {
        self.prefill_token * consumed as f64 + self.output_token * f64::from(first_output)
    }

    pub fn prefill_with_coalescing(
        &self,
        consumed: usize,
        first_output: bool,
        coalescing_delta_ms: f64,
    ) -> f64 {
        self.prefill(consumed, first_output) + self.coalesce_per_ms * coalescing_delta_ms
    }

    pub fn decode(&self, expected_output: f64, duration_ms: f64) -> f64 {
        self.decode_within(expected_output, 0.0, duration_ms)
    }

    /// Decode value when the lane waits during `[0, preceding_ms]` and is served
    /// during `[preceding_ms, horizon_ms]`.
    pub fn decode_within(
        &self,
        expected_output: f64,
        preceding_ms: f64,
        horizon_ms: f64,
    ) -> f64 {
        debug_assert!(horizon_ms == 0.0 || preceding_ms <= horizon_ms);
        let service_ms = (horizon_ms - preceding_ms).max(0.0);
        let mut value = self.output_token * expected_output
            + self.delivery * service_ms
            + self.age_price * self.reference_delivery_ms * (self.age_ms + horizon_ms);
        if service_ms > 0.0 {
            // Only excluded lanes pay waiting age; serving removes waiting during service_ms.
            value += self.age_price
                * service_ms
                * (self.age_ms + (horizon_ms + preceding_ms) / 2.0);
            if self.guard_budget_ms > 0.0 {
                value += self.age_price
                    * cubic_overshoot_integral(
                        self.age_ms + preceding_ms,
                        self.age_ms + horizon_ms,
                        self.guard_budget_ms,
                    );
            }
            if self.floor_budget_ms > 0.0 && self.relaxed_fairness_per_ms > 0.0 {
                value += 2.0
                    * self.relaxed_fairness_per_ms
                    * linear_overshoot_ms(
                        self.age_ms + preceding_ms,
                        self.age_ms + horizon_ms,
                        self.floor_budget_ms,
                    );
            }
        }
        value
    }

    pub fn finish(&self, completion_ms: f64, horizon_ms: f64) -> f64 {
        debug_assert!(horizon_ms == 0.0 || completion_ms <= horizon_ms);
        let mut value = self.terminal
            + self.age_price * self.reference_delivery_ms * (self.age_ms + horizon_ms);
        if horizon_ms > 0.0 {
            // A selected terminal row is being retired and then absent, so it is never excluded.
            value += self.age_price * horizon_ms * (self.age_ms + horizon_ms / 2.0);
        }
        value
    }
}

/// Expected net value per time, up to terms common to every candidate.
/// Zero duration marks an optimistic exploration candidate, not a divisor.
#[derive(Clone, Copy, Debug)]
pub(super) struct ValueRate {
    pub duration_ns: u64,
    pub score: f64,
}

impl ValueRate {
    pub fn new(duration_ns: u64, expected_value: f64, decode_age_price: f64) -> Self {
        let duration_ms = duration_ns as f64 / 1e6;
        Self {
            duration_ns,
            score: if duration_ns == 0 {
                expected_value
            } else {
                expected_value / duration_ms - decode_age_price * duration_ms / 2.0
            },
        }
    }

    pub fn score_with<const N: usize>(
        duration_ns: u64,
        expected_value: f64,
        decode_age_price: f64,
        values: &[LaneValue; N],
    ) -> Self {
        if duration_ns == 0 {
            return Self::new(0, expected_value, decode_age_price);
        }
        let duration_ms = duration_ns as f64 / 1e6;
        let mut overshoot = 0.0;
        for value in values {
            if value.guard_budget_ms > 0.0 && value.age_price > 0.0 {
                overshoot += value.age_price
                    * cubic_overshoot_integral(
                        value.age_ms,
                        value.age_ms + duration_ms,
                        value.guard_budget_ms,
                    );
            }
            if value.floor_budget_ms > 0.0 && value.relaxed_fairness_per_ms > 0.0 {
                overshoot += 2.0
                    * value.relaxed_fairness_per_ms
                    * linear_overshoot_ms(
                        value.age_ms,
                        value.age_ms + duration_ms,
                        value.floor_budget_ms,
                    );
            }
        }
        Self::new(duration_ns, expected_value - overshoot, decode_age_price)
    }

    pub fn compare(self, other: Self) -> std::cmp::Ordering {
        (self.duration_ns == 0)
            .cmp(&(other.duration_ns == 0))
            .then_with(|| self.score.total_cmp(&other.score))
            .then_with(|| other.duration_ns.cmp(&self.duration_ns))
    }
}

/// Retain the largest nonnegative lane values for a fixed physical graph.
/// All excluded-lane waiting costs are common to cohorts of that graph.
pub(super) fn best_cohort<const N: usize>(offers: &[(usize, f64)], capacity: usize) -> u64 {
    debug_assert!(offers.len() <= N && capacity > 0);
    let mut selected = [(0usize, f64::NEG_INFINITY); N];
    let limit = capacity.min(N);
    let mut count = 0;
    for &(slot, value) in offers {
        debug_assert!(slot < 64 && value.is_finite() && value >= 0.0);
        let insertion = selected[..count]
            .iter()
            .position(|&(existing, score)| value > score || (value == score && slot < existing))
            .unwrap_or(count);
        if insertion < limit {
            let last = count.min(limit - 1);
            selected.copy_within(insertion..last, insertion + 1);
            selected[insertion] = (slot, value);
            count = (count + 1).min(limit);
        }
    }
    selected[..count]
        .iter()
        .fold(0, |mask, (slot, _)| mask | (1 << slot))
}

/// Maximize additive value across two fixed graph capacities. Preparing rows
/// deliver in the second graph; finishing rows deliver in the first graph.
pub(super) fn best_two_stage_cohort<const N: usize>(
    preparing: &[(usize, f64)],
    ready: &[(usize, f64)],
    finishing: &[(usize, f64)],
    preparation_capacity: usize,
    execution_capacity: usize,
    minimum_preparing: usize,
) -> Option<(u64, u64, f64)> {
    fn prefixes<const N: usize>(offers: &[(usize, f64)]) -> [(u64, f64); N] {
        debug_assert!(offers.len() <= N);
        let mut rows = [(0, 0.0); N];
        rows[..offers.len()].copy_from_slice(offers);
        rows[..offers.len()].sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut prefixes = [(0, 0.0); N];
        let mut prefix = (0, 0.0);
        for (i, &(slot, value)) in rows[..offers.len()].iter().enumerate() {
            debug_assert!(slot < 64 && value.is_finite() && value >= 0.0);
            prefix.0 |= 1 << slot;
            prefix.1 += value;
            prefixes[i] = prefix;
        }
        prefixes
    }
    let prepared = prefixes::<N>(preparing);
    let runnable = prefixes::<N>(ready);
    let terminal = prefixes::<N>(finishing);
    let prefix =
        |rows: &[(u64, f64); N], count: usize| count.checked_sub(1).map_or((0, 0.0), |i| rows[i]);
    let mut best: Option<(u64, u64, f64)> = None;
    for count in minimum_preparing
        ..=preparing
            .len()
            .min(preparation_capacity)
            .min(execution_capacity)
    {
        let (unlocked, a) = prefix(&prepared, count);
        let (ready, b) = prefix(&runnable, ready.len().min(execution_capacity - count));
        let (finished, c) = prefix(&terminal, finishing.len().min(preparation_capacity - count));
        let candidate = (unlocked | finished, unlocked | ready, a + b + c);
        if best.is_none_or(|old| {
            candidate.2.total_cmp(&old.2).is_gt()
                || (candidate.2 == old.2 && candidate.0.count_ones() > old.0.count_ones())
        }) {
            best = Some(candidate);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observed_service_integrates_the_entropy_dual_flow() {
        let mut rate = ServicePrice::initial(5.0);
        rate.observe(20.0, 60.0, 10.0, 100.0);
        let expected = (-0.06f64).exp() / 5.0 + -(-0.06f64).exp_m1() / 3.0;
        assert!((rate.log_inverse_rate.exp() - expected).abs() < 1e-12);
        let before = rate.log_price(3.0).exp();
        rate.observe(200.0, 0.0, 10.0, 100.0);
        assert!((rate.log_price(3.0).exp() - before - 0.6).abs() < 1e-12);
    }

    #[test]
    fn equal_rate_intervals_compose_without_launch_count_bias() {
        let mut whole = ServicePrice::initial(10.0 / 3.0);
        let mut pieces = whole;
        whole.observe(60.0, 120.0, 10.0, 100.0);
        for dt in [3.0, 7.0, 19.0, 31.0] {
            pieces.observe(dt, 2.0 * dt, 10.0, 100.0);
        }
        assert!((whole.log_inverse_rate - pieces.log_inverse_rate).abs() < 1e-12);
    }

    #[test]
    fn long_stalls_do_not_underflow_the_rate_history() {
        let mut rate = ServicePrice::initial(5.0);
        rate.observe(100_000.0, 0.0, 10.0, 100.0);
        assert!(rate.log_price(4.0).is_finite());
        rate.observe(30.0, 8.0, 10.0, 100.0);
        assert!(rate.log_inverse_rate.is_finite());
        assert!(rate.log_price(4.0) < 10.0);
    }

    #[test]
    fn rebase_and_rebase_upward_preserve_and_cap_normalized_price() {
        let mut price = ServicePrice::initial(50.0);
        let normalized_before = price.log_price(2.0).exp() * 50.0;
        price.rebase(50.0, 2.5);
        assert!((price.log_price(2.0).exp() * 2.5 - normalized_before).abs() < 1e-12);
        price.rebase(2.5, 10.0);
        assert!((price.log_price(2.0).exp() * 10.0 - normalized_before).abs() < 1e-12);

        let unchanged = price.log_inverse_rate;
        price.rebase(10.0, 10.0);
        assert_eq!(price.log_inverse_rate, unchanged);

        // rebase_upward caps upward rate jumps without inflating normalized share,
        // and leaves equal or downward rate transitions unchanged.
        price.rebase_upward(10.0, 40.0);
        assert!((price.log_price(2.0).exp() * 40.0 - normalized_before).abs() < 1e-12);
        let after_cap = price.log_inverse_rate;
        price.rebase_upward(40.0, 40.0);
        assert_eq!(price.log_inverse_rate, after_cap);
        price.rebase_upward(40.0, 5.0);
        assert_eq!(price.log_inverse_rate, after_cap);
    }

    #[test]
    fn efficient_long_graphs_remain_candidates() {
        let narrow = ValueRate::new(17_300_000, 3.0 * 64.0, 0.0);
        let wide = ValueRate::new(30_000_000, 8.0 * 64.0, 0.0);
        assert!(wide.compare(narrow).is_gt());
    }

    #[test]
    fn unknown_costs_compete_by_useful_value() {
        let known = ValueRate::new(1, 100.0, 0.0);
        let unknown_small = ValueRate::new(0, 64.0, 0.0);
        let unknown_large = ValueRate::new(0, 4096.0, 0.0);
        assert!(unknown_small.compare(known).is_gt());
        assert!(unknown_large.compare(unknown_small).is_gt());
    }

    #[test]
    fn pure_prefill_and_decode_wait_use_the_same_value_rate() {
        let small = |price| ValueRate::new(8_000_000, 512.0, price);
        let large = |price| ValueRate::new(62_000_000, 4096.0, price);
        assert!(large(0.0).compare(small(0.0)).is_gt());
        assert!(small(4.0 * 0.04).compare(large(4.0 * 0.04)).is_gt());
    }

    #[test]
    fn age_value_counts_a_delivery_once_per_burst() {
        let value = LaneValue {
            output_token: 64.0,
            delivery: 2.0,
            age_price: 0.1,
            age_ms: 500.0,
            reference_delivery_ms: 30.0,
            ..Default::default()
        };
        assert_eq!(
            value.decode(8.0, 30.0) - value.decode(1.0, 30.0),
            7.0 * 64.0
        );
    }

    #[test]
    fn completion_inside_a_sequence_matches_integrated_age_and_continuation() {
        let terminal = LaneValue {
            terminal: 256.0,
            age_price: 0.2,
            age_ms: 13.0,
            reference_delivery_ms: 41.0,
            ..Default::default()
        };
        let continuing = LaneValue {
            output_token: 64.0,
            delivery: 6.0,
            age_price: 0.3,
            age_ms: 29.0,
            reference_delivery_ms: 27.0,
            ..Default::default()
        };
        let excluded = LaneValue {
            age_price: 0.4,
            age_ms: 17.0,
            reference_delivery_ms: 19.0,
            ..Default::default()
        };
        let total = 6.0;
        let total_age_price = terminal.age_price + continuing.age_price + excluded.age_price;
        for finish in [0.0, 1.0, 3.0, 6.0] {
            let value =
                terminal.finish(finish, total) + continuing.decode_within(8.0, finish, total);
            let selected = ValueRate::new(6_000_000, value, total_age_price).score;
            let mut reward = 256.0 + 6.0 * (total - finish) + 8.0 * 64.0;
            let mut potential = 0.0;
            // Selected terminal lane is never excluded; continuing lane waits only during [0, finish].
            potential += terminal.age_price * terminal.reference_delivery_ms * terminal.age_ms;
            reward -= continuing.age_price * (continuing.age_ms * finish + finish * finish / 2.0);
            potential +=
                continuing.age_price * continuing.reference_delivery_ms * continuing.age_ms;
            // Excluded lane waits for the full horizon and advances its continuation age by total.
            reward -= excluded.age_price * (excluded.age_ms * total + total * total / 2.0);
            potential -= excluded.age_price * excluded.reference_delivery_ms * total;
            let common: f64 = [terminal, continuing, excluded]
                .into_iter()
                .map(|lane| lane.age_price * (lane.age_ms + lane.reference_delivery_ms))
                .sum();
            assert!((selected - (reward + potential) / total - common).abs() < 1e-12);
        }
    }

    #[test]
    fn prefill_tail_counts_consumed_tokens_and_one_first_output() {
        let value = LaneValue {
            prefill_token: 1.0,
            output_token: 64.0,
            ..Default::default()
        };
        assert_eq!(value.prefill(64, true), 128.0);
        let small = ValueRate::new(3_000_000, value.prefill(64, true), 0.0);
        let padded = ValueRate::new(66_000_000, value.prefill(64, true), 0.0);
        assert!(small.compare(padded).is_gt());
    }

    #[test]
    fn cohort_matches_exhaustive_subsets_for_sixteen_requests() {
        let offers: [_; 16] = std::array::from_fn(|i| (i, ((i * 7 + 3) % 17) as f64));
        for capacity in [1, 2, 4, 8, 16] {
            let score = |mask: u64| {
                offers
                    .iter()
                    .filter(|(i, _)| mask & (1 << i) != 0)
                    .map(|(_, v)| v)
                    .sum::<f64>()
            };
            let selected = best_cohort::<16>(&offers, capacity);
            let exhaustive = (1u64..1 << 16)
                .filter(|mask| mask.count_ones() as usize <= capacity)
                .map(score)
                .fold(0.0, f64::max);
            assert_eq!(score(selected), exhaustive);
        }
    }

    #[test]
    fn physical_padding_adds_neither_lanes_nor_work() {
        assert_eq!(
            best_cohort::<16>(&[(7, 9.0), (2, 1.0)], 16),
            (1 << 7) | (1 << 2)
        );
        assert_eq!(best_cohort::<16>(&[(7, 9.0), (2, 9.0)], 1), 1 << 2);
        assert_eq!(best_cohort::<16>(&[], 1), 0);
    }

    #[test]
    fn two_stage_cohorts_match_exhaustive_preparation_and_execution_subsets() {
        for minimum in [0, 1] {
            for seed in 0..16 {
                let offers: [_; 7] =
                    std::array::from_fn(|i| (i, ((i * 17 + seed * 11) % 23) as f64));
                for preparation_capacity in 1..=4 {
                    for execution_capacity in 1..=6 {
                        let (first, second, value) = best_two_stage_cohort::<16>(
                            &offers[..3],
                            &offers[3..6],
                            &offers[6..],
                            preparation_capacity,
                            execution_capacity,
                            minimum,
                        )
                        .unwrap();
                        assert!(first.count_ones() as usize <= preparation_capacity);
                        assert!(second.count_ones() as usize <= execution_capacity);
                        assert_eq!(second & 7 & !first, 0);
                        assert!((second & 7).count_ones() as usize >= minimum);
                        let mut exhaustive = 0.0f64;
                        for subset in 0u64..16 {
                            let prepared = subset & 7 | (subset & 8) << 3;
                            if prepared.count_ones() as usize > preparation_capacity {
                                continue;
                            }
                            for executed in 0u64..64 {
                                if executed.count_ones() as usize > execution_capacity
                                    || ((executed & 7).count_ones() as usize) < minimum
                                    || executed & 7 & !prepared != 0
                                {
                                    continue;
                                }
                                let selected = executed | (prepared & 64);
                                let score = offers
                                    .iter()
                                    .filter(|(s, _)| selected & (1 << s) != 0)
                                    .map(|(_, v)| v)
                                    .sum::<f64>();
                                exhaustive = exhaustive.max(score);
                            }
                        }
                        assert_eq!(value, exhaustive);
                    }
                }
            }
        }
        assert!(best_two_stage_cohort::<16>(&[], &[(0, 1.0)], &[], 1, 1, 1).is_none());
    }

    #[test]
    fn service_price_rate_per_ms_tracks_smoothed_physical_rate() {
        let mut price = ServicePrice::initial(0.10);
        assert!((price.rate_per_ms() - 0.10).abs() < 1e-12);
        price.observe(20.0, 2.0, 0.2, 100.0);
        assert!((price.rate_per_ms() - 0.10).abs() < 1e-12);
        price.observe(500.0, 0.0, 0.2, 100.0);
        assert!(price.rate_per_ms() < 0.05 && price.rate_per_ms() > 0.0);
    }

    #[test]
    fn cubic_overshoot_guard_is_monotone_finite_and_refunded_for_served_lanes() {
        let b = 70.2;
        // Below B_guard, cubic overshoot vanishes identically.
        assert_eq!(cubic_overshoot_integral(0.0, 70.2, b), 0.0);
        assert_eq!(cubic_overshoot_integral(10.0, 50.0, b), 0.0);
        assert_eq!(cubic_overshoot_integral(100.0, 100.0, b), 0.0);
        assert_eq!(cubic_overshoot_integral(100.0, 150.0, 0.0), 0.0);
        assert_eq!(cubic_overshoot_integral(100.0, 150.0, f64::NAN), 0.0);

        // Above B_guard, matches exact analytical formula and grows strictly monotonically.
        let i1 = cubic_overshoot_integral(0.0, 140.4, b);
        let expected_i1 = 0.6 * b * b * 1.0_f64.powi(4) / 4.0;
        assert!((i1 - expected_i1).abs() < 1e-12, "i1={i1}, expected={expected_i1}");
        let i2 = cubic_overshoot_integral(0.0, 210.6, b);
        assert!(i2 > i1 && i2.is_finite());

        // Additive across contiguous sub-intervals [a, m] + [m, c] == [a, c].
        let part1 = cubic_overshoot_integral(50.0, 110.0, b);
        let part2 = cubic_overshoot_integral(110.0, 180.0, b);
        let whole = cubic_overshoot_integral(50.0, 180.0, b);
        assert!((part1 + part2 - whole).abs() < 1e-9);

        // Single-stage served lane gets exact refund cancelling ValueRate::score_with penalty;
        // excluded lane retains full overshoot penalty.
        let mut values = [LaneValue::default(); 2];
        values[0] = LaneValue {
            output_token: 64.0,
            delivery: 4.0,
            age_price: 0.1,
            age_ms: 80.0,
            reference_delivery_ms: 20.0,
            guard_budget_ms: b,
            ..Default::default()
        };
        let dur_ns = 100_000_000u64; // 100 ms -> age 80..180 ms
        let dur_ms = 100.0;
        let expected_overshoot = 0.1 * cubic_overshoot_integral(80.0, 180.0, b);
        assert!(expected_overshoot > 0.0);

        // Excluded candidate (prefill lane 1 only): score_with subtracts overshoot / dur_ms.
        let excl_guarded = ValueRate::score_with(dur_ns, 500.0, 0.1, &values).score;
        let excl_linear = ValueRate::new(dur_ns, 500.0, 0.1).score;
        assert!(
            ((excl_linear - excl_guarded) - expected_overshoot / dur_ms).abs() < 1e-12,
            "excluded penalty mismatch"
        );

        // Served lane 0: decode_within refunds exact overshoot so net score equals unguarded linear score.
        let mut linear_lane = values[0];
        linear_lane.guard_budget_ms = 0.0;
        let served_guarded = ValueRate::score_with(dur_ns, values[0].decode(2.0, dur_ms), 0.1, &values).score;
        let served_linear = ValueRate::new(dur_ns, linear_lane.decode(2.0, dur_ms), 0.1).score;
        assert!(
            (served_guarded - served_linear).abs() < 1e-12,
            "served_guarded={served_guarded} != served_linear={served_linear}"
        );

        // Two-stage sequence [0, 40ms] wait + [40ms, 100ms] decode refunds only [40ms, 100ms].
        let two_stage_guarded = ValueRate::score_with(
            dur_ns,
            values[0].decode_within(2.0, 40.0, dur_ms),
            0.1,
            &values,
        ).score;
        let two_stage_linear = ValueRate::new(
            dur_ns,
            linear_lane.decode_within(2.0, 40.0, dur_ms),
            0.1,
        ).score;
        let wait_only = 0.1 * cubic_overshoot_integral(80.0, 120.0, b);
        assert!(
            ((two_stage_linear - two_stage_guarded) - wait_only / dur_ms).abs() < 1e-12
        );
    }

    #[test]
    fn linear_overshoot_clawback_is_additive_finite_and_refunded_for_served_lanes() {
        let t_floor = 220.0;
        assert_eq!(linear_overshoot_ms(0.0, 220.0, t_floor), 0.0);
        assert_eq!(linear_overshoot_ms(50.0, 180.0, t_floor), 0.0);
        assert_eq!(linear_overshoot_ms(250.0, 250.0, t_floor), 0.0);
        assert_eq!(linear_overshoot_ms(0.0, 300.0, 0.0), 0.0);
        assert_eq!(linear_overshoot_ms(f64::NAN, 300.0, t_floor), 0.0);
        assert_eq!(linear_overshoot_ms(0.0, f64::INFINITY, t_floor), 0.0);

        assert!((linear_overshoot_ms(0.0, 370.0, t_floor) - 150.0).abs() < 1e-12);
        let p1 = linear_overshoot_ms(100.0, 260.0, t_floor);
        let p2 = linear_overshoot_ms(260.0, 440.0, t_floor);
        let whole = linear_overshoot_ms(100.0, 440.0, t_floor);
        assert!((p1 + p2 - whole).abs() < 1e-12);

        let mut values = [LaneValue::default(); 2];
        values[0] = LaneValue {
            output_token: 64.0,
            delivery: 4.0,
            age_price: 0.1,
            age_ms: 150.0,
            reference_delivery_ms: 20.0,
            floor_budget_ms: t_floor,
            relaxed_fairness_per_ms: 12.5,
            ..Default::default()
        };
        let dur_ns = 200_000_000u64; // 200ms -> age 150..350ms, overshoot = 130ms
        let dur_ms = 200.0;
        let expected_clawback = 2.0 * 12.5 * 130.0;

        let excl_claw = ValueRate::score_with(dur_ns, 5000.0, 0.1, &values).score;
        let excl_base = ValueRate::new(dur_ns, 5000.0, 0.1).score;
        assert!(((excl_base - excl_claw) - expected_clawback / dur_ms).abs() < 1e-12);

        let mut plain_lane = values[0];
        plain_lane.floor_budget_ms = 0.0;
        plain_lane.relaxed_fairness_per_ms = 0.0;
        let served_claw =
            ValueRate::score_with(dur_ns, values[0].decode(4.0, dur_ms), 0.1, &values).score;
        let served_plain = ValueRate::new(dur_ns, plain_lane.decode(4.0, dur_ms), 0.1).score;
        assert!((served_claw - served_plain).abs() < 1e-12);

        // Two-stage: wait [150, 260ms] (40ms overshoot), serve [260, 350ms] (90ms refunded).
        let two_claw = ValueRate::score_with(
            dur_ns,
            values[0].decode_within(4.0, 110.0, dur_ms),
            0.1,
            &values,
        )
        .score;
        let two_plain =
            ValueRate::new(dur_ns, plain_lane.decode_within(4.0, 110.0, dur_ms), 0.1).score;
        let wait_only = 2.0 * 12.5 * 40.0;
        assert!(((two_plain - two_claw) - wait_only / dur_ms).abs() < 1e-12);
    }
}
