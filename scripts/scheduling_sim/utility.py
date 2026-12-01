# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Online prices for useful-token rates and decode-delivery rates."""

from dataclasses import dataclass, replace
from math import exp, expm1, gcd, isfinite, log, log1p

from .model import Action, Graph, Lane, Value, View, expected_output
from .scheduler import candidates

COALESCING_HORIZON_TOKENS = 64.0
DEFAULT_DECODE_RATE_FLOOR_TOK_S = 20.0


def cubic_overshoot_integral(start_age_ms: float, end_age_ms: float, guard_budget_ms: float) -> float:
    if not isfinite(guard_budget_ms) or guard_budget_ms <= 0.0 or end_age_ms <= start_age_ms:
        return 0.0
    u0 = max(0.0, start_age_ms / guard_budget_ms - 1.0)
    u1 = max(0.0, end_age_ms / guard_budget_ms - 1.0)
    if u1 <= u0:
        return 0.0
    try:
        val = 0.6 * guard_budget_ms * guard_budget_ms * (u1**4 - u0**4) / 4.0
    except OverflowError:
        return 0.0
    return val if isfinite(val) else 0.0


def linear_overshoot_ms(start_age_ms: float, end_age_ms: float, budget_ms: float) -> float:
    if (not isfinite(start_age_ms) or not isfinite(end_age_ms) or not isfinite(budget_ms)
            or budget_ms <= 0.0 or end_age_ms <= start_age_ms):
        return 0.0
    o0 = max(0.0, start_age_ms - budget_ms)
    o1 = max(0.0, end_age_ms - budget_ms)
    ms = o1 - o0
    return ms if isfinite(ms) and ms > 0.0 else 0.0


def _log_add_exp(a: float, b: float) -> float:
    if isfinite(a) and isfinite(b):
        m = max(a, b)
        return m + log(exp(a - m) + exp(b - m))
    if isfinite(a):
        return a
    if isfinite(b):
        return b
    return float("-inf")


@dataclass(frozen=True)
class UtilityConfig:
    token_fairness: float
    delivery_fairness: float
    adaptation_ms: float
    age_price: float = 0.0
    rate_history: str = "exponential"
    coalescing_horizon_tokens: float = COALESCING_HORIZON_TOKENS
    decode_rate_floor_tok_s: float = 0.0

    def __post_init__(self):
        if any(not isfinite(v) or v < 0 for v in (
            self.token_fairness,
            self.delivery_fairness,
            self.age_price,
            self.coalescing_horizon_tokens,
            self.decode_rate_floor_tok_s,
        )):
            raise ValueError("fairness values must be finite and nonnegative")
        if not isfinite(self.adaptation_ms) or self.adaptation_ms <= 0:
            raise ValueError("price adaptation time must be positive and finite")
        if self.rate_history not in ("exponential", "cumulative", "service"):
            raise ValueError("rate history must be exponential, cumulative, or service")

    @classmethod
    def balanced(cls, decode_rate_floor_tok_s: float = DEFAULT_DECODE_RATE_FLOOR_TOK_S) -> "UtilityConfig":
        return cls(16, 4, 100, 0.1, "service", COALESCING_HORIZON_TOKENS, decode_rate_floor_tok_s)

    @classmethod
    def throughput(cls) -> "UtilityConfig":
        return cls(16, 0, 100, 0.0, "service", COALESCING_HORIZON_TOKENS, 0.0)


@dataclass
class ServicePrice:
    """Fairness price using a rate estimate or the reciprocal entropy-dual price."""

    coefficient: float
    maximum_rate: float
    log_fraction: float
    elapsed_ms: float = 0.0

    @classmethod
    def initial(cls, coefficient: float, maximum_rate: float, active_count: int):
        if not isfinite(coefficient) or coefficient < 0:
            raise ValueError("utility coefficient must be finite and nonnegative")
        if not isfinite(maximum_rate) or maximum_rate <= 0 or active_count < 1:
            raise ValueError("service needs a positive finite maximum rate and active count")
        return cls(coefficient, maximum_rate, -log(active_count))

    @property
    def log_price(self) -> float:
        return log(self.coefficient) - self.log_fraction if self.coefficient else float("-inf")

    def rate_per_ms(self) -> float:
        return exp(self.log_fraction + log(self.maximum_rate))

    def value(self, service: float, log_scale: float) -> float:
        return exp(self.log_price - log(self.maximum_rate) - log_scale) * service

    def rebase(self, maximum_rate: float):
        """Preserve the marginal service price when its rate units change."""
        if not isfinite(maximum_rate) or maximum_rate <= 0:
            raise ValueError("service rate must be positive and finite")
        self.log_fraction += log(self.maximum_rate) - log(maximum_rate)
        self.maximum_rate = maximum_rate

    def observe(self, duration_ms: float, delivered: float, adaptation_ms: float,
                *, history="exponential"):
        if any(not isfinite(v) or v < 0 for v in (duration_ms, delivered)):
            raise ValueError("duration and delivered service must be finite and nonnegative")
        if not isfinite(adaptation_ms) or adaptation_ms <= 0:
            raise ValueError("price adaptation time must be positive and finite")
        if history not in ("exponential", "cumulative", "service"):
            raise ValueError("rate history must be exponential, cumulative, or service")
        if duration_ms == 0:
            if delivered:
                raise ValueError("positive service requires elapsed time")
            return
        if history == "service":
            previous = -self.log_fraction
            if delivered:
                normalized = delivered / self.maximum_rate
                decay = normalized / adaptation_ms
                previous -= decay
                incoming = log(-expm1(-decay)) + log(duration_ms) - log(normalized)
            else:
                incoming = log(duration_ms) - log(adaptation_ms)
            maximum = max(previous, incoming)
            self.log_fraction = -maximum - log(exp(previous - maximum) + exp(incoming - maximum))
            self.elapsed_ms += duration_ms
            return
        decay = (log1p(duration_ms / (adaptation_ms + self.elapsed_ms)) if history == "cumulative"
                 else duration_ms / adaptation_ms)
        self.elapsed_ms += duration_ms
        self.log_fraction -= decay
        if delivered:
            incoming = (log(-expm1(-decay)) + log(delivered)
                        - log(self.maximum_rate) - log(duration_ms))
            maximum = max(self.log_fraction, incoming)
            self.log_fraction = maximum + log(exp(self.log_fraction - maximum) + exp(incoming - maximum))


@dataclass
class RequestPrices:
    tokens: ServicePrice | None
    deliveries: ServicePrice | None
    weight: float


class UtilityScheduler:
    """Value-rate selection with separable proportional-fairness prices.

    The stationary utility is intrinsic useful work per time plus weighted log
    token and delivery rates. Prefill has no per-chunk delivery utility. Actual
    completions update prices; speculative expectations only score choices.
    """

    def __init__(self, value: Value, config: UtilityConfig):
        self.value = value
        self.config = config
        self.prices: dict[str, RequestPrices] = {}
        self.log_scale = 0.0
        self.ages: dict[str, tuple[float, float, float]] = {}
        self._references: dict[str, float] = {}
        self._token_normalizers: set[str] = set()
        self._delivery_normalizers: set[str] = set()
        self._coalesce_token: dict[str, float] = {}
        self._coalesce_per_ms: dict[str, float] = {}
        self._coalesce_before_ms: dict[str, float] = {}
        self._prefill_chunk_cap: int = 0
        self._prefill_chunk_ms: float = 0.0
        self._prefill_gcd: int = 1
        self._prefill_step: int = 1
        self._prefill_limit: int = 0
        self._prefill_buckets: tuple[tuple[int, float], ...] = ()
        self._prefill_dp: tuple[float, ...] = ()
        self._remaining_prefill: dict[str, int] = {}
        self._initial_prefill: dict[str, int] = {}
        self._arrival_ms: dict[str, float] = {}
        self._active_decoders: set[str] = set()
        self._decode_phi_log: float = 0.0
        self._guard_budget_ms: float = 0.0
        self._floor_budget_ms: float = 0.0
        self._relaxed_fairness_per_ms: dict[str, float] = {}
        self._last_qos_state: tuple[float, float, float] | None = None
        self._mask_unknown_prices = False

    _MAX_DP_STEPS = 512

    def _set_prefill_model(self, measured: tuple[Graph, ...]):
        by_cap: dict[int, float] = {}
        for graph in measured:
            if graph.prefill_capacity <= 0:
                continue
            cap, ms = graph.prefill_capacity, graph.duration_ms
            if cap > 0 and ms > 0 and (cap not in by_cap or ms < by_cap[cap]):
                by_cap[cap] = ms
        if not by_cap:
            self._prefill_chunk_cap = 0
            self._prefill_chunk_ms = 0.0
            self._prefill_gcd = 1
            self._prefill_step = 1
            self._prefill_limit = 0
            self._prefill_buckets = ()
            self._prefill_dp = ()
            return
        pruned: list[tuple[int, float]] = []
        for cap, ms in sorted(by_cap.items(), reverse=True):
            if not pruned or ms < pruned[-1][1]:
                pruned.append((cap, ms))
        pruned.reverse()
        best_idx = max(range(len(pruned)), key=lambda i: (pruned[i][0] / pruned[i][1], pruned[i][0]))
        buckets = pruned[:best_idx + 1]
        step_gcd = 0
        for cap, _ in buckets:
            step_gcd = gcd(step_gcd, cap)
        step_gcd = max(1, step_gcd)
        c_best, t_best = buckets[-1]
        max_steps = self._MAX_DP_STEPS
        step = step_gcd if c_best // step_gcd <= max_steps else (c_best + max_steps - 1) // max_steps
        limit = min(max_steps, (c_best + step - 1) // step)
        inf = float("inf")
        dp = [inf] * (limit + 1)
        dp[0] = 0.0
        for cap, ms in buckets:
            if cap >= c_best:
                w, cost = limit, ms
            elif cap >= step:
                w, cost = min(limit, cap // step), ms
            else:
                w, cost = 1, ((step + cap - 1) // cap) * ms
            for s in range(limit):
                base = dp[s]
                if base < inf:
                    nxt = s + w
                    if nxt > limit:
                        nxt = limit
                    cand = base + cost
                    if cand < dp[nxt]:
                        dp[nxt] = cand
        for s in range(limit - 1, -1, -1):
            if dp[s + 1] < dp[s]:
                dp[s] = dp[s + 1]
        self._prefill_chunk_cap = c_best
        self._prefill_chunk_ms = t_best
        self._prefill_gcd = step_gcd
        self._prefill_step = step
        self._prefill_limit = limit
        self._prefill_buckets = tuple(buckets)
        self._prefill_dp = tuple(dp)

    def _min_prefill_time_ms(self, tokens: int) -> float:
        if tokens <= 0 or not self._prefill_dp:
            return 0.0
        full_chunks, rem = divmod(tokens, self._prefill_chunk_cap)
        total = full_chunks * self._prefill_chunk_ms
        if rem == 0:
            return total
        idx = min(self._prefill_limit, (rem + self._prefill_step - 1) // self._prefill_step)
        rem_ms = self._prefill_dp[idx]
        if self._prefill_step > self._prefill_gcd:
            for cap, ms in self._prefill_buckets:
                if cap >= rem and ms < rem_ms:
                    rem_ms = ms
        return total + rem_ms

    def prepare(self, views: list[View], catalog: tuple[Graph, ...], now_ms: float = 0.0,
                *, known_graphs: set[str] | None = None, mask_unknown_prices: bool = False):
        if not isfinite(now_ms) or any(now_ms < v.last_service_ms for v in views):
            raise ValueError("planning time must be finite and follow the last service")
        names = {v.name for v in views}
        self.prices = {name: prices for name, prices in self.prices.items() if name in names}
        self._references = {name: ref for name, ref in self._references.items() if name in names}
        self._token_normalizers.clear()
        self._delivery_normalizers.clear()
        self._coalesce_token.clear()
        self._coalesce_per_ms.clear()
        self._coalesce_before_ms.clear()
        self._remaining_prefill = {v.name: v.remaining_prefill for v in views}
        self._initial_prefill = {name: total for name, total in self._initial_prefill.items() if name in names}
        self._arrival_ms = {name: ts for name, ts in self._arrival_ms.items() if name in names}
        self._active_decoders.clear()
        self._decode_phi_log = 0.0
        self._guard_budget_ms = 0.0
        self._floor_budget_ms = 0.0
        self._relaxed_fairness_per_ms.clear()
        self._last_qos_state = None
        for view in views:
            if view.remaining_prefill > 0 and view.name not in self._initial_prefill:
                self._initial_prefill[view.name] = view.remaining_prefill
            if view.name not in self._arrival_ms:
                self._arrival_ms[view.name] = min(now_ms, view.last_service_ms)
        self._mask_unknown_prices = mask_unknown_prices
        self.ages.clear()
        measured = catalog if known_graphs is None else tuple(g for g in catalog if g.name in known_graphs)
        decoding = sum(not view.remaining_prefill for view in views)
        reference = min(
            ((graph.duration_ms / min(decoding, graph.decode_capacity), -min(decoding, graph.decode_capacity))
             for graph in measured if decoding and graph.decode_capacity),
            default=None,
        )
        for view in views:
            actions = candidates([view], catalog, self.value)
            if not actions:
                raise ValueError("the prepared catalog cannot advance a live request")
            observed = [a for a in actions if known_graphs is None or a.graph.name in known_graphs]
            token_rate = max(((a.lanes[0].prefill + a.lanes[0].expected_output) / a.graph.duration_ms
                              for a in observed), default=0.0)
            has_delivery = (not view.remaining_prefill and any(a.graph.duration_ms > 0 for a in observed))
            if view.name not in self.prices:
                self.prices[view.name] = RequestPrices(None, None, view.weight)
            prices = self.prices[view.name]
            if token_rate:
                self._token_normalizers.add(view.name)
                if prices.tokens is None:
                    prices.tokens = ServicePrice.initial(
                        self.config.token_fairness * view.weight, token_rate, len(views))
                prices.tokens.rebase(token_rate)
            if has_delivery and reference is not None:
                per_delivery_ms, neg_served = reference
                served = -neg_served
                served_share = served / decoding
                excluded_wait_ms = (decoding - served) * per_delivery_ms
                self._delivery_normalizers.add(view.name)
                if prices.deliveries is None:
                    prices.deliveries = ServicePrice.initial(
                        self.config.delivery_fairness * view.weight, 1.0, 1)
                    prices.deliveries.log_fraction = log(served_share)
                self._references[view.name] = excluded_wait_ms
            reference_wait = self._references.get(view.name)
            if not view.remaining_prefill and reference_wait is not None and (
                    has_delivery or not mask_unknown_prices):
                self.ages[view.name] = (now_ms - view.last_service_ms,
                                       reference_wait, view.weight)
        self._set_prefill_model(measured)
        raw_coalesce_token: dict[str, float] = {}
        raw_coalesce_time: dict[str, float] = {}
        raw_relaxed_log: dict[str, float] = {}
        decoders = [v for v in views if not v.remaining_prefill]
        all_prefillers = [v for v in views if v.remaining_prefill > 0]
        prefillers = [v for v in all_prefillers if v.output_budget > 1]
        coalesce_enabled = self.config.coalescing_horizon_tokens > 0
        qos_enabled = self.config.decode_rate_floor_tok_s > 0.0
        if decoders and all_prefillers and (coalesce_enabled or qos_enabled):
            decode_graphs = [g for g in measured if g.decode_capacity > 0 and not g.prefill_capacity]
            k = len(decoders)
            q = len(prefillers)
            if decode_graphs:
                def best_decode_stats(n_streams: int) -> tuple[float, float, float, int]:
                    best_rate, best_ms, best_out, best_batch = 0.0, 0.0, 1.0, 1
                    for graph in decode_graphs:
                        served = min(n_streams, graph.decode_capacity)
                        mean_out = sum(
                            min(v.output_budget, expected_output(v.acceptance, graph.width))
                            for v in decoders
                        ) / k
                        rate = served * mean_out / graph.duration_ms
                        if rate > best_rate:
                            best_rate, best_ms, best_out, best_batch = (
                                rate, graph.duration_ms, mean_out, graph.decode_capacity,
                            )
                    return best_rate, best_ms, best_out, best_batch

                base_rate, t_opt, o_bar, b_opt = best_decode_stats(k)
                best_surplus_per_horizon = 0.0
                if coalesce_enabled and base_rate > 0 and q > 0:
                    for added in range(1, q + 1):
                        next_rate = best_decode_stats(k + added)[0]
                        if next_rate > base_rate:
                            multiplier = ((k + added) / added) * (1.0 - base_rate / next_rate)
                            best_surplus_per_horizon = max(
                                best_surplus_per_horizon, self.value.decode_value * multiplier
                            )
                if best_surplus_per_horizon > 0:
                    for view in prefillers:
                        prefill_horizon = min(
                            self.config.coalescing_horizon_tokens,
                            float(view.output_budget - 1),
                        )
                        horizon = sum(
                            min(float(v.output_budget), prefill_horizon) for v in decoders
                        ) / k
                        if horizon > 0:
                            initial_prefill = max(
                                self._initial_prefill.get(view.name, view.remaining_prefill),
                                view.remaining_prefill,
                            )
                            unlock_value = view.weight * best_surplus_per_horizon * horizon
                            init_ms = self._min_prefill_time_ms(initial_prefill)
                            if init_ms > 0:
                                raw_coalesce_time[view.name] = unlock_value / init_ms
                                self._coalesce_before_ms[view.name] = (
                                    init_ms if view.remaining_prefill == initial_prefill
                                    else self._min_prefill_time_ms(view.remaining_prefill)
                                )
                            else:
                                raw_coalesce_token[view.name] = unlock_value / initial_prefill
                if qos_enabled and base_rate > 0 and t_opt > 0:
                    eff_share = min(1.0, b_opt / k)
                    t_step = t_opt / eff_share
                    r_solo = o_bar / t_step
                    r_floor = min(self.config.decode_rate_floor_tok_s / 1000.0, 0.72 * r_solo)
                    if isfinite(r_floor) and r_floor > 0.0:
                        b_guard = min(max(2.5 * t_step, o_bar / r_floor), 4.5 * t_step)
                        rates_i = [
                            self.prices[v.name].tokens.rate_per_ms()
                            for v in decoders
                            if self.prices[v.name].tokens is not None
                            and (not mask_unknown_prices or v.name in self._token_normalizers)
                        ]
                        if isfinite(b_guard) and b_guard > 0.0 and rates_i:
                            rates_sorted = sorted(rates_i)
                            x_ref = rates_sorted[len(rates_sorted) // 4]
                            h = x_ref / r_floor
                            if h > 1.0:
                                phi_rate = 1.0 / (1.0 + 3.0 * (h - 1.0) ** 2)
                            else:
                                phi_rate = 1.0
                            max_age = max(
                                (self.ages[v.name][0] for v in decoders if v.name in self.ages),
                                default=0.0,
                            )
                            u_max = max_age / b_guard
                            phi_cohort = 1.0 if u_max > 0.8 else max(min(phi_rate, 1.0), 1e-12)
                            self._active_decoders = {v.name for v in decoders}
                            self._decode_phi_log = log(phi_cohort)
                            self._last_qos_state = (r_floor, b_guard, phi_cohort)
                            headroom = max(0.0, 1.0 - phi_cohort)
                            floor_budget_ms = o_bar / r_floor
                            if self.config.age_price > 0.0:
                                self._guard_budget_ms = b_guard
                                if headroom > 0.0 and isfinite(floor_budget_ms) and floor_budget_ms > 0.0:
                                    self._floor_budget_ms = floor_budget_ms
                                    for dec in decoders:
                                        if dec.name not in self.ages:
                                            continue
                                        dec_prices = self.prices[dec.name]
                                        tok_log = float("-inf")
                                        if (dec_prices.tokens is not None
                                                and (not mask_unknown_prices or dec.name in self._token_normalizers)
                                                and isfinite(r_solo) and r_solo > 0.0):
                                            tok_log = (
                                                dec_prices.tokens.log_price
                                                - log(dec_prices.tokens.maximum_rate)
                                                + log(r_solo)
                                            )
                                        del_log = float("-inf")
                                        if (dec_prices.deliveries is not None
                                                and (not mask_unknown_prices or dec.name in self._delivery_normalizers)):
                                            del_log = (
                                                dec_prices.deliveries.log_price
                                                - log(dec_prices.deliveries.maximum_rate)
                                            )
                                        sum_log = _log_add_exp(tok_log, del_log)
                                        if isfinite(sum_log):
                                            raw_relaxed_log[dec.name] = log(headroom) + sum_log
                            pure_prefill_ms = [
                                g.duration_ms
                                for g in measured
                                if g.prefill_capacity > 0 and not g.decode_capacity and g.duration_ms > 0
                            ]
                            t_prefill_max = max(pure_prefill_ms) if pure_prefill_ms else max(
                                (g.duration_ms for g in measured if g.prefill_capacity > 0 and g.duration_ms > 0),
                                default=0.0,
                            )
                            if headroom > 0.0 and t_prefill_max > 0.0:
                                for view in all_prefillers:
                                    rem_ms = self._coalesce_before_ms.get(view.name)
                                    if rem_ms is None:
                                        rem_ms = self._min_prefill_time_ms(view.remaining_prefill)
                                    if isfinite(rem_ms) and rem_ms > 0.0:
                                        wait_ms = max(0.0, now_ms - self._arrival_ms.get(view.name, now_ms))
                                        age_ratio = min(wait_ms / (4.0 * t_prefill_max), 1e6)
                                        age_sq = age_ratio * age_ratio
                                        priority = (1.0 + age_sq) / (1.0 + rem_ms / t_prefill_max + age_sq)
                                        srpt_per_ms = (
                                            view.weight
                                            * self.value.decode_value
                                            * 8.0
                                            * headroom
                                            * priority
                                            / t_prefill_max
                                        )
                                        if isfinite(srpt_per_ms) and srpt_per_ms > 0.0:
                                            raw_coalesce_time[view.name] = (
                                                raw_coalesce_time.get(view.name, 0.0) + srpt_per_ms
                                            )
                                            self._coalesce_before_ms[view.name] = rem_ms
        self.log_scale = max([0.0, log(self.value.decode_value),
                             log(self.config.age_price) if self.config.age_price else float("-inf"),
                             *(log(value) for value in raw_coalesce_token.values() if value > 0),
                             *(log(value) for value in raw_coalesce_time.values() if value > 0),
                             *(val for val in raw_relaxed_log.values() if isfinite(val)),
                             *(price.log_price
                               + (self._decode_phi_log if name in self._active_decoders else 0.0)
                               - log(price.maximum_rate)
                                    for name, row in self.prices.items()
                                    for price in (row.tokens, row.deliveries) if price is not None)])
        unit = exp(-self.log_scale)
        if raw_coalesce_token:
            self._coalesce_token = {name: unit * value for name, value in raw_coalesce_token.items()}
        if raw_coalesce_time:
            self._coalesce_per_ms = {name: unit * value for name, value in raw_coalesce_time.items()}
        if raw_relaxed_log:
            self._relaxed_fairness_per_ms = {
                name: exp(val - self.log_scale) for name, val in raw_relaxed_log.items()
            }

    def lane_value(self, lane: Lane) -> float:
        prices = self.prices[lane.name]
        work = exp(-self.log_scale) * lane.useful_work(self.value)
        if lane.prefill:
            if lane.name in self._coalesce_per_ms:
                rem = self._remaining_prefill.get(lane.name, lane.prefill)
                before = self._coalesce_before_ms.get(lane.name)
                if before is None:
                    before = self._min_prefill_time_ms(rem)
                rem_after = max(0, rem - lane.prefill)
                after = 0.0 if rem_after == 0 else self._min_prefill_time_ms(rem_after)
                delta_ms = max(0.0, before - after)
                work += self._coalesce_per_ms[lane.name] * delta_ms
            elif lane.name in self._coalesce_token:
                work += self._coalesce_token[lane.name] * lane.prefill
        if prices.tokens is not None and (not self._mask_unknown_prices or lane.name in self._token_normalizers):
            phi_shift = self._decode_phi_log if lane.name in self._active_decoders else 0.0
            work += prices.tokens.value(lane.prefill + lane.expected_output, self.log_scale - phi_shift)
        return work

    def score(self, action: Action, *, preceding_ms: float = 0.0) -> float:
        """Value a delivery graph after any non-delivering prerequisite work."""
        if not isfinite(preceding_ms) or preceding_ms < 0:
            raise ValueError("prerequisite duration must be finite and nonnegative")
        duration = preceding_ms + action.graph.duration_ms
        graph = replace(action.graph, duration_ms=duration)
        reward = sum(self.action_lane_value(lane, graph, preceding_ms=preceding_ms) for lane in action.lanes)
        reward -= (exp(-self.log_scale) * self.config.age_price * duration * duration / 2
                   * sum(w for _, _, w in self.ages.values()))
        if self._guard_budget_ms > 0.0 and self.config.age_price > 0.0:
            overshoot = sum(
                weight * cubic_overshoot_integral(age, age + duration, self._guard_budget_ms)
                for age, _, weight in self.ages.values()
            )
            reward -= exp(-self.log_scale) * self.config.age_price * overshoot
        if self._floor_budget_ms > 0.0 and self._relaxed_fairness_per_ms:
            clawback = sum(
                2.0 * self._relaxed_fairness_per_ms[name]
                * linear_overshoot_ms(age, age + duration, self._floor_budget_ms)
                for name, (age, _, _) in self.ages.items()
                if name in self._relaxed_fairness_per_ms
            )
            reward -= clawback
        return reward / duration

    def action_lane_value(self, lane: Lane, graph: Graph, *, preceding_ms: float = 0.0) -> float:
        reward = self.lane_value(lane)
        horizon = graph.duration_ms
        service = max(0.0, horizon - preceding_ms)
        prices = self.prices[lane.name]
        if prices.deliveries is not None and lane.expected_output > 0 and service > 0 and (
                not self._mask_unknown_prices or lane.name in self._delivery_normalizers):
            phi_shift = self._decode_phi_log if lane.name in self._active_decoders else 0.0
            reward += prices.deliveries.value(service, self.log_scale - phi_shift)
        if lane.name in self.ages and lane.expected_output > 0:
            age, excluded_wait, weight = self.ages[lane.name]
            overshoot_refund = (
                cubic_overshoot_integral(age + preceding_ms, age + horizon, self._guard_budget_ms)
                if self._guard_budget_ms > 0.0 and service > 0.0
                else 0.0
            )
            reward += exp(-self.log_scale) * self.config.age_price * weight * (
                excluded_wait * (age + horizon)
                + service * (age + (horizon + preceding_ms) / 2)
                + overshoot_refund
            )
            if self._floor_budget_ms > 0.0 and service > 0.0 and lane.name in self._relaxed_fairness_per_ms:
                reward += (
                    2.0 * self._relaxed_fairness_per_ms[lane.name]
                    * linear_overshoot_ms(age + preceding_ms, age + horizon, self._floor_budget_ms)
                )
        return reward

    def choose(self, views: list[View], catalog: tuple[Graph, ...], now_ms: float = 0.0) -> Action:
        self.prepare(views, catalog, now_ms)
        clocks = {v.name: v.last_service_ms for v in views}
        actions = candidates(views, catalog, self.value, lane_value=self.action_lane_value)
        return min(actions, key=lambda a: (
            -self.score(a), a.graph.duration_ms, min(clocks[lane.name] for lane in a.lanes),
            a.graph.prefill_capacity + a.graph.decode_capacity * a.graph.width,
            a.graph.name, tuple(lane.name for lane in a.lanes)))

    def observe(self, duration_ms: float, committed: list[dict]):
        delivered = {row["request"]: row for row in committed}
        for name, prices in self.prices.items():
            row = delivered.get(name, {})
            output = row.get("emitted", 0)
            if prices.tokens is not None and (not self._mask_unknown_prices or name in self._token_normalizers):
                prices.tokens.observe(duration_ms, row.get("prefill", 0) + output,
                                      self.config.adaptation_ms,
                                      history=self.config.rate_history)
            if prices.deliveries is not None and (not self._mask_unknown_prices or name in self._delivery_normalizers):
                prices.deliveries.observe(duration_ms, duration_ms if output > 0 else 0.0,
                                          self.config.adaptation_ms,
                                          history=self.config.rate_history)
            elif output and prices.deliveries is None:
                prices.deliveries = ServicePrice.initial(
                    self.config.delivery_fairness * prices.weight, 1.0, 1)
