# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from dataclasses import replace
from itertools import combinations
from math import exp, log
from random import Random

import pytest

from scripts.scheduling_sim.analysis import fair_allocation
from scripts.scheduling_sim.model import Action, Graph, Lane, Request, Value, View, expected_output
from scripts.scheduling_sim.simulator import run
from scripts.scheduling_sim.utility import ServicePrice, UtilityConfig, UtilityScheduler
from scripts.scheduling_sim.workloads import catalog, workloads


def scheduler(*, beta=64, token=4, delivery=4, age=0, adaptation=100):
    return UtilityScheduler(Value(beta), UtilityConfig(token, delivery, adaptation, age))


def test_rate_update_uses_elapsed_time_and_actual_service():
    price = ServicePrice.initial(3, 10, 2)
    price.observe(20, 60, 100)
    assert exp(price.log_fraction) == pytest.approx(exp(-0.2) * 0.5 + (1 - exp(-0.2)) * 0.3)
    before = price.log_price
    price.observe(200, 0, 100)
    assert price.log_price == pytest.approx(before + 2)


def test_equal_rate_intervals_compose_without_launch_count_bias():
    whole = ServicePrice.initial(1, 10, 3)
    pieces = replace(whole)
    whole.observe(60, 120, 100)
    for duration in (3, 7, 19, 31):
        pieces.observe(duration, duration * 2, 100)
    assert whole.log_fraction == pytest.approx(pieces.log_fraction)


def test_cumulative_history_is_the_actual_time_weighted_service_mean():
    price = ServicePrice.initial(3, 10, 2)
    price.observe(20, 60, 100, history="cumulative")
    price.observe(180, 0, 100, history="cumulative")
    assert exp(price.log_fraction) == pytest.approx((100 / 2 + 60 / 10) / (100 + 200))
    assert price.elapsed_ms == 200


def test_cumulative_history_does_not_exponentiate_an_unavoidable_round_of_long_prefills():
    cumulative = ServicePrice.initial(4, 4096 / 66, 16)
    exponential = replace(cumulative)
    cumulative.observe(15 * 66, 0, 100, history="cumulative")
    exponential.observe(15 * 66, 0, 100)
    initial = log(4 * 16)
    assert cumulative.log_price - initial == pytest.approx(log(10.9))
    assert exponential.log_price - initial == pytest.approx(9.9)


def test_service_history_integrates_entropy_dual_descent():
    price = ServicePrice.initial(3, 10, 2)
    price.observe(20, 60, 100, history="service")
    expected_inverse = exp(-0.06) * 2 + (1 - exp(-0.06)) / 0.3
    assert exp(-price.log_fraction) == pytest.approx(expected_inverse)
    before = exp(price.log_price)
    price.observe(200, 0, 100, history="service")
    assert exp(price.log_price) == pytest.approx(before + 6)


def test_service_history_composes_equal_rate_intervals():
    whole = ServicePrice.initial(1, 10, 3)
    pieces = replace(whole)
    whole.observe(60, 120, 100, history="service")
    for duration in (3, 7, 19, 31):
        pieces.observe(duration, duration * 2, 100, history="service")
    assert whole.log_fraction == pytest.approx(pieces.log_fraction)


def test_service_history_prices_a_round_of_long_prefills_linearly():
    price = ServicePrice.initial(4, 4096 / 66, 16)
    price.observe(15 * 66, 0, 100, history="service")
    assert exp(price.log_price) == pytest.approx(4 * (16 + 9.9))


def test_long_unserviced_interval_has_finite_scores_and_recovers_after_service():
    policy = scheduler()
    views = [View("a", 0, 4096, (1.0,) * 7), View("b", 0, 4096, (1.0,) * 7)]
    graphs = (Graph("decode", 30, decode_capacity=1, width=8),)
    policy.prepare(views, graphs)
    policy.observe(100_000, [{"request": "a", "prefill": 0, "emitted": 8}])
    action = policy.choose(views, graphs, 100_000)
    assert action.lanes[0].name == "b"
    assert 0 < policy.score(action) < 1
    policy.observe(30, [{"request": "b", "prefill": 0, "emitted": 8}])
    assert policy.choose(views, graphs, 100_030).lanes[0].name == "a"


@pytest.mark.parametrize("count", [1, 2, 16])
@pytest.mark.parametrize("age_price", [0, 0.01, 1000])
def test_prefill_only_keeps_efficient_full_chunks_without_a_chunk_clock(count, age_price):
    policy = scheduler(age=age_price)
    views = [View(f"p{i}", 32768, 4096, (1.0,) * 7) for i in range(count)]
    for step in range(8):
        action = policy.choose(views, catalog(), step * 66)
        assert action.graph.prefill_capacity == 4096
        lane = action.lanes[0]
        policy.observe(66, [{"request": lane.name, "prefill": 4096, "emitted": 0}])


@pytest.mark.parametrize("remaining", [1, 32, 64])
def test_small_tail_earns_only_useful_work(remaining):
    policy = scheduler(age=1)
    action = policy.choose([View("p", remaining, 4096, (1.0,) * 7)], catalog())
    assert action.graph.prefill_capacity == 64
    assert action.expected_work(Value(64)) == remaining + 64


def test_smaller_full_prefill_can_win_when_its_extra_efficiency_is_too_small_for_decode_wait():
    graphs = (Graph("small", 8, prefill_capacity=512),
              Graph("large", 62, prefill_capacity=4096),
              Graph("decode", 15, decode_capacity=4))
    prefill = View("p", 32768, 4096, ())
    decode = [View(f"d{i}", 0, 4096, ()) for i in range(4)]
    policy = scheduler(beta=1, token=0, delivery=0, age=0.04)
    assert policy.choose([prefill], graphs).graph.name == "large"
    assert policy.choose([prefill, *decode], graphs).graph.name == "small"


def test_age_is_rewarded_once_for_a_burst_not_once_per_token():
    policy = scheduler(token=0, delivery=0, age=0.1)
    views = [View("d", 0, 4096, (1.0,) * 7)]
    graphs = (Graph("one", 30, decode_capacity=1), Graph("eight", 30, decode_capacity=1, width=8))
    policy.prepare(views, graphs, 500)
    actions = [Action(g, (Lane("d", 0, g.width, g.width, 1),)) for g in graphs]
    difference = (policy.score(actions[1]) - policy.score(actions[0])) / exp(-policy.log_scale)
    assert difference == pytest.approx(7 * 64 / 30)


def test_intrinsic_decode_value_changes_phase_choice():
    views = [View("p", 32768, 4096, (1.0,) * 7), View("d", 0, 4096, (1.0,) * 7)]
    assert scheduler(beta=1).choose(views, catalog()).graph.prefill_capacity == 4096
    assert scheduler(beta=1000).choose(views, catalog()).graph.decode_capacity


def test_delivery_history_counts_a_burst_once_and_token_history_counts_accepted_tokens():
    policy = scheduler()
    views = [View("a", 0, 4096, (1.0,) * 7), View("b", 0, 4096, (1.0,) * 7)]
    policy.prepare(views, catalog())
    policy.observe(30, [{"request": "a", "prefill": 0, "emitted": 1},
                        {"request": "b", "prefill": 0, "emitted": 8}])
    a, b = policy.prices.values()
    assert a.deliveries.log_fraction == b.deliveries.log_fraction
    assert a.tokens.log_fraction < b.tokens.log_fraction


def test_prefill_to_decode_preserves_service_history_and_starts_a_delivery_history():
    policy = scheduler()
    policy.prepare([View("p", 64, 100, (1.0,) * 7)], catalog())
    policy.observe(3, [{"request": "p", "prefill": 64, "emitted": 1}])
    price = policy.prices["p"].tokens.value(1, 0)
    policy.prepare([View("p", 0, 99, (1.0,) * 7, last_service_ms=3)], catalog(), 3)
    assert policy.prices["p"].tokens.value(1, 0) == pytest.approx(price)
    assert policy.prices["p"].deliveries is not None
    assert policy.ages["p"][0] == 0


@pytest.mark.parametrize("history", ["exponential", "cumulative", "service"])
def test_normalizer_changes_preserve_the_marginal_service_price(history):
    price = ServicePrice.initial(4, 100, 16)
    price.observe(17, 200, 100, history=history)
    before = price.value(1, 0)
    for rate in (0.01, 1000, 100):
        price.rebase(rate)
        assert price.value(1, 0) == pytest.approx(before)


@pytest.mark.parametrize("count", [1, 2, 5, 16])
def test_delivery_reference_and_initial_price_use_feasible_batch_service(count):
    graphs = catalog()
    streams = [View(f"d{i}", 0, 4096, (1.0,) * 7) for i in range(count)]
    per_delivery_ms, neg_served = min(
        (g.duration_ms / min(count, g.decode_capacity), -min(count, g.decode_capacity))
        for g in graphs if g.decode_capacity)
    served = -neg_served
    expected_wait = (count - served) * per_delivery_ms
    expected_share = served / count
    for extra_prefills in (0, 7):
        policy = scheduler(age=0.1)
        policy.prepare(streams + [View(f"p{i}", 32768, 4096, ())
                                  for i in range(extra_prefills)], graphs)
        assert len(policy.ages) == count
        for stream in streams:
            assert policy.ages[stream.name][1] == pytest.approx(expected_wait)
            assert policy.prices[stream.name].deliveries.value(1, 0) == pytest.approx(4 / expected_share)


def test_unexcluded_decoders_pick_peak_throughput_speculation_depth():
    graphs = (
        Graph("d1_w3", 31, decode_capacity=1, width=3),
        Graph("d1_w6", 38, decode_capacity=1, width=6),
        Graph("d4_w3", 34, decode_capacity=4, width=3),
        Graph("d4_w6", 41, decode_capacity=4, width=6),
    )
    # Conditional per-step acceptance giving cumulative survival [0.70, 0.45, 0.25, 0.20, 0.15]:
    # E(3)=2.15 (69.4 tok/s at 31ms), E(6)=2.75 (72.4 tok/s at 38ms).
    acceptance = (0.70, 0.45 / 0.70, 0.25 / 0.45, 0.20 / 0.25, 0.15 / 0.20)
    policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    solo = [View("d0", 0, 512, acceptance)]
    assert policy.choose(solo, graphs, 0).graph.name == "d1_w6"
    batch = [View(f"d{i}", 0, 512, acceptance) for i in range(4)]
    assert policy.choose(batch, graphs, 0).graph.name == "d4_w6"


@pytest.mark.parametrize("count", [5, 16])
@pytest.mark.parametrize("accepted", [0, 3, 7])
def test_short_prompt_startup_and_subsequent_decode_gaps(count, accepted):
    requests = [Request(f"r{i:02}", 64, 10000, max_new_tokens=10000,
                        acceptance=tuple(float(j < accepted) for j in range(7)))
                for i in range(count)]
    policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    result = run(requests, catalog(), Value(64), scheduler=policy, horizon_ms=5000)
    assert all(row["ttft_ms"] is not None and row["ttft_ms"] < 100 for row in result.requests)
    assert result.summary["max_output_gap_ms"] < 150
    outputs = [row["output_tokens"] for row in result.requests]
    assert min(outputs) > 100
    assert max(outputs) - min(outputs) <= 8


def test_prerequisite_is_valued_with_the_shared_following_batch():
    policy = scheduler(token=0, delivery=0, age=0.1)
    views = [View(f"d{i}", 0, 4096, (1.,) * 7) for i in range(16)]
    graph = Graph("batch", 60, decode_capacity=16, width=8)
    solo = Graph("solo", 30, decode_capacity=1, width=8)
    policy.prepare(views, (solo, graph), 100)
    lanes = tuple(Lane(v.name, 0, 8, 8, 1) for v in views)
    ready = policy.score(Action(graph, lanes[:-1]))
    assert policy.score(Action(solo, lanes[-1:]), preceding_ms=0.1) < ready
    assert policy.score(Action(graph, lanes), preceding_ms=0.1) > ready
    assert policy.score(Action(graph, lanes), preceding_ms=1000) < ready


@pytest.mark.parametrize("seed", range(5))
def test_graph_cohort_ranking_matches_every_subset_with_age_and_fairness(seed):
    rng = Random(seed)
    views = [View(f"d{i}", 0, 100, tuple(rng.random() for _ in range(7)),
                  1 + rng.random(), rng.random() * 100) for i in range(6)]
    policy = scheduler(age=0.04)
    policy.prepare(views, catalog(), 100)
    for price in policy.prices.values():
        price.tokens.log_fraction -= rng.random() * 3
        price.deliveries.log_fraction -= rng.random() * 3
    for graph in (g for g in catalog() if g.decode_capacity):
        action = policy.choose(views, (graph,), 100)
        exhaustive = max(policy.score(Action(graph, tuple(
            Lane(v.name, 0, graph.width, expected_output(v.acceptance, graph.width), v.weight)
            for v in subset)))
            for count in range(1, min(graph.decode_capacity, len(views)) + 1)
            for subset in combinations(views, count))
        assert policy.score(action) == pytest.approx(exhaustive)


@pytest.mark.parametrize("name", list(workloads()))
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("history", ["exponential", "cumulative", "service"])
def test_common_workloads_complete_or_make_progress_to_the_horizon(name, mixed, history):
    requests = workloads()[name]
    policy = scheduler(age=0.01)
    policy.config = replace(policy.config, rate_history=history)
    result = run(requests, catalog(mixed=mixed), Value(64), scheduler=policy, horizon_ms=15000)
    assert result.summary["busy_ms"] == result.summary["elapsed_ms"]
    assert all(row["prefill_tokens"] or row["output_tokens"] for row in result.requests)
    if name != "continuous_decode":
        assert result.summary["unfinished"] == 0
    assert all(e["duration_ms"] > 0 and e["expected_work"] > 0 for e in result.trace)


@pytest.mark.parametrize("history", ["exponential", "cumulative", "service"])
@pytest.mark.parametrize("scale", [0.001, 1.0, 1000.0])
def test_time_units_rescale_preferences_without_changing_graph_choice(history, scale):
    views = [View("p", 32768, 4096, (1.0,) * 7),
             View("d", 0, 4096, (1.0,) * 7, last_service_ms=10)]
    policy = UtilityScheduler(Value(64), UtilityConfig(4, 4, 100, 0.04, history))
    base = policy.choose(views, catalog(mixed=True), 100)
    policy = UtilityScheduler(Value(64), UtilityConfig(
        4 / scale, 4 / scale, 100 * scale, 0.04 / scale**2, history))
    rescaled = policy.choose([replace(v, last_service_ms=v.last_service_ms * scale) for v in views],
                            tuple(replace(g, duration_ms=g.duration_ms * scale)
                                  for g in catalog(mixed=True)), 100 * scale)
    assert rescaled.graph.name == base.graph.name


def test_five_identical_streams_do_not_accumulate_the_tie_break_service_imbalance():
    requests = [Request(f"d{i}", 0, 10000, max_new_tokens=10000, acceptance=(0.0,) * 7) for i in range(5)]
    result = run(requests, catalog(), Value(64), scheduler=scheduler(), horizon_ms=2100)
    outputs = [row["output_tokens"] for row in result.requests]
    assert max(outputs) - min(outputs) <= 1


@pytest.mark.parametrize("rates,values,fairness,durations", [
    (((1., 0.), (0., 7.)), (0., 0.), (1., 3.), (1., 13.)),
    (((1., 0.), (0., 7.)), (2., 4.), (1., 3.), (1., 13.)),
    (((1., 0., 1.), (0., 1., 1.), (.4, .4, .4)), (1., 1., 1.), (1., 1., 1.), (2., 7., 1.)),
])
@pytest.mark.parametrize("history", ["exponential", "service"])
def test_stationary_prices_match_offline_rate_allocation(rates, values, fairness, durations, history):
    optimum = fair_allocation(rates, values, fairness)
    prices = [ServicePrice.initial(f, max(row[i] for row in rates), len(values))
              for i, f in enumerate(fairness)]
    served = [0.] * len(values)
    elapsed = 0
    for step in range(50000):
        choice = max(range(len(rates)), key=lambda k: sum(
            (v + exp(p.log_price) / p.maximum_rate) * r
            for v, p, r in zip(values, prices, rates[k])))
        dt = durations[choice]
        for i, price in enumerate(prices):
            delivered = dt * rates[choice][i]
            price.observe(dt, delivered, 1000, history=history)
            if step >= 25000:
                served[i] += delivered
        if step >= 25000:
            elapsed += dt
    measured = [n / elapsed for n in served]
    utility = sum(v * r + f * log(r) for v, f, r in zip(values, fairness, measured))
    assert 0 <= optimum.utility - utility < 0.0001


def test_age_continuation_satisfies_the_reference_poisson_equation():
    durations = (2., 5., 7.)
    probabilities = (.2, .3, .5)
    served = ((True, False), (False, True), (True, True))
    values = (3., 7., 11.)
    cost = (0.2, 0.7)
    mean = sum(p * t for p, t in zip(probabilities, durations))
    references = [
        sum(p * t for p, t, s in zip(probabilities, durations, served) if not s[i])
        / sum(p for p, s in zip(probabilities, served) if s[i])
        for i in range(2)
    ]
    expected_rate = sum(p * v for p, v in zip(probabilities, values)) / mean
    expected_rate -= sum(
        c * sum(p * (t * t / 2 + ref * t) for p, t, s in zip(probabilities, durations, served) if not s[i]) / mean
        for i, (c, ref) in enumerate(zip(cost, references))
    )
    for ages in ((0., 0.), (0., 1000.), (53., 7.)):
        before = -sum(c * ref * age for c, ref, age in zip(cost, references, ages))
        reward = 0
        for p, t, s, v in zip(probabilities, durations, served, values):
            immediate = v - sum(
                c * (age * t + t * t / 2)
                for c, age, selected in zip(cost, ages, s) if not selected
            )
            after = -sum(c * ref * (0 if selected else age + t)
                         for c, ref, age, selected in zip(cost, references, ages, s))
            reward += p * (immediate + after - before)
        assert reward / mean == pytest.approx(expected_rate)


@pytest.mark.parametrize("config", [(-1, 0, 1, 0), (0, -1, 1, 0), (0, 0, 0, 0), (0, 0, 1, -1)])
def test_invalid_preferences_are_rejected(config):
    with pytest.raises(ValueError):
        UtilityConfig(*config)


def test_simultaneous_burst_coalesces_prefills_into_full_decode_batches():
    # Simultaneous B=8 burst on the synthetic catalog must coalesce prefills into
    # higher-utilization decode batches and reduce max TTFT and sub-batch rounds.
    base_policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service", 0.0))
    coal_policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    base = run(workloads()["burst_eight"], catalog(), Value(64), scheduler=base_policy, horizon_ms=15000)
    coal = run(workloads()["burst_eight"], catalog(), Value(64), scheduler=coal_policy, horizon_ms=15000)
    assert coal.summary["unfinished"] == 0
    base_ttft = max(row["ttft_ms"] for row in base.requests)
    coal_ttft = max(row["ttft_ms"] for row in coal.requests)
    assert coal_ttft < base_ttft * 0.85, f"expected >=15% max TTFT reduction: {coal_ttft} vs {base_ttft}"
    assert coal.trace[-1]["end_ms"] < base.trace[-1]["end_ms"] * 0.95
    base_sub = sum(len(event["lanes"]) < 8 for event in base.trace if event["decode_capacity"])
    coal_sub = sum(len(event["lanes"]) < 8 for event in coal.trace if event["decode_capacity"])
    assert coal_sub <= base_sub // 2, f"coal_sub={coal_sub}, base_sub={base_sub}"
    # Under low speculative acceptance, coalescing also reduces max TTFT and sub-batch rounds.
    low_base_policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service", 0.0))
    low_coal_policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    low_base = run(workloads()["burst_eight_low"], catalog(), Value(64), scheduler=low_base_policy, horizon_ms=15000)
    low_coal = run(workloads()["burst_eight_low"], catalog(), Value(64), scheduler=low_coal_policy, horizon_ms=15000)
    assert low_coal.summary["unfinished"] == 0
    assert max(row["ttft_ms"] for row in low_coal.requests) < max(row["ttft_ms"] for row in low_base.requests)
    low_base_sub = sum(len(event["lanes"]) < 8 for event in low_base.trace if event["decode_capacity"])
    low_coal_sub = sum(len(event["lanes"]) < 8 for event in low_coal.trace if event["decode_capacity"])
    assert low_coal_sub < low_base_sub, f"low_coal_sub={low_coal_sub}, low_base_sub={low_base_sub}"


def test_coalescing_surplus_vanishes_at_saturated_batch_and_single_token_budget():
    graphs = (
        Graph("prefill-512", 10.0, prefill_capacity=512),
        Graph("decode-b4", 20.0, decode_capacity=4),
        Graph("decode-b8", 45.0, decode_capacity=8),
    )
    decoders = [View(f"d{i}", 0, 256, ()) for i in range(4)]
    # Saturated batch (4/20 > 5/45) with a single queued prefill yields zero coalescing bonus.
    policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    policy.prepare([*decoders, View("p0", 512, 256, ())], graphs)
    assert not policy._coalesce_token and not policy._coalesce_per_ms

    # Single-token output budget finishes on prefill and never enters decode, so bonus is zero.
    graphs_growing = (
        Graph("prefill-512", 10.0, prefill_capacity=512),
        Graph("decode-b1", 20.0, decode_capacity=1),
        Graph("decode-b2", 22.0, decode_capacity=2),
    )
    policy.prepare([View("d0", 0, 256, ()), View("p0", 512, 1, ())], graphs_growing)
    assert not policy._coalesce_token and not policy._coalesce_per_ms

    # With 4 queued prefills and a faster B=8 bucket (8/32 > 4/20), multi-step K->K+m activates.
    graphs_jump = (
        Graph("prefill-512", 10.0, prefill_capacity=512),
        Graph("decode-b4", 20.0, decode_capacity=4),
        Graph("decode-b8", 32.0, decode_capacity=8),
    )
    prefills = [View(f"p{i}", 512, 256, ()) for i in range(4)]
    policy.prepare([*decoders, *prefills], graphs_jump)
    assert all(policy._coalesce_per_ms.get(p.name, 0.0) > 0.0 for p in prefills)


def test_coalescing_cohort_average_horizon_and_time_potential_preserve_tails():
    graphs = (
        Graph("prefill-128", 18.0, prefill_capacity=128),
        Graph("prefill-512", 29.0, prefill_capacity=512),
        Graph("prefill-1024", 39.0, prefill_capacity=1024),
        Graph("decode-b4", 20.0, decode_capacity=4),
        Graph("decode-b8", 28.0, decode_capacity=8),
    )
    cfg = UtilityConfig(16, 0, 100, 0.0, "service", 64.0)

    # Staggered cohort [2, 200, 200, 200] must retain cohort-averaged horizon (48.5/64),
    # not collapse to min(rem_i) = 2.
    staggered = [View("d0", 0, 2, ()), *(View(f"d{i}", 0, 200, ()) for i in range(1, 4))]
    full = [View(f"d{i}", 0, 200, ()) for i in range(4)]
    prefills = [View(f"p{i}", 550, 200, ()) for i in range(4)]
    p_stag = UtilityScheduler(Value(64), cfg)
    p_full = UtilityScheduler(Value(64), cfg)
    p_stag.prepare([*staggered, *prefills], graphs)
    p_full.prepare([*full, *prefills], graphs)
    raw_stag = p_stag._coalesce_per_ms["p0"] * math.exp(p_stag.log_scale)
    raw_full = p_full._coalesce_per_ms["p0"] * math.exp(p_full.log_scale)
    assert math.isclose(raw_stag / raw_full, (2.0 + 64.0 * 3) / (4.0 * 64.0), rel_tol=1e-9)

    # On a 550-token prompt (T_min(550) = 39ms via prefill-1024; slicing 512 leaves 38 tokens
    # needing 18ms), time-potential coalescing strictly prefers finishing in prefill-1024
    # (delta_ms = 39ms, rate = V/39) over slicing into prefill-512 (delta_ms = 21ms, rate = 21/29 * V/39).
    from scripts.scheduling_sim.model import Lane
    p_nocoal = UtilityScheduler(Value(64), UtilityConfig(16, 0, 100, 0.0, "service", 0.0))
    p_nocoal.prepare([*full, *prefills], graphs)
    coal_1024 = (
        p_full.lane_value(Lane("p0", 550, 1, 1.0, 1.0)) * math.exp(p_full.log_scale)
        - p_nocoal.lane_value(Lane("p0", 550, 1, 1.0, 1.0)) * math.exp(p_nocoal.log_scale)
    )
    coal_512 = (
        p_full.lane_value(Lane("p0", 512, 1, 0.0, 1.0)) * math.exp(p_full.log_scale)
        - p_nocoal.lane_value(Lane("p0", 512, 1, 0.0, 1.0)) * math.exp(p_nocoal.log_scale)
    )
    assert math.isclose(coal_1024 / 39.0, raw_full, rel_tol=1e-9)
    assert math.isclose(coal_512 / 29.0, raw_full * (21.0 / 29.0), rel_tol=1e-9)
    assert coal_1024 / 39.0 > coal_512 / 29.0

    # End-to-end choose(): with intrinsic + coalescing scoring (zero initial fairness bias),
    # on the 550-token prompt prefill-1024 beats tail-creating prefill-512 and decode-b4.
    p_choose = UtilityScheduler(Value(64), UtilityConfig(0, 0, 100, 0.0, "service", 64.0))
    chosen_full = p_choose.choose([*full, *prefills], graphs)
    assert chosen_full.graph.name == "prefill-1024"
    assert chosen_full.lanes[0].prefill == 550

    # After an earlier chunk (or anchor split) leaves a 5-token residual tail (rem=5, T_min=18ms),
    # the tail retains the full coalescing unlock rate V_unlock / T_min(init) via lane_value()
    # instead of collapsing to 5 / 550 (~0.9%), and choose() dispatches prefill-128 for p0.
    tail_views = [*full, View("p0", 5, 200, ()), *prefills[1:]]
    p_full.prepare(tail_views, graphs)
    p_nocoal.prepare(tail_views, graphs)
    tail_coal = (
        p_full.lane_value(Lane("p0", 5, 1, 1.0, 1.0)) * math.exp(p_full.log_scale)
        - p_nocoal.lane_value(Lane("p0", 5, 1, 1.0, 1.0)) * math.exp(p_nocoal.log_scale)
    )
    assert math.isclose(tail_coal / 18.0, raw_full, rel_tol=1e-9)
    all_tails = [*full, *(View(f"p{i}", 5, 200, ()) for i in range(4))]
    chosen_tail = p_choose.choose(all_tails, graphs)
    assert chosen_tail.graph.name == "prefill-128"
    assert chosen_tail.lanes[0].prefill == 5


def test_coalescing_exact_multi_bucket_dp_and_cold_start_fallback():
    # Standard 2 + p/64 ms catalog: T_min(3072) = 2048(34) + 1024(18) = 52 ms < T_min(4096) = 66 ms,
    # T_min(3584) = 2048(34) + 1024(18) + 512(10) = 62 ms.
    std_graphs = tuple(
        Graph(f"prefill-{p}", 2.0 + p / 64.0, prefill_capacity=p)
        for p in (64, 128, 256, 512, 1024, 2048, 4096)
    ) + (
        Graph("decode-b4", 20.0, decode_capacity=4),
        Graph("decode-b8", 28.0, decode_capacity=8),
    )
    cfg = UtilityConfig(16, 0, 100, 0.0, "service", 64.0)
    sched = UtilityScheduler(Value(64), cfg)
    decoders = [View(f"d{i}", 0, 200, ()) for i in range(4)]
    prefills = [View(f"p{i}", 4096, 200, ()) for i in range(4)]
    sched.prepare([*decoders, *prefills], std_graphs)
    assert math.isclose(sched._min_prefill_time_ms(4096), 66.0, rel_tol=1e-12)
    assert math.isclose(sched._min_prefill_time_ms(3072), 52.0, rel_tol=1e-12)
    assert math.isclose(sched._min_prefill_time_ms(3584), 62.0, rel_tol=1e-12)
    # Verify exact monotonicity across all sub-chunk remainders.
    prev = 0.0
    for rem in range(1, 4097):
        cur = sched._min_prefill_time_ms(rem)
        assert cur >= prev - 1e-12
        prev = cur

    # Wide bucket gap [128:18, 512:29, 1024:39, 4096:150]: T_min(2500) = 1024 + 1024 + 512 = 107 ms.
    wide_graphs = (
        Graph("prefill-128", 18.0, prefill_capacity=128),
        Graph("prefill-512", 29.0, prefill_capacity=512),
        Graph("prefill-1024", 39.0, prefill_capacity=1024),
        Graph("prefill-4096", 150.0, prefill_capacity=4096),
        Graph("decode-b4", 20.0, decode_capacity=4),
        Graph("decode-b8", 28.0, decode_capacity=8),
    )
    sched_wide = UtilityScheduler(Value(64), cfg)
    sched_wide.prepare([*decoders, *(View(f"p{i}", 2500, 200, ()) for i in range(4))], wide_graphs)
    assert math.isclose(sched_wide._min_prefill_time_ms(2500), 107.0, rel_tol=1e-12)
    assert math.isclose(sched_wide._min_prefill_time_ms(1476), 68.0, rel_tol=1e-12)

    # Cold-start fallback when no prefill graph is in known_graphs: uses uniform _coalesce_token.
    sched_cold = UtilityScheduler(Value(64), cfg)
    sched_cold.prepare(
        [*decoders, *prefills],
        std_graphs,
        known_graphs={"decode-b4", "decode-b8"},
    )
    assert not sched_cold._coalesce_per_ms
    assert all(sched_cold._coalesce_token.get(p.name, 0.0) > 0.0 for p in prefills)


def test_coalescing_bounded_1d_dp_adversarial_catalogs():
    import time

    cfg = UtilityConfig(16, 0, 100, 0.0, "service", 64.0)
    decoders = [View(f"d{i}", 0, 200, ()) for i in range(4)]

    # 1. Adversarial 25-bucket 64-aligned catalog: [16000, 16064, ..., 16000 + 64 * 23, 262144], rem=192064.
    caps_64 = [16000 + 64 * i for i in range(24)] + [262144]
    graphs_64 = tuple(
        Graph(
            f"prefill-{cap}",
            cap * (0.010002 if i == 0 else (0.010000 if i == len(caps_64) - 1 else 0.010050)),
            prefill_capacity=cap,
        )
        for i, cap in enumerate(caps_64)
    ) + (
        Graph("decode-b4", 20.0, decode_capacity=4),
        Graph("decode-b8", 28.0, decode_capacity=8),
    )
    sched_64 = UtilityScheduler(Value(64), cfg)
    prefills_64 = [View(f"p{i}", 192064, 200, ()) for i in range(4)]
    t0 = time.perf_counter()
    sched_64.prepare([*decoders, *prefills_64], graphs_64)
    val_64 = sched_64._min_prefill_time_ms(192064)
    elapsed_64_ms = (time.perf_counter() - t0) * 1000.0
    assert sched_64._min_prefill_time_ms(0) == 0.0
    assert math.isfinite(val_64) and val_64 > 0.0
    assert elapsed_64_ms < 5.0, f"25-bucket 64-aligned DP took {elapsed_64_ms:.2f}ms (>= 5ms)"
    prev = 0.0
    for rem in range(1, 262144 * 2 + 1, 512):
        cur = sched_64._min_prefill_time_ms(rem)
        assert cur >= prev - 1e-12
        prev = cur
    assert (
        sched_64._min_prefill_time_ms(262143)
        <= sched_64._min_prefill_time_ms(262144) + 1e-12
        <= sched_64._min_prefill_time_ms(262145) + 1e-12
    )

    # 2. Adversarial 25-bucket gcd=2 catalog: [500, 502, ..., 546, 8192], rem in {4001, 6001, 7501}.
    caps_2 = [500 + 2 * i for i in range(24)] + [8192]
    graphs_2 = tuple(
        Graph(
            f"prefill-{cap}",
            cap * (0.010002 if i == 0 else (0.010000 if i == len(caps_2) - 1 else 0.010050)),
            prefill_capacity=cap,
        )
        for i, cap in enumerate(caps_2)
    ) + (
        Graph("decode-b4", 20.0, decode_capacity=4),
        Graph("decode-b8", 28.0, decode_capacity=8),
    )
    sched_2 = UtilityScheduler(Value(64), cfg)
    prefills_2 = [View(f"p{i}", 7501, 200, ()) for i in range(4)]
    t1 = time.perf_counter()
    sched_2.prepare([*decoders, *prefills_2], graphs_2)
    vals_2 = [sched_2._min_prefill_time_ms(r) for r in (4001, 6001, 7501)]
    elapsed_2_ms = (time.perf_counter() - t1) * 1000.0
    assert all(math.isfinite(v) and v > 0.0 for v in vals_2)
    assert elapsed_2_ms < 5.0, f"25-bucket gcd=2 DP took {elapsed_2_ms:.2f}ms (>= 5ms)"
    prev2 = 0.0
    for rem in range(1, 8192 * 2 + 1, 17):
        cur = sched_2._min_prefill_time_ms(rem)
        assert cur >= prev2 - 1e-12
        prev2 = cur


def test_coalescing_coarse_dp_downward_quantization_prevents_phantom_slicing():
    # Verify conservative downward quantization eliminates phantom 1-token cliffs at m * chunk_cap,
    # prices small tails (rem <= cap < step) via exact single launches, and causes choose() to
    # select prefill-262144 on an exact 262144-token prompt across both coarse 64-aligned catalogs.
    base_caps = [16000 + 64 * i for i in range(24)] + [262144]
    with_512_caps = [512] + base_caps
    decoders = [View(f"d{i}", 0, 200, ()) for i in range(4)]
    cfg_choose = UtilityConfig(0, 0, 100, 0.0, "service", 64.0)

    for label, caps in (("no_512", base_caps), ("with_512", with_512_caps)):
        graphs = tuple(
            Graph(
                f"prefill-{cap}",
                cap * (
                    0.010000 if cap == 262144
                    else 0.010002 if cap == 16000
                    else 0.010060 if cap == 512
                    else 0.010050
                ),
                prefill_capacity=cap,
            )
            for cap in caps
        ) + (
            Graph("decode-b4", 20.0, decode_capacity=4),
            Graph("decode-b8", 28.0, decode_capacity=8),
        )
        prefills = [View(f"p{i}", 262144, 200, ()) for i in range(4)]
        sched = UtilityScheduler(Value(64), cfg_choose)
        sched.prepare([*decoders, *prefills], graphs)
        assert math.isclose(
            sched._min_prefill_time_ms(262143),
            sched._min_prefill_time_ms(262144),
            rel_tol=1e-12,
        ), f"{label}: phantom 1-token cliff at chunk_cap"
        assert math.isclose(
            sched._min_prefill_time_ms(2 * 262144 - 1),
            sched._min_prefill_time_ms(2 * 262144),
            rel_tol=1e-12,
        ), f"{label}: phantom 1-token cliff at 2 * chunk_cap"
        chosen = sched.choose([*decoders, *prefills], graphs)
        assert chosen.graph.name == "prefill-262144", f"{label}: got {chosen.graph.name}"
        assert chosen.lanes[0].prefill == 262144

    # Exact single-launch pricing for rem <= cap < step (rem=5, cap=128, step=512).
    small_tail_graphs = (
        Graph("prefill-128", 18.0, prefill_capacity=128),
        Graph("prefill-16000", 160.032, prefill_capacity=16000),
        Graph("prefill-262144", 2621.44, prefill_capacity=262144),
        Graph("decode-b4", 20.0, decode_capacity=4),
        Graph("decode-b8", 28.0, decode_capacity=8),
    )
    sched_small = UtilityScheduler(Value(64), cfg_choose)
    sched_small.prepare([*decoders, View("p0", 262144, 200, ())], small_tail_graphs)
    assert math.isclose(sched_small._min_prefill_time_ms(5), 18.0, rel_tol=1e-12)
    assert math.isclose(sched_small._min_prefill_time_ms(128), 18.0, rel_tol=1e-12)
    assert math.isclose(sched_small._min_prefill_time_ms(129), 72.0, rel_tol=1e-12)
    assert math.isclose(
        sched_small._min_prefill_time_ms(262143),
        sched_small._min_prefill_time_ms(262144),
        rel_tol=1e-12,
    )

    # Adversarial coarse catalogs from prime, dense, single-small, and tiny-bucket regimes.
    primes = [
        503, 509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599, 601, 607,
        613, 617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677, 683, 691, 701,
    ]
    adversarial_cases = [
        (
            "prime_8192",
            [(p, p * 0.01005) for p in primes] + [(8192, 81.92)],
            8192,
        ),
        (
            "dense_36_16384",
            [(256, 2.58)] + [(273 + 17 * i, (273 + 17 * i) * 0.01005) for i in range(34)] + [(16384, 163.84)],
            16384,
        ),
        (
            "single_33_16384",
            [(33, 0.30), (16384, 100.0)],
            16384,
        ),
        (
            "tiny_low_16384",
            [(1, 0.15), (3, 0.20), (7, 0.25), (16384, 100.0)],
            16384,
        ),
        (
            "tiny_floor_16384",
            [(1, 10.0), (3, 10.2), (7, 10.5), (16384, 100.0)],
            16384,
        ),
    ]
    for label, buckets, chunk_cap in adversarial_cases:
        graphs = tuple(
            Graph(f"prefill-{cap}", ms, prefill_capacity=cap) for cap, ms in buckets
        ) + (
            Graph("decode-b4", 20.0, decode_capacity=4),
            Graph("decode-b8", 28.0, decode_capacity=8),
        )
        prefills = [View(f"p{i}", chunk_cap, 200, ()) for i in range(4)]
        sched = UtilityScheduler(Value(64), cfg_choose)
        sched.prepare([*decoders, *prefills], graphs)
        assert math.isclose(
            sched._min_prefill_time_ms(chunk_cap - 1),
            sched._min_prefill_time_ms(chunk_cap),
            rel_tol=1e-12,
        ), f"{label}: phantom cliff at {chunk_cap}"
        chosen = sched.choose([*decoders, *prefills], graphs)
        assert chosen.graph.name == f"prefill-{chunk_cap}", f"{label}: got {chosen.graph.name}"
        assert chosen.lanes[0].prefill == chunk_cap
        if label == "tiny_floor_16384":
            assert math.isclose(sched._min_prefill_time_ms(1), 10.0, rel_tol=1e-12)
            assert math.isclose(sched._min_prefill_time_ms(5), 10.5, rel_tol=1e-12)
            assert math.isclose(sched._min_prefill_time_ms(100), 100.0, rel_tol=1e-12)


def test_cohort_shadow_qos_validation_and_pure_decode_bit_identity():
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            UtilityConfig(16, 4, 100, 0.1, "service", 64.0, bad)
    assert UtilityConfig.balanced().decode_rate_floor_tok_s == 20.0
    assert UtilityConfig.throughput().decode_rate_floor_tok_s == 0.0

    # 200 stationary pure-decode steps (prefillers == 0): balanced QoS is bit-for-bit identical to floor=0.
    requests = [
        Request(f"d{i}", 0, 5000, max_new_tokens=5000, weight=1.0 + 0.25 * (i % 3),
                acceptance=(0.7, 0.5, 0.3, 0.2, 0.1, 0.0, 0.0))
        for i in range(6)
    ]
    g = catalog()
    r_qos = run(requests, g, Value(64), scheduler=UtilityScheduler(Value(64), UtilityConfig.balanced()), horizon_ms=4000)
    r_base = run(requests, g, Value(64), scheduler=UtilityScheduler(Value(64), UtilityConfig.balanced(0.0)), horizon_ms=4000)
    assert len(r_qos.trace) >= 100
    assert r_qos.trace == r_base.trace
    assert r_qos.summary == r_base.summary


def test_cohort_shadow_qos_self_calibration_overshoot_and_anti_starvation():
    from scripts.scheduling_sim.utility import cubic_overshoot_integral
    from scripts.scheduling_sim.model import Action, Lane

    # 1. SM120 vs 4x GB10 self-calibration.
    sm120_graphs = (
        Graph("prefill-512", 29.0, prefill_capacity=512),
        Graph("prefill-16384", 228.0, prefill_capacity=16384),
        Graph("spec-b16-w4", 15.6, decode_capacity=16, width=4),
    )
    # Survival [0.80, 0.52, 0.30] => conditional [0.80, 0.52/0.80, 0.30/0.52] => E[out]=2.62.
    acc_sm120 = (0.80, 0.52 / 0.80, 0.30 / 0.52)
    sched_sm = UtilityScheduler(Value(64), UtilityConfig.balanced())
    views_sm = [*(View(f"d{i}", 0, 200, acc_sm120) for i in range(16)), View("p0", 512, 200, acc_sm120)]
    sched_sm.prepare(views_sm, sm120_graphs)
    r_floor, b_guard, _ = sched_sm._last_qos_state
    assert math.isclose(r_floor, 0.020, rel_tol=1e-9)
    assert math.isclose(b_guard, 70.2, rel_tol=1e-6)

    gb10_graphs = (
        Graph("prefill-512", 98.0, prefill_capacity=512),
        Graph("prefill-16384", 1302.0, prefill_capacity=16384),
        Graph("spec-b12-w4", 108.0, decode_capacity=12, width=4),
    )
    # Survival [0.75, 0.50, 0.25] => E[out]=2.50.
    acc_gb10 = (0.75, 0.50 / 0.75, 0.25 / 0.50)
    sched_gb = UtilityScheduler(Value(64), UtilityConfig.balanced())
    views_gb = [*(View(f"d{i}", 0, 200, acc_gb10) for i in range(12)), View("p0", 512, 200, acc_gb10)]
    sched_gb.prepare(views_gb, gb10_graphs)
    r_floor_gb, b_guard_gb, _ = sched_gb._last_qos_state
    assert math.isclose(r_floor_gb, 0.72 * (2.50 / 108.0), rel_tol=1e-6)
    assert math.isclose(b_guard_gb, 270.0, rel_tol=1e-6)

    # 2. Cubic overshoot guard sign, overflow safety, & cancellation.
    assert cubic_overshoot_integral(0.0, 70.2, 70.2) == 0.0
    assert cubic_overshoot_integral(0.0, 1e80, 1.0) == 0.0
    assert math.isclose(cubic_overshoot_integral(0.0, 140.4, 70.2), 0.6 * 70.2 * 70.2 / 4.0, rel_tol=1e-12)
    # Served decode action cancels cubic overshoot, excluded prefill pays it.
    sched_sm.prepare(views_sm, sm120_graphs, now_ms=100.0)
    prefill_act = Action(sm120_graphs[1], (Lane("p0", 512, 1, 1.0, 1.0),))
    s_guarded = sched_sm.score(prefill_act)
    sched_sm._guard_budget_ms = 0.0
    s_linear = sched_sm.score(prefill_act)
    assert s_guarded < s_linear

    # 3. Bounded headroom-gated aged SRPT orders short ahead of heavy when fresh (~4.44x ratio),
    #    breaks starvation past exact crossover t_cross = 4 * 228 * sqrt(912 / 29 - 1) = 5,032 ms,
    #    stays strictly bounded even at extreme wait, and vanishes when u_max > 0.8.
    from scripts.scheduling_sim.utility import ServicePrice
    sched_srpt = UtilityScheduler(Value(64), UtilityConfig.balanced())
    decs_sat = [View(f"d{i}", 0, 200, acc_sm120, last_service_ms=0.0) for i in range(16)]
    views_fresh = [
        *decs_sat,
        View("heavy", 65536, 128, acc_sm120, last_service_ms=0.0),
        View("short", 450, 128, acc_sm120, last_service_ms=0.0),
    ]
    sched_srpt.prepare(views_fresh, sm120_graphs, now_ms=0.0)
    for i in range(16):
        sched_srpt.prices[f"d{i}"].tokens = ServicePrice(16.0, 0.10, 0.0)
    sched_srpt.prepare(views_fresh, sm120_graphs, now_ms=0.0)
    assert sched_srpt._coalesce_per_ms["short"] > sched_srpt._coalesce_per_ms["heavy"] * 4.0
    # Advance to t = 6000ms (> 5,032ms crossover) with fresh short arriving at t = 6000ms while heavy arrived at t = 0ms.
    views_aged = [
        *(View(f"d{i}", 0, 200, acc_sm120, last_service_ms=6000.0) for i in range(16)),
        View("heavy", 65536, 128, acc_sm120, last_service_ms=0.0),
        View("short_new", 450, 128, acc_sm120, last_service_ms=6000.0),
    ]
    sched_srpt.prepare(views_aged, sm120_graphs, now_ms=6000.0)
    assert sched_srpt._coalesce_per_ms["heavy"] > sched_srpt._coalesce_per_ms["short_new"]
    # Even at extreme wait (1e9 ms), SRPT credit stays strictly below 8 * decode_value / T_prefill_max.
    views_extreme = [
        *(View(f"d{i}", 0, 200, acc_sm120, last_service_ms=1e9) for i in range(16)),
        View("heavy", 65536, 128, acc_sm120, last_service_ms=0.0),
    ]
    sched_srpt.prepare(views_extreme, sm120_graphs, now_ms=1e9)
    unscaled_heavy = sched_srpt._coalesce_per_ms["heavy"] * math.exp(sched_srpt.log_scale)
    assert unscaled_heavy <= (64.0 * 8.0 / 228.0) * (1.0 + 1e-9)


def test_cohort_shadow_qos_p25_age_escape_large_cohort_mixed_tmax_and_cli():
    from scripts.scheduling_sim.utility import ServicePrice
    from scripts.scheduling_sim.__main__ import main as sim_main

    # 1. Python p25 vs min: 1/8 dipped stays attenuated (< 1.0); 3/8 dipped restores 1.0.
    graphs = (
        Graph("prefill-512", 30.0, prefill_capacity=512),
        Graph("decode-b8-w1", 14.0, decode_capacity=8, width=1),
    )
    sched = UtilityScheduler(Value(64), UtilityConfig.balanced())
    decs = [View(f"d{i}", 0, 200, (), last_service_ms=0.0) for i in range(8)]
    views = [*decs, View("p0", 512, 200, (), last_service_ms=0.0)]
    sched.prepare(views, graphs, now_ms=0.0)
    for i in range(8):
        rate = 0.012 if i == 7 else 0.090
        sched.prices[f"d{i}"].tokens = ServicePrice(16.0, rate, 0.0)
    sched.prepare(views, graphs, now_ms=0.0)
    _, b_guard, phi_one_dip = sched._last_qos_state
    assert phi_one_dip < 1.0, f"1/8 dipped lane must stay attenuated by p25: {phi_one_dip}"

    for i in range(8):
        rate = 0.012 if i >= 5 else 0.090
        sched.prices[f"d{i}"].tokens = ServicePrice(16.0, rate, 0.0)
    sched.prepare(views, graphs, now_ms=0.0)
    _, _, phi_three_dip = sched._last_qos_state
    assert math.isclose(phi_three_dip, 1.0, rel_tol=1e-12)

    # 2. u_max > 0.8 age-escape valve: 0.75 * b_guard stays attenuated (< 1.0) with active SRPT;
    #    0.85 * b_guard restores phi_cohort == 1.0 and zeroes SRPT.
    for i in range(8):
        sched.prices[f"d{i}"].tokens = ServicePrice(16.0, 0.090, 0.0)
    now_ms = 500.0
    views_below = [
        View("d0", 0, 200, (), last_service_ms=now_ms - 0.75 * b_guard),
        *(View(f"d{i}", 0, 200, (), last_service_ms=now_ms) for i in range(1, 8)),
        View("p0", 512, 200, (), last_service_ms=now_ms),
    ]
    sched.prepare(views_below, graphs, now_ms=now_ms)
    assert sched._last_qos_state[2] < 1.0
    assert sched._coalesce_per_ms.get("p0", 0.0) > 0.0

    views_above = [
        View("d0", 0, 200, (), last_service_ms=now_ms - 0.85 * b_guard),
        *(View(f"d{i}", 0, 200, (), last_service_ms=now_ms) for i in range(1, 8)),
        View("p0", 512, 200, (), last_service_ms=now_ms),
    ]
    sched.prepare(views_above, graphs, now_ms=now_ms)
    assert math.isclose(sched._last_qos_state[2], 1.0, rel_tol=1e-12)
    assert sched._coalesce_per_ms.get("p0", 0.0) == 0.0

    # 3. Large cohort (40 active decoders > 32) p25 indexing boundary.
    big_graphs = (
        Graph("prefill-512", 30.0, prefill_capacity=512),
        Graph("decode-b40-w1", 52.0, decode_capacity=40, width=1),
    )
    sched_big = UtilityScheduler(Value(64), UtilityConfig.balanced())
    big_views = [*(View(f"d{i}", 0, 200, (), last_service_ms=0.0) for i in range(40)), View("p0", 512, 200, (), last_service_ms=0.0)]
    sched_big.prepare(big_views, big_graphs, now_ms=0.0)
    for i in range(40):
        rate = 0.010 if i < 10 else 0.090
        sched_big.prices[f"d{i}"].tokens = ServicePrice(16.0, rate, 0.0)
    sched_big.prepare(big_views, big_graphs, now_ms=0.0)
    assert sched_big._last_qos_state[2] < 1.0
    sched_big.prices["d10"].tokens = ServicePrice(16.0, 0.010, 0.0)
    sched_big.prepare(big_views, big_graphs, now_ms=0.0)
    assert math.isclose(sched_big._last_qos_state[2], 1.0, rel_tol=1e-12)

    # 4. Mixed-catalog t_prefill_max uses pure prefill graphs (66.0 ms) before mixed graphs (95.8 ms),
    #    matching Rust ResolvedPrefillCatalog::max_prefill_ms(), and falls back to mixed when pure absent.
    mixed_cat = catalog(mixed=True)
    sched_m = UtilityScheduler(Value(64), UtilityConfig.balanced())
    sat_decs = [View(f"d{i}", 0, 200, (1.0,) * 7, last_service_ms=1000.0) for i in range(16)]
    p_view = View("p0", 4096, 128, (), last_service_ms=0.0)
    sched_m.prepare([*sat_decs, p_view], mixed_cat, now_ms=1000.0)
    for i in range(16):
        sched_m.prices[f"d{i}"].tokens = ServicePrice(16.0, 0.20, 0.0)
    sched_m.prepare([*sat_decs, p_view], mixed_cat, now_ms=1000.0)
    phi_m = sched_m._last_qos_state[2]
    t_pure = 66.0
    ar = 1000.0 / (4.0 * t_pure)
    a2 = ar * ar
    expected_srpt = 64.0 * 8.0 * (1.0 - phi_m) * ((1.0 + a2) / (1.0 + (66.0 / t_pure) + a2)) / t_pure
    actual_srpt = sched_m._coalesce_per_ms["p0"] * math.exp(sched_m.log_scale)
    assert math.isclose(actual_srpt, expected_srpt, rel_tol=1e-9), (
        f"mixed catalog must use pure t_prefill_max=66.0ms (expected {expected_srpt}, got {actual_srpt})"
    )
    # Fallback when no pure prefill graphs exist: uses mixed prefill duration (95.8 ms).
    mixed_only = tuple(g for g in mixed_cat if not (g.prefill_capacity > 0 and g.decode_capacity == 0))
    sched_mo = UtilityScheduler(Value(64), UtilityConfig.balanced())
    sched_mo.prepare([*sat_decs, p_view], mixed_only, now_ms=1000.0)
    for i in range(16):
        sched_mo.prices[f"d{i}"].tokens = ServicePrice(16.0, 0.20, 0.0)
    sched_mo.prepare([*sat_decs, p_view], mixed_only, now_ms=1000.0)
    assert sched_mo._coalesce_per_ms.get("p0", 0.0) > 0.0

    # 5. CLI rejects --policy value --decode-rate-floor.
    import sys
    old_argv = sys.argv
    try:
        sys.argv = ["scheduling_sim", "--decode-values", "64", "--policy", "value", "--decode-rate-floor", "20"]
        with pytest.raises(SystemExit) as excinfo:
            sim_main()
        assert excinfo.value.code == 2
    finally:
        sys.argv = old_argv


def test_cohort_shadow_qos_floor_budget_clawback_blocks_wlb_overshoot_and_chaining():
    from scripts.scheduling_sim.utility import linear_overshoot_ms

    # 1. linear_overshoot_ms edge cases and interval additivity.
    assert linear_overshoot_ms(0.0, 200.0, 200.0) == 0.0
    assert linear_overshoot_ms(100.0, 100.0, 50.0) == 0.0
    assert linear_overshoot_ms(0.0, 100.0, 0.0) == 0.0
    assert linear_overshoot_ms(float("nan"), 100.0, 50.0) == 0.0
    assert math.isclose(linear_overshoot_ms(0.0, 350.0, 200.0), 150.0, rel_tol=1e-12)
    assert math.isclose(
        linear_overshoot_ms(100.0, 250.0, 200.0) + linear_overshoot_ms(250.0, 420.0, 200.0),
        linear_overshoot_ms(100.0, 420.0, 200.0),
        rel_tol=1e-12,
    )

    # 2. Above-floor GB10-like WLB regime: 6 healthy decoders (~43 tok/s, T_floor ~ 239ms)
    #    facing a 4.5K burst prefill (720ms) vs decode (110ms) and back-to-back chaining.
    cat_720 = (
        Graph("prefill-4500", 720.0, prefill_capacity=4500),
        Graph("prefill-16384", 1700.0, prefill_capacity=16384),
        Graph("decode-b8-w8", 110.0, decode_capacity=8, width=8),
    )
    acc = (0.90, 0.88, 0.85, 0.80, 0.75, 0.70, 0.65)
    from scripts.scheduling_sim.model import expected_output
    e_out = expected_output(acc, 8)

    def warm_and_eval(cat, floor_tok_s, wait_ms, age_ms):
        sc = UtilityScheduler(Value(64.0), UtilityConfig.balanced(decode_rate_floor_tok_s=floor_tok_s))
        now = 2000.0
        warm = [View(f"bg{i}", 0, 160, acc, 1.0, now - 110.0) for i in range(6)]
        for _ in range(25):
            act = sc.choose(warm, cat, now)
            sc.observe(
                act.graph.duration_ms,
                [{"request": l.name, "prefill": l.prefill, "emitted": l.expected_output} for l in act.lanes],
            )
            now += act.graph.duration_ms
            warm = [View(f"bg{i}", 0, 160, acc, 1.0, now) for i in range(6)]
        p_arr = now
        mix = [View(f"bg{i}", 0, 160, acc, 1.0, now) for i in range(6)] + [View("long0", 4500, 48, acc, 1.0, p_arr)]
        sc.prepare(mix, cat, now)
        for _ in range(int(wait_ms // 110.0)):
            sc.observe(110.0, [{"request": f"bg{i}", "prefill": 0, "emitted": e_out} for i in range(6)])
            now += 110.0
        eval_views = [View(f"bg{i}", 0, 160, acc, 1.0, now - age_ms) for i in range(6)] + [
            View("long0", 4500, 48, acc, 1.0, p_arr)
        ]
        act = sc.choose(eval_views, cat, now)
        return sc, act

    # At wait=1600ms, the 720ms burst prefill (~3x T_floor) is blocked in favor of decode
    # while relaxed_fairness_per_ms is positive and floor_budget_ms matches o_bar / r_floor.
    sc_qos, act_qos = warm_and_eval(cat_720, 20.0, wait_ms=1600.0, age_ms=0.0)
    assert sc_qos._last_qos_state is not None
    r_floor, _, phi = sc_qos._last_qos_state
    assert phi < 0.5
    assert math.isclose(sc_qos._floor_budget_ms, e_out / r_floor, rel_tol=1e-6)
    assert all(sc_qos._relaxed_fairness_per_ms.get(f"bg{i}", 0.0) > 0.0 for i in range(6))
    assert act_qos.graph.name == "decode-b8-w8", (
        f"720ms burst prefill must not preempt healthy decoders past T_floor: chose {act_qos.graph.name}"
    )

    # Multi-bucket catalog: after 1 prefill (age=210ms), a 2nd 230ms chunk pushing age to 440ms (> T_floor)
    # is blocked in favor of decode, whereas at age=0 a chunk fitting inside T_floor is still allowed.
    cat_multi = (
        Graph("prefill-1024", 150.0, prefill_capacity=1024),
        Graph("prefill-2048", 230.0, prefill_capacity=2048),
        Graph("prefill-4096", 480.0, prefill_capacity=4096),
        Graph("prefill-6144", 720.0, prefill_capacity=6144),
        Graph("prefill-16384", 1700.0, prefill_capacity=16384),
        Graph("decode-b8-w8", 110.0, decode_capacity=8, width=8),
    )
    _, act_fit = warm_and_eval(cat_multi, 20.0, wait_ms=1500.0, age_ms=0.0)
    assert act_fit.graph.name == "prefill-2048", (
        f"chunk within T_floor (230ms <= 238ms) should remain eligible at age=0: chose {act_fit.graph.name}"
    )
    _, act_chain = warm_and_eval(cat_multi, 20.0, wait_ms=1500.0, age_ms=210.0)
    assert act_chain.graph.name == "decode-b8-w8", (
        f"back-to-back 2nd chunk chaining past T_floor must yield to decode: chose {act_chain.graph.name}"
    )

    # 3. Below-floor starved cohort (WLA regime): phi_cohort == 1.0 -> zero clawback state.
    sc_starved = UtilityScheduler(Value(64.0), UtilityConfig.balanced(decode_rate_floor_tok_s=20.0))
    starved_views = [View(f"bg{i}", 0, 160, acc, 1.0, 2000.0) for i in range(6)] + [
        View("heavy", 24800, 48, acc, 1.0, 2000.0)
    ]
    sc_starved.prepare(starved_views, cat_multi, 2000.0)
    for _ in range(10):
        sc_starved.observe(500.0, [])
    sc_starved.prepare(starved_views, cat_multi, 7000.0)
    assert sc_starved._last_qos_state is not None
    assert math.isclose(sc_starved._last_qos_state[2], 1.0, rel_tol=1e-12)
    assert not sc_starved._relaxed_fairness_per_ms
