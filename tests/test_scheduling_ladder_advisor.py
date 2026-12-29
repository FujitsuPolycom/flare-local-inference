# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from dataclasses import asdict, replace

import pytest

from ignition import planning
from ignition.components import capacity as cap
from ignition.declaration import Checkpoint, RankCosts, Recipe
from ignition.parameters import (
    MixedPrefillParameters,
    ParameterContext,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
)
from scripts.scheduling_sim.ladder_advisor import (
    GIB,
    HEADROOM_CHUNK_TOKEN_BYTES,
    HEADROOM_CHUNK_TOKENS,
    KIB,
    MIB,
    MINIMUM_REQUEST_TOKENS,
    LadderSpec,
    MemoryModel,
    build_synthetic_catalog,
    classify_profile,
    filter_catalog_for_ladder,
    format_report,
    main,
    recommend_ladder,
    replay_trace,
)
from scripts.scheduling_sim.model import Value
from scripts.scheduling_sim.simulator import run as sim_run
from scripts.scheduling_sim.trace import (
    TraceRecord,
    load_requests,
    load_trace,
    trace_statistics,
)
from scripts.scheduling_sim.utility import UtilityConfig
from scripts.scheduling_sim.workloads import catalog as synthetic_catalog


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _make_session_trace(
    *,
    num_sessions: int,
    turns_per_session: int,
    prompt_tokens: int = 32_768,
    cached_prefix_tokens: int = 30_720,
    output_tokens: int = 96,
    stagger_ms: float = 20.0,
    think_ms: float = 150.0,
) -> list[TraceRecord]:
    records: list[TraceRecord] = []
    for session in range(num_sessions):
        for turn in range(turns_per_session):
            arrival_ms = session * stagger_ms + turn * 2000.0
            records.append(
                TraceRecord(
                    name=f"s{session}-t{turn}",
                    arrival_ms=arrival_ms,
                    prompt_tokens=prompt_tokens,
                    cached_prefix_tokens=cached_prefix_tokens,
                    computed_prompt_tokens=prompt_tokens - cached_prefix_tokens,
                    output_tokens=output_tokens,
                    max_new_tokens=4096,
                    session_id=f"sess-{session}",
                    think_ms=think_ms,
                    acceptance=(0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.15),
                )
            )
    return records


def test_load_trace_jsonl_supports_standard_fields_and_aliases(tmp_path):
    trace_file = tmp_path / "trace.jsonl"
    _write_jsonl(
        trace_file,
        [
            {
                "arrival_s": 0.25,
                "prompt_tokens": 8192,
                "cached_prefix_tokens": 6144,
                "output_tokens": 128,
                "session_id": "s-1",
            },
            {
                "name": "custom-req",
                "arrival_s": 0.5,
                "prompt_tokens": 4096,
                "prefix_tokens": 1024,
                "output_tokens": 64,
                "max_tokens": 512,
                "concurrency_group": "grp-a",
                "think_time_s": 0.2,
            },
            {
                "arrival_ms": 750.0,
                "computed_prompt_tokens": 512,
                "reused_prompt_tokens": 1536,
                "output_tokens": 32,
            },
        ],
    )
    records = load_trace(trace_file)
    assert len(records) == 3
    assert records[0].name == "req-00000"
    assert records[0].arrival_ms == pytest.approx(250.0)
    assert records[0].computed_prompt_tokens == 2048
    assert records[0].group_id == "s-1"

    assert records[1].name == "custom-req"
    assert records[1].computed_prompt_tokens == 3072
    assert records[1].max_new_tokens == 512
    assert records[1].group_id == "grp-a"
    assert records[1].think_ms == pytest.approx(200.0)

    assert records[2].prompt_tokens == 2048
    assert records[2].cached_prefix_tokens == 1536
    assert records[2].computed_prompt_tokens == 512

    requests = load_requests(trace_file)
    assert [r.prompt_tokens for r in requests] == [2048, 3072, 512]
    assert [r.arrival_ms for r in requests] == pytest.approx([250.0, 500.0, 750.0])

    stats = trace_statistics(records)
    assert stats["request_count"] == 3
    assert stats["distinct_groups"] == 2
    assert stats["span_ms"] == pytest.approx(500.0)
    assert stats["prefix_reuse_ratio"] == pytest.approx((6144 + 1024 + 1536) / (8192 + 4096 + 2048), abs=1e-4)


def test_load_trace_supports_json_object_and_nanosecond_origin(tmp_path):
    trace_file = tmp_path / "shape_trace.json"
    payload = {
        "schema": "flare-shape-trace/v1",
        "trace_start_ns": 1_000_000_000_000,
        "requests": [
            {
                "arrival_ns": 1_000_050_000_000,
                "prompt_tokens": 2048,
                "reused_prompt_tokens": 512,
                "output_tokens": 40,
            },
            {
                "arrival_ns": 1_000_250_000_000,
                "prompt_tokens": 1024,
                "reused_prompt_tokens": 0,
                "output_tokens": 20,
            },
        ],
    }
    trace_file.write_text(json.dumps(payload), encoding="utf-8")
    records = load_trace(trace_file)
    assert [r.arrival_ms for r in records] == pytest.approx([50.0, 250.0])
    assert [r.computed_prompt_tokens for r in records] == [1536, 1024]


@pytest.mark.parametrize(
    "rows,match",
    [
        ([], "empty"),
        ([{"arrival_s": -1.0, "prompt_tokens": 100, "output_tokens": 10}], "nonnegative"),
        ([{"arrival_s": 0.0, "arrival_ms": 0.0, "prompt_tokens": 100, "output_tokens": 10}], "at most one"),
        ([{"prompt_tokens": 100, "cached_prefix_tokens": 200, "output_tokens": 10}], "exceed"),
        (
            [{"prompt_tokens": 100, "cached_prefix_tokens": 10, "prefix_tokens": 20, "output_tokens": 10}],
            "conflicting",
        ),
        (
            [{"prompt_tokens": 100, "cached_prefix_tokens": 20, "computed_prompt_tokens": 30, "output_tokens": 10}],
            "must equal",
        ),
        (
            [{"prompt_tokens": 100, "cached_prefix_tokens": 60, "computed_prompt_tokens": 60, "output_tokens": 10}],
            "must equal",
        ),
        (
            [{"total_prompt_tokens": 100, "prefix_tokens": 10, "computed_prompt_tokens": 80, "output_tokens": 10}],
            "must equal",
        ),
        ([{"prompt_tokens": 100, "output_tokens": 0}], "integer >= 1"),
        (
            [
                {"name": "dup", "prompt_tokens": 100, "output_tokens": 10},
                {"name": "dup", "prompt_tokens": 100, "output_tokens": 10},
            ],
            "duplicate",
        ),
    ],
)
def test_load_trace_rejects_invalid_inputs(tmp_path, rows, match):
    trace_file = tmp_path / "bad.jsonl"
    if rows:
        _write_jsonl(trace_file, rows)
    else:
        trace_file.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_trace(trace_file)


def test_load_trace_accepts_consistent_prompt_cached_computed_triple(tmp_path):
    trace_file = tmp_path / "consistent.jsonl"
    _write_jsonl(
        trace_file,
        [
            {
                "arrival_s": 0.0,
                "prompt_tokens": 1024,
                "cached_prefix_tokens": 768,
                "computed_prompt_tokens": 256,
                "output_tokens": 16,
            },
            {
                "arrival_s": 0.1,
                "total_prompt_tokens": 512,
                "reused_prompt_tokens": 0,
                "computed_prompt_tokens": 512,
                "output_tokens": 8,
            },
        ],
    )
    records = load_trace(trace_file)
    assert [(r.prompt_tokens, r.cached_prefix_tokens, r.computed_prompt_tokens) for r in records] == [
        (1024, 768, 256),
        (512, 0, 512),
    ]
    with pytest.raises(ValueError, match="must equal"):
        TraceRecord(
            name="bad-direct",
            arrival_ms=0.0,
            prompt_tokens=100,
            cached_prefix_tokens=30,
            computed_prompt_tokens=40,
            output_tokens=8,
        )


def test_ladder_spec_matches_ignition_capacity_invariants():
    rect_spec = LadderSpec(
        max_concurrency=8,
        prefill_chunk=4096,
        draft_tokens=7,
        token_capacity=64,
        packed_verification=False,
    )
    assert rect_spec.speculative_widths == cap.sparse_speculative_widths(7) == (1, 2, 4, 8)
    assert rect_spec.effective_graph_budget is None

    spec = LadderSpec(
        max_concurrency=8,
        prefill_chunk=4096,
        draft_tokens=7,
        token_capacity=64,
        packed_verification=True,
    )
    assert spec.decode_batches == cap.batch_capacities(8) == (1, 2, 4, 6, 8)
    assert spec.prefill_ladder == cap.prefill_capacities(4096) == (256, 512, 1024, 2048, 3072, 4096)
    assert spec.speculative_widths == SpeculationParameters(draft_tokens=7, packed_verification=True).widths == (
        1, 2, 3, 4, 5, 6, 7, 8,
    )
    assert spec.effective_graph_budget == cap.default_packed_graph_budget(8, 8, 64)
    flags = spec.export_flags()
    assert "--max-concurrency" in flags and "8" in flags
    assert "--prefill-chunk-size" in flags and "4096" in flags
    assert "--speculative-token-capacity" in flags and "64" in flags
    assert "--speculative-graph-budget" in flags and str(spec.effective_graph_budget) in flags

    with pytest.raises(ValueError, match="64-aligned"):
        LadderSpec(prefill_chunk=100)
    with pytest.raises(ValueError, match="draft_tokens > 0"):
        LadderSpec(draft_tokens=0, graph_budget=8)


def test_build_synthetic_catalog_packed_verification_shapes_and_costs():
    spec = LadderSpec(
        max_concurrency=32,
        prefill_chunk=4096,
        draft_tokens=7,
        token_capacity=128,
        packed_verification=True,
        graph_budget=64,
    )
    packed_cat = build_synthetic_catalog(spec, timing_model="blackwell")
    rect_cat = build_synthetic_catalog(replace(spec, packed_verification=False, graph_budget=None), timing_model="blackwell")

    by_name = {g.name: g for g in packed_cat}
    # Sub-2x packed shapes (1.5x floors) must not be inflated into width-2 rectangular graphs.
    for inflated in ("packed-b4-w2-t6", "packed-b8-w2-t12", "packed-b16-w2-t24", "packed-b32-w2-t48"):
        assert inflated not in by_name

    # True width-2 shapes must be preserved and priced at their exact packed token counts.
    rect_by_bw = {(g.decode_capacity, g.width): g for g in rect_cat if g.decode_capacity and not g.prefill_capacity}
    for batch in (4, 8, 16, 32):
        name = f"packed-b{batch}-w2-t{batch * 2}"
        assert name in by_name
        g = by_name[name]
        assert g.decode_capacity == batch
        assert g.width == 2
        assert g.duration_ms == rect_by_bw[(batch, 2)].duration_ms

    # Every packed graph must cover decode_capacity * width <= packed_tokens and count only distinct >=2x widths.
    packed_shapes = cap.packed_speculative_shapes(32, 8, 128, 64)
    expected_keys = {
        (batch, min(8, tokens // batch))
        for batch, tokens in packed_shapes
        if tokens // batch >= 2
    }
    packed_graphs = [g for g in packed_cat if g.name.startswith("packed-")]
    assert len(packed_graphs) == len(expected_keys)
    for g in packed_graphs:
        packed_tokens = int(g.name.rsplit("-t", 1)[1])
        assert g.decode_capacity * g.width <= packed_tokens
        expected_ms = round(10.5 + 1.4 * g.decode_capacity + 0.95 * packed_tokens + 1.2 * (g.width - 1), 2)
        assert g.duration_ms == expected_ms

    # Default budget at C=4 omits the single 1.5x shape (4, 6) and retains the 9 >=2x packed shapes.
    c4_spec = LadderSpec(max_concurrency=4, prefill_chunk=4096, draft_tokens=7, token_capacity=32, packed_verification=True)
    c4_cat = build_synthetic_catalog(c4_spec, timing_model="gb10")
    c4_packed = [g for g in c4_cat if g.name.startswith("packed-")]
    assert len(c4_packed) == 9
    assert all(g.name != "packed-b4-w2-t6" for g in c4_packed)


def test_packed_catalog_coverage_explains_identical_simulations():
    records = _make_session_trace(num_sessions=1, turns_per_session=2)
    stock = LadderSpec(max_concurrency=4, draft_tokens=5, token_capacity=12, packed_verification=True, graph_budget=15)
    expanded = replace(stock, graph_budget=16)
    # Seven tokens across two requests share the same rectangular width as six.
    assert set(cap.packed_speculative_shapes(4, 6, 12, 16)) - set(cap.packed_speculative_shapes(4, 6, 12, 15)) == {(2, 7)}
    assert build_synthetic_catalog(stock) == build_synthetic_catalog(expanded)
    before = recommend_ladder(records, stock=stock)
    after = recommend_ladder(records, stock=expanded)
    assert before["stock"]["simulation"] == after["stock"]["simulation"]
    assert before["stock"]["packed_coverage"] == {
        "modeled_buckets": 12, "skipped_shapes": 1, "combined_shapes": 2, "combined_buckets": 2,
    }
    assert after["stock"]["packed_coverage"] == {
        "modeled_buckets": 12, "skipped_shapes": 1, "combined_shapes": 3, "combined_buckets": 3,
    }
    assert after["recommended"]["packed_coverage"] == {
        "modeled_buckets": 7, "skipped_shapes": 1, "combined_shapes": 0, "combined_buckets": 0,
    }
    text = format_report(after)
    assert "Stock packed verification | modeled buckets=12" in text
    assert "extra shapes=3 in 3 shared buckets" in text
    assert "Recommended packed verification | modeled buckets=7" in text

    # A single bucket can combine more than two shapes.
    full = recommend_ladder(records, stock=replace(stock, graph_budget=21))
    assert full["stock"]["packed_coverage"] == {
        "modeled_buckets": 12, "skipped_shapes": 2, "combined_shapes": 7, "combined_buckets": 5,
    }
    measured = recommend_ladder(records, stock=expanded, measured_catalog=build_synthetic_catalog(expanded))
    for arm in ("stock", "recommended"):
        assert "packed_coverage" not in measured[arm]
    assert "packed verification" not in format_report(measured)


def test_replay_trace_heap_matches_simulator_on_out_of_order_clipping_and_large_traces():
    # Out-of-order arrivals with identical timestamps match simulator.run bit-for-bit.
    unsorted_records = [
        TraceRecord(
            name=f"ooo-{i}",
            arrival_ms=float((15 - i) // 3 * 40),
            prompt_tokens=2048,
            cached_prefix_tokens=1024,
            computed_prompt_tokens=1024,
            output_tokens=32 + (i % 5) * 8,
            max_new_tokens=256,
            acceptance=(0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.15),
        )
        for i in range(16)
    ]
    graphs = synthetic_catalog()
    val = Value(8.0)
    ref = sim_run([r.to_request() for r in unsorted_records], graphs, val, seed=11, horizon_ms=1e9, max_steps=100_000)
    rep = replay_trace(unsorted_records, graphs, val, max_active=64, replay_mode="open", seed=11)
    assert rep.unfinished == ref.summary["unfinished"] == 0
    assert rep.launches == ref.summary["launches"]
    assert rep.busy_ms == pytest.approx(round(ref.summary["busy_ms"], 2))
    assert rep.elapsed_ms == pytest.approx(round(ref.summary["elapsed_ms"], 2))

    # Admission clipping accurately tracks max_queue_depth and distinct clipped requests.
    burst = [
        TraceRecord(
            name=f"b-{i}",
            arrival_ms=0.0,
            prompt_tokens=1024,
            cached_prefix_tokens=0,
            computed_prompt_tokens=1024,
            output_tokens=24,
            max_new_tokens=256,
            acceptance=(0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1),
        )
        for i in range(6)
    ]
    clipped = replay_trace(burst, graphs, val, max_active=2, replay_mode="open", seed=3)
    assert clipped.completed == 6
    assert clipped.max_queue_depth == 4
    assert clipped.clipped_requests == 4
    assert clipped.queue_wait_ms["max"] > 0.0

    # Large trace completes with O(N log N) arrival handling.
    large = [
        TraceRecord(
            name=f"lg-{i:04d}",
            arrival_ms=float(i * 120.0),
            prompt_tokens=512,
            cached_prefix_tokens=256,
            computed_prompt_tokens=256,
            output_tokens=16,
            max_new_tokens=128,
            acceptance=(0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1),
        )
        for i in range(1500)
    ]
    large_rep = replay_trace(large, graphs, val, max_active=16, replay_mode="open", seed=5)
    assert large_rep.completed == 1500
    assert large_rep.unfinished == 0
    assert large_rep.launches > 1500


def test_open_loop_replay_matches_simulator_run_bit_exact():
    records = [
        TraceRecord(
            name=f"r{i}",
            arrival_ms=float(i * 45),
            prompt_tokens=4096,
            cached_prefix_tokens=2048,
            computed_prompt_tokens=2048,
            output_tokens=64 + i * 8,
            max_new_tokens=512,
            acceptance=(0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2),
        )
        for i in range(12)
    ]
    graphs = synthetic_catalog()
    val = Value(16.0)
    requests = [r.to_request() for r in records]

    ref = sim_run(requests, graphs, val, seed=7, horizon_ms=1e9, max_steps=100_000)
    rep = replay_trace(records, graphs, val, max_active=64, replay_mode="open", seed=7)

    assert rep.unfinished == ref.summary["unfinished"] == 0
    assert rep.launches == ref.summary["launches"]
    assert rep.busy_ms == pytest.approx(round(ref.summary["busy_ms"], 2))
    assert rep.elapsed_ms == pytest.approx(round(ref.summary["elapsed_ms"], 2))
    assert rep.max_queue_depth == 0
    assert rep.clipped_requests == 0


def test_replay_supports_utility_scheduler():
    records = _make_session_trace(num_sessions=3, turns_per_session=2, output_tokens=32)
    graphs = build_synthetic_catalog(LadderSpec(max_concurrency=8), timing_model="blackwell")
    cfg = UtilityConfig(
        token_fairness=16.0,
        delivery_fairness=4.0,
        adaptation_ms=100.0,
        age_price=0.1,
        rate_history="service",
    )
    rep = replay_trace(records, graphs, Value(16.0), max_active=8, replay_mode="closed", seed=1, utility_config=cfg)
    assert rep.completed == 6
    assert rep.unfinished == 0
    assert rep.launches > 0


def test_recommend_ladder_trims_single_user_and_workstation_without_penalty():
    single_user = _make_session_trace(num_sessions=3, turns_per_session=6)
    stock = LadderSpec(max_concurrency=32, prefill_chunk=4096, draft_tokens=7, token_capacity=128)
    report = recommend_ladder(single_user, stock=stock, timing_model="blackwell", decode_value=4.0, seed=42)

    assert "packed_coverage" not in report["stock"]
    assert report["replay_mode"] == "closed"
    assert report["profile"] == "single-user"
    assert report["guardrail_passed"] is True
    assert report["recommended"]["ladder"]["max_concurrency"] == 4
    assert report["recommended"]["ladder"]["decode_batches"] == [1, 2, 4]
    assert report["recommended"]["ladder"]["prefill_chunk"] == 4096
    assert report["recommended"]["ladder"]["token_capacity"] == 32
    assert report["deltas"]["graphs_eliminated_pct"] > 45.0
    assert report["deltas"]["ttft_p95_delta_pct"] == pytest.approx(0.0)
    assert report["deltas"]["ttft_p99_delta_pct"] == pytest.approx(0.0)
    assert report["deltas"]["tpot_p95_delta_pct"] == pytest.approx(0.0)
    assert report["deltas"]["max_queue_depth_delta"] == 0

    workstation = _make_session_trace(num_sessions=5, turns_per_session=5)
    ws_report = recommend_ladder(workstation, stock=stock, timing_model="blackwell", decode_value=4.0, seed=42)
    assert ws_report["profile"] == "workstation"
    assert ws_report["recommended"]["ladder"]["max_concurrency"] == 8
    assert ws_report["recommended"]["ladder"]["decode_batches"] == [1, 2, 4, 6, 8]
    assert ws_report["deltas"]["ttft_p99_delta_pct"] == pytest.approx(0.0)
    assert ws_report["deltas"]["max_queue_depth_delta"] == 0

    # Deterministic repeat produces identical JSON payload.
    repeat = recommend_ladder(single_user, stock=stock, timing_model="blackwell", decode_value=4.0, seed=42)
    assert repeat == report


def test_recommend_ladder_packed_verification_reduces_graphs_and_preserves_latency():
    records = _make_session_trace(num_sessions=3, turns_per_session=5)
    stock = LadderSpec(
        max_concurrency=32,
        prefill_chunk=4096,
        draft_tokens=7,
        token_capacity=128,
        packed_verification=True,
        graph_budget=64,
    )
    report = recommend_ladder(records, stock=stock, timing_model="blackwell", decode_value=4.0, seed=42)
    assert report["recommended"]["ladder"]["max_concurrency"] == 4
    assert report["recommended"]["ladder"]["graph_budget"] == cap.default_packed_graph_budget(4, 8, 32)
    assert report["deltas"]["graphs_eliminated_pct"] > 60.0
    assert report["deltas"]["ttft_p95_delta_pct"] == pytest.approx(0.0, abs=0.5)
    assert report["deltas"]["max_queue_depth_delta"] == 0


def test_guardrail_promotes_concurrency_when_rare_tail_burst_clips_p99():
    # Build 220 staggered solo requests plus one brief 7-way simultaneous burst.
    # Step concurrency p99 stays <= 4 (< 1% of steps are in the burst), so the initial
    # C=4 candidate clips the 7-way burst (max_queue_depth = 3 > 0) and the guardrail
    # must promote automatically to C=8.
    records: list[TraceRecord] = []
    t = 0.0
    for i in range(220):
        records.append(
            TraceRecord(
                name=f"solo-{i:03d}",
                arrival_ms=t,
                prompt_tokens=2048,
                cached_prefix_tokens=1024,
                computed_prompt_tokens=1024,
                output_tokens=48,
                max_new_tokens=512,
                acceptance=(0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1),
            )
        )
        t += 3000.0
    burst_t = t + 2000.0
    for j in range(7):
        records.append(
            TraceRecord(
                name=f"burst-{j}",
                arrival_ms=burst_t,
                prompt_tokens=1024,
                cached_prefix_tokens=0,
                computed_prompt_tokens=1024,
                output_tokens=8,
                max_new_tokens=512,
                acceptance=(0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1),
            )
        )

    stock = LadderSpec(max_concurrency=32, prefill_chunk=4096, draft_tokens=7, token_capacity=128)
    report = recommend_ladder(records, stock=stock, replay_mode="open", timing_model="blackwell", decode_value=4.0)
    assert report["stock"]["simulation"]["sim_concurrency"]["p99"] <= 4
    assert report["stock"]["simulation"]["sim_concurrency"]["max"] == 7
    assert report["guardrail_promotions"] >= 1
    assert report["guardrail_passed"] is True
    assert report["recommended"]["ladder"]["max_concurrency"] == 8
    assert report["recommended"]["simulation"]["max_queue_depth"] == 0
    assert report["evaluations"][0]["max_concurrency"] == 4
    assert report["evaluations"][0]["passed_guardrail"] is False


def test_recommend_ladder_widens_underprovisioned_stock_and_respects_no_widen():
    bursty = _make_session_trace(num_sessions=7, turns_per_session=3)
    tight_stock = LadderSpec(max_concurrency=4, prefill_chunk=2048, draft_tokens=7, token_capacity=32)

    widened = recommend_ladder(bursty, stock=tight_stock, allow_widen=True)
    assert widened["recommended"]["ladder"]["max_concurrency"] == 8
    assert widened["recommended"]["simulation"]["max_queue_depth"] == 0
    assert widened["recommended"]["ladder"]["prefill_chunk"] == 2048

    capped = recommend_ladder(bursty, stock=tight_stock, allow_widen=False)
    assert capped["recommended"]["ladder"]["max_concurrency"] == 4


def test_no_widen_enforces_non_power_of_two_stock_ceiling():
    # Non-power-of-two stock concurrency=6 with 6 active sessions: next power-of-two is 8,
    # which --no-widen must never recommend.
    six_sessions = _make_session_trace(num_sessions=6, turns_per_session=4)
    stock_c6 = LadderSpec(max_concurrency=6, prefill_chunk=4096, draft_tokens=7, token_capacity=64)
    rep_c6 = recommend_ladder(six_sessions, stock=stock_c6, allow_widen=False)
    assert rep_c6["recommended"]["ladder"]["max_concurrency"] <= 6
    assert rep_c6["recommended"]["ladder"]["max_concurrency"] == 6
    assert all(ev["max_concurrency"] <= 6 for ev in rep_c6["evaluations"])

    # Non-power-of-two stock concurrency=12 with 10 active sessions: next power-of-two is 16,
    # which --no-widen must cap at 12.
    ten_sessions = _make_session_trace(num_sessions=10, turns_per_session=3)
    stock_c12 = LadderSpec(max_concurrency=12, prefill_chunk=4096, draft_tokens=7, token_capacity=128)
    rep_c12 = recommend_ladder(ten_sessions, stock=stock_c12, allow_widen=False)
    assert rep_c12["recommended"]["ladder"]["max_concurrency"] <= 12
    assert rep_c12["recommended"]["ladder"]["max_concurrency"] == 12
    assert all(ev["max_concurrency"] <= 12 for ev in rep_c12["evaluations"])

    # Guardrail promotion from C=4 on a rare 6-way burst under stock C=6 must cap at 6, never 8.
    records: list[TraceRecord] = []
    t = 0.0
    for i in range(220):
        records.append(
            TraceRecord(
                name=f"solo-{i:03d}",
                arrival_ms=t,
                prompt_tokens=2048,
                cached_prefix_tokens=1024,
                computed_prompt_tokens=1024,
                output_tokens=48,
                max_new_tokens=512,
                acceptance=(0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1),
            )
        )
        t += 3000.0
    burst_t = t + 2000.0
    for j in range(6):
        records.append(
            TraceRecord(
                name=f"burst6-{j}",
                arrival_ms=burst_t,
                prompt_tokens=1024,
                cached_prefix_tokens=0,
                computed_prompt_tokens=1024,
                output_tokens=8,
                max_new_tokens=512,
                acceptance=(0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1),
            )
        )
    promo_c6 = recommend_ladder(records, stock=stock_c6, replay_mode="open", allow_widen=False)
    assert promo_c6["guardrail_promotions"] >= 1
    assert promo_c6["recommended"]["ladder"]["max_concurrency"] == 6
    assert all(ev["max_concurrency"] <= 6 for ev in promo_c6["evaluations"])

    # Even when min_concurrency exceeds stock.max_concurrency, --no-widen never exceeds stock.
    clamped_min = recommend_ladder(six_sessions, stock=stock_c6, min_concurrency=8, allow_widen=False)
    assert clamped_min["recommended"]["ladder"]["max_concurrency"] == 6


def test_ladder_advisor_matches_ignition_planning_and_parameters_contract():
    assert HEADROOM_CHUNK_TOKENS == planning.HEADROOM_CHUNK_TOKENS
    assert HEADROOM_CHUNK_TOKEN_BYTES == planning.HEADROOM_CHUNK_TOKEN_BYTES
    assert MINIMUM_REQUEST_TOKENS == planning.MINIMUM_REQUEST_TOKENS

    gpu = planning.Gpu(0, "Test GPU", "GPU-0", 96 * GIB, 94 * GIB, (12, 0))
    state_row_bytes = 40 * MIB
    page_bytes = 256 * KIB
    graph_bytes = 2 * GIB
    weights_bytes = 87 * GIB

    for prefill_chunk, mixed_prefill, draft_tokens, verification_rows in (
        (4096, False, 7, None),
        (8192, False, 5, 1),
        (4096, True, 7, None),
        (8192, True, 0, None),
    ):
        spec = LadderSpec(
            max_concurrency=8,
            prefill_chunk=prefill_chunk,
            draft_tokens=draft_tokens,
            token_capacity=64 if draft_tokens > 0 else None,
            mixed_prefill=mixed_prefill,
        )
        params = spec.to_recipe_parameters()
        rank_cost = RankCosts(state_row_bytes=state_row_bytes, page_bytes=page_bytes, graph_bytes=graph_bytes)
        checkpoint = Checkpoint(
            alias="contract-ckpt",
            repository="nvidia/contract",
            revision="rev0",
            architecture="test",
            stored_bytes=weights_bytes,
            device_bytes=weights_bytes,
        )
        recipe = Recipe(
            name="contract-recipe",
            served_model_name="contract",
            checkpoints=(checkpoint,),
            context=262_144,
            page_tokens=128,
            ranks={1: rank_cost},
            plain_ranks={1: rank_cost},
            prepare=lambda *args, **kwargs: None,
            usage=lambda *args, **kwargs: (),
            parameters=params,
            verification_rows=verification_rows,
        )
        plan = planning.fit(recipe, checkpoint, (gpu,), parameters=params, lcm_shards=1)
        mem = MemoryModel(
            state_row_bytes=state_row_bytes,
            page_bytes=page_bytes,
            page_tokens=128,
            verification_rows=verification_rows,
            free_vram_bytes=gpu.free_bytes,
            fixed_base_bytes=weights_bytes + graph_bytes + planning.base_headroom_bytes((gpu,)),
        )
        assert mem.live_rows(spec) == plan.live_rows
        assert mem.live_bytes(spec) == plan.live_bytes
        assert mem.chunk_extra_headroom_bytes(spec) == plan.headroom_bytes - planning.base_headroom_bytes((gpu,))

        rec = LadderSpec(
            max_concurrency=4,
            prefill_chunk=4096,
            draft_tokens=draft_tokens,
            token_capacity=32 if draft_tokens > 0 else None,
            mixed_prefill=mixed_prefill,
        )
        est = mem.estimate_reclamation(spec, rec, graphs_eliminated=0)
        assert est["stock_fits"] == plan.fits
        assert est["stock_kv_pages"] == plan.pages
        assert est["stock_guaranteed_tokens_per_req"] == plan.guaranteed_tokens

    # Every CLI flag emitted by LadderSpec.export_flags must be recognized by ignition RecipeParameters.
    full_proto = RecipeParameters(
        speculation=SpeculationParameters(draft_tokens=7, packed_verification=True, graph_budget=10),
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=MixedPrefillParameters(),
    )
    known_flags = set(full_proto.option_arities(ParameterContext(root=full_proto)))
    for candidate in (
        LadderSpec(max_concurrency=4, draft_tokens=0),
        LadderSpec(max_concurrency=8, draft_tokens=7, packed_verification=True, mtp_only=False),
        LadderSpec(max_concurrency=16, draft_tokens=7, mixed_prefill=True, prompt_logprobs=True),
    ):
        emitted_flags = {tok for tok in candidate.export_flags() if tok.startswith("--")}
        assert emitted_flags <= known_flags


def test_recommend_ladder_preserves_prefill_chunk_floor_and_trims_oversized_chunk():
    short_prompts = _make_session_trace(
        num_sessions=2,
        turns_per_session=4,
        prompt_tokens=4096,
        cached_prefix_tokens=2048,
        output_tokens=48,
    )
    stock_16k = LadderSpec(max_concurrency=16, prefill_chunk=16384, draft_tokens=7, token_capacity=128)
    report = recommend_ladder(short_prompts, stock=stock_16k, min_prefill_chunk=4096)
    assert report["recommended"]["ladder"]["prefill_chunk"] == 4096
    assert report["recommended"]["ladder"]["prefill_ladder"] == [256, 512, 1024, 2048, 3072, 4096]


def test_measured_catalog_filtering_and_timing_source():
    records = _make_session_trace(num_sessions=2, turns_per_session=3, output_tokens=32)
    stock = LadderSpec(max_concurrency=16, prefill_chunk=4096, draft_tokens=7, token_capacity=128)
    measured = build_synthetic_catalog(stock, timing_model="gb10")
    trimmed_spec = LadderSpec(max_concurrency=4, prefill_chunk=4096, draft_tokens=7, token_capacity=32)
    filtered = filter_catalog_for_ladder(measured, trimmed_spec)
    assert all(g.decode_capacity <= 4 for g in filtered)
    assert all(g.width == 1 or g.decode_capacity * g.width <= 32 for g in filtered)

    report = recommend_ladder(records, stock=stock, measured_catalog=measured)
    assert report["timing_source"] == "measured"
    assert report["recommended"]["ladder"]["max_concurrency"] == 4


def test_memory_model_reclaims_kv_pages_and_flips_tight_fit():
    stock = LadderSpec(max_concurrency=32, prefill_chunk=4096, draft_tokens=5, token_capacity=128)
    rec = LadderSpec(max_concurrency=4, prefill_chunk=4096, draft_tokens=5, token_capacity=24)

    # Tight 96 GiB per-rank budget modeled after a hybrid recurrent recipe (like glm53 TP2):
    # stock live_rows = 1 + 32 * 2 = 65 rows; rec live_rows = 1 + 4 * 2 = 9 rows (56 rows freed).
    mem = MemoryModel(
        state_row_bytes=40 * MIB,
        page_bytes=262 * KIB,
        page_tokens=128,
        verification_rows=1,
        free_vram_bytes=94 * GIB,
        fixed_base_bytes=int(91.1 * GIB),
    )
    est = mem.estimate_reclamation(stock, rec, graphs_eliminated=31)
    assert est["stock_live_rows"] == 65
    assert est["recommended_live_rows"] == 9
    assert est["reclaimed_live_bytes"] == 56 * 40 * MIB
    assert est["stock_fits"] is False
    assert est["recommended_fits"] is True
    assert est["reclaimed_kv_pages"] > 8000
    assert est["reclaimed_kv_pages_pct"] > 200.0
    assert est["recommended_guaranteed_tokens_per_req"] > est["stock_guaranteed_tokens_per_req"]

    # Zero stock pages reports percentage as None instead of misleading 0.0%.
    zero_mem = MemoryModel(
        state_row_bytes=40 * MIB,
        page_bytes=262 * KIB,
        page_tokens=128,
        verification_rows=1,
        free_vram_bytes=94 * GIB,
        fixed_base_bytes=92 * GIB,
    )
    zero_est = zero_mem.estimate_reclamation(stock, rec, graphs_eliminated=31)
    assert zero_est["stock_kv_pages"] == 0
    assert zero_est["recommended_kv_pages"] > 0
    assert zero_est["reclaimed_kv_pages_pct"] is None


def test_classify_profile_boundaries():
    assert classify_profile(1) == "single-user"
    assert classify_profile(4) == "single-user"
    assert classify_profile(8) == "workstation"
    assert classify_profile(16) == "multi-agent"
    assert classify_profile(64) == "multi-agent"


def test_cli_scheduling_sim_requests_and_ladder_advisor_end_to_end(tmp_path):
    trace_file = tmp_path / "trace.jsonl"
    _write_jsonl(
        trace_file,
        [
            {
                "arrival_s": 0.0,
                "prompt_tokens": 4096,
                "cached_prefix_tokens": 2048,
                "output_tokens": 48,
                "session_id": "u1",
            },
            {
                "arrival_s": 0.02,
                "prompt_tokens": 6144,
                "cached_prefix_tokens": 4096,
                "output_tokens": 64,
                "session_id": "u2",
            },
            {
                "arrival_s": 1.0,
                "prompt_tokens": 8192,
                "cached_prefix_tokens": 6144,
                "output_tokens": 48,
                "session_id": "u1",
                "think_time_s": 0.2,
            },
            {
                "arrival_s": 1.1,
                "prompt_tokens": 8192,
                "cached_prefix_tokens": 6144,
                "output_tokens": 48,
                "session_id": "u2",
                "think_time_s": 0.2,
            },
        ],
    )

    sim_out = tmp_path / "sim_out"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.scheduling_sim",
            "--requests",
            str(trace_file),
            "--decode-values",
            "4,16",
            "--output",
            str(sim_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (sim_out / "summary.csv").exists()
    assert (sim_out / "requests.csv").exists()
    assert (sim_out / "trace.jsonl").exists()

    conflict = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.scheduling_sim",
            "--requests",
            str(trace_file),
            "--workload",
            "tail_64",
            "--decode-values",
            "4",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert conflict.returncode != 0
    assert "cannot combine --requests with --workload" in conflict.stderr

    catalog_file = tmp_path / "catalog.json"
    catalog_file.write_text(
        json.dumps([asdict(g) for g in build_synthetic_catalog(LadderSpec(max_concurrency=32), timing_model="blackwell")]),
        encoding="utf-8",
    )
    json_out = tmp_path / "advisor.json"
    proc_json = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.scheduling_sim.ladder_advisor",
            "--requests",
            str(trace_file),
            "--catalog",
            str(catalog_file),
            "--state-row-mib",
            "116",
            "--kv-page-kib",
            "1360",
            "--verification-rows",
            "0",
            "--json",
            "--output",
            str(json_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc_json.stdout)
    assert payload["schema"] == "flare-ladder-advisor/v1"
    assert payload["timing_source"] == "measured"
    assert payload["profile"] == "single-user"
    assert payload["recommended"]["ladder"]["max_concurrency"] == 4
    assert json.loads(json_out.read_text(encoding="utf-8")) == payload

    proc_human = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.scheduling_sim.ladder_advisor",
            "--requests",
            str(trace_file),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Workload Ladder Recommendation" in proc_human.stdout
    assert "Export flags:" in proc_human.stdout
    assert "Workload Ladder Recommendation" in format_report(payload)


def test_memory_model_fits_matches_planner_ceiling_and_prefill_chunk():
    """Non-divisor page_tokens use ceiling division and prefill_chunk must fit total KV context."""
    # Non-divisor page_tokens=768: ceil(8192 / 768) = 11 pages/req, so 4 reqs need 44 pages.
    # 1.25 GiB free - 1.0 GiB fixed = 256 MiB -> 42 pages (6 MiB/page), which does NOT fit.
    mem_non_divisor = MemoryModel(
        state_row_bytes=0,
        page_bytes=6144 * 1024,
        page_tokens=768,
        free_vram_bytes=round(1.25 * (1 << 30)),
        fixed_base_bytes=1 << 30,
    )
    spec_4 = LadderSpec(max_concurrency=4, prefill_chunk=4096, draft_tokens=7, token_capacity=32)
    est_short = mem_non_divisor.estimate_reclamation(spec_4, spec_4, graphs_eliminated=0)
    assert est_short["stock_kv_pages"] == 42
    assert est_short["stock_fits"] is False
    assert est_short["recommended_fits"] is False

    # Adding 2 more pages (44 pages total) meets the 4 * 11 ceiling floor and fits 4096 chunk.
    mem_exact = MemoryModel(
        state_row_bytes=0,
        page_bytes=6144 * 1024,
        page_tokens=768,
        free_vram_bytes=(1 << 30) + 44 * 6144 * 1024,
        fixed_base_bytes=1 << 30,
    )
    est_exact = mem_exact.estimate_reclamation(spec_4, spec_4, graphs_eliminated=0)
    assert est_exact["stock_kv_pages"] == 44
    assert est_exact["stock_fits"] is True
    assert est_exact["recommended_fits"] is True

    # Prefill chunk exceeding total KV context (16384 > 204 * 64 = 13056) must report fits=False
    # even when total pages (204) satisfy the 1 * ceil(8192 / 64) = 128-page floor.
    mem_chunk = MemoryModel(
        state_row_bytes=0,
        page_bytes=1024 * 1024,
        page_tokens=64,
        free_vram_bytes=round(2.7 * (1 << 30)),
        fixed_base_bytes=1 << 30,
    )
    spec_16k = LadderSpec(max_concurrency=1, prefill_chunk=16384, draft_tokens=0)
    spec_8k = LadderSpec(max_concurrency=1, prefill_chunk=8192, draft_tokens=0)
    est_chunk = mem_chunk.estimate_reclamation(spec_16k, spec_8k, graphs_eliminated=0)
    assert est_chunk["stock_kv_pages"] * 64 < 16384
    assert est_chunk["stock_fits"] is False
    assert est_chunk["recommended_kv_pages"] * 64 >= 8192
    assert est_chunk["recommended_fits"] is True


def test_cli_rejects_draft_tokens_exceeding_acceptance_profile(tmp_path, capsys):
    trace_file = tmp_path / "trace.jsonl"
    trace_file.write_text(
        json.dumps({"name": "a", "arrival_ms": 0, "prompt_tokens": 512, "output_tokens": 32})
        + "\n",
        encoding="utf-8",
    )

    # Default acceptance profile has 7 entries; --draft-tokens 8 must fail cleanly at CLI parse.
    with pytest.raises(SystemExit) as exc_default:
        main(["--requests", str(trace_file), "--draft-tokens", "8"])
    assert exc_default.value.code == 2
    assert "requires at least 8" in capsys.readouterr().err

    # Explicit --acceptance shorter than --draft-tokens must fail cleanly at CLI parse.
    with pytest.raises(SystemExit) as exc_short:
        main(["--requests", str(trace_file), "--draft-tokens", "7", "--acceptance", "0.7,0.6"])
    assert exc_short.value.code == 2
    assert "requires at least 7" in capsys.readouterr().err

    # Per-record acceptance shorter than --draft-tokens must also fail cleanly.
    per_record_trace = tmp_path / "short_rec.jsonl"
    per_record_trace.write_text(
        json.dumps(
            {
                "name": "short_req",
                "arrival_ms": 0,
                "prompt_tokens": 512,
                "output_tokens": 32,
                "acceptance": [0.7, 0.6],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc_rec:
        main(["--requests", str(per_record_trace), "--draft-tokens", "7"])
    assert exc_rec.value.code == 2
    assert "short_req" in capsys.readouterr().err

    # Measured catalog containing width 8 filtered out by --draft-tokens 0 must succeed even
    # with an empty per-record acceptance list.
    catalog_file = tmp_path / "catalog.json"
    catalog_file.write_text(
        json.dumps(
            [
                asdict(g)
                for g in build_synthetic_catalog(
                    LadderSpec(max_concurrency=4, prefill_chunk=4096, draft_tokens=7, mtp_only=False)
                )
            ]
        ),
        encoding="utf-8",
    )
    empty_acc_trace = tmp_path / "empty_acc.jsonl"
    empty_acc_trace.write_text(
        json.dumps(
            {
                "name": "plain_req",
                "arrival_ms": 0,
                "prompt_tokens": 512,
                "output_tokens": 32,
                "acceptance": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rc_plain = main(
        [
            "--requests",
            str(empty_acc_trace),
            "--catalog",
            str(catalog_file),
            "--stock-max-concurrency",
            "4",
            "--draft-tokens",
            "0",
            "--json",
        ]
    )
    assert rc_plain == 0
    capsys.readouterr()

    # Widened candidate exposing width-8 decode graph against empty acceptance must also fail
    # cleanly via CLI parser.error (exit code 2) rather than uncaught ValueError.
    widen_catalog = tmp_path / "widen_catalog.json"
    widen_catalog.write_text(
        json.dumps(
            [
                {
                    "name": "prefill-4096",
                    "duration_ms": 10.0,
                    "prefill_capacity": 4096,
                    "decode_capacity": 0,
                    "width": 1,
                },
                {
                    "name": "decode-1x1",
                    "duration_ms": 1.0,
                    "prefill_capacity": 0,
                    "decode_capacity": 1,
                    "width": 1,
                },
                {
                    "name": "spec-4x8",
                    "duration_ms": 2.0,
                    "prefill_capacity": 0,
                    "decode_capacity": 4,
                    "width": 8,
                },
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc_widen:
        main(
            [
                "--requests",
                str(empty_acc_trace),
                "--catalog",
                str(widen_catalog),
                "--stock-max-concurrency",
                "1",
                "--min-concurrency",
                "4",
                "--draft-tokens",
                "7",
            ]
        )
    assert exc_widen.value.code == 2
    assert "requires at least 7" in capsys.readouterr().err

    # Short output budgets after prefill emits 1 token:
    # - max_new_tokens=2 -> max decode budget 1 -> width-1 decode needs 0 acceptance entries.
    # - max_new_tokens=3 -> max decode budget 2 -> width-2 decode needs 1 acceptance entry,
    #   and must not crash utility coalescing when a second request is prefilling concurrently.
    short_out_trace = tmp_path / "short_out.jsonl"
    short_out_trace.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "name": "two_tok",
                        "arrival_ms": 0,
                        "prompt_tokens": 512,
                        "output_tokens": 2,
                        "max_new_tokens": 2,
                        "acceptance": [],
                    }
                ),
                json.dumps(
                    {
                        "name": "three_tok_decoder",
                        "arrival_ms": 0,
                        "prompt_tokens": 512,
                        "output_tokens": 3,
                        "max_new_tokens": 3,
                        "acceptance": [0.7],
                    }
                ),
                json.dumps(
                    {
                        "name": "concurrent_prefiller",
                        "arrival_ms": 5,
                        "prompt_tokens": 2048,
                        "output_tokens": 3,
                        "max_new_tokens": 3,
                        "acceptance": [0.7],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rc_short_out = main(
        [
            "--requests",
            str(short_out_trace),
            "--draft-tokens",
            "8",
            "--acceptance",
            "0.7",
            "--json",
        ]
    )
    assert rc_short_out == 0
    capsys.readouterr()

    # Explicitly exercise UtilityScheduler coalescing with a short-budget decoder alongside
    # a concurrent prefiller under a width-9 catalog (would raise in utility.py without
    # clamping expected_output width to v.output_budget).
    from scripts.scheduling_sim.trace import load_trace
    from scripts.scheduling_sim.utility import UtilityConfig
    from scripts.scheduling_sim.model import Value

    short_recs = load_trace(short_out_trace, default_acceptance=(0.7,))
    width9_catalog = build_synthetic_catalog(
        LadderSpec(max_concurrency=4, prefill_chunk=4096, draft_tokens=8, token_capacity=36)
    )
    util_metrics = replay_trace(
        short_recs,
        width9_catalog,
        Value(decode_value=4.0),
        max_active=4,
        utility_config=UtilityConfig(token_fairness=0.5, delivery_fairness=0.5, adaptation_ms=100.0),
    )
    assert util_metrics.completed == len(short_recs)

    # Direct Python API callers also get upfront acceptance validation before simulation.
    short_records = _make_session_trace(
        num_sessions=1,
        turns_per_session=1,
        prompt_tokens=512,
        cached_prefix_tokens=0,
        output_tokens=32,
    )
    short_records = [replace(short_records[0], acceptance=(0.7, 0.6))]
    with pytest.raises(ValueError, match="requires at least 7"):
        recommend_ladder(
            short_records,
            stock=LadderSpec(max_concurrency=4, prefill_chunk=4096, draft_tokens=7, token_capacity=32),
        )

    # Supplying 8 acceptance probabilities allows --draft-tokens 8 to succeed.
    rc = main(
        [
            "--requests",
            str(trace_file),
            "--draft-tokens",
            "8",
            "--acceptance",
            "0.8,0.75,0.7,0.65,0.6,0.55,0.5,0.45",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["stock"]["ladder"]["draft_tokens"] == 8
