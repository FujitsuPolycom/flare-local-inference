# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for geometry-derived proactive KV snapshot reclamation scenarios (#1440)."""

from scripts.scheduling_sim.reclamation import (
    FencedKvPoolSim,
    PoolGeometry,
    run_saturated_burst_scenario,
)


def test_watermarks_scale_from_geometry_without_discarding_twenty_percent():
    # Large TP4 pool (21.3M tokens = 333,368 pages, 256K max_seq, 32 slots):
    # holds bounded full-context + decode-burst headroom (~1.24%-1.32%), not 20%.
    large = PoolGeometry(
        writable_pages=333_368,
        max_active=32,
        max_sequence_tokens=262_144,
        prefill_chunk_size=16_384,
    )
    low, target = large.watermarks()
    assert (low, target) == (4_128, 4_416)
    assert target / large.writable_pages < 0.02

    # Tight 128K VRAM pool (2,048 pages): capped at [5%, 6.25%].
    tight = PoolGeometry(
        writable_pages=2_048,
        max_active=8,
        max_sequence_tokens=131_072,
        prefill_chunk_size=8_192,
    )
    assert tight.watermarks() == (102, 128)

    # Tiny pool (< 20 pages): disabled.
    tiny = PoolGeometry(
        writable_pages=16,
        max_active=2,
        max_sequence_tokens=256,
        prefill_chunk_size=64,
    )
    assert tiny.watermarks() == (0, 0)


def test_saturated_completed_snapshots_clustered_arrival_and_zero_overshoot():
    demand = run_saturated_burst_scenario("demand_only")
    proactive = run_saturated_burst_scenario("proactive_pending_aware")

    # 1. Stock demand-only collapses free headroom to 0 and stalls fresh bursts behind fences.
    assert demand.free_pages_after_settle == 0
    assert demand.admitted_wait_frames[0] > 0

    # 2. Pending-aware proactive reclamation maintains bounded headroom (~6.25% on 16,384 pages),
    #    admits the clustered fresh burst with ZERO admission wait, stays quiet when idle,
    #    and preserves all 5 most recent sessions plus all cross-request reused sessions.
    assert 819 <= proactive.free_pages_after_settle <= 1_152
    assert proactive.admitted_wait_frames == [0, 0]
    assert proactive.idle_evictions_during_quiet == 0
    assert proactive.recent_sessions_cached == 5
    assert proactive.reused_sessions_cached == 3

    # 3. Direct in-flight fence overshoot comparison (reproducing #1440 Comment 2):
    #    fill a 16,384-page pool with 128 sessions whose retirement fences are still in flight,
    #    then run 20 scheduler loop passes before the in-flight frame drains.
    geom = PoolGeometry(
        writable_pages=16_384,
        max_active=64,
        max_sequence_tokens=262_144,
        prefill_chunk_size=16_384,
    )
    aware = FencedKvPoolSim(geom, "proactive_pending_aware")
    buggy = FencedKvPoolSim(geom, "proactive_uncounted_bug")
    for sid in range(128):
        aware.publish_completed_session(sid, 128, hold_fence=True)
        buggy.publish_completed_session(sid, 128, hold_fence=True)
    for _ in range(20):
        aware.proactive_step()
        buggy.proactive_step()
    aware.advance_fence(aware.submitted_fence)
    buggy.advance_fence(buggy.submitted_fence)

    # Pending-aware retires exactly 8 sessions (1,024 pages = target_free) and stops.
    assert aware.total_evictions == 8
    assert aware.free_pages == 1_024
    # Uncounted pending-retirement keeps retiring 4 sessions per pass across all 20 passes,
    # wiping 80 sessions (62.5% of the entire cache!) before the fence completes.
    assert buggy.total_evictions == 80
    assert buggy.free_pages == 10_240
    assert buggy.free_pages > aware.free_pages * 5


def test_tight_single_session_pool_is_not_evicted_while_idle():
    tight = PoolGeometry(
        writable_pages=2_048,
        max_active=8,
        max_sequence_tokens=131_072,
        prefill_chunk_size=8_192,
    )
    sim = FencedKvPoolSim(tight, "proactive_pending_aware")
    # Single 125K-token session occupying 97.6% of the tight pool.
    sim.publish_completed_session(0, 2_000, fence_lag=0)
    assert sim.free_pages == 48
    assert sim.proactive_step() == 0
    assert 0 in sim.sessions
    assert sim.total_evictions == 0
