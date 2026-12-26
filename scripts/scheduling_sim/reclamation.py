# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Discrete-event KV-pool reclamation simulator modeling fenced snapshot retirement.

Mirrors Helios's geometry-derived proactive reclamation policy
(`RequestScheduler::proactive_reclaim_watermarks` /
`reclaim_proactive_writable_pages` in `helios/src/scheduler.rs` and
`helios/src/scheduler/cache_memory.rs`) to compare demand-driven-only,
uncounted-pending-retirement, and pending-aware proactive reclamation under
saturated multi-session workloads with clustered arrivals, decode output
growth contention, and tight single-session pools.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil


PROACTIVE_RECLAIM_LOW_CAP_DEN = 20
PROACTIVE_RECLAIM_TARGET_CAP_DEN = 16
PROACTIVE_RECLAIM_MAX_CHECKPOINTS = 4
REUSE_PRIORITY_MULTIPLIER = 4
FALLBACK_NS_PER_TOKEN = 125_000


@dataclass(frozen=True)
class PoolGeometry:
    writable_pages: int
    max_active: int
    max_sequence_tokens: int
    prefill_chunk_size: int
    page_tokens: int = 64
    draft_pages: int = 0

    def watermarks(self) -> tuple[int, int]:
        low_cap = self.writable_pages // PROACTIVE_RECLAIM_LOW_CAP_DEN
        if low_cap == 0:
            return (0, 0)
        target_cap = max(self.writable_pages // PROACTIVE_RECLAIM_TARGET_CAP_DEN, low_cap)
        one_max_admission = ceil(self.max_sequence_tokens / self.page_tokens) + self.draft_pages
        decode_burst = self.max_active
        chunk_pages = ceil(self.prefill_chunk_size / self.page_tokens)
        low = min(one_max_admission + decode_burst, low_cap)
        hysteresis = max(chunk_pages + decode_burst, 1)
        target = max(min(low + hysteresis, target_cap), low)
        return (low, target)


@dataclass
class CachedSession:
    session_id: int
    pages: int
    tokens: int
    use_epoch: int
    clock_base_l: int
    reused: bool = False
    retire_fence: int = 0

    def gdsf_priority(self) -> int:
        miss_ns = self.tokens * FALLBACK_NS_PER_TOKEN
        mult = REUSE_PRIORITY_MULTIPLIER if self.reused else 1
        return self.clock_base_l + (miss_ns * mult) // max(self.pages, 1)


@dataclass
class PendingRetirement:
    session_id: int
    pages: int
    retire_after: int


@dataclass
class SimResult:
    mode: str
    admitted_wait_frames: list[int]
    min_free_pages_during_fill: int
    free_pages_after_settle: int
    total_evictions: int
    surviving_session_ids: set[int]
    recent_sessions_cached: int
    reused_sessions_cached: int
    idle_evictions_during_quiet: int


class FencedKvPoolSim:
    """Fenced KV cache pool contrasting demand-only, naive-proactive, and pending-aware modes."""

    def __init__(self, geometry: PoolGeometry, mode: str) -> None:
        if mode not in ("demand_only", "proactive_pending_aware", "proactive_uncounted_bug"):
            raise ValueError(f"unknown reclamation mode: {mode}")
        self.geometry = geometry
        self.mode = mode
        self.free_pages = geometry.writable_pages
        self.completed_fence = 0
        self.submitted_fence = 0
        self.inflation_l = 0
        self.epoch = 0
        self.sessions: dict[int, CachedSession] = {}
        self.pending_retirement: list[PendingRetirement] = []
        self.total_evictions = 0

    def pending_page_count(self) -> int:
        return self.free_pages + sum(r.pages for r in self.pending_retirement)

    def advance_fence(self, fence: int) -> None:
        self.completed_fence = max(self.completed_fence, fence)
        still_pending = []
        for item in self.pending_retirement:
            if item.retire_after <= self.completed_fence:
                self.free_pages += item.pages
            else:
                still_pending.append(item)
        self.pending_retirement = still_pending

    def _evict_coldest(self, *, check_oversized: bool = False) -> CachedSession | None:
        if not self.sessions:
            return None
        victim = min(
            self.sessions.values(),
            key=lambda s: (s.gdsf_priority(), s.use_epoch, s.session_id),
        )
        if check_oversized and victim.pages > self.geometry.writable_pages // 2:
            return None
        del self.sessions[victim.session_id]
        self.inflation_l = max(self.inflation_l, victim.gdsf_priority())
        self.total_evictions += 1
        if victim.retire_fence <= self.completed_fence:
            self.free_pages += victim.pages
        else:
            self.pending_retirement.append(
                PendingRetirement(victim.session_id, victim.pages, victim.retire_fence)
            )
        return victim

    def publish_completed_session(
        self,
        session_id: int,
        pages: int,
        *,
        reused: bool = False,
        fence_lag: int = 1,
        hold_fence: bool = False,
    ) -> None:
        # Ensure room on demand if needed (mirrors admission reserving prompt pages).
        while self.free_pages < pages:
            if self._evict_coldest() is None:
                break
            self.advance_fence(self.submitted_fence)
        self.free_pages -= pages
        self.epoch += 1
        self.submitted_fence += 1
        retire_fence = self.submitted_fence
        if not hold_fence:
            if fence_lag == 0:
                self.advance_fence(retire_fence)
            elif self.submitted_fence >= fence_lag:
                self.advance_fence(self.submitted_fence - fence_lag)
        self.sessions[session_id] = CachedSession(
            session_id=session_id,
            pages=pages,
            tokens=pages * self.geometry.page_tokens,
            use_epoch=self.epoch,
            clock_base_l=self.inflation_l,
            reused=reused,
            retire_fence=retire_fence,
        )

    def proactive_step(self) -> int:
        if self.mode == "demand_only":
            return 0
        low, target = self.geometry.watermarks()
        if low == 0:
            return 0
        observed_free = (
            self.pending_page_count()
            if self.mode == "proactive_pending_aware"
            else self.free_pages
        )
        if observed_free >= low:
            return 0
        retired = 0
        for _ in range(PROACTIVE_RECLAIM_MAX_CHECKPOINTS):
            if observed_free >= target or len(self.sessions) <= 1:
                break
            if self._evict_coldest(check_oversized=True) is None:
                break
            retired += 1
            observed_free = (
                self.pending_page_count()
                if self.mode == "proactive_pending_aware"
                else self.free_pages
            )
        return retired

    def admit_burst(
        self,
        burst_pages: list[int],
        *,
        decode_growth_per_frame: int = 0,
    ) -> list[int]:
        """Simulate clustered arrivals contesting fenced retirement and active decode growth."""
        waits: list[int] = []
        queue = list(burst_pages)
        queued_since = [0] * len(queue)
        frame = 0
        while queue:
            admitted_indices = []
            for idx, need in enumerate(queue):
                if self.free_pages >= need:
                    self.free_pages -= need
                    waits.append(frame - queued_since[idx])
                    admitted_indices.append(idx)
                else:
                    # Demand-driven eviction schedules fenced retirement; admission waits for fence.
                    while self.pending_page_count() < need:
                        if self._evict_coldest() is None:
                            break
                    break
            for idx in reversed(admitted_indices):
                queue.pop(idx)
                queued_since.pop(idx)
            if not queue:
                break
            # Advance one GPU frame: active decoders may consume freed pages for output growth.
            frame += 1
            self.submitted_fence += 1
            self.advance_fence(self.submitted_fence - 1)
            if decode_growth_per_frame > 0 and self.free_pages > 0:
                take = min(decode_growth_per_frame, self.free_pages)
                self.free_pages -= take
            self.proactive_step()
        return waits


def run_saturated_burst_scenario(
    mode: str,
    *,
    writable_pages: int = 16_384,
    max_active: int = 64,
    max_sequence_tokens: int = 262_144,
    prefill_chunk_size: int = 16_384,
    fill_sessions: int = 140,
    session_pages: int = 128,
    reused_session_ids: tuple[int, ...] = (2, 5, 8),
    burst_pages: tuple[int, ...] = (512, 256),
    decode_growth_per_frame: int = 64,
) -> SimResult:
    """Reproduce #1440: saturated completed sessions, active fences, idle settle, and fresh burst."""
    geom = PoolGeometry(
        writable_pages=writable_pages,
        max_active=max_active,
        max_sequence_tokens=max_sequence_tokens,
        prefill_chunk_size=prefill_chunk_size,
    )
    sim = FencedKvPoolSim(geom, mode)
    min_free = geom.writable_pages

    for sid in range(fill_sessions):
        sim.publish_completed_session(
            sid,
            session_pages,
            reused=(sid in reused_session_ids),
            fence_lag=2,
        )
        # Multiple scheduler passes occur before in-flight GPU fences drain.
        for _ in range(3):
            sim.proactive_step()
        min_free = min(min_free, sim.free_pages)

    # Drain in-flight fences to simulate idle between bursts, then run proactive settle passes.
    sim.advance_fence(sim.submitted_fence)
    for _ in range(8):
        sim.proactive_step()
    free_after_settle = sim.free_pages

    evictions_before_quiet = sim.total_evictions
    for _ in range(10):
        sim.proactive_step()
    idle_evictions = sim.total_evictions - evictions_before_quiet

    # Record recent-session and reused-session retention BEFORE the new burst arrives.
    surviving = set(sim.sessions.keys())
    recent_ids = range(max(0, fill_sessions - 5), fill_sessions)
    recent_cached = sum(1 for sid in recent_ids if sid in surviving)
    reused_cached = sum(1 for sid in reused_session_ids if sid in surviving)

    waits = sim.admit_burst(
        list(burst_pages),
        decode_growth_per_frame=decode_growth_per_frame,
    )
    return SimResult(
        mode=mode,
        admitted_wait_frames=waits,
        min_free_pages_during_fill=min_free,
        free_pages_after_settle=free_after_settle,
        total_evictions=sim.total_evictions,
        surviving_session_ids=surviving,
        recent_sessions_cached=recent_cached,
        reused_sessions_cached=reused_cached,
        idle_evictions_during_quiet=idle_evictions,
    )
