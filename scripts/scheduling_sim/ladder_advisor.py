# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline workload-trace replay and CUDA-graph ladder recommendation.

Replays prompt-free request-shape traces through the scheduling simulator to
measure active concurrency and prefill-chunk demand, proposes a trimmed graph
ladder aligned with ``ignition.components.capacity``, verifies simulated TTFT
and TPOT against the baseline ladder, and reports graph-count and VRAM/KV
headroom deltas.
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import json
from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from math import ceil, isfinite
from pathlib import Path
from random import Random
from typing import Any

from ignition import planning
from ignition.components import capacity as cap
from ignition.parameters import (
    MixedPrefillParameters,
    ParameterContext,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
)

from .model import Graph, Value, View
from .scheduler import choose
from .trace import TraceRecord, distribution_summary, load_trace, trace_statistics
from .utility import UtilityConfig, UtilityScheduler

GIB = 1 << 30
MIB = 1 << 20
KIB = 1 << 10

# Empirical per-graph capture delta from the 21-graph Orin Nano measurement noted in ignition/planning.py.
EST_BYTES_PER_GRAPH = round((68 * MIB) / 21)
HEADROOM_CHUNK_TOKENS = planning.HEADROOM_CHUNK_TOKENS
HEADROOM_CHUNK_TOKEN_BYTES = planning.HEADROOM_CHUNK_TOKEN_BYTES
MINIMUM_REQUEST_TOKENS = planning.MINIMUM_REQUEST_TOKENS

DEFAULT_SPECULATIVE_ACCEPTANCE: tuple[float, ...] = (0.78, 0.72, 0.66, 0.60, 0.54, 0.48, 0.42)
DEFAULT_THINK_MS = 250.0
MIN_CLOSED_THINK_MS = 100.0
MAX_CLOSED_THINK_MS = 3000.0


@dataclass(frozen=True)
class LadderSpec:
    """Export-time graph ladder parameters matching ``ignition.components.capacity``."""

    max_concurrency: int = 32
    prefill_chunk: int = 4096
    draft_tokens: int = 7
    token_capacity: int | None = 128
    packed_verification: bool = False
    graph_budget: int | None = None
    mixed_prefill: bool = False
    prompt_logprobs: bool = False
    mtp_only: bool = True
    vision_graphs: int = 0
    terminal_prefill_graphs: int = 0

    def __post_init__(self) -> None:
        cap.request_capacity(self.max_concurrency)
        if type(self.prefill_chunk) is not int or self.prefill_chunk < 64 or self.prefill_chunk % 64 != 0:
            raise ValueError("prefill_chunk must be a 64-aligned integer >= 64")
        if type(self.draft_tokens) is not int or self.draft_tokens < 0:
            raise ValueError("draft_tokens must be a nonnegative integer")
        if self.vision_graphs < 0 or self.terminal_prefill_graphs < 0:
            raise ValueError("static graph counts must be nonnegative")
        if self.draft_tokens > 0:
            spec_params = self._speculation_parameters()
            assert spec_params is not None
            eff_cap = spec_params.effective_token_capacity(self.max_concurrency)
            if self.packed_verification and self.graph_budget is not None:
                cap.packed_speculative_shapes(
                    self.max_concurrency,
                    self.draft_tokens + 1,
                    eff_cap,
                    self.graph_budget,
                )
        elif self.graph_budget is not None:
            raise ValueError("graph_budget requires draft_tokens > 0")

    def _speculation_parameters(self) -> SpeculationParameters | None:
        if self.draft_tokens == 0:
            return None
        return SpeculationParameters(
            draft_tokens=self.draft_tokens,
            token_capacity=self.token_capacity,
            packed_verification=self.packed_verification,
            graph_budget=self.graph_budget,
            mtp_only=self.mtp_only,
        )

    def to_recipe_parameters(self) -> RecipeParameters:
        """Build the matching ``ignition.parameters.RecipeParameters`` descriptor."""
        return RecipeParameters(
            max_concurrency=self.max_concurrency,
            prefill_chunk=self.prefill_chunk,
            speculation=self._speculation_parameters(),
            prompt_logprobs=PromptLogprobsParameters(enabled=self.prompt_logprobs) if self.prompt_logprobs else None,
            mixed_prefill=MixedPrefillParameters(enabled=self.mixed_prefill) if self.mixed_prefill else None,
        )

    @property
    def request_slots(self) -> int:
        return cap.request_capacity(self.max_concurrency)

    @property
    def decode_batches(self) -> tuple[int, ...]:
        return cap.batch_capacities(self.max_concurrency)

    @property
    def prefill_ladder(self) -> tuple[int, ...]:
        return cap.prefill_capacities(self.prefill_chunk)

    @property
    def speculative_widths(self) -> tuple[int, ...]:
        spec = self._speculation_parameters()
        return (1,) if spec is None else spec.widths

    @property
    def effective_token_capacity(self) -> int:
        spec = self._speculation_parameters()
        if spec is None:
            return self.request_slots
        return spec.effective_token_capacity(self.max_concurrency)

    @property
    def effective_graph_budget(self) -> int | None:
        spec = self._speculation_parameters()
        if spec is None:
            return None
        return spec.effective_graph_budget(self.max_concurrency)

    @property
    def mixed_shapes(self) -> tuple[tuple[bool, int, int, int], ...]:
        if not self.mixed_prefill:
            return ()
        return MixedPrefillParameters(enabled=True).shapes(
            self.max_concurrency,
            self.prefill_chunk,
            self._speculation_parameters(),
        )

    def graph_breakdown(self) -> dict[str, int]:
        """Count captured graphs across prefill, decode/speculative, maintenance, and mixed families."""
        spec_enabled = self.draft_tokens > 0
        modes = cap.serving_modes(spec_enabled, mtp_only=self.mtp_only if spec_enabled else False)
        prefills = self.prefill_ladder
        batches = self.decode_batches
        widths = self.speculative_widths
        eff_tok_cap = self.effective_token_capacity

        prefill_mult = 2 if self.prompt_logprobs else 1
        prefill_count = len(modes) * (len(prefills) * prefill_mult + self.terminal_prefill_graphs)
        maintenance_count = len(modes) * 4 * len(batches)
        decode_count = len(batches) if (False in modes) else 0

        if not spec_enabled:
            speculative_count = 0
        elif self.packed_verification:
            speculative_count = len(batches) + len(
                cap.packed_speculative_shapes(
                    self.max_concurrency,
                    self.draft_tokens + 1,
                    eff_tok_cap,
                    self.effective_graph_budget,
                )
            )
        else:
            speculative_count = len(cap.speculative_shapes(self.max_concurrency, widths, eff_tok_cap))

        mixed_count = len(self.mixed_shapes)

        total = (
            self.vision_graphs
            + prefill_count
            + maintenance_count
            + decode_count
            + speculative_count
            + mixed_count
        )
        return {
            "total": total,
            "vision": self.vision_graphs,
            "prefill": prefill_count,
            "maintenance": maintenance_count,
            "decode": decode_count,
            "speculative": speculative_count,
            "mixed": mixed_count,
        }

    def export_flags(self) -> list[str]:
        """Return the ``ignition export`` CLI overrides represented by this ladder."""
        flags = [
            "--max-concurrency",
            str(self.max_concurrency),
            "--prefill-chunk-size",
            str(self.prefill_chunk),
        ]
        if self.draft_tokens == 0:
            flags.append("--no-mtp")
        else:
            flags.extend(["--speculative-token-capacity", str(self.effective_token_capacity)])
            if self.packed_verification and self.effective_graph_budget is not None:
                flags.extend(["--speculative-graph-budget", str(self.effective_graph_budget)])
            if not self.mtp_only:
                flags.append("--include-no-mtp")
        if self.mixed_prefill:
            flags.append("--mixed-prefill")
        if self.prompt_logprobs:
            flags.append("--prompt-logprobs")
        return flags

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_concurrency": self.max_concurrency,
            "request_slots": self.request_slots,
            "decode_batches": list(self.decode_batches),
            "prefill_chunk": self.prefill_chunk,
            "prefill_ladder": list(self.prefill_ladder),
            "draft_tokens": self.draft_tokens,
            "speculative_widths": list(self.speculative_widths),
            "token_capacity": self.effective_token_capacity,
            "packed_verification": self.packed_verification,
            "graph_budget": self.effective_graph_budget,
            "mixed_prefill": self.mixed_prefill,
            "prompt_logprobs": self.prompt_logprobs,
            "mtp_only": self.mtp_only,
        }


@dataclass(frozen=True)
class MemoryModel:
    """Optional per-rank VRAM and KV-page cost model matching ``ignition/planning.py``."""

    state_row_bytes: int = 0
    page_bytes: int = 0
    page_tokens: int = 128
    verification_rows: int | None = None
    free_vram_bytes: int | None = None
    fixed_base_bytes: int = 0
    bytes_per_graph: int = EST_BYTES_PER_GRAPH

    def __post_init__(self) -> None:
        if self.state_row_bytes < 0 or self.page_bytes < 0 or self.fixed_base_bytes < 0:
            raise ValueError("memory model byte sizes must be nonnegative")
        if self.page_tokens < 1:
            raise ValueError("page_tokens must be positive")
        if self.verification_rows is not None and self.verification_rows < 0:
            raise ValueError("verification_rows must be nonnegative")
        if self.free_vram_bytes is not None and self.free_vram_bytes <= 0:
            raise ValueError("free_vram_bytes must be positive when provided")
        if self.bytes_per_graph < 0:
            raise ValueError("bytes_per_graph must be nonnegative")

    def live_rows(self, spec: LadderSpec) -> int:
        """Match ``ignition.declaration.Recipe.live_rows`` (null + slots * (1 + speculative))."""
        slots = spec.request_slots
        speculative = (
            0
            if spec.draft_tokens == 0
            else (spec.draft_tokens if self.verification_rows is None else self.verification_rows)
        )
        return 1 + slots * (1 + speculative)

    def live_bytes(self, spec: LadderSpec) -> int:
        return self.live_rows(spec) * self.state_row_bytes

    def chunk_extra_headroom_bytes(self, spec: LadderSpec) -> int:
        base_extra = max(0, spec.prefill_chunk - HEADROOM_CHUNK_TOKENS) * HEADROOM_CHUNK_TOKEN_BYTES
        if not spec.mixed_prefill:
            return base_extra
        params = spec.to_recipe_parameters()
        assert params.mixed_prefill is not None
        return params.mixed_prefill.adjust_headroom_bytes(base_extra, ParameterContext(root=params))

    def estimate_reclamation(
        self,
        stock: LadderSpec,
        recommended: LadderSpec,
        *,
        graphs_eliminated: int,
    ) -> dict[str, Any]:
        """Separate exact live-state/headroom savings from per-graph capture estimates."""
        stock_live = self.live_bytes(stock)
        rec_live = self.live_bytes(recommended)
        reclaimed_live_bytes = stock_live - rec_live
        reclaimed_chunk_headroom = (
            self.chunk_extra_headroom_bytes(stock) - self.chunk_extra_headroom_bytes(recommended)
        )
        planner_reclaimed_bytes = reclaimed_live_bytes + reclaimed_chunk_headroom
        est_graph_bytes = graphs_eliminated * self.bytes_per_graph

        result: dict[str, Any] = {
            "stock_live_rows": self.live_rows(stock),
            "recommended_live_rows": self.live_rows(recommended),
            "stock_live_bytes": stock_live,
            "recommended_live_bytes": rec_live,
            "reclaimed_live_bytes": reclaimed_live_bytes,
            "reclaimed_chunk_headroom_bytes": reclaimed_chunk_headroom,
            "reclaimed_planner_bytes": planner_reclaimed_bytes,
            "reclaimed_planner_gib": round(planner_reclaimed_bytes / GIB, 3),
            "est_graph_capture_bytes": est_graph_bytes,
            "est_graph_capture_gib": round(est_graph_bytes / GIB, 3),
            "est_total_with_graphs_bytes": planner_reclaimed_bytes + est_graph_bytes,
            "est_total_with_graphs_gib": round((planner_reclaimed_bytes + est_graph_bytes) / GIB, 3),
            "graph_bytes_basis": "estimated (68 MiB / 21 graphs)",
        }

        if self.page_bytes > 0:
            reclaimed_pages = (
                planner_reclaimed_bytes // self.page_bytes
                if planner_reclaimed_bytes >= 0
                else -((-planner_reclaimed_bytes) // self.page_bytes)
            )
            result["reclaimed_kv_pages"] = reclaimed_pages
            result["reclaimed_kv_tokens"] = reclaimed_pages * self.page_tokens
            if self.free_vram_bytes is not None:
                stock_avail = self.free_vram_bytes - self.fixed_base_bytes - stock_live - self.chunk_extra_headroom_bytes(stock)
                rec_avail = self.free_vram_bytes - self.fixed_base_bytes - rec_live - self.chunk_extra_headroom_bytes(recommended)
                stock_pages = max(0, stock_avail // self.page_bytes)
                rec_pages = max(0, rec_avail // self.page_bytes)
                min_pages_per_req = (MINIMUM_REQUEST_TOKENS + self.page_tokens - 1) // self.page_tokens
                stock_min_pages = stock.max_concurrency * min_pages_per_req
                rec_min_pages = recommended.max_concurrency * min_pages_per_req
                stock_fits = (
                    stock_avail >= 0
                    and stock_pages >= stock_min_pages
                    and stock.prefill_chunk <= stock_pages * self.page_tokens
                )
                rec_fits = (
                    rec_avail >= 0
                    and rec_pages >= rec_min_pages
                    and recommended.prefill_chunk <= rec_pages * self.page_tokens
                )
                pct = ((rec_pages - stock_pages) / stock_pages * 100.0) if stock_pages > 0 else None
                result.update(
                    {
                        "stock_kv_pages": stock_pages,
                        "recommended_kv_pages": rec_pages,
                        "reclaimed_kv_pages_pct": round(pct, 2) if pct is not None else None,
                        "stock_fits": stock_fits,
                        "recommended_fits": rec_fits,
                        "stock_guaranteed_tokens_per_req": (stock_pages // stock.max_concurrency) * self.page_tokens,
                        "recommended_guaranteed_tokens_per_req": (rec_pages // recommended.max_concurrency) * self.page_tokens,
                    }
                )
        return result


def build_synthetic_catalog(spec: LadderSpec, *, timing_model: str = "blackwell") -> tuple[Graph, ...]:
    """Construct a deterministic graph catalog for ``spec`` using synthetic timing curves."""
    graphs, _ = _synthetic_catalog(spec, timing_model)
    return graphs


def _synthetic_catalog(spec: LadderSpec, timing_model: str) -> tuple[tuple[Graph, ...], dict[str, int] | None]:
    """Build the graphs and count packed shapes lost to the rectangular approximation."""
    coverage = None
    if timing_model not in ("blackwell", "gb10", "synthetic"):
        raise ValueError("timing_model must be one of: blackwell, gb10, synthetic")

    def prefill_ms(tokens: int) -> float:
        if timing_model == "blackwell":
            return round(14.0 + 0.205 * tokens, 2)
        if timing_model == "gb10":
            return round(45.0 + 0.0818 * tokens, 2)
        return round(2.0 + tokens / 64.0, 2)

    def decode_ms(batch: int, width: int, packed_tokens: int | None = None) -> float:
        toks = batch * width if packed_tokens is None else packed_tokens
        if timing_model == "blackwell":
            return round(10.5 + 1.4 * batch + 0.95 * toks + 1.2 * (width - 1), 2)
        if timing_model == "gb10":
            return round(12.5 + 2.8 * batch + 1.85 * toks + 2.2 * (width - 1), 2)
        base_single = 15.0 + 2.15 * (width - 1)
        return round(base_single + 2.0 * (batch - 1), 2)

    graphs: list[Graph] = [
        Graph(f"prefill-{tokens}", prefill_ms(tokens), prefill_capacity=tokens)
        for tokens in spec.prefill_ladder
    ]

    if spec.draft_tokens > 0 and spec.packed_verification:
        for batch in spec.decode_batches:
            graphs.append(Graph(f"decode-b{batch}-w1", decode_ms(batch, 1), decode_capacity=batch, width=1))
        max_width = spec.draft_tokens + 1
        packed = cap.packed_speculative_shapes(
            spec.max_concurrency,
            max_width,
            spec.effective_token_capacity,
            spec.effective_graph_budget,
        )
        bucket_sizes: Counter[tuple[int, int]] = Counter()
        skipped = 0
        for batch, packed_tokens in packed:
            eff_width = min(max_width, packed_tokens // batch)
            if eff_width < 2:
                # Rectangular simulator graphs assign every lane the same verification
                # width; sub-2x packed shapes (such as 1.5x floors) cannot serve a full
                # batch at width 2, and width 1 is already covered by decode-b{batch}-w1.
                skipped += 1
                continue
            key = (batch, eff_width)
            bucket_sizes[key] += 1
            if bucket_sizes[key] > 1:
                continue
            graphs.append(
                Graph(
                    f"packed-b{batch}-w{eff_width}-t{packed_tokens}",
                    decode_ms(batch, eff_width, packed_tokens=packed_tokens),
                    decode_capacity=batch,
                    width=eff_width,
                )
            )
        coverage = {
            "modeled_buckets": len(bucket_sizes),
            "skipped_shapes": skipped,
            "combined_shapes": sum(bucket_sizes.values()) - len(bucket_sizes),
            "combined_buckets": sum(size > 1 for size in bucket_sizes.values()),
        }
    else:
        for batch, width in cap.speculative_shapes(
            spec.max_concurrency,
            spec.speculative_widths,
            spec.effective_token_capacity if spec.draft_tokens > 0 else None,
        ):
            graphs.append(
                Graph(
                    f"decode-b{batch}-w{width}",
                    decode_ms(batch, width),
                    decode_capacity=batch,
                    width=width,
                )
            )

    if spec.mixed_prefill:
        seen_mixed: set[tuple[int, int, int]] = set()
        for _, batch, width, prompt in spec.mixed_shapes:
            key = (batch, width, prompt)
            if key in seen_mixed:
                continue
            seen_mixed.add(key)
            duration = round(
                max(prefill_ms(prompt), decode_ms(batch, width)) + 1.0 + 0.15 * (prompt / 64.0 + batch * width),
                2,
            )
            graphs.append(
                Graph(
                    f"mixed-p{prompt}-b{batch}-w{width}",
                    duration,
                    prefill_capacity=prompt,
                    decode_capacity=batch,
                    width=width,
                )
            )

    return tuple(graphs), coverage


def filter_catalog_for_ladder(catalog: Sequence[Graph], spec: LadderSpec) -> tuple[Graph, ...]:
    """Filter a measured Graph catalog to graphs permitted by ``spec``."""
    max_slots = spec.request_slots
    max_tok_cap = spec.effective_token_capacity
    max_width = spec.draft_tokens + 1 if spec.draft_tokens > 0 else 1
    kept: list[Graph] = []
    for graph in catalog:
        is_prefill = graph.prefill_capacity > 0
        is_decode = graph.decode_capacity > 0
        if is_prefill and is_decode:
            if not spec.mixed_prefill:
                continue
            if graph.prefill_capacity > spec.prefill_chunk:
                continue
            if graph.decode_capacity > max_slots or graph.width > max_width:
                continue
            if graph.width > 1 and graph.decode_capacity * graph.width > max_tok_cap:
                continue
            kept.append(graph)
        elif is_prefill:
            if graph.prefill_capacity <= spec.prefill_chunk and graph.prefill_batch_capacity <= max_slots:
                kept.append(graph)
        else:
            if graph.decode_capacity > max_slots or graph.width > max_width:
                continue
            if graph.width > 1 and graph.decode_capacity * graph.width > max_tok_cap:
                continue
            kept.append(graph)
    if not kept:
        raise ValueError("filtering the supplied catalog left no executable graphs for the candidate ladder")
    return tuple(kept)


@dataclass
class _ReplayState:
    record: TraceRecord
    remaining_prefill: int
    arrival_ms: float
    last_service_ms: float
    group_key: str = ""
    generated: int = 0
    first_token_ms: float | None = None
    last_delivery_ms: float | None = None
    max_gap_ms: float = 0.0
    completion_ms: float | None = None

    def view(self) -> View:
        r = self.record
        return View(
            r.name,
            self.remaining_prefill,
            r.max_new_tokens - self.generated,
            r.acceptance,
            r.weight,
            self.last_service_ms,
        )


@dataclass(frozen=True)
class ReplayMetrics:
    """Empirical concurrency, shape, and latency summary from one trace replay."""

    mode: str
    max_active: int
    completed: int
    unfinished: int
    launches: int
    catalog_graphs: int
    distinct_graphs_used: int
    busy_ms: float
    elapsed_ms: float
    utilization_rho: float
    sim_concurrency: dict[str, int | float]
    active_decode_batch: dict[str, int | float]
    executed_prefill_chunk: dict[str, int | float]
    ttft_ms: dict[str, int | float]
    tpot_ms: dict[str, int | float]
    max_output_gap_ms_p99: float
    queue_wait_ms: dict[str, int | float]
    clipped_requests: int
    max_queue_depth: int
    top_graphs: tuple[tuple[str, int], ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["top_graphs"] = [{"graph": name, "launches": count} for name, count in self.top_graphs]
        return data


def _resolve_replay_mode(records: Sequence[TraceRecord], replay_mode: str) -> str:
    if replay_mode not in ("auto", "open", "closed"):
        raise ValueError("replay_mode must be one of: auto, open, closed")
    if replay_mode != "auto":
        return replay_mode
    counts = Counter(r.group_id for r in records if r.group_id is not None)
    return "closed" if any(count > 1 for count in counts.values()) else "open"


def _step_think_ms(prev_rec: TraceRecord, next_rec: TraceRecord) -> float:
    if next_rec.think_ms is not None:
        return next_rec.think_ms
    if prev_rec.raw_end_ms is not None and next_rec.raw_arrival_ms is not None:
        raw_gap = next_rec.raw_arrival_ms - prev_rec.raw_end_ms
        return min(MAX_CLOSED_THINK_MS, max(MIN_CLOSED_THINK_MS, raw_gap))
    gap = next_rec.arrival_ms - prev_rec.arrival_ms
    if gap > 0:
        return min(MAX_CLOSED_THINK_MS, max(MIN_CLOSED_THINK_MS, gap))
    return DEFAULT_THINK_MS


def _validate_acceptance_profiles(
    records: Sequence[TraceRecord],
    catalog: Sequence[Graph],
) -> None:
    """Verify every trace record has enough acceptance probabilities for executable decode widths."""
    max_decode_width = max((graph.width for graph in catalog if graph.decode_capacity > 0), default=1)
    if max_decode_width <= 1:
        return
    for record in records:
        max_decode_budget = record.max_new_tokens - (1 if record.computed_prompt_tokens > 0 else 0)
        required = max(0, min(max_decode_width, max_decode_budget) - 1)
        if len(record.acceptance) < required:
            raise ValueError(
                f"acceptance profile has {len(record.acceptance)} probabilities for record "
                f"{record.name!r}, but verification width {required + 1} requires at least "
                f"{required} (pass --acceptance with enough probabilities or lower --draft-tokens)"
            )


def replay_trace(
    records: Sequence[TraceRecord],
    catalog: tuple[Graph, ...],
    value: Value,
    *,
    max_active: int,
    replay_mode: str = "auto",
    seed: int = 42,
    horizon_ms: float | None = None,
    max_steps: int = 2_000_000,
    utility_config: UtilityConfig | None = None,
) -> ReplayMetrics:
    """Replay ``records`` using ``scripts.scheduling_sim.scheduler.choose`` or ``UtilityScheduler``.

    In ``open`` mode with ``max_active >= peak_concurrency`` and matching
    ``horizon_ms``, graph selection and completion timestamps match
    ``scripts.scheduling_sim.simulator.run`` exactly. In ``closed`` mode,
    consecutive turns sharing a ``session_id`` or ``concurrency_group`` arrive
    after the prior turn completes plus its inter-turn think delay.
    """
    if not records:
        raise ValueError("cannot replay an empty trace")
    if len({r.name for r in records}) != len(records):
        raise ValueError("request names must be unique")
    if type(max_active) is not int or max_active < 1:
        raise ValueError("max_active must be a positive integer")
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if horizon_ms is not None and (not isfinite(horizon_ms) or horizon_ms <= 0):
        raise ValueError("horizon_ms must be positive and finite when provided")
    _validate_acceptance_profiles(records, catalog)

    mode = _resolve_replay_mode(records, replay_mode)
    min_arr = min(r.arrival_ms for r in records)
    # Min-heaps keyed by (arrival_ms, record.name, group_key, record).
    # Record names are unique, so the first two fields define a total order.
    future_heap: list[tuple[float, str, str, TraceRecord]] = []
    waiting_heap: list[tuple[float, str, str, TraceRecord]] = []
    group_queues: dict[str, deque[tuple[TraceRecord, float]]] = {}

    if mode == "closed":
        by_group: dict[str, list[TraceRecord]] = defaultdict(list)
        for rec in records:
            key = rec.group_id if rec.group_id is not None else f"__solo__:{rec.name}"
            by_group[key].append(rec)
        for group_key, turns in by_group.items():
            turns.sort(key=lambda r: (r.raw_arrival_ms if r.raw_arrival_ms is not None else r.arrival_ms, r.name))
            first = turns[0]
            future_heap.append((first.arrival_ms - min_arr, first.name, group_key, first))
            group_queues[group_key] = deque(
                (next_t, _step_think_ms(prev_t, next_t))
                for prev_t, next_t in itertools.pairwise(turns)
            )
    else:
        for rec in records:
            future_heap.append((rec.arrival_ms - min_arr, rec.name, rec.name, rec))

    heapq.heapify(future_heap)
    admitted: list[_ReplayState] = []
    finished: list[_ReplayState] = []
    rngs = {rec.name: Random(f"{seed}:{rec.name}") for rec in records}
    scheduler = UtilityScheduler(value, utility_config) if utility_config is not None else None

    now = 0.0
    busy = 0.0
    steps = 0
    graph_hits: Counter[str] = Counter()
    max_queue_depth = 0
    clipped_names: set[str] = set()
    pending_clip_check: list[str] = []
    queue_waits: list[float] = []
    concurrency_samples: list[int] = []
    decode_batch_samples: list[int] = []
    prefill_chunk_samples: list[int] = []

    while future_heap or waiting_heap or admitted:
        if horizon_ms is not None and now >= horizon_ms:
            break
        while future_heap and future_heap[0][0] <= now:
            event = heapq.heappop(future_heap)
            heapq.heappush(waiting_heap, event)
            pending_clip_check.append(event[1])

        admitted_now: set[str] | None = set() if pending_clip_check and len(admitted) < max_active else None
        while waiting_heap and len(admitted) < max_active:
            arr_t, name, group_key, rec = heapq.heappop(waiting_heap)
            if admitted_now is not None:
                admitted_now.add(name)
            wait = now - arr_t
            queue_waits.append(wait)
            admitted.append(
                _ReplayState(
                    record=rec,
                    remaining_prefill=rec.computed_prompt_tokens,
                    arrival_ms=arr_t,
                    last_service_ms=arr_t,
                    group_key=group_key,
                )
            )

        if not admitted:
            pending_clip_check.clear()
            next_arrival = future_heap[0][0]
            now = min(next_arrival, horizon_ms) if horizon_ms is not None else next_arrival
            continue

        if steps >= max_steps:
            raise RuntimeError("replay exceeded max_steps graph launch limit")

        waiting = len(waiting_heap)
        if waiting > 0 and pending_clip_check:
            for name in pending_clip_check:
                if admitted_now is None or name not in admitted_now:
                    clipped_names.add(name)
            pending_clip_check.clear()
        elif waiting == 0:
            pending_clip_check.clear()

        max_queue_depth = max(max_queue_depth, waiting)
        concurrency_samples.append(len(admitted) + waiting)

        views = [st.view() for st in admitted]
        action = scheduler.choose(views, catalog, now) if scheduler is not None else choose(views, catalog, value)
        end = now + action.graph.duration_ms
        graph_hits[action.graph.name] += 1

        by_name = {st.record.name: st for st in admitted}
        committed: list[dict[str, Any]] = []
        decode_lanes = 0
        any_done = False

        for lane in action.lanes:
            st = by_name[lane.name]
            rec = st.record
            target_out = min(rec.output_tokens, rec.max_new_tokens)
            if lane.prefill:
                prefill_chunk_samples.append(lane.prefill)
                st.remaining_prefill -= lane.prefill
                emitted = int(st.remaining_prefill == 0)
            else:
                decode_lanes += 1
                emitted = 1
                remaining = target_out - st.generated
                rng = rngs[rec.name]
                for prob in rec.acceptance[: lane.width - 1]:
                    if emitted >= remaining or rng.random() >= prob:
                        break
                    emitted += 1
            emitted = min(emitted, target_out - st.generated)
            st.generated += emitted
            st.last_service_ms = end
            if emitted:
                if st.first_token_ms is None:
                    st.first_token_ms = end
                elif st.last_delivery_ms is not None:
                    gap = end - st.last_delivery_ms
                    st.max_gap_ms = max(st.max_gap_ms, gap)
                st.last_delivery_ms = end
            if st.generated == target_out:
                st.completion_ms = end
                any_done = True
            if scheduler is not None:
                committed.append(
                    {
                        "request": lane.name,
                        "prefill": lane.prefill,
                        "width": lane.width,
                        "expected_output": lane.expected_output,
                        "emitted": emitted,
                        "weight": lane.weight,
                    }
                )

        if decode_lanes > 0:
            decode_batch_samples.append(decode_lanes)

        if scheduler is not None:
            scheduler.observe(action.graph.duration_ms, committed)

        if any_done:
            still_active: list[_ReplayState] = []
            for st in admitted:
                if st.completion_ms is not None:
                    finished.append(st)
                    if mode == "closed":
                        q = group_queues.get(st.group_key)
                        if q:
                            next_rec, think_ms = q.popleft()
                            heapq.heappush(
                                future_heap,
                                (end + think_ms, next_rec.name, st.group_key, next_rec),
                            )
                else:
                    still_active.append(st)
            admitted = still_active

        busy += action.graph.duration_ms
        now = end
        steps += 1

    ttfts = [st.first_token_ms - st.arrival_ms for st in finished if st.first_token_ms is not None]
    tpots = [
        (st.completion_ms - st.first_token_ms) / (st.generated - 1)
        for st in finished
        if st.completion_ms is not None and st.first_token_ms is not None and st.generated > 1
    ]
    max_gaps = [st.max_gap_ms for st in finished]
    queue_dist = distribution_summary(queue_waits)

    return ReplayMetrics(
        mode=mode,
        max_active=max_active,
        completed=len(finished),
        unfinished=len(records) - len(finished),
        launches=steps,
        catalog_graphs=len(catalog),
        distinct_graphs_used=len(graph_hits),
        busy_ms=round(busy, 2),
        elapsed_ms=round(now, 2),
        utilization_rho=round(busy / now, 4) if now > 0 else 0.0,
        sim_concurrency=distribution_summary(concurrency_samples, as_int=True),
        active_decode_batch=distribution_summary(decode_batch_samples, as_int=True),
        executed_prefill_chunk=distribution_summary(prefill_chunk_samples, as_int=True),
        ttft_ms=distribution_summary(ttfts),
        tpot_ms=distribution_summary(tpots),
        max_output_gap_ms_p99=float(distribution_summary(max_gaps)["p99"]),
        queue_wait_ms=queue_dist,
        clipped_requests=len(clipped_names),
        max_queue_depth=max_queue_depth,
        top_graphs=tuple(graph_hits.most_common(6)),
    )


def _pct_delta(candidate: float, baseline: float) -> float:
    if baseline <= 0.0:
        return 0.0 if candidate <= 0.0 else 100.0
    return round((candidate - baseline) / baseline * 100.0, 3)


def classify_profile(max_concurrency: int) -> str:
    """Map recommended concurrency tier to a hub deployment profile name."""
    if max_concurrency <= 4:
        return "single-user"
    if max_concurrency <= 8:
        return "workstation"
    return "multi-agent"


def _candidate_prefill_chunk(
    stock: LadderSpec,
    *,
    p95_prompt: int,
    p99_prompt: int,
    max_prompt: int,
    min_prefill_chunk: int,
    allow_widen: bool,
) -> int:
    if type(min_prefill_chunk) is not int or min_prefill_chunk < 64 or min_prefill_chunk % 64 != 0:
        raise ValueError("min_prefill_chunk must be a 64-aligned integer >= 64")
    if stock.prefill_chunk < min_prefill_chunk:
        if allow_widen and p95_prompt > stock.prefill_chunk:
            return min_prefill_chunk
        return stock.prefill_chunk
    if stock.prefill_chunk == min_prefill_chunk:
        return stock.prefill_chunk
    # Stock exceeds min_prefill_chunk (for example 8192 or 16384): only trim down to
    # a 512-aligned power-of-two chunk >= min_prefill_chunk that covers p99 prompts.
    needed = max(min_prefill_chunk, p99_prompt)
    chunk = min_prefill_chunk
    while chunk < needed and chunk < stock.prefill_chunk:
        chunk *= 2
    if max_prompt <= chunk:
        return min(stock.prefill_chunk, chunk)
    return min(stock.prefill_chunk, max(min_prefill_chunk, chunk))


def _build_candidate_spec(
    stock: LadderSpec,
    *,
    target_concurrency: int,
    prefill_chunk: int,
    max_concurrency_ceiling: int = cap.MAX_CONCURRENCY,
) -> LadderSpec:
    bounded = min(cap.MAX_CONCURRENCY, max(1, target_concurrency))
    rec_c = min(max_concurrency_ceiling, cap.request_capacity(bounded))
    if stock.draft_tokens == 0:
        return replace(
            stock,
            max_concurrency=rec_c,
            prefill_chunk=prefill_chunk,
            token_capacity=None,
            graph_budget=None,
        )

    max_width = stock.draft_tokens + 1
    stock_eff_tok = stock.effective_token_capacity
    if rec_c <= stock.max_concurrency:
        rec_tok = min(stock_eff_tok, max(max_width, rec_c * max_width))
    else:
        rec_tok = max(stock_eff_tok, rec_c * max_width)

    rec_budget = (
        cap.default_packed_graph_budget(rec_c, max_width, rec_tok)
        if stock.packed_verification
        else None
    )
    return replace(
        stock,
        max_concurrency=rec_c,
        prefill_chunk=prefill_chunk,
        token_capacity=rec_tok,
        graph_budget=rec_budget,
    )


def _passes_guardrail(
    baseline: ReplayMetrics,
    candidate: ReplayMetrics,
    *,
    widening: bool,
    max_ttft_regression_pct: float,
    max_tpot_regression_pct: float,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if candidate.unfinished > baseline.unfinished:
        reasons.append(f"unfinished increased ({baseline.unfinished} -> {candidate.unfinished})")
    if candidate.max_queue_depth > baseline.max_queue_depth:
        reasons.append(
            f"burst clipping introduced (max_queue_depth {baseline.max_queue_depth} -> {candidate.max_queue_depth})"
        )
    ttft_p95 = _pct_delta(float(candidate.ttft_ms["p95"]), float(baseline.ttft_ms["p95"]))
    ttft_p99 = _pct_delta(float(candidate.ttft_ms["p99"]), float(baseline.ttft_ms["p99"]))
    tpot_p95 = _pct_delta(float(candidate.tpot_ms["p95"]), float(baseline.tpot_ms["p95"]))
    tpot_p99 = _pct_delta(float(candidate.tpot_ms["p99"]), float(baseline.tpot_ms["p99"]))
    if ttft_p95 > max_ttft_regression_pct:
        reasons.append(f"p95 TTFT regressed by {ttft_p95:+.2f}% (> {max_ttft_regression_pct:.2f}%)")
    if ttft_p99 > max_ttft_regression_pct:
        reasons.append(f"p99 TTFT regressed by {ttft_p99:+.2f}% (> {max_ttft_regression_pct:.2f}%)")
    # Widening an underprovisioned stock ladder relieves admission queueing at the
    # expected cost of larger concurrent decode batches, so only enforce the TPOT
    # ceiling when queue clipping did not strictly improve.
    relieved_clipping = widening and candidate.max_queue_depth < baseline.max_queue_depth
    if not relieved_clipping:
        if tpot_p95 > max_tpot_regression_pct:
            reasons.append(f"p95 TPOT regressed by {tpot_p95:+.2f}% (> {max_tpot_regression_pct:.2f}%)")
        if tpot_p99 > max_tpot_regression_pct:
            reasons.append(f"p99 TPOT regressed by {tpot_p99:+.2f}% (> {max_tpot_regression_pct:.2f}%)")
    return len(reasons) == 0, reasons


def recommend_ladder(
    records: Sequence[TraceRecord],
    *,
    stock: LadderSpec | None = None,
    measured_catalog: tuple[Graph, ...] | None = None,
    timing_model: str = "blackwell",
    replay_mode: str = "auto",
    decode_value: float = 4.0,
    seed: int = 42,
    min_concurrency: int = 4,
    min_prefill_chunk: int = 4096,
    headroom_multiplier: float = 1.0,
    max_ttft_regression_pct: float = 2.0,
    max_tpot_regression_pct: float = 2.0,
    allow_widen: bool = True,
    memory_model: MemoryModel | None = None,
    utility_config: UtilityConfig | None = None,
) -> dict[str, Any]:
    """Replay a trace and recommend a verified CUDA-graph ladder."""
    if not records:
        raise ValueError("cannot recommend a ladder from an empty trace")
    if not isfinite(headroom_multiplier) or headroom_multiplier < 1.0:
        raise ValueError("headroom_multiplier must be finite and >= 1.0")
    if min_concurrency < 1 or min_concurrency > cap.MAX_CONCURRENCY:
        raise ValueError(f"min_concurrency must be in [1, {cap.MAX_CONCURRENCY}]")
    if max_ttft_regression_pct < 0 or max_tpot_regression_pct < 0:
        raise ValueError("regression tolerances must be nonnegative")

    stock_spec = LadderSpec() if stock is None else stock
    value = Value(decode_value)
    stats = trace_statistics(records)

    def _catalog_for(spec: LadderSpec) -> tuple[tuple[Graph, ...], dict[str, int] | None]:
        if measured_catalog is not None:
            return filter_catalog_for_ladder(measured_catalog, spec), None
        return _synthetic_catalog(spec, timing_model)

    stock_catalog, stock_coverage = _catalog_for(stock_spec)
    baseline = replay_trace(
        records,
        stock_catalog,
        value,
        max_active=stock_spec.max_concurrency,
        replay_mode=replay_mode,
        seed=seed,
        utility_config=utility_config,
    )

    upper_c = cap.MAX_CONCURRENCY if allow_widen else stock_spec.max_concurrency
    sim_p99 = max(1, int(baseline.sim_concurrency["p99"]))
    raw_target_c = max(min_concurrency, ceil(sim_p99 * headroom_multiplier))
    target_c = min(upper_c, cap.request_capacity(min(cap.MAX_CONCURRENCY, raw_target_c)))

    rec_chunk = _candidate_prefill_chunk(
        stock_spec,
        p95_prompt=int(stats["computed_prompt_tokens"]["p95"]),
        p99_prompt=int(stats["computed_prompt_tokens"]["p99"]),
        max_prompt=int(stats["computed_prompt_tokens"]["max"]),
        min_prefill_chunk=min_prefill_chunk,
        allow_widen=allow_widen,
    )

    evaluations: list[dict[str, Any]] = []
    chosen_spec = stock_spec
    chosen_metrics = baseline
    chosen_coverage = stock_coverage
    guardrail_passed = True
    promotions = 0

    cand_c = target_c
    while True:
        cand_spec = _build_candidate_spec(
            stock_spec,
            target_concurrency=cand_c,
            prefill_chunk=rec_chunk,
            max_concurrency_ceiling=upper_c,
        )
        if cand_spec == stock_spec:
            cand_metrics = baseline
            cand_coverage = stock_coverage
            passed, reasons = True, []
        else:
            cand_catalog, cand_coverage = _catalog_for(cand_spec)
            cand_metrics = replay_trace(
                records,
                cand_catalog,
                value,
                max_active=cand_spec.max_concurrency,
                replay_mode=baseline.mode,
                seed=seed,
                utility_config=utility_config,
            )
            passed, reasons = _passes_guardrail(
                baseline,
                cand_metrics,
                widening=cand_spec.max_concurrency > stock_spec.max_concurrency,
                max_ttft_regression_pct=max_ttft_regression_pct,
                max_tpot_regression_pct=max_tpot_regression_pct,
            )

        evaluations.append(
            {
                "max_concurrency": cand_spec.max_concurrency,
                "prefill_chunk": cand_spec.prefill_chunk,
                "token_capacity": cand_spec.effective_token_capacity,
                "graph_budget": cand_spec.effective_graph_budget,
                "passed_guardrail": passed,
                "reasons": reasons,
                "max_queue_depth": cand_metrics.max_queue_depth,
                "ttft_p95_delta_pct": _pct_delta(float(cand_metrics.ttft_ms["p95"]), float(baseline.ttft_ms["p95"])),
                "ttft_p99_delta_pct": _pct_delta(float(cand_metrics.ttft_ms["p99"]), float(baseline.ttft_ms["p99"])),
                "tpot_p95_delta_pct": _pct_delta(float(cand_metrics.tpot_ms["p95"]), float(baseline.tpot_ms["p95"])),
            }
        )

        if passed:
            chosen_spec = cand_spec
            chosen_metrics = cand_metrics
            chosen_coverage = cand_coverage
            guardrail_passed = True
            break

        if cand_spec.max_concurrency >= upper_c:
            chosen_spec = stock_spec
            chosen_metrics = baseline
            guardrail_passed = False
            break
        cand_c = min(upper_c, cand_spec.request_slots * 2)
        promotions += 1

    stock_breakdown = stock_spec.graph_breakdown()
    rec_breakdown = chosen_spec.graph_breakdown()
    graphs_eliminated = stock_breakdown["total"] - rec_breakdown["total"]
    graphs_eliminated_pct = (
        round(graphs_eliminated / stock_breakdown["total"] * 100.0, 2)
        if stock_breakdown["total"] > 0
        else 0.0
    )

    deltas = {
        "graphs_eliminated": graphs_eliminated,
        "graphs_eliminated_pct": graphs_eliminated_pct,
        "ttft_p50_delta_pct": _pct_delta(float(chosen_metrics.ttft_ms["p50"]), float(baseline.ttft_ms["p50"])),
        "ttft_p95_delta_pct": _pct_delta(float(chosen_metrics.ttft_ms["p95"]), float(baseline.ttft_ms["p95"])),
        "ttft_p99_delta_pct": _pct_delta(float(chosen_metrics.ttft_ms["p99"]), float(baseline.ttft_ms["p99"])),
        "tpot_p50_delta_pct": _pct_delta(float(chosen_metrics.tpot_ms["p50"]), float(baseline.tpot_ms["p50"])),
        "tpot_p95_delta_pct": _pct_delta(float(chosen_metrics.tpot_ms["p95"]), float(baseline.tpot_ms["p95"])),
        "tpot_p99_delta_pct": _pct_delta(float(chosen_metrics.tpot_ms["p99"]), float(baseline.tpot_ms["p99"])),
        "max_queue_depth_delta": chosen_metrics.max_queue_depth - baseline.max_queue_depth,
        "unfinished_delta": chosen_metrics.unfinished - baseline.unfinished,
    }

    mem_model = MemoryModel() if memory_model is None else memory_model
    memory_report = mem_model.estimate_reclamation(
        stock_spec,
        chosen_spec,
        graphs_eliminated=graphs_eliminated,
    )

    return {
        "schema": "flare-ladder-advisor/v1",
        "timing_source": "measured" if measured_catalog is not None else f"synthetic:{timing_model}",
        "replay_mode": baseline.mode,
        "profile": classify_profile(chosen_spec.max_concurrency),
        "guardrail_passed": guardrail_passed,
        "guardrail_promotions": promotions,
        "trace_summary": stats,
        "stock": {
            "ladder": stock_spec.to_dict(),
            "export_flags": stock_spec.export_flags(),
            "graph_breakdown": stock_breakdown,
            **({"packed_coverage": stock_coverage} if stock_coverage is not None else {}),
            "simulation": baseline.to_dict(),
        },
        "recommended": {
            "ladder": chosen_spec.to_dict(),
            "export_flags": chosen_spec.export_flags(),
            "graph_breakdown": rec_breakdown,
            **({"packed_coverage": chosen_coverage} if chosen_coverage is not None else {}),
            "simulation": chosen_metrics.to_dict(),
        },
        "deltas": deltas,
        "memory": memory_report,
        "evaluations": evaluations,
    }


def format_report(report: dict[str, Any]) -> str:
    """Render a human-readable summary of a ``recommend_ladder`` report."""
    trace = report["trace_summary"]
    stock = report["stock"]
    rec = report["recommended"]
    deltas = report["deltas"]
    mem = report["memory"]
    b_sim = stock["simulation"]
    r_sim = rec["simulation"]

    sc = b_sim["sim_concurrency"]
    db = b_sim["active_decode_batch"]
    pc = b_sim["executed_prefill_chunk"]

    lines = [
        f"Workload Ladder Recommendation ({report['schema']})",
        f"  Profile: {report['profile']} | Replay mode: {report['replay_mode']} | Timing: {report['timing_source']}",
        (
            f"  Trace: {trace['request_count']} requests ({trace['distinct_groups']} groups), "
            f"prefix reuse {trace['prefix_reuse_ratio'] * 100:.1f}%, "
            f"computed prefill p50/p95/p99={trace['computed_prompt_tokens']['p50']}/"
            f"{trace['computed_prompt_tokens']['p95']}/{trace['computed_prompt_tokens']['p99']}"
        ),
        (
            f"  Observed demand: active concurrency p50/p95/p99/max={sc['p50']}/{sc['p95']}/{sc['p99']}/{sc['max']}, "
            f"decode batch p50/p95/p99/max={db['p50']}/{db['p95']}/{db['p99']}/{db['max']}, "
            f"prefill chunk p50/p95/p99/max={pc['p50']}/{pc['p95']}/{pc['p99']}/{pc['max']}"
        ),
        "",
        "Graph Ladder:",
        (
            f"  Stock:       max_concurrency={stock['ladder']['max_concurrency']} "
            f"decode={stock['ladder']['decode_batches']} "
            f"prefill_chunk={stock['ladder']['prefill_chunk']} "
            f"token_capacity={stock['ladder']['token_capacity']}"
            + (f" graph_budget={stock['ladder']['graph_budget']}" if stock["ladder"]["graph_budget"] is not None else "")
        ),
        (
            f"  Recommended: max_concurrency={rec['ladder']['max_concurrency']} "
            f"decode={rec['ladder']['decode_batches']} "
            f"prefill_chunk={rec['ladder']['prefill_chunk']} "
            f"token_capacity={rec['ladder']['token_capacity']}"
            + (f" graph_budget={rec['ladder']['graph_budget']}" if rec["ladder"]["graph_budget"] is not None else "")
        ),
        f"  Export flags: {' '.join(rec['export_flags'])}",
        "",
        "Impact (Simulated):",
        (
            f"  Captured graphs: {stock['graph_breakdown']['total']} -> {rec['graph_breakdown']['total']} "
            f"({-deltas['graphs_eliminated']:+d}, {-deltas['graphs_eliminated_pct']:+.1f}%) | "
            f"sim distinct graphs used: {b_sim['distinct_graphs_used']}/{b_sim['catalog_graphs']}"
        ),
        (
            f"  TTFT p50/p95/p99 (ms): "
            f"{b_sim['ttft_ms']['p50']:.1f}/{b_sim['ttft_ms']['p95']:.1f}/{b_sim['ttft_ms']['p99']:.1f} -> "
            f"{r_sim['ttft_ms']['p50']:.1f}/{r_sim['ttft_ms']['p95']:.1f}/{r_sim['ttft_ms']['p99']:.1f} "
            f"(delta {deltas['ttft_p50_delta_pct']:+.2f}%/{deltas['ttft_p95_delta_pct']:+.2f}%/{deltas['ttft_p99_delta_pct']:+.2f}%)"
        ),
        (
            f"  TPOT p50/p95/p99 (ms): "
            f"{b_sim['tpot_ms']['p50']:.2f}/{b_sim['tpot_ms']['p95']:.2f}/{b_sim['tpot_ms']['p99']:.2f} -> "
            f"{r_sim['tpot_ms']['p50']:.2f}/{r_sim['tpot_ms']['p95']:.2f}/{r_sim['tpot_ms']['p99']:.2f} "
            f"(delta {deltas['tpot_p50_delta_pct']:+.2f}%/{deltas['tpot_p95_delta_pct']:+.2f}%/{deltas['tpot_p99_delta_pct']:+.2f}%)"
        ),
        (
            f"  Queue clipping: max_queue_depth {b_sim['max_queue_depth']} -> {r_sim['max_queue_depth']} | "
            f"guardrail={'PASS' if report['guardrail_passed'] else 'FALLBACK'} "
            f"(promotions={report['guardrail_promotions']})"
        ),
        (
            f"  VRAM estimate: planner live/headroom {mem['reclaimed_planner_gib']:+.3f} GiB + "
            f"graph capture est {mem['est_graph_capture_gib']:+.3f} GiB = "
            f"{mem['est_total_with_graphs_gib']:+.3f} GiB"
        ),
    ]
    for label, section in (("Stock", stock), ("Recommended", rec)):
        coverage = section.get("packed_coverage")
        if coverage is not None:
            lines.append(
                f"  {label} packed verification | modeled buckets={coverage['modeled_buckets']} "
                f"| skipped below width 2={coverage['skipped_shapes']} "
                f"| extra shapes={coverage['combined_shapes']} in {coverage['combined_buckets']} shared buckets"
            )
    if "reclaimed_kv_pages" in mem:
        kv_line = (
            f"  KV headroom: {mem['reclaimed_kv_pages']:+d} pages "
            f"({mem['reclaimed_kv_tokens']:+,d} tokens)"
        )
        if "stock_kv_pages" in mem:
            pct_str = f"{mem['reclaimed_kv_pages_pct']:+.1f}%" if mem["reclaimed_kv_pages_pct"] is not None else "n/a"
            kv_line += (
                f" | total pages {mem['stock_kv_pages']} -> {mem['recommended_kv_pages']} "
                f"({pct_str}) | "
                f"fits {'Y' if mem['stock_fits'] else 'N'} -> {'Y' if mem['recommended_fits'] else 'N'} | "
                f"guaranteed/req {mem['stock_guaranteed_tokens_per_req']:,} -> "
                f"{mem['recommended_guaranteed_tokens_per_req']:,}"
            )
        lines.append(kv_line)
    if report["timing_source"].startswith("synthetic:"):
        lines.append(
            "  Note: latencies use synthetic timings; pass --catalog with measured timings for hardware-exact replay."
        )
    return "\n".join(lines)


def _parse_acceptance_arg(raw: str | None) -> tuple[float, ...]:
    if raw is None:
        return DEFAULT_SPECULATIVE_ACCEPTANCE
    parts = [float(piece.strip()) for piece in raw.split(",") if piece.strip()]
    if not parts:
        raise ValueError("acceptance list must not be empty")
    return tuple(parts)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay a prompt-free workload trace and recommend a trimmed CUDA-graph ladder."
    )
    parser.add_argument("--requests", type=Path, required=True, help="JSONL or JSON request trace path")
    parser.add_argument("--catalog", type=Path, help="optional measured JSON array of Graph timings (ms)")
    parser.add_argument(
        "--timing-model",
        choices=("blackwell", "gb10", "synthetic"),
        default="blackwell",
        help="synthetic timing model when --catalog is omitted",
    )
    parser.add_argument(
        "--replay-mode",
        choices=("auto", "open", "closed"),
        default="auto",
        help="open-loop arrival replay, closed-loop per-session replay, or auto-detect",
    )
    parser.add_argument("--decode-value", type=float, default=4.0, help="value per emitted token")
    parser.add_argument("--seed", type=int, default=42, help="deterministic PRNG seed")
    parser.add_argument("--acceptance", help="comma-separated speculative acceptance probabilities")

    parser.add_argument("--stock-max-concurrency", type=int, default=32)
    parser.add_argument("--stock-prefill-chunk", type=int, default=4096)
    parser.add_argument("--draft-tokens", type=int, default=7)
    parser.add_argument("--stock-token-capacity", type=int, default=128)
    parser.add_argument("--packed-verification", action="store_true")
    parser.add_argument("--stock-graph-budget", type=int)
    parser.add_argument("--mixed-prefill", action="store_true")
    parser.add_argument("--prompt-logprobs", action="store_true")
    parser.add_argument("--include-no-mtp", action="store_true")
    parser.add_argument("--vision-graphs", type=int, default=0)
    parser.add_argument("--terminal-prefill-graphs", type=int, default=0)

    parser.add_argument("--min-concurrency", type=int, default=4)
    parser.add_argument("--min-prefill-chunk", type=int, default=4096)
    parser.add_argument("--headroom-multiplier", type=float, default=1.0)
    parser.add_argument("--max-ttft-regression-pct", type=float, default=2.0)
    parser.add_argument("--max-tpot-regression-pct", type=float, default=2.0)
    parser.add_argument("--no-widen", action="store_true", help="do not recommend concurrency above stock")

    parser.add_argument("--state-row-mib", type=float, default=0.0, help="per-live-row state bytes in MiB")
    parser.add_argument("--kv-page-kib", type=float, default=0.0, help="bytes per KV page in KiB")
    parser.add_argument("--page-tokens", type=int, default=128, help="tokens per KV page")
    parser.add_argument("--verification-rows", type=int, help="speculative live rows per slot override")
    parser.add_argument("--free-vram-gib", type=float, help="optional per-rank free VRAM in GiB")
    parser.add_argument("--fixed-base-gib", type=float, default=0.0, help="weights + graph + headroom + reserve in GiB")

    parser.add_argument("--json", action="store_true", dest="as_json", help="emit structured JSON report")
    parser.add_argument("--output", type=Path, help="optional path to write the JSON report")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    default_acc = _parse_acceptance_arg(args.acceptance)
    records = load_trace(args.requests, default_acceptance=default_acc)
    measured = (
        tuple(Graph(**row) for row in json.loads(args.catalog.read_text(encoding="utf-8")))
        if args.catalog is not None
        else None
    )

    stock = LadderSpec(
        max_concurrency=args.stock_max_concurrency,
        prefill_chunk=args.stock_prefill_chunk,
        draft_tokens=args.draft_tokens,
        token_capacity=args.stock_token_capacity if args.draft_tokens > 0 else None,
        packed_verification=args.packed_verification,
        graph_budget=args.stock_graph_budget if args.packed_verification else None,
        mixed_prefill=args.mixed_prefill,
        prompt_logprobs=args.prompt_logprobs,
        mtp_only=not args.include_no_mtp,
        vision_graphs=args.vision_graphs,
        terminal_prefill_graphs=args.terminal_prefill_graphs,
    )

    memory_model = MemoryModel(
        state_row_bytes=round(args.state_row_mib * MIB),
        page_bytes=round(args.kv_page_kib * KIB),
        page_tokens=args.page_tokens,
        verification_rows=args.verification_rows,
        free_vram_bytes=round(args.free_vram_gib * GIB) if args.free_vram_gib is not None else None,
        fixed_base_bytes=round(args.fixed_base_gib * GIB),
    )

    try:
        report = recommend_ladder(
            records,
            stock=stock,
            measured_catalog=measured,
            timing_model=args.timing_model,
            replay_mode=args.replay_mode,
            decode_value=args.decode_value,
            seed=args.seed,
            min_concurrency=args.min_concurrency,
            min_prefill_chunk=args.min_prefill_chunk,
            headroom_multiplier=args.headroom_multiplier,
            max_ttft_regression_pct=args.max_ttft_regression_pct,
            max_tpot_regression_pct=args.max_tpot_regression_pct,
            allow_widen=not args.no_widen,
            memory_model=memory_model,
        )
    except ValueError as error:
        parser.error(str(error))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
