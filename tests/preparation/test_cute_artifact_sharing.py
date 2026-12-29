# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Cross-host CuTe ``.o`` streaming during sharded tuning and selection sync."""

from __future__ import annotations

import hashlib
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace


def _key(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def _elf_bytes(tag: bytes) -> bytes:
    return b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 8 + tag


def test_plan_cute_artifact_transfers_dedups_writers_chunks_and_isolates_compat():
    from ignition.preparation.collectives import _plan_cute_artifact_transfers

    k0, k1, k2 = sorted((_key("a"), _key("b"), _key("c")))
    # 4 ranks across 2 hosts (host-a: 0,1; host-b: 2,3) plus incompatible ranks 4, 5.
    reports = [
        ("compat-gb10", "/cache/a", {k0: 600, k2: 700}, (k1,)),
        ("compat-gb10", "/cache/a", {k0: 600, k2: 700}, (k1,)),
        ("compat-gb10", "/cache/b", {k1: 500}, (k0, k2)),
        ("compat-gb10", "/cache/b", {k1: 500}, (k0, k2)),
        ("compat-sm120", "/cache/c", {}, (k0, k1, k2)),
        (None, "", {}, (k0, k1, k2)),
    ]
    hosts = ("host-a", "host-a", "host-b", "host-b", "host-c", "host-d")

    plan = _plan_cute_artifact_transfers(reports, hosts, (k0, k1, k2), max_chunk_bytes=1000)
    # Sender 0 has k0 (600B) and k2 (700B) -> split into 2 chunks under 1000B limit;
    # only rank 2 writes on host-b (deduplicating rank 3).
    # Sender 2 has k1 (500B) -> 1 chunk; only rank 0 writes on host-a.
    # Ranks 4 and 5 receive nothing because their compatibility digests do not match.
    assert plan == (
        (0, ((k0, frozenset({2})),)),
        (0, ((k2, frozenset({2})),)),
        (2, ((k1, frozenset({0})),)),
    )


def _worker_share_cute(
    rank,
    world,
    store,
    hosts,
    cache_root,
    compat_value,
    keys,
    max_chunk_bytes,
    corrupt_key,
    outcome,
):
    import torch.distributed as dist
    from b12x.preparation import artifacts
    from ignition.preparation.collectives import CollectivePreparation

    os.environ["B12X_COMPILE_CACHE_DIR"] = str(cache_root)
    try:
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        coord = object.__new__(CollectivePreparation)
        coord.group = dist.group.WORLD
        coord.ranks = tuple(range(world))
        coord.control_groups = {coord.ranks: dist.group.WORLD}
        coord.hosts = tuple(hosts)
        artifacts.cute_artifact_compatibility_key = lambda _device=None: compat_value
        if corrupt_key is not None and rank == 0:
            orig_read = artifacts.CuTeArtifactCache.read

            def tampered_read(self, key):
                if key == corrupt_key:
                    return b"corrupt-non-elf-bytes-0123456789"
                return orig_read(self, key)

            artifacts.CuTeArtifactCache.read = tampered_read

        published = coord._share_cute_artifacts(
            coord.ranks, keys, max_chunk_bytes=max_chunk_bytes
        )
        cache = artifacts.CuTeArtifactCache(Path(cache_root))
        found = {key: cache.read(key) for key in keys}
        outcome.put((rank, published, found))
        dist.destroy_process_group()
    except Exception as error:  # noqa: BLE001
        outcome.put((rank, "ERROR", repr(error)))


def test_cross_host_cute_streaming_exchanges_winners_and_respects_chunking(tmp_path):
    from b12x.preparation.artifacts import CuTeArtifactCache

    k0, k1, k2 = sorted((_key("winner-0"), _key("winner-1"), _key("winner-2")))
    d0, d1, d2 = _elf_bytes(b"o-zero" * 20), _elf_bytes(b"o-one" * 20), _elf_bytes(b"o-two" * 20)
    roots = [tmp_path / "host0", tmp_path / "host1"]
    for root in roots:
        root.mkdir()
    CuTeArtifactCache(roots[0]).publish_bytes(k0, d0)
    CuTeArtifactCache(roots[0]).publish_bytes(k2, d2)
    CuTeArtifactCache(roots[1]).publish_bytes(k1, d1)

    ctx = multiprocessing.get_context("spawn")
    outcome = ctx.Queue()
    procs = [
        ctx.Process(
            target=_worker_share_cute,
            args=(
                rank,
                2,
                tmp_path / "store",
                ("host-a", "host-b"),
                roots[rank],
                "compat-sm121",
                (k0, k1, k2),
                len(d0) + 10,  # Forces k0 and k2 into 2 separate broadcast chunks.
                None,
                outcome,
            ),
        )
        for rank in range(2)
    ]
    for proc in procs:
        proc.start()
    results = {rank: (pub, found) for rank, pub, found in (outcome.get(timeout=60) for _ in procs)}
    for proc in procs:
        proc.join(timeout=60)
        assert proc.exitcode == 0

    expected = {k0: d0, k1: d1, k2: d2}
    assert results[0] == (1, expected)
    assert results[1] == (2, expected)


def test_cross_host_cute_streaming_fails_closed_on_compat_mismatch_and_corruption(tmp_path):
    from b12x.preparation.artifacts import CuTeArtifactCache

    k_good, k_bad = sorted((_key("good"), _key("bad")))
    d_good, d_bad = _elf_bytes(b"good-elf"), _elf_bytes(b"bad-elf")
    roots = [tmp_path / "h0", tmp_path / "h1", tmp_path / "h2"]
    for root in roots:
        root.mkdir()
    CuTeArtifactCache(roots[0]).publish_bytes(k_good, d_good)
    CuTeArtifactCache(roots[0]).publish_bytes(k_bad, d_bad)

    ctx = multiprocessing.get_context("spawn")
    outcome = ctx.Queue()
    compats = ("compat-a", "compat-a", "compat-b")
    procs = [
        ctx.Process(
            target=_worker_share_cute,
            args=(
                rank,
                3,
                tmp_path / "store_mismatch",
                ("host-0", "host-1", "host-2"),
                roots[rank],
                compats[rank],
                (k_good, k_bad),
                1024 * 1024,
                k_bad,
                outcome,
            ),
        )
        for rank in range(3)
    ]
    for proc in procs:
        proc.start()
    results = {rank: (pub, found) for rank, pub, found in (outcome.get(timeout=60) for _ in procs)}
    for proc in procs:
        proc.join(timeout=60)
        assert proc.exitcode == 0

    # Rank 1 (matching compat) accepts k_good and rejects corrupt k_bad.
    assert results[1] == (1, {k_good: d_good, k_bad: None})
    # Rank 2 (mismatched compat) receives nothing.
    assert results[2] == (0, {k_good: None, k_bad: None})


def test_multi_gpu_per_host_deduplicates_writes_and_makes_objects_visible(tmp_path):
    from b12x.preparation.artifacts import CuTeArtifactCache

    k0, k1 = sorted((_key("mgpu-0"), _key("mgpu-1")))
    d0, d1 = _elf_bytes(b"host-a-bin"), _elf_bytes(b"host-b-bin")
    host_a = tmp_path / "host_a_shared"
    host_b = tmp_path / "host_b_shared"
    host_a.mkdir()
    host_b.mkdir()
    CuTeArtifactCache(host_a).publish_bytes(k0, d0)
    CuTeArtifactCache(host_b).publish_bytes(k1, d1)

    ctx = multiprocessing.get_context("spawn")
    outcome = ctx.Queue()
    roots = (host_a, host_a, host_b, host_b)
    hosts = ("host-a", "host-a", "host-b", "host-b")
    procs = [
        ctx.Process(
            target=_worker_share_cute,
            args=(
                rank,
                4,
                tmp_path / "store_mgpu",
                hosts,
                roots[rank],
                "compat-shared",
                (k0, k1),
                1024 * 1024,
                None,
                outcome,
            ),
        )
        for rank in range(4)
    ]
    for proc in procs:
        proc.start()
    results = {rank: (pub, found) for rank, pub, found in (outcome.get(timeout=60) for _ in procs)}
    for proc in procs:
        proc.join(timeout=60)
        assert proc.exitcode == 0

    expected = {k0: d0, k1: d1}
    # Ranks 0 and 2 are the sole writers for host-a and host-b; ranks 1 and 3 publish 0
    # yet observe both objects immediately after the visibility barrier.
    assert results[0] == (1, expected)
    assert results[1] == (0, expected)
    assert results[2] == (1, expected)
    assert results[3] == (0, expected)


def test_same_host_skips_gloo_calls_completely(monkeypatch):
    import sys
    import torch.distributed as dist
    from ignition.preparation.collectives import CollectivePreparation

    coord = object.__new__(CollectivePreparation)
    coord.ranks = (0, 1)
    coord.control_groups = {(0, 1): object()}
    coord.hosts = ("same-host", "same-host")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("same-host artifact sharing must not invoke Gloo")

    monkeypatch.setattr(dist, "all_gather_object", forbidden)
    monkeypatch.setattr(dist, "broadcast_object_list", forbidden)
    monkeypatch.setitem(sys.modules, "b12x.preparation.artifacts", None)
    assert coord._share_cute_artifacts((0, 1), (_key("unused"),)) == 0
    assert coord._share_cute_artifacts_from((0, 1), (_key("unused"),)) == 0


def _worker_asymmetric_tp2(rank, store, cache_root, win_key, outcome):
    import torch
    import torch.distributed as dist
    from b12x.preparation import artifacts
    from b12x.preparation.types import CollectiveTuningRequirement, FrozenMapping, TuningRequirement
    from ignition.preparation.collectives import CollectivePreparation

    os.environ["B12X_COMPILE_CACHE_DIR"] = str(cache_root)
    try:
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=2)
        coord = object.__new__(CollectivePreparation)
        coord.group = dist.group.WORLD
        coord.ranks = (0, 1)
        coord.control_groups = {(0, 1): dist.group.WORLD}
        coord.hosts = ("host-0", "host-1")
        coord.operation_ranks = {}
        coord._progress_packet = torch.zeros(2048, dtype=torch.uint8, device="cpu")
        coord._progress_received = list(torch.empty((2, 2048), dtype=torch.uint8, device="cpu").unbind())
        coord._subgroup_packets = {}
        artifacts.cute_artifact_compatibility_key = lambda _device=None: "compat-tp2"

        unready_coll = CollectiveTuningRequirement("coll.op", (0, 1), "catalog", FrozenMapping({"r": rank}))
        win_req = TuningRequirement(
            key="race-0",
            ranks=(0, 1),
            assignment=FrozenMapping({"x": 1}),
            latency_us=4.0,
            candidate_index=0,
            cute_programs=(win_key,),
        )
        lose_req = TuningRequirement(
            key="race-0",
            ranks=(0, 1),
            assignment=FrozenMapping({"x": 2}),
            latency_us=8.0,
            candidate_index=1,
            cute_programs=(_key("tp2-lose"),),
        )

        class _AsymJob:
            def __init__(self):
                self.got_tuning = False

            def advance(self, **kwargs):
                if kwargs.get("tuning") is not None:
                    self.got_tuning = True
                    return SimpleNamespace(
                        done=True, ready_collectives=(), ready_cache=None,
                        ready_tuning=(), ready_collective_tuning=None,
                    )
                # Rank 0 carries an unready op 5 alongside ready op 4; rank 1 carries only op 4.
                return SimpleNamespace(
                    done=False,
                    ready_collectives=(),
                    ready_cache=None,
                    ready_tuning=(win_req if rank == 0 else lose_req,),
                    ready_collective_tuning=unready_coll if rank == 0 else None,
                )

            def result(self):
                return self.got_tuning

            def close(self):
                pass

        session = SimpleNamespace(device=SimpleNamespace(ordinal=0), begin=lambda *a, **kw: _AsymJob())
        result = coord.prepare(session, ())
        data = artifacts.CuTeArtifactCache(Path(cache_root)).read(win_key)
        outcome.put((rank, result, data))
        dist.destroy_process_group()
    except Exception as error:  # noqa: BLE001
        outcome.put((rank, "ERROR", repr(error)))


def test_prepare_asymmetric_tp2_falls_through_unready_collective_to_share_cute_artifacts(tmp_path):
    from b12x.preparation.artifacts import CuTeArtifactCache

    win_key = _key("tp2-asym-win")
    win_bytes = _elf_bytes(b"tp2-asym-payload")
    roots = [tmp_path / "r0", tmp_path / "r1"]
    for root in roots:
        root.mkdir()
    CuTeArtifactCache(roots[0]).publish_bytes(win_key, win_bytes)

    ctx = multiprocessing.get_context("spawn")
    outcome = ctx.Queue()
    procs = [
        ctx.Process(
            target=_worker_asymmetric_tp2,
            args=(rank, tmp_path / "store_asym_tp2", roots[rank], win_key, outcome),
        )
        for rank in range(2)
    ]
    for proc in procs:
        proc.start()
    results = {rank: (res, data) for rank, res, data in (outcome.get(timeout=60) for _ in procs)}
    for proc in procs:
        proc.join(timeout=60)
        assert proc.exitcode == 0

    assert results == {0: (True, win_bytes), 1: (True, win_bytes)}


def _worker_hybrid_tp4_dcp(rank, store, cache_root, win_key, outcome):
    import torch
    import torch.distributed as dist
    from b12x.preparation import artifacts
    from b12x.preparation.types import CollectiveTuningRequirement, FrozenMapping, TuningRequirement
    from ignition.preparation.collectives import CollectivePreparation

    os.environ["B12X_COMPILE_CACHE_DIR"] = str(cache_root)
    try:
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=4)
        sub01 = dist.new_group(ranks=[0, 1], backend="gloo")
        coord = object.__new__(CollectivePreparation)
        coord.group = dist.group.WORLD
        coord.ranks = (0, 1, 2, 3)
        coord.control_groups = {(0, 1, 2, 3): dist.group.WORLD}
        if rank in (0, 1):
            coord.control_groups[(0, 1)] = sub01
        coord.hosts = ("host-0", "host-1", "host-2", "host-3")
        coord.operation_ranks = {}
        coord._progress_packet = torch.zeros(2048, dtype=torch.uint8, device="cpu")
        coord._progress_received = list(torch.empty((4, 2048), dtype=torch.uint8, device="cpu").unbind())
        coord._subgroup_packets = {}
        artifacts.cute_artifact_compatibility_key = lambda _device=None: "compat-tp4"

        sub_coll = CollectiveTuningRequirement(
            "dcp.sub", (0, 1), "catalog", FrozenMapping({"rank": rank})
        )
        local_req = TuningRequirement(
            key="race-tp4",
            ranks=(0, 1, 2, 3),
            assignment=FrozenMapping({"x": rank + 1}),
            latency_us=float(rank + 1),
            candidate_index=rank,
            cute_programs=(win_key if rank == 0 else _key(f"tp4-lose-{rank}"),),
        )

        class _HybridJob:
            def __init__(self):
                self.events = []
                self.sub_done = rank not in (0, 1)

            def advance(self, **kwargs):
                if kwargs.get("collective_tuning") is not None:
                    self.events.append("collective_tuning")
                    self.sub_done = True
                if kwargs.get("tuning") is not None:
                    self.events.append("tuning")
                    return SimpleNamespace(
                        done=True, ready_collectives=(), ready_cache=None,
                        ready_tuning=(), ready_collective_tuning=None,
                    )
                return SimpleNamespace(
                    done=False,
                    ready_collectives=(),
                    ready_cache=None,
                    ready_tuning=(local_req,),
                    ready_collective_tuning=None if self.sub_done else sub_coll,
                )

            def result(self):
                return tuple(self.events)

            def close(self):
                pass

        session = SimpleNamespace(device=SimpleNamespace(ordinal=0), begin=lambda *a, **kw: _HybridJob())
        events = coord.prepare(session, ())
        data = artifacts.CuTeArtifactCache(Path(cache_root)).read(win_key)
        outcome.put((rank, events, data))
        dist.destroy_process_group()
    except Exception as error:  # noqa: BLE001
        outcome.put((rank, "ERROR", repr(error)))


def test_prepare_hybrid_tp4_dcp_subgroup_agrees_before_entering_cute_artifact_exchange(tmp_path):
    from b12x.preparation.artifacts import CuTeArtifactCache

    win_key = _key("tp4-dcp-win")
    win_bytes = _elf_bytes(b"tp4-dcp-payload")
    roots = [tmp_path / f"r{rank}" for rank in range(4)]
    for root in roots:
        root.mkdir()
    CuTeArtifactCache(roots[0]).publish_bytes(win_key, win_bytes)

    ctx = multiprocessing.get_context("spawn")
    outcome = ctx.Queue()
    procs = [
        ctx.Process(
            target=_worker_hybrid_tp4_dcp,
            args=(rank, tmp_path / "store_hybrid_tp4", roots[rank], win_key, outcome),
        )
        for rank in range(4)
    ]
    for proc in procs:
        proc.start()
    results = {rank: (events, data) for rank, events, data in (outcome.get(timeout=60) for _ in procs)}
    for proc in procs:
        proc.join(timeout=60)
        assert proc.exitcode == 0

    assert results == {
        0: (("collective_tuning", "tuning"), win_bytes),
        1: (("collective_tuning", "tuning"), win_bytes),
        2: (("tuning",), win_bytes),
        3: (("tuning",), win_bytes),
    }


def test_prepare_and_share_selections_invoke_cute_artifact_sharing(monkeypatch):
    import torch.distributed as dist
    from b12x.preparation.types import FrozenMapping, TuningCacheRequirement, TuningRequirement
    from ignition.preparation.collectives import CollectivePreparation

    k_win = _key("win-cute")
    k_cache = _key("cache-cute")
    shared_calls = []

    coord = object.__new__(CollectivePreparation)
    coord.group = object()
    coord.ranks = (0, 1)
    coord.control_groups = {(0, 1): coord.group}
    coord.hosts = ("host-0", "host-1")
    coord.operation_ranks = {}
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(
        coord,
        "_share_cute_artifacts",
        lambda ranks, keys, *, device=None: shared_calls.append((tuple(ranks), tuple(keys), device)) or 0,
    )

    # 1. share_selections extracts cute keys from rank 0's cached records.
    fake_cache = SimpleNamespace(
        records={"choice-0": {"programs": [["cute", k_cache], ["triton", _key("triton")]]}},
        set_agreed_records=lambda _r: None,
    )
    monkeypatch.setattr(dist, "broadcast_object_list", lambda _lst, src, group: None)
    coord.share_selections(fake_cache)
    assert shared_calls == [((0, 1), (k_cache,), None)]
    shared_calls.clear()

    # 2. prepare() operation == 3 (cache sync) and operation == 4 (winner consolidation).
    cache_req = TuningCacheRequirement(
        ranks=(0, 1),
        identity=FrozenMapping({"schema_version": 23}),
        records=FrozenMapping(fake_cache.records),
    )
    win_req = TuningRequirement(
        key="race-0",
        ranks=(0, 1),
        assignment=FrozenMapping({"x": 1}),
        latency_us=5.0,
        candidate_index=0,
        cute_programs=(k_win,),
    )
    lose_req = TuningRequirement(
        key="race-0",
        ranks=(0, 1),
        assignment=FrozenMapping({"x": 2}),
        latency_us=9.0,
        candidate_index=1,
        cute_programs=(_key("lose-cute"),),
    )

    step = {"i": 0}

    class FakeJob:
        def advance(self, **_kwargs):
            step["i"] += 1
            if step["i"] == 1:
                return SimpleNamespace(
                    done=False, ready_collectives=(), ready_cache=cache_req,
                    ready_tuning=(), ready_collective_tuning=None,
                )
            if step["i"] == 2:
                return SimpleNamespace(
                    done=False, ready_collectives=(), ready_cache=None,
                    ready_tuning=(win_req,), ready_collective_tuning=None,
                )
            return SimpleNamespace(
                done=True, ready_collectives=(), ready_cache=None,
                ready_tuning=(), ready_collective_tuning=None,
            )

        def result(self):
            return "ok"

    peer_states = iter([
        (False, (), None, cache_req, (), None),
        (False, (), None, None, (lose_req,), None),
        (True, (), None, None, (), None),
    ])
    coord._exchange_progress = lambda local: [local, next(peer_states)]
    fake_device = SimpleNamespace(ordinal=0)
    session = SimpleNamespace(device=fake_device, begin=lambda *a, **kw: FakeJob())
    assert coord.prepare(session, ()) == "ok"
    assert shared_calls == [
        ((0, 1), (k_cache,), fake_device),
        ((0, 1), (k_win,), fake_device),
    ]
