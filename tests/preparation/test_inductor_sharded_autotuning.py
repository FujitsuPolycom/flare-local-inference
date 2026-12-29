# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for rank-sharded Triton autotuning in InductorSelections."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from threading import Barrier
from types import SimpleNamespace

import torch

from ignition.preparation import inductor_tuning
from ignition.preparation.inductor_tuning import (
    InductorSelections,
    _assign_sharded_owners,
    _tuner_candidate_weight,
)


@dataclass
class _FakeConfig:
    block_m: int


class _FakeKernel:
    def __init__(self, cubin_raw: bytes, name: str):
        self.cubin_raw = cubin_raw
        self.cubin_path = None
        self.name = name
        self.hash = name


class _FakeLauncher:
    def __init__(self, config: _FakeConfig, cubin_raw: bytes, *, n_spills=0, shared=0, n_regs=32):
        self.config = config
        self.cubin_raw = cubin_raw
        self.n_spills = n_spills
        self.shared = shared
        self.n_regs = n_regs


class _FakeCompileResult:
    def __init__(self, config: _FakeConfig, cubin_raw: bytes, name: str):
        self.config = config
        self.kernel = _FakeKernel(cubin_raw, name)


class _FakeAutotuner:
    def __init__(self, kernel_name: str, configs: list[_FakeConfig], *, winner_index: int = 0,
                 combo: bool = False, coordesc: bool = False,
                 launcher_meta: list[tuple[int, int, int]] | None = None):
        self.inductor_meta = {
            "kernel_name": kernel_name,
            "combo_tuning_groups": ["g"] if combo else None,
            "coordinate_descent_tuning": coordesc,
        }
        self.configs = list(configs)
        self.compile_results = [
            _FakeCompileResult(cfg, f"{kernel_name}:{cfg.block_m}".encode(), kernel_name)
            for cfg in configs
        ]
        meta = launcher_meta or [(0, 0, 32) for _ in configs]
        self.launchers = [
            _FakeLauncher(
                res.config,
                res.kernel.cubin_raw,
                n_spills=m[0],
                shared=m[1],
                n_regs=m[2],
            )
            for res, m in zip(self.compile_results, meta, strict=True)
        ]
        if len(self.launchers) > 1:
            # Mirror real CachingAutotuner before run(): launchers populated by precompile().
            self._precompiled_launchers = list(self.launchers)
            self.launchers = []
        else:
            self._precompiled_launchers = list(self.launchers)
        self._winner_index = winner_index
        self.bench_calls = 0
        self.combo_calls = 0
        self.coordesc_calls = 0
        self.save_cache_calls = 0
        self.run_calls = 0

    def precompile(self):
        self.launchers = list(self._precompiled_launchers)

    def bench(self, launcher, *args, **kwargs):
        self.bench_calls += 1
        return 1.0 if launcher is self._precompiled_launchers[self._winner_index] else 10.0

    def autotune_to_one_config(self, *args, **kwargs):
        timings = {launcher: self.bench(launcher, *args, **kwargs) for launcher in self.launchers}
        self.launchers = [min(timings, key=timings.get)]
        self.save_cache_calls += 1

    def _combo_sequential_autotune(self, best, *args, **kwargs):
        self.combo_calls += 1
        self.bench(best, *args, **kwargs)
        best.config.found_by_combo_autotune = True
        return best

    def coordinate_descent_tuning(self, best, *args, **kwargs):
        self.coordesc_calls += 1
        self.bench(best, *args, **kwargs)
        best.config.found_by_coordesc = True
        return best

    def _precompile_config(self, *args, **kwargs):
        return self.compile_results[0]

    def _prune_compile_results_to_launcher(self, launcher):
        self.compile_results = [
            res for res in self.compile_results if res.config == launcher.config
        ]

    def run(self):
        self.run_calls += 1
        if len(self.launchers) != 1:
            if len(self.launchers) == 0:
                self.precompile()
            if len(self.launchers) > 1:
                self.autotune_to_one_config()
        if self.inductor_meta.get("combo_tuning_groups") and not getattr(
            self.launchers[0].config, "found_by_combo_autotune", False
        ):
            self.launchers = [self._combo_sequential_autotune(self.launchers[0])]
        if self.inductor_meta.get("coordinate_descent_tuning") and not getattr(
            self.launchers[0].config, "found_by_coordesc", False
        ):
            self.launchers = [self.coordinate_descent_tuning(self.launchers[0])]
        assert len(self.launchers) == 1
        return self.launchers[0]


class _InProcessGroup:
    """Thread-synchronized multi-rank collective harness for CPU InductorSelections tests."""

    def __init__(self, world_size: int):
        self.world_size = world_size
        self.ranks = tuple(range(world_size))
        self._barrier = Barrier(world_size)
        self._gather_slots = [None] * world_size
        self._bcast_slot = [None]

    def gather(self, rank: int, value):
        self._gather_slots[rank] = value
        self._barrier.wait()
        snapshot = list(self._gather_slots)
        self._barrier.wait()
        return snapshot

    def broadcast(self, rank: int, src: int, message: list):
        if rank == src:
            self._bcast_slot[0] = message[0]
        self._barrier.wait()
        message[0] = self._bcast_slot[0]
        self._barrier.wait()


def _install_fake(tuner, encoded):
    import pickle

    result = pickle.loads(encoded)
    tuner.compile_results = [result]
    tuner.launchers = [_FakeLauncher(result.config, result.kernel.cubin_raw)]
    tuner.inductor_meta["combo_tuning_groups"] = None
    tuner.inductor_meta["coordinate_descent_tuning"] = False


def _selected_fake(tuner):
    assert len(tuner.launchers) == 1
    tuner._prune_compile_results_to_launcher(tuner.launchers[0])
    assert len(tuner.compile_results) == 1
    return tuner.compile_results[0]


def test_assign_sharded_owners_lpt_balances_unequal_candidate_weights():
    inventories = [
        ["s0", "s1", "small_a", "small_b", "heavy"],
        ["s0", "s1", "small_a", "small_b", "heavy"],
    ]
    weights = {"small_a": 4, "small_b": 4, "heavy": 8}
    owners, load = _assign_sharded_owners(
        inventories, {}, weights_by_rank=[weights, weights], owner_load={}
    )
    # Single-candidate kernels go to rank 0 and never increment load.
    assert owners["s0"] == 0 and owners["s1"] == 0
    # LPT places heavy (8) on rank 0 and both small kernels (4 + 4) on rank 1 -> exact 8/8 balance.
    assert owners["heavy"] == 0
    assert owners["small_a"] == 1 and owners["small_b"] == 1
    assert load == {0: 8, 1: 8}

    # Next forward with one new multi-candidate kernel keeps balanced ownership across forwards.
    owners2, load2 = _assign_sharded_owners(
        [["m4"], ["m4"]],
        known_winners={"small_a", "small_b", "heavy"},
        weights_by_rank=[{"m4": 6}, {"m4": 6}],
        owner_load={0: 6, 1: 0},
    )
    assert owners2["m4"] == 1
    assert load2 == {0: 6, 1: 6}


def test_assign_sharded_owners_handles_asymmetric_variants_and_mixed_frozen_ranks():
    inventories = [
        ["shared_a", "shared_b", "rank0_only"],
        ["shared_a", "shared_b", "rank1_only"],
        ["shared_a", "shared_b"],
    ]
    # Rank 0 is already frozen (empty weight map), ranks 1 and 2 are unfrozen.
    weights_by_rank = [
        {},
        {"shared_a": 4, "shared_b": 4, "rank1_only": 6},
        {"shared_a": 4, "shared_b": 4},
    ]
    owners, load = _assign_sharded_owners(
        inventories, {}, weights_by_rank=weights_by_rank, owner_load={}
    )
    assert owners["shared_a"] == 1
    assert owners["shared_b"] == 2
    assert owners["rank0_only"] == 0
    assert owners["rank1_only"] == 1
    assert load == {1: 4, 2: 4}


def test_tp2_warm_bounds_shards_autotuning_and_reconciles_canonical_winners(monkeypatch):
    group = _InProcessGroup(world_size=2)
    monkeypatch.setattr(inductor_tuning, "_selected", _selected_fake)
    monkeypatch.setattr(inductor_tuning, "_install", _install_fake)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _device: SimpleNamespace(synchronize=lambda: None)
    )

    import torch.distributed as dist

    def make_rank_selections(rank: int):
        coordinator = SimpleNamespace(ranks=group.ranks, group=group)
        sel = InductorSelections("cpu", coordinator=coordinator)
        sel._local_rank_index = lambda: rank
        sel._gather = lambda value: group.gather(rank, value)
        return sel

    import threading

    tls = threading.local()

    def fake_bcast(message, src, group):
        group.broadcast(tls.rank, src, message)

    monkeypatch.setattr(dist, "broadcast_object_list", fake_bcast)

    def worker(rank: int):
        tls.rank = rank
        sel = make_rank_selections(rank)
        # 6 multi-candidate kernels + 2 single-candidate kernels.
        # Deliberately put spilling/high-smem config at index 0 so non-owner
        # launcher selection proves it prefers lowest (n_spills, shared, n_regs),
        # while owner benchmark winner is index 2 (distinct from index 1!).
        tuners = {}
        bindings = {}
        for i in range(6):
            ident = f"multi_{i}"
            cfgs = [_FakeConfig(16), _FakeConfig(32), _FakeConfig(64)]
            tuner = _FakeAutotuner(
                ident,
                cfgs,
                winner_index=2,
                combo=(i == 0),
                coordesc=(i == 1),
                launcher_meta=[(2, 4096, 64), (0, 1024, 32), (0, 2048, 48)],
            )
            tuners[ident] = tuner
            bindings[f"k_{ident}"] = (ident, None, tuner)
            sel.instances.setdefault(ident, {})[id(tuner)] = tuner
        for i in range(2):
            ident = f"single_{i}"
            tuner = _FakeAutotuner(ident, [_FakeConfig(128)], winner_index=0)
            tuners[ident] = tuner
            bindings[f"k_{ident}"] = (ident, None, tuner)
            sel.instances.setdefault(ident, {})[id(tuner)] = tuner

        bound = SimpleNamespace(
            backend=SimpleNamespace(_tuning_frozen=False),
            owner=SimpleNamespace(compilation_variant="shared"),
        )
        sel.forwards[id(bound)] = (bound.backend, None, bindings)

        def run_fn():
            for ident in sorted(tuners):
                tuners[ident].run()

        modified = sel._warm_bounds(
            (bound,), run_fn, nullcontext, variant_tag="shared"
        )
        return sel, tuners, modified

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(worker, r) for r in range(2)]
        results = [future.result() for future in futures]

    sel0, tuners0, mod0 = results[0]
    sel1, tuners1, mod1 = results[1]
    assert len(mod0) == 1 and len(mod1) == 1

    # Rank 0 owns multi_0, multi_2, multi_4; Rank 1 owns multi_1, multi_3, multi_5.
    for i in range(6):
        ident = f"multi_{i}"
        owner_tuner = tuners0[ident] if i % 2 == 0 else tuners1[ident]
        peer_tuner = tuners1[ident] if i % 2 == 0 else tuners0[ident]
        assert owner_tuner.bench_calls >= 3, f"{ident} owner must benchmark all configs"
        assert owner_tuner.save_cache_calls == 1
        assert peer_tuner.bench_calls == 0, f"{ident} non-owner must skip benchmarking"
        assert peer_tuner.save_cache_calls == 0
        assert peer_tuner.combo_calls == 0
        assert peer_tuner.coordesc_calls == 0
        # Both ranks converged to the owner's measured winner (block_m=64) and ran Pass 2.
        assert tuners0[ident].launchers[0].config == _FakeConfig(64)
        assert tuners1[ident].launchers[0].config == _FakeConfig(64)
        assert tuners0[ident].run_calls == 2
        assert tuners1[ident].run_calls == 2

    # Persistent load tracking is balanced 9/9 (3 kernels x 3 configs each) across ranks.
    assert sel0._owner_load == {0: 9, 1: 9}
    assert sel1._owner_load == {0: 9, 1: 9}


def test_single_rank_does_not_skip_autotuning(monkeypatch):
    monkeypatch.setattr(inductor_tuning, "_selected", _selected_fake)
    monkeypatch.setattr(inductor_tuning, "_install", _install_fake)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _device: SimpleNamespace(synchronize=lambda: None)
    )
    sel = InductorSelections("cpu", coordinator=None)
    tuner = _FakeAutotuner("m0", [_FakeConfig(16), _FakeConfig(64)], winner_index=1)
    assert _tuner_candidate_weight(tuner) == 2
    # Live PyTorch CachingAutotuner instances may expose configs=None with populated compile_results.
    tuner_none_configs = SimpleNamespace(
        launchers=[],
        compile_results=[object(), object(), object()],
        configs=None,
        inductor_meta={},
    )
    assert _tuner_candidate_weight(tuner_none_configs) == 3
    tuner_none_all = SimpleNamespace(launchers=None, compile_results=None, configs=None, inductor_meta=None)
    assert _tuner_candidate_weight(tuner_none_all) == 0
    bound = SimpleNamespace(
        backend=SimpleNamespace(_tuning_frozen=False),
        owner=SimpleNamespace(compilation_variant="shared"),
    )
    sel.forwards[id(bound)] = (bound.backend, None, {"k": ("m0", None, tuner)})
    sel.instances.setdefault("m0", {})[id(tuner)] = tuner

    sel._warm_bounds((bound,), tuner.run, nullcontext, variant_tag="shared")
    assert tuner.bench_calls == 2
    assert tuner.launchers[0].config == _FakeConfig(64)
