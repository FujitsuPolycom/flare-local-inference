# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kernel ownership shards Inductor tuning on isolated hosts and skips resolved warmup passes."""

from dataclasses import dataclass
from contextlib import nullcontext
import os
from pathlib import Path
import pickle
import subprocess
import sys
import textwrap
import threading
from threading import BrokenBarrierError
from types import SimpleNamespace
import zlib

import pytest
import torch

from ignition.preparation import clocks, inductor_tuning


def _result(name, index, cubin_dir):
    """Static compile result for one candidate, with its cubin bytes on disk."""
    from torch._inductor.runtime.triton_heuristics import StaticTritonCompileResult

    cubin = f"{name}-candidate-{index}".encode()
    path = cubin_dir / f"{name}-{index}.cubin"
    path.write_bytes(cubin)
    result = StaticTritonCompileResult(
        SimpleNamespace(n_regs=0),
        SimpleNamespace(XBLOCK=8 * (index + 1)),
        {},
        {"kernel_name": name},
    )
    result.kernel = SimpleNamespace(
        cubin_raw=cubin,
        cubin_path=str(path),
        hash=f"{name}:{index}",
        name=name,
    )
    return result


class StubLauncher:
    """Callable static launcher stand-in with spill count and optional launch error."""

    def __init__(self, config, *, n_spills=0, on_call=None):
        self.config = config
        self.n_spills = n_spills
        self.on_call = on_call
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.on_call is not None:
            return self.on_call(*args, **kwargs)
        return None


class StubTuner:
    """Stand-in for CachingAutotuner: compiles, loads, validates, and times fixed candidates."""

    def __init__(
        self,
        name,
        cubin_dir,
        *,
        candidates=3,
        preference="first",
        coordinate_descent=False,
        spill_threshold=16,
        launcher_spills=None,
        launcher_hooks=None,
    ):
        self.inductor_meta = {
            "kernel_name": name,
            "coordinate_descent_tuning": coordinate_descent,
            "spill_threshold": spill_threshold,
        }
        self.triton_meta = {"device": 0}
        self.configs = list(range(candidates))
        self.results = {index: _result(name, index, cubin_dir) for index in self.configs}
        self.preference = preference
        self.launcher_spills = launcher_spills or {}
        self.launcher_hooks = launcher_hooks or {}
        self.bench_calls = 0
        self.compile_results = []
        self.launchers = []
        self.released_except = []
        self._cached_launcher = None

    def _precompile_worker(self):
        if self.compile_results:
            return
        self.compile_results = [self._precompile_config(index) for index in self.configs]
        self.configs = None

    def _precompile_config(self, index):
        return self.results[index]

    def _make_launchers(self):
        if len(self.launchers) == len(self.compile_results):
            return
        built = []
        for result in self.compile_results:
            index = vars(result.config)["XBLOCK"] // 8 - 1
            built.append(
                StubLauncher(
                    result.config,
                    n_spills=self.launcher_spills.get(index, 0),
                    on_call=self.launcher_hooks.get(index),
                )
            )
        self.launchers = built

    def _release_static_launchers_except(self, chosen):
        self.released_except.append(chosen)

    def _prune_compile_results_to_launcher(self, launcher):
        self.compile_results = [
            result for result in self.compile_results if result.config is launcher.config
        ]

    def bench(self, launcher, *args, **kwargs):
        self.bench_calls += 1
        index = vars(launcher.config)["XBLOCK"] // 8 - 1
        return float(index if self.preference == "first" else -index)

    def autotune_to_one_config(self, *args, **kwargs):
        timings = [(self.bench(launcher, *args, **kwargs), launcher) for launcher in self.launchers]
        self.launchers = [min(timings, key=lambda item: item[0])[1]]
        return self.launchers[0]

    def _combo_sequential_autotune(self, launcher, *args, **kwargs):
        self.bench(launcher, *args, **kwargs)
        return launcher

    def coordinate_descent_tuning(self, launcher, *args, **kwargs):
        self.bench(launcher, *args, **kwargs)
        return launcher


class StubForward:
    """Runs its kernels the way CachingAutotuner.run selects and invokes a launcher."""

    def __init__(self, bindings, *, call_args=(), call_kwargs=None, combo_refine=False):
        self.bindings = bindings
        self.tuners = [tuner for _, _, tuner in bindings.values()]
        self.owner = SimpleNamespace()
        self.call_args = call_args
        self.call_kwargs = dict(call_kwargs or {})
        self.combo_refine = combo_refine
        self.calls = 0

    def __call__(self):
        self.calls += 1
        for tuner in self.tuners:
            if len(tuner.launchers) != 1:
                if not tuner.launchers:
                    tuner._precompile_worker()
                    tuner._make_launchers()
                if len(tuner.launchers) > 1:
                    tuner.autotune_to_one_config(*self.call_args, **self.call_kwargs)
            launcher = tuner.launchers[0]
            if self.combo_refine:
                launcher = tuner._combo_sequential_autotune(
                    launcher, *self.call_args, **self.call_kwargs
                )
                tuner.launchers = [launcher]
            if (
                not getattr(launcher.config, "found_by_coordesc", False)
                and tuner.inductor_meta.get("coordinate_descent_tuning", False)
            ):
                launcher = tuner.coordinate_descent_tuning(
                    launcher, *self.call_args, **self.call_kwargs
                )
                tuner.launchers = [launcher]
            launcher(*self.call_args, **self.call_kwargs)


def _bindings(
    cubin_dir,
    names,
    *,
    candidates=3,
    preference="first",
    coordinate_descent=False,
    spill_threshold=16,
    launcher_spills=None,
    launcher_hooks=None,
):
    return {
        f"key-{name}": (
            name,
            object(),
            StubTuner(
                name,
                cubin_dir,
                candidates=candidates,
                preference=preference,
                coordinate_descent=coordinate_descent,
                spill_threshold=spill_threshold,
                launcher_spills=launcher_spills,
                launcher_hooks=launcher_hooks,
            ),
        )
        for name in names
    }


def _frozen_tuner(name, cubin_dir):
    """Tuner state restored from a frozen artifact: one launcher, winner in place."""
    tuner = StubTuner(name, cubin_dir, candidates=3)
    tuner._precompile_worker()
    tuner._make_launchers()
    tuner.launchers = tuner.launchers[:1]
    tuner._prune_compile_results_to_launcher(tuner.launchers[0])
    return tuner


def _register(selections, forward, *, frozen=False):
    """Bind a forward the way InductorSelections.register does without a graph."""
    selections.forwards[id(forward)] = SimpleNamespace(_tuning_frozen=frozen), None, forward.bindings
    for identity, _, tuner in forward.bindings.values():
        selections.instances.setdefault(identity, {})[id(tuner)] = tuner
        if identity in selections.winners:
            inductor_tuning._install(tuner, selections.winners[identity])


def _selections(*inventories):
    """One selections object per simulated rank, each gathering the same inventories."""
    selections = inductor_tuning.InductorSelections(
        "cpu",
        coordinator=SimpleNamespace(
            ranks=list(range(len(inventories))),
            hosts=tuple(f"host-{index}" for index in range(len(inventories))),
            group=None,
        ),
    )
    selections._gather = lambda value: [(sorted(item), sorted(selections.winners)) for item in inventories]
    return selections


class ReconcileProbe(inductor_tuning.InductorSelections):
    """Counts reconciliations so a warmup that skips tuning is observable."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reconciles = 0

    def _reconcile(self, bindings):
        self.reconciles += 1
        super()._reconcile(bindings)


class Cluster:
    """Runs rank callables concurrently and implements their collectives."""

    _UNSET = object()

    def __init__(self, count, *, hosts=_UNSET):
        self.ranks = list(range(count))
        resolved_hosts = (
            tuple(f"host-{index}" for index in range(count))
            if hosts is self._UNSET
            else (None if hosts is None else tuple(hosts))
        )
        self.coordinator = SimpleNamespace(ranks=self.ranks, hosts=resolved_hosts, group=None)
        self.barrier = threading.Barrier(count, timeout=60)
        self.values = [None] * count
        self.payloads = {}
        self.broadcast_sources = []
        self.lock = threading.Lock()
        self.local = threading.local()

    def gather(self, index):
        def gather(value):
            with self.lock:
                self.values[index] = value
            self.barrier.wait()
            snapshot = list(self.values)
            # Separate rounds so a fast rank cannot overwrite the next round's slot.
            self.barrier.wait()
            return snapshot

        return gather

    def broadcast(self, message, src, group=None):
        index = self.local.rank
        with self.lock:
            if self.ranks[index] == src:
                self.payloads[src] = message[0]
                self.broadcast_sources.append(src)
        self.barrier.wait()
        message[0] = self.payloads[src]
        self.barrier.wait()

    def install(self, monkeypatch):
        import torch.distributed as dist

        monkeypatch.setattr(dist, "get_rank", lambda group=None: self.local.rank)
        monkeypatch.setattr(dist, "broadcast_object_list", self.broadcast)

    def run(self, targets):
        errors = [None] * len(targets)

        def body(index):
            self.local.rank = index
            try:
                targets[index]()
            except BaseException as error:
                errors[index] = error

        threads = [threading.Thread(target=body, args=(index,)) for index in range(len(targets))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)
        assert not any(thread.is_alive() for thread in threads), "rank simulation deadlocked"
        failed = [
            error
            for error in errors
            if error is not None and not isinstance(error, BrokenBarrierError)
        ]
        if failed:
            raise failed[0]
        assert not any(errors), f"rank collectives broke: {errors}"
        return errors


@pytest.fixture(autouse=True)
def stubbed_kernel_io(monkeypatch):
    """Stub kernels record their cubin file, and CPU runs have no device stream."""
    from torch._inductor.runtime.triton_heuristics import StaticTritonCompileResult

    monkeypatch.setattr(StaticTritonCompileResult, "reload_cubin_path", lambda self: None)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device: SimpleNamespace(synchronize=lambda: None)
    )


def test_single_rank_owns_every_unresolved_kernel():
    assert _selections({"k0", "k1"})._assign_owners({"k0", "k1"}) == {"k0": 0, "k1": 0}


def test_shared_kernels_shard_round_robin_across_two_ranks():
    shared = {"k0", "k1", "k2", "k3"}
    owners = _selections(shared, shared)._assign_owners(shared)
    assert owners == {"k0": 0, "k1": 1, "k2": 0, "k3": 1}


def test_shared_kernels_shard_round_robin_across_four_ranks():
    shared = {f"k{index}" for index in range(6)}
    owners = _selections(shared, shared, shared, shared)._assign_owners(shared)
    assert owners == {"k0": 0, "k1": 1, "k2": 2, "k3": 3, "k4": 0, "k5": 1}


def test_rank_private_kernels_go_to_their_only_holder():
    owners = _selections({"k0", "k1"}, {"k1", "k2"})._assign_owners({"k0", "k1", "k2"})
    assert owners == {"k0": 0, "k1": 1, "k2": 1}


def test_resolved_kernels_consume_no_shard():
    selections = _selections({"k0", "k1"}, {"k0", "k1"})
    selections.winners["k0"] = b"resolved"
    assert selections._assign_owners({"k0", "k1"}) == {"k1": 0}


def test_resolved_forward_reuses_winners_without_tuning(tmp_path):
    selections = ReconcileProbe("cpu")
    tuning = StubForward(_bindings(tmp_path, ["k0", "k1"]))
    _register(selections, tuning)
    selections.warm(tuning, nullcontext)
    assert tuning.calls == 2
    assert set(selections.winners) == {"k0", "k1"}
    assert selections.reconciles == 1
    assert sum(tuner.bench_calls for tuner in tuning.tuners) == 6

    resolved = StubForward(_bindings(tmp_path, ["k0", "k1"]))
    _register(selections, resolved)
    assert all(len(tuner.launchers) == 1 for tuner in resolved.tuners)
    selections.warm(resolved, nullcontext)
    assert resolved.calls == 1
    assert selections.reconciles == 1
    assert sum(tuner.bench_calls for tuner in resolved.tuners) == 0


def test_frozen_forward_warms_once_and_records_winners(tmp_path):
    selections = ReconcileProbe("cpu")
    forward = StubForward(
        {f"key-{name}": (name, object(), _frozen_tuner(name, tmp_path)) for name in ("k0", "k1")}
    )
    _register(selections, forward, frozen=True)
    selections.warm(forward, nullcontext)
    assert forward.calls == 1
    assert selections.reconciles == 0
    assert set(selections.winners) == {"k0", "k1"}
    for identity, _, tuner in forward.bindings.values():
        winner = pickle.loads(selections.winners[identity])
        assert winner._flare_config_state == vars(tuner.launchers[0].config)
        assert winner.kernel.cubin_raw == tuner.compile_results[0].kernel.cubin_raw
    assert sum(tuner.bench_calls for tuner in forward.tuners) == 0


def test_shared_kernels_benchmark_on_one_isolated_host_each(tmp_path, monkeypatch):
    names = ["k0", "k1", "k2", "k3"]
    cluster = Cluster(2, hosts=("node-0", "node-1"))
    cluster.install(monkeypatch)
    selections, forwards = [], []
    for index in range(2):
        choice = inductor_tuning.InductorSelections("cpu", coordinator=cluster.coordinator)
        choice._gather = cluster.gather(index)
        forward = StubForward(
            _bindings(tmp_path, names, preference="first" if index == 0 else "last")
        )
        _register(choice, forward)
        selections.append(choice)
        forwards.append(forward)
    cluster.run(
        [lambda index=index: selections[index].warm(forwards[index], nullcontext) for index in range(2)]
    )

    trials = [
        {identity: tuner.bench_calls for identity, _, tuner in forward.bindings.values()}
        for forward in forwards
    ]
    assert trials[0] == {"k0": 3, "k1": 0, "k2": 3, "k3": 0}
    assert trials[1] == {"k0": 0, "k1": 3, "k2": 0, "k3": 3}
    chosen = [
        {identity: vars(tuner.compile_results[0].config) for identity, _, tuner in forward.bindings.values()}
        for forward in forwards
    ]
    assert chosen[0] == chosen[1]
    assert chosen[0] == {
        "k0": {"XBLOCK": 8},
        "k1": {"XBLOCK": 24},
        "k2": {"XBLOCK": 8},
        "k3": {"XBLOCK": 24},
    }


def test_shared_chassis_four_gpu_host_benchmarks_in_lockstep_without_skew(tmp_path, monkeypatch):
    # Single-host 4-GPU shared chassis (and unknown hosts=None topology) must NOT skip peer trials
    # and must reconcile to Rank 0 in a single broadcast rather than N round-robin broadcasts.
    none_hosts_coord = SimpleNamespace(ranks=[0, 1], hosts=None, group=None)
    missing_hosts_coord = SimpleNamespace(ranks=[0, 1], group=None)
    partial_none_hosts_coord = SimpleNamespace(ranks=[0, 1], hosts=(None, "node-1"), group=None)
    empty_host_coord = SimpleNamespace(ranks=[0, 1], hosts=("", "node-1"), group=None)
    blank_host_coord = SimpleNamespace(ranks=[0, 1], hosts=("   ", "node-1"), group=None)
    shared_coord = SimpleNamespace(ranks=[0, 1, 2, 3], hosts=("chassis-0",) * 4, group=None)
    dual_host_coord = SimpleNamespace(
        ranks=[0, 1, 2, 3], hosts=("chassis-0", "chassis-0", "chassis-1", "chassis-1"), group=None
    )
    isolated_coord = SimpleNamespace(
        ranks=[0, 1, 2, 3], hosts=("node-0", "node-1", "node-2", "node-3"), group=None
    )
    assert inductor_tuning._shards_across_hosts(None) is False
    assert inductor_tuning._shards_across_hosts(SimpleNamespace(ranks=[0], hosts=("node-0",), group=None)) is False
    assert inductor_tuning._shards_across_hosts(none_hosts_coord) is False
    assert inductor_tuning._shards_across_hosts(missing_hosts_coord) is False
    assert inductor_tuning._shards_across_hosts(partial_none_hosts_coord) is False
    assert inductor_tuning._shards_across_hosts(empty_host_coord) is False
    assert inductor_tuning._shards_across_hosts(blank_host_coord) is False
    assert inductor_tuning._shards_across_hosts(shared_coord) is False
    assert inductor_tuning._shards_across_hosts(dual_host_coord) is False
    assert inductor_tuning._shards_across_hosts(isolated_coord) is True

    names = ["k0", "k1", "k2", "k3"]
    cluster = Cluster(4, hosts=("chassis-0",) * 4)
    cluster.install(monkeypatch)
    selections, forwards = [], []
    for index in range(4):
        choice = inductor_tuning.InductorSelections("cpu", coordinator=cluster.coordinator)
        choice._gather = cluster.gather(index)
        forward = StubForward(
            _bindings(tmp_path, names, preference="first" if index == 0 else "last")
        )
        _register(choice, forward)
        selections.append(choice)
        forwards.append(forward)
    cluster.run(
        [lambda index=index: selections[index].warm(forwards[index], nullcontext) for index in range(4)]
    )

    for forward in forwards:
        trials = {identity: tuner.bench_calls for identity, _, tuner in forward.bindings.values()}
        assert trials == {"k0": 3, "k1": 3, "k2": 3, "k3": 3}
    chosen = [
        {identity: vars(tuner.compile_results[0].config) for identity, _, tuner in forward.bindings.values()}
        for forward in forwards
    ]
    assert chosen[0] == chosen[1] == chosen[2] == chosen[3]
    assert chosen[0] == {
        "k0": {"XBLOCK": 8},
        "k1": {"XBLOCK": 8},
        "k2": {"XBLOCK": 8},
        "k3": {"XBLOCK": 8},
    }
    assert cluster.broadcast_sources == [0]


def test_shared_kernels_benchmark_across_four_isolated_hosts(tmp_path, monkeypatch):
    names = ["k0", "k1", "k2", "k3"]
    cluster = Cluster(4, hosts=("node-0", "node-1", "node-2", "node-3"))
    cluster.install(monkeypatch)
    selections, forwards = [], []
    for index in range(4):
        choice = inductor_tuning.InductorSelections("cpu", coordinator=cluster.coordinator)
        choice._gather = cluster.gather(index)
        forward = StubForward(
            _bindings(tmp_path, names, candidates=3, preference="first" if index % 2 == 0 else "last")
        )
        _register(choice, forward)
        selections.append(choice)
        forwards.append(forward)
    cluster.run(
        [lambda index=index: selections[index].warm(forwards[index], nullcontext) for index in range(4)]
    )

    for index, forward in enumerate(forwards):
        trials = {identity: tuner.bench_calls for identity, _, tuner in forward.bindings.values()}
        expected = {f"k{k}": (3 if k == index else 0) for k in range(4)}
        assert trials == expected
        assert sum(trials.values()) == 3
    chosen = [
        {identity: vars(tuner.compile_results[0].config) for identity, _, tuner in forward.bindings.values()}
        for forward in forwards
    ]
    assert chosen[0] == chosen[1] == chosen[2] == chosen[3]
    assert chosen[0] == {
        "k0": {"XBLOCK": 8},
        "k1": {"XBLOCK": 24},
        "k2": {"XBLOCK": 8},
        "k3": {"XBLOCK": 24},
    }
    assert sorted(cluster.broadcast_sources) == [0, 1, 2, 3]


def test_warm_frozen_reload_broadcasts_shared_kernels_once_from_rank_zero(tmp_path, monkeypatch):
    names = ["k0", "k1", "k2", "k3"]
    cluster = Cluster(4, hosts=("node-0", "node-1", "node-2", "node-3"))
    cluster.install(monkeypatch)
    selections, forwards = [], []
    for index in range(4):
        choice = ReconcileProbe("cpu", coordinator=cluster.coordinator)
        choice._gather = cluster.gather(index)
        forward = StubForward(
            {f"key-{name}": (name, object(), _frozen_tuner(name, tmp_path)) for name in names}
        )
        _register(choice, forward, frozen=True)
        selections.append(choice)
        forwards.append(forward)
    cluster.run(
        [lambda index=index: selections[index].warm(forwards[index], nullcontext) for index in range(4)]
    )

    assert [forward.calls for forward in forwards] == [1, 1, 1, 1]
    assert [choice.reconciles for choice in selections] == [0, 0, 0, 0]
    assert [sum(tuner.bench_calls for tuner in forward.tuners) for forward in forwards] == [0, 0, 0, 0]
    assert cluster.broadcast_sources == [0]
    assert all(set(choice.winners) == set(names) for choice in selections)


def test_assign_owners_preserves_rank_zero_canonical_reconciliation_on_single_host_and_none_hosts(
    tmp_path, monkeypatch
):
    # 1) Deterministic _assign_owners check: single-host and hosts=None assign holders[0] (Rank 0 for
    # shared kernels, lowest holder for rank-private), whereas isolated multi-host load-balances round-robin.
    for non_sharded_hosts in (("chassis-0", "chassis-0"), None):
        sel = inductor_tuning.InductorSelections(
            "cpu",
            coordinator=SimpleNamespace(ranks=[0, 1], hosts=non_sharded_hosts, group=None),
        )
        sel._gather = lambda value: [(["k0", "k1"], []), (["k0", "k1", "k2"], [])]
        assert sel._assign_owners({"k0", "k1"}) == {"k0": 0, "k1": 0, "k2": 1}

    isolated_sel = inductor_tuning.InductorSelections(
        "cpu",
        coordinator=SimpleNamespace(ranks=[0, 1], hosts=("node-0", "node-1"), group=None),
    )
    isolated_sel._gather = lambda value: [(["k0", "k1"], []), (["k0", "k1", "k2"], [])]
    assert isolated_sel._assign_owners({"k0", "k1"}) == {"k0": 0, "k1": 1, "k2": 1}

    # 2) Mirror test_inductor_tuning_cuda.py::test_distributed_catalog_reconciles_real_conflicting_candidates:
    # sorted(identities)[0] ("k0_single") has 1 candidate, sorted(identities)[1] ("k1_multi") has 3 candidates,
    # and Rank 1 injects a conflicting unmeasured pre-tuning candidate onto "k1_multi" inside _reconcile before
    # calling super()._reconcile(bindings). On both single-host and hosts=None, Rank 0's canonical measured
    # winner (XBLOCK=24) must overwrite Rank 1.
    for non_sharded_hosts in (("chassis-0", "chassis-0"), None):
        cluster = Cluster(2, hosts=non_sharded_hosts)
        cluster.install(monkeypatch)
        selections, forwards = [], []

        class ConflictInjectingProbe(inductor_tuning.InductorSelections):
            def __init__(self, rank, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.rank = rank
                self.pre_tuning = {}
                self.injected = 0

            def _reconcile(self, bindings):
                local = {key: tuner for key, _, tuner in bindings.values()}
                choices = self._gather(
                    {key: vars(inductor_tuning._selected(tuner).config) for key, tuner in local.items()}
                )
                if self.rank == 1 and not self.winners:
                    for key in sorted(local.keys() & choices[0].keys()):
                        alternatives = [
                            data
                            for data in self.pre_tuning[key]
                            if vars(pickle.loads(data).config) != choices[0][key]
                        ]
                        if alternatives:
                            inductor_tuning._install(local[key], alternatives[0])
                            self.injected += 1
                            break
                    assert self.injected == 1
                super()._reconcile(bindings)

        for rank in range(2):
            probe = ConflictInjectingProbe(rank, "cpu", coordinator=cluster.coordinator)
            probe._gather = cluster.gather(rank)
            single_binding = _bindings(tmp_path, ["k0_single"], candidates=1, preference="last")
            multi_binding = _bindings(tmp_path, ["k1_multi"], candidates=3, preference="last")
            merged = {**single_binding, **multi_binding}
            for identity, _, tuner in merged.values():
                tuner._precompile_worker()
                tuner._make_launchers()
                snapshots = []
                for res in tuner.compile_results:
                    snap = pickle.loads(pickle.dumps(res, protocol=pickle.HIGHEST_PROTOCOL))
                    snap._flare_config_state = dict(vars(res.config))
                    snapshots.append(pickle.dumps(snap, protocol=pickle.HIGHEST_PROTOCOL))
                probe.pre_tuning[identity] = snapshots
            forward = StubForward(merged)
            _register(probe, forward)
            selections.append(probe)
            forwards.append(forward)

        cluster.run(
            [
                lambda idx=idx, sels=selections, fwds=forwards: sels[idx].warm(fwds[idx], nullcontext)
                for idx in range(2)
            ]
        )
        assert selections[1].injected == 1
        assert cluster.broadcast_sources == [0]
        for rank in range(2):
            chosen_multi = vars(forwards[rank].bindings["key-k1_multi"][2].compile_results[0].config)
            assert chosen_multi == {"XBLOCK": 24}


def test_peer_owned_kernel_filters_spills_recovers_launch_errors_and_preserves_mutated_args(
    tmp_path, monkeypatch
):
    from types import MethodType

    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    from triton.runtime.errors import OutOfResources

    def forbid_lock(uuid):
        raise AssertionError("a rank without trials locked clocks")

    monkeypatch.setattr(clocks, "locked_gpu_clocks", forbid_lock)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 1)

    mutated = torch.tensor([10.0, 20.0])
    # reset_to_zero argument absent from mutated_arg_names (such as write-only scatter/atomic output).
    reset_only_accum = torch.zeros(2)

    def fail_invalid_after_mutating(x, acc, stream=None):
        x.add_(999.0)
        acc.add_(111.0)
        raise RuntimeError("CUDA error: invalid configuration argument")

    def fail_out_of_resources(x, acc, stream=None):
        x.add_(888.0)
        acc.add_(222.0)
        raise OutOfResources(262144, 101376, "shared memory")

    def valid_launch(x, acc, stream=None):
        x.add_(1.0)
        acc.add_(2.0)

    hooks = {
        0: valid_launch,  # XBLOCK=8, n_spills=24 > spill_threshold=16 -> deferred behind within-spill.
        1: fail_invalid_after_mutating,  # XBLOCK=16, n_spills=4 -> fails recoverably after mutating.
        2: fail_out_of_resources,  # XBLOCK=24, n_spills=8 -> fails OutOfResources recoverably.
        3: valid_launch,  # XBLOCK=32, n_spills=8 -> validated candidate.
    }
    bindings = _bindings(
        tmp_path,
        ["k0"],
        candidates=4,
        coordinate_descent=True,
        spill_threshold=16,
        launcher_spills={0: 24, 1: 4, 2: 8, 3: 8},
        launcher_hooks=hooks,
    )
    tuner = bindings["key-k0"][2]
    # Exercise real CachingAutotuner argument cloning and reset-to-zero semantics directly.
    tuner.fn = SimpleNamespace(arg_names=("x", "acc"))
    tuner.mutated_arg_names = ["x"]
    tuner.reset_to_zero_arg_names = ["acc"]
    tuner.optimize_mem = False
    tuner.get_device_interface = lambda: SimpleNamespace(
        synchronize=lambda: None,
        current_device=lambda: 0,
        get_raw_stream=lambda dev: 0,
    )
    tuner.copy_args_to_cpu_if_needed = MethodType(CachingAutotuner.copy_args_to_cpu_if_needed, tuner)
    tuner.maybe_clone_args = MethodType(CachingAutotuner.maybe_clone_args, tuner)
    tuner.reset_to_zero_args = MethodType(CachingAutotuner.reset_to_zero_args, tuner)
    tuner.restore_args_from_cpu = MethodType(CachingAutotuner.restore_args_from_cpu, tuner)

    selections = inductor_tuning.InductorSelections(
        "cpu",
        coordinator=SimpleNamespace(ranks=[0, 1], hosts=("node-0", "node-1"), group=None),
        lock_gpu_clocks=True,
    )
    forward = StubForward(bindings, call_args=(mutated, reset_only_accum), combo_refine=True)
    _register(selections, forward)
    selections._active_owners = {"k0": 0}
    with selections._tuning(forward.bindings, frozen=False):
        forward()

    assert forward.calls == 1
    assert tuner.bench_calls == 0
    assert len(tuner.launchers) == 1
    assert vars(inductor_tuning._selected(tuner).config) == {"XBLOCK": 32}
    # Candidate 3 ran once during _validate_peer_launcher (with cleanup afterward) and once for
    # the live StubForward kernel launch; peer_refine did not re-launch it.
    assert tuner.launchers[0].calls == 2
    assert torch.equal(mutated, torch.tensor([11.0, 21.0]))
    assert torch.equal(reset_only_accum, torch.tensor([2.0, 2.0]))
    assert tuner.released_except == [tuner.launchers[0]]


def test_peer_selection_falls_back_to_over_spill_and_propagates_all_failed_across_ranks(
    tmp_path, monkeypatch
):
    # 1) When the only within-spill candidate fails launch, _select_peer_launcher falls back to an over-spill candidate.
    bindings_fallback = _bindings(
        tmp_path,
        ["k_fb"],
        candidates=2,
        spill_threshold=16,
        launcher_spills={0: 24, 1: 0},
        launcher_hooks={
            0: lambda *a, **kw: None,
            1: lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("invalid configuration argument")),
        },
    )
    tuner_fb = bindings_fallback["key-k_fb"][2]
    chosen = inductor_tuning._select_peer_launcher(tuner_fb, (), {})
    assert vars(chosen.config) == {"XBLOCK": 8}

    # 2) Non-recoverable runtime errors propagate directly instead of being masked.
    bindings_bug = _bindings(
        tmp_path,
        ["k_bug"],
        candidates=2,
        launcher_hooks={
            0: lambda *a, **kw: (_ for _ in ()).throw(ValueError("unexpected bug in launcher")),
            1: lambda *a, **kw: None,
        },
    )
    with pytest.raises(ValueError, match="unexpected bug in launcher"):
        inductor_tuning._select_peer_launcher(bindings_bug["key-k_bug"][2], (), {})

    # 3) When all candidates fail on a peer rank during distributed warmup, every rank aborts cleanly
    # via _check(failure) without hanging in _reconcile or a collective.
    cluster = Cluster(2, hosts=("node-0", "node-1"))
    cluster.install(monkeypatch)
    selections, forwards = [], []
    for index in range(2):
        choice = inductor_tuning.InductorSelections("cpu", coordinator=cluster.coordinator)
        choice._gather = cluster.gather(index)
        hooks = (
            {}
            if index == 0
            else {
                0: lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("invalid configuration")),
                1: lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("out of resources")),
            }
        )
        forward = StubForward(_bindings(tmp_path, ["k_all_bad"], candidates=2, launcher_hooks=hooks))
        _register(choice, forward)
        selections.append(choice)
        forwards.append(forward)

    with pytest.raises(RuntimeError, match="had no valid peer launcher"):
        cluster.run(
            [lambda index=index: selections[index].warm(forwards[index], nullcontext) for index in range(2)]
        )


def test_mixed_frozen_and_unfrozen_ranks_share_adopted_winners_and_forbid_frozen_bench(
    tmp_path, monkeypatch
):
    cluster = Cluster(2, hosts=("node-0", "node-1"))
    cluster.install(monkeypatch)
    selections = []
    for index in range(2):
        choice = inductor_tuning.InductorSelections("cpu", coordinator=cluster.coordinator)
        choice._gather = cluster.gather(index)
        selections.append(choice)
    rank0_forward = StubForward({"key-k_shared": ("k_shared", object(), _frozen_tuner("k_shared", tmp_path))})
    rank0_forward.owner.compilation_variant = "sample"
    _register(selections[0], rank0_forward, frozen=True)
    rank1_forward = StubForward(_bindings(tmp_path, ["k_shared", "k1"], preference="last"))
    rank1_forward.owner.compilation_variant = "consume"
    _register(selections[1], rank1_forward, frozen=False)

    cluster.run(
        [
            lambda index=index, forward=(rank0_forward if index == 0 else rank1_forward): selections[
                index
            ].warm(forward, nullcontext)
            for index in range(2)
        ]
    )
    assert selections[0].winners.keys() == selections[1].winners.keys() == {"k_shared", "k1"}
    assert rank1_forward.bindings["key-k_shared"][2].bench_calls == 0
    assert rank1_forward.bindings["key-k1"][2].bench_calls == 3
    assert vars(inductor_tuning._selected(rank1_forward.bindings["key-k_shared"][2]).config) == {"XBLOCK": 8}
    assert vars(inductor_tuning._selected(rank1_forward.bindings["key-k1"][2]).config) == {"XBLOCK": 24}

    # During a mixed frozen/unfrozen tuning warmup pass, a frozen rank must keep
    # frozen=backend._tuning_frozen so any benchmarking attempt raises RuntimeError.
    cluster2 = Cluster(2, hosts=("node-0", "node-1"))
    cluster2.install(monkeypatch)
    sel2 = []
    for index in range(2):
        choice = inductor_tuning.InductorSelections("cpu", coordinator=cluster2.coordinator)
        choice._gather = cluster2.gather(index)
        sel2.append(choice)

    frozen_tuner = _frozen_tuner("k_frozen", tmp_path)

    class RogueFrozenForward:
        def __init__(self, bindings):
            self.bindings = bindings
            self.owner = SimpleNamespace(compilation_variant="sample")

        def __call__(self):
            frozen_tuner.bench(frozen_tuner.launchers[0])

    rogue_rank0 = RogueFrozenForward({"key-k_frozen": ("k_frozen", object(), frozen_tuner)})
    _register(sel2[0], rogue_rank0, frozen=True)
    unfrozen_rank1 = StubForward(_bindings(tmp_path, ["k_other"]))
    unfrozen_rank1.owner.compilation_variant = "consume"
    _register(sel2[1], unfrozen_rank1, frozen=False)

    with pytest.raises(RuntimeError, match="frozen Inductor kernel attempted to benchmark"):
        cluster2.run(
            [
                lambda index=index, forward=(rogue_rank0 if index == 0 else unfrozen_rank1): sel2[
                    index
                ].warm(forward, nullcontext)
                for index in range(2)
            ]
        )


def test_consecutive_single_kernel_forwards_alternate_owning_ranks(tmp_path, monkeypatch):
    cluster = Cluster(2, hosts=("node-0", "node-1"))
    cluster.install(monkeypatch)
    selections = [inductor_tuning.InductorSelections("cpu", coordinator=cluster.coordinator) for _ in range(2)]
    for index in range(2):
        selections[index]._gather = cluster.gather(index)
    first = [StubForward(_bindings(tmp_path, ["k_a"])) for _ in range(2)]
    second = [StubForward(_bindings(tmp_path, ["k_b"])) for _ in range(2)]
    for index in range(2):
        _register(selections[index], first[index])
        _register(selections[index], second[index])
    cluster.run(
        [
            lambda index=index: (
                selections[index].warm(first[index], nullcontext),
                selections[index].warm(second[index], nullcontext),
            )
            for index in range(2)
        ]
    )
    assert [first[index].tuners[0].bench_calls for index in range(2)] == [3, 0]
    assert [second[index].tuners[0].bench_calls for index in range(2)] == [0, 3]


def test_matches_rejects_missing_cubin_bytes_on_both_sides(tmp_path):
    from torch._inductor.runtime.triton_heuristics import StaticTritonCompileResult

    tuner = _frozen_tuner("k_none", tmp_path)
    tuner.compile_results[0].kernel.cubin_raw = None
    expected = StaticTritonCompileResult(
        SimpleNamespace(n_regs=0),
        SimpleNamespace(XBLOCK=8),
        {},
        {"kernel_name": "k_none"},
    )
    expected._flare_config_state = {"XBLOCK": 8}
    expected.kernel = SimpleNamespace(cubin_raw=None, cubin_path="", hash="k_none:0", name="k_none")

    assert inductor_tuning.InductorSelections._matches(tuner, expected) is False

    tuner.compile_results[0].kernel.cubin_raw = b"cubin-bytes"
    expected.kernel.cubin_raw = b"cubin-bytes"
    assert inductor_tuning.InductorSelections._matches(tuner, expected) is True


def test_unchanged_frozen_skips_resave_while_probe_subclass_preserves_portable_artifact(
    tmp_path, monkeypatch
):
    from ignition.preparation import aot

    tuner = _frozen_tuner("k_cached", tmp_path)
    selected_entry = SimpleNamespace(kernel=SimpleNamespace(compile_results=[inductor_tuning._selected(tuner)]))
    bundle = SimpleNamespace(static_autotuners=[selected_entry])
    graph = SimpleNamespace(_triton_bundle=bundle, device_idxs=[0], source_code="", cache_key="g0")
    entry_obj = SimpleNamespace(compiled_fw=SimpleNamespace(result=SimpleNamespace(_triton_bundle=bundle)))
    raw_serialized = zlib.compress(pickle.dumps((entry_obj, [], {}), protocol=pickle.HIGHEST_PROTOCOL), level=1)

    def make_bound(cache_hit=True):
        backend = aot.StorageBackend.__new__(aot.StorageBackend)
        backend.artifact = SimpleNamespace(_flare_graph=graph)
        backend._serialized_artifact = raw_serialized
        backend._tuning_frozen = True
        backend.signature = ()
        backend.inputs = ()
        backend.invocations = ()
        saves = []
        class _CallableArtifact:
            def __init__(self):
                self._artifacts = SimpleNamespace(compiled_fn=backend)

            def __call__(self, owner):
                return None

            def save_compiled_function(self, target):
                saves.append(target)

        bound = aot.BoundForward(_CallableArtifact(), SimpleNamespace(compilation_variant="shared"), cache_hit)
        return bound, saves

    cache = aot.ForwardCache.__new__(aot.ForwardCache)
    cache.device = torch.device("cpu")
    cache.lock_gpu_clocks = False
    cache.root = tmp_path / "cache"

    # 1) Canonical InductorSelections on an unchanged frozen cache hit skips re-saving to disk.
    canonical = inductor_tuning.InductorSelections("cpu")
    assert inductor_tuning._uses_default_portable_freeze(canonical) is True
    bound_hit, saves_hit = make_bound(cache_hit=True)

    def register_stub(sel, b):
        sel.forwards[id(b)] = b.backend, graph, {"key-k_cached": ("k_cached", selected_entry, tuner)}
        sel.instances.setdefault("k_cached", {})[id(tuner)] = tuner

    monkeypatch.setattr(inductor_tuning.InductorSelections, "register", register_stub)
    cache._warm(bound_hit, tmp_path / "f0.bin", name="f0", selections=canonical)
    assert saves_hit == []

    # 2) Subclass Probe(InductorSelections) overriding freeze still runs freeze with valid zlib _serialized_artifact and saves.
    observed_probe_payloads = []

    class Probe(inductor_tuning.InductorSelections):
        def freeze(self, b):
            observed_probe_payloads.append(pickle.loads(zlib.decompress(b.backend._serialized_artifact)))
            super().freeze(b)

    probe = Probe("cpu")
    assert inductor_tuning._uses_default_portable_freeze(probe) is False
    bound_probe, saves_probe = make_bound(cache_hit=True)
    cache._warm(bound_probe, tmp_path / "f1.bin", name="f1", selections=probe)
    assert len(observed_probe_payloads) == 1
    assert saves_probe == [str(tmp_path / "f1.bin")]


@dataclass
class _TestBundle:
    static_autotuners: list


def test_prepare_ranks_stream_binds_deferred_path_when_unchanged_frozen_skips_save(
    tmp_path, monkeypatch
):
    from types import MappingProxyType

    from ignition.preparation import aot, compile_pool

    tuner_unchanged = _frozen_tuner("k_same", tmp_path)
    entry_unchanged = SimpleNamespace(
        kernel=SimpleNamespace(compile_results=[inductor_tuning._selected(tuner_unchanged)])
    )
    bundle_unchanged = _TestBundle([entry_unchanged])
    graph_unchanged = SimpleNamespace(
        _triton_bundle=bundle_unchanged, device_idxs=[0], source_code="", cache_key="g_same"
    )
    entry_obj = SimpleNamespace(
        compiled_fw=SimpleNamespace(result=SimpleNamespace(_triton_bundle=bundle_unchanged))
    )
    raw_serialized = zlib.compress(
        pickle.dumps((entry_obj, [], {}), protocol=pickle.HIGHEST_PROTOCOL), level=1
    )

    tuner_dirty = _frozen_tuner("k_dirty", tmp_path)
    bundle_dirty = _TestBundle([])
    graph_dirty = SimpleNamespace(
        _triton_bundle=bundle_dirty, device_idxs=[0], source_code="", cache_key="g_dirty"
    )

    saves = []
    shared_published = []

    def make_bound(name, *, frozen):
        graph = graph_unchanged if frozen else graph_dirty
        backend = aot.StorageBackend.__new__(aot.StorageBackend)
        backend.artifact = SimpleNamespace(_flare_graph=graph)
        backend._serialized_artifact = raw_serialized
        backend._tuning_frozen = frozen
        backend._cuda_allocation_sizes = (64,) if frozen else (32,)
        backend.signature = ()
        backend.inputs = ()
        backend.invocations = ()

        class _Artifact:
            def __init__(self):
                self._artifacts = SimpleNamespace(compiled_fn=backend)

            def __call__(self, owner):
                return None

            def save_compiled_function(self, target):
                saves.append((name, str(target)))

        return aot.BoundForward(_Artifact(), SimpleNamespace(name=name, compilation_variant="shared"), True)

    path_unchanged = tmp_path / "unchanged.bin"
    path_dirty = tmp_path / "dirty.bin"
    path_unchanged.write_bytes(b"cached-frozen")
    path_dirty.write_bytes(b"cached-unfrozen")

    def fake_restore(self, forward, *, name, signature, deferred=False, report=None, before_run=None):
        if forward.name == "unchanged":
            return make_bound("unchanged", frozen=True), path_unchanged
        return make_bound("dirty", frozen=False), path_dirty

    def fake_load(self, forward, path, *, required=False, before_run=None):
        return make_bound(forward.name, frozen=(forward.name == "unchanged"))

    def register_stub(sel, bound):
        if bound.owner.name == "unchanged":
            sel.forwards[id(bound)] = (
                bound.backend,
                graph_unchanged,
                {"key-k_same": ("k_same", entry_unchanged, tuner_unchanged)},
            )
            sel.instances.setdefault("k_same", {})[id(tuner_unchanged)] = tuner_unchanged
        else:
            sel.forwards[id(bound)] = (
                bound.backend,
                graph_dirty,
                {"key-k_dirty": ("k_dirty", SimpleNamespace(kernel=tuner_dirty), tuner_dirty)},
            )
            sel.instances.setdefault("k_dirty", {})[id(tuner_dirty)] = tuner_dirty

    monkeypatch.setattr(inductor_tuning.InductorSelections, "register", register_stub)
    monkeypatch.setattr(inductor_tuning, "_snapshot", lambda entry, tuner: entry)
    monkeypatch.setattr(inductor_tuning, "_freeze_tuning_winners", lambda bundle: None)
    monkeypatch.setattr(aot, "release_unused", lambda *, generation=2: None)
    monkeypatch.setattr(aot, "_guard_code_cache", lambda path: nullcontext())
    monkeypatch.setattr(
        aot,
        "_share_artifacts",
        lambda owned, group, ranks, *, root=None: shared_published.append((owned, root)),
    )
    monkeypatch.setattr(aot.ForwardCache, "_restore", fake_restore)
    monkeypatch.setattr(aot.ForwardCache, "_load", fake_load)
    monkeypatch.setattr(compile_pool, "compiler_resources", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(compile_pool, "allocate_workers", lambda resources, counts, hosts: [0])
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: None)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(0, obj),
    )
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", lambda obj, src=0, group=None: None)

    coordinator = SimpleNamespace(
        ranks=[0], hosts=("node-0",), group=None, spans_hosts=True, barrier=lambda key, ranks: None
    )
    cache = aot.ForwardCache.__new__(aot.ForwardCache)
    cache.root, cache.device, cache.headroom_bytes = tmp_path, torch.device("cpu"), 0
    cache.options, cache.compile_workers, cache.lock_gpu_clocks = MappingProxyType({}), 1, False
    functions = {
        "unchanged": SimpleNamespace(name="unchanged", compilation_variant="shared"),
        "dirty": SimpleNamespace(name="dirty", compilation_variant="shared"),
    }
    signatures = {"unchanged": SimpleNamespace(), "dirty": SimpleNamespace()}

    deferred = cache._prepare_ranks(
        functions,
        signatures,
        coordinator,
        progress=None,
        materialize=None,
        warmup=nullcontext,
        before_run=None,
        stream=True,
    )
    assert isinstance(deferred["unchanged"], aot.DeferredCompiledForward)
    assert isinstance(deferred["dirty"], aot.DeferredCompiledForward)
    assert deferred["unchanged"].path == path_unchanged
    assert deferred["dirty"].path == path_dirty
    assert saves == [("dirty", str(path_dirty))]
    assert shared_published[-1] == ([["dirty.bin"]], tmp_path)


def _drifted_prepare_for_pickle(self):
    return None


def _drifted_jit_init(self):
    self.other = 1


def test_static_triton_snapshot_runtime_patch_preserves_live_tuner_and_rejects_drifted_source(
    tmp_path,
):
    code = textwrap.dedent("""
        from collections import defaultdict
        import pickle
        import threading
        from types import SimpleNamespace
        from ignition import runtime_patches
        from ignition.errors import PreparationError
        from ignition.preparation.inductor_tuning import _snapshot
        from ignition.runtime_patches import static_triton
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner, StaticTritonCompileResult
        from triton.runtime import JITFunction
        from tests.preparation.test_inductor_sharded_tuning import (
            _drifted_jit_init,
            _drifted_prepare_for_pickle,
        )

        runtime_patches.apply()
        assert hasattr(CachingAutotuner, "_flare_snapshot_for_pickle")

        class FakeJIT:
            def __init__(self):
                self.fn = lambda x: x
                self.__globals__ = {"UNPICKLABLE": threading.Lock()}
                self.used_global_vals = {"UNPICKLABLE": threading.Lock()}
                self.repr = lambda _: "fake_jit"
                self._hash_lock = threading.Lock()
                self.device_caches = {0: ("live_binder", threading.Lock())}
                self.kernel = ("live_compiled_kernel", threading.Lock())

            def create_binder(self):
                return None

        live_jit = FakeJIT()
        tuner = CachingAutotuner.__new__(CachingAutotuner)
        tuner.fn = live_jit
        tuner.inductor_meta = {"kernel_name": "triton_poi_test"}
        tuner.triton_meta = {"device": 0}
        tuner.save_cache_hook = False
        tuner.mutated_arg_names = []
        tuner.reset_to_zero_arg_names = []
        tuner.optimize_mem = True
        tuner.heuristic_type = None
        tuner.size_hints = None
        tuner.custom_kernel = False
        tuner.filename = None
        tuner.autotune_cache_info = None
        tuner._reload_kernel = lambda: None

        live_launcher = lambda *a, **kw: "live"
        tuner.launchers = [live_launcher]
        tuner.benchmark_failure_reasons = ["live_reason"]
        res = StaticTritonCompileResult(
            SimpleNamespace(n_regs=16),
            SimpleNamespace(XBLOCK=64),
            {},
            {"kernel_name": "triton_poi_test"},
        )
        res.kernel = SimpleNamespace(cubin_raw=b"cubin-payload", cubin_path="/tmp/x.cubin", hash="h0", name="triton_poi_test")
        tuner.compile_results = [res]

        from dataclasses import dataclass

        @dataclass
        class Entry:
            cache_key: str
            kernel: object

        snap = _snapshot(Entry("k0", tuner), tuner)
        # Live tuner state and live JITFunction caches must remain untouched.
        assert tuner.fn is live_jit
        assert callable(live_jit.fn)
        assert live_jit.kernel is not None
        assert 0 in live_jit.device_caches
        assert tuner.launchers == [live_launcher]
        assert tuner.benchmark_failure_reasons == ["live_reason"]

        # Snapshot must pickle cleanly without touching unpicklable live locks or closures.
        restored = pickle.loads(pickle.dumps(snap, protocol=pickle.HIGHEST_PROTOCOL))
        assert restored.kernel.compile_results[0].kernel.cubin_raw == b"cubin-payload"
        assert restored.kernel.compile_results[0]._flare_config_state == {"XBLOCK": 64}

        # Verify drifted prepare_for_pickle or JITFunction.__init__ raises PreparationError.
        orig_prep = CachingAutotuner.prepare_for_pickle
        CachingAutotuner.prepare_for_pickle = _drifted_prepare_for_pickle
        try:
            try:
                static_triton.replacements()
            except PreparationError:
                pass
            else:
                raise AssertionError("expected PreparationError on drifted prepare_for_pickle")
        finally:
            CachingAutotuner.prepare_for_pickle = orig_prep

        orig_jit = JITFunction.__init__
        JITFunction.__init__ = _drifted_jit_init
        try:
            try:
                static_triton.replacements()
            except PreparationError:
                pass
            else:
                raise AssertionError("expected PreparationError on drifted JITFunction.__init__")
        finally:
            JITFunction.__init__ = orig_jit
    """)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    subprocess.run([sys.executable, "-c", code], check=True, env=env, timeout=60)
