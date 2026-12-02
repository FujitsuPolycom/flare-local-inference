# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Cold-L2 tuning policy, L2 geometry checks, and eviction-source propagation in Ignition."""

from contextlib import nullcontext
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    Knob,
    MemoryRequirements,
    PreparedCall,
    TuningContract,
    custom_plan,
)

from ignition.preparation import composition_tuning, device_binding, tuning
from ignition.preparation.tuning import (
    RecordedPreparationSession,
    _device_l2_cache_size,
)


class _FakeCudaTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def is_cuda(self) -> bool:
        return True


def _make_request(name: str, size: int):
    contract = TuningContract(
        component_id="test.cold_l2",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"size"}),
        config_fields=frozenset({"width"}),
        encode_query=lambda q: {"size": q},
        encode_config=lambda c: {"width": c},
        decode_config=lambda d: d["width"],
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=lambda q, d: 1,
        knobs=(Knob(name="width", values=(1, 2)),),
    )
    plan = custom_plan(
        contract=contract,
        query=size,
        compile_jobs=lambda c, d: (),
        memory_requirements=lambda c, d: MemoryRequirements(),
        materialize=lambda s, d: s.config,
    )
    return plan.request(
        name=name, prepare_call=lambda s: None, benchmark_call=lambda s: None
    )


def _fake_composition_candidate(name: str):
    forward = SimpleNamespace(execution_identity=f"exec-{name}")
    call = PreparedCall(
        run=forward, benchmark_producers=(lambda: None,), validate=lambda: None
    )
    return composition_tuning.PreparedComposition(forward, (), call)


def _make_stub_recorded_session(
    req, *, device, coordinator, cache_policy="cold", tuning_replica=None
):
    object.__setattr__(
        req.plan,
        "_prepared",
        SimpleNamespace(
            closed=False, selection=SimpleNamespace(source="autotuned", config=1)
        ),
    )
    session = object.__new__(RecordedPreparationSession)
    session._require_collecting = lambda: None
    session._recorded_requests = {req.name: req}
    session.is_cancelled = lambda: False
    session.tuning_replica = tuning_replica
    session._replica_coordinator = None
    session.autotune = True
    session._coordinator = coordinator
    session.device = device
    session._ignition_cache_policy = cache_policy
    session._eviction_weights = []
    session.selection_cache = lambda: "rank-cache"
    session.configure_tuning_shard = lambda rank, ranks: None
    session._reserve_scratch = lambda reqs: {}
    session._scratch_limit = 1 << 24
    session.requested_compile_workers = None
    session.compile_workers = 1
    session.configure_compile_workers = lambda count: None
    session.headroom_bytes = 0
    session.race_budget = None
    session.lock_gpu_clocks = False
    session._scratch_arena = None
    session._finalizers = []
    session.synchronize = lambda: None
    session._workload_schema = "schema-v1"
    session.namespace = SimpleNamespace(to_dict=lambda: {"checkpoint": "rev"})
    session.autotune_effort = "default"
    session.native_dense_activations = False
    session._benchmark_resources = {}
    session._benchmark_restorers = {}
    session._restore_benchmark_resources = lambda: None
    session._search_limits = {}
    return session


def _patch_tune_cuda_env(monkeypatch, *, l2_bytes: int, name: str = "RTX 5090"):
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda ordinal: SimpleNamespace(
            name=name, is_integrated=False, major=12, minor=0, L2_cache_size=l2_bytes
        ),
    )
    monkeypatch.setattr(torch.cuda, "device", lambda ordinal: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.accelerator.memory, "empty_host_cache", lambda: None)
    monkeypatch.setattr("ignition.preparation.tuning.release_unused", lambda: None)
    monkeypatch.setattr(
        "ignition.preparation.tuning.tuning_limits", lambda *a, **kw: (1, 1 << 20)
    )


def test_device_l2_cache_size_reads_attribute_falls_back_to_properties_and_fails_closed(
    monkeypatch,
):
    dev_attr = SimpleNamespace(ordinal=0, l2_cache_size=96 * 1024**2)
    assert _device_l2_cache_size(dev_attr) == 96 * 1024**2

    dev_cpu = DetectedDevice(None, None)
    assert _device_l2_cache_size(dev_cpu) is None

    dev_no_attr = DetectedDevice(0, DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090"))
    props = SimpleNamespace(L2_cache_size=48 * 1024**2)
    assert _device_l2_cache_size(dev_no_attr, properties=props) == 48 * 1024**2

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda ordinal: SimpleNamespace(L2_cache_size=24 * 1024**2),
    )
    assert _device_l2_cache_size(dev_no_attr) == 24 * 1024**2

    for bad_device in (
        SimpleNamespace(ordinal=0, l2_cache_size=0),
        SimpleNamespace(ordinal=0, l2_cache_size=-1),
        SimpleNamespace(ordinal=0, l2_cache_size=True),
    ):
        with pytest.raises(RuntimeError, match="L2 cache size is unavailable"):
            _device_l2_cache_size(bad_device)

    for bad_props in (
        SimpleNamespace(),
        SimpleNamespace(L2_cache_size=0),
        SimpleNamespace(L2_cache_size=False),
        SimpleNamespace(L2_cache_size=True),
        SimpleNamespace(L2_cache_size=96.5),
        SimpleNamespace(L2_cache_size="100663296"),
        SimpleNamespace(L2_cache_size="unknown"),
    ):
        with pytest.raises(RuntimeError, match="L2 cache size is unavailable"):
            _device_l2_cache_size(dev_no_attr, properties=bad_props)


def test_recorded_session_init_probes_cache_policy_kwarg_and_validates(monkeypatch):
    monkeypatch.setattr(tuning, "_prepare_compiler_toolchain", lambda: None)
    seen = []

    def modern_init(
        self,
        *,
        device,
        autotune,
        compile_workers,
        namespace,
        race_budget,
        prime,
        collective_barrier,
        cache_policy="cold",
    ):
        seen.append(("modern", cache_policy))
        self._cache_policy = cache_policy

    def legacy_init(
        self,
        *,
        device,
        autotune,
        compile_workers,
        namespace,
        race_budget,
        prime,
        collective_barrier,
    ):
        seen.append(("legacy", None))

    monkeypatch.setattr(tuning.PreparationSession, "__init__", modern_init)
    modern = RecordedPreparationSession(
        device=DetectedDevice(None, None),
        checkpoint="rev-1",
        workload_schema="schema-1",
        numerical_policy="exact",
        cache_policy="warm",
    )
    assert modern.cache_policy == "warm"
    assert seen[-1] == ("modern", "warm")

    monkeypatch.setattr(tuning.PreparationSession, "__init__", legacy_init)
    legacy = RecordedPreparationSession(
        device=DetectedDevice(None, None),
        checkpoint="rev-1",
        workload_schema="schema-1",
        numerical_policy="exact",
    )
    assert legacy.cache_policy == "cold"
    assert seen[-1] == ("legacy", None)

    with pytest.raises(TypeError, match="does not support cache_policy"):
        RecordedPreparationSession(
            device=DetectedDevice(None, None),
            checkpoint="rev-1",
            workload_schema="schema-1",
            numerical_policy="exact",
            cache_policy="warm",
        )

    with pytest.raises(ValueError, match="cache_policy must be cold or warm"):
        RecordedPreparationSession(
            device=DetectedDevice(None, None),
            checkpoint="rev-1",
            workload_schema="schema-1",
            numerical_policy="exact",
            cache_policy="invalid",
        )


def test_tune_sharding_payload_and_report_track_l2_cache_size_and_cache_policy(
    monkeypatch,
):
    def run_for(*, l2_bytes: int, cache_policy: str, same_result: bool):
        _patch_tune_cuda_env(monkeypatch, l2_bytes=l2_bytes)
        seen_payloads = []
        shard_calls = []
        req = _make_request("layer0.proj", 32)
        device = SimpleNamespace(
            ordinal=0,
            identity=DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090"),
            max_shared_memory_per_block=101376,
            max_shared_memory_per_multiprocessor=101376,
            l2_cache_size=l2_bytes,
        )

        class _Coordinator:
            ranks = (0, 1)
            local_ranks = 1
            spans_hosts = False
            group = object()

            def same_on_every_rank(self, payload):
                seen_payloads.append(payload)
                return same_result

            def prepare(
                self,
                session,
                job,
                *,
                progress=None,
                autotune=None,
                selected_configs=None,
            ):
                return SimpleNamespace(
                    coverage={},
                    cache_hits=0,
                    benchmarked_candidates=0,
                    restored_candidates=0,
                    rejected_candidates=0,
                    elapsed_seconds=0.0,
                    parent_cute_compilations=0,
                    parent_triton_compilations=0,
                    close=lambda: None,
                )

            def reconcile_selections(self, requests):
                return {}, False

            def agree_selections(self, selections):
                return None

        local_prepares = []
        monkeypatch.setattr(
            tuning.PreparationSession,
            "prepare",
            lambda self, reqs, *, progress=None, autotune=None: (
                local_prepares.append(tuple(r.name for r in reqs))
                or SimpleNamespace(
                    coverage={},
                    cache_hits=0,
                    benchmarked_candidates=0,
                    restored_candidates=0,
                    rejected_candidates=0,
                    elapsed_seconds=0.0,
                    parent_cute_compilations=0,
                    parent_triton_compilations=0,
                    close=lambda: None,
                )
            ),
        )
        session = _make_stub_recorded_session(
            req, device=device, coordinator=_Coordinator(), cache_policy=cache_policy
        )
        session.configure_tuning_shard = lambda rank, ranks: shard_calls.append(
            (rank, tuple(ranks))
        )
        cuda_w = _FakeCudaTensor(torch.zeros(4, dtype=torch.int32))
        registered_during_tune = []
        cleared_after_tune = []
        session.register_eviction_source = lambda tensors: (
            registered_during_tune.extend(tensors) or len(tensors)
        )
        session.clear_eviction_sources = lambda: cleared_after_tune.append(True)
        report = session.tune(eviction_weights=(cuda_w,))
        assert registered_during_tune == [cuda_w]
        assert cleared_after_tune == [True]
        assert session.eviction_weights == ()
        return seen_payloads, shard_calls, local_prepares, session._sharded, report

    payloads_96_cold, shards_96_cold, local_96, sharded_ok, report_96 = run_for(
        l2_bytes=96 * 1024**2, cache_policy="cold", same_result=True
    )
    payloads_48_cold, shards_48_cold, local_48, sharded_mismatch, report_48 = run_for(
        l2_bytes=48 * 1024**2, cache_policy="cold", same_result=False
    )
    payloads_96_warm, _, _, _, report_warm = run_for(
        l2_bytes=96 * 1024**2, cache_policy="warm", same_result=False
    )

    assert sharded_ok is True
    assert shards_96_cold == [(0, (0, 1))]
    assert local_96 == []
    assert sharded_mismatch is False
    assert shards_48_cold == []
    assert local_48 == [("layer0.proj",)]
    assert payloads_96_cold[0] != payloads_48_cold[0]
    assert payloads_96_cold[0] != payloads_96_warm[0]
    # When full sharding returns False, partial_shards checks L2 size and cache_policy too.
    assert len(payloads_48_cold) == 2
    assert payloads_48_cold[1] != payloads_96_warm[1]
    assert (48 * 1024**2) in payloads_48_cold[1]
    assert "warm" in payloads_96_warm[1]
    assert report_96["cache_policy"] == "cold"
    assert report_96["l2_cache_size"] == 96 * 1024**2
    assert report_48["l2_cache_size"] == 48 * 1024**2
    assert report_warm["cache_policy"] == "warm"


def test_tuning_replica_rejects_mismatched_l2_cache_size(monkeypatch):
    _patch_tune_cuda_env(monkeypatch, l2_bytes=96 * 1024**2)
    ident = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
    device = SimpleNamespace(ordinal=0, identity=ident, l2_cache_size=96 * 1024**2)
    replica = SimpleNamespace(index=0, replicas=2, tensor_parallel=1, processes=2)
    import ignition.preparation.tuning_replicas as tuning_replicas

    def run_replica(peer_mutator):
        req = _make_request("layer0.proj", 32)
        gathered = []

        class _FakeReplicaPreparation:
            def __init__(self, cfg, rank, *, ranks):
                pass

            def gather(self, value):
                gathered.append(value)
                assert value == (ident, 96 * 1024**2, "cold")
                return [value, peer_mutator(value)]

            def prepare(self, session, requests, *, progress=None, autotune=None):
                return SimpleNamespace(
                    coverage={},
                    cache_hits=0,
                    benchmarked_candidates=0,
                    restored_candidates=0,
                    rejected_candidates=0,
                    elapsed_seconds=0.0,
                    parent_cute_compilations=0,
                    parent_triton_compilations=0,
                    close=lambda: None,
                )

        monkeypatch.setattr(
            tuning_replicas, "ReplicaPreparation", _FakeReplicaPreparation
        )
        session = _make_stub_recorded_session(
            req, device=device, coordinator=None, tuning_replica=replica
        )
        return session, gathered

    # 1. Mutate ONLY L2 cache size on the peer tuple -> must reject.
    session_l2, gathered_l2 = run_replica(lambda v: (v[0], 48 * 1024**2, v[2]))
    with pytest.raises(
        ValueError, match="identical hardware geometry and cache policy"
    ):
        session_l2.tune()
    assert gathered_l2 == [(ident, 96 * 1024**2, "cold")]

    # 2. Mutate ONLY cache_policy on the peer tuple -> must reject.
    session_policy, gathered_policy = run_replica(lambda v: (v[0], v[1], "warm"))
    with pytest.raises(
        ValueError, match="identical hardware geometry and cache policy"
    ):
        session_policy.tune()
    assert gathered_policy == [(ident, 96 * 1024**2, "cold")]

    # 3. Positive control: matching (identity, L2, cache_policy) passes the geometry check.
    session_ok, gathered_ok = run_replica(lambda v: v)
    report = session_ok.tune()
    assert gathered_ok == [(ident, 96 * 1024**2, "cold")]
    assert report["l2_cache_size"] == 96 * 1024**2
    assert report["cache_policy"] == "cold"


def test_eviction_weights_register_forward_and_clear_with_and_without_b12x_support(
    monkeypatch,
):
    cuda_a = _FakeCudaTensor(torch.zeros(4, dtype=torch.int32))
    cuda_b = _FakeCudaTensor(torch.ones(4, dtype=torch.int32))
    cpu_t = torch.zeros(4, dtype=torch.int32)

    # 1. Paired b12x with register_eviction_source + clear_eviction_sources.
    session = object.__new__(RecordedPreparationSession)
    session._require_collecting = lambda: None
    session._eviction_weights = []
    session._eviction_sources_registered = False
    session._benchmark_resources = {}
    session._finalizers = []
    session._recorded_requests = {}
    forwarded = []
    cleared = []

    def register_eviction_source(tensors):
        forwarded.extend(tensors)
        return len(tensors)

    session.register_eviction_source = register_eviction_source
    session.clear_eviction_sources = lambda: cleared.append(True)

    # Validation rejects non-tensors before mutating state.
    with pytest.raises(TypeError, match="torch.Tensor"):
        session.register_eviction_weights([cuda_a, "not-a-tensor"])
    assert forwarded == []
    assert session.eviction_weights == ()

    # When b12x register_eviction_source adds 0 entries, local eviction_weights stays empty.
    session.register_eviction_source = lambda _tensors: 0
    assert session.register_eviction_weights([cuda_a]) == 0
    assert session.eviction_weights == ()
    assert session._eviction_sources_registered is False
    session.register_eviction_source = register_eviction_source

    # Generator input filters out CPU tensors and registers CUDA tensors cleanly.
    added = session.register_eviction_weights(t for t in (cpu_t, cuda_a, cuda_b))
    assert added == 2
    assert forwarded == [cuda_a, cuda_b]
    assert session.eviction_weights == (cuda_a, cuda_b)

    session._clear_tuning_owners()
    assert session.eviction_weights == ()
    assert cleared == [True]
    # Second clear is a no-op once sources are cleared.
    session._clear_tuning_owners()
    assert cleared == [True]

    # 2. Older b12x without register_eviction_source / clear_eviction_sources stays backwards-compatible.
    monkeypatch.delattr(
        tuning.PreparationSession, "register_eviction_source", raising=False
    )
    monkeypatch.delattr(
        tuning.PreparationSession, "clear_eviction_sources", raising=False
    )
    legacy = object.__new__(RecordedPreparationSession)
    legacy._require_collecting = lambda: None
    legacy._eviction_weights = []
    legacy._eviction_sources_registered = False
    legacy._benchmark_resources = {}
    legacy._finalizers = []
    legacy._recorded_requests = {}
    assert legacy.register_eviction_weights([cuda_a, cpu_t]) == 0
    assert legacy.eviction_weights == ()
    legacy._clear_tuning_owners()


def test_real_recorded_session_eviction_lifecycle_and_post_tune_composition_race(
    monkeypatch,
):
    """Construct a real RecordedPreparationSession via __init__ across pre- and post-#44 b12x."""
    monkeypatch.setattr(tuning, "_prepare_compiler_toolchain", lambda: None)
    cuda_a = _FakeCudaTensor(torch.zeros(4, dtype=torch.int32))
    cpu_t = torch.zeros(4, dtype=torch.int32)
    has_b12x_eviction = hasattr(tuning.PreparationSession, "register_eviction_source")

    with RecordedPreparationSession(
        device=DetectedDevice(None, None),
        checkpoint="rev-real",
        workload_schema="schema-1",
        numerical_policy="exact",
    ) as real_session:
        assert real_session.cache_policy == "cold"
        added = real_session.register_eviction_weights((cpu_t, cuda_a))
        if has_b12x_eviction:
            assert added == 1
            assert real_session.eviction_weights == (cuda_a,)
            assert real_session.eviction_sources == (cuda_a,)
        else:
            assert added == 0
            assert real_session.eviction_weights == ()

        # Simulate post-tune() state where tune() released eviction weights before "ready".
        real_session._clear_tuning_owners()
        real_session._tune_status = "ready"
        assert real_session.eviction_weights == ()
        if has_b12x_eviction:
            assert real_session.eviction_sources == ()

        coordinator = SimpleNamespace(ranks=(0,), barrier=lambda key, ranks: None)

        # Post-tune composition_race_session accepts explicit eviction_weights and releases them on exit.
        with composition_tuning.composition_race_session(
            real_session, coordinator=coordinator, eviction_weights=(cpu_t, cuda_a)
        ) as race:
            if has_b12x_eviction:
                assert race.eviction_sources == (cuda_a,)
        if has_b12x_eviction:
            assert race.eviction_sources == ()

        # Exception inside composition_race_session also releases eviction_weights immediately.
        with pytest.raises(RuntimeError, match="boom"):
            with composition_tuning.composition_race_session(
                real_session, coordinator=coordinator, eviction_weights=(cuda_a,)
            ) as race_err:
                if has_b12x_eviction:
                    assert race_err.eviction_sources == (cuda_a,)
                raise RuntimeError("boom")
        if has_b12x_eviction:
            assert race_err.eviction_sources == ()


def test_tune_exception_clears_eviction_weights_and_sources(monkeypatch):
    _patch_tune_cuda_env(monkeypatch, l2_bytes=96 * 1024**2)
    req = _make_request("layer0.proj", 32)
    device = SimpleNamespace(
        ordinal=0,
        identity=DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090"),
        l2_cache_size=96 * 1024**2,
    )
    session = _make_stub_recorded_session(req, device=device, coordinator=None)
    cuda_w = _FakeCudaTensor(torch.zeros(4, dtype=torch.int32))
    cleared = []
    session.register_eviction_source = lambda tensors: len(tensors)
    session.clear_eviction_sources = lambda: cleared.append(True)

    def boom(self, reqs, *, progress=None, autotune=None):
        raise RuntimeError("mid-tune failure")

    monkeypatch.setattr(tuning.PreparationSession, "prepare", boom)
    with pytest.raises(RuntimeError, match="mid-tune failure"):
        session.tune(eviction_weights=(cuda_w,))
    assert session.eviction_weights == ()
    assert cleared == [True]


def test_trial_session_inherits_and_overrides_cache_policy(monkeypatch):
    captured_kwargs = []

    def fake_recorded_init(self, **kwargs):
        captured_kwargs.append(kwargs)

    monkeypatch.setattr(RecordedPreparationSession, "__init__", fake_recorded_init)
    parent = SimpleNamespace(
        namespace=FrozenMapping(
            {
                "checkpoint": "rev-trial",
                "workload_schema": "schema-1",
                "numerical_policy": "exact",
                "extra": "ok",
            }
        ),
        cache_policy="warm",
        requested_compile_workers=2,
        autotune_effort="default",
        headroom_bytes=0,
        lock_gpu_clocks=False,
    )
    coordinator = SimpleNamespace(barrier=lambda key, ranks: None)

    composition_tuning.trial_session(
        parent, device=DetectedDevice(None, None), coordinator=coordinator
    )
    assert captured_kwargs[-1]["cache_policy"] == "warm"

    composition_tuning.trial_session(
        parent,
        device=DetectedDevice(None, None),
        coordinator=coordinator,
        cache_policy="cold",
    )
    assert captured_kwargs[-1]["cache_policy"] == "cold"


def test_composition_race_session_defaults_cold_propagates_eviction_and_probes_cache_policy(
    monkeypatch,
):
    registered = []
    cleared = []
    created = []

    class ModernRaceSession:
        def __init__(
            self,
            *,
            device,
            autotune,
            compile_workers,
            prime,
            cache_dir,
            namespace,
            cache_policy,
            collective_barrier,
        ):
            self.device = device
            self.autotune = autotune
            self.compile_workers = compile_workers
            self.prime = prime
            self.cache_dir = None if cache_dir is None else Path(cache_dir)
            self.namespace = FrozenMapping(namespace or {})
            self.cache_policy = cache_policy
            self.collective_barrier = collective_barrier
            created.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def register_eviction_source(self, tensors):
            registered.append(tuple(tensors))
            return len(tensors)

        def clear_eviction_sources(self):
            cleared.append(True)

        def prepare(self, requests, *, coordinator):
            (req,) = requests
            selection = SimpleNamespace(
                config={"implementation": "fused"}, source="cached"
            )
            result = SimpleNamespace(
                selections={req.name: selection},
                cache_hits=1,
                benchmarked_candidates=0,
                rejected_candidates=0,
                coverage={req.name: {"measured_count": 0}},
            )
            return nullcontext(result)

    monkeypatch.setattr(composition_tuning, "PreparationSession", ModernRaceSession)
    cuda_weight = _FakeCudaTensor(torch.zeros(4, dtype=torch.int32))
    explicit_weight = _FakeCudaTensor(torch.ones(4, dtype=torch.int32))
    session = SimpleNamespace(
        device=SimpleNamespace(ordinal=0),
        autotune=True,
        cache_dir=Path("/tmp/cache"),
        namespace=FrozenMapping({"checkpoint": "rev"}),
        eviction_weights=(),
        _eviction_sources=(cuda_weight,),  # Private attribute must be ignored!
    )
    assert composition_tuning._session_eviction_sources(session) == ()

    session_with_public = SimpleNamespace(
        device=SimpleNamespace(ordinal=0),
        autotune=True,
        cache_dir=Path("/tmp/cache"),
        namespace=FrozenMapping({"checkpoint": "rev"}),
        eviction_weights=(cuda_weight,),
    )
    coordinator = SimpleNamespace(ranks=(0, 1), barrier=lambda key, ranks: None)
    candidates = {
        "separate": _fake_composition_candidate("separate"),
        "fused": _fake_composition_candidate("fused"),
    }

    # Default cache_policy is "cold" and public eviction_weights propagate and clear on exit.
    result = composition_tuning.race_compositions(
        candidates,
        operation="op-cold-default",
        geometry={"rows": 4},
        numerics="exact",
        workload={"version": 1},
        default="separate",
        session=session_with_public,
        coordinator=coordinator,
    )
    assert result["implementation"] == "fused"
    assert created[-1].cache_policy == "cold"
    assert registered == [(cuda_weight,)]
    assert cleared == [True]

    # Explicit eviction_weights on race_compositions works even when session.eviction_weights is empty (post-tune).
    result_explicit = composition_tuning.race_compositions(
        candidates,
        operation="op-post-tune",
        geometry={"rows": 4},
        numerics="exact",
        workload={"version": 1},
        default="separate",
        session=session,
        coordinator=coordinator,
        eviction_weights=(explicit_weight,),
    )
    assert result_explicit["implementation"] == "fused"
    assert registered[-1] == (explicit_weight,)
    assert len(cleared) == 2

    # Inheriting parent session.cache_policy="warm" when cache_policy is omitted.
    warm_session = SimpleNamespace(
        device=SimpleNamespace(ordinal=0),
        autotune=True,
        cache_dir=Path("/tmp/cache"),
        namespace=FrozenMapping({"checkpoint": "rev"}),
        cache_policy="warm",
        eviction_weights=(),
    )
    with composition_tuning.composition_race_session(
        warm_session, coordinator=coordinator
    ) as warm_race:
        assert warm_race.cache_policy == "warm"
        # Passing eviction_weights alongside an existing race_session fails closed.
        with pytest.raises(
            ValueError, match="pass eviction_weights to composition_race_session"
        ):
            composition_tuning.race_compositions(
                candidates,
                operation="op-bad-reuse",
                geometry={"rows": 4},
                numerics="exact",
                workload={"version": 1},
                default="separate",
                session=warm_session,
                coordinator=coordinator,
                race_session=warm_race,
                eviction_weights=(explicit_weight,),
            )

    # Older PreparationSession lacking cache_policy and register_eviction_source stays compatible for cold.
    legacy_created = []

    class LegacyRaceSession:
        def __init__(
            self,
            *,
            device,
            autotune,
            compile_workers,
            prime,
            cache_dir,
            namespace,
            collective_barrier,
        ):
            self.device = device
            self.autotune = autotune
            self.compile_workers = compile_workers
            self.prime = prime
            self.cache_dir = None if cache_dir is None else Path(cache_dir)
            self.namespace = FrozenMapping(namespace or {})
            self.collective_barrier = collective_barrier
            legacy_created.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(composition_tuning, "PreparationSession", LegacyRaceSession)
    with composition_tuning.composition_race_session(
        session_with_public, coordinator=coordinator
    ) as race:
        assert race is legacy_created[-1]

    with pytest.raises(TypeError, match="does not support cache_policy"):
        with composition_tuning.composition_race_session(
            session_with_public, coordinator=coordinator, cache_policy="warm"
        ):
            pass


def test_restore_prepared_device_rebinds_l2_cache_size_and_fails_closed(monkeypatch):
    class _DeviceBox:
        pass

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda target: SimpleNamespace(uuid="GPU-TARGET-1", L2_cache_size=48 * 1024**2),
    )

    with device_binding.bind_device("cuda:1"):
        rebound = device_binding.restore_prepared_device(
            _DeviceBox,
            {"ordinal": 0, "uuid": "GPU-SRC-0", "l2_cache_size": 96 * 1024**2},
        )
        assert rebound.ordinal == 1
        assert rebound.uuid == "GPU-TARGET-1"
        assert rebound.l2_cache_size == 48 * 1024**2

        # States pickled from older DetectedDevice without l2_cache_size remain untouched.
        legacy = device_binding.restore_prepared_device(
            _DeviceBox,
            {"ordinal": 0, "uuid": "GPU-SRC-0"},
        )
        assert legacy.ordinal == 1
        assert legacy.uuid == "GPU-TARGET-1"
        assert not hasattr(legacy, "l2_cache_size")

    for bad_l2 in (0, -1, False, True, 96.5, "100663296", "unknown"):
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda target, val=bad_l2: SimpleNamespace(
                uuid="GPU-TARGET-1", L2_cache_size=val
            ),
        )
        with device_binding.bind_device("cuda:1"):
            with pytest.raises(RuntimeError, match="L2 cache size is unavailable"):
                device_binding.restore_prepared_device(
                    _DeviceBox,
                    {"ordinal": 0, "l2_cache_size": 96 * 1024**2},
                )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires explicit CUDA test opt-in",
)
def test_post_tune_composition_race_session_cuda_eviction_weights_release(
    monkeypatch, tmp_path
):
    from b12x.preparation import detect_device

    monkeypatch.setattr(tuning, "_prepare_compiler_toolchain", lambda: None)
    detected = detect_device(0)
    cuda_w = torch.ones((1024,), dtype=torch.int32, device="cuda:0")
    has_b12x_eviction = hasattr(tuning.PreparationSession, "register_eviction_source")

    with RecordedPreparationSession(
        device=detected,
        checkpoint="rev-cuda-post-tune",
        workload_schema="schema-cuda-1",
        numerical_policy="exact",
        autotune_effort="off",
    ) as real_session:
        assert real_session.cache_policy == "cold"
        assert _device_l2_cache_size(real_session.device) == int(
            torch.cuda.get_device_properties(0).L2_cache_size
        )
        added = real_session.register_eviction_weights((cuda_w,))
        if has_b12x_eviction:
            assert added == 1
            assert real_session.eviction_sources == (cuda_w,)
        real_session._clear_tuning_owners()
        real_session._tune_status = "ready"
        assert real_session.eviction_weights == ()
        if has_b12x_eviction:
            assert real_session.eviction_sources == ()

        coordinator = SimpleNamespace(ranks=(0,), barrier=lambda key, ranks: None)
        with composition_tuning.composition_race_session(
            real_session, coordinator=coordinator, eviction_weights=(cuda_w,)
        ) as race:
            if has_b12x_eviction:
                assert race.eviction_sources == (cuda_w,)
        if has_b12x_eviction:
            assert race.eviction_sources == ()

        with pytest.raises(RuntimeError, match="cuda-race-abort"):
            with composition_tuning.composition_race_session(
                real_session, coordinator=coordinator, eviction_weights=(cuda_w,)
            ) as race_err:
                if has_b12x_eviction:
                    assert race_err.eviction_sources == (cuda_w,)
                raise RuntimeError("cuda-race-abort")
        if has_b12x_eviction:
            assert race_err.eviction_sources == ()
