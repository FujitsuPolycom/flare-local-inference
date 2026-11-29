# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Guard retirement and composition races defer full heap scans to phase boundaries."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from b12x.preparation import FrozenMapping, PreparedCall

from ignition.preparation import aot, capture, composition_tuning


def test_retire_after_capture_collects_young_generation_and_is_idempotent(monkeypatch):
    generations = []
    monkeypatch.setattr(aot, "release_unused", lambda *, generation=2: generations.append(generation))

    backend = SimpleNamespace(name="backend")
    guarded = aot._GuardedForwardCall(function=lambda owner: None, guards=object(), backend=backend)
    bound = aot.BoundForward(artifact=guarded, owner=object(), cache_hit=True)

    bound.retire_after_capture()
    assert isinstance(bound.artifact, aot._CapturedForwardResources)
    assert bound.backend is backend
    assert generations == [0]

    bound.retire_after_capture()
    assert generations == [0]


def test_capture_forwards_defers_full_reclamation_until_after_capture_loop(monkeypatch):
    events = []
    monkeypatch.setattr(aot, "release_unused", lambda *, generation=2: events.append(("retire_gc", generation)))
    monkeypatch.setattr(capture, "release_unused", lambda *, generation=2: events.append(("phase_gc", generation)))

    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    monkeypatch.setattr(capture, "_warmup_stream", lambda device: stream)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda stream, device: None)
    monkeypatch.setattr(capture.torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(capture.torch.cuda, "stream", lambda value: nullcontext())
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(capture.torch.cuda, "CUDAGraph", lambda: "graph")
    monkeypatch.setattr(capture.torch.cuda, "graph", lambda graph, **kwargs: nullcontext())
    monkeypatch.setattr(capture.torch.distributed, "is_initialized", lambda: False)

    def make_bound(name):
        backend = SimpleNamespace(_cuda_allocation_sizes=())
        guarded = aot._GuardedForwardCall(
            function=lambda owner, name=name: events.append(("capture", name)),
            guards=SimpleNamespace(check=lambda args: True),
            backend=backend,
        )
        return aot.BoundForward(artifact=guarded, owner=object(), cache_hit=True)

    class Cache:
        def __init__(self, **kwargs):
            pass

        def prepare_many(self, functions, signatures, **kwargs):
            return {name: make_bound(name) for name in functions}

    monkeypatch.setattr(capture, "ForwardCache", Cache)
    session = SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext)
    functions = {name: (lambda: None) for name in ("a", "b", "c")}
    signatures = {name: SimpleNamespace(kind="decode") for name in functions}

    graphs, compiled = capture.capture_forwards(
        functions, signatures, session=session, device="cuda:0", stream=stream, pool=None,
    )
    assert set(graphs) == {"a", "b", "c"}
    assert all(isinstance(item.artifact, aot._CapturedForwardResources) for item in compiled.values())
    assert events == [
        ("phase_gc", 2),
        ("capture", "a"),
        ("retire_gc", 0),
        ("capture", "b"),
        ("retire_gc", 0),
        ("capture", "c"),
        ("retire_gc", 0),
        ("phase_gc", 2),
    ]

    events.clear()
    _, retained = capture.capture_forwards(
        functions, signatures, session=session, device="cuda:0", stream=stream, pool=None,
        retain_forwards=True,
    )
    assert all(isinstance(item.artifact, aot._GuardedForwardCall) for item in retained.values())
    assert events == [
        ("phase_gc", 2),
        ("capture", "a"),
        ("capture", "b"),
        ("capture", "c"),
    ]


def _fake_composition_candidate(name):
    forward = SimpleNamespace(execution_identity=f"exec-{name}")
    call = PreparedCall(run=forward, benchmark_producers=(lambda: None,), validate=lambda: None)
    return composition_tuning.PreparedComposition(forward, (), call)


def test_composition_race_session_reuses_one_preparation_session_across_races(monkeypatch):
    created = []
    prepared_ops = []
    closed = []

    class FakeSession:
        def __init__(self, *, device, autotune, compile_workers, prime, cache_dir, namespace,
                     cache_policy, collective_barrier):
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
            closed.append(self)
            return False

        def prepare(self, requests, *, coordinator):
            (request,) = requests
            prepared_ops.append((self, request.name))
            selection = SimpleNamespace(config={"implementation": "fused"}, source="cached")
            result = SimpleNamespace(
                selections={request.name: selection},
                cache_hits=1,
                benchmarked_candidates=0,
                rejected_candidates=0,
                coverage={request.name: {"measured_count": 0}},
            )
            return nullcontext(result)

    monkeypatch.setattr(composition_tuning, "PreparationSession", FakeSession)
    session = SimpleNamespace(
        device=SimpleNamespace(ordinal=0),
        autotune=True,
        cache_dir=Path("/tmp/cache"),
        namespace=FrozenMapping({"checkpoint": "rev"}),
    )
    coordinator = SimpleNamespace(ranks=(0, 1), barrier=lambda key, ranks: None)
    candidates = {
        "separate": _fake_composition_candidate("separate"),
        "fused": _fake_composition_candidate("fused"),
    }

    with composition_tuning.composition_race_session(
        session, coordinator=coordinator, cache_policy="warm"
    ) as race_session:
        for index in range(3):
            result = composition_tuning.race_compositions(
                candidates,
                operation=f"op-{index}",
                geometry={"rows": 4 * (index + 1)},
                numerics="exact",
                workload={"version": 1},
                default="separate",
                session=session,
                coordinator=coordinator,
                cache_policy="warm",
                race_session=race_session,
            )
            assert result["implementation"] == "fused"
            assert result["source"] == "cached"
        assert closed == []

    assert len(created) == 1
    assert closed == created
    assert prepared_ops == [(created[0], "op-0"), (created[0], "op-1"), (created[0], "op-2")]

    standalone = composition_tuning.race_compositions(
        candidates,
        operation="op-standalone",
        geometry={"rows": 4},
        numerics="exact",
        workload={"version": 1},
        default="separate",
        session=session,
        coordinator=coordinator,
        cache_policy="warm",
    )
    assert standalone["implementation"] == "fused"
    assert len(created) == 2
    assert closed == created


@pytest.mark.parametrize("field,bad_value", [
    ("cache_policy", "cold"),
    ("autotune", False),
    ("compile_workers", 1),
    ("prime", True),
    ("cache_dir", Path("/tmp/other")),
    ("namespace", FrozenMapping({"checkpoint": "other"})),
    ("collective_barrier", lambda key, ranks: None),
    ("device", SimpleNamespace(ordinal=1)),
])
def test_race_compositions_rejects_mismatched_race_session(monkeypatch, field, bad_value):
    prepared = []

    class FakeSession:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

        def prepare(self, *args, **kwargs):
            prepared.append(args)
            raise AssertionError("mismatched race session must not prepare")

    monkeypatch.setattr(composition_tuning, "PreparationSession", FakeSession)
    barrier = lambda key, ranks: None  # noqa: E731
    session = SimpleNamespace(
        device=SimpleNamespace(ordinal=0),
        autotune=True,
        cache_dir=Path("/tmp/cache"),
        namespace=FrozenMapping({"checkpoint": "rev"}),
    )
    coordinator = SimpleNamespace(ranks=(0, 1), barrier=barrier)
    base = dict(
        device=session.device,
        autotune=True,
        compile_workers=0,
        prime=False,
        cache_dir=session.cache_dir,
        namespace=session.namespace,
        cache_policy="warm",
        collective_barrier=barrier,
    )
    base[field] = bad_value
    mismatched = FakeSession(**base)
    candidates = {"separate": _fake_composition_candidate("separate")}

    with pytest.raises(ValueError, match="composition race session"):
        composition_tuning.race_compositions(
            candidates,
            operation="op-mismatch",
            geometry={"rows": 4},
            numerics="exact",
            workload={"version": 1},
            default="separate",
            session=session,
            coordinator=coordinator,
            cache_policy="warm",
            race_session=mismatched,
        )
    assert prepared == []


def test_storage_backend_retire_after_capture_strips_metadata_and_retains_kernels(monkeypatch):
    import gc
    import weakref
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner, StaticTritonCompileResult

    class DummyKernel:
        def __init__(self):
            self.cubin_raw = b"cubin-bytes"

    kernel = DummyKernel()
    result = StaticTritonCompileResult.__new__(StaticTritonCompileResult)
    result.kernel = kernel
    tuner = CachingAutotuner.__new__(CachingAutotuner)
    tuner.compile_results = [result]

    module_holder = {"triton_poi_0": tuner, "extra_metadata": bytearray(1024)}
    tuner_ref = weakref.ref(tuner)
    kernel_ref = weakref.ref(kernel)

    graph = SimpleNamespace(
        _flare_pool_sizes=(("cuda", 4096), ("cpu", 128)),
        current_callable=lambda: module_holder,
    )
    artifact = SimpleNamespace(_flare_graph=graph)
    backend = aot.StorageBackend.__new__(aot.StorageBackend)
    backend.artifact = artifact
    backend.inputs = [object()]
    backend.signature = (int,)
    backend.invocations = [object()]
    backend._bound = ((), [object()])
    backend._serialized_artifact = b"serialized"
    backend._cuda_allocation_sizes = None

    monkeypatch.setattr("ignition.preparation.inductor_tuning._kernel_globals", lambda g: module_holder)

    backend.retire_after_capture()
    assert backend._cuda_allocation_sizes == (4096,)
    assert backend.inputs == ()
    assert backend.signature == ()
    assert backend.invocations == ()
    assert backend._bound is None
    assert backend._serialized_artifact is None
    assert backend.artifact is None
    assert graph.current_callable is None
    assert backend._retained_kernels == (kernel,)
    assert kernel.cubin_raw is None

    # Drop local refs to verify the tuner and module dict are collectible while kernel stays alive.
    del tuner, result, module_holder, kernel, artifact, graph
    gc.collect()
    assert tuner_ref() is None
    assert kernel_ref() is not None


def test_prepare_many_stream_releases_warmed_forwards_and_capture_materializes_one_at_a_time(
    tmp_path, monkeypatch
):
    import gc
    import weakref
    from concurrent.futures import Future
    from types import MappingProxyType
    from ignition.preparation import compile_pool, inductor_tuning

    monkeypatch.setattr(aot, "release_unused", lambda *, generation=2: gc.collect())
    monkeypatch.setattr(capture, "release_unused", lambda *, generation=2: gc.collect())

    sizes = {"small": (16,), "large": (64,), "medium": (32,)}
    warmed_refs = []

    class Pool:
        workers = 2

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, owner, path):
            path.write_bytes(b"compiled")
            future = Future()
            future.set_result(None)
            return future

    class Selections:
        def __init__(self, *args, **kwargs):
            self.active = {}

        def release(self, bound):
            self.active.pop(id(bound), None)

    def make_bound(name, *, cache_hit):
        backend = aot.StorageBackend.__new__(aot.StorageBackend)
        backend._cuda_allocation_sizes = sizes[name]
        backend.artifact = None
        backend.inputs = [name]
        backend.signature = (int,)
        backend.invocations = []
        backend._bound = None
        backend._serialized_artifact = None
        guarded = aot._GuardedForwardCall(
            function=lambda owner, name=name: captured_order.append(name),
            guards=SimpleNamespace(check=lambda args: True),
            backend=backend,
        )
        bound = aot.BoundForward(guarded, SimpleNamespace(name=name), cache_hit)
        bound.execution_identity = f"exec-{name}"
        return bound

    live_unretired = []
    peak_live = [0]
    captured_order = []

    class TrackingBound(aot.BoundForward):
        def retire_after_capture(self):
            live_unretired.remove(self.owner.name)
            super().retire_after_capture()

    def fake_restore(self, forward, *, name, signature, deferred=False, report=None, before_run=None):
        path = tmp_path / f"{name}.bin"
        if name == "small":
            path.write_bytes(b"cached")
            return make_bound(name, cache_hit=True), path
        return None, path

    def fake_load(self, forward, path, *, required=False, before_run=None):
        bound = make_bound(forward.name, cache_hit=True)
        tracked = TrackingBound(bound.artifact, forward, bound.cache_hit, execution_identity=bound.execution_identity)
        if phase_flag["capturing"]:
            live_unretired.append(forward.name)
            peak_live[0] = max(peak_live[0], len(live_unretired))
        return tracked

    def fake_warm(self, bound, path, *, name, **kwargs):
        # Every previously warmed forward must already be collected when streaming.
        gc.collect()
        assert all(ref() is None for ref in warmed_refs), "previous warmed forward was retained in RAM"
        warmed_refs.append(weakref.ref(bound))
        return bound

    phase_flag = {"capturing": False}
    monkeypatch.setattr(compile_pool, "CompilePool", Pool)
    monkeypatch.setattr(inductor_tuning, "InductorSelections", Selections)
    monkeypatch.setattr(aot, "_guard_code_cache", lambda path: nullcontext())
    monkeypatch.setattr(aot.ForwardCache, "_restore", fake_restore)
    monkeypatch.setattr(aot.ForwardCache, "_load", fake_load)
    monkeypatch.setattr(aot.ForwardCache, "_warm", fake_warm)
    monkeypatch.setattr(aot.ForwardCache, "_allocation_sizes", lambda self, path: sizes[Path(path).stem])
    monkeypatch.setattr(aot.ForwardCache, "_path", lambda self, forward, *, name, signature: tmp_path / f"{name}.bin")

    cache = aot.ForwardCache.__new__(aot.ForwardCache)
    cache.root, cache.device, cache.headroom_bytes = tmp_path, "cpu", 0
    cache.options, cache.compile_workers, cache.lock_gpu_clocks = MappingProxyType({}), 2, False
    functions = {name: SimpleNamespace(name=name) for name in ("small", "large", "medium")}
    signatures = {name: SimpleNamespace(kind="decode") for name in functions}

    deferred_map = cache._prepare_many(
        functions, signatures, progress=None, coordinator=None,
        materialize=None, warmup=nullcontext, before_run=None, stream=True,
    )
    gc.collect()
    assert all(ref() is None for ref in warmed_refs), "streamed prepare_many must not retain warmed forwards"
    assert all(isinstance(item, aot.DeferredCompiledForward) for item in deferred_map.values())
    assert deferred_map["small"].cache_hit is True
    assert deferred_map["large"].cache_hit is False
    assert deferred_map["medium"].cache_hit is False
    assert deferred_map["large"].capture_allocation_sizes == (64,)

    # Now drive capture_forwards with these DeferredCompiledForwards and verify peak_live == 1.
    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    monkeypatch.setattr(capture, "_warmup_stream", lambda device: stream)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda stream, device: None)
    monkeypatch.setattr(capture.torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(capture.torch.cuda, "stream", lambda value: nullcontext())
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(capture.torch.cuda, "CUDAGraph", lambda: "graph")
    monkeypatch.setattr(capture.torch.cuda, "graph", lambda graph, **kwargs: nullcontext())
    monkeypatch.setattr(capture.torch.distributed, "is_initialized", lambda: False)

    seen_stream_flags = []

    class StreamingCache:
        def __init__(self, **kwargs):
            pass

        def prepare_many(self, funcs, sigs, **kwargs):
            seen_stream_flags.append(kwargs.get("stream", False))
            phase_flag["capturing"] = True
            return dict(deferred_map)

    monkeypatch.setattr(capture, "ForwardCache", StreamingCache)
    session = SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext, autotune=False)
    graphs, compiled = capture.capture_forwards(
        functions, signatures, session=session, device="cuda:0", stream=stream, pool=None,
    )
    assert seen_stream_flags == [True]
    assert set(graphs) == {"small", "large", "medium"}
    assert captured_order == ["large", "medium", "small"]
    assert peak_live[0] == 1, f"expected at most 1 live forward during capture, saw {peak_live[0]}"
    assert live_unretired == []
    assert all(isinstance(item.artifact, aot._CapturedForwardResources) for item in compiled.values())
    assert compiled["small"].cache_hit is True
    assert compiled["large"].cache_hit is False
    assert compiled["large"].capture_allocation_sizes == (64,)
