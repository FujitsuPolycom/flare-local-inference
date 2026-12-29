# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Capture-loop GC escalation reclaims promoted cycles without taxing clean captures."""

from contextlib import nullcontext
import gc
from types import SimpleNamespace
import weakref

import pytest

from ignition.preparation import aot, capture, host_memory


def _stub_capture_env(monkeypatch, stream):
    monkeypatch.setattr(capture, "_warmup_stream", lambda device: stream)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda stream, device: None)
    monkeypatch.setattr(capture, "_seed_auxiliary_workspaces", lambda *args, **kwargs: None)
    monkeypatch.setattr(capture, "_seed_capture_cublas_workspaces", lambda *args, **kwargs: None)
    monkeypatch.setattr(capture, "_clear_warmup_cublas_workspaces", lambda *args, **kwargs: True)
    monkeypatch.setattr(capture, "_record_captured_pool", lambda *args, **kwargs: None)
    monkeypatch.setattr(capture.torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(capture.torch.cuda, "stream", lambda value: nullcontext())
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(capture.torch.cuda, "CUDAGraph", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(capture.torch.cuda, "graph", lambda graph, **kwargs: nullcontext())
    monkeypatch.setattr(capture.torch.distributed, "is_initialized", lambda: False)


def _make_bound_cache(fn_builder):
    class Cache:
        def __init__(self, **kwargs):
            pass

        def prepare_many(self, functions, signatures, **kwargs):
            return {name: fn_builder(name) for name in functions}

    return Cache


def test_capture_forwards_transient_spike_skips_gc_escalation_and_guards_cpu(monkeypatch):
    events = []
    allocated = [4096]

    def track_retire_gc(*, generation=2):
        events.append(("retire_gc", generation))
        allocated[0] = 4096

    monkeypatch.setattr(aot, "release_unused", track_retire_gc)
    monkeypatch.setattr(capture, "release_unused", lambda *, generation=2: events.append(("phase_gc", generation)))
    monkeypatch.setattr(
        host_memory,
        "release_unused",
        lambda *, generation=2: events.append(("escalate_gc", generation)),
    )
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda device: allocated[0])
    monkeypatch.setattr(
        capture.torch.cuda,
        "memory_snapshot",
        lambda **kwargs: pytest.fail("clean capture must stay on O(1) fast path"),
    )

    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    _stub_capture_env(monkeypatch, stream)

    def run_transient(owner, name):
        # Transient spike during capture drops back to baseline at retire_after_capture,
        # verifying allocated_before is anchored before function() and the check runs after retirement.
        allocated[0] = 8192
        events.append(("capture", name))

    def make_bound(name):
        backend = SimpleNamespace(_cuda_allocation_sizes=())
        guarded = aot._GuardedForwardCall(
            function=lambda owner, name=name: run_transient(owner, name),
            guards=SimpleNamespace(check=lambda args: True),
            backend=backend,
        )
        return aot.BoundForward(artifact=guarded, owner=object(), cache_hit=True)

    monkeypatch.setattr(capture, "ForwardCache", _make_bound_cache(make_bound))
    session = SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext)
    functions = {name: (lambda: None) for name in ("a", "b")}
    signatures = {name: SimpleNamespace(kind="decode") for name in functions}

    capture.capture_forwards(
        functions, signatures, session=session, device="cuda:0", stream=stream, pool=(0, 7),
    )
    assert events == [
        ("phase_gc", 2),
        ("capture", "a"),
        ("retire_gc", 1),
        ("capture", "b"),
        ("retire_gc", 1),
        ("phase_gc", 2),
    ]

    # Non-CUDA devices must not query torch.cuda.memory_allocated.
    def reject_cpu(device):
        raise AssertionError(f"unexpected memory_allocated call for {device!r}")

    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", reject_cpu)
    capture.capture_forwards(
        {"cpu_only": lambda: None},
        {"cpu_only": SimpleNamespace(kind="other")},
        session=session,
        device="cpu",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )


def test_capture_forwards_before_run_allocation_does_not_trigger_gc_escalation(monkeypatch):
    events = []
    allocated = [4096]
    monkeypatch.setattr(aot, "release_unused", lambda *, generation=2: events.append(("retire_gc", generation)))
    monkeypatch.setattr(capture, "release_unused", lambda *, generation=2: events.append(("phase_gc", generation)))
    monkeypatch.setattr(
        host_memory,
        "release_unused",
        lambda *, generation=2: events.append(("escalate_gc", generation)),
    )
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda device: allocated[0])
    monkeypatch.setattr(
        capture.torch.cuda,
        "memory_snapshot",
        lambda **kwargs: pytest.fail("before_run allocation must not trigger snapshot or GC escalation"),
    )

    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    _stub_capture_env(monkeypatch, stream)

    def before_run(name):
        # Persistent allocation performed by before_run stays live across capture.
        allocated[0] += 8192
        events.append(("before_run", name))

    session = SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext)
    functions = {
        name: (lambda name=name: events.append(("capture", name)))
        for name in ("a", "b")
    }
    signatures = {name: SimpleNamespace(kind="decode") for name in functions}

    capture.capture_forwards(
        functions,
        signatures,
        session=session,
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
        before_run=before_run,
    )
    assert ("escalate_gc", 1) not in events
    assert ("escalate_gc", 2) not in events
    assert events.count(("capture", "a")) == 2  # warmup + capture
    assert events.count(("capture", "b")) == 2


def test_capture_forwards_non_graph_pool_growth_skips_gc_escalation(monkeypatch):
    events = []
    allocated = [4096]
    pool_id = (0, 11)
    other_pool_id = (0, 99)

    monkeypatch.setattr(capture, "release_unused", lambda *, generation=2: events.append(("phase_gc", generation)))
    monkeypatch.setattr(
        host_memory,
        "release_unused",
        lambda *, generation=2: events.append(("escalate_gc", generation)),
    )
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda device: allocated[0])
    monkeypatch.setattr(
        capture.torch.cuda,
        "memory_snapshot",
        lambda include_traces=False: [
            {
                "device": 0,
                "segment_pool_id": pool_id,
                "blocks": [{"state": "inactive", "size": 65536, "requested_size": 65536}],
            },
            {
                "device": 0,
                "segment_pool_id": other_pool_id,
                "blocks": [{"state": "active_allocated", "size": 16384, "requested_size": 16384}],
            },
        ],
    )

    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    _stub_capture_env(monkeypatch, stream)

    def run_fn():
        allocated[0] += 16384
        events.append("capture")

    session = SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext)
    capture.capture_forwards(
        {"a": run_fn},
        {"a": SimpleNamespace(kind="decode")},
        session=session,
        device=0,
        stream=stream,
        pool=pool_id,
        compile_decoder=False,
    )
    assert events == ["capture", "capture"]  # warmup + capture, zero GC escalation


@pytest.mark.parametrize(
    ("trim_cublas", "expected_escalation"),
    [
        (False, []),
        (True, [("escalate_gc", 1), ("escalate_gc", 2)]),
    ],
)
def test_capture_forwards_cublas_workspace_block_filtered_only_when_trim_cublas_false(
    monkeypatch, trim_cublas, expected_escalation
):
    events = []
    allocated = [4096]
    ws_size = 32 << 20
    pool_id = (0, 17)
    ws_pool_id = (0, 18)

    monkeypatch.setattr(capture, "release_unused", lambda *, generation=2: events.append(("phase_gc", generation)))
    monkeypatch.setattr(
        host_memory,
        "release_unused",
        lambda *, generation=2: events.append(("escalate_gc", generation)),
    )
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 2 * host_memory._HEADROOM_BYTES)
    monkeypatch.setattr(host_memory, "_swap_thrash_guarded", lambda: False)
    monkeypatch.setattr(capture, "_cublas_workspace_sizes", lambda: {ws_size})
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda device: allocated[0])
    monkeypatch.setattr(
        capture.torch.cuda,
        "memory_snapshot",
        lambda include_traces=False: [
            {
                "device": 0,
                "segment_pool_id": pool_id,
                "blocks": [
                    {
                        "state": "active_allocated",
                        # Rounded allocator block size can exceed exact cuBLAS requested_size.
                        "size": ws_size + 512,
                        "requested_size": ws_size,
                    }
                ],
            }
        ],
    )

    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    _stub_capture_env(monkeypatch, stream)

    warmup_storage = None
    if trim_cublas:
        warmup_storage = SimpleNamespace(
            transient=nullcontext,
            graph_pool=SimpleNamespace(id=pool_id),
            _cublas_workspace_pool=SimpleNamespace(id=ws_pool_id),
            cublas_workspace_pool=lambda: SimpleNamespace(id=ws_pool_id),
        )

    def run_fn():
        allocated[0] += ws_size

    session = SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext)
    capture.capture_forwards(
        {"a": run_fn},
        {"a": SimpleNamespace(kind="decode")},
        session=session,
        device="cuda:0",
        stream=stream,
        pool=pool_id,
        warmup_storage=warmup_storage,
        compile_decoder=False,
    )
    assert events == expected_escalation


@pytest.mark.parametrize(
    ("compile_decoder", "promote_gen", "expected_events"),
    [
        # Uncompiled capture (collected_generation=None): gen-1 cycle clears at gen-1;
        # gen-2 cycle escalates gen-1 -> gen-2.
        (
            False,
            0,
            [
                ("capture", "a"),
                ("escalate_gc", 1),
                ("capture", "b"),
            ],
        ),
        (
            False,
            1,
            [
                ("capture", "a"),
                ("escalate_gc", 1),
                ("escalate_gc", 2),
                ("capture", "b"),
            ],
        ),
        # Compiled capture: retire_after_capture already runs gen-1 (#1520).
        # Gen-1 cycle is already reclaimed during retirement (zero extra escalation);
        # gen-2 cycle skips duplicate gen-1 and escalates straight to gen-2.
        (
            True,
            0,
            [
                ("phase_gc", 2),
                ("capture", "a"),
                ("retire_gc", 1),
                ("capture", "b"),
                ("retire_gc", 1),
                ("phase_gc", 2),
            ],
        ),
        (
            True,
            1,
            [
                ("phase_gc", 2),
                ("capture", "a"),
                ("retire_gc", 1),
                ("escalate_gc", 2),
                ("capture", "b"),
                ("retire_gc", 1),
                ("phase_gc", 2),
            ],
        ),
    ],
)
def test_capture_forwards_escalates_gc_when_promoted_cycle_pins_allocation(
    monkeypatch, compile_decoder, promote_gen, expected_events
):
    class _PinnedPayload:
        pass

    events = []
    pinned_refs = []
    allocated_at_capture_start = {}
    in_capture_phase = [False]

    def fake_memory_allocated(device):
        live = sum(1 for ref in pinned_refs if ref() is not None)
        return 1024 + live * 4096

    def track_retire_gc(*, generation=2):
        events.append(("retire_gc", generation))
        gc.collect(generation)

    def track_phase_gc(*, generation=2):
        events.append(("phase_gc", generation))
        gc.collect(generation)

    def track_escalate_gc(*, generation=2):
        events.append(("escalate_gc", generation))
        gc.collect(generation)

    monkeypatch.setattr(aot, "release_unused", track_retire_gc)
    monkeypatch.setattr(capture, "release_unused", track_phase_gc)
    monkeypatch.setattr(host_memory, "release_unused", track_escalate_gc)
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 2 * host_memory._HEADROOM_BYTES)
    monkeypatch.setattr(host_memory, "_swap_thrash_guarded", lambda: False)
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", fake_memory_allocated)

    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    _stub_capture_env(monkeypatch, stream)

    def mark_capture_phase(graph, **kwargs):
        in_capture_phase[0] = True
        return nullcontext()

    monkeypatch.setattr(capture.torch.cuda, "graph", mark_capture_phase)

    def run_forward(name):
        if not in_capture_phase[0]:
            return
        allocated_at_capture_start[name] = fake_memory_allocated("cuda:0")
        events.append(("capture", name))
        if name == "a":
            payload = _PinnedPayload()
            pinned_refs.append(weakref.ref(payload))
            # Dynamic heap type participates in a self-cycle (__mro__ contains cls);
            # collecting promote_gen while live promotes the cycle to promote_gen + 1.
            leaked = type("_PinnedBinding", (), {"payload": payload})()
            gc.collect(promote_gen)
            assert leaked.payload is payload

    def make_bound(name):
        backend = SimpleNamespace(_cuda_allocation_sizes=())
        guarded = aot._GuardedForwardCall(
            function=lambda owner, name=name: run_forward(name),
            guards=SimpleNamespace(check=lambda args: True),
            backend=backend,
        )
        return aot.BoundForward(artifact=guarded, owner=object(), cache_hit=True)

    monkeypatch.setattr(capture, "ForwardCache", _make_bound_cache(make_bound))
    session = SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext)
    functions = {name: (lambda name=name: run_forward(name)) for name in ("a", "b")}
    signatures = {name: SimpleNamespace(kind="decode") for name in functions}

    was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        capture.capture_forwards(
            functions,
            signatures,
            session=session,
            device="cuda:0",
            stream=stream,
            pool=None,
            compile_decoder=compile_decoder,
        )
    finally:
        gc.collect()
        if was_enabled:
            gc.enable()

    assert len(pinned_refs) == 1
    assert allocated_at_capture_start == {"a": 1024, "b": 1024}
    assert events == expected_events


def test_capture_forwards_respects_swap_thrash_guard_on_pinned_gen2_cycle(monkeypatch):
    events = []
    allocated = [1024]

    monkeypatch.setattr(aot, "release_unused", lambda *, generation=2: events.append(("retire_gc", generation)))
    monkeypatch.setattr(capture, "release_unused", lambda *, generation=2: events.append(("phase_gc", generation)))
    monkeypatch.setattr(
        host_memory,
        "release_unused",
        lambda *, generation=2: events.append(("escalate_gc", generation)),
    )
    monkeypatch.setattr(host_memory, "available_bytes", lambda: host_memory._HEADROOM_BYTES - 1)
    monkeypatch.setattr(host_memory, "_swap_thrash_guarded", lambda: True)
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda device: allocated[0])

    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    _stub_capture_env(monkeypatch, stream)

    def make_bound(name):
        def run_fn(owner):
            allocated[0] += 4096
            events.append(("capture", name))

        backend = SimpleNamespace(_cuda_allocation_sizes=())
        guarded = aot._GuardedForwardCall(
            function=run_fn,
            guards=SimpleNamespace(check=lambda args: True),
            backend=backend,
        )
        return aot.BoundForward(artifact=guarded, owner=object(), cache_hit=True)

    monkeypatch.setattr(capture, "ForwardCache", _make_bound_cache(make_bound))
    session = SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext)
    functions = {"a": lambda: None}
    signatures = {"a": SimpleNamespace(kind="decode")}

    # Compiled capture: retire_after_capture already ran gen-1; under swap-thrash guard,
    # release_pinned_capture must neither repeat gen-1 nor run gen-2.
    capture.capture_forwards(
        functions, signatures, session=session, device="cuda:0", stream=stream, pool=None,
    )
    assert events == [
        ("phase_gc", 2),
        ("capture", "a"),
        ("retire_gc", 1),
        ("phase_gc", 2),
    ]

    # Uncompiled capture under swap-thrash guard: runs gen-1 once, suppresses gen-2.
    events.clear()
    allocated[0] = 1024
    capture.capture_forwards(
        {"a": lambda: allocated.__setitem__(0, allocated[0] + 4096)},
        signatures,
        session=session,
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )
    assert events == [("escalate_gc", 1)]


def test_capture_forwards_skips_redundant_post_loop_gen2_when_final_graph_ran_gen2(monkeypatch):
    events = []
    allocated = [1024]

    monkeypatch.setattr(aot, "release_unused", lambda *, generation=2: events.append(("retire_gc", generation)))
    monkeypatch.setattr(capture, "release_unused", lambda *, generation=2: events.append(("phase_gc", generation)))
    monkeypatch.setattr(
        host_memory,
        "release_unused",
        lambda *, generation=2: events.append(("escalate_gc", generation)),
    )
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 2 * host_memory._HEADROOM_BYTES)
    monkeypatch.setattr(host_memory, "_swap_thrash_guarded", lambda: False)
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda device: allocated[0])

    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    _stub_capture_env(monkeypatch, stream)

    def make_bound(name):
        def run_fn(owner):
            events.append(("capture", name))
            if name == "b":
                allocated[0] += 4096

        backend = SimpleNamespace(_cuda_allocation_sizes=())
        guarded = aot._GuardedForwardCall(
            function=run_fn,
            guards=SimpleNamespace(check=lambda args: True),
            backend=backend,
        )
        return aot.BoundForward(artifact=guarded, owner=object(), cache_hit=True)

    monkeypatch.setattr(capture, "ForwardCache", _make_bound_cache(make_bound))
    session = SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext)
    functions = {name: (lambda: None) for name in ("a", "b")}
    signatures = {name: SimpleNamespace(kind="decode") for name in functions}

    capture.capture_forwards(
        functions, signatures, session=session, device="cuda:0", stream=stream, pool=None,
    )
    # Final graph "b" ran gen-2 via release_pinned_capture, so post-loop phase_gc is skipped.
    assert events == [
        ("phase_gc", 2),
        ("capture", "a"),
        ("retire_gc", 1),
        ("capture", "b"),
        ("retire_gc", 1),
        ("escalate_gc", 2),
    ]


def test_capture_forwards_composite_retirement_deduplicates_gen1_before_gen2(monkeypatch):
    events = []
    allocated = [1024]

    monkeypatch.setattr(aot, "release_unused", lambda *, generation=2: events.append(("retire_gc", generation)))
    monkeypatch.setattr(capture, "release_unused", lambda *, generation=2: events.append(("phase_gc", generation)))
    monkeypatch.setattr(
        host_memory,
        "release_unused",
        lambda *, generation=2: events.append(("escalate_gc", generation)),
    )
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 2 * host_memory._HEADROOM_BYTES)
    monkeypatch.setattr(host_memory, "_swap_thrash_guarded", lambda: False)
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda device: allocated[0])

    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    _stub_capture_env(monkeypatch, stream)

    def make_composite(name):
        def run_stage(owner):
            events.append(("capture", name))
            allocated[0] += 4096

        backend = SimpleNamespace(_cuda_allocation_sizes=())
        guarded = aot._GuardedForwardCall(
            function=run_stage,
            guards=SimpleNamespace(check=lambda args: True),
            backend=backend,
        )
        bound = aot.BoundForward(artifact=guarded, owner=object(), cache_hit=True)
        stage = aot.CompiledStage(key=f"{name}_s0", forward=object(), example_args=None)
        return aot.CompiledCompositeForward(
            owner=object(),
            stages=(stage,),
            templates={stage.template_key: bound},
            cache_hit=True,
            capture_allocation_sizes=(),
        )

    monkeypatch.setattr(capture, "ForwardCache", _make_bound_cache(make_composite))
    session = SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext)
    functions = {"comp": lambda: None}
    signatures = {"comp": SimpleNamespace(kind="prefill")}

    capture.capture_forwards(
        functions, signatures, session=session, device="cuda:0", stream=stream, pool=None,
    )
    assert events == [
        ("phase_gc", 2),
        ("capture", "comp"),
        ("retire_gc", 1),
        ("escalate_gc", 2),
    ]
