# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Collective wait limits and capture scopes across prepared forwards."""

from collections import namedtuple
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from ignition.preparation import capture
from ignition.preparation.collectives import WARMUP_SPIN_LIMIT

Adapter = namedtuple("Adapter", ["capture"])


@pytest.fixture
def capture_stream(monkeypatch):
    stream = SimpleNamespace(wait_stream=lambda value: None)
    warm = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    monkeypatch.setattr(capture.torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(capture, "_warmup_stream", lambda device: warm)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda stream, device: None)
    monkeypatch.setattr(capture, "_track_capture_min_compute_sms", lambda: nullcontext({}))
    monkeypatch.setattr(capture.torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(capture.torch.cuda, "CUDAGraph", lambda: "graph")
    monkeypatch.setattr(capture.torch.cuda, "graph", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(capture.torch.cuda, "mem_get_info", lambda device: (1024, 2048))
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(capture.torch.cuda, "memory_reserved", lambda device: 0)
    return stream


@pytest.mark.parametrize("select, warm_limits, order", [
    pytest.param(lambda a, b: None, (20, 30), ["run"], id="none"),
    pytest.param(lambda a, b: a, (WARMUP_SPIN_LIMIT, 30), ["+a", "run", "-a"], id="single"),
    pytest.param(lambda a, b: Adapter(a.capture), (20, 30), ["+a", "run", "-a"], id="namedtuple-runtime"),
    pytest.param(lambda a, b: (a, b), (WARMUP_SPIN_LIMIT, WARMUP_SPIN_LIMIT),
                 ["+a", "+b", "run", "-b", "-a"], id="pair"),
    pytest.param(lambda a, b: (None, b), (20, WARMUP_SPIN_LIMIT), ["+b", "run", "-b"], id="optional"),
    pytest.param(lambda a, b: [b, None, a], (WARMUP_SPIN_LIMIT, WARMUP_SPIN_LIMIT),
                 ["+b", "+a", "run", "-a", "-b"], id="list"),
    pytest.param(lambda a, b: (a, b, None, a), (WARMUP_SPIN_LIMIT, WARMUP_SPIN_LIMIT),
                 ["+a", "+b", "run", "-b", "-a"], id="shared-runtime"),
    pytest.param(lambda a, b: (), (20, 30), ["run"], id="empty"),
])
def test_collective_waits_and_capture_order(monkeypatch, capture_stream, select, warm_limits, order):
    events = []

    def runtime(name, limit):
        @contextmanager
        def scope(*, stream):
            assert stream is capture_stream
            assert (a.spin_limit, b.spin_limit) == (20, 30)
            events.append("+" + name)
            try:
                yield
            finally:
                events.append("-" + name)

        return SimpleNamespace(spin_limit=limit, capture=scope)

    a, b = runtime("a", 20), runtime("b", 30)

    def forward():
        events.append("run")

    forward.prepare_capture = lambda: 0
    forward.capture_allocation_sizes = ()
    forward.retire_after_capture = lambda: None

    class Cache:
        def __init__(self, **kwargs):
            pass

        def prepare_many(self, functions, signatures, **kwargs):
            assert (a.spin_limit, b.spin_limit) == warm_limits
            return functions

    coordinator = SimpleNamespace(spans_hosts=True, ranks=(0, 1), group=None, barrier=lambda name, ranks: None)
    monkeypatch.setattr(capture, "ForwardCache", Cache)
    monkeypatch.setattr(capture.torch.distributed, "all_gather_object", lambda out, obj, group=None: out.__setitem__(slice(None), [obj] * len(out)))
    functions = {"decode": forward, "prefill": forward}
    graphs, _ = capture.capture_forwards(functions, {name: SimpleNamespace(kind=name) for name in functions},
        session=SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext),
        device="cpu", stream=capture_stream, pool=None, collective=select(a, b), coordinator=coordinator)
    assert graphs == {"decode": "graph", "prefill": "graph"}
    assert events == order * 2
    assert (a.spin_limit, b.spin_limit) == (20, 30)


@pytest.mark.parametrize("collective", [
    "", "roce", b"", bytearray(), {1}, (item for item in ()), object(), Adapter(None),
    (SimpleNamespace(capture=nullcontext), None, SimpleNamespace(capture=False)),
], ids=["empty-string", "string", "bytes", "bytearray", "set", "generator", "missing-capture", "bad-adapter", "bad-member"])
def test_invalid_collective_rejected_before_compilation(monkeypatch, collective):
    def unexpected_warmup(device):
        pytest.fail("invalid collective reached warmup stream setup")

    monkeypatch.setattr(capture, "_warmup_stream", unexpected_warmup)
    with pytest.raises(TypeError, match="collective.*capture"):
        capture.capture_forwards({"decode": lambda: None}, {"decode": SimpleNamespace(kind="decode")},
            session=SimpleNamespace(), device="cpu", stream=None, pool=None, collective=collective)


def test_failed_compiled_warmup_restores_collective_limits(monkeypatch, capture_stream):
    a = SimpleNamespace(spin_limit=20, capture=nullcontext)
    b = SimpleNamespace(spin_limit=30, capture=nullcontext)
    error = RuntimeError("compiled warmup failed")

    def prepare_many(functions, signatures, **kwargs):
        assert (a.spin_limit, b.spin_limit) == (WARMUP_SPIN_LIMIT, WARMUP_SPIN_LIMIT)
        raise error

    monkeypatch.setattr(capture, "ForwardCache", lambda **kwargs: SimpleNamespace(prepare_many=prepare_many))
    with pytest.raises(RuntimeError) as raised:
        capture.capture_forwards({"decode": lambda: None}, {"decode": SimpleNamespace(kind="decode")},
            session=SimpleNamespace(namespace=SimpleNamespace(to_dict=dict)), device="cpu",
            stream=capture_stream, pool=None, collective=(a, b), coordinator=SimpleNamespace(spans_hosts=True))
    assert raised.value is error
    assert (a.spin_limit, b.spin_limit) == (20, 30)


@pytest.mark.parametrize("failure", ["enter", "forward"])
def test_capture_unwinds_entered_collectives(capture_stream, failure):
    events = []
    error = RuntimeError(failure)

    @contextmanager
    def scope(name):
        events.append("+" + name)
        if name == "c" and failure == "enter":
            raise error
        try:
            yield
        finally:
            events.append("-" + name)

    def runtime(name):
        return SimpleNamespace(capture=lambda *, stream: scope(name))

    def forward():
        if events:
            events.append("run")
            raise error

    session = SimpleNamespace(capture=lambda: scope("session"))
    with pytest.raises(RuntimeError) as raised:
        capture.capture_forwards({"decode": forward}, {}, session=session,
            device="cpu", stream=capture_stream, pool=None, compile_decoder=False,
            collective=(runtime("a"), runtime("b"), runtime("c")))
    assert raised.value is error
    middle = [] if failure == "enter" else ["+session", "run", "-session", "-c"]
    assert events == ["+a", "+b", "+c", *middle, "-b", "-a"]
