# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bounded asynchronous forward saves, atomic replacement, prefetching, and bundled cache-entry runtime patches."""

from dataclasses import dataclass
import hashlib
import multiprocessing
import os
from pathlib import Path
import shutil
import threading
import time
from types import MappingProxyType, SimpleNamespace

import pytest

from ignition import runtime_patches
from ignition.errors import PreparationError
from ignition.preparation import aot, inductor_tuning


@dataclass
class _DummyBundle:
    static_autotuners: list
    kernel_artifacts: list


class _NoDeepCopyPayload:
    def __deepcopy__(self, memo):
        raise AssertionError("deserialize_bundled_cache_entry invoked deepcopy on bundled graph payload")


class _StubBundledEntry:
    def __init__(self):
        self.guards_expr = "x > 0"
        self.sanitized_aot_config = object()
        graph = SimpleNamespace(
            payload=_NoDeepCopyPayload(),
            _triton_bundle=_DummyBundle(static_autotuners=["tuner0"], kernel_artifacts=["artifact0"]),
        )
        self.compiled_fw = SimpleNamespace(result=graph)

    def wrap_post_compile(self, args, config, runtime_metadata):
        return lambda runtime_args: ("executed", tuple(runtime_args))


def _drifted_deserialize(entry):
    return entry


def test_deserialize_bundled_cache_entry_runtime_patch_shallow_copies_and_rejects_drift():
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent('''
        from pathlib import Path
        from types import SimpleNamespace
        from dataclasses import dataclass
        from torch._functorch._aot_autograd import aot_autograd_result
        from ignition import runtime_patches
        from ignition.errors import PreparationError

        @dataclass
        class DummyBundle:
            static_autotuners: list
            kernel_artifacts: list

        class NoDeepCopyPayload:
            def __deepcopy__(self, memo):
                raise AssertionError("deserialize_bundled_cache_entry invoked deepcopy on bundled graph payload")

        class StubBundledEntry:
            def __init__(self):
                self.guards_expr = "x > 0"
                self.sanitized_aot_config = object()
                graph = SimpleNamespace(
                    payload=NoDeepCopyPayload(),
                    _triton_bundle=DummyBundle(static_autotuners=["tuner0"], kernel_artifacts=["artifact0"]),
                )
                self.compiled_fw = SimpleNamespace(result=graph)

            def wrap_post_compile(self, args, config, runtime_metadata):
                return lambda runtime_args: ("executed", tuple(runtime_args))

        source_path = Path(aot_autograd_result.__file__)
        original_disk_bytes = source_path.read_bytes()
        runtime_patches.apply()
        patched = aot_autograd_result.deserialize_bundled_cache_entry
        runtime_patches.apply()
        assert aot_autograd_result.deserialize_bundled_cache_entry is patched
        assert source_path.read_bytes() == original_disk_bytes

        entry = StubBundledEntry()
        compiled = aot_autograd_result.deserialize_bundled_cache_entry(entry)
        assert compiled(1, 2) == ("executed", (1, 2))
        assert entry.guards_expr is None
        assert entry.compiled_fw.result._triton_bundle.kernel_artifacts == ["artifact0"]
        serialized_copy = compiled.serialize()
        assert serialized_copy is not entry
        assert serialized_copy.compiled_fw is not entry.compiled_fw
        assert serialized_copy.compiled_fw.result is not entry.compiled_fw.result
        assert serialized_copy.compiled_fw.result.payload is entry.compiled_fw.result.payload
        assert serialized_copy.compiled_fw.result._triton_bundle.kernel_artifacts == []
        assert serialized_copy.compiled_fw.result._triton_bundle.static_autotuners == ["tuner0"]
    ''')
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    subprocess.run([sys.executable, "-c", code], check=True, env=env, timeout=120)

    with pytest.raises(PreparationError, match="context is missing or ambiguous"):
        runtime_patches._replace(
            _drifted_deserialize,
            (
                ("    from copy import deepcopy\n", "    pass\n"),
                ("    serializable_copy = deepcopy(entry)", "    serializable_copy = entry"),
            ),
        )


def test_write_atomic_bytes_and_cubin_materialization_close_before_unlink_and_avoid_copy2(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "copy2", lambda *args, **kwargs: pytest.fail("non-atomic shutil.copy2 fallback used"))
    target = tmp_path / "nested" / "artifact.bin"
    aot._write_atomic_bytes(target, b"initial-bytes")
    assert target.read_bytes() == b"initial-bytes"
    aot._write_atomic_bytes(target, b"replaced-bytes")
    assert target.read_bytes() == b"replaced-bytes"
    assert list(target.parent.glob("*.tmp")) == []

    # Simulate a write error and verify the temporary file handle is closed BEFORE unlink runs (required on Windows).
    real_named_temp = aot.tempfile.NamedTemporaryFile
    created_files = []

    class FailingTempWrapper:
        def __init__(self, inner):
            self._inner = inner
            self.name = inner.name
            self.closed = False
            created_files.append(self)

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, exc_type, exc, tb):
            result = self._inner.__exit__(exc_type, exc, tb)
            self.closed = self._inner.closed
            return result

        def write(self, data):
            raise OSError("simulated disk full during write")

    real_unlink = Path.unlink
    unlink_closed_states = []

    def checked_unlink(self, missing_ok=False):
        for handle in created_files:
            if Path(handle.name) == self:
                unlink_closed_states.append(handle.closed)
        return real_unlink(self, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(aot.tempfile, "NamedTemporaryFile", lambda **kw: FailingTempWrapper(real_named_temp(**kw)))
        patch.setattr(Path, "unlink", checked_unlink)
        with pytest.raises(OSError, match="simulated disk full"):
            aot._write_atomic_bytes(target, b"corrupt-partial")

    assert unlink_closed_states == [True]
    assert target.read_bytes() == b"replaced-bytes"
    assert list(target.parent.glob("*.tmp")) == []

    # Verify _materialize_selected_cubin also writes atomically when target is missing or stale and cleans up on error.
    cubin_path = tmp_path / "kernels" / "selected.cubin"
    result = SimpleNamespace(
        kernel=SimpleNamespace(cubin_raw=b"cubin-v1", cubin_path=str(cubin_path)),
        reload_cubin_path=lambda: None,
    )
    inductor_tuning._materialize_selected_cubin(result)
    assert cubin_path.read_bytes() == b"cubin-v1"
    result.kernel.cubin_raw = b"cubin-v2"
    inductor_tuning._materialize_selected_cubin(result)
    assert cubin_path.read_bytes() == b"cubin-v2"
    assert list(cubin_path.parent.glob("*.tmp")) == []


def test_bounded_save_queue_backpressure_limits_in_flight_serialized_buffers(tmp_path, monkeypatch):
    entered_writes = threading.Event()
    release_first_write = threading.Event()
    release_all_writes = threading.Event()
    lock = threading.Lock()
    active_writes = 0
    serialize_order = []
    real_write = aot._write_compiled_with_digest

    def gated_write(target, data):
        nonlocal active_writes
        with lock:
            active_writes += 1
            if active_writes == 2:
                entered_writes.set()
        if target.endswith("f0.bin"):
            assert release_first_write.wait(timeout=10)
        else:
            assert release_all_writes.wait(timeout=10)
        return real_write(target, data)

    def make_torch_artifact(label, payload, *, fail_serialize=False):
        def serialize_cls(cls, instance):
            if fail_serialize:
                raise ValueError(f"serialize failed for {label}")
            serialize_order.append(label)
            return SimpleNamespace(serialized_data=payload)

        cls = type(
            f"TorchArtifact_{label}",
            (),
            {
                "__module__": "torch._dynamo.aot_compile",
                "serialize": classmethod(serialize_cls),
            },
        )
        return cls()

    monkeypatch.setattr(aot, "_write_compiled_with_digest", gated_write)
    payloads = {name: f"payload-{name}".encode() * 32 for name in ("f0", "f1", "f2")}

    with aot._BoundedSaveQueue(max_workers=2, max_pending=2) as queue:
        producer_done = threading.Event()
        producer_error = []

        def producer():
            try:
                for name in ("f0", "f1", "f2"):
                    queue.submit(make_torch_artifact(name, payloads[name]), tmp_path / f"{name}.bin")
            except BaseException as exc:  # pragma: no cover
                producer_error.append(exc)
            finally:
                producer_done.set()

        thread = threading.Thread(target=producer)
        thread.start()
        assert entered_writes.wait(timeout=10)
        # Give producer thread time to reach the 3rd submit: semaphore MUST block before f2 calls serialize().
        time.sleep(0.08)
        assert serialize_order == ["f0", "f1"]
        assert not producer_done.is_set()

        release_first_write.set()
        deadline = time.monotonic() + 10.0
        while serialize_order != ["f0", "f1", "f2"]:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        release_all_writes.set()
        thread.join(timeout=10)
        assert not producer_error
        digests = queue.drain()

    for name, expected in payloads.items():
        path = tmp_path / f"{name}.bin"
        assert path.read_bytes() == expected
        assert digests[str(path)] == hashlib.sha256(expected).hexdigest()

    # Verify serialize() failure releases its permit immediately without deadlocking subsequent submissions.
    monkeypatch.setattr(aot, "_write_compiled_with_digest", real_write)
    with aot._BoundedSaveQueue(max_workers=1, max_pending=1) as single_queue:
        with pytest.raises(ValueError, match="serialize failed for bad"):
            single_queue.submit(make_torch_artifact("bad", b"x", fail_serialize=True), tmp_path / "bad.bin")
        single_queue.submit(make_torch_artifact("ok", b"recovered"), tmp_path / "ok.bin")
        saved = single_queue.drain()
        assert (tmp_path / "ok.bin").read_bytes() == b"recovered"
        assert saved[str(tmp_path / "ok.bin")] == hashlib.sha256(b"recovered").hexdigest()


def test_byte_prefetcher_lazy_executor_and_prefetched_contextvar_scoping(tmp_path, monkeypatch):
    with aot._BytePrefetcher([]) as empty:
        assert empty._executor is None
        assert empty.pop("missing") is None

    first = tmp_path / "first.bin"
    nested = tmp_path / "nested.bin"
    first.write_bytes(b"outer-bytes")
    nested.write_bytes(b"nested-bytes")
    seen_streams = []

    class FakeArtifact:
        def guard_check(self, bound):
            return bound is owner

        def __call__(self, bound):
            raise aot._BindingsChecked

    def fake_load_compiled(file):
        payload = file.read()
        seen_streams.append(payload)
        if payload == b"outer-bytes":
            assert aot._PREFETCHED_ARTIFACT_BYTES.get() is None
            cache._load(owner, nested)
        return FakeArtifact()

    owner = SimpleNamespace()
    monkeypatch.setattr("torch.compiler.load_compiled_function", fake_load_compiled)
    monkeypatch.setattr("ignition.preparation.aot.release_unused", lambda **_: None)
    cache = aot.ForwardCache.__new__(aot.ForwardCache)
    cache.device = "cpu"
    cache.options = {}

    with aot._BytePrefetcher([("first", first), ("gone", tmp_path / "gone.bin")]) as prefetcher:
        assert prefetcher._executor is not None
        token = aot._PREFETCHED_ARTIFACT_BYTES.set(prefetcher.pop("first"))
        try:
            cache._load(owner, first)
            assert aot._PREFETCHED_ARTIFACT_BYTES.get() is None
        finally:
            aot._PREFETCHED_ARTIFACT_BYTES.reset(token)
        assert aot._PREFETCHED_ARTIFACT_BYTES.get() is None
        assert prefetcher.pop("gone") is None
    assert seen_streams == [b"outer-bytes", b"nested-bytes"]


class _Forward:
    def __init__(self, variant):
        self.compilation_variant = variant


class _CompilerMetadata:
    pass


class _Artifact:
    def __init__(self, execute):
        from inspect import signature
        from torch._dynamo.guards import GuardManagerWrapper

        backend = aot.StorageBackend.__new__(aot.StorageBackend)
        backend.artifact = SimpleNamespace(inner_fn=SimpleNamespace(compiled_fn=execute))
        backend._serialized_artifact = b"portable backend"
        backend._cuda_allocation_sizes = ()
        backend._tuning_frozen = False
        guards = SimpleNamespace(
            check=lambda arguments: isinstance(arguments["forward"], _Forward),
            check_verbose=lambda arguments: "forward type differs",
        )
        self._artifacts = SimpleNamespace(
            signature=signature(lambda forward: None),
            runtime_env=SimpleNamespace(closure=()),
            guard_manager=GuardManagerWrapper(root=guards),
            compiled_fn=backend,
            guards_state=b"portable guards",
            compiler_graph=_CompilerMetadata(),
        )
        self.fn = execute

    def __call__(self, owner):
        self.fn(owner)


def _post_warm_failure_rank(rank, store, root, fail_target, fail_step, outcome):
    from concurrent.futures import Future
    from contextlib import nullcontext
    from datetime import timedelta
    import torch
    import torch.distributed as dist
    from ignition.preparation import compile_pool

    try:
        class Pool:
            workers = 1

            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def submit(self, forward, path):
                Path(path).write_text("compiled")
                future = Future()
                future.set_result(None)
                return future

        class Selections(inductor_tuning.InductorSelections):
            def register(self, bound):
                state = bound.artifact._artifacts
                self.forwards[id(bound)] = state.compiled_fn, state.compiler_graph, {}

            def freeze(self, bound):
                if rank == 0 and fail_step == "freeze" and bound.owner.name == fail_target:
                    raise RuntimeError(f"injected freeze failure on {fail_target}")
                self.forwards[id(bound)][0]._tuning_frozen = True

        compile_pool.CompilePool = Pool
        compile_pool.compiler_resources = lambda *args, **kwargs: compile_pool.CompilerResources(
            1, 128 << 30, 16, 32 << 30, 8 << 30
        )
        inductor_tuning.InductorSelections = Selections
        torch.cuda.current_stream = lambda device: SimpleNamespace(synchronize=lambda: None)
        aot._guard_code_cache = lambda path: nullcontext()
        aot.ForwardCache._allocation_sizes = lambda self, path: ()

        def load(self, forward, path, required=False, before_run=None):
            artifact = _Artifact(lambda owner: None)

            def save(target):
                if rank == 0 and fail_step == "save" and forward.name == fail_target:
                    raise OSError(f"injected save failure on {fail_target}")

            artifact.save_compiled_function = save
            return aot.BoundForward(artifact, forward, True)

        aot.ForwardCache._load = load
        dist.init_process_group(
            "gloo", init_method=f"file://{store}", rank=rank, world_size=2, timeout=timedelta(seconds=20)
        )
        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache.root, cache.device, cache.headroom_bytes = Path(root), "cpu", 0
        cache.options, cache.compile_workers, cache.lock_gpu_clocks = MappingProxyType({}), 1, False

        functions = {}
        for name in ("f0", "f1", "f2"):
            variant = f"rank{rank}" if name == fail_target else "shared"
            forward = _Forward(variant)
            forward.name = name
            functions[name] = forward
        signatures = {name: name for name in functions}
        coordinator = SimpleNamespace(
            group=dist.group.WORLD,
            ranks=(0, 1),
            spans_hosts=False,
            hosts=("host", "host"),
            local_ranks=2,
            barrier=lambda key, ranks: dist.monitored_barrier(group=dist.group.WORLD),
        )
        try:
            cache._prepare_ranks(
                functions,
                signatures,
                coordinator,
                progress=None,
                materialize=lambda: None,
                warmup=nullcontext,
                before_run=None,
            )
            outcome.put((rank, ("ok", None)))
        except RuntimeError as error:
            outcome.put((rank, ("error", str(error))))
    except Exception:
        import traceback

        outcome.put((rank, ("unexpected", traceback.format_exc())))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("fail_target,fail_step", [
    ("f0", "freeze"),
    ("f0", "save"),
    ("f2", "freeze"),
    ("f2", "save"),
])
def test_pipelined_post_warm_failures_propagate_across_all_ranks(tmp_path, fail_target, fail_step):
    context = multiprocessing.get_context("spawn")
    root = tmp_path / "forwards"
    root.mkdir()
    outcome = context.Queue()
    processes = [
        context.Process(
            target=_post_warm_failure_rank,
            args=(rank, tmp_path / "store", root, fail_target, fail_step, outcome),
        )
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    try:
        results = dict(outcome.get(timeout=60) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        expected_detail = f"injected {fail_step} failure on {fail_target}"
        for rank in (0, 1):
            kind, detail = results[rank]
            assert kind == "error", f"rank {rank} did not raise RuntimeError: {detail}"
            assert "Inductor preparation failed across ranks" in detail
            assert expected_detail in detail
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
