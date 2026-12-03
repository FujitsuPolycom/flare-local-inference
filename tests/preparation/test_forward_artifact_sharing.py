# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ranks compile each forward variant once on its host, and separate hosts share bounded verified slabs."""

import hashlib
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


def _rank(rank, world, store, home, owned, outcome):
    import torch.distributed as dist

    from ignition.preparation.aot import _share_artifacts

    # Each rank's working directory stands in for its host's disk; artifact paths are identical.
    os.chdir(home)
    try:
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        _share_artifacts(owned, dist.group.WORLD, tuple(range(world)))
        outcome.put((rank, {path: Path(path).read_bytes() for path in ("forwards/a.bin", "forwards/b.bin")}))
        dist.destroy_process_group()
    except Exception as error:  # noqa: BLE001 - The parent reports every rank's failure.
        outcome.put((rank, repr(error)))


def test_each_variant_compiles_on_the_least_loaded_rank_that_binds_it():
    from ignition.preparation.aot import _variant_compilers

    shared = [{name: "shared" for name in "abcdef"}] * 4
    assert list(_variant_compilers(shared).values()) == [0, 1, 2, 3, 0, 1]
    # Rank zero samples; its peers consume, so neither variant compiles on a rank that cannot bind it.
    sampled = [{"decode": "sample", "resume": "sample"}] + [{"decode": "consume", "resume": "consume"}] * 3
    assert _variant_compilers(sampled) == {("decode", "sample"): 0, ("decode", "consume"): 1,
                                           ("resume", "sample"): 0, ("resume", "consume"): 2}


def test_every_rank_receives_what_it_lacks_from_the_rank_that_compiled_it(tmp_path):
    context = multiprocessing.get_context("spawn")
    homes = [tmp_path / f"host{rank}" for rank in range(3)]
    for home in homes:
        (home / "forwards").mkdir(parents=True)
    (homes[0] / "forwards/a.bin").write_bytes(b"compiled a")
    (homes[1] / "forwards/b.bin").write_bytes(b"compiled b")
    # Rank two compiled nothing, already holds a, and holds a stale b.
    (homes[2] / "forwards/a.bin").write_bytes(b"compiled a")
    (homes[2] / "forwards/b.bin").write_bytes(b"stale b")
    owned = [["forwards/a.bin"], ["forwards/b.bin"], []]
    outcome = context.Queue()
    processes = [context.Process(target=_rank, args=(rank, 3, tmp_path / "store", homes[rank], owned, outcome))
                 for rank in range(3)]
    for process in processes:
        process.start()
    results = dict(outcome.get(timeout=60) for _ in processes)
    for process in processes:
        process.join(timeout=60)
    expected = {"forwards/a.bin": b"compiled a", "forwards/b.bin": b"compiled b"}
    assert results == {rank: expected for rank in range(3)}


def _rank_distinct_roots(rank, world, store, cache_root, owned, outcome):
    import torch.distributed as dist

    from ignition.preparation.aot import _share_artifacts

    try:
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        _share_artifacts(owned, dist.group.WORLD, tuple(range(world)), root=cache_root)
        outcome.put((rank, {name: (cache_root / name).read_bytes() for name in ("a.bin", "b.bin")}))
        dist.destroy_process_group()
    except Exception as error:  # noqa: BLE001 - The parent reports every rank's failure.
        outcome.put((rank, repr(error)))


def test_share_artifacts_resolves_relative_paths_against_each_hosts_own_root(tmp_path):
    context = multiprocessing.get_context("spawn")
    roots = [tmp_path / "alice_cache" / "forwards", tmp_path / "bob_cache" / "forwards"]
    for root in roots:
        root.mkdir(parents=True)
    (roots[0] / "a.bin").write_bytes(b"host-a")
    (roots[1] / "b.bin").write_bytes(b"host-b")
    owned = [["a.bin"], ["b.bin"]]
    outcome = context.Queue()
    processes = [context.Process(target=_rank_distinct_roots,
                                 args=(rank, 2, tmp_path / "store", roots[rank], owned, outcome))
                 for rank in range(2)]
    for process in processes:
        process.start()
    results = dict(outcome.get(timeout=60) for _ in processes)
    for process in processes:
        process.join(timeout=60)
        assert process.exitcode == 0
    expected = {"a.bin": b"host-a", "b.bin": b"host-b"}
    assert results == {0: expected, 1: expected}


def test_share_hash_workers_scales_by_local_ranks_and_validates_hosts(tmp_path, monkeypatch):
    import torch.distributed as dist
    from ignition.preparation import aot

    # 1-rank GB10 Spark (20 CPUs, 1 local rank) gets up to 8 hashing threads.
    spark_hosts = ("spark0", "spark1", "spark2", "spark3")
    assert aot._share_hash_workers(spark_hosts, 0, cpu_count=20) == 8
    # 4-rank single-host SM120 scales down by local_ranks.
    sm120_4 = ("node0",) * 4
    assert aot._share_hash_workers(sm120_4, 2, cpu_count=16) == 4
    assert aot._share_hash_workers(sm120_4, 2, cpu_count=32) == 8
    # 8-rank single-host SM120 avoids 8 x 8 = 64 concurrent disk-reader threads.
    sm120_8 = ("node0",) * 8
    assert aot._share_hash_workers(sm120_8, 5, cpu_count=32) == 4
    assert aot._share_hash_workers(sm120_8, 5, cpu_count=16) == 2
    assert aot._share_hash_workers(sm120_8, 5, cpu_count=4) == 1
    # 2-node x 8-GPU cluster also bounds each rank by its own node's 8 local ranks.
    two_node_16 = ("node0",) * 8 + ("node1",) * 8
    assert aot._share_hash_workers(two_node_16, 9, cpu_count=32) == 4
    # hosts=None defaults to local_ranks=1 and handles os.cpu_count() returning None.
    assert aot._share_hash_workers(None, 0, cpu_count=20) == 8
    assert aot._share_hash_workers(None, 0, cpu_count=0) == 1
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert aot._share_hash_workers(None, 0) == 1

    # Verify live ThreadPoolExecutor max_workers inside _share_artifacts for 1-rank vs 4-rank vs 8-rank hosts.
    for index in range(10):
        (tmp_path / f"f{index}.bin").write_bytes(f"payload-{index}".encode())
    rel_files = [f"f{index}.bin" for index in range(10)]
    observed_workers = []

    class RecordingExecutor:
        def __init__(self, max_workers):
            observed_workers.append(max_workers)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, fn, iterable):
            return [fn(item) for item in iterable]

    def run_manifest_only(hosts, cpus):
        observed_workers.clear()
        world = len(hosts)
        owned = [rel_files if rank == 0 else [] for rank in range(world)]
        calls = []

        def fake_gather(output, obj, group=None):
            calls.append(obj)
            if len(calls) == 1:
                output[0] = obj
                for rank in range(1, world):
                    output[rank] = ({}, None)
            else:
                for rank in range(world):
                    output[rank] = []

        with monkeypatch.context() as patch:
            patch.setattr(os, "cpu_count", lambda: cpus)
            patch.setattr(aot, "ThreadPoolExecutor", RecordingExecutor)
            patch.setattr(dist, "get_rank", lambda group=None: 0)
            patch.setattr(dist, "all_gather_object", fake_gather)
            aot._share_artifacts(owned, None, tuple(range(world)), root=tmp_path, hosts=hosts)
        return list(observed_workers)

    assert run_manifest_only(("spark0", "spark1"), 20) == [8]
    assert run_manifest_only(("node0",) * 4, 16) == [4]
    assert run_manifest_only(("node0",) * 8, 16) == [2]

    # Validate invalid hosts, owned length, and root-escaping relative paths (including Windows anchors).
    from pathlib import PureWindowsPath

    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    with pytest.raises(ValueError, match="owned must match ranks"):
        aot._share_artifacts([[]], None, (0, 1))
    with pytest.raises(ValueError, match="hosts must match ranks"):
        aot._share_artifacts([[], []], None, (0, 1), hosts=("node0",))
    for bare_hosts in ("ab", b"ab"):
        with pytest.raises(ValueError, match="not a bare string"):
            aot._share_artifacts([[], []], None, (0, 1), hosts=bare_hosts)
    for bad_hosts in (("", "node1"), ("   ", "node1"), (None, "node1")):
        with pytest.raises(ValueError, match="non-empty host identifiers"):
            aot._share_artifacts([[], []], None, (0, 1), hosts=bad_hosts)
    with pytest.raises(ValueError, match="relative to cache root"):
        aot._resolve_shared_path(tmp_path, "../escape.bin")
    with pytest.raises(ValueError, match="relative to cache root"):
        aot._resolve_shared_path(tmp_path, str(tmp_path / "abs.bin"))
    with monkeypatch.context() as patch:
        patch.setattr(aot, "Path", PureWindowsPath)
        win_root = PureWindowsPath(r"C:\cache\root")
        for escape in ("C:drive_rel.bin", "/escape.bin", r"\escape.bin", r"C:\abs.bin", r"\\server\share\x.bin", "../escape.bin"):
            with pytest.raises(ValueError, match="relative to cache root"):
                aot._resolve_shared_path(win_root, escape)
        assert aot._resolve_shared_path(win_root, "forwards/ok.bin") == PureWindowsPath(r"C:\cache\root\forwards\ok.bin")


def _faulty_share_rank(rank, world, store, cache_root, owned, mode, use_root, outcome):
    from datetime import timedelta
    import torch
    import torch.distributed as dist

    from ignition.preparation import aot

    if not use_root:
        os.chdir(cache_root)
    max_slab = 0
    real_zeros = torch.zeros
    real_broadcast = dist.broadcast

    def tracked_zeros(size, *args, **kwargs):
        nonlocal max_slab
        if isinstance(size, int):
            max_slab = max(max_slab, size)
        if mode == "alloc_fail" and rank == 1 and size == 1 + 1024:
            raise MemoryError("simulated slab MemoryError on rank 1")
        return real_zeros(size, *args, **kwargs)

    def maybe_corrupt_broadcast(tensor, src=0, group=None, async_op=False):
        result = real_broadcast(tensor, src=src, group=group, async_op=async_op)
        if mode == "corrupt_digest" and rank == 1 and tensor.numel() > 2:
            tensor[-1] ^= 0xFF
        return result

    aot._SHARE_BATCH_BYTES = 1024
    torch.zeros = tracked_zeros
    dist.broadcast = maybe_corrupt_broadcast
    root_arg = cache_root if use_root else None
    prefix = cache_root if use_root else Path(".")
    try:
        dist.init_process_group(
            "gloo", init_method=f"file://{store}", rank=rank, world_size=world, timeout=timedelta(seconds=20)
        )
        aot._share_artifacts(owned, dist.group.WORLD, tuple(range(world)), root=root_arg)
        outcome.put((
            rank,
            ("ok", max_slab, ((prefix / "forwards/large.bin").read_bytes(), (prefix / "forwards/small.bin").read_bytes())),
        ))
    except Exception as error:  # noqa: BLE001
        outcome.put((rank, ("error", repr(error), list((prefix / "forwards").glob("*.tmp")))))
    finally:
        torch.zeros = real_zeros
        dist.broadcast = real_broadcast
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("use_root", [False, True])
@pytest.mark.parametrize("mode", ["chunked_ok", "alloc_fail", "corrupt_digest"])
def test_share_artifacts_chunks_oversized_files_verifies_digests_and_propagates_setup_failures(
        tmp_path, mode, use_root):
    context = multiprocessing.get_context("spawn")
    roots = [tmp_path / f"cache_host_{rank}" for rank in range(2)]
    for root in roots:
        (root / "forwards").mkdir(parents=True)
    large_payload = bytes((index * 37 + 13) & 0xFF for index in range(3500))
    small_payload = b"verified small payload"
    (roots[0] / "forwards/large.bin").write_bytes(large_payload)
    (roots[0] / "forwards/small.bin").write_bytes(small_payload)
    (roots[1] / "forwards/small.bin").write_bytes(b"pre-existing stale target")
    owned = [["forwards/large.bin", "forwards/small.bin"], []]

    outcome = context.Queue()
    processes = [
        context.Process(
            target=_faulty_share_rank,
            args=(rank, 2, tmp_path / f"store-{mode}-{int(use_root)}", roots[rank], owned, mode, use_root, outcome),
        )
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    try:
        results = dict(outcome.get(timeout=45) for _ in processes)
        for process in processes:
            process.join(timeout=20)
            assert process.exitcode == 0
        if mode == "chunked_ok":
            for rank in (0, 1):
                status, max_slab, payloads = results[rank]
                assert status == "ok"
                assert max_slab <= 1 + 1024
                assert payloads == (large_payload, small_payload)
        elif mode == "alloc_fail":
            for rank in (0, 1):
                status, detail, leftovers = results[rank]
                assert status == "error"
                assert "simulated slab MemoryError on rank 1" in detail
                assert leftovers == []
        else:
            for rank in (0, 1):
                status, detail, leftovers = results[rank]
                assert status == "error"
                assert "verification failed" in detail or "digest mismatch" in detail
                assert leftovers == []
            assert (roots[1] / "forwards/small.bin").read_bytes() == b"pre-existing stale target"
            assert not (roots[1] / "forwards/large.bin").exists()
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)


@pytest.mark.parametrize("use_root", [False, True])
@pytest.mark.parametrize("fatal_exc", [KeyboardInterrupt, SystemExit])
def test_share_artifacts_does_not_swallow_keyboard_interrupt_or_system_exit(tmp_path, monkeypatch, fatal_exc, use_root):
    import torch
    import torch.distributed as dist
    from ignition.preparation import aot

    artifact = tmp_path / "a.bin"
    artifact.write_bytes(b"payload")
    key = "a.bin" if use_root else str(artifact)
    digest = hashlib.sha256(b"payload").hexdigest()
    gather_calls = []

    def fake_all_gather(output, obj, group=None):
        gather_calls.append(obj)
        if len(gather_calls) == 1:
            output[0] = ({key: (7, digest)}, None)
            output[1] = ({}, None)
        elif len(gather_calls) == 2:
            output[0] = []
            output[1] = [key]
        else:
            pytest.fail("BaseException was swallowed into a post-interrupt collective")

    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather)
    monkeypatch.setattr(torch, "zeros", lambda *args, **kwargs: (_ for _ in ()).throw(fatal_exc("terminated")))

    with pytest.raises(fatal_exc, match="terminated"):
        aot._share_artifacts([[key], []], None, (0, 1), root=tmp_path if use_root else None)
    assert len(gather_calls) == 2


@pytest.mark.parametrize("use_root", [False, True])
def test_write_shared_file_closes_temp_handle_before_unlink_on_error(tmp_path, monkeypatch, use_root):
    import torch
    from ignition.preparation import aot

    target = tmp_path / "shared" / "out.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"existing-target")
    payload = b"valid-shared-bytes"
    slab = torch.zeros(1 + len(payload), dtype=torch.uint8)
    slab[1:] = torch.tensor(list(payload), dtype=torch.uint8)
    expected_digest = hashlib.sha256(payload).hexdigest()

    real_named_temp = aot.tempfile.NamedTemporaryFile
    created = []

    class FailingTemp:
        def __init__(self, inner):
            self._inner = inner
            self.name = inner.name
            self.closed = False
            created.append(self)

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, exc_type, exc, tb):
            res = self._inner.__exit__(exc_type, exc, tb)
            self.closed = self._inner.closed
            return res

        def write(self, view):
            raise OSError("simulated shared write failure")

    real_unlink = Path.unlink
    closed_at_unlink = []

    def checked_unlink(self, missing_ok=False):
        for handle in created:
            if Path(handle.name) == self:
                closed_at_unlink.append(handle.closed)
        return real_unlink(self, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(aot.tempfile, "NamedTemporaryFile", lambda **kw: FailingTemp(real_named_temp(**kw)))
        patch.setattr(Path, "unlink", checked_unlink)
        with pytest.raises(OSError, match="simulated shared write failure"):
            if use_root:
                aot._write_shared_file("shared/out.bin", slab, 1, len(payload), expected_digest, root=tmp_path)
            else:
                aot._write_shared_file(target, slab, 1, len(payload), expected_digest)

    assert closed_at_unlink == [True]
    assert target.read_bytes() == b"existing-target"
    assert list(target.parent.glob("*.tmp")) == []


def test_ranks_lend_missing_compilations_until_lending_finishes_no_sooner():
    from ignition.preparation.aot import _balance_compilations

    # Rank zero's sampling variants leave it most of a TP16 catalog; lending levels every rank at three waves.
    assigned = _balance_compilations([13] + [2] * 15, [1] * 16)
    assert max(map(len, assigned)) == 3 and len(assigned[0]) == 3
    assert sorted(job for jobs in assigned for job in jobs) == sorted(
        [(0, index) for index in range(13)] + [(rank, index) for rank in range(1, 16) for index in range(2)])
    # Ranks keep their own forwards, and a rank with two workers finishes two per wave.
    assigned = _balance_compilations([9, 0, 0], [2, 1, 1])
    assert [len(jobs) for jobs in assigned] == [5, 2, 2]
    assert all(owner == 0 for jobs in assigned for owner, _ in jobs)
    assert _balance_compilations([1, 1], [1, 1]) == [[(0, 0)], [(1, 0)]]
    # A rank whose GPU has no room for a compiler lends every forward it owns.
    assigned = _balance_compilations([13, 2, 2, 2], [1, 1, 0, 1])
    assert assigned[2] == [] and sorted(job for jobs in assigned for job in jobs) == sorted(
        [(0, index) for index in range(13)] + [(rank, index) for rank in (1, 2, 3) for index in range(2)])
    assert max(map(len, assigned)) == 7


class _Forward:
    def __init__(self, variant):
        self.compilation_variant = variant


class _CompilerMetadata:
    pass


class _Artifact:
    def __init__(self, execute):
        from inspect import signature

        from ignition.preparation.aot import StorageBackend
        from torch._dynamo.guards import GuardManagerWrapper

        backend = StorageBackend.__new__(StorageBackend)
        backend.artifact = SimpleNamespace(inner_fn=SimpleNamespace(compiled_fn=execute))
        backend._serialized_artifact = b"portable backend"
        backend._cuda_allocation_sizes = ()
        backend._tuning_frozen = False
        guards = SimpleNamespace(check=lambda arguments: isinstance(arguments["forward"], _Forward),
                                 check_verbose=lambda arguments: "forward type differs")
        self._artifacts = SimpleNamespace(signature=signature(lambda forward: None),
            runtime_env=SimpleNamespace(closure=()), guard_manager=GuardManagerWrapper(root=guards),
            compiled_fn=backend, guards_state=b"portable guards", compiler_graph=_CompilerMetadata())
        self.fn = execute

    def __call__(self, owner):
        self.fn(owner)

    def save_compiled_function(self, path):
        assert Path(path).exists()


def _replace_gpu_preparation():
    import torch
    from ignition.preparation import compile_pool, inductor_tuning

    class Selections(inductor_tuning.InductorSelections):
        def register(self, bound):
            state = bound.artifact._artifacts
            self.forwards[id(bound)] = state.compiled_fn, state.compiler_graph, {}

        def freeze(self, bound):
            self.forwards[id(bound)][0]._tuning_frozen = True

    inductor_tuning.InductorSelections = Selections
    compile_pool.compiler_resources = lambda *args, **kwargs: compile_pool.CompilerResources(
        1, 128 << 30, 16, 32 << 30, 8 << 30)
    torch.cuda.current_stream = lambda device: SimpleNamespace(synchronize=lambda: None)


class _Pool:
    """Compiles by writing the artifact path with the compiling rank, as a worker would."""

    workers = 1

    def __init__(self, device, **kwargs):
        self.workers = kwargs.get("workers", 1)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def submit(self, forward, path):
        from ignition.preparation.forward_metadata import dumps

        return self.submit_payload(dumps(forward), path)

    def submit_payload(self, payload, path):
        from concurrent.futures import Future
        import torch.distributed as dist

        from ignition.preparation.forward_metadata import loads

        forward = loads(payload)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"{forward.compilation_variant} compiled by rank {dist.get_rank()}")
        future = Future()
        future.set_result(None)
        return future


def _lending_rank(rank, world, store, root, outcome, lifecycle=None, fail_shutdown=False, scenario=None):
    from contextlib import nullcontext

    import torch.distributed as dist

    from ignition.preparation import aot, compile_pool

    messages = []
    try:
        class Pool(_Pool):
            def __exit__(self, *args):
                if lifecycle is not None:
                    started, closed, finished = lifecycle
                    if rank == 0:
                        assert started.wait(20), "borrowed compilation did not start"
                        assert not finished.is_set(), "borrowed compilation finished before owner shutdown"
                        closed.set()
                if fail_shutdown and rank == 0:
                    raise RuntimeError("compiler shutdown failed on rank 0")

            def submit_payload(self, payload, path):
                from ignition.preparation.forward_metadata import loads

                if scenario == "two_hosts":
                    assert hosts[loads(payload).rank] == hosts[rank], "forward metadata crossed hosts"
                if scenario == "worker_failure" and rank == 1:
                    from concurrent.futures import Future

                    future = Future()
                    future.set_exception(RuntimeError("forward worker failed on rank 1"))
                    return future
                if lifecycle is not None and rank == 1 and loads(payload).compilation_variant == "sample":
                    started, closed, finished = lifecycle
                    started.set()
                    assert closed.wait(20), "idle owner retained its compiler while borrowed work was running"
                    result = super().submit_payload(payload, path)
                    finished.set()
                    return result
                return super().submit_payload(payload, path)

        compile_pool.CompilePool = Pool
        _replace_gpu_preparation()
        hosts = ("a", "b", "a", "b") if scenario == "two_hosts" else ("host",) * world
        if scenario == "two_hosts":
            os.chdir(root / hosts[rank])
            root = Path("forwards")
        if scenario in ("two_hosts", "zero_owners", "no_capacity", "worker_failure"):
            capacity = (rank in (2, 3) if scenario == "two_hosts" else rank == 1)
            if scenario == "no_capacity":
                capacity = False
            compile_pool.compiler_resources = lambda *args, **kwargs: compile_pool.CompilerResources(
                int(capacity), 40 << 30, 16, 32 << 30, 8 << 30)
        aot.ForwardCache._load = lambda self, forward, path, required=False, before_run=None: aot.BoundForward(
            _Artifact(lambda owner: None), forward, True)
        aot.ForwardCache._allocation_sizes = lambda self, path: ()
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache.root, cache.device, cache.headroom_bytes, cache.options = root, "cpu", 0, aot.MappingProxyType({})
        cache.compile_workers = None
        cache.lock_gpu_clocks = False
        variant = "sample" if rank == 0 else "consume"
        functions = {name: _Forward(variant) for name in "abcd"}
        for forward in functions.values():
            forward.rank = rank
        coordinator = SimpleNamespace(group=dist.group.WORLD, ranks=tuple(range(world)), hosts=hosts,
            spans_hosts=len(set(hosts)) > 1,
            local_ranks=world, barrier=lambda key, ranks: dist.monitored_barrier(group=dist.group.WORLD))
        selected = cache._prepare_ranks(functions, {name: name for name in functions}, coordinator,
                                        progress=messages.append,
                                        materialize=lambda: None, warmup=nullcontext, before_run=None)
        if scenario == "two_hosts":
            outcome.put((rank, (sorted(selected), sorted(path.read_text() for path in root.glob("*.bin")))))
        else:
            outcome.put((rank, sorted(selected)))
    except Exception:  # noqa: BLE001 - The parent reports every rank's failure.
        import traceback

        outcome.put((rank, (traceback.format_exc(), messages)))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_one_host_lends_a_ranks_missing_compilations_to_idle_ranks(tmp_path):
    context = multiprocessing.get_context("spawn")
    root = tmp_path / "forwards"
    root.mkdir()
    outcome = context.Queue()
    processes = [context.Process(target=_lending_rank, args=(rank, 3, tmp_path / "store", root, outcome))
                 for rank in range(3)]
    for process in processes:
        process.start()
    results = dict(outcome.get(timeout=120) for _ in processes)
    for process in processes:
        process.join(timeout=60)
    assert results == {rank: list("abcd") for rank in range(3)}
    # Rank zero owns four sampling variants and its peers two consuming variants each: rank zero lends one.
    compiled = sorted(path.read_text() for path in root.glob("*.bin"))
    assert compiled.count("sample compiled by rank 0") == 3
    assert compiled.count("sample compiled by rank 1") == 1
    assert len(compiled) == 8 and not list((root / "lent").iterdir())


def test_idle_compiler_closes_before_a_peer_finishes_borrowed_work(tmp_path):
    context = multiprocessing.get_context("spawn")
    root = tmp_path / "forwards"
    root.mkdir()
    outcome = context.Queue()
    lifecycle = tuple(context.Event() for _ in range(3))
    processes = [context.Process(target=_lending_rank,
        args=(rank, 3, tmp_path / "store", root, outcome, lifecycle)) for rank in range(3)]
    try:
        for process in processes:
            process.start()
        results = dict(outcome.get(timeout=90) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        assert results == {rank: list("abcd") for rank in range(3)}
        assert all(event.is_set() for event in lifecycle)
        assert len(list(root.glob("*.bin"))) == 8
        assert not list((root / "lent").iterdir())
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=30)


def test_compiler_shutdown_failure_is_reported_to_every_rank(tmp_path):
    context = multiprocessing.get_context("spawn")
    root = tmp_path / "forwards"
    root.mkdir()
    outcome = context.Queue()
    processes = [context.Process(target=_lending_rank,
        args=(rank, 3, tmp_path / "store", root, outcome, None, True)) for rank in range(3)]
    try:
        for process in processes:
            process.start()
        results = dict(outcome.get(timeout=90) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        assert set(results) == set(range(3))
        assert all("compiler shutdown failed on rank 0" in result[0] for result in results.values())
        assert len(list(root.glob("*.bin"))) == 8
        assert not list((root / "lent").iterdir())
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=30)


@pytest.mark.parametrize("scenario", ["zero_owners", "two_hosts", "no_capacity", "worker_failure"])
def test_host_admission_lends_to_local_workers_and_reports_failures_collectively(tmp_path, scenario):
    context = multiprocessing.get_context("spawn")
    world = 4 if scenario == "two_hosts" else 3
    root = tmp_path / "forwards"
    root.mkdir()
    if scenario == "two_hosts":
        for host in ("a", "b"):
            (root / host / "forwards").mkdir(parents=True)
    outcome = context.Queue()
    processes = [context.Process(target=_lending_rank,
        args=(rank, world, tmp_path / "store", root, outcome, None, False, scenario)) for rank in range(world)]
    try:
        for process in processes:
            process.start()
        results = dict(outcome.get(timeout=120) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        if scenario == "two_hosts":
            for selected, compiled in results.values():
                assert selected == list("abcd")
                assert len(compiled) == 8
                assert compiled.count("sample compiled by rank 2") == 4
                assert all("rank 2" in item or "rank 3" in item for item in compiled)
            assert results[0] == results[1] == results[2] == results[3]
        elif scenario == "zero_owners":
            assert results == {rank: list("abcd") for rank in range(world)}
            assert all("rank 1" in path.read_text() for path in root.glob("*.bin"))
        else:
            reason = "no capacity for a forward compiler" if scenario == "no_capacity" else "forward worker failed on rank 1"
            for rank, result in results.items():
                assert isinstance(result, tuple), f"rank {rank} did not fail: {result}"
                failure, messages = result
                assert reason in failure
                # The phase must end as failed, not complete, before the error is raised.
                assert any(message.startswith("Compile model forwards failed in") for message in messages)
                assert not any(message.startswith("Compile model forwards complete in") for message in messages)
        assert not list(root.rglob("*.forward"))
        assert not list(root.rglob("*.tmp"))
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=30)


def _cached_rank(rank, world, store, root, deferred, outcome):
    import gc
    import weakref
    from contextlib import nullcontext

    import torch.distributed as dist

    from ignition.preparation import aot, compile_pool

    try:
        compile_pool.CompilePool = _Pool
        _replace_gpu_preparation()
        restored, portable, warmed = [], [], []

        def load(self, forward, path, required=False, before_run=None):
            if required:
                gc.collect()
                assert all(reference() is None for reference in portable), "previous portable artifact is retained"
            artifact = _Artifact(warmed.append)
            bound = aot.BoundForward(artifact, forward, True)
            if not required:
                restored.append(weakref.ref(bound))
            else:
                portable.extend((weakref.ref(artifact), weakref.ref(artifact._artifacts.compiler_graph)))
            return bound

        def materialize():
            gc.collect()
            assert restored and all(reference() is None for reference in restored)

        aot.ForwardCache._load = load
        aot.ForwardCache._allocation_sizes = lambda self, path: ()
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache.root, cache.device, cache.headroom_bytes, cache.options = root, "cpu", 0, aot.MappingProxyType({})
        cache.compile_workers = None
        cache.lock_gpu_clocks = False
        functions = {name: _Forward("shared") for name in "abcd"}
        signatures = {name: name for name in functions}
        for name, forward in functions.items():
            cache._path(forward, name=f"{name}.shared", signature=name).write_text("cached")
        dist.barrier()
        coordinator = SimpleNamespace(group=dist.group.WORLD, ranks=tuple(range(world)), spans_hosts=False,
            hosts=("host",) * world,
            local_ranks=world, barrier=lambda key, ranks: dist.monitored_barrier(group=dist.group.WORLD))
        selected = cache._prepare_ranks(functions, signatures, coordinator, progress=None,
            materialize=materialize if deferred else None, warmup=nullcontext, before_run=None)
        assert set(warmed) == set(functions.values())
        assert all(warmed.count(forward) == 2 for forward in functions.values())
        assert all(bound.cache_hit for bound in selected.values())
        gc.collect()
        assert all(reference() is None for reference in portable)
        for bound in selected.values():
            assert bound.prepare_capture() == 0
            bound()
        assert all(warmed.count(forward) == 3 for forward in functions.values())
        bound = selected["a"]
        owner, bound.owner = bound.owner, object()
        with pytest.raises(aot.BindingMismatch, match="compiled guards"):
            bound()
        bound.owner = owner
        assert all(warmed.count(forward) == 3 for forward in functions.values())
        outcome.put((rank, sorted(selected)))
        dist.destroy_process_group()
    except Exception:
        import traceback

        outcome.put((rank, traceback.format_exc()))


@pytest.mark.parametrize("deferred", [False, True])
def test_cached_catalog_releases_restoration_owners_before_rebinding(tmp_path, deferred):
    context = multiprocessing.get_context("spawn")
    root = tmp_path / "forwards"
    root.mkdir()
    outcome = context.Queue()
    processes = [context.Process(target=_cached_rank,
        args=(rank, 3, tmp_path / "store", root, deferred, outcome)) for rank in range(3)]
    for process in processes:
        process.start()
    results = dict(outcome.get(timeout=120) for _ in processes)
    for process in processes:
        process.join(timeout=60)
        assert process.exitcode == 0
    assert results == {rank: list("abcd") for rank in range(3)}


def _serialization_rank(rank, store, root, custom_subclass, stream, outcome):
    from concurrent.futures import Future
    from contextlib import nullcontext
    from datetime import timedelta
    from types import MappingProxyType
    import pickle
    import zlib

    import torch
    import torch.distributed as dist

    from ignition.preparation import aot, compile_pool, inductor_tuning

    load_retain_flags = []
    freeze_artifacts = {}
    saved_paths = []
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
                Path(path).write_text("compiled-unfrozen")
                future = Future()
                future.set_result(None)
                return future

        class ObservedBackend(aot.StorageBackend):
            @property
            def _tuning_frozen(self):
                return self._frozen_state

            @_tuning_frozen.setter
            def _tuning_frozen(self, value):
                self._frozen_state = value
                if value and getattr(self, "_observe_name", None) is not None:
                    freeze_artifacts[self._observe_name] = self._serialized_artifact

        def register_bound(self, bound):
            state = bound.artifact._artifacts
            self.forwards[id(bound)] = state.compiled_fn, state.compiler_graph, {}

        compile_pool.CompilePool = Pool
        compile_pool.compiler_resources = lambda *args, **kwargs: compile_pool.CompilerResources(
            1, 128 << 30, 16, 32 << 30, 8 << 30)
        inductor_tuning.InductorSelections.register = register_bound
        if custom_subclass:
            class CustomSelections(inductor_tuning.InductorSelections):
                def freeze(self, bound):
                    assert bound.backend._serialized_artifact is not None
                    super().freeze(bound)

            inductor_tuning.InductorSelections = CustomSelections
        torch.cuda.current_stream = lambda device: SimpleNamespace(synchronize=lambda: None)
        aot._guard_code_cache = lambda path: nullcontext()
        aot.ForwardCache._allocation_sizes = lambda self, path: ()

        def load(self, forward, path, required=False, before_run=None):
            retain = aot._RETAIN_SERIALIZED_ARTIFACT.get()
            load_retain_flags.append((forward.name, required, retain))
            artifact = _Artifact(lambda owner: None)
            frozen = Path(path).read_text() == "cached-frozen"
            backend = ObservedBackend.__new__(ObservedBackend)
            backend.artifact = artifact._artifacts.compiled_fn.artifact
            backend._cuda_allocation_sizes = ()
            backend._observe_name = None
            backend._frozen_state = frozen
            entry = SimpleNamespace(compiled_fw=SimpleNamespace(result=SimpleNamespace(_triton_bundle=None)))
            raw = pickle.dumps((entry, {}, {}), protocol=pickle.HIGHEST_PROTOCOL)
            backend._serialized_artifact = zlib.compress(raw, level=1) if retain else None
            backend.signature = ()
            backend.inputs = []
            backend.invocations = []
            backend._observe_name = forward.name
            artifact._artifacts.compiled_fn = backend
            artifact._artifacts.compiler_graph = SimpleNamespace(
                _triton_bundle=None, device_idxs=(0,), source_code="def call(args):\n    return None\n")
            artifact.save_compiled_function = lambda target: saved_paths.append(Path(target).name)
            return aot.BoundForward(artifact, forward, True)

        aot.ForwardCache._load = load
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=2,
                                timeout=timedelta(seconds=20))
        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache.root, cache.device, cache.headroom_bytes = Path(root), "cpu", 0
        cache.options, cache.compile_workers, cache.lock_gpu_clocks = MappingProxyType({}), 1, False

        functions = {}
        for name in ("frozen_hit", "unfrozen_0", "unfrozen_1"):
            forward = _Forward("shared")
            forward.name = name
            functions[name] = forward
        signatures = {name: name for name in functions}
        frozen_path = cache._path(functions["frozen_hit"], name="frozen_hit.shared", signature="frozen_hit")
        if rank == 0:
            frozen_path.write_text("cached-frozen")
        dist.barrier()

        coordinator = SimpleNamespace(
            group=dist.group.WORLD, ranks=(0, 1), spans_hosts=False, hosts=("host", "host"),
            local_ranks=2, barrier=lambda key, ranks: dist.monitored_barrier(group=dist.group.WORLD))
        selected = cache._prepare_ranks(
            functions, signatures, coordinator, progress=None,
            materialize=lambda: None, warmup=nullcontext, before_run=None, stream=stream)
        materialized_retain = None
        if stream:
            before_count = len(load_retain_flags)
            selected["frozen_hit"].materialize_for_capture()
            materialized_retain = [entry[2] for entry in load_retain_flags[before_count:]]
        outcome.put((rank, (
            {name: bound.cache_hit for name, bound in selected.items()},
            load_retain_flags[:len(load_retain_flags) - (1 if stream else 0)],
            {name: value is not None for name, value in freeze_artifacts.items()},
            saved_paths,
            materialized_retain,
        )))
    except Exception:
        import traceback

        outcome.put((rank, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("custom_subclass", [False, True])
def test_prepare_ranks_skips_non_owner_serialized_artifact_retention_and_preserves_custom_subclasses(
        tmp_path, custom_subclass, stream):
    context = multiprocessing.get_context("spawn")
    root = tmp_path / "forwards"
    root.mkdir()
    outcome = context.Queue()
    processes = [
        context.Process(target=_serialization_rank, args=(rank, tmp_path / "store", root, custom_subclass, stream, outcome))
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    try:
        results = dict(outcome.get(timeout=60) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        for rank, value in results.items():
            assert not isinstance(value, str), f"rank {rank} failed:\n{value}"
        hits_0, flags_0, freeze_0, _, mat_0 = results[0]
        hits_1, flags_1, freeze_1, _, mat_1 = results[1]
        expected_hits = {"frozen_hit": True, "unfrozen_0": False, "unfrozen_1": False}
        assert hits_0 == expected_hits and hits_1 == expected_hits
        if stream:
            assert mat_0 == [False] and mat_1 == [False]
        if custom_subclass:
            assert flags_0 == [
                ("frozen_hit", False, False),
                ("frozen_hit", True, True),
                ("unfrozen_0", True, True),
                ("unfrozen_1", True, True),
            ]
            assert flags_1 == [
                ("frozen_hit", True, True),
                ("unfrozen_0", True, True),
                ("unfrozen_1", True, True),
            ]
            assert freeze_0 == {"frozen_hit": True, "unfrozen_0": True, "unfrozen_1": True}
            assert freeze_1 == {"frozen_hit": True, "unfrozen_0": True, "unfrozen_1": True}
        else:
            assert flags_0 == [
                ("frozen_hit", False, False),
                ("frozen_hit", True, True),
                ("unfrozen_0", True, False),
                ("unfrozen_1", True, True),
            ]
            assert flags_1 == [
                ("frozen_hit", True, False),
                ("unfrozen_0", True, True),
                ("unfrozen_1", True, False),
            ]
            assert freeze_0 == {"frozen_hit": True, "unfrozen_0": False, "unfrozen_1": True}
            assert freeze_1 == {"frozen_hit": False, "unfrozen_0": True, "unfrozen_1": False}
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)


def test_serialize_compile_artifacts_rejects_released_portable_artifact():
    from ignition.preparation.aot import StorageBackend

    backend = StorageBackend.__new__(StorageBackend)
    backend._serialized_artifact = None
    backend.artifact = SimpleNamespace(_flare_graph=object())
    with pytest.raises(RuntimeError, match="portable serialized artifact was already released"):
        StorageBackend.serialize_compile_artifacts(backend)


def _single_rank_host_worker(rank, world, store, base_dir, outcome):
    from contextlib import nullcontext

    import torch.distributed as dist

    from ignition.preparation import aot, compile_pool

    try:
        # Each host uses a distinct absolute cache root path to exercise cache-root-relative sharing.
        root = base_dir / f"spark{rank}_cache" / "forwards"

        class LocalOnlyPool(_Pool):
            def submit_payload(self, payload, path):
                from ignition.preparation.forward_metadata import loads

                assert loads(payload).rank == rank, "forward metadata crossed hosts"
                return super().submit_payload(payload, path)

        compile_pool.CompilePool = LocalOnlyPool
        _replace_gpu_preparation()
        compile_pool.compiler_resources = lambda *args, **kwargs: compile_pool.CompilerResources(
            1, 64 << 30, 16, 32 << 30, 8 << 30)
        aot.ForwardCache._load = lambda self, forward, path, required=False, before_run=None: aot.BoundForward(
            _Artifact(lambda owner: None), forward, True)
        aot.ForwardCache._allocation_sizes = lambda self, path: ()
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache.root, cache.device, cache.headroom_bytes, cache.options = root, "cpu", 0, aot.MappingProxyType({})
        cache.compile_workers = None
        cache.lock_gpu_clocks = False

        variant = "sample" if rank == 0 else "consume"
        functions = {name: _Forward(variant) for name in "abcdef"}
        for forward in functions.values():
            forward.rank = rank
        hosts = tuple(f"spark{index}" for index in range(world))
        coordinator = SimpleNamespace(
            group=dist.group.WORLD,
            ranks=tuple(range(world)),
            hosts=hosts,
            spans_hosts=True,
            local_ranks=1,
            barrier=lambda key, ranks: dist.monitored_barrier(group=dist.group.WORLD),
        )
        selected = cache._prepare_ranks(
            functions,
            {name: name for name in functions},
            coordinator,
            progress=None,
            materialize=lambda: None,
            warmup=nullcontext,
            before_run=None,
        )
        lent_exists = (root / "lent").exists()
        contents = sorted(path.read_text() for path in root.glob("*.bin"))
        outcome.put((rank, ("ok", sorted(selected), contents, lent_exists)))
    except Exception:
        import traceback

        outcome.put((rank, ("error", traceback.format_exc())))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_single_rank_hosts_compile_locally_without_cross_host_lending_and_share_artifacts(tmp_path):
    context = multiprocessing.get_context("spawn")
    world = 3
    for rank in range(world):
        (tmp_path / f"spark{rank}_cache" / "forwards").mkdir(parents=True)
    outcome = context.Queue()
    processes = [
        context.Process(target=_single_rank_host_worker, args=(rank, world, tmp_path / "store", tmp_path, outcome))
        for rank in range(world)
    ]
    for process in processes:
        process.start()
    try:
        results = dict(outcome.get(timeout=90) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        for rank, value in results.items():
            assert value[0] == "ok", f"rank {rank} failed:\n{value[1]}"
        _, names_0, compiled_0, lent_0 = results[0]
        assert names_0 == list("abcdef")
        assert len(compiled_0) == 12
        assert compiled_0.count("sample compiled by rank 0") == 6
        assert compiled_0.count("consume compiled by rank 1") == 3
        assert compiled_0.count("consume compiled by rank 2") == 3
        for rank in range(world):
            _, names, compiled, lent_exists = results[rank]
            assert names == list("abcdef")
            assert compiled == compiled_0
            assert lent_exists is False
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)


def _batched_share_rank(rank, world, store, home, owned, outcome):
    import torch.distributed as dist

    from ignition.preparation import aot

    os.chdir(home)
    open_counts = {}
    real_open = Path.open

    def counting_open(self, mode="r", *args, **kwargs):
        if "r" in mode:
            key = self.as_posix()
            open_counts[key] = open_counts.get(key, 0) + 1
        return real_open(self, mode, *args, **kwargs)

    try:
        aot._SHARE_BATCH_BYTES = 1024
        Path.open = counting_open
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        aot._share_artifacts(owned, dist.group.WORLD, tuple(range(world)))
        Path.open = real_open
        files = {
            name: Path(name).read_bytes()
            for name in (
                "forwards/current.bin",
                "forwards/size_diff.bin",
                "forwards/b1.bin",
                "forwards/b2.bin",
                "forwards/b3.bin",
                "forwards/oversized.bin",
                "forwards/empty.bin",
            )
        }
        outcome.put((rank, ("ok", files, dict(open_counts))))
    except Exception:
        import traceback

        outcome.put((rank, ("error", traceback.format_exc())))
    finally:
        Path.open = real_open
        if dist.is_initialized():
            dist.destroy_process_group()


def test_batched_share_artifacts_skips_current_and_detects_size_mismatch(tmp_path):
    context = multiprocessing.get_context("spawn")
    world = 3
    homes = [tmp_path / f"host{rank}" for rank in range(world)]
    for home in homes:
        (home / "forwards").mkdir(parents=True)

    payloads = {
        "forwards/current.bin": b"already-current-across-all-hosts" * 8,
        "forwards/size_diff.bin": b"updated-size-payload" * 15,
        "forwards/b1.bin": b"batch-item-one-" * 40,
        "forwards/b2.bin": b"batch-item-two-" * 40,
        "forwards/b3.bin": b"batch-item-three-" * 35,
        "forwards/oversized.bin": b"X" * 2600,
        "forwards/empty.bin": b"",
    }
    sender_0 = ["forwards/current.bin", "forwards/size_diff.bin", "forwards/b1.bin", "forwards/b2.bin", "forwards/empty.bin"]
    sender_1 = ["forwards/b3.bin", "forwards/oversized.bin"]
    owned = [sender_0, sender_1, []]

    for path in sender_0:
        (homes[0] / path).write_bytes(payloads[path])
    for path in sender_1:
        (homes[1] / path).write_bytes(payloads[path])

    for rank in (1, 2):
        (homes[rank] / "forwards/current.bin").write_bytes(payloads["forwards/current.bin"])
    (homes[2] / "forwards/size_diff.bin").write_bytes(b"short")

    outcome = context.Queue()
    processes = [
        context.Process(
            target=_batched_share_rank,
            args=(rank, world, tmp_path / "store", homes[rank], owned, outcome),
        )
        for rank in range(world)
    ]
    for process in processes:
        process.start()
    try:
        results = dict(outcome.get(timeout=90) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        for rank, value in results.items():
            assert value[0] == "ok", f"rank {rank} failed:\n{value[1]}"
            _, files, _ = value
            assert files == payloads
        _, _, opens_0 = results[0]
        _, _, opens_2 = results[2]
        # Rank 0 opens current.bin only once (manifest hash), never for transfer; transferred files open twice.
        assert opens_0.get("forwards/current.bin", 0) == 1
        assert opens_0.get("forwards/size_diff.bin", 0) == 2
        assert opens_0.get("forwards/b1.bin", 0) == 2
        # Rank 2 detects the length mismatch via stat without opening size_diff.bin.
        assert opens_2.get("forwards/size_diff.bin", 0) == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)


def _share_io_failure_rank(rank, world, store, home, mode, outcome):
    from datetime import timedelta
    import torch.distributed as dist

    from ignition.preparation import aot

    os.chdir(home)
    real_open = Path.open
    try:
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world,
                                timeout=timedelta(seconds=20))
        if mode == "manifest_missing":
            owned = [["forwards/missing.bin"], [], []]
        else:
            owned = [["forwards/truncated.bin"], [], []]
            if rank == 0:
                reads = 0

                def fail_sender_open(self, open_mode="r", *args, **kwargs):
                    nonlocal reads
                    if "r" in open_mode and self.as_posix().endswith("forwards/truncated.bin"):
                        reads += 1
                        if reads >= 2:
                            raise OSError("sender disk read error")
                    return real_open(self, open_mode, *args, **kwargs)

                Path.open = fail_sender_open
        try:
            aot._share_artifacts(owned, dist.group.WORLD, tuple(range(world)))
            outcome.put((rank, ("ok", None, False)))
        except RuntimeError as error:
            exists = (Path("forwards/truncated.bin")).exists()
            outcome.put((rank, ("runtime_error", str(error), exists)))
    except Exception:
        import traceback

        outcome.put((rank, ("unexpected", traceback.format_exc(), False)))
    finally:
        Path.open = real_open
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("mode,expected_msg", [
    ("manifest_missing", "compiled forward artifact manifest collection failed"),
    ("sender_read_error", "compiled forward artifact sharing failed"),
])
def test_share_artifacts_propagates_sender_io_errors_across_all_ranks_without_hanging(tmp_path, mode, expected_msg):
    context = multiprocessing.get_context("spawn")
    world = 3
    homes = [tmp_path / f"host{rank}" for rank in range(world)]
    for home in homes:
        (home / "forwards").mkdir(parents=True)
    if mode == "sender_read_error":
        (homes[0] / "forwards/truncated.bin").write_bytes(b"payload-bytes")
    outcome = context.Queue()
    processes = [
        context.Process(target=_share_io_failure_rank, args=(rank, world, tmp_path / "store", homes[rank], mode, outcome))
        for rank in range(world)
    ]
    for process in processes:
        process.start()
    try:
        results = dict(outcome.get(timeout=45) for _ in processes)
        for process in processes:
            process.join(timeout=20)
            assert process.exitcode == 0
        for rank in range(world):
            kind, detail, receiver_wrote = results[rank]
            assert kind == "runtime_error", f"rank {rank} did not raise RuntimeError: {detail}"
            assert expected_msg in detail
            if mode == "sender_read_error" and rank != 0:
                assert receiver_wrote is False
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)


def _shared_host_write_rank(rank, world, store, cache_root, hosts, owned, use_root, outcome):
    from datetime import timedelta
    import torch
    import torch.distributed as dist
    from ignition.preparation import aot

    if not use_root:
        os.chdir(cache_root)
    writes = []
    chunk_writes = []
    max_slab = 0
    real_write = aot._write_shared_file
    real_chunk_cls = aot._ChunkedSharedWriter
    real_zeros = torch.zeros

    def spy_write(path, slab, offset, size, *args):
        writes.append(path)
        return real_write(path, slab, offset, size, *args)

    class SpyChunkWriter(real_chunk_cls):
        def __init__(self, path, expected_size, expected_digest, root=None):
            chunk_writes.append(path)
            super().__init__(path, expected_size, expected_digest, root=root)

    def tracked_zeros(size, *args, **kwargs):
        nonlocal max_slab
        if isinstance(size, int):
            max_slab = max(max_slab, size)
        return real_zeros(size, *args, **kwargs)

    try:
        aot._SHARE_BATCH_BYTES = 1024
        aot._write_shared_file = spy_write
        aot._ChunkedSharedWriter = SpyChunkWriter
        torch.zeros = tracked_zeros
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world,
                                timeout=timedelta(seconds=20))
        try:
            aot._share_artifacts(
                owned,
                dist.group.WORLD,
                tuple(range(world)),
                root=cache_root if use_root else None,
                hosts=hosts,
            )
            scan_dir = (cache_root / "forwards") if use_root else Path("forwards")
            files = {path.name: path.read_bytes() for path in sorted(scan_dir.glob("*.bin"))}
            outcome.put((rank, ("ok", sorted(writes), sorted(chunk_writes), max_slab, files)))
        except RuntimeError as error:
            outcome.put((rank, ("runtime_error", str(error), sorted(writes), sorted(chunk_writes), max_slab)))
    except Exception:
        import traceback

        outcome.put((rank, ("unexpected", traceback.format_exc(), sorted(writes), sorted(chunk_writes), max_slab)))
    finally:
        aot._write_shared_file = real_write
        aot._ChunkedSharedWriter = real_chunk_cls
        torch.zeros = real_zeros
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("use_root", [False, True])
def test_share_artifacts_writes_once_per_shared_host_and_rejects_conflicting_digests(tmp_path, use_root):
    context = multiprocessing.get_context("spawn")
    world = 4
    hosts = ("node0", "node0", "node1", "node1")
    node_dirs = {"node0": tmp_path / "alpha_cache", "node1": tmp_path / "beta_cache"}
    for directory in node_dirs.values():
        (directory / "forwards").mkdir(parents=True)
    small_a = b"rank-0-small-a-" * 40
    small_b = b"rank-0-small-b-" * 40
    oversized_3 = bytes((index * 19 + 5) & 0xFF for index in range(2800))
    small_3 = b"rank-3-payload"
    (node_dirs["node0"] / "forwards/from_0a.bin").write_bytes(small_a)
    (node_dirs["node0"] / "forwards/from_0b.bin").write_bytes(small_b)
    (node_dirs["node1"] / "forwards/from_3.bin").write_bytes(small_3)
    (node_dirs["node1"] / "forwards/oversized_3.bin").write_bytes(oversized_3)

    owned = [["forwards/from_0a.bin", "forwards/from_0b.bin"], [], [], ["forwards/from_3.bin", "forwards/oversized_3.bin"]]
    outcome = context.Queue()
    processes = [
        context.Process(
            target=_shared_host_write_rank,
            args=(rank, world, tmp_path / f"store_ok_{int(use_root)}", node_dirs[hosts[rank]], hosts, owned, use_root, outcome),
        )
        for rank in range(world)
    ]
    for process in processes:
        process.start()
    try:
        results = dict(outcome.get(timeout=45) for _ in processes)
        for process in processes:
            process.join(timeout=20)
            assert process.exitcode == 0
        expected_files = {
            "from_0a.bin": small_a,
            "from_0b.bin": small_b,
            "from_3.bin": small_3,
            "oversized_3.bin": oversized_3,
        }
        assert results[0][0] == "ok" and results[0][1] == ["forwards/from_3.bin"]
        assert results[0][2] == ["forwards/oversized_3.bin"] and results[0][3] <= 1 + 1024 and results[0][4] == expected_files
        assert results[1][0] == "ok" and results[1][1] == [] and results[1][2] == [] and results[1][4] == expected_files
        assert results[2][0] == "ok" and results[2][1] == ["forwards/from_0a.bin", "forwards/from_0b.bin"]
        assert results[2][2] == [] and results[2][3] <= 1 + 1024 and results[2][4] == expected_files
        assert results[3][0] == "ok" and results[3][1] == [] and results[3][2] == [] and results[3][4] == expected_files
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)

    (node_dirs["node0"] / "forwards/conflict.bin").write_bytes(b"alpha")
    (node_dirs["node1"] / "forwards/conflict.bin").write_bytes(b"bravo-different")
    conflict_owned = [["forwards/conflict.bin"], [], ["forwards/conflict.bin"], []]
    outcome2 = context.Queue()
    processes2 = [
        context.Process(
            target=_shared_host_write_rank,
            args=(rank, world, tmp_path / f"store_conflict_{int(use_root)}", node_dirs[hosts[rank]], hosts, conflict_owned, use_root, outcome2),
        )
        for rank in range(world)
    ]
    for process in processes2:
        process.start()
    try:
        results2 = dict(outcome2.get(timeout=45) for _ in processes2)
        for process in processes2:
            process.join(timeout=20)
            assert process.exitcode == 0
        for rank in range(world):
            kind, detail, *_ = results2[rank]
            assert kind == "runtime_error"
            assert "conflicting compiled forward artifacts" in detail
    finally:
        for process in processes2:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
