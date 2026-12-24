# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Real multi-GPU forward compilation through `CompilePool` and `ForwardCache`."""

from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import uuid

import pytest
import torch

from ignition.preparation.aot import ForwardCache
from ignition.preparation.compile_pool import CompilePool
from ignition.preparation.compilation import _OPTIONS
from ignition.preparation.device_binding import bind_device
from ignition.preparation.execution import GraphSignature

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
        reason="requires explicitly assigned CUDA devices",
    ),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < 2,
        reason="requires at least 2 visible homogeneous CUDA devices",
    ),
]


class _DistinctForward:
    """Distinct arithmetic forward producing verifiable CUDA outputs."""

    def __init__(
        self,
        scale: float,
        dim: int,
        device: torch.device,
        *,
        record_dir: str | None = None,
        variant: str | None = None,
    ):
        self.scale = float(scale)
        self.x = torch.linspace(-1.0, 1.0, dim, dtype=torch.float32, device=device)
        self.w = torch.linspace(0.25, 1.25, dim, dtype=torch.float32, device=device)
        self.out = torch.empty(dim, dtype=torch.float32, device=device)
        self.record_dir = record_dir
        self.parent_pid = os.getpid()
        if variant is not None:
            self.compilation_variant = variant

    def __setstate__(self, state):
        self.__dict__.update(state)
        record_dir = self.__dict__.get("record_dir")
        if record_dir and os.getpid() != self.__dict__.get("parent_pid"):
            dev = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(dev)
            record = {
                "pid": os.getpid(),
                "worker_ordinal": int(dev),
                "physical_uuid": f"GPU-{props.uuid}",
                "cvd": os.environ.get("CUDA_VISIBLE_DEVICES"),
            }
            path = Path(record_dir) / f"worker-{os.getpid()}-{uuid.uuid4().hex}.json"
            path.write_text(json.dumps(record))

    def __call__(self):
        y = torch.sin(self.x * self.scale) * self.w + torch.cos(self.x + self.scale)
        self.out.copy_(y)


def _read_worker_records(record_dir: Path) -> list[dict[str, object]]:
    return [json.loads(path.read_text()) for path in sorted(record_dir.glob("worker-*.json"))]


@torch.no_grad()
def test_forward_cache_compiles_across_helper_gpus_and_reuses_cache(tmp_path):
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gpu_count = min(torch.cuda.device_count(), 4)
    helper_indices = tuple(range(gpu_count))
    expected_uuids = {f"GPU-{torch.cuda.get_device_properties(i).uuid}" for i in helper_indices}
    record_dir = tmp_path / "records"
    record_dir.mkdir()

    functions = {
        f"fwd_{i}": _DistinctForward(
            scale=0.5 + 0.25 * i,
            dim=1024 + 128 * i,
            device=device,
            record_dir=str(record_dir),
        )
        for i in range(max(6, gpu_count * 2))
    }
    signatures = {name: GraphSignature("decode", 1, 1) for name in functions}
    expected = {}
    for name, fn in functions.items():
        fn()
        expected[name] = fn.out.clone()
        fn.out.zero_()
    torch.cuda.synchronize(device)

    options = dict(_OPTIONS, max_autotune=False, autotune_local_cache=False)
    cache = ForwardCache(
        namespace={"model": "multi-gpu-compile-test"},
        device=device,
        root=tmp_path / "cache",
        compile_workers=gpu_count,
        compile_gpus=helper_indices,
        options=options,
    )
    compiled = cache.prepare_many(functions, signatures)
    assert set(compiled) == set(functions)
    assert all(not item.cache_hit for item in compiled.values())
    records = _read_worker_records(record_dir)
    assert len(records) == len(functions)
    observed_uuids = {item["physical_uuid"] for item in records}
    assert observed_uuids == expected_uuids

    for name, fn in functions.items():
        fn.out.zero_()
        compiled[name]()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(fn.out, expected[name], atol=1e-5, rtol=1e-5)

    # A default single-GPU ForwardCache shares the exact same cache root and gets 100% cache hits.
    reloaded_cache = ForwardCache(
        namespace={"model": "multi-gpu-compile-test"},
        device=device,
        root=tmp_path / "cache",
        compile_workers=1,
        options=options,
    )
    assert reloaded_cache.root == cache.root
    reloaded = reloaded_cache.prepare_many(functions, signatures)
    assert all(item.cache_hit for item in reloaded.values())
    for name, fn in functions.items():
        fn.out.zero_()
        reloaded[name]()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(fn.out, expected[name], atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_compile_pool_ordinal_padding_and_single_helper_fallback_for_rank1(tmp_path):
    device = torch.device("cuda:1")
    torch.cuda.set_device(device)
    uuid0 = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    uuid1 = f"GPU-{torch.cuda.get_device_properties(1).uuid}"
    padded_records = tmp_path / "padded_records"
    fallback_records = tmp_path / "fallback_records"
    padded_records.mkdir()
    fallback_records.mkdir()

    fn_padded = _DistinctForward(scale=1.5, dim=1024, device=device, record_dir=str(padded_records))
    fn_fallback = _DistinctForward(scale=2.25, dim=1152, device=device, record_dir=str(fallback_records))
    fn_padded()
    exp_padded = fn_padded.out.clone()
    fn_padded.out.zero_()
    fn_fallback()
    exp_fallback = fn_fallback.out.clone()
    fn_fallback.out.zero_()
    torch.cuda.synchronize(device)

    options = dict(_OPTIONS, max_autotune=False, autotune_local_cache=False)
    path_padded = tmp_path / "padded.bin"
    path_fallback = tmp_path / "fallback.bin"

    # Two helper GPUs allow exact ordinal-1 padding in spawned workers.
    with CompilePool(device, workers=2, compile_gpus=(0, 1), options=options) as pool:
        pool.submit(fn_padded, path_padded).result(timeout=180)
    assert path_padded.is_file()
    pad_rec = _read_worker_records(padded_records)
    assert len(pad_rec) == 1
    assert pad_rec[0]["worker_ordinal"] == 1
    assert pad_rec[0]["physical_uuid"] in {uuid0, uuid1}

    # Single helper GPU for cuda:1 falls back cleanly to ordinal 0 without duplicate CVD entries,
    # and bind_device(cuda:1) relocates the compiled artifact back onto cuda:1 on load.
    with CompilePool(device, workers=1, compile_gpus=(0,), options=options) as pool:
        pool.submit(fn_fallback, path_fallback).result(timeout=180)
    assert path_fallback.is_file()
    fb_rec = _read_worker_records(fallback_records)
    assert len(fb_rec) == 1
    assert fb_rec[0]["worker_ordinal"] == 0
    assert fb_rec[0]["physical_uuid"] == uuid0

    for fn, path, exp in ((fn_padded, path_padded, exp_padded), (fn_fallback, path_fallback, exp_fallback)):
        with path.open("rb") as f, bind_device(device):
            artifact = torch.compiler.load_compiled_function(f)
        fn.out.zero_()
        artifact(fn)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(fn.out, exp, atol=1e-5, rtol=1e-5)


def test_masked_external_helper_gpu_compiles_via_uuid_after_parent_cvd_restriction(tmp_path):
    """Simulate CLI environment.apply() restricting parent CUDA_VISIBLE_DEVICES to serving GPU 0
    while CompilePool compiles on masked helper GPU 1 identified by its NVML UUID."""
    uuid0 = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    uuid1 = f"GPU-{torch.cuda.get_device_properties(1).uuid}"
    out_path = tmp_path / "masked_helper.bin"
    record_dir = tmp_path / "masked_records"
    record_dir.mkdir()
    script = """
import os
import sys
from pathlib import Path
import torch
from ignition.preparation.compile_pool import CompilePool
from ignition.preparation.compilation import _OPTIONS
from ignition.preparation.device_binding import bind_device
from tests.preparation.test_compile_pool_multi_gpu_cuda import _DistinctForward

helper_uuid = sys.argv[1]
out_path = Path(sys.argv[2])
record_dir = sys.argv[3]
parent_cvd = os.environ["CUDA_VISIBLE_DEVICES"]
assert torch.cuda.device_count() == 1
device = torch.device("cuda:0")
torch.cuda.set_device(device)
fn = _DistinctForward(scale=1.75, dim=1024, device=device, record_dir=record_dir)
fn()
expected = fn.out.clone()
fn.out.zero_()
torch.cuda.synchronize(device)

options = dict(_OPTIONS, max_autotune=False, autotune_local_cache=False)
with CompilePool(device, compile_workers=1, compile_gpus=(helper_uuid,), options=options) as pool:
    pool.submit(fn, out_path).result(timeout=180)
assert os.environ["CUDA_VISIBLE_DEVICES"] == parent_cvd

with out_path.open("rb") as f, bind_device(device):
    artifact = torch.compiler.load_compiled_function(f)
fn.out.zero_()
artifact(fn)
torch.cuda.synchronize(device)
torch.testing.assert_close(fn.out, expected, atol=1e-5, rtol=1e-5)
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = uuid0
    repo_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join([repo_root, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    subprocess.run(
        [sys.executable, "-c", script, uuid1, str(out_path), str(record_dir)],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    assert out_path.is_file()
    records = _read_worker_records(record_dir)
    assert len(records) == 1
    assert records[0]["physical_uuid"] == uuid1
    assert records[0]["physical_uuid"] != uuid0
    assert records[0]["worker_ordinal"] == 0


def _tp2_single_helper_rank(rank: int, store_path: str, cache_root: str, record_dir: str, helper_uuid: str, outcome):
    import torch.distributed as dist

    try:
        os.environ["GLOO_SOCKET_IFNAME"] = "lo"
        dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2)
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        variant = "sample" if rank == 0 else "consume"
        with torch.no_grad():
            functions = {
                f"fwd_{i}": _DistinctForward(
                    scale=0.75 + 0.5 * i + 0.1 * rank,
                    dim=1024 + 128 * i,
                    device=device,
                    record_dir=record_dir,
                    variant=variant,
                )
                for i in range(2)
            }
            signatures = {name: GraphSignature("decode", 1, 1) for name in functions}
            expected = {}
            for name, fn in functions.items():
                fn()
                expected[name] = fn.out.clone()
                fn.out.zero_()
            torch.cuda.synchronize(device)

            options = dict(_OPTIONS, max_autotune=False, autotune_local_cache=False)
            cache = ForwardCache(
                namespace={"model": "tp2-single-helper-cuda-test"},
                device=device,
                root=Path(cache_root),
                compile_workers=1,
                compile_gpus=(helper_uuid,),
                options=options,
            )
            coordinator = SimpleNamespace(
                group=dist.group.WORLD,
                ranks=(0, 1),
                hosts=("local", "local"),
                spans_hosts=False,
                local_ranks=2,
                barrier=lambda _key, _ranks: dist.monitored_barrier(group=dist.group.WORLD),
            )
            compiled = cache.prepare_many(functions, signatures, coordinator=coordinator)
            for name, fn in functions.items():
                fn.out.zero_()
                compiled[name]()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(fn.out, expected[name], atol=1e-5, rtol=1e-5)
        outcome.put((rank, {"ok": True, "names": sorted(compiled)}))
    except BaseException:  # noqa: BLE001
        import traceback

        outcome.put((rank, {"ok": False, "error": traceback.format_exc()}))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_coordinated_tp2_single_helper_gpu_lends_and_compiles_on_helper_uuid(tmp_path):
    """Two-rank TP2 with a single helper GPU: rank 1 lends its forwards to rank 0,
    every compiler worker executes on the helper GPU's physical UUID, and both ranks
    load and run their compiled forwards on their own serving devices."""
    uuid0 = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    uuid1 = f"GPU-{torch.cuda.get_device_properties(1).uuid}"
    record_dir = tmp_path / "tp2_records"
    cache_root = tmp_path / "tp2_cache"
    record_dir.mkdir()
    cache_root.mkdir()

    ctx = multiprocessing.get_context("spawn")
    outcome = ctx.Queue()
    procs = [
        ctx.Process(
            target=_tp2_single_helper_rank,
            args=(rank, str(tmp_path / "store"), str(cache_root), str(record_dir), uuid1, outcome),
        )
        for rank in range(2)
    ]
    for proc in procs:
        proc.start()
    results = dict(outcome.get(timeout=240) for _ in procs)
    for proc in procs:
        proc.join(timeout=60)
        assert proc.exitcode == 0

    for rank in (0, 1):
        assert results[rank]["ok"], results[rank].get("error")
        assert results[rank]["names"] == ["fwd_0", "fwd_1"]

    records = _read_worker_records(record_dir)
    # Two variants ("sample" on rank 0, "consume" on rank 1) x 2 forwards = 4 compilations,
    # ALL executed inside workers bound to helper GPU 1 (never GPU 0).
    assert len(records) == 4
    assert {item["physical_uuid"] for item in records} == {uuid1}
    assert uuid0 not in {item["physical_uuid"] for item in records}
