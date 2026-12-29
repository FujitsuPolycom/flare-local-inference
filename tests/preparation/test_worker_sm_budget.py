# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for persistent-worker and KV-codec SM partition budgets in CoreStorage."""

from contextlib import contextmanager, nullcontext
from concurrent.futures import Future
import dataclasses
import sys
from types import SimpleNamespace

import pytest
import torch

from ignition.declaration import Checkpoint, RankCosts, Recipe
from ignition.parameters import RecipeParameters
from ignition.planning import Gpu, Plan
from ignition.preparation import aot, compile_pool, core_storage, kv_codec
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.kv_codec import (
    active_codec_sm_budget,
    active_sm_cap,
    codec_sm_headroom_warning,
    compute_codec_sm_partition_budget,
    effective_device_sm_count,
    reserve_codec_sm_budget,
)


def _install_fake_cuda_sm_driver(
    monkeypatch,
    *,
    total_sms: int,
    min_sm_partition_size: int,
    sm_coscheduled_alignment: int,
    driver_version: int = 13010,
):
    """Install a fake CUDA driver SM geometry provider and b12x SM-limit tracker."""
    import b12x._lib.utils.device as b12x_dev

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "init", lambda: None)

    fake_res = SimpleNamespace(
        sm=SimpleNamespace(
            smCount=total_sms,
            minSmPartitionSize=min_sm_partition_size,
            smCoscheduledAlignment=sm_coscheduled_alignment,
        )
    )
    fake_driver = SimpleNamespace(
        CUresult=SimpleNamespace(CUDA_SUCCESS=0),
        CUdevResourceType=SimpleNamespace(CU_DEV_RESOURCE_TYPE_SM=0),
        cuDeviceGet=lambda ordinal: (0, ordinal),
        cuDeviceGetDevResource=lambda _dev, _kind: (0, fake_res),
        cuDevSmResourceSplit=object(),
        cuDriverGetVersion=lambda: (0, driver_version),
    )
    fake_cuda_pkg = SimpleNamespace(bindings=SimpleNamespace(driver=fake_driver))
    monkeypatch.setitem(sys.modules, "cuda", fake_cuda_pkg)
    monkeypatch.setitem(sys.modules, "cuda.bindings", fake_cuda_pkg.bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", fake_driver)

    active_limits: dict[int, list[int]] = {}
    recorded_limits: list[tuple[str, int, int]] = []

    @contextmanager
    def _fake_limit_active_sm_count(max_sms, *, device=None):
        assert isinstance(device, int) and not isinstance(device, bool)
        active_limits.setdefault(device, []).append(int(max_sms))
        recorded_limits.append(("enter", int(max_sms), device))
        try:
            yield min(active_limits[device])
        finally:
            active_limits[device].pop()
            if not active_limits[device]:
                active_limits.pop(device, None)
            recorded_limits.append(("exit", int(max_sms), device))

    def _fake_active_sm_count_limit(device=None):
        assert isinstance(device, int) and not isinstance(device, bool)
        stack = active_limits.get(device)
        return min(stack) if stack else None

    monkeypatch.setattr(
        b12x_dev, "limit_active_sm_count", _fake_limit_active_sm_count, raising=False
    )
    monkeypatch.setattr(
        b12x_dev, "active_sm_count_limit", _fake_active_sm_count_limit, raising=False
    )
    return _fake_limit_active_sm_count, recorded_limits


def _fake_core_storage(*, device=0, worker_sm_count=0):
    storage = object.__new__(CoreStorage)
    storage.device = device
    storage.worker_sm_count = worker_sm_count
    storage._scope = nullcontext()
    storage.numeric_storage = nullcontext()
    storage._device_constant_allocator_cm = lambda: None
    storage._persistent_arena = None
    storage._persistent_model_owned = False
    storage._enter_stacks = []
    storage.library = SimpleNamespace(flare_core_error=lambda: None)
    return storage


@pytest.mark.parametrize("total_sms", [40, 44, 48])
@pytest.mark.parametrize(
    ("worker_sm_count", "reserve_codec", "expected_worker", "expected_codec"),
    [
        (0, False, 0, 0),
        (0, True, 0, 2),
        (8, False, 8, 0),
        (8, True, 8, 2),
    ],
)
def test_core_storage_sm_budget_matrix_gb10_alignment(
    monkeypatch,
    tmp_path,
    total_sms,
    worker_sm_count,
    reserve_codec,
    expected_worker,
    expected_codec,
):
    """Verify all four (worker, codec) combinations on 40/44/48-SM GPUs with 2-SM alignment."""
    _, recorded = _install_fake_cuda_sm_driver(
        monkeypatch,
        total_sms=total_sms,
        min_sm_partition_size=2,
        sm_coscheduled_alignment=2,
    )
    storage = _fake_core_storage(device=0, worker_sm_count=worker_sm_count)
    expected_reserved = expected_worker + expected_codec
    expected_effective = total_sms - expected_reserved

    with export_options(tmp_path, reserve_kv_codec_sms=reserve_codec):
        cm = storage._codec_sm_budget_cm()
        if expected_reserved == 0:
            assert cm is None
        else:
            assert cm is not None
        with storage:
            assert effective_device_sm_count(0, total_sms) == expected_effective
            if expected_reserved == 0:
                assert active_codec_sm_budget(0) is None
                assert active_sm_cap(0) is None
            else:
                active = active_codec_sm_budget(0)
                assert active is not None
                assert active.worker_sms == expected_worker
                assert active.codec_sms == expected_codec
                assert active.reserved_sms == expected_reserved
                assert active.target_compute_sms == expected_effective
                assert active.feasible is True
                assert active_sm_cap(0) == expected_effective
        assert active_codec_sm_budget(0) is None
        assert active_sm_cap(0) is None
        assert effective_device_sm_count(0, total_sms) == total_sms

    if expected_reserved == 0:
        assert recorded == []
    else:
        assert recorded == [("enter", expected_effective, 0), ("exit", expected_effective, 0)]


@pytest.mark.parametrize("total_sms", [40, 44, 48])
@pytest.mark.parametrize("structured_split", [True, False])
@pytest.mark.parametrize(
    ("worker_sm_count", "reserve_codec", "expected_worker", "expected_codec"),
    [
        (0, False, 0, 0),
        (0, True, 0, 8),
        (8, False, 8, 0),
        (8, True, 8, 8),
    ],
)
def test_core_storage_sm_budget_matrix_8sm_alignment(
    monkeypatch,
    tmp_path,
    total_sms,
    structured_split,
    worker_sm_count,
    reserve_codec,
    expected_worker,
    expected_codec,
):
    """Verify 40/44/48-SM GPUs with 8-SM co-scheduled alignment under structured and count splits."""
    _, recorded = _install_fake_cuda_sm_driver(
        monkeypatch,
        total_sms=total_sms,
        min_sm_partition_size=8,
        sm_coscheduled_alignment=8,
        driver_version=13010 if structured_split else 13000,
    )
    storage = _fake_core_storage(device=0, worker_sm_count=worker_sm_count)
    expected_reserved = expected_worker + expected_codec
    remaining = total_sms - expected_reserved
    expected_target = remaining if structured_split else (remaining // 8) * 8

    with export_options(tmp_path, reserve_kv_codec_sms=reserve_codec):
        with storage:
            if expected_reserved == 0:
                assert active_codec_sm_budget(0) is None
                assert effective_device_sm_count(0, total_sms) == total_sms
            else:
                active = active_codec_sm_budget(0)
                assert active is not None
                assert active.worker_sms == expected_worker
                assert active.codec_sms == expected_codec
                assert active.reserved_sms == expected_reserved
                assert active.structured_split is structured_split
                assert active.target_compute_sms == expected_target
                assert active.feasible is True
                assert effective_device_sm_count(0, total_sms) == expected_target
        assert active_codec_sm_budget(0) is None
        assert effective_device_sm_count(0, total_sms) == total_sms

    if expected_reserved == 0:
        assert recorded == []
    else:
        assert recorded == [("enter", expected_target, 0), ("exit", expected_target, 0)]


def test_worker_sm_alignment_matches_helios_plan_sm_split():
    """Verify worker SM count aligns up to max(requested, min_partition) at coscheduled alignment."""
    # Worker request below min_partition (5 < 8) rounds up to 8.
    b_small = compute_codec_sm_partition_budget(
        48,
        min_sm_partition_size=8,
        sm_coscheduled_alignment=8,
        worker_sm_count=5,
        reserve_codec=False,
    )
    assert b_small.worker_sms == 8
    assert b_small.codec_sms == 0
    assert b_small.reserved_sms == 8
    assert b_small.target_compute_sms == 40
    assert b_small.feasible is True

    # Worker request above alignment (10 with align=8) rounds up to 16.
    b_unaligned = compute_codec_sm_partition_budget(
        48,
        min_sm_partition_size=8,
        sm_coscheduled_alignment=8,
        worker_sm_count=10,
        reserve_codec=True,
    )
    assert b_unaligned.worker_sms == 16
    assert b_unaligned.codec_sms == 8
    assert b_unaligned.reserved_sms == 24
    assert b_unaligned.target_compute_sms == 24
    assert b_unaligned.feasible is True

    # Zero reservation (worker=0, reserve_codec=False) is infeasible as a partition budget.
    b_none = compute_codec_sm_partition_budget(
        48,
        min_sm_partition_size=8,
        sm_coscheduled_alignment=8,
        worker_sm_count=0,
        reserve_codec=False,
    )
    assert b_none.worker_sms == 0
    assert b_none.codec_sms == 0
    assert b_none.reserved_sms == 0
    assert b_none.remaining_compute_sms == 48
    assert b_none.feasible is False


def test_core_storage_worker_sm_budget_propagates_to_forward_cache_and_compile_pool(
    monkeypatch, tmp_path
):
    """Verify CoreStorage SM budgets propagate through ForwardCache keys and CompilePool workers."""
    import flashinfer  # noqa: F401 - initialize tvm_ffi before patching cuda.bindings.driver
    from torch._inductor.compile_worker import subproc_pool
    from ignition.preparation import forward_metadata, host_memory

    _install_fake_cuda_sm_driver(
        monkeypatch,
        total_sms=48,
        min_sm_partition_size=8,
        sm_coscheduled_alignment=8,
    )
    props = SimpleNamespace(
        name="NVIDIA GB10", major=12, minor=1, multi_processor_count=48, is_integrated=True
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: props)
    monkeypatch.setattr(
        aot, "runtime_patches", SimpleNamespace(apply=lambda: None, identity=lambda: "id")
    )

    # 48-SM with 8-SM alignment yields distinct effective SM counts:
    # worker=0/codec=off -> 48, worker=8/codec=off -> 40, worker=8/codec=on -> 32.
    with export_options(tmp_path, reserve_kv_codec_sms=False):
        with _fake_core_storage(device=0, worker_sm_count=0):
            fc_uncapped = aot.ForwardCache(namespace={"k": "v"}, device="cuda:0", root=tmp_path)
        with _fake_core_storage(device=0, worker_sm_count=8):
            fc_worker_only = aot.ForwardCache(namespace={"k": "v"}, device="cuda:0", root=tmp_path)
    with export_options(tmp_path, reserve_kv_codec_sms=True):
        with _fake_core_storage(device=0, worker_sm_count=8):
            fc_worker_and_codec = aot.ForwardCache(
                namespace={"k": "v"}, device="cuda:0", root=tmp_path
            )

    assert fc_uncapped._key_tail[-1] == 48
    assert fc_worker_only._key_tail[-1] == 40
    assert fc_worker_and_codec._key_tail[-1] == 32
    assert len({fc_uncapped.root, fc_worker_only.root, fc_worker_and_codec.root}) == 3

    # Verify CompilePool snapshots and rebinds both worker-only (40) and worker+codec (32) caps.
    captured = []

    class _FakeExecutor:
        def __init__(self, *_a, **_kw):
            pass

        def submit(self, fn, *args):
            captured.append((fn, args))
            future = Future()
            future.set_result(None)
            return future

        def shutdown(self):
            pass

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (48 << 30, 96 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 64 << 30)
    monkeypatch.setattr(subproc_pool, "SubprocPool", _FakeExecutor)
    monkeypatch.setattr(compile_pool, "ProcessPoolExecutor", _FakeExecutor)

    with export_options(tmp_path, reserve_kv_codec_sms=False):
        with _fake_core_storage(device=0, worker_sm_count=8):
            with compile_pool.CompilePool("cuda:0", workers=1) as pool:
                pool.submit(SimpleNamespace(), tmp_path / "worker_only.bin")
    with export_options(tmp_path, reserve_kv_codec_sms=True):
        with _fake_core_storage(device=0, worker_sm_count=8):
            with compile_pool.CompilePool("cuda:0", workers=1) as pool:
                pool.submit(SimpleNamespace(), tmp_path / "worker_and_codec.bin")

    assert len(captured) == 2
    assert captured[0][1][7][1] == 40
    assert captured[0][1][7][0].worker_sms == 8
    assert captured[0][1][7][0].codec_sms == 0
    assert captured[1][1][7][1] == 32
    assert captured[1][1][7][0].worker_sms == 8
    assert captured[1][1][7][0].codec_sms == 8

    # Rebind each captured snapshot inside _compile_forward and confirm effective_device_sm_count.
    observed_in_worker = []
    monkeypatch.setattr(compile_pool.runtime_patches, "apply", lambda: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda _n: None)
    monkeypatch.setattr(torch, "set_grad_enabled", lambda _f: None)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(forward_metadata, "loads", lambda _p: SimpleNamespace())
    monkeypatch.setattr(
        aot,
        "aot_forward",
        lambda *_a, **_kw: observed_in_worker.append(
            (active_codec_sm_budget(0), active_sm_cap(0), effective_device_sm_count(0, 48))
        )
        or "artifact",
    )
    monkeypatch.setattr(aot, "_save_compiled_function", lambda *_a: None)

    compile_pool._compile_forward(*captured[0][1])
    compile_pool._compile_forward(*captured[1][1])

    assert observed_in_worker == [
        (captured[0][1][7][0], 40, 40),
        (captured[1][1][7][0], 32, 32),
    ]
    assert active_codec_sm_budget(0) is None
    assert active_sm_cap(0) is None


def test_edge_cases_non_cuda_small_sm_already_capped_and_validation(monkeypatch, tmp_path):
    """Verify non-CUDA, infeasible small-SM, already-capped, and invalid-input edge cases."""
    fake_limit, recorded = _install_fake_cuda_sm_driver(
        monkeypatch,
        total_sms=48,
        min_sm_partition_size=8,
        sm_coscheduled_alignment=8,
    )

    # Non-CUDA / invalid device ordinals yield None without recording an active budget.
    for bad_device in ("cpu", -1, True):
        with reserve_codec_sm_budget(bad_device, worker_sm_count=8, reserve_codec=False) as budget:
            assert budget is None
            assert active_codec_sm_budget(0) is None
    assert recorded == []

    # worker=0 and reserve_codec=False is an immediate no-op without querying the driver.
    queried = []
    orig_query = kv_codec.query_codec_sm_partition_budget
    monkeypatch.setattr(
        kv_codec,
        "query_codec_sm_partition_budget",
        lambda *a, **kw: queried.append((a, kw)) or orig_query(*a, **kw),
    )
    with reserve_codec_sm_budget(0, worker_sm_count=0, reserve_codec=False) as noop_budget:
        assert noop_budget is None
    assert queried == []
    monkeypatch.setattr(kv_codec, "query_codec_sm_partition_budget", orig_query)

    # Already-capped tighter outer scope (28 SMs) stays tighter than inner worker-only (40 SMs).
    with fake_limit(28, device=0):
        with reserve_codec_sm_budget(0, worker_sm_count=8, reserve_codec=False) as inner:
            assert inner is not None and inner.target_compute_sms == 40
            assert active_sm_cap(0) == 28
            assert effective_device_sm_count(0, 48) == 28
        assert active_sm_cap(0) == 28
        assert effective_device_sm_count(0, 48) == 28
    assert active_sm_cap(0) is None

    # Looser outer codec-only cap (40 SMs) + tighter inner worker+codec cap (32 SMs).
    with reserve_codec_sm_budget(0, worker_sm_count=0, reserve_codec=True) as outer:
        assert outer is not None and outer.target_compute_sms == 40
        assert effective_device_sm_count(0, 48) == 40
        with reserve_codec_sm_budget(0, worker_sm_count=8, reserve_codec=True) as nested:
            assert nested is not None and nested.target_compute_sms == 32
            assert active_codec_sm_budget(0) == nested
            assert effective_device_sm_count(0, 48) == 32
        assert active_codec_sm_budget(0) == outer
        assert effective_device_sm_count(0, 48) == 40
    assert active_codec_sm_budget(0) is None

    # Small-SM GPU where worker + codec leaves < min_partition_size is infeasible
    # (stays uncapped during capture until export-time headroom verification catches it).
    _install_fake_cuda_sm_driver(
        monkeypatch,
        total_sms=16,
        min_sm_partition_size=8,
        sm_coscheduled_alignment=8,
    )
    with reserve_codec_sm_budget(0, worker_sm_count=8, reserve_codec=True) as infeasible:
        assert infeasible is not None
        assert infeasible.feasible is False
        assert infeasible.target_compute_sms == 0
        assert active_codec_sm_budget(0) is None
        assert active_sm_cap(0) is None
        assert effective_device_sm_count(0, 16) == 16

    # Small-SM GPU where worker-only leaves < min_partition_size (12 - 8 = 4 < 8) is infeasible.
    _install_fake_cuda_sm_driver(
        monkeypatch,
        total_sms=12,
        min_sm_partition_size=8,
        sm_coscheduled_alignment=8,
    )
    with reserve_codec_sm_budget(0, worker_sm_count=8, reserve_codec=False) as infeasible_worker:
        assert infeasible_worker is not None
        assert infeasible_worker.feasible is False
        assert infeasible_worker.target_compute_sms == 4
        assert active_codec_sm_budget(0) is None
        assert active_sm_cap(0) is None

    # Invalid CoreStorage worker_sm_count fails before CUDA initialization.
    for bad_worker in (-1, True, 1 << 32, "8", None):
        with pytest.raises(ValueError, match="persistent worker SM count"):
            CoreStorage(worker_sm_count=bad_worker)

    bad_storage = _fake_core_storage(device=0, worker_sm_count=-2)
    with pytest.raises(ValueError, match="persistent worker SM count"):
        bad_storage._codec_sm_budget_cm()

    with pytest.raises(TypeError, match="reserve_codec"):
        compute_codec_sm_partition_budget(
            48, min_sm_partition_size=2, sm_coscheduled_alignment=2, reserve_codec=1  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="reserve_codec"):
        with reserve_codec_sm_budget(0, reserve_codec="yes"):  # type: ignore[arg-type]
            pass
    with pytest.raises(ValueError, match="worker_sm_count"):
        with reserve_codec_sm_budget(0, worker_sm_count=-1):
            pass


def test_headroom_warning_handles_worker_only_and_zero_reservation():
    worker_only = compute_codec_sm_partition_budget(
        48,
        min_sm_partition_size=8,
        sm_coscheduled_alignment=8,
        worker_sm_count=8,
        reserve_codec=False,
    )
    assert codec_sm_headroom_warning({"prefill": 40}, worker_only) is None
    overflow = codec_sm_headroom_warning({"prefill": 48}, worker_only)
    assert overflow is not None
    assert "persistent worker (8 SMs)" in overflow
    assert "GPU KV codec" not in overflow
    assert "--lossless-kv-compression" not in overflow

    infeasible_worker = compute_codec_sm_partition_budget(
        12,
        min_sm_partition_size=8,
        sm_coscheduled_alignment=8,
        worker_sm_count=8,
        reserve_codec=False,
    )
    infeasible_msg = codec_sm_headroom_warning({"decode1": 4}, infeasible_worker)
    assert infeasible_msg is not None
    assert "persistent worker cannot form a compute partition" in infeasible_msg
    assert "GPU KV codec" not in infeasible_msg

    zero_reserved = compute_codec_sm_partition_budget(
        48,
        min_sm_partition_size=8,
        sm_coscheduled_alignment=8,
        worker_sm_count=0,
        reserve_codec=False,
    )
    assert codec_sm_headroom_warning({"prefill": 48}, zero_reserved) is None

    # 3-way (worker=8, codec=8) on 48-SM GPU (align=8): compute=32, worker-only=40.
    three_way = compute_codec_sm_partition_budget(
        48,
        min_sm_partition_size=8,
        sm_coscheduled_alignment=8,
        worker_sm_count=8,
        reserve_codec=True,
    )
    # Required 38 <= 40 (worker-only compute) -> cpu and off modes remain unaffected.
    msg_codec_only_issue = codec_sm_headroom_warning({"prefill": 38}, three_way)
    assert msg_codec_only_issue is not None
    assert "--lossless-kv-compression cpu and off remain unaffected" in msg_codec_only_issue

    # Required 44 > 40 (worker-only compute) -> fails startup regardless of KV compression mode.
    msg_exceeds_worker_only = codec_sm_headroom_warning({"prefill": 44}, three_way)
    assert msg_exceeds_worker_only is not None
    assert "regardless of --lossless-kv-compression mode" in msg_exceeds_worker_only
    assert "still leaves only 40 compute SMs" in msg_exceeds_worker_only
    assert "remain unaffected" not in msg_exceeds_worker_only

    # 3-way infeasible where even 2-way worker-only cannot form a compute partition (12 - 8 = 4 < 8).
    three_way_infeasible_both = compute_codec_sm_partition_budget(
        12,
        min_sm_partition_size=8,
        sm_coscheduled_alignment=8,
        worker_sm_count=8,
        reserve_codec=True,
    )
    msg_infeasible_both = codec_sm_headroom_warning({"decode1": 4}, three_way_infeasible_both)
    assert msg_infeasible_both is not None
    assert "regardless of --lossless-kv-compression mode" in msg_infeasible_both
    assert "remain unaffected" not in msg_infeasible_both

    # 3-way infeasible where 2-way worker-only IS feasible (16 - 8 = 8 >= 8).
    three_way_infeasible_codec_only = compute_codec_sm_partition_budget(
        16,
        min_sm_partition_size=8,
        sm_coscheduled_alignment=8,
        worker_sm_count=8,
        reserve_codec=True,
    )
    msg_infeasible_codec_only = codec_sm_headroom_warning(
        {"decode1": 4, "worker": 12},
        three_way_infeasible_codec_only,
        worker_graphs=("worker",),
    )
    assert msg_infeasible_codec_only is not None
    assert "--lossless-kv-compression cpu and off remain unaffected" in msg_infeasible_codec_only

    # Same 3-way infeasible geometry, but a non-worker graph exceeds worker-only compute (12 > 8):
    # cpu and off modes will also fail startup in Helios.
    msg_infeasible_exceeds_worker_only = codec_sm_headroom_warning(
        {"decode1": 12}, three_way_infeasible_codec_only
    )
    assert msg_infeasible_exceeds_worker_only is not None
    assert "regardless of --lossless-kv-compression mode" in msg_infeasible_exceeds_worker_only
    assert "still leaves only 8 compute SMs" in msg_infeasible_exceeds_worker_only
    assert "min_compute_sms=12" in msg_infeasible_exceeds_worker_only
    assert "remain unaffected" not in msg_infeasible_exceeds_worker_only

    # 20-SM GPU (structured_split=True: compute=4 < 8, worker-only=12; structured_split=False:
    # compute=0 < 8, worker-only=8): non-worker graph exceeding worker-only compute must not
    # claim cpu/off remain unaffected.
    rtx_5050_structured = compute_codec_sm_partition_budget(
        20,
        min_sm_partition_size=8,
        sm_coscheduled_alignment=8,
        worker_sm_count=8,
        reserve_codec=True,
        structured_split=True,
    )
    msg_5050_ok_fallback = codec_sm_headroom_warning({"decode1": 12}, rtx_5050_structured)
    assert msg_5050_ok_fallback is not None
    assert "--lossless-kv-compression cpu and off remain unaffected" in msg_5050_ok_fallback

    msg_5050_exceeds = codec_sm_headroom_warning(
        {"decode1": SimpleNamespace(_flare_min_compute_sms=16)},
        rtx_5050_structured,
    )
    assert msg_5050_exceeds is not None
    assert "regardless of --lossless-kv-compression mode" in msg_5050_exceeds
    assert "still leaves only 12 compute SMs" in msg_5050_exceeds
    assert "min_compute_sms=16" in msg_5050_exceeds
    assert "remain unaffected" not in msg_5050_exceeds

    rtx_5050_count_split = compute_codec_sm_partition_budget(
        20,
        min_sm_partition_size=8,
        sm_coscheduled_alignment=8,
        worker_sm_count=8,
        reserve_codec=True,
        structured_split=False,
    )
    msg_5050_count_exceeds = codec_sm_headroom_warning({"decode1": 10}, rtx_5050_count_split)
    assert msg_5050_count_exceeds is not None
    assert "regardless of --lossless-kv-compression mode" in msg_5050_count_exceeds
    assert "still leaves only 8 compute SMs" in msg_5050_count_exceeds
    assert "min_compute_sms=10" in msg_5050_count_exceeds
    assert "remain unaffected" not in msg_5050_count_exceeds


def test_export_model_worker_only_headroom_and_declared_worker_cross_check(monkeypatch, tmp_path):
    """Verify export_model checks worker-only headroom and cross-checks CoreStorage.worker_sm_count."""
    import warnings
    from ignition.preparation import memory_inventory, provenance, runtime_core, tensor_metadata

    fake_cubin = tmp_path / "kv_codec_gpu.cubin"
    fake_cubin.write_bytes(b"\x7fELF")

    monkeypatch.setattr(kv_codec, "compile_gpu_codec_cubin", lambda **_kw: fake_cubin)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda **_kw: [])
    monkeypatch.setattr(tensor_metadata, "live_metadata", lambda *_a, **_kw: ([], []))
    monkeypatch.setattr(provenance, "flush_finalizers", lambda: None)
    monkeypatch.setattr(memory_inventory, "summarize_cuda_segments", lambda *_a, **_kw: {})
    monkeypatch.setattr(memory_inventory, "collect_inventory", lambda *_a, **_kw: {})
    monkeypatch.setattr(runtime_core, "_graphs", lambda *_a, **_kw: [])
    monkeypatch.setattr(
        runtime_core.RuntimeCore,
        "_capture",
        lambda self, *_a, **_kw: setattr(self, "external", {}),
    )
    fake_heliopause = SimpleNamespace(
        current_context=lambda: (0x1000, 0),
        export_synchronize=lambda *_a, **_kw: None,
    )
    monkeypatch.setitem(sys.modules, "flare_heliopause", fake_heliopause)

    def _run_export(
        *,
        declared_worker_sms: int,
        emitted_worker_sms: int,
        min_compute_sms: int,
        has_codec: bool,
        budget,
    ):
        queried = []

        def _fake_query(device, *, worker_sm_count=0, reserve_codec=True):
            queried.append((device, worker_sm_count, reserve_codec))
            return budget

        monkeypatch.setattr(kv_codec, "query_codec_sm_partition_budget", _fake_query)
        storage = SimpleNamespace(
            error=None,
            has_unmapped_persistent=False,
            dynamic_regions=(),
            graph_pool=SimpleNamespace(id=(0, 1)),
            device=0,
            worker_sm_count=declared_worker_sms,
            unused_ranges=lambda **_kw: [],
            transports=(),
            mappings={},
            granularity=2 << 20,
            peer_storage=None,
            host_regions=(),
            numeric_storage=None,
            rank=0,
            world=1,
            local_ranks=1,
            EXTERNAL_FLOOR=0,
            integrated=False,
        )
        images = SimpleNamespace(allocations={}, native=None)
        workers = (
            (SimpleNamespace(name="worker_launch", worker_sm_count=emitted_worker_sms),)
            if emitted_worker_sms > 0
            else ()
        )
        graphs = {"prefill8192": SimpleNamespace(_flare_min_compute_sms=min_compute_sms)}
        if workers:
            graphs["worker_launch"] = SimpleNamespace(_flare_min_compute_sms=48)
        cache_cfg = {"codec_layout": {"revision": 1}} if has_codec else {}
        prepared = SimpleNamespace(
            _consumed=False,
            export_zero_ranges=(),
            buffers={},
            graphs=graphs,
            server_config={"model_contract": {"cache": cache_cfg}},
            export_manifest=lambda: {"graphs": []},
            export_events={},
            core_data=None,
            persistent_workers=workers,
        )
        progress_messages = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            runtime_core.export_model(
                prepared,
                images,
                storage,
                tmp_path / "rank0",
                options={},
                progress=progress_messages.append,
            )
        return [str(item.message) for item in caught], progress_messages, queried

    # 1. Exact match (declared == actual == 8), worker-only (has_codec=False), within 40 compute SMs -> clean.
    worker_only_48 = compute_codec_sm_partition_budget(
        48, min_sm_partition_size=8, sm_coscheduled_alignment=8, worker_sm_count=8, reserve_codec=False
    )
    warns, prog, queried = _run_export(
        declared_worker_sms=8,
        emitted_worker_sms=8,
        min_compute_sms=40,
        has_codec=False,
        budget=worker_only_48,
    )
    assert warns == []
    assert prog == []
    assert queried == [(0, 8, False)]

    # 2. Worker-only overflow (has_codec=False, min_compute_sms=44 > 40) warns cleanly.
    warns, prog, queried = _run_export(
        declared_worker_sms=8,
        emitted_worker_sms=8,
        min_compute_sms=44,
        has_codec=False,
        budget=worker_only_48,
    )
    assert len(warns) == 1
    assert "prefill8192=44" in warns[0]
    assert "persistent worker (8 SMs)" in warns[0]
    assert "GPU KV codec" not in warns[0]
    assert len(prog) == 1
    assert queried == [(0, 8, False)]

    # 3. Worker-only infeasible partition (12-SM GPU, worker=8) warns cleanly.
    worker_only_12 = compute_codec_sm_partition_budget(
        12, min_sm_partition_size=8, sm_coscheduled_alignment=8, worker_sm_count=8, reserve_codec=False
    )
    warns, _, _ = _run_export(
        declared_worker_sms=8,
        emitted_worker_sms=8,
        min_compute_sms=4,
        has_codec=False,
        budget=worker_only_12,
    )
    assert len(warns) == 1
    assert "persistent worker cannot form a compute partition" in warns[0]
    assert "GPU KV codec" not in warns[0]

    # 4. Worker-only geometry query failure names persistent worker (not bundled GPU KV codec).
    warns, _, _ = _run_export(
        declared_worker_sms=8,
        emitted_worker_sms=8,
        min_compute_sms=40,
        has_codec=False,
        budget=None,
    )
    assert len(warns) == 1
    assert "persistent worker min_compute_sms headroom was not verified" in warns[0]
    assert "bundled GPU KV codec" not in warns[0]

    # 5. Undeclared worker (declared=0, emitted=8) emits RuntimeWarning directing to Recipe.worker_sm_count.
    warns, prog, _ = _run_export(
        declared_worker_sms=0,
        emitted_worker_sms=8,
        min_compute_sms=40,
        has_codec=False,
        budget=worker_only_48,
    )
    assert len(warns) == 1
    assert "worker_sm_count=8" in warns[0]
    assert "Recipe.worker_sm_count" in warns[0]
    assert len(prog) == 1

    # 6. Contradictory positive declaration (declared=8, emitted=4 or emitted=0) raises ValueError.
    with pytest.raises(ValueError, match="CoreStorage declared worker_sm_count=8"):
        _run_export(
            declared_worker_sms=8,
            emitted_worker_sms=4,
            min_compute_sms=32,
            has_codec=False,
            budget=worker_only_48,
        )
    with pytest.raises(ValueError, match="CoreStorage declared worker_sm_count=8"):
        _run_export(
            declared_worker_sms=8,
            emitted_worker_sms=0,
            min_compute_sms=32,
            has_codec=False,
            budget=worker_only_48,
        )


def test_recipe_and_plan_worker_sm_count_declaration_and_validation():
    checkpoint = Checkpoint(
        alias="demo",
        repository="org/demo",
        revision="a" * 40,
        architecture="DemoForCausalLM",
        stored_bytes=1 << 30,
        device_bytes=1 << 30,
    )
    gpu = Gpu(
        index=0,
        name="NVIDIA GB10",
        uuid="GPU-0",
        capability=(12, 1),
        total_bytes=128 << 30,
        free_bytes=96 << 30,
        integrated=True,
    )
    base_kwargs = dict(
        name="demo",
        served_model_name="demo",
        checkpoints=(checkpoint,),
        context=4096,
        page_tokens=64,
        ranks={1: RankCosts(state_row_bytes=1 << 20, page_bytes=1 << 20, graph_bytes=1 << 20)},
        prepare=lambda *_a, **_kw: None,
        usage=lambda *_a, **_kw: (),
    )

    default_recipe = Recipe(**base_kwargs)
    assert default_recipe.declared_worker_sm_count() == 0

    static_recipe = Recipe(**base_kwargs, worker_sm_count=8)
    plan_static = Plan(
        recipe=static_recipe,
        checkpoint=checkpoint,
        gpus=(gpu,),
        parameters=RecipeParameters(),
        cache_target=4096,
        cache_states=16,
        pages=64,
        weights_bytes=1 << 30,
        graph_bytes=1 << 20,
    )
    assert plan_static.worker_sm_count == 8
    assert "worker_sm_count" not in {f.name for f in dataclasses.fields(plan_static)}

    dynamic_recipe = Recipe(
        **base_kwargs,
        worker_sm_count=lambda p: 8 if p is not None and p.gpus[0].capability == (12, 1) else 0,
    )
    plan_dynamic = dataclasses.replace(plan_static, recipe=dynamic_recipe)
    assert plan_dynamic.worker_sm_count == 8

    for bad in (-1, True, 1 << 32, "8", None):
        with pytest.raises(ValueError, match="recipe worker_sm_count"):
            Recipe(**base_kwargs, worker_sm_count=bad)  # type: ignore[arg-type]

    bad_callable_recipe = Recipe(**base_kwargs, worker_sm_count=lambda _p: -1)
    with pytest.raises(ValueError, match="recipe worker_sm_count"):
        bad_callable_recipe.declared_worker_sm_count(plan_static)


def test_rank_group_host_ranks_and_tuning_replicas_forward_worker_sm_count(monkeypatch, tmp_path):
    """Verify CoreStorage receives worker_sm_count in local peers, multi-host peers, and tuning replicas."""
    from ignition.preparation import host_ranks, rank_group, tuning_replicas

    # 1. tuning_replicas._replica forwards plan.worker_sm_count into CoreStorage.
    recorded_replica_kwargs = []

    class _CaptureStorage:
        def __init__(self, **kwargs):
            recorded_replica_kwargs.append(kwargs)
            self.host_regions = ()

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    checkpoint = Checkpoint(
        alias="demo",
        repository="org/demo",
        revision="a" * 40,
        architecture="DemoForCausalLM",
        stored_bytes=1 << 30,
        device_bytes=1 << 30,
    )
    gpu = Gpu(
        index=0,
        name="NVIDIA GB10",
        uuid="GPU-0",
        capability=(12, 1),
        total_bytes=128 << 30,
        free_bytes=96 << 30,
        integrated=True,
    )
    recipe = Recipe(
        name="demo-worker",
        served_model_name="demo-worker",
        checkpoints=(checkpoint,),
        context=4096,
        page_tokens=64,
        ranks={1: RankCosts(state_row_bytes=1 << 20, page_bytes=1 << 20, graph_bytes=1 << 20)},
        prepare=lambda *_a, **_kw: (_ for _ in ()).throw(tuning_replicas.TuningComplete()),
        usage=lambda *_a, **_kw: (),
        worker_sm_count=8,
    )
    plan_values = dict(
        checkpoint=checkpoint,
        gpus=(gpu,),
        parameters=RecipeParameters(),
        cache_target=4096,
        cache_states=16,
        pages=64,
        weights_bytes=1 << 30,
        graph_bytes=1 << 20,
    )
    monkeypatch.setattr(tuning_replicas, "_resolve_recipe", lambda _p, _n: recipe)
    monkeypatch.setattr(core_storage, "CoreStorage", _CaptureStorage)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setitem(
        sys.modules,
        "flare_heliopause",
        SimpleNamespace(bind_parent_lifetime=lambda _pid: None),
    )

    tuning_replicas._replica(
        1,
        recipe.prepare,
        recipe.name,
        tmp_path,
        plan_values,
        ("GPU-0",),
        {},
        (),
        None,
    )
    assert recorded_replica_kwargs == [{"world": 1, "worker_sm_count": 8}]

    # 2. rank_group._peer receives worker_sm_count and passes it to CoreStorage.
    recorded_peer_kwargs = []

    class _PeerStorage:
        def __init__(self, **kwargs):
            recorded_peer_kwargs.append(kwargs)
            self.host_regions = ()

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr(core_storage, "CoreStorage", _PeerStorage)
    monkeypatch.setattr(
        rank_group.dist,
        "init_process_group",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(rank_group.dist, "destroy_process_group", lambda: None)
    monkeypatch.setattr(rank_group, "local_progress_pair", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(
        "ignition.preparation.module_images.ModuleImages",
        lambda: nullcontext(),
    )

    class _FakeControl:
        def send(self, _v):
            pass

        def recv(self):
            return "close"

        def close(self):
            pass

    monkeypatch.setattr("os._exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))
    with pytest.raises(SystemExit) as exited:
        rank_group._peer(
            1,
            tmp_path,
            SimpleNamespace(devices=(0, 1), retain_graphs=False),
            1,
            "unused",
            SimpleNamespace(close=lambda: None),
            _FakeControl(),
            lambda *_a, **_kw: (_ for _ in ()).throw(rank_group.TuningComplete()),
            True,
            True,
            (),
            None,
            None,
            None,
            8,
        )
    assert exited.value.code == 0
    assert recorded_peer_kwargs == [{"rank": 1, "world": 2, "device": 1, "worker_sm_count": 8}]

    # 3. host_ranks.serve_peer extracts assignment["worker_sm_count"] into CoreStorage.
    recorded_host_peer_kwargs = []

    class _HostPeerStorage:
        def __init__(self, **kwargs):
            recorded_host_peer_kwargs.append(kwargs)
            self.host_regions = ()

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr(core_storage, "CoreStorage", _HostPeerStorage)
    json_messages = iter(
        [
            {"cmd": "checkpoint-source", "repository": "org/demo", "revision": "a" * 40},
            {"cmd": "close"},
        ]
    )
    assignment = {
        "store": ("127.0.0.1", 12345),
        "config": SimpleNamespace(retain_graphs=False),
        "prepare": lambda *_a, **_kw: SimpleNamespace(
            memory_report={}, manifest=lambda: {}, close=lambda: None
        ),
        "exporting": True,
        "export_options": None,
        "worker_sm_count": 8,
    }
    sent = []

    class _RemoteSource:
        stats = {"payload_bytes": 0}
        streams = 1

        def __init__(self, *_a, **_kw):
            pass

        def activate(self):
            return nullcontext(tmp_path)

        def finish(self, **_kw):
            pass

        def report(self):
            return {"transport": "tcp", "payload_seconds": 0.1, "payload_gbps": 1.0}

        def close_transport(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(host_ranks, "_watch_until_closed", lambda *_a, **_kw: None)
    monkeypatch.setattr(host_ranks, "receive_json", lambda _c: next(json_messages))
    monkeypatch.setattr(host_ranks, "receive_assignment", lambda _c: assignment)
    monkeypatch.setattr(host_ranks, "send_json", lambda _c, obj: sent.append(obj))
    monkeypatch.setattr(host_ranks, "_remap_peer_config", lambda cfg, **_kw: cfg)
    monkeypatch.setattr(host_ranks, "_use_interface", lambda _h: None)
    monkeypatch.setattr("ignition.preparation.checkpoint_source.RemoteSource", _RemoteSource)
    monkeypatch.setattr("ignition.preparation.checkpoint_source.token", lambda _p: b"tok")
    monkeypatch.setattr(torch.distributed, "TCPStore", lambda *_a, **_kw: object())
    monkeypatch.setattr(torch.distributed, "init_process_group", lambda *_a, **_kw: None)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda: None)
    monkeypatch.setattr(
        "ignition.preparation.module_images.ModuleImages",
        lambda: nullcontext(),
    )

    control = SimpleNamespace(getsockname=lambda: ("127.0.0.1", 1), close=lambda: None)
    executor = SimpleNamespace(close=lambda: None)
    host_ranks.serve_peer(control, executor, 1, 2, hub_cache=tmp_path, identity="test-id")
    assert recorded_host_peer_kwargs == [
        {"rank": 1, "world": 2, "device": 0, "local_ranks": 1, "worker_sm_count": 8}
    ]
