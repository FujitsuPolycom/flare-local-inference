# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Dispatch, residency-guard, SM-floor, and fake-tensor tracing tests for FlashInfer filtering."""

import io
import math
import os
import sys
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from ignition.components import flashinfer_sampling as mod
from ignition.preparation.aot import _serialized_invocations
from ignition.preparation.compilation import _lower_storage

_OPTIN_SMEM_99KIB = 101376
_OPTIN_SMEM_SM87 = 166912
_CUDA_ONLY = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an explicitly assigned CUDA_VISIBLE_DEVICES",
)


@torch.library.custom_op(
    "flare_test_sampling::top_p_renorm_probs_out",
    mutates_args=("output", "workspace"),
)
def _test_top_p_renorm_probs_out(
    probs: torch.Tensor,
    output: torch.Tensor,
    top_p: torch.Tensor,
    top_p_val: float,
    is_deterministic: bool,
    workspace: torch.Tensor,
) -> None:
    pass


@_test_top_p_renorm_probs_out.register_fake
def _fake_test_top_p_renorm_probs_out(*args):
    pass


def _cuda_props(sm_count, optin_smem=_OPTIN_SMEM_99KIB, default_smem=49152):
    return SimpleNamespace(
        multi_processor_count=sm_count,
        shared_memory_per_block_optin=optin_smem,
        shared_memory_per_block=default_smem,
    )


def _fake_logits(vocab_size, device=None, elem_bytes=4, rows=2):
    return SimpleNamespace(
        label="logits",
        device=device or torch.device("cuda", 1),
        shape=(rows, vocab_size),
        element_size=lambda: elem_bytes,
    )


def _run_filter(monkeypatch, sm_count, vocab_size, pdl, optin_smem=_OPTIN_SMEM_99KIB):
    calls = []
    target_device = torch.device("cuda", 1)
    logits = _fake_logits(vocab_size, device=target_device)
    softmax_probs = SimpleNamespace(label="softmax_probs", device=target_device)

    def _record(name, result=None):
        def _fn(*args):
            calls.append((name, *args))
            return result

        return _fn

    fake_module = SimpleNamespace(softmax=_record("softmax", softmax_probs))
    fake_sampling = SimpleNamespace(get_sampling_module=lambda: fake_module)
    fake_flashinfer_ops = SimpleNamespace(
        top_k_mask_logits_out=_record("top_k_mask_logits_out"),
        top_p_renorm_probs_out=_record("top_p_renorm_probs_out"),
    )
    fake_flare_ops = SimpleNamespace(
        top_k_renorm_probs_inplace=_record("flare.top_k_renorm_probs_inplace"),
    )

    monkeypatch.setattr(mod, "_sampling", lambda: fake_sampling)
    monkeypatch.setattr(mod, "device_support_pdl", _record("pdl", pdl))
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", _record("props", _cuda_props(sm_count, optin_smem))
    )
    monkeypatch.setattr(torch.ops, "flashinfer", fake_flashinfer_ops, raising=False)
    monkeypatch.setattr(torch.ops, "flare", fake_flare_ops, raising=False)

    mod.filter_probabilities_out(
        logits, "top_k", "top_p", "row_states", "softmax_ws", "output", "top_p_ws"
    )
    return calls, logits, softmax_probs, target_device


@pytest.mark.parametrize("sm_count", [8, 16])
@pytest.mark.parametrize("vocab_size", [65536, 154880])
def test_low_sm_multi_cta_fitting_uses_inplace_deterministic_prob_space_top_k(
    monkeypatch, sm_count, vocab_size
):
    calls, logits, softmax_probs, target_device = _run_filter(
        monkeypatch, sm_count, vocab_size, pdl=False
    )
    assert calls == [
        ("props", target_device),
        ("pdl", target_device),
        ("softmax", "softmax_ws", logits, None, 1.0, False),
        ("flare.top_k_renorm_probs_inplace", softmax_probs, "top_k", "row_states"),
        ("top_p_renorm_probs_out", softmax_probs, "output", "top_p", 0.0, True, "top_p_ws"),
    ]


@pytest.mark.parametrize("sm_count,vocab_size", [(8, 16384), (17, 65536), (170, 248320)])
def test_single_cta_or_high_sm_keeps_top_k_mask_logits_out(monkeypatch, sm_count, vocab_size):
    calls, logits, softmax_probs, target_device = _run_filter(
        monkeypatch, sm_count, vocab_size, pdl=True
    )
    assert calls == [
        ("props", target_device),
        ("top_k_mask_logits_out", logits, logits, "top_k", 0, "row_states"),
        ("pdl", target_device),
        ("softmax", "softmax_ws", logits, None, 1.0, True),
        ("top_p_renorm_probs_out", softmax_probs, "output", "top_p", 0.0, True, "top_p_ws"),
    ]


@pytest.mark.parametrize(
    "sm_count,vocab_size,elem_bytes,optin_smem,expected",
    [
        # 99 KiB opt-in SMEM: FP32 per_cta=24320, BF16 per_cta=48640
        (8, 24320, 4, _OPTIN_SMEM_99KIB, False),
        (8, 24321, 4, _OPTIN_SMEM_99KIB, True),
        (8, 194560, 4, _OPTIN_SMEM_99KIB, True),
        (8, 32768, 2, _OPTIN_SMEM_99KIB, False),
        (16, 389120, 4, _OPTIN_SMEM_99KIB, True),
        # SM87 Orin Nano (166,912 B opt-in SMEM): FP32 per_cta=40704
        (8, 40704, 4, _OPTIN_SMEM_SM87, False),
        (8, 248320, 4, _OPTIN_SMEM_SM87, True),
        (8, 325632, 4, _OPTIN_SMEM_SM87, True),
    ],
)
def test_exact_cta_and_sm_boundaries(
    monkeypatch, sm_count, vocab_size, elem_bytes, optin_smem, expected
):
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _dev: _cuda_props(sm_count, optin_smem)
    )
    assert mod._use_prob_space_top_k(_fake_logits(vocab_size, elem_bytes=elem_bytes)) is expected


@pytest.mark.parametrize(
    "sm_count,vocab_size,elem_bytes,optin_smem",
    [
        (8, 194561, 4, _OPTIN_SMEM_99KIB),
        (8, 248320, 4, _OPTIN_SMEM_99KIB),
        (8, 248320, 2, _OPTIN_SMEM_99KIB),
        (8, 325633, 4, _OPTIN_SMEM_SM87),
        (8, 350000, 4, _OPTIN_SMEM_SM87),
        (16, 389121, 4, _OPTIN_SMEM_99KIB),
    ],
)
def test_low_sm_vocab_exceeding_sm_count_fails_fast_instead_of_deadlocking(
    monkeypatch, sm_count, vocab_size, elem_bytes, optin_smem
):
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _dev: _cuda_props(sm_count, optin_smem)
    )
    with pytest.raises(RuntimeError, match="would deadlock its barrier"):
        mod._use_prob_space_top_k(_fake_logits(vocab_size, elem_bytes=elem_bytes))


@pytest.mark.parametrize(
    "props",
    [
        _cuda_props(8, optin_smem=0, default_smem=49152),
        SimpleNamespace(multi_processor_count=8, shared_memory_per_block=49152),
    ],
)
def test_optin_smem_falls_back_to_default_shared_memory(monkeypatch, props):
    # At 49,152 B default SMEM with 4,096 B overhead: FP32 per_cta = 11,264.
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: props)
    assert mod._use_prob_space_top_k(_fake_logits(11264)) is False
    assert mod._use_prob_space_top_k(_fake_logits(11265)) is True
    with pytest.raises(RuntimeError, match="would deadlock its barrier"):
        mod._use_prob_space_top_k(_fake_logits(90113))


@pytest.mark.parametrize("smem_bytes", [4096, 4108])
def test_insufficient_shared_memory_raises_runtime_error(monkeypatch, smem_bytes):
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: _cuda_props(8, optin_smem=smem_bytes, default_smem=smem_bytes),
    )
    with pytest.raises(RuntimeError, match="insufficient for FlashInfer radix top-k"):
        mod._use_prob_space_top_k(_fake_logits(65536))


def test_non_cuda_device_skips_cuda_property_query(monkeypatch):
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device: pytest.fail("should not query CUDA for CPU"),
    )
    assert mod._use_prob_space_top_k(_fake_logits(65536, device=torch.device("cpu"))) is False


def test_custom_op_forwards_exact_csrc_argument_order_and_caches_raw_module(monkeypatch):
    recorded = []
    recorded_probs_for_sm = []
    counts = {"gen": 0, "load": 0}
    fake_raw = SimpleNamespace(top_k_renorm_probs=lambda *args: recorded.append(args))

    def _build_and_load():
        counts["load"] += 1
        return fake_raw

    def _gen_sampling_module():
        counts["gen"] += 1
        return SimpleNamespace(build_and_load=_build_and_load)

    monkeypatch.setattr(
        mod, "_sampling", lambda: SimpleNamespace(gen_sampling_module=_gen_sampling_module)
    )
    monkeypatch.setattr(
        mod, "_record_prob_space_min_compute_sms", recorded_probs_for_sm.append
    )
    mod._raw_sampling_module.cache_clear()
    try:
        probs = torch.zeros((2, 16), dtype=torch.float32)
        top_k = torch.tensor([4, 8], dtype=torch.int32)
        row_states = torch.zeros((2, 64), dtype=torch.uint8)

        torch.ops.flare.top_k_renorm_probs_inplace(probs, top_k, row_states)
        torch.ops.flare.top_k_renorm_probs_inplace(probs, top_k, row_states)

        assert counts == {"gen": 1, "load": 1}
        assert recorded_probs_for_sm == [probs, probs]
        assert len(recorded) == 2
        for p, out, arr, kval, det, rs in recorded:
            assert p is probs and out is probs and arr is top_k
            assert kval == 0 and det is True and rs is row_states
    finally:
        mod._raw_sampling_module.cache_clear()


@pytest.mark.parametrize("bad_dtype", [torch.int64, torch.int16, torch.float32])
def test_custom_op_rejects_non_int32_top_k_without_side_effects(monkeypatch, bad_dtype):
    monkeypatch.setattr(
        mod,
        "_record_prob_space_min_compute_sms",
        lambda _probs: pytest.fail("should reject non-int32 top_k before recording SM floor"),
    )
    monkeypatch.setattr(
        mod,
        "_sampling",
        lambda: pytest.fail("should reject non-int32 top_k before loading raw FlashInfer module"),
    )
    mod._raw_sampling_module.cache_clear()
    probs = torch.zeros((2, 16), dtype=torch.float32)
    top_k = torch.tensor([4, 8], dtype=bad_dtype)
    row_states = torch.zeros((2, 64), dtype=torch.uint8)
    with pytest.raises(TypeError, match="requires torch.int32 top_k"):
        torch.ops.flare.top_k_renorm_probs_inplace(probs, top_k, row_states)


def test_fake_tensor_tracing_rejects_non_int32_top_k():
    def fn(probs, top_k, row_states):
        torch.ops.flare.top_k_renorm_probs_inplace(probs, top_k, row_states)
        return probs

    with FakeTensorMode():
        probs = torch.empty((2, 65536), dtype=torch.float32, device="cuda")
        top_k = torch.full((2,), 50, dtype=torch.int64, device="cuda")
        row_states = torch.empty((1024,), dtype=torch.uint8, device="cuda")
        with pytest.raises(TypeError, match="requires torch.int32 top_k"):
            make_fx(fn, tracing_mode="fake", _allow_non_fake_inputs=True)(
                probs, top_k, row_states
            )


@pytest.mark.parametrize(
    "sm_count,optin_smem,rows,vocab_size,expected_min_sms",
    [
        # 8-SM SM87 single-row 248,320 -> 7 CTAs/group -> 7 SMs
        (8, _OPTIN_SMEM_SM87, 1, 248320, 7),
        # 8-SM SM87 2-row 128,256 -> 2 groups * 4 CTAs/group -> 8 SMs
        (8, _OPTIN_SMEM_SM87, 2, 128256, 8),
        # Non-monotonic overhead window: c_min=4 -> 8 CTAs vs c_max=5 -> 5 CTAs -> max is 8 SMs
        (8, _OPTIN_SMEM_SM87, 2, 164000, 8),
        # Boundary overhead window: c_min=1, c_max=2 at 99 KiB -> max(2, c_min) clamp gives 2/4 SMs
        (8, _OPTIN_SMEM_99KIB, 1, 24500, 2),
        (8, _OPTIN_SMEM_99KIB, 2, 24500, 4),
        # 16-SM 99 KiB export: 248,320 -> 11 CTAs/group (prevents unsafe load on 8-SM SKU)
        (16, _OPTIN_SMEM_99KIB, 1, 248320, 11),
        # Single-CTA vocab does not record a multi-CTA floor
        (8, _OPTIN_SMEM_SM87, 1, 32000, None),
    ],
)
def test_prob_space_min_compute_sms_recording(
    monkeypatch, sm_count, optin_smem, rows, vocab_size, expected_min_sms
):
    recorded_sms = []
    fake_device_mod = SimpleNamespace(record_min_compute_sms=recorded_sms.append)
    monkeypatch.setitem(sys.modules, "b12x._lib.utils.device", fake_device_mod)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _dev: _cuda_props(sm_count, optin_smem)
    )

    mod._record_prob_space_min_compute_sms(_fake_logits(vocab_size, rows=rows))
    assert recorded_sms == ([] if expected_min_sms is None else [expected_min_sms])


def test_prob_space_min_compute_sms_is_noop_when_b12x_unloaded(monkeypatch):
    monkeypatch.delitem(sys.modules, "b12x._lib.utils.device", raising=False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: pytest.fail("should not query CUDA properties when b12x is not loaded"),
    )
    mod._record_prob_space_min_compute_sms(_fake_logits(248320, rows=2))


def test_filter_probabilities_out_traces_lowers_and_serializes_with_fake_cuda_tensors(monkeypatch):
    """Verify compile_forward and aot_forward (make_fx + _lower_storage + _serialized_invocations)."""
    fake_module = SimpleNamespace(
        softmax=lambda _ws, logits, *_args: torch.softmax(logits.float(), dim=-1)
    )
    fake_sampling = SimpleNamespace(get_sampling_module=lambda: fake_module)
    fake_flashinfer_ops = SimpleNamespace(
        top_p_renorm_probs_out=torch.ops.flare_test_sampling.top_p_renorm_probs_out,
    )

    monkeypatch.setattr(mod, "_sampling", lambda: fake_sampling)
    monkeypatch.setattr(mod, "device_support_pdl", lambda _dev: False)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _dev: _cuda_props(8, _OPTIN_SMEM_99KIB)
    )
    monkeypatch.setattr(torch.ops, "flashinfer", fake_flashinfer_ops, raising=False)

    def fn(logits, top_k, top_p, row_states, softmax_ws, output, top_p_ws):
        mod.filter_probabilities_out(
            logits, top_k, top_p, row_states, softmax_ws, output, top_p_ws
        )
        return output

    with FakeTensorMode():
        logits = torch.empty((2, 65536), dtype=torch.float32, device="cuda")
        top_k = torch.full((2,), 50, dtype=torch.int32, device="cuda")
        top_p = torch.full((2,), 0.9, dtype=torch.float32, device="cuda")
        row_states = torch.empty((1024,), dtype=torch.uint8, device="cuda")
        softmax_ws = torch.empty((256,), dtype=torch.uint8, device="cuda")
        output = torch.empty((2, 65536), dtype=torch.float32, device="cuda")
        top_p_ws = torch.empty((1024,), dtype=torch.uint8, device="cuda")

        traced = make_fx(fn, tracing_mode="fake", _allow_non_fake_inputs=True)(
            logits, top_k, top_p, row_states, softmax_ws, output, top_p_ws
        )

    ops = [n.target for n in traced.graph.nodes if n.op == "call_function"]
    assert torch.ops.flare.top_k_renorm_probs_inplace.default in ops

    invocations = _lower_storage(traced)
    serialized = _serialized_invocations(invocations)
    matches = [
        entry
        for entry in serialized
        if entry[0]
        == (
            "op",
            "flare",
            "top_k_renorm_probs_inplace",
            "default",
            "ignition.components.flashinfer_sampling",
        )
    ]
    assert len(matches) == 1
    mutability = {pos: mutable for pos, mutable, _storage_idx, _desc in matches[0][3]}
    assert mutability == {0: True, 1: False, 2: True}


class _LowSmDeviceProperties:
    """Delegate real CUDA properties while capping multi_processor_count to <=16 SMs."""

    def __init__(self, real_props, sm_count):
        self._real_props = real_props
        self.multi_processor_count = sm_count

    def __getattr__(self, name):
        return getattr(self._real_props, name)


def _enable_low_sm_branch_on_high_sm_gpu(monkeypatch):
    """Preserve native <=16-SM execution; cap multi_processor_count to 16 on >16-SM GPUs."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    real_get_props = torch.cuda.get_device_properties
    real_props = real_get_props(0)
    if real_props.multi_processor_count <= mod._RADIX_TOPK_MASK_LOGITS_MAX_UNSUPPORTED_SMS:
        return real_props

    forced_sm_count = mod._RADIX_TOPK_MASK_LOGITS_MAX_UNSUPPORTED_SMS

    def _wrapped(device=None):
        props = real_get_props(device)
        return _LowSmDeviceProperties(props, forced_sm_count)

    monkeypatch.setattr(torch.cuda, "get_device_properties", _wrapped)
    return _wrapped(0)


def _expected_prob_space_min_sms(props, rows, vocab_size):
    max_smem = mod._max_shared_memory(props)
    c_min, _ = mod._ctas_per_group(
        vocab_size, mod._FP32_BYTES, max_smem, torch.device("cuda", 0), mod._RADIX_TOPK_FIXED_SMEM
    )
    c_max, _ = mod._ctas_per_group(
        vocab_size,
        mod._FP32_BYTES,
        max_smem,
        torch.device("cuda", 0),
        mod._RADIX_TOPK_SMEM_OVERHEAD,
    )
    assert c_max > 1
    sm_count = props.multi_processor_count
    return max(max(1, min(sm_count // c, rows)) * c for c in range(max(2, c_min), c_max + 1))


@_CUDA_ONLY
@pytest.mark.parametrize("rows,vocab_size", [(1, 154880), (2, 154880), (1, 248320)])
def test_cuda_top_k_renorm_probs_inplace_aliasing_ties_graph_and_sm_floor(
    monkeypatch, rows, vocab_size
):
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from flashinfer import sampling as fi_sampling

    props = _enable_low_sm_branch_on_high_sm_gpu(monkeypatch)
    expected_min_sms = _expected_prob_space_min_sms(props, rows, vocab_size)

    gen = torch.Generator(device="cuda").manual_seed(1234 + rows + vocab_size)
    logits = torch.randn((rows, vocab_size), device="cuda", dtype=torch.float32, generator=gen)
    base_probs = torch.softmax(logits, dim=-1)
    top_k = torch.tensor(([32, vocab_size] * rows)[:rows], device="cuda", dtype=torch.int32)
    row_states = torch.zeros(1024 * 1024, device="cuda", dtype=torch.uint8)
    ref_row_states = torch.zeros_like(row_states)

    # Verify live FlashInfer csrc signature, in-place probs == out aliasing, and parity with
    # out-of-place deterministic top_k_renorm_probs (including k == vocab on row 1 when rows == 2).
    probs = base_probs.clone()
    probs_ptr = probs.data_ptr()
    torch.ops.flare.top_k_renorm_probs_inplace(probs, top_k, row_states)
    assert probs.data_ptr() == probs_ptr

    ref = fi_sampling.get_sampling_module().top_k_renorm_probs(
        base_probs, top_k, 0, ref_row_states, True
    )
    torch.testing.assert_close(probs, ref, rtol=0, atol=0)
    torch.testing.assert_close(
        probs.sum(dim=-1), torch.ones(rows, device="cuda", dtype=torch.float32), rtol=0, atol=2e-6
    )

    # Verify cutoff ties and k == vocab explicitly in-place.
    tie_probs = torch.zeros((rows, vocab_size), device="cuda", dtype=torch.float32)
    tie_probs[:, :4] = torch.tensor([0.4, 0.25, 0.25, 0.1], device="cuda", dtype=torch.float32)
    tie_k = torch.full((rows,), 2, device="cuda", dtype=torch.int32)
    if rows > 1:
        tie_k[1] = vocab_size
    torch.ops.flare.top_k_renorm_probs_inplace(tie_probs, tie_k, row_states)
    assert torch.nonzero(tie_probs[0] > 0).flatten().cpu().tolist() == [0, 1, 2]
    if rows > 1:
        assert torch.nonzero(tie_probs[1] > 0).flatten().cpu().tolist() == [0, 1, 2, 3]

    # Capture inside track_capture_min_compute_sms() and verify zero-alloc deterministic replay.
    graph_probs = base_probs.clone()
    graph_probs_ptr = graph_probs.data_ptr()
    torch.ops.flare.top_k_renorm_probs_inplace(graph_probs, top_k, row_states)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with track_capture_min_compute_sms() as tracker, torch.cuda.graph(graph):
        torch.ops.flare.top_k_renorm_probs_inplace(graph_probs, top_k, row_states)
    assert tracker["min_compute_sms"] == expected_min_sms

    graph_probs.copy_(base_probs)
    torch.cuda.synchronize()
    allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations
    assert graph_probs.data_ptr() == graph_probs_ptr
    first_replay = graph_probs.clone()

    graph_probs.copy_(base_probs)
    torch.cuda.synchronize()
    allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations
    assert torch.equal(graph_probs, first_replay)
    torch.testing.assert_close(graph_probs, ref, rtol=0, atol=0)


@_CUDA_ONLY
@pytest.mark.parametrize("compile_forward", [False, True, "aot"])
def test_cuda_prob_space_prepared_sampling_compile_aot_and_graph_replay(
    monkeypatch, compile_forward
):
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from ignition.components.sampling import (
        RUNNING,
        DeviceRequestState,
        PreparedSampling,
        RequestAdmission,
    )
    from tests.components.completion_support import completion_outputs

    props = _enable_low_sm_branch_on_high_sm_gpu(monkeypatch)
    vocab_size = 154880
    expected_min_sms = _expected_prob_space_min_sms(props, 1, vocab_size)

    state = DeviceRequestState.allocate("cuda", vocab_size=vocab_size)
    logits = torch.zeros((1, vocab_size), device="cuda", dtype=torch.float32)
    slots = torch.tensor([2], device="cuda", dtype=torch.int32)
    epochs = torch.ones(1, device="cuda", dtype=torch.int64)
    live = torch.ones(1, device="cuda", dtype=torch.int32)
    records = torch.full((2, 4, 32), -99, device="cuda", dtype=torch.int64)
    frame = torch.zeros(1, device="cuda", dtype=torch.int32)
    sequence = torch.ones(1, device="cuda", dtype=torch.int64)
    enabled = torch.ones(1, device="cuda", dtype=torch.int32)
    for slot in range(4):
        state.admit(slot, RequestAdmission(generation=1, seed=2**64 - 97, max_new_tokens=100), [])

    assert mod._use_prob_space_top_k(logits) is True

    sampler = PreparedSampling(
        logits,
        state,
        slots,
        epochs,
        live,
        completion_outputs(records),
        frame,
        sequence,
        sample_enabled=enabled,
    )
    sampler.prepare()

    call = sampler
    if compile_forward == "aot":
        from ignition.preparation.aot import aot_forward

        artifact = aot_forward(sampler)
        artifact(sampler)
        restored = torch.compiler.load_compiled_function(
            io.BytesIO(type(artifact).serialize(artifact).serialized_data)
        )

        def call():
            return restored(sampler)
    elif compile_forward:
        from ignition.preparation.compilation import compile_forward as compile_model

        call = compile_model(sampler)
        call()

    torch.cuda.synchronize()
    probs_ptr = sampler.probabilities.data_ptr()
    graph = torch.cuda.CUDAGraph()
    with track_capture_min_compute_sms() as tracker, torch.cuda.graph(graph):
        call()
    assert tracker["min_compute_sms"] >= expected_min_sms
    assert expected_min_sms >= 2

    cases = (
        # Threshold top-k retains every boundary tie, including more than k tokens.
        ([4.0, 3.0, 3.0, 1.0], 2, 1.0, 0.0, [0, 1, 2]),
        # Equal probabilities under top_k=1 retain all tied tokens.
        ([0.0, 0.0, 0.0], 1, 1.0, 0.0, [0, 1, 2]),
        # k == vocab keeps every finite-logit token.
        ([4.0, 3.0, 3.0, 1.0], vocab_size, 1.0, 0.0, [0, 1, 2, 3]),
        # Top-p boundary tie after probability-space top-k.
        ([math.log(2.0), 0.0, 0.0], 0, 0.6, 0.0, [0, 1, 2]),
    )
    for iteration, (values, top_k, top_p, min_p, support) in enumerate(cases):
        state.admit(
            2,
            RequestAdmission(
                generation=1,
                seed=2**64 - 97 - iteration,
                max_new_tokens=100,
                temperature=1.0,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
            ),
            [],
        )
        state.rng_counter[2] = 2**32 + iteration
        logits.fill_(-torch.inf)
        logits[0, : len(values)].copy_(torch.tensor(values, device="cuda"))
        frame.fill_(iteration % 2)
        sequence.fill_(101 + iteration)

        torch.cuda.synchronize()
        allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations
        assert sampler.probabilities.data_ptr() == probs_ptr

        probabilities = sampler.probabilities[0].cpu()
        assert probabilities.isfinite().all()
        assert torch.nonzero(probabilities > 0).flatten().tolist() == support
        torch.testing.assert_close(probabilities.sum(), torch.tensor(1.0), rtol=0, atol=2e-6)
        rec = records[frame.item()].cpu()
        token = rec[2, 4].item()
        assert token in support
        assert rec[2][..., :8].tolist() == [1, 101 + iteration, 0, 1, token, RUNNING, 0, 0]


@_CUDA_ONLY
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_filter_probabilities_out_prob_space_fp32_and_bf16(monkeypatch, dtype):
    from b12x._lib.utils.device import track_capture_min_compute_sms

    props = _enable_low_sm_branch_on_high_sm_gpu(monkeypatch)
    rows, vocab_size = 2, 154880
    expected_min_sms = _expected_prob_space_min_sms(props, rows, vocab_size)

    gen = torch.Generator(device="cuda").manual_seed(4321 if dtype == torch.float32 else 8765)
    logits = torch.randn((rows, vocab_size), device="cuda", dtype=dtype, generator=gen)
    top_k = torch.tensor([16, vocab_size], device="cuda", dtype=torch.int32)
    top_p = torch.tensor([0.9, 1.0], device="cuda", dtype=torch.float32)
    row_states = torch.zeros(1024 * 1024, device="cuda", dtype=torch.uint8)
    softmax_ws = torch.empty(1024 * 1024, device="cuda", dtype=torch.uint8)
    top_p_ws = mod.probability_filter_workspace(rows, vocab_size, logits.device)
    output = torch.empty((rows, vocab_size), device="cuda", dtype=torch.float32)

    assert mod._use_prob_space_top_k(logits) is True

    # Warm up before graph capture, then capture and verify recorded SM floor + zero-alloc replay.
    mod.filter_probabilities_out(logits, top_k, top_p, row_states, softmax_ws, output, top_p_ws)
    torch.cuda.synchronize()
    eager_output = output.clone()

    graph = torch.cuda.CUDAGraph()
    with track_capture_min_compute_sms() as tracker, torch.cuda.graph(graph):
        mod.filter_probabilities_out(logits, top_k, top_p, row_states, softmax_ws, output, top_p_ws)
    assert tracker["min_compute_sms"] == expected_min_sms

    output.zero_()
    torch.cuda.synchronize()
    allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations
    assert torch.equal(output, eager_output)
    torch.testing.assert_close(
        output.sum(dim=-1), torch.ones(rows, device="cuda", dtype=torch.float32), rtol=0, atol=2e-6
    )
    assert (output[0] > 0).sum().item() <= 16
    assert (output[1] > 0).sum().item() == vocab_size
