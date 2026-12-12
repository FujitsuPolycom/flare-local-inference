# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify native Rust RoCE proxy ABI-15 contract and Ignition RoCE runtime wiring."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_vendored_c_roce_proxy_is_removed_in_favor_of_native_rust():
    assert not (ROOT / "helios" / "native" / "roce_proxy.c").exists()
    assert not (ROOT / "helios" / "native" / "roce_proxy_dlopen.c").exists()
    assert (ROOT / "helios" / "src" / "execution" / "roce_proxy" / "engine.rs").is_file()


def test_native_rust_roce_proxy_abi_and_layout_match_ignition_roce():
    import flare_heliopause
    from ignition.components.roce._proxy import ABI_VERSION, Layout, load

    assert int(flare_heliopause.roce_abi_version()) == ABI_VERSION == 15
    assert int(flare_heliopause.roce_blob_bytes()) == 1176
    assert load().roce_abi_version() == 15
    assert load().roce_blob_bytes() == 1176

    for world, slot_bytes, pipe_bytes, varlen_bytes in (
        (2, 4096, 0, 0),
        (4, 4096, 4096, 4096),
        (8, 2 << 20, 8 << 20, 1 << 20),
        (16, 2 << 20, 16 << 20, 0),
    ):
        raw = flare_heliopause.roce_layout(world, slot_bytes, pipe_bytes, varlen_bytes)
        layout = Layout(world, slot_bytes, pipe_bytes, varlen_bytes)
        assert len(raw) == 17
        assert layout.recv_off == raw[0] == 0
        assert layout.flag_off == raw[1]
        assert layout.send_off == raw[2]
        assert layout.ctrl_off == raw[3]
        assert layout.total_bytes == raw[4]
        assert layout.flag_stride == raw[5] == 128
        assert layout.slots == raw[6] == 2
        assert layout.pipe_send_off == raw[7] == layout.ctrl_off + 8192
        assert layout.pipe_recv_off == raw[8]
        assert layout.pipe_flag_off == raw[9]
        assert layout.shard_cap == raw[10]
        assert layout.max_chunks == raw[11] == 64
        assert layout.pipe_bytes == raw[12] == pipe_bytes
        assert layout.varlen_recv_off == raw[13]
        assert layout.varlen_flag_off == raw[14]
        assert layout.varlen_bytes == raw[15] == varlen_bytes
        assert layout.varlen_max_chunks == raw[16] == 512

    with pytest.raises(ValueError, match="unsupported RoCE geometry"):
        Layout(1, 4096)
    with pytest.raises(ValueError, match="unsupported RoCE geometry"):
        Layout(4, 4097)


def test_create_roce_runtime_forwards_per_hca_gids_and_rejects_silent_mixed_fallback(
    monkeypatch,
):
    from ignition.preparation import collectives

    recorded = {}

    class _AllReduceWithGids:
        def __init__(self, *, hca_names=None, gid_indices=None, gid_index=None, **kwargs):
            recorded["hca_names"] = hca_names
            recorded["gid_indices"] = gid_indices
            recorded["gid_index"] = gid_index

    class _AllReduceLegacy:
        def __init__(self, *, gid_index=None, **kwargs):
            recorded["legacy_gid_index"] = gid_index

    from ignition.components import roce as roce_pkg

    fake_heliopause = SimpleNamespace(
        roce_devices=lambda: [("roceP2p1s0f0", 3), ("rocep1s0f0", 5)],
        roce_gid_index=lambda: 3,
    )
    monkeypatch.setitem(sys.modules, "flare_heliopause", fake_heliopause)
    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduceWithGids)

    collectives.create_roce_runtime(
        group=None,
        device="cpu",
        max_tokens=16,
        pipe_tokens=16,
        hidden_size=128,
        gather_bytes=128,
    )
    assert recorded["hca_names"] == ["roceP2p1s0f0", "rocep1s0f0"]
    assert recorded["gid_indices"] == [3, 5]
    assert recorded["gid_index"] is None

    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduceLegacy)
    with pytest.raises(RuntimeError, match="distinct GID indices"):
        collectives.create_roce_runtime(
            group=None,
            device="cpu",
            max_tokens=16,
            pipe_tokens=16,
            hidden_size=128,
            gather_bytes=128,
        )

    fake_heliopause.roce_devices = lambda: [("roce0", 3), ("roce1", 3)]
    collectives.create_roce_runtime(
        group=None,
        device="cpu",
        max_tokens=16,
        pipe_tokens=16,
        hidden_size=128,
        gather_bytes=128,
    )
    assert recorded["legacy_gid_index"] == 3

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(roce_gid_index=lambda: 5))
    collectives.create_roce_runtime(
        group=None,
        device="cpu",
        max_tokens=16,
        pipe_tokens=16,
        hidden_size=128,
        gather_bytes=128,
    )
    assert recorded["legacy_gid_index"] == 5


def test_create_roce_runtime_opens_the_devices_the_host_configuration_selects(monkeypatch):
    from ignition.cli import environment
    from ignition.components import roce as roce_pkg
    from ignition.preparation import collectives

    recorded = {}
    requests = []

    class _AllReduce:
        def __init__(self, *, hca_names=None, gid_indices=None, traffic_class=0, **kwargs):
            recorded.clear()
            recorded.update(hca_names=hca_names, gid_indices=gid_indices, traffic_class=traffic_class)

    def roce_devices(devices=None):
        requests.append(devices)
        every = [("roceP2p1s0f0", 3), ("roceP2p1s0f1", 3), ("rocep1s0f1", 3)]
        return [device for device in every if devices is None or device[0] in devices]

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(roce_devices=roce_devices))
    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduce)
    capacities = dict(group=None, device="cpu", max_tokens=16, pipe_tokens=16, hidden_size=128, gather_bytes=128)

    monkeypatch.setattr(environment, "_roce_devices", ())
    monkeypatch.setattr(environment, "_roce_traffic_class", 0)
    collectives.create_roce_runtime(**capacities)
    assert requests == [None]
    assert recorded == {
        "hca_names": ["roceP2p1s0f0", "roceP2p1s0f1", "rocep1s0f1"],
        "gid_indices": [3, 3, 3],
        "traffic_class": 0,
    }

    monkeypatch.setattr(environment, "_roce_devices", ("rocep1s0f1", "roceP2p1s0f1"))
    monkeypatch.setattr(environment, "_roce_traffic_class", 106)
    collectives.create_roce_runtime(**capacities)
    assert requests[-1] == ["rocep1s0f1", "roceP2p1s0f1"]
    assert recorded == {
        "hca_names": ["roceP2p1s0f1", "rocep1s0f1"],
        "gid_indices": [3, 3],
        "traffic_class": 106,
    }

    # An AllReduce without per-HCA GIDs still opens only the selected devices...
    class _AllReduceSingleGid:
        def __init__(self, *, hca_names=None, gid_index=None, traffic_class=0, **kwargs):
            recorded.clear()
            recorded.update(hca_names=hca_names, gid_index=gid_index, traffic_class=traffic_class)

    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduceSingleGid)
    collectives.create_roce_runtime(**capacities)
    assert recorded == {"hca_names": ["roceP2p1s0f1", "rocep1s0f1"], "gid_index": 3, "traffic_class": 106}

    # ...and one that cannot name devices refuses a selection rather than open every device.
    class _AllReduceAnyDevice:
        def __init__(self, *, gid_index=None, **kwargs):
            recorded.clear()
            recorded.update(gid_index=gid_index)

    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduceAnyDevice)
    with pytest.raises(RuntimeError, match=r"\[roce\] devices requires a RoCE AllReduce"):
        collectives.create_roce_runtime(**capacities)
    monkeypatch.setattr(environment, "_roce_devices", ())
    collectives.create_roce_runtime(**capacities)
    assert recorded == {"gid_index": 3}
    monkeypatch.setattr(environment, "_roce_devices", ("rocep1s0f1", "roceP2p1s0f1"))
    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduce)

    # A Heliopause build that cannot select devices must not open every device instead.
    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(roce_gid_index=lambda: 3))
    with pytest.raises(RuntimeError, match=r"\[roce\] devices"):
        collectives.create_roce_runtime(**capacities)


def test_roce_components_do_not_read_ambient_env_switches(monkeypatch):
    from ignition.components.roce import _proxy, roce_oneshot

    for var in (
        "B12X_ROCE_TRAFFIC_CLASS",
        "NCCL_IB_TC",
        "B12X_ROCE_GID_INDEX",
        "NCCL_IB_GID_INDEX",
        "B12X_ROCE_HCA",
        "NCCL_IB_HCA",
        "B12X_ROCE_SPIN_LIMIT",
        "B12X_ROCE_LANES",
        "B12X_ROCE_RELAY",
    ):
        monkeypatch.setenv(var, "not-valid-999")

    assert _proxy._validate_traffic_class(0) == 0
    with pytest.raises(ValueError, match="traffic_class"):
        _proxy._validate_traffic_class(256)
    with pytest.raises(ValueError, match="traffic_class"):
        _proxy._validate_traffic_class(True)
    # _resolve_hcas_and_gids must use explicit arguments only and ignore ambient env vars.
    hcas, gids = roce_oneshot._resolve_hcas_and_gids(
        hca_names=("mlx5_0", "mlx5_1"),
        gid_indices=(3, 5),
    )
    assert hcas == ("mlx5_0", "mlx5_1")
    assert gids == (3, 5)


def test_proxy_reports_runtime_error_when_heliopause_lacks_roce_proxy(monkeypatch):
    from ignition.components.roce import _proxy

    fake_heliopause = SimpleNamespace(
        roce_abi_version=lambda: _proxy.ABI_VERSION,
        roce_blob_bytes=lambda: 1176,
    )
    monkeypatch.setattr(_proxy, "flare_heliopause", fake_heliopause)
    with pytest.raises(RuntimeError, match="RoceProxy"):
        _proxy.Proxy(
            world_size=2,
            rank=0,
            hca_names=("mlx5_0",),
            gid_index=3,
            region_ptr=0x1000,
            region_bytes=4096,
            slot_bytes=4096,
        )


def test_proxy_forwards_ctrl_ptr_to_native_roce_proxy(monkeypatch):
    from ignition.components.roce import _proxy

    base_kwargs = dict(
        world_size=2,
        rank=0,
        hca_names=("mlx5_0",),
        gid_index=3,
        region_ptr=0x4000_0000,
        region_bytes=65536,
        slot_bytes=4096,
    )
    # Exercise the real rebuilt PyO3 12-argument RoceProxy signature on CPU when present.
    if hasattr(_proxy.flare_heliopause, "RoceProxy"):
        with pytest.raises(ValueError, match="null"):
            _proxy.Proxy(**{**base_kwargs, "region_ptr": 0, "ctrl_ptr": 0x3000_0000})

    recorded = []

    class FakeNativeRoceProxy:
        def __init__(self, *args):
            recorded.append(args)

        def close(self):
            pass

    fake_heliopause = SimpleNamespace(
        roce_abi_version=lambda: _proxy.ABI_VERSION,
        roce_blob_bytes=lambda: 1176,
        RoceProxy=FakeNativeRoceProxy,
    )
    monkeypatch.setattr(_proxy, "flare_heliopause", fake_heliopause)

    p_default = _proxy.Proxy(**base_kwargs)
    p_split = _proxy.Proxy(**base_kwargs, ctrl_ptr=0x3000_0000)
    assert len(recorded) == 2
    assert len(recorded[0]) == 12 and recorded[0][11] == 0
    assert len(recorded[1]) == 12 and recorded[1][11] == 0x3000_0000
    p_default.close()
    p_split.close()


def test_roce_oneshot_split_region_validation_relay_skip_and_native_description(monkeypatch):
    import contextlib
    import torch
    import torch.distributed as dist
    from ignition.components.roce import roce_oneshot

    class FakeCudaByteTensor:
        def __init__(self, nbytes: int, ptr: int, dev: str = "cuda:0", _parent=None):
            self._nbytes = nbytes
            self._ptr = ptr
            self.device = torch.device(dev)
            self.dtype = torch.uint8
            self._parent = _parent
            self.zeroed = False

        def numel(self) -> int:
            return self._nbytes

        def is_contiguous(self) -> bool:
            return True

        def data_ptr(self) -> int:
            return self._ptr

        def __getitem__(self, item):
            assert isinstance(item, slice) and item.start in (None, 0)
            stop = self._nbytes if item.stop is None else item.stop
            return FakeCudaByteTensor(stop, self._ptr, str(self.device), _parent=self)

        def zero_(self):
            self.zeroed = True
            if self._parent is not None:
                self._parent.zeroed = True
            return self

    class FakeProxy:
        instances = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.traffic_class = kwargs.get("traffic_class", 0)
            self.relay_calls = []
            self.closed = False
            FakeProxy.instances.append(self)

        def local_blob(self):
            return b"\x00" * 16

        def connect(self, blobs, routes):
            pass

        def set_relay(self, plan):
            self.relay_calls.append(plan)

        def start(self):
            pass

        def failed(self):
            return False

        def close(self):
            self.closed = True

    def aligned_host_tensor(nbytes: int, alignment: int = 4096) -> torch.Tensor:
        raw = torch.empty(nbytes + alignment, dtype=torch.uint8)
        off = (-raw.data_ptr()) % alignment
        return raw[off : off + nbytes]

    real_zeros = torch.zeros

    def fake_zeros(*shape, dtype=None, device=None, pin_memory=False):
        return real_zeros(*shape, dtype=dtype)

    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: None)
    monkeypatch.setattr(torch, "zeros", fake_zeros)
    monkeypatch.setattr(roce_oneshot, "_normalize_device", lambda dev: torch.device("cuda:0"))
    monkeypatch.setattr(roce_oneshot, "_load_proxy_library", lambda: SimpleNamespace(roce_abi_version=lambda: 15))
    monkeypatch.setattr(roce_oneshot, "_exchange", lambda payload, group: [payload] * 4)
    monkeypatch.setattr(roce_oneshot, "_resolve_hcas_and_gids", lambda *, hca_names, gid_index, gid_indices: (["mlx5_0"], [3]))
    monkeypatch.setattr(roce_oneshot, "local_endpoints", lambda hcas, gids, root=None: ("ep0",))
    monkeypatch.setattr(roce_oneshot, "plan_routes", lambda endpoints, rank, rails, ring=False, ring_open=False: [[] for _ in range(4)])
    relay_plan_calls = []
    monkeypatch.setattr(
        roce_oneshot,
        "relay_plan",
        lambda endpoints, rank, rails: (relay_plan_calls.append((rank, rails)), [1, 2, 3, 0, -1, -1, -1, -1])[1],
    )
    monkeypatch.setattr(roce_oneshot, "Proxy", FakeProxy)
    monkeypatch.setattr(roce_oneshot.RoceOneshotAllReduce, "_device_pointer", lambda self, ptr: ptr)

    def make_rt(**overrides):
        kwargs = dict(
            exchange_group=None,
            device="cuda:0",
            max_size=4096,
            pipe_bytes=0,
            ctrl_allocator=lambda n: aligned_host_tensor(n),
        )
        kwargs.update(overrides)
        return roce_oneshot.RoceOneshotAllReduce(**kwargs)

    # 1. Invalid split-region inputs fail closed without mutating wrong-device tensors.
    wrong_dev_holder = []

    def alloc_wrong_dev(n):
        t = FakeCudaByteTensor(n, 0x4000_0000, dev="cuda:1")
        wrong_dev_holder.append(t)
        return t

    for match, overrides in (
        ("65536-byte-aligned", dict(region_allocator=lambda n: FakeCudaByteTensor(n, 0x4000_1000))),
        ("at least", dict(region_allocator=lambda n: FakeCudaByteTensor(n - 4096, 0x4000_0000))),
        ("expected cuda:0", dict(region_allocator=alloc_wrong_dev)),
        ("8192", dict(region_allocator=lambda n: FakeCudaByteTensor(n, 0x4000_0000), ctrl_allocator=lambda n: aligned_host_tensor(4096))),
        ("ctrl_allocator.*CPU", dict(region_allocator=lambda n: FakeCudaByteTensor(n, 0x4000_0000), ctrl_allocator=lambda n: FakeCudaByteTensor(n, 0x3000_0000))),
    ):
        with pytest.raises(ValueError, match=match):
            make_rt(**overrides)
    assert len(wrong_dev_holder) == 1 and wrong_dev_holder[0].zeroed is False

    # 1b. Unsupported CUDA dmabuf modes fail closed before zero_() and before calling ctrl_allocator.
    for mode_overrides in (
        dict(pipe_bytes=4096),
        dict(max_varlen_bytes=4096),
        dict(ring=True),
        dict(ring_open=True),
    ):
        mode_holder = []
        ctrl_calls = []

        def _mode_region_alloc(n, _holder=mode_holder):
            t = FakeCudaByteTensor(n, 0x4000_0000)
            _holder.append(t)
            return t

        def _counting_ctrl_alloc(n, _calls=ctrl_calls):
            _calls.append(n)
            return aligned_host_tensor(n)

        with pytest.raises(ValueError, match="ring, ring_open, pipe_bytes, or max_varlen_bytes"):
            make_rt(
                region_allocator=_mode_region_alloc,
                ctrl_allocator=_counting_ctrl_alloc,
                **mode_overrides,
            )
        assert len(mode_holder) == 1 and mode_holder[0].zeroed is False
        assert ctrl_calls == []

    # 1c. ctrl_allocator validates 8-byte ABI-15 alignment (rejecting 4-byte offset without zeroing,
    # while accepting an 8-byte-aligned non-4 KiB-aligned 8192-byte view).
    unaligned_ctrl_backing = aligned_host_tensor(8192 + 64)
    unaligned_ctrl_backing.fill_(0xA5)
    ctrl_4b = unaligned_ctrl_backing[4 : 4 + 8192]
    assert ctrl_4b.data_ptr() % 4 == 0 and ctrl_4b.data_ptr() % 8 != 0
    with pytest.raises(ValueError, match="8-byte-aligned"):
        make_rt(
            region_allocator=lambda n: FakeCudaByteTensor(n, 0x4000_0000),
            ctrl_allocator=lambda n: ctrl_4b,
        )
    assert bool((ctrl_4b == 0xA5).all())

    ctrl_8b = unaligned_ctrl_backing[8 : 8 + 8192]
    assert ctrl_8b.data_ptr() % 8 == 0 and ctrl_8b.data_ptr() % 4096 != 0
    FakeProxy.instances.clear()
    rt_8b = make_rt(
        region_allocator=lambda n: FakeCudaByteTensor(n, 0x4000_0000),
        ctrl_allocator=lambda n: ctrl_8b,
    )
    assert bool((ctrl_8b == 0).all())
    assert FakeProxy.instances[0].kwargs["ctrl_ptr"] == ctrl_8b.data_ptr()
    assert rt_8b.native_description()["ctrl_address"] == ctrl_8b.data_ptr()
    rt_8b.close()

    # 2. Valid 4-rank split-region dmabuf with explicit ctrl_allocator skips relay and emits typed description.
    requested = []
    ctrl_requested = []
    ctrl_buf = aligned_host_tensor(8192)
    FakeProxy.instances.clear()
    rt = make_rt(
        relay=True,
        region_allocator=lambda n: (requested.append(n), FakeCudaByteTensor(n, 0x4000_0000))[1],
        ctrl_allocator=lambda n: (ctrl_requested.append(n), ctrl_buf)[1],
    )
    assert len(requested) == 1 and requested[0] % 65536 == 0 and requested[0] >= rt._layout.total_bytes
    assert ctrl_requested == [8192]
    assert relay_plan_calls == []
    assert rt.relay_plan is None
    assert len(FakeProxy.instances) == 1
    proxy = FakeProxy.instances[0]
    assert proxy.relay_calls == []
    assert proxy.kwargs["ctrl_ptr"] == ctrl_buf.data_ptr()
    assert "dmabuf_fd" not in proxy.kwargs
    assert rt._ctrl_u64.data_ptr() == ctrl_buf.data_ptr()
    assert rt._ctrl_u32.data_ptr() == ctrl_buf.data_ptr()
    assert rt.poisoned is False
    ctrl_buf[8:16].view(torch.uint64)[0] = (1 << 32) + 7
    assert rt.poisoned is True

    desc = rt.native_description()
    assert desc["proxy_abi"] == 15
    assert desc["ctrl_address"] == ctrl_buf.data_ptr()
    assert desc["region_memory"] == "ROCE_REGION_MEMORY_DEVICE_DMABUF"
    assert desc["region"]["address"] == 0x4000_0000
    rt.close()
    assert proxy.closed is True
    assert rt._proxy is None

    # 3. CUDA region_allocator with ctrl_allocator=None allocates an 8192-byte host control tensor.
    FakeProxy.instances.clear()
    rt_default_ctrl = make_rt(
        relay=True,
        region_allocator=lambda n: FakeCudaByteTensor(n, 0x4000_0000),
        ctrl_allocator=None,
    )
    assert rt_default_ctrl._region_is_device is True
    assert rt_default_ctrl._ctrl_region is not None
    assert rt_default_ctrl._ctrl_region.device.type == "cpu"
    assert rt_default_ctrl._ctrl_region.numel() == 8192
    assert FakeProxy.instances[0].kwargs["ctrl_ptr"] == rt_default_ctrl._ctrl_region.data_ptr()
    assert rt_default_ctrl.native_description()["ctrl_address"] == rt_default_ctrl._ctrl_region.data_ptr()
    rt_default_ctrl.close()

    # 4. CPU MappedHost region_allocator accepts unrounded 4 KiB-aligned total_bytes tensors,
    # skips relay when pipe_bytes == 0, enables relay when pipe_bytes > 0, and omits dmabuf fields.
    def unrounded_4k_host_tensor(nbytes: int) -> torch.Tensor:
        raw = torch.empty(nbytes + 65536 + 4096, dtype=torch.uint8)
        off = (-raw.data_ptr()) % 4096
        if (raw.data_ptr() + off) % 65536 == 0:
            off += 4096
        t = raw[off : off + nbytes]
        assert t.data_ptr() % 4096 == 0 and t.data_ptr() % 65536 != 0
        return t

    from ignition.components.roce import _proxy

    for pipe_bytes, expect_relay in ((0, False), (4096, True)):
        expected_layout = _proxy.Layout(4, 4096, pipe_bytes, 0)
        assert expected_layout.total_bytes % 65536 != 0
        cpu_requested = []
        FakeProxy.instances.clear()
        relay_plan_calls.clear()
        rt_cpu = make_rt(
            relay=True,
            max_gather_bytes=4096,
            pipe_bytes=pipe_bytes,
            region_allocator=lambda n, exact=expected_layout.total_bytes: (
                cpu_requested.append(n),
                unrounded_4k_host_tensor(exact),
            )[1],
            ctrl_allocator=None,
        )
        assert len(cpu_requested) == 1 and cpu_requested[0] % 65536 == 0
        assert cpu_requested[0] > expected_layout.total_bytes
        assert rt_cpu._region_is_device is False
        assert len(relay_plan_calls) == (1 if expect_relay else 0)
        assert len(FakeProxy.instances[0].relay_calls) == (1 if expect_relay else 0)
        assert FakeProxy.instances[0].kwargs["ctrl_ptr"] == 0
        cpu_desc = rt_cpu.native_description()
        assert "ctrl_address" not in cpu_desc
        assert "region_memory" not in cpu_desc
        rt_cpu.close()
