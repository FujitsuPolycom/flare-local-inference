# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Core storage keeps only requested allocator bytes and, on unified memory, library
allocations above the addresses a serving context occupies."""

import ctypes
import mmap
import os
import struct

import pytest
import torch

from ignition.preparation.core_storage import CoreStorage


@pytest.mark.parametrize("local_ranks", [0, 4, True])
def test_local_export_rank_count_must_fit_the_global_group(local_ranks):
    with pytest.raises(ValueError, match="local preparation ranks"):
        CoreStorage(world=3, local_ranks=local_ranks)


@pytest.mark.parametrize(
    "is_integrated,major,minor,floor,window",
    [
        (False, 12, 0, CoreStorage.EXTERNAL_FLOOR, (CoreStorage.EXTERNAL_FLOOR - (1 << 30), 1 << 36)),
        (False, 12, 0, CoreStorage.EXTERNAL_FLOOR, (CoreStorage.EXTERNAL_FLOOR, 0)),
        (True, 12, 1, CoreStorage.EXTERNAL_FLOOR, (0x0e_0000_0000, 8 << 30)),
        (False, 8, 7, CoreStorage.EXTERNAL_FLOOR, (0x0e_0000_0000, 8 << 30)),
        (True, 8, 7, 0x900000000, (0x8_0000_0000, 8 << 30)),
        (True, 8, 7, 0x900000000, (0x0e_0000_0000, 0)),
    ],
)
def test_explicit_device_window_starts_at_the_floor_and_is_nonempty(
    monkeypatch, is_integrated, major, minor, floor, window
):
    from types import SimpleNamespace
    from ignition.preparation import core_storage

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(
            is_integrated=is_integrated, major=major, minor=minor, total_memory=32 << 30
        ),
    )
    monkeypatch.setattr(core_storage, "_Cuda", lambda: pytest.fail("_Cuda should not be initialized"))
    base, extent = window
    with pytest.raises(ValueError, match=rf"device window {base:#x}\+{extent:#x} .* {floor:#x}"):
        CoreStorage(device_window=window)


def test_cuda_access_descriptor_array_matches_driver_abi():
    from ignition.preparation.core_storage import _Access, _Location

    access = (_Access * 2)(_Access(_Location(3, 0), 3), _Access(_Location(1, 7), 3))
    assert bytes(access) == struct.pack("<6i", 3, 0, 3, 1, 7, 3)
    assert ctypes.sizeof(_Access) == 12


def test_unused_bytes_include_live_block_padding_and_retired_pools(monkeypatch):
    base = 0x200000000000
    storage = CoreStorage.__new__(CoreStorage)
    storage.device = 0
    storage._preparation_pools = {(0, 1), (0, 2)}
    storage._weight_arenas = []

    def block(offset, size, requested, state="active_allocated"):
        return dict(address=base + offset, size=size, requested_size=requested, state=state)

    def segment(device, pool, blocks):
        return dict(device=device, segment_pool_id=pool, blocks=blocks)

    def snapshot(*, include_traces):
        assert include_traces is False
        return [
            segment(0, (0, 1), [block(0, 64, 32), block(64, 32, 0, "inactive"), block(96, 32, 32)]),
            segment(0, (0, 2), [block(128, 64, 24, "active_awaiting_free")]),
            segment(0, (0, 3), [block(192, 64, 0, "inactive")]),
            segment(1, (0, 1), [block(256, 64, 0, "inactive")]),
        ]
    monkeypatch.setattr(torch.cuda, "memory_snapshot", snapshot)
    unused = storage.unused_ranges()
    assert unused == [(base + 32, base + 64), (base + 64, base + 96), (base + 152, base + 192)]

@pytest.mark.skipif(os.name == "nt", reason="Linux core address layout")
def test_linux_device_ranges_avoid_mimalloc_arena_hints():
    # mimalloc hints its aligned arena reservations into 2-6 TiB; PyTorch allocates CPU tensors there.
    hint_start, hint_end = 2 << 40, 6 << 40
    for rank in range(16):
        start = CoreStorage.DEVICE_BASE + rank * CoreStorage.RESERVATION_BYTES
        end = start + CoreStorage.RESERVATION_BYTES
        assert end <= hint_start or start >= hint_end


@pytest.mark.skipif(os.name != "nt", reason="Windows WDDM address layout")
def test_windows_host_range_stays_below_stalling_wddm_addresses():
    # RTX Spark's driver stalls on host-address hints at 16 TiB and 32 TiB.
    assert CoreStorage.DEVICE_BASE + CoreStorage.RESERVATION_BYTES <= CoreStorage.HOST_BASE
    assert CoreStorage.HOST_BASE + CoreStorage.HOST_RESERVATION_BYTES <= 16 << 40


@pytest.mark.parametrize("host_vmm,expected", [(True, "vmm"), (False, "register")])
def test_host_allocate_selects_region_by_host_vmm(monkeypatch, host_vmm, expected):
    from ignition.preparation import core_storage

    chosen = []
    closed = []

    class FakeRegion:
        def __init__(self, kind, cuda, address, extent, shape, dtype, device, *, lock=False, reserved=False, rounded=None):
            chosen.append((kind, address, extent, device, lock, reserved))
            self.extent = extent if rounded is None else rounded

        def close(self):
            closed.append(True)

    monkeypatch.setattr(core_storage, "HostVmmRegion", lambda *a, **k: FakeRegion("vmm", *a, **k))
    monkeypatch.setattr(core_storage, "HostRegion", lambda *a, **k: FakeRegion("register", *a, **k))
    storage = CoreStorage.__new__(CoreStorage)
    storage.cuda = None
    storage.device = 0
    storage.integrated = True
    storage._host_vmm = host_vmm
    storage._host_reserved = host_vmm
    storage._host_error = None
    storage.HOST_BASE = 0x0a_0000_0000
    storage.HOST_RESERVATION_BYTES = 8 << 30
    storage._host_cursor = storage.HOST_BASE
    storage.host_regions = []
    region = storage.host_allocate("mailbox", (64,), torch.int64)
    assert len(storage.host_regions) == 1
    assert chosen[0][0] == expected
    assert (chosen[0][1], chosen[0][3], chosen[0][4], chosen[0][5]) == (
        storage.HOST_BASE, 0, not host_vmm, host_vmm,
    )
    expected_guard = 0 if host_vmm else mmap.PAGESIZE
    assert storage._host_cursor == storage.HOST_BASE + region.extent + expected_guard

    if host_vmm:
        # HostVmmRegion rounding up to host-NUMA granularity past HOST_RESERVATION_BYTES closes and fails.
        monkeypatch.setattr(
            core_storage, "HostVmmRegion",
            lambda *a, **k: FakeRegion("vmm", *a, rounded=2 << 20, **k),
        )
        overflow_cursor = storage.HOST_BASE + storage.HOST_RESERVATION_BYTES - (1 << 20)
        storage._host_cursor = overflow_cursor
        with pytest.raises(MemoryError, match="host-address range exhausted"):
            storage.host_allocate("overflow", (64,), torch.int64)
        assert closed == [True]
        assert len(storage.host_regions) == 1
        assert storage._host_cursor == overflow_cursor

        # Deferred host VMM probe error surfaces only on host_allocate().
        storage._host_error = "no reservable CUDA VMM address range (status 2)"
        with pytest.raises(RuntimeError, match="status 2"):
            storage.host_allocate("deferred_fail", (64,), torch.int64)


def test_host_allocate_separates_non_vmm_regions_with_guard_page(monkeypatch):
    from ignition.preparation import core_storage

    class FakeRegion:
        def __init__(self, cuda, address, extent, shape, dtype, device, *, lock=False, reserved=False, rounded=None):
            self.address = address
            self.extent = extent if rounded is None else rounded
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(core_storage, "HostRegion", FakeRegion)
    monkeypatch.setattr(
        core_storage,
        "HostVmmRegion",
        lambda *a, **k: FakeRegion(*a, rounded=2 << 20, **k),
    )

    # Non-VMM mode (distinct cuMemHostRegister_v2 allocations) leaves one unmapped guard page
    # between consecutive regions while preserving page alignment and exact-end reservation bounds.
    storage = CoreStorage.__new__(CoreStorage)
    storage.cuda = None
    storage.device = 0
    storage.integrated = False
    storage._host_vmm = False
    storage._host_reserved = False
    storage._host_error = None
    storage.HOST_BASE = 0x0c00_0000_0000
    storage.HOST_RESERVATION_BYTES = 1 << 30
    storage._host_cursor = storage.HOST_BASE
    storage.host_regions = []

    r1 = storage.host_allocate("request_histogram", (mmap.PAGESIZE // 4,), torch.int32)
    r2 = storage.host_allocate("grammar_proposal_mailbox", (64,), torch.int64)
    assert r1.address == storage.HOST_BASE
    assert r1.extent == mmap.PAGESIZE
    assert r2.address == r1.address + r1.extent + mmap.PAGESIZE
    assert r2.address % mmap.PAGESIZE == 0
    assert r1.address + r1.extent < r2.address
    assert storage._host_cursor == r2.address + r2.extent + mmap.PAGESIZE

    # An allocation that ends exactly at the reservation limit succeeds, and any subsequent
    # allocation rejects with MemoryError without mutating host_regions or _host_cursor.
    end = storage.HOST_BASE + storage.HOST_RESERVATION_BYTES
    storage._host_cursor = end - mmap.PAGESIZE
    r3 = storage.host_allocate("exact_end", (mmap.PAGESIZE // 4,), torch.int32)
    assert r3.address == end - mmap.PAGESIZE
    assert r3.address + r3.extent == end
    cursor_after_end = storage._host_cursor
    assert cursor_after_end == end + mmap.PAGESIZE
    with pytest.raises(MemoryError, match="host-address range exhausted"):
        storage.host_allocate("past_end", (64,), torch.int64)
    assert len(storage.host_regions) == 3
    assert storage._host_cursor == cursor_after_end

    # VMM mode shares a single virtual reservation and continues packing contiguously at
    # host-NUMA VMM granularity alignment.
    vmm_storage = CoreStorage.__new__(CoreStorage)
    vmm_storage.cuda = None
    vmm_storage.device = 0
    vmm_storage.integrated = False
    vmm_storage._host_vmm = True
    vmm_storage._host_reserved = True
    vmm_storage._host_error = None
    vmm_storage.HOST_BASE = 0x0c00_0000_0000
    vmm_storage.HOST_RESERVATION_BYTES = 1 << 30
    vmm_storage._host_cursor = vmm_storage.HOST_BASE
    vmm_storage.host_regions = []

    v1 = vmm_storage.host_allocate("first", (64,), torch.int64)
    v2 = vmm_storage.host_allocate("second", (64,), torch.int64)
    assert v1.address == vmm_storage.HOST_BASE
    assert v2.address == v1.address + v1.extent
    assert vmm_storage._host_cursor == v2.address + v2.extent


def test_host_vmm_region_requires_host_numa_vmm():
    from ignition.preparation.core_storage import HostVmmRegion

    class StubCuda:
        def call(self, name, out, attr, device):
            assert name == "cuDeviceGetAttribute" and attr.value == 141 and device.value == 0
            out._obj.value = 0

    with pytest.raises(RuntimeError, match="host-backed CUDA VMM"):
        HostVmmRegion(StubCuda(), 0x0a_0000_0000, 4096, (64,), torch.int64, 0)


@pytest.mark.parametrize("reserved", [False, True])
def test_host_vmm_region_respects_pre_reserved_flag(monkeypatch, reserved):
    import sys
    from ignition.preparation.core_storage import HostVmmRegion

    buf = ctypes.create_string_buffer(4096)
    address = ctypes.addressof(buf)
    calls = []

    class StubCuda:
        def call(self, name, *args):
            calls.append(name)
            if name == "cuDeviceGetAttribute":
                out, attr, _device = args
                out._obj.value = 1 if attr.value == 141 else 0
            elif name == "cuMemGetAllocationGranularity":
                args[0]._obj.value = 4096
            elif name == "cuMemAddressReserve":
                args[0]._obj.value = args[3].value
            elif name == "cuMemCreate":
                args[0]._obj.value = 7

    from ignition.preparation import persistent as persistent_mod

    monkeypatch.setitem(sys.modules, "b12x", None)
    monkeypatch.setitem(sys.modules, "b12x.sequence", None)
    monkeypatch.setattr(persistent_mod, "tensor_from_pointer", lambda ptr, **kw: (ptr, kw["device"].type))

    region = HostVmmRegion(StubCuda(), address, 4096, (64,), torch.int64, 0, reserved=reserved)
    region.close()
    assert ("cuMemAddressReserve" in calls) is (not reserved)
    assert ("cuMemAddressFree" in calls) is (not reserved)
    assert "cuMemMap" in calls and "cuMemUnmap" in calls


def test_ga10b_integrated_window_places_external_floor_above_curand_table(monkeypatch):
    from types import SimpleNamespace
    from ignition.preparation import core_storage

    recorded = {}

    class StopAfterWindow(RuntimeError):
        pass

    class FakeCuda:
        def __init__(self):
            recorded["called"] = True
            raise StopAfterWindow

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(is_integrated=True, major=8, minor=7, total_memory=8 << 30),
    )
    monkeypatch.setattr(core_storage, "_Cuda", FakeCuda)
    owner = CoreStorage.__new__(CoreStorage)
    with pytest.raises(StopAfterWindow):
        CoreStorage.__init__(owner, rank=0, world=1, device=0)
    assert recorded["called"]
    assert owner.integrated is True
    assert owner.EXTERNAL_FLOOR == 0x900000000
    assert owner.DEVICE_BASE == 0x0c00000000
    assert owner.RESERVATION_BYTES == 48 << 30


@pytest.mark.parametrize("base", [0x0e_0000_0000, 0x9_0000_0000])
def test_ga10b_explicit_device_window_uses_sm87_external_floor(monkeypatch, base):
    import sys
    from types import SimpleNamespace
    from ignition.preparation import core_storage

    init_calls = []

    class StopAfterInit(RuntimeError):
        pass

    def init_window(rank, world, device, win_base, extent, min_host_base):
        init_calls.append((rank, world, device, win_base, extent, min_host_base))
        raise StopAfterInit

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(is_integrated=True, major=8, minor=7, total_memory=8 << 30),
    )
    monkeypatch.setattr(core_storage, "_Cuda", lambda: object())
    monkeypatch.setitem(
        sys.modules,
        "flare_heliopause",
        SimpleNamespace(flare_heliopause=SimpleNamespace(__file__="fake_heliopause.so")),
    )
    monkeypatch.setattr(
        core_storage.C,
        "CDLL",
        lambda _path: SimpleNamespace(
            flare_core_error=SimpleNamespace(restype=None),
            flare_core_snapshot=SimpleNamespace(restype=None),
            flare_core_initialize_window=init_window,
        ),
    )

    owner = CoreStorage.__new__(CoreStorage)
    with pytest.raises(StopAfterInit):
        CoreStorage.__init__(owner, rank=0, world=1, device=0, device_window=(base, 8 << 30))

    assert owner.integrated is True
    assert owner.EXTERNAL_FLOOR == 0x900000000
    assert owner.device_window == (base, 8 << 30)
    assert owner.DEVICE_BASE == base
    assert owner.RESERVATION_BYTES == 8 << 30
    assert owner._persistent_total_bytes == 2 << 30
    assert init_calls == [(0, 1, 0, base, 8 << 30, 0x900000000)]


def test_device_request_state_vocab_ids_records_numeric_tensor():
    from ignition.components.sampling import DeviceRequestState
    from ignition.preparation.tensor_metadata import NumericStorage

    state = DeviceRequestState.allocate("cpu", vocab_size=16, capacity=1)
    with NumericStorage() as numeric:
        ids = state.vocab_ids
    assert numeric.ranges() == [(ids.data_ptr(), ids.data_ptr() + ids.nbytes)]
    assert ids.dtype == torch.int64
    assert torch.equal(ids, torch.arange(16, dtype=torch.int64))


def test_warmup_pool_reuses_one_core_allocator_pool(monkeypatch):
    from types import SimpleNamespace

    created = []

    class FakeMemPool:
        def __init__(self, allocator):
            self.allocator = allocator
            self.id = (0, 99 + len(created))
            created.append(self)

    sentinel_alloc = object()
    storage = CoreStorage.__new__(CoreStorage)
    storage._allocator = SimpleNamespace(allocator=lambda: sentinel_alloc)
    storage._preparation_pools = set()
    monkeypatch.setattr(torch.cuda, "MemPool", FakeMemPool)

    first = storage.warmup_pool()
    second = storage.warmup_pool()
    assert first is second
    assert len(created) == 1
    assert first.allocator is sentinel_alloc
    assert first.id in storage._preparation_pools


def test_transient_pin_check_snapshots_without_mempool_id_and_filters_pool(monkeypatch):
    from types import SimpleNamespace

    calls = []

    def snapshot(*args, **kwargs):
        calls.append((args, kwargs))
        assert args == ()
        assert kwargs == {"include_traces": False}
        return [
            {
                "device": 0,
                "segment_pool_id": (0, 610),
                "blocks": [{"address": 0x1000, "requested_size": 64, "state": "active_allocated"}],
            },
            {
                "device": 1,
                "segment_pool_id": (0, 611),
                "blocks": [{"address": 0x2000, "requested_size": 64, "state": "active_allocated"}],
            },
            {
                "device": 0,
                "segment_pool_id": (0, 611),
                "blocks": [{"address": 0x3000, "requested_size": 0, "state": "inactive"}],
            },
        ]

    storage = CoreStorage.__new__(CoreStorage)
    storage.device = 0
    monkeypatch.setattr(torch.cuda, "memory_snapshot", snapshot)

    storage._assert_no_pinned_transient_allocations(SimpleNamespace(id=(0, 611)))
    assert calls == [((), {"include_traces": False})]


def test_scratch_pool_release_backing_snapshots_without_mempool_id_and_filters_pool(monkeypatch):
    from types import SimpleNamespace
    from ignition.preparation.core_storage import ScratchPool

    calls = []
    unmapped = []

    def snapshot(*args, **kwargs):
        calls.append((args, kwargs))
        assert args == ()
        assert kwargs == {"include_traces": False}
        return [
            {"device": 0, "segment_pool_id": (0, 610), "address": 0x100000},
            {"device": 1, "segment_pool_id": (0, 611), "address": 0x200000},
            {"device": 0, "segment_pool_id": (0, 611), "address": 0x300000},
        ]

    class FakeCuda:
        def call(self, name, addr, size):
            assert name == "cuMemUnmap"
            unmapped.append((addr.value, size.value))

    scratch = ScratchPool.__new__(ScratchPool)
    scratch.pool_id = (0, 611)
    scratch.unbacked = []
    scratch.storage = SimpleNamespace(
        device=0,
        cuda=FakeCuda(),
        mappings={0x300000: SimpleNamespace(nbytes=0x200000)},
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", snapshot)

    scratch.release_backing()
    assert calls == [((), {"include_traces": False})]
    assert unmapped == [(0x300000, 0x200000)]
    assert scratch.unbacked == [(0x300000, 0x200000)]


def test_transient_exit_gc_collects_before_clearing_cublas(monkeypatch):
    import gc
    from types import SimpleNamespace
    import ignition.preparation.capture as capture
    from ignition.preparation.core_storage import CoreStorage

    events = []
    gc_ran = False

    def fake_gc_collect():
        nonlocal gc_ran
        gc_ran = True
        events.append("gc")
        return 0

    def fake_snapshot(*args, **kwargs):
        state = "inactive" if gc_ran else "active_allocated"
        size = 0 if gc_ran else (32 << 20)
        return [
            {
                "device": 0,
                "segment_pool_id": (0, 711),
                "blocks": [{"address": 0x8033c000000, "requested_size": size, "state": state}],
            }
        ]

    storage = CoreStorage.__new__(CoreStorage)
    storage.device = 0
    storage.graph_pool = SimpleNamespace(id=(0, 700))
    storage._cublas_workspace_pool = None
    storage._warmup_pool = None
    storage._retention_scope = False
    monkeypatch.setattr(gc, "collect", fake_gc_collect)
    monkeypatch.setattr(capture, "_cublas_workspace_sizes", lambda: {32 << 20})
    monkeypatch.setattr(capture, "_has_live_captured_workspaces", lambda *a, **kw: False)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", fake_snapshot)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch._C, "_cuda_clearCublasWorkspaces", lambda: events.append("clear"))

    storage._assert_no_pinned_transient_allocations(SimpleNamespace(id=(0, 711)))
    assert events == ["gc"]


def test_transient_exit_clears_ephemeral_cublas_workspace_before_capture(monkeypatch):
    from types import SimpleNamespace
    import ignition.preparation.capture as capture
    from ignition.preparation.core_storage import CoreStorage

    cleared = []
    guard_calls = []

    def clear_cublas():
        cleared.append(True)

    def snapshot(*args, **kwargs):
        assert args == () and kwargs == {"include_traces": False}
        state = "inactive" if cleared else "active_allocated"
        size = 0 if cleared else (32 << 20)
        return [
            {
                "device": 0,
                "segment_pool_id": (0, 712),
                "blocks": [{"address": 0x8033c000000, "requested_size": size, "state": state}],
            }
        ]

    def fake_guard(device, pool, warmup_storage, *, snapshot=None):
        guard_calls.append((device, pool, warmup_storage, snapshot is not None))
        return False

    storage = CoreStorage.__new__(CoreStorage)
    storage.device = 0
    storage.graph_pool = SimpleNamespace(id=(0, 700))
    storage._cublas_workspace_pool = None
    storage._warmup_pool = None
    storage._retention_scope = False
    monkeypatch.setattr(capture, "_cublas_workspace_sizes", lambda: {32 << 20})
    monkeypatch.setattr(capture, "_has_live_captured_workspaces", fake_guard)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", snapshot)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch._C, "_cuda_clearCublasWorkspaces", clear_cublas)

    storage._assert_no_pinned_transient_allocations(SimpleNamespace(id=(0, 712)))
    assert cleared == [True]
    assert guard_calls == [(torch.device("cuda", 0), storage.graph_pool, storage, True)]


def test_transient_exit_skips_cublas_clear_for_non_workspace_and_live_captures(monkeypatch):
    from types import SimpleNamespace
    import pytest
    import ignition.preparation.capture as capture
    from ignition.preparation.core_storage import CoreStorage

    cleared = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch._C, "_cuda_clearCublasWorkspaces", lambda: cleared.append(True))
    monkeypatch.setattr(capture, "_cublas_workspace_sizes", lambda: {32 << 20})

    storage = CoreStorage.__new__(CoreStorage)
    storage.device = 0
    storage.graph_pool = SimpleNamespace(id=(0, 700))
    storage._cublas_workspace_pool = None
    storage._warmup_pool = None
    storage._retention_scope = False

    # Non-workspace size must not clear cuBLAS workspaces.
    monkeypatch.setattr(
        torch.cuda,
        "memory_snapshot",
        lambda **kw: [
            {
                "device": 0,
                "segment_pool_id": (0, 713),
                "blocks": [{"address": 0x8033c000000, "requested_size": 776, "state": "active_allocated"}],
            }
        ],
    )
    with pytest.raises(RuntimeError, match="retained_storage"):
        storage._assert_no_pinned_transient_allocations(SimpleNamespace(id=(0, 713)))
    assert cleared == []

    # Live captured workspaces (even with _cublas_workspace_pool=None, e.g., non-graph_pool capture)
    # must prevent clearing and note why clearing was skipped.
    monkeypatch.setattr(capture, "_has_live_captured_workspaces", lambda *a, **kw: True)
    monkeypatch.setattr(
        torch.cuda,
        "memory_snapshot",
        lambda **kw: [
            {
                "device": 0,
                "segment_pool_id": (0, 714),
                "blocks": [{"address": 0x8033c000000, "requested_size": 32 << 20, "state": "active_allocated"}],
            }
        ],
    )
    with pytest.raises(RuntimeError, match="live captured workspaces"):
        storage._assert_no_pinned_transient_allocations(SimpleNamespace(id=(0, 714)))
    assert cleared == []

    # Inside capture_forwards warmup retention (_retention_scope=True and _warmup_pool set),
    # workspace clearing is deferred to capture_forwards so side-stream scanning stays intact.
    monkeypatch.setattr(capture, "_has_live_captured_workspaces", lambda *a, **kw: False)
    storage._retention_scope = True
    storage._warmup_pool = SimpleNamespace(id=(0, 701))
    with pytest.raises(RuntimeError, match="exited with 1 pinned allocation"):
        storage._assert_no_pinned_transient_allocations(SimpleNamespace(id=(0, 714)))
    assert cleared == []


def test_retain_transient_backing_teardown_clears_pre_capture_cublas_workspace(monkeypatch):
    from types import SimpleNamespace
    import ignition.preparation.capture as capture
    from ignition.preparation.core_storage import CoreStorage

    cleared = []
    sealed = []
    retention_pool = SimpleNamespace(id=(0, 715))

    class FakeLibrary:
        def flare_core_retention_begin(self):
            return 0

        def flare_core_retention_finish(self):
            return 0

        def flare_core_retention_abort(self):
            raise AssertionError("should not abort")

        def flare_core_error(self):
            return None

    def fake_snapshot(*args, **kwargs):
        state = "inactive" if cleared else "active_allocated"
        size = 0 if cleared else (32 << 20)
        return [
            {
                "device": 0,
                "segment_pool_id": retention_pool.id,
                "blocks": [{"address": 0x8033c000000, "requested_size": size, "state": state}],
            }
        ]

    storage = CoreStorage.__new__(CoreStorage)
    storage.device = 0
    storage.graph_pool = SimpleNamespace(id=(0, 700))
    storage.library = FakeLibrary()
    storage._retention_scope = False
    storage._retention_pool = None
    storage._cublas_workspace_pool = None
    storage._warmup_pool = None
    storage.seal_low_window = lambda: sealed.append(True)

    monkeypatch.setattr(capture, "_cublas_workspace_sizes", lambda: {32 << 20})
    monkeypatch.setattr(capture, "_has_live_captured_workspaces", lambda *a, **kw: False)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", fake_snapshot)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch._C, "_cuda_clearCublasWorkspaces", lambda: cleared.append(True))

    with storage.retain_transient_backing():
        storage._retention_pool = retention_pool

    assert cleared == [True]
    assert sealed == [True]
    assert storage._retention_pool is None


def test_roce_plan_materialize_routes_prepare_resources_through_retained_storage(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    import b12x.comm.roce._preparation as roce_prep
    import b12x.comm.roce.roce_oneshot as roce_oneshot
    import ignition.components.roce as ignition_roce
    import ignition.preparation.persistent as persistent_mod
    from b12x.preparation import FrozenMapping

    events = []

    class FakeRoceRuntime(roce_oneshot.RoceOneshotAllReduce):
        def __init__(self):
            self.world_size = 2
            self.rank = 0
            self.hca_names = ("roceP2p1s0f0",)
            self.device = torch.device("cpu")

        def _prepare_resources(self, dtypes, *, padded_gather=False):
            events.append(("prepare_resources", tuple(dtypes), padded_gather))

    class FakeStorage:
        @contextmanager
        def retained_storage(self):
            events.append(("enter_retained",))
            try:
                yield
            finally:
                events.append(("exit_retained",))

    monkeypatch.setattr(
        roce_prep,
        "compile_roce",
        lambda payload, ordinal: {torch.bfloat16: object(), "gather": object()},
    )
    monkeypatch.setattr(roce_prep, "load_programs", lambda programs: None)
    query = roce_prep.RoceQuery(
        surface="AllReduce.all_reduce",
        world_size=2,
        rank=0,
        hca_names=("roceP2p1s0f0",),
        peer_hosts=("host0", "host1"),
        topology="roce_rdma",
        setup=FrozenMapping({"threads": 512, "slots": 2, "flag_stride": 128, "hca_count": 1}),
        call=FrozenMapping({"dtypes": ("bfloat16",)}),
    )

    # With active CoreStorage: _prepare_resources runs inside retained_storage().
    monkeypatch.setattr(persistent_mod, "active_core_storage", lambda: FakeStorage())
    runtime = FakeRoceRuntime()
    plan = ignition_roce.plan(query, runtime=runtime)
    prepared = plan._materialize(None, SimpleNamespace(ordinal=0))
    assert prepared.runtime is runtime
    assert events == [
        ("enter_retained",),
        ("prepare_resources", (torch.bfloat16,), True),
        ("exit_retained",),
    ]

    # Without active CoreStorage: nullcontext() fallback calls _prepare_resources directly.
    events.clear()
    monkeypatch.setattr(persistent_mod, "active_core_storage", lambda: None)
    prepared_no_storage = ignition_roce.plan(query, runtime=runtime)
    prepared_no_storage._materialize(None, SimpleNamespace(ordinal=0))
    assert events == [("prepare_resources", (torch.bfloat16,), True)]

def test_core_storage_rejects_second_roce_transport_eagerly(monkeypatch):
    import sys
    from types import SimpleNamespace
    from ignition.components import roce as roce_pkg
    from ignition.preparation import collectives
    from ignition.preparation.core_storage import CoreStorage, _SingleTransportList

    storage = object.__new__(CoreStorage)
    storage.transports = _SingleTransportList()
    first = object()
    second = object()

    assert storage.register_transport(first) is first
    assert storage.transports == [first]
    with pytest.raises(ValueError, match="a rank exports at most one RoCE transport"):
        storage.register_transport(second)
    with pytest.raises(ValueError, match="a rank exports at most one RoCE transport"):
        storage.transports.append(second)
    with pytest.raises(ValueError, match="a rank exports at most one RoCE transport"):
        storage.transports.extend([second])
    with pytest.raises(ValueError, match="a rank exports at most one RoCE transport"):
        storage.transports += [second]
    with pytest.raises(ValueError, match="a rank exports at most one RoCE transport"):
        storage.transports *= 2
    storage.transports *= 1
    assert storage.transports == [first]
    storage.transports *= 0
    assert storage.transports == []
    # Slice assignment with a one-shot iterator preserves items and enforces the single-transport limit.
    storage.transports[:] = iter([first])
    assert storage.transports == [first]
    with pytest.raises(ValueError, match="a rank exports at most one RoCE transport"):
        storage.transports[:] = iter([first, second])
    assert storage.transports == [first]
    with pytest.raises(ValueError, match="a rank exports at most one RoCE transport"):
        storage.transports[1:1] = iter([second])
    assert storage.transports == [first]
    storage.transports[:] = iter(())
    assert storage.transports == []
    storage.register_transport(first)
    assert storage.transports == [first]

    # create_roce_runtime rejects a second transport before constructing roce.AllReduce.
    created = []
    closed = []

    class _FakeAllReduce:
        def __init__(self, **kwargs):
            created.append(kwargs)

        def close(self):
            closed.append(self)

    storage2 = object.__new__(CoreStorage)
    storage2.transports = _SingleTransportList()
    storage2.host_allocate = lambda name, shape, dtype: SimpleNamespace(host_view=torch.zeros(shape, dtype=dtype))
    monkeypatch.setitem(
        sys.modules,
        "flare_heliopause",
        SimpleNamespace(roce_devices=lambda *a: [("roce0", 3)]),
    )
    monkeypatch.setattr(roce_pkg, "AllReduce", _FakeAllReduce)

    rt = collectives.create_roce_runtime(
        group=None,
        device="cpu",
        max_tokens=16,
        pipe_tokens=16,
        hidden_size=128,
        gather_bytes=128,
        core_storage=storage2,
    )
    assert storage2.transports == [rt]
    assert len(created) == 1
    with pytest.raises(ValueError, match="a rank exports at most one RoCE transport"):
        collectives.create_roce_runtime(
            group=None,
            device="cpu",
            max_tokens=16,
            pipe_tokens=16,
            hidden_size=128,
            gather_bytes=128,
            core_storage=storage2,
        )
    assert len(created) == 1
    assert storage2.transports == [rt]

    # If registration raises after construction, create_roce_runtime closes the newly created runtime.
    storage3 = object.__new__(CoreStorage)
    storage3.transports = _SingleTransportList()
    storage3.host_allocate = storage2.host_allocate
    storage3.register_transport = lambda runtime: (_ for _ in ()).throw(RuntimeError("register failed"))
    with pytest.raises(RuntimeError, match="register failed"):
        collectives.create_roce_runtime(
            group=None,
            device="cpu",
            max_tokens=16,
            pipe_tokens=16,
            hidden_size=128,
            gather_bytes=128,
            core_storage=storage3,
        )
    assert len(closed) == 1
    assert storage3.transports == []



@pytest.mark.parametrize(
    "rank,world,explicit_window,expected_window",
    [
        (7, 8, None, (CoreStorage.DEVICE_BASE, CoreStorage.RESERVATION_BYTES)),
        (3, 4, None, (CoreStorage.DEVICE_BASE, CoreStorage.RESERVATION_BYTES)),
        (1, 2, (1 << 44, 1 << 40), (1 << 44, 1 << 40)),
    ],
)
def test_export_model_forwards_unshifted_device_window_for_nonzero_ranks(
    monkeypatch,
    tmp_path,
    rank,
    world,
    explicit_window,
    expected_window,
):
    from types import SimpleNamespace
    import flare_heliopause
    from ignition.preparation import core_storage, host_memory, runtime_core, tensor_metadata

    class StopAfterWindow(RuntimeError):
        pass

    class FakeCuda:
        def __init__(self):
            raise StopAfterWindow

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(is_integrated=False, major=12, minor=0, total_memory=32 << 30),
    )
    monkeypatch.setattr(core_storage, "_Cuda", FakeCuda)

    class _StubStorage(CoreStorage):
        error = None
        mappings = {}

    storage = _StubStorage.__new__(_StubStorage)
    with pytest.raises(StopAfterWindow):
        CoreStorage.__init__(storage, rank=rank, world=world, device=0, device_window=explicit_window)

    base, extent = expected_window
    assert storage.device_window == expected_window
    assert storage.DEVICE_BASE == base + rank * extent
    assert storage.RESERVATION_BYTES == extent

    # Populate the remaining attributes needed by export_model without initializing CUDA.
    storage.granularity = 2 << 20
    storage.graph_pool = SimpleNamespace(id=(1, 1))
    storage._preparation_pools = set()
    storage._weight_arenas = []
    storage._persistent_arenas = []
    storage._persistent_arena = None
    storage.persistent_regions = []
    storage.dynamic_regions = []
    storage.transports = []
    storage.peer_storage = None
    storage.host_regions = []
    storage.numeric_storage = SimpleNamespace(ranges=lambda: [])

    captured = {}

    def fake_capture(self, request, owners, native):
        captured["request"] = request
        self.external = ()
        self.module_globals = ()
        self.export_counts = {"kernels": 0, "modules": 0, "cubin_bytes": 0}

    monkeypatch.setattr(host_memory, "release_unused", lambda **_kw: None)
    monkeypatch.setattr(flare_heliopause, "current_context", lambda: (0x1234, 0))
    monkeypatch.setattr(flare_heliopause, "export_synchronize", lambda *_a: None)
    monkeypatch.setattr(
        flare_heliopause,
        "memory_inventory",
        lambda: dict(device=0, total_bytes=1 << 20, free_bytes=1 << 19, mappings=[]),
    )
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda *, include_traces=False: [])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 0)
    monkeypatch.setattr(tensor_metadata, "live_metadata", lambda *_a, **_kw: ([], []))
    monkeypatch.setattr(runtime_core.RuntimeCore, "_capture", fake_capture)

    def make_prepared():
        return SimpleNamespace(
            _consumed=False,
            device=0,
            export_zero_ranges=(),
            buffers={},
            resources=(),
            server_config={},
            graphs={"decode": SimpleNamespace(raw_cuda_graph_exec=lambda: 1, raw_cuda_graph=lambda: 2)},
            export_events={},
            export_manifest=lambda: {},
            core_data=None,
            async_transfers=(),
            strided_initializers=(),
        )

    images = SimpleNamespace(allocations={}, native=None)

    runtime_core.export_model(make_prepared(), images, storage, tmp_path / f"rank{rank}", options={})
    assert captured["request"]["rank"] == rank
    assert captured["request"]["world_size"] == world
    assert captured["request"]["device_window"] == expected_window
    assert captured["request"]["device_window"][0] != storage.DEVICE_BASE

    # CoreStorage.__new__ stubs that skip __init__ omit device_window rather than guessing.
    del storage.device_window
    runtime_core.export_model(make_prepared(), images, storage, tmp_path / f"rank{rank}-stub", options={})
    assert captured["request"]["device_window"] is None


@pytest.fixture
def hibernation(monkeypatch):
    from types import SimpleNamespace
    from ignition.preparation.core_storage import DeviceRegion

    device_mem = {
        0x10000: bytes([0xA1]) * 4096,
        0x11000: bytes([0xB2]) * 4096,
        0x12000: bytes([0xC3]) * 4096,
        0x13000: bytes([0xD4]) * 8192,
    }
    failures = {}

    class FakeCuda:
        def call(self, fn, *args):
            if fn in failures and (failures[fn] is None or failures[fn] == args[0].value):
                raise RuntimeError(f"injected {fn} failure")
            if fn == "cuMemcpyDtoH_v2":
                dst_ptr = args[0].value
                src_addr = args[1].value
                size = args[2].value
                ctypes.memmove(dst_ptr, device_mem[src_addr], size)
            elif fn == "cuMemUnmap":
                del device_mem[args[0].value]
            elif fn == "cuMemMap":
                addr, size = args[0].value, args[1].value
                assert addr not in device_mem
                device_mem[addr] = bytes(size)
            elif fn == "cuMemcpyHtoD_v2":
                dst_addr = args[0].value
                assert dst_addr in device_mem
                src_ptr = args[1].value
                size = args[2].value
                device_mem[dst_addr] = ctypes.string_at(src_ptr, size)

    class FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, ptr, nbytes):
            obj = torch.Tensor._make_subclass(cls, torch.empty(1, dtype=torch.uint8))
            obj._fake_ptr = ptr
            obj._fake_nbytes = nbytes
            return obj

        @property
        def is_cuda(self):
            return True

        def data_ptr(self):
            return self._fake_ptr

        def numel(self):
            return self._fake_nbytes

        def element_size(self):
            return 1

        def is_contiguous(self, memory_format=torch.contiguous_format):
            return True

    syncs = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: syncs.append(device))

    region = DeviceRegion.__new__(DeviceRegion)
    region.cuda = FakeCuda()
    region.device = 0
    region.address = 0x10000
    region.nbytes = 4096 + 4096 + 4096 + 8192
    region.gpudirect = False
    region.closed = False
    region.mappings = [(addr, len(data)) for addr, data in device_mem.items()]
    region._hibernated_mappings = set()

    class _StubStorage(CoreStorage):
        error = None

    storage = _StubStorage.__new__(_StubStorage)
    storage.device = 0
    storage.cuda = region.cuda
    storage.persistent_regions = [region]
    storage._persistent_arenas = []
    storage._hibernated_persistent = []
    storage._hibernation_poisoned = False
    return SimpleNamespace(storage=storage, region=region, tensor=FakeCudaTensor, memory=device_mem,
                           failures=failures, syncs=syncs)


def _assert_export_blocked(storage, tmp_path):
    from types import SimpleNamespace
    from ignition.preparation import runtime_core

    with pytest.raises(RuntimeError, match="hibernated"):
        runtime_core.export_model(SimpleNamespace(_consumed=False), None, storage, tmp_path, options={})


def test_core_storage_hibernate_restore_discard_and_export_guard(hibernation, tmp_path):
    storage, region, device_mem = hibernation.storage, hibernation.region, hibernation.memory
    t0 = hibernation.tensor(0x10000, 4096)
    t1 = hibernation.tensor(0x11000, 4096)
    t_partial = hibernation.tensor(0x13000, 4096)

    freed = storage.hibernate_persistent_tensors([t0, t1, t_partial])
    assert freed == 8192
    assert storage.has_hibernated_persistent is True
    assert region._hibernated_mappings == {(0x10000, 4096), (0x11000, 4096)}
    assert 0x10000 not in device_mem and 0x11000 not in device_mem
    assert 0x12000 in device_mem and 0x13000 in device_mem
    # Second call while already hibernated is a no-op.
    assert storage.hibernate_persistent_tensors([t0, t1]) == 0

    _assert_export_blocked(storage, tmp_path)

    restored = storage.restore_hibernated_persistent()
    assert restored == 8192
    assert storage.has_hibernated_persistent is False
    assert region._hibernated_mappings == set()
    assert device_mem[0x10000] == bytes([0xA1]) * 4096
    assert device_mem[0x11000] == bytes([0xB2]) * 4096
    assert hibernation.syncs == [0, 0]
    assert not storage.has_unmapped_persistent

    assert storage.hibernate_persistent_tensors([t0]) == 4096
    assert storage.discard_hibernated_persistent() == 4096
    assert storage.discard_hibernated_persistent() == 0
    assert not storage.has_hibernated_persistent
    assert storage.has_unmapped_persistent
    with pytest.raises(RuntimeError, match="discarded"):
        storage.restore_hibernated_persistent()
    _assert_export_blocked(storage, tmp_path)
    region.close()
    assert not device_mem


@pytest.mark.parametrize("rollback_fails", [False, True])
def test_hibernation_rolls_back_prior_mappings(hibernation, rollback_fails):
    storage = hibernation.storage
    hibernation.failures["cuMemUnmap"] = 0x11000
    if rollback_fails:
        hibernation.failures["cuMemcpyHtoD_v2"] = 0x10000
    with pytest.raises(RuntimeError, match="injected cuMemUnmap") as exc_info:
        storage.hibernate_persistent_tensors([hibernation.tensor(0x10000, 8192)])
    hibernation.failures.clear()
    if rollback_fails:
        assert any("cuMemcpyHtoD_v2" in note for note in exc_info.value.__notes__)
        assert storage.restore_hibernated_persistent() == 4096
    assert not storage.has_unmapped_persistent
    assert hibernation.memory[0x10000] == bytes([0xA1]) * 4096


@pytest.mark.parametrize("failure", ["cuMemCreate", "cuMemMap", "cuMemRelease", "cuMemSetAccess", "cuMemcpyHtoD_v2"])
def test_failed_restore_preserves_backup_for_retry(hibernation, tmp_path, failure):
    storage = hibernation.storage
    original = hibernation.memory.copy()
    assert storage.hibernate_persistent_tensors([hibernation.tensor(0x10000, 8192)]) == 8192
    hibernation.failures[failure] = None if failure in ("cuMemCreate", "cuMemRelease") else 0x10000
    with pytest.raises(RuntimeError, match=failure):
        storage.restore_hibernated_persistent()
    pending = 8192 if failure in ("cuMemCreate", "cuMemRelease") else 4096
    assert hibernation.syncs == ([0] if pending == 8192 else [0, 0])
    assert storage.has_hibernated_persistent
    assert (0x10000, 4096) in hibernation.region._hibernated_mappings
    _assert_export_blocked(storage, tmp_path)
    hibernation.failures.clear()
    assert storage.restore_hibernated_persistent() == pending
    assert hibernation.memory == original
    assert not storage.has_unmapped_persistent


def test_failed_restore_unmap_requires_close(hibernation, tmp_path):
    storage = hibernation.storage
    assert storage.hibernate_persistent_tensors([hibernation.tensor(0x10000, 4096)]) == 4096
    hibernation.failures.update(cuMemcpyHtoD_v2=0x10000, cuMemUnmap=0x10000)
    with pytest.raises(RuntimeError, match="cuMemcpyHtoD_v2") as exc_info:
        storage.restore_hibernated_persistent()
    assert any("cuMemUnmap" in note for note in exc_info.value.__notes__)
    hibernation.failures.clear()
    with pytest.raises(RuntimeError, match="rollback failed"):
        storage.restore_hibernated_persistent()
    assert storage.discard_hibernated_persistent() == 4096
    assert not hibernation.region._hibernated_mappings
    _assert_export_blocked(storage, tmp_path)
    hibernation.region.close()
    assert not hibernation.memory


@pytest.mark.parametrize("capacity", [4096, 8192])
def test_persistent_allocation_skips_hibernated_tail(hibernation, monkeypatch, capacity):
    from types import SimpleNamespace
    from ignition.preparation import persistent

    storage, region = hibernation.storage, hibernation.region
    region.mappings = [(region.address, 4096)]
    region.nbytes = 4096
    del hibernation.memory[0x11000]
    storage.granularity = 4096
    storage.gpudirect = False
    storage._persistent_closed = False
    storage._persistent_total_bytes = 8192
    storage._device_cursor = 0x20000
    arena = persistent.PersistentTensorArena(region, capacity, storage.granularity)
    storage._persistent_arenas = [arena]
    storage._persistent_arena = arena
    arena.used = 512
    assert storage.hibernate_persistent_tensors([hibernation.tensor(region.address, arena.used)]) == 4096

    destinations = []

    def view(address, *, shape, dtype, **kwargs):
        destinations.append(address)
        return torch.empty(shape, dtype=dtype)

    monkeypatch.setattr(persistent, "tensor_from_pointer", view)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=1))
    storage._persistent_empty((4,), (1,), torch.uint8, 4, 256)
    assert arena.padding == [(0x10200, 0x11000)]
    assert destinations == [0x20000 if capacity == 4096 else 0x11000]
    assert destinations[0] in hibernation.memory
    assert storage.restore_hibernated_persistent() == 4096
    assert hibernation.memory[region.address] == bytes([0xA1]) * 4096


@pytest.mark.parametrize("gap", [4, 4096])
def test_hibernation_preserves_unrecorded_gaps_and_trailing_residents(hibernation, gap):
    from ignition.preparation.persistent import PersistentTensorArena

    storage, region = hibernation.storage, hibernation.region
    arena = PersistentTensorArena(region, region.nbytes, 4096)
    storage._persistent_arenas = [arena]
    arena.used = 12288 + gap
    targets = [hibernation.tensor(0x10000, 4096), hibernation.tensor(0x11000 + gap, 8192 - gap)]
    original = hibernation.memory.copy()
    assert storage.hibernate_persistent_tensors(targets) == 8192
    assert hibernation.memory[0x11000] == original[0x11000]
    assert hibernation.memory[0x13000] == original[0x13000]
    assert storage.restore_hibernated_persistent() == 8192
    assert hibernation.memory == original


def test_hibernation_bridges_only_recorded_padding_attached_to_targets(hibernation):
    from ignition.preparation.persistent import PersistentTensorArena

    storage, region = hibernation.storage, hibernation.region
    arena = PersistentTensorArena(region, region.nbytes, 4096)
    storage._persistent_arenas = [arena]
    arena.used = region.nbytes
    arena.padding = [(0x10004, 0x10100), (0x12000, 0x13000)]
    targets = [hibernation.tensor(0x10000, 4), hibernation.tensor(0x10100, 3840)]
    assert storage.hibernate_persistent_tensors(targets) == 4096
    assert 0x10000 not in hibernation.memory
    assert 0x12000 in hibernation.memory


def test_core_storage_trim_unused_rejects_transient_retained_and_capture_scopes(monkeypatch):
    import torch

    storage = CoreStorage.__new__(CoreStorage)
    storage.device = 0
    storage._retention_scope = True
    storage._retained_storage_depth = 0
    with pytest.raises(RuntimeError, match="transient or retained"):
        storage.trim_unused()

    storage._retention_scope = False
    storage._retained_storage_depth = 1
    with pytest.raises(RuntimeError, match="transient or retained"):
        storage.trim_unused()

    storage._retained_storage_depth = 0
    storage._nested_pool_depth = 1
    with pytest.raises(RuntimeError, match="transient or retained"):
        storage.trim_unused()

    storage._nested_pool_depth = 0
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        storage.trim_unused()


def test_core_storage_trim_unused_ignores_partially_occupied_segments_and_binds_device_on_rollback(
    monkeypatch,
):
    import torch
    from types import SimpleNamespace

    pool_a = SimpleNamespace(id=(0, 42))
    pool_b = SimpleNamespace(id=(0, 43))
    created_on_devices = []
    current_dev = [1]

    storage = CoreStorage.__new__(CoreStorage)
    storage.device = 0
    storage.pool = pool_a
    storage._snapshot = lambda: {"mappings": {}}
    storage.persistent_regions = []
    storage.dynamic_regions = []
    storage._preparation_pools = {pool_a.id}
    storage._active_scopes = []
    storage._nested_pool_depth = 0
    storage._retention_scope = False
    storage._retained_storage_depth = 0
    storage._allocator = SimpleNamespace(allocator=lambda: "alloc")
    storage.library = SimpleNamespace(flare_core_error=lambda: None)
    storage.seal_low_window = lambda: None

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current_dev[0])
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: current_dev.__setitem__(0, dev))

    # A live segment with an inactive remainder tail cannot be unmapped and must not rotate the pool.
    mixed_snapshot = [
        {
            "device": 0,
            "segment_pool_id": (0, 42),
            "address": 0x1000,
            "total_size": 20 << 20,
            "blocks": [
                {"state": "active_allocated", "size": 4 << 20},
                {"state": "inactive", "size": 16 << 20},
            ],
        }
    ]
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda include_traces=False: mixed_snapshot)
    assert storage.trim_unused() == 0
    assert storage.pool is pool_a

    # A wholly-inactive segment triggers rotation; rollback binds self.device and preserves primary error.
    inactive_snapshot = [
        {
            "device": 0,
            "segment_pool_id": (0, 42),
            "address": 0x1000,
            "total_size": 20 << 20,
            "blocks": [{"state": "inactive", "size": 20 << 20}],
        }
    ]
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda include_traces=False: inactive_snapshot)

    def fake_empty_cache():
        raise RuntimeError("empty_cache failed")

    def fake_mem_pool(alloc):
        created_on_devices.append(current_dev[0])
        return pool_b

    monkeypatch.setattr(torch.cuda, "empty_cache", fake_empty_cache)
    monkeypatch.setattr(torch.cuda, "MemPool", fake_mem_pool)
    with pytest.raises(RuntimeError, match="empty_cache failed"):
        storage.trim_unused()
    assert created_on_devices == [0]
    assert current_dev[0] == 1
    assert storage.pool is pool_b
    assert pool_b.id in storage._preparation_pools

    # Secondary recovery failures attach via __notes__ without masking the primary error.
    storage.pool = pool_a
    monkeypatch.setattr(
        torch.cuda,
        "MemPool",
        lambda alloc: (_ for _ in ()).throw(RuntimeError("pool recreate failed")),
    )
    with pytest.raises(RuntimeError, match="empty_cache failed") as exc_info:
        storage.trim_unused()
    assert any("pool recreate failed" in note for note in getattr(exc_info.value, "__notes__", ()))
    assert current_dev[0] == 1

    # Sticky native allocator error after empty_cache() raises while still recovering self.pool.
    storage.pool = pool_a
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "MemPool", fake_mem_pool)
    sticky_msg = [b"cuMemUnmap failed"]
    storage.library = SimpleNamespace(
        flare_core_error=lambda: sticky_msg.pop(0) if sticky_msg else None
    )
    with pytest.raises(RuntimeError, match="cuMemUnmap failed"):
        storage.trim_unused()
    assert storage.pool is pool_b
    assert current_dev[0] == 1

    # Unwind/recovery failure inside `with storage:` must not raise IndexError from __exit__.
    from ignition.preparation.tensor_metadata import NumericStorage

    storage2 = CoreStorage.__new__(CoreStorage)
    storage2.device, storage2.rank, storage2.world = 0, 0, 1
    storage2.pool = pool_a
    storage2.numeric_storage = NumericStorage()
    storage2._snapshot = lambda: {"mappings": {}}
    storage2.persistent_regions = []
    storage2.dynamic_regions = []
    storage2._preparation_pools = {pool_a.id}
    storage2._active_scopes = []
    storage2._nested_pool_depth = 0
    storage2._retention_scope = False
    storage2._retained_storage_depth = 0
    storage2._persistent_arena = None
    storage2._persistent_model_owned = True
    storage2._allocator = SimpleNamespace(allocator=lambda: "alloc")
    storage2.library = SimpleNamespace(flare_core_error=lambda: None)
    storage2.seal_low_window = lambda: None
    storage2._device_constant_allocator_cm = lambda: None

    class _FakeScope:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(torch.cuda, "use_mem_pool", lambda pool, device=None: _FakeScope())
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, dtype, device: SimpleNamespace(data_ptr=lambda: 0x1000),
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", fake_empty_cache)
    monkeypatch.setattr(
        torch.cuda,
        "MemPool",
        lambda alloc: (_ for _ in ()).throw(RuntimeError("recreate inside with failed")),
    )
    with pytest.raises(RuntimeError, match="empty_cache failed") as with_exc:
        with storage2:
            storage2.trim_unused()
    assert any(
        "recreate inside with failed" in note
        for note in getattr(with_exc.value, "__notes__", ())
    )
    assert storage2._active_scopes == []


def test_capture_forwards_trim_unused_helper_respects_scope_guards():
    from ignition.preparation.capture import _trim_unused_storage

    calls = []

    class StubStorage:
        def __init__(self, *, retention=False, retained=0, nested=0):
            self._retention_scope = retention
            self._retained_storage_depth = retained
            self._nested_pool_depth = nested

        def trim_unused(self):
            calls.append(True)
            return 0

    _trim_unused_storage(None)
    _trim_unused_storage(object())
    _trim_unused_storage(StubStorage(retention=True))
    _trim_unused_storage(StubStorage(retained=1))
    _trim_unused_storage(StubStorage(nested=1))
    assert calls == []

    _trim_unused_storage(StubStorage())
    assert calls == [True]


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="CUDA tests require FLARE_RUN_CUDA_TESTS=1",
)
def test_core_storage_trim_unused_reclaims_inactive_segments_and_preserves_export_cuda():
    import torch
    from ignition.preparation.runtime_core import record_export_graph

    assert torch.cuda.is_available()
    with CoreStorage(rank=0, world=1, device=0) as storage:
        keep = torch.arange(1024 * 1024, device="cuda:0", dtype=torch.float32)  # 4 MiB
        scratch = torch.empty((128 * 1024 * 1024,), device="cuda:0", dtype=torch.uint8)  # 128 MiB
        scratch.fill_(7)
        del scratch
        torch.cuda.empty_cache()
        mapped_before = sum(m.nbytes for m in storage.mappings.values())
        old_pool_id = storage.pool.id

        # Nested external use_mem_pool must fail closed without corrupting LIFO scope unwinding.
        other_pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(other_pool, device=0):
            with pytest.raises(RuntimeError, match="another CUDA memory pool scope is active"):
                storage.trim_unused()
        del other_pool

        reclaimed = storage.trim_unused()
        mapped_after = sum(m.nbytes for m in storage.mappings.values())
        assert reclaimed >= (128 << 20), f"expected >= 128 MiB reclaimed, got {reclaimed}"
        assert mapped_before - mapped_after == reclaimed
        assert storage.pool.id != old_pool_id
        assert old_pool_id in storage._preparation_pools
        assert storage.pool.id in storage._preparation_pools

        # Second call with no inactive blocks is a no-op and does not allocate a new pool.
        same_pool_id = storage.pool.id
        assert storage.trim_unused() == 0
        assert storage.pool.id == same_pool_id

        # Live tensor from the retired pool stays intact and new allocations use the rotated pool.
        assert torch.equal(keep, torch.arange(1024 * 1024, device="cuda:0", dtype=torch.float32))
        storage.trim_unused()
        fresh = torch.ones_like(keep)
        # Partially-occupied 20 MiB segment (4 MiB active + 16 MiB inactive tail) must not rotate the pool.
        fresh_pool_id = storage.pool.id
        assert storage.trim_unused() == 0
        assert storage.pool.id == fresh_pool_id
        out = torch.empty_like(keep)

        stream = torch.cuda.Stream(device=0)
        stream.wait_stream(torch.cuda.current_stream(0))
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.stream(stream), torch.cuda.graph(graph, pool=storage.graph_pool.id, stream=stream):
            out.copy_(keep + fresh)
        record_export_graph(graph, storage, owners=(keep, fresh, out))
        graph.replay()
        torch.cuda.synchronize(0)
        assert torch.equal(out, keep + 1.0)
        graph.reset()
        assert storage.error is None
