# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Physical memory attribution conserves bytes across aliases and virtual capacities."""

from io import StringIO
import os
from types import SimpleNamespace

import pytest
from rich.console import Console

from ignition.preparation.memory_inventory import Claim, attribute, collect_inventory, owner_claims, print_inventory


def test_aliases_partition_backing_without_inflating_or_losing_holes():
    rows = attribute([(100, 200), (180, 250), (400, 500)], [
        Claim(100, 200, "weights", "weights", priority=30),
        Claim(150, 250, "scratch", "pool", priority=80),
        Claim(150, 190, "", "vision.qkv", "vision.py:5", tensor=True),
        Claim(150, 210, "", "decode.hidden", "decode.py:7", tensor=True),
        Claim(220, 250, "slack", "padding", priority=100),
        Claim(400, 1 << 40, "cache", "paged KV", priority=110),
    ])
    assert sum(row['nbytes'] for row in rows) == 250
    assert {kind: sum(row['nbytes'] for row in rows if row['category'] == kind)
            for kind in ('weights', 'scratch', 'slack', 'cache')} == {
                'weights': 50, 'scratch': 70, 'slack': 30, 'cache': 100}
    assert next(row for row in rows if row['owner'] == 'vision.qkv')['nbytes'] == 40
    assert next(row for row in rows if row['owner'] == 'decode.hidden')['nbytes'] == 20


def test_unknown_bytes_and_known_owners_are_distinct():
    rows = attribute([(0, 30)], [Claim(10, 20, '', 'features.arena', 'vision.py:1', tensor=True)])
    assert rows == [dict(category='Other owned tensors', owner='features.arena', source='vision.py:1', nbytes=10),
                    dict(category='Unknown storage', owner='unattributed', source='', nbytes=20)]


def test_compiler_fake_tensors_do_not_claim_physical_addresses():
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        virtual = torch.empty(1024, device='cuda:0')
    prepared = SimpleNamespace(device=0, resources=(virtual,), buffers={})
    assert owner_claims(prepared) == []


def test_shared_owner_graph_does_not_queue_duplicate_paths():
    import tracemalloc
    import torch

    shared = SimpleNamespace(value=torch.empty(1))
    parents = [[shared] * 1000 for _ in range(1000)]
    prepared = SimpleNamespace(device=0, resources=(parents,), buffers={})
    tracemalloc.start()
    try:
        assert owner_claims(prepared) == []
        assert tracemalloc.get_traced_memory()[1] < 8 << 20
    finally:
        tracemalloc.stop()


def test_compiled_forward_traverses_runtime_owner_without_compiler_metadata():
    from ignition.preparation.aot import BoundForward
    from ignition.preparation.scratch import ScratchArena

    class CompilerMetadata:
        @property
        def __dict__(self):
            raise AssertionError("compiler metadata must not be traversed for storage ownership")

    arena = ScratchArena("cpu")
    arena.reserve(4096)
    forward = BoundForward(CompilerMetadata(), SimpleNamespace(workspace=arena), True,
                           pending=CompilerMetadata())
    claims = owner_claims(SimpleNamespace(device=0, resources=(forward,), buffers={}))
    claim, = claims
    assert claim.end - claim.start == 4096
    assert claim.category == "Operator scratch"
    assert ".owner" in claim.owner and ".workspace" in claim.owner


@pytest.mark.skipif(os.environ.get('FLARE_RUN_CUDA_TESTS') != '1', reason='requires an assigned CUDA device')
def test_repeated_strided_views_have_one_owner_and_preserve_holes():
    import torch

    backing = torch.empty((4096, 32), device='cuda:0')
    views = [backing[:, :16] for _ in range(200)]
    prepared = SimpleNamespace(device=0, resources=tuple(views), buffers={})
    claims = owner_claims(prepared)
    assert len(claims) == 4096
    assert {claim.owner for claim in claims} == {'resources[0]'}
    start = backing.data_ptr()
    rows = attribute([(start, start + backing.nbytes)], claims)
    assert sum(row['nbytes'] for row in rows if row['owner'] == 'resources[0]') == backing.nbytes // 2
    assert sum(row['nbytes'] for row in rows if row['category'] == 'Unknown storage') == backing.nbytes // 2


@pytest.mark.skipif(os.environ.get('FLARE_RUN_CUDA_TESTS') != '1', reason='requires an assigned CUDA device')
def test_overlapping_views_bound_claims_and_preserve_first_owner():
    import torch

    backing = torch.empty((4096, 32), device='cuda:0')
    first, second = backing[:, :16], backing[1024:3072, 8:24]
    views = [first, second, *(backing[:rows] for rows in range(128, 4097, 128))]
    prepared = SimpleNamespace(device=0, resources=tuple(views), buffers={})
    claims = owner_claims(prepared)
    ordered = sorted((claim.start, claim.end) for claim in claims)
    assert all(end <= start for (_, end), (start, _) in zip(ordered, ordered[1:]))
    assert len(claims) <= 3 * backing.shape[0]
    rows = attribute([(backing.data_ptr(), backing.data_ptr() + backing.nbytes)], claims)
    sizes = {row['owner']: row['nbytes'] for row in rows}
    assert sizes['resources[0]'] == first.nbytes
    assert sizes['resources[1]'] == 2048 * 8 * backing.element_size()
    assert sum(sizes.values()) == backing.nbytes
    assert not any(row['category'] == 'Unknown storage' for row in rows)


def _patch_inventory_runtime(
    monkeypatch,
    *,
    mappings,
    total_bytes,
    free_bytes,
    integrated=False,
    allocated=0,
    reserved=0,
):
    import sys
    import torch

    fake_heliopause = SimpleNamespace(
        memory_inventory=lambda: dict(
            device=0, total_bytes=total_bytes, free_bytes=free_bytes, mappings=mappings
        )
    )
    monkeypatch.setitem(sys.modules, 'flare_heliopause', fake_heliopause)
    monkeypatch.setattr(
        torch.cuda, 'get_device_properties', lambda device: SimpleNamespace(is_integrated=integrated)
    )
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (free_bytes, total_bytes))

    def snapshot(*, include_traces=False):
        assert include_traces is False
        return []

    monkeypatch.setattr(torch.cuda, 'memory_snapshot', snapshot)
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda device: allocated)
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda device: reserved)


@pytest.mark.parametrize('integrated', [False, True])
def test_inventory_separates_physical_cache_host_peers_and_core_alignment(monkeypatch, integrated):
    from ignition.preparation import host_memory, memory_inventory
    from ignition.preparation.runtime_core import Allocation

    _patch_inventory_runtime(
        monkeypatch,
        mappings=[(100, 300)],
        total_bytes=10000,
        free_bytes=8000,
        integrated=integrated,
        allocated=300,
        reserved=300,
    )
    monkeypatch.setattr(host_memory, 'os', SimpleNamespace(name='posix'))
    monkeypatch.setattr(host_memory, 'available_bytes', lambda: 9000)
    monkeypatch.setattr(memory_inventory, 'owner_claims', lambda prepared: [
        Claim(100, 200, '', 'layer.weight', 'weights.py:7', tensor=True)])
    prepared = SimpleNamespace(export_zero_ranges=[(200, 200)], buffers={}, graphs={'decode': None})
    storage = SimpleNamespace(rank=0, device=0, numeric_storage=SimpleNamespace(ranges=lambda: [(100, 200)]),
        graph_pool=SimpleNamespace(id=(1, 1)), dynamic_regions=[SimpleNamespace(
            address=1000, nbytes=200, extent=1 << 40, name='KV')],
        peer_storage=SimpleNamespace(owned={300: 100}, imported_mappings={9000: [(9000, 500)]}),
        host_regions=[SimpleNamespace(extent=4000, closed=False)])
    core = SimpleNamespace(allocations=[Allocation('fixed', 100, 300),
        Allocation('external', 500, 100), Allocation('cache', 1000, 1 << 40, sizing={'capacity': 'KV'}),
        Allocation('peer', 9000, 500, memory='peer'), Allocation('host', 10000, 4000, memory='mapped_host')],
        module_globals=[(700, 10, 'kernel.constant')],
        export_counts={'kernels': 1, 'modules': 1, 'cubin_bytes': 3})
    report = collect_inventory(prepared, storage, core, external=[(520, 20)])
    assert report['fixed_core_bytes'] == 400
    assert report['cache_backing_bytes'] == 200
    assert report['core_padding_bytes'] == 80
    assert report['tracked_physical_bytes'] == 530
    assert report['total_bytes'] == 10000
    assert report['free_bytes'] == (9000 if integrated else 8000)
    assert report['device_used_bytes'] == (1000 if integrated else 2000)
    assert report['device_unattributed_bytes'] == (470 if integrated else 1470)
    assert report['shared_system_memory'] == integrated
    assert sum(row['nbytes'] for row in report['entries']) == 330
    assert sum(row['nbytes'] for row in report['preparation_entries']) == 200
    assert report['mapped_host_bytes'] == 4000
    assert report['imported_peer_bytes'] == 500
    output = StringIO()
    print_inventory([report], console=Console(file=output, width=250))
    text = output.getvalue()
    assert 'layer.weight' in text and 'weights.py:7' in text
    assert 'Weights / numeric constants' in text and 'Preparation cache backing' in text
    assert 'other processes' in text
    assert 'not resident VRAM' in text
    if integrated:
        assert 'shared system memory: 1,000 B used, 8.79 KiB available' in text
        assert 'Shared system usage minus tracked GPU storage: 470 B' in text
        assert 'includes host allocations and other processes' in text
        assert 'not process VRAM usage' in text
    else:
        assert 'Rank 0 / CUDA 0: 1.95 KiB used, 7.81 KiB free' in text
        assert 'Device usage minus tracked physical storage: 1.44 KiB' in text
        assert 'shared system memory' not in text


@pytest.mark.skipif(os.environ.get('FLARE_RUN_CUDA_TESTS') != '1', reason='requires an assigned CUDA device')
def test_cuda_inventory_tracks_shared_scratch_and_bounded_cache():
    import subprocess
    import sys

    assert os.environ.get('CUDA_VISIBLE_DEVICES')
    subprocess.run([sys.executable, '-c', '''
from dataclasses import dataclass
from types import SimpleNamespace
import torch
import flare_heliopause
from ignition.preparation.memory_inventory import collect_inventory, owner_claims
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.runtime_core import Allocation
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor

# A dataclass retained through a closure exercises owners outside Ignition modules.
@dataclass
class Forward:
    hidden: torch.Tensor

torch.cuda.set_device(0)
with CoreStorage() as storage:
    weight = torch.ones(1024, device='cuda')
    record_numeric_tensor(weight)
    backing = torch.zeros(1024, device='cuda:0')
    prefill = Forward(backing)
    decode = Forward(backing[:8])
    def forward(owner=prefill):
        return owner.hidden
    arena = ScratchArena('cuda:0')
    arena.reserve(512)
    cache = storage.device_allocate('KV', (1 << 20, 256), torch.uint8,
                                    group='kv_pages', maximum=1 << 20, units=4)
    region, = storage.dynamic_regions
    prepared = SimpleNamespace(resources=(weight, forward, decode, arena),
        buffers={'cache': cache}, device=0, export_zero_ranges=(), graphs={'prefill': None, 'decode': None})
    allocations = [Allocation(str(i), a.address, a.nbytes) for i, a in enumerate(storage.mappings.values())]
    allocations.append(Allocation('KV', region.address, region.extent, sizing={'capacity': 'kv_pages'}))
    core = SimpleNamespace(allocations=allocations, module_globals=[],
        export_counts={'kernels': 0, 'modules': 0, 'cubin_bytes': 0})
    report = collect_inventory(prepared, storage, core)
    def size(category, field='entries'):
        return sum(row['nbytes'] for row in report[field] if row['category'] == category)
    assert size('Weights / numeric constants') == weight.nbytes
    assert size('Other owned tensors') == backing.nbytes == 4096
    assert size('Operator scratch') == arena.nbytes == 512
    assert size('Preparation cache backing', 'preparation_entries') == region.nbytes < region.extent
    assert report['tracked_physical_bytes'] == sum(size for _, size in flare_heliopause.memory_inventory()['mappings']) + region.nbytes
    claims = owner_claims(prepared)
    assert any('defaults[0]<Forward>.hidden' in claim.owner for claim in claims)
    assert any('scratch.py:' in claim.source for claim in claims)
    assert prefill.hidden.data_ptr() == decode.hidden.data_ptr()
'''], check=True, timeout=60)


def test_collect_inventory_accounts_for_named_device_regions(monkeypatch):
    from ignition.preparation.runtime_core import Allocation

    region_addr = 0x10_0000_0000
    region_bytes = 2 << 20
    live_region = SimpleNamespace(
        name="roce_dmabuf", address=region_addr, nbytes=region_bytes, extent=region_bytes, closed=False
    )
    closed_region = SimpleNamespace(
        name="roce_closed", address=region_addr + region_bytes, nbytes=region_bytes, extent=region_bytes, closed=True
    )
    storage = SimpleNamespace(
        rank=0,
        device=0,
        numeric_storage=SimpleNamespace(ranges=lambda: ()),
        graph_pool=SimpleNamespace(id=(0, 1)),
        dynamic_regions=[],
        named_device_regions=[live_region, closed_region],
        persistent_regions=[],
        host_regions=[],
        peer_storage=None,
    )
    prepared = SimpleNamespace(
        device=0,
        resources=(),
        buffers={},
        export_zero_ranges=(),
        graphs={"decode": None},
    )
    core = SimpleNamespace(
        allocations=[Allocation("roce_dmabuf", region_addr, region_bytes, memory="device")],
        module_globals=[],
        export_counts={"kernels": 0, "modules": 0, "cubin_bytes": 0},
    )
    _patch_inventory_runtime(
        monkeypatch,
        mappings=[],
        total_bytes=32 << 30,
        free_bytes=(32 << 30) - region_bytes,
    )

    report = collect_inventory(prepared, storage, core)
    assert report["tracked_physical_bytes"] == region_bytes
    assert report["core_padding_bytes"] == 0
    assert report["device_unattributed_bytes"] == 0
    assert any(
        row["category"] == "Named device storage"
        and row["owner"] == "roce_dmabuf"
        and row["nbytes"] == region_bytes
        for row in report["entries"]
    )
