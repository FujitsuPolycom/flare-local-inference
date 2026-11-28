# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Upfront export disk-space preflight across single-host and multi-host topologies."""

from collections import namedtuple
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import threading
from types import MappingProxyType, SimpleNamespace

from google.protobuf import json_format
import pytest

from ignition import planning
from ignition.cli import parse_args, preparation, serve
from ignition.cli.config import Configuration
from ignition.declaration import Checkpoint, RankCosts, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, RecipeParameters, SpeculationParameters, VisionParameters, param
from ignition.preparation import runtime_core_pb2 as proto
from ignition.preparation.core_file import combine, write_sources
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.rebuild_manifest import from_plan
from ignition.registry import ResolvedModel
from tests.preparation.test_core_protection import development_profile, development_publisher

GIB = 1 << 30
MIB = 1 << 20
KIB = 1 << 10
DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])


@dataclass(frozen=True)
class _ReplicatedParameters(RecipeParameters):
    row_shard_attention: bool = param(
        False,
        flag="--row-shard-attention",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        help="replicate attention weights across tensor-parallel ranks",
    )
    replicated_bytes_per_rank: int = 0

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if self.row_shard_attention and context.world_size is not None and context.world_size > 1:
            return weights_bytes + self.replicated_bytes_per_rank
        return weights_bytes


def _fixture_recipe(
    *,
    stored_bytes=300 * GIB,
    device_bytes=300 * GIB,
    mapped_host_bytes=0,
    offloaded_host_bytes=0,
    draft_bytes=8 * GIB,
    expansion_bytes=0,
    scale_compressed_device_bytes=None,
    separable_vision=False,
    vision_bytes=0,
    replicated_bytes_per_rank=0,
):
    """TP1/TP2/TP4 fixture recipe with configurable target, draft, vision, offloaded, and replicated-weight budgets."""
    speculation = SpeculationParameters(draft_tokens=5, max_draft_tokens=7)
    vision = VisionParameters(separable_encoder=separable_vision) if separable_vision or vision_bytes else None
    checkpoint = Checkpoint(
        alias="fixture-300b",
        repository="org/Fixture-Model",
        revision="1bae0e1088993b9b82de08f59de5be5a34e42170",
        architecture="FixtureForCausalLM",
        stored_bytes=stored_bytes,
        device_bytes=device_bytes,
        mapped_host_bytes=mapped_host_bytes,
        offloaded_host_bytes=offloaded_host_bytes,
        draft_bytes=draft_bytes,
        expansion_bytes=expansion_bytes,
        scale_compressed_device_bytes=dict(scale_compressed_device_bytes or {}),
    )
    params = _ReplicatedParameters(
        max_concurrency=8,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=speculation,
        vision=vision,
        replicated_bytes_per_rank=replicated_bytes_per_rank,
    )
    rank_cost = RankCosts(3 * MIB, 128 * 1024, 8 * GIB, vision_bytes=vision_bytes)
    return Recipe(
        name="fixture_model",
        served_model_name="Fixture-Model",
        checkpoints=(checkpoint,),
        context=262144,
        page_tokens=128,
        parameters=params,
        ranks=MappingProxyType({size: rank_cost for size in (1, 2, 4)}),
        plain_ranks=MappingProxyType({size: rank_cost for size in (1, 2, 4)}),
        prepare=lambda *args, **kwargs: pytest.fail("GPU preparation must not start when disk preflight fails"),
        usage=lambda prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
    )


def _write_companion_blob(blobs_dir: Path, payload: bytes) -> str:
    """Write a canonical 4,096-byte-aligned `flare.payload` companion blob and return its SHA-256 hex digest."""
    digest = hashlib.sha256(payload).hexdigest()
    header = json.dumps({
        "__metadata__": {"format": "flare-payload"},
        "flare.payload": {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]},
    }).encode()
    padded_len = ((len(header) + 8 + 4095) // 4096) * 4096 - 8
    header = header.ljust(padded_len, b" ")
    blobs_dir.mkdir(parents=True, exist_ok=True)
    (blobs_dir / f"{digest}.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + payload)
    return digest


def _gpu(index, free_gib=115, capability=(12, 1)):
    return planning.Gpu(
        index,
        "NVIDIA GB10",
        f"GPU-{index:04d}",
        128 * GIB,
        free_gib * GIB,
        capability,
    )


def _mock_filesystems(monkeypatch, mapping):
    """Map resolved path prefixes to synthetic `(st_dev, free_bytes)` tuples."""
    entries = sorted(
        ((os.path.realpath(os.fspath(prefix)), dev, free) for prefix, (dev, free) in mapping.items()),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    real_stat = os.stat

    def lookup(target):
        if isinstance(target, int):
            return None
        normalized = os.path.abspath(os.fspath(target))
        for prefix, dev, free in entries:
            if normalized == prefix or normalized.startswith(prefix + os.sep):
                return dev, free
        return None

    def fake_stat(target, *args, **kwargs):
        base = real_stat(target, *args, **kwargs)
        matched = lookup(target)
        if matched is not None:
            dev, _ = matched
            attrs = {name: getattr(base, name) for name in dir(base) if name.startswith("st_")}
            attrs["st_dev"] = dev
            return SimpleNamespace(**attrs)
        return base

    def fake_disk_usage(target):
        matched = lookup(target)
        if matched is None:
            raise AssertionError(f"unmocked disk_usage target: {target}")
        _, free = matched
        return DiskUsage(total=max(free, 1000 * GIB), used=0, free=free)

    monkeypatch.setattr(os, "stat", fake_stat)
    monkeypatch.setattr(planning.shutil, "disk_usage", fake_disk_usage)


def _publish_signed_fixture_core(
    work_dir: Path,
    cache_dir: Path,
    *,
    signer,
    model_id: str,
    plan: planning.Plan,
    local_directory: Path | None = None,
    layer_bytes_per_rank: int = 16 * KIB,
    misc_bytes_per_rank: int = 4 * KIB,
    engram_bytes: int = 0,
    seed: int = 1,
):
    """Publish a real signed payload core into `cache_dir` using unmocked `flare_heliopause`."""
    manifest_dict = from_plan(
        SimpleNamespace(directory=local_directory, checkpoint=plan.checkpoint, recipe=plan.recipe),
        plan,
    )
    rank_paths = []
    capability = list(plan.gpus[0].capability)
    for rank_idx in range(plan.world_size):
        rdir = work_dir / f"src-seed{seed}-r{rank_idx}"
        rdir.mkdir(parents=True, exist_ok=True)
        layer_data = bytes([((seed * 17 + rank_idx * 3 + 1) % 251)]) * layer_bytes_per_rank
        misc_data = bytes([((seed * 29 + rank_idx * 7 + 2) % 251)]) * misc_bytes_per_rank
        storage_data = layer_data + misc_data
        cubin_data = b"cubin-bytes"
        graph_data = b"graph-bytes"

        index = proto.ModelIndex(version=4)
        bundle = index.ranks.add()
        bundle.architecture[:] = capability
        bundle.context.SetInParent()
        bundle.allocations.add(
            name="device-0",
            nbytes=len(storage_data),
            alignment=256,
            address=0x1000,
            file="weights",
            data_spans=[proto.Span(nbytes=len(storage_data))],
        )
        bundle.modules.add(name="kernel", file="cubin")
        bundle.functions.add(module="kernel", symbol="decode")
        bundle.graphs.add(name="decode", resource="graph", node_count=1, functions=[0])

        rw = bundle.rebuild_weights
        rw.version = 1
        t0 = rw.tensors.add(
            name="weights.layers[0].w",
            dtype="uint8",
            element_bytes=1,
            shape=[layer_bytes_per_rank],
            stride=[1],
            layout_type="Tensor",
        )
        t0.storage.allocation = "device-0"
        t0.storage.offset = 0
        t1 = rw.tensors.add(
            name="draft.head.w",
            dtype="uint8",
            element_bytes=1,
            shape=[misc_bytes_per_rank],
            stride=[1],
            layout_type="Tensor",
        )
        t1.storage.allocation = "device-0"
        t1.storage.offset = layer_bytes_per_rank

        if rank_idx == 0:
            index.contract.model_id = model_id
            index.frontend.SetInParent()
            index.sampling_defaults.SetInParent()
            json_format.ParseDict(manifest_dict, index.preparation)

        weights_file = rdir / "weights"
        cubin_file = rdir / "cubin"
        graph_file = rdir / "graph"
        weights_file.write_bytes(storage_data)
        cubin_file.write_bytes(cubin_data)
        graph_file.write_bytes(graph_data)

        cubin_off = ((len(storage_data) + 4095) // 4096) * 4096
        graph_off = cubin_off + 4096
        bundle.resources["weights"].CopyFrom(proto.Span(offset=0, nbytes=len(storage_data)))
        bundle.resources["cubin"].CopyFrom(proto.Span(offset=cubin_off, nbytes=len(cubin_data)))
        bundle.resources["graph"].CopyFrom(proto.Span(offset=graph_off, nbytes=len(graph_data)))
        payload = [
            (0, weights_file, 0, len(storage_data)),
            (cubin_off, cubin_file, 0, len(cubin_data)),
            (graph_off, graph_file, 0, len(graph_data)),
        ]

        if rank_idx == 0 and engram_bytes > 0:
            assert engram_bytes % 80 == 0
            rows = engram_bytes // 80
            scale_bytes = rows * 10
            engram_off = graph_off + 4096
            scale_off = engram_off + ((engram_bytes + 4095) // 4096) * 4096
            engram_w_file = rdir / "engram-w"
            engram_s_file = rdir / "engram-s"
            engram_w_file.write_bytes(b"\x5a" * engram_bytes)
            engram_s_file.write_bytes(b"\x01" * scale_bytes)
            payload.append((engram_off, engram_w_file, 0, engram_bytes))
            payload.append((scale_off, engram_s_file, 0, scale_bytes))
            index.engram.pad_token_id = 1
            index.engram.compressed_vocabulary = 100
            table = index.engram.tables.add(
                layer=1,
                rows=rows,
                embedding_width=160,
                scale_block=16,
                encoding=proto.EngramTable.NVFP4_E4M3_GLOBAL,
                global_scale=1.0,
                weight_buffer="weights",
                scale_buffer="scales",
                hash_buffer="hashes",
                request_buffer="requests",
                ready_event="ready",
            )
            table.hash.method = proto.EngramHash.EOS_XOR_MODULO
            table.weights.CopyFrom(proto.Span(offset=engram_off, nbytes=engram_bytes))
            table.scales.CopyFrom(proto.Span(offset=scale_off, nbytes=scale_bytes))

        weight_payload = {
            "groups": [
                {
                    "name": "layer-000",
                    "storage": "stable",
                    "nbytes": layer_bytes_per_rank,
                    "spans": [{
                        "allocation": "device-0",
                        "destination_offset": 0,
                        "source_offset": 0,
                        "nbytes": layer_bytes_per_rank,
                    }],
                },
                {
                    "name": "misc",
                    "storage": "stable",
                    "nbytes": misc_bytes_per_rank,
                    "spans": [{
                        "allocation": "device-0",
                        "destination_offset": layer_bytes_per_rank,
                        "source_offset": layer_bytes_per_rank,
                        "nbytes": misc_bytes_per_rank,
                    }],
                },
            ],
            "initial_state": {"name": "initial-state", "storage": "state", "nbytes": 0, "spans": []},
            "views": [
                {"name": "weights.layers[0].w", "group": "layer-000", "storage": "stable"},
                {"name": "draft.head.w", "group": "misc", "storage": "stable"},
            ],
        }
        rank_json = rdir / "rank.json"
        write_sources(rank_json, index, payload, hardware="gb10", weight_payload=weight_payload)
        rank_paths.append(rank_json)

    with export_options(cache_dir):
        return combine(None, rank_paths, [], publisher=signer, cache_only=True)


def test_single_host_enospc_fails_on_exact_weight_bound_and_warns_on_heuristic_headroom(tmp_path, monkeypatch):
    recipe = _fixture_recipe()
    gpus = tuple(_gpu(i) for i in range(4))
    tp4_plan = planning.plan(recipe, recipe.checkpoints[0], gpus, selected=(0, 1, 2, 3))
    assert tp4_plan.weights_bytes == 75 * GIB

    cache_dir = tmp_path / "cores"
    _mock_filesystems(monkeypatch, {tmp_path: (101, 119 * GIB)})
    with pytest.raises(UsageError) as caught:
        planning.check_export_disk_space(
            tp4_plan,
            recipe.checkpoints[0].repository,
            core_cache=cache_dir,
            host_name="spark-0",
        )
    message = str(caught.value)
    assert "rank 0 (spark-0)" in message
    assert str(cache_dir) in message
    assert "119.0 GiB available" in message
    assert "300.0 GiB" in message
    assert "--reuse-weights" in message and "--no-weights" in message

    _mock_filesystems(monkeypatch, {tmp_path: (101, 302 * GIB)})
    with pytest.warns(UserWarning, match="308.0 GiB"):
        advisories = planning.check_export_disk_space(
            tp4_plan,
            recipe.checkpoints[0].repository,
            core_cache=cache_dir,
            host_name="spark-0",
        )
    assert len(advisories) == 1

    _mock_filesystems(monkeypatch, {tmp_path: (101, 3 * GIB)})
    with pytest.warns(UserWarning, match="8.0 GiB"):
        advisories = planning.check_export_disk_space(
            tp4_plan,
            recipe.checkpoints[0].repository,
            core_cache=cache_dir,
            no_weights=True,
            host_name="spark-0",
        )
    assert len(advisories) == 1
    with pytest.warns(UserWarning, match="8.0 GiB"):
        planning.check_export_disk_space(
            tp4_plan,
            recipe.checkpoints[0].repository,
            core_cache=cache_dir,
            reuse_weights=True,
            host_name="spark-0",
        )

    _mock_filesystems(monkeypatch, {tmp_path: (101, 0)})
    with pytest.raises(UsageError, match="0.0 GiB available"):
        planning.check_export_disk_space(
            tp4_plan,
            recipe.checkpoints[0].repository,
            core_cache=cache_dir,
            no_weights=True,
            host_name="spark-0",
        )


def test_same_filesystem_vs_split_filesystem_and_engram_staging_accounting(tmp_path, monkeypatch):
    recipe = _fixture_recipe()
    gpus = tuple(_gpu(i) for i in range(4))
    tp4_plan = planning.plan(recipe, recipe.checkpoints[0], gpus, selected=(0, 1, 2, 3))

    cache_dir = tmp_path / "nvme_cache" / "cores"
    stage_dir = tmp_path / "fast_scratch" / "staging"
    (tmp_path / "nvme_cache").mkdir()
    (tmp_path / "fast_scratch").mkdir()

    _mock_filesystems(monkeypatch, {
        tmp_path / "nvme_cache": (201, 306 * GIB),
        tmp_path / "fast_scratch": (202, 6 * GIB),
    })
    assert planning.check_export_disk_space(
        tp4_plan,
        recipe.checkpoints[0].repository,
        core_cache=cache_dir,
        export_staging=stage_dir,
        host_name="spark-0",
    ) == ()

    _mock_filesystems(monkeypatch, {
        tmp_path / "nvme_cache": (201, 306 * GIB),
        tmp_path / "fast_scratch": (201, 306 * GIB),
    })
    with pytest.warns(UserWarning, match="shared filesystem") as caught_warn:
        advisories = planning.check_export_disk_space(
            tp4_plan,
            recipe.checkpoints[0].repository,
            core_cache=cache_dir,
            export_staging=stage_dir,
            host_name="spark-0",
        )
    assert len(advisories) == 1
    assert str(stage_dir) in advisories[0]
    assert "308.0 GiB" in advisories[0]
    assert caught_warn

    _mock_filesystems(monkeypatch, {
        tmp_path / "nvme_cache": (201, 500 * GIB),
        tmp_path / "fast_scratch": (202, 512 * MIB),
    })
    with pytest.warns(UserWarning, match="4.0 GiB"):
        advisories = planning.check_export_disk_space(
            tp4_plan,
            recipe.checkpoints[0].repository,
            core_cache=cache_dir,
            export_staging=stage_dir,
            host_name="spark-0",
        )
    assert len(advisories) == 1 and str(stage_dir) in advisories[0]

    # Split export_staging with 188.8 GiB declared uncached offloaded-table staging rejects 50 GiB staging,
    # even when uncategorized `planned_payloads` matches a valid companion blob on disk.
    engram_bytes = int(188.8 * GIB)
    engram_recipe = _fixture_recipe(
        stored_bytes=300 * GIB + engram_bytes,
        device_bytes=300 * GIB,
        offloaded_host_bytes=engram_bytes,
    )
    engram_plan = planning.plan(engram_recipe, engram_recipe.checkpoints[0], gpus, selected=(0, 1, 2, 3))
    planned_digest = _write_companion_blob(cache_dir / "blobs", b"\x3c" * 2048)
    assert planning._verified_planned_blob_bytes(cache_dir, ((planned_digest, 2048),)) == 2048
    _mock_filesystems(monkeypatch, {
        tmp_path / "nvme_cache": (201, 600 * GIB),
        tmp_path / "fast_scratch": (202, 50 * GIB),
    })
    with pytest.raises(UsageError) as engram_stage_err:
        planning.check_export_disk_space(
            engram_plan,
            engram_recipe.checkpoints[0].repository,
            core_cache=cache_dir,
            export_staging=stage_dir,
            planned_payloads=((planned_digest, 2048),),
            host_name="spark-0",
        )
    assert str(stage_dir) in str(engram_stage_err.value)
    assert "188.8 GiB" in str(engram_stage_err.value)
    assert "offloaded weight staging" in str(engram_stage_err.value)


def test_undeclared_stored_excess_does_not_charge_phantom_host_staging(tmp_path, monkeypatch):
    # A checkpoint whose `stored_bytes` exceeds `device_bytes` with `mapped_host_bytes == 0`
    # and `offloaded_host_bytes == 0` (including when `scale_compressed_device_bytes` is smaller
    # than `device_bytes`) declares zero offloaded host weight staging.
    excess_recipe = _fixture_recipe(
        stored_bytes=367 * GIB,
        device_bytes=342 * GIB,
        mapped_host_bytes=0,
        offloaded_host_bytes=0,
        scale_compressed_device_bytes={"csf": 321 * GIB},
    )
    gpus = tuple(_gpu(i, free_gib=120) for i in range(4))
    tp4_plan = planning.plan(excess_recipe, excess_recipe.checkpoints[0], gpus, selected=(0, 1, 2, 3))

    cache_dir = tmp_path / "nvme_cache" / "cores"
    stage_dir = tmp_path / "fast_scratch" / "staging"
    (tmp_path / "nvme_cache").mkdir()
    (tmp_path / "fast_scratch").mkdir()

    # 1. Split export_staging with 20 GiB free (< 25 GiB stored-vs-device delta, > 4 GiB rank staging)
    # succeeds without hard-failing or warning on phantom offloaded staging.
    _mock_filesystems(monkeypatch, {
        tmp_path / "nvme_cache": (211, 500 * GIB),
        tmp_path / "fast_scratch": (212, 20 * GIB),
    })
    assert planning.check_export_disk_space(
        tp4_plan,
        excess_recipe.checkpoints[0].repository,
        core_cache=cache_dir,
        export_staging=stage_dir,
        host_name="spark-0",
    ) == ()

    # 2. Cached re-export with all 342 GiB device weights verified in `core_cache` and 10 GiB free
    # passes the hard floor instead of charging the 25 GiB stored-vs-device delta.
    monkeypatch.setattr(
        planning,
        "_verified_manifest_reusable_summary",
        lambda *_a, **_kw: (342 * GIB, 0, {}),
    )
    _mock_filesystems(monkeypatch, {tmp_path / "nvme_cache": (211, 10 * GIB)})
    assert planning.check_export_disk_space(
        tp4_plan,
        excess_recipe.checkpoints[0].repository,
        core_cache=cache_dir,
        profiles=[{"name": "local-development"}],
        host_name="spark-0",
    ) == ()


def test_probe_filesystem_resolves_dangling_symlinks_to_target_mount(tmp_path, monkeypatch):
    root_mount = tmp_path / "root_disk" / "home" / "user" / ".cache" / "flare"
    nvme_mount = tmp_path / "mnt" / "nvme"
    root_mount.mkdir(parents=True)
    nvme_mount.mkdir(parents=True)

    # `~/.cache/flare/cores -> /mnt/nvme/cores/nested` where `cores/nested` does not exist yet!
    dangling_link = root_mount / "cores"
    try:
        os.symlink(nvme_mount / "cores" / "nested", dangling_link)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable in this environment: {exc}")

    _mock_filesystems(monkeypatch, {
        tmp_path / "root_disk": (1, 12 * GIB),
        nvme_mount: (2, 850 * GIB),
    })
    probed = planning.probe_filesystem(dangling_link)
    assert probed.device == 2
    assert probed.free_bytes == 850 * GIB
    assert probed.path == dangling_link


def test_tp_replicated_dedup_and_language_model_only_avoid_false_positive_rejections(tmp_path, monkeypatch):
    # 1. TP4 with +10 GiB per-rank replicated attention (`4 * 85 GiB = 340 GiB` VRAM across ranks,
    # while unique content-addressed weight bytes in `core_cache/blobs` remain 300 GiB):
    # 305 GiB free passes hard floor and emits a headroom warning rather than falsely failing.
    rep_recipe = _fixture_recipe(replicated_bytes_per_rank=10 * GIB)
    gpus = tuple(_gpu(i, free_gib=120) for i in range(4))
    rep_params = replace(rep_recipe.parameters, row_shard_attention=True)
    rep_plan = planning.plan(rep_recipe, rep_recipe.checkpoints[0], gpus, selected=(0, 1, 2, 3), parameters=rep_params)
    assert rep_plan.weights_bytes == 85 * GIB

    cache_dir = tmp_path / "cores"
    _mock_filesystems(monkeypatch, {tmp_path: (501, 305 * GIB)})
    with pytest.warns(UserWarning, match="348.0 GiB"):
        advisories = planning.check_export_disk_space(
            rep_plan,
            rep_recipe.checkpoints[0].repository,
            core_cache=cache_dir,
            host_name="spark-0",
        )
    assert len(advisories) == 1

    # 2. `--language-model-only` with a cached checkpoint containing 40 GiB of `visual.*` tensors:
    # safetensors header inspection deducts the omitted 40 GiB vision encoder so 268 GiB free passes
    # the 260 GiB language-model floor while still rejecting 250 GiB free.
    vlm_recipe = _fixture_recipe(stored_bytes=300 * GIB, device_bytes=300 * GIB, separable_vision=True)
    lmo_params = replace(vlm_recipe.parameters, vision=replace(vlm_recipe.parameters.vision, language_model_only=True))
    lmo_plan = planning.plan(vlm_recipe, vlm_recipe.checkpoints[0], gpus, selected=(0, 1, 2, 3), parameters=lmo_params)

    snap_dir = tmp_path / "vlm_snapshot"
    snap_dir.mkdir()
    vision_header = json.dumps({
        "visual.patch_embed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 40 * GIB]},
        "model.layers.0.weight": {"dtype": "U8", "shape": [1], "data_offsets": [40 * GIB, 300 * GIB]},
    }).encode()
    (snap_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(vision_header)) + vision_header)

    _mock_filesystems(monkeypatch, {tmp_path: (501, 268 * GIB)})
    assert planning.check_export_disk_space(
        lmo_plan,
        vlm_recipe.checkpoints[0].repository,
        snapshot=snap_dir,
        core_cache=cache_dir,
        host_name="spark-0",
    ) == ()

    _mock_filesystems(monkeypatch, {tmp_path: (501, 250 * GIB)})
    with pytest.raises(UsageError, match="260.0 GiB"):
        planning.check_export_disk_space(
            lmo_plan,
            vlm_recipe.checkpoints[0].repository,
            snapshot=snap_dir,
            core_cache=cache_dir,
            host_name="spark-0",
        )

    # Without an inspectable snapshot, a `vision_bytes == 0` recipe leaves `exact_floor = False`
    # and emits a headroom warning rather than a hard failure.
    _mock_filesystems(monkeypatch, {tmp_path: (501, 250 * GIB)})
    with pytest.warns(UserWarning, match="308.0 GiB"):
        advisories = planning.check_export_disk_space(
            lmo_plan,
            vlm_recipe.checkpoints[0].repository,
            snapshot=None,
            core_cache=cache_dir,
            host_name="spark-0",
        )
    assert len(advisories) == 1


def test_language_model_only_with_separate_vision_bytes_does_not_double_deduct(tmp_path, monkeypatch):
    # Recipes with `RankCosts.vision_bytes > 0` already exclude the vision encoder from
    # `Checkpoint.device_bytes` and add it through `RankCosts.with_image_slots`.
    # Case 1: external `draft_bytes` makes `stored_bytes < device_bytes` (21 GiB < 24 GiB), while
    # the snapshot still holds a 1 GiB `model.visual.*` tower. Under `--language-model-only`, the
    # hard weight floor remains 24.0 GiB without subtracting the vision tower again.
    gpus = (_gpu(0, free_gib=115),)
    cache_dir = tmp_path / "cores"
    separate_vision_recipe = _fixture_recipe(
        stored_bytes=21 * GIB,
        device_bytes=24 * GIB,
        draft_bytes=4 * GIB,
        separable_vision=True,
        vision_bytes=1 * GIB,
    )
    lmo_params = replace(
        separate_vision_recipe.parameters,
        vision=replace(separate_vision_recipe.parameters.vision, language_model_only=True),
    )
    lmo_plan = planning.plan(
        separate_vision_recipe,
        separate_vision_recipe.checkpoints[0],
        gpus,
        selected=(0,),
        parameters=lmo_params,
    )
    assert lmo_plan.weights_bytes == 24 * GIB

    snap_dir = tmp_path / "separate_vision_snapshot"
    snap_dir.mkdir()
    vision_header = json.dumps({
        "model.visual.patch_embed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 1 * GIB]},
        "model.language_model.layers.0.weight": {"dtype": "U8", "shape": [1], "data_offsets": [1 * GIB, 21 * GIB]},
    }).encode()
    (snap_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(vision_header)) + vision_header)

    # 23.5 GiB is below the 24.0 GiB language-model weight floor.
    _mock_filesystems(monkeypatch, {tmp_path: (502, int(23.5 * GIB))})
    with pytest.raises(UsageError, match="24.0 GiB"):
        planning.check_export_disk_space(
            lmo_plan,
            separate_vision_recipe.checkpoints[0].repository,
            snapshot=snap_dir,
            core_cache=cache_dir,
            host_name="spark-0",
        )

    # 24.5 GiB satisfies the 24.0 GiB floor and warns against the un-deducted 26.0 GiB recommended
    # total (24.0 GiB weights + 2.0 GiB executable and staging headroom).
    _mock_filesystems(monkeypatch, {tmp_path: (502, int(24.5 * GIB))})
    with pytest.warns(UserWarning, match="26.0 GiB"):
        advisories = planning.check_export_disk_space(
            lmo_plan,
            separate_vision_recipe.checkpoints[0].repository,
            snapshot=snap_dir,
            core_cache=cache_dir,
            host_name="spark-0",
        )
    assert len(advisories) == 1

    # Case 2: `vision_bytes > 0` with `stored_bytes >= device_bytes` and `snapshot=None` keeps
    # the exact 20.0 GiB floor without subtracting `RankCosts.vision_bytes`.
    no_draft_separate_vision = _fixture_recipe(
        stored_bytes=21 * GIB,
        device_bytes=20 * GIB,
        draft_bytes=0,
        separable_vision=True,
        vision_bytes=1 * GIB,
    )
    no_draft_params = replace(
        no_draft_separate_vision.parameters,
        vision=replace(no_draft_separate_vision.parameters.vision, language_model_only=True),
    )
    no_draft_plan = planning.plan(
        no_draft_separate_vision,
        no_draft_separate_vision.checkpoints[0],
        gpus,
        selected=(0,),
        parameters=no_draft_params,
    )
    assert no_draft_plan.weights_bytes == 20 * GIB

    _mock_filesystems(monkeypatch, {tmp_path: (502, int(19.5 * GIB))})
    with pytest.raises(UsageError, match="20.0 GiB"):
        planning.check_export_disk_space(
            no_draft_plan,
            no_draft_separate_vision.checkpoints[0].repository,
            snapshot=None,
            core_cache=cache_dir,
            host_name="spark-0",
        )


def test_unmocked_rust_manifest_verification_non_default_tp_no_mtp_and_local_checkpoint(tmp_path, monkeypatch):
    import flare_heliopause

    assert flare_heliopause.__file__ is not None
    signer = development_publisher()
    profiles = [development_profile(signer)]

    # Use small realistic byte sizes so real PyO3 + Rust `combine` and `export_verified_reusable_weight_summary`
    # execute end-to-end against real signed envelopes and real `blobs/` files with zero monkeypatching.
    layer_per_rank = 64 * KIB
    draft_per_rank = 16 * KIB
    device_total = 4 * (layer_per_rank + draft_per_rank)
    draft_total = 4 * draft_per_rank
    engram_w = 32_000
    engram_total = engram_w + (engram_w // 80) * 10
    recipe = _fixture_recipe(
        stored_bytes=device_total + engram_total,
        device_bytes=device_total,
        offloaded_host_bytes=engram_total,
        draft_bytes=draft_total,
    )
    model_id = recipe.checkpoints[0].repository
    gpus = tuple(_gpu(i) for i in range(4))
    tp4_plan = planning.plan(recipe, recipe.checkpoints[0], gpus, selected=(0, 1, 2, 3))
    tp1_plan = planning.plan(recipe, recipe.checkpoints[0], gpus[:1], selected=(0,))

    cache_dir = tmp_path / "cores"
    work_dir = tmp_path / "work"

    # 1. Publish TP4 core (with Engram), then publish TP1 core so `refs/<model_key>` points to TP1.
    _publish_signed_fixture_core(
        work_dir,
        cache_dir,
        signer=signer,
        model_id=model_id,
        plan=tp4_plan,
        layer_bytes_per_rank=layer_per_rank,
        misc_bytes_per_rank=draft_per_rank,
        engram_bytes=engram_w,
        seed=1,
    )
    _publish_signed_fixture_core(
        work_dir,
        cache_dir,
        signer=signer,
        model_id=model_id,
        plan=tp1_plan,
        layer_bytes_per_rank=layer_per_rank,
        misc_bytes_per_rank=draft_per_rank,
        engram_bytes=0,
        seed=2,
    )
    ref_files = list((cache_dir / "refs").iterdir())
    assert len(ref_files) == 1
    ref_text = ref_files[0].read_text().strip()
    assert "tp1" in ref_text

    # Unmocked PyO3 call scans non-default TP4 entry and credits 4 * 80 KiB + 32,000 + 4,000 = 363,680 bytes.
    total_reusable, engram_reusable, rank_payloads = planning._verified_manifest_reusable_summary(
        cache_dir,
        model_id,
        tp4_plan,
        profiles,
    )
    assert total_reusable == device_total + engram_total
    assert engram_reusable == engram_total
    assert set(rank_payloads) == {0, 1, 2, 3}

    # With 16 KiB free on disk (< 363,680 bytes gross weights, >= 0 net weights), TP4 re-export passes hard bound.
    _mock_filesystems(monkeypatch, {tmp_path: (601, 16 * KIB)})
    with pytest.warns(UserWarning):
        planning.check_export_disk_space(
            tp4_plan,
            model_id,
            core_cache=cache_dir,
            profiles=profiles,
            host_name="spark-0",
        )

    # 2. `--no-mtp` against the cached target+draft core credits only pure `layer-000` payloads
    # (256 KiB) and Engram, excluding `misc`/draft payloads. With 288 KiB of target weights
    # (256 KiB in `layer-000` plus 32 KiB in `misc`), 32 KiB remains uncached.
    no_mtp_params = tp4_plan.parameters.without_speculation()
    no_mtp_recipe = _fixture_recipe(
        stored_bytes=device_total + engram_total,
        device_bytes=device_total,
        offloaded_host_bytes=engram_total,
        draft_bytes=32 * KIB,
    )
    no_mtp_plan = planning.plan(
        no_mtp_recipe,
        no_mtp_recipe.checkpoints[0],
        gpus,
        selected=(0, 1, 2, 3),
        parameters=no_mtp_params,
    )
    no_mtp_reusable = planning._verified_manifest_reusable_weight_bytes(
        cache_dir,
        model_id,
        no_mtp_plan,
        profiles,
    )
    assert no_mtp_reusable == 4 * layer_per_rank + engram_total
    # Remaining uncached target `misc` is 32 KiB: 16 KiB free MUST fail with UsageError!
    _mock_filesystems(monkeypatch, {tmp_path: (601, 16 * KIB)})
    with pytest.raises(UsageError):
        planning.check_export_disk_space(
            no_mtp_plan,
            model_id,
            core_cache=cache_dir,
            profiles=profiles,
            host_name="spark-0",
        )

    # 3. Mismatched checkpoint revision receives 0 credit and fails hard.
    other_rev = replace(recipe.checkpoints[0], revision="f" * 40)
    other_plan = planning.plan(recipe, other_rev, gpus, selected=(0, 1, 2, 3))
    with pytest.raises(UsageError):
        planning.check_export_disk_space(
            other_plan,
            model_id,
            core_cache=cache_dir,
            profiles=profiles,
            host_name="spark-0",
        )

    # 4. Local-checkpoint directory provenance (`directory != None`, `local_checkpoint=True`, `checkpoint_revision=""`)
    # matches cleanly through unmocked Python -> Rust verification!
    local_dir = tmp_path / "local-ckpt"
    local_dir.mkdir()
    local_ckpt = replace(recipe.checkpoints[0], repository=str(local_dir), revision="deadbeef" * 5)
    local_plan = planning.plan(recipe, local_ckpt, gpus[:1], selected=(0,))
    _publish_signed_fixture_core(
        work_dir,
        cache_dir,
        signer=signer,
        model_id=local_dir.name,
        plan=local_plan,
        local_directory=local_dir,
        layer_bytes_per_rank=layer_per_rank,
        misc_bytes_per_rank=draft_per_rank,
        engram_bytes=0,
        seed=3,
    )
    assert (
        planning._verified_manifest_reusable_weight_bytes(
            cache_dir,
            local_dir.name,
            local_plan,
            profiles,
            local_directory=local_dir,
        )
        == layer_per_rank + draft_per_rank
    )

    # 5. Malformed inputs to the Rust extension raise ValueError loudly (never swallowed by bare except!).
    manifest_json = json.dumps(from_plan(
        SimpleNamespace(directory=None, checkpoint=tp4_plan.checkpoint, recipe=tp4_plan.recipe),
        tp4_plan,
    ))
    with pytest.raises(ValueError):
        flare_heliopause.export_verified_reusable_weight_bytes(
            str(cache_dir), model_id, 4, [12, 1], "{bad-json", json.dumps(profiles)
        )
    with pytest.raises(ValueError, match="architecture"):
        flare_heliopause.export_verified_reusable_weight_bytes(
            str(cache_dir), model_id, 4, [], manifest_json, json.dumps(profiles)
        )
    with pytest.raises(ValueError):
        flare_heliopause.export_verified_reusable_weight_bytes(
            str(cache_dir), model_id, 4, [12, 1], manifest_json, json.dumps(profiles), 4
        )
    with pytest.raises(ValueError):
        flare_heliopause.export_verified_reusable_weight_bytes(
            str(cache_dir), "", 4, [12, 1], manifest_json, json.dumps(profiles)
        )


def test_unmocked_rust_verification_rejects_untrusted_publisher_and_corrupt_or_missing_blobs(tmp_path, monkeypatch):
    import flare_heliopause

    assert flare_heliopause.__file__ is not None
    trusted_signer = development_publisher()
    trusted_profiles = [development_profile(trusted_signer)]
    untrusted_signer = development_publisher()
    untrusted_profiles = [development_profile(untrusted_signer)]

    layer_bytes = 64 * KIB
    misc_bytes = 16 * KIB
    device_total = layer_bytes + misc_bytes
    recipe = _fixture_recipe(
        stored_bytes=device_total,
        device_bytes=device_total,
        draft_bytes=misc_bytes,
    )
    model_id = recipe.checkpoints[0].repository
    gpus = (_gpu(0),)
    tp1_plan = planning.plan(recipe, recipe.checkpoints[0], gpus, selected=(0,))

    cache_dir = tmp_path / "cores"
    work_dir = tmp_path / "work"
    _publish_signed_fixture_core(
        work_dir,
        cache_dir,
        signer=trusted_signer,
        model_id=model_id,
        plan=tp1_plan,
        layer_bytes_per_rank=layer_bytes,
        misc_bytes_per_rank=misc_bytes,
        seed=5,
    )

    total_trusted, _, rank_payloads = planning._verified_manifest_reusable_summary(
        cache_dir,
        model_id,
        tp1_plan,
        trusted_profiles,
    )
    assert total_trusted == device_total
    payload_by_size = {nbytes: digest for digest, nbytes in rank_payloads[0]}
    assert set(payload_by_size) == {layer_bytes, misc_bytes}

    # 1. Verifying with an untrusted publisher profile yields 0 reusable bytes and fails tight disk.
    untrusted_total, _, untrusted_payloads = planning._verified_manifest_reusable_summary(
        cache_dir,
        model_id,
        tp1_plan,
        untrusted_profiles,
    )
    assert untrusted_total == 0
    assert untrusted_payloads == {}
    _mock_filesystems(monkeypatch, {tmp_path: (602, 16 * KIB)})
    with pytest.raises(UsageError):
        planning.check_export_disk_space(
            tp1_plan,
            model_id,
            core_cache=cache_dir,
            profiles=untrusted_profiles,
            host_name="spark-0",
        )

    # 2. Truncating the layer companion blob drops its 64 KiB credit cleanly without crashing,
    # leaving only the intact 16 KiB `misc` blob credited (so 16 KiB free fails the 64 KiB net floor).
    layer_blob = cache_dir / "blobs" / f"{payload_by_size[layer_bytes]}.safetensors"
    os.chmod(layer_blob, 0o644)
    layer_raw = layer_blob.read_bytes()
    layer_blob.write_bytes(layer_raw[:-1])
    after_truncate = planning._verified_manifest_reusable_weight_bytes(
        cache_dir,
        model_id,
        tp1_plan,
        trusted_profiles,
    )
    assert after_truncate == misc_bytes
    with pytest.raises(UsageError):
        planning.check_export_disk_space(
            tp1_plan,
            model_id,
            core_cache=cache_dir,
            profiles=trusted_profiles,
            host_name="spark-0",
        )

    # 3. Removing the remaining `misc` companion blob drops reusable credit to 0 cleanly.
    misc_blob = cache_dir / "blobs" / f"{payload_by_size[misc_bytes]}.safetensors"
    misc_blob.unlink()
    assert (
        planning._verified_manifest_reusable_weight_bytes(
            cache_dir,
            model_id,
            tp1_plan,
            trusted_profiles,
        )
        == 0
    )


def test_cli_prepare_post_fetch_and_multihost_cached_reexport_with_peer_reuse(tmp_path, monkeypatch):
    from ignition.preparation import host_ranks

    signer = development_publisher()
    profile = development_profile(signer)

    layer_per_rank = 64 * KIB
    misc_per_rank = 16 * KIB
    device_total = 2 * (layer_per_rank + misc_per_rank)
    recipe = _fixture_recipe(
        stored_bytes=device_total,
        device_bytes=device_total,
        draft_bytes=2 * misc_per_rank,
    )
    model = ResolvedModel(recipe, recipe.checkpoints[0])
    cfg_path = tmp_path / "config.toml"
    cache_dir = tmp_path / "cores"
    hub_dir = tmp_path / "hub"
    cfg_path.write_text(
        f'[paths]\ncore_cache = "{cache_dir.as_posix()}"\nhub_cache = "{hub_dir.as_posix()}"\n'
    )
    configuration = Configuration.load(cfg_path)
    host = preparation.Host((_gpu(0), _gpu(1)), None)

    import ignition.cli.publishing as publishing_mod

    monkeypatch.setattr(serve.Configuration, "load", lambda _path: configuration)
    monkeypatch.setattr(serve, "_publisher", lambda *_a, **_kw: signer)
    monkeypatch.setattr(publishing_mod, "_public_profiles", lambda *_a, **_kw: [profile])
    monkeypatch.setattr(serve, "resolve_model", lambda _cfg, _arg: model)
    monkeypatch.setattr(serve.Host, "discover", lambda: host)

    # 1. Uncached single-host `_prepare`: if shared hub+core filesystem has 200 KiB free (enough for 160 KiB
    # download alone OR 160 KiB export alone, NOT 320 KiB combined!), pre-fetch check aborts BEFORE `fetch` runs!
    fetched = []
    monkeypatch.setattr(ResolvedModel, "cached", lambda self, _hub: False)
    monkeypatch.setattr(serve, "fetch", lambda *_a, **_kw: fetched.append(True))
    monkeypatch.setattr(ResolvedModel, "verify", lambda self, _hub: None)
    _mock_filesystems(monkeypatch, {tmp_path: (701, 200 * KIB)})
    local_args = parse_args(
        ["export", "fixture-300b", "--config", str(cfg_path), "--gpus", "0,1"],
        recipes=(recipe,),
    )
    with pytest.raises(UsageError):
        serve._prepare(local_args)
    assert fetched == []

    # And if disk shrinks during `fetch` so post-fetch space is below `net_weights`, post-fetch check aborts
    # before `prepare_recipe` starts!
    free_state = {"bytes": 400 * KIB}
    _mock_filesystems(monkeypatch, {tmp_path: (701, 400 * KIB)})
    orig_usage = planning.shutil.disk_usage
    monkeypatch.setattr(
        planning.shutil,
        "disk_usage",
        lambda target: DiskUsage(1000 * GIB, 0, free_state["bytes"]) if orig_usage(target) else None,
    )

    def shrinking_fetch(*_a, **_kw):
        fetched.append(True)
        free_state["bytes"] = 40 * KIB

    monkeypatch.setattr(serve, "fetch", shrinking_fetch)
    with pytest.raises(UsageError, match="0.0 GiB available"):
        serve._prepare(local_args)
    assert fetched == [True]

    # 2. Multi-host `_export_hosts`: pre-rendezvous check MUST NOT hard-fail a cached TP2 re-export when Rank 0
    # only has 32 KiB free (< 160 KiB gross weights), AND peer Rank 1 receives verified reuse credit via
    # `HostRendezvous.query_export_reuse` + `_peer_export_reuse_reply` over a real socketpair!
    monkeypatch.setattr(ResolvedModel, "cached", lambda self, _hub: True)
    tp2_plan = planning.plan(recipe, recipe.checkpoints[0], (_gpu(0), _gpu(1)), selected=(0, 1))
    _publish_signed_fixture_core(
        tmp_path / "mh-work",
        cache_dir,
        signer=signer,
        model_id=model.model_id,
        plan=tp2_plan,
        layer_bytes_per_rank=layer_per_rank,
        misc_bytes_per_rank=misc_per_rank,
        seed=9,
    )
    # Seed Peer 1's `blobs/` cache from Rank 0's blobs (as a prior `ignition join` leaves on Peer 1!).
    peer1_cache = tmp_path / "peer1_cores"
    (peer1_cache / "blobs").mkdir(parents=True)
    for blob_file in (cache_dir / "blobs").glob("*.safetensors"):
        (peer1_cache / "blobs" / blob_file.name).write_bytes(blob_file.read_bytes())

    free_state["bytes"] = 32 * KIB  # Tight disk on both Rank 0 and Peer 1 (< 80 KiB per-rank weights!)
    ctrl_root, ctrl_peer = socket.socketpair()

    def peer_responder():
        cmd = host_ranks.receive_object(ctrl_peer)
        assert cmd[0] == "query-export-reuse"
        reply = host_ranks._peer_export_reuse_reply(peer1_cache, 1, cmd[1])
        assert reply["verified_reusable_bytes"] == layer_per_rank + misc_per_rank
        host_ranks.send_object(ctrl_peer, reply)

    responder = threading.Thread(target=peer_responder)
    responder.start()

    prepared_reached = []

    class LiveReuseRendezvous:
        def __init__(self, address, world, *, identity, topology, **kwargs):
            self.world = world
            self.topology = topology
            peer_topo = {
                "host": "spark-1",
                "boot_id": "boot-1",
                "gpu": {
                    "name": "NVIDIA GB10",
                    "uuid": "GPU-PEER-1",
                    "total_bytes": 128 * GIB,
                    "free_bytes": 115 * GIB,
                    "capability": [12, 1],
                },
                "rdma": [],
                "storage": {
                    "core_cache": {"path": str(peer1_cache), "device": 701, "free_bytes": 32 * KIB},
                    "export_staging": {"path": str(peer1_cache), "device": 701, "free_bytes": 32 * KIB},
                },
            }
            self.peers = {1: SimpleNamespace(control=ctrl_root, executor=None, topology=peer_topo)}

        @property
        def topologies(self):
            return (self.topology, self.peers[1].topology)

        def accept(self, *, report=None):
            return self.topologies

        query_export_reuse = host_ranks.HostRendezvous.query_export_reuse

        def abort(self):
            ctrl_root.close()

    class StopAfterPreflight(RuntimeError):
        pass

    monkeypatch.setattr(host_ranks, "HostRendezvous", LiveReuseRendezvous)
    monkeypatch.setattr(host_ranks, "source_identity", lambda: "src-id")
    monkeypatch.setattr(
        host_ranks,
        "local_topology",
        lambda gpu, *, storage=None: {
            "host": "spark-0",
            "boot_id": "boot-0",
            "gpu": {
                "name": gpu.name,
                "uuid": gpu.uuid,
                "total_bytes": gpu.total_bytes,
                "free_bytes": gpu.free_bytes,
                "capability": list(gpu.capability),
            },
            "rdma": [],
            "storage": storage,
        },
    )
    monkeypatch.setattr(
        serve.environment,
        "apply",
        lambda *_a, **_kw: (prepared_reached.append(True), (_ for _ in ()).throw(StopAfterPreflight("passed preflight"))),
    )
    mh_args = parse_args(
        ["export", "fixture-300b", "--config", str(cfg_path), "--ranks", "2", "--rendezvous", "10.0.0.1:29630"],
        recipes=(recipe,),
    )
    try:
        with pytest.warns(UserWarning):
            with pytest.raises(StopAfterPreflight):
                serve._export_hosts(mh_args)
        assert prepared_reached == [True]
    finally:
        responder.join(timeout=2.0)
        ctrl_root.close()
        ctrl_peer.close()

    # 3. Peer companion blob verification in `_peer_export_reuse_reply` rejects 1-byte truncated
    # companions and non-safetensors garbage rather than trusting `st_size >= declared_nbytes`.
    _, _, rank_payloads = planning._verified_manifest_reusable_summary(
        cache_dir,
        model.model_id,
        tp2_plan,
        [profile],
    )
    peer1_pairs = list(rank_payloads[1])
    peer_query = {"planned_payloads": peer1_pairs}
    assert host_ranks._peer_export_reuse_reply(peer1_cache, 1, peer_query) == {
        "verified_reusable_bytes": layer_per_rank + misc_per_rank,
    }
    by_size = {nbytes: digest for digest, nbytes in peer1_pairs}
    layer_blob = peer1_cache / "blobs" / f"{by_size[layer_per_rank]}.safetensors"
    os.chmod(layer_blob, 0o644)
    layer_raw = layer_blob.read_bytes()
    layer_blob.write_bytes(layer_raw[:-1])
    assert host_ranks._peer_export_reuse_reply(peer1_cache, 1, peer_query) == {
        "verified_reusable_bytes": misc_per_rank,
    }
    misc_blob = peer1_cache / "blobs" / f"{by_size[misc_per_rank]}.safetensors"
    os.chmod(misc_blob, 0o644)
    misc_blob.write_bytes(b"\x00" * (4096 + misc_per_rank))
    assert host_ranks._peer_export_reuse_reply(peer1_cache, 1, peer_query) == {
        "verified_reusable_bytes": 0,
    }
