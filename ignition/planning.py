# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Derive a serving plan from a recipe's cost model and the host's free GPU memory.

Weights, graphs, scratch and execution rows have dedicated storage. KV pages
take the remaining supply after headroom and the configured reserve. Immutable
prefix snapshots borrow KV backing while retained; an idle snapshot slot costs
no physical memory. Active requests need at least 8,192 tokens each.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import shutil
import socket
import struct
from types import SimpleNamespace
import warnings

from ignition.declaration import Checkpoint, Recipe
from ignition.errors import CapacityError, UsageError
from ignition.parameters import ParameterContext, RecipeParameters, SpeculationParameters
from ignition.preparation.selection import BenchmarkSelection
from ignition.preparation.tuning_replicas import TuningReplica

# Free memory kept after the final KV allocation during preparation. Headroom
# covers the transient working memory of compiled warm-up and graph capture,
# measured at 0.83 GiB for one Qwen rank with 4096-token prefill chunks. Part of
# it holds chunk activations, so chunk tokens past 4096 add HEADROOM_CHUNK_TOKEN_BYTES
# each (8192-token chunks need about 1.3 GiB on GB300). Helios sizes its caches
# after graph upload with a separate driver margin. Graphs, scratch, and the CUDA
# context are planned separately.
HEADROOM_BYTES = 1 << 30
HEADROOM_CHUNK_TOKENS = 4096
HEADROOM_CHUNK_TOKEN_BYTES = 128 << 10
MINIMUM_REQUEST_TOKENS = 8192
# Each exchange can retain prompt and terminal checkpoints; snapshot slots have
# virtual capacity for about four recent exchanges per concurrent request.
CACHE_STATES_PER_REQUEST = 8
SUPPORTED_CAPABILITIES = ((8, 7), (10, 3), (11, 0), (12, 0), (12, 1))
SUPPORTED_ARCHITECTURES = "SM87, SM103, SM110, SM120, or SM121"
_GIB = 1 << 30
EXPORT_EXECUTION_FLOOR_BYTES = 256 << 20
EXPORT_EXECUTION_CAP_BYTES = 1 << 30
_SEPARABLE_MODALITY_PREFIXES = (
    "visual.",
    "model.visual.",
    "vision_tower.",
    "model.vision_tower.",
    "vision_model.",
    "model.vision_model.",
    "vision_encoder.",
    "model.vision_encoder.",
    "vision_embed_tokens.",
    "model.vision_embed_tokens.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
    "mm_projector.",
    "model.mm_projector.",
    "image_newline",
    "model.image_newline",
    "audio_tower.",
    "model.audio_tower.",
    "audio_projector.",
    "model.audio_projector.",
    "embed_audio.",
    "model.embed_audio.",
)


@dataclass(frozen=True)
class FilesystemSpace:
    path: Path | str
    device: int
    free_bytes: int


def probe_filesystem(path: Path | str) -> FilesystemSpace:
    """Resolve `path` (including dangling symlinks) to its deepest existing target ancestor and query free bytes."""
    display = Path(path).expanduser()
    raw = display if display.is_absolute() else Path.cwd() / display
    current = Path(os.path.realpath(raw))
    while not current.exists():
        parent = Path(os.path.realpath(current.parent))
        if parent == current:
            break
        current = parent
    resolved = Path(os.path.realpath(current))
    try:
        device = os.stat(resolved).st_dev
        free_bytes = shutil.disk_usage(resolved).free
    except OSError as error:
        raise UsageError(f"cannot inspect filesystem availability for {display}: {error}") from error
    return FilesystemSpace(
        path=display,
        device=device,
        free_bytes=free_bytes,
    )


def probe_export_storage(core_cache: Path | str | None,
                         export_staging: Path | str | None = None) -> dict | None:
    """Capture serializable filesystem availability for `core_cache` and `export_staging`."""
    if core_cache is None and export_staging is None:
        return None
    cache_space = None if core_cache is None else probe_filesystem(core_cache)
    effective_staging = export_staging if export_staging is not None else core_cache
    stage_space = None if effective_staging is None else probe_filesystem(effective_staging)
    return {
        "core_cache": None if cache_space is None else {
            "path": str(cache_space.path),
            "device": cache_space.device,
            "free_bytes": cache_space.free_bytes,
        },
        "export_staging": None if stage_space is None else {
            "path": str(stage_space.path),
            "device": stage_space.device,
            "free_bytes": stage_space.free_bytes,
        },
    }


def _space_from_dict(entry: dict | None) -> FilesystemSpace | None:
    if entry is None:
        return None
    return FilesystemSpace(
        path=str(entry["path"]),
        device=int(entry["device"]),
        free_bytes=int(entry["free_bytes"]),
    )


def _verified_planned_blob_bytes(
    core_cache: Path | str | None,
    planned_payloads: Iterable[tuple[str, int]] | None,
) -> int:
    """Sum verified companion payload bytes in `core_cache/blobs` for exact `(sha256_hex, nbytes)` pairs."""
    if core_cache is None or planned_payloads is None:
        return 0
    cache_root = Path(core_cache).expanduser()
    blobs_dir = cache_root / "blobs"
    try:
        if not blobs_dir.is_dir():
            return 0
    except OSError:
        return 0
    seen_ids: set[str] = set()
    candidates: list[tuple[str, int]] = []
    for raw_id, declared_nbytes in planned_payloads:
        digest = str(raw_id).strip().lower()
        if (
            declared_nbytes <= 0
            or len(digest) != 64
            or any(ch not in "0123456789abcdef" for ch in digest)
            or digest in seen_ids
        ):
            continue
        seen_ids.add(digest)
        candidates.append((digest, int(declared_nbytes)))
    if not candidates:
        return 0

    import flare_heliopause

    return int(flare_heliopause.export_verified_planned_blob_bytes(str(cache_root), candidates))


def _effective_local_directory(plan: "Plan", local_directory: Path | str | None) -> Path | None:
    if local_directory is not None:
        return Path(local_directory)
    repo_path = Path(plan.checkpoint.repository)
    return repo_path if repo_path.is_absolute() else None


def _verified_manifest_reusable_summary(
    core_cache: Path | str | None,
    model_id: str,
    plan: "Plan | None",
    profiles: list[dict] | tuple[dict, ...] | None,
    *,
    local_directory: Path | str | None = None,
    rank: int | None = None,
) -> tuple[int, int, dict[int, tuple[tuple[str, int], ...]]]:
    """Query verified reusable stable weight bytes matching `plan`'s provenance and weight parameters."""
    if core_cache is None or not model_id or plan is None or not profiles:
        return 0, 0, {}
    directory = _effective_local_directory(plan, local_directory)
    if directory is None and not plan.checkpoint.revision:
        return 0, 0, {}

    import flare_heliopause
    from ignition.preparation.rebuild_manifest import from_plan

    model_ref = SimpleNamespace(directory=directory, checkpoint=plan.checkpoint, recipe=plan.recipe)
    manifest = from_plan(model_ref, plan)
    architecture = list(plan.gpus[0].capability) if plan.gpus else []
    raw = json.loads(
        flare_heliopause.export_verified_reusable_weight_summary(
            str(Path(core_cache).expanduser()),
            model_id,
            plan.world_size,
            architecture,
            json.dumps(manifest),
            json.dumps(list(profiles)),
            rank,
        )
    )
    rank_payloads = {
        int(rank_key): tuple((str(digest), int(nbytes)) for digest, nbytes in entries)
        for rank_key, entries in raw.get("rank_payloads", {}).items()
    }
    return int(raw.get("total_bytes", 0)), int(raw.get("engram_bytes", 0)), rank_payloads


def _verified_manifest_reusable_weight_bytes(
    core_cache: Path | str | None,
    model_id: str,
    plan: "Plan | None",
    profiles: list[dict] | tuple[dict, ...] | None,
    *,
    local_directory: Path | str | None = None,
    rank: int | None = None,
) -> int:
    total, _, _ = _verified_manifest_reusable_summary(
        core_cache,
        model_id,
        plan,
        profiles,
        local_directory=local_directory,
        rank=rank,
    )
    return total


def _is_separable_modality_tensor(name: str) -> bool:
    return name.startswith(_SEPARABLE_MODALITY_PREFIXES)


def _inspect_snapshot_modality_bytes(snapshot: Path | str | None) -> int | None:
    """Sum byte extents of separable vision/audio tensors in `snapshot`'s safetensors headers, or None if unavailable."""
    if snapshot is None:
        return None
    root = Path(snapshot)
    try:
        if not root.is_dir():
            return None
        index_path = root / "model.safetensors.index.json"
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text()).get("weight_map", {})
            shards = sorted({
                shard for tensor_name, shard in weight_map.items()
                if _is_separable_modality_tensor(tensor_name)
            })
        elif (root / "model.safetensors").is_file():
            shards = ["model.safetensors"]
        else:
            return None
        omitted = 0
        for shard in shards:
            shard_path = root / shard
            with shard_path.open("rb") as handle:
                prefix = handle.read(8)
                if len(prefix) != 8:
                    return None
                header_len = struct.unpack("<Q", prefix)[0]
                if header_len <= 0 or header_len > (128 << 20):
                    return None
                header = json.loads(handle.read(header_len))
            for tensor_name, meta in header.items():
                if tensor_name == "__metadata__" or not _is_separable_modality_tensor(tensor_name):
                    continue
                offsets = meta.get("data_offsets")
                if isinstance(offsets, list) and len(offsets) == 2:
                    omitted += max(0, int(offsets[1]) - int(offsets[0]))
        return omitted
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _checkpoint_host_weight_bytes(checkpoint: Checkpoint | None) -> int:
    """Return declared offloaded non-device checkpoint table bytes published on rank zero."""
    if checkpoint is None:
        return 0
    return max(0, checkpoint.mapped_host_bytes) + max(0, checkpoint.offloaded_host_bytes)


def _hard_device_weight_floor(
    plan: "Plan | None",
    *,
    ranks_on_host: int,
    effective_world: int,
    weights_per_rank: int,
    explicit_weights: bool,
    omitted_modality_bytes: int | None,
) -> tuple[int, bool]:
    """Compute `(hard_weight_bytes, exact_floor)` accounting for TP content dedup, VRAM-only expansion, and `--language-model-only`."""
    if explicit_weights or plan is None:
        return ranks_on_host * weights_per_rank, True

    checkpoint_no_expansion = (
        plan.checkpoint if plan.checkpoint.expansion_bytes == 0
        else replace(plan.checkpoint, expansion_bytes=0)
    )
    per_rank_stored = plan.recipe.weights_bytes(checkpoint_no_expansion, effective_world, plan.parameters)
    unreplicated_total = plan.parameters.adjust_weights_bytes(
        plan.recipe.base_weights_bytes(checkpoint_no_expansion, 1, plan.speculation),
        replace(plan.parameter_context, checkpoint=checkpoint_no_expansion, world_size=1),
    )

    exact_floor = True
    if plan.language_model_only:
        base_costs = plan.recipe.costs(effective_world, plan.speculation, plan.checkpoint)
        # Recipes with `RankCosts.vision_bytes > 0` already exclude the vision encoder from
        # `Checkpoint.device_bytes` and charge it through `RankCosts.with_image_slots`; only
        # recipes with `vision_bytes == 0` include separable modality weights in `device_bytes`.
        if base_costs.vision_bytes == 0:
            if omitted_modality_bytes is not None:
                per_rank_stored = max(0, per_rank_stored - (omitted_modality_bytes // effective_world))
                unreplicated_total = max(0, unreplicated_total - omitted_modality_bytes)
            else:
                exact_floor = False

    host_floor = ranks_on_host * per_rank_stored
    if ranks_on_host >= effective_world:
        host_floor = min(host_floor, max(0, unreplicated_total))
    return max(0, host_floor), exact_floor


def _export_execution_bytes_per_rank(graph_bytes: int) -> int:
    return min(EXPORT_EXECUTION_CAP_BYTES, max(EXPORT_EXECUTION_FLOOR_BYTES, graph_bytes // 4))


def _check_rank_export_disk(
    *,
    rank: int,
    host_name: str,
    ranks_on_host: int,
    weights_per_rank: int,
    hard_device_weights: int,
    exact_weight_floor: bool,
    exec_per_rank: int,
    cache_space: FilesystemSpace | None,
    stage_space: FilesystemSpace | None,
    skip_weights: bool,
    host_weight_bytes: int = 0,
    verified_reusable_bytes: int = 0,
    verified_reusable_host_bytes: int = 0,
) -> list[str]:
    if cache_space is None and stage_space is None:
        return []
    advisories: list[str] = []
    location = f"rank {rank} ({host_name})"
    reusable = max(0, verified_reusable_bytes)
    hard_gross_weights = 0 if skip_weights else hard_device_weights + host_weight_bytes
    recommended_gross_weights = 0 if skip_weights else ranks_on_host * weights_per_rank + host_weight_bytes
    net_hard_weights = max(0, hard_gross_weights - reusable)
    net_recommended_weights = max(0, recommended_gross_weights - reusable)
    net_host_weights = 0 if skip_weights else max(0, host_weight_bytes - max(0, verified_reusable_host_bytes))

    if cache_space is None:
        assert stage_space is not None
        if stage_space.free_bytes <= 0:
            raise UsageError(
                f"insufficient disk space for export on {location}: {stage_space.path} has "
                f"0.0 GiB available; free disk space or configure [paths] export_staging "
                f"on a filesystem with free space"
            )
        if not skip_weights and exact_weight_floor and stage_space.free_bytes < net_hard_weights:
            hint = (
                "pass --reuse-weights or --no-weights when compatible weights are already cached, "
                "or configure [paths] export_staging on a filesystem with more free space"
            )
            raise UsageError(
                f"insufficient disk space for export on {location}: {stage_space.path} has "
                f"{_gib(stage_space.free_bytes)} GiB available, needs at least {_gib(net_hard_weights)} GiB "
                f"for uncompressed weight payloads; {hint}"
            )
        recommended = net_recommended_weights + ranks_on_host * exec_per_rank
        if stage_space.free_bytes < recommended:
            advisories.append(
                f"export disk headroom warning on {location}: {stage_space.path} has "
                f"{_gib(stage_space.free_bytes)} GiB available below estimated {_gib(recommended)} GiB "
                f"(weights plus executable staging)"
            )
        return advisories

    effective_stage = cache_space if stage_space is None else stage_space
    cache_exec = ranks_on_host * exec_per_rank
    stage_exec = ranks_on_host * exec_per_rank

    if cache_space.free_bytes <= 0:
        raise UsageError(
            f"insufficient disk space for export on {location}: {cache_space.path} has "
            f"0.0 GiB available; free disk space or configure [paths] core_cache on a filesystem with free space"
        )
    if effective_stage.free_bytes <= 0:
        raise UsageError(
            f"insufficient disk space for export on {location}: {effective_stage.path} has "
            f"0.0 GiB available; free disk space or configure [paths] export_staging on a filesystem with free space"
        )

    if cache_space.device == effective_stage.device:
        path_label = (
            f"{cache_space.path}"
            if effective_stage.path == cache_space.path
            else f"{cache_space.path} (shared filesystem with {effective_stage.path})"
        )
        if not skip_weights and exact_weight_floor and cache_space.free_bytes < net_hard_weights:
            weight_scope = f"weights across {ranks_on_host} ranks" if ranks_on_host > 1 else "rank weights"
            hint = (
                "pass --reuse-weights or --no-weights when compatible weights are already cached, "
                "or configure [paths] core_cache on a filesystem with more free space"
            )
            raise UsageError(
                f"insufficient disk space for export on {location}: {path_label} has "
                f"{_gib(cache_space.free_bytes)} GiB available, needs at least {_gib(net_hard_weights)} GiB "
                f"for uncompressed {weight_scope}; {hint}"
            )
        recommended = net_recommended_weights + cache_exec + stage_exec
        if cache_space.free_bytes < recommended:
            advisories.append(
                f"export disk headroom warning on {location}: {path_label} has "
                f"{_gib(cache_space.free_bytes)} GiB available below estimated {_gib(recommended)} GiB "
                f"({_gib(net_recommended_weights)} GiB weights + {_gib(cache_exec + stage_exec)} GiB executables and staging)"
            )
        return advisories

    if not skip_weights and exact_weight_floor and cache_space.free_bytes < net_hard_weights:
        weight_scope = f"weights across {ranks_on_host} ranks" if ranks_on_host > 1 else "rank weights"
        hint = (
            "pass --reuse-weights or --no-weights when compatible weights are already cached, "
            "or configure [paths] core_cache on a filesystem with more free space"
        )
        raise UsageError(
            f"insufficient disk space for export on {location}: {cache_space.path} has "
            f"{_gib(cache_space.free_bytes)} GiB available, needs at least {_gib(net_hard_weights)} GiB "
            f"for uncompressed {weight_scope}; {hint}"
        )
    if not skip_weights and net_host_weights > 0 and effective_stage.free_bytes < net_host_weights:
        hint = (
            "pass --reuse-weights or --no-weights when compatible weights are already cached, "
            "or configure [paths] export_staging on a filesystem with more free space"
        )
        raise UsageError(
            f"insufficient disk space for export on {location}: {effective_stage.path} has "
            f"{_gib(effective_stage.free_bytes)} GiB available, needs at least {_gib(net_host_weights)} GiB "
            f"for offloaded weight staging; {hint}"
        )

    cache_recommended = net_recommended_weights + cache_exec
    if cache_space.free_bytes < cache_recommended:
        advisories.append(
            f"export disk headroom warning on {location}: {cache_space.path} has "
            f"{_gib(cache_space.free_bytes)} GiB available below estimated {_gib(cache_recommended)} GiB "
            f"({_gib(net_recommended_weights)} GiB weights + {_gib(cache_exec)} GiB executables)"
        )
    stage_recommended = net_host_weights + stage_exec
    if effective_stage.free_bytes < stage_recommended:
        stage_detail = (
            f"({_gib(net_host_weights)} GiB offloaded weight staging + {_gib(stage_exec)} GiB rank export staging)"
            if net_host_weights > 0
            else "for rank export staging"
        )
        advisories.append(
            f"export disk headroom warning on {location}: {effective_stage.path} has "
            f"{_gib(effective_stage.free_bytes)} GiB available below estimated {_gib(stage_recommended)} GiB "
            f"{stage_detail}"
        )
    return advisories


def check_export_disk_space(
    plan: "Plan | None" = None,
    model_id: str = "",
    *,
    checkpoint: Checkpoint | None = None,
    local_directory: Path | str | None = None,
    snapshot: Path | str | None = None,
    core_cache: Path | str | None,
    export_staging: Path | str | None = None,
    hub_cache: Path | str | None = None,
    download_bytes: int = 0,
    no_weights: bool = False,
    reuse_weights: bool = False,
    world_size: int | None = None,
    weights_bytes: int | None = None,
    graph_bytes: int | None = None,
    host_weight_bytes: int | None = None,
    host_name: str | None = None,
    topologies: tuple[dict, ...] | list[dict] | None = None,
    planned_payloads: Iterable[tuple[str, int]] | None = None,
    profiles: list[dict] | tuple[dict, ...] | None = None,
    emit_warnings: bool = True,
) -> tuple[str, ...]:
    """Reject exports below verified weight bounds and warn when heuristic executable or deduplication margins are tight."""
    effective_world = plan.world_size if world_size is None and plan is not None else world_size
    effective_weights = plan.weights_bytes if weights_bytes is None and plan is not None else weights_bytes
    effective_graphs = plan.graph_bytes if graph_bytes is None and plan is not None else graph_bytes
    if effective_world is None or effective_weights is None or effective_graphs is None:
        raise ValueError("check_export_disk_space requires a Plan or explicit world_size, weights_bytes, and graph_bytes")
    effective_checkpoint = plan.checkpoint if checkpoint is None and plan is not None else checkpoint
    omitted_modality = (
        _inspect_snapshot_modality_bytes(snapshot)
        if plan is not None and plan.language_model_only
        else None
    )
    if (
        omitted_modality is not None
        and weights_bytes is None
        and plan is not None
        and plan.language_model_only
    ):
        base_costs = plan.recipe.costs(effective_world, plan.speculation, plan.checkpoint)
        if base_costs.vision_bytes == 0:
            effective_weights = max(0, effective_weights - (omitted_modality // effective_world))
    effective_host_weights = (
        _checkpoint_host_weight_bytes(effective_checkpoint)
        if host_weight_bytes is None
        else host_weight_bytes
    )

    skip_weights = bool(no_weights or reuse_weights)
    exec_per_rank = _export_execution_bytes_per_rank(effective_graphs)
    root_host = (
        topologies[0]["host"]
        if topologies and isinstance(topologies[0], dict) and "host" in topologies[0]
        else (host_name or socket.gethostname())
    )
    if download_bytes > 0 and hub_cache is not None:
        hub_space = probe_filesystem(hub_cache)
        if hub_space.free_bytes < download_bytes:
            raise UsageError(
                f"insufficient disk space to download checkpoint on rank 0 ({root_host}): "
                f"{hub_space.path} has {_gib(hub_space.free_bytes)} GiB available, needs at least "
                f"{_gib(download_bytes)} GiB; free disk space or configure [paths] hub_cache on a "
                f"filesystem with more free space"
            )
    else:
        hub_space = None

    root_storage = (
        topologies[0].get("storage")
        if topologies and isinstance(topologies[0], dict) and "storage" in topologies[0]
        else probe_export_storage(core_cache, export_staging)
    )
    advisories: list[str] = []
    if root_storage is not None:
        cache_space = _space_from_dict(root_storage.get("core_cache"))
        stage_space = _space_from_dict(root_storage.get("export_staging"))
        if hub_space is not None and download_bytes > 0:
            if cache_space is not None and cache_space.device == hub_space.device:
                cache_space = replace(cache_space, free_bytes=max(0, cache_space.free_bytes - download_bytes))
            if stage_space is not None and stage_space.device == hub_space.device:
                stage_space = replace(stage_space, free_bytes=max(0, stage_space.free_bytes - download_bytes))

        verified_reusable = 0
        verified_reusable_host = 0
        if not skip_weights:
            planned_bytes = _verified_planned_blob_bytes(core_cache, planned_payloads)
            manifest_bytes, manifest_engram_bytes, _ = _verified_manifest_reusable_summary(
                core_cache,
                model_id,
                plan,
                profiles,
                local_directory=local_directory,
            )
            verified_reusable = max(planned_bytes, manifest_bytes)
            verified_reusable_host = min(effective_host_weights, manifest_engram_bytes)
        root_hard_weights, root_exact_floor = _hard_device_weight_floor(
            plan,
            ranks_on_host=effective_world,
            effective_world=effective_world,
            weights_per_rank=effective_weights,
            explicit_weights=weights_bytes is not None,
            omitted_modality_bytes=omitted_modality,
        )
        advisories.extend(
            _check_rank_export_disk(
                rank=0,
                host_name=root_host,
                ranks_on_host=effective_world,
                weights_per_rank=effective_weights,
                hard_device_weights=root_hard_weights,
                exact_weight_floor=root_exact_floor,
                exec_per_rank=exec_per_rank,
                cache_space=cache_space,
                stage_space=stage_space,
                skip_weights=skip_weights,
                host_weight_bytes=effective_host_weights,
                verified_reusable_bytes=verified_reusable,
                verified_reusable_host_bytes=verified_reusable_host,
            )
        )

    if topologies is not None:
        peer_hard_weights, peer_exact_floor = _hard_device_weight_floor(
            plan,
            ranks_on_host=1,
            effective_world=effective_world,
            weights_per_rank=effective_weights,
            explicit_weights=weights_bytes is not None,
            omitted_modality_bytes=omitted_modality,
        )
        for peer_rank, topology in enumerate(topologies[1:], start=1):
            if not isinstance(topology, dict):
                continue
            peer_storage = topology.get("storage")
            if peer_storage is None:
                continue
            peer_host = topology.get("host", f"rank-{peer_rank}")
            peer_reusable = 0 if skip_weights else int(topology.get("verified_reusable_bytes", 0))
            advisories.extend(
                _check_rank_export_disk(
                    rank=peer_rank,
                    host_name=peer_host,
                    ranks_on_host=1,
                    weights_per_rank=effective_weights,
                    hard_device_weights=peer_hard_weights,
                    exact_weight_floor=peer_exact_floor,
                    exec_per_rank=exec_per_rank,
                    cache_space=_space_from_dict(peer_storage.get("core_cache")),
                    stage_space=_space_from_dict(peer_storage.get("export_staging")),
                    skip_weights=skip_weights,
                    verified_reusable_bytes=peer_reusable,
                )
            )
    if emit_warnings:
        for message in advisories:
            warnings.warn(message, UserWarning, stacklevel=2)
    return tuple(advisories)


@dataclass(frozen=True)
class Gpu:
    index: int
    name: str
    uuid: str
    total_bytes: int
    free_bytes: int
    capability: tuple[int, int]

    @property
    def supported(self) -> bool:
        return self.capability in SUPPORTED_CAPABILITIES


def discover_gpus() -> tuple[Gpu, ...]:
    """Enumerate NVML devices and include the shared CUDA budget on Windows iGPUs."""
    try:
        from cuda.bindings import nvml

        nvml.init_v2()
    except Exception as error:  # noqa: BLE001 - Import and driver failures share one report.
        raise CapacityError(f"cannot enumerate GPUs through NVML: {error}") from error
    try:
        gpus = []
        for index in range(nvml.device_get_count_v2()):
            handle = nvml.device_get_handle_by_index_v2(index)
            try:
                capability = tuple(nvml.device_get_cuda_compute_capability(handle))
            except nvml.NotSupportedError:
                # NVML also enumerates non-CUDA devices, including Windows NPUs.
                continue
            try:
                memory = nvml.device_get_memory_info_v2(handle)
                total, free = memory.total, memory.free
                if os.name == "nt":
                    shared = _integrated_memory(nvml.device_get_pci_info_v3(handle).bus_id, required=False)
                    if shared is not None:
                        total, free = shared
            except nvml.NotSupportedError:
                # Integrated GPUs (GB10, Jetson Orin) allocate from system memory and may not expose PCI info.
                try:
                    bus_id = nvml.device_get_pci_info_v3(handle).bus_id
                except nvml.NotSupportedError:
                    bus_id = None
                total, free = _integrated_memory(bus_id, index=index)
            gpus.append(Gpu(index, nvml.device_get_name(handle), nvml.device_get_uuid(handle), total,
                            free, capability))
        return tuple(gpus)
    finally:
        nvml.shutdown()


def _integrated_memory(bus_id: str | None, *, required=True, index: int | None = None) -> tuple[int, int] | None:
    """Query shared DRAM on Linux or the dedicated-plus-shared CUDA budget on Windows."""
    from cuda.bindings import driver

    def checked(call, *arguments):
        status, *values = call(*arguments)
        if status != driver.CUresult.CUDA_SUCCESS:
            raise CapacityError(f"cannot query integrated GPU memory: {call.__name__}: {status}")
        return values[0] if len(values) == 1 else tuple(values) if values else None

    checked(driver.cuInit, 0)
    if bus_id is not None:
        device = checked(driver.cuDeviceGetByPCIBusId, bus_id.encode())
    elif index is not None:
        device = checked(driver.cuDeviceGet, index)
    else:
        raise CapacityError("cannot identify integrated GPU without PCI bus ID or device index")
    if not checked(driver.cuDeviceGetAttribute, driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_INTEGRATED, device):
        if not required:
            return None
        label = bus_id if bus_id is not None else f"index {index}"
        raise CapacityError(f"GPU {label} does not report device memory and is not an integrated GPU")
    if os.name == "nt":
        context = checked(driver.cuDevicePrimaryCtxRetain, device)
        try:
            checked(driver.cuCtxPushCurrent, context)
            try:
                free, total = checked(driver.cuMemGetInfo)
                return total, free
            finally:
                checked(driver.cuCtxPopCurrent)
        finally:
            checked(driver.cuDevicePrimaryCtxRelease, device)
    total = checked(driver.cuDeviceTotalMem, device)
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return total, min(total, int(line.split()[1]) * 1024)
    raise CapacityError("Linux MemAvailable is required to size integrated GPU memory")


def restrict_gpus(gpus: tuple[Gpu, ...], visible: str) -> tuple[Gpu, ...]:
    """Renumber GPUs as a caller's CUDA_VISIBLE_DEVICES value enumerates them.

    Integer entries are NVML indices and other entries are GPU UUID prefixes.
    """
    restricted = []
    for entry in filter(None, (value.strip() for value in visible.split(","))):
        if entry.isdecimal():
            matches = [gpu for gpu in gpus if gpu.index == int(entry)]
        else:
            matches = [gpu for gpu in gpus if gpu.uuid.startswith(entry)]
        if len(matches) != 1 or matches[0] in restricted:
            raise UsageError(f"CUDA_VISIBLE_DEVICES entry {entry!r} does not name one distinct GPU")
        restricted.append(matches[0])
    return tuple(replace(gpu, index=index) for index, gpu in enumerate(restricted))


def parse_gpus(text: str) -> tuple[int, ...]:
    """Parse `0`, `0,1`, or `0-3` into distinct GPU indices."""
    indices = []
    for part in text.split(","):
        first, dash, last = part.strip().partition("-")
        if not first.isdecimal() or (dash and not last.isdecimal()):
            raise UsageError(f"--gpus expects indices such as 0, 0,1, or 0-3; got {text!r}")
        indices.extend(range(int(first), int(last if dash else first) + 1))
    if not indices or len(set(indices)) != len(indices):
        raise UsageError(f"--gpus expects distinct indices in increasing ranges; got {text!r}")
    return tuple(indices)


def format_gpus(indices) -> str:
    indices = tuple(indices)
    if len(indices) > 1 and indices == tuple(range(indices[0], indices[-1] + 1)):
        return f"{indices[0]}-{indices[-1]}"
    return ",".join(map(str, indices))


@dataclass(frozen=True)
class Plan:
    """Per-rank memory demand and supply for one checkpoint on selected GPUs."""

    recipe: Recipe
    checkpoint: Checkpoint
    gpus: tuple[Gpu, ...]
    parameters: RecipeParameters
    cache_target: int
    cache_states: int
    pages: int
    weights_bytes: int
    graph_bytes: int
    hub_cache: Path | None = None
    tuning_gpus: tuple[Gpu, ...] = ()
    tuning_replica: TuningReplica | None = None
    benchmark_selection: BenchmarkSelection | None = None

    def __post_init__(self):
        if not isinstance(self.parameters, RecipeParameters):
            raise TypeError("Plan.parameters must be a RecipeParameters instance")
        _validate_checkpoint_context(self.recipe, self.checkpoint)
        if self.parameters.tensor_parallel != self.world_size:
            object.__setattr__(self, "parameters", replace(self.parameters, tensor_parallel=self.world_size))
        context = self.parameter_context
        self.parameters.validate(context)
        _validate_declared_context(self.recipe, self.checkpoint, self.declared_context)
        if self.benchmark_selection is not None:
            selection = self.benchmark_selection
            if not isinstance(selection, BenchmarkSelection):
                raise UsageError("benchmark selection requires explicit complete-round geometry")
            if self.world_size not in self.recipe.benchmark_world_sizes:
                raise UsageError(
                    f"benchmark graph preparation is not supported for {self.checkpoint.alias} on {self.world_size} GPUs"
                )
            if selection.speculation_study and not self.recipe.speculation_study:
                raise UsageError(
                    f"speculation studies require a recipe that declares speculation_study ({self.checkpoint.alias} does not)"
                )
            required_widths = (8,) if selection.speculation_study else selection.selected_verification_widths
            if not selection.prefill_chunk and (
                self.speculation is None or not set(required_widths) <= set(self.speculation.widths)
            ):
                raise UsageError("benchmark rounds require the selected speculative width")
            if selection.max_batch > self.concurrency:
                raise UsageError("benchmark batches exceed --max-concurrency")
            if not selection.prefill_chunk and selection.max_batch * selection.width > self.speculative_token_capacity:
                raise UsageError("benchmark rounds exceed the speculative token capacity")
            if selection.required_context > self.context:
                raise UsageError("benchmark workload and output allowance exceed the prepared context")
            if selection.prefill_chunk and selection.prefill_chunk != self.prefill_chunk:
                raise UsageError("benchmark chunk must match --prefill-chunk-size")
            if self.prompt_logprobs or self.mixed_prefill:
                raise UsageError("benchmark graph preparation does not implement scored or mixed prefill")

    @property
    def world_size(self) -> int:
        return len(self.gpus)

    @property
    def parameter_context(self) -> ParameterContext:
        return ParameterContext(
            recipe=self.recipe,
            checkpoint=self.checkpoint,
            root=self.parameters,
            defaults=self.recipe.parameters,
            gpus=self.gpus,
            world_size=self.world_size,
        )

    @property
    def concurrency(self) -> int:
        return self.parameters.max_concurrency

    @property
    def prefill_chunk(self) -> int:
        return self.parameters.prefill_chunk

    @property
    def speculation(self) -> SpeculationParameters | None:
        return self.parameters.speculation

    @property
    def reserve_bytes(self) -> int:
        return self.parameters.reserve_bytes

    @property
    def compile_workers(self) -> int | None:
        return self.parameters.compile_workers

    @property
    def autotune_effort(self) -> str:
        return self.parameters.autotune_effort

    @property
    def lock_gpu_clocks(self) -> bool:
        return self.parameters.lock_gpu_clocks

    @property
    def roce_ring(self) -> bool:
        return self.parameters.roce_ring

    @property
    def roce_chain(self) -> bool:
        return self.parameters.roce_chain

    @property
    def prompt_logprobs(self) -> bool:
        return bool(self.parameters.prompt_logprobs and self.parameters.prompt_logprobs.enabled)

    @property
    def mixed_prefill(self) -> bool:
        return bool(self.parameters.mixed_prefill and self.parameters.mixed_prefill.enabled)

    @property
    def mixed_shapes(self):
        if self.parameters.mixed_prefill is None:
            return ()
        return self.parameters.mixed_prefill.shapes(self.concurrency, self.prefill_chunk, self.speculation)

    @property
    def language_model_only(self) -> bool:
        return bool(self.parameters.vision and self.parameters.vision.language_model_only)

    @property
    def image_concurrency(self) -> int:
        if self.parameters.vision is None:
            return 0
        return self.parameters.vision.effective_image_concurrency(self.concurrency)

    @property
    def max_images(self) -> int:
        return 0 if self.language_model_only else self.recipe.max_images

    @property
    def speculative_token_capacity(self) -> int:
        return 0 if self.speculation is None else self.speculation.effective_token_capacity(self.concurrency)

    @property
    def costs(self):
        base = self.recipe.costs(self.world_size, self.speculation, self.checkpoint)
        return self.parameters.adjust_rank_costs(base, self.parameter_context)

    @property
    def live_rows(self) -> int:
        return self.recipe.live_rows(self.concurrency, self.speculation)

    @property
    def live_bytes(self) -> int:
        return self.live_rows * self.costs.state_row_bytes

    @property
    def fixed_bytes(self) -> int:
        return self.weights_bytes + self.graph_bytes + self.live_bytes

    @property
    def demand_pages(self) -> int:
        return self.concurrency * (self.declared_context // self.page_tokens)

    @property
    def page_tokens(self) -> int:
        return self.parameters.adjust_page_tokens(self.recipe.page_tokens, self.parameter_context)

    @property
    def minimum_pages(self) -> int:
        return self.concurrency * (MINIMUM_REQUEST_TOKENS // self.page_tokens)

    @property
    def free_bytes(self) -> int:
        return min(gpu.free_bytes for gpu in self.gpus)

    @property
    def headroom_bytes(self) -> int:
        base = HEADROOM_BYTES + max(0, self.prefill_chunk - HEADROOM_CHUNK_TOKENS) * HEADROOM_CHUNK_TOKEN_BYTES
        return self.parameters.adjust_headroom_bytes(base, self.parameter_context)

    @property
    def supply_bytes(self) -> int:
        return self.free_bytes - self.headroom_bytes - self.reserve_bytes

    @property
    def page_bytes(self) -> int:
        return self.pages * self.costs.page_bytes

    @property
    def tokens(self) -> int:
        return self.pages * self.page_tokens

    @property
    def declared_context(self) -> int:
        """The longest sequence the checkpoint and resolved parameters serve, before page limits."""
        return self.parameters.adjust_context(self.recipe.base_context(self.checkpoint), self.parameter_context)

    @property
    def context(self) -> int:
        """The longest sequence one request may reach."""
        return min(self.declared_context, self.tokens)

    @property
    def guaranteed_tokens(self) -> int:
        """Tokens every request can hold while all admitted requests are active."""
        return min(self.declared_context, self.pages // self.concurrency * self.page_tokens)

    @property
    def snapshots(self) -> int:
        return self.cache_states

    @property
    def fits(self) -> bool:
        return (self.pages >= self.minimum_pages
                and self.fixed_bytes + self.page_bytes <= self.supply_bytes)

    def to_dict(self) -> dict:
        param_dict = self.parameters.to_dict(self.parameter_context)
        return {
            "alias": self.checkpoint.alias,
            "repository": self.checkpoint.repository,
            "revision": self.checkpoint.revision,
            "architecture": self.checkpoint.architecture,
            "gpus": [
                {"index": gpu.index, "name": gpu.name, "uuid": gpu.uuid,
                 "free_bytes": gpu.free_bytes, "total_bytes": gpu.total_bytes}
                for gpu in self.gpus
            ],
            "tensor_parallel": self.world_size,
            **param_dict,
            "tuning_gpus": [gpu.index for gpu in self.tuning_gpus],
            "benchmark_selection": None if self.benchmark_selection is None else self.benchmark_selection.to_dict(),
            "context": self.context,
            "checkpoint_context": self.declared_context,
            "weights_bytes": self.weights_bytes,
            "mapped_host_bytes": self.checkpoint.mapped_host_bytes,
            "graph_bytes": self.graph_bytes,
            "mixed_shapes": self.mixed_shapes,
            "live_bytes": self.live_bytes,
            "prefix_cache_states": self.cache_states,
            "prefix_cache_target": self.cache_target,
            "snapshot_virtual_bytes": self.snapshots * self.costs.state_row_bytes,
            "snapshots": self.snapshots,
            "pages": self.pages,
            "demand_pages": self.demand_pages,
            "page_tokens": self.page_tokens,
            "page_bytes": self.page_bytes,
            "tokens": self.tokens,
            "guaranteed_tokens": self.guaranteed_tokens,
            "free_bytes": self.free_bytes,
            "headroom_bytes": self.headroom_bytes,
            "reserve_bytes": self.reserve_bytes,
            "supply_bytes": self.supply_bytes,
        }


def _validate_declared_context(recipe: Recipe, checkpoint: Checkpoint, declared: int) -> None:
    if type(declared) is not int or not 64 <= declared < 2**31 or declared % 64:
        raise UsageError(
            f"{checkpoint.alias} declared context ({declared!r}) must be a 64-aligned positive int32"
        )
    if declared % recipe.page_tokens:
        raise UsageError(
            f"{checkpoint.alias} context ({declared:,}) must be a multiple of"
            f" the recipe page size ({recipe.page_tokens})"
        )


def _validate_checkpoint_context(recipe: Recipe, checkpoint: Checkpoint) -> None:
    if checkpoint.context is not None:
        _validate_declared_context(recipe, checkpoint, checkpoint.context)


def _normalize_parameters(recipe: Recipe, parameters: RecipeParameters | None,
                          reserve_bytes: int | None) -> RecipeParameters:
    params = recipe.parameters if parameters is None else parameters
    if reserve_bytes is not None:
        params = replace(params, reserve_bytes=reserve_bytes)
    if (params.speculation is not None and params.speculation.packed_verification
            and params.speculation.draft_tokens > 0
            and params.speculation.graph_budget is None
            and recipe.parameters.speculation is not None):
        params = replace(
            params,
            speculation=replace(params.speculation, graph_budget=recipe.parameters.speculation.graph_budget),
        )
    return params


def fit(recipe: Recipe, checkpoint: Checkpoint, gpus: tuple[Gpu, ...], *,
        parameters: RecipeParameters | None = None,
        reserve_bytes: int | None = None,
        cache_states: int | None = None,
        explicit_flags: frozenset[str] = frozenset()) -> Plan:
    """Size pages and the prefix cache to the supply; the result may not fit.

    Weights come from the checkpoint's stored tensors and graphs and scratch from
    the recipe's estimate, adjusted through `parameters` hooks.
    """
    params = _normalize_parameters(recipe, parameters, reserve_bytes)
    _validate_checkpoint_context(recipe, checkpoint)
    params = replace(params, tensor_parallel=len(gpus))
    context = ParameterContext(
        recipe=recipe,
        checkpoint=checkpoint,
        root=params,
        defaults=recipe.parameters,
        gpus=gpus,
        world_size=len(gpus),
        explicit_flags=explicit_flags,
    )
    params.validate(context)
    base_costs = recipe.costs(len(gpus), params.speculation, checkpoint)
    costs = params.adjust_rank_costs(base_costs, context)
    weights = recipe.weights_bytes(checkpoint, len(gpus), params)
    plan = Plan(
        recipe=recipe,
        checkpoint=checkpoint,
        gpus=gpus,
        parameters=params,
        cache_target=0,
        cache_states=0,
        pages=0,
        weights_bytes=weights,
        graph_bytes=costs.graph_bytes,
    )
    available = plan.supply_bytes - plan.fixed_bytes
    target = min(CACHE_STATES_PER_REQUEST * plan.concurrency, max(1, available // costs.state_row_bytes))
    if cache_states is not None:
        target = cache_states
    return replace(
        plan,
        cache_target=target,
        cache_states=target,
        pages=max(available // costs.page_bytes, plan.minimum_pages),
    )


def _gib(value: int) -> str:
    return f"{value / _GIB:.1f}"


def _per_gpu(plan: Plan) -> str:
    return " per GPU" if plan.world_size > 1 else ""


def _shortfall(plan: Plan, options: list[str], scope: str) -> CapacityError:
    need = plan.fixed_bytes + plan.page_bytes
    lines = [
        f"needs {_gib(plan.weights_bytes)} GiB weights + {_gib(plan.graph_bytes)} GiB graphs"
        f" + {_gib(plan.live_bytes)} GiB live state",
        f"+ {_gib(plan.page_bytes)} GiB minimum pages ({plan.concurrency} × {MINIMUM_REQUEST_TOKENS:,} tokens)"
        f" = {_gib(need)} GiB{_per_gpu(plan)};",
        f"has {_gib(plan.free_bytes)} GiB free − {_gib(plan.headroom_bytes)} GiB headroom"
        f" − {_gib(plan.reserve_bytes)} GiB reserve = {_gib(plan.supply_bytes)} GiB.",
        f"Options: {', or '.join(options)}." if options
        else f"No setting makes {plan.checkpoint.alias} fit on {scope}.",
    ]
    return CapacityError("\n".join(lines))


def host_shape_error(roce_ring: bool, roce_chain: bool, hosts: int | None) -> str | None:
    """Why a ring or chain cannot be formed over ``hosts`` ranks on separate hosts, or None when it can.

    A ring or a chain needs 2 to 16 ranks in rank order on separate hosts; the two shapes exclude each
    other. ``hosts`` is the rank count, or None when ranks share one host."""
    if roce_ring and roce_chain:
        return "--roce-ring and --roce-chain exclude each other"
    if not (roce_ring or roce_chain):
        return None
    flag = "--roce-ring" if roce_ring else "--roce-chain"
    if hosts is None or not 2 <= hosts <= 16:
        return f"{flag} requires at least two hosts in rank order, at most 16, each rank on its own host"
    return None


def plan(recipe: Recipe, checkpoint: Checkpoint, gpus: tuple[Gpu, ...], *,
         selected: tuple[int, ...] | None = None,
         parameters: RecipeParameters | None = None,
         reserve_bytes: int | None = None,
         cache_states: int | None = None,
         explicit_flags: frozenset[str] = frozenset()) -> Plan:
    """Select GPUs and size the plan, or raise a capacity error that lists working settings.

    Without `selected`, the plan uses the smallest supported tensor-parallel size
    for which enough GPUs fit, taking the first such GPUs in index order.
    """
    params = _normalize_parameters(recipe, parameters, reserve_bytes)
    _validate_checkpoint_context(recipe, checkpoint)
    pre_context = ParameterContext(
        recipe=recipe,
        checkpoint=checkpoint,
        root=params,
        defaults=recipe.parameters,
        explicit_flags=explicit_flags,
    )
    params.validate(pre_context)

    world_sizes = recipe.checkpoint_tensor_parallel(checkpoint)
    plan_sizes = params.filter_world_sizes(world_sizes, pre_context)
    if not plan_sizes:
        raise UsageError(f"no supported tensor-parallel size remains for {checkpoint.alias} with the selected parameters")
    sizes = " or ".join(map(str, plan_sizes))
    supported = [gpu for gpu in gpus if gpu.supported]
    chosen = None
    if selected is not None:
        if any(index >= len(gpus) for index in selected):
            raise UsageError(f"--gpus {format_gpus(selected)} names a GPU this host does not have;"
                             f" it has {len(gpus)}")
        chosen = tuple(gpus[index] for index in selected)
        if len(chosen) not in plan_sizes:
            # Let parameter validation surface explicit UsageErrors (such as TP restrictions)
            # before falling back to a generic capacity/GPU-count error.
            params.validate(replace(pre_context, gpus=chosen, world_size=len(chosen)))
            size = min(plan_sizes, key=lambda size: (size < len(chosen), size))
            first = max(0, min(selected[0], len(gpus) - size))
            example = format_gpus(range(first, first + size))
            raise CapacityError(f"{checkpoint.alias} needs {sizes} GPUs; {len(chosen)} selected; use --gpus {example}")
        for gpu in chosen:
            if not gpu.supported:
                raise CapacityError(f"GPU {gpu.index} ({gpu.name}) is not an {SUPPORTED_ARCHITECTURES} device")
    elif len(supported) < plan_sizes[0]:
        raise CapacityError(f"{checkpoint.alias} needs {sizes} {SUPPORTED_ARCHITECTURES} GPUs; this host has {len(supported)}")

    def fitted(group: tuple[Gpu, ...], candidate_params: RecipeParameters = params, *,
               flags: frozenset[str] = explicit_flags) -> Plan:
        return fit(
            recipe, checkpoint, group, parameters=candidate_params, cache_states=cache_states, explicit_flags=flags,
        )

    def automatic(world_size: int, candidate_params: RecipeParameters = params, *,
                  flags: frozenset[str] = explicit_flags) -> Plan:
        """Plan the first GPUs that each fit, else the GPUs with the most free memory."""
        fitting = [gpu for gpu in supported if fitted((gpu,) * world_size, candidate_params, flags=flags).fits]
        if len(fitting) < world_size:
            fitting = sorted(sorted(supported, key=lambda gpu: -gpu.free_bytes)[:world_size],
                             key=lambda gpu: gpu.index)
        return fitted(tuple(fitting[:world_size]), candidate_params, flags=flags)

    def candidates(candidate_params: RecipeParameters = params, *, flags: frozenset[str] = explicit_flags) -> list[Plan]:
        if chosen is not None:
            return [fitted(chosen, candidate_params, flags=flags)]
        candidate_sizes = candidate_params.filter_world_sizes(world_sizes, replace(pre_context, root=candidate_params))
        return [automatic(size, candidate_params, flags=flags) for size in candidate_sizes if size <= len(supported)]

    def attempt(candidate_params: RecipeParameters = params, *, flags: frozenset[str] = frozenset()) -> Plan | None:
        return next((candidate for candidate in candidates(candidate_params, flags=flags) if candidate.fits), None)

    result = attempt(params, flags=explicit_flags)
    if result is not None:
        if params.prefill_chunk > result.context:
            raise UsageError(f"--prefill-chunk-size {params.prefill_chunk:,} exceeds the {result.context:,}-token context"
                             " this plan allows")
        return result

    closest = min(candidates(params, flags=explicit_flags), key=lambda candidate: (
        candidate.fixed_bytes + candidate.page_bytes - candidate.supply_bytes))
    options: list[str] = []
    if params.reserve_bytes > 0:
        for reserve in range((params.reserve_bytes - 1) // _GIB, -1, -1):
            if attempt(replace(params, reserve_bytes=reserve * _GIB)) is not None:
                options.append(f'[memory] reserve = "{reserve}G"' if reserve else '[memory] reserve = "0"')
                break
    relief_context = ParameterContext(
        recipe=recipe,
        checkpoint=checkpoint,
        root=params,
        defaults=recipe.parameters,
        gpus=closest.gpus,
        world_size=closest.world_size,
        explicit_flags=explicit_flags,
    )
    options.extend(params.capacity_relief_options(attempt, relief_context))
    if chosen is not None:
        for size in plan_sizes:
            if len(chosen) < size <= len(supported) and (larger := automatic(size)).fits:
                options.append(f"--gpus {format_gpus(gpu.index for gpu in larger.gpus)}")
                break
    scope = "this host" if chosen is None else f"GPU {format_gpus(gpu.index for gpu in chosen)}"
    raise _shortfall(closest, options, scope)
