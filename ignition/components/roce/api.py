# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios-ABI RoCE adapter over canonical ``b12x.comm.roce`` and ``flare_heliopause.RoceProxy``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Optional

import torch
from torch.distributed import ProcessGroup

from b12x.comm.roce import intrinsics
from b12x.comm.roce._preparation import (
    plan as _b12x_plan,
    query_from_runtime,
)
from b12x.comm.roce._tuning import RoceQuery
from b12x.comm.roce.roce_oneshot import (
    API_VERSION,
    DEFAULT_BLOCKS,
    DEFAULT_LANES,
    DEFAULT_MAX_GATHER_BYTES,
    DEFAULT_MAX_SIZE,
    DEFAULT_PIPE_BLOCKS,
    DEFAULT_PIPE_CHUNK_BYTES,
    DEFAULT_SPIN_LIMIT,
    DEFAULT_THREADS,
    DEFAULT_VARLEN_BLOCKS,
    DEFAULT_VARLEN_CHUNK_BYTES,
    SUPPORTED_DTYPES,
    SUPPORTED_WORLD_SIZES,
    RoceOneshotAllReduce as _B12xRoceAllReduce,
    default_gid_index as _b12x_default_gid_index,
    discover_hcas as _b12x_discover_hcas,
)
from b12x.preparation import FrozenMapping

from . import _proxy

PROXY_ABI_VERSION = _proxy.ABI_VERSION


def _retained_storage_scope():
    """Route persistent RoCE scratch buffers into active ``CoreStorage.retained_storage()``."""
    from ignition.preparation.persistent import active_core_storage

    storage = active_core_storage()
    return nullcontext() if storage is None else storage.retained_storage()


class AllReduce(_B12xRoceAllReduce):
    """Canonical ``b12x.comm.roce.AllReduce`` bound to Helios's Rust proxy without env-var switches."""

    def __init__(
        self,
        *,
        exchange_group: ProcessGroup,
        device: torch.device | int | str,
        max_size: int = DEFAULT_MAX_SIZE,
        max_gather_bytes: int = DEFAULT_MAX_GATHER_BYTES,
        hca_names: Optional[Sequence[str]] = None,
        gid_index: Optional[int] = None,
        gid_indices: Optional[Sequence[int]] = None,
        threads: int = DEFAULT_THREADS,
        blocks: int = DEFAULT_BLOCKS,
        pipe_bytes: int = 0,
        pipe_threshold: Optional[int] = None,
        pipe_blocks: int = DEFAULT_PIPE_BLOCKS,
        pipe_chunk_bytes: int = DEFAULT_PIPE_CHUNK_BYTES,
        region_allocator: Optional[Callable[[int], torch.Tensor]] = None,
        max_varlen_bytes: int = 0,
        varlen_blocks: int = DEFAULT_VARLEN_BLOCKS,
        varlen_chunk_bytes: int = DEFAULT_VARLEN_CHUNK_BYTES,
        ring: bool = False,
        ring_open: bool = False,
        ring_rsag_allreduce: bool = False,
        lanes: Optional[int] = None,
        relay: Optional[bool] = None,
        spin_limit: int = DEFAULT_SPIN_LIMIT,
        traffic_class: int = 0,
    ) -> None:
        super().__init__(
            exchange_group=exchange_group,
            device=device,
            max_size=max_size,
            max_gather_bytes=max_gather_bytes,
            hca_names=hca_names,
            gid_index=gid_index,
            gid_indices=gid_indices,
            threads=threads,
            blocks=blocks,
            pipe_bytes=pipe_bytes,
            pipe_threshold=pipe_threshold,
            pipe_blocks=pipe_blocks,
            pipe_chunk_bytes=pipe_chunk_bytes,
            region_allocator=region_allocator,
            max_varlen_bytes=max_varlen_bytes,
            varlen_blocks=varlen_blocks,
            varlen_chunk_bytes=varlen_chunk_bytes,
            ring=ring,
            ring_open=ring_open,
            ring_rsag_allreduce=ring_rsag_allreduce,
            lanes=DEFAULT_LANES if lanes is None else lanes,
            relay=True if relay is None else relay,
            spin_limit=spin_limit,
            traffic_class=traffic_class,
            proxy_backend=_proxy,
            use_env=False,
            resource_scope=_retained_storage_scope,
        )


def plan(
    query: RoceQuery,
    *,
    runtime,
    invocation: FrozenMapping = FrozenMapping(),
    override=None,
):
    """Build a canonical RoCE preparation plan whose resource allocation uses ``retained_storage()``."""
    return _b12x_plan(
        query,
        runtime=runtime,
        invocation=invocation,
        override=override,
        resource_scope=_retained_storage_scope,
    )


def default_gid_index() -> int:
    """Return the first active HCA's RoCE v2 IPv4 GID index without reading env vars."""
    return _b12x_default_gid_index(use_env=False)


def discover_hcas(gid_index: Optional[int] = None) -> tuple[str, ...]:
    """Return active RDMA devices without reading env vars."""
    return _b12x_discover_hcas(gid_index=gid_index, use_env=False)


def is_supported(device: torch.device | int | str | None = None) -> bool:
    """True on an integrated GPU with at least one active RDMA device, without reading env vars."""
    if not torch.cuda.is_available():
        return False
    if device is None:
        index = torch.cuda.current_device()
    else:
        dev = torch.device(device)
        if dev.type != "cuda":
            return False
        index = torch.cuda.current_device() if dev.index is None else dev.index
    props = torch.cuda.get_device_properties(index)
    if not getattr(props, "is_integrated", False):
        return False
    try:
        return len(discover_hcas()) > 0
    except ValueError:
        return False


__all__ = [
    "API_VERSION",
    "PROXY_ABI_VERSION",
    "AllReduce",
    "DEFAULT_MAX_GATHER_BYTES",
    "DEFAULT_MAX_SIZE",
    "SUPPORTED_DTYPES",
    "SUPPORTED_WORLD_SIZES",
    "RoceQuery",
    "intrinsics",
    "plan",
    "query_from_runtime",
    "default_gid_index",
    "discover_hcas",
    "is_supported",
]
