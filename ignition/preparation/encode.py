# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Serving-metadata helpers for stateless zero-KV GraphOperation::ENCODE cores."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import numbers
from typing import Any

from . import runtime_core_pb2 as pb
from .contract import (
    disabled_vision,
    is_disabled_audio_input,
    is_disabled_vision,
)

DEFAULT_ENCODE_MAX_BODY_BYTES = 32 << 20
_MAX_BODY_BYTES = 256 << 20

_ENCODE_GRAPH_OPS = frozenset({pb.ENCODE, "ENCODE"})
_EMBEDDING_OUTPUT_KINDS = frozenset({pb.EMBEDDING_F32, "EMBEDDING_F32"})
_SCORE_OUTPUT_KINDS = frozenset({pb.SCORE_F32, "SCORE_F32"})


def encode_server_config(
    *,
    model_id: str,
    identity: str,
    model_contract: Mapping[str, Any],
    max_sequence_tokens: int,
    frontend: Mapping[str, Any],
    assets: Mapping[str, Any],
    max_active: int | None = None,
    served_names: Sequence[str] = (),
    max_body_bytes: int = DEFAULT_ENCODE_MAX_BODY_BYTES,
) -> dict[str, Any]:
    """Build a zero-KV, zero-state-row serving configuration for a stateless encoder core.

    Stateless encoder cores carry no paged KV cache (``pages=0``, ``page_tokens=0``,
    ``snapshots=0``), no continuation state rows (``state_rows=0``), no text sampling
    defaults, and no speculative proposal source. Multi-document batch requests default
    to a 32 MiB HTTP body ceiling.
    """
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("encode server_config requires a nonempty model_id")
    if not isinstance(identity, str) or not identity:
        raise ValueError("encode server_config requires a nonempty identity")
    if not isinstance(model_contract, Mapping):
        raise ValueError("encode server_config requires a model_contract mapping")
    if model_contract.get("iteration_bounds") is not None:
        raise ValueError("encode server_config cannot declare iteration_bounds")
    if model_contract.get("vocabulary", 0) != 0:
        raise ValueError("encode server_config requires vocabulary == 0")
    if not is_disabled_vision(model_contract.get("vision")):
        raise ValueError("encode server_config cannot enable vision")
    if not is_disabled_audio_input(model_contract.get("audio_input")):
        raise ValueError("encode server_config cannot enable audio_input")
    cache = model_contract.get("cache")
    if isinstance(cache, Mapping) and (
        cache.get("page_tokens", 0) != 0
        or cache.get("regions")
        or cache.get("page_tables")
        or cache.get("codec_layout") is not None
    ):
        raise ValueError("encode server_config requires an empty zero-KV cache contract")
    graphs = model_contract.get("graphs") or ()
    if not graphs or not all(
        isinstance(graph, Mapping) and graph.get("kind") in _ENCODE_GRAPH_OPS
        for graph in graphs
    ):
        raise ValueError(
            "encode server_config requires at least one graph and only GraphOperation::ENCODE graphs"
        )
    expected_outputs: tuple[bool, bool] | None = None
    default_variant_kinds: set[str] = set()
    for graph in graphs:
        embedding_count = 0
        score_count = 0
        seen_buffers: set[str] = set()
        for output in graph.get("outputs") or ():
            if not isinstance(output, Mapping):
                raise ValueError("graph outputs must be mappings")
            buffer_name = output.get("buffer")
            if not isinstance(buffer_name, str) or not buffer_name or buffer_name in seen_buffers:
                raise ValueError("graph outputs must have unique non-empty buffer names")
            seen_buffers.add(buffer_name)
            kind = output.get("kind")
            if not (
                isinstance(kind, str)
                or (isinstance(kind, numbers.Integral) and not isinstance(kind, bool))
            ):
                raise ValueError("graph output kind must be a string or integer")
            if kind in _EMBEDDING_OUTPUT_KINDS:
                embedding_count += 1
                if embedding_count > 1:
                    raise ValueError(
                        "an encode graph may declare at most one EMBEDDING_F32 output"
                    )
                canonical_kind = "EMBEDDING_F32"
            elif kind in _SCORE_OUTPUT_KINDS:
                score_count += 1
                if score_count > 1:
                    raise ValueError("an encode graph may declare at most one SCORE_F32 output")
                canonical_kind = "SCORE_F32"
            else:
                raise ValueError(
                    "EMBEDDING_F32 and SCORE_F32 outputs belong exclusively to encode graphs"
                )
            default_variant = output.get("default_variant", False)
            if type(default_variant) is not bool:
                raise ValueError("output default_variant must be a bool")
            if default_variant:
                if canonical_kind in default_variant_kinds:
                    raise ValueError(
                        "at most one default_variant output is allowed per OutputKind"
                    )
                default_variant_kinds.add(canonical_kind)
        if embedding_count == 0 and score_count == 0:
            raise ValueError(
                "every encode graph must declare at least one EMBEDDING_F32 or SCORE_F32 output"
            )
        signature = (embedding_count > 0, score_count > 0)
        if expected_outputs is None:
            expected_outputs = signature
        elif signature != expected_outputs:
            raise ValueError(
                "all encode graphs in a core must declare identical output kinds"
            )
    if type(max_sequence_tokens) is not int or max_sequence_tokens <= 0:
        raise ValueError("encode max_sequence_tokens must be a positive integer")
    if max_active is not None and (type(max_active) is not int or max_active <= 0):
        raise ValueError("encode max_active must be a positive integer or None")
    if type(max_body_bytes) is not int or not 0 < max_body_bytes <= _MAX_BODY_BYTES:
        raise ValueError(
            f"encode max_body_bytes must be a positive integer up to {_MAX_BODY_BYTES}"
        )
    normalized_contract = {
        **model_contract,
        "vision": disabled_vision(),
    }
    config: dict[str, Any] = {
        "model_id": model_id,
        "identity": identity,
        "model_contract": normalized_contract,
        "max_sequence_tokens": max_sequence_tokens,
        "prefill_chunk_size": 0,
        "pages": 0,
        "state_rows": 0,
        "snapshots": 0,
        "page_tokens": 0,
        "max_body_bytes": max_body_bytes,
        "frontend": dict(frontend),
        "assets": dict(assets),
    }
    if max_active is not None:
        config["max_active"] = max_active
    if served_names:
        config["served_names"] = list(served_names)
    return config
