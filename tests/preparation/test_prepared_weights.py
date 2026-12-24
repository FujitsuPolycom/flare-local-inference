# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PreparedWeightCatalog importer validation, manifest hydration, and round-trip GPU rebuild parity."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
from types import MappingProxyType, SimpleNamespace

import pytest
import torch

from ignition.declaration import Checkpoint, RankCosts, Recipe, RankUsage, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    SpeculationParameters,
    param,
)
from ignition.preparation.prepared_weights import (
    PackingSpec,
    PreparedCoreSource,
    PreparedWeightImporter,
    PreparedWeightViewSpec,
    RankWeightCatalog,
    WeightExpectation,
)


@dataclass(frozen=True)
class _RecordingPreparedCoreSource(PreparedCoreSource):
    """Picklable PreparedCoreSource stub that records open() arguments in spawned peers."""

    def open(
        self,
        *,
        rank: int | None = None,
        load_payloads: bool = True,
        load_ranks: bool = True,
    ):
        return _RecordingPeerImporter(
            source=self.source,
            expected_envelope_digest=self.expected_envelope_digest,
            rank=rank,
            load_payloads=load_payloads,
            load_ranks=load_ranks,
        )


class _RecordingPeerImporter:
    def __init__(self, *, source, expected_envelope_digest, rank, load_payloads, load_ranks):
        self.source = source
        self.expected_envelope_digest = expected_envelope_digest
        self.rank = rank
        self.load_payloads = load_payloads
        self.load_ranks = load_ranks
        self.entered = False
        self.exited = False

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *_exc):
        self.exited = True


class _StubPreparedGroupModel:
    embedding_catalog = None

    def __init__(self, report):
        self.memory_report = report

    def manifest(self):
        return {}

    def close(self):
        pass


def _record_peer_open_prepare(snapshot, config, *, rank, group, progress=None):
    if isinstance(snapshot, _RecordingPeerImporter):
        return _StubPreparedGroupModel(
            {
                "rank": rank,
                "kind": "reopened",
                "entered": snapshot.entered,
                "source": snapshot.source,
                "expected_envelope_digest": snapshot.expected_envelope_digest,
                "open_rank": snapshot.rank,
                "load_payloads": snapshot.load_payloads,
                "load_ranks": snapshot.load_ranks,
            }
        )
    return _StubPreparedGroupModel(
        {
            "rank": rank,
            "kind": "parent",
            "source": snapshot.source.source,
            "expected_envelope_digest": snapshot.source.expected_envelope_digest,
        }
    )


def _sample_catalog() -> RankWeightCatalog:
    return RankWeightCatalog.from_dict(
        {
            "rank": 0,
            "version": 1,
            "views": [
                {
                    "name": "weights.embedding",
                    "group": "misc",
                    "dtype": "bfloat16",
                    "element_bytes": 2,
                    "shape": [16, 8],
                    "stride": [8, 1],
                    "layout_type": "nonexistent.module.ShouldNeverImport",
                    "allocation": 0,
                    "allocation_name": "arena-0",
                    "memory": "device",
                    "offset": 0,
                    "nbytes": 256,
                    "storage_class": "weights",
                    "packing": {
                        "format": "plain",
                        "block_size": 0,
                        "group_size": 0,
                        "scale_atom_rows": 0,
                        "tile_order": 0,
                        "row_rotation": 0,
                        "locality_tile": 0,
                    },
                    "sources": [
                        {
                            "tensor": "model.embed_tokens.weight",
                            "ranges": [[0, 16], [0, 8]],
                            "concatenation_axis": 0,
                            "piece_encoding": "",
                            "pieces": [],
                        }
                    ],
                    "padding": [],
                    "statistics_domain": "tensor",
                },
                {
                    "name": "weights.head",
                    "group": "misc",
                    "dtype": "bfloat16",
                    "element_bytes": 2,
                    "shape": [16, 8],
                    "stride": [8, 1],
                    "layout_type": "nonexistent.module.ShouldNeverImport",
                    "allocation": 0,
                    "allocation_name": "arena-0",
                    "memory": "device",
                    "offset": 0,
                    "nbytes": 256,
                    "storage_class": "weights",
                    "packing": None,
                    "sources": [],
                    "padding": [],
                    "statistics_domain": "",
                },
                {
                    "name": "weights.strided",
                    "group": "layer-000",
                    "dtype": "float32",
                    "element_bytes": 4,
                    "shape": [4, 2],
                    "stride": [1, 4],
                    "layout_type": "",
                    "allocation": 0,
                    "allocation_name": "arena-0",
                    "memory": "device",
                    "offset": 256,
                    "nbytes": 32,
                    "storage_class": "tuned_weights",
                    "packing": None,
                    "sources": [],
                    "padding": [],
                    "statistics_domain": "",
                },
            ],
            "unavailable": ["weights.scratch_dropped"],
            "external_extents": [],
        }
    )


def test_rank_weight_catalog_validates_layout_dtype_metadata_and_availability():
    catalog = _sample_catalog()

    # Exact expectation passes without importing `layout_type`.
    matched = catalog.validate(
        [
            WeightExpectation(
                name="weights.embedding",
                dtype=torch.bfloat16,
                shape=(16, 8),
                stride=(8, 1),
                contiguous=True,
                layout_type="nonexistent.module.ShouldNeverImport",
                group="misc",
                memory="device",
                packing_format="plain",
                packing=PackingSpec(format="plain"),
                statistics_domain="tensor",
                allow_tuned=False,
                require_sources=True,
            ),
            WeightExpectation(
                name="weights.strided",
                dtype="float32",
                shape=(4, 2),
                stride=(1, 4),
                contiguous=False,
                allow_tuned=True,
            ),
            WeightExpectation(name="weights.optional_absent", required=False),
        ],
        allow_extra=True,
    )
    assert set(matched) == {"weights.embedding", "weights.strided"}
    assert catalog.alias_groups() == {(0, 0, 256): ("weights.embedding", "weights.head")}

    # Unavailable view gets a distinct diagnostic from an absent view.
    with pytest.raises(ValueError, match="marked unavailable"):
        catalog.require("weights.scratch_dropped")
    with pytest.raises(ValueError, match="missing from PreparedWeightCatalog"):
        catalog.require("weights.never_existed")

    # forbid_unavailable rejects non-empty unavailable list.
    with pytest.raises(ValueError, match="unavailable"):
        catalog.validate([], forbid_unavailable=True)

    # allow_extra=False rejects unexpected views.
    with pytest.raises(ValueError, match="unexpected weight view"):
        catalog.validate([WeightExpectation(name="weights.embedding")], allow_extra=False)

    # Dtype, shape, stride, contiguity, layout_type, packing, provenance, and tuned rejections.
    with pytest.raises(ValueError, match="dtype"):
        catalog.require("weights.embedding", dtype="float16")
    with pytest.raises(ValueError, match="shape"):
        catalog.require("weights.embedding", shape=(8, 16))
    with pytest.raises(ValueError, match="stride"):
        catalog.require("weights.strided", stride=(2, 1))
    with pytest.raises(ValueError, match="not contiguous"):
        catalog.require("weights.strided", contiguous=True)
    with pytest.raises(ValueError, match="layout_type"):
        catalog.require("weights.embedding", layout_type="other.Type")
    with pytest.raises(ValueError, match="packing format"):
        catalog.require("weights.embedding", packing_format="mxfp8")
    with pytest.raises(ValueError, match="tuned weight storage"):
        catalog.require("weights.strided", allow_tuned=False)
    with pytest.raises(ValueError, match="provenance sources"):
        catalog.require("weights.strided", require_sources=True)

    # Bad element_bytes vs dtype width fails catalog construction.
    with pytest.raises(ValueError, match="disagrees with dtype"):
        PreparedWeightViewSpec.from_dict(
            {
                "name": "bad",
                "dtype": "bfloat16",
                "element_bytes": 4,
                "shape": [4],
                "stride": [1],
                "allocation": 0,
                "offset": 0,
                "nbytes": 16,
            }
        )


@dataclass(frozen=True)
class _QuantParameters(RecipeParameters):
    online_mxfp8: bool = param(
        False,
        flag="--online-mxfp8",
        scope=ParameterScope.TARGET_WEIGHT,
        help="convert weights to MXFP8 during preparation",
    )
    scale_mode: str = param(
        "none",
        flag="--scale-mode",
        choices=("none", "fp8"),
        scope=ParameterScope.TARGET_WEIGHT,
        help="expert scale encoding",
    )


def test_recipe_parameters_from_manifest_hydrates_scopes_and_speculation():
    defaults = _QuantParameters(
        max_concurrency=4,
        max_concurrency_limit=64,
        prefill_chunk=256,
        speculation=SpeculationParameters(draft_tokens=3, max_draft_tokens=5, method="mtp", supported_methods=("mtp",)),
    )

    with_draft = defaults.from_manifest(
        {
            "max_concurrency": 16,
            "prefill_chunk": 512,
            "online_mxfp8": True,
            "scale_mode": "fp8",
            "autotune_effort": "off",
            "compiled_forwards": False,
            "speculation.has_draft": True,
            "speculation.draft_tokens": 2,
            "speculation.adaptive": False,
            "speculation.mtp_only": False,
            "speculation.method": "mtp",
        }
    )
    assert with_draft.max_concurrency == 16
    assert with_draft.prefill_chunk == 512
    assert with_draft.online_mxfp8 is True
    assert with_draft.scale_mode == "fp8"
    assert with_draft.autotune_effort == "off"
    assert with_draft.compiled_forwards is False
    assert with_draft.speculation is not None
    assert with_draft.speculation.draft_tokens == 2
    assert with_draft.speculation.adaptive is False
    assert with_draft.speculation.mtp_only is False

    # Omitting speculation.has_draft clears speculation to None.
    no_draft = defaults.from_manifest({"max_concurrency": 8, "online_mxfp8": True})
    assert no_draft.max_concurrency == 8
    assert no_draft.online_mxfp8 is True
    assert no_draft.speculation is None

    # Type mismatches fail loudly.
    with pytest.raises(UsageError, match="must be a boolean"):
        defaults.from_manifest({"online_mxfp8": "yes"})


def test_prepared_weight_importer_open_rejects_invalid_tp_and_rank_bounds():
    for bad_tp in (-1, 0, 1 << 32, True):
        with pytest.raises(ValueError, match="tensor_parallel must be a positive 32-bit integer"):
            PreparedWeightImporter.open("dummy", profiles=(), tensor_parallel=bad_tp)

    for bad_rank in (-1, 1 << 32, False):
        with pytest.raises(ValueError, match="rank must be a non-negative 32-bit integer"):
            PreparedWeightImporter.open("dummy", profiles=(), rank=bad_rank)


class _FakeNativeSpanCore:
    """In-memory stand-in for `NativePreparedCore` exercising span alignment and chunking."""

    def __init__(self, alloc_bytes: dict[int, bytes]):
        self.alloc_bytes = alloc_bytes
        self.read_calls: list[tuple[int, int, int, int]] = []

    def read_allocation_span_into(self, rank: int, allocation: int, offset: int, buffer) -> int:
        view = memoryview(buffer).cast("B")
        nbytes = len(view)
        self.read_calls.append((rank, allocation, offset, nbytes))
        raw = self.alloc_bytes[allocation]
        if offset < 0 or offset + nbytes > len(raw):
            raise ValueError(f"span [{offset}, {offset + nbytes}) out of bounds")
        view[:] = raw[offset : offset + nbytes]
        return nbytes

    def close(self) -> None:
        pass


def _make_fake_importer(alloc_bytes: dict[int, bytes], views: list[dict]) -> tuple[PreparedWeightImporter, _FakeNativeSpanCore]:
    from ignition.preparation.prepared_weights import PreparedCoreSource

    native = _FakeNativeSpanCore(alloc_bytes)
    metadata = {
        "source_path": "/tmp/fake-core",
        "core_id": "00" * 32,
        "model_identity": "test/fake",
        "hardware_identity": "NVIDIA RTX",
        "publisher": {},
        "deployment_id": "dep-0",
        "tensor_parallel": 1,
        "architecture": [12, 0],
        "preparation": None,
        "serving_contract": None,
        "frontend": None,
        "sampling_defaults": None,
        "engram": None,
        "assets": [],
        "ranks": [
            {
                "rank": 0,
                "version": 1,
                "views": views,
                "unavailable": [],
                "external_extents": [],
            }
        ],
    }
    source = PreparedCoreSource(
        source="/tmp/fake-core",
        profiles=(),
        cache=None,
        deployment="dep-0",
        tensor_parallel=1,
    )
    return PreparedWeightImporter(native, source, metadata), native


def test_load_views_preserves_aliases_on_mixed_dtype_overlapping_span_and_rejects_unaligned():
    # Bytes [0..2) are sentinel bytes outside any cataloged view and must never be read.
    # uint8 view covers [2..10) (element_bytes=1, aligned at offset 2).
    # float32 view covers [4..16) (element_bytes=4, aligned at offset 4).
    f32_values = torch.tensor([1.5, -2.25, 3.75], dtype=torch.float32)
    f32_raw = bytes(memoryview(f32_values.numpy()).cast("B"))
    backing = bytes([0xFF, 0xFF, 0x11, 0x22]) + f32_raw  # 16 bytes total
    views = [
        {
            "name": "u8_prefix",
            "group": "misc",
            "dtype": "uint8",
            "element_bytes": 1,
            "shape": [8],
            "stride": [1],
            "layout_type": "",
            "allocation": 0,
            "allocation_name": "a0",
            "memory": "device",
            "offset": 2,
            "nbytes": 8,
            "storage_class": "weights",
            "packing": None,
            "sources": [],
            "padding": [],
            "statistics_domain": "",
        },
        {
            "name": "f32_overlap",
            "group": "misc",
            "dtype": "float32",
            "element_bytes": 4,
            "shape": [3],
            "stride": [1],
            "layout_type": "",
            "allocation": 0,
            "allocation_name": "a0",
            "memory": "device",
            "offset": 4,
            "nbytes": 12,
            "storage_class": "weights",
            "packing": None,
            "sources": [],
            "padding": [],
            "statistics_domain": "",
        },
    ]
    importer, native = _make_fake_importer({0: backing}, views)

    loaded = importer.load_views(rank=0, device="cpu", preserve_aliases=True)
    # Single span read starting at offset 2 (never touches unvalidated bytes [0..2)).
    assert native.read_calls == [(0, 0, 2, 14)]
    assert torch.equal(loaded["u8_prefix"], torch.tensor(list(backing[2:10]), dtype=torch.uint8))
    assert torch.equal(loaded["f32_overlap"], f32_values)
    # Both tensors alias the exact same underlying storage with the exact +2 byte delta.
    assert loaded["u8_prefix"].untyped_storage().data_ptr() == loaded["f32_overlap"].untyped_storage().data_ptr()
    assert loaded["f32_overlap"].data_ptr() - loaded["u8_prefix"].data_ptr() == 2
    # Mutating overlapping bytes through u8_prefix is immediately visible in f32_overlap.
    replacement = torch.tensor([9.5], dtype=torch.float32)
    loaded["u8_prefix"][2:6].copy_(replacement.view(torch.uint8))
    assert loaded["f32_overlap"][0].item() == pytest.approx(9.5)

    # An overlapping view whose allocation offset is not self-aligned cannot be aliased via
    # tensor.set_; preserve_aliases=True must raise ValueError instead of silently copying.
    bad_views = [
        views[0],
        {
            **views[1],
            "name": "f32_unaligned",
            "offset": 3,
            "nbytes": 12,
        },
    ]
    bad_importer, _ = _make_fake_importer({0: backing}, bad_views)
    with pytest.raises(ValueError, match="not aligned to element size 4"):
        bad_importer.load_views(rank=0, device="cpu", preserve_aliases=True)
    # Disabling preserve_aliases still materializes independent copies cleanly.
    copied = bad_importer.load_views(rank=0, device="cpu", preserve_aliases=False)
    assert copied["u8_prefix"].untyped_storage().data_ptr() != copied["f32_unaligned"].untyped_storage().data_ptr()


def test_materialize_span_tensor_chunks_non_cpu_staging(monkeypatch):
    from ignition.preparation import prepared_weights as pw

    raw = bytes(range(20))
    importer, native = _make_fake_importer({0: raw}, [])

    class _FakeTargetDevice:
        type = "cuda"

    copied_slices: list[tuple[int, int, bytes]] = []

    class _FakeDeviceTensor:
        def __init__(self, size: int):
            self._buf = bytearray(size)

        def __getitem__(self, key):
            assert isinstance(key, slice)
            start, stop, step = key.indices(len(self._buf))
            assert step == 1
            return _FakeSlice(self._buf, start, stop)

    class _FakeSlice:
        def __init__(self, buf: bytearray, start: int, stop: int):
            self._buf = buf
            self._start = start
            self._stop = stop

        def zero_(self):
            for idx in range(self._start, self._stop):
                self._buf[idx] = 0

        def copy_(self, src, *, non_blocking=False):
            data = bytes(src.numpy())
            copied_slices.append((self._start, self._stop, data))
            self._buf[self._start : self._stop] = data

    real_empty = torch.empty
    real_device = torch.device

    def fake_device(dev):
        return _FakeTargetDevice() if dev == "fake_cuda" else real_device(dev)

    def fake_empty(size, *, dtype=None, device="cpu"):
        if isinstance(device, _FakeTargetDevice):
            return _FakeDeviceTensor(size)
        return real_empty(size, dtype=dtype, device=device)

    monkeypatch.setattr(pw, "_CUDA_STAGING_CHUNK_BYTES", 5)
    monkeypatch.setattr(torch, "device", fake_device)
    monkeypatch.setattr(torch, "empty", fake_empty)

    dst = importer._materialize_span_tensor(0, 0, 4, 12, device="fake_cuda", leading_pad=2)
    assert native.read_calls == [
        (0, 0, 4, 5),
        (0, 0, 9, 5),
        (0, 0, 14, 2),
    ]
    assert bytes(dst._buf) == b"\x00\x00" + raw[4:16]
    assert [(s, e) for s, e, _ in copied_slices] == [(2, 7), (7, 12), (12, 14)]


def test_prepared_weight_importer_pickle_roundtrip_and_closed_rejection(monkeypatch, tmp_path):
    source_spec = PreparedCoreSource(
        source=str(tmp_path / "core"),
        profiles=({"publisher": "test-pub", "public_key": "00" * 32},),
        cache=tmp_path / "cache",
        deployment="sm120-tp2",
        tensor_parallel=2,
        verify_payloads=True,
        allow_initial_state=True,
        expected_envelope_digest="ab" * 32,
    )
    metadata = {
        "source_path": source_spec.source,
        "core_id": "core-1",
        "envelope_digest": "ab" * 32,
        "model_identity": "org/model",
        "hardware_identity": "sm120",
        "deployment_id": "sm120-tp2",
        "tensor_parallel": 2,
        "architecture": [12, 0],
        "ranks": [],
        "assets": [],
    }
    importer = PreparedWeightImporter(
        object(),
        source_spec,
        metadata,
        open_rank=1,
        load_payloads=False,
        load_ranks=True,
    )
    opened_calls: list[tuple[tuple, dict]] = []
    reopened_sentinel = PreparedWeightImporter(object(), source_spec, metadata)

    @classmethod
    def fake_open(cls, *args, **kwargs):
        opened_calls.append((args, kwargs))
        return reopened_sentinel

    monkeypatch.setattr(PreparedWeightImporter, "open", fake_open)
    payload = pickle.dumps(importer, protocol=5)
    restored = pickle.loads(payload)
    assert restored is reopened_sentinel
    assert opened_calls == [
        (
            (source_spec.source,),
            {
                "profiles": source_spec.profiles,
                "cache": source_spec.cache,
                "deployment": "sm120-tp2",
                "tensor_parallel": 2,
                "rank": 1,
                "verify_payloads": True,
                "allow_initial_state": True,
                "load_payloads": False,
                "load_ranks": True,
                "expected_envelope_digest": "ab" * 32,
            },
        )
    ]

    class _ClosableNative:
        def close(self):
            pass

    closed_importer = PreparedWeightImporter(_ClosableNative(), source_spec, metadata)
    closed_importer.close()
    with pytest.raises(RuntimeError, match="closed"):
        pickle.dumps(closed_importer, protocol=5)


def test_prepared_weight_importer_open_anchors_path_and_checks_envelope_digest(monkeypatch, tmp_path):
    import flare_heliopause

    core_dir = tmp_path / "rel-core"
    cache_dir = tmp_path / "rel-cache"
    other_dir = tmp_path / "other-cwd"
    core_dir.mkdir()
    cache_dir.mkdir()
    other_dir.mkdir()

    expected_digest = "11" * 32
    other_digest = "22" * 32
    native_calls: list[dict] = []
    closed_flags: list[bool] = []
    current_digest = expected_digest

    class _FakeNative:
        def __init__(self, source_path: str, digest: str):
            self._source_path = source_path
            self._digest = digest
            self._closed = False

        def metadata(self):
            return json.dumps(
                {
                    "source_path": self._source_path,
                    "core_id": "core-1",
                    "envelope_digest": self._digest,
                    "model_identity": "org/model",
                    "hardware_identity": "sm120",
                    "deployment_id": "sm120-tp1",
                    "tensor_parallel": 1,
                    "architecture": [12, 0],
                    "ranks": [],
                    "assets": [],
                }
            )

        def close(self):
            self._closed = True
            closed_flags.append(True)

    def fake_open_native(source, profiles, **kwargs):
        native_calls.append({"source": source, **kwargs})
        return _FakeNative(source, current_digest)

    monkeypatch.setattr(flare_heliopause, "export_open_prepared_core", fake_open_native)
    monkeypatch.chdir(tmp_path)

    importer = PreparedWeightImporter.open(
        "rel-core",
        profiles=({"publisher": "test-pub", "public_key": "00" * 32},),
        cache="rel-cache",
    )
    assert importer.source.source == str(core_dir.resolve())
    assert importer.source.cache == cache_dir.resolve()
    assert importer.source.expected_envelope_digest == expected_digest
    assert importer.envelope_digest == expected_digest

    # Changing working directory still passes anchored absolute paths and expected digest.
    monkeypatch.chdir(other_dir)
    with importer.source.open(rank=0, load_payloads=False, load_ranks=True) as reopened:
        assert reopened.envelope_digest == expected_digest
    assert native_calls[-1]["source"] == str(core_dir.resolve())
    assert native_calls[-1]["cache"] == str(cache_dir.resolve())
    assert native_calls[-1]["expected_envelope_digest"] == expected_digest

    # A substituted signed core with a different envelope digest fails closed and closes its handle.
    current_digest = other_digest
    closed_flags.clear()
    with pytest.raises(ValueError, match="envelope digest"):
        importer.source.open(rank=0, load_payloads=False, load_ranks=True)
    assert closed_flags == [True]


def test_rank_group_converts_importer_to_prepared_core_source_for_peers(monkeypatch, tmp_path):
    import contextlib
    import flare_heliopause
    from ignition.preparation import rank_group

    source_spec = PreparedCoreSource(
        source=str(tmp_path / "core"),
        profiles=({"publisher": "test-pub", "public_key": "00" * 32},),
        cache=tmp_path / "cache",
        deployment="sm120-tp2",
        tensor_parallel=2,
        expected_envelope_digest="cd" * 32,
    )
    metadata = {
        "source_path": source_spec.source,
        "core_id": "core-1",
        "envelope_digest": "cd" * 32,
        "model_identity": "org/model",
        "hardware_identity": "sm120",
        "deployment_id": "sm120-tp2",
        "tensor_parallel": 2,
        "architecture": [12, 0],
        "ranks": [],
        "assets": [],
    }
    importer = PreparedWeightImporter(object(), source_spec, metadata)

    events: list[str] = []
    open_kwargs: list[dict] = []

    class _FakePeerImporter:
        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, *_exc):
            events.append("exit")

    def fake_source_open(self, **kw):
        open_kwargs.append(kw)
        return _FakePeerImporter()

    monkeypatch.setattr(PreparedCoreSource, "open", fake_source_open)

    class _FakeConfig:
        devices = (0, 1)
        hosts = None

    class _FakeModel:
        device = 1
        embedding_catalog = None
        core_data = None
        memory_report = {"pages": 1, "free_device_bytes": 1024}

        def manifest(self):
            return {}

        def close(self):
            events.append("model_close")

    def fake_prepare_rank(snapshot, config, *, rank, group, core_storage=None):
        assert isinstance(snapshot, _FakePeerImporter)
        assert rank == 1
        events.append("prepare_rank")
        return _FakeModel()

    class _FakeConn:
        def __init__(self, incoming):
            self.sent = []
            self._incoming = list(incoming)
            self.closed = False

        def send(self, value):
            self.sent.append(value)

        def recv(self):
            return self._incoming.pop(0)

        def close(self):
            self.closed = True

    monkeypatch.setattr(flare_heliopause, "bind_parent_lifetime", lambda _pid: None)
    monkeypatch.setattr(rank_group.signal, "signal", lambda *_a: None)
    monkeypatch.setattr(rank_group, "_use_loopback", lambda: None)
    monkeypatch.setattr(rank_group, "local_progress_pair", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(rank_group.dist, "init_process_group", lambda *a, **k: None)
    monkeypatch.setattr(rank_group.dist, "destroy_process_group", lambda *a, **k: None)

    exited: list[int] = []

    def fake_exit(code):
        exited.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(rank_group.os, "_exit", fake_exit)

    conn = _FakeConn([])
    control = _FakeConn(["close"])
    with pytest.raises(SystemExit) as exc_info:
        rank_group._peer(
            parent=os.getpid(),
            snapshot=importer.source,
            config=_FakeConfig(),
            rank=1,
            rendezvous="file:///tmp/unused",
            connection=conn,
            control=control,
            prepare=fake_prepare_rank,
            exporting=False,
            recording=False,
        )
    assert exc_info.value.code == 0
    assert exited == [0]
    assert events == ["enter", "prepare_rank", "exit", "model_close"]
    assert open_kwargs == [{"rank": 1}]
    assert control.sent == [{"pages": 1, "free_device_bytes": 1024}]
    assert control.closed and conn.closed


@pytest.mark.parametrize(
    ("open_rank", "load_ranks", "load_payloads", "expected_peer_rank"),
    [
        (None, True, True, 1),
        (None, True, False, 1),
        (None, False, False, None),
        (0, True, False, 0),
    ],
)
def test_prepare_group_hands_off_prepared_core_source_and_load_options(
    tmp_path,
    open_rank,
    load_ranks,
    load_payloads,
    expected_peer_rank,
):
    from ignition.preparation import rank_group

    core_path = str((tmp_path / "core").resolve())
    expected_digest = "ef" * 32
    source_spec = _RecordingPreparedCoreSource(
        source=core_path,
        profiles=({"publisher": "test-pub", "public_key": "00" * 32},),
        cache=tmp_path / "cache",
        deployment="sm120-tp2",
        tensor_parallel=2,
        expected_envelope_digest=expected_digest,
    )
    metadata = {
        "source_path": core_path,
        "core_id": "core-1",
        "envelope_digest": expected_digest,
        "model_identity": "org/model",
        "hardware_identity": "sm120",
        "deployment_id": "sm120-tp2",
        "tensor_parallel": 2,
        "architecture": [12, 0],
        "ranks": [],
        "assets": [],
    }
    importer = PreparedWeightImporter(
        object(),
        source_spec,
        metadata,
        open_rank=open_rank,
        load_payloads=load_payloads,
        load_ranks=load_ranks,
    )

    with rank_group.prepare_group(
        importer,
        SimpleNamespace(devices=("cuda:0", "cuda:1")),
        _record_peer_open_prepare,
    ) as group:
        rank0, rank1 = group.memory_report["ranks"]
        assert rank0 == {
            "rank": 0,
            "kind": "parent",
            "source": core_path,
            "expected_envelope_digest": expected_digest,
        }
        assert rank1 == {
            "rank": 1,
            "kind": "reopened",
            "entered": True,
            "source": core_path,
            "expected_envelope_digest": expected_digest,
            "open_rank": expected_peer_rank,
            "load_payloads": load_payloads,
            "load_ranks": load_ranks,
        }


def test_prepare_group_rejects_closed_importer(tmp_path):
    from ignition.preparation import rank_group

    class _ClosableNative:
        def close(self):
            pass

    source_spec = _RecordingPreparedCoreSource(
        source=str((tmp_path / "core").resolve()),
        profiles=({"publisher": "test-pub", "public_key": "00" * 32},),
    )
    metadata = {
        "source_path": source_spec.source,
        "core_id": "core-1",
        "envelope_digest": "ef" * 32,
        "model_identity": "org/model",
        "hardware_identity": "sm120",
        "deployment_id": "sm120-tp2",
        "tensor_parallel": 2,
        "architecture": [12, 0],
        "ranks": [],
        "assets": [],
    }
    importer = PreparedWeightImporter(_ClosableNative(), source_spec, metadata)
    importer.close()
    with pytest.raises(RuntimeError, match="closed"):
        rank_group.prepare_group(
            importer,
            SimpleNamespace(devices=("cuda:0", "cuda:1")),
            _record_peer_open_prepare,
        )



@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires explicit CUDA test opt-in")
def test_cuda_materialized_views_register_numeric_storage():
    import gc
    from ignition.preparation.runtime_core import Allocation
    from ignition.preparation.tensor_metadata import NumericStorage, live_metadata

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign CUDA_VISIBLE_DEVICES before running GPU tests"

    raw_u8 = torch.arange(16, dtype=torch.uint8)
    raw_i32 = torch.arange(4, dtype=torch.int32) * 1024
    raw_f32 = torch.linspace(1.0, 4.0, steps=4, dtype=torch.float32)
    # Strided float32 view with shape (2, 2), stride (4, 1):
    # row 0 occupies [0, 8), hole occupies [8, 16), row 1 occupies [16, 24).
    raw_strided_backing = torch.tensor([1.0, 2.0, 99.0, 100.0, 3.0, 4.0], dtype=torch.float32)
    backing = (
        bytes(raw_u8.numpy().tobytes())
        + bytes(raw_i32.numpy().tobytes())
        + bytes(raw_f32.numpy().tobytes())
        + bytes(raw_strided_backing.numpy().tobytes())
    )
    views = [
        {
            "name": "w_u8",
            "group": "layer-000",
            "dtype": "uint8",
            "element_bytes": 1,
            "shape": [16],
            "stride": [1],
            "layout_type": "",
            "allocation": 0,
            "allocation_name": "arena-0",
            "memory": "device",
            "offset": 0,
            "nbytes": 16,
            "storage_class": "weights",
            "packing": None,
            "sources": [],
            "padding": [],
            "statistics_domain": "",
        },
        {
            "name": "w_i32",
            "group": "layer-000",
            "dtype": "int32",
            "element_bytes": 4,
            "shape": [4],
            "stride": [1],
            "layout_type": "",
            "allocation": 0,
            "allocation_name": "arena-0",
            "memory": "device",
            "offset": 16,
            "nbytes": 16,
            "storage_class": "weights",
            "packing": None,
            "sources": [],
            "padding": [],
            "statistics_domain": "",
        },
        {
            "name": "w_f32",
            "group": "layer-000",
            "dtype": "float32",
            "element_bytes": 4,
            "shape": [4],
            "stride": [1],
            "layout_type": "",
            "allocation": 0,
            "allocation_name": "arena-0",
            "memory": "device",
            "offset": 32,
            "nbytes": 16,
            "storage_class": "weights",
            "packing": None,
            "sources": [],
            "padding": [],
            "statistics_domain": "",
        },
        {
            "name": "w_strided",
            "group": "layer-000",
            "dtype": "float32",
            "element_bytes": 4,
            "shape": [2, 2],
            "stride": [4, 1],
            "layout_type": "",
            "allocation": 0,
            "allocation_name": "arena-0",
            "memory": "device",
            "offset": 48,
            "nbytes": 24,
            "storage_class": "weights",
            "packing": None,
            "sources": [],
            "padding": [],
            "statistics_domain": "",
        },
    ]
    importer, _ = _make_fake_importer({0: backing}, views)

    with NumericStorage() as numeric_storage:
        loaded = importer.load_views(rank=0, device="cuda:0", preserve_aliases=True)
        single = importer.load_tensor("w_i32", rank=0, device="cuda:0")
        strided_single = importer.load_tensor("w_strided", rank=0, device="cuda:0")
        assert torch.equal(loaded["w_u8"].cpu(), raw_u8)
        assert torch.equal(loaded["w_i32"].cpu(), raw_i32)
        assert torch.equal(loaded["w_f32"].cpu(), raw_f32)
        assert torch.equal(single.cpu(), raw_i32)
        expected_strided = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        assert loaded["w_strided"].stride() == (4, 1)
        assert torch.equal(loaded["w_strided"].cpu(), expected_strided)
        assert strided_single.stride() == (4, 1)
        assert torch.equal(strided_single.cpu(), expected_strided)

        ranges = numeric_storage.ranges()
        for tensor in (loaded["w_u8"], loaded["w_i32"], loaded["w_f32"], single):
            ptr = tensor.data_ptr()
            end = ptr + tensor.nbytes
            assert any(lo <= ptr and end <= hi for lo, hi in ranges), (ptr, end, ranges)

        allocs = [
            Allocation("shared", loaded["w_u8"].data_ptr(), 72),
            Allocation("single", single.data_ptr(), single.nbytes),
            Allocation("strided-single", strided_single.data_ptr(), 24),
        ]
        live_numeric, _ = live_metadata(allocs, numeric_storage, {})
        for tensor in (loaded["w_u8"], loaded["w_i32"], loaded["w_f32"], single):
            ptr = tensor.data_ptr()
            end = ptr + tensor.nbytes
            assert any(lo <= ptr and end <= hi for lo, hi in live_numeric), (ptr, end, live_numeric)

        # Strided view registers only its occupied rows; the 8-byte hole stays outside numeric ranges.
        for strided in (loaded["w_strided"], strided_single):
            base = strided.data_ptr()
            row0 = (base, base + 8)
            hole = (base + 8, base + 16)
            row1 = (base + 16, base + 24)
            for span_lo, span_hi in (row0, row1):
                assert any(lo <= span_lo and span_hi <= hi for lo, hi in ranges), (span_lo, span_hi, ranges)
                assert any(lo <= span_lo and span_hi <= hi for lo, hi in live_numeric), (span_lo, span_hi, live_numeric)
            assert not any(lo < hole[1] and hole[0] < hi for lo, hi in ranges), (hole, ranges)
            assert not any(lo < hole[1] and hole[0] < hi for lo, hi in live_numeric), (hole, live_numeric)

        del loaded, single, strided_single, strided, tensor, allocs
        gc.collect()
        assert numeric_storage.ranges() == []


# ---------------------------------------------------------------------------
# End-to-end GPU signed core export -> delete checkpoint -> ignition rebuild
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ToyRebuildParameters(RecipeParameters):
    quant_mode: str = param(
        "bf16",
        flag="--quant-mode",
        choices=("bf16", "fp8"),
        scope=ParameterScope.TARGET_WEIGHT,
        help="weight storage precision",
    )


def _toy_server_config(
    asset_dir: Path,
    *,
    max_active: int,
    prefill_chunk: int,
    assets_override=None,
    frontend_override=None,
    sampling_defaults_override=None,
):
    from ignition.preparation import contract as c, runtime_core_pb2 as p

    if assets_override is None:
        asset_dir.mkdir(parents=True, exist_ok=True)
        tok = asset_dir / "tokenizer.json"
        tpl = asset_dir / "chat_template.jinja"
        tok_bytes = json.dumps(
            {
                "version": "1.0",
                "model": {"type": "WordLevel", "vocab": {"<unk>": 0, "<eos>": 1}, "unk_token": "<unk>"},
            }
        ).encode()
        tpl_bytes = b"{{ messages[0]['content'] }}"
        tok.write_bytes(tok_bytes)
        tpl.write_bytes(tpl_bytes)
        assets = {
            "tokenizer": {"path": str(tok), "sha256": hashlib.sha256(tok_bytes).hexdigest()},
            "chat_template": {"path": str(tpl), "sha256": hashlib.sha256(tpl_bytes).hexdigest()},
        }
    else:
        assets = assets_override
    view = c.state_view("state_pool", 32)
    cache = [
        dict(kind=p.CONTINUATION_STATE, storage=view, tokens_per_record=1, window_tokens=0),
        dict(
            kind=p.PAGED_KEY_VALUE,
            storage=c.state_view("pages", 16),
            tokens_per_record=64,
            window_tokens=0,
        ),
    ]
    model_contract = c.model_contract(
        vocabulary=2,
        input_vocabulary=2,
        page_tokens=64,
        page_tables=[],
        regions=cache,
        graphs=[
            dict(
                graph="decode",
                kind=p.GraphOperation.Value("DECODE"),
                inputs=[],
                state=[dict(view=view, access=p.READ_WRITE)],
                state_rows_per_request=1,
                embedding_tables=[],
                tuned_bindings=[],
            )
        ],
        vision=dict(
            feature_slots=0,
            features_per_request=0,
            max_images=0,
            patches_per_feature=0,
            patch_capacities=[],
        ),
        frontend=c.frontend(
            tools=p.QWEN_CODER,
            assistant_marker="assistant",
            message_end_markers=[],
            prefix_boundary=c.prefix_boundary([]),
        ),
    )
    return {
        "model_id": "toy-org/toy-rebuild",
        "identity": "42" * 32,
        "served_names": ["toy-rebuild"],
        "max_sequence_tokens": 1024,
        "prefill_chunk_size": prefill_chunk,
        "pages": 16,
        "state_rows": 16,
        "snapshots": 8,
        "page_tokens": 64,
        "max_active": max_active,
        "reserve_bytes": 0,
        "frontend": (
            dict(frontend_override)
            if frontend_override is not None
            else {"tokenizer": {"eos_token": "<eos>"}, "eos_token_ids": [1]}
        ),
        "sampling_defaults": (
            dict(sampling_defaults_override)
            if sampling_defaults_override is not None
            else {
                "seed": 0,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "min_p": 0.0,
                "repetition_penalty": 1.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
            }
        ),
        "assets": assets,
        "model_contract": model_contract,
    }


def _build_toy_prepared_model(
    *,
    w_main: torch.Tensor,
    w_alias: torch.Tensor,
    w_strided: torch.Tensor,
    w_zero: torch.Tensor,
    w_quant: torch.Tensor,
    plan,
    core_storage,
    asset_dir: Path,
    assets_override=None,
    frontend_override=None,
    sampling_defaults_override=None,
):
    from ignition.preparation.capture import capture_forwards
    from ignition.preparation.execution import GraphSignature
    from ignition.preparation.model import PreparedModel
    from ignition.preparation.rebuild_manifest import declare_weights

    device = 0
    max_active = plan.parameters.max_concurrency
    prefill_chunk = plan.parameters.prefill_chunk

    x = torch.arange(16, dtype=torch.float32, device="cuda:0").view(4, 4)
    out = torch.zeros(4, 4, dtype=torch.float32, device="cuda:0")
    frame = torch.zeros(1, dtype=torch.int64, device="cuda:0")
    sequence = torch.zeros(1, dtype=torch.int64, device="cuda:0")
    records = torch.zeros((2, max_active, 24), dtype=torch.int64, device="cuda:0")
    state_pool = torch.zeros((16, 32), dtype=torch.uint8, device="cuda:0")
    pages = torch.zeros((16, 16), dtype=torch.uint8, device="cuda:0")

    def forward():
        out.copy_(x @ w_main + w_alias + w_strided + w_zero + w_quant.to(torch.float32))

    stream = torch.cuda.Stream(device=device)
    graphs, _ = capture_forwards(
        {"decode": forward},
        {"decode": GraphSignature("decode", max_active, max_active, ("source",))},
        session=SimpleNamespace(capture=nullcontext),
        device=device,
        stream=stream,
        pool=core_storage.graph_pool.id,
        warmup_storage=core_storage,
        retain_graphs=True,
        compile_decoder=False,
    )
    torch.cuda.synchronize(device)
    out.zero_()
    torch.cuda.synchronize(device)

    meta_dropped = torch.empty((4, 4), dtype=torch.float32, device="meta")
    weights = {
        "main": w_main,
        "alias": w_alias,
        "strided": w_strided,
        "zero": w_zero,
        "quant": w_quant,
        "dropped": meta_dropped,
    }
    server_config = _toy_server_config(
        asset_dir,
        max_active=max_active,
        prefill_chunk=prefill_chunk,
        assets_override=assets_override,
        frontend_override=frontend_override,
        sampling_defaults_override=sampling_defaults_override,
    )
    return PreparedModel(
        device=device,
        graphs=graphs,
        buffers={
            "source": x,
            "output": out,
            "frame_index": frame,
            "submission_sequence": sequence,
            "completion_records": records,
            "state_pool": state_pool,
            "pages": pages,
        },
        max_active=max_active,
        signatures={"decode": GraphSignature("decode", max_active, max_active, ("source",))},
        server_config=server_config,
        memory_report={"rank": 0},
        session=SimpleNamespace(close=lambda: None),
        rebuild_weights=declare_weights(
            weights,
            components=("main", "alias", "strided", "zero", "quant", "dropped"),
            aliases=(("alias", "main"),),
        ),
    )


def _make_toy_recipe(tmp_path: Path, ckpt_dir: Path):
    from safetensors.torch import load_file
    from ignition.preparation import provenance
    from ignition.preparation.prepared_weights import PreparedWeightImporter

    asset_staging = tmp_path / "rebuild-assets"

    def toy_prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress=None,
                    retain_graphs=True, core_storage=None, ranks=None):
        loaded = load_file(Path(snapshot) / "model.safetensors")
        w_main = loaded["main"].to("cuda:0")
        w_alias = w_main
        backing = loaded["backing"].to("cuda:0")
        w_strided = backing[:, :4]  # Non-contiguous strided view: shape=(4,4), stride=(8,1)
        w_zero = loaded["zero"].to("cuda:0")
        w_quant = loaded["quant"].to("cuda:0")
        provenance.record(w_main, tensor_name="main", ranges=((0, 4), (0, 4)), packing="plain")
        return _build_toy_prepared_model(
            w_main=w_main,
            w_alias=w_alias,
            w_strided=w_strided,
            w_zero=w_zero,
            w_quant=w_quant,
            plan=plan,
            core_storage=core_storage,
            asset_dir=tmp_path / "initial-assets",
        )

    def toy_rebuild(importer: PreparedWeightImporter, plan, *, compile_forwards, kernel_cache,
                    progress=None, retain_graphs=True, core_storage=None):
        expectations = [
            WeightExpectation(
                name="main",
                dtype=torch.float32,
                shape=(4, 4),
                contiguous=True,
                packing_format="plain",
                require_sources=True,
            ),
            WeightExpectation(name="alias", dtype=torch.float32, shape=(4, 4), contiguous=True),
            WeightExpectation(name="strided", dtype=torch.float32, shape=(4, 4), stride=(8, 1), contiguous=False),
            WeightExpectation(name="zero", dtype=torch.float32, shape=(4, 4), contiguous=True),
            WeightExpectation(name="quant", dtype=torch.uint8, shape=(4, 4), contiguous=True),
        ]
        catalog = importer.validate_catalog(expectations, rank=0, allow_extra=False)
        assert catalog.is_unavailable("dropped")
        assert ("alias", "main") in {tuple(sorted(g)) for g in catalog.alias_groups().values()}

        tensors = importer.load_views(rank=0, device="cuda:0", preserve_aliases=True)

        assert tensors["alias"].data_ptr() == tensors["main"].data_ptr()
        assert tensors["strided"].stride() == (8, 1)
        assert provenance.lookup(tensors["main"]) is not None
        assets = importer.materialize_assets(asset_staging / f"mc-{plan.parameters.max_concurrency}")
        return _build_toy_prepared_model(
            w_main=tensors["main"],
            w_alias=tensors["alias"],
            w_strided=tensors["strided"],
            w_zero=tensors["zero"],
            w_quant=tensors["quant"],
            plan=plan,
            core_storage=core_storage,
            asset_dir=asset_staging,
            assets_override=assets,
            frontend_override=importer.frontend,
            sampling_defaults_override=importer.sampling_defaults,
        )

    checkpoint = Checkpoint(
        alias="toy-rebuild",
        repository=str(ckpt_dir),
        revision="0123456789abcdef0123456789abcdef01234567",
        architecture="ToyRebuildModel",
        stored_bytes=4096,
        device_bytes=4096,
    )
    return Recipe(
        name="toy_rebuild",
        served_model_name="toy-rebuild",
        checkpoints=(checkpoint,),
        context=1024,
        page_tokens=64,
        parameters=_ToyRebuildParameters(max_concurrency=4, max_concurrency_limit=32, prefill_chunk=256),
        ranks=MappingProxyType({1: RankCosts(1024, 1024, 1 << 20)}),
        prepare=toy_prepare,
        rebuild=toy_rebuild,
        usage=lambda _prepared: (RankUsage(pages=16, free_bytes=1 << 30),),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
    )


def _run_toy_cli_step(tmp_path: Path, ckpt_dir: Path, argv: list[str]) -> int:
    from ignition.cli import main as ignition_main

    recipe = _make_toy_recipe(tmp_path, ckpt_dir)
    return ignition_main(argv, recipes=(recipe,))


def _invoke_toy_cli(tmp_path: Path, ckpt_dir: Path, argv: list[str]) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys; from pathlib import Path; "
            "from tests.preparation.test_prepared_weights import _run_toy_cli_step; "
            "sys.exit(_run_toy_cli_step(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3])))",
            str(tmp_path),
            str(ckpt_dir),
            json.dumps(argv),
        ],
        check=False,
        timeout=180,
        cwd=repo_root,
    )
    return proc.returncode


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires explicit CUDA test opt-in")
def test_gpu_roundtrip_core_rebuild_parity(tmp_path):
    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign CUDA_VISIBLE_DEVICES before running GPU tests"
    from safetensors.torch import save_file

    # 1. Create a real local safetensors checkpoint directory.
    ckpt_dir = tmp_path / "toy-checkpoint"
    ckpt_dir.mkdir()
    torch.manual_seed(7)
    raw_main = torch.randn(4, 4, dtype=torch.float32)
    raw_backing = torch.arange(32, dtype=torch.float32).view(4, 8)
    raw_zero = torch.zeros(4, 4, dtype=torch.float32)
    raw_quant = torch.arange(16, dtype=torch.uint8).view(4, 4)
    save_file(
        {"main": raw_main, "backing": raw_backing, "zero": raw_zero, "quant": raw_quant},
        ckpt_dir / "model.safetensors",
    )
    (ckpt_dir / "config.json").write_text(json.dumps({"architectures": ["ToyRebuildModel"]}))
    (ckpt_dir / "README.md").write_text("---\nlicense: apache-2.0\n---\n")

    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    cfg_path = cfg_dir / "config.toml"
    core_cache = tmp_path / "core_cache"
    hub_cache = tmp_path / "hub_cache"
    kernel_cache = tmp_path / "kernel_cache"
    staging_dir = tmp_path / "staging"
    cfg_path.write_text(
        f'[paths]\ncore_cache = "{core_cache}"\nhub_cache = "{hub_cache}"\n'
        f'kernel_cache = "{kernel_cache}"\nexport_staging = "{staging_dir}"\n'
        "[memory]\nreserve = \"0\"\n"
    )

    # 2. Export initial signed core from the checkpoint in a dedicated process.
    source_core = tmp_path / "source-core"
    rc = _invoke_toy_cli(
        tmp_path,
        ckpt_dir,
        [
            "export",
            str(ckpt_dir),
            "--config",
            str(cfg_path),
            "--gpus",
            "0",
            "--max-concurrency",
            "4",
            "--prefill-chunk-size",
            "256",
            "--quant-mode",
            "bf16",
            "--autotune-effort",
            "off",
            "--no-compile",
            "--_export-destination",
            str(source_core),
        ],
    )
    assert rc == 0
    assert (source_core / "model.safetensors").is_file()

    # 3. Delete the original checkpoint completely — rebuild must need zero checkpoint files.
    shutil.rmtree(ckpt_dir)
    assert not ckpt_dir.exists()

    # 4. Rebuild for a new serving profile (--max-concurrency 8 --prefill-chunk-size 512).
    rebuilt_core = tmp_path / "rebuilt-core"
    rc = _invoke_toy_cli(
        tmp_path,
        ckpt_dir,
        [
            "rebuild",
            str(source_core),
            "--config",
            str(cfg_path),
            "--output",
            str(rebuilt_core),
            "--max-concurrency",
            "8",
            "--prefill-chunk-size",
            "512",
        ],
    )
    assert rc == 0
    assert (rebuilt_core / "model.safetensors").is_file()

    # 5. Incompatible TARGET_WEIGHT flag (--quant-mode fp8) must fail cleanly.
    bad_core = tmp_path / "bad-core"
    rc = _invoke_toy_cli(
        tmp_path,
        ckpt_dir,
        [
            "rebuild",
            str(source_core),
            "--config",
            str(cfg_path),
            "--output",
            str(bad_core),
            "--quant-mode",
            "fp8",
        ],
    )
    assert rc != 0
    assert not bad_core.exists()

    # 6. Verify rebuilt core parity and round-trip rebuildability via PreparedWeightImporter.
    dev_profile = json.loads((cfg_dir / "development-publisher.json").read_text())
    with PreparedWeightImporter.open(rebuilt_core, profiles=dev_profile) as imp:
        assert imp.serving_contract["max_active"] == 8
        assert imp.serving_contract["prefill_chunk_size"] == 512
        params = imp.preparation_parameters()
        assert params["max_concurrency"] == 8
        assert params["prefill_chunk"] == 512
        assert params["quant_mode"] == "bf16"
        assert imp.publisher["license_name"] == "apache-2.0"

        loaded = imp.load_views(rank=0, device="cpu", preserve_aliases=True)
        assert torch.equal(loaded["main"], raw_main)
        assert torch.equal(loaded["alias"], raw_main)
        assert loaded["alias"].data_ptr() == loaded["main"].data_ptr()
        assert loaded["strided"].stride() == (8, 1)
        assert torch.equal(loaded["strided"], raw_backing[:, :4])
        assert torch.equal(loaded["zero"], raw_zero)
        assert torch.equal(loaded["quant"], raw_quant)
        assert imp.rank_catalog(0).is_unavailable("dropped")
        assert json.loads(imp.read_asset("tokenizer"))["version"] == "1.0"
        with pickle.loads(pickle.dumps(imp, protocol=5)) as imp_reopened:
            assert torch.equal(imp_reopened.load_tensor("quant", rank=0, device="cpu"), raw_quant)
        # Exercise native PyBuffer read paths directly, including a 0-byte empty buffer.
        empty_buf = bytearray()
        assert imp._native.read_allocation_span_into(0, 0, 0, empty_buf) == 0
        view_buf = bytearray(raw_main.numel() * raw_main.element_size())
        assert imp._native.read_view_into(0, "main", view_buf) == len(view_buf)
        assert bytes(view_buf) == bytes(memoryview(raw_main.numpy()).cast("B"))
        with pytest.raises(ValueError, match="writable"):
            imp._native.read_view_into(0, "main", bytes(len(view_buf)))

    # Deployment-only metadata open skips rank catalog loading while exposing preparation metadata.
    with PreparedWeightImporter.open(
        rebuilt_core,
        profiles=dev_profile,
        verify_payloads=False,
        load_payloads=False,
        load_ranks=False,
    ) as meta_imp:
        assert meta_imp.ranks == ()
        assert meta_imp.preparation["recipe"] == "toy_rebuild"

    # 7. Second-generation rebuild (rebuilt_core -> rebuilt_core_v2) confirms round-trip closure.
    rebuilt_v2 = tmp_path / "rebuilt-core-v2"
    rc = _invoke_toy_cli(
        tmp_path,
        ckpt_dir,
        [
            "rebuild",
            str(rebuilt_core),
            "--config",
            str(cfg_path),
            "--output",
            str(rebuilt_v2),
            "--max-concurrency",
            "16",
        ],
    )
    assert rc == 0
    with PreparedWeightImporter.open(rebuilt_v2, profiles=dev_profile) as imp2:
        assert imp2.serving_contract["max_active"] == 16
        assert imp2.serving_contract["prefill_chunk_size"] == 512
        assert torch.equal(imp2.load_tensor("main", rank=0, device="cpu"), raw_main)
        assert torch.equal(imp2.load_tensor("strided", rank=0, device="cpu"), raw_backing[:, :4])

    # Pickle anchored relative path survives chdir and rejects a swapped signed core.
    swap_dir = tmp_path / "swap-core"
    shutil.copytree(rebuilt_core, swap_dir)
    other_cwd = tmp_path / "other-cwd"
    other_cwd.mkdir()
    prev_cwd = Path.cwd()
    try:
        os.chdir(tmp_path)
        with PreparedWeightImporter.open("swap-core", profiles=dev_profile) as rel_imp:
            assert rel_imp.source.source == str(swap_dir.resolve())
            saved_pickle = pickle.dumps(rel_imp, protocol=5)
        os.chdir(other_cwd)
        with pickle.loads(saved_pickle) as reopened_after_chdir:
            assert reopened_after_chdir.envelope_digest == rel_imp.envelope_digest
        shutil.rmtree(swap_dir)
        shutil.copytree(rebuilt_v2, swap_dir)
        with pytest.raises(ValueError, match="envelope digest"):
            pickle.loads(saved_pickle)
    finally:
        os.chdir(prev_cwd)

    # 8. Verify native `flare inspect --json --all` authenticates the rebuilt core when built.
    flare_bin = Path(__file__).resolve().parents[2] / "flare-cli" / "target" / "release" / "flare"
    if flare_bin.is_file():
        inspected = subprocess.check_output(
            [
                str(flare_bin),
                "inspect",
                str(rebuilt_v2),
                "--json",
                "--all",
                "--publisher-keys",
                str(cfg_dir / "development-publisher.json"),
            ],
            text=True,
            timeout=60,
        )
        payload = json.loads(inspected)
        assert payload["core"]["signatures_verified"] is True
        assert payload["preparation"]["recipe"] == "toy_rebuild"
        param_map = {p["key"]: p["value"] for p in payload["preparation"]["parameters"]}
        assert param_map["max_concurrency"] == 16
        assert param_map["prefill_chunk"] == 512
        views = {v["name"]: v for v in payload["ranks"][0]["rebuild_weights"]["views"]}
        assert set(views) == {"main", "alias", "strided", "zero", "quant"}
        assert payload["ranks"][0]["rebuild_weights"]["unavailable"] == ["dropped"]
