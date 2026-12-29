# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for stateless GraphOperation::ENCODE preparation metadata and protobuf round-trips."""

import pytest
from google.protobuf import json_format

from ignition.preparation import contract, execution, runtime_core_pb2 as pb
from ignition.preparation.encode import DEFAULT_ENCODE_MAX_BODY_BYTES, encode_server_config


def test_encode_graph_signature_and_geometry_validation():
    sig = execution.GraphSignature(
        kind="encode",
        batch_capacity=16,
        token_capacity=512,
        packed_token_capacity=2048,
        inputs=("token_ids", "positions", "query_lengths", "live_rows", "shared_prefix_length"),
        output_bindings=(execution.OutputReadback("embedding_out", rank_zero_only=True),),
    )
    assert sig.kind == "encode"
    assert sig.packed_token_capacity == 2048

    # Omitted packed_token_capacity resolves to B * T (valid when B * T <= i32::MAX).
    rect = execution.GraphSignature(
        kind="encode",
        batch_capacity=1,
        token_capacity=64,
        inputs=("token_ids",),
        output_bindings=(execution.OutputReadback("embedding_out"),),
    )
    assert rect.packed_token_capacity == 0

    # Missing output_bindings is rejected.
    with pytest.raises(ValueError, match="output_binding"):
        execution.GraphSignature(
            kind="encode",
            batch_capacity=1,
            token_capacity=64,
            inputs=("token_ids",),
        )

    # Speculation enabled is rejected.
    with pytest.raises(ValueError, match="speculation"):
        execution.GraphSignature(
            kind="encode",
            batch_capacity=1,
            token_capacity=64,
            speculation_enabled=True,
            output_bindings=(execution.OutputReadback("embedding_out"),),
        )

    # Packed capacity below token_capacity or above B * T is rejected.
    with pytest.raises(ValueError, match="packed_token_capacity"):
        execution.GraphSignature(
            kind="encode",
            batch_capacity=4,
            token_capacity=512,
            packed_token_capacity=256,
            output_bindings=(execution.OutputReadback("embedding_out"),),
        )
    with pytest.raises(ValueError, match="packed_token_capacity"):
        execution.GraphSignature(
            kind="encode",
            batch_capacity=2,
            token_capacity=64,
            packed_token_capacity=256,
            output_bindings=(execution.OutputReadback("embedding_out"),),
        )


def test_encode_contract_helpers_and_protobuf_round_trip():
    sigs = {
        "encode_b1_t64_p64": execution.GraphSignature(
            kind="encode",
            batch_capacity=1,
            token_capacity=64,
            packed_token_capacity=64,
            inputs=(
                "row_slot_ids",
                "row_generations",
                "live_rows",
                "query_lengths",
                "token_ids",
                "positions",
                "shared_prefix_length",
            ),
            output_bindings=(execution.OutputReadback("score_out"),),
        )
    }
    inputs = {"encode": contract.encode_inputs()}
    outputs = {
        "encode_b1_t64_p64": [
            contract.output_binding("score_out", pb.SCORE_F32, default_variant=True),
        ]
    }
    graphs = contract.graph_contracts(sigs, inputs, continuation=None, outputs=outputs)
    assert len(graphs) == 1
    assert graphs[0]["kind"] == pb.ENCODE == 19
    assert graphs[0]["state"] == []
    assert graphs[0]["state_rows_per_request"] == 0
    assert graphs[0]["pending_token"] is None
    assert any(b["source"] == pb.SHARED_PREFIX_LENGTH == 53 for b in graphs[0]["inputs"])

    fe = contract.encode_frontend(
        single_prefix_tokens=[0],
        single_suffix_tokens=[2],
        pair_prefix_tokens=[0],
        pair_query_prefix_tokens=[],
        pair_doc_prefix_tokens=[2, 2],
        pair_suffix_tokens=[2],
        default_instruction="",
        allow_pretokenized=True,
    )
    mc = contract.model_contract(
        vocabulary=0,
        input_vocabulary=250_002,
        page_tokens=0,
        graphs=graphs,
        frontend=fe,
    )
    msg = json_format.ParseDict(mc, pb.ModelContract())
    decoded = pb.ModelContract()
    decoded.ParseFromString(msg.SerializeToString())
    assert decoded.vocabulary == 0
    assert decoded.input_vocabulary == 250_002
    assert decoded.graphs[0].kind == pb.ENCODE
    assert decoded.graphs[0].outputs[0].kind == pb.SCORE_F32
    assert list(decoded.frontend.encode.pair_doc_prefix_tokens) == [2, 2]
    assert decoded.frontend.encode.allow_pretokenized is True


def test_encode_server_config_defaults_and_rejections():
    mc = contract.model_contract(
        vocabulary=0,
        input_vocabulary=250_002,
        page_tokens=0,
        graphs=[
            {
                "graph": "encode_b1_t64_p64",
                "kind": pb.ENCODE,
                "inputs": [],
                "outputs": [contract.output_binding("emb_out", pb.EMBEDDING_F32, default_variant=True)],
                "state": [],
                "state_rows_per_request": 0,
                "embedding_tables": [],
                "tuned_bindings": [],
            }
        ],
        frontend=contract.encode_frontend(single_prefix_tokens=[0], single_suffix_tokens=[2]),
    )
    cfg = encode_server_config(
        model_id="BAAI/bge-m3",
        identity="0" * 64,
        model_contract=mc,
        max_sequence_tokens=8192,
        frontend={"tokenizer": {}, "eos_token_ids": [], "prompt_encoder": pb.PROMPT_RAW_TEXT},
        assets={"tokenizer": {"path": "/tmp/tokenizer.json", "sha256": "0" * 64}},
        max_active=64,
        served_names=("bge-m3",),
    )
    assert cfg["pages"] == 0
    assert cfg["state_rows"] == 0
    assert cfg["snapshots"] == 0
    assert cfg["page_tokens"] == 0
    assert cfg["prefill_chunk_size"] == 0
    assert cfg["max_body_bytes"] == DEFAULT_ENCODE_MAX_BODY_BYTES == (32 << 20)
    assert cfg["max_active"] == 64
    assert cfg["served_names"] == ["bge-m3"]

    # Reject non-zero vocabulary, missing encode outputs, or iteration_bounds.
    bad_vocab = {**mc, "vocabulary": 100}
    with pytest.raises(ValueError, match="vocabulary"):
        encode_server_config(
            model_id="m",
            identity="0" * 64,
            model_contract=bad_vocab,
            max_sequence_tokens=512,
            frontend={},
            assets={},
        )
    bad_bounds = {**mc, "iteration_bounds": {"default_steps": 4, "min_steps": 1, "max_steps": 8}}
    with pytest.raises(ValueError, match="iteration_bounds"):
        encode_server_config(
            model_id="m",
            identity="0" * 64,
            model_contract=bad_bounds,
            max_sequence_tokens=512,
            frontend={},
            assets={},
        )
    with pytest.raises(ValueError, match="max_body_bytes"):
        encode_server_config(
            model_id="m",
            identity="0" * 64,
            model_contract=mc,
            max_sequence_tokens=512,
            frontend={},
            assets={},
            max_body_bytes=0,
        )


def test_encode_contract_rejects_vision_audio_and_codec_layout():
    encode_graph = {
        "graph": "encode_b1_t64_p64",
        "kind": pb.ENCODE,
        "inputs": [],
        "outputs": [contract.output_binding("emb_out", pb.EMBEDDING_F32, default_variant=True)],
        "state": [],
        "state_rows_per_request": 0,
        "embedding_tables": [],
        "tuned_bindings": [],
    }
    fe = contract.encode_frontend()

    # Fully disabled vision/audio payloads remain valid (matching Helios validate()).
    valid = contract.model_contract(
        vocabulary=0,
        input_vocabulary=1000,
        page_tokens=0,
        vision=dict(features_per_request=0, max_images=0, patches_per_feature=0, patch_capacities=[]),
        audio_input=contract.audio_input_capacity(sample_rate=0, channels=0, max_samples=0),
        graphs=[encode_graph],
        frontend=fe,
    )
    assert valid["vision"]["max_images"] == 0
    assert valid["audio_input"]["max_samples"] == 0

    # Partial disabled vision mapping is normalized with all required zero/empty fields.
    partial_disabled = contract.model_contract(
        vocabulary=0,
        input_vocabulary=1000,
        page_tokens=0,
        vision={"max_images": 0},
        graphs=[encode_graph],
        frontend=fe,
    )
    assert partial_disabled["vision"] == {
        "feature_slots": 0,
        "features_per_request": 0,
        "max_images": 0,
        "patches_per_feature": 0,
        "patch_capacities": [],
        "patch_features": 0,
    }

    for bad_vision in (
        dict(features_per_request=1, max_images=1, patches_per_feature=16, patch_capacities=[16]),
        dict(features_per_request=0, max_images=0, patches_per_feature=16, patch_capacities=[]),
        dict(max_images=0, unknown_field=0),
        dict(max_images=False),
        dict(max_images=-1),
        dict(max_images=None),
    ):
        with pytest.raises(ValueError, match="vision"):
            contract.model_contract(
                vocabulary=0,
                input_vocabulary=1000,
                page_tokens=0,
                vision=bad_vision,
                graphs=[encode_graph],
                frontend=fe,
            )
    for bad_audio in (
        contract.audio_input_capacity(sample_rate=16000, max_samples=16000),
        contract.audio_input_capacity(sample_rate=16000, channels=1, max_samples=0),
        dict(max_samples=0, unknown_field=0),
        dict(max_samples=False),
        dict(max_samples=-1),
        dict(max_samples=None),
    ):
        with pytest.raises(ValueError, match="audio_input"):
            contract.model_contract(
                vocabulary=0,
                input_vocabulary=1000,
                page_tokens=0,
                audio_input=bad_audio,
                graphs=[encode_graph],
                frontend=fe,
            )
    with pytest.raises(ValueError, match="zero-KV"):
        contract.model_contract(
            vocabulary=0,
            input_vocabulary=1000,
            page_tokens=0,
            codec_layout={"revision": 1, "fields": []},
            graphs=[encode_graph],
            frontend=fe,
        )


def test_encode_server_config_validates_every_graph_outputs_and_modalities():
    def _graph(name, outputs):
        return {
            "graph": name,
            "kind": pb.ENCODE,
            "inputs": [],
            "outputs": outputs,
            "state": [],
            "state_rows_per_request": 0,
            "embedding_tables": [],
            "tuned_bindings": [],
        }

    def _mc(graphs, **extra):
        base = contract.model_contract(
            vocabulary=0,
            input_vocabulary=1000,
            page_tokens=0,
            graphs=graphs,
            frontend=contract.encode_frontend(),
        )
        return {**base, **extra}

    emb = contract.output_binding("emb_out", pb.EMBEDDING_F32, default_variant=True)
    emb_b4 = contract.output_binding("emb_out", pb.EMBEDDING_F32)
    score = contract.output_binding("score_out", pb.SCORE_F32, default_variant=True)
    score_b4 = contract.output_binding("score_out", pb.SCORE_F32)

    # Consistent dual-head multi-bucket catalog is accepted (single catalog-wide default per kind).
    dual = encode_server_config(
        model_id="m",
        identity="0" * 64,
        model_contract=_mc([_graph("b1", [emb, score]), _graph("b4", [emb_b4, score_b4])]),
        max_sequence_tokens=512,
        frontend={},
        assets={},
    )
    assert len(dual["model_contract"]["graphs"]) == 2

    # Missing outputs on one bucket is rejected.
    with pytest.raises(ValueError, match="EMBEDDING_F32 or SCORE_F32"):
        encode_server_config(
            model_id="m",
            identity="0" * 64,
            model_contract=_mc([_graph("b1", [emb]), _graph("b4", [])]),
            max_sequence_tokens=512,
            frontend={},
            assets={},
        )

    # Mismatched output kinds across buckets is rejected.
    with pytest.raises(ValueError, match="identical"):
        encode_server_config(
            model_id="m",
            identity="0" * 64,
            model_contract=_mc([_graph("b1", [emb]), _graph("b4", [score])]),
            max_sequence_tokens=512,
            frontend={},
            assets={},
        )

    # Raw model_contract with vision=None or partial disabled vision is normalized to 6 disabled fields.
    for raw_vision in (None, {"max_images": 0}):
        normalized = encode_server_config(
            model_id="m",
            identity="0" * 64,
            model_contract=_mc([_graph("b1", [emb])], vision=raw_vision),
            max_sequence_tokens=512,
            frontend={},
            assets={},
        )
        assert normalized["model_contract"]["vision"] == {
            "feature_slots": 0,
            "features_per_request": 0,
            "max_images": 0,
            "patches_per_feature": 0,
            "patch_capacities": [],
            "patch_features": 0,
        }

    # Non-encode, non-mapping, unhashable, or float output kinds are rejected.
    for bad_outputs, expected_match in (
        ([emb, contract.output_binding("completion_records", pb.TEXT_TOKENS)], "exclusively"),
        ([emb, "not-a-mapping"], "mappings"),
        ([{"buffer": "emb_out", "kind": ["EMBEDDING_F32"]}], "string or integer"),
        ([{"buffer": "emb_out", "kind": float(pb.EMBEDDING_F32)}], "string or integer"),
    ):
        with pytest.raises(ValueError, match=expected_match):
            encode_server_config(
                model_id="m",
                identity="0" * 64,
                model_contract=_mc([_graph("b1", bad_outputs)]),
                max_sequence_tokens=512,
                frontend={},
                assets={},
            )

    # Empty or duplicate output buffer names within a graph are rejected.
    for bad_outputs in (
        [{"buffer": "", "kind": pb.EMBEDDING_F32}],
        [
            {"buffer": "shared_out", "kind": pb.EMBEDDING_F32},
            {"buffer": "shared_out", "kind": pb.SCORE_F32},
        ],
    ):
        with pytest.raises(ValueError, match="unique non-empty buffer names"):
            encode_server_config(
                model_id="m",
                identity="0" * 64,
                model_contract=_mc([_graph("b1", bad_outputs)]),
                max_sequence_tokens=512,
                frontend={},
                assets={},
            )

    # Non-bool default_variant is rejected.
    with pytest.raises(ValueError, match="default_variant must be a bool"):
        encode_server_config(
            model_id="m",
            identity="0" * 64,
            model_contract=_mc(
                [_graph("b1", [{"buffer": "emb_out", "kind": pb.EMBEDDING_F32, "default_variant": "false"}])]
            ),
            max_sequence_tokens=512,
            frontend={},
            assets={},
        )

    # Duplicate EMBEDDING_F32 or SCORE_F32 outputs in a single graph (including mixed str/int) are rejected.
    with pytest.raises(ValueError, match="at most one"):
        encode_server_config(
            model_id="m",
            identity="0" * 64,
            model_contract=_mc(
                [_graph("b1", [emb, {"buffer": "emb2", "kind": "EMBEDDING_F32"}])]
            ),
            max_sequence_tokens=512,
            frontend={},
            assets={},
        )
    with pytest.raises(ValueError, match="at most one"):
        encode_server_config(
            model_id="m",
            identity="0" * 64,
            model_contract=_mc(
                [_graph("b1", [score, {"buffer": "score2", "kind": "SCORE_F32"}])]
            ),
            max_sequence_tokens=512,
            frontend={},
            assets={},
        )

    # Duplicate catalog-wide default_variant for the same OutputKind is rejected.
    with pytest.raises(ValueError, match="default_variant"):
        encode_server_config(
            model_id="m",
            identity="0" * 64,
            model_contract=_mc([_graph("b1", [emb]), _graph("b4", [emb])]),
            max_sequence_tokens=512,
            frontend={},
            assets={},
        )

    # Enabled/malformed vision, audio_input, or cache.codec_layout passed in raw model_contract are rejected.
    for bad_extra, pattern in (
        ({"vision": {"max_images": 1}}, "vision"),
        ({"vision": {"max_images": 0, "unknown": 0}}, "vision"),
        ({"audio_input": {"max_samples": 16000}}, "audio_input"),
        ({"audio_input": {"max_samples": 0, "unknown": 0}}, "audio_input"),
        ({"cache": {"page_tokens": 0, "codec_layout": {"revision": 1, "fields": []}}}, "zero-KV"),
    ):
        with pytest.raises(ValueError, match=pattern):
            encode_server_config(
                model_id="m",
                identity="0" * 64,
                model_contract=_mc([_graph("b1", [emb])], **bad_extra),
                max_sequence_tokens=512,
                frontend={},
                assets={},
            )
