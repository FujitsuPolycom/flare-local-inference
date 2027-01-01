# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Ignition's row_newline ImageProcessorSpec wire payload validation and protobuf roundtrip."""

from __future__ import annotations

import copy
import json

import pytest
from google.protobuf import json_format

from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import (
    IMAGE_PROFILES,
    ImageProcessorSpec,
    PromptEncoder,
    image_settings,
    prepare_frontend,
)


def _row_newline_spec() -> ImageProcessorSpec:
    def _extract(image, model):
        vision = model["vision_config"]
        return {
            "min_pixels": image.get("min_pixels"),
            "max_pixels": image.get("max_pixels"),
            "patch_size": vision["patch_size"],
            "merge_size": vision["spatial_merge_size"],
            "position_side": vision["max_image_size"] // vision["patch_size"],
            "image_token_id": model.get("image_token_id"),
            "newline_token_id": model.get("image_newline_token_id"),
        }

    return ImageProcessorSpec(
        profile="row_newline",
        label="row-newline",
        image_processor_key="image_processor",
        image_processor_fields={
            "patch_size": 16,
            "merge_size": 2,
        },
        vision_fields={
            "patch_size": 16,
            "spatial_merge_size": 2,
            "num_channels": 3,
            "max_image_size": 2048,
        },
        extract=_extract,
    )


def _row_newline_configs():
    processor = {
        "image_processor": {
            "patch_size": 16,
            "merge_size": 2,
            "min_pixels": 4096,
            "max_pixels": 4_194_304,
        },
    }
    model = {
        "image_token_id": 120120,
        "image_newline_token_id": 120121,
        "vision_config": {
            "patch_size": 16,
            "spatial_merge_size": 2,
            "num_channels": 3,
            "max_image_size": 2048,
        },
    }
    return processor, model


def test_row_newline_validates_and_serializes_wire_payload():
    assert "row_newline" in IMAGE_PROFILES
    processor, model = _row_newline_configs()
    result = image_settings(processor, model, _row_newline_spec())
    assert result == {
        "row_newline": {
            "min_pixels": 4096,
            "max_pixels": 4_194_304,
            "patch_size": 16,
            "merge_size": 2,
            "position_side": 128,
            "image_token_id": 120120,
            "newline_token_id": 120121,
        }
    }


def test_row_newline_rejects_invalid_area_and_token_ids():
    processor, model = _row_newline_configs()
    spec = _row_newline_spec()

    bad_area = copy.deepcopy(processor)
    bad_area["image_processor"]["min_pixels"] = (
        bad_area["image_processor"]["max_pixels"] + 1
    )
    with pytest.raises(ValueError, match="resize area"):
        image_settings(bad_area, model, spec)

    bad_token = copy.deepcopy(model)
    bad_token["image_newline_token_id"] = -1
    with pytest.raises(ValueError, match="newline_token_id"):
        image_settings(processor, bad_token, spec)

    colliding_tokens = copy.deepcopy(model)
    colliding_tokens["image_newline_token_id"] = colliding_tokens["image_token_id"]
    with pytest.raises(ValueError, match="distinct"):
        image_settings(processor, colliding_tokens, spec)

    for field, bad_value, pattern in [
        ("patch_size", 65, "patch_size"),
        ("merge_size", 17, "merge_size"),
        ("position_side", 3_037_000_500, "position_side"),
    ]:
        bad_geom = ImageProcessorSpec(
            profile="row_newline",
            extract=lambda _img, _m, f=field, v=bad_value: {
                "min_pixels": 4096,
                "max_pixels": 4_194_304,
                "patch_size": 16,
                "merge_size": 2,
                "position_side": 128,
                "image_token_id": 120120,
                "newline_token_id": 120121,
                f: v,
            },
        )
        with pytest.raises(ValueError, match=pattern):
            image_settings(processor, model, bad_geom)


def test_row_newline_rejects_missing_or_extra_payload_fields():
    processor, model = _row_newline_configs()
    missing_field = ImageProcessorSpec(
        profile="row_newline",
        extract=lambda _img, _m: {"min_pixels": 4096},
    )
    with pytest.raises(
        ValueError, match="unsupported row_newline image payload fields"
    ):
        image_settings(processor, model, missing_field)


def test_row_newline_protobuf_roundtrip(tmp_path):
    assert p.ROW_NEWLINE_IMAGE_PREPARATION == 14
    assert p.ROW_NEWLINE_IMAGE_LAYOUT == 13

    processor, model = _row_newline_configs()
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|im_end|>"})
    )
    (tmp_path / "chat_template.jinja").write_text(
        "{%- mark -%}{{ messages[0].content }}"
    )
    (tmp_path / "config.json").write_text(json.dumps(model))
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor))

    prepared = prepare_frontend(
        tmp_path,
        eos_token_ids=[1],
        image_spec=_row_newline_spec(),
        prompt_encoder=PromptEncoder.PROMPT_JINJA,
    )
    proto = json_format.ParseDict(prepared, p.FrontendSettings())
    decoded = p.FrontendSettings()
    decoded.ParseFromString(proto.SerializeToString())
    assert decoded.image.WhichOneof("profile") == "row_newline"
    cfg = decoded.image.row_newline
    assert cfg.min_pixels == 4096
    assert cfg.max_pixels == 4_194_304
    assert cfg.patch_size == 16
    assert cfg.merge_size == 2
    assert cfg.position_side == 128
    assert cfg.image_token_id == 120120
    assert cfg.newline_token_id == 120121

    fc = p.FrontendContract(
        image_preparation=p.ROW_NEWLINE_IMAGE_PREPARATION,
        image_layout=p.ROW_NEWLINE_IMAGE_LAYOUT,
        position_dimensions=3,
    )
    fc_decoded = p.FrontendContract()
    fc_decoded.ParseFromString(fc.SerializeToString())
    assert fc_decoded.image_preparation == p.ROW_NEWLINE_IMAGE_PREPARATION
    assert fc_decoded.image_layout == p.ROW_NEWLINE_IMAGE_LAYOUT
    assert fc_decoded.position_dimensions == 3
