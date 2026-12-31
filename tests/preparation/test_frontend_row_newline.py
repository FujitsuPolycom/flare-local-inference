# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Ignition's row_newline ImageProcessorSpec wire payload validation."""

from __future__ import annotations

import copy
import pytest

from ignition.preparation.frontend import ImageProcessorSpec, image_settings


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
            "video_token_id": model.get("video_token_id"),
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
        "video_token_id": 120124,
        "vision_config": {
            "patch_size": 16,
            "spatial_merge_size": 2,
            "num_channels": 3,
            "max_image_size": 2048,
        },
    }
    return processor, model


def test_row_newline_validates_and_serializes_wire_payload():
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
            "video_token_id": 120124,
        }
    }


def test_row_newline_rejects_invalid_area_and_token_ids():
    processor, model = _row_newline_configs()
    spec = _row_newline_spec()

    bad_area = copy.deepcopy(processor)
    bad_area["image_processor"]["min_pixels"] = bad_area["image_processor"]["max_pixels"] + 1
    with pytest.raises(ValueError, match="resize area"):
        image_settings(bad_area, model, spec)

    bad_token = copy.deepcopy(model)
    bad_token["image_newline_token_id"] = -1
    with pytest.raises(ValueError, match="newline_token_id"):
        image_settings(processor, bad_token, spec)


def test_row_newline_rejects_missing_or_extra_payload_fields():
    processor, model = _row_newline_configs()
    missing_field = ImageProcessorSpec(
        profile="row_newline",
        extract=lambda _img, _m: {"min_pixels": 4096},
    )
    with pytest.raises(ValueError, match="unsupported row_newline image payload fields"):
        image_settings(processor, model, missing_field)
