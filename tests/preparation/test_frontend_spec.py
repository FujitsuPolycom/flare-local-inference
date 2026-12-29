# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipe-owned ImageProcessorSpec contracts and Helios ImageSettings wire validation."""

import json
import pytest

from ignition.preparation.frontend import (
    IMAGE_PROFILES,
    ImageProcessorSpec,
    PromptEncoder,
    image_settings,
    prepare_frontend,
)


def test_image_processor_spec_validates_fields_and_extracts_payload():
    spec = ImageProcessorSpec(
        profile="qwen",
        label="",
        processor_fields={"processor_class": "ExampleProcessor"},
        image_processor_fields={"patch_size": 16},
        image_processor_optional_fields={"do_resize": True},
        size_fields={"shortest_edge": 65536, "longest_edge": 16777216},
        model_types=("example_v1",),
        vision_fields={"patch_size": 16},
        extract=lambda image, model: {
            "min_pixels": 65536,
            "max_pixels": 16777216,
            "position_side": 48,
            "image_token_id": model["image_token_id"],
            "video_token_id": model["video_token_id"],
        },
    )
    processor = {
        "processor_class": "ExampleProcessor",
        "patch_size": 16,
        "size": {"shortest_edge": 65536, "longest_edge": 16777216},
    }
    model = {
        "model_type": "example_v1",
        "image_token_id": 100,
        "video_token_id": 101,
        "vision_config": {"patch_size": 16},
    }
    assert image_settings(processor, model, spec) == {
        "qwen": {
            "min_pixels": 65536,
            "max_pixels": 16777216,
            "position_side": 48,
            "image_token_id": 100,
            "video_token_id": 101,
        }
    }
    with pytest.raises(ValueError, match="model_type"):
        image_settings(processor, {**model, "model_type": "other"}, spec)
    with pytest.raises(ValueError, match="do_resize"):
        image_settings({**processor, "do_resize": False}, model, spec)
    with pytest.raises(TypeError, match="ImageProcessorSpec"):
        image_settings(processor, model, "qwen")


def test_prepare_frontend_uses_spec_default_preprocessor_and_rejects_raw_strings(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<eos>"}))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "grid_model", "vision_config": {"patch": 20}}))
    (tmp_path / "processor_config.json").write_text(json.dumps({
        "processor_class": "GridProcessor",
        "image_processor": {"size": {"height": 40, "width": 40}},
    }))
    spec = ImageProcessorSpec(
        profile="padded_grid",
        label="padded-grid",
        processor_fields={"processor_class": "GridProcessor"},
        image_processor_key="image_processor",
        image_processor_fields={"size": {"height": 40, "width": 40}},
        image_processor_exact_keys=True,
        model_types=("grid_model",),
        vision_fields={"patch": 20},
        default_preprocessor="processor_config.json",
    )
    result = prepare_frontend(tmp_path, eos_token_ids=[7], image_spec=spec)
    assert result["image"] == {"padded_grid": {}}
    with pytest.raises(TypeError, match="ImageProcessorSpec"):
        prepare_frontend(tmp_path, eos_token_ids=[7], image_spec="padded_grid")
    with pytest.raises(ValueError, match="differs from the prompt encoder"):
        prepare_frontend(tmp_path, eos_token_ids=[7], prompt_encoder=PromptEncoder.DEEPSEEK_V4, image_spec=spec)


def test_image_processor_spec_rejects_unknown_profile_and_invalid_mimo_payload():
    with pytest.raises(ValueError, match="unsupported image preprocessing profile"):
        ImageProcessorSpec(profile="unknown_profile")
    assert {
        "padded_grid", "glm", "radio", "moonvit", "deepseek_row_major",
        "deepseek4", "qwen", "mimo", "area_budget", "max_side_patch_merge",
    } == IMAGE_PROFILES
    bad_mimo = ImageProcessorSpec(
        profile="mimo",
        extract=lambda image, model: {
            "min_pixels": 100,
            "max_pixels": 50,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
        },
    )
    with pytest.raises(ValueError, match="resize area"):
        image_settings({}, {}, bad_mimo)


def test_video_input_settings_validation_and_protobuf_roundtrip(tmp_path):
    from google.protobuf import json_format
    from ignition.preparation import runtime_core_pb2 as p
    from ignition.preparation.frontend import VideoFraming, VideoInputSpec, prepare_frontend, video_settings

    spec = VideoInputSpec(
        temporal_patch_size=2,
        fps=2.0,
        min_frames=4,
        max_frames=768,
        min_pixels=65536,
        max_pixels=786432,
        framing="timestamped_bracketed",
    )
    payload = video_settings(spec)
    assert payload == {
        "temporal_patch_size": 2,
        "chunk_frames": 2,
        "fps": 2.0,
        "min_frames": 4,
        "max_frames": 768,
        "min_pixels": 65536,
        "max_pixels": 786432,
        "framing": int(p.TIMESTAMPED_BRACKETED_VIDEO_FRAMING),
    }

    # Multi-frame chunk spec (for example MoonViT3D temporal_patch_size=1, chunk_frames=4).
    chunked = video_settings(
        VideoInputSpec(
            temporal_patch_size=1,
            chunk_frames=4,
            fps=1.0,
            min_frames=4,
            max_frames=64,
            min_pixels=65536,
            max_pixels=524288,
            framing="contiguous",
        )
    )
    assert chunked["temporal_patch_size"] == 1
    assert chunked["chunk_frames"] == 4
    assert chunked["framing"] == int(p.CONTIGUOUS_VIDEO_FRAMING)

    msg = json_format.ParseDict(payload, p.VideoInputSettings())
    decoded = p.VideoInputSettings.FromString(msg.SerializeToString())
    assert decoded == msg

    # Verify prepare_frontend attaches FrontendSettings.video cleanly alongside any image_spec.
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<eos>"}))
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "example_v1", "image_token_id": 248056, "video_token_id": 248057})
    )
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({}))
    image_spec = ImageProcessorSpec(
        profile="qwen",
        extract=lambda _img, m: {
            "min_pixels": 65536,
            "max_pixels": 16777216,
            "position_side": 48,
            "image_token_id": m["image_token_id"],
            "video_token_id": m["video_token_id"],
        },
    )
    prepared = prepare_frontend(tmp_path, eos_token_ids=[1], image_spec=image_spec, video_spec=spec)
    assert prepared["video"] == payload
    fe_msg = json_format.ParseDict(prepared, p.FrontendSettings())
    fe_rt = p.FrontendSettings.FromString(fe_msg.SerializeToString())
    assert fe_rt.video == msg

    with pytest.raises(ValueError, match="video_spec requires image_spec"):
        prepare_frontend(tmp_path, eos_token_ids=[1], video_spec=spec)

    tokens = p.ImageTokenLayout(feature_token=248056, video_feature_token=248057)
    decoded_tokens = p.ImageTokenLayout.FromString(tokens.SerializeToString())
    assert decoded_tokens.feature_token == 248056
    assert decoded_tokens.video_feature_token == 248057

    # VideoFraming IntEnum members (both explicit and default) and exact int values normalize cleanly.
    enum_spec = VideoInputSpec(
        temporal_patch_size=2,
        fps=2.0,
        min_frames=4,
        max_frames=768,
        min_pixels=65536,
        max_pixels=786432,
        framing=VideoFraming.TIMESTAMPED_BRACKETED_VIDEO_FRAMING,
    )
    assert video_settings(enum_spec) == payload
    default_enum_spec = VideoInputSpec(
        temporal_patch_size=2,
        fps=2.0,
        min_frames=4,
        max_frames=768,
        min_pixels=65536,
        max_pixels=786432,
    )
    assert default_enum_spec.framing is VideoFraming.CONTIGUOUS_VIDEO_FRAMING
    assert video_settings(default_enum_spec)["framing"] == int(p.CONTIGUOUS_VIDEO_FRAMING)
    assert video_settings({**payload, "framing": VideoFraming.CONTIGUOUS_VIDEO_FRAMING})["framing"] == int(
        p.CONTIGUOUS_VIDEO_FRAMING
    )
    assert video_settings({**payload, "framing": VideoFraming.TIMESTAMPED_BRACKETED_VIDEO_FRAMING})["framing"] == int(
        p.TIMESTAMPED_BRACKETED_VIDEO_FRAMING
    )
    assert video_settings({**payload, "framing": 1})["framing"] == int(p.CONTIGUOUS_VIDEO_FRAMING)
    assert video_settings({**payload, "framing": 2})["framing"] == int(p.TIMESTAMPED_BRACKETED_VIDEO_FRAMING)

    base = dict(payload)
    for overrides, match in (
        ({"temporal_patch_size": 3}, "temporal_patch_size"),
        ({"chunk_frames": 3}, "chunk_frames"),
        ({"fps": 0.0}, "video fps"),
        ({"min_frames": 8, "max_frames": 4}, "video frame bounds"),
        ({"min_pixels": 1000, "max_pixels": 500}, "video pixel bounds"),
        ({"framing": "bogus"}, "video framing"),
        ({"framing": True}, "video framing"),
        ({"framing": False}, "video framing"),
        ({"framing": 0}, "video framing"),
        ({"framing": 3}, "video framing"),
    ):
        with pytest.raises(ValueError, match=match):
            video_settings({**base, **overrides})


def test_vision_state_validate_prefill_accepts_image_and_video_placeholders():
    from types import SimpleNamespace
    import torch
    from ignition.components.vision_state import PrefillVisionInputs, VisionState

    inputs = SimpleNamespace(
        token_ids=torch.zeros(4, dtype=torch.int64),
        row_slot_ids=torch.tensor([0], dtype=torch.int32),
        row_generations=torch.tensor([7], dtype=torch.int64),
    )
    requests = SimpleNamespace(capacity=2)
    prefill = PrefillVisionInputs.allocate(4, "cpu")
    state = VisionState(
        inputs,
        prefill,
        requests,
        image_token=248056,
        video_token=248057,
        features=8,
        hidden=4,
        image_slots=1,
    )
    assert state.vision_tokens == (248056, 248057)
    state.feature_slot.fill_(0)
    state.generation[0] = 7
    state.count[0] = 2
    prefill.vision_token_indices.copy_(torch.tensor([-1, 0, 1, -1], dtype=torch.int32))
    lengths = torch.tensor([4], dtype=torch.int32)

    mixed_tokens = torch.tensor([11, 248056, 248057, 12], dtype=torch.int64)
    assert state.validate_prefill(mixed_tokens, lengths).item()

    video_only_tokens = torch.tensor([11, 248057, 248057, 12], dtype=torch.int64)
    assert state.validate_prefill(video_only_tokens, lengths).item()

    wrong_token = torch.tensor([11, 248056, 999, 12], dtype=torch.int64)
    assert not state.validate_prefill(wrong_token, lengths).item()

    # Unified image/video placeholder token deduplicates cleanly.
    shared = VisionState(
        inputs,
        prefill,
        requests,
        image_token=163605,
        video_token=163605,
        features=8,
        hidden=4,
        image_slots=1,
    )
    assert shared.vision_tokens == (163605,)


def test_video_input_spec_validates_checkpoint_video_processor_fields(tmp_path):
    from ignition.preparation.frontend import VideoFraming, VideoInputSpec, video_settings

    with pytest.raises(TypeError, match="label must be a string"):
        VideoInputSpec(
            temporal_patch_size=2,
            fps=2.0,
            min_frames=2,
            max_frames=64,
            min_pixels=1024,
            max_pixels=4096,
            label=123,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="video_processor_key must be a string or None"):
        VideoInputSpec(
            temporal_patch_size=2,
            fps=2.0,
            min_frames=2,
            max_frames=64,
            min_pixels=1024,
            max_pixels=4096,
            video_processor_key=123,  # type: ignore[arg-type]
        )

    nested_spec = VideoInputSpec(
        temporal_patch_size=2,
        chunk_frames=2,
        fps=2.0,
        min_frames=2,
        max_frames=128,
        min_pixels=25088,
        max_pixels=401408,
        framing=VideoFraming.TIMESTAMPED_BRACKETED_VIDEO_FRAMING,
        label="example",
        video_processor_key="video_processor",
        video_processor_fields={
            "video_processor_type": "ExampleVideoProcessor",
            "patch_size": 14,
            "temporal_patch_size": 2,
            "fps": 2.0,
            "image_mean": [0.5, 0.5, 0.5],
        },
        video_processor_optional_fields={
            "do_rescale": True,
            "rescale_factor": 1.0,
        },
    )
    processor_config = {
        "processor_class": "ExampleProcessor",
        "image_processor": {"patch_size": 14},
        "video_processor": {
            "video_processor_type": "ExampleVideoProcessor",
            "patch_size": 14,
            "temporal_patch_size": 2,
            "fps": 2,
            "image_mean": [0.5, 0.5, 0.5],
            "do_rescale": True,
        },
    }

    # Optional fields omitted in checkpoint config pass; int 2 matches float 2.0.
    payload = video_settings(nested_spec, processor_config=processor_config)
    assert payload["fps"] == 2.0
    assert payload["framing"] == int(VideoFraming.TIMESTAMPED_BRACKETED_VIDEO_FRAMING)

    # prepare_frontend passes the loaded processor config to video_settings.
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<eos>"}))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "example_v1"}))
    (tmp_path / "processor_config.json").write_text(json.dumps(processor_config))
    image_spec = ImageProcessorSpec(
        profile="padded_grid",
        label="example",
        processor_fields={"processor_class": "ExampleProcessor"},
        image_processor_key="image_processor",
        image_processor_fields={"patch_size": 14},
        default_preprocessor="processor_config.json",
    )
    prepared = prepare_frontend(tmp_path, eos_token_ids=[1], image_spec=image_spec, video_spec=nested_spec)
    assert prepared["video"] == payload

    # Missing or non-mapping video_processor section fails closed.
    with pytest.raises(ValueError, match="unsupported example video processor fields"):
        video_settings(nested_spec, processor_config={"processor_class": "ExampleProcessor"})
    with pytest.raises(ValueError, match="unsupported example video processor fields"):
        video_settings(nested_spec, processor_config={"video_processor": ["not-a-mapping"]})

    # Required and present optional field drift fails closed.
    for key, bad_value in (
        ("video_processor_type", "OtherVideoProcessor"),
        ("patch_size", 16),
        ("fps", 4),
        ("do_rescale", False),
        ("rescale_factor", True),
    ):
        drifted = {
            **processor_config,
            "video_processor": {**processor_config["video_processor"], key: bad_value},
        }
        with pytest.raises(ValueError, match=f"unsupported example video processor {key}"):
            video_settings(nested_spec, processor_config=drifted)

    # Top-level video_processor_key=None validates directly against processor_config.
    flat_spec = VideoInputSpec(
        temporal_patch_size=2,
        fps=1.0,
        min_frames=2,
        max_frames=32,
        min_pixels=1024,
        max_pixels=4096,
        video_processor_fields={"fps": 1.0, "temporal_patch_size": 2},
    )
    assert video_settings(flat_spec, processor_config={"fps": 1, "temporal_patch_size": 2})["fps"] == 1.0
    with pytest.raises(ValueError, match="unsupported video processor fps"):
        video_settings(flat_spec, processor_config={"fps": True, "temporal_patch_size": 2})


def test_expected_rejects_bool_for_float_expectations():
    # _expected is shared across image_settings and video_settings; bool must never satisfy float.
    spec = ImageProcessorSpec(
        profile="padded_grid",
        label="float-check",
        image_processor_fields={"rescale_factor": 1.0, "zero_offset": 0.0},
    )
    assert image_settings({"rescale_factor": 1, "zero_offset": 0}, {}, spec) == {"padded_grid": {}}
    assert image_settings({"rescale_factor": 1.0, "zero_offset": 0.0}, {}, spec) == {"padded_grid": {}}
    with pytest.raises(ValueError, match="unsupported float-check image processor rescale_factor"):
        image_settings({"rescale_factor": True, "zero_offset": 0.0}, {}, spec)
    with pytest.raises(ValueError, match="unsupported float-check image processor zero_offset"):
        image_settings({"rescale_factor": 1.0, "zero_offset": False}, {}, spec)
