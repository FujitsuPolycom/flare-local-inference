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
        "sliced_canvas",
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

def test_transcription_frontend_contract_validates_and_roundtrips_protobuf():
    from ignition.preparation import contract as c, runtime_core_pb2 as pb

    tf = c.transcription_frontend(
        prompt_template="audio:{{ 'P' * (audio_samples // 1280) }}{% if prompt %}{{ prompt }}{% endif %}",
        translation_prompt_template="translate:{{ 'P' * (audio_samples // 1280) }}",
        languages=("en", "zh"),
        default_language="en",
        default_max_tokens_per_second=12,
        default_max_tokens_offset=32,
    )
    msg = pb.TranscriptionFrontend(**tf)
    decoded = pb.TranscriptionFrontend()
    decoded.ParseFromString(msg.SerializeToString())
    assert decoded.prompt_template == tf["prompt_template"]
    assert decoded.translation_prompt_template == tf["translation_prompt_template"]
    assert list(decoded.languages) == ["en", "zh"]
    assert decoded.default_language == "en"
    assert decoded.default_max_tokens_per_second == 12
    assert decoded.default_max_tokens_offset == 32

    # Translation-only contract (empty prompt_template, nonempty translation_prompt_template) is valid.
    tl_only = c.transcription_frontend(translation_prompt_template="translate:{{ audio_samples }}")
    assert tl_only["prompt_template"] == ""
    assert tl_only["translation_prompt_template"] == "translate:{{ audio_samples }}"

    with pytest.raises(ValueError, match="prompt_template"):
        c.transcription_frontend()
    with pytest.raises(ValueError, match="prompt_template"):
        c.transcription_frontend(prompt_template="   ")
    with pytest.raises(ValueError, match="translation_prompt_template"):
        c.transcription_frontend(prompt_template="ok", translation_prompt_template="   ")
    with pytest.raises(ValueError, match="default_language"):
        c.transcription_frontend(prompt_template="ok", languages=("en",), default_language="fr")
    with pytest.raises(ValueError, match="default_language"):
        c.transcription_frontend(prompt_template="ok", default_language="en/us")
    with pytest.raises(ValueError, match="default_language"):
        c.transcription_frontend(prompt_template="ok", default_language="a" * 33)
    with pytest.raises(ValueError, match="uint32"):
        c.transcription_frontend(prompt_template="ok", default_max_tokens_per_second=-1)
    for bad_lang in ("auto", "none", "null", "en ", "中文"):
        with pytest.raises(ValueError):
            c.transcription_frontend(prompt_template="ok", languages=[bad_lang])
        with pytest.raises(ValueError):
            c.transcription_frontend(prompt_template="ok", default_language=bad_lang)


def test_audio_input_prepared_body_limit_raises_small_context_cap():
    from types import SimpleNamespace
    from ignition.cli.config import Configuration
    from ignition.cli.serve import (
        _BODY_BYTES_PER_TOKEN,
        _MAX_BODY_BYTES,
        _audio_input_body_bytes,
        _debug_serve_options,
        _server_options,
    )

    cfg = Configuration.load(None)
    model = SimpleNamespace(model_id="org/asr")
    recipe = SimpleNamespace(served_name=lambda _ckpt: "org/asr", image_bytes=0)
    checkpoint = SimpleNamespace(decode_weight_bytes=0)
    small_plan = SimpleNamespace(
        recipe=recipe,
        checkpoint=checkpoint,
        reserve_bytes=0,
        concurrency=2,
        max_images=0,
        declared_context=1024,
    )
    audio_prepared = SimpleNamespace(
        server_config={
            "model_contract": {
                "audio_input": {"sample_rate": 16000, "channels": 1, "max_samples": 480000},
                "frontend": {"transcription": {"prompt_template": "ok"}},
            }
        }
    )
    expected_small = 1024 * _BODY_BYTES_PER_TOKEN + (16 << 20)
    assert _audio_input_body_bytes(audio_prepared) == 16 << 20
    assert _server_options(cfg, model, small_plan)["max_body_bytes"] == 1024 * _BODY_BYTES_PER_TOKEN
    assert _server_options(cfg, model, small_plan, prepared=audio_prepared)["max_body_bytes"] == expected_small
    assert _debug_serve_options(cfg, model, small_plan, prepared=audio_prepared)["max_body_bytes"] == expected_small

    # Large audio_input max_samples scales headroom linearly above the 16 MiB floor, capped at 256 MiB.
    long_audio = SimpleNamespace(
        server_config={
            "model_contract": {
                "audio_input": {"sample_rate": 16000, "channels": 2, "max_samples": 4_000_000},
            }
        }
    )
    assert _audio_input_body_bytes(long_audio) == 4_000_000 * 2 * 8
    assert _server_options(cfg, model, small_plan, prepared=long_audio)["max_body_bytes"] == (
        1024 * _BODY_BYTES_PER_TOKEN + 4_000_000 * 2 * 8
    )

    from ignition.cli.rebuild import _rebuild_server_options

    manifest = {"recipe": "asr"}
    rebuilt_opts = _rebuild_server_options(cfg, model, small_plan, audio_prepared, manifest)
    assert rebuilt_opts["max_body_bytes"] == expected_small
    assert "api_key" not in rebuilt_opts
    assert rebuilt_opts["preparation_manifest"] == manifest

    huge_plan = SimpleNamespace(
        recipe=recipe,
        checkpoint=checkpoint,
        reserve_bytes=0,
        concurrency=2,
        max_images=0,
        declared_context=_MAX_BODY_BYTES,
    )
    assert _server_options(cfg, model, huge_plan, prepared=audio_prepared)["max_body_bytes"] == _MAX_BODY_BYTES

    plain_prepared = SimpleNamespace(server_config={"model_contract": {}})
    assert _audio_input_body_bytes(plain_prepared) == 0
    assert _server_options(cfg, model, small_plan, prepared=plain_prepared)["max_body_bytes"] == 1024 * _BODY_BYTES_PER_TOKEN


def test_hy_argument_tags_frontend_contract_roundtrip_and_delimiter_rejection():
    from google.protobuf import json_format
    from ignition.preparation import contract, runtime_core_pb2 as p

    assert p.HY_ARGUMENT_TAGS == 12
    fc_dict = contract.frontend(
        tools=p.HY_ARGUMENT_TAGS,
        reasoning_open="<think:opensource>",
        reasoning_close="</think:opensource>",
        terminal_markers=("<tool_calls:opensource>",),
        assistant_marker="<｜hy_middle:opensource｜>",
        message_end_markers=("<｜hy_end:opensource｜>",),
        prefix_boundary=None,
    )
    fc_proto = json_format.ParseDict(fc_dict, p.FrontendContract())
    fc_decoded = p.FrontendContract()
    fc_decoded.ParseFromString(fc_proto.SerializeToString())
    assert fc_decoded.tools.kind == p.HY_ARGUMENT_TAGS
    assert list(fc_decoded.reasoning.terminal_markers) == ["<tool_calls:opensource>"]

    for kwarg in (
        {"tool_open": "<tool_calls:opensource>"},
        {"tool_close": "</tool_calls:opensource>"},
        {"args_marker": "<arg_key:opensource>"},
        {"call_id_marker": "id="},
        {"terminal_markers": ("<tool_call>",)},
    ):
        with pytest.raises(ValueError):
            contract.frontend(
                tools=p.HY_ARGUMENT_TAGS,
                reasoning_open="<think:opensource>",
                reasoning_close="</think:opensource>",
                assistant_marker="<｜hy_middle:opensource｜>",
                message_end_markers=("<｜hy_end:opensource｜>",),
                prefix_boundary=None,
                **kwarg,
            )
