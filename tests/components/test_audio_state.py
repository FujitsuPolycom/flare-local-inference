# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Audio feature delivery remains scoped to request generations and token positions."""

from types import SimpleNamespace

import torch

from ignition.components.vision_state import AudioState, PrefillAudioInputs, PrefillVisionInputs, VisionState

_GEMMA4_AUDIO_PAYLOAD = dict(
    sample_rate_hz=16000,
    frame_length=320,
    hop_length=160,
    fft_length=512,
    n_mels=128,
    min_frequency=0.0,
    max_frequency=8000.0,
    mel_floor=1e-3,
    max_audio_tokens=750,
)


def test_prefill_audio_features_require_matching_generation_and_bounds():
    inputs = SimpleNamespace(
        token_ids=torch.tensor([7, 258881, 258881, 0]),
        row_slot_ids=torch.tensor([1]),
        row_generations=torch.tensor([12]),
    )
    prefill = PrefillAudioInputs.allocate(4, "cpu")
    state = AudioState(
        inputs,
        prefill,
        SimpleNamespace(capacity=2),
        audio_token=258881,
        features=8,
        hidden=4,
    )
    state.feature_slot.fill_(1)
    state.generation[1] = 12
    state.count[1] = 2
    prefill.audio_token_indices.copy_(torch.tensor([-1, 0, 1, -1]))
    lengths = torch.tensor([3])
    assert state.validate_prefill(inputs.token_ids, lengths)
    state.generation[1] = 11
    assert not state.validate_prefill(inputs.token_ids, lengths)
    state.generation[1] = 12
    prefill.audio_token_indices[2] = 2
    assert not state.validate_prefill(inputs.token_ids, lengths)
    prefill.audio_token_indices[2] = 1
    prefill.audio_token_indices[0] = 0
    assert not state.validate_prefill(inputs.token_ids, lengths)


def test_audio_injection_coexists_with_vision_injection_without_collision():
    inputs = SimpleNamespace(
        token_ids=torch.tensor([7, 99, 258881, 99, 258881]),
        row_slot_ids=torch.tensor([0]),
        row_generations=torch.tensor([5]),
    )
    v_prefill = PrefillVisionInputs.allocate(5, "cpu")
    a_prefill = PrefillAudioInputs.allocate(5, "cpu")
    v_state = VisionState(inputs, v_prefill, SimpleNamespace(capacity=2), image_token=99, features=4, hidden=4)
    a_state = AudioState(inputs, a_prefill, SimpleNamespace(capacity=2), audio_token=258881, features=4, hidden=4)
    v_state.feature_slot.fill_(0)
    a_state.feature_slot.fill_(1)
    v_state.generation[0] = 5
    a_state.generation[0] = 5
    v_state.count[0] = 2
    a_state.count[0] = 2
    v_state.arena[0, 0].fill_(10)
    v_state.arena[0, 1].fill_(20)
    a_state.arena[1, 0].fill_(30)
    a_state.arena[1, 1].fill_(40)
    v_prefill.vision_token_indices.copy_(torch.tensor([-1, 0, -1, 1, -1]))
    a_prefill.audio_token_indices.copy_(torch.tensor([-1, -1, 0, -1, 1]))
    lengths = torch.tensor([5])
    assert v_state.validate_prefill(inputs.token_ids, lengths)
    assert a_state.validate_prefill(inputs.token_ids, lengths)
    embedding = torch.ones((5, 4), dtype=torch.bfloat16)
    v_state.inject(inputs, embedding)
    a_state.inject(inputs, embedding)
    torch.testing.assert_close(
        embedding,
        torch.tensor([[1] * 4, [10] * 4, [30] * 4, [20] * 4, [40] * 4], dtype=torch.bfloat16),
    )


def test_audio_contract_and_graph_signature_round_trip():
    from google.protobuf import json_format
    from ignition.preparation import contract, execution, frontend, runtime_core_pb2 as p

    sig = execution.GraphSignature(
        kind="audio",
        batch_capacity=1,
        token_capacity=512,
        inputs=(
            "audio_slot",
            "audio_generation",
            "audio_feature_slot",
            "audio_mel_features",
            "audio_num_frames",
            "audio_num_features",
            "audio_feature_offset",
        ),
    )
    gc = contract.graph_contracts(
        {"audio_512": sig},
        {"audio": contract.audio_inputs(sig.inputs)},
        continuation=None,
    )
    assert len(gc) == 1
    assert gc[0]["kind"] == p.AUDIO
    assert {b["buffer"]: b["source"] for b in gc[0]["inputs"]} == {
        "audio_slot": p.REQUEST_SLOT,
        "audio_generation": p.REQUEST_GENERATION,
        "audio_feature_slot": p.AUDIO_FEATURE_SLOT,
        "audio_mel_features": p.AUDIO_TENSOR,
        "audio_num_frames": p.AUDIO_TENSOR,
        "audio_num_features": p.AUDIO_TENSOR,
        "audio_feature_offset": p.AUDIO_TENSOR,
    }
    fe = frontend.audio_settings("gemma4", _GEMMA4_AUDIO_PAYLOAD)
    pb_audio = json_format.ParseDict(fe, p.AudioSettings())
    assert pb_audio.gemma4.fft_length == 512
    assert pb_audio.gemma4.n_mels == 128
    assert pb_audio.gemma4.max_audio_tokens == 750

    from ignition.components.capacity import audio_capacity
    assert audio_capacity(8) == 4
    assert audio_capacity(8, 2) == 2
    assert audio_capacity(2) == 2


def test_prepared_feature_publication_binds_audio_and_vision_prefixes():
    from ignition.components.vision_delivery import PreparedFeaturePublication

    inputs = SimpleNamespace(
        token_ids=torch.tensor([7, 258881, 0, 0]),
        row_slot_ids=torch.tensor([0]),
        row_generations=torch.tensor([1]),
        audio_slot=torch.tensor([0], dtype=torch.int32),
        audio_generation=torch.tensor([1], dtype=torch.int64),
        audio_feature_offset=torch.tensor([3], dtype=torch.int32),
        vision_slot=torch.tensor([1], dtype=torch.int32),
        vision_generation=torch.tensor([2], dtype=torch.int64),
        vision_feature_offset=torch.tensor([5], dtype=torch.int32),
    )
    prefill = PrefillAudioInputs.allocate(4, "cpu")
    state = AudioState(inputs, prefill, SimpleNamespace(capacity=2), audio_token=258881, features=8, hidden=4)
    completion = SimpleNamespace(records=torch.zeros((2, 2, 24), dtype=torch.int64))
    audio_pub = PreparedFeaturePublication(state, inputs, completion, frame=1, sequence=2, prefix="audio")
    assert audio_pub._slot is inputs.audio_slot
    assert audio_pub._generation is inputs.audio_generation
    assert audio_pub._offset is inputs.audio_feature_offset
    vision_pub = PreparedFeaturePublication(state, inputs, completion, frame=1, sequence=2)
    assert vision_pub._slot is inputs.vision_slot
    assert vision_pub._generation is inputs.vision_generation
    assert vision_pub._offset is inputs.vision_feature_offset


def test_plan_language_model_only_honors_recipe_flag_without_vision_parameters():
    from dataclasses import dataclass, replace
    from ignition.declaration import Checkpoint, RankCosts, Recipe
    from ignition.parameters import RecipeParameters
    from ignition.planning import Gpu, Plan

    @dataclass(frozen=True)
    class AudioParameters(RecipeParameters):
        language_model_only: bool = False

    checkpoint = Checkpoint(
        alias="audio-test",
        repository="org/audio-test",
        revision="0" * 40,
        architecture="TestAudioForConditionalGeneration",
        stored_bytes=1 << 20,
        device_bytes=1 << 20,
    )
    ranks = {1: RankCosts(state_row_bytes=1024, page_bytes=4096, graph_bytes=1 << 20)}
    recipe = Recipe(
        name="audio_test",
        served_model_name="Audio-Test",
        checkpoints=(checkpoint,),
        context=4096,
        page_tokens=64,
        ranks=ranks,
        plain_ranks=ranks,
        prepare=lambda *a, **kw: None,
        usage=lambda *a, **kw: (),
        parameters=AudioParameters(
            tensor_parallel=1,
            max_concurrency=1,
            prefill_chunk=256,
            vision=None,
        ),
    )
    gpu = Gpu(0, "Test GPU", "GPU-0", 32 << 30, 31 << 30, (12, 0))
    plan_default = Plan(
        recipe=recipe,
        checkpoint=checkpoint,
        gpus=(gpu,),
        parameters=recipe.parameters,
        cache_target=1024,
        cache_states=2,
        pages=16,
        weights_bytes=1 << 20,
        graph_bytes=1 << 20,
    )
    from ignition.preparation.bootstrap import BasePreparationConfig, common_preparation_kwargs

    assert plan_default.parameters.vision is None
    assert not plan_default.language_model_only
    cfg_default = BasePreparationConfig(**common_preparation_kwargs(plan_default, kernel_cache=None, retain_graphs=False))
    assert not cfg_default.language_model_only

    plan_lm_only = replace(plan_default, parameters=replace(recipe.parameters, language_model_only=True))
    assert plan_lm_only.parameters.vision is None
    assert plan_lm_only.language_model_only
    cfg_lm_only = BasePreparationConfig(**common_preparation_kwargs(plan_lm_only, kernel_cache=None, retain_graphs=False))
    assert cfg_lm_only.language_model_only


def test_audio_compile_kinds_and_aot_priority_include_audio():
    import inspect
    from ignition.preparation import aot, capture, execution

    compile_kinds = inspect.signature(capture.capture_forwards).parameters["compile_kinds"].default
    assert "audio" in compile_kinds
    assert aot._COMPILE_KIND_WEIGHT["audio"] == aot._COMPILE_KIND_WEIGHT["vision"] == 1
    audio_sig = execution.GraphSignature(kind="audio", batch_capacity=1, token_capacity=1000, inputs=("audio_slot",))
    init_sig = execution.GraphSignature(kind="init", batch_capacity=1, token_capacity=1000, inputs=("token_ids",))
    assert aot._compile_priority_key("audio1000", audio_sig) < aot._compile_priority_key("init1000", init_sig)


def test_audio_signature_contract_frontend_and_capacity_negative_cases(tmp_path):
    import json
    import pytest
    from google.protobuf import json_format
    from ignition.components.capacity import audio_capacity
    from ignition.preparation import contract, execution, frontend, runtime_core_pb2 as p

    # B=1 prefill and mixed accept audio bindings; B>=2 packed prefill and terminal_prefill reject them.
    for sig_kwargs in (
        dict(kind="prefill", batch_capacity=1, token_capacity=64, inputs=("token_ids", "audio_token_indices", "audio_feature_slot")),
        dict(kind="mixed", batch_capacity=2, token_capacity=1, prefill_capacity=64, speculation_enabled=False, inputs=("token_ids", "prefill_row", "audio_token_indices", "audio_feature_slot")),
    ):
        execution.GraphSignature(**sig_kwargs)
    for bad_kind in ("prefill", "terminal_prefill"):
        for bad_input in ("audio_token_indices", "audio_feature_slot"):
            with pytest.raises(ValueError, match="packed prefill graphs do not support vision or audio inputs"):
                execution.GraphSignature(
                    kind=bad_kind,
                    batch_capacity=2,
                    token_capacity=64,
                    packed_token_capacity=128,
                    inputs=("token_ids", bad_input),
                )

    # model_contract(audio=...) round-trips through runtime_core_pb2.ModelContract.
    sig = execution.GraphSignature(kind="decode", batch_capacity=1, token_capacity=1, inputs=("token_ids",))
    mc_dict = contract.model_contract(
        vocabulary=32000,
        page_tokens=128,
        page_tables=(),
        regions=(),
        graphs=contract.graph_contracts({"decode_1": sig}, {"decode": []}, continuation=None),
        frontend={"assistant_marker": "assistant", "audio_preparation": p.GEMMA4_AUDIO_PREPARATION},
        audio={
            "feature_slots": 4,
            "features_per_request": 750,
            "max_clips": 4,
            "frames_per_feature": 4,
            "frame_capacities": [256, 1000, 3000],
            "mel_bins": 128,
        },
    )
    pb_mc = json_format.ParseDict(mc_dict, p.ModelContract())
    assert pb_mc.audio.feature_slots == 4
    assert list(pb_mc.audio.frame_capacities) == [256, 1000, 3000]
    assert pb_mc.frontend.audio_preparation == p.GEMMA4_AUDIO_PREPARATION

    # audio_settings / prepare_frontend negative cases.
    for profile, payload, match in (
        ("unknown", _GEMMA4_AUDIO_PAYLOAD, "unsupported audio preprocessing profile"),
        ("gemma4", "not-a-mapping", "mapping"),
        ("gemma4", {**_GEMMA4_AUDIO_PAYLOAD, "audio_ms_per_token": 40}, "unsupported gemma4 audio payload fields"),
        ("gemma4", {**_GEMMA4_AUDIO_PAYLOAD, "sample_rate_hz": 999, "max_frequency": 400.0}, "sample_rate_hz"),
        ("gemma4", {**_GEMMA4_AUDIO_PAYLOAD, "sample_rate_hz": 384_001}, "sample_rate_hz"),
        ("gemma4", {**_GEMMA4_AUDIO_PAYLOAD, "frame_length": 1, "fft_length": 1}, "fft_length"),
        ("gemma4", {**_GEMMA4_AUDIO_PAYLOAD, "fft_length": 131_072}, "fft_length"),
        ("gemma4", {**_GEMMA4_AUDIO_PAYLOAD, "n_mels": 1025}, "n_mels"),
        ("gemma4", {**_GEMMA4_AUDIO_PAYLOAD, "fft_length": 300}, "fft_length"),
        ("gemma4", {**_GEMMA4_AUDIO_PAYLOAD, "fft_length": 256}, "fft_length"),
        ("gemma4", {**_GEMMA4_AUDIO_PAYLOAD, "min_frequency": 8000.0, "max_frequency": 8000.0}, "frequency bounds"),
        ("gemma4", {**_GEMMA4_AUDIO_PAYLOAD, "mel_floor": float("nan")}, "frequency or mel_floor"),
        ("gemma4", {**_GEMMA4_AUDIO_PAYLOAD, "mel_floor": 0.0}, "mel_floor"),
    ):
        with pytest.raises(ValueError, match=match):
            frontend.audio_settings(profile, payload)  # type: ignore[arg-type]

    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>", "eos_token": "</s>"}))
    ok_fe = frontend.prepare_frontend(
        tmp_path,
        eos_token_ids=[1],
        audio={"gemma4": _GEMMA4_AUDIO_PAYLOAD},
    )
    assert ok_fe["audio"]["gemma4"]["max_audio_tokens"] == 750
    with pytest.raises(ValueError, match="exactly one profile"):
        frontend.prepare_frontend(tmp_path, eos_token_ids=[1], audio={})

    for bad_cap in (0, 9, True):
        with pytest.raises(ValueError, match="audio concurrency"):
            audio_capacity(8, bad_cap)  # type: ignore[arg-type]


def test_direct_packing_handles_audio_feature_bindings():
    import numpy as np
    from ignition.direct.packing import pack
    from ignition.preparation import runtime_core_pb2 as p

    layout = SimpleNamespace(
        capacity=1,
        execution_rows=1,
        eos=(),
        page_views={},
        state_row=lambda slot: slot,
        buffer_specs={
            "audio_feature_slot": (np.int32, (1,)),
            "audio_token_indices": (np.int32, (4,)),
        },
        bindings={
            "prefill_4": [
                {"buffer": "audio_feature_slot", "source": p.AUDIO_FEATURE_SLOT, "indexing": p.SCALAR, "value_offset": 0, "padding": -1},
                {"buffer": "audio_token_indices", "source": p.AUDIO_FEATURE_INDEX, "indexing": p.PACKED_TOKEN, "value_offset": 0, "padding": -1},
            ],
        },
    )
    lane = SimpleNamespace(
        request=SimpleNamespace(slot=0, generation=1, prompt=[10, 11, 12]),
        start=0,
        tokens=3,
    )
    step = SimpleNamespace(graph="prefill_4", kind="prefill", lanes=[lane])
    uploads = {name: np.frombuffer(data, dtype=np.int32).tolist() for name, _off, data in pack(layout, step)}
    assert uploads["audio_feature_slot"] == [-1]
    assert uploads["audio_token_indices"] == [-1, -1, -1]
