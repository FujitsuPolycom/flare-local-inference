# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipe-free planning, ParameterGroup hooks, and PreparationManifest serialization."""

from dataclasses import dataclass, replace
import json
import pickle
from types import MappingProxyType, SimpleNamespace

import pytest
from google.protobuf import json_format

from ignition import planning
from ignition.declaration import Checkpoint, RankCosts, Recipe, SamplingDefaults
from ignition.errors import CapacityError, UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    param,
)
from ignition.preparation import rebuild_manifest, runtime_core_pb2 as proto

GIB = 1 << 30
MIB = 1 << 20
DRAFTING = SpeculationParameters(draft_tokens=3, max_draft_tokens=7)


@dataclass(frozen=True)
class ToyPrecisionGroup(ParameterGroup):
    """Fixture group exercising TARGET_WEIGHT + DRAFT_WEIGHT manifest emission."""

    online_mxfp8: bool = param(
        False,
        flag="--toy-mxfp8",
        scope=ParameterScope.TARGET_WEIGHT,
        help="enable toy MXFP8 conversion",
    )
    mxfp8_scope: str = param(
        "all",
        flag="--toy-mxfp8-scope",
        choices=("all", "partial"),
        scope=ParameterScope.TARGET_WEIGHT,
        help="toy conversion scope",
    )

    def manifest_parameters(self, context: ParameterContext):
        entries = super().manifest_parameters(context)
        root = context.root
        if (root is not None and root.speculation is not None
                and root.speculation.method == "dflash2"
                and self.online_mxfp8 and self.mxfp8_scope == "all"):
            entries.append(("speculation.draft_body_quantization", ParameterScope.DRAFT_WEIGHT, "mxfp8"))
        return entries


@dataclass(frozen=True)
class ToyShardingParameters(RecipeParameters):
    """Fixture subclass exercising world-size filtering and replicated weight charges."""

    sharded_prefill: bool = param(
        False,
        flag="--sharded-prefill",
        scope=ParameterScope.DEPLOYMENT,
        help="enable toy row-sharded prefill",
    )
    sharded_attention: bool = param(
        False,
        flag="--sharded-attention",
        scope=ParameterScope.DEPLOYMENT,
        help="enable toy row-sharded attention",
    )
    precision: ToyPrecisionGroup | None = None
    sharded_world_sizes: tuple[int, ...] = ()
    replicated_bytes_per_layer: int = 0

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        if self.sharded_prefill:
            return tuple(size for size in sizes if size in self.sharded_world_sizes)
        return sizes

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.sharded_attention and not self.sharded_prefill:
            raise UsageError("--sharded-attention requires --sharded-prefill")
        if self.sharded_attention and self.replicated_bytes_per_layer <= 0:
            raise UsageError(f"--sharded-attention is not supported by {context.alias}")
        if self.sharded_prefill:
            if not self.sharded_world_sizes:
                raise UsageError(f"--sharded-prefill is not supported by {context.alias}")
            if context.world_size is not None:
                if context.world_size < 2:
                    raise UsageError("--sharded-prefill requires tensor parallelism")
                if context.world_size not in self.sharded_world_sizes:
                    supported = ", ".join(map(str, self.sharded_world_sizes))
                    raise UsageError(
                        f"--sharded-prefill is not supported at TP{context.world_size} for {context.alias};"
                        f" supported tensor-parallel sizes: {supported}"
                    )
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("--sharded-prefill is not qualified on SM103; select SM120 or SM121 GPUs")

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if self.sharded_attention and context.world_size and context.world_size >= 2:
            prompt_lp = bool(self.prompt_logprobs and self.prompt_logprobs.enabled)
            mtp_only = bool(self.speculation and self.speculation.mtp_only)
            layers = {(False, False): 17, (False, True): 19, (True, False): 37, (True, True): 35}[(prompt_lp, mtp_only)]
            return weights_bytes + layers * self.replicated_bytes_per_layer
        return weights_bytes


def _recipe(name="fixture", *, device_gib=60, ranks=(1, 2, 4), parameters=None):
    params = (
        ToyShardingParameters(
            max_concurrency=4, max_concurrency_limit=64, prefill_chunk=4096,
            speculation=DRAFTING, prompt_logprobs=PromptLogprobsParameters(),
        )
        if parameters is None
        else parameters
    )
    checkpoint = Checkpoint(
        alias=f"{name}-alias",
        repository=f"example/{name}",
        revision="ab12cd34" + "0" * 32,
        architecture="FixtureForCausalLM",
        stored_bytes=device_gib * GIB,
        device_bytes=device_gib * GIB,
        draft_bytes=2 * GIB if params.speculation is not None else 0,
    )
    return Recipe(
        name=name,
        served_model_name=name,
        checkpoints=(checkpoint,),
        context=262144,
        page_tokens=64,
        parameters=params,
        ranks=MappingProxyType({size: RankCosts(100 * MIB // size, 2 * MIB // size, 4 * GIB) for size in ranks}),
        plain_ranks=MappingProxyType(
            {size: RankCosts(80 * MIB // size, 3 * MIB // (2 * size), 3 * GIB) for size in ranks}
            if params.speculation is not None else {}
        ),
        prepare=lambda *args, **kwargs: None,
        usage=lambda prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
    )


def _gpu(index, free_gib=95, capability=(12, 0)):
    return planning.Gpu(index, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{index:04d}",
                        96 * GIB, int(free_gib * GIB), capability)


def test_custom_parameter_hooks_validation_automatic_sizing_and_manifest(monkeypatch):
    monkeypatch.setattr("ignition.preparation.source_identity.source_identity", lambda: "test-source")
    unsupported = _recipe("plain", ranks=(1, 2, 4), parameters=ToyShardingParameters(
        max_concurrency=4, speculation=DRAFTING, sharded_world_sizes=(),
    ))
    supported = _recipe("sharded", ranks=(1, 2, 4), parameters=ToyShardingParameters(
        max_concurrency=4, speculation=DRAFTING, sharded_world_sizes=(2, 4),
    ))
    tp34 = _recipe("tp34", ranks=(3, 4), parameters=ToyShardingParameters(
        max_concurrency=4, speculation=DRAFTING, sharded_world_sizes=(4,),
    ))

    pair_gpus = (_gpu(0), _gpu(1))
    ordinary = planning.plan(supported, supported.checkpoints[0], pair_gpus, selected=(0, 1))
    sharded_params = replace(supported.parameters, sharded_prefill=True)
    sharded = planning.plan(supported, supported.checkpoints[0], pair_gpus, selected=(0, 1), parameters=sharded_params)
    assert not ordinary.parameters.sharded_prefill
    assert sharded.parameters.sharded_prefill
    assert sharded.to_dict()["sharded_prefill"] is True
    assert replace(sharded, parameters=replace(sharded.parameters, sharded_prefill=False)) == ordinary

    fitted = planning.fit(supported, supported.checkpoints[0], pair_gpus, parameters=sharded_params)
    assert fitted.parameters.sharded_prefill

    for candidate in (ordinary, sharded, fitted):
        manifest = rebuild_manifest.from_plan(SimpleNamespace(directory=None), candidate)
        assert ("--sharded-prefill" in manifest["reproduction_args"]) == candidate.parameters.sharded_prefill
        encoded = json_format.ParseDict(manifest, proto.PreparationManifest())
        decoded = proto.PreparationManifest.FromString(encoded.SerializeToString())
        keys = [parameter.key for parameter in decoded.parameters]
        assert keys == sorted(keys) and len(keys) == len(set(keys))
        by_key = {parameter.key: parameter for parameter in decoded.parameters}
        assert by_key["sharded_prefill"].scope == proto.PREPARATION_PARAMETER_SCOPE_DEPLOYMENT
        assert by_key["sharded_prefill"].value.bool_value == candidate.parameters.sharded_prefill
        assert by_key["speculation.has_draft"].scope == proto.PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT
        assert by_key["speculation.has_draft"].value.bool_value is True
        # Unrelated parameters absent from this recipe are never emitted.
        assert "mla_compute_mode" not in by_key
        assert "online_mxfp8" not in by_key

    with pytest.raises(UsageError, match="--sharded-prefill is not supported by plain-alias"):
        planning.plan(unsupported, unsupported.checkpoints[0], pair_gpus, selected=(0, 1),
                      parameters=replace(unsupported.parameters, sharded_prefill=True))

    with pytest.raises(UsageError, match="--sharded-prefill requires tensor parallelism"):
        planning.plan(supported, supported.checkpoints[0], (_gpu(0),), selected=(0,), parameters=sharded_params)
    with pytest.raises(UsageError, match="--sharded-prefill requires tensor parallelism"):
        planning.plan(tp34, tp34.checkpoints[0], tuple(_gpu(i) for i in range(4)), selected=(0,),
                      parameters=replace(tp34.parameters, sharded_prefill=True))

    four_gpus = tuple(_gpu(i) for i in range(4))
    tp34_sharded = replace(tp34.parameters, sharded_prefill=True)
    with pytest.raises(UsageError, match="--sharded-prefill is not supported at TP3 for tp34-alias; supported tensor-parallel sizes: 4"):
        planning.plan(tp34, tp34.checkpoints[0], four_gpus[:3], selected=(0, 1, 2), parameters=tp34_sharded)
    auto_tp4 = planning.plan(tp34, tp34.checkpoints[0], four_gpus, selected=None, parameters=tp34_sharded)
    assert auto_tp4.world_size == 4 and auto_tp4.parameters.sharded_prefill
    with pytest.raises(CapacityError, match="tp34-alias needs 4"):
        planning.plan(tp34, tp34.checkpoints[0], four_gpus[:3], selected=None, parameters=tp34_sharded)

    with pytest.raises(UsageError, match="SM103"):
        planning.plan(supported, supported.checkpoints[0], (_gpu(0, 95, (10, 3)), _gpu(1, 95, (10, 3))),
                      selected=(0, 1), parameters=sharded_params)


def test_preparation_manifest_resolves_scopes_and_heliopause_round_trip(monkeypatch):
    monkeypatch.setattr("ignition.preparation.source_identity.source_identity", lambda: "test-source")
    dflash = SpeculationParameters(draft_tokens=3, max_draft_tokens=7, method="dflash2")
    params = ToyShardingParameters(
        max_concurrency=4,
        speculation=dflash,
        precision=ToyPrecisionGroup(),
    )
    recipe = _recipe("dflash", ranks=(1,), parameters=params)
    gpu = (_gpu(0),)

    def decode_params(plan):
        manifest = rebuild_manifest.from_plan(SimpleNamespace(directory=None), plan)
        encoded = json_format.ParseDict(manifest, proto.PreparationManifest())
        decoded = proto.PreparationManifest.FromString(encoded.SerializeToString(deterministic=True))
        keys = [parameter.key for parameter in decoded.parameters]
        assert keys == sorted(keys) and len(keys) == len(set(keys))
        return {parameter.key: parameter for parameter in decoded.parameters}

    inherited = planning.plan(
        recipe, recipe.checkpoints[0], gpu, selected=(0,),
        parameters=replace(params, precision=ToyPrecisionGroup(online_mxfp8=True, mxfp8_scope="all")),
    )
    decoded = decode_params(inherited)
    assert decoded["speculation.draft_body_quantization"].scope == proto.PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT
    assert decoded["speculation.draft_body_quantization"].value.string_value == "mxfp8"
    assert decoded["speculation.has_draft"].scope == proto.PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT
    assert decoded["speculation.has_draft"].value.bool_value is True
    assert decoded["speculation.method"].scope == proto.PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT
    assert decoded["speculation.method"].value.string_value == "dflash2"
    assert decoded["online_mxfp8"].scope == proto.PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT

    scoped = planning.plan(
        recipe, recipe.checkpoints[0], gpu, selected=(0,),
        parameters=replace(params, precision=ToyPrecisionGroup(online_mxfp8=True, mxfp8_scope="partial")),
    )
    scoped_params = decode_params(scoped)
    assert "speculation.draft_body_quantization" not in scoped_params
    assert scoped_params["mxfp8_scope"].value.string_value == "partial"

    target_only = planning.plan(
        recipe, recipe.checkpoints[0], gpu, selected=(0,),
        parameters=replace(params, speculation=None, precision=ToyPrecisionGroup(online_mxfp8=True, mxfp8_scope="all")),
    )
    target_params = decode_params(target_only)
    assert not any(
        parameter.scope == proto.PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT
        for parameter in target_params.values()
    )

    import flare_heliopause

    manifest = rebuild_manifest.from_plan(SimpleNamespace(directory=None), inherited)
    server = {
        "model_id": "example/dflash",
        "frontend": {"eos_token_ids": [1]},
        "sampling_defaults": {
            "seed": 0, "temperature": 1.0, "top_k": -1, "top_p": 1.0,
            "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
        },
        "assets": {"chat_template": "t", "tokenizer": "k"},
        "preparation_manifest": manifest,
    }
    encoded_index = flare_heliopause.export_serving(
        proto.ModelIndex(version=4).SerializeToString(),
        json.dumps(server),
    )
    decoded_index = proto.ModelIndex.FromString(encoded_index)
    assert decoded_index.HasField("preparation")
    assert not decoded_index.HasField("rebuild")
    expected = json_format.ParseDict(manifest, proto.PreparationManifest())
    assert decoded_index.preparation.SerializeToString(deterministic=True) == expected.SerializeToString(deterministic=True)


def test_weight_adjustment_hook_sizes_gpus_and_records_manifest(monkeypatch):
    monkeypatch.setattr("ignition.preparation.source_identity.source_identity", lambda: "test-source")
    per_layer = 128 * MIB
    supported = _recipe(
        "attn",
        device_gib=60,
        ranks=(2, 4),
        parameters=ToyShardingParameters(
            max_concurrency=4,
            speculation=DRAFTING,
            prompt_logprobs=PromptLogprobsParameters(),
            sharded_world_sizes=(2, 4),
            replicated_bytes_per_layer=per_layer,
        ),
    )
    pair_gpus = (_gpu(0), _gpu(1))
    with_no_mtp = replace(DRAFTING, mtp_only=False)

    for (prompt_lp, spec), expected_layers in (
        ((False, with_no_mtp), 17),
        ((False, DRAFTING), 19),
        ((True, with_no_mtp), 37),
        ((True, DRAFTING), 35),
    ):
        base_params = replace(
            supported.parameters,
            speculation=spec,
            prompt_logprobs=PromptLogprobsParameters(enabled=prompt_lp),
            sharded_prefill=True,
        )
        base = planning.plan(supported, supported.checkpoints[0], pair_gpus, selected=(0, 1), parameters=base_params)
        attn = planning.plan(supported, supported.checkpoints[0], pair_gpus, selected=(0, 1),
                             parameters=replace(base_params, sharded_attention=True))
        assert attn.weights_bytes - base.weights_bytes == expected_layers * per_layer
        assert attn.pages < base.pages
        assert attn.to_dict()["sharded_attention"] is True

    # Automatic GPU sizing steps up from TP2 to TP4 when replicated weights exceed TP2 capacity.
    tight = _recipe(
        "tight",
        device_gib=60,
        ranks=(2, 4),
        parameters=ToyShardingParameters(
            max_concurrency=4,
            speculation=DRAFTING,
            sharded_world_sizes=(2, 4),
            replicated_bytes_per_layer=4 * GIB // 17,
        ),
    )
    tight_gpus = tuple(_gpu(i, free_gib=39) for i in range(4))
    tp2 = planning.plan(tight, tight.checkpoints[0], tight_gpus, selected=None,
                        parameters=replace(tight.parameters, sharded_prefill=True))
    tp4 = planning.plan(tight, tight.checkpoints[0], tight_gpus, selected=None,
                        parameters=replace(tight.parameters, sharded_prefill=True, sharded_attention=True))
    assert tp2.world_size == 2
    assert tp4.world_size == 4 and tp4.parameters.sharded_attention

    manifest = rebuild_manifest.from_plan(SimpleNamespace(directory=None), tp4)
    assert "--sharded-prefill" in manifest["reproduction_args"]
    assert "--sharded-attention" in manifest["reproduction_args"]
    encoded = json_format.ParseDict(manifest, proto.PreparationManifest())
    by_key = {p.key: p for p in encoded.parameters}
    assert by_key["sharded_attention"].scope == proto.PREPARATION_PARAMETER_SCOPE_DEPLOYMENT
    assert by_key["sharded_attention"].value.bool_value is True


@dataclass(frozen=True)
class ToyScalingCheckpoint(Checkpoint):
    """Recipe-local Checkpoint subclass carrying mechanism-specific metadata outside core Ignition."""

    rope_parameters: MappingProxyType | dict | None = None


@dataclass(frozen=True)
class ToyContextScaleGroup(ParameterGroup):
    """Recipe-defined ParameterGroup extending the declared serving context ceiling."""

    context_scale: int = param(
        1,
        flag="--toy-context-scale",
        metavar="N",
        value_type=int,
        min_value=1,
        max_value=8,
        scope=ParameterScope.DEPLOYMENT,
        help="toy serving context scale factor",
    )

    def adjust_context(self, context_tokens: int, context: ParameterContext) -> int:
        return context_tokens * self.context_scale


@dataclass(frozen=True)
class ToyContextParameters(RecipeParameters):
    scaling: ToyContextScaleGroup = ToyContextScaleGroup()

    def to_dict(self, context: ParameterContext | None = None) -> dict:
        result = super().to_dict(context)
        checkpoint = None if context is None else context.checkpoint
        if isinstance(checkpoint, ToyScalingCheckpoint) and checkpoint.rope_parameters is not None:
            result["rope_parameters"] = dict(checkpoint.rope_parameters)
        return result


def test_checkpoint_context_replaces_the_recipe_ceiling(capsys):
    from ignition.cli import parse_args
    from ignition.cli.config import Configuration
    from ignition.cli.help import model_epilog
    from ignition.cli.serve import _BODY_BYTES_PER_TOKEN, _MAX_BODY_BYTES, _server_options
    from ignition.preparation.bootstrap import common_preparation_kwargs

    recipe = _recipe(device_gib=20, parameters=ToyContextParameters(max_concurrency=4, prefill_chunk=4096, speculation=DRAFTING))
    native = recipe.checkpoints[0]
    rope = {
        "rope_type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 262144,
        "mrope_section": [11, 11, 10],
    }
    scaled = ToyScalingCheckpoint(
        alias=native.alias,
        repository=native.repository,
        revision=native.revision,
        architecture=native.architecture,
        stored_bytes=native.stored_bytes,
        device_bytes=native.device_bytes,
        draft_bytes=native.draft_bytes,
        scale_compressed_device_bytes=MappingProxyType({"csf": 10 * GIB}),
        ranks=MappingProxyType(dict(recipe.ranks)),
        plain_ranks=MappingProxyType(dict(recipe.plain_ranks)),
        context=1048576,
        rope_parameters=MappingProxyType(rope),
    )
    gpus = (_gpu(0),)
    parameters = replace(recipe.parameters, max_concurrency=1)

    native_plan = planning.plan(recipe, native, gpus, selected=(0,), parameters=parameters)
    scaled_plan = planning.plan(recipe, scaled, gpus, selected=(0,), parameters=parameters)

    assert native_plan.declared_context == native_plan.context == 262144
    assert native_plan.to_dict()["checkpoint_context"] == 262144
    assert "rope_parameters" not in native_plan.to_dict()
    assert scaled_plan.declared_context == scaled_plan.context == 1048576
    assert scaled_plan.guaranteed_tokens == 1048576
    assert scaled_plan.demand_pages == 1048576 // 64
    scaled_report = scaled_plan.to_dict()
    assert scaled_report["checkpoint_context"] == 1048576
    assert scaled_report["rope_parameters"] == rope
    assert json.loads(json.dumps(scaled_report, allow_nan=False))["rope_parameters"] == rope

    # Parameter validation, dynamic --help, preparation kwargs, and HTTP body limits follow the ceiling.
    context = replace(scaled_plan.parameter_context, checkpoint=scaled)
    assert replace(parameters, prefill_chunk=524288).validate(context) is None
    with pytest.raises(UsageError):
        replace(parameters, prefill_chunk=524288).validate(replace(context, checkpoint=native))
    assert "Context: 1,048,576 tokens" in model_epilog(recipe, scaled)
    assert "Context: 262,144 tokens" in model_epilog(recipe, native)
    scaled_recipe = replace(recipe, checkpoints=(scaled,))
    with pytest.raises(SystemExit) as exc:
        parse_args(["export", scaled.alias, "--help"], recipes=(scaled_recipe,))
    assert exc.value.code == 0
    help_out = capsys.readouterr().out
    assert "64..1,048,576" in help_out
    assert "Context: 1,048,576 tokens" in help_out
    assert common_preparation_kwargs(scaled_plan, kernel_cache=None, retain_graphs=False)["context"] == 1048576

    configuration = Configuration.load(None)
    model = SimpleNamespace(model_id=scaled.repository)
    assert _server_options(configuration, model, scaled_plan)["max_body_bytes"] == 1048576 * _BODY_BYTES_PER_TOKEN
    huge_recipe = replace(_recipe(device_gib=20), max_images=4, image_bytes=32 << 20)
    huge_scaled = replace(huge_recipe.checkpoints[0], context=16 * 1048576)
    huge_plan = planning.plan(huge_recipe, huge_scaled, gpus, selected=(0,),
                              parameters=replace(huge_recipe.parameters, max_concurrency=1))
    assert _server_options(configuration, model, huge_plan)["max_body_bytes"] == _MAX_BODY_BYTES

    # Checkpoints and recipe subclasses carrying MappingProxyType fields round-trip through pickle.
    restored = pickle.loads(pickle.dumps(scaled))
    assert restored == scaled
    assert type(restored) is ToyScalingCheckpoint


def test_parameter_group_adjust_context_scales_plan_bounds_and_manifest(monkeypatch):
    from ignition.cli.config import Configuration
    from ignition.cli.serve import _BODY_BYTES_PER_TOKEN, _server_options
    from ignition.preparation.bootstrap import common_preparation_kwargs

    monkeypatch.setattr("ignition.preparation.source_identity.source_identity", lambda: "test-source")
    recipe = _recipe(device_gib=20, parameters=ToyContextParameters(max_concurrency=4, prefill_chunk=4096))
    checkpoint = recipe.checkpoints[0]
    gpus = (_gpu(0),)

    scaled_params = replace(
        recipe.parameters,
        max_concurrency=1,
        prefill_chunk=32768,
        scaling=ToyContextScaleGroup(context_scale=4),
    )
    scaled_plan = planning.plan(recipe, checkpoint, gpus, selected=(0,), parameters=scaled_params)
    assert scaled_plan.declared_context == scaled_plan.context == 1048576
    assert scaled_plan.guaranteed_tokens == 1048576
    assert scaled_plan.demand_pages == 1048576 // 64
    assert scaled_plan.to_dict()["checkpoint_context"] == 1048576
    assert common_preparation_kwargs(scaled_plan, kernel_cache=None, retain_graphs=False)["context"] == 1048576
    assert _server_options(Configuration.load(None), SimpleNamespace(model_id=checkpoint.repository),
                           scaled_plan)["max_body_bytes"] == 1048576 * _BODY_BYTES_PER_TOKEN
    # Parameter validation admits chunks up to the adjusted ceiling and rejects chunks above it.
    assert replace(scaled_params, prefill_chunk=524288).validate(scaled_plan.parameter_context) is None
    with pytest.raises(UsageError, match="--prefill-chunk-size"):
        replace(scaled_params, prefill_chunk=1048576 + 64).validate(scaled_plan.parameter_context)

    manifest = rebuild_manifest.from_plan(SimpleNamespace(directory=None), scaled_plan)
    assert "--toy-context-scale" in manifest["reproduction_args"]
    by_key = {entry["key"]: entry for entry in manifest["parameters"]}
    assert by_key["context_scale"]["value"] == {"uint_value": 4}

    # Subgroup parameter constraints reject invalid values before adjust_context runs.
    with pytest.raises(UsageError, match="--toy-context-scale"):
        planning.plan(
            recipe, checkpoint, gpus, selected=(0,),
            parameters=replace(scaled_params, scaling=ToyContextScaleGroup(context_scale=0)),
        )


def test_checkpoint_context_validation():
    recipe = _recipe(device_gib=20)
    native = recipe.checkpoints[0]

    for bad_context in (0, -64, 32, 100, True, 2**31, "1048576"):
        with pytest.raises(ValueError, match="checkpoint context"):
            replace(native, context=bad_context)

    # Checkpoint context must also align with the recipe's page size in static declarations, resolution, and plans.
    page128 = replace(recipe, page_tokens=128)
    for bad_aligned in (192, 4160):
        misaligned = replace(native, context=bad_aligned)
        with pytest.raises(ValueError, match="page size"):
            replace(page128, checkpoints=(misaligned,))
        with pytest.raises(UsageError, match="page size"):
            planning.plan(page128, misaligned, (_gpu(0),), selected=(0,),
                          parameters=replace(page128.parameters, max_concurrency=1))
        with pytest.raises(UsageError, match="page size"):
            planning.fit(page128, misaligned, (_gpu(0),),
                         parameters=replace(page128.parameters, max_concurrency=1))
    from ignition.registry import _resolve_replacement
    hooked = replace(page128, inspect_replacement=lambda _meta, replacement: replace(replacement, context=192))
    with pytest.raises(UsageError, match="page size"):
        _resolve_replacement(hooked, native, None, "example/alt", "deadbeef", native.stored_bytes, "example/alt")

    # An adjust_context hook returning a non-aligned or out-of-range ceiling is rejected explicitly.
    @dataclass(frozen=True)
    class BadContextGroup(ParameterGroup):
        target: int = 192

        def adjust_context(self, context_tokens: int, context: ParameterContext) -> int:
            return self.target

    @dataclass(frozen=True)
    class BadContextParams(RecipeParameters):
        bad: BadContextGroup = BadContextGroup()

    bad_recipe = replace(page128, parameters=BadContextParams(max_concurrency=1, prefill_chunk=64))
    with pytest.raises(UsageError, match="page size"):
        planning.plan(bad_recipe, native, (_gpu(0),), selected=(0,))
    with pytest.raises(UsageError, match="64-aligned positive int32"):
        planning.plan(
            bad_recipe, native, (_gpu(0),), selected=(0,),
            parameters=replace(bad_recipe.parameters, bad=BadContextGroup(target=100)),
        )


def test_filter_world_sizes_receives_selected_or_supported_gpus():
    @dataclass(frozen=True)
    class CapabilityAwareParams(RecipeParameters):
        def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
            sizes = super().filter_world_sizes(world_sizes, context)
            if any(not gpu.supported for gpu in context.gpus):
                return ()
            if context.gpus and all(gpu.capability == (12, 1) for gpu in context.gpus):
                return tuple(size for size in sizes if size in (3, 4))
            return tuple(size for size in sizes if size == 4)

    model = _recipe(
        "toy",
        device_gib=60,
        ranks=(3, 4),
        parameters=CapabilityAwareParams(max_concurrency=4, prefill_chunk=512),
    )
    ckpt = model.checkpoints[0]
    sm120_gpus = tuple(_gpu(i) for i in range(4))
    sm121_gpus = tuple(_gpu(i, capability=(12, 1)) for i in range(3))

    for capability in ((8, 0), (8, 6), (8, 9)):
        gpus = tuple(_gpu(i, capability=capability) for i in range(4))
        for selection in (None, (0, 1, 2, 3)):
            declared = replace(model, preparation_capabilities=(capability,))
            assert planning.plan(declared, ckpt, gpus, selected=selection).world_size == 4
        with pytest.raises(CapacityError):
            planning.plan(model, ckpt, gpus, selected=(0, 1, 2, 3))

    # Automatic planning on 4x SM120 selects TP4, not TP3.
    assert planning.plan(model, ckpt, sm120_gpus).world_size == 4
    with pytest.raises(CapacityError, match="needs 4"):
        planning.plan(model, ckpt, sm120_gpus[:3], selected=(0, 1, 2))
    # Explicit and automatic planning on 3x SM121 allow TP3.
    assert planning.plan(model, ckpt, sm121_gpus, selected=(0, 1, 2)).world_size == 3
    assert planning.plan(model, ckpt, sm121_gpus).world_size == 3
    # Explicitly selecting an unsupported GPU raises CapacityError before world-size filtering.
    unsupported_gpus = tuple(_gpu(i, capability=(9, 0)) for i in range(4))
    with pytest.raises(CapacityError, match="not an SM"):
        planning.plan(model, ckpt, unsupported_gpus, selected=(0, 1, 2, 3))


def test_small_integrated_plan_headroom_scales_without_affecting_discrete_or_large_integrated(monkeypatch):
    from ignition.parameters import MixedPrefillParameters
    from ignition.preparation import host_memory

    monkeypatch.setattr(host_memory, "os", SimpleNamespace(name="posix"))

    @dataclass(frozen=True)
    class MixedParams(RecipeParameters):
        mixed_prefill: MixedPrefillParameters = MixedPrefillParameters()

    small_recipe = replace(
        _recipe(
            "small",
            device_gib=2,
            ranks=(1, 2),
            parameters=MixedParams(max_concurrency=4, prefill_chunk=4096, speculation=DRAFTING),
        ),
        ranks=MappingProxyType({
            1: RankCosts(10 * MIB, 1 * MIB, 512 * MIB),
            2: RankCosts(10 * MIB, 1 * MIB, 512 * MIB),
        }),
    )
    ckpt = small_recipe.checkpoints[0]

    orin_nano = planning.Gpu(0, "Orin", "GPU-0000", 8 * GIB, 7 * GIB, (8, 7), integrated=True)
    orin_nx = planning.Gpu(0, "Orin", "GPU-0000", 16 * GIB, 14 * GIB, (8, 7), integrated=True)
    above_boundary = planning.Gpu(0, "Orin", "GPU-0000", (16 * GIB) + 1, 14 * GIB, (8, 7), integrated=True)
    gb10 = planning.Gpu(0, "GB10", "GPU-0000", 121 * GIB, 110 * GIB, (12, 1), integrated=True)
    rtx5080 = planning.Gpu(0, "RTX 5080", "GPU-0000", 16 * GIB, 15 * GIB, (12, 0), integrated=False)

    assert planning.base_headroom_bytes(()) == 1 * GIB
    assert planning.base_headroom_bytes((orin_nano, rtx5080)) == 1 * GIB
    assert planning.base_headroom_bytes((orin_nano, gb10)) == 1 * GIB

    nano_fit = planning.fit(small_recipe, ckpt, (orin_nano,))
    assert nano_fit.fits and nano_fit.headroom_bytes == 128 * MIB
    assert planning.fit(small_recipe, ckpt, (orin_nx,)).headroom_bytes == 128 * MIB
    assert planning.fit(small_recipe, ckpt, (above_boundary,)).headroom_bytes == 1 * GIB
    assert planning.fit(small_recipe, ckpt, (gb10,)).headroom_bytes == 1 * GIB
    assert planning.fit(small_recipe, ckpt, (rtx5080,)).headroom_bytes == 1 * GIB

    # Chunk tokens past 4096 and explicit reserves still apply on top of the 128 MiB base.
    large_chunk = replace(small_recipe.parameters, prefill_chunk=6144)
    planned = planning.fit(small_recipe, ckpt, (orin_nano,), parameters=large_chunk, reserve_bytes=512 * MIB)
    assert planned.fits
    assert planned.headroom_bytes == 128 * MIB + 2048 * planning.HEADROOM_CHUNK_TOKEN_BYTES
    assert planned.reserve_bytes == 512 * MIB

    # MixedPrefillParameters adds the nonzero extra-token surcharge on both small-integrated and discrete GPUs.
    mixed = replace(small_recipe.parameters, mixed_prefill=MixedPrefillParameters(enabled=True))
    mixed_shapes = mixed.mixed_prefill.shapes(mixed.max_concurrency, mixed.prefill_chunk, mixed.speculation)
    extra_tokens = max(p + (b - 1) * w for _, b, w, p in mixed_shapes) - planning.HEADROOM_CHUNK_TOKENS
    assert extra_tokens > 0
    assert planning.fit(small_recipe, ckpt, (orin_nano,), parameters=mixed).headroom_bytes == (
        128 * MIB + extra_tokens * planning.HEADROOM_CHUNK_TOKEN_BYTES
    )
    assert planning.fit(small_recipe, ckpt, (rtx5080,), parameters=mixed).headroom_bytes == (
        1 * GIB + extra_tokens * planning.HEADROOM_CHUNK_TOKEN_BYTES
    )

    # Windows WDDM iGPUs reporting <= 16 GiB keep the 1 GiB planning headroom.
    monkeypatch.setattr(host_memory, "os", SimpleNamespace(name="nt"))
    assert planning.fit(small_recipe, ckpt, (orin_nano,)).headroom_bytes == 1 * GIB


@pytest.mark.skipif(planning.os.name == "nt", reason="host_ranks uses Unix fcntl")
def test_multi_host_topology_preserves_integrated_gpu_flag(monkeypatch):
    from ignition.preparation import host_ranks

    orin_nano = planning.Gpu(0, "Orin", "GPU-0000", 8 * GIB, 7 * GIB, (8, 7), integrated=True)
    rtx5080 = planning.Gpu(0, "RTX 5080", "GPU-0000", 16 * GIB, 15 * GIB, (12, 0), integrated=False)
    monkeypatch.setattr(host_ranks, "_rdma_devices", lambda: [])
    monkeypatch.setattr(host_ranks.Path, "read_text", lambda path: "boot-id\n")
    for gpu in (orin_nano, rtx5080):
        restored = host_ranks.topology_gpu(host_ranks.local_topology(gpu), gpu.index)
        assert restored == gpu


@pytest.mark.parametrize(
    ("page_tokens", "concurrency", "expected_pages"),
    [
        (0, 4, 0),
        (64, 4, 4 * 128),
        (128, 8, 8 * 64),
        (192, 4, 4 * 43),
        (384, 3, 3 * 22),
        (768, 16, 16 * 11),
        (1024, 2, 2 * 8),
        (16384, 4, 4 * 1),
    ],
)
def test_minimum_pages_uses_ceiling_division_matching_helios(page_tokens, concurrency, expected_pages):
    params = RecipeParameters(max_concurrency=concurrency, prefill_chunk=4096)
    base = _recipe(device_gib=2, ranks=(1,), parameters=params)
    context = 262144 if page_tokens == 0 else max(65536, page_tokens * 8)
    if page_tokens > 0 and context % page_tokens:
        context = ((context + page_tokens - 1) // page_tokens) * page_tokens
    ckpt = replace(base.checkpoints[0], context=context)
    page_bytes = 0 if page_tokens == 0 else 1 * MIB
    recipe = replace(
        base,
        context=context,
        page_tokens=page_tokens,
        checkpoints=(ckpt,),
        ranks=MappingProxyType({1: RankCosts(state_row_bytes=1 * MIB, page_bytes=page_bytes, graph_bytes=512 * MIB)}),
    )
    fitted = planning.fit(recipe, ckpt, (_gpu(0, free_gib=80),), parameters=params)
    assert fitted.minimum_pages == expected_pages
    if page_tokens > 0:
        assert fitted.minimum_pages == concurrency * ((planning.MINIMUM_REQUEST_TOKENS + page_tokens - 1) // page_tokens)
        assert (fitted.minimum_pages // concurrency) * page_tokens >= planning.MINIMUM_REQUEST_TOKENS


def test_minimum_pages_ceiling_rejects_shortfall_plan():
    # page_tokens=768, concurrency=16 requires 176 pages (16 * ceil(8192/768)), not 160 (floor).
    page_bytes = 64 * MIB
    params = RecipeParameters(max_concurrency=16, prefill_chunk=4096, reserve_bytes=0)
    base = _recipe(device_gib=1, ranks=(1,), parameters=params)
    context = 768 * 128
    ckpt = replace(base.checkpoints[0], context=context)
    recipe = replace(
        base,
        context=context,
        page_tokens=768,
        checkpoints=(ckpt,),
        ranks=MappingProxyType({1: RankCosts(state_row_bytes=0, page_bytes=page_bytes, graph_bytes=0)}),
    )
    # 1 GiB weights + 1 GiB headroom + 168 pages * 64 MiB leaves 168 pages: >= 160 (floor) but < 176 (ceil).
    short_gpu = planning.Gpu(0, "Short", "GPU-0000", 32 * GIB, 2 * GIB + 168 * page_bytes, (12, 0))
    exact_gpu = planning.Gpu(1, "Exact", "GPU-0001", 32 * GIB, 2 * GIB + 176 * page_bytes, (12, 0))

    short_fit = planning.fit(recipe, ckpt, (short_gpu,), parameters=params)
    exact_fit = planning.fit(recipe, ckpt, (exact_gpu,), parameters=params)
    assert short_fit.minimum_pages == 176
    assert short_fit.pages == 176
    assert short_fit.fixed_bytes + short_fit.page_bytes > short_fit.supply_bytes
    assert not short_fit.fits
    assert exact_fit.pages == 176
    assert exact_fit.fits


def test_automatic_selection_requires_prefill_chunk_to_fit_context(monkeypatch):
    # Each page holds 64 tokens at 16 MiB: 128 pages (8,192 tokens) take 2 GiB; 256 pages (16,384 tokens) take 4 GiB.
    page_bytes = 16 * MIB
    params = RecipeParameters(max_concurrency=1, prefill_chunk=16384, reserve_bytes=0)
    base = _recipe(device_gib=10, ranks=(1, 2), parameters=params)
    recipe = replace(
        base,
        page_tokens=64,
        ranks=MappingProxyType({
            1: RankCosts(state_row_bytes=0, page_bytes=page_bytes, graph_bytes=0),
            2: RankCosts(state_row_bytes=0, page_bytes=page_bytes, graph_bytes=0),
        }),
    )
    ckpt = recipe.checkpoints[0]
    # Headroom at prefill_chunk=16384 is 1 GiB + 12288 * 128 KiB = 2.5 GiB.
    headroom = planning.HEADROOM_BYTES + (16384 - planning.HEADROOM_CHUNK_TOKENS) * planning.HEADROOM_CHUNK_TOKEN_BYTES
    # GPU 0 fits minimum_pages (128 pages = 8,192 tokens) at TP=1, but context < prefill_chunk=16384.
    # GPU 1 fits 300 pages (19,200 tokens) at TP=1, satisfying prefill_chunk <= context.
    small_gpu = planning.Gpu(0, "Small", "GPU-0000", 96 * GIB, 10 * GIB + headroom + 128 * page_bytes, (12, 0))
    large_gpu = planning.Gpu(1, "Large", "GPU-0001", 96 * GIB, 10 * GIB + headroom + 300 * page_bytes, (12, 0))

    selected = planning.plan(recipe, ckpt, (small_gpu, large_gpu), parameters=params)
    assert selected.gpus == (large_gpu,)
    assert selected.context >= params.prefill_chunk

    # When TP=1 only reaches 8,192 tokens on both GPUs but TP=2 halves weights and fits 16,384 tokens,
    # automatic world-size selection advances to TP=2 instead of failing on TP=1.
    small_pair = (small_gpu, replace(small_gpu, index=1, uuid="GPU-0001"))
    tp2_plan = planning.plan(recipe, ckpt, small_pair, parameters=params)
    assert tp2_plan.world_size == 2
    assert tp2_plan.context >= params.prefill_chunk

    # Explicit --gpus still surfaces the exact UsageError when the chosen GPU cannot hold prefill_chunk.
    with pytest.raises(UsageError, match="--prefill-chunk-size 16,384 exceeds"):
        planning.plan(recipe, ckpt, (small_gpu, large_gpu), selected=(0,), parameters=params)

    # When no world size can hold prefill_chunk even though minimum_pages fit, plan still raises UsageError
    # rather than falling back to a non-fitting GPU with more raw free bytes and raising CapacityError.
    tp1_only = replace(recipe, ranks=MappingProxyType({1: RankCosts(state_row_bytes=0, page_bytes=page_bytes, graph_bytes=0)}))
    with pytest.raises(UsageError, match="--prefill-chunk-size 16,384 exceeds"):
        planning.plan(tp1_only, ckpt, (small_gpu,), parameters=params)

    # Small integrated GPU (<= 16 GiB total) uses SMALL_INTEGRATED_HEADROOM_BYTES so it fits minimum_pages,
    # while a discrete GPU with slightly more raw free memory still falls short of discrete headroom.
    monkeypatch.setattr(planning, "is_small_integrated_memory", lambda total_bytes: total_bytes <= 16 * GIB)
    small_tp1 = replace(
        _recipe(device_gib=2, ranks=(1,), parameters=params),
        page_tokens=64,
        ranks=MappingProxyType({1: RankCosts(state_row_bytes=0, page_bytes=page_bytes, graph_bytes=0)}),
    )
    small_ckpt = small_tp1.checkpoints[0]
    int_headroom = (
        planning.SMALL_INTEGRATED_HEADROOM_BYTES
        + (16384 - planning.HEADROOM_CHUNK_TOKENS) * planning.HEADROOM_CHUNK_TOKEN_BYTES
    )
    integrated_fit = planning.Gpu(
        0, "Integrated", "GPU-0000", 16 * GIB, 2 * GIB + int_headroom + 140 * page_bytes, (12, 1), integrated=True,
    )
    discrete_short = planning.Gpu(
        1, "Discrete", "GPU-0001", 16 * GIB, 2 * GIB + int_headroom + 148 * page_bytes, (12, 0), integrated=False,
    )
    assert discrete_short.free_bytes > integrated_fit.free_bytes
    assert planning.fit(small_tp1, small_ckpt, (integrated_fit,), parameters=params).fits
    assert not planning.fit(small_tp1, small_ckpt, (discrete_short,), parameters=params).fits
    with pytest.raises(UsageError, match="--prefill-chunk-size 16,384 exceeds"):
        planning.plan(small_tp1, small_ckpt, (integrated_fit, discrete_short), parameters=params)


def test_capacity_relief_options_require_prefill_chunk_to_fit():
    # Capacity relief must not suggest a --max-concurrency or --gpus option whose context < prefill_chunk.
    page_bytes = 16 * MIB
    params = RecipeParameters(max_concurrency=2, prefill_chunk=16384, reserve_bytes=0)
    base = _recipe(device_gib=10, ranks=(1, 2), parameters=params)
    recipe = replace(
        base,
        page_tokens=64,
        ranks=MappingProxyType({
            1: RankCosts(state_row_bytes=0, page_bytes=page_bytes, graph_bytes=0),
            2: RankCosts(state_row_bytes=0, page_bytes=page_bytes, graph_bytes=0),
        }),
    )
    ckpt = recipe.checkpoints[0]
    headroom = planning.HEADROOM_BYTES + (16384 - planning.HEADROOM_CHUNK_TOKENS) * planning.HEADROOM_CHUNK_TOKEN_BYTES
    # On GPU 0 alone, 140 pages fit mc=1 (8,960 tokens < 16,384) and do not fit mc=2 (needs 256 pages).
    # So --max-concurrency 1 must NOT be suggested on GPU 0; --gpus 0-1 (TP=2) fits 16,384 and should be suggested.
    gpu0 = planning.Gpu(0, "G0", "GPU-0000", 96 * GIB, 10 * GIB + headroom + 140 * page_bytes, (12, 0))
    gpu1 = planning.Gpu(1, "G1", "GPU-0001", 96 * GIB, 10 * GIB + headroom + 140 * page_bytes, (12, 0))
    with pytest.raises(CapacityError) as exc:
        planning.plan(recipe, ckpt, (gpu0, gpu1), selected=(0,), parameters=params)
    msg = str(exc.value)
    assert "--max-concurrency 1" not in msg
    assert "--gpus 0-1" in msg

    # When TP=2 fits minimum_pages (< 16,384 tokens) while TP=4 fits >= 16,384 tokens,
    # larger-GPU capacity relief must skip TP=2 and suggest --gpus 0-3 instead of --gpus 0-1.
    mc1_params = RecipeParameters(max_concurrency=1, prefill_chunk=16384, reserve_bytes=0)
    tp4_base = _recipe(device_gib=20, ranks=(1, 2, 4), parameters=mc1_params)
    tp4_recipe = replace(
        tp4_base,
        page_tokens=64,
        ranks=MappingProxyType({
            1: RankCosts(state_row_bytes=0, page_bytes=page_bytes, graph_bytes=0),
            2: RankCosts(state_row_bytes=0, page_bytes=page_bytes, graph_bytes=0),
            4: RankCosts(state_row_bytes=0, page_bytes=page_bytes, graph_bytes=0),
        }),
    )
    tp4_ckpt = tp4_recipe.checkpoints[0]
    # 20 GiB total weights: TP=1 needs 20 GiB (fails), TP=2 needs 10 GiB + 192 pages (12,288 < 16,384),
    # TP=4 needs 5 GiB + 320+ pages (> 16,384).
    four_gpus = tuple(
        planning.Gpu(i, f"G{i}", f"GPU-000{i}", 96 * GIB, 10 * GIB + headroom + 192 * page_bytes, (12, 0))
        for i in range(4)
    )
    tp2_check = planning.fit(tp4_recipe, tp4_ckpt, four_gpus[:2], parameters=mc1_params)
    tp4_check = planning.fit(tp4_recipe, tp4_ckpt, four_gpus, parameters=mc1_params)
    assert tp2_check.fits and tp2_check.context < mc1_params.prefill_chunk
    assert tp4_check.fits and tp4_check.context >= mc1_params.prefill_chunk
    with pytest.raises(CapacityError) as exc4:
        planning.plan(tp4_recipe, tp4_ckpt, four_gpus, selected=(0,), parameters=mc1_params)
    msg4 = str(exc4.value)
    assert "--gpus 0-1" not in msg4
    assert "--gpus 0-3" in msg4


def test_checkpoint_online_quantized_device_bytes_planning_scaling_and_validation():
    from ignition.registry import _replacement

    @dataclass(frozen=True)
    class OnlineQuantGroup(ParameterGroup):
        enabled: bool = param(False, flag="--toy-quant", scope=ParameterScope.TARGET_WEIGHT)
        scope: str = param("all", flag="--toy-quant-scope", choices=("all", "partial"),
                           scope=ParameterScope.TARGET_WEIGHT)

        def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
            if not self.enabled or context.recipe is None or context.checkpoint is None or context.world_size is None:
                return weights_bytes
            quantized = context.checkpoint.online_quantized_device_bytes.get(self.scope)
            if quantized is None:
                return weights_bytes
            spec = None if context.root is None else context.root.speculation
            base = context.recipe.base_weights_bytes(context.checkpoint, context.world_size, spec)
            reduced = context.recipe.base_weights_bytes(
                context.checkpoint, context.world_size, spec, device_bytes=quantized,
            )
            return weights_bytes - base + reduced

    @dataclass(frozen=True)
    class OnlineQuantParams(RecipeParameters):
        online_quant: OnlineQuantGroup = OnlineQuantGroup()

    base_recipe = _recipe(
        "dense-quant",
        device_gib=17,
        ranks=(1,),
        parameters=OnlineQuantParams(max_concurrency=4, prefill_chunk=4096, speculation=None),
    )
    checkpoint = replace(
        base_recipe.checkpoints[0],
        stored_bytes=18 * GIB,
        device_bytes=17 * GIB,
        draft_bytes=0,
        online_quantized_device_bytes=MappingProxyType({"all": 10 * GIB}),
    )
    recipe = replace(
        base_recipe,
        checkpoints=(checkpoint,),
        ranks=MappingProxyType({1: RankCosts(100 * MIB, 2 * MIB, 5 * GIB)}),
        plain_ranks=MappingProxyType({}),
    )
    tight_gpu = (planning.Gpu(0, "20GB Card", "GPU-0000", 20 * GIB, int(18.6 * GIB), (8, 9)),)
    recipe = replace(recipe, preparation_capabilities=((8, 9),))

    # Without online quantization, 17 GiB weights plus runtime costs exceed 18.6 GiB free on a 20 GiB card.
    with pytest.raises(CapacityError):
        planning.plan(recipe, checkpoint, tight_gpu, selected=(0,))

    # With declared post-quantization bytes for scope "all", the same card fits.
    quant_all = replace(recipe.parameters, online_quant=OnlineQuantGroup(enabled=True, scope="all"))
    planned = planning.plan(recipe, checkpoint, tight_gpu, selected=(0,), parameters=quant_all)
    assert planned.fits
    assert planned.weights_bytes == 10 * GIB

    # An undeclared scope falls back conservatively to the full checkpoint device_bytes.
    quant_partial = replace(recipe.parameters, online_quant=OnlineQuantGroup(enabled=True, scope="partial"))
    with pytest.raises(CapacityError):
        planning.plan(recipe, checkpoint, tight_gpu, selected=(0,), parameters=quant_partial)

    # Replacement checkpoints scale online_quantized_device_bytes proportionally alongside device_bytes.
    replacement = _replacement(checkpoint, "example/dense-quant-half", "b" * 40, 9 * GIB)
    assert replacement.device_bytes == round(17 * GIB * 0.5)
    assert replacement.online_quantized_device_bytes == {"all": round(10 * GIB * 0.5)}

    # Extreme downscaling clamps positive mapping entries to at least 1 byte instead of failing validation.
    tiny = replace(
        checkpoint,
        stored_bytes=1024,
        device_bytes=1024,
        scale_compressed_device_bytes=MappingProxyType({"csf": 512}),
        online_quantized_device_bytes=MappingProxyType({"all": 512}),
    )
    scaled_tiny = _replacement(tiny, "example/dense-quant-tiny", "c" * 40, 1)
    assert scaled_tiny.scale_compressed_device_bytes == {"csf": 1}
    assert scaled_tiny.online_quantized_device_bytes == {"all": 1}

    # Pickle round-trip preserves MappingProxyType values as plain dicts/mappings cleanly.
    restored = pickle.loads(pickle.dumps(checkpoint))
    assert restored == checkpoint
    assert restored.online_quantized_device_bytes == {"all": 10 * GIB}

    # Invalid mapping entries fail closed at Checkpoint construction time.
    for bad in (
        {"": 10 * GIB},
        {"all": 0},
        {"all": -1},
        {"all": True},
        {"all": 1.5},
        "not-a-mapping",
    ):
        with pytest.raises(ValueError, match="online_quantized_device_bytes"):
            replace(checkpoint, online_quantized_device_bytes=bad)


def test_prepare_recipe_preserves_online_quantized_device_bytes_for_spawn_replicas(monkeypatch):
    import multiprocessing
    from ignition.preparation.tuning_replicas import prepare_recipe

    base_recipe = _recipe("demo", device_gib=1, ranks=(1,))
    checkpoint = replace(
        base_recipe.checkpoints[0],
        scale_compressed_device_bytes=MappingProxyType({"csf": 768}),
        online_quantized_device_bytes=MappingProxyType({"all": 512}),
    )
    recipe = replace(base_recipe, checkpoints=(checkpoint,), preparation_capabilities=((8, 9),))
    gpu0 = planning.Gpu(0, "GPU0", "GPU-0", 24 * GIB, 22 * GIB, (8, 9))
    gpu1 = planning.Gpu(1, "GPU1", "GPU-1", 24 * GIB, 22 * GIB, (8, 9))
    plan = replace(
        planning.plan(recipe, checkpoint, (gpu0, gpu1), selected=(0,)),
        tuning_gpus=(gpu0, gpu1),
    )

    spawned_peers = []

    class _FakeProcess:
        def __init__(self, *, target, args, name):
            self.name = name
            self.exitcode = 0
            raw_peer = args[4]
            assert type(raw_peer["checkpoint"].scale_compressed_device_bytes) is dict
            assert type(raw_peer["checkpoint"].online_quantized_device_bytes) is dict
            spawned_peers.append(pickle.loads(pickle.dumps(raw_peer)))

        def start(self):
            pass

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return False

    monkeypatch.setattr(
        multiprocessing,
        "get_context",
        lambda method: SimpleNamespace(Process=_FakeProcess),
    )

    sentinel = object()
    result = prepare_recipe(lambda snapshot, active_plan, **options: sentinel, None, plan)
    assert result is sentinel
    assert len(spawned_peers) == 1
    peer_checkpoint = spawned_peers[0]["checkpoint"]
    assert peer_checkpoint.scale_compressed_device_bytes == {"csf": 768}
    assert peer_checkpoint.online_quantized_device_bytes == {"all": 512}
