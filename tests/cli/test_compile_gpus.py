# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CLI parsing, validation, propagation, and manifest invariance for `--compile-gpus`."""

from __future__ import annotations

from dataclasses import dataclass
import sys
from types import MappingProxyType, SimpleNamespace

import pytest

from ignition import planning
from ignition.cli import parse_args, preparation, serve
from ignition.cli.config import Configuration
from ignition.declaration import Checkpoint, RankCosts, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import RecipeParameters
from ignition.preparation import compile_pool, rebuild_manifest, tuning_replicas
from ignition.preparation.bootstrap import BasePreparationConfig, common_preparation_kwargs
from ignition.registry import ResolvedModel

GIB = 1 << 30
MIB = 1 << 20


def _recipe(*, ranks=(1, 2, 4)) -> Recipe:
    checkpoint = Checkpoint(
        alias="compile-gpu-demo",
        repository="example/Compile-Gpu-Demo",
        revision="0123456789abcdef0123456789abcdef01234567",
        architecture="DemoForCausalLM",
        stored_bytes=16 * GIB,
        device_bytes=16 * GIB,
    )
    return Recipe(
        name="compile_gpu_demo",
        served_model_name="Compile-Gpu-Demo",
        checkpoints=(checkpoint,),
        context=65536,
        page_tokens=64,
        parameters=RecipeParameters(max_concurrency=4, max_concurrency_limit=32, prefill_chunk=4096),
        ranks=MappingProxyType({size: RankCosts(64 * MIB // size, 2 * MIB // size, 2 * GIB) for size in ranks}),
        plain_ranks=MappingProxyType({size: RankCosts(48 * MIB // size, MIB // size, 2 * GIB) for size in ranks}),
        prepare=lambda *args, **kwargs: None,
        usage=lambda prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
        benchmark_world_sizes=(1, 2, 4),
    )


def _gpu(
    index: int,
    *,
    name: str = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
    capability: tuple[int, int] = (12, 0),
    free_gib: int = 80,
    total_gib: int = 96,
    integrated: bool = False,
) -> planning.Gpu:
    return planning.Gpu(
        index=index,
        name=name,
        uuid=f"GPU-{index:08d}-0000-0000-0000-000000000000",
        total_bytes=total_gib * GIB,
        free_bytes=free_gib * GIB,
        capability=capability,
        integrated=integrated,
    )


@pytest.mark.parametrize("command", ["export", "debug-serve", "bench"])
def test_compile_gpus_cli_parsing_and_help(command, capsys):
    recipe = _recipe()
    with pytest.raises(SystemExit) as exc:
        parse_args([command, "--help"], recipes=(recipe,))
    assert exc.value.code == 0
    assert "--compile-gpus" in capsys.readouterr().out

    args = parse_args([command, "compile-gpu-demo", "--gpus", "0,1", "--compile-gpus", "0-3"], recipes=(recipe,))
    assert args.compile_gpus == "0-3"

    default_args = parse_args([command, "compile-gpu-demo", "--gpus", "0"], recipes=(recipe,))
    assert default_args.compile_gpus is None


def test_compile_gpus_rebuild_help_advertises_flag(capsys):
    recipe = _recipe()
    with pytest.raises(SystemExit) as exc:
        parse_args(["rebuild", "--help"], recipes=(recipe,))
    assert exc.value.code == 0
    assert "--compile-gpus" in capsys.readouterr().out


def test_compile_devices_validation_overlap_and_hardware_parity(tmp_path):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("")
    configuration = Configuration.load(cfg_path)
    recipe = _recipe()
    model = ResolvedModel(recipe, recipe.checkpoints[0])
    gpus = tuple(_gpu(i) for i in range(4))
    host = preparation.Host(gpus, None)

    # Default omitted keeps compile_gpus empty.
    default_plan = preparation.derive(configuration, model, host, gpus="0,1")
    assert default_plan.compile_gpus == ()
    assert default_plan.to_dict()["compile_gpus"] == []

    # Disjoint idle helpers, overlapping helpers, and single helper GPU are all accepted.
    disjoint = preparation.derive(configuration, model, host, gpus="0,1", compile_gpus="2,3")
    assert tuple(g.index for g in disjoint.compile_gpus) == (2, 3)
    assert disjoint.to_dict()["compile_gpus"] == [2, 3]

    overlapping = preparation.derive(configuration, model, host, gpus="0,1", compile_gpus="0-3")
    assert tuple(g.index for g in overlapping.compile_gpus) == (0, 1, 2, 3)

    single_helper = preparation.derive(configuration, model, host, gpus="0,1", compile_gpus="2")
    assert tuple(g.index for g in single_helper.compile_gpus) == (2,)

    # Invalid syntax, duplicates, reversed ranges, and out-of-range indices fail closed.
    for bad in ("", "abc", "0,0", "0-2,2", "3-1", "0,3-1", "-1", "0,,1"):
        with pytest.raises(UsageError, match="--compile-gpus"):
            preparation.derive(configuration, model, host, gpus="0", compile_gpus=bad)
    with pytest.raises(UsageError, match="increasing ranges"):
        planning.parse_gpus("0,3-1")
    with pytest.raises(UsageError, match="outside the visible device list"):
        preparation.derive(configuration, model, host, gpus="0", compile_gpus="0,4")

    # Hardware parity failures reject mismatched compute capability, model name, or topology.
    mixed_arch_host = preparation.Host((_gpu(0), _gpu(1, capability=(8, 9))), None)
    with pytest.raises(UsageError, match="does not match serving GPU"):
        preparation.derive(configuration, model, mixed_arch_host, gpus="0", compile_gpus="0,1")

    mixed_name_host = preparation.Host((_gpu(0), _gpu(1, name="NVIDIA GeForce RTX 5090")), None)
    with pytest.raises(UsageError, match="does not match serving GPU"):
        preparation.derive(configuration, model, mixed_name_host, gpus="0", compile_gpus="0,1")

    mixed_topology_host = preparation.Host((_gpu(0), _gpu(1, integrated=True)), None)
    with pytest.raises(UsageError, match="does not match serving GPU"):
        preparation.derive(configuration, model, mixed_topology_host, gpus="0", compile_gpus="0,1")

    # --compile-gpus may include serving GPUs but must stay disjoint from non-serving --tuning-gpus replicas.
    disjoint_tuning = preparation.derive(
        configuration, model, host, gpus="0", tuning_gpus="0,1", compile_gpus="0,2",
    )
    assert tuple(g.index for g in disjoint_tuning.tuning_gpus) == (0, 1)
    assert tuple(g.index for g in disjoint_tuning.compile_gpus) == (0, 2)

    with pytest.raises(UsageError, match="overlaps non-serving --tuning-gpus"):
        preparation.derive(configuration, model, host, gpus="0", tuning_gpus="0,1", compile_gpus="0,1")

    # Physical UUID overlap is rejected even when indices differ.
    alias_tuning_gpu = planning.Gpu(
        index=9,
        name=gpus[1].name,
        uuid=gpus[1].uuid,
        total_bytes=gpus[1].total_bytes,
        free_bytes=gpus[1].free_bytes,
        capability=gpus[1].capability,
    )
    plan_with_alias_tuning = planning.replace(default_plan, gpus=(gpus[0],), tuning_gpus=(gpus[0], alias_tuning_gpu))
    with pytest.raises(UsageError, match="overlaps non-serving --tuning-gpus"):
        preparation.compile_devices(plan_with_alias_tuning, host, "0,1")


def test_compile_gpus_rejected_with_multi_host_export_and_debug_serve(tmp_path):
    from ignition.registry import active_recipes

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("")
    recipe = _recipe()

    with active_recipes((recipe,)):
        export_args = parse_args(
            [
                "export", "compile-gpu-demo", "--config", str(cfg_path),
                "--ranks", "2", "--rendezvous", "127.0.0.1:29500", "--compile-gpus", "0,1",
            ],
            recipes=(recipe,),
        )
        with pytest.raises(UsageError, match="--compile-gpus applies to local preparation"):
            serve.export(export_args)

        debug_args = parse_args(
            [
                "debug-serve", "compile-gpu-demo", "--config", str(cfg_path),
                "--ranks", "2", "--rendezvous", "127.0.0.1:29500", "--direct", "--compile-gpus", "0,1",
            ],
            recipes=(recipe,),
        )
        with pytest.raises(UsageError, match="--compile-gpus applies to local preparation"):
            serve.debug_serve(debug_args)


def test_compile_gpus_propagates_through_bootstrap_prepare_recipe_and_preserves_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr("ignition.preparation.source_identity.source_identity", lambda: "test-source")
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("")
    configuration = Configuration.load(cfg_path)
    recipe = _recipe()
    model = ResolvedModel(recipe, recipe.checkpoints[0])
    host = preparation.Host(tuple(_gpu(i) for i in range(4)), None)

    base_plan = preparation.derive(configuration, model, host, gpus="0")
    sharded_plan = preparation.derive(configuration, model, host, gpus="0", compile_gpus="0-3")

    # PreparationManifest and reproduction_args stay identical (compile_gpus is a host resource option).
    assert rebuild_manifest.from_plan(SimpleNamespace(directory=None), base_plan) == (
        rebuild_manifest.from_plan(SimpleNamespace(directory=None), sharded_plan)
    )

    # kw_only=True on BasePreparationConfig.compile_gpus keeps positional recipe subclasses valid
    # and uses None as the unset sentinel matching ForwardCache and CompilePool.
    @dataclass(frozen=True)
    class RecipeConfig(BasePreparationConfig):
        devices: tuple[int, ...] = (0,)

    default_kwargs = common_preparation_kwargs(base_plan, compile_forwards=True, kernel_cache=None, retain_graphs=False)
    assert default_kwargs["compile_gpus"] is None
    default_config = RecipeConfig(devices=(0,), **default_kwargs)
    assert default_config.compile_gpus is None

    kwargs = common_preparation_kwargs(sharded_plan, compile_forwards=True, kernel_cache=None, retain_graphs=False)
    config = RecipeConfig(devices=(0,), **kwargs)
    assert config.compile_gpus == sharded_plan.compile_gpus

    # Default config.compile_gpus=None inherits outer bind_compile_gpus(...), while explicit () disables it.
    with compile_pool.bind_compile_gpus((1,)):
        assert compile_pool._resolve_effective_compile_gpus(default_config.compile_gpus) == (True, (1,))
        disabled_config = RecipeConfig(devices=(0,), compile_gpus=())
        assert compile_pool._resolve_effective_compile_gpus(disabled_config.compile_gpus) == (False, ())

    # prepare_recipe binds compile_gpus for serving preparation and restores context afterward.
    observed: list[tuple[object, ...]] = []

    def fake_prepare(_snapshot, _plan, **_options):
        observed.append(compile_pool.current_compile_gpus())
        return "prepared"

    assert compile_pool.current_compile_gpus() == ()
    assert tuning_replicas.prepare_recipe(fake_prepare, tmp_path, sharded_plan) == "prepared"
    assert observed == [sharded_plan.compile_gpus]
    assert compile_pool.current_compile_gpus() == ()


def test_prepare_recipe_clears_compile_gpus_on_tuning_peers_and_rejects_overlap(tmp_path, monkeypatch):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("")
    configuration = Configuration.load(cfg_path)
    recipe = _recipe()
    model = ResolvedModel(recipe, recipe.checkpoints[0])
    gpus = tuple(_gpu(i) for i in range(4))
    host = preparation.Host(gpus, None)

    plan = preparation.derive(
        configuration, model, host, gpus="0", tuning_gpus="0,1", compile_gpus="0,2",
    )

    # Direct Python Plan overlapping non-serving tuning replica fails closed before spawning.
    overlapping = planning.replace(plan, compile_gpus=(gpus[0], gpus[1]))
    with pytest.raises(ValueError, match="cannot overlap non-serving tuning_gpus"):
        tuning_replicas.prepare_recipe(lambda *a, **k: None, tmp_path, overlapping)

    # Outer bind_compile_gpus overlapping non-serving tuning replica also fails closed.
    plain_tuning_plan = planning.replace(plan, compile_gpus=())
    with compile_pool.bind_compile_gpus((gpus[1],)):
        with pytest.raises(ValueError, match="cannot overlap non-serving tuning_gpus"):
            tuning_replicas.prepare_recipe(lambda *a, **k: None, tmp_path, plain_tuning_plan)

    # Non-serving tuning peers always receive compile_gpus=() while root binds plan.compile_gpus.
    spawned_peers = []
    root_observed = []

    class FakeProcess:
        def __init__(self, *, target, args, name):
            self.name = name
            self.exitcode = 0
            spawned_peers.append(args[4])

        def start(self):
            pass

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return False

    monkeypatch.setattr(
        tuning_replicas.multiprocessing,
        "get_context",
        lambda _method: SimpleNamespace(Process=FakeProcess),
    )

    def fake_prepare(_snapshot, root_plan, **_options):
        root_observed.append((root_plan.compile_gpus, compile_pool.current_compile_gpus()))
        return SimpleNamespace(close=lambda: None)

    tuning_replicas.prepare_recipe(fake_prepare, tmp_path, plan)
    assert len(spawned_peers) == 1
    assert spawned_peers[0]["compile_gpus"] == ()
    assert root_observed == [(plan.compile_gpus, plan.compile_gpus)]


def test_unified_multi_tp_export_validates_and_preserves_compile_gpus(tmp_path, monkeypatch):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("")
    configuration = Configuration.load(cfg_path)
    recipe = _recipe(ranks=(1, 2))
    model = ResolvedModel(recipe, recipe.checkpoints[0])
    host = preparation.Host(tuple(_gpu(i) for i in range(4)), None)

    seen_plans: list[planning.Plan] = []
    launched_cmds: list[list[str]] = []
    real_derive = serve.derive

    def spy_derive(*args, **kwargs):
        plan = real_derive(*args, **kwargs)
        seen_plans.append(plan)
        return plan

    monkeypatch.setattr(serve, "derive", spy_derive)
    monkeypatch.setattr(serve.Host, "discover", classmethod(lambda cls: host))
    monkeypatch.setattr(serve, "_publisher", lambda *a, **k: SimpleNamespace(development=False, namespace="dev"))
    monkeypatch.setattr("ignition.cli.publishing._public_profiles", lambda *a, **k: {})
    monkeypatch.setattr(
        "ignition.preparation.core_snapshot.payload_assemble_lcm",
        lambda child_dirs, combined_dir, **kw: (combined_dir.mkdir(parents=True, exist_ok=True), SimpleNamespace(payloads=1))[1],
    )
    monkeypatch.setattr(
        "ignition.preparation.core_snapshot.payload_convert_cache",
        lambda combined_dir, cache, **kw: SimpleNamespace(entry_path=cache / "entry"),
    )
    monkeypatch.setattr(ResolvedModel, "cached", lambda self, _hub: True)

    args = parse_args(
        [
            "export", "compile-gpu-demo", "--config", str(cfg_path),
            "--tp", "1,2", "--gpus", "0,1", "--compile-gpus", "0-3",
        ],
        recipes=(recipe,),
    )
    rc = serve._export_unified(
        args,
        configuration,
        model,
        None,
        cache=tmp_path / "core_cache",
        repository=None,
        tp_sizes=(1, 2),
        runner=lambda cmd, *, label: launched_cmds.append(list(cmd)),
    )
    assert rc == 0
    assert len(seen_plans) == 2
    assert all(tuple(g.index for g in p.compile_gpus) == (0, 1, 2, 3) for p in seen_plans)
    assert len(launched_cmds) == 2
    for cmd in launched_cmds:
        idx = cmd.index("--compile-gpus")
        assert cmd[idx + 1] == "0-3"

    # A mismatched helper GPU fails unified planning up front before launching any child export.
    bad_host = preparation.Host((_gpu(0), _gpu(1), _gpu(2), _gpu(3, capability=(8, 9))), None)
    monkeypatch.setattr(serve.Host, "discover", classmethod(lambda cls: bad_host))
    launched_cmds.clear()
    with pytest.raises(UsageError, match="does not match serving GPU"):
        serve._export_unified(
            args,
            configuration,
            model,
            None,
            cache=tmp_path / "core_cache",
            repository=None,
            tp_sizes=(1, 2),
            runner=lambda cmd, *, label: launched_cmds.append(list(cmd)),
        )
    assert launched_cmds == []


def test_plan_positional_constructor_preserves_legacy_field_order(tmp_path):
    recipe = _recipe()
    checkpoint = recipe.checkpoints[0]
    gpus = (_gpu(0),)
    sentinel_replica = SimpleNamespace(index=0, count=2)
    sentinel_selection = None
    plan = planning.Plan(
        recipe,
        checkpoint,
        gpus,
        recipe.parameters,
        65536,
        8,
        1024,
        16 * GIB,
        2 * GIB,
        tmp_path,
        (),
        sentinel_replica,
        sentinel_selection,
        1,
    )
    assert plan.hub_cache == tmp_path
    assert plan.tuning_gpus == ()
    assert plan.tuning_replica is sentinel_replica
    assert plan.benchmark_selection is None
    assert plan.lcm_shards == 1
    assert plan.compile_gpus == ()

    with_helpers = planning.Plan(
        recipe,
        checkpoint,
        gpus,
        recipe.parameters,
        65536,
        8,
        1024,
        16 * GIB,
        2 * GIB,
        compile_gpus=(_gpu(0), _gpu(1)),
    )
    assert tuple(g.index for g in with_helpers.compile_gpus) == (0, 1)


def _record_compile_gpus_prepare(directory, _config, *, rank, **_kwargs):
    import json
    from pathlib import Path

    bound = compile_pool.current_compile_gpus()
    (Path(directory) / f"rank-{rank}.json").write_text(
        json.dumps([{"index": g.index, "uuid": g.uuid} for g in bound])
    )
    return SimpleNamespace(
        manifest=lambda: {},
        memory_report={"rank": rank},
        close=lambda: None,
    )


def _rank_group_compile_gpus_coordinator(directory, gpus, mode):
    from ignition.preparation import rank_group

    if mode == "bound":
        config = SimpleNamespace(devices=(0, 1), compile_gpus=None)
        with compile_pool.bind_compile_gpus(gpus):
            with rank_group.prepare_group(directory, config, _record_compile_gpus_prepare):
                pass
    elif mode == "config_only":
        assert compile_pool.current_compile_gpus() == ()
        config = SimpleNamespace(devices=(0, 1), compile_gpus=gpus)
        with rank_group.prepare_group(directory, config, _record_compile_gpus_prepare):
            pass
        assert compile_pool.current_compile_gpus() == ()
    elif mode == "explicit_empty":
        config = SimpleNamespace(devices=(0, 1), compile_gpus=())
        with compile_pool.bind_compile_gpus(gpus):
            with rank_group.prepare_group(directory, config, _record_compile_gpus_prepare):
                pass
            assert compile_pool.current_compile_gpus() == gpus
    else:
        raise AssertionError(f"unexpected mode: {mode}")


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="local rank supervision requires Linux pidfds",
)
@pytest.mark.parametrize("mode", ["bound", "config_only", "explicit_empty"])
def test_prepare_group_propagates_compile_gpus_to_spawned_peers(tmp_path, mode):
    import json
    import multiprocessing

    pytest.importorskip("flare_heliopause")
    gpus = tuple(_gpu(i) for i in range(4))
    proc = multiprocessing.get_context("spawn").Process(
        target=_rank_group_compile_gpus_coordinator,
        args=(str(tmp_path), gpus, mode),
    )
    proc.start()
    try:
        proc.join(timeout=60)
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join()

    expected = [] if mode == "explicit_empty" else [{"index": g.index, "uuid": g.uuid} for g in gpus]
    for rank in (0, 1):
        assert json.loads((tmp_path / f"rank-{rank}.json").read_text()) == expected

