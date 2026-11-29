# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compiler workers receive tensor layouts and aliases without tensor contents."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses import FakeTensor

from ignition.preparation.forward_metadata import dumps, loads


@pytest.mark.parametrize("integrated,expected", [(False, 2), (True, 1)])
def test_compiler_concurrency_accounts_for_shared_device_ram(monkeypatch, integrated, expected):
    from ignition.preparation import compile_pool, host_memory

    free = (24 if host_memory.os.name == "nt" else 2) if integrated else 72
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free << 30, 121 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=integrated))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 72 << 30)
    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)
    pool = compile_pool.CompilePool("cuda:0")
    assert pool.workers == expected
    assert pool.options["compile_threads"] == 1


def test_forward_compiler_uses_explicit_host_budget_without_eight_worker_cap(monkeypatch):
    from ignition.preparation import compile_pool, host_memory

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (96 << 30, 96 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 1032 << 30)
    monkeypatch.setattr(host_memory, "cpu_workers", lambda requested=None: requested or 64)
    monkeypatch.setattr(compile_pool, "cpu_workers", host_memory.cpu_workers)
    assert compile_pool.CompilePool("cuda:0", compile_workers=32).workers == 32
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (12 << 30, 96 << 30))
    # A discrete GPU's worker holds 1 GiB.
    assert compile_pool.CompilePool("cuda:0", compile_workers=32, headroom_bytes=2 << 30).workers == 10


def test_metadata_preserves_tensor_aliases_and_offsets():
    storage = torch.empty(1024, dtype=torch.uint8)
    original = SimpleNamespace(storage=storage, part=storage.view(torch.float32)[16:48],
        alias=storage.view(torch.bfloat16), independent=torch.empty(1024, dtype=torch.uint8))
    original.again = original.part
    restored = loads(dumps(original))
    assert restored.again is restored.part
    assert isinstance(restored.storage, FakeTensor)
    for name in ('storage', 'part', 'alias', 'independent'):
        source, target = getattr(original, name), getattr(restored, name)
        assert (target.shape, target.stride(), target.storage_offset(), target.dtype, target.device) == (
            source.shape, source.stride(), source.storage_offset(), source.dtype, source.device)
    assert restored.storage.untyped_storage()._cdata == restored.part.untyped_storage()._cdata
    assert restored.storage.untyped_storage()._cdata == restored.alias.untyped_storage()._cdata
    assert restored.storage.untyped_storage()._cdata != restored.independent.untyped_storage()._cdata


def test_metadata_size_is_independent_of_storage_size():
    small = torch.empty(16, device='meta')
    large = torch.empty(1 << 35, device='meta')
    assert len(dumps(large)) < len(dumps(small)) + 32
    restored = loads(dumps(large))
    assert restored.numel() == 1 << 35
    assert restored.untyped_storage().device.type == 'meta'


def test_checkpoint_model_class_loads_in_fresh_worker(tmp_path):
    import subprocess
    import sys

    cache = tmp_path / 'modules'
    source = tmp_path / 'checkpoint'
    source.mkdir()
    (source / 'modeling_test.py').write_text(
        'import torch\n'
        'class CheckpointLayer(torch.nn.Linear):\n'
        '    pass\n'
    )
    payload = tmp_path / 'forward.pkl'
    producer = '''
import sys
from pathlib import Path
from transformers import dynamic_module_utils
from ignition.preparation.forward_metadata import dumps
dynamic_module_utils.HF_MODULES_CACHE = sys.argv[1]
layer = dynamic_module_utils.get_class_from_dynamic_module(
    'modeling_test.CheckpointLayer', sys.argv[2], local_files_only=True)
Path(sys.argv[3]).write_bytes(dumps(layer(16, 32, device='meta')))
'''
    subprocess.run([sys.executable, '-c', producer, str(cache), str(source), str(payload)],
                   check=True, capture_output=True, text=True)
    code = '''
import sys
from pathlib import Path
from transformers import dynamic_module_utils
from torch._subclasses import FakeTensor
from ignition.preparation.forward_metadata import loads
dynamic_module_utils.HF_MODULES_CACHE = sys.argv[1]
assert sys.argv[1] not in sys.path
assert not any(name.startswith('transformers_modules.') for name in sys.modules)
layer = loads(Path(sys.argv[2]).read_bytes())
assert type(layer).__name__ == 'CheckpointLayer'
assert isinstance(layer.weight, FakeTensor)
assert tuple(layer.weight.shape) == (32, 16)
'''
    subprocess.run([sys.executable, '-c', code, str(cache), str(payload)],
                   check=True, capture_output=True, text=True)


def test_preparation_closures_cannot_execute_in_compiler():
    owner = SimpleNamespace(callback=lambda: pytest.fail('preparation must not run'))
    restored = loads(dumps(owner))
    with pytest.raises(RuntimeError, match='process-local resource'):
        restored.callback.anything


@pytest.mark.parametrize("kind", ["storage", "session", "recorded_session"])
def test_preparation_resources_do_not_serialize_active_core_storage(kind):
    from b12x.preparation import PreparationSession
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.tensor_metadata import NumericStorage, _NUMERIC_STORAGE
    from ignition.preparation.tuning import RecordedPreparationSession

    with NumericStorage() as registry:
        storage = CoreStorage.__new__(CoreStorage)
        storage.numeric_storage = registry
        resource = storage
        if kind != "storage":
            cls = PreparationSession if kind == "session" else RecordedPreparationSession
            resource = cls.__new__(cls)
            resource.benchmark_storage = storage
        restored = loads(dumps(SimpleNamespace(resource=resource, alias=resource)))
        assert restored.resource is restored.alias
        with pytest.raises(RuntimeError, match="process-local resource"):
            restored.resource.numeric_storage
        assert storage.numeric_storage is registry and _NUMERIC_STORAGE.get() is registry


def test_native_lock_methods_are_not_rebound_in_worker():
    from threading import Lock

    lock = Lock()
    restored = loads(dumps(SimpleNamespace(lock=lock, acquire=lock.acquire)))
    assert not lock.locked()
    with pytest.raises(RuntimeError, match='process-local resource'):
        restored.lock.acquire


def _probe_worker_runtime():
    import os
    import torch
    from ignition import runtime_patches

    torch_root = os.path.dirname(os.path.dirname(os.path.abspath(torch.__file__)))
    return (
        runtime_patches._APPLIED,
        os.environ.get("PYTHONPATH", "").split(os.pathsep),
        torch_root,
    )


@pytest.mark.parametrize('operator', [torch.ops.aten, torch.ops.aten.add, torch.ops.aten.add.Tensor])
def test_resolvable_torch_operator_bindings_survive_worker_roundtrip(operator):
    restored = loads(dumps(SimpleNamespace(operator=operator)))
    assert restored.operator is operator
    if operator is torch.ops.aten:
        result = restored.operator.add.Tensor(torch.ones(1), torch.ones(1))
    else:
        result = restored.operator(torch.ones(1), torch.ones(1))
    assert torch.equal(result, torch.full((1,), 2.))


def test_custom_resolvable_and_rank_local_torch_ops_roundtrip_accurately():
    from ignition.preparation import compilation

    assert compilation._snapshot is not None
    restored_global = loads(dumps(SimpleNamespace(op=torch.ops.flare.snapshot.default)))
    assert restored_global.op is torch.ops.flare.snapshot.default

    @torch.library.custom_op("flare_test_local_ops::rank_only", mutates_args=())
    def _rank_only(x: torch.Tensor) -> torch.Tensor:
        return x

    restored_local = loads(dumps(SimpleNamespace(
        overload=torch.ops.flare_test_local_ops.rank_only.default,
        packet=torch.ops.flare_test_local_ops.rank_only,
        missing_ns=torch.ops.flare_nonexistent_ns_474,
    )))
    with pytest.raises(RuntimeError, match='process-local resource Torch operator binding'):
        restored_local.overload(torch.ones(1))
    with pytest.raises(RuntimeError, match='process-local resource Torch operator binding'):
        restored_local.packet(torch.ones(1))
    with pytest.raises(RuntimeError, match='process-local resource Torch operator binding'):
        restored_local.missing_ns.anything


def test_anonymous_builtin_method_is_process_local():
    import types

    anonymous = torch.ops.aten.add.Tensor._op
    assert isinstance(anonymous, types.BuiltinMethodType) and not anonymous.__name__
    restored = loads(dumps(SimpleNamespace(method=anonymous)))
    with pytest.raises(RuntimeError, match=r'process-local resource .*\.<anonymous>'):
        restored.method()


def test_importable_native_extensions_remain_available_to_workers(monkeypatch):
    import sys
    import types
    from importlib.machinery import ExtensionFileLoader, ModuleSpec

    import torch._C

    assert isinstance(torch._C.__spec__.loader, ExtensionFileLoader)
    restored = loads(dumps(SimpleNamespace(module=torch._C)))
    assert restored.module is torch._C

    editable_name = "flare_editable_ext_test"
    editable = types.ModuleType(editable_name)
    editable_spec = ModuleSpec(editable_name, ExtensionFileLoader(editable_name, "/virtual/editable_ext.so"))
    editable.__spec__ = editable_spec

    class EditableFinder:
        @staticmethod
        def find_spec(fullname, path=None, target=None):
            return editable_spec if fullname == editable_name else None

    monkeypatch.setitem(sys.modules, editable_name, editable)
    monkeypatch.setattr(sys, "meta_path", [EditableFinder, *sys.meta_path])
    restored_editable = loads(dumps(SimpleNamespace(module=editable)))
    assert restored_editable.module is editable


def test_unimportable_native_extension_module_is_process_local():
    import types
    from importlib.machinery import ExtensionFileLoader, ModuleSpec

    extension = types.ModuleType("flare_nonexistent_jit_ext")
    extension.__spec__ = ModuleSpec("flare_nonexistent_jit_ext",
                                    ExtensionFileLoader("flare_nonexistent_jit_ext", "/nonexistent/ext.so"))
    restored = loads(dumps(SimpleNamespace(module=extension)))
    with pytest.raises(RuntimeError, match="process-local resource native extension flare_nonexistent_jit_ext"):
        restored.module.launch


def test_metadata_preserves_custom_tensor_attributes_and_ignores_lazy_fake_attrs():
    from torch._subclasses import FakeTensorMode
    from ignition.preparation.forward_metadata import _tensor_user_attributes

    plain = torch.empty(16, dtype=torch.float32)
    annotated = torch.empty((16, 32), dtype=torch.float8_e4m3fn)
    annotated.sf = torch.empty((16, 1), dtype=torch.int32)
    annotated.scale_mode = "block"
    restored = loads(dumps(SimpleNamespace(plain=plain, annotated=annotated)))
    assert isinstance(restored.plain, FakeTensor)
    assert isinstance(restored.annotated, FakeTensor)
    assert not hasattr(restored.plain, "sf")
    assert isinstance(restored.annotated.sf, FakeTensor)
    assert tuple(restored.annotated.sf.shape) == (16, 1)
    assert restored.annotated.sf.dtype == torch.int32
    assert restored.annotated.scale_mode == "block"

    mode = FakeTensorMode(allow_non_fake_inputs=True)
    fake = mode.from_tensor(torch.ones(4))
    fake.constant = torch.ones(4)
    fake.real_tensor = torch.ones(4)
    fake.item_memo = 1.0
    fake.pytype = torch.Tensor
    fake._debug_trace = "trace"
    fake.user_tag = "keep"
    assert _tensor_user_attributes(fake) == {"user_tag": "keep"}


import enum


class _DynamicIgnitionEnum(enum.Enum):
    __module__ = "ignition.test_enum_identity"
    ALPHA = "alpha"

    def __getattr__(self, name):
        raise AttributeError(name)


def test_metadata_preserves_ignition_enum_and_builtin_subclass_identity(monkeypatch):
    import sys
    import types
    from ignition.preparation.frontend import PromptEncoder

    member = PromptEncoder.PROMPT_JINJA
    assert loads(dumps(member)) is member

    mod = types.ModuleType("ignition.test_enum_identity")
    mod._DynamicIgnitionEnum = _DynamicIgnitionEnum
    monkeypatch.setitem(sys.modules, "ignition.test_enum_identity", mod)
    assert loads(dumps(_DynamicIgnitionEnum.ALPHA)) is _DynamicIgnitionEnum.ALPHA


def test_compile_pool_starts_real_worker_with_runtime_patches_and_sys_path_precedence(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys

    if os.name == "nt":
        pytest.skip("SubprocPool child runtime-patch test targets POSIX SubprocPool")

    sentinel = str(tmp_path / "overlay-site-packages")
    code = '''
import os
import sys
from pathlib import Path

sentinel = sys.argv[1]
output = Path(sys.argv[2])
sys.path.insert(0, sentinel)

from ignition import runtime_patches
from ignition.preparation import compile_pool
from tests.preparation.test_compile_pool import _probe_worker_runtime

assert runtime_patches._APPLIED is False
with compile_pool.CompilePool("cuda:0", workers=1) as pool:
    future = pool.submit_payload(b"invalid", output)
    try:
        future.result(timeout=30)
    except Exception:
        pass
    assert runtime_patches._APPLIED is True
    worker_applied, worker_pythonpath, torch_root = pool.pool.submit(_probe_worker_runtime).result(timeout=30)
assert worker_applied is True
assert worker_pythonpath[0] == sentinel
assert worker_pythonpath[-1] == torch_root
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    subprocess.run([sys.executable, "-c", code, sentinel, str(tmp_path / "dummy.bin")],
                   check=True, env=env, capture_output=True, text=True)


def test_selected_plan_metadata_survives_without_registering_a_worker_plan():
    from b12x.preparation.types import Plan, plan_from_handle, require_prepared

    plan = Plan(contract=SimpleNamespace(component_id='test.layout'), query=None,
                _compile_jobs=lambda *args: (), _memory_requirements=lambda *args: None,
                _materialize=lambda *args: None)
    selected = SimpleNamespace(closed=False, state=SimpleNamespace(tiles=17, scratch=torch.empty(32)),
                               selection=SimpleNamespace(config='selected'))
    object.__setattr__(plan, '_prepared', selected)
    restored = loads(dumps(plan))
    state = require_prepared(restored, 'test.layout')
    assert state.tiles == 17 and isinstance(state.scratch, FakeTensor)
    assert restored.selection.config == 'selected'
    assert restored.handle == plan.handle and plan_from_handle(plan.handle) is plan


def test_attention_layout_restores_before_forwarding_attribute_lookups():
    from b12x.attention._shared.contiguous.api import AttentionPlan, VarlenAttentionPlan

    for kind in (AttentionPlan, VarlenAttentionPlan):
        plan = kind(key=SimpleNamespace(tokens=128), compiled=object(), cutlass_dtype=float)
        restored = loads(dumps(plan))
        assert restored.tokens == 128



# A discrete GPU's worker holds 1 GiB, so 3 GiB free compile three forwards at once.
@pytest.mark.parametrize(("requested", "free_gib", "workers", "threads"),
                         [(None, 95, 8, 1), (None, 3, 3, 1), (32, 95, 32, 1), (32, 3, 3, 1)])
def test_compile_pool_sizes_workers_from_free_device_memory(monkeypatch, requested, free_gib, workers, threads):
    from ignition.preparation import compile_pool

    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free_gib << 30, 96 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr("ignition.preparation.host_memory.available_bytes", lambda: 1032 << 30)
    monkeypatch.setattr(compile_pool, "cpu_workers", lambda requested=None: requested or 64)
    pool = compile_pool.CompilePool("cuda:0", compile_workers=requested)
    assert (pool.workers, pool.options["compile_threads"]) == (workers, threads)


@pytest.mark.parametrize("integrated,workers,threads", [(False, 2, 1), (True, 1, 1)])
def test_compiler_reuses_its_budgeted_worker_pool(monkeypatch, tmp_path, integrated, workers, threads):
    from concurrent.futures import Future
    from torch._inductor.compile_worker import subproc_pool
    from ignition.preparation import compile_pool, host_memory

    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (72 << 30, 121 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=integrated))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 72 << 30)
    executors = []

    class Executor:
        def __init__(self, count, *, kind=None, mp_context=None):
            self.calls, self.closed = [], False
            assert count == workers
            if compile_pool.os.name == "nt":
                assert mp_context.get_start_method() == "spawn"
            else:
                assert kind == subproc_pool.SubprocKind.SPAWN
            executors.append(self)

        def submit(self, function, *arguments):
            self.calls.append(arguments)
            future = Future()
            future.set_result(None)
            return future

        def shutdown(self):
            self.closed = True

    monkeypatch.setattr(subproc_pool, "SubprocPool", Executor)
    monkeypatch.setattr(compile_pool, "ProcessPoolExecutor", Executor)
    with compile_pool.CompilePool("cuda:0") as pool:
        pool.submit(SimpleNamespace(), tmp_path / "first.bin")
        pool.submit(SimpleNamespace(), tmp_path / "second.bin")
    (executor,) = executors
    assert [call[3] for call in executor.calls] == [str(tmp_path / "first.bin"), str(tmp_path / "second.bin")]
    assert all(call[2]["compile_threads"] == threads for call in executor.calls)
    assert executor.closed and compile_pool._OPTIONS["compile_threads"] == 16


@pytest.mark.parametrize("integrated,workers", [(False, 2), (True, 1)])
def test_compilation_preserves_configured_headroom(monkeypatch, integrated, workers):
    from ignition.preparation import compile_pool, host_memory

    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (72 << 30, 121 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=integrated))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 72 << 30)
    assert compile_pool.CompilePool("cuda:0", headroom_bytes=16 << 30).workers == workers
    with pytest.raises(MemoryError, match="headroom"):
        compile_pool.CompilePool("cuda:0", headroom_bytes=(72 << 30) - (512 << 20))


@pytest.mark.parametrize("pools,workers", [(1, [2]), (2, [1, 1]), (4, [1, 1, 0, 0])])
def test_ranks_sharing_a_host_split_its_compilers(monkeypatch, pools, workers):
    from ignition.preparation import compile_pool, host_memory

    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (72 << 30, 96 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 72 << 30)
    resources = [compile_pool.compiler_resources("cuda:0") for _ in range(pools)]
    assert compile_pool.allocate_workers(resources, [16] * pools, ["host"] * pools) == workers


def test_windows_compiler_workers_fit_host_ram_with_larger_device_budget(monkeypatch):
    from ignition.preparation import compile_pool, host_memory

    monkeypatch.setattr(compile_pool, "os", SimpleNamespace(name="nt"))
    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)
    monkeypatch.setattr(compile_pool, "device_memory_info", lambda device: (105 << 30, 110 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=True))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 48 << 30)
    pool = compile_pool.CompilePool("cuda:0", headroom_bytes=8 << 30)
    assert (pool.workers, pool.options["compile_threads"]) == (1, 1)


def test_host_admission_leaves_zero_worker_ranks_when_ram_cannot_cover_every_owner():
    from ignition.preparation.compile_pool import CompilerResources, allocate_workers

    resources = [CompilerResources(32, 104 << 30, 16, 32 << 30, 8 << 30)] * 16
    workers = allocate_workers(resources, [8] * 16, ["host"] * 16)
    assert workers == [1] * 3 + [0] * 13
    assert sum(workers) * (32 << 30) + (8 << 30) == 104 << 30


@pytest.mark.parametrize("limit,capacity,jobs,expected", [(3, 8, 100, 3), (16, 1, 100, 2), (16, 8, 1, 1)])
def test_host_admission_respects_cpu_device_and_missing_work_limits(limit, capacity, jobs, expected):
    from ignition.preparation.compile_pool import CompilerResources, allocate_workers

    resources = [CompilerResources(capacity, 1024 << 30, limit, 32 << 30, 8 << 30)] * 2
    workers = allocate_workers(resources, [jobs, 0], ["host"] * 2)
    assert sum(workers) == expected
    assert max(workers) <= capacity


def test_shared_device_admission_counts_host_and_device_storage_once():
    from ignition.preparation.compile_pool import CompilerResources, allocate_workers

    resources = [CompilerResources(16, 76 << 30, 16, 34 << 30, 8 << 30)] * 4
    assert allocate_workers(resources, [10] * 4, ["host"] * 4) == [1, 1, 0, 0]
    resources = [CompilerResources(16, 84 << 30, 16, 34 << 30, 16 << 30)] * 4
    assert allocate_workers(resources, [10] * 4, ["host"] * 4) == [1, 1, 0, 0]


def test_host_admission_uses_conservative_peer_samples_and_independent_host_budgets():
    from ignition.preparation.compile_pool import CompilerResources, allocate_workers

    resources = [CompilerResources(8, free << 30, limit, 32 << 30, 8 << 30)
                 for free, limit in [(136, 16), (136, 4), (72, 16), (136, 16)]]
    assert allocate_workers(resources, [10] * 4, ["a", "b", "a", "b"]) == [1, 2, 1, 2]


def test_cached_host_needs_no_compiler_capacity_but_missing_work_requires_one():
    from ignition.preparation.compile_pool import CompilerResources, allocate_workers

    resources = [CompilerResources(0, 0, 16, 32 << 30, 8 << 30)]
    assert allocate_workers(resources, [0], ["cached"]) == [0]
    with pytest.raises(MemoryError, match="host 'missing'.*1 missing forwards.*no capacity"):
        allocate_workers(resources, [1], ["missing"])


@pytest.mark.parametrize("shared_bytes,available", [(0, 10), (2, 12), (2, 24)])
def test_minimum_worker_allowance_preserves_one_worker_per_host(shared_bytes, available):
    from ignition.preparation.compile_pool import CompilerResources, allocate_workers

    resources = [CompilerResources(8, available << 30, 16, (32 + shared_bytes) << 30, 8 << 30)] * 4
    assert allocate_workers(resources, [10] * 4, ["a", "b", "a", "b"]) == [1, 1, 0, 0]
    resources = [CompilerResources(8, 11 << 30, 16, 34 << 30, 8 << 30)] * 2
    with pytest.raises(MemoryError, match="no capacity"):
        allocate_workers(resources, [10] * 2, ["a"] * 2)


def test_explicit_forward_workers_are_bounded_by_cpu_affinity(monkeypatch):
    from ignition.preparation import compile_pool, host_memory

    monkeypatch.setattr(host_memory.os, "sched_getaffinity", lambda _: set(range(3)))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 1024 << 30)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (96 << 30, 96 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    assert compile_pool.CompilePool("cuda:0", compile_workers=32).workers == 3


def test_admitted_pool_does_not_resample_resources(monkeypatch):
    from ignition.preparation import compile_pool

    monkeypatch.setattr(compile_pool, "compiler_resources", lambda *args, **kwargs: pytest.fail("resampled"))
    pool = compile_pool.CompilePool("cuda:0", workers=2)
    assert pool.workers == 2 and pool.options["compile_threads"] == 1


@pytest.mark.parametrize("recorded", [False, True])
def test_compiler_does_not_serialize_preparation_session_resources(recorded):
    from contextvars import ContextVar
    from b12x.preparation import PreparationSession
    from ignition.preparation.tuning import RecordedPreparationSession

    session = object.__new__(RecordedPreparationSession if recorded else PreparationSession)
    context = ContextVar("test_preparation_resource")
    token = context.set("owning rank")
    session.resource = token
    try:
        original = SimpleNamespace(session=session, selected=SimpleNamespace(tile=64),
                                   source=torch.empty(16))
        restored = loads(dumps(original))
        assert restored.selected.tile == 64
        assert isinstance(restored.source, FakeTensor)
        with pytest.raises(RuntimeError, match="process-local resource b12x preparation session"):
            restored.session.prepare()
        assert session.resource is token
    finally:
        context.reset(token)


def test_unused_device_worker_capacity_is_absent():
    from ignition.preparation import compile_pool

    assert not hasattr(compile_pool, "device_worker_capacity")
    assert compile_pool._peak_rss_bytes() > (1 << 20)


def _simulate_host(monkeypatch, available, *, free=30 << 30, cpus=16):
    from ignition.preparation import compile_pool, host_memory

    state = {"available": available, "free": free}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (state["free"], 96 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(host_memory, "available_bytes", lambda: state["available"])
    monkeypatch.setattr(compile_pool, "cpu_workers",
                        lambda requested=None, *, pools=1: max(1, (requested or cpus) // pools))
    return state


def test_worker_pool_grows_by_completed_waves_within_eight_per_gpu_cap_and_host_budget(monkeypatch):
    from ignition.preparation import compile_pool

    state = _simulate_host(monkeypatch, 31 << 30)
    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)
    pool = compile_pool.CompilePool("cuda:0")
    # Default per-GPU cap is 8 when compile_workers is None.
    assert (pool.workers, pool.max_workers) == (1, 8)
    state["available"] = 29 << 30
    assert pool.observe_worker_rss(2 << 30) == 2
    assert pool.observe_worker_rss(2 << 30) == 4
    # A two-worker increment requires two completions before doubling again.
    assert pool.observe_worker_rss(2 << 30) == 4
    assert pool.observe_worker_rss(2 << 30) == 8
    for _ in range(4):
        assert pool.observe_worker_rss(2 << 30) == 8
    # A later heavy forward shrinks admitted concurrency back to the host's safe ceiling.
    assert pool.observe_worker_rss(16 << 30) == 1


def test_compile_pool_and_forward_cache_enforce_compile_threads_and_eight_per_gpu_cap(monkeypatch):
    from types import MappingProxyType
    from ignition.preparation import aot, compile_pool

    _simulate_host(monkeypatch, 512 << 30, free=95 << 30, cpus=128)
    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 64)

    # Without explicit compile_workers, default per-GPU capacity caps growth at 8 even on a 128-core 96 GiB box.
    default_pool = compile_pool.CompilePool("cuda:0")
    assert (default_pool.workers, default_pool.max_workers) == (8, 8)

    # Explicit compile_options['compile_threads'] caps both initial admission and max_workers,
    # even when an explicit compile_workers budget is larger.
    explicit_opt_pool = compile_pool.CompilePool("cuda:0", options={"compile_threads": 4}, compile_workers=32)
    assert (explicit_opt_pool.workers, explicit_opt_pool.max_workers) == (4, 4)
    assert explicit_opt_pool.observe_worker_rss(1 << 30) == 4

    low_ram_state = _simulate_host(monkeypatch, 31 << 30, free=95 << 30, cpus=128)
    capped_growth = compile_pool.CompilePool("cuda:0", options={"compile_threads": 3})
    assert (capped_growth.workers, capped_growth.max_workers) == (1, 3)
    low_ram_state["available"] = 64 << 30
    assert capped_growth.observe_worker_rss(1 << 30) == 2
    assert capped_growth.observe_worker_rss(1 << 30) == 3
    assert capped_growth.observe_worker_rss(1 << 30) == 3

    # ForwardCache._resource_options preserves explicit compile_threads while letting compile_workers
    # exceed the module-default _OPTIONS['compile_threads'] when options omitted compile_threads.
    _simulate_host(monkeypatch, 512 << 30, free=95 << 30, cpus=64)
    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)
    cache_default = aot.ForwardCache.__new__(aot.ForwardCache)
    cache_default.compile_workers = 32
    cache_default._explicit_compile_threads = None
    cache_default.options = MappingProxyType(compile_pool._compile_options(None))
    res_unconstrained = compile_pool.compiler_resources(
        "cuda:0", options=cache_default._resource_options(), compile_workers=32
    )
    assert (res_unconstrained.limit, res_unconstrained.capacity) == (32, 95)

    cache_explicit = aot.ForwardCache.__new__(aot.ForwardCache)
    cache_explicit.compile_workers = 32
    cache_explicit._explicit_compile_threads = 4
    cache_explicit.options = MappingProxyType(compile_pool._compile_options({"compile_threads": 4}))
    res_constrained = compile_pool.compiler_resources(
        "cuda:0", options=cache_explicit._resource_options(), compile_workers=32
    )
    assert (res_constrained.limit, res_constrained.capacity) == (4, 4)


def test_shrinking_workers_closes_idle_and_draining_excess_shards(monkeypatch, tmp_path):
    from concurrent.futures import Future
    from torch._inductor.compile_worker import subproc_pool
    from ignition.preparation import compile_pool

    state = _simulate_host(monkeypatch, 31 << 30, free=20 << 30, cpus=16)
    executors = []

    class Executor:
        def __init__(self, count, *, kind=None, mp_context=None):
            self.count, self.calls, self.closed = count, [], False
            executors.append(self)

        def submit(self, function, *arguments):
            future = Future()
            self.calls.append((arguments, future))
            return future

        def shutdown(self):
            self.closed = True

    monkeypatch.setattr(subproc_pool, "SubprocPool", Executor)
    monkeypatch.setattr(compile_pool, "ProcessPoolExecutor", Executor)

    with compile_pool.CompilePool("cuda:0") as pool:
        f0 = pool.submit_payload("j0", tmp_path / "j0.bin")
        state["available"] = 29 << 30
        f0.set_result(2 << 30)
        assert pool.observe_worker_rss(2 << 30) == 2

        f1 = pool.submit_payload("j1", tmp_path / "j1.bin")
        f2 = pool.submit_payload("j2", tmp_path / "j2.bin")
        f1.set_result(2 << 30)
        assert pool.observe_worker_rss(2 << 30) == 4
        f2.set_result(2 << 30)

        # Spawn third shard of capacity 2 -> capacities [1, 1, 2].
        batch = [pool.submit_payload(f"b{i}", tmp_path / f"b{i}.bin") for i in range(4)]
        assert [ex.count for ex in executors] == [1, 1, 2]
        # Complete b0 (shard 0) and b1 (shard 1), leaving shard 1 idle while shard 2 still runs b2 and b3!
        batch[0].set_result(2 << 30)
        batch[1].set_result(20 << 30)

        # Heavy 20 GiB RSS shrinks pool.workers from 4 -> 1:
        # idle shard 1 closes immediately, shard 2 is marked draining while b2/b3 remain in-flight, shard 0 stays open!
        assert pool.observe_worker_rss(20 << 30) == 1
        assert [ex.closed for ex in executors] == [False, True, False]

        batch[2].set_result(2 << 30)
        assert executors[2].closed is False
        batch[3].set_result(2 << 30)
        # Reap drained shard 2 on the next caller entry point.
        assert pool.observe_worker_rss(2 << 30) == 1
        assert [ex.closed for ex in executors] == [False, True, True]
    assert [ex.closed for ex in executors] == [True, True, True]


def test_exit_closes_all_shards_when_first_shard_raises_keyboard_interrupt(monkeypatch, tmp_path):
    from concurrent.futures import Future
    from torch._inductor.compile_worker import subproc_pool
    from ignition.preparation import compile_pool

    state = _simulate_host(monkeypatch, 31 << 30)
    executors = []

    class Executor:
        def __init__(self, count, *, kind=None, mp_context=None):
            self.closed = False
            executors.append(self)

        def submit(self, function, *arguments):
            return Future()

        def shutdown(self):
            self.closed = True
            if self is executors[0]:
                raise KeyboardInterrupt("user interrupted shard 0 shutdown")

    monkeypatch.setattr(subproc_pool, "SubprocPool", Executor)
    monkeypatch.setattr(compile_pool, "ProcessPoolExecutor", Executor)

    pool = compile_pool.CompilePool("cuda:0")
    pool.submit_payload("first", tmp_path / "first.bin")
    state["available"] = 28 << 30
    pool.observe_worker_rss(2 << 30)
    pool.submit_payload("second", tmp_path / "second.bin")
    assert len(executors) == 2

    with pytest.raises(KeyboardInterrupt, match="user interrupted shard 0 shutdown"):
        pool.__exit__(None, None, None)
    assert [ex.closed for ex in executors] == [True, True]


def _echo_worker_banner(tag):
    import sys

    print(tag, flush=True)
    print(f"{tag}-err", file=sys.stderr, flush=True)
    return tag


def test_additional_subproc_pool_shards_append_without_truncating_shared_worker_log(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys
    import textwrap

    if os.name == "nt":
        pytest.skip("SubprocPool shared log-file test targets POSIX SubprocPool")

    log_path = tmp_path / "inductor_workers.log"
    code = textwrap.dedent('''
        import sys
        from pathlib import Path
        import torch._inductor.config as inductor_config
        from ignition.preparation import compile_pool
        from tests.preparation.test_compile_pool import _echo_worker_banner

        log_path = Path(sys.argv[1])
        inductor_config.worker_suppress_logging = False
        inductor_config.torchinductor_worker_logpath = str(log_path)

        with compile_pool.CompilePool("cuda:0", workers=1, max_workers=2) as pool:
            s0, i0 = pool._select_shard()
            try:
                assert s0.submit(_echo_worker_banner, "SHARD_ZERO_LOG_MARKER").result(timeout=30) == "SHARD_ZERO_LOG_MARKER"
                assert "SHARD_ZERO_LOG_MARKER" in log_path.read_text()
                pool.reconfigure(workers=2, max_workers=2, host_pools=1)
                s1, i1 = pool._select_shard()
                try:
                    assert s1 is not s0
                    assert s1.submit(_echo_worker_banner, "SHARD_ONE_LOG_MARKER").result(timeout=30) == "SHARD_ONE_LOG_MARKER"
                finally:
                    pool._release_slot(i1)
            finally:
                pool._release_slot(i0)

        contents = log_path.read_text()
        assert "SHARD_ZERO_LOG_MARKER" in contents
        assert "SHARD_ONE_LOG_MARKER" in contents
    ''')
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    subprocess.run([sys.executable, "-c", code, str(log_path)], check=True, env=env, timeout=120)


def test_compiler_resources_reclaims_cached_allocator_segments_when_cuda_initialized(monkeypatch):
    from ignition.preparation import compile_pool, host_memory

    gib = 1 << 30
    state = {"free": round(2.65 * gib), "available": 64 * gib}
    events = []

    def empty_cache():
        events.append("empty_cache")
        state["free"] = round(11.4 * gib)
        state["available"] = 72 * gib

    def available_bytes():
        events.append("available_bytes")
        return state["available"]

    def mem_get_info(device):
        events.append("mem_get_info")
        return state["free"], 96 * gib

    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)
    monkeypatch.setattr(compile_pool, "cpu_workers", lambda requested=None: requested or 16)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(host_memory, "available_bytes", available_bytes)
    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    uninitialized = compile_pool.compiler_resources("cuda:0")
    assert events == ["available_bytes", "mem_get_info"]
    assert (uninitialized.capacity, uninitialized.available) == (2, 64 * gib)

    events.clear()
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    initialized = compile_pool.compiler_resources("cuda:0")
    assert events == ["empty_cache", "available_bytes", "mem_get_info"]
    assert (initialized.capacity, initialized.available) == (8, 72 * gib)

    state["free"] = round(2.65 * gib)
    explicit = compile_pool.compiler_resources("cuda:0", compile_workers=16)
    assert explicit.capacity == 11


def test_integrated_gpu_small_forward_rss_enforces_eight_gib_unified_memory_floor(monkeypatch):
    from ignition.preparation import compile_pool, host_memory

    gib = 1 << 30
    state = {"available": round(16.4 * gib), "free": round(12.4 * gib)}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (state["free"], 122 * gib))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=True))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(host_memory, "available_bytes", lambda: state["available"])
    monkeypatch.setattr(compile_pool, "cpu_workers",
                        lambda requested=None, *, pools=1: max(1, (requested or 20) // pools))

    constrained = compile_pool.CompilePool("cuda:0", headroom_bytes=1 * gib)
    assert constrained.workers == 1
    state["available"] = round(12.1 * gib)
    assert constrained.observe_worker_rss(round(1.3 * gib)) == 1

    state["available"] = 44 * gib
    state["free"] = 44 * gib
    spacious = compile_pool.CompilePool("cuda:0", headroom_bytes=1 * gib)
    assert spacious.workers == 1
    state["available"] = 40 * gib
    assert spacious.observe_worker_rss(round(1.3 * gib)) == 2
    assert spacious.observe_worker_rss(round(1.3 * gib)) == 4
    assert spacious.observe_worker_rss(round(1.3 * gib)) == 4


class _Forward:
    def __init__(self, variant, name):
        self.compilation_variant = variant
        self.name = name


class _Artifact:
    def __init__(self, execute):
        from inspect import signature
        from ignition.preparation.aot import StorageBackend
        from torch._dynamo.guards import GuardManagerWrapper

        backend = StorageBackend.__new__(StorageBackend)
        backend.artifact = SimpleNamespace(inner_fn=SimpleNamespace(compiled_fn=execute))
        backend._serialized_artifact = b"portable backend"
        backend._cuda_allocation_sizes = ()
        backend._tuning_frozen = False
        guards = SimpleNamespace(check=lambda arguments: isinstance(arguments["forward"], _Forward),
                                 check_verbose=lambda arguments: "forward type differs")
        self._artifacts = SimpleNamespace(signature=signature(lambda forward: None),
            runtime_env=SimpleNamespace(closure=()), guard_manager=GuardManagerWrapper(root=guards),
            compiled_fn=backend, guards_state=b"portable guards", compiler_graph=SimpleNamespace())
        self.fn = execute

    def __call__(self, owner):
        self.fn(owner)

    def save_compiled_function(self, path):
        assert Path(path).exists()


def _probe_wave_rank(rank, store, root, outcome, probe_rss, available, integrated, fail_probe_setup=False):
    from concurrent.futures import Future
    from contextlib import nullcontext
    from datetime import timedelta
    from pathlib import Path
    from types import MappingProxyType

    import torch.distributed as dist

    from ignition.preparation import aot, compile_pool, host_memory, inductor_tuning

    messages = []
    pool_events = []
    submit_count = 0
    try:
        class Pool:
            def __init__(self, device, **kwargs):
                if fail_probe_setup and rank == 0:
                    raise RuntimeError("injected probe pool setup failure on rank 0")
                self.workers = kwargs["workers"]
                self.max_workers = kwargs["max_workers"]
                self.min_workers = kwargs.get("min_workers")
                self.host_pools = kwargs["host_pools"]
                self.peak_worker_rss = 0
                self._wave_remaining = 0
                pool_events.append(("open", self.workers, self.max_workers, self.host_pools, self.min_workers))

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pool_events.append(("close", self.workers, self.max_workers, self.host_pools, self.min_workers))

            def reconfigure(self, *, workers, max_workers, host_pools, min_workers=None):
                previous = self.workers
                self.workers = workers
                self.max_workers = max_workers
                self.min_workers = min_workers
                self.host_pools = host_pools
                self._wave_remaining = max(0, workers - previous)
                pool_events.append(("reconfigure", self.workers, self.max_workers, self.host_pools, self.min_workers))

            def observe_worker_rss(self, rss_bytes, *, remaining=None):
                if self._wave_remaining > 0:
                    self._wave_remaining -= 1
                    if self._wave_remaining > 0:
                        return self.workers
                if self.workers < self.max_workers:
                    target = min(self.max_workers, self.workers * 2)
                    if remaining is not None:
                        target = min(target, max(self.workers, remaining))
                    if target > self.workers:
                        self._wave_remaining = target - self.workers
                        self.workers = target
                        pool_events.append(("grow", self.workers))
                return self.workers

            def submit(self, forward, path):
                import pickle

                return self.submit_payload(pickle.dumps(forward), path)

            def submit_payload(self, payload, path):
                nonlocal submit_count
                import pickle

                submit_count += 1
                forward = pickle.loads(payload)
                Path(path).write_text(f"{forward.name} compiled by rank {rank}")
                future = Future()
                future.set_result(probe_rss)
                return future

        class Selections(inductor_tuning.InductorSelections):
            def register(self, bound):
                state = bound.artifact._artifacts
                self.forwards[id(bound)] = state.compiled_fn, state.compiler_graph, {}

            def freeze(self, bound):
                self.forwards[id(bound)][0]._tuning_frozen = True

        shared_bytes = compile_pool._WORKER_DEVICE_BYTES if integrated else 0
        compile_pool.CompilePool = Pool
        compile_pool.compiler_resources = lambda *args, **kwargs: compile_pool.CompilerResources(
            8,
            available,
            16,
            host_memory.FORWARD_WORKER_BYTES + shared_bytes,
            8 << 30,
            min_worker_bytes=host_memory._WORKER_BYTES + shared_bytes,
        )
        inductor_tuning.InductorSelections = Selections
        torch.cuda.current_stream = lambda device: SimpleNamespace(synchronize=lambda: None)
        aot._guard_code_cache = lambda path: nullcontext()
        aot.ForwardCache._allocation_sizes = lambda self, path: ()
        aot.ForwardCache._load = lambda self, forward, path, required=False, before_run=None: aot.BoundForward(
            _Artifact(lambda owner: None), forward, True)

        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=4,
                                timeout=timedelta(seconds=30))
        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache.root, cache.device, cache.headroom_bytes = Path(root), "cpu", 0
        cache._explicit_compile_threads = None
        cache.options, cache.compile_workers, cache.lock_gpu_clocks = MappingProxyType({}), None, False

        functions = {f"f{index:02d}": _Forward("shared", f"f{index:02d}") for index in range(32)}
        signatures = {name: name for name in functions}
        coordinator = SimpleNamespace(
            group=dist.group.WORLD, ranks=(0, 1, 2, 3), spans_hosts=False, hosts=("host",) * 4,
            local_ranks=4, barrier=lambda key, ranks: dist.monitored_barrier(group=dist.group.WORLD))
        try:
            selected = cache._prepare_ranks(
                functions, signatures, coordinator, progress=messages.append,
                materialize=None, warmup=nullcontext, before_run=None)
            outcome.put((rank, ("ok", sorted(selected), pool_events, messages, submit_count)))
        except RuntimeError as error:
            outcome.put((rank, ("error", str(error), pool_events, messages, submit_count)))
    except Exception:
        import traceback

        outcome.put((rank, ("unexpected", traceback.format_exc(), pool_events, messages, submit_count)))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_rss_probe_wave_doubles_gradually_instead_of_jumping_to_max_and_respects_integrated_floor(tmp_path):
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    # 1) Discrete 88 GiB host: initial [1, 1, 0, 0] (2 workers) steps 2x to [1, 1, 1, 1] (4 workers),
    # never jumping 8x to [4, 4, 4, 4] right after probe, then grows 1 -> 2 -> 4 per rank across completed waves.
    root_discrete = tmp_path / "discrete"
    root_discrete.mkdir()
    outcome1 = context.Queue()
    procs1 = [
        context.Process(
            target=_probe_wave_rank,
            args=(rank, tmp_path / "store1", root_discrete, outcome1, 2 << 30, 88 << 30, False, False),
        )
        for rank in range(4)
    ]
    for proc in procs1:
        proc.start()
    try:
        res1 = dict(outcome1.get(timeout=90) for _ in procs1)
        for proc in procs1:
            proc.join(timeout=30)
            assert proc.exitcode == 0
        for rank in range(4):
            status, names, events, messages, submits = res1[rank]
            assert status == "ok", f"rank {rank} failed: {names}"
            assert len(names) == 32 and submits > 0
            assert any("2 compiler workers; per rank [1, 1, 0, 0]" in msg for msg in messages)
            assert any("4 compiler workers; per rank [1, 1, 1, 1]" in msg for msg in messages)
            assert not any("per rank [4, 4, 4, 4]" in msg for msg in messages)
            # Each rank's pool then grows wave-by-wave (1 -> 2 -> 4) within max_workers=4.
            grows = [ev[1] for ev in events if ev[0] == "grow"]
            assert grows == [2, 4]
    finally:
        for proc in procs1:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)

    # 2) Integrated unified-memory host (24 GiB available, 8 GiB headroom -> 16 GiB usable):
    # initial 34 GiB unit admits [1, 0, 0, 0] via 4 GiB min fallback; light 1.2 GiB probe RSS MUST enforce
    # the 8 GiB _SHARED_GROWTH_WORKER_BYTES floor -> at most 2 workers ([1, 1, 0, 0]), never 4!
    root_integrated = tmp_path / "integrated"
    root_integrated.mkdir()
    outcome2 = context.Queue()
    procs2 = [
        context.Process(
            target=_probe_wave_rank,
            args=(rank, tmp_path / "store2", root_integrated, outcome2, 1200 << 20, 24 << 30, True, False),
        )
        for rank in range(4)
    ]
    for proc in procs2:
        proc.start()
    try:
        res2 = dict(outcome2.get(timeout=90) for _ in procs2)
        for proc in procs2:
            proc.join(timeout=30)
            assert proc.exitcode == 0
        for rank in range(4):
            status, _, _, messages, _ = res2[rank]
            assert status == "ok"
            assert any("1 compiler workers; per rank [1, 0, 0, 0]" in msg for msg in messages)
            assert any("2 compiler workers; per rank [1, 1, 0, 0]" in msg for msg in messages)
    finally:
        for proc in procs2:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)


def test_probe_setup_failure_aborts_all_ranks_before_peer_probe_compilation(tmp_path):
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    root = tmp_path / "probe_fail"
    root.mkdir()
    outcome = context.Queue()
    procs = [
        context.Process(
            target=_probe_wave_rank,
            args=(rank, tmp_path / "store_fail", root, outcome, 2 << 30, 88 << 30, False, True),
        )
        for rank in range(4)
    ]
    for proc in procs:
        proc.start()
    try:
        res = dict(outcome.get(timeout=60) for _ in procs)
        for proc in procs:
            proc.join(timeout=30)
            assert proc.exitcode == 0
        for rank in range(4):
            status, detail, _, messages, submits = res[rank]
            assert status == "error"
            assert "injected probe pool setup failure on rank 0" in detail
            # Peer rank 1 must abort immediately without launching probe compilations!
            assert submits == 0
            assert any(msg.startswith("Compile model forwards failed in") for msg in messages)
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)
