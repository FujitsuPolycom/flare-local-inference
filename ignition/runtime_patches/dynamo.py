# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind guard-manager lifetime to wrappers, defer input-mutation stream scans, and key AOT SystemInfo by CUDA hardware geometry."""

import inspect
from dataclasses import _HAS_DEFAULT_FACTORY, replace
from functools import wraps

from ignition.errors import PreparationError

from . import _replace


def cuda_hardware_geometry_key(device=None) -> tuple[int, int, int | None, bool, int]:
    """Identify a CUDA GPU by silicon geometry and effective SM count rather than display branding.

    Returns ``(major, minor, shared_memory_per_block_optin, is_integrated, effective_sm_count)``,
    keeping ``effective_sm_count`` last so ``ForwardCache._key_tail[-1]`` continues to expose it.
    """
    import torch

    from ignition.preparation.kv_codec import effective_device_sm_count

    if device is None:
        target = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(device, int) and not isinstance(device, bool):
        target = torch.device("cuda", device)
    else:
        target = torch.device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(target)
    shared_optin = getattr(props, "shared_memory_per_block_optin", None)
    if shared_optin is not None and (type(shared_optin) is not int or shared_optin <= 0):
        raise ValueError(
            f"shared_memory_per_block_optin must be a positive int or None, got {shared_optin!r}"
        )
    effective_sm_count = int(effective_device_sm_count(target, int(props.multi_processor_count)))
    return (
        int(props.major),
        int(props.minor),
        shared_optin,
        bool(getattr(props, "is_integrated", False)),
        effective_sm_count,
    )


def cuda_hardware_geometry_id(device=None) -> str:
    """Format a deterministic, injective hardware-geometry identifier for Dynamo AOT SystemInfo."""
    major, minor, smem, integrated, sms = cuda_hardware_geometry_key(device)
    smem_label = "unknown" if smem is None else str(smem)
    kind = "integrated" if integrated else "discrete"
    return f"sm{major}_{minor}-sms{sms}-smem{smem_label}-{kind}"


def replacements():
    from torch._dynamo import exc
    from torch._dynamo.aot_compile import CompileArtifacts
    from torch._dynamo.guards import CheckFunctionManager
    from torch._dynamo.output_graph import OutputGraph
    from torch._dynamo.package import SystemInfo, _DynamoCacheEntry
    from torch._dynamo.symbolic_convert import SpeculationLog

    initialize_guards = _replace(CheckFunctionManager.__init__, ((
        "        self.guard_manager = guard_manager\n"
        "        self.compile_check_fn(builder, sorted_guards, guard_fail_fn)",
        "        self.guard_manager = guard_manager\n"
        "        guard_manager._check_function_manager = self\n"
        "        self.compile_check_fn(builder, sorted_guards, guard_fail_fn)",
    ),))
    id_ref = _replace(CheckFunctionManager.id_ref, ((
        "            weakref.finalize(\n"
        "                obj, functools.partial(self.invalidate, obj_str=obj_str)\n"
        "            )",
        "            manager_ref = weakref.ref(self)\n"
        "\n"
        "            def invalidated():\n"
        "                manager = manager_ref()\n"
        "                if manager is not None:\n"
        "                    manager.invalidate(obj_str=obj_str)\n"
        "\n"
        "            weakref.finalize(obj, invalidated)",
    ),))
    initialize = SpeculationLog.__init__
    check_mutation = OutputGraph.check_input_mutation_on_current_stream
    check_event = OutputGraph.check_event_record_after_input_mutation
    current_system_info = inspect.unwrap(SystemInfo.__dict__["current"].__func__)

    @wraps(initialize)
    def initialize_speculation_log(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        self.requires_input_mutation_stream_checks = False

    @wraps(check_mutation)
    def check_input_mutation_on_current_stream(self, tx):
        if tx.speculation_log.requires_input_mutation_stream_checks:
            return check_mutation(self, tx)

    @wraps(check_event)
    def check_event_record_after_input_mutation(self, stream_index):
        speculation_log = self.root_tx.speculation_log
        if not speculation_log.requires_input_mutation_stream_checks:
            speculation_log.requires_input_mutation_stream_checks = True
            raise exc.SpeculationRestartAnalysis(
                restart_reason="event recording requires input-mutation stream checks"
            )
        return check_event(self, stream_index)

    @wraps(current_system_info)
    def hardware_geometry_system_info(cls):
        info = current_system_info(cls)
        import torch

        if info.gpu_name is not None and torch.cuda.is_available():
            return replace(info, gpu_name=cuda_hardware_geometry_id())
        return info

    def wrap_system_info_init(owner):
        orig_init = inspect.unwrap(owner.__init__)
        sig = inspect.signature(orig_init)
        if "system_info" not in sig.parameters:
            raise PreparationError(
                f"{owner.__qualname__}.__init__ is missing expected 'system_info' parameter"
            )

        @wraps(orig_init)
        def init_with_current_system_info(self, *args, **kwargs):
            bound = sig.bind(self, *args, **kwargs)
            if (
                "system_info" not in bound.arguments
                or bound.arguments["system_info"] is _HAS_DEFAULT_FACTORY
            ):
                bound.arguments["system_info"] = SystemInfo.current()
            return orig_init(*bound.args, **bound.kwargs)

        return init_with_current_system_info

    return [
        (CheckFunctionManager, "__init__", initialize_guards),
        (CheckFunctionManager, "id_ref", id_ref),
        (SpeculationLog, "__init__", initialize_speculation_log),
        (OutputGraph, "check_input_mutation_on_current_stream", check_input_mutation_on_current_stream),
        (OutputGraph, "check_event_record_after_input_mutation", check_event_record_after_input_mutation),
        (SystemInfo, "current", classmethod(hardware_geometry_system_info)),
        (CompileArtifacts, "__init__", wrap_system_info_init(CompileArtifacts)),
        (_DynamoCacheEntry, "__init__", wrap_system_info_init(_DynamoCacheEntry)),
    ]
