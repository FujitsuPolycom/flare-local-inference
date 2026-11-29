# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Avoid deep-copying bundled Inductor graphs and static autotuners during cache deserialization."""

import copy
from dataclasses import replace

from . import _replace


def _shallow_bundled_cache_entry(entry):
    copied = copy.copy(entry)
    if getattr(entry, "compiled_fw", None) is not None:
        copied_fw = copy.copy(entry.compiled_fw)
        if getattr(copied_fw, "result", None) is not None:
            copied_graph = copy.copy(copied_fw.result)
            if getattr(copied_graph, "_triton_bundle", None) is not None:
                copied_graph._triton_bundle = replace(copied_graph._triton_bundle, kernel_artifacts=[])
            copied_fw.result = copied_graph
        copied.compiled_fw = copied_fw
    return copied


def replacements():
    from torch._functorch._aot_autograd import aot_autograd_result

    deserialize_bundled = _replace(aot_autograd_result.deserialize_bundled_cache_entry, (
        (
            "    from copy import deepcopy\n",
            "    from ignition.runtime_patches.aot_autograd import _shallow_bundled_cache_entry\n",
        ),
        (
            "    serializable_copy = deepcopy(entry)",
            "    serializable_copy = _shallow_bundled_cache_entry(entry)",
        ),
    ))
    return [
        (aot_autograd_result, "deserialize_bundled_cache_entry", deserialize_bundled),
    ]
