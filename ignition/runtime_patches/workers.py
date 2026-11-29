# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Install compiler fixes in fresh dependency worker processes."""

from contextlib import contextmanager
from contextvars import ContextVar

from torch._inductor.compile_worker.subproc_pool import SubprocPickler
from torch._inductor.compile_worker.utils import _async_compile_initializer

from . import _replace, apply, apply_triton

_APPEND_WORKER_LOG = ContextVar("flare_append_inductor_worker_log", default=False)


@contextmanager
def append_worker_log():
    token = _APPEND_WORKER_LOG.set(True)
    try:
        yield
    finally:
        _APPEND_WORKER_LOG.reset(token)


def _worker_log_mode() -> str:
    return "a" if _APPEND_WORKER_LOG.get() else "w"


class CompilerPickler(SubprocPickler):
    def __init__(self):
        apply_triton()

    def loads(self, data):
        apply()
        return super().loads(data)


def initialize_inductor_worker(orig_ppid, close_fds=()):
    _async_compile_initializer(orig_ppid, close_fds)
    apply()


def replacements():
    from b12x._lib import compile_pool
    from torch._inductor import async_compile, autotune_process, cpu_vec_isa, utils as inductor_utils
    from torch._inductor.compile_worker import subproc_pool, utils

    from .triton import initialize_b12x_worker

    patched_env = _replace(
        inductor_utils.python_subprocess_env,
        (("os.pathsep.join((torch_package_root, *sys.path))",
          "os.pathsep.join((*sys.path, torch_package_root))"),),
    )
    if subproc_pool.SubprocPool.__module__ == "torch._inductor.compile_worker.subproc_pool":
        target_subproc_pool = subproc_pool.SubprocPool
    else:
        from ignition.preparation.compile_pool import _REAL_SUBPROC_POOL

        target_subproc_pool = _REAL_SUBPROC_POOL
    patched_subproc_init = _replace(
        target_subproc_pool.__init__,
        ((
            '    if log_path:\n'
            '        # pyrefly: ignore [bad-assignment]\n'
            '        self.log_file = open(log_path, "w")  # noqa:SIM115',
            '    if log_path:\n'
            '        from ignition.runtime_patches.workers import _worker_log_mode\n'
            '        # pyrefly: ignore [bad-assignment]\n'
            '        self.log_file = open(log_path, _worker_log_mode())  # noqa:SIM115',
        ),),
        allow_applied=True,
    )
    return (
        (compile_pool, "_initialize_worker", initialize_b12x_worker),
        (subproc_pool, "SubprocPickler", CompilerPickler),
        (target_subproc_pool, "__init__", patched_subproc_init),
        (inductor_utils, "python_subprocess_env", patched_env),
        (subproc_pool, "python_subprocess_env", patched_env),
        (autotune_process, "python_subprocess_env", patched_env),
        (cpu_vec_isa, "python_subprocess_env", patched_env),
        (utils, "_async_compile_initializer", initialize_inductor_worker),
        (async_compile, "_async_compile_initializer", initialize_inductor_worker),
        (subproc_pool, "_async_compile_initializer", initialize_inductor_worker),
    )
