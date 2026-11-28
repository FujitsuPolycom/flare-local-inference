# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Trace and compile prepared forwards in workers without model storage."""

from contextlib import nullcontext
import multiprocessing
import os
import tempfile
import threading
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch
from torch._inductor.compile_worker.subproc_pool import SubprocPool as _REAL_SUBPROC_POOL  # noqa: F401

from ignition import runtime_patches

from . import host_memory
from .compilation import _OPTIONS, _compile_options, _defer_full_collection
from .host_memory import cpu_workers, device_memory_info

# Device memory one compiler worker can hold: its CUDA context plus Inductor's constant folding.
_WORKER_DEVICE_BYTES = 2 << 30
# Minimum unified-memory unit when growing an integrated GPU's pool past its initial admission:
# a small vision or draft forward can report <2 GiB Python RSS before a full-model forward
# spikes Inductor, child C++/ptxas compilers, and unified CUDA context memory together.
_SHARED_GROWTH_WORKER_BYTES = 8 << 30
# A discrete GPU's worker holds only device memory, about 0.7 GiB for Kimi K3's 93-layer forwards.
_DISCRETE_WORKER_DEVICE_BYTES = 1 << 30


@dataclass(frozen=True)
class CompilerResources:
    capacity: int
    available: int
    limit: int
    worker_bytes: int
    headroom: int
    min_worker_bytes: int | None = None


def compiler_resources(device, *, headroom_bytes=0, options=None, compile_workers=None):
    """Sample a rank's device capacity and its host's compiler memory budget."""
    if type(headroom_bytes) is not int or headroom_bytes < 0:
        raise ValueError("headroom_bytes must be a nonnegative byte count")
    explicit_threads = options is not None and "compile_threads" in options
    resolved_options = _compile_options(options)
    limit = min(cpu_workers(compile_workers), cpu_workers())
    if compile_workers is None or explicit_threads:
        limit = min(limit, resolved_options['compile_threads'])
    if torch.cuda.is_initialized():
        # Preparation scratch and declaration examples release back to the CUDA caching allocator
        # before forward compilation; return cached segments to the driver before sampling free memory.
        torch.cuda.empty_cache()
    available = host_memory.available_bytes()
    free = device_memory_info(device)[0]
    shared = torch.cuda.get_device_properties(device).is_integrated
    device_bytes = _WORKER_DEVICE_BYTES if shared else _DISCRETE_WORKER_DEVICE_BYTES
    if not torch.cuda.is_initialized() and free - headroom_bytes < device_bytes:
        torch.cuda.empty_cache()
        free = device_memory_info(device)[0]
    capacity = max(0, (free - headroom_bytes) // device_bytes)
    if compile_workers is None:
        capacity = min(8, capacity)
    if explicit_threads:
        capacity = min(capacity, resolved_options['compile_threads'])
    if shared:
        available = min(available, free)
    shared_device_bytes = device_bytes if shared else 0
    return CompilerResources(
        capacity,
        available,
        limit,
        host_memory.FORWARD_WORKER_BYTES + shared_device_bytes,
        max(host_memory._HEADROOM_BYTES, headroom_bytes if shared else 0),
        min_worker_bytes=host_memory._WORKER_BYTES + shared_device_bytes,
    )


def _minimum_worker_bytes(resource: CompilerResources) -> int:
    if resource.min_worker_bytes is not None:
        return resource.min_worker_bytes
    return max(0, resource.worker_bytes - host_memory.FORWARD_WORKER_BYTES) + host_memory._WORKER_BYTES


def allocate_workers(resources, counts, hosts):
    """Admit forward compiler workers once per host, including zero-worker owners."""
    workers = [0] * len(resources)
    for host in dict.fromkeys(hosts):
        members = [rank for rank, name in enumerate(hosts) if name == host]
        jobs = sum(counts[rank] for rank in members)
        if not jobs:
            continue
        available = min(resources[rank].available for rank in members)
        headroom = max(resources[rank].headroom for rank in members)
        limit = min(jobs, min(resources[rank].limit for rank in members))
        remaining = available - headroom
        for _ in range(limit):
            able = [rank for rank in members if workers[rank] < resources[rank].capacity
                    and resources[rank].worker_bytes <= remaining]
            if not able:
                break
            rank = min(able, key=lambda rank: (workers[rank], rank))
            workers[rank] += 1
            remaining -= resources[rank].worker_bytes
        if not any(workers[rank] for rank in members):
            # Small forwards can fit below the concurrency estimate. Preserve one worker per host
            # under the minimum allowance without multiplying that allowance by the rank count.
            able = [rank for rank in members if resources[rank].capacity
                    and _minimum_worker_bytes(resources[rank]) <= remaining]
            if able:
                workers[able[0]] = 1
            else:
                raise MemoryError(f"host {host!r} has {jobs} missing forwards but no capacity for a forward compiler "
                                  f"({available >> 20} MiB available host memory, {headroom >> 20} MiB headroom)")
    return workers


def _device_worker_bytes(device):
    """Report the device bytes one forward compiler worker holds and whether device memory is shared."""
    shared = torch.cuda.get_device_properties(device).is_integrated
    return (_WORKER_DEVICE_BYTES if shared else _DISCRETE_WORKER_DEVICE_BYTES), shared


def _peak_rss_bytes() -> int:
    """Report this process's peak resident set size in bytes."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        try:
            query = kernel.K32GetProcessMemoryInfo
        except AttributeError:
            query = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
        query.restype = wintypes.BOOL
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        if not query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.PeakWorkingSetSize)
    import resource
    import sys

    self_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_rss = max(0, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    rss = self_rss + child_rss
    return rss if sys.platform == "darwin" else rss * 1024


@_defer_full_collection()
def _compile_forward(payload, device, options, path, num_threads, grad_enabled):
    runtime_patches.apply()
    from .aot import aot_forward
    from .device_binding import bind_device
    from .forward_metadata import loads

    torch.set_num_threads(num_threads)
    torch.set_grad_enabled(grad_enabled)
    torch.cuda.set_device(device)
    # A lent forward's metadata names its owner's GPU; it loads bound to this worker's.
    with bind_device(device):
        forward = loads(payload)
    artifact = aot_forward(forward, options=options)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as file:
        temporary = Path(file.name)
    try:
        artifact.save_compiled_function(str(temporary))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    # The parent admits further workers from this forward's measured host peak.
    return _peak_rss_bytes()


class CompilePool:
    def __init__(self, device, *, headroom_bytes=0, options=None, compile_workers=None, workers=None,
                 max_workers=None, min_workers=None, host_pools=1, host_available=None):
        """Compile forwards in admitted workers, growing as completions report their peak host RSS.

        A rank sized here admits its own worker count from its host and device resources. Ranks
        sharing a host pass counts admitted once per host by `allocate_workers` as `workers`, with
        `host_pools` naming how many active pools share that host's memory budget; `workers` bounds
        growth unless the caller supplies `max_workers`, and `min_workers` sets the floor when a
        heavier forward shrinks concurrency. An explicit `compile_workers` caps growth at that
        process budget rather than the cold 32 GiB per-worker startup estimate, while omitting
        `compile_workers` preserves the 8-worker per-GPU cap and any `compile_threads` limit.
        """
        if type(host_pools) is not int or host_pools < 1:
            raise ValueError("host_pools must be a positive integer")
        self.device = torch.device(device)
        admitted = workers is not None
        resolved_options = _compile_options(options)
        resources = None
        if workers is None:
            resources = compiler_resources(self.device, headroom_bytes=headroom_bytes, options=options,
                                           compile_workers=compile_workers)
            workers = allocate_workers([resources], [resources.limit], ["local"])[0]
        if type(workers) is not int or workers < 1:
            raise ValueError("forward compiler pool requires a positive admitted worker count")
        if min_workers is not None and (type(min_workers) is not int or min_workers < 1 or min_workers > workers):
            raise ValueError("forward compiler pool minimum must be between 1 and its admitted worker count")
        self.workers = workers
        self._initial_workers = workers if min_workers is None else min_workers
        self.compile_workers = compile_workers
        self.headroom_bytes = headroom_bytes
        self.host_pools = host_pools
        self._host_available = (resources.available if host_available is None and resources is not None
                                else host_available)
        self.peak_worker_rss = 0
        self._wave_remaining = 0
        if max_workers is None:
            if admitted:
                max_workers = workers
            else:
                host_limit = max(1, resources.limit // host_pools)
                device_cap = (resources.capacity // host_pools
                              if resources.worker_bytes > host_memory.FORWARD_WORKER_BYTES
                              else resources.capacity)
                max_workers = max(workers, min(host_limit, device_cap))
        if type(max_workers) is not int or max_workers < workers:
            raise ValueError("forward compiler pool maximum must cover its admitted worker count")
        self.max_workers = max_workers
        self._pools = []
        self._shard_capacity = []
        self._shard_pending = []
        self._shard_draining = []
        self._shard_closed = []
        self._reapable_indices = []
        self._spawned_shards = 0
        self._pool_lock = threading.Lock()
        # Nested Inductor pools would escape the host's admitted process budget.
        self.options = dict(resolved_options, compile_threads=1)

    @property
    def pool(self):
        """Report the first active compiler pool, or `None` before the first submission."""
        for index, pool in enumerate(self._pools):
            if not self._shard_closed[index]:
                return pool
        return self._pools[0] if self._pools else None

    def _active_capacity_locked(self) -> int:
        return sum(
            capacity for capacity, draining in zip(self._shard_capacity, self._shard_draining)
            if not draining
        )

    def _live_capacity_locked(self) -> int:
        return sum(
            capacity for capacity, closed in zip(self._shard_capacity, self._shard_closed)
            if not closed
        )

    def _retire_excess_shards_locked(self) -> None:
        if self._active_capacity_locked() <= self.workers:
            return
        active = [index for index, draining in enumerate(self._shard_draining) if not draining]
        remaining = self.workers
        keep = set()
        for index in sorted(active, key=lambda idx: (self._shard_pending[idx] == 0, idx)):
            capacity = self._shard_capacity[index]
            if capacity <= remaining:
                keep.add(index)
                remaining -= capacity
        for index in active:
            if index in keep:
                continue
            self._shard_draining[index] = True
            if self._shard_pending[index] == 0 and not self._shard_closed[index]:
                self._reapable_indices.append(index)

    def _reap_drained_shards(self) -> None:
        with self._pool_lock:
            to_close = []
            while self._reapable_indices:
                index = self._reapable_indices.pop(0)
                if not self._shard_closed[index] and self._shard_pending[index] == 0:
                    self._shard_closed[index] = True
                    to_close.append(self._pools[index])
        for pool in to_close:
            pool.shutdown()

    def submit(self, forward, path):
        from .forward_metadata import dumps

        return self.submit_payload(dumps(forward), path)

    def submit_payload(self, payload, path):
        """Compile a forward serialized by `forward_metadata.dumps`, possibly on another rank, into `path`."""
        self._reap_drained_shards()
        pool, index = self._select_shard()
        try:
            future = pool.submit(_compile_forward, payload, self.device, self.options, str(path),
                                 torch.get_num_threads(), torch.is_grad_enabled())
        except BaseException:
            self._release_slot(index)
            self._reap_drained_shards()
            raise
        if future is not None and hasattr(future, "add_done_callback"):
            future.add_done_callback(lambda _: self._release_slot(index))
        else:
            self._release_slot(index)
        return future

    def _select_shard(self):
        """Reserve a worker slot in an active shard, or create an additional shard of the pool."""
        with self._pool_lock:
            for index, capacity in enumerate(self._shard_capacity):
                if not self._shard_draining[index] and self._shard_pending[index] < capacity:
                    self._shard_pending[index] += 1
                    return self._pools[index], index
            capacity = self.workers - self._active_capacity_locked()
            active_indices = [index for index, draining in enumerate(self._shard_draining) if not draining]
            if capacity < 1 and active_indices:
                # Every admitted worker is busy; queue the forward on the least loaded active shard.
                index = min(active_indices, key=self._shard_pending.__getitem__)
                self._shard_pending[index] += 1
                return self._pools[index], index
            capacity = max(1, capacity)
            from torch._inductor.compile_worker.subproc_pool import SubprocKind, SubprocPool
            from ignition.runtime_patches.workers import append_worker_log

            if self._spawned_shards == 0:
                runtime_patches.apply()
            log_context = append_worker_log() if self._spawned_shards > 0 else nullcontext()
            with log_context:
                if os.name == "nt":
                    pool = ProcessPoolExecutor(capacity, mp_context=multiprocessing.get_context("spawn"))
                else:
                    pool = SubprocPool(capacity, kind=SubprocKind.SPAWN)
            self._spawned_shards += 1
            self._pools.append(pool)
            self._shard_capacity.append(capacity)
            self._shard_pending.append(1)
            self._shard_draining.append(False)
            self._shard_closed.append(False)
            return pool, len(self._pools) - 1

    def _release_slot(self, index):
        # Callback may execute on SubprocPool._read_thread under futures_lock; never call shutdown() here.
        with self._pool_lock:
            self._shard_pending[index] -= 1
            if (self._shard_draining[index]
                    and self._shard_pending[index] == 0
                    and not self._shard_closed[index]):
                self._reapable_indices.append(index)

    def reconfigure(self, *, workers: int, max_workers: int, host_pools: int,
                    min_workers: int | None = None) -> None:
        """Update admitted worker bounds and active host-pool sharing in place."""
        if type(host_pools) is not int or host_pools < 1:
            raise ValueError("host_pools must be a positive integer")
        if type(workers) is not int or workers < 1:
            raise ValueError("forward compiler pool requires a positive admitted worker count")
        if type(max_workers) is not int or max_workers < workers:
            raise ValueError("forward compiler pool maximum must cover its admitted worker count")
        if min_workers is not None and (type(min_workers) is not int or min_workers < 1 or min_workers > workers):
            raise ValueError("forward compiler pool minimum must be between 1 and its admitted worker count")
        with self._pool_lock:
            self.host_pools = host_pools
            self.max_workers = max_workers
            self._initial_workers = workers if min_workers is None else min_workers
            self.workers = workers
            self._retire_excess_shards_locked()
            self._wave_remaining = max(0, workers - self._active_capacity_locked())
        self._reap_drained_shards()

    def observe_worker_rss(self, rss_bytes: int | None, *, remaining: int | None = None) -> int:
        """Adjust admitted worker count from the peak host RSS a completed worker reported."""
        self._reap_drained_shards()
        if rss_bytes is None or rss_bytes <= 0:
            return self.workers
        with self._pool_lock:
            self.peak_worker_rss = max(self.peak_worker_rss, int(rss_bytes))
            if self.max_workers <= self._initial_workers and self.workers <= self._initial_workers:
                return self.workers
            device_bytes, shared = _device_worker_bytes(self.device)
            # Keep the minimum per-worker floor (`host_memory._WORKER_BYTES`) and add a 25% margin to the measured peak.
            unit_bytes = max(host_memory._WORKER_BYTES, (self.peak_worker_rss * 5 + 3) // 4)
            if shared:
                unit_bytes = max(_SHARED_GROWTH_WORKER_BYTES, unit_bytes + device_bytes)
            live_available = host_memory.available_bytes()
            free = device_memory_info(self.device)[0]
            if shared:
                live_available = min(live_available, free)
            if self._host_available is None:
                self._host_available = live_available
            headroom = max(host_memory._HEADROOM_BYTES, self.headroom_bytes if shared else 0)
            budget_cap = max(self._initial_workers,
                             (self._host_available - headroom) // (self.host_pools * unit_bytes))
            spawned = self._live_capacity_locked()
            device_headroom = headroom if shared else self.headroom_bytes
            live_device_additional = max(
                0, (free - device_headroom) // (self.host_pools * device_bytes if shared else device_bytes)
            )
            device_cap = max(self._initial_workers, spawned + live_device_additional)
            ceiling = min(self.max_workers, budget_cap, device_cap)
            if ceiling < self.workers:
                self.workers = ceiling
                self._wave_remaining = 0
                self._retire_excess_shards_locked()
                result = self.workers
            elif self._wave_remaining > 0:
                self._wave_remaining -= 1
                if self._wave_remaining > 0 or self.workers >= ceiling:
                    result = self.workers
                else:
                    live_additional = max(0, (live_available - headroom) // (self.host_pools * unit_bytes))
                    target = min(ceiling, self.workers + live_additional, self.workers * 2)
                    if remaining is not None:
                        target = min(target, max(self.workers, remaining))
                    if target > self.workers:
                        self._wave_remaining = target - self.workers
                        self.workers = target
                    result = self.workers
            elif self.workers >= ceiling:
                result = self.workers
            else:
                live_additional = max(0, (live_available - headroom) // (self.host_pools * unit_bytes))
                target = min(ceiling, self.workers + live_additional, self.workers * 2)
                if remaining is not None:
                    target = min(target, max(self.workers, remaining))
                if target > self.workers:
                    self._wave_remaining = target - self.workers
                    self.workers = target
                result = self.workers
        self._reap_drained_shards()
        return result

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        with self._pool_lock:
            to_close = [
                pool for index, pool in enumerate(self._pools)
                if not self._shard_closed[index]
            ]
            for index in range(len(self._shard_closed)):
                self._shard_closed[index] = True
            self._reapable_indices.clear()
        failure = None
        for pool in to_close:
            try:
                pool.shutdown()
            except BaseException as error:
                if failure is None or (not isinstance(error, Exception) and isinstance(failure, Exception)):
                    failure = error
        if failure is not None:
            if kind is None or (not isinstance(failure, Exception) and issubclass(kind, Exception)):
                raise failure
