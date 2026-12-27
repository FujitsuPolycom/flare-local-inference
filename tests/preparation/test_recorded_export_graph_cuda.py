# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Retained export graphs preserve storage and serialize their execution metadata."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires explicit CUDA test opt-in")
def test_export_capture_retains_cuda_handles_and_preserves_storage(tmp_path):
    subprocess.run([sys.executable, "-c",
        "from pathlib import Path; import sys; "
        "from tests.preparation.test_recorded_export_graph_cuda import check_export; "
        "check_export(Path(sys.argv[1]))", str(tmp_path)],
        check=True, timeout=120, cwd=Path(__file__).resolve().parents[2])


def check_export(tmp_path):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch
    from ignition.preparation.capture import capture_forwards
    from ignition.preparation.execution import GraphSignature, PreparedExecution, TuningGraph
    from ignition.preparation.module_images import ModuleImages
    from ignition.preparation.core_file import read_sources
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.runtime_core import (
        Allocation, RuntimeCore, capture_graph, instantiate_graph,
    )

    with ModuleImages() as images:
        torch.cuda.set_device(0)
        storage = CoreStorage()
        with storage:
            source = torch.arange(1024, device="cuda", dtype=torch.float32)
            output = torch.empty_like(source)
            frame = torch.zeros(1, device="cuda", dtype=torch.int32)
            sequence = torch.zeros(1, device="cuda", dtype=torch.int64)
            records = torch.zeros((2, 1, 24), device="cuda", dtype=torch.int64)
            selector = torch.zeros(1, device="cuda", dtype=torch.int32)
            status = torch.ones(1, device="cuda", dtype=torch.int32)
            def forward():
                output.copy_(source * 3.0 + 4.0)
            stream = torch.cuda.Stream()
            graphs, _ = capture_forwards({"decode": forward}, {"decode": GraphSignature("decode", 1, 1)},
                session=SimpleNamespace(capture=nullcontext), device=0, stream=stream,
                pool=storage.graph_pool.id, warmup_storage=storage, retain_graphs=True, compile_decoder=False)
            graph = graphs["decode"]
            assert isinstance(graph, torch.cuda.CUDAGraph)
            assert graph._keep_graph
            assert not graph._has_graph_exec
            assert storage.graph_pool.use_count() >= 1
            before = [(segment["address"], segment["total_size"])
                      for segment in storage.graph_pool.snapshot(include_traces=False)]
            torch.cuda.empty_cache()
            assert before == [(segment["address"], segment["total_size"])
                              for segment in storage.graph_pool.snapshot(include_traces=False)]
            tuner = capture_graph(retain_graphs=True)
            with torch.cuda.graph(tuner, pool=storage.graph_pool.id, stream=stream):
                selector.fill_(1)
            instantiate_graph(tuner)
            buffers = dict(source=source, output=output, frame_index=frame, submission_sequence=sequence,
                completion_records=records, selector=selector, status=status)
            bundle = PreparedExecution(device=0, graphs=graphs, buffers=buffers, max_active=1,
                signatures={"decode": GraphSignature("decode", 1, 1, ("source",))},
                tuning_graphs={"tune": TuningGraph(tuner, ("selector",), "status")})
            manifest = bundle.export_manifest()
            assert all("handle" not in value for value in (*manifest["graphs"], *manifest["tuning_graphs"]))
            with pytest.raises(ValueError, match="must already be instantiated"):
                bundle.manifest()
            path = tmp_path / "rank.json"
            allocations = [Allocation(name, tensor.data_ptr(), tensor.nbytes)
                           for name, tensor in buffers.items()]
            allocations.extend(Allocation(f"graph-pool-{index}", segment["address"], segment["total_size"])
                for index, segment in enumerate(storage.graph_pool.snapshot(include_traces=False)))
            package = RuntimeCore(allocations=allocations, modules={}, kernels=(),
                recorder=images.native, owners=(bundle, storage))
            package.write(path, bundle.graphs, execution=manifest, sources=True)
            index, _ = read_sources(path)
            flags_by_name = {value.name: value.flags for value in index.ranks[0].graphs}
            assert flags_by_name == {"decode": 9, "tune": 1}
            assert all(value.node_count > 0 for value in index.ranks[0].graphs)
            assert not graph._has_graph_exec
            graph.instantiate()
            runtime_manifest = bundle.manifest()
            assert runtime_manifest["graphs"][0]["kind"] == "decode"
            assert "handle" in runtime_manifest["graphs"][0]
            graph.reset()
            graph.reset()
            tuner.reset()


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires explicit CUDA test opt-in")
def test_exported_node_priority_core_loads_and_replays_in_helios(tmp_path):
    from ignition.preparation.module_images import cupti_library

    root = Path(__file__).resolve().parents[2]
    fixture_env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        filter(None, [str(root), str(root / "helios/tests"), os.environ.get("PYTHONPATH")]))}
    subprocess.run([
        sys.executable, str(root / "helios/tests/node_priority_core_fixture.py"), str(tmp_path),
    ], check=True, cwd=root, timeout=120, env=fixture_env)
    subprocess.run([
        "cargo", "test", "--locked", "--release", "--manifest-path", str(root / "helios/Cargo.toml"),
        "--no-default-features", "--features", "runtime-core", "--lib",
        "exported_node_priority_core_instantiates_and_replays_in_helios", "--", "--ignored",
    ], check=True, cwd=root, timeout=180,
        env={
            **os.environ,
            "FLARE_NODE_PRIORITY_TEST_CORE": str(tmp_path),
            "FLARE_NODE_PRIORITY_CUPTI_PATH": str(cupti_library()),
        })


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires explicit CUDA test opt-in")
def test_default_flag_probe_matches_instantiated_graphs_and_leaves_zero_vram():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from tests.preparation.test_recorded_export_graph_cuda import check_flag_probe_parity; "
            "check_flag_probe_parity()",
        ],
        check=True,
        timeout=120,
        cwd=Path(__file__).resolve().parents[2],
    )


def check_flag_probe_parity():
    import torch
    from ignition.preparation import runtime_core
    from ignition.preparation.core_storage import CoreStorage

    torch.cuda.set_device(0)
    with CoreStorage() as storage:
        a = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
        b = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
        out = torch.empty_like(a)
        stream = torch.cuda.Stream()
        # Warm up both in-place and pool-allocating operations before probing.
        with torch.cuda.stream(stream), torch.cuda.use_mem_pool(storage.graph_pool):
            out.copy_(a)
            tmp = torch.mm(a, b)
            out.copy_(tmp + 1.0)
            del tmp
        stream.synchronize()

        runtime_core._DEFAULT_INSTANTIATION_FLAGS.clear()
        free_before, total = torch.cuda.mem_get_info(0)
        reserved_before = torch.cuda.memory_reserved(0)
        probed = runtime_core._default_executable_instantiation_flags()
        free_after, _ = torch.cuda.mem_get_info(0)
        reserved_after = torch.cuda.memory_reserved(0)
        assert reserved_after == reserved_before
        driver_delta = (total - free_after - reserved_after) - (total - free_before - reserved_before)
        assert driver_delta <= 0, f"disposable 1-node flag probe retained {driver_delta} B of driver VRAM"
        assert runtime_core._default_executable_instantiation_flags() == probed

        # 1) Non-allocating captured graph.
        non_alloc = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(non_alloc, pool=storage.graph_pool.id, stream=stream):
            out.copy_(a)
            out.add_(1.0)
        non_alloc.instantiate()
        non_alloc_flags = runtime_core._validated_executable_instantiation_flags(non_alloc)
        assert non_alloc_flags == probed

        # 2) Pool-allocating captured graph (allocating temporary buffers + cuBLAS).
        pool_alloc = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(pool_alloc, pool=storage.graph_pool.id, stream=stream):
            tmp = torch.empty_like(a)
            torch.mm(a, b, out=tmp)
            out.copy_(tmp + 2.0)
            del tmp
        pool_alloc.instantiate()
        pool_alloc_flags = runtime_core._validated_executable_instantiation_flags(pool_alloc)
        assert pool_alloc_flags == probed

        non_alloc.reset()
        pool_alloc.reset()


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires explicit CUDA test opt-in")
def test_export_capture_many_graphs_avoids_driver_vram_growth(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; import sys; "
            "from tests.preparation.test_recorded_export_graph_cuda import check_many_graphs_vram; "
            "check_many_graphs_vram(Path(sys.argv[1]))",
            str(tmp_path),
        ],
        check=True,
        timeout=180,
        cwd=Path(__file__).resolve().parents[2],
    )


def check_many_graphs_vram(tmp_path):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch
    from ignition.preparation.capture import capture_forwards, reset_captured_graphs
    from ignition.preparation.core_file import read_sources
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.execution import GraphSignature, PreparedExecution
    from ignition.preparation.module_images import ModuleImages
    from ignition.preparation.runtime_core import (
        Allocation,
        CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
        RuntimeCore,
    )

    with ModuleImages() as images:
        torch.cuda.set_device(0)
        with CoreStorage() as storage:
            a = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
            b = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
            out = torch.empty_like(a)
            frame = torch.zeros(1, device="cuda", dtype=torch.int32)
            sequence = torch.zeros(1, device="cuda", dtype=torch.int64)
            records = torch.zeros((2, 1, 24), device="cuda", dtype=torch.int64)
            stream = torch.cuda.Stream()

            def workload():
                for _ in range(200):
                    torch.mm(a, b, out=out)
                    out.add_(1.0)

            # Prime capture stream and cuBLAS workspace via one warmup graph first so baseline
            # excludes one-time CUDA/cuBLAS module load and workspace allocation.
            seed_graphs, _ = capture_forwards(
                {"seed": workload},
                {"seed": GraphSignature("decode", 1, 1)},
                session=SimpleNamespace(capture=nullcontext),
                device=0,
                stream=stream,
                pool=storage.graph_pool.id,
                warmup_storage=storage,
                retain_graphs=True,
                compile_decoder=False,
            )
            torch.cuda.synchronize(0)

            def driver_vram_bytes():
                free, total = torch.cuda.mem_get_info(0)
                return total - free - torch.cuda.memory_reserved(0)

            before_driver = driver_vram_bytes()
            count = 40
            functions = {f"g{idx}": workload for idx in range(count)}
            signatures = {f"g{idx}": GraphSignature("decode", 1, 1) for idx in range(count)}
            graphs, _ = capture_forwards(
                functions,
                signatures,
                session=SimpleNamespace(capture=nullcontext),
                device=0,
                stream=stream,
                pool=storage.graph_pool.id,
                warmup_storage=storage,
                retain_graphs=True,
                compile_decoder=False,
            )
            torch.cuda.synchronize(0)
            after_driver = driver_vram_bytes()
            delta_mib = (after_driver - before_driver) / (1 << 20)

            expected_flags = (
                CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
                | CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
            )
            try:
                assert len(graphs) == count
                for name, graph in graphs.items():
                    assert isinstance(graph, torch.cuda.CUDAGraph)
                    assert graph._keep_graph
                    assert not graph._has_graph_exec, f"export graph {name!r} instantiated a live CUgraphExec"
                    assert graph._flare_instantiation_flags == expected_flags

                # Verify storage._cublas_workspace_pool remained active across all 40 captures.
                ws_pool = storage.cublas_workspace_pool()
                snap = torch.cuda.memory_snapshot(include_traces=False)
                active_ws_blocks = [
                    blk
                    for seg in snap
                    if tuple(seg.get("segment_pool_id", ())) == tuple(ws_pool.id)
                    for blk in seg.get("blocks", ())
                    if blk.get("state") == "active_allocated"
                ]
                assert active_ws_blocks, "storage._cublas_workspace_pool lost its active cuBLAS workspace"

                # Retaining 40 live 400-node CUgraphExec executables adds ~48 MiB of driver VRAM;
                # template-only retention keeps growth flat (~0 MiB).
                assert delta_mib < 8.0, (
                    f"expected flat CUDA driver VRAM across {count} export graphs, grew by {delta_mib:.2f} MiB"
                )

                buffers = dict(
                    a=a,
                    b=b,
                    out=out,
                    frame_index=frame,
                    submission_sequence=sequence,
                    completion_records=records,
                )
                bundle = PreparedExecution(
                    device=0,
                    graphs=graphs,
                    buffers=buffers,
                    max_active=1,
                    signatures={f"g{idx}": GraphSignature("decode", 1, 1, ("a",)) for idx in range(count)},
                )
                manifest = bundle.export_manifest()
                allocations = [
                    Allocation(name, tensor.data_ptr(), tensor.nbytes)
                    for name, tensor in buffers.items()
                ]
                for pool_label, pool_id in (
                    ("graph-pool", storage.graph_pool.id),
                    ("cublas-ws-pool", ws_pool.id),
                ):
                    allocations.extend(
                        Allocation(f"{pool_label}-{index}", seg["address"], seg["total_size"])
                        for index, seg in enumerate(snap)
                        if tuple(seg.get("segment_pool_id", ())) == tuple(pool_id)
                    )
                path = tmp_path / "many.json"
                package = RuntimeCore(
                    allocations=allocations,
                    modules={},
                    kernels=(),
                    recorder=images.native,
                    owners=(bundle, storage),
                )
                package.write(path, bundle.graphs, execution=manifest, sources=True)
                index, _ = read_sources(path)
                exported = {entry.name: (entry.flags, entry.node_count) for entry in index.ranks[0].graphs}
                assert len(exported) == count
                assert all(
                    flags == expected_flags and node_count >= 400
                    for flags, node_count in exported.values()
                ), f"unexpected exported graph metadata: {list(exported.items())[:3]}"
            finally:
                reset_captured_graphs({**seed_graphs, **graphs}, drain_device=0)
