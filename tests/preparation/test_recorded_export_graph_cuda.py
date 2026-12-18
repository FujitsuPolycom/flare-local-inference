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
            runtime_manifest = bundle.manifest()
            assert runtime_manifest["graphs"][0]["kind"] == "decode"
            assert "handle" in runtime_manifest["graphs"][0]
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
def test_recorded_export_graph_preserves_cublas_workspace_and_rejects_dangling_va(tmp_path):
    subprocess.run([sys.executable, "-c",
        "from pathlib import Path; import sys; "
        "from tests.preparation.test_recorded_export_graph_cuda import check_recorded_export_no_exec; "
        "check_recorded_export_no_exec(Path(sys.argv[1]))", str(tmp_path)],
        check=True, timeout=120, cwd=Path(__file__).resolve().parents[2])


def check_recorded_export_no_exec(tmp_path):
    from contextlib import nullcontext
    import json
    from types import SimpleNamespace
    import flare_heliopause
    import torch
    from ignition.preparation.capture import capture_forwards, reset_captured_graphs
    from ignition.preparation.core_file import read_sources
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.execution import GraphSignature, PreparedExecution
    from ignition.preparation.module_images import ModuleImages
    from ignition.preparation.runtime_core import RecordedExportGraph, export_model

    with ModuleImages() as images:
        torch.cuda.set_device(0)
        storage = CoreStorage()
        with storage:
            a = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
            b = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
            out1 = torch.empty((512, 512), device="cuda", dtype=torch.bfloat16)
            out2 = torch.empty((512, 512), device="cuda", dtype=torch.bfloat16)
            frame = torch.zeros(1, device="cuda", dtype=torch.int32)
            sequence = torch.zeros(1, device="cuda", dtype=torch.int64)
            records = torch.zeros((2, 2, 24), device="cuda", dtype=torch.int64)

            def first():
                scratch = torch.empty((16 << 20,), device="cuda", dtype=torch.uint8)
                scratch.zero_()
                del scratch
                torch.mm(a, b, out=out1)

            def second():
                scratch = torch.empty((16 << 20,), device="cuda", dtype=torch.uint8)
                scratch.zero_()
                del scratch
                torch.mm(a, b, out=out2)

            stream = torch.cuda.Stream()
            graphs, _ = capture_forwards(
                {"first": first, "second": second},
                {
                    "first": GraphSignature("decode", 1, 1),
                    "second": GraphSignature("decode", 2, 2),
                },
                session=SimpleNamespace(capture=nullcontext),
                device=0,
                stream=stream,
                pool=storage.graph_pool.id,
                warmup_storage=storage,
                retain_graphs=True,
                retain_executables=False,
                compile_decoder=False,
            )
            assert all(isinstance(g, RecordedExportGraph) for g in graphs.values())
            assert all(not g._retained_graph._has_graph_exec for g in graphs.values())
            assert storage.graph_pool.use_count() >= 3

            ws_pool = storage._cublas_workspace_pool
            assert ws_pool is not None
            ws_blocks = [
                (blk["address"], blk["address"] + blk["size"], blk.get("state"))
                for seg in torch.cuda.memory_snapshot(include_traces=False)
                if seg.get("device") == 0 and tuple(seg.get("segment_pool_id", ())) == tuple(ws_pool.id)
                for blk in seg.get("blocks", ())
            ]
            assert ws_blocks, "cuBLAS workspace pool should have been seeded for capture"
            # On PyTorch versions that retain persistent per-stream cuBLAS workspaces
            # (e.g. PyTorch 2.14), every seeded workspace must stay active_allocated
            # across all captures; on PyTorch 2.15+, ephemeral workspaces allocate
            # inside graph_pool and must remain mapped across empty_cache().

            gp_before = [
                (seg["address"], seg["total_size"])
                for seg in torch.cuda.memory_snapshot(include_traces=False)
                if seg.get("device") == 0 and tuple(seg.get("segment_pool_id", ())) == tuple(storage.graph_pool.id)
            ]
            assert gp_before
            torch.cuda.empty_cache()
            gp_after = [
                (seg["address"], seg["total_size"])
                for seg in torch.cuda.memory_snapshot(include_traces=False)
                if seg.get("device") == 0 and tuple(seg.get("segment_pool_id", ())) == tuple(storage.graph_pool.id)
            ]
            assert gp_before == gp_after

            buffers = dict(
                a=a, b=b, out1=out1, out2=out2,
                frame_index=frame, submission_sequence=sequence, completion_records=records,
            )
            bundle = PreparedExecution(
                device=0,
                graphs=graphs,
                buffers=buffers,
                max_active=2,
                signatures={
                    "first": GraphSignature("decode", 1, 1, ("a", "b")),
                    "second": GraphSignature("decode", 2, 2, ("a", "b")),
                },
            )
            bundle.export_zero_ranges = ()
            bundle.export_events = {}
            bundle.server_config = {}
            bundle.core_data = None
            path = tmp_path / "rank-clean.json"
            export_model(bundle, images, storage, path, options={}, bundle_only=True, sources=True)
            index, _ = read_sources(path)
            flags_by_name = {value.name: value.flags for value in index.ranks[0].graphs}
            assert flags_by_name == {"first": 9, "second": 9}

            # Negative check: marking a captured live allocation inactive causes export to fail closed.
            orig_unused = storage.unused_ranges
            storage.unused_ranges = lambda: [*orig_unused(), (out1.data_ptr(), out1.data_ptr() + out1.nbytes)]
            try:
                bad_path = tmp_path / "rank-dangling.json"
                try:
                    export_model(bundle, images, storage, bad_path, options={}, bundle_only=True, sources=True)
                except Exception as exc:
                    assert "dangling device pointer" in str(exc), str(exc)
                else:
                    raise AssertionError("export_model must fail closed on dangling inactive pointer")
            finally:
                storage.unused_ranges = orig_unused

            reset_captured_graphs(graphs)
