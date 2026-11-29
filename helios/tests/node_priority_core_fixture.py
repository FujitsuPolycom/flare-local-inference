# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Export a signed single-rank core with node-priority serving and startup tuning graphs."""

from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from fixture_frontend import server_config
from signing import publisher
from ignition.preparation.capture import capture_forwards
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.execution import GraphSignature, PreparedExecution, TuningGraph
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.runtime_core import capture_graph, export_model, instantiate_graph
from ignition.preparation.scratch import ScratchArena


@torch.no_grad()
def prepare(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    with ModuleImages() as images, CoreStorage() as storage:
        scratch = ScratchArena(device=0, overlap=True)
        source = torch.arange(1024, device="cuda", dtype=torch.float32)
        main_output = torch.zeros_like(source)
        aux_output = torch.zeros_like(source)
        frame = torch.zeros(1, device="cuda", dtype=torch.int32)
        sequence = torch.zeros(1, device="cuda", dtype=torch.int64)
        records = torch.zeros((2, 1, 24), device="cuda", dtype=torch.int64)
        selector = torch.zeros(1, device="cuda", dtype=torch.int32)
        status = torch.ones(1, device="cuda", dtype=torch.int32)
        aux = scratch.auxiliary_stream

        def forward():
            current = torch.cuda.current_stream()
            aux.wait_stream(current)
            with torch.cuda.stream(aux):
                aux_output.copy_(source * 2.0 - 5.0)
            main_output.copy_(source * 3.0 + 4.0)
            current.wait_stream(aux)

        stream = torch.cuda.Stream()
        graphs, _ = capture_forwards(
            {"decode": forward},
            {"decode": GraphSignature("decode", 1, 1, ("source",))},
            session=SimpleNamespace(capture=nullcontext),
            device=0,
            stream=stream,
            pool=storage.graph_pool.id,
            warmup_storage=storage,
            retain_graphs=True,
            compile_decoder=False,
        )
        tuner = capture_graph(retain_graphs=True)
        with torch.cuda.graph(tuner, pool=storage.graph_pool.id, stream=stream):
            selector.fill_(7)
        instantiate_graph(tuner)
        try:
            buffers = dict(
                source=source,
                main_output=main_output,
                aux_output=aux_output,
                frame_index=frame,
                submission_sequence=sequence,
                completion_records=records,
                selector=selector,
                status=status,
            )
            prepared = PreparedExecution(
                device=0,
                graphs=graphs,
                buffers=buffers,
                max_active=1,
                signatures={"decode": GraphSignature("decode", 1, 1, ("source",))},
                tuning_graphs={"tune": TuningGraph(tuner, ("selector",), "status")},
                resources=(storage, scratch),
            )
            prepared.server_config = server_config(root)
            prepared.core_data = None
            export_model(prepared, images, storage, root / "core", options={}, publisher=publisher())
        finally:
            graphs["decode"].reset()
            tuner.reset()


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
