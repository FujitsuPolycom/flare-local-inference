# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Replay two PCIe reductions recorded on one capture stream across two ranks."""

from contextlib import ExitStack
from datetime import timedelta
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ignition.preparation.capture import capture_forwards, reset_captured_graphs
from ignition.preparation.collectives import CollectivePreparation
from ignition.preparation.execution import GraphSignature


def _rank(rank, rendezvous):
    from b12x.comm import pcie
    from b12x.preparation import CollectiveRequirement, PreparedCall
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    with ExitStack() as owners:
        dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                                timeout=timedelta(minutes=5))
        owners.callback(dist.destroy_process_group)
        group = dist.group.WORLD
        coordinator = CollectivePreparation(group)
        source = torch.full((8, 5120), rank + 1, device=device, dtype=torch.bfloat16)
        reduced = torch.zeros_like(source)
        output = torch.empty_like(source)
        direct = pcie.AllReduce.from_exchange_group(exchange_group=group, device=device,
            single_channel=True, max_size=source.nbytes, eager_buffer_bytes=source.nbytes)
        owners.callback(direct.close)
        dma = owners.enter_context(pcie.DmaAllReduce(exchange_group=group, device=device, max_bytes=source.nbytes))
        session = owners.enter_context(RecordedPreparationSession(device=device, checkpoint="capture-collectives",
            workload_schema="pcie-reductions", numerical_policy="default", coordinator=coordinator, compile_workers=2))
        direct_plan = direct.plan(source, out=reduced)
        dma_plan = pcie.plan(pcie.dma_query_from_metadata(dma, shape=tuple(reduced.shape), dtype=reduced.dtype),
                             runtime=dma)

        def prepare_direct(state):
            if state.query.surface == "PCIeTwoShotBF16.all_reduce":
                return pcie.twoshot_prepared_call(state, payload=source, out=reduced)
            state.bind_input(source)
            return PreparedCall(run=lambda: state.run_plain(source, reduced), output=reduced, owners=(direct,))

        def prepare_dma(state):
            return PreparedCall(run=lambda: state.run(reduced, out=output), output=output, owners=(dma,))

        session.declare((
            direct_plan.request(name="direct", prepare_call=prepare_direct,
                                collective=CollectiveRequirement(key="direct", ranks=coordinator.ranks)),
            dma_plan.request(name="dma", prepare_call=prepare_dma,
                             collective=CollectiveRequirement(key="dma", ranks=coordinator.ranks)),
        ), coordinator=coordinator)
        session.tune()

        def forward():
            direct.all_reduce(source, plan=direct_plan, out=reduced)
            dma.all_reduce(reduced, plan=dma_plan, out=output)

        stream = torch.cuda.Stream(device=device)
        graphs, _ = capture_forwards({"prefill": forward}, {"prefill": GraphSignature("prefill", 1, 8)},
            session=session, device=device, stream=stream, pool=torch.cuda.graph_pool_handle(),
            collective=(direct, dma), coordinator=coordinator, compile_decoder=False)
        owners.callback(reset_captured_graphs, graphs, drain_device=device)
        session.freeze()
        for scale in (1, 3, 2):
            source.fill_((rank + 1) * scale)
            reduced.zero_()
            output.zero_()
            torch.cuda.synchronize(device)
            dist.barrier()
            graphs["prefill"].replay()
            torch.cuda.synchronize(device)
            # Both ranks receive the first sum, so the second reduction doubles it.
            torch.testing.assert_close(reduced, torch.full_like(reduced, 3 * scale), rtol=0, atol=0)
            torch.testing.assert_close(output, torch.full_like(output, 6 * scale), rtol=0, atol=0)
        # Drain peer replay before ExitStack tears down IPC-shared collective runtimes.
        dist.barrier()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1",
    reason="requires two explicitly assigned CUDA devices for PCIe capture and replay",
)
def test_capture_and_replay_pcie_and_dma_reductions(tmp_path):
    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign two peer-accessible GPUs explicitly"
    assert torch.cuda.device_count() >= 2
    mp.spawn(_rank, args=((tmp_path / "gloo").as_uri(),), nprocs=2, join=True)
