# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiled forwards preserve reads across mutations through multi-output ops and temporary copies."""

import os

import pytest
import torch

from ignition.preparation.compilation import compile_forward

pytestmark = pytest.mark.skipif(os.environ.get('FLARE_RUN_CUDA_TESTS') != '1',
                               reason='requires an explicitly assigned CUDA device')


@torch.library.custom_op('flare_test_storage_cuda::overwrite', mutates_args=('destination',))
def _overwrite(destination: torch.Tensor, value: float) -> None:
    destination.fill_(value)


@_overwrite.register_fake
def _fake_overwrite(destination, value):
    pass


@pytest.mark.parametrize('op', ['split', 'chunk', 'unbind'])
@torch.no_grad()
def test_compiled_multi_output_views_preserve_pre_mutation_values(op):
    buf = torch.arange(1, 9, dtype=torch.float32, device='cuda').reshape(2, 4)
    out = torch.empty(4, dtype=torch.float32, device='cuda')

    def forward():
        x = buf + 5.0
        if op == 'split':
            a, b = torch.split(x, 1, dim=0)
            combined = a.squeeze(0) + b.squeeze(0)
        elif op == 'chunk':
            a, b = torch.chunk(x, 2, dim=0)
            combined = a.squeeze(0) + b.squeeze(0)
        else:
            a, b = torch.unbind(x, dim=0)
            combined = a + b
        _overwrite(buf, 1000.0)
        out.copy_(combined)
        return out

    compiled = compile_forward(forward)
    seed = torch.arange(1, 9, dtype=torch.float32, device='cuda').reshape(2, 4)
    buf.copy_(seed)
    out.fill_(float('nan'))
    actual = compiled().clone()
    buf.copy_(seed)
    out.fill_(float('nan'))
    expected = forward().clone()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.no_grad()
def test_compiled_split_view_of_mutable_storage_observes_mutation():
    buf = torch.arange(1, 9, dtype=torch.float32, device='cuda')
    out = torch.empty(4, dtype=torch.float32, device='cuda')

    def forward():
        a, _ = torch.split(buf, 4)
        _overwrite(buf, 1000.0)
        out.copy_(a + 1.0)
        return out

    compiled = compile_forward(forward)
    buf.copy_(torch.arange(1, 9, dtype=torch.float32, device='cuda'))
    out.fill_(float('nan'))
    actual = compiled().clone()
    torch.testing.assert_close(actual, torch.full((4,), 1001.0, device='cuda'), rtol=0, atol=0)


@torch.no_grad()
def test_compiled_multi_output_fresh_ops_preserve_pre_mutation_values():
    buf = torch.tensor([3.0, 1.0, 4.0, 2.0], dtype=torch.float32, device='cuda')
    out_var_mean = torch.empty((), dtype=torch.float32, device='cuda')
    out_topk = torch.empty(2, dtype=torch.float32, device='cuda')

    def forward():
        stats = torch.var_mean(buf)
        top_values, _ = torch.topk(buf, 2)
        _overwrite(buf, 1000.0)
        out_var_mean.copy_(stats[0] + stats[1])
        out_topk.copy_(top_values)
        return out_var_mean, out_topk

    compiled = compile_forward(forward)
    seed = torch.tensor([3.0, 1.0, 4.0, 2.0], dtype=torch.float32, device='cuda')
    buf.copy_(seed)
    actual_vm, actual_tk = compiled()
    actual_vm, actual_tk = actual_vm.clone(), actual_tk.clone()
    buf.copy_(seed)
    expected_vm, expected_tk = forward()
    torch.testing.assert_close(actual_vm, expected_vm, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(actual_tk, expected_tk, rtol=0, atol=0)


@torch.no_grad()
def test_compiled_copy_does_not_defer_past_mutated_temporary():
    dst = torch.empty(4, dtype=torch.float32, device='cuda')
    dst2 = torch.empty(4, dtype=torch.float32, device='cuda')

    def forward():
        tmp = torch.empty(4, dtype=torch.float32, device='cuda')
        tmp.fill_(5.0)
        y = tmp * 2.0
        dst.copy_(y)
        tmp.fill_(99.0)
        dst2.copy_(tmp)

    compiled = compile_forward(forward)
    dst.fill_(-1.0)
    dst2.fill_(-1.0)
    compiled()
    torch.testing.assert_close(dst, torch.full((4,), 10.0, device='cuda'), rtol=0, atol=0)
    torch.testing.assert_close(dst2, torch.full((4,), 99.0, device='cuda'), rtol=0, atol=0)
