# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for preserving ``MappedHostAllocation`` tensor views during forward metadata pickling."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from torch._subclasses.fake_tensor import FakeTensorMode

from ignition.preparation import forward_metadata
from ignition.preparation.device_binding import bind_device
from ignition.preparation.storage_views import MappedHostAllocation


def test_forward_metadata_preserves_mapped_host_views_without_freeing() -> None:
    allocation = object.__new__(MappedHostAllocation)
    allocation.device = torch.device("cuda", 0)
    allocation.nbytes = 16
    allocation.host_view = torch.zeros((4,), dtype=torch.int32, device="cpu")
    with FakeTensorMode():
        allocation.device_view = torch.zeros((4,), dtype=torch.int32, device="cuda:0")
    allocation._host_pointer = 0x12345678
    allocation._closed = False

    holder = SimpleNamespace(mailbox=allocation)
    payload = forward_metadata.dumps(holder)
    restored = forward_metadata.loads(payload)

    restored_mailbox = restored.mailbox
    assert isinstance(restored_mailbox, MappedHostAllocation)
    assert restored_mailbox._closed is True
    assert restored_mailbox._host_pointer == 0
    assert restored_mailbox.nbytes == 16
    assert restored_mailbox.device == torch.device("cuda", 0)
    assert tuple(restored_mailbox.device_view.shape) == (4,)
    assert restored_mailbox.device_view.dtype == torch.int32
    assert tuple(restored_mailbox.host_view.shape) == (4,)
    assert restored_mailbox.host_view.dtype == torch.int32

    # Ensure unpickling under bind_device relocates the device attribute and device_view.
    with bind_device(torch.device("cuda", 1)):
        relocated = forward_metadata.loads(payload).mailbox
    assert isinstance(relocated, MappedHostAllocation)
    assert relocated._closed is True
    assert relocated._host_pointer == 0
    assert relocated.device == torch.device("cuda", 1)
    assert relocated.device_view.device == torch.device("cuda", 1)
    assert tuple(relocated.host_view.shape) == (4,)

    # Disarm the synthetic source instance before teardown.
    allocation._closed = True
    allocation._host_pointer = 0
