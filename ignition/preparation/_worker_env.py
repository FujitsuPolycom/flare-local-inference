# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Torch-free worker environment initializer for spawned compiler subprocesses."""

import os


def set_cuda_visible_devices(cvd: str) -> None:
    """Set a spawned worker process's `CUDA_VISIBLE_DEVICES` before importing Torch or CUDA."""
    os.environ["CUDA_VISIBLE_DEVICES"] = cvd
