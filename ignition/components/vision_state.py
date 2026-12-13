# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Generation-scoped image and audio features injected into causal text prefill."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class _PrefillFeatureInputs:
    @classmethod
    def allocate(cls, tokens, device):
        return cls(
            torch.full((tokens,), -1, dtype=torch.int32, device=device),
            torch.full((1,), -1, dtype=torch.int32, device=device),
        )

    def buffers(self):
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class PrefillVisionInputs(_PrefillFeatureInputs):
    vision_token_indices: torch.Tensor
    vision_feature_slot: torch.Tensor


class _FeatureArenaState:
    def __init__(self, inputs, prefill, requests, *, token_indices, feature_slot, feature_token,
                 arena_slots, features, hidden):
        self.inputs, self.prefill, self.requests = inputs, prefill, requests
        self.token_indices = token_indices
        self.feature_slot = feature_slot
        self.feature_token = feature_token
        device = inputs.token_ids.device
        self.arena = torch.zeros((arena_slots, features, hidden), dtype=torch.bfloat16, device=device)
        self.generation = torch.zeros(requests.capacity, dtype=torch.int64, device=device)
        self.count = torch.zeros(requests.capacity, dtype=torch.int32, device=device)

    def validate_prefill(self, tokens, lengths):
        b = self.inputs
        slot = b.row_slot_ids[:1].long().clamp(0, self.requests.capacity - 1)
        index = self.token_indices[:tokens.numel()]
        live = torch.arange(tokens.numel(), device=tokens.device) < lengths[0]
        present = index >= 0
        valid = (index == -1) | (present & (index < self.count[slot]) & (index < self.arena.shape[1]))
        if self.feature_token is not None:
            valid &= ~present | (tokens == self.feature_token)
        valid &= ~present | (self.generation[slot] == b.row_generations[0])
        valid &= ~present | ((self.feature_slot >= 0) & (self.feature_slot < self.arena.shape[0]))
        return (~live | valid).all()

    def inject(self, metadata, embedding):
        index = self.token_indices[:embedding.shape[0]]
        slot = self.feature_slot.long().clamp(0, self.arena.shape[0] - 1)
        indices = index.long().clamp(0, self.arena.shape[1] - 1)
        present = (
            (index >= 0)
            & (index < self.arena.shape[1])
            & (self.feature_slot >= 0)
            & (self.feature_slot < self.arena.shape[0])
        )
        embedding.copy_(torch.where(present[:, None], self.arena[slot, indices], embedding))


class VisionState(_FeatureArenaState):
    def __init__(self, inputs, prefill, requests, *, image_token=None, features, hidden, image_slots=None):
        from .capacity import image_capacity

        self.image_token = image_token
        super().__init__(
            inputs,
            prefill,
            requests,
            token_indices=prefill.vision_token_indices,
            feature_slot=prefill.vision_feature_slot,
            feature_token=image_token,
            arena_slots=image_capacity(requests.capacity, image_slots),
            features=features,
            hidden=hidden,
        )


@dataclass(frozen=True)
class PrefillAudioInputs(_PrefillFeatureInputs):
    audio_token_indices: torch.Tensor
    audio_feature_slot: torch.Tensor


class AudioState(_FeatureArenaState):
    def __init__(self, inputs, prefill, requests, *, audio_token=None, features, hidden, audio_slots=None):
        from .capacity import audio_capacity

        self.audio_token = audio_token
        super().__init__(
            inputs,
            prefill,
            requests,
            token_indices=prefill.audio_token_indices,
            feature_slot=prefill.audio_feature_slot,
            feature_token=audio_token,
            arena_slots=audio_capacity(requests.capacity, audio_slots),
            features=features,
            hidden=hidden,
        )
