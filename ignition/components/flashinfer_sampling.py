# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Trace FlashInfer sampling operators with explicit persistent workspace inputs."""

import functools
import math

import torch

# Fixed dynamic SMEM in RadixTopKRenormProbMultiCTA is 2080 bytes; reserve 4096 bytes total
# to include static CUB BlockReduce shared memory conservatively.
_RADIX_TOPK_SMEM_OVERHEAD = 4096
_FP32_BYTES = 4


def _sampling():
    from flashinfer import sampling

    return sampling


def device_support_pdl(device):
    from flashinfer.utils import device_support_pdl as _device_support_pdl

    return _device_support_pdl(device)


def probability_filter_workspace_size(rows, vocabulary):
    return _sampling()._top_p_renorm_workspace_size(rows, vocabulary, True)


def probability_filter_workspace(rows, vocabulary, device):
    """Reserve FlashInfer's deterministic top-p workspace before graph capture."""
    return torch.empty(probability_filter_workspace_size(rows, vocabulary),
                       dtype=torch.uint8, device=device)


@functools.cache
def _raw_sampling_module():
    return _sampling().gen_sampling_module().build_and_load()


@torch.library.custom_op(
    "flare::top_k_renorm_probs_out",
    mutates_args=("renorm_probs", "row_states_buffer"),
)
def _top_k_renorm_probs_out(
    probs: torch.Tensor,
    renorm_probs: torch.Tensor,
    maybe_top_k_arr: torch.Tensor | None,
    top_k_val: int,
    row_states_buffer: torch.Tensor,
    is_deterministic: bool,
) -> None:
    _raw_sampling_module().top_k_renorm_probs(
        probs,
        renorm_probs,
        maybe_top_k_arr.int() if maybe_top_k_arr is not None else None,
        top_k_val,
        is_deterministic,
        row_states_buffer,
    )


@_top_k_renorm_probs_out.register_fake
def _fake_top_k_renorm_probs_out(*args):
    pass


def _ctas_per_group(vocab, elem_bytes, max_smem, device):
    vec_size = max(1, 16 // elem_bytes)
    per_cta = (((max_smem - _RADIX_TOPK_SMEM_OVERHEAD) // elem_bytes) // vec_size) * vec_size
    if per_cta <= 0:
        raise RuntimeError(
            f"shared memory ({max_smem} B) is insufficient for FlashInfer radix top-k on {device}"
        )
    return math.ceil(vocab / per_cta), per_cta


def _use_prob_space_top_k(logits):
    """Select in-place probability-space top-k when multi-CTA logits masking is unsupported.

    FlashInfer's RadixTopKMaskLogitsMultiCTA rejects multi-CTA launches on <=16-SM GPUs.
    Single-CTA vocabularies stay on top_k_mask_logits_out (barrier-free). Multi-CTA
    vocabularies whose FP32 post-softmax probabilities fit within multi_processor_count
    concurrent CTAs use deterministic in-place top_k_renorm_probs; larger vocabularies
    fail fast instead of deadlocking RadixTopKRenormProbMultiCTA's inter-CTA barrier.
    """
    device = logits.device
    if device.type != "cuda":
        return False
    props = torch.cuda.get_device_properties(device)
    sm_count = props.multi_processor_count
    if sm_count > 16:
        return False
    vocab = logits.shape[-1]
    max_smem = getattr(props, "shared_memory_per_block_optin", 0) or props.shared_memory_per_block
    logit_ctas, _ = _ctas_per_group(vocab, logits.element_size(), max_smem, device)
    if logit_ctas <= 1:
        return False
    # module.softmax unconditionally widens logits to FP32, so RadixTopKRenormProbMultiCTA
    # always runs with 4-byte elements regardless of the input logits dtype.
    prob_ctas, prob_per_cta = _ctas_per_group(vocab, _FP32_BYTES, max_smem, device)
    if prob_ctas > sm_count:
        raise RuntimeError(
            f"FlashInfer multi-CTA top-k requires {prob_ctas} concurrent CTAs per row "
            f"for vocab_size={vocab} (FP32 per-CTA capacity {prob_per_cta}), exceeding "
            f"{sm_count} SMs on {device}; launching RadixTopKRenormProbMultiCTA would "
            f"deadlock its barrier"
        )
    return True


@torch.compiler.allow_in_graph
def filter_probabilities_out(logits, top_k, top_p, row_states, softmax_workspace,
                             output, top_p_workspace):
    """Consume prepared scores and write filtered probabilities into caller storage."""
    module = _sampling().get_sampling_module()
    if _use_prob_space_top_k(logits):
        probabilities = module.softmax(softmax_workspace, logits, None, 1.,
                                       device_support_pdl(logits.device))
        torch.ops.flare.top_k_renorm_probs_out(
            probabilities, probabilities, top_k, 0, row_states, True)
    else:
        torch.ops.flashinfer.top_k_mask_logits_out(logits, logits, top_k, 0, row_states)
        probabilities = module.softmax(softmax_workspace, logits, None, 1.,
                                       device_support_pdl(logits.device))
    torch.ops.flashinfer.top_p_renorm_probs_out(
        probabilities, output, top_p, 0., True, top_p_workspace)


@torch.compiler.allow_in_graph
def sample_probabilities(probabilities, seed, offset, return_valid=False):
    return _sampling().sampling_from_probs(probabilities, seed=seed, offset=offset,
                                           deterministic=True, check_nan=False, return_valid=return_valid)


@torch.compiler.allow_in_graph
def sample_probabilities_out(probabilities, samples, valid, seed, offset, *, row_independent_rng=False):
    """Sample every row in one launch directly into caller-owned output buffers."""
    _sampling().get_sampling_module()
    torch.ops.flashinfer.sampling_from_probs_out(
        probabilities, samples, valid, None, True, seed, 0, offset, 0, row_independent_rng
    )


@torch.compiler.allow_in_graph
def verify_chain(draft_probs, draft_ids, target_probs, accepted, emitted, seed, offset):
    # Each row draws from its own seed and offset only, so its tokens do not depend on its batch slot.
    return _sampling().chain_speculative_sampling(draft_probs, draft_ids, target_probs,
        accepted, emitted, deterministic=True, seed=seed, offset=offset, row_independent_rng=True)
