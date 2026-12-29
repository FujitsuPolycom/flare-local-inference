# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Trace FlashInfer sampling operators with explicit persistent workspace inputs."""

import functools
import math
import sys

import torch

# FlashInfer's RadixTopKMaskLogitsMultiCTA and RadixTopKRenormProbMultiCTA
# (local-inference-lab/flashinfer@98971d932b0a, include/flashinfer/topk.cuh and
# csrc/renorm.cu):
# - RadixTopKMaskLogitsMultiCTA returns cudaErrorNotSupported for multi-CTA rows
#   when multiProcessorCount <= 16.
# - Both multi-CTA kernels reserve 2080 B of aligned fixed dynamic shared memory
#   (histogram[256] + suffix_sum[256] + 5 32-bit scalars); 4096 B conservatively
#   bounds fixed dynamic plus static CUB BlockReduce shared memory when sizing
#   ctas_per_group.
_RADIX_TOPK_MASK_LOGITS_MAX_UNSUPPORTED_SMS = 16
_RADIX_TOPK_FIXED_SMEM = 2080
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


def _max_shared_memory(props) -> int:
    return getattr(props, "shared_memory_per_block_optin", 0) or props.shared_memory_per_block


def _min_compute_sms_recorder():
    device_mod = sys.modules.get("b12x._lib.utils.device")
    if device_mod is None:
        return None
    return getattr(device_mod, "record_min_compute_sms", None)


def _ctas_per_group(vocab, elem_bytes, max_smem, device, smem_overhead=_RADIX_TOPK_SMEM_OVERHEAD):
    vec_size = max(1, 16 // elem_bytes)
    per_cta = (((max_smem - smem_overhead) // elem_bytes) // vec_size) * vec_size
    if per_cta <= 0:
        raise RuntimeError(
            f"shared memory ({max_smem} B) is insufficient for FlashInfer radix top-k on {device}"
        )
    return math.ceil(vocab / per_cta), per_cta


def _record_prob_space_min_compute_sms(probs: torch.Tensor) -> None:
    if probs.device.type != "cuda":
        return
    record_min_compute_sms = _min_compute_sms_recorder()
    if record_min_compute_sms is None:
        return
    props = torch.cuda.get_device_properties(probs.device)
    max_smem = _max_shared_memory(props)
    vocab = probs.shape[-1]
    c_min, _ = _ctas_per_group(vocab, _FP32_BYTES, max_smem, probs.device, _RADIX_TOPK_FIXED_SMEM)
    c_max, _ = _ctas_per_group(vocab, _FP32_BYTES, max_smem, probs.device, _RADIX_TOPK_SMEM_OVERHEAD)
    if c_max <= 1:
        return
    sm_count = props.multi_processor_count
    batch_size = math.prod(probs.shape[:-1])
    # RadixTopKRenormProbMultiCTA launches total_ctas = max(1, min(num_sms // c, batch_size)) * c
    # non-cooperative 1024-thread CTAs with unbounded inter-CTA spin barriers per group; total_ctas
    # is non-monotonic in c, so take the maximum over the [c_min, c_max] overhead range.
    required_sms = max(
        max(1, min(sm_count // c, batch_size)) * c
        for c in range(max(2, c_min), c_max + 1)
    )
    record_min_compute_sms(required_sms)


def _validate_top_k_dtype(top_k: torch.Tensor) -> None:
    if top_k.dtype != torch.int32:
        raise TypeError(
            f"flare::top_k_renorm_probs_inplace requires torch.int32 top_k, got {top_k.dtype}"
        )


@torch.library.custom_op(
    "flare::top_k_renorm_probs_inplace",
    mutates_args=("probs", "row_states"),
)
def _top_k_renorm_probs_inplace(
    probs: torch.Tensor,
    top_k: torch.Tensor,
    row_states: torch.Tensor,
) -> None:
    _validate_top_k_dtype(top_k)
    _record_prob_space_min_compute_sms(probs)
    _raw_sampling_module().top_k_renorm_probs(probs, probs, top_k, 0, True, row_states)


@_top_k_renorm_probs_inplace.register_fake
def _fake_top_k_renorm_probs_inplace(probs, top_k, row_states):
    _validate_top_k_dtype(top_k)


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
    if sm_count > _RADIX_TOPK_MASK_LOGITS_MAX_UNSUPPORTED_SMS:
        return False
    vocab = logits.shape[-1]
    max_smem = _max_shared_memory(props)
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
    prob_space = _use_prob_space_top_k(logits)
    if not prob_space:
        torch.ops.flashinfer.top_k_mask_logits_out(logits, logits, top_k, 0, row_states)
    probabilities = module.softmax(softmax_workspace, logits, None, 1.,
                                   device_support_pdl(logits.device))
    if prob_space:
        torch.ops.flare.top_k_renorm_probs_inplace(probabilities, top_k, row_states)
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
