/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Internal token-level gRPC service (`flare.prefill.v1.PrefillService`) mounted on
//! Helios's HTTP/2 `tonic` router for disaggregated Prefill/Decode handoffs.

use std::sync::{Arc, Mutex};

use tonic::{Request, Response, Status};

use super::{
    HttpState,
    runtime::{HandoffPut, Prompt},
};
use crate::{
    AdmissionError, Error,
    cache::{ConditioningEvent, PrefixCacheWritePolicy},
    frontend::images::{
        ImageDescription, ImageEncoding, ImageGeometry, ImageInput, ImageSource,
        PreparedImageInput,
    },
    model::{CoreParameters, PromptData, SamplingParameters},
    offload::KvCompression,
};

pub(crate) mod proto {
    tonic::include_proto!("flare.prefill.v1");
}

use proto::{
    EncodedImageInputProto, GetPrefillScopeRequest, PrefillHandoffRequest,
    PrefillHandoffResponse, PrefillScopeResponse,
    prefill_service_server::{PrefillService, PrefillServiceServer},
};

pub(super) const MIN_HANDOFF_GRPC_MESSAGE_BYTES: usize = 64 * 1024 * 1024;

pub(super) fn compression_label(compression: KvCompression) -> &'static str {
    match compression {
        KvCompression::Off => "off",
        KvCompression::Cpu => "cpu",
        KvCompression::Gpu => "gpu",
    }
}

pub(super) fn format_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub(super) fn service(state: Arc<HttpState>) -> PrefillServiceServer<PrefillGrpc> {
    let max_bytes = state.max_body_bytes.max(MIN_HANDOFF_GRPC_MESSAGE_BYTES);
    PrefillServiceServer::new(PrefillGrpc { state })
        .max_decoding_message_size(max_bytes)
        .max_encoding_message_size(max_bytes)
}

pub(super) struct PrefillGrpc {
    state: Arc<HttpState>,
}

struct ActivityTouchGuard<'a>(&'a HttpState);

impl<'a> ActivityTouchGuard<'a> {
    fn new(state: &'a HttpState) -> Self {
        state.touch_activity();
        Self(state)
    }
}

impl Drop for ActivityTouchGuard<'_> {
    fn drop(&mut self) {
        self.0.touch_activity();
    }
}

fn map_error_to_status(error: &Error) -> Status {
    match error {
        Error::Admission(AdmissionError::Invalid(f))
        | Error::Admission(AdmissionError::Grammar(f))
        | Error::Admission(AdmissionError::Image(f))
        | Error::Admission(AdmissionError::Context(f)) => Status::invalid_argument(f.to_string()),
        Error::Admission(AdmissionError::Feature(f)) => Status::unimplemented(f.to_string()),
        Error::Admission(AdmissionError::Conflict(f)) => {
            Status::failed_precondition(f.to_string())
        }
        Error::Admission(AdmissionError::Capacity(f)) => Status::resource_exhausted(f.to_string()),
        Error::Admission(AdmissionError::Unavailable(f)) => Status::unavailable(f.to_string()),
        other => Status::internal(other.to_string()),
    }
}

fn decode_image_encoding(code: u32) -> std::result::Result<ImageEncoding, Status> {
    match code {
        1 => Ok(ImageEncoding::Png),
        2 => Ok(ImageEncoding::Jpeg),
        3 => Ok(ImageEncoding::Webp),
        4 => Ok(ImageEncoding::Gif),
        other => Err(Status::invalid_argument(format!(
            "unsupported encoded image encoding code {other}"
        ))),
    }
}

pub(super) fn encode_image_encoding(encoding: ImageEncoding) -> u32 {
    match encoding {
        ImageEncoding::Png => 1,
        ImageEncoding::Jpeg => 2,
        ImageEncoding::Webp => 3,
        ImageEncoding::Gif => 4,
    }
}

fn decode_image_input(
    proto_img: EncodedImageInputProto,
    token_count: usize,
    processor: &Arc<crate::frontend::images::ImageProcessor>,
) -> std::result::Result<PreparedImageInput, Status> {
    let identity: [u8; 32] = proto_img.identity.try_into().map_err(|_| {
        Status::invalid_argument("encoded image identity must be exactly 32 bytes")
    })?;
    let token_span = proto_img
        .token_span
        .ok_or_else(|| Status::invalid_argument("encoded image missing token_span"))?;
    let feature_range = proto_img
        .feature_range
        .ok_or_else(|| Status::invalid_argument("encoded image missing feature_range"))?;
    let token_start = usize::try_from(token_span.start)
        .map_err(|_| Status::invalid_argument("encoded image token_span.start overflows"))?;
    let token_end = usize::try_from(token_span.end)
        .map_err(|_| Status::invalid_argument("encoded image token_span.end overflows"))?;
    if token_start > token_end || token_end > token_count {
        return Err(Status::invalid_argument(format!(
            "encoded image token_span {token_start}..{token_end} exceeds token count {token_count}"
        )));
    }
    let feat_start = usize::try_from(feature_range.start)
        .map_err(|_| Status::invalid_argument("encoded image feature_range.start overflows"))?;
    let feat_end = usize::try_from(feature_range.end)
        .map_err(|_| Status::invalid_argument("encoded image feature_range.end overflows"))?;
    if feat_start > feat_end {
        return Err(Status::invalid_argument(
            "encoded image feature_range start exceeds end",
        ));
    }
    if proto_img.width == 0 || proto_img.height == 0 {
        return Err(Status::invalid_argument(
            "encoded image dimensions must be positive",
        ));
    }
    if proto_img.grid_t == 0 || proto_img.grid_h == 0 || proto_img.grid_w == 0 {
        return Err(Status::invalid_argument(
            "encoded image grid dimensions must be positive",
        ));
    }
    if proto_img.encoded_bytes.is_empty() {
        return Err(Status::invalid_argument(
            "encoded image payload must not be empty",
        ));
    }
    let max_encoded = processor.limits().max_encoded_bytes;
    if proto_img.encoded_bytes.len() > max_encoded {
        return Err(Status::invalid_argument(format!(
            "encoded image payload ({} bytes) exceeds max_encoded_bytes ({max_encoded})",
            proto_img.encoded_bytes.len()
        )));
    }
    let encoding = decode_image_encoding(proto_img.encoding)?;
    let width = proto_img.width as usize;
    let height = proto_img.height as usize;
    let description = ImageDescription {
        identity,
        width,
        height,
        geometry: ImageGeometry {
            height,
            width,
            grid_thw: [
                i64::from(proto_img.grid_t),
                i64::from(proto_img.grid_h),
                i64::from(proto_img.grid_w),
            ],
            patches: proto_img.patches as usize,
            tokens: proto_img.tokens as usize,
        },
        video_chunk_timestamps_ms: Vec::new(),
        video_chunk_identities: Vec::new(),
    };
    let source = ImageSource::Encoded {
        encoding,
        bytes: Arc::from(proto_img.encoded_bytes),
        decoded: Arc::new(Mutex::new(None)),
    };
    Ok(PreparedImageInput::new(
        ImageInput {
            description,
            source,
        },
        token_start..token_end,
        feat_start..feat_end,
        Arc::clone(processor),
    ))
}

#[tonic::async_trait]
impl PrefillService for PrefillGrpc {
    async fn get_prefill_scope(
        &self,
        _request: Request<GetPrefillScopeRequest>,
    ) -> std::result::Result<Response<PrefillScopeResponse>, Status> {
        let (model, _) = self
            .state
            .text_runtime()
            .map_err(|e| map_error_to_status(&e))?;
        let model = Arc::clone(model);
        let model_id = model.config().model_id.clone();
        let scope = tokio::task::spawn_blocking(move || model.pool_scope_info())
            .await
            .map_err(|e| Status::internal(format!("scope query task failed: {e}")))?
            .map_err(|e| map_error_to_status(&e))?;
        Ok(Response::new(PrefillScopeResponse {
            model_id,
            model_identity: scope.model_identity.to_vec(),
            offload_identity: scope
                .offload_identity
                .map_or_else(Vec::new, |id| id.to_vec()),
            layout_fingerprint: scope
                .layout_fingerprint
                .map_or_else(Vec::new, |fp| fp.to_vec()),
            selene_attached: scope.selene_attached,
            selene_ready: scope.selene_ready,
            selene_scope_id: scope
                .selene_scope_id
                .map_or_else(Vec::new, |id| id.to_vec()),
            compression: compression_label(scope.compression).to_owned(),
            is_sleeping: scope.is_sleeping,
        }))
    }

    async fn prefill_handoff(
        &self,
        request: Request<PrefillHandoffRequest>,
    ) -> std::result::Result<Response<PrefillHandoffResponse>, Status> {
        let (model, _) = self
            .state
            .text_runtime()
            .map_err(|e| map_error_to_status(&e))?;
        let model = Arc::clone(model);
        let _ingress = super::admit_generation_with_wake(&self.state)
            .await
            .map_err(|(code, msg)| match code {
                axum::http::StatusCode::TOO_MANY_REQUESTS => Status::resource_exhausted(msg),
                axum::http::StatusCode::SERVICE_UNAVAILABLE => Status::unavailable(msg),
                axum::http::StatusCode::CONFLICT => Status::aborted(msg),
                axum::http::StatusCode::BAD_REQUEST => Status::invalid_argument(msg),
                _ => Status::internal(msg),
            })?;
        let _activity = ActivityTouchGuard::new(&self.state);
        if !model.healthy() {
            return Err(Status::unavailable("prepared model runtime is unavailable"));
        }
        let req = request.into_inner();
        if req.cache_salt.len() > 4096 {
            return Err(Status::invalid_argument(
                "cache_salt exceeds maximum length (4096 bytes)",
            ));
        }
        let expected_scope_id: [u8; 32] = req.expected_scope_id.try_into().map_err(|_| {
            Status::invalid_argument("expected_scope_id must be exactly 32 bytes")
        })?;
        if req.tokens.is_empty() {
            return Err(Status::invalid_argument("tokens must not be empty"));
        }
        let token_count = req.tokens.len();
        if token_count > model.config().limits.max_sequence_tokens {
            return Err(Status::invalid_argument(format!(
                "prompt length {token_count} exceeds max_sequence_tokens {}",
                model.config().limits.max_sequence_tokens
            )));
        }

        let scope_model = Arc::clone(&model);
        let scope = tokio::task::spawn_blocking(move || scope_model.pool_scope_info())
            .await
            .map_err(|e| Status::internal(format!("scope query task failed: {e}")))?
            .map_err(|e| map_error_to_status(&e))?;
        if scope.is_sleeping {
            return Err(Status::unavailable("prefill server is sleeping"));
        }
        if !scope.selene_attached || !scope.selene_ready {
            return Err(Status::unavailable(
                "prefill server shared Selene pool is not ready",
            ));
        }
        if scope.compression != KvCompression::Off {
            return Err(Status::failed_precondition(
                "prefill handoff requires --lossless-kv-compression off",
            ));
        }
        if scope.selene_scope_id != Some(expected_scope_id) {
            return Err(Status::failed_precondition(
                "prefill server Selene scope_id does not match Decode expected_scope_id",
            ));
        }

        if !req.positions.is_empty() && req.positions.len() != token_count {
            return Err(Status::invalid_argument(format!(
                "positions length {} does not match tokens length {token_count}",
                req.positions.len()
            )));
        }
        if !req.vision_token_indices.is_empty() && req.vision_token_indices.len() != token_count {
            return Err(Status::invalid_argument(format!(
                "vision_token_indices length {} does not match tokens length {token_count}",
                req.vision_token_indices.len()
            )));
        }
        let positions: Vec<[i64; 3]> = req
            .positions
            .into_iter()
            .map(|p| [p.t, p.h, p.w])
            .collect();
        let mut spans = Vec::with_capacity(req.prefill_spans.len());
        for span in req.prefill_spans {
            let start = usize::try_from(span.start)
                .map_err(|_| Status::invalid_argument("prefill span start overflows"))?;
            let end = usize::try_from(span.end)
                .map_err(|_| Status::invalid_argument("prefill span end overflows"))?;
            if start > end || end > token_count {
                return Err(Status::invalid_argument(format!(
                    "prefill span {start}..{end} exceeds token count {token_count}"
                )));
            }
            spans.push(start..end);
        }
        let mut message_boundaries = Vec::with_capacity(req.message_boundaries.len());
        for boundary in req.message_boundaries {
            let b = usize::try_from(boundary)
                .map_err(|_| Status::invalid_argument("message boundary overflows"))?;
            if b > token_count {
                return Err(Status::invalid_argument(format!(
                    "message boundary {b} exceeds token count {token_count}"
                )));
            }
            message_boundaries.push(b);
        }
        let mut conditioning = Vec::with_capacity(req.conditioning.len());
        for event in req.conditioning {
            let identity: [u8; 32] = event.identity.try_into().map_err(|_| {
                Status::invalid_argument("conditioning event identity must be exactly 32 bytes")
            })?;
            let position = event.position;
            if position > token_count as u64 {
                return Err(Status::invalid_argument(format!(
                    "conditioning event position {position} exceeds token count {token_count}"
                )));
            }
            conditioning.push(ConditioningEvent { position, identity });
        }
        let mut conditioned_inputs = Vec::with_capacity(req.images.len());
        if !req.images.is_empty() {
            let processor = self.state.images.as_ref().ok_or_else(|| {
                Status::failed_precondition("vision is not enabled on this prefill server")
            })?;
            for img in req.images {
                conditioned_inputs.push(decode_image_input(img, token_count, processor)?);
            }
        }
        let mut core_parameters = CoreParameters::new();
        for (name, value) in req.core_parameters {
            if !value.is_finite() {
                return Err(Status::invalid_argument(format!(
                    "core parameter '{name}' must be finite"
                )));
            }
            core_parameters.insert(name, value);
        }
        let prederived_cache_salt = (!req.cache_salt.is_empty()).then_some(req.cache_salt);
        let lease_ms = match req.handoff_lease_ms {
            None => flare_selene::shared::DEFAULT_HANDOFF_LEASE_MS,
            Some(0) if req.ephemeral => flare_selene::shared::DEFAULT_HANDOFF_LEASE_MS,
            Some(ms) => ms.min(flare_selene::shared::MAX_HANDOFF_LEASE_MS),
        };

        let prompt = Prompt {
            tokens: req.tokens,
            message_boundaries,
            data: PromptData {
                positions,
                vision_token_indices: req.vision_token_indices,
                spans,
                image_ranges: Vec::new(),
                language_index: req.language_index,
                audio_reference: None,
            },
            conditioned_inputs,
            conditioning,
            sampling: SamplingParameters::default(),
            core_parameters,
            max_new_tokens: 0,
            reasoning_cut: None,
            stop_sequences: Vec::new(),
            stop_strings: Vec::new(),
            grammar: None,
            tml_guard: None,
            ignore_eos: false,
            cache_salt: None,
            cache_write_policy: PrefixCacheWritePolicy::GpuOnly,
            logprobs: false,
            logprob_token_ids: Vec::new(),
            prompt_logprobs: false,
            prefill_only: true,
            preserve_message_anchor: true,
            defer_uneconomical_anchor: false,
            handoff_put: None,
            prefix_handoff: None,
            prederived_cache_salt,
        };

        let waiter = model
            .prefill_handoff(
                prompt,
                HandoffPut {
                    lease_ms,
                    ephemeral: req.ephemeral,
                },
            )
            .map_err(|e| map_error_to_status(&e))?;
        let stored = waiter.wait().await.map_err(|e| map_error_to_status(&e))?;
        Ok(Response::new(PrefillHandoffResponse {
            consumed_tokens: stored.key.consumed_tokens,
            digest: stored.key.digest.to_vec(),
            scope_id: stored.scope_id.to_vec(),
            reused_prompt_tokens: stored.reused_prompt_tokens,
            stored_bytes: stored.stored_bytes,
        }))
    }
}
