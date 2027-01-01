/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Decode-side disaggregated prefill client (`PrefillPool`) managing 1..N sibling
//! Prefill servers sharing a centralized Selene pool.

use std::{
    fmt,
    str::FromStr,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use tonic::{
    Code, Request, Response,
    metadata::MetadataValue,
    transport::{Channel, Endpoint},
};

use super::{
    metrics::{HandoffFallbackReason, HandoffRestoreOutcome, Metrics},
    prefill_grpc::{
        MIN_HANDOFF_GRPC_MESSAGE_BYTES, encode_image_encoding, format_hex,
        proto::{
            ConditioningEventProto, EncodedImageInputProto, GetPrefillScopeRequest, Position3D,
            PrefillHandoffRequest, PrefillHandoffResponse, TokenRange,
            prefill_service_client::PrefillServiceClient,
        },
    },
    runtime::{EPHEMERAL_HANDOFF_SALT_PREFIX, ModelRuntime, PrefixHandoff, Prompt},
};
use crate::{
    AdmissionError, Error, Result,
    cache::PrefixKey,
    frontend::images::ImageSource,
    offload::KvCompression,
};

const STARTUP_SCOPE_WAIT: Duration = Duration::from_secs(5);
const STARTUP_SCOPE_POLL: Duration = Duration::from_millis(25);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Policy controlling Decode behavior when a disaggregated Prefill handoff RPC
/// or Selene claim fails.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandoffPolicy {
    /// Fall back to local prefill on the Decode server and increment
    /// `flare_handoff_fallback_total`.
    #[default]
    Fallback,
    /// Fail closed with `AdmissionError::Unavailable` (HTTP 503).
    Strict,
}

impl HandoffPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fallback => "fallback",
            Self::Strict => "strict",
        }
    }
}

impl fmt::Display for HandoffPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for HandoffPolicy {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "fallback" => Ok(Self::Fallback),
            "strict" => Ok(Self::Strict),
            other => Err(format!(
                "unsupported prefill handoff policy {other:?}; expected 'fallback' or 'strict'"
            )),
        }
    }
}

struct PrefillBackend {
    url: String,
    channel: Channel,
    in_flight: AtomicUsize,
}

struct InFlightGuard<'a>(&'a AtomicUsize);

impl<'a> InFlightGuard<'a> {
    fn new(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self(counter)
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

pub(crate) struct PrefillPool {
    backends: Vec<PrefillBackend>,
    next_backend: AtomicUsize,
    next_retry_backend: AtomicUsize,
    local_scope_id: [u8; 32],
    policy: HandoffPolicy,
    lease_ms: u32,
    auth_header: Option<MetadataValue<tonic::metadata::Ascii>>,
    slots: Arc<Semaphore>,
    /// Couples total in-flight Prefill handoffs + active/queued Decode generations
    /// to Decode's execution concurrency (`max_active + small pipeline headroom`) so
    /// heavy load never prefills hundreds of KV caches into Selene DRAM ahead of
    /// saturated Decode slots.
    pipeline: Arc<Semaphore>,
    max_active: usize,
    max_message_bytes: usize,
    rpc_timeout: Duration,
}

pub(crate) fn handoff_slot_budget(max_active: usize) -> usize {
    max_active.saturating_mul(4).max(64)
}

pub(crate) fn handoff_pipeline_budget(max_active: usize) -> usize {
    let active = max_active.max(1);
    let headroom = (active / 8).clamp(4, 16);
    active.saturating_add(headroom)
}

fn has_unsupported_media(prompt: &Prompt) -> bool {
    prompt.data.audio_reference.is_some()
        || prompt
            .conditioned_inputs
            .iter()
            .any(|img| !matches!(img.source, ImageSource::Encoded { .. }))
}

fn prompts_match_for_handoff(left: &Prompt, right: &Prompt) -> bool {
    if left.tokens != right.tokens
        || left.conditioning != right.conditioning
        || left.core_parameters != right.core_parameters
        || left.cache_write_policy != right.cache_write_policy
        || left.data.language_index != right.data.language_index
        || left.data.spans != right.data.spans
        || left.data.image_ranges != right.data.image_ranges
        || left.data.positions != right.data.positions
        || left.data.vision_token_indices != right.data.vision_token_indices
        || left.message_boundaries != right.message_boundaries
        || left.prompt_logprobs != right.prompt_logprobs
        || left.effective_cache_salt() != right.effective_cache_salt()
        || left.conditioned_inputs.len() != right.conditioned_inputs.len()
    {
        return false;
    }
    left.conditioned_inputs
        .iter()
        .zip(&right.conditioned_inputs)
        .all(|(a, b)| {
            a.identity == b.identity
                && a.token_span == b.token_span
                && a.feature_range == b.feature_range
                && a.geometry == b.geometry
        })
}

fn build_handoff_request(
    prompt: &Prompt,
    expected_scope_id: [u8; 32],
    cache_salt: String,
    handoff_lease_ms: Option<u32>,
    ephemeral: bool,
) -> Result<PrefillHandoffRequest> {
    let mut images = Vec::with_capacity(prompt.conditioned_inputs.len());
    for img in &prompt.conditioned_inputs {
        let ImageSource::Encoded {
            encoding, bytes, ..
        } = &img.source
        else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "cannot serialize non-encoded image input for prefill handoff",
            ));
        };
        images.push(EncodedImageInputProto {
            identity: img.identity.to_vec(),
            token_span: Some(TokenRange {
                start: img.token_span.start as u64,
                end: img.token_span.end as u64,
            }),
            feature_range: Some(TokenRange {
                start: img.feature_range.start as u64,
                end: img.feature_range.end as u64,
            }),
            width: img.geometry.width as u32,
            height: img.geometry.height as u32,
            grid_t: img.geometry.grid_thw[0] as u32,
            grid_h: img.geometry.grid_thw[1] as u32,
            grid_w: img.geometry.grid_thw[2] as u32,
            tokens: img.geometry.tokens as u32,
            encoding: encode_image_encoding(*encoding),
            encoded_bytes: bytes.to_vec(),
            patches: img.geometry.patches as u32,
        });
    }
    Ok(PrefillHandoffRequest {
        expected_scope_id: expected_scope_id.to_vec(),
        tokens: prompt.tokens.clone(),
        message_boundaries: prompt
            .message_boundaries
            .iter()
            .map(|&b| b as u64)
            .collect(),
        prefill_spans: prompt
            .data
            .spans
            .iter()
            .map(|span| TokenRange {
                start: span.start as u64,
                end: span.end as u64,
            })
            .collect(),
        positions: prompt
            .data
            .positions
            .iter()
            .map(|&[t, h, w]| Position3D { t, h, w })
            .collect(),
        vision_token_indices: prompt.data.vision_token_indices.clone(),
        conditioning: prompt
            .conditioning
            .iter()
            .map(|ev| ConditioningEventProto {
                position: ev.position,
                identity: ev.identity.to_vec(),
            })
            .collect(),
        images,
        core_parameters: prompt
            .core_parameters
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect(),
        cache_salt,
        handoff_lease_ms,
        ephemeral,
        language_index: prompt.data.language_index,
    })
}

fn is_retryable_handoff_status(status: &tonic::Status) -> bool {
    matches!(
        status.code(),
        Code::Unavailable | Code::DeadlineExceeded | Code::ResourceExhausted | Code::Aborted
    )
}

impl PrefillPool {
    /// Connects to every configured `--prefill-server` endpoint and validates that
    /// Decode and all Prefill instances share the exact same model identity, offload
    /// identity, Selene `scope_id`, and uncompressed (`off`) pool configuration.
    pub(crate) async fn connect(
        model: Arc<ModelRuntime>,
        urls: &[String],
        policy: HandoffPolicy,
        lease_ms: u32,
        api_key: Option<String>,
        max_body_bytes: usize,
    ) -> Result<Self> {
        if urls.is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "prefill server pool requires at least one --prefill-server URL",
            ));
        }
        let auth_header = match api_key.as_deref().filter(|k| !k.is_empty()) {
            Some(key) => {
                let value = format!("Bearer {key}")
                    .parse::<MetadataValue<tonic::metadata::Ascii>>()
                    .map_err(|_| {
                        Error::admission(
                            AdmissionError::Invalid,
                            "prefill API key contains invalid HTTP header characters",
                        )
                    })?;
                Some(value)
            }
            None => None,
        };

        let deadline = Instant::now() + STARTUP_SCOPE_WAIT;
        let local_scope = loop {
            let query_model = Arc::clone(&model);
            let scope = tokio::task::spawn_blocking(move || query_model.pool_scope_info())
                .await
                .map_err(|e| {
                    Error::admission(
                        AdmissionError::Unavailable,
                        format!("local pool scope query failed: {e}"),
                    )
                })??;
            if !scope.selene_attached {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "--prefill-server requires a shared Selene --prefix-cache-pool",
                ));
            }
            if scope.compression != KvCompression::Off {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "--prefill-server requires --lossless-kv-compression off",
                ));
            }
            if scope.selene_ready && scope.selene_scope_id.is_some() {
                break scope;
            }
            if Instant::now() >= deadline {
                return Err(Error::admission(
                    AdmissionError::Unavailable,
                    "timed out waiting for local Selene pool session to report scope_id",
                ));
            }
            tokio::time::sleep(STARTUP_SCOPE_POLL).await;
        };

        let local_scope_id = local_scope.selene_scope_id.ok_or_else(|| {
            Error::admission(
                AdmissionError::Unavailable,
                "local Selene pool session has no scope_id",
            )
        })?;
        let local_offload_identity = local_scope.offload_identity.ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                "local runtime lacks offload_identity required for disaggregated prefill",
            )
        })?;
        let max_message_bytes = max_body_bytes.max(MIN_HANDOFF_GRPC_MESSAGE_BYTES);

        let mut unique_urls = Vec::with_capacity(urls.len());
        let mut seen_urls = std::collections::HashSet::with_capacity(urls.len());
        for url in urls {
            let trimmed = url.trim();
            if seen_urls.insert(trimmed.to_owned()) {
                unique_urls.push(trimmed.to_owned());
            }
        }
        let mut backends = Vec::with_capacity(unique_urls.len());
        for url in &unique_urls {
            let endpoint = Endpoint::from_shared(url.clone())
                .map_err(|e| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("invalid --prefill-server URL {url:?}: {e}"),
                    )
                })?
                .connect_timeout(CONNECT_TIMEOUT)
                .tcp_nodelay(true);
            let channel = endpoint.connect().await.map_err(|e| {
                Error::admission(
                    AdmissionError::Unavailable,
                    format!("cannot connect to --prefill-server {url}: {e}"),
                )
            })?;

            let remote_deadline = Instant::now() + STARTUP_SCOPE_WAIT;
            let remote = loop {
                let remaining = remote_deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(Error::admission(
                        AdmissionError::Unavailable,
                        format!(
                            "timed out waiting for --prefill-server {url} Selene pool session readiness"
                        ),
                    ));
                }
                let mut client = PrefillServiceClient::new(channel.clone())
                    .max_decoding_message_size(max_message_bytes)
                    .max_encoding_message_size(max_message_bytes);
                let mut req = Request::new(GetPrefillScopeRequest {});
                req.set_timeout(remaining.max(Duration::from_millis(100)));
                if let Some(auth) = &auth_header {
                    req.metadata_mut().insert("authorization", auth.clone());
                }
                let resp = client
                    .get_prefill_scope(req)
                    .await
                    .map_err(|status| {
                        Error::admission(
                            AdmissionError::Unavailable,
                            format!(
                                "GetPrefillScope failed for --prefill-server {url}: {status}"
                            ),
                        )
                    })?
                    .into_inner();
                if !resp.selene_attached {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "--prefill-server {url} is not attached to a shared Selene --prefix-cache-pool"
                        ),
                    ));
                }
                if resp.compression != "off" {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "--prefill-server {url} has compression {:?}; disaggregated handoff requires \"off\"",
                            resp.compression
                        ),
                    ));
                }
                if resp.selene_ready && !resp.selene_scope_id.is_empty() {
                    break resp;
                }
                if Instant::now() >= remote_deadline {
                    return Err(Error::admission(
                        AdmissionError::Unavailable,
                        format!(
                            "timed out waiting for --prefill-server {url} Selene pool session readiness"
                        ),
                    ));
                }
                tokio::time::sleep(STARTUP_SCOPE_POLL).await;
            };

            if remote.model_identity.as_slice() != local_scope.model_identity.as_slice() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "--prefill-server {url} model_identity ({}) differs from Decode ({})",
                        format_hex(&remote.model_identity),
                        format_hex(&local_scope.model_identity),
                    ),
                ));
            }
            if remote.offload_identity.as_slice() != local_offload_identity.as_slice() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "--prefill-server {url} offload_identity ({}) differs from Decode ({})",
                        format_hex(&remote.offload_identity),
                        format_hex(&local_offload_identity),
                    ),
                ));
            }
            if remote.selene_scope_id.as_slice() != local_scope_id.as_slice() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "--prefill-server {url} Selene scope_id ({}) differs from Decode ({})",
                        format_hex(&remote.selene_scope_id),
                        format_hex(&local_scope_id),
                    ),
                ));
            }

            backends.push(PrefillBackend {
                url: url.clone(),
                channel,
                in_flight: AtomicUsize::new(0),
            });
        }

        let effective_lease_ms = if lease_ms == 0 {
            flare_selene::shared::DEFAULT_HANDOFF_LEASE_MS
        } else {
            lease_ms.min(flare_selene::shared::MAX_HANDOFF_LEASE_MS)
        };
        let max_active = model.config().limits.max_active.max(1);
        let slot_count = handoff_slot_budget(max_active);
        let pipeline_count = handoff_pipeline_budget(max_active);
        let rpc_timeout = Duration::from_millis(u64::from(effective_lease_ms).saturating_mul(4))
            .max(Duration::from_secs(120));
        Ok(Self {
            backends,
            next_backend: AtomicUsize::new(0),
            next_retry_backend: AtomicUsize::new(0),
            local_scope_id,
            policy,
            lease_ms: effective_lease_ms,
            auth_header,
            slots: Arc::new(Semaphore::new(slot_count)),
            pipeline: Arc::new(Semaphore::new(pipeline_count)),
            max_active,
            max_message_bytes,
            rpc_timeout,
        })
    }

    fn select_backend(&self, tried: &[bool], is_retry: bool) -> Option<usize> {
        let n = self.backends.len();
        if n == 0 {
            return None;
        }
        let counter = if is_retry {
            &self.next_retry_backend
        } else {
            &self.next_backend
        };
        let mut chosen = None;
        let _ = counter.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            let start = cur % n;
            let mut best_idx = None;
            let mut best_load = usize::MAX;
            for offset in 0..n {
                let idx = (start + offset) % n;
                if tried[idx] {
                    continue;
                }
                let load = self.backends[idx].in_flight.load(Ordering::Relaxed);
                if load < best_load {
                    best_load = load;
                    best_idx = Some(idx);
                }
            }
            chosen = best_idx;
            best_idx.map(|idx| (idx + 1) % n)
        });
        chosen
    }

    async fn call_backend(
        &self,
        backend_idx: usize,
        request: PrefillHandoffRequest,
    ) -> std::result::Result<PrefillHandoffResponse, tonic::Status> {
        let backend = &self.backends[backend_idx];
        let _guard = InFlightGuard::new(&backend.in_flight);
        let mut client = PrefillServiceClient::new(backend.channel.clone())
            .max_decoding_message_size(self.max_message_bytes)
            .max_encoding_message_size(self.max_message_bytes);
        let mut req = Request::new(request);
        req.set_timeout(self.rpc_timeout);
        if let Some(auth) = &self.auth_header {
            req.metadata_mut().insert("authorization", auth.clone());
        }
        client.prefill_handoff(req).await.map(Response::into_inner)
    }

    async fn send_handoff(
        &self,
        mut request: PrefillHandoffRequest,
        mut rebuild_for_retry: impl FnMut() -> Result<PrefillHandoffRequest>,
        metrics: &Metrics,
    ) -> std::result::Result<PrefillHandoffResponse, String> {
        let started = Instant::now();
        let mut tried = vec![false; self.backends.len()];
        let mut errors = Vec::new();
        while let Some(idx) = self.select_backend(&tried, !errors.is_empty()) {
            tried[idx] = true;
            match self.call_backend(idx, request).await {
                Ok(resp) => {
                    metrics.handoff_rpc(started.elapsed());
                    return Ok(resp);
                }
                Err(err) => {
                    let label = if errors.is_empty() {
                        format!("{} ({err})", self.backends[idx].url)
                    } else {
                        format!("retry {} ({err})", self.backends[idx].url)
                    };
                    errors.push(label);
                    if !is_retryable_handoff_status(&err) || tried.iter().all(|&done| done) {
                        metrics.handoff_rpc(started.elapsed());
                        return Err(errors.join("; "));
                    }
                    request = match rebuild_for_retry() {
                        Ok(req) => req,
                        Err(build_err) => {
                            errors.push(format!("retry build failed ({build_err})"));
                            metrics.handoff_rpc(started.elapsed());
                            return Err(errors.join("; "));
                        }
                    };
                }
            }
        }
        metrics.handoff_rpc(started.elapsed());
        Err("no prefill backends configured".to_owned())
    }

    fn verify_response(
        &self,
        resp: &PrefillHandoffResponse,
        expected_tokens: u64,
    ) -> Option<PrefixKey> {
        if resp.scope_id.as_slice() != self.local_scope_id.as_slice()
            || resp.consumed_tokens != expected_tokens
        {
            return None;
        }
        let digest: [u8; 16] = resp.digest.as_slice().try_into().ok()?;
        Some(PrefixKey {
            consumed_tokens: resp.consumed_tokens,
            digest,
        })
    }

    /// Delegates prepared prompts to a Prefill server and attaches verified
    /// [`PrefixHandoff`] descriptors in place. Returns a Decode-coupled pipeline
    /// permit that callers attach to the resulting [`Generation`]s so Decode does
    /// not prefill far ahead of its active execution capacity. Prompts already
    /// 100% resident in Decode's local GPU cache, prompt-scoring requests, and
    /// unsupported media inputs are skipped cleanly.
    pub(super) async fn delegate_prompts(
        &self,
        model: &Arc<ModelRuntime>,
        prompts: &mut [Prompt],
        metrics: &Metrics,
    ) -> Result<Arc<tokio::sync::OwnedSemaphorePermit>> {
        let permit_count = prompts.len().clamp(1, self.max_active) as u32;
        let pipeline_permit = Arc::new(
            self.pipeline
                .clone()
                .acquire_many_owned(permit_count)
                .await
                .map_err(|_| {
                    Error::admission(
                        AdmissionError::Unavailable,
                        "prefill handoff pool is shutting down",
                    )
                })?,
        );
        if prompts.is_empty() {
            return Ok(pipeline_permit);
        }
        // Group identical prompts (e.g., n > 1 choices) so each distinct prompt
        // issues at most one PrefillHandoff RPC.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for idx in 0..prompts.len() {
            if let Some(group) = groups
                .iter_mut()
                .find(|group| prompts_match_for_handoff(&prompts[group[0]], &prompts[idx]))
            {
                group.push(idx);
            } else {
                groups.push(vec![idx]);
            }
        }

        for group in groups {
            let lead_idx = group[0];
            if prompts[lead_idx].prompt_logprobs || prompts[lead_idx].tokens.is_empty() {
                continue;
            }
            if has_unsupported_media(&prompts[lead_idx]) {
                for _ in &group {
                    metrics.handoff_fallback(HandoffFallbackReason::UnsupportedMedia);
                    metrics.handoff_restore(HandoffRestoreOutcome::Fallback);
                }
                continue;
            }
            if prompts[lead_idx].cache_write_policy.allows_gpu_checkpoints() {
                let query_model = Arc::clone(model);
                let probe = prompts[lead_idx].clone();
                let resident =
                    tokio::task::spawn_blocking(move || query_model.has_ready_prefix(&probe))
                        .await
                        .unwrap_or(false);
                if resident {
                    for _ in &group {
                        metrics.handoff_restore(HandoffRestoreOutcome::GpuResident);
                    }
                    continue;
                }
            }

            let no_store = !prompts[lead_idx]
                .cache_write_policy
                .allows_gpu_checkpoints();
            let ephemeral = !prompts[lead_idx]
                .cache_write_policy
                .allows_host_offload();
            let ephemeral_salt = if no_store {
                let hex = super::random_id_hex().map_err(|msg| {
                    Error::admission(AdmissionError::Unavailable, msg)
                })?;
                Some(format!("{EPHEMERAL_HANDOFF_SALT_PREFIX}{hex}"))
            } else {
                None
            };
            let wire_cache_salt = ephemeral_salt
                .clone()
                .or_else(|| {
                    prompts[lead_idx]
                        .effective_cache_salt()
                        .map(std::borrow::Cow::into_owned)
                })
                .unwrap_or_default();
            let request = build_handoff_request(
                &prompts[lead_idx],
                self.local_scope_id,
                wire_cache_salt.clone(),
                Some(self.lease_ms),
                ephemeral,
            )?;

            let _permit = self.slots.clone().acquire_owned().await.map_err(|_| {
                Error::admission(
                    AdmissionError::Unavailable,
                    "prefill handoff pool is shutting down",
                )
            })?;

            let expected_tokens = prompts[lead_idx].tokens.len() as u64;
            match self
                .send_handoff(
                    request,
                    || {
                        build_handoff_request(
                            &prompts[lead_idx],
                            self.local_scope_id,
                            wire_cache_salt.clone(),
                            Some(self.lease_ms),
                            ephemeral,
                        )
                    },
                    metrics,
                )
                .await
            {
                Ok(resp) => {
                    if let Some(key) = self.verify_response(&resp, expected_tokens) {
                        let handoff = PrefixHandoff {
                            key,
                            scope_id: self.local_scope_id,
                            ephemeral,
                            ephemeral_salt,
                            strict: self.policy == HandoffPolicy::Strict,
                        };
                        for &idx in &group {
                            prompts[idx].prefix_handoff = Some(handoff.clone());
                        }
                    } else if self.policy == HandoffPolicy::Strict {
                        metrics.handoff_restore(HandoffRestoreOutcome::StrictFailed);
                        return Err(Error::admission(
                            AdmissionError::Unavailable,
                            "prefill server returned mismatched scope_id or consumed_tokens under strict policy",
                        ));
                    } else {
                        for _ in &group {
                            metrics.handoff_fallback(HandoffFallbackReason::ScopeMismatch);
                            metrics.handoff_restore(HandoffRestoreOutcome::Fallback);
                        }
                    }
                }
                Err(error) => {
                    if self.policy == HandoffPolicy::Strict {
                        metrics.handoff_restore(HandoffRestoreOutcome::StrictFailed);
                        return Err(Error::admission(
                            AdmissionError::Unavailable,
                            format!("prefill handoff RPC failed under strict policy: {error}"),
                        ));
                    }
                    for _ in &group {
                        metrics.handoff_fallback(HandoffFallbackReason::RpcFailed);
                        metrics.handoff_restore(HandoffRestoreOutcome::Fallback);
                    }
                }
            }
        }
        Ok(pipeline_permit)
    }

    /// Delegates a prefill-only anchor (`ContinuationService::CreateContinuation(prefill=true)`
    /// or `Append`) directly to a Prefill server so the prefix is stored in Selene DRAM with
    /// zero GPU work on Decode. Returns `Ok(Some(reused_prompt_tokens))` when handled remotely,
    /// `Ok(None)` when the caller should fall back to local `prefill_anchor`, or `Err` under
    /// `HandoffPolicy::Strict`.
    pub(super) async fn delegate_prefill_only(
        &self,
        prompt: &Prompt,
        metrics: &Metrics,
    ) -> Result<Option<u64>> {
        if prompt.tokens.is_empty() || !prompt.cache_write_policy.allows_host_offload() {
            return Ok(None);
        }
        if has_unsupported_media(prompt) {
            metrics.handoff_fallback(HandoffFallbackReason::UnsupportedMedia);
            metrics.handoff_restore(HandoffRestoreOutcome::Fallback);
            return Ok(None);
        }
        let wire_cache_salt = prompt
            .effective_cache_salt()
            .map(std::borrow::Cow::into_owned)
            .unwrap_or_default();
        // Prefill-only continuation anchors are not paired with an immediate Decode
        // claim, so store them as ordinary unleased cache entries (`Some(0)`).
        let request = build_handoff_request(
            prompt,
            self.local_scope_id,
            wire_cache_salt.clone(),
            Some(0),
            false,
        )?;
        let _permit = self.slots.clone().acquire_owned().await.map_err(|_| {
            Error::admission(
                AdmissionError::Unavailable,
                "prefill handoff pool is shutting down",
            )
        })?;
        let expected_tokens = prompt.tokens.len() as u64;
        match self
            .send_handoff(
                request,
                || {
                    build_handoff_request(
                        prompt,
                        self.local_scope_id,
                        wire_cache_salt.clone(),
                        Some(0),
                        false,
                    )
                },
                metrics,
            )
            .await
        {
            Ok(resp) => {
                if self.verify_response(&resp, expected_tokens).is_some() {
                    Ok(Some(resp.reused_prompt_tokens))
                } else if self.policy == HandoffPolicy::Strict {
                    metrics.handoff_restore(HandoffRestoreOutcome::StrictFailed);
                    Err(Error::admission(
                        AdmissionError::Unavailable,
                        "prefill server returned mismatched scope_id or consumed_tokens under strict policy",
                    ))
                } else {
                    metrics.handoff_fallback(HandoffFallbackReason::ScopeMismatch);
                    metrics.handoff_restore(HandoffRestoreOutcome::Fallback);
                    Ok(None)
                }
            }
            Err(error) => {
                if self.policy == HandoffPolicy::Strict {
                    metrics.handoff_restore(HandoffRestoreOutcome::StrictFailed);
                    Err(Error::admission(
                        AdmissionError::Unavailable,
                        format!("prefill handoff RPC failed under strict policy: {error}"),
                    ))
                } else {
                    metrics.handoff_fallback(HandoffFallbackReason::RpcFailed);
                    metrics.handoff_restore(HandoffRestoreOutcome::Fallback);
                    Ok(None)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use tokio::sync::oneshot;
    use tonic::{Request, Response, Status, transport::Endpoint};

    use super::*;
    use crate::server::{
        listener::{HttpListener, serve_http},
        prefill_grpc::proto::{
            GetPrefillScopeRequest, PrefillHandoffRequest, PrefillHandoffResponse,
            PrefillScopeResponse,
            prefill_service_server::{PrefillService, PrefillServiceServer},
        },
    };

    enum MockOutcome {
        Ok(u64),
        Err(tonic::Code, &'static str),
    }

    struct MockPrefillService {
        outcome: MockOutcome,
        calls: Arc<AtomicUsize>,
    }

    #[tonic::async_trait]
    impl PrefillService for MockPrefillService {
        async fn get_prefill_scope(
            &self,
            _request: Request<GetPrefillScopeRequest>,
        ) -> std::result::Result<Response<PrefillScopeResponse>, Status> {
            Err(Status::unimplemented("unused in unit test"))
        }

        async fn prefill_handoff(
            &self,
            _request: Request<PrefillHandoffRequest>,
        ) -> std::result::Result<Response<PrefillHandoffResponse>, Status> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            match self.outcome {
                MockOutcome::Ok(tokens) => Ok(Response::new(PrefillHandoffResponse {
                    scope_id: vec![0xAA; 32],
                    consumed_tokens: tokens,
                    digest: vec![0xBB; 16],
                    reused_prompt_tokens: 0,
                    stored_bytes: 0,
                })),
                MockOutcome::Err(code, msg) => Err(Status::new(code, msg)),
            }
        }
    }

    async fn spawn_mock_backend(
        outcome: MockOutcome,
    ) -> (PrefillBackend, Arc<AtomicUsize>, oneshot::Sender<()>) {
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = HttpListener::with_limits(tcp, false, 64);
        let calls = Arc::new(AtomicUsize::new(0));
        let svc = MockPrefillService {
            outcome,
            calls: Arc::clone(&calls),
        };
        let app = tonic::service::Routes::new(PrefillServiceServer::new(svc)).into_axum_router();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        tokio::spawn(async move {
            let _ = serve_http(listener, app, async {
                let _ = shutdown_rx.await;
            })
            .await;
        });
        let url = format!("http://{addr}");
        let channel = Endpoint::from_shared(url.clone())
            .unwrap()
            .connect()
            .await
            .unwrap();
        (
            PrefillBackend {
                url,
                channel,
                in_flight: AtomicUsize::new(0),
            },
            calls,
            shutdown_tx,
        )
    }

    fn test_pool(backends: Vec<PrefillBackend>) -> PrefillPool {
        PrefillPool {
            backends,
            next_backend: AtomicUsize::new(0),
            next_retry_backend: AtomicUsize::new(0),
            local_scope_id: [0xAA; 32],
            policy: HandoffPolicy::Fallback,
            lease_ms: 15_000,
            auth_header: None,
            slots: Arc::new(Semaphore::new(64)),
            pipeline: Arc::new(Semaphore::new(64)),
            max_active: 16,
            max_message_bytes: MIN_HANDOFF_GRPC_MESSAGE_BYTES,
            rpc_timeout: Duration::from_secs(5),
        }
    }

    #[tokio::test]
    async fn send_handoff_fails_over_past_multiple_unavailable_backends_to_healthy_third() {
        // Attempt 1 selects primary index 0 (down), attempt 2 selects retry
        // tied[0 % 2] = index 1 (down), and attempt 3 reaches healthy index 2.
        let (b0, c0, s0) = spawn_mock_backend(MockOutcome::Err(Code::Unavailable, "down-0")).await;
        let (b1, c1, s1) = spawn_mock_backend(MockOutcome::Err(Code::Unavailable, "down-1")).await;
        let (b2, c2, s2) = spawn_mock_backend(MockOutcome::Ok(42)).await;
        let pool = test_pool(vec![b0, b1, b2]);
        let metrics = Metrics::new(16, 16, 0, 128);
        let mut rebuilds = 0usize;

        let resp = pool
            .send_handoff(
                PrefillHandoffRequest::default(),
                || {
                    rebuilds += 1;
                    Ok(PrefillHandoffRequest::default())
                },
                &metrics,
            )
            .await
            .expect("handoff must fail over past two unavailable backends to healthy third");
        assert_eq!(resp.consumed_tokens, 42);
        assert_eq!(c0.load(Ordering::Relaxed), 1);
        assert_eq!(c1.load(Ordering::Relaxed), 1);
        assert_eq!(c2.load(Ordering::Relaxed), 1);
        assert_eq!(rebuilds, 2);

        let _ = (s0.send(()), s1.send(()), s2.send(()));
    }

    #[tokio::test]
    async fn send_handoff_rotates_round_robin_on_full_and_partial_ties_and_prefers_least_inflight()
    {
        let (b0, c0, s0) = spawn_mock_backend(MockOutcome::Ok(10)).await;
        let (b1, c1, s1) = spawn_mock_backend(MockOutcome::Ok(20)).await;
        let (b2, c2, s2) = spawn_mock_backend(MockOutcome::Ok(30)).await;
        let pool = test_pool(vec![b0, b1, b2]);
        let metrics = Metrics::new(16, 16, 0, 128);

        // Full tie [0, 0, 0]: 6 requests split evenly [2, 2, 2].
        for _ in 0..6 {
            pool.send_handoff(
                PrefillHandoffRequest::default(),
                || Ok(PrefillHandoffRequest::default()),
                &metrics,
            )
            .await
            .unwrap();
        }
        assert_eq!(c0.load(Ordering::Relaxed), 2);
        assert_eq!(c1.load(Ordering::Relaxed), 2);
        assert_eq!(c2.load(Ordering::Relaxed), 2);

        // Partial tie [2, 0, 0]: 4 requests split evenly across tied backends 1 and 2.
        pool.backends[0].in_flight.store(2, Ordering::Relaxed);
        pool.backends[1].in_flight.store(0, Ordering::Relaxed);
        pool.backends[2].in_flight.store(0, Ordering::Relaxed);
        for _ in 0..4 {
            pool.send_handoff(
                PrefillHandoffRequest::default(),
                || Ok(PrefillHandoffRequest::default()),
                &metrics,
            )
            .await
            .unwrap();
        }
        assert_eq!(c0.load(Ordering::Relaxed), 2);
        assert_eq!(c1.load(Ordering::Relaxed), 4);
        assert_eq!(c2.load(Ordering::Relaxed), 4);

        // Unique minimum [3, 2, 0]: must select backend 2 regardless of cursor.
        pool.backends[0].in_flight.store(3, Ordering::Relaxed);
        pool.backends[1].in_flight.store(2, Ordering::Relaxed);
        pool.backends[2].in_flight.store(0, Ordering::Relaxed);
        let resp = pool
            .send_handoff(
                PrefillHandoffRequest::default(),
                || Ok(PrefillHandoffRequest::default()),
                &metrics,
            )
            .await
            .unwrap();
        assert_eq!(resp.consumed_tokens, 30);
        assert_eq!(c2.load(Ordering::Relaxed), 5);

        let _ = (s0.send(()), s1.send(()), s2.send(()));
    }

    #[tokio::test]
    async fn send_handoff_stops_on_non_retryable_status_rebuild_error_or_single_backend() {
        // Case 1: Immediate non-retryable InvalidArgument stops after first backend.
        let (b0, c0, s0) =
            spawn_mock_backend(MockOutcome::Err(Code::InvalidArgument, "bad-req")).await;
        let (b1, c1, s1) = spawn_mock_backend(MockOutcome::Ok(99)).await;
        let (b2, c2, s2) = spawn_mock_backend(MockOutcome::Ok(99)).await;
        let pool = test_pool(vec![b0, b1, b2]);
        let metrics = Metrics::new(16, 16, 0, 128);

        let err = pool
            .send_handoff(
                PrefillHandoffRequest::default(),
                || Ok(PrefillHandoffRequest::default()),
                &metrics,
            )
            .await
            .expect_err("non-retryable InvalidArgument must not retry");
        assert!(err.contains("bad-req"), "unexpected error: {err}");
        assert_eq!(c0.load(Ordering::Relaxed), 1);
        assert_eq!(c1.load(Ordering::Relaxed), 0);
        assert_eq!(c2.load(Ordering::Relaxed), 0);
        let _ = (s0.send(()), s1.send(()), s2.send(()));

        // Case 2: Non-retryable failure after an earlier retryable failure stops
        // without contacting the remaining healthy backend.
        let (b0, c0, s0) = spawn_mock_backend(MockOutcome::Err(Code::Unavailable, "down-0")).await;
        let (b1, c1, s1) =
            spawn_mock_backend(MockOutcome::Err(Code::InvalidArgument, "bad-1")).await;
        let (b2, c2, s2) = spawn_mock_backend(MockOutcome::Ok(99)).await;
        let pool = test_pool(vec![b0, b1, b2]);
        let err = pool
            .send_handoff(
                PrefillHandoffRequest::default(),
                || Ok(PrefillHandoffRequest::default()),
                &metrics,
            )
            .await
            .expect_err("non-retryable status after retryable failure must stop");
        assert!(err.contains("down-0") && err.contains("bad-1"));
        assert_eq!(c0.load(Ordering::Relaxed), 1);
        assert_eq!(c1.load(Ordering::Relaxed), 1);
        assert_eq!(c2.load(Ordering::Relaxed), 0);
        let _ = (s0.send(()), s1.send(()), s2.send(()));

        // Case 3: Rebuild failure prevents further backend attempts.
        let (b0, c0, s0) = spawn_mock_backend(MockOutcome::Err(Code::Unavailable, "down-0")).await;
        let (b1, c1, s1) = spawn_mock_backend(MockOutcome::Ok(99)).await;
        let pool = test_pool(vec![b0, b1]);
        let err = pool
            .send_handoff(
                PrefillHandoffRequest::default(),
                || Err(Error::admission(AdmissionError::Invalid, "rebuild-nope")),
                &metrics,
            )
            .await
            .expect_err("rebuild error must terminate retries");
        assert!(err.contains("down-0") && err.contains("retry build failed"));
        assert_eq!(c0.load(Ordering::Relaxed), 1);
        assert_eq!(c1.load(Ordering::Relaxed), 0);
        let _ = (s0.send(()), s1.send(()));

        // Case 4: Single backend returning retryable failure does not invoke rebuild.
        let (b0, c0, s0) =
            spawn_mock_backend(MockOutcome::Err(Code::Unavailable, "solo-down")).await;
        let pool = test_pool(vec![b0]);
        let mut rebuilds = 0usize;
        let err = pool
            .send_handoff(
                PrefillHandoffRequest::default(),
                || {
                    rebuilds += 1;
                    Ok(PrefillHandoffRequest::default())
                },
                &metrics,
            )
            .await
            .expect_err("single unavailable backend must return error");
        assert!(err.contains("solo-down"));
        assert_eq!(c0.load(Ordering::Relaxed), 1);
        assert_eq!(rebuilds, 0);
        let _ = s0.send(());
    }

    #[tokio::test]
    async fn send_handoff_tries_every_backend_once_and_stops_when_all_fail() {
        let (b0, c0, s0) = spawn_mock_backend(MockOutcome::Err(Code::Unavailable, "down-0")).await;
        let (b1, c1, s1) = spawn_mock_backend(MockOutcome::Err(Code::Unavailable, "down-1")).await;
        let (b2, c2, s2) = spawn_mock_backend(MockOutcome::Err(Code::Unavailable, "down-2")).await;
        let pool = test_pool(vec![b0, b1, b2]);
        let metrics = Metrics::new(16, 16, 0, 128);
        let mut rebuilds = 0usize;

        let err = pool
            .send_handoff(
                PrefillHandoffRequest::default(),
                || {
                    rebuilds += 1;
                    Ok(PrefillHandoffRequest::default())
                },
                &metrics,
            )
            .await
            .expect_err("all unavailable backends must return aggregated error");
        assert_eq!(c0.load(Ordering::Relaxed), 1);
        assert_eq!(c1.load(Ordering::Relaxed), 1);
        assert_eq!(c2.load(Ordering::Relaxed), 1);
        assert_eq!(rebuilds, 2, "must only rebuild between retryable failures");
        assert!(err.contains("down-0") && err.contains("down-1") && err.contains("down-2"));

        let _ = (s0.send(()), s1.send(()), s2.send(()));
    }

    #[tokio::test]
    async fn send_handoff_splits_traffic_evenly_during_persistent_backend_outage() {
        let (b0, c0, s0) = spawn_mock_backend(MockOutcome::Err(Code::Unavailable, "down-0")).await;
        let (b1, c1, s1) = spawn_mock_backend(MockOutcome::Ok(10)).await;
        let (b2, c2, s2) = spawn_mock_backend(MockOutcome::Ok(20)).await;
        let pool = test_pool(vec![b0, b1, b2]);
        let metrics = Metrics::new(16, 16, 0, 128);

        for _ in 0..6 {
            pool.send_handoff(
                PrefillHandoffRequest::default(),
                || Ok(PrefillHandoffRequest::default()),
                &metrics,
            )
            .await
            .expect("healthy siblings must absorb every handoff during a 1-backend outage");
        }
        assert_eq!(c0.load(Ordering::Relaxed), 2);
        assert_eq!(c1.load(Ordering::Relaxed), 3);
        assert_eq!(c2.load(Ordering::Relaxed), 3);

        let _ = (s0.send(()), s1.send(()), s2.send(()));
    }

    #[tokio::test]
    async fn send_handoff_avoids_starvation_under_alternating_partial_ties() {
        let (b0, c0, s0) = spawn_mock_backend(MockOutcome::Ok(10)).await;
        let (b1, c1, s1) = spawn_mock_backend(MockOutcome::Ok(20)).await;
        let (b2, c2, s2) = spawn_mock_backend(MockOutcome::Ok(30)).await;
        let pool = test_pool(vec![b0, b1, b2]);
        let metrics = Metrics::new(16, 16, 0, 128);

        // Simulate steady concurrency-2 FIFO load where one backend is always
        // busy while the other two are tied at 0 in-flight. Advancing the
        // cursor to `(chosen + 1) % n` must distribute evenly across all three
        // backends instead of starving index 1.
        let mut busy: Option<usize> = None;
        for _ in 0..6 {
            for (idx, backend) in pool.backends.iter().enumerate() {
                backend
                    .in_flight
                    .store(usize::from(busy == Some(idx)), Ordering::Relaxed);
            }
            let resp = pool
                .send_handoff(
                    PrefillHandoffRequest::default(),
                    || Ok(PrefillHandoffRequest::default()),
                    &metrics,
                )
                .await
                .unwrap();
            busy = match resp.consumed_tokens {
                10 => Some(0),
                20 => Some(1),
                30 => Some(2),
                other => panic!("unexpected response tokens: {other}"),
            };
        }
        assert_eq!(c0.load(Ordering::Relaxed), 2);
        assert_eq!(c1.load(Ordering::Relaxed), 2);
        assert_eq!(c2.load(Ordering::Relaxed), 2);

        let _ = (s0.send(()), s1.send(()), s2.send(()));
    }
}
