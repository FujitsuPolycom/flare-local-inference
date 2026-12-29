/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! OpenAI-compatible dense embeddings HTTP API (`POST /v1/embeddings`).

use std::{
    borrow::Cow,
    sync::{Arc, atomic::Ordering},
};

use axum::{
    Extension, Json,
    extract::{Request, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use base64::Engine as _;
use serde::Serialize;
use serde_json::{Map, Value};
use tokio::sync::OwnedSemaphorePermit;

use super::{
    HttpState,
    encode_runtime::{EncodeItem, EncodeOutputSelection, EncodeRequest},
    http,
    images::{rejection, with_request_id},
    protocol::Protocol,
};
use crate::{AdmissionError, Error, ExecutionError, Result, model::CoreParameters};

const BODY_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EncodingFormat {
    Float,
    Base64,
}

enum EmbeddingInput {
    Strings(Vec<String>),
    TokenLists(Vec<Vec<u32>>),
}

struct DecodedEmbeddingRequest {
    input: EmbeddingInput,
    encoding_format: EncodingFormat,
    dimensions: Option<usize>,
    core_parameters: CoreParameters,
}

fn decode_token_list(value: &Value) -> Result<Vec<u32>> {
    let items = value.as_array().ok_or_else(|| {
        Error::admission(
            AdmissionError::Invalid,
            "pretokenized embedding input must be an array of non-negative integers",
        )
    })?;
    if items.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "pretokenized embedding input must be non-empty",
        ));
    }
    let mut tokens = Vec::with_capacity(items.len());
    for entry in items {
        let Some(raw) = entry.as_u64() else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "pretokenized embedding input must contain non-negative integer token IDs",
            ));
        };
        let token = u32::try_from(raw).map_err(|_| {
            Error::admission(
                AdmissionError::Invalid,
                "pretokenized token ID exceeds uint32 range",
            )
        })?;
        tokens.push(token);
    }
    Ok(tokens)
}

fn decode_input(value: &Value) -> Result<EmbeddingInput> {
    match value {
        Value::String(s) => Ok(EmbeddingInput::Strings(vec![s.clone()])),
        Value::Array(items) => {
            if items.is_empty() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "input array must not be empty",
                ));
            }
            match &items[0] {
                Value::String(_) => {
                    if items.len() > super::encode_runtime::MAX_ENCODE_ITEMS_PER_REQUEST {
                        return Err(Error::admission(
                            AdmissionError::Invalid,
                            format!(
                                "input array exceeds maximum of {} items per request",
                                super::encode_runtime::MAX_ENCODE_ITEMS_PER_REQUEST
                            ),
                        ));
                    }
                    let mut out = Vec::with_capacity(items.len());
                    for entry in items {
                        let Some(s) = entry.as_str() else {
                            return Err(Error::admission(
                                AdmissionError::Invalid,
                                "input array elements must all be strings",
                            ));
                        };
                        out.push(s.to_owned());
                    }
                    Ok(EmbeddingInput::Strings(out))
                }
                Value::Number(_) => Ok(EmbeddingInput::TokenLists(vec![decode_token_list(value)?])),
                Value::Array(_) => {
                    if items.len() > super::encode_runtime::MAX_ENCODE_ITEMS_PER_REQUEST {
                        return Err(Error::admission(
                            AdmissionError::Invalid,
                            format!(
                                "input array exceeds maximum of {} items per request",
                                super::encode_runtime::MAX_ENCODE_ITEMS_PER_REQUEST
                            ),
                        ));
                    }
                    let mut out = Vec::with_capacity(items.len());
                    for entry in items {
                        out.push(decode_token_list(entry)?);
                    }
                    Ok(EmbeddingInput::TokenLists(out))
                }
                _ => Err(Error::admission(
                    AdmissionError::Invalid,
                    "input must be a string, array of strings, or array of token ID arrays",
                )),
            }
        }
        _ => Err(Error::admission(
            AdmissionError::Invalid,
            "input must be a string, array of strings, or array of token ID arrays",
        )),
    }
}

pub(super) fn decode_core_parameters(
    state: &HttpState,
    raw: Option<&Value>,
) -> Result<CoreParameters> {
    let mut requested = CoreParameters::new();
    if let Some(value) = raw.filter(|v| !v.is_null()) {
        let object = value.as_object().ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                "core_parameters must be a JSON object",
            )
        })?;
        for (name, entry) in object {
            let wide = entry.as_f64().ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("core_parameters.{name} must be a finite FP32 number"),
                )
            })?;
            let narrowed =
                crate::model::contract::narrow_core_parameter(wide).ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("core_parameters.{name} must be a finite FP32 number"),
                    )
                })?;
            requested.insert(name.clone(), narrowed);
        }
    }
    state
        .runtime
        .config()
        .contract
        .resolve_core_parameters(&requested)
        .map_err(|error| Error::admission(AdmissionError::Invalid, error.to_string()))
}

fn decode_request(
    state: &HttpState,
    root: &Value,
    embedding_dim: usize,
) -> Result<DecodedEmbeddingRequest> {
    let object: &Map<String, Value> = root
        .as_object()
        .ok_or_else(|| Error::admission(AdmissionError::Invalid, "request body must be an object"))?;
    for key in object.keys() {
        if !matches!(
            key.as_str(),
            "model" | "input" | "encoding_format" | "dimensions" | "user" | "core_parameters"
        ) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("unsupported field '{key}' in /v1/embeddings request"),
            ));
        }
    }
    if let Some(model) = object.get("model").filter(|v| !v.is_null())
        && !model.is_string()
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "model must be a string",
        ));
    }
    if let Some(user) = object.get("user").filter(|v| !v.is_null())
        && !user.is_string()
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "user must be a string",
        ));
    }
    let raw_input = object
        .get("input")
        .ok_or_else(|| Error::admission(AdmissionError::Invalid, "missing required field 'input'"))?;
    let input = decode_input(raw_input)?;
    let item_count = match &input {
        EmbeddingInput::Strings(s) => s.len(),
        EmbeddingInput::TokenLists(t) => t.len(),
    };
    let output_floats = item_count.checked_mul(embedding_dim).ok_or_else(|| {
        Error::admission(
            AdmissionError::Invalid,
            "requested embedding batch exceeds maximum output element budget",
        )
    })?;
    if output_floats > super::encode_runtime::MAX_ENCODE_OUTPUT_FLOATS_PER_REQUEST {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "requested embedding output ({item_count} x {embedding_dim} floats) exceeds maximum of {} floats per request",
                super::encode_runtime::MAX_ENCODE_OUTPUT_FLOATS_PER_REQUEST
            ),
        ));
    }
    let encoding_format = match object.get("encoding_format").filter(|v| !v.is_null()) {
        None => EncodingFormat::Float,
        Some(Value::String(s)) if s == "float" => EncodingFormat::Float,
        Some(Value::String(s)) if s == "base64" => EncodingFormat::Base64,
        Some(_) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "encoding_format must be 'float' or 'base64'",
            ));
        }
    };
    let dimensions = match object.get("dimensions").filter(|v| !v.is_null()) {
        None => None,
        Some(value) => {
            let Some(raw) = value.as_u64() else {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "dimensions must be a positive integer",
                ));
            };
            let dim = usize::try_from(raw).map_err(|_| {
                Error::admission(
                    AdmissionError::Invalid,
                    "dimensions exceeds supported embedding dimension",
                )
            })?;
            if dim == 0 || dim > embedding_dim {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("dimensions must be between 1 and {embedding_dim}"),
                ));
            }
            Some(dim)
        }
    };
    let core_parameters = decode_core_parameters(state, object.get("core_parameters"))?;
    Ok(DecodedEmbeddingRequest {
        input,
        encoding_format,
        dimensions,
        core_parameters,
    })
}

/// Truncate a vector to `target_dim` and L2-renormalize in f32 when `target_dim < vector.len()`.
pub(crate) fn matryoshka_project(vector: &[f32], target_dim: usize) -> Cow<'_, [f32]> {
    if target_dim >= vector.len() {
        return Cow::Borrowed(vector);
    }
    let mut out = vector[..target_dim].to_vec();
    let norm_sq: f64 = out.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let norm = norm_sq.sqrt();
    if norm > 0.0 && norm.is_finite() {
        for v in &mut out {
            *v = (f64::from(*v) / norm) as f32;
        }
    }
    Cow::Owned(out)
}

#[derive(Serialize)]
#[serde(untagged)]
enum EmbeddingPayload<'a> {
    Float(Cow<'a, [f32]>),
    Base64(String),
}

#[derive(Serialize)]
struct EmbeddingDataItem<'a> {
    object: &'static str,
    index: usize,
    embedding: EmbeddingPayload<'a>,
}

#[derive(Serialize)]
struct EmbeddingUsage {
    prompt_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct EmbeddingsResponse<'a> {
    object: &'static str,
    data: Vec<EmbeddingDataItem<'a>>,
    model: &'a str,
    usage: EmbeddingUsage,
}

fn encode_f32_base64(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(&bytes)
}

pub(super) async fn create(
    State(state): State<Arc<HttpState>>,
    Extension(_ingress): Extension<Arc<OwnedSemaphorePermit>>,
    request: Request,
) -> Response {
    state.runtime.metrics().http_requests[super::metrics::Metrics::HTTP_REQUEST_EMBEDDINGS]
        .fetch_add(1, Ordering::Relaxed);
    let seq = state.ids.fetch_add(1, Ordering::Relaxed);
    let id = format!("embd-{:016x}-{seq}", state.run);

    let Some(embedding_dim) = state.capabilities.embedding_dim else {
        return rejection(
            &state,
            &id,
            "admission",
            Error::admission(
                AdmissionError::Feature,
                "embeddings are not supported by this model core",
            ),
        );
    };
    let Some(encode_runtime) = state.runtime.encode_runtime() else {
        return rejection(
            &state,
            &id,
            "admission",
            Error::admission(
                AdmissionError::Feature,
                "embeddings are not supported by this model core",
            ),
        );
    };

    let encoding = request
        .headers()
        .get(header::CONTENT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let bytes = match super::read_bounded_body(
        request.into_body(),
        state.max_body_bytes,
        BODY_READ_TIMEOUT,
    )
    .await
    {
        Ok(bytes) => bytes,
        Err((status, message)) => {
            return with_request_id(http::error(Protocol::Chat, status, message), &id);
        }
    };
    let payload = match http::decode_body(&bytes, &encoding, state.max_body_bytes) {
        Ok(body) => body,
        Err((status, message)) => {
            return with_request_id(http::error(Protocol::Chat, status, message), &id);
        }
    };

    let decoded = match decode_request(&state, &payload, embedding_dim) {
        Ok(decoded) => decoded,
        Err(error) => return rejection(&state, &id, "decode", error),
    };

    let encode_frontend = state.runtime.config().contract.frontend.encode.as_ref();
    let input_vocab = state.runtime.config().contract.input_vocabulary;
    let rejected_tokens = &state.runtime.config().contract.frontend.rejected_tokens;

    let token_lists = match decoded.input {
        EmbeddingInput::TokenLists(lists) => {
            if !encode_frontend.is_some_and(|e| e.allow_pretokenized) {
                return rejection(
                    &state,
                    &id,
                    "admission",
                    Error::admission(
                        AdmissionError::Feature,
                        "pretokenized input is not enabled by this model core",
                    ),
                );
            }
            for tokens in &lists {
                if tokens.iter().any(|&t| (t as usize) >= input_vocab) {
                    return rejection(
                        &state,
                        &id,
                        "prepare",
                        Error::admission(
                            AdmissionError::Invalid,
                            "pretokenized token ID exceeds model input vocabulary",
                        ),
                    );
                }
                if !rejected_tokens.is_empty()
                    && tokens.iter().any(|t| rejected_tokens.contains(t))
                {
                    return rejection(
                        &state,
                        &id,
                        "prepare",
                        Error::admission(
                            AdmissionError::Invalid,
                            "pretokenized input contains a rejected token ID",
                        ),
                    );
                }
            }
            lists
        }
        EmbeddingInput::Strings(strings) => {
            let Ok(frontend_permit) = state.frontend_slots.clone().acquire_owned().await else {
                return with_request_id(
                    http::error(
                        Protocol::Chat,
                        StatusCode::SERVICE_UNAVAILABLE,
                        "server is shutting down",
                    ),
                    &id,
                );
            };
            let frontend = state.frontend.clone();
            let prefix = encode_frontend.map_or_else(Vec::new, |e| e.single_prefix_tokens.clone());
            let suffix = encode_frontend.map_or_else(Vec::new, |e| e.single_suffix_tokens.clone());
            let tokenized = tokio::task::spawn_blocking(move || -> Result<Vec<Vec<u32>>> {
                let _permit = frontend_permit;
                let refs: Vec<&str> = strings.iter().map(String::as_str).collect();
                let raw = frontend.encode_ordinary_batch(&refs)?;
                let mut framed = Vec::with_capacity(raw.len());
                for ids in raw {
                    let mut seq = Vec::with_capacity(prefix.len() + ids.len() + suffix.len());
                    seq.extend_from_slice(&prefix);
                    seq.extend_from_slice(&ids);
                    seq.extend_from_slice(&suffix);
                    framed.push(seq);
                }
                Ok(framed)
            })
            .await;
            match tokenized {
                Ok(Ok(lists)) => {
                    for tokens in &lists {
                        if tokens.iter().any(|&t| (t as usize) >= input_vocab) {
                            return rejection(
                                &state,
                                &id,
                                "prepare",
                                Error::admission(
                                    AdmissionError::Invalid,
                                    "input token exceeds model input vocabulary",
                                ),
                            );
                        }
                        if !rejected_tokens.is_empty()
                            && tokens.iter().any(|t| rejected_tokens.contains(t))
                        {
                            return rejection(
                                &state,
                                &id,
                                "prepare",
                                Error::admission(
                                    AdmissionError::Invalid,
                                    "input contains a token outside the prepared frontend contract",
                                ),
                            );
                        }
                    }
                    lists
                }
                Ok(Err(error)) => {
                    return rejection(
                        &state,
                        &id,
                        "prepare",
                        Error::admission(AdmissionError::Invalid, error.to_string()),
                    );
                }
                Err(_) => {
                    return rejection(
                        &state,
                        &id,
                        "prepare",
                        Error::execution(
                            ExecutionError::Worker,
                            "frontend tokenization worker failed",
                        ),
                    );
                }
            }
        }
    };

    let prompt_tokens: usize = token_lists.iter().map(Vec::len).sum();
    let items: Vec<EncodeItem> = token_lists
        .into_iter()
        .map(|tokens| EncodeItem {
            tokens,
            shared_prefix_len: 0,
        })
        .collect();

    let ticket = match encode_runtime.submit(EncodeRequest {
        items,
        output: EncodeOutputSelection::Embedding,
        core_parameters: decoded.core_parameters,
    }) {
        Ok(ticket) => ticket,
        Err(error) => return rejection(&state, &id, "submit", error),
    };

    let result = match ticket.wait().await {
        Ok(result) => result,
        Err(error) => return rejection(&state, &id, "execute", error),
    };

    let target_dim = decoded.dimensions.unwrap_or(result.dim);
    let data: Vec<EmbeddingDataItem<'_>> = result
        .values
        .chunks_exact(result.dim)
        .enumerate()
        .map(|(index, row)| {
            let projected = matryoshka_project(row, target_dim);
            let embedding = match decoded.encoding_format {
                EncodingFormat::Float => EmbeddingPayload::Float(projected),
                EncodingFormat::Base64 => EmbeddingPayload::Base64(encode_f32_base64(&projected)),
            };
            EmbeddingDataItem {
                object: "embedding",
                index,
                embedding,
            }
        })
        .collect();

    let mut response = Json(EmbeddingsResponse {
        object: "list",
        data,
        model: &state.response_model,
        usage: EmbeddingUsage {
            prompt_tokens,
            total_tokens: prompt_tokens,
        },
    })
    .into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("application/json"),
    );
    with_request_id(response, &id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use crate::{
        model::contract::{EncodeFrontendContract, OutputKind},
        server::{
            HttpState, ServingRuntime,
            encode_runtime::{
                EncodeRuntime,
                tests::{FakeEncodeExecutor, encode_fixture},
            },
            images::tests::raw_text_frontend,
            router,
        },
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn spawn_test_server(
        allow_pretokenized: bool,
        output_kind: OutputKind,
        output_dim: usize,
    ) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>, Arc<EncodeRuntime>) {
        let enc_fe = EncodeFrontendContract {
            single_prefix_tokens: vec![0],
            single_suffix_tokens: vec![2],
            pair_prefix_tokens: vec![0],
            pair_query_prefix_tokens: vec![],
            pair_doc_prefix_tokens: vec![2, 2],
            pair_suffix_tokens: vec![2],
            default_instruction: String::new(),
            allow_pretokenized,
        };
        let (config, manifest) = encode_fixture(
            &[(1, 16, 16), (4, 32, 64)],
            output_kind,
            output_dim,
            false,
            Some(enc_fe),
        );
        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
        );
        let (exec, _, _, _) = FakeEncodeExecutor::new(manifest.clone(), output_kind, output_dim);
        let runtime = Arc::new(
            EncodeRuntime::start_with_executor(&manifest, config.clone(), 16, move || Ok(exec))
                .unwrap(),
        );
        let state = Arc::new(HttpState {
            first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Encode(runtime.clone()),
            capabilities,
            frontend: Arc::new(raw_text_frontend()),
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            websockets: Arc::new(crate::server::websocket::WebSocketLimits::for_http_connections(
                64,
            )),
            max_body_bytes: 32 << 20,
            frontend_capacity: 2,
            ingress_capacity: 16,
            run: 7,
            ids: std::sync::atomic::AtomicU64::new(1),
            api_key: None,
            allowed_origins: vec![],
            videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::try_default().unwrap()),
            continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
            served_names: vec![],
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: config.model_id.clone(),
            started: std::time::Instant::now(),
            generated: std::sync::Mutex::new(std::collections::VecDeque::new()),
            accepting: std::sync::Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx: tokio::sync::watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: std::sync::Mutex::new(None),
            chat_prefixes: std::sync::Mutex::new(crate::server::http::ChatPrefixCache::default()),
            prefill_pool: std::sync::OnceLock::new(),
        });
        let app = router(state, &[], 32 << 20);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (addr, serving, runtime)
    }

    async fn http_json(
        addr: std::net::SocketAddr,
        method: &str,
        uri: &str,
        body: Option<String>,
    ) -> (u16, String, Value) {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = match body {
            Some(payload) => format!(
                "{method} {uri} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            ),
            None => format!(
                "{method} {uri} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            ),
        };
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).await.unwrap();
        let split = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = std::str::from_utf8(&raw[..split]).unwrap().to_owned();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let json: Value = serde_json::from_slice(&raw[split + 4..]).unwrap();
        (status, head, json)
    }

    #[tokio::test]
    async fn embeddings_route_serves_float_base64_matryoshka_and_pretokenized() {
        let (addr, serving, runtime) = spawn_test_server(true, OutputKind::EmbeddingF32, 4).await;

        // 1. Float batch embedding + Matryoshka truncation + L2 renormalization.
        let (status, head, body) = http_json(
            addr,
            "POST",
            "/v1/embeddings",
            Some(json!({ "input": ["hello", "world"], "dimensions": 2 }).to_string()),
        )
        .await;
        assert_eq!(status, 200);
        assert!(head.to_ascii_lowercase().contains("x-request-id:"));
        assert_eq!(body["object"], "list");
        assert_eq!(body["data"].as_array().unwrap().len(), 2);
        for item in body["data"].as_array().unwrap() {
            let vec: Vec<f64> = item["embedding"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            assert_eq!(vec.len(), 2);
            let norm = (vec[0] * vec[0] + vec[1] * vec[1]).sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "expected unit norm, got {norm}");
        }

        // 2. Base64 + pretokenized input.
        let (status, _, body) = http_json(
            addr,
            "POST",
            "/v1/embeddings",
            Some(json!({ "input": [1, 2, 3], "encoding_format": "base64" }).to_string()),
        )
        .await;
        assert_eq!(status, 200);
        let b64 = body["data"][0]["embedding"].as_str().unwrap();
        let raw = base64::engine::general_purpose::STANDARD.decode(b64).unwrap();
        assert_eq!(raw.len(), 16);
        let first = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        assert_eq!(first, 6.0);
        assert_eq!(body["usage"]["prompt_tokens"], 3);

        // 3. Invalid dimensions (0 and > D) rejected with 400.
        for bad_dim in [0usize, 5] {
            let (status, _, _) = http_json(
                addr,
                "POST",
                "/v1/embeddings",
                Some(json!({ "input": "hi", "dimensions": bad_dim }).to_string()),
            )
            .await;
            assert_eq!(status, 400);
        }

        // 4. Discovery reports embedding mode and endpoints.
        let (status, _, info) = http_json(addr, "GET", "/v1/model/info", None).await;
        assert_eq!(status, 200);
        assert_eq!(info["data"][0]["model_info"]["mode"], "embedding");
        assert_eq!(
            info["data"][0]["model_info"]["supported_endpoints"],
            json!(["/v1/embeddings"])
        );

        serving.abort();
        runtime.close();
    }

    #[tokio::test]
    async fn embeddings_route_rejects_disallowed_pretokenized_and_rerank_only_core() {
        let (addr, serving, runtime) = spawn_test_server(false, OutputKind::EmbeddingF32, 4).await;
        let (status, _, _) = http_json(
            addr,
            "POST",
            "/v1/embeddings",
            Some(json!({ "input": [1, 2] }).to_string()),
        )
        .await;
        assert_eq!(status, 400);
        serving.abort();
        runtime.close();

        let (r_addr, r_serving, r_runtime) =
            spawn_test_server(false, OutputKind::ScoreF32, 1).await;
        let (status, _, _) = http_json(
            r_addr,
            "POST",
            "/v1/embeddings",
            Some(json!({ "input": "hello" }).to_string()),
        )
        .await;
        assert_eq!(status, 400);
        r_serving.abort();
        r_runtime.close();
    }

    #[test]
    fn matryoshka_project_handles_subnormal_prefix_without_inf_or_nan() {
        let input = [1e-40_f32, 0.0_f32, 1.0_f32];
        assert!(matches!(matryoshka_project(&input, 3), Cow::Borrowed(_)));
        let projected = matryoshka_project(&input, 2);
        assert!(matches!(projected, Cow::Owned(_)));
        assert_eq!(projected.len(), 2);
        assert!(projected.iter().all(|v| v.is_finite()), "{projected:?}");
        assert!((projected[0] - 1.0).abs() < 1e-6, "{projected:?}");
        assert_eq!(projected[1], 0.0);
    }

    #[test]
    fn encode_bootstrap_rejects_prefill_servers() {
        use sha2::{Digest, Sha256};

        let enc_fe = EncodeFrontendContract {
            single_prefix_tokens: vec![0],
            single_suffix_tokens: vec![2],
            pair_prefix_tokens: vec![0],
            pair_query_prefix_tokens: vec![],
            pair_doc_prefix_tokens: vec![2, 2],
            pair_suffix_tokens: vec![2],
            default_instruction: String::new(),
            allow_pretokenized: false,
        };
        let (config, manifest) = encode_fixture(
            &[(1, 16, 16)],
            OutputKind::EmbeddingF32,
            4,
            false,
            Some(enc_fe),
        );
        let dir = std::env::temp_dir().join(format!(
            "flare-encode-bootstrap-{}",
            crate::server::images::os_random_seed()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tok_path = dir.join("tokenizer.json");
        let vocab: serde_json::Map<String, Value> = (0u32..128)
            .map(|i| (char::from(i as u8).to_string(), Value::from(i)))
            .collect();
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Split", "pattern": { "Regex": "." }, "behavior": "Isolated", "invert": false },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "?" }
        });
        let raw = serde_json::to_vec(&tok_json).unwrap();
        let digest = format!("{:x}", Sha256::digest(&raw));
        std::fs::write(&tok_path, &raw).unwrap();

        let base_config = json!({
            "model_id": config.model_id,
            "identity": "42".repeat(32),
            "model_contract": config.contract,
            "max_sequence_tokens": config.prepared_sequence_tokens,
            "prefill_chunk_size": 0,
            "pages": 0,
            "state_rows": 0,
            "snapshots": 0,
            "page_tokens": 0,
            "frontend": {
                "prompt_encoder": 4,
                "tokenizer": {},
                "eos_token_ids": [],
            },
            "assets": {
                "tokenizer": {
                    "path": tok_path.to_str().unwrap(),
                    "sha256": digest,
                }
            },
        });
        let loaded = crate::server::Bootstrap::load(&base_config.to_string(), &manifest).unwrap();
        assert!(loaded.model.contract.is_encode_only());

        let mut with_prefill = base_config;
        with_prefill["prefill_servers"] = json!(["http://127.0.0.1:8001"]);
        let err = crate::server::Bootstrap::load(&with_prefill.to_string(), &manifest)
            .err()
            .expect("encode core must reject prefill_servers");
        assert!(
            err.to_string()
                .contains("not supported for diffusion or encode models"),
            "{err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
