/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Cohere/vLLM-compatible cross-encoder reranking HTTP API (`POST /v1/rerank`, `POST /rerank`).

use std::sync::{Arc, atomic::Ordering};

use axum::{
    Extension, Json,
    extract::{Request, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use serde_json::{Map, Value, json};
use tokio::sync::OwnedSemaphorePermit;

use super::{
    HttpState,
    encode_runtime::{EncodeItem, EncodeOutputSelection, EncodeRequest},
    http,
    images::{rejection, with_request_id},
    protocol::Protocol,
};
use crate::{
    AdmissionError, Error, ExecutionError, Result,
    model::{CoreParameters, contract::EncodeFrontendContract},
};

const BODY_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

struct RerankDocument {
    text: String,
    wire_value: Value,
}

struct DecodedRerankRequest {
    query: String,
    documents: Vec<RerankDocument>,
    top_n: Option<usize>,
    return_documents: bool,
    instruct: Option<String>,
    core_parameters: CoreParameters,
}

fn decode_request(state: &HttpState, root: &Value) -> Result<DecodedRerankRequest> {
    let object: &Map<String, Value> = root
        .as_object()
        .ok_or_else(|| Error::admission(AdmissionError::Invalid, "request body must be an object"))?;
    for key in object.keys() {
        if !matches!(
            key.as_str(),
            "model"
                | "query"
                | "documents"
                | "top_n"
                | "return_documents"
                | "instruct"
                | "core_parameters"
        ) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("unsupported field '{key}' in /v1/rerank request"),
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
    let query = object
        .get("query")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                "missing required string field 'query'",
            )
        })?
        .to_owned();
    let raw_docs = object
        .get("documents")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                "missing required array field 'documents'",
            )
        })?;
    if raw_docs.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "documents array must not be empty",
        ));
    }
    if raw_docs.len() > super::encode_runtime::MAX_ENCODE_ITEMS_PER_REQUEST {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "documents array exceeds maximum of {} documents per request",
                super::encode_runtime::MAX_ENCODE_ITEMS_PER_REQUEST
            ),
        ));
    }
    let mut documents = Vec::with_capacity(raw_docs.len());
    for doc in raw_docs {
        match doc {
            Value::String(text) => {
                documents.push(RerankDocument {
                    text: text.clone(),
                    wire_value: json!({ "text": text }),
                });
            }
            Value::Object(map) => {
                let text = map
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        Error::admission(
                            AdmissionError::Invalid,
                            "document objects must contain a string 'text' field",
                        )
                    })?
                    .to_owned();
                documents.push(RerankDocument {
                    text,
                    wire_value: doc.clone(),
                });
            }
            _ => {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "each document must be a string or an object containing a string 'text' field",
                ));
            }
        }
    }
    let top_n = match object.get("top_n").filter(|v| !v.is_null()) {
        None => None,
        Some(value) => {
            let Some(raw) = value.as_u64() else {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "top_n must be a positive integer",
                ));
            };
            let n = usize::try_from(raw)
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        "top_n must be a positive integer",
                    )
                })?;
            Some(n)
        }
    };
    let return_documents = match object.get("return_documents").filter(|v| !v.is_null()) {
        None => true,
        Some(Value::Bool(b)) => *b,
        Some(_) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "return_documents must be a boolean",
            ));
        }
    };
    let instruct = match object.get("instruct").filter(|v| !v.is_null()) {
        None => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "instruct must be a string",
            ));
        }
    };
    let core_parameters =
        super::embeddings::decode_core_parameters(state, object.get("core_parameters"))?;
    Ok(DecodedRerankRequest {
        query,
        documents,
        top_n,
        return_documents,
        instruct,
        core_parameters,
    })
}

pub(super) async fn create(
    State(state): State<Arc<HttpState>>,
    Extension(_ingress): Extension<Arc<OwnedSemaphorePermit>>,
    request: Request,
) -> Response {
    state.runtime.metrics().http_requests[super::metrics::Metrics::HTTP_REQUEST_RERANK]
        .fetch_add(1, Ordering::Relaxed);
    let seq = state.ids.fetch_add(1, Ordering::Relaxed);
    let id = format!("rerank-{:016x}-{seq}", state.run);

    if !state.capabilities.serves_rerank() {
        return rejection(
            &state,
            &id,
            "admission",
            Error::admission(
                AdmissionError::Feature,
                "reranking is not supported by this model core",
            ),
        );
    }
    let Some(encode_runtime) = state.runtime.encode_runtime() else {
        return rejection(
            &state,
            &id,
            "admission",
            Error::admission(
                AdmissionError::Feature,
                "reranking is not supported by this model core",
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

    let decoded = match decode_request(&state, &payload) {
        Ok(decoded) => decoded,
        Err(error) => return rejection(&state, &id, "decode", error),
    };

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

    let state_for_tok = state.clone();
    let query = decoded.query.clone();
    let instruct_override = decoded.instruct.clone();
    let doc_texts: Vec<String> = decoded.documents.iter().map(|d| d.text.clone()).collect();

    let tokenized = tokio::task::spawn_blocking(move || -> Result<Vec<EncodeItem>> {
        let _permit = frontend_permit;
        let contract = &state_for_tok.runtime.config().contract;
        let input_vocab = contract.input_vocabulary;
        let rejected_tokens = &contract.frontend.rejected_tokens;
        let default_encode = EncodeFrontendContract::default();
        let encode_frontend = contract.frontend.encode.as_ref().unwrap_or(&default_encode);
        let validate_tokens = |tokens: &[u32]| -> Result<()> {
            if tokens.iter().any(|&t| (t as usize) >= input_vocab) {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "rerank input token exceeds model input vocabulary",
                ));
            }
            if !rejected_tokens.is_empty() && tokens.iter().any(|t| rejected_tokens.contains(t)) {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "rerank input contains a token outside the prepared frontend contract",
                ));
            }
            Ok(())
        };

        let effective_instruction = instruct_override
            .as_deref()
            .unwrap_or(encode_frontend.default_instruction.as_str());
        let instruct_tokens = if effective_instruction.is_empty() {
            Vec::new()
        } else {
            state_for_tok
                .frontend
                .encode_ordinary_fast(effective_instruction)?
        };
        let query_tokens = state_for_tok.frontend.encode_ordinary_fast(&query)?;
        let mut shared_prefix = Vec::with_capacity(
            encode_frontend.pair_prefix_tokens.len()
                + instruct_tokens.len()
                + encode_frontend.pair_query_prefix_tokens.len()
                + query_tokens.len()
                + encode_frontend.pair_doc_prefix_tokens.len(),
        );
        shared_prefix.extend_from_slice(&encode_frontend.pair_prefix_tokens);
        shared_prefix.extend_from_slice(&instruct_tokens);
        shared_prefix.extend_from_slice(&encode_frontend.pair_query_prefix_tokens);
        shared_prefix.extend_from_slice(&query_tokens);
        shared_prefix.extend_from_slice(&encode_frontend.pair_doc_prefix_tokens);
        validate_tokens(&shared_prefix)?;
        validate_tokens(&encode_frontend.pair_suffix_tokens)?;
        let shared_prefix_len = shared_prefix.len();

        let refs: Vec<&str> = doc_texts.iter().map(String::as_str).collect();
        let doc_token_lists = state_for_tok.frontend.encode_ordinary_batch(&refs)?;
        let mut items = Vec::with_capacity(doc_token_lists.len());
        let mut total_tokens = 0usize;
        for doc_ids in doc_token_lists {
            validate_tokens(&doc_ids)?;
            let item_len = shared_prefix
                .len()
                .checked_add(doc_ids.len())
                .and_then(|n| n.checked_add(encode_frontend.pair_suffix_tokens.len()))
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        "rerank pair token count overflow",
                    )
                })?;
            total_tokens = total_tokens
                .checked_add(item_len)
                .filter(|&sum| sum <= super::encode_runtime::MAX_ENCODE_TOTAL_TOKENS_PER_REQUEST)
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "total materialized rerank tokens exceed maximum of {} per request",
                            super::encode_runtime::MAX_ENCODE_TOTAL_TOKENS_PER_REQUEST
                        ),
                    )
                })?;
            let mut tokens = Vec::with_capacity(item_len);
            tokens.extend_from_slice(&shared_prefix);
            tokens.extend_from_slice(&doc_ids);
            tokens.extend_from_slice(&encode_frontend.pair_suffix_tokens);
            items.push(EncodeItem {
                tokens,
                shared_prefix_len,
            });
        }
        Ok(items)
    })
    .await;

    let items = match tokenized {
        Ok(Ok(items)) => items,
        Ok(Err(error)) => {
            let error = match error {
                Error::Admission(_) => error,
                other => Error::admission(AdmissionError::Invalid, other.to_string()),
            };
            return rejection(&state, &id, "prepare", error);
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
    };

    let total_tokens: usize = items.iter().map(|i| i.tokens.len()).sum();
    let ticket = match encode_runtime.submit(EncodeRequest {
        items,
        output: EncodeOutputSelection::Score,
        core_parameters: decoded.core_parameters,
    }) {
        Ok(ticket) => ticket,
        Err(error) => return rejection(&state, &id, "submit", error),
    };

    let response_scores = match ticket.wait().await {
        Ok(result) => result,
        Err(error) => return rejection(&state, &id, "execute", error),
    };
    if response_scores.dim != 1 || response_scores.values.len() != decoded.documents.len() {
        return rejection(
            &state,
            &id,
            "execute",
            Error::execution(
                ExecutionError::Completion,
                "rerank output score count mismatch",
            ),
        );
    }

    let mut ranked: Vec<(usize, f32)> = response_scores
        .values
        .into_iter()
        .enumerate()
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if let Some(limit) = decoded.top_n {
        ranked.truncate(limit);
    }

    let results: Vec<Value> = ranked
        .into_iter()
        .map(|(index, score)| {
            if decoded.return_documents {
                json!({
                    "index": index,
                    "relevance_score": score,
                    "document": decoded.documents[index].wire_value,
                })
            } else {
                json!({
                    "index": index,
                    "relevance_score": score,
                })
            }
        })
        .collect();

    let mut response = Json(json!({
        "id": &id,
        "model": state.response_model,
        "results": results,
        "usage": {
            "total_tokens": total_tokens,
        },
    }))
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

    async fn spawn_rerank_server(
        output_kind: OutputKind,
        output_dim: usize,
    ) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>, Arc<EncodeRuntime>) {
        let enc_fe = EncodeFrontendContract {
            single_prefix_tokens: vec![],
            single_suffix_tokens: vec![],
            pair_prefix_tokens: vec![0],
            pair_query_prefix_tokens: vec![],
            pair_doc_prefix_tokens: vec![2, 2],
            pair_suffix_tokens: vec![2],
            default_instruction: String::new(),
            allow_pretokenized: false,
        };
        let (config, manifest) = encode_fixture(
            &[(1, 32, 32), (8, 64, 256)],
            output_kind,
            output_dim,
            true,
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
            run: 9,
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
    ) -> (u16, Value) {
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
        let head = std::str::from_utf8(&raw[..split]).unwrap();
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
        (status, json)
    }

    #[tokio::test]
    async fn rerank_routes_sort_descending_support_top_n_return_documents_and_instruct() {
        let (addr, serving, runtime) = spawn_rerank_server(OutputKind::ScoreF32, 1).await;

        for uri in ["/v1/rerank", "/rerank"] {
            let (status, body) = http_json(
                addr,
                "POST",
                uri,
                Some(
                    json!({
                        "query": "hello",
                        "documents": [
                            "a",
                            {"text": "longer document text", "meta": 1},
                            "medium doc"
                        ],
                        "top_n": 2,
                        "return_documents": true,
                        "instruct": "find match"
                    })
                    .to_string(),
                ),
            )
            .await;
            assert_eq!(status, 200, "uri={uri}");
            let results = body["results"].as_array().unwrap();
            assert_eq!(results.len(), 2);
            assert!(
                results[0]["relevance_score"].as_f64().unwrap()
                    >= results[1]["relevance_score"].as_f64().unwrap()
            );
            assert!(results[0].get("document").is_some());
            assert!(body["usage"]["total_tokens"].as_u64().unwrap() > 0);
        }

        // return_documents: false omits document field.
        let (status, body) = http_json(
            addr,
            "POST",
            "/v1/rerank",
            Some(
                json!({
                    "query": "hello",
                    "documents": ["doc one", "doc two"],
                    "return_documents": false
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(status, 200);
        for item in body["results"].as_array().unwrap() {
            assert!(item.get("document").is_none());
        }

        // Discovery reports rerank mode and endpoints.
        let (status, info) = http_json(addr, "GET", "/v1/model/info", None).await;
        assert_eq!(status, 200);
        assert_eq!(info["data"][0]["model_info"]["mode"], "rerank");
        assert_eq!(
            info["data"][0]["model_info"]["supported_endpoints"],
            json!(["/v1/rerank", "/rerank"])
        );

        serving.abort();
        runtime.close();
    }

    #[tokio::test]
    async fn rerank_route_rejects_empty_docs_zero_top_n_and_embedding_only_core() {
        let (addr, serving, runtime) = spawn_rerank_server(OutputKind::ScoreF32, 1).await;
        for bad in [
            json!({ "query": "q", "documents": [] }),
            json!({ "query": "q", "documents": ["a"], "top_n": 0 }),
        ] {
            let (status, _) = http_json(addr, "POST", "/v1/rerank", Some(bad.to_string())).await;
            assert_eq!(status, 400);
        }
        serving.abort();
        runtime.close();

        let (e_addr, e_serving, e_runtime) =
            spawn_rerank_server(OutputKind::EmbeddingF32, 4).await;
        let (status, _) = http_json(
            e_addr,
            "POST",
            "/v1/rerank",
            Some(json!({ "query": "q", "documents": ["a"] }).to_string()),
        )
        .await;
        assert_eq!(status, 400);
        e_serving.abort();
        e_runtime.close();
    }

    #[tokio::test]
    async fn rerank_route_rejects_rejected_tokens_in_shared_prefix_and_documents() {
        let frontend = Arc::new(raw_text_frontend());
        let blocked_tok = frontend.encode_ordinary_fast("blocked").unwrap()[0];
        let enc_fe = EncodeFrontendContract {
            single_prefix_tokens: vec![],
            single_suffix_tokens: vec![],
            pair_prefix_tokens: vec![0],
            pair_query_prefix_tokens: vec![],
            pair_doc_prefix_tokens: vec![2, 2],
            pair_suffix_tokens: vec![2],
            default_instruction: String::new(),
            allow_pretokenized: false,
        };
        let (mut config, manifest) = encode_fixture(
            &[(1, 32, 32), (8, 64, 256)],
            OutputKind::ScoreF32,
            1,
            true,
            Some(enc_fe),
        );
        config.contract.frontend.rejected_tokens = vec![blocked_tok];
        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
        );
        let (exec, _, _, _) = FakeEncodeExecutor::new(manifest.clone(), OutputKind::ScoreF32, 1);
        let runtime = Arc::new(
            EncodeRuntime::start_with_executor(&manifest, config.clone(), 16, move || Ok(exec))
                .unwrap(),
        );
        let state = Arc::new(HttpState {
            first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Encode(runtime.clone()),
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            websockets: Arc::new(crate::server::websocket::WebSocketLimits::for_http_connections(
                64,
            )),
            max_body_bytes: 32 << 20,
            frontend_capacity: 2,
            ingress_capacity: 16,
            run: 10,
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

        // Rejected token in query (shared prefix).
        let (status, _) = http_json(
            addr,
            "POST",
            "/v1/rerank",
            Some(json!({ "query": "blocked", "documents": ["ok"] }).to_string()),
        )
        .await;
        assert_eq!(status, 400);

        // Rejected token in a document.
        let (status, _) = http_json(
            addr,
            "POST",
            "/v1/rerank",
            Some(json!({ "query": "ok", "documents": ["fine", "blocked"] }).to_string()),
        )
        .await;
        assert_eq!(status, 400);

        // Clean query and documents still succeed.
        let (status, _) = http_json(
            addr,
            "POST",
            "/v1/rerank",
            Some(json!({ "query": "ok", "documents": ["fine"] }).to_string()),
        )
        .await;
        assert_eq!(status, 200);

        serving.abort();
        runtime.close();
    }
}
