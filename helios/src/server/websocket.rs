/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Persistent WebSocket transport for `GET /v1/responses` with connection-local
//! continuation state (`previous_response_id`) dropped on disconnect.

use super::{
    HttpState, admit_generation_with_wake, check_browser_origin_headers, http, protocol::Protocol,
    responses::CachedResponse,
};
use axum::{
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade, rejection::WebSocketUpgradeRejection},
    },
    http::{HeaderMap, StatusCode, Uri},
    response::{IntoResponse, Response},
};
use futures_util::{SinkExt, StreamExt};
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Value, json};
use std::{
    fmt,
    future::Future,
    marker::PhantomData,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, watch};

/// Maximum memory retained in a single WebSocket connection's 1-entry cache for
/// `store: false` responses.
const WEBSOCKET_LOCAL_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Maximum combined memory retained across all active WebSocket connection-local caches.
pub(super) const WEBSOCKET_GLOBAL_MAX_BYTES: usize = 256 * 1024 * 1024;
const WEBSOCKET_MIN_CONNECTIONS: usize = 16;
const WEBSOCKET_MAX_CONNECTIONS: usize = 256;
pub(super) const WEBSOCKET_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
pub(super) const WEBSOCKET_PING_TIMEOUT: Duration = Duration::from_secs(30);
/// Maximum time spent waiting for a trailing `Delivery::Complete` after sending a terminal event.
const WEBSOCKET_DRAIN_TIMEOUT: Duration = Duration::from_secs(30);

/// Concurrency and connection-local cache byte budgets shared across WebSocket sessions.
pub(super) struct WebSocketLimits {
    slots: Arc<Semaphore>,
    #[cfg(test)]
    max_connections: usize,
    global_cache_bytes: AtomicUsize,
    global_cache_max_bytes: usize,
}

impl Default for WebSocketLimits {
    fn default() -> Self {
        Self::new(WEBSOCKET_MAX_CONNECTIONS, WEBSOCKET_GLOBAL_MAX_BYTES)
    }
}

impl WebSocketLimits {
    pub(super) fn new(max_connections: usize, global_cache_max_bytes: usize) -> Self {
        let max_connections = max_connections.max(1);
        Self {
            slots: Arc::new(Semaphore::new(max_connections)),
            #[cfg(test)]
            max_connections,
            global_cache_bytes: AtomicUsize::new(0),
            global_cache_max_bytes,
        }
    }

    pub(super) fn for_http_connections(max_http_connections: usize) -> Self {
        let max_websockets = (max_http_connections / 2)
            .clamp(WEBSOCKET_MIN_CONNECTIONS, WEBSOCKET_MAX_CONNECTIONS);
        Self::new(max_websockets, WEBSOCKET_GLOBAL_MAX_BYTES)
    }

    fn try_acquire(&self) -> std::result::Result<OwnedSemaphorePermit, ()> {
        self.slots.clone().try_acquire_owned().map_err(|_| ())
    }

    fn try_reserve_cache(&self, bytes: usize) -> bool {
        self.global_cache_bytes
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes)
                    .filter(|total| *total <= self.global_cache_max_bytes)
            })
            .is_ok()
    }

    fn release_cache(&self, bytes: usize) {
        if bytes > 0 {
            self.global_cache_bytes.fetch_sub(bytes, Ordering::Release);
        }
    }

    #[cfg(test)]
    pub(super) fn active_connections(&self) -> usize {
        self.max_connections
            .saturating_sub(self.slots.available_permits())
    }

    #[cfg(test)]
    pub(super) fn cached_bytes(&self) -> usize {
        self.global_cache_bytes.load(Ordering::Acquire)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct WebSocketTimeouts {
    pub(super) idle_timeout: Duration,
    pub(super) ping_timeout: Duration,
}

impl Default for WebSocketTimeouts {
    fn default() -> Self {
        Self {
            idle_timeout: WEBSOCKET_IDLE_TIMEOUT,
            ping_timeout: WEBSOCKET_PING_TIMEOUT,
        }
    }
}

/// Holds one WebSocket connection's `store: false` continuation entry and accounts its
/// bytes against the server-wide WebSocket cache budget until cleared or dropped.
struct LocalCacheSlot {
    limits: Arc<WebSocketLimits>,
    entry: Option<Arc<CachedResponse>>,
    reserved_bytes: usize,
    local_max_bytes: usize,
}

impl LocalCacheSlot {
    fn new(limits: Arc<WebSocketLimits>, local_max_bytes: usize) -> Self {
        Self {
            limits,
            entry: None,
            reserved_bytes: 0,
            local_max_bytes,
        }
    }

    fn get(&self) -> Option<Arc<CachedResponse>> {
        self.entry.clone()
    }

    fn clear(&mut self) {
        let released = std::mem::take(&mut self.reserved_bytes);
        self.entry = None;
        self.limits.release_cache(released);
    }

    fn replace(&mut self, cached: Arc<CachedResponse>) {
        // Release the prior entry before checking the global budget so replacing
        // a connection's entry cannot double-count its memory.
        self.clear();
        // `store: true` entries belong exclusively to `state.responses` so deletion,
        // expiration, and eviction invalidate chaining on this socket.
        if cached.response.is_some() || cached.estimated_bytes > self.local_max_bytes {
            return;
        }
        let bytes = cached.estimated_bytes;
        if self.limits.try_reserve_cache(bytes) {
            self.reserved_bytes = bytes;
            self.entry = Some(cached);
        }
    }
}

impl Drop for LocalCacheSlot {
    fn drop(&mut self) {
        self.clear();
    }
}

pub(super) fn non_websocket_error() -> Response {
    http::error(
        Protocol::Responses,
        StatusCode::BAD_REQUEST,
        "GET /v1/responses requires a WebSocket upgrade; use POST /v1/responses for HTTP JSON or SSE",
    )
}

pub(super) async fn responses_websocket(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    uri: Uri,
    upgrade: std::result::Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
) -> Response {
    responses_websocket_with_limits(
        state,
        &headers,
        uri.authority().map(axum::http::uri::Authority::as_str),
        upgrade,
        WEBSOCKET_LOCAL_MAX_BYTES,
        WebSocketTimeouts::default(),
    )
    .await
}

pub(super) async fn responses_websocket_with_limits(
    state: Arc<HttpState>,
    headers: &HeaderMap,
    uri_authority: Option<&str>,
    upgrade: std::result::Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
    local_max_bytes: usize,
    timeouts: WebSocketTimeouts,
) -> Response {
    // Reject cross-origin browser upgrades before completing the handshake
    // regardless of API key configuration.
    if check_browser_origin_headers(headers, uri_authority, &state.allowed_origins).is_err() {
        return http::error(
            Protocol::Responses,
            StatusCode::FORBIDDEN,
            "cross-origin WebSocket upgrade rejected; configure --allow-origin",
        );
    }
    let Ok(ws) = upgrade else {
        return non_websocket_error();
    };
    let cache_write_policy = http::parse_cache_control_write_policy(headers);
    if let Err(failure) = state.text_runtime() {
        let (status, body) = http::failure_body(&state, Protocol::Responses, failure);
        return (status, axum::Json(body)).into_response();
    }
    if !state.runtime.healthy() {
        return http::error(
            Protocol::Responses,
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable",
        );
    }
    let Ok(ws_permit) = state.websockets.try_acquire() else {
        return http::error(
            Protocol::Responses,
            StatusCode::TOO_MANY_REQUESTS,
            "maximum concurrent WebSocket connections reached",
        );
    };
    let limit = state.max_body_bytes;
    ws.max_message_size(limit)
        .max_frame_size(limit)
        .on_upgrade(move |socket| {
            serve_socket(state, socket, ws_permit, local_max_bytes, timeouts, cache_write_policy)
        })
}

fn ws_error_event(status: StatusCode, mut body: Value) -> Value {
    let error = body
        .as_object_mut()
        .and_then(|map| map.remove("error"))
        .unwrap_or(body);
    json!({
        "type": "error",
        "status": status.as_u16(),
        "error": error,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WsEventType {
    Create,
    Cancel,
    Other,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct WsEnvelope {
    event_type: Option<WsEventType>,
    stream_false: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParsedWsFrame {
    Object(WsEnvelope),
    NonObject,
}

enum EnvelopeKey {
    Type,
    Stream,
    Other,
}

impl<'de> Deserialize<'de> for EnvelopeKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KeyVisitor;
        impl Visitor<'_> for KeyVisitor {
            type Value = EnvelopeKey;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object key")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
                Ok(match value {
                    "type" => EnvelopeKey::Type,
                    "stream" => EnvelopeKey::Stream,
                    _ => EnvelopeKey::Other,
                })
            }
        }
        deserializer.deserialize_str(KeyVisitor)
    }
}

trait StrictJsonTarget: Sized {
    fn expecting() -> &'static str {
        "any valid JSON value"
    }

    fn fallback() -> Self;

    fn from_bool(_: bool) -> Self {
        Self::fallback()
    }

    fn from_str(_: &str) -> Self {
        Self::fallback()
    }

    fn from_map<'de, A: MapAccess<'de>>(mut map: A) -> Result<Self, A::Error> {
        while map.next_entry::<StrictSkip, StrictSkip>()?.is_some() {}
        Ok(Self::fallback())
    }
}

struct StrictVisitor<T>(PhantomData<T>);

impl<'de, T: StrictJsonTarget> Visitor<'de> for StrictVisitor<T> {
    type Value = T;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(T::expecting())
    }

    fn visit_bool<E: de::Error>(self, value: bool) -> Result<Self::Value, E> {
        Ok(T::from_bool(value))
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(T::fallback())
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(T::fallback())
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(T::fallback())
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(T::from_str(value))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(T::fallback())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<StrictSkip>()?.is_some() {}
        Ok(T::fallback())
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        T::from_map(map)
    }
}

struct StrictSkip;

impl StrictJsonTarget for StrictSkip {
    fn fallback() -> Self {
        Self
    }
}

impl<'de> Deserialize<'de> for StrictSkip {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(StrictVisitor::<Self>(PhantomData))
    }
}

struct OptionalEventType(Option<WsEventType>);

impl StrictJsonTarget for OptionalEventType {
    fn fallback() -> Self {
        Self(None)
    }

    fn from_str(value: &str) -> Self {
        Self(Some(match value {
            "response.create" => WsEventType::Create,
            "response.cancel" => WsEventType::Cancel,
            _ => WsEventType::Other,
        }))
    }
}

impl<'de> Deserialize<'de> for OptionalEventType {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(StrictVisitor::<Self>(PhantomData))
    }
}

struct IsBoolFalse(bool);

impl StrictJsonTarget for IsBoolFalse {
    fn fallback() -> Self {
        Self(false)
    }

    fn from_bool(value: bool) -> Self {
        Self(!value)
    }
}

impl<'de> Deserialize<'de> for IsBoolFalse {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(StrictVisitor::<Self>(PhantomData))
    }
}

impl StrictJsonTarget for ParsedWsFrame {
    fn expecting() -> &'static str {
        "a JSON WebSocket frame"
    }

    fn fallback() -> Self {
        Self::NonObject
    }

    fn from_map<'de, A: MapAccess<'de>>(mut map: A) -> Result<Self, A::Error> {
        let mut envelope = WsEnvelope::default();
        while let Some(key) = map.next_key::<EnvelopeKey>()? {
            match key {
                EnvelopeKey::Type => {
                    envelope.event_type = map.next_value::<OptionalEventType>()?.0;
                }
                EnvelopeKey::Stream => {
                    envelope.stream_false = map.next_value::<IsBoolFalse>()?.0;
                }
                EnvelopeKey::Other => {
                    let _: StrictSkip = map.next_value()?;
                }
            }
        }
        Ok(Self::Object(envelope))
    }
}

impl<'de> Deserialize<'de> for ParsedWsFrame {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(StrictVisitor::<Self>(PhantomData))
    }
}

fn is_cancel_frame(text: &str) -> bool {
    matches!(
        serde_json::from_str::<ParsedWsFrame>(text),
        Ok(ParsedWsFrame::Object(WsEnvelope {
            event_type: Some(WsEventType::Cancel),
            ..
        }))
    )
}

async fn wait_shutdown(shutdown: &mut watch::Receiver<bool>) {
    if *shutdown.borrow() {
        return;
    }
    while shutdown.changed().await.is_ok() {
        if *shutdown.borrow() {
            return;
        }
    }
}

/// Forwarding waker that records when the underlying `watch` notifier wakes
/// the connection task so `ShutdownSignal` only re-polls the inner waiter after
/// an actual notification or waker change.
struct ShutdownWaker {
    notified: AtomicBool,
    downstream: std::task::Waker,
}

impl std::task::Wake for ShutdownWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.notified.store(true, Ordering::Release);
        self.downstream.wake_by_ref();
    }
}

/// Connection-scoped shutdown future whose unchanged re-polls stay lock-free.
///
/// Re-polling `tokio::sync::watch::Receiver::changed` acquires the underlying
/// `Notify` waiters mutex even when already registered on the same task waker.
/// `ShutdownSignal` registers through a `ShutdownWaker` proxy and skips inner
/// polls while the downstream task waker is unchanged and no notification has
/// invalidated the registration.
struct ShutdownSignal {
    state: Option<(Arc<ShutdownWaker>, std::task::Waker)>,
    waiter: std::pin::Pin<Box<dyn Future<Output = ()> + Send>>,
}

impl ShutdownSignal {
    fn new(shutdown: watch::Receiver<bool>) -> Self {
        Self {
            state: None,
            // Run `wait_shutdown` unconstrained so Tokio cooperative budget
            // exhaustion cannot return `Pending` before registering the waker.
            waiter: Box::pin(tokio::task::unconstrained(async move {
                let mut shutdown = shutdown;
                wait_shutdown(&mut shutdown).await;
            })),
        }
    }
}

impl Future for ShutdownSignal {
    type Output = ();

    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<()> {
        let this = self.get_mut();
        if let Some((waker_state, _)) = this.state.as_ref()
            && waker_state.downstream.will_wake(cx.waker())
            && !waker_state.notified.load(Ordering::Acquire)
        {
            return std::task::Poll::Pending;
        }
        // Clear `notified` BEFORE polling `waiter` so any concurrent wake (including
        // a delayed `notify_waiters` from an earlier `false` update) sets
        // `notified = true` and forces re-registration on the next poll.
        let needs_new = this
            .state
            .as_ref()
            .is_none_or(|(ws, _)| !ws.downstream.will_wake(cx.waker()));
        if needs_new {
            let waker_state = Arc::new(ShutdownWaker {
                notified: AtomicBool::new(false),
                downstream: cx.waker().clone(),
            });
            let proxy = std::task::Waker::from(waker_state.clone());
            this.state = Some((waker_state, proxy));
        } else if let Some((waker_state, _)) = this.state.as_ref() {
            waker_state.notified.store(false, Ordering::Release);
        }
        let (_, proxy) = this.state.as_ref().expect("initialized");
        let mut proxy_cx = std::task::Context::from_waker(proxy);
        this.waiter.as_mut().poll(&mut proxy_cx)
    }
}

async fn send_message(
    socket: &mut WebSocket,
    message: Message,
    send_in_progress: &mut bool,
) -> bool {
    *send_in_progress = true;
    let ok = socket.send(message).await.is_ok();
    *send_in_progress = false;
    ok
}

async fn send_ws_error(
    socket: &mut WebSocket,
    status: StatusCode,
    body: Value,
    send_in_progress: &mut bool,
) -> bool {
    let text = ws_error_event(status, body).to_string();
    send_message(socket, Message::Text(text.into()), send_in_progress).await
}

async fn drain_delivery_complete<S>(
    delivery: &mut S,
    socket: &mut WebSocket,
    drain_timeout: Duration,
    send_in_progress: &mut bool,
) -> bool
where
    S: futures_util::Stream<Item = http::Delivery> + Unpin,
{
    let drain_deadline = tokio::time::Instant::now() + drain_timeout;
    loop {
        tokio::select! {
            biased;
            _ = tokio::time::sleep_until(drain_deadline) => {
                close_socket_tracked(socket, send_in_progress).await;
                return false;
            }
            next = delivery.next() => {
                if matches!(next, Some(http::Delivery::Complete(_)) | None) {
                    return true;
                }
            }
        }
    }
}

async fn close_socket(socket: &mut WebSocket) {
    let _ = tokio::time::timeout(Duration::from_secs(1), socket.send(Message::Close(None))).await;
}

async fn close_socket_tracked(socket: &mut WebSocket, send_in_progress: &mut bool) {
    *send_in_progress = true;
    close_socket(socket).await;
    *send_in_progress = false;
}

async fn flush_close_reply(socket: &mut WebSocket, send_in_progress: &mut bool) {
    *send_in_progress = true;
    let _ = tokio::time::timeout(Duration::from_secs(1), socket.flush()).await;
    *send_in_progress = false;
}

enum ConnectedWait<T> {
    Ready(T),
    Disconnected,
}

async fn await_while_connected<F, T>(
    future: F,
    socket: &mut WebSocket,
    cancel_requested: &mut bool,
    send_in_progress: &mut bool,
) -> ConnectedWait<T>
where
    F: Future<Output = T>,
{
    tokio::pin!(future);
    loop {
        tokio::select! {
            biased;
            output = &mut future => return ConnectedWait::Ready(output),
            incoming = socket.recv() => {
                match incoming {
                    None | Some(Err(_)) => return ConnectedWait::Disconnected,
                    Some(Ok(Message::Close(_))) => {
                        flush_close_reply(socket, send_in_progress).await;
                        return ConnectedWait::Disconnected;
                    }
                    Some(Ok(Message::Ping(payload))) => {
                        if !send_message(socket, Message::Pong(payload), send_in_progress).await {
                            return ConnectedWait::Disconnected;
                        }
                    }
                    Some(Ok(Message::Pong(_))) => {}
                    Some(Ok(Message::Binary(_))) => {
                        if !send_ws_error(
                            socket,
                            StatusCode::BAD_REQUEST,
                            Protocol::Responses.error(
                                StatusCode::BAD_REQUEST,
                                "WebSocket frames must be UTF-8 JSON text",
                            ),
                            send_in_progress,
                        )
                        .await
                        {
                            return ConnectedWait::Disconnected;
                        }
                    }
                    Some(Ok(Message::Text(mid_text))) => {
                        if is_cancel_frame(mid_text.as_str()) {
                            *cancel_requested = true;
                            continue;
                        }
                        if !send_ws_error(
                            socket,
                            StatusCode::BAD_REQUEST,
                            Protocol::Responses.error(
                                StatusCode::BAD_REQUEST,
                                "a response is already in progress on this WebSocket connection",
                            ),
                            send_in_progress,
                        )
                        .await
                        {
                            return ConnectedWait::Disconnected;
                        }
                    }
                }
            }
        }
    }
}

async fn serve_socket(
    state: Arc<HttpState>,
    mut socket: WebSocket,
    _ws_permit: OwnedSemaphorePermit,
    local_max_bytes: usize,
    timeouts: WebSocketTimeouts,
    cache_write_policy: crate::cache::PrefixCacheWritePolicy,
) {
    // Keep a single connection-scoped shutdown future so active turns and blocked
    // writes cancel immediately while unchanged re-polls stay lock- and timer-free.
    let mut stopping = ShutdownSignal::new(state.shutdown_tx.subscribe());
    let mut local_cache = LocalCacheSlot::new(state.websockets.clone(), local_max_bytes);
    let mut awaiting_pong = false;
    let mut deadline = tokio::time::Instant::now() + timeouts.idle_timeout;
    loop {
        let next = tokio::select! {
            biased;
            _ = &mut stopping => {
                close_socket(&mut socket).await;
                break;
            }
            message = socket.recv() => message,
            _ = tokio::time::sleep_until(deadline) => {
                if !awaiting_pong {
                    let sent = tokio::select! {
                        biased;
                        _ = &mut stopping => false,
                        result = tokio::time::timeout(
                            timeouts.ping_timeout,
                            socket.send(Message::Ping(axum::body::Bytes::new())),
                        ) => matches!(result, Ok(Ok(()))),
                    };
                    if !sent {
                        break;
                    }
                    awaiting_pong = true;
                    deadline = tokio::time::Instant::now() + timeouts.ping_timeout;
                    continue;
                }
                close_socket(&mut socket).await;
                break;
            }
        };
        let Some(Ok(message)) = next else {
            break;
        };
        awaiting_pong = false;
        deadline = tokio::time::Instant::now() + timeouts.idle_timeout;
        match message {
            Message::Text(text) => {
                let mut send_in_progress = false;
                let keep = {
                    let frame = handle_text_frame(
                        &state,
                        &mut socket,
                        &mut local_cache,
                        cache_write_policy,
                        text.into(),
                        &mut send_in_progress,
                    );
                    tokio::select! {
                        biased;
                        _ = &mut stopping => None,
                        keep = frame => Some(keep),
                    }
                };
                match keep {
                    Some(true) => {}
                    Some(false) => break,
                    None => {
                        if !send_in_progress {
                            close_socket(&mut socket).await;
                        }
                        break;
                    }
                }
                awaiting_pong = false;
                deadline = tokio::time::Instant::now() + timeouts.idle_timeout;
            }
            Message::Binary(_) => {
                let mut send_in_progress = false;
                let sent = tokio::select! {
                    biased;
                    _ = &mut stopping => false,
                    ok = send_ws_error(
                        &mut socket,
                        StatusCode::BAD_REQUEST,
                        Protocol::Responses.error(
                            StatusCode::BAD_REQUEST,
                            "WebSocket frames must be UTF-8 JSON text",
                        ),
                        &mut send_in_progress,
                    ) => ok,
                };
                if !sent {
                    break;
                }
            }
            Message::Ping(payload) => {
                let mut send_in_progress = false;
                let sent = tokio::select! {
                    biased;
                    _ = &mut stopping => false,
                    ok = send_message(
                        &mut socket,
                        Message::Pong(payload),
                        &mut send_in_progress,
                    ) => ok,
                };
                if !sent {
                    break;
                }
            }
            Message::Pong(_) => {}
            Message::Close(_) => {
                let mut send_in_progress = false;
                flush_close_reply(&mut socket, &mut send_in_progress).await;
                break;
            }
        }
    }
}

async fn handle_text_frame(
    state: &Arc<HttpState>,
    socket: &mut WebSocket,
    local_cache: &mut LocalCacheSlot,
    cache_write_policy: crate::cache::PrefixCacheWritePolicy,
    raw_bytes: axum::body::Bytes,
    send_in_progress: &mut bool,
) -> bool {
    let envelope = match serde_json::from_slice::<ParsedWsFrame>(&raw_bytes) {
        Ok(ParsedWsFrame::Object(envelope)) => envelope,
        Ok(ParsedWsFrame::NonObject) => {
            return send_ws_error(
                socket,
                StatusCode::BAD_REQUEST,
                Protocol::Responses.error(
                    StatusCode::BAD_REQUEST,
                    "WebSocket event must be a JSON object",
                ),
                send_in_progress,
            )
            .await;
        }
        Err(error) => {
            return send_ws_error(
                socket,
                StatusCode::BAD_REQUEST,
                Protocol::Responses.error(
                    StatusCode::BAD_REQUEST,
                    format!("invalid JSON WebSocket frame: {error}"),
                ),
                send_in_progress,
            )
            .await;
        }
    };
    match envelope.event_type {
        Some(WsEventType::Create) => {}
        Some(WsEventType::Cancel) => {
            return send_ws_error(
                socket,
                StatusCode::BAD_REQUEST,
                Protocol::Responses.error(
                    StatusCode::BAD_REQUEST,
                    "no response is currently in progress",
                ),
                send_in_progress,
            )
            .await;
        }
        Some(WsEventType::Other) | None => {
            return send_ws_error(
                socket,
                StatusCode::BAD_REQUEST,
                Protocol::Responses.error(
                    StatusCode::BAD_REQUEST,
                    "unsupported WebSocket event type; expected response.create",
                ),
                send_in_progress,
            )
            .await;
        }
    }
    if envelope.stream_false {
        return send_ws_error(
            socket,
            StatusCode::BAD_REQUEST,
            Protocol::Responses.error(
                StatusCode::BAD_REQUEST,
                "stream=false is not supported over WebSocket; WebSocket responses always stream events",
            ),
            send_in_progress,
        )
        .await;
    }
    let mut cancel_requested = false;
    let ingress = match await_while_connected(
        admit_generation_with_wake(state),
        socket,
        &mut cancel_requested,
        send_in_progress,
    )
    .await
    {
        ConnectedWait::Ready(Ok(permit)) => permit,
        ConnectedWait::Ready(Err((status, message))) => {
            return send_ws_error(
                socket,
                status,
                Protocol::Responses.error(status, message),
                send_in_progress,
            )
            .await;
        }
        ConnectedWait::Disconnected => return false,
    };
    struct TouchActivityOnDrop<'a>(&'a HttpState);
    impl Drop for TouchActivityOnDrop<'_> {
        fn drop(&mut self) {
            self.0.touch_activity();
        }
    }
    let _activity_guard = TouchActivityOnDrop(state);
    state.runtime.metrics().http_requests[Protocol::Responses.request_metric(false)]
        .fetch_add(1, Ordering::Relaxed);
    let admitted_at = Instant::now();
    let mut first_response = state
        .first_response
        .observe(admitted_at, state.runtime.metrics_handle());
    let ingress_ns = super::observation::monotonic_ns();
    let started = match await_while_connected(
        http::start_generation(
            state.clone(),
            Protocol::Responses,
            http::StartMode::WebSocket,
            http::GenerationIngress {
                bytes: raw_bytes,
                encoding: "identity".into(),
                cache_write_policy,
                ingress,
                ws_local_cache: local_cache.get(),
                admitted_at,
                ingress_ns,
            },
        ),
        socket,
        &mut cancel_requested,
        send_in_progress,
    )
    .await
    {
        ConnectedWait::Ready(http::StartGenerationResult::Started(started)) => started,
        ConnectedWait::Ready(http::StartGenerationResult::Error { status, body, .. }) => {
            return send_ws_error(socket, status, body, send_in_progress).await;
        }
        ConnectedWait::Ready(http::StartGenerationResult::Count(_)) => unreachable!(),
        ConnectedWait::Disconnected => return false,
    };
    let http::StartedGeneration {
        id, mut delivery, ..
    } = started;
    if cancel_requested {
        drop(delivery);
        let cancelled = json!({
            "type": "response.cancelled",
            "sequence_number": 0u64,
            "response": {
                "id": id,
                "object": "response",
                "status": "cancelled",
            }
        });
        return send_message(
            socket,
            Message::Text(cancelled.to_string().into()),
            send_in_progress,
        )
        .await;
    }
    // Stage connection-local cache updates until the terminal completion frame
    // has been written to the socket so mid-finish cancellation cannot publish
    // a cancelled response and the loop exits before polling socket.recv() again.
    let mut pending_cache: Option<Arc<CachedResponse>> = None;
    let mut next_sequence: u64 = 0;
    loop {
        tokio::select! {
            event = delivery.next() => {
                match event {
                    Some(http::Delivery::Cached(cached)) => {
                        pending_cache = Some(cached);
                    }
                    Some(http::Delivery::Frame(frame)) => {
                        if super::latency::stream_text(&frame.data) {
                            first_response.output();
                        }
                        if let Some(seq) = frame.data.get("sequence_number").and_then(Value::as_u64) {
                            next_sequence = seq.saturating_add(1);
                        }
                        let terminal = matches!(
                            frame.data.get("type").and_then(Value::as_str),
                            Some("response.completed" | "response.incomplete")
                        );
                        if terminal
                            && let Some(cached) = pending_cache.as_ref()
                            && cached.response.is_some()
                        {
                            state.responses.insert(cached.clone());
                        }
                        if !send_message(
                            socket,
                            Message::Text(frame.data.to_string().into()),
                            send_in_progress,
                        )
                        .await
                        {
                            drop(delivery);
                            return false;
                        }
                        if terminal {
                            if let Some(cached) = pending_cache.take() {
                                local_cache.replace(cached);
                            }
                            break;
                        }
                    }
                    Some(http::Delivery::Failed(error, frame)) => {
                        if state.log_to_stderr {
                            http::log_failure(&id, "websocket", &error);
                        }
                        drop(delivery);
                        return send_message(
                            socket,
                            Message::Text(frame.data.to_string().into()),
                            send_in_progress,
                        )
                        .await;
                    }
                    Some(http::Delivery::Complete(_)) | None => {
                        drop(delivery);
                        return send_ws_error(
                            socket,
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Protocol::Responses.error(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                "response stream ended before a terminal event",
                            ),
                            send_in_progress,
                        )
                        .await;
                    }
                }
            }
            incoming = socket.recv() => {
                match incoming {
                    None | Some(Err(_)) => {
                        return false;
                    }
                    Some(Ok(Message::Close(_))) => {
                        drop(delivery);
                        flush_close_reply(socket, send_in_progress).await;
                        return false;
                    }
                    Some(Ok(Message::Ping(payload))) => {
                        if !send_message(socket, Message::Pong(payload), send_in_progress).await {
                            drop(delivery);
                            return false;
                        }
                    }
                    Some(Ok(Message::Pong(_))) => {}
                    Some(Ok(Message::Binary(_))) => {
                        if !send_ws_error(
                            socket,
                            StatusCode::BAD_REQUEST,
                            Protocol::Responses.error(
                                StatusCode::BAD_REQUEST,
                                "WebSocket frames must be UTF-8 JSON text",
                            ),
                            send_in_progress,
                        )
                        .await
                        {
                            drop(delivery);
                            return false;
                        }
                    }
                    Some(Ok(Message::Text(mid_text))) => {
                        if is_cancel_frame(mid_text.as_str()) {
                            drop(delivery);
                            let cancelled = json!({
                                "type": "response.cancelled",
                                "sequence_number": next_sequence,
                                "response": {
                                    "id": id,
                                    "object": "response",
                                    "status": "cancelled",
                                }
                            });
                            return send_message(
                                socket,
                                Message::Text(cancelled.to_string().into()),
                                send_in_progress,
                            )
                            .await;
                        }
                        if !send_ws_error(
                            socket,
                            StatusCode::BAD_REQUEST,
                            Protocol::Responses.error(
                                StatusCode::BAD_REQUEST,
                                "a response is already in progress on this WebSocket connection",
                            ),
                            send_in_progress,
                        )
                        .await
                        {
                            drop(delivery);
                            return false;
                        }
                    }
                }
            }
        }
    }
    // Drain the trailing `Delivery::Complete` without polling `socket.recv()` so a
    // pipelined next `response.create` stays queued for `serve_socket`.
    let drained = drain_delivery_complete(
        &mut delivery,
        socket,
        WEBSOCKET_DRAIN_TIMEOUT,
        send_in_progress,
    )
    .await;
    drop(delivery);
    drained
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::listener::HttpListener;
    use axum::{Router, routing::get};
    use futures_util::stream;
    use tokio::sync::oneshot;
    use tokio_tungstenite::{client_async, connect_async, tungstenite::Message as ClientWsMessage};

    #[test]
    fn parsed_ws_frame_handles_envelopes_non_objects_duplicates_and_escapes() {
        assert_eq!(
            serde_json::from_slice::<ParsedWsFrame>(
                br#"{"type":"response.create","input":[{"role":"user","content":"hi"}],"extra":{"nested":[1,2,3]}}"#
            )
            .unwrap(),
            ParsedWsFrame::Object(WsEnvelope {
                event_type: Some(WsEventType::Create),
                stream_false: false,
            })
        );
        assert_eq!(
            serde_json::from_slice::<ParsedWsFrame>(
                br#"{"type":"response.create","stream":false}"#
            )
            .unwrap(),
            ParsedWsFrame::Object(WsEnvelope {
                event_type: Some(WsEventType::Create),
                stream_false: true,
            })
        );
        // Duplicate keys follow last-key-wins semantics matching serde_json::Map.
        assert_eq!(
            serde_json::from_slice::<ParsedWsFrame>(
                br#"{"type":"bad","stream":false,"type":"response.create","stream":true}"#
            )
            .unwrap(),
            ParsedWsFrame::Object(WsEnvelope {
                event_type: Some(WsEventType::Create),
                stream_false: false,
            })
        );
        assert_eq!(
            serde_json::from_slice::<ParsedWsFrame>(
                br#"{"type":"response.create","stream":true,"stream":false}"#
            )
            .unwrap(),
            ParsedWsFrame::Object(WsEnvelope {
                event_type: Some(WsEventType::Create),
                stream_false: true,
            })
        );
        // Escaped keys and values decode without DOM allocation.
        assert_eq!(
            serde_json::from_slice::<ParsedWsFrame>(
                br#"{"typ\u0065":"response.\u0063ancel","str\u0065am":"false"}"#
            )
            .unwrap(),
            ParsedWsFrame::Object(WsEnvelope {
                event_type: Some(WsEventType::Cancel),
                stream_false: false,
            })
        );
        // Non-string type and non-bool stream preserve Value::as_str / == Value::Bool(false) behavior.
        for payload in [
            br#"{"type":123,"stream":null}"#.as_slice(),
            br#"{"type":["response.create"],"stream":"false"}"#.as_slice(),
            br#"{"type":{"nested":true},"stream":0}"#.as_slice(),
            br#"{"type":null}"#.as_slice(),
        ] {
            assert_eq!(
                serde_json::from_slice::<ParsedWsFrame>(payload).unwrap(),
                ParsedWsFrame::Object(WsEnvelope {
                    event_type: None,
                    stream_false: false,
                })
            );
        }
        // Valid non-object JSON values map to NonObject rather than syntax errors.
        for payload in [
            b"[]".as_slice(),
            b"[1,{\"type\":\"response.create\"}]".as_slice(),
            b"42".as_slice(),
            b"\"response.create\"".as_slice(),
            b"true".as_slice(),
            b"null".as_slice(),
        ] {
            assert_eq!(
                serde_json::from_slice::<ParsedWsFrame>(payload).unwrap(),
                ParsedWsFrame::NonObject
            );
        }
        // Malformed JSON, lone surrogates, and out-of-range numbers still fail strictly.
        for bad in [
            b"{".as_slice(),
            b"[1,".as_slice(),
            br#"{"type":"response.cancel","extra":"\uD800"}"#.as_slice(),
            br#"{"type":"response.cancel","extra":1e999}"#.as_slice(),
            br#"["\uD800"]"#.as_slice(),
        ] {
            assert!(
                serde_json::from_slice::<ParsedWsFrame>(bad).is_err(),
                "expected strict parse error for {:?}",
                String::from_utf8_lossy(bad)
            );
        }

        assert!(is_cancel_frame(r#"{"type":"response.cancel"}"#));
        assert!(is_cancel_frame(r#"{"typ\u0065":"response.\u0063ancel"}"#));
        assert!(is_cancel_frame(
            r#"{"type":"response.create","type":"response.cancel"}"#
        ));
        assert!(!is_cancel_frame(
            r#"{"type":"response.cancel","type":"response.create"}"#
        ));
        assert!(!is_cancel_frame(
            r#"{"type":"response.cancel","extra":"\uD800"}"#
        ));
        assert!(!is_cancel_frame(r#"["response.cancel"]"#));
        assert!(!is_cancel_frame("{"));
    }

    #[tokio::test]
    async fn wait_shutdown_handles_pre_signaled_false_updates_and_drop() {
        let (tx, mut rx) = watch::channel(true);
        tokio::time::timeout(Duration::from_millis(50), wait_shutdown(&mut rx))
            .await
            .expect("pre-signaled shutdown must resolve immediately");
        tokio::time::timeout(
            Duration::from_millis(50),
            ShutdownSignal::new(tx.subscribe()),
        )
        .await
        .expect("ShutdownSignal must resolve immediately when pre-signaled");
        drop(tx);

        let (tx, mut rx) = watch::channel(false);
        let (waiter_ready_tx, waiter_ready_rx) = oneshot::channel::<()>();
        let waiter = tokio::spawn(async move {
            let mut stopping = std::pin::pin!(wait_shutdown(&mut rx));
            // Poll once to guarantee registration before the sender updates.
            tokio::select! {
                biased;
                _ = &mut stopping => panic!("initial false must not trigger wait_shutdown"),
                _ = std::future::ready(()) => {}
            }
            let _ = waiter_ready_tx.send(());
            stopping.await;
        });
        let (signal_ready_tx, signal_ready_rx) = oneshot::channel::<()>();
        let mut signal = ShutdownSignal::new(tx.subscribe());
        let signal_task = tokio::spawn(async move {
            // Re-poll across unrelated wakeups to establish registration and exercise
            // the unchanged fast path before the sender publishes updates.
            for _ in 0..8 {
                tokio::select! {
                    biased;
                    _ = &mut signal => panic!("initial false must not trigger ShutdownSignal"),
                    _ = tokio::task::yield_now() => {}
                }
            }
            let _ = signal_ready_tx.send(());
            signal.await;
        });
        waiter_ready_rx.await.unwrap();
        signal_ready_rx.await.unwrap();
        tx.send(false).unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(
            !waiter.is_finished(),
            "false watch update must not trigger shutdown"
        );
        assert!(
            !signal_task.is_finished(),
            "false watch update must not trigger ShutdownSignal"
        );
        tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_millis(200), waiter)
            .await
            .expect("true watch update must resolve wait_shutdown")
            .unwrap();
        tokio::time::timeout(Duration::from_millis(200), signal_task)
            .await
            .expect("true watch update must resolve ShutdownSignal")
            .unwrap();

        // Spurious/delayed wake on the forwarding waker without a watch version change
        // must invalidate the cached registration and rearm the inner waiter for later
        // `true` and dropped-sender transitions.
        for drop_sender in [false, true] {
            let (tx, rx) = watch::channel(false);
            let mut signal = ShutdownSignal::new(rx);
            let wakes = Arc::new(AtomicUsize::new(0));
            struct CountWaker(Arc<AtomicUsize>);
            impl std::task::Wake for CountWaker {
                fn wake(self: Arc<Self>) {
                    self.0.fetch_add(1, Ordering::Release);
                }
                fn wake_by_ref(self: &Arc<Self>) {
                    self.0.fetch_add(1, Ordering::Release);
                }
            }
            let waker = std::task::Waker::from(Arc::new(CountWaker(wakes.clone())));
            let mut cx = std::task::Context::from_waker(&waker);
            assert!(std::pin::Pin::new(&mut signal).poll(&mut cx).is_pending());
            let (proxy_state, proxy_waker) = signal.state.as_ref().unwrap().clone();
            // Simulate a delayed `notify_waiters()` firing without advancing the watch version.
            proxy_waker.wake_by_ref();
            assert!(proxy_state.notified.load(Ordering::Acquire));
            assert_eq!(wakes.load(Ordering::Acquire), 1);
            // Re-poll clears `notified` and keeps registration armed.
            assert!(std::pin::Pin::new(&mut signal).poll(&mut cx).is_pending());
            assert!(!proxy_state.notified.load(Ordering::Acquire));
            // Subsequent shutdown wakes the dormant task and resolves `ShutdownSignal`.
            if drop_sender {
                drop(tx);
            } else {
                tx.send(true).unwrap();
            }
            assert!(wakes.load(Ordering::Acquire) >= 2);
            assert!(std::pin::Pin::new(&mut signal).poll(&mut cx).is_ready());
        }

        let (tx, mut rx) = watch::channel(false);
        let waiter = tokio::spawn(async move {
            wait_shutdown(&mut rx).await;
        });
        let signal = ShutdownSignal::new(tx.subscribe());
        let signal_task = tokio::spawn(signal);
        tokio::time::sleep(Duration::from_millis(10)).await;
        drop(tx);
        tokio::time::timeout(Duration::from_millis(200), waiter)
            .await
            .expect("dropped watch sender must resolve wait_shutdown")
            .unwrap();
        tokio::time::timeout(Duration::from_millis(200), signal_task)
            .await
            .expect("dropped watch sender must resolve ShutdownSignal")
            .unwrap();
    }

    #[tokio::test]
    async fn send_message_is_bounded_by_listener_write_timeout_and_outer_shutdown() {
        // Case 1: Stalled outbound writes abort via listener TrackedStream write timeout.
        let (done_tx, done_rx) = oneshot::channel::<bool>();
        let done_tx = Arc::new(std::sync::Mutex::new(Some(done_tx)));
        let app = Router::new().route(
            "/ws",
            get({
                let done_tx = done_tx.clone();
                move |ws: WebSocketUpgrade| {
                    let done_tx = done_tx.clone();
                    async move {
                        ws.on_upgrade(move |mut socket| async move {
                            let payload = "x".repeat(64 * 1024);
                            let mut send_in_progress = false;
                            let mut timed_out = false;
                            for _ in 0..512 {
                                if !send_message(
                                    &mut socket,
                                    Message::Text(payload.clone().into()),
                                    &mut send_in_progress,
                                )
                                .await
                                {
                                    timed_out = true;
                                    break;
                                }
                            }
                            assert!(!send_in_progress);
                            if let Some(tx) = done_tx.lock().unwrap().take() {
                                let _ = tx.send(timed_out);
                            }
                        })
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let http_listener =
            HttpListener::new(listener).with_write_timeout(Duration::from_millis(80));
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(http_listener, app).await;
        });

        let sock = tokio::net::TcpSocket::new_v4().unwrap();
        let _ = sock.set_recv_buffer_size(4096);
        let tcp = sock.connect(addr).await.unwrap();
        let (_client_ws, _) = client_async(format!("ws://{addr}/ws"), tcp).await.unwrap();
        // Hold _client_ws open without reading so TCP backpressure stalls server writes
        // and TrackedStream's lazy write timeout aborts the stalled WebSocket send.
        let timed_out = tokio::time::timeout(Duration::from_secs(3), done_rx)
            .await
            .expect("stalled send_message must abort via listener TrackedStream write timeout")
            .unwrap();
        assert!(
            timed_out,
            "send_message must return false after TrackedStream write timeout"
        );
        server_task.abort();

        // Case 2: Outer ShutdownSignal cancels a blocked send_message immediately
        // (leaving send_in_progress == true so serve_socket drops without reusing the sink).
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (done_tx, done_rx) = oneshot::channel::<(&'static str, bool)>();
        let done_tx = Arc::new(std::sync::Mutex::new(Some(done_tx)));
        let writes_completed = Arc::new(AtomicUsize::new(0));
        let app = Router::new().route(
            "/ws",
            get({
                let done_tx = done_tx.clone();
                let shutdown_rx = shutdown_rx.clone();
                let writes_completed = writes_completed.clone();
                move |ws: WebSocketUpgrade| {
                    let done_tx = done_tx.clone();
                    let shutdown = shutdown_rx.clone();
                    let writes_completed = writes_completed.clone();
                    async move {
                        ws.on_upgrade(move |mut socket| async move {
                            let mut stopping = ShutdownSignal::new(shutdown);
                            let mut send_in_progress = false;
                            let payload = "y".repeat(64 * 1024);
                            let outcome = {
                                let writer = async {
                                    for _ in 0..512 {
                                        if !send_message(
                                            &mut socket,
                                            Message::Text(payload.clone().into()),
                                            &mut send_in_progress,
                                        )
                                        .await
                                        {
                                            return "write_error";
                                        }
                                        writes_completed.fetch_add(1, Ordering::Release);
                                    }
                                    "completed"
                                };
                                tokio::select! {
                                    biased;
                                    _ = &mut stopping => "shutdown",
                                    outcome = writer => outcome,
                                }
                            };
                            if let Some(tx) = done_tx.lock().unwrap().take() {
                                let _ = tx.send((outcome, send_in_progress));
                            }
                        })
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let http_listener = HttpListener::new(listener).with_write_timeout(Duration::from_secs(30));
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(http_listener, app).await;
        });

        let sock = tokio::net::TcpSocket::new_v4().unwrap();
        let _ = sock.set_recv_buffer_size(4096);
        let tcp = sock.connect(addr).await.unwrap();
        let (_client_ws, _) = client_async(format!("ws://{addr}/ws"), tcp).await.unwrap();
        // Wait until TCP backpressure stalls writes (no forward progress across 30 ms).
        let stall_deadline = Instant::now() + Duration::from_secs(2);
        let mut last_count = writes_completed.load(Ordering::Acquire);
        let mut stalled = false;
        while Instant::now() < stall_deadline {
            tokio::time::sleep(Duration::from_millis(30)).await;
            let current = writes_completed.load(Ordering::Acquire);
            if current > 0 && current == last_count {
                stalled = true;
                break;
            }
            last_count = current;
        }
        assert!(
            stalled,
            "TCP backpressure must stall server writes before signaling shutdown"
        );
        let _ = shutdown_tx.send(true);
        let (outcome, send_in_progress) = tokio::time::timeout(Duration::from_secs(2), done_rx)
            .await
            .expect("outer ShutdownSignal must cancel blocked send_message immediately")
            .unwrap();
        assert_eq!(outcome, "shutdown");
        assert!(
            send_in_progress,
            "cancelled blocked send_message must leave send_in_progress set"
        );
        server_task.abort();
    }

    #[tokio::test]
    async fn await_while_connected_handles_ping_errors_cancel_close_and_shutdown() {
        // Case 1: Answers Ping, rejects concurrent Text/Binary, records response.cancel, and flushes Close reply.
        let (outcome_tx, outcome_rx) = oneshot::channel::<(&'static str, bool)>();
        let outcome_tx = Arc::new(std::sync::Mutex::new(Some(outcome_tx)));
        let app = Router::new().route(
            "/ws",
            get({
                let outcome_tx = outcome_tx.clone();
                move |ws: WebSocketUpgrade| {
                    let outcome_tx = outcome_tx.clone();
                    async move {
                        ws.on_upgrade(move |mut socket| async move {
                            let mut cancel_requested = false;
                            let mut send_in_progress = false;
                            let label = match await_while_connected(
                                std::future::pending::<()>(),
                                &mut socket,
                                &mut cancel_requested,
                                &mut send_in_progress,
                            )
                            .await
                            {
                                ConnectedWait::Ready(()) => "ready",
                                ConnectedWait::Disconnected => "disconnected",
                            };
                            assert!(!send_in_progress);
                            if let Some(tx) = outcome_tx.lock().unwrap().take() {
                                let _ = tx.send((label, cancel_requested));
                            }
                        })
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (mut ws, _) = connect_async(format!("ws://{addr}/ws")).await.unwrap();
        ws.send(ClientWsMessage::Ping(b"hb".to_vec().into()))
            .await
            .unwrap();
        let pong = tokio::time::timeout(Duration::from_secs(2), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(pong, ClientWsMessage::Pong(b"hb".to_vec().into()));

        ws.send(ClientWsMessage::Binary(b"\x00\x01".to_vec().into()))
            .await
            .unwrap();
        let bin_err = match tokio::time::timeout(Duration::from_secs(2), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
        {
            ClientWsMessage::Text(t) => serde_json::from_str::<Value>(t.as_str()).unwrap(),
            other => panic!("expected binary error text frame, got {other:?}"),
        };
        assert_eq!(bin_err["status"], 400);
        assert!(
            bin_err["error"]["message"]
                .as_str()
                .unwrap()
                .contains("UTF-8 JSON text")
        );

        ws.send(ClientWsMessage::Text(
            r#"{"type":"response.create"}"#.into(),
        ))
        .await
        .unwrap();
        let err1 = match tokio::time::timeout(Duration::from_secs(2), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
        {
            ClientWsMessage::Text(t) => serde_json::from_str::<Value>(t.as_str()).unwrap(),
            other => panic!("expected error text frame, got {other:?}"),
        };
        assert_eq!(err1["status"], 400);
        assert!(
            err1["error"]["message"]
                .as_str()
                .unwrap()
                .contains("already in progress")
        );

        // Early response.cancel is recorded (not rejected with 400) so generation cancels cleanly on start.
        ws.send(ClientWsMessage::Text(
            r#"{"type":"response.cancel"}"#.into(),
        ))
        .await
        .unwrap();
        ws.send(ClientWsMessage::Ping(b"after-cancel".to_vec().into()))
            .await
            .unwrap();
        let pong2 = tokio::time::timeout(Duration::from_secs(2), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(
            pong2,
            ClientWsMessage::Pong(b"after-cancel".to_vec().into())
        );

        // RFC 6455 clean close handshake: server flushes Close reply before dropping socket.
        ws.send(ClientWsMessage::Close(None)).await.unwrap();
        let close_reply = tokio::time::timeout(Duration::from_secs(2), ws.next())
            .await
            .expect("server must flush Close reply")
            .expect("expected Close frame before EOF")
            .unwrap();
        assert!(matches!(close_reply, ClientWsMessage::Close(_)));
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), outcome_rx)
                .await
                .unwrap()
                .unwrap(),
            ("disconnected", true)
        );
        server_task.abort();

        // Case 2: Outer wait_shutdown interrupts pending await_while_connected immediately
        // and sends a Close frame on both send(true) and dropped sender.
        for drop_sender in [false, true] {
            let (outcome_tx, outcome_rx) = oneshot::channel::<(&'static str, bool)>();
            let outcome_tx = Arc::new(std::sync::Mutex::new(Some(outcome_tx)));
            let (shutdown_tx, shutdown_rx) = watch::channel(false);
            let app = Router::new().route(
                "/ws",
                get({
                    let outcome_tx = outcome_tx.clone();
                    let shutdown_rx = shutdown_rx.clone();
                    move |ws: WebSocketUpgrade| {
                        let outcome_tx = outcome_tx.clone();
                        let shutdown = shutdown_rx.clone();
                        async move {
                            ws.on_upgrade(move |mut socket| async move {
                                let mut stopping = ShutdownSignal::new(shutdown);
                                let mut cancel_requested = false;
                                let mut send_in_progress = false;
                                let label = {
                                    let wait = await_while_connected(
                                        std::future::pending::<()>(),
                                        &mut socket,
                                        &mut cancel_requested,
                                        &mut send_in_progress,
                                    );
                                    tokio::select! {
                                        biased;
                                        _ = &mut stopping => "shutdown",
                                        res = wait => match res {
                                            ConnectedWait::Ready(()) => "ready",
                                            ConnectedWait::Disconnected => "disconnected",
                                        },
                                    }
                                };
                                if label == "shutdown" && !send_in_progress {
                                    close_socket(&mut socket).await;
                                }
                                if let Some(tx) = outcome_tx.lock().unwrap().take() {
                                    let _ = tx.send((label, send_in_progress));
                                }
                            })
                        }
                    }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let server_task = tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });

            let (mut ws, _) = connect_async(format!("ws://{addr}/ws")).await.unwrap();
            if drop_sender {
                drop(shutdown_tx);
            } else {
                let _ = shutdown_tx.send(true);
            }
            let close_msg = tokio::time::timeout(Duration::from_secs(2), ws.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert!(matches!(close_msg, ClientWsMessage::Close(_)));
            assert_eq!(
                tokio::time::timeout(Duration::from_secs(2), outcome_rx)
                    .await
                    .unwrap()
                    .unwrap(),
                ("shutdown", false)
            );
            server_task.abort();
        }
    }

    #[tokio::test]
    async fn drain_delivery_complete_bounds_stalled_stream_and_preserves_pipelined_frame() {
        // Case 1: Normal Complete drains cleanly WITHOUT consuming a pipelined next frame.
        let (draining_tx, draining_rx) = oneshot::channel::<()>();
        let draining_tx = Arc::new(std::sync::Mutex::new(Some(draining_tx)));
        let (release_tx, release_rx) = oneshot::channel::<()>();
        let release_rx = Arc::new(std::sync::Mutex::new(Some(release_rx)));
        let (result_tx, result_rx) = oneshot::channel::<(bool, Option<String>)>();
        let result_tx = Arc::new(std::sync::Mutex::new(Some(result_tx)));
        let app = Router::new().route(
            "/ws",
            get({
                let draining_tx = draining_tx.clone();
                let release_rx = release_rx.clone();
                let result_tx = result_tx.clone();
                move |ws: WebSocketUpgrade| {
                    let draining_tx = draining_tx.clone();
                    let release_rx = release_rx.clone();
                    let result_tx = result_tx.clone();
                    async move {
                        ws.on_upgrade(move |mut socket| async move {
                            let release_rx = release_rx.lock().unwrap().take().unwrap();
                            let mut delivery = Box::pin(async_stream::stream! {
                                if let Some(tx) = draining_tx.lock().unwrap().take() {
                                    let _ = tx.send(());
                                }
                                let _ = release_rx.await;
                                yield http::Delivery::Complete(json!({}));
                            });
                            let mut send_in_progress = false;
                            let drained = drain_delivery_complete(
                                &mut delivery,
                                &mut socket,
                                Duration::from_secs(2),
                                &mut send_in_progress,
                            )
                            .await;
                            assert!(!send_in_progress);
                            let next_text = match socket.recv().await {
                                Some(Ok(Message::Text(t))) => Some(t.to_string()),
                                _ => None,
                            };
                            if let Some(tx) = result_tx.lock().unwrap().take() {
                                let _ = tx.send((drained, next_text));
                            }
                        })
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (mut ws, _) = connect_async(format!("ws://{addr}/ws")).await.unwrap();
        tokio::time::timeout(Duration::from_secs(2), draining_rx)
            .await
            .unwrap()
            .unwrap();
        ws.send(ClientWsMessage::Text("pipelined-next-turn".into()))
            .await
            .unwrap();
        // Give the loopback TCP packet a moment to land in the server's recv queue before releasing Complete.
        tokio::time::sleep(Duration::from_millis(20)).await;
        let _ = release_tx.send(());
        let (drained, next_text) = tokio::time::timeout(Duration::from_secs(2), result_rx)
            .await
            .unwrap()
            .unwrap();
        assert!(drained);
        assert_eq!(next_text.as_deref(), Some("pipelined-next-turn"));
        server_task.abort();

        // Case 2: Stalled post-terminal delivery stream hits drain_timeout and sends a Close frame.
        let (result_tx, result_rx) = oneshot::channel::<bool>();
        let result_tx = Arc::new(std::sync::Mutex::new(Some(result_tx)));
        let app = Router::new().route(
            "/ws",
            get({
                let result_tx = result_tx.clone();
                move |ws: WebSocketUpgrade| {
                    let result_tx = result_tx.clone();
                    async move {
                        ws.on_upgrade(move |mut socket| async move {
                            let mut delivery = stream::pending::<http::Delivery>();
                            let mut send_in_progress = false;
                            let drained = drain_delivery_complete(
                                &mut delivery,
                                &mut socket,
                                Duration::from_millis(80),
                                &mut send_in_progress,
                            )
                            .await;
                            assert!(!send_in_progress);
                            if let Some(tx) = result_tx.lock().unwrap().take() {
                                let _ = tx.send(drained);
                            }
                        })
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (mut ws, _) = connect_async(format!("ws://{addr}/ws")).await.unwrap();
        let drained = tokio::time::timeout(Duration::from_secs(2), result_rx)
            .await
            .expect("stalled drain_delivery_complete must bound wait")
            .unwrap();
        assert!(!drained);
        let close_msg = tokio::time::timeout(Duration::from_secs(2), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(matches!(close_msg, ClientWsMessage::Close(_)));
        server_task.abort();
    }
}
