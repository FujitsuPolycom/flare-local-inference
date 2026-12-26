/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Striped HTTP/2 and HTTP/1.1 client for Hub metadata and core content transfers.
//!
//! TLS connections negotiate `h2` first via ALPN and fall back to `http/1.1` when
//! the peer does not offer HTTP/2. Redirects are never followed automatically so
//! the caller controls hop bounds and same-origin credential isolation.

use std::{
    future::Future,
    io,
    pin::Pin,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
    task::{Context, Poll},
    time::Duration,
};

use bytes::{Buf, Bytes};
use http::{HeaderMap, Request, Uri, Version};
use http_body_util::{BodyExt, Empty};
use hyper::body::Incoming;
use hyper_util::{
    client::legacy::{
        Client,
        connect::{Connected, Connection, HttpConnector},
    },
    rt::{TokioExecutor, TokioIo, TokioTimer},
};
use rustls::{ClientConfig, RootCertStore};
use rustls_pki_types::ServerName;
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;
use tower_service::Service;

/// Bound pool allocation and prevent capacity overflow for stripe counts such as `usize::MAX`.
const MAX_STRIPES: usize = 64;

/// Maximum poll interval while waiting for the next body frame so cancellation
/// aborts stalled streams promptly without weakening the total body deadline.
const READ_POLL_QUANTUM: Duration = Duration::from_millis(200);

type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Transport error returned by `HttpClient`. Never embeds raw request URLs so
/// presigned query parameters or credentials cannot leak into logs or messages.
#[derive(Debug)]
pub enum HttpError {
    InvalidUri,
    InvalidHeader(String),
    Timeout(String),
    Transport(String),
}

impl std::fmt::Display for HttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidUri => write!(f, "invalid request URL"),
            Self::InvalidHeader(msg) => write!(f, "invalid request header: {msg}"),
            Self::Timeout(msg) => write!(f, "{msg}"),
            Self::Transport(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for HttpError {}

impl HttpError {
    pub fn is_retryable(&self) -> bool {
        matches!(self, Self::Timeout(_) | Self::Transport(_))
    }
}

/// Connector supporting plaintext `http` (HTTP/1.1) and TLS `https` with ALPN
/// `["h2", "http/1.1"]`.
#[derive(Clone)]
struct HttpsConnector {
    http: HttpConnector,
    tls: TlsConnector,
    handshake_timeout: Duration,
}

fn shared_runtime() -> &'static Arc<tokio::runtime::Runtime> {
    static RUNTIME: OnceLock<Arc<tokio::runtime::Runtime>> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(8)
                .enable_io()
                .enable_time()
                .thread_name("flare-http")
                .build()
                .expect("HTTP client runtime initialization failed"),
        )
    })
}

fn shared_tls_config() -> &'static Arc<ClientConfig> {
    static TLS: OnceLock<Arc<ClientConfig>> = OnceLock::new();
    TLS.get_or_init(|| {
        let mut roots = RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        let mut tls_config =
            ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
                .with_safe_default_protocol_versions()
                .expect("TLS default protocol versions")
                .with_root_certificates(roots)
                .with_no_client_auth();
        tls_config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
        Arc::new(tls_config)
    })
}

impl HttpsConnector {
    fn new(connect_timeout: Duration) -> Self {
        let mut http = HttpConnector::new();
        http.enforce_http(false);
        http.set_connect_timeout(Some(connect_timeout));
        http.set_nodelay(true);
        http.set_keepalive(Some(Duration::from_secs(30)));

        Self {
            http,
            tls: TlsConnector::from(Arc::clone(shared_tls_config())),
            handshake_timeout: connect_timeout,
        }
    }
}

enum MaybeTlsStream {
    Plain(TokioIo<TcpStream>),
    Tls(TokioIo<tokio_rustls::client::TlsStream<TcpStream>>),
}

impl hyper::rt::Read for MaybeTlsStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: hyper::rt::ReadBufCursor<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(stream) => Pin::new(stream).poll_read(cx, buf),
            Self::Tls(stream) => Pin::new(stream).poll_read(cx, buf),
        }
    }
}

impl hyper::rt::Write for MaybeTlsStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Plain(stream) => Pin::new(stream).poll_write(cx, buf),
            Self::Tls(stream) => Pin::new(stream).poll_write(cx, buf),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(stream) => Pin::new(stream).poll_flush(cx),
            Self::Tls(stream) => Pin::new(stream).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(stream) => Pin::new(stream).poll_shutdown(cx),
            Self::Tls(stream) => Pin::new(stream).poll_shutdown(cx),
        }
    }

    fn is_write_vectored(&self) -> bool {
        match self {
            Self::Plain(stream) => stream.is_write_vectored(),
            Self::Tls(stream) => stream.is_write_vectored(),
        }
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Plain(stream) => Pin::new(stream).poll_write_vectored(cx, bufs),
            Self::Tls(stream) => Pin::new(stream).poll_write_vectored(cx, bufs),
        }
    }
}

impl Connection for MaybeTlsStream {
    fn connected(&self) -> Connected {
        match self {
            Self::Plain(stream) => stream.connected(),
            Self::Tls(stream) => {
                let (tcp, session) = stream.inner().get_ref();
                let mut connected = Connected::new();
                if let (Ok(remote), Ok(local)) = (tcp.peer_addr(), tcp.local_addr()) {
                    let _ = (remote, local);
                }
                if session.alpn_protocol() == Some(b"h2") {
                    connected = connected.negotiated_h2();
                }
                connected
            }
        }
    }
}

impl Service<Uri> for HttpsConnector {
    type Response = MaybeTlsStream;
    type Error = BoxError;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.http.poll_ready(cx).map_err(Into::into)
    }

    fn call(&mut self, uri: Uri) -> Self::Future {
        let scheme = uri.scheme_str().unwrap_or("");
        let is_https = scheme.eq_ignore_ascii_case("https");
        if !is_https && !scheme.eq_ignore_ascii_case("http") {
            return Box::pin(async { Err(io::Error::other("unsupported URL scheme").into()) });
        }
        let host = uri
            .host()
            .map(|h| h.trim_start_matches('[').trim_end_matches(']').to_owned());
        let tcp_fut = self.http.call(uri);
        let tls = self.tls.clone();
        let handshake_timeout = self.handshake_timeout;

        Box::pin(async move {
            let tcp_io = tcp_fut
                .await
                .map_err(|error| -> BoxError { Box::new(error) })?;
            if !is_https {
                return Ok(MaybeTlsStream::Plain(tcp_io));
            }
            let host = host.ok_or_else(|| io::Error::other("HTTPS URL missing host"))?;
            let server_name = ServerName::try_from(host)
                .map_err(|_| io::Error::other("invalid TLS server name"))?;
            let tls_stream = tokio::time::timeout(
                handshake_timeout,
                tls.connect(server_name, tcp_io.into_inner()),
            )
            .await
            .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "TLS handshake timed out"))??;
            Ok(MaybeTlsStream::Tls(TokioIo::new(tls_stream)))
        })
    }
}

type HyperClient = Client<HttpsConnector, Empty<Bytes>>;

/// Striped HTTP/2 + HTTP/1.1 client safe to share across blocking worker threads.
///
/// Striping across `N` independent `hyper` pools lets concurrent range transfers
/// multiplex HTTP/2 streams across multiple TLS connections (and distinct CDN
/// edge IPs) instead of bottlenecking every stream onto one TCP flow.
pub struct HttpClient {
    runtime: Arc<tokio::runtime::Runtime>,
    clients: Vec<HyperClient>,
    next_stripe: AtomicUsize,
    response_timeout: Duration,
    body_timeout: Duration,
}

impl HttpClient {
    pub fn new(
        stripes: usize,
        connect_timeout: Duration,
        response_timeout: Duration,
        body_timeout: Duration,
    ) -> Self {
        let runtime = Arc::clone(shared_runtime());
        let stripe_count = stripes.clamp(1, MAX_STRIPES);
        let mut clients = Vec::with_capacity(stripe_count);
        for _ in 0..stripe_count {
            let connector = HttpsConnector::new(connect_timeout);
            let mut builder = Client::builder(TokioExecutor::new());
            // Do not enable `http2_adaptive_window`: hyper overrides explicit
            // stream and connection window sizes back to 64 KiB when enabled.
            builder
                .timer(TokioTimer::new())
                .pool_timer(TokioTimer::new())
                .pool_idle_timeout(Duration::from_secs(60))
                .pool_max_idle_per_host(16)
                .http2_initial_stream_window_size(Some(8 << 20))
                .http2_initial_connection_window_size(Some(64 << 20))
                .http2_max_frame_size(Some(256 << 10))
                .http2_keep_alive_interval(Some(Duration::from_secs(20)))
                .http2_keep_alive_timeout(Duration::from_secs(20))
                .http2_keep_alive_while_idle(true);
            clients.push(builder.build(connector));
        }
        Self {
            runtime,
            clients,
            next_stripe: AtomicUsize::new(0),
            response_timeout,
            body_timeout,
        }
    }

    /// Issue one GET request without following redirects.
    pub fn get(&self, url: &str, headers: &[(&str, &str)]) -> Result<HttpResponse, HttpError> {
        let uri: Uri = url.parse().map_err(|_| HttpError::InvalidUri)?;
        let scheme = match uri.scheme_str() {
            Some(s) if s.eq_ignore_ascii_case("http") => http::uri::Scheme::HTTP,
            Some(s) if s.eq_ignore_ascii_case("https") => http::uri::Scheme::HTTPS,
            _ => return Err(HttpError::InvalidUri),
        };
        if !uri.host().is_some_and(|h| !h.is_empty())
            || uri.authority().is_some_and(|a| a.as_str().contains('@'))
        {
            return Err(HttpError::InvalidUri);
        }
        let mut parts = uri.into_parts();
        parts.scheme = Some(scheme);
        let uri = Uri::from_parts(parts).map_err(|_| HttpError::InvalidUri)?;
        let mut builder = Request::builder().method(http::Method::GET).uri(uri);
        let user_agent = headers
            .iter()
            .rev()
            .find(|(name, _)| name.eq_ignore_ascii_case("user-agent"))
            .map(|(_, value)| *value)
            .unwrap_or("flare");
        builder = builder.header(http::header::USER_AGENT, user_agent);
        for &(name, value) in headers {
            if !name.eq_ignore_ascii_case("user-agent") {
                builder = builder.header(name, value);
            }
        }
        let request = builder
            .body(Empty::<Bytes>::new())
            .map_err(|error| HttpError::InvalidHeader(error.to_string()))?;

        let stripe = self.next_stripe.fetch_add(1, Ordering::Relaxed) % self.clients.len();
        let client = self.clients[stripe].clone();
        let response_timeout = self.response_timeout;

        let response = self
            .runtime
            .block_on(async move {
                tokio::time::timeout(response_timeout, client.request(request)).await
            })
            .map_err(|_| HttpError::Timeout("HTTP response headers timed out".to_owned()))?
            .map_err(classify_hyper_error)?;

        let status = response.status().as_u16();
        let version = response.version();
        let headers = response.headers().clone();
        let body = response.into_body();
        Ok(HttpResponse {
            status,
            version,
            headers,
            body,
            runtime: Arc::clone(&self.runtime),
            body_timeout: self.body_timeout,
        })
    }
}

fn has_timeout_source(error: &(dyn std::error::Error + 'static)) -> bool {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(source) = current {
        if source.is::<tokio::time::error::Elapsed>()
            || source
                .downcast_ref::<hyper::Error>()
                .is_some_and(hyper::Error::is_timeout)
        {
            return true;
        }
        if let Some(io_err) = source.downcast_ref::<io::Error>() {
            if io_err.kind() == io::ErrorKind::TimedOut {
                return true;
            }
            if let Some(inner) = io_err.get_ref() {
                current = Some(inner);
                continue;
            }
        }
        current = source.source();
    }
    false
}

fn timeout_error_for(is_connect: bool) -> HttpError {
    HttpError::Timeout(
        if is_connect {
            "HTTP connect or TLS handshake timed out"
        } else {
            "HTTP transport timed out"
        }
        .to_owned(),
    )
}

fn classify_hyper_error(error: hyper_util::client::legacy::Error) -> HttpError {
    if has_timeout_source(&error) {
        return timeout_error_for(error.is_connect());
    }
    if error.is_connect() {
        return HttpError::Transport("connection failed".to_owned());
    }
    if let Some(hyper_err) =
        std::error::Error::source(&error).and_then(|source| source.downcast_ref::<hyper::Error>())
        && (hyper_err.is_closed() || hyper_err.is_incomplete_message() || hyper_err.is_canceled())
    {
        return HttpError::Transport("connection closed before response completed".to_owned());
    }
    let message = error.to_string();
    if message.to_ascii_lowercase().contains("timed out") {
        HttpError::Timeout("HTTP transport timed out".to_owned())
    } else {
        // Keep transport diagnostics free of any URL details.
        HttpError::Transport("HTTP transport error".to_owned())
    }
}

pub struct HttpResponse {
    status: u16,
    version: Version,
    headers: HeaderMap,
    body: Incoming,
    runtime: Arc<tokio::runtime::Runtime>,
    body_timeout: Duration,
}

impl HttpResponse {
    pub fn status(&self) -> u16 {
        self.status
    }

    pub fn version(&self) -> Version {
        self.version
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name)?.to_str().ok()
    }

    pub fn into_reader(self) -> HttpBodyReader {
        let deadline = tokio::time::Instant::now().checked_add(self.body_timeout);
        HttpBodyReader {
            body: self.body,
            pending: Bytes::new(),
            terminal_error: None,
            runtime: self.runtime,
            deadline,
            done: false,
        }
    }

    pub fn read_to_string_limit(self, limit: u64) -> Result<String, HttpError> {
        let too_large =
            || HttpError::Transport(format!("response body exceeded {limit} byte limit"));
        if let Some(len) = self
            .header("content-length")
            .and_then(|v| v.trim().parse::<u64>().ok())
            && len > limit
        {
            return Err(too_large());
        }
        let mut reader = self.into_reader();
        let mut out = Vec::new();
        let mut scratch = [0u8; 16 << 10];
        loop {
            match reader.read_poll(&mut scratch, &|| false) {
                Ok(0) => break,
                Ok(n) => {
                    if (out.len() as u64)
                        .checked_add(n as u64)
                        .is_none_or(|total| total > limit)
                    {
                        return Err(too_large());
                    }
                    out.extend_from_slice(&scratch[..n]);
                }
                Err(error) if error.kind() == io::ErrorKind::TimedOut => {
                    return Err(HttpError::Timeout(error.to_string()));
                }
                Err(error) => return Err(HttpError::Transport(error.to_string())),
            }
        }
        String::from_utf8(out)
            .map_err(|_| HttpError::Transport("response body is not valid UTF-8".to_owned()))
    }
}

pub struct HttpBodyReader {
    body: Incoming,
    pending: Bytes,
    terminal_error: Option<(io::ErrorKind, &'static str)>,
    runtime: Arc<tokio::runtime::Runtime>,
    deadline: Option<tokio::time::Instant>,
    done: bool,
}

impl HttpBodyReader {
    /// Read the next bytes while checking `is_cancelled` periodically so stalled
    /// transfers abort quickly on cancellation or sibling error.
    pub fn read_poll(
        &mut self,
        buf: &mut [u8],
        is_cancelled: &impl Fn() -> bool,
    ) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.done && self.pending.is_empty() && self.terminal_error.is_none() {
            return Ok(0);
        }
        loop {
            if is_cancelled() {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "cancelled"));
            }
            let now = tokio::time::Instant::now();
            if self.deadline.is_some_and(|deadline| now >= deadline) {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "response body deadline exceeded",
                ));
            }
            if !self.pending.is_empty() {
                let take = buf.len().min(self.pending.len());
                self.pending.copy_to_slice(&mut buf[..take]);
                return Ok(take);
            }
            if let Some((kind, message)) = self.terminal_error.take() {
                self.done = true;
                return Err(io::Error::new(kind, message));
            }
            if self.done {
                return Ok(0);
            }

            let step_deadline = now
                .checked_add(READ_POLL_QUANTUM)
                .into_iter()
                .chain(self.deadline)
                .min();
            let next = self.runtime.block_on(async {
                match step_deadline {
                    Some(step) => tokio::time::timeout_at(step, self.body.frame()).await,
                    None => Ok(self.body.frame().await),
                }
            });
            match next {
                Err(_) => continue,
                Ok(None) => {
                    // Recheck cancellation and deadline before reporting EOF.
                    self.done = true;
                }
                Ok(Some(Err(error))) => {
                    // Retain the terminal error across interruption and recheck guards first.
                    self.terminal_error = Some(if has_timeout_source(&error) {
                        (io::ErrorKind::TimedOut, "response body timed out")
                    } else {
                        (io::ErrorKind::Other, "HTTP body transport error")
                    });
                }
                Ok(Some(Ok(frame))) => {
                    // Retain the frame across cancellation and recheck both guards before copying.
                    if let Ok(data) = frame.into_data() {
                        self.pending = data;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        cell::Cell,
        io::{BufRead, BufReader, Read, Write},
        net::{SocketAddr, TcpStream as StdTcpStream},
    };

    const TIMEOUT: Duration = Duration::from_secs(5);
    const HELLO: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello";

    // The test owns the accepted socket after the request thread joins. Keeping it open
    // stalls the peer without sleeping or leaving a server thread behind.
    fn loopback<T: Send>(
        request: impl FnOnce(SocketAddr) -> T + Send,
        respond: impl FnOnce(&mut StdTcpStream),
    ) -> (T, StdTcpStream) {
        let runtime = shared_runtime();
        let listener = runtime
            .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
            .unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::scope(|scope| {
            let client = scope.spawn(move || request(addr));
            let (stream, _) = runtime
                .block_on(async { tokio::time::timeout(TIMEOUT, listener.accept()).await })
                .expect("client did not connect")
                .unwrap();
            let mut stream = stream.into_std().unwrap();
            stream.set_nonblocking(false).unwrap();
            stream.set_read_timeout(Some(TIMEOUT)).unwrap();
            respond(&mut stream);
            (client.join().unwrap(), stream)
        })
    }

    fn get(
        client: &HttpClient,
        headers: &[(&str, &str)],
        reply: &[u8],
    ) -> (HttpResponse, String, StdTcpStream) {
        let mut request = String::new();
        let (response, stream) = loopback(
            |addr| client.get(&format!("HTTP://{addr}/file?token=secret"), headers),
            |stream| {
                let mut reader = BufReader::new(&*stream);
                while !request.ends_with("\r\n\r\n") {
                    assert_ne!(reader.read_line(&mut request).unwrap(), 0);
                }
                stream.write_all(reply).unwrap();
            },
        );
        (response.unwrap(), request, stream)
    }

    #[test]
    fn http_client_rejects_invalid_and_unsupported_urls_without_echoing_them() {
        let client = HttpClient::new(2, TIMEOUT, TIMEOUT, TIMEOUT);
        let secret = "super-secret-query-token";
        for url in [
            format!("ftp://example.invalid/{secret}"),
            format!("https://user:{secret}@example.invalid/file with space"),
            "http://:80/foo".to_owned(),
            "https://user:secret@example.invalid/path".to_owned(),
        ] {
            let err = client.get(&url, &[]).err().unwrap();
            assert!(matches!(err, HttpError::InvalidUri));
            assert_eq!(err.to_string(), "invalid request URL");
            assert!(!err.is_retryable());
            assert!(!err.to_string().contains(secret), "{err}");
        }
    }

    #[test]
    fn uppercase_http_sends_one_default_or_custom_user_agent() {
        let client = HttpClient::new(1, TIMEOUT, TIMEOUT, TIMEOUT);
        for (headers, expected) in [
            (&[][..], "flare"),
            (&[("uSeR-aGeNt", "custom/1")][..], "custom/1"),
            (
                &[("User-Agent", "first/1"), ("user-agent", "second/2")][..],
                "second/2",
            ),
        ] {
            let (response, request, _) = get(&client, headers, HELLO);
            assert_eq!(response.status(), 200);
            let agents: Vec<_> = request
                .lines()
                .filter_map(|line| line.split_once(':'))
                .filter(|(name, _)| name.eq_ignore_ascii_case("user-agent"))
                .map(|(_, value)| value.trim())
                .collect();
            assert_eq!(agents, [expected]);
        }
    }

    #[test]
    fn stalled_tls_handshake_is_a_retryable_timeout_without_url_details() {
        let client = HttpClient::new(1, Duration::from_millis(500), TIMEOUT, TIMEOUT);
        let (result, _peer) = loopback(
            |addr| client.get(&format!("HTTPS://{addr}/file?token=secret"), &[]),
            |stream| {
                let mut record_type = [0];
                stream.read_exact(&mut record_type).unwrap();
                assert_eq!(record_type, [0x16], "expected a TLS handshake record");
            },
        );
        let err = result.err().unwrap();
        assert!(matches!(err, HttpError::Timeout(_)), "{err}");
        assert!(err.is_retryable());
        assert_eq!(err.to_string(), "HTTP connect or TLS handshake timed out");
    }

    #[test]
    fn timeout_sources_are_identified_by_type_not_text() {
        let elapsed = shared_runtime().block_on(async {
            tokio::time::timeout(Duration::ZERO, std::future::pending::<()>())
                .await
                .unwrap_err()
        });
        assert!(has_timeout_source(&elapsed));
        assert!(has_timeout_source(&io::Error::other(elapsed)));
        assert!(has_timeout_source(&io::Error::from(
            io::ErrorKind::TimedOut
        )));
        assert!(!has_timeout_source(&io::Error::other("timed out")));
        assert_eq!(
            timeout_error_for(true).to_string(),
            "HTTP connect or TLS handshake timed out"
        );
        assert_eq!(
            timeout_error_for(false).to_string(),
            "HTTP transport timed out"
        );
    }

    #[test]
    fn stripe_count_is_bounded_before_allocating_pools() {
        for (requested, expected) in [(0, 1), (usize::MAX, MAX_STRIPES)] {
            let client = HttpClient::new(requested, TIMEOUT, TIMEOUT, TIMEOUT);
            assert_eq!(client.clients.len(), expected);
        }
    }

    #[test]
    fn maximum_body_timeout_allows_the_full_response() {
        let client = HttpClient::new(1, TIMEOUT, TIMEOUT, Duration::MAX);
        let (response, _, _) = get(&client, &[], HELLO);
        assert_eq!(response.read_to_string_limit(5).unwrap(), "hello");
    }

    #[test]
    fn http_client_streams_body_and_aborts_promptly_when_cancelled() {
        let client = HttpClient::new(2, TIMEOUT, TIMEOUT, Duration::from_secs(30));
        let (response, _, _peer) = get(
            &client,
            &[],
            b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\nhello",
        );
        assert_eq!(response.status(), 200);
        assert_eq!(response.version(), Version::HTTP_11);
        let mut reader = response.into_reader();
        let mut received = Vec::new();
        let mut buf = [0u8; 16];
        while received.len() < 5 {
            let n = reader.read_poll(&mut buf, &|| false).unwrap();
            assert_ne!(n, 0);
            received.extend_from_slice(&buf[..n]);
        }
        assert_eq!(received, b"hello");

        let polls = Cell::new(0usize);
        let err = reader
            .read_poll(&mut buf, &|| {
                let seen = polls.get();
                polls.set(seen + 1);
                seen >= 1
            })
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Interrupted);
    }

    #[test]
    fn cancellation_after_a_frame_arrives_preserves_it_for_retry() {
        let client = HttpClient::new(1, TIMEOUT, TIMEOUT, TIMEOUT);
        let (response, _, peer) = get(&client, &[], HELLO);
        drop(peer);
        let mut reader = response.into_reader();
        let mut buf = [0; 5];
        let mut attempts = 0;
        loop {
            attempts += 1;
            let cancelled = Cell::new(false);
            let err = reader
                .read_poll(&mut buf, &|| cancelled.replace(true))
                .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::Interrupted);
            assert_eq!(buf, [0; 5]);
            if !reader.pending.is_empty() {
                break;
            }
            assert!(attempts < 20, "frame did not arrive before retry limit");
        }

        let mut received = Vec::new();
        loop {
            let n = reader.read_poll(&mut buf, &|| false).unwrap();
            if n == 0 {
                break;
            }
            received.extend_from_slice(&buf[..n]);
        }
        assert_eq!(received, b"hello");
    }

    #[test]
    fn pending_bytes_and_terminal_outcomes_respect_cancellation_and_deadline() {
        let client = HttpClient::new(1, TIMEOUT, TIMEOUT, TIMEOUT);
        let (response, _, _peer) = get(
            &client,
            &[],
            b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n",
        );
        let mut reader = response.into_reader();
        reader.pending = Bytes::from_static(b"hello");
        let mut buf = [0; 4];

        let err = reader.read_poll(&mut buf, &|| true).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Interrupted);
        reader.deadline = Some(tokio::time::Instant::now());
        let err = reader.read_poll(&mut buf, &|| false).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert_eq!(buf, [0; 4]);
        assert_eq!(reader.read_poll(&mut [], &|| true).unwrap(), 0);

        reader.deadline = None;
        assert_eq!(reader.read_poll(&mut buf[..1], &|| false).unwrap(), 1);
        assert_eq!(buf[0], b'h');
        assert_eq!(reader.read_poll(&mut buf, &|| false).unwrap(), 4);
        assert_eq!(&buf, b"ello");

        // Preserved terminal transport errors are not lost after an Interrupted poll.
        reader.terminal_error = Some((io::ErrorKind::Other, "HTTP body transport error"));
        let err = reader.read_poll(&mut buf, &|| true).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Interrupted);
        let err = reader.read_poll(&mut buf, &|| false).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert_eq!(err.to_string(), "HTTP body transport error");
        assert_eq!(reader.read_poll(&mut buf, &|| false).unwrap(), 0);
        assert_eq!(reader.read_poll(&mut buf, &|| true).unwrap(), 0);

        // Post-EOF cancellation is honored before reporting Ok(0).
        let (eof_response, _, eof_peer) = get(
            &client,
            &[],
            b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n",
        );
        drop(eof_peer);
        let mut eof_reader = eof_response.into_reader();
        let mut attempts = 0;
        loop {
            attempts += 1;
            let cancelled = Cell::new(false);
            let err = eof_reader
                .read_poll(&mut buf, &|| cancelled.replace(true))
                .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::Interrupted);
            if eof_reader.done {
                break;
            }
            assert!(attempts < 20, "EOF did not arrive before retry limit");
        }
        assert_eq!(eof_reader.read_poll(&mut buf, &|| false).unwrap(), 0);
    }

    #[test]
    fn string_limit_counts_streamed_bytes_and_rejects_invalid_utf8() {
        let client = HttpClient::new(1, TIMEOUT, TIMEOUT, TIMEOUT);
        let response = get(&client, &[], HELLO).0;
        assert_eq!(response.read_to_string_limit(5).unwrap(), "hello");

        let chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n1\r\n!\r\n0\r\n\r\n";
        let err = get(&client, &[], chunked)
            .0
            .read_to_string_limit(5)
            .unwrap_err();
        assert!(matches!(err, HttpError::Transport(_)));
        assert_eq!(err.to_string(), "response body exceeded 5 byte limit");

        let invalid = b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\n\xff";
        let err = get(&client, &[], invalid)
            .0
            .read_to_string_limit(1)
            .unwrap_err();
        assert!(matches!(err, HttpError::Transport(_)));
        assert_eq!(err.to_string(), "response body is not valid UTF-8");
    }

    #[test]
    fn oversized_content_length_rejects_a_stalled_body_immediately() {
        // A zero body timeout proves Content-Length rejection happens before body polling;
        // entering read_poll would return HttpError::Timeout instead.
        let client = HttpClient::new(1, TIMEOUT, TIMEOUT, Duration::ZERO);
        let (response, _, _peer) = get(
            &client,
            &[],
            b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\n",
        );
        let err = response.read_to_string_limit(5).unwrap_err();
        assert!(matches!(err, HttpError::Transport(_)));
        assert_eq!(err.to_string(), "response body exceeded 5 byte limit");
    }

    #[test]
    fn truncated_body_reports_a_fixed_transport_error() {
        let client = HttpClient::new(1, TIMEOUT, TIMEOUT, TIMEOUT);
        let response = get(
            &client,
            &[],
            b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nhello",
        )
        .0;
        let err = response.read_to_string_limit(6).unwrap_err();
        assert!(matches!(err, HttpError::Transport(_)));
        assert_eq!(err.to_string(), "HTTP body transport error");
    }
}
