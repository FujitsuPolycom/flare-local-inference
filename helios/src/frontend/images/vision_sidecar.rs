/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Framed little-endian binary TCP client for an external vision encoder sidecar.
//!
//! Wire layout (Flare Vision protocol v1, `FLV1`, little-endian):
//! - Request header (28 bytes): `FLV1REQ\0` (8B) | `req_id: u64` | `height: u32` | `width: u32` | `rgb8_len: u32`,
//!   followed by `rgb8_len == height * width * 3` raw row-major RGB8 bytes.
//! - Response header (36 bytes): `FLV1RSP\0` (8B) | `req_id: u64` | `num_tokens: u32` | `hidden_dim: u32`
//!   | `dtype: u32` (`1` = IEEE-754 BF16) | `elapsed_us: u64`,
//!   followed by `num_tokens * hidden_dim * 2` contiguous BF16 bytes (`<= 10 MiB`).
//! - Error header (20 bytes): `FLV1ERR\0` (8B) | `req_id: u64` | `msg_len: u32`,
//!   followed by `msg_len` UTF-8 bytes (`<= 64 KiB`).

use std::fmt;
use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

pub const DEFAULT_PORT: u16 = 29868;
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
pub const DEFAULT_IO_TIMEOUT: Duration = Duration::from_secs(30);
const IO_POLL_SLICE: Duration = Duration::from_millis(200);

pub const REQ_MAGIC: [u8; 8] = *b"FLV1REQ\0";
pub const RESP_MAGIC: [u8; 8] = *b"FLV1RSP\0";
pub const ERR_MAGIC: [u8; 8] = *b"FLV1ERR\0";

pub const DTYPE_BF16: u32 = 1;

pub const REQ_HEADER_BYTES: usize = 28;
pub const RESP_HEADER_BYTES: usize = 36;
pub const ERR_HEADER_BYTES: usize = 20;

/// Maximum BF16 feature response payload (10 MiB = 10,485,760 bytes).
pub const MAX_RESPONSE_BYTES: usize = 10 * 1024 * 1024;
pub const MAX_RGB8_BYTES: usize = 64 * 1024 * 1024 * 3;
pub const MAX_ERROR_BYTES: usize = 64 * 1024;

#[derive(Debug)]
pub enum VisionClientError {
    Io(io::Error),
    Protocol(String),
    Server { req_id: u64, message: String },
    Cancelled,
}

impl fmt::Display for VisionClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "vision sidecar I/O error: {err}"),
            Self::Protocol(msg) => write!(f, "vision sidecar protocol error: {msg}"),
            Self::Server { req_id, message } => {
                write!(f, "vision sidecar error (req_id={req_id}): {message}")
            }
            Self::Cancelled => write!(f, "vision sidecar request cancelled"),
        }
    }
}

impl std::error::Error for VisionClientError {}

impl From<io::Error> for VisionClientError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionRequestHeader {
    pub req_id: u64,
    pub height: u32,
    pub width: u32,
    pub rgb8_len: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionResponseHeader {
    pub req_id: u64,
    pub num_tokens: u32,
    pub hidden_dim: u32,
    pub dtype: u32,
    pub elapsed_us: u64,
}

impl VisionResponseHeader {
    pub fn payload_bytes(&self) -> std::result::Result<usize, VisionClientError> {
        let elem_size: usize = match self.dtype {
            DTYPE_BF16 => 2,
            other => {
                return Err(VisionClientError::Protocol(format!(
                    "unsupported response dtype code: {other}"
                )));
            }
        };
        let nbytes = (self.num_tokens as usize)
            .checked_mul(self.hidden_dim as usize)
            .and_then(|v| v.checked_mul(elem_size))
            .ok_or_else(|| VisionClientError::Protocol("response byte size overflow".into()))?;
        if self.num_tokens == 0 || self.hidden_dim == 0 || nbytes > MAX_RESPONSE_BYTES {
            return Err(VisionClientError::Protocol(format!(
                "invalid response payload {}x{} ({nbytes} bytes, cap {MAX_RESPONSE_BYTES})",
                self.num_tokens, self.hidden_dim
            )));
        }
        Ok(nbytes)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionFeatures {
    pub header: VisionResponseHeader,
    pub bf16_bytes: Vec<u8>,
}

/// Parses `"tcp://host[:port]"`, `"host[:port]"`, or `"[::1][:port]"` (default port `29868`)
/// into a `ToSocketAddrs`-compatible `host:port` string.
pub fn parse_endpoint(endpoint: &str) -> std::result::Result<String, VisionClientError> {
    let trimmed = endpoint.trim();
    if trimmed.is_empty() {
        return Err(VisionClientError::Protocol(
            "vision endpoint cannot be empty".into(),
        ));
    }
    let rest = if let Some((scheme, after)) = trimmed.split_once("://") {
        if scheme != "tcp" {
            return Err(VisionClientError::Protocol(format!(
                "unsupported vision endpoint scheme {scheme:?}; expected \"tcp\""
            )));
        }
        after
    } else {
        trimmed
    };
    let rest = match rest.split_once('/') {
        Some((hp, "")) => hp,
        Some(_) => {
            return Err(VisionClientError::Protocol(format!(
                "unexpected path component in vision endpoint: {endpoint:?}"
            )));
        }
        None => rest,
    };
    if rest.is_empty() || rest.chars().any(char::is_whitespace) {
        return Err(VisionClientError::Protocol(format!(
            "invalid vision endpoint: {endpoint:?}"
        )));
    }
    if rest.starts_with('[') {
        let end = rest.find(']').ok_or_else(|| {
            VisionClientError::Protocol(format!("unclosed IPv6 bracket: {endpoint:?}"))
        })?;
        let host = &rest[1..end];
        if host.is_empty() {
            return Err(VisionClientError::Protocol(format!(
                "missing host in vision endpoint: {endpoint:?}"
            )));
        }
        let suffix = &rest[end + 1..];
        let port = if suffix.is_empty() {
            DEFAULT_PORT
        } else if let Some(port_str) = suffix.strip_prefix(':') {
            parse_port(port_str, endpoint)?
        } else {
            return Err(VisionClientError::Protocol(format!(
                "invalid IPv6 vision endpoint: {endpoint:?}"
            )));
        };
        Ok(format!("[{host}]:{port}"))
    } else if let Some((host, port_str)) = rest.rsplit_once(':') {
        if host.is_empty() || host.contains(':') {
            return Err(VisionClientError::Protocol(format!(
                "invalid host in vision endpoint: {endpoint:?}"
            )));
        }
        let port = parse_port(port_str, endpoint)?;
        Ok(format!("{host}:{port}"))
    } else {
        Ok(format!("{rest}:{DEFAULT_PORT}"))
    }
}

fn parse_port(port_str: &str, endpoint: &str) -> std::result::Result<u16, VisionClientError> {
    let port: u16 = port_str.parse().map_err(|_| {
        VisionClientError::Protocol(format!("invalid port in vision endpoint: {endpoint:?}"))
    })?;
    if port == 0 {
        return Err(VisionClientError::Protocol(format!(
            "port must be in 1..=65535: {endpoint:?}"
        )));
    }
    Ok(port)
}

pub fn pack_request_header(
    req_id: u64,
    height: u32,
    width: u32,
    rgb8_len: u32,
) -> std::result::Result<[u8; REQ_HEADER_BYTES], VisionClientError> {
    if height == 0 || width == 0 {
        return Err(VisionClientError::Protocol(format!(
            "invalid request dimensions: {height}x{width}"
        )));
    }
    let expected = (height as usize)
        .checked_mul(width as usize)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| VisionClientError::Protocol("RGB8 payload size overflow".into()))?;
    if rgb8_len as usize != expected || expected > MAX_RGB8_BYTES {
        return Err(VisionClientError::Protocol(format!(
            "invalid rgb8_len={rgb8_len} for {height}x{width}x3 (expected {expected})"
        )));
    }
    let mut buf = [0u8; REQ_HEADER_BYTES];
    buf[0..8].copy_from_slice(&REQ_MAGIC);
    buf[8..16].copy_from_slice(&req_id.to_le_bytes());
    buf[16..20].copy_from_slice(&height.to_le_bytes());
    buf[20..24].copy_from_slice(&width.to_le_bytes());
    buf[24..28].copy_from_slice(&rgb8_len.to_le_bytes());
    Ok(buf)
}

#[cfg(test)]
pub fn unpack_request_header(
    raw: &[u8; REQ_HEADER_BYTES],
) -> std::result::Result<VisionRequestHeader, VisionClientError> {
    if raw[0..8] != REQ_MAGIC {
        return Err(VisionClientError::Protocol(format!(
            "bad request magic: {:?}",
            &raw[0..8]
        )));
    }
    let req_id = u64::from_le_bytes(raw[8..16].try_into().unwrap());
    let height = u32::from_le_bytes(raw[16..20].try_into().unwrap());
    let width = u32::from_le_bytes(raw[20..24].try_into().unwrap());
    let rgb8_len = u32::from_le_bytes(raw[24..28].try_into().unwrap());
    let _ = pack_request_header(req_id, height, width, rgb8_len)?;
    Ok(VisionRequestHeader {
        req_id,
        height,
        width,
        rgb8_len,
    })
}

#[cfg(test)]
pub fn pack_response_header(
    header: VisionResponseHeader,
) -> std::result::Result<[u8; RESP_HEADER_BYTES], VisionClientError> {
    let _ = header.payload_bytes()?;
    let mut buf = [0u8; RESP_HEADER_BYTES];
    buf[0..8].copy_from_slice(&RESP_MAGIC);
    buf[8..16].copy_from_slice(&header.req_id.to_le_bytes());
    buf[16..20].copy_from_slice(&header.num_tokens.to_le_bytes());
    buf[20..24].copy_from_slice(&header.hidden_dim.to_le_bytes());
    buf[24..28].copy_from_slice(&header.dtype.to_le_bytes());
    buf[28..36].copy_from_slice(&header.elapsed_us.to_le_bytes());
    Ok(buf)
}

fn parse_response_body(
    body: &[u8; RESP_HEADER_BYTES - 8],
) -> std::result::Result<(VisionResponseHeader, usize), VisionClientError> {
    let hdr = VisionResponseHeader {
        req_id: u64::from_le_bytes(body[0..8].try_into().unwrap()),
        num_tokens: u32::from_le_bytes(body[8..12].try_into().unwrap()),
        hidden_dim: u32::from_le_bytes(body[12..16].try_into().unwrap()),
        dtype: u32::from_le_bytes(body[16..20].try_into().unwrap()),
        elapsed_us: u64::from_le_bytes(body[20..28].try_into().unwrap()),
    };
    let nbytes = hdr.payload_bytes()?;
    Ok((hdr, nbytes))
}

#[cfg(test)]
pub fn unpack_response_header(
    raw: &[u8; RESP_HEADER_BYTES],
) -> std::result::Result<VisionResponseHeader, VisionClientError> {
    if raw[0..8] != RESP_MAGIC {
        return Err(VisionClientError::Protocol(format!(
            "bad response magic: {:?}",
            &raw[0..8]
        )));
    }
    Ok(parse_response_body(raw[8..].try_into().unwrap())?.0)
}

/// Returns `true` iff every little-endian IEEE-754 BF16 element in `bytes` is finite (not NaN/Inf).
pub fn bf16_all_finite(bytes: &[u8]) -> bool {
    if bytes.is_empty() || !bytes.len().is_multiple_of(2) {
        return false;
    }
    bytes.chunks_exact(2).all(|chunk| {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        (bits & 0x7F80) != 0x7F80
    })
}

fn is_retryable_stale_connection(error: &VisionClientError) -> bool {
    matches!(
        error,
        VisionClientError::Io(io_err)
            if matches!(
                io_err.kind(),
                io::ErrorKind::BrokenPipe
                    | io::ErrorKind::ConnectionReset
                    | io::ErrorKind::ConnectionAborted
                    | io::ErrorKind::UnexpectedEof
            )
    )
}

/// Shutdown handle that unblocks any in-flight TCP read/write in [`VisionSidecarClient`].
#[derive(Clone)]
pub struct VisionSidecarAbort {
    active: Arc<Mutex<Option<TcpStream>>>,
    aborted: Arc<AtomicBool>,
}

impl VisionSidecarAbort {
    pub fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
        if let Some(stream) = self
            .active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            let _ = stream.shutdown(Shutdown::Both);
        }
    }
}

fn read_exact_interruptible(
    stream: &mut TcpStream,
    buf: &mut [u8],
    deadline: Instant,
    stop: &AtomicBool,
    cancelled: &AtomicBool,
    aborted: &AtomicBool,
) -> std::result::Result<(), VisionClientError> {
    let mut read = 0;
    while read < buf.len() {
        if stop.load(Ordering::Acquire)
            || cancelled.load(Ordering::Acquire)
            || aborted.load(Ordering::Acquire)
        {
            return Err(VisionClientError::Cancelled);
        }
        match stream.read(&mut buf[read..]) {
            Ok(0) => {
                return Err(VisionClientError::Io(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "vision sidecar closed connection mid-frame",
                )));
            }
            Ok(n) => read += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                if stop.load(Ordering::Acquire)
                    || cancelled.load(Ordering::Acquire)
                    || aborted.load(Ordering::Acquire)
                {
                    return Err(VisionClientError::Cancelled);
                }
                if Instant::now() >= deadline {
                    return Err(VisionClientError::Io(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "vision sidecar read timed out",
                    )));
                }
            }
            Err(err) => return Err(VisionClientError::Io(err)),
        }
    }
    Ok(())
}

/// Persistent binary TCP client for an external vision encoder sidecar.
///
/// Connects lazily on the first image and keeps one `TCP_NODELAY` socket open across requests.
/// If a previously established idle connection resets or closes, it reconnects once and retries
/// the idempotent encode request unless stopped or cancelled.
pub struct VisionSidecarClient {
    addr: String,
    connect_timeout: Duration,
    io_timeout: Duration,
    stream: Option<TcpStream>,
    active_socket: Arc<Mutex<Option<TcpStream>>>,
    aborted: Arc<AtomicBool>,
    next_req_id: u64,
}

impl VisionSidecarClient {
    pub fn new(endpoint: &str) -> std::result::Result<Self, VisionClientError> {
        Self::with_timeouts(endpoint, DEFAULT_CONNECT_TIMEOUT, DEFAULT_IO_TIMEOUT)
    }

    pub fn with_timeouts(
        endpoint: &str,
        connect_timeout: Duration,
        io_timeout: Duration,
    ) -> std::result::Result<Self, VisionClientError> {
        let addr = parse_endpoint(endpoint)?;
        Ok(Self {
            addr,
            connect_timeout,
            io_timeout,
            stream: None,
            active_socket: Arc::new(Mutex::new(None)),
            aborted: Arc::new(AtomicBool::new(false)),
            next_req_id: 1,
        })
    }

    pub fn endpoint(&self) -> &str {
        &self.addr
    }

    pub fn abort_handle(&self) -> VisionSidecarAbort {
        VisionSidecarAbort {
            active: self.active_socket.clone(),
            aborted: self.aborted.clone(),
        }
    }

    fn is_cancelled(&self, stop: &AtomicBool, cancelled: &AtomicBool) -> bool {
        stop.load(Ordering::Acquire)
            || cancelled.load(Ordering::Acquire)
            || self.aborted.load(Ordering::Acquire)
    }

    fn clear_stream(&mut self) {
        self.stream = None;
        self.active_socket
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
    }

    fn set_stream(&mut self, stream: TcpStream) -> std::result::Result<(), VisionClientError> {
        let cloned = stream.try_clone()?;
        *self
            .active_socket
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(cloned);
        self.stream = Some(stream);
        Ok(())
    }

    fn open_stream(
        &self,
        stop: &AtomicBool,
        cancelled: &AtomicBool,
    ) -> std::result::Result<TcpStream, VisionClientError> {
        let deadline = Instant::now() + self.connect_timeout;
        let mut last_err = None;
        for addr in self.addr.to_socket_addrs()? {
            if self.is_cancelled(stop, cancelled) {
                return Err(VisionClientError::Cancelled);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(VisionClientError::Io(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "vision sidecar connect timed out",
                )));
            }
            match TcpStream::connect_timeout(&addr, remaining) {
                Ok(stream) => {
                    stream.set_nodelay(true)?;
                    let slice = self.io_timeout.min(IO_POLL_SLICE).max(Duration::from_millis(1));
                    stream.set_read_timeout(Some(slice))?;
                    stream.set_write_timeout(Some(self.io_timeout))?;
                    return Ok(stream);
                }
                Err(err) => last_err = Some(err),
            }
        }
        match last_err {
            Some(err) => Err(VisionClientError::Io(err)),
            None => Err(VisionClientError::Protocol(format!(
                "unresolvable vision endpoint address: {}",
                self.addr
            ))),
        }
    }

    pub fn encode_rgb8(
        &mut self,
        rgb8: &[u8],
        height: u32,
        width: u32,
        stop: &AtomicBool,
        cancelled: &AtomicBool,
    ) -> std::result::Result<VisionFeatures, VisionClientError> {
        for attempt in 0..2 {
            if self.is_cancelled(stop, cancelled) {
                return Err(VisionClientError::Cancelled);
            }
            let req_id = self.next_req_id;
            self.next_req_id = self.next_req_id.wrapping_add(1).max(1);
            let reused_socket = self.stream.is_some();
            match self.encode_once(req_id, rgb8, height, width, stop, cancelled) {
                Ok(features) => return Ok(features),
                Err(err) => {
                    self.clear_stream();
                    if self.is_cancelled(stop, cancelled) {
                        return Err(VisionClientError::Cancelled);
                    }
                    if attempt == 0 && reused_socket && is_retryable_stale_connection(&err) {
                        continue;
                    }
                    return Err(err);
                }
            }
        }
        unreachable!("2-attempt retry loop returns on attempt 1")
    }

    fn encode_once(
        &mut self,
        req_id: u64,
        rgb8: &[u8],
        height: u32,
        width: u32,
        stop: &AtomicBool,
        cancelled: &AtomicBool,
    ) -> std::result::Result<VisionFeatures, VisionClientError> {
        let rgb8_len = u32::try_from(rgb8.len())
            .map_err(|_| VisionClientError::Protocol("RGB8 payload exceeds u32".into()))?;
        let req_hdr = pack_request_header(req_id, height, width, rgb8_len)?;
        if self.stream.is_none() {
            let stream = self.open_stream(stop, cancelled)?;
            self.set_stream(stream)?;
        }
        let deadline = Instant::now() + self.io_timeout;
        let aborted = &self.aborted;
        let stream = self.stream.as_mut().unwrap();

        stream.write_all(&req_hdr)?;
        stream.write_all(rgb8)?;

        let mut magic = [0u8; 8];
        read_exact_interruptible(stream, &mut magic, deadline, stop, cancelled, aborted)?;
        if magic == ERR_MAGIC {
            let mut rest = [0u8; ERR_HEADER_BYTES - 8];
            read_exact_interruptible(stream, &mut rest, deadline, stop, cancelled, aborted)?;
            let err_req_id = u64::from_le_bytes(rest[0..8].try_into().unwrap());
            let msg_len = u32::from_le_bytes(rest[8..12].try_into().unwrap()) as usize;
            if msg_len > MAX_ERROR_BYTES {
                return Err(VisionClientError::Protocol(format!(
                    "oversized error frame: {msg_len} bytes"
                )));
            }
            let mut msg_bytes = vec![0u8; msg_len];
            if msg_len > 0 {
                read_exact_interruptible(
                    stream,
                    &mut msg_bytes,
                    deadline,
                    stop,
                    cancelled,
                    aborted,
                )?;
            }
            return Err(VisionClientError::Server {
                req_id: err_req_id,
                message: String::from_utf8_lossy(&msg_bytes).into_owned(),
            });
        }
        if magic != RESP_MAGIC {
            return Err(VisionClientError::Protocol(format!(
                "bad response magic: {magic:?}"
            )));
        }

        let mut body = [0u8; RESP_HEADER_BYTES - 8];
        read_exact_interruptible(stream, &mut body, deadline, stop, cancelled, aborted)?;
        let (header, nbytes) = parse_response_body(&body)?;
        if header.req_id != req_id {
            return Err(VisionClientError::Protocol(format!(
                "response req_id mismatch: expected {req_id}, got {}",
                header.req_id
            )));
        }
        let mut bf16_bytes = vec![0u8; nbytes];
        read_exact_interruptible(stream, &mut bf16_bytes, deadline, stop, cancelled, aborted)?;
        if !bf16_all_finite(&bf16_bytes) {
            return Err(VisionClientError::Protocol(
                "non-finite BF16 element in sidecar response".into(),
            ));
        }
        Ok(VisionFeatures { header, bf16_bytes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    fn read_req(conn: &mut TcpStream) -> VisionRequestHeader {
        let mut req_raw = [0u8; REQ_HEADER_BYTES];
        conn.read_exact(&mut req_raw).unwrap();
        let req = unpack_request_header(&req_raw).unwrap();
        let mut body = vec![0u8; req.rgb8_len as usize];
        conn.read_exact(&mut body).unwrap();
        req
    }

    fn spawn_mock_sidecar(
        io_timeout: Duration,
        handler: impl FnOnce(TcpListener) + Send + 'static,
    ) -> (VisionSidecarClient, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = thread::spawn(move || handler(listener));
        let client = VisionSidecarClient::with_timeouts(
            &format!("tcp://127.0.0.1:{port}"),
            Duration::from_secs(2),
            io_timeout,
        )
        .unwrap();
        (client, handle)
    }

    #[test]
    fn request_and_response_headers_match_little_endian_wire_layout() {
        let req = pack_request_header(0x0102_0304_0506_0708, 336, 672, 336 * 672 * 3).unwrap();
        assert_eq!(&req[0..8], b"FLV1REQ\0");
        assert_eq!(&req[8..16], &0x0102_0304_0506_0708u64.to_le_bytes());
        assert_eq!(&req[16..20], &336u32.to_le_bytes());
        assert_eq!(&req[20..24], &672u32.to_le_bytes());
        assert_eq!(&req[24..28], &(336u32 * 672 * 3).to_le_bytes());
        let parsed = unpack_request_header(&req).unwrap();
        assert_eq!(parsed.req_id, 0x0102_0304_0506_0708);
        assert_eq!((parsed.height, parsed.width), (336, 672));

        for (tokens, expected_bytes) in [
            (64u32, 655_360usize),
            (128, 1_310_720),
            (256, 2_621_440),
            (512, 5_242_880),
            (1024, 10_485_760),
        ] {
            let hdr = VisionResponseHeader {
                req_id: u64::from(tokens),
                num_tokens: tokens,
                hidden_dim: 5120,
                dtype: DTYPE_BF16,
                elapsed_us: 12_345,
            };
            assert_eq!(hdr.payload_bytes().unwrap(), expected_bytes);
            let wire = pack_response_header(hdr).unwrap();
            assert_eq!(wire.len(), 36);
            assert_eq!(&wire[0..8], b"FLV1RSP\0");
            assert_eq!(unpack_response_header(&wire).unwrap(), hdr);
        }

        let oversized = VisionResponseHeader {
            req_id: 1,
            num_tokens: 1025,
            hidden_dim: 5120,
            dtype: DTYPE_BF16,
            elapsed_us: 1,
        };
        assert!(oversized.payload_bytes().is_err());
        assert!(pack_response_header(oversized).is_err());
    }

    #[test]
    fn parse_endpoint_variants_and_rejections() {
        assert_eq!(
            parse_endpoint("tcp://192.0.2.10:29868").unwrap(),
            "192.0.2.10:29868"
        );
        assert_eq!(
            parse_endpoint("192.0.2.10:29868").unwrap(),
            "192.0.2.10:29868"
        );
        assert_eq!(
            parse_endpoint("tcp://192.0.2.10").unwrap(),
            "192.0.2.10:29868"
        );
        assert_eq!(parse_endpoint("tcp://[::1]:29868").unwrap(), "[::1]:29868");
        assert_eq!(parse_endpoint("tcp://[::1]").unwrap(), "[::1]:29868");
        assert!(parse_endpoint("http://192.0.2.10:29868").is_err());
        assert!(parse_endpoint("tcp://192.0.2.10:0").is_err());
        assert!(parse_endpoint("tcp://192.0.2.10:29868/extra").is_err());
        assert!(parse_endpoint("tcp://").is_err());
        assert!(parse_endpoint("bad host:29868").is_err());
        assert!(parse_endpoint("").is_err());
    }

    #[test]
    fn bf16_finiteness_rejects_nan_inf_empty_and_odd_lengths() {
        assert!(bf16_all_finite(&[0x80u8, 0x3F, 0x00, 0xBF, 0x00, 0x00]));
        assert!(!bf16_all_finite(&[0x80u8, 0x3F, 0x80, 0x7F]));
        assert!(!bf16_all_finite(&[0x80u8, 0xFF]));
        assert!(!bf16_all_finite(&[0xC0u8, 0x7F]));
        assert!(!bf16_all_finite(&[]));
        assert!(!bf16_all_finite(&[0x00]));
    }

    #[test]
    fn tcp_loopback_roundtrip_error_frame_and_reconnect() {
        let (mut client, server) = spawn_mock_sidecar(Duration::from_secs(5), |listener| {
            // Connection 1: valid response, then close to trigger client reconnect.
            {
                let (mut conn, _) = listener.accept().unwrap();
                let req = read_req(&mut conn);
                let rsp = VisionResponseHeader {
                    req_id: req.req_id,
                    num_tokens: 2,
                    hidden_dim: 4,
                    dtype: DTYPE_BF16,
                    elapsed_us: 420,
                };
                conn.write_all(&pack_response_header(rsp).unwrap()).unwrap();
                conn.write_all(&[0x80, 0x3F].repeat(8)).unwrap();
            }
            // Connection 2: valid response after reconnect, then structured FLV1ERR\0 response.
            {
                let (mut conn, _) = listener.accept().unwrap();
                let req = read_req(&mut conn);
                let rsp = VisionResponseHeader {
                    req_id: req.req_id,
                    num_tokens: 2,
                    hidden_dim: 4,
                    dtype: DTYPE_BF16,
                    elapsed_us: 100,
                };
                conn.write_all(&pack_response_header(rsp).unwrap()).unwrap();
                conn.write_all(&[0x00, 0x3F].repeat(8)).unwrap();

                let req2 = read_req(&mut conn);
                let msg = b"invalid dimensions";
                let mut err_hdr = [0u8; ERR_HEADER_BYTES];
                err_hdr[0..8].copy_from_slice(&ERR_MAGIC);
                err_hdr[8..16].copy_from_slice(&req2.req_id.to_le_bytes());
                err_hdr[16..20].copy_from_slice(&(msg.len() as u32).to_le_bytes());
                conn.write_all(&err_hdr).unwrap();
                conn.write_all(msg).unwrap();
            }
        });

        let stop = AtomicBool::new(false);
        let cancelled = AtomicBool::new(false);
        let rgb = vec![127u8; 14 * 14 * 3];
        let out = client.encode_rgb8(&rgb, 14, 14, &stop, &cancelled).unwrap();
        assert_eq!(out.header.req_id, 1);
        assert_eq!((out.header.num_tokens, out.header.hidden_dim), (2, 4));
        assert_eq!(out.header.elapsed_us, 420);
        assert_eq!(out.bf16_bytes.len(), 16);

        let out2 = client.encode_rgb8(&rgb, 14, 14, &stop, &cancelled).unwrap();
        assert_eq!((out2.header.num_tokens, out2.header.hidden_dim), (2, 4));
        assert_eq!(out2.header.elapsed_us, 100);

        let err = client
            .encode_rgb8(&rgb, 14, 14, &stop, &cancelled)
            .unwrap_err();
        assert!(matches!(err, VisionClientError::Server { ref message, .. } if message == "invalid dimensions"), "{err:?}");
        server.join().unwrap();
    }

    #[test]
    fn rejects_bad_magic_oversized_payload_nonfinite_bf16_timeout_and_abort() {
        let stop = AtomicBool::new(false);
        let cancelled = AtomicBool::new(false);
        let rgb = vec![127u8; 14 * 14 * 3];

        // 1. Bad response magic
        let (mut client, srv) = spawn_mock_sidecar(Duration::from_secs(2), |listener| {
            let (mut conn, _) = listener.accept().unwrap();
            let _ = read_req(&mut conn);
            conn.write_all(b"BADMAGIC").unwrap();
        });
        let err = client.encode_rgb8(&rgb, 14, 14, &stop, &cancelled).unwrap_err();
        assert!(matches!(err, VisionClientError::Protocol(ref m) if m.contains("bad response magic")), "{err}");
        srv.join().unwrap();

        // 2. Oversized response header (> 10 MiB)
        let (mut client, srv) = spawn_mock_sidecar(Duration::from_secs(2), |listener| {
            let (mut conn, _) = listener.accept().unwrap();
            let req = read_req(&mut conn);
            let mut hdr = [0u8; RESP_HEADER_BYTES];
            hdr[0..8].copy_from_slice(&RESP_MAGIC);
            hdr[8..16].copy_from_slice(&req.req_id.to_le_bytes());
            hdr[16..20].copy_from_slice(&1025u32.to_le_bytes());
            hdr[20..24].copy_from_slice(&5120u32.to_le_bytes());
            hdr[24..28].copy_from_slice(&DTYPE_BF16.to_le_bytes());
            hdr[28..36].copy_from_slice(&1u64.to_le_bytes());
            conn.write_all(&hdr).unwrap();
        });
        let err = client.encode_rgb8(&rgb, 14, 14, &stop, &cancelled).unwrap_err();
        assert!(matches!(err, VisionClientError::Protocol(ref m) if m.contains("invalid response payload")), "{err}");
        srv.join().unwrap();

        // 3. Non-finite BF16 (NaN) in payload
        let (mut client, srv) = spawn_mock_sidecar(Duration::from_secs(2), |listener| {
            let (mut conn, _) = listener.accept().unwrap();
            let req = read_req(&mut conn);
            let rsp = VisionResponseHeader {
                req_id: req.req_id,
                num_tokens: 1,
                hidden_dim: 2,
                dtype: DTYPE_BF16,
                elapsed_us: 5,
            };
            conn.write_all(&pack_response_header(rsp).unwrap()).unwrap();
            conn.write_all(&[0x80, 0x3F, 0xC0, 0x7F]).unwrap();
        });
        let err = client.encode_rgb8(&rgb, 14, 14, &stop, &cancelled).unwrap_err();
        assert!(matches!(err, VisionClientError::Protocol(ref m) if m.contains("non-finite BF16")), "{err}");
        srv.join().unwrap();

        // 4. Read timeout when peer accepts but does not respond
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let (mut client, srv) = spawn_mock_sidecar(Duration::from_millis(80), move |listener| {
            let (_conn, _) = listener.accept().unwrap();
            let _ = done_rx.recv();
        });
        let err = client.encode_rgb8(&rgb, 14, 14, &stop, &cancelled).unwrap_err();
        assert!(matches!(err, VisionClientError::Io(_)), "expected I/O timeout, got {err:?}");
        let _ = done_tx.send(());
        srv.join().unwrap();

        // 5. Abort handle unblocks an in-flight stalled read immediately (well before 10 s timeout).
        let (accepted_tx, accepted_rx) = std::sync::mpsc::channel::<()>();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let (mut client, srv) = spawn_mock_sidecar(Duration::from_secs(10), move |listener| {
            let (_conn, _) = listener.accept().unwrap();
            let _ = accepted_tx.send(());
            let _ = done_rx.recv();
        });
        let abort = client.abort_handle();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_for_aborter = stop_flag.clone();
        let aborter = thread::spawn(move || {
            let _ = accepted_rx.recv();
            thread::sleep(Duration::from_millis(20));
            stop_for_aborter.store(true, Ordering::Release);
            abort.abort();
        });
        let t0 = Instant::now();
        let err = client
            .encode_rgb8(&rgb, 14, 14, &stop_flag, &cancelled)
            .unwrap_err();
        assert!(
            matches!(err, VisionClientError::Cancelled),
            "expected Cancelled after abort, got {err:?}"
        );
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "abort must unblock stalled read promptly"
        );
        let _ = done_tx.send(());
        aborter.join().unwrap();
        srv.join().unwrap();
    }
}
