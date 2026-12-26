/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Rank zero's door for a core whose ranks run on separate hosts.
//!
//! Every host runs `flare run` on its own rank's file. Rank zero listens on the rendezvous address
//! and each peer knocks there with its rank, the world size and its file's export identifier; rank
//! zero admits every rank once and only from the same export. Ranks join before loading. The
//! admitted connection first carries the cache capacity every rank allocates, then the transport
//! records the ranks exchange, then confirmation that every peer connected its transport, and
//! finally the coordinated execution protocol.

use std::collections::{BTreeMap, HashMap};
use std::io::{Error as IoError, ErrorKind, Read, Result as IoResult, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::time::{Duration, Instant};

use super::RankStream;
use crate::{Error, ExecutionError, Result};

// Version 5 adds the pre-load automatic concurrency-cap exchange before weight loading.
const MAGIC: &[u8; 8] = b"FLARERV5";
const HELLO_HEADER_LEN: usize = MAGIC.len() + 8;
const ADMITTED: u8 = 0;
const REFUSED: u8 = 1;
const CONNECTED: &[u8] = b"connected";
// Transport records and refusal reasons are small; a larger frame is a protocol error.
const FRAME_LIMIT: usize = 1 << 20;
const HELLO_TIMEOUT: Duration = Duration::from_secs(30);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const RETRY_DELAY: Duration = Duration::from_millis(100);
const CONNECT_RETRY_DELAY: Duration = Duration::from_millis(500);
const ACCEPT_POLL: Duration = Duration::from_millis(50);
const REFUSAL_TIMEOUT: Duration = Duration::from_millis(100);
const MAX_REPORTED_MISSING: usize = 16;
// Post-admission capacity and transport-record exchanges span rank weight loading; keep
// bounded deadlines so a lost or stalled peer fails startup instead of hanging indefinitely.
const EXCHANGE_READ_TIMEOUT: Duration = Duration::from_secs(600);
const EXCHANGE_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

fn failure(message: impl Into<String>) -> Error {
    Error::execution(ExecutionError::Worker, message)
}

fn io(context: &str, error: IoError) -> Error {
    failure(format!("{context}: {error}"))
}

fn validate_world(world: usize) -> Result<u32> {
    if world < 2 {
        return Err(failure("rendezvous requires at least two ranks"));
    }
    u32::try_from(world).map_err(|_| failure("rendezvous world exceeds the protocol limit"))
}

fn validate_rendezvous(world: usize, export_id: &str) -> Result<u32> {
    let world_u32 = validate_world(world)?;
    if export_id.len() > FRAME_LIMIT - HELLO_HEADER_LEN {
        return Err(failure("rendezvous hello exceeds its frame limit"));
    }
    Ok(world_u32)
}

fn deadline_after_from(now: Instant, timeout: Duration) -> Result<Instant> {
    now.checked_add(timeout)
        .ok_or_else(|| failure("rendezvous timeout is too large"))
}

fn deadline_after(timeout: Duration) -> Result<Instant> {
    deadline_after_from(Instant::now(), timeout)
}

fn io_time_left(now: Instant, deadline: Instant) -> IoResult<Duration> {
    let remaining = deadline.saturating_duration_since(now);
    if remaining.is_zero() {
        return Err(IoError::new(
            ErrorKind::TimedOut,
            "rendezvous deadline expired",
        ));
    }
    Ok(remaining)
}

struct FrameIo<'a> {
    stream: &'a mut RankStream,
    deadline: Option<Instant>,
}

impl Read for FrameIo<'_> {
    fn read(&mut self, buf: &mut [u8]) -> IoResult<usize> {
        if let Some(deadline) = self.deadline {
            let remaining = io_time_left(Instant::now(), deadline)?;
            self.stream.set_read_timeout(Some(remaining))?;
        }
        self.stream.read(buf)
    }
}

impl Write for FrameIo<'_> {
    fn write(&mut self, buf: &[u8]) -> IoResult<usize> {
        if let Some(deadline) = self.deadline {
            let remaining = io_time_left(Instant::now(), deadline)?;
            self.stream.set_write_timeout(Some(remaining))?;
        }
        self.stream.write(buf)
    }

    fn flush(&mut self) -> IoResult<()> {
        // Bytes already written by `write_all` are on the socket; do not fail a
        // completed frame (such as ADMITTED) on a post-write clock tick.
        self.stream.flush()
    }
}

fn write_raw_frame_io(stream: &mut impl Write, bytes: &[u8], limit: usize) -> IoResult<()> {
    if bytes.len() > limit {
        return Err(IoError::new(
            ErrorKind::InvalidInput,
            "rendezvous frame exceeds its limit",
        ));
    }
    stream.write_all(&(bytes.len() as u64).to_le_bytes())?;
    stream.write_all(bytes)?;
    stream.flush()
}

fn read_raw_frame_io(stream: &mut impl Read, limit: usize) -> IoResult<Vec<u8>> {
    let mut length = [0u8; 8];
    stream.read_exact(&mut length)?;
    let length = usize::try_from(u64::from_le_bytes(length))
        .ok()
        .filter(|&length| length <= limit)
        .ok_or_else(|| {
            IoError::new(ErrorKind::InvalidData, "rendezvous frame exceeds its limit")
        })?;
    let mut bytes = vec![0u8; length];
    stream.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn write_frame_io(
    stream: &mut RankStream,
    bytes: &[u8],
    deadline: Option<Instant>,
) -> IoResult<()> {
    if bytes.len() > FRAME_LIMIT {
        return Err(IoError::new(
            ErrorKind::InvalidInput,
            "rendezvous frame exceeds its limit",
        ));
    }
    #[cfg(feature = "runtime-core")]
    if let Some(cipher) = stream.cipher_mut() {
        let sealed = cipher.seal(bytes).map_err(|e| {
            IoError::new(
                ErrorKind::InvalidData,
                format!("rendezvous encrypt failed: {e}"),
            )
        })?;
        let mut io_stream = FrameIo { stream, deadline };
        return write_raw_frame_io(
            &mut io_stream,
            &sealed,
            FRAME_LIMIT + super::rank_stream::RankCipher::TAG_LEN,
        );
    }
    let mut io_stream = FrameIo { stream, deadline };
    write_raw_frame_io(&mut io_stream, bytes, FRAME_LIMIT)
}

fn read_frame_io(
    stream: &mut RankStream,
    limit: usize,
    deadline: Option<Instant>,
) -> IoResult<Vec<u8>> {
    let limit = limit.min(FRAME_LIMIT);
    #[cfg(feature = "runtime-core")]
    if stream.is_encrypted() {
        let cipher_limit = limit
            .checked_add(super::rank_stream::RankCipher::TAG_LEN)
            .ok_or_else(|| {
                IoError::new(ErrorKind::InvalidData, "rendezvous frame exceeds its limit")
            })?;
        let ciphertext = {
            let mut io_stream = FrameIo { stream, deadline };
            read_raw_frame_io(&mut io_stream, cipher_limit)?
        };
        let cipher = stream.cipher_mut().unwrap();
        let plaintext = cipher.open(&ciphertext).map_err(|e| {
            IoError::new(
                ErrorKind::InvalidData,
                format!("rendezvous decrypt failed: {e}"),
            )
        })?;
        if plaintext.len() > limit {
            return Err(IoError::new(
                ErrorKind::InvalidData,
                "rendezvous frame exceeds its limit",
            ));
        }
        return Ok(plaintext);
    }
    let mut io_stream = FrameIo { stream, deadline };
    read_raw_frame_io(&mut io_stream, limit)
}

fn write_frame(stream: &mut RankStream, bytes: &[u8]) -> Result<()> {
    write_frame_io(stream, bytes, None).map_err(|e| io("rendezvous write failed", e))
}

fn read_frame(stream: &mut RankStream) -> Result<Vec<u8>> {
    read_frame_io(stream, FRAME_LIMIT, None).map_err(|e| io("rendezvous read failed", e))
}

fn hello(rank: usize, world: usize, export_id: &str) -> Result<Vec<u8>> {
    let world_u32 = validate_rendezvous(world, export_id)?;
    let rank_u32 = u32::try_from(rank)
        .ok()
        .filter(|&r| r != 0 && r < world_u32)
        .ok_or_else(|| failure(format!("rank {rank} is invalid for world {world}")))?;
    let mut bytes = Vec::with_capacity(HELLO_HEADER_LEN + export_id.len());
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&world_u32.to_le_bytes());
    bytes.extend_from_slice(&rank_u32.to_le_bytes());
    bytes.extend_from_slice(export_id.as_bytes());
    Ok(bytes)
}

fn parse_hello(bytes: &[u8]) -> Option<(usize, usize, &str)> {
    let rest = bytes.strip_prefix(MAGIC.as_slice())?;
    if rest.len() < 8 {
        return None;
    }
    let world = u32::from_le_bytes(rest[..4].try_into().ok()?) as usize;
    let rank = u32::from_le_bytes(rest[4..8].try_into().ok()?) as usize;
    Some((rank, world, std::str::from_utf8(&rest[8..]).ok()?))
}

fn validate_peer_hello(
    bytes: &[u8],
    world: usize,
    export_id: &str,
    auth_rank: Option<usize>,
    joined: impl Fn(usize) -> bool,
) -> std::result::Result<usize, String> {
    match parse_hello(bytes) {
        None if bytes.starts_with(b"FLARERV") => {
            Err("incompatible rendezvous protocol; rebuild Flare on every host".to_owned())
        }
        None => Err("not a flare rank".to_owned()),
        Some((_, peer_world, _)) if peer_world != world => Err(format!(
            "its file has {peer_world} ranks, rank zero's has {world}"
        )),
        Some((_, _, peer_export)) if peer_export != export_id => {
            Err("its file comes from a different export than rank zero's".to_owned())
        }
        Some((rank, _, _)) if rank == 0 || rank >= world => Err(format!("rank {rank} is invalid")),
        Some((rank, _, _)) if auth_rank.is_some_and(|expected| expected != rank) => {
            Err(format!("rank {rank} does not match authenticated rank"))
        }
        Some((rank, _, _)) if joined(rank) => Err(format!("rank {rank} already joined")),
        Some((rank, _, _)) => Ok(rank),
    }
}

fn format_missing_ranks(world: usize, peers: &BTreeMap<usize, RankStream>) -> String {
    let total_missing = (world - 1).saturating_sub(peers.len());
    let sample: Vec<usize> = (1..world)
        .filter(|r| !peers.contains_key(r))
        .take(MAX_REPORTED_MISSING)
        .collect();
    if total_missing > sample.len() {
        format!("{sample:?} ({total_missing} total)")
    } else {
        format!("{sample:?}")
    }
}

fn remaining_or_timeout(
    deadline: Instant,
    timeout: Duration,
    world: usize,
    peers: &BTreeMap<usize, RankStream>,
) -> Result<Duration> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        let missing = format_missing_ranks(world, peers);
        return Err(failure(format!(
            "ranks {missing} did not join within {} s",
            timeout.as_secs()
        )));
    }
    Ok(remaining)
}

type Slots<S> = Arc<Mutex<HashMap<u64, S>>>;

fn lock_slots<S>(slots: &Slots<S>) -> MutexGuard<'_, HashMap<u64, S>> {
    slots.lock().unwrap_or_else(|e| e.into_inner())
}

fn take_slots<S>(slots: &Slots<S>) -> HashMap<u64, S> {
    std::mem::take(&mut *lock_slots(slots))
}

struct InFlightGuard<S = TcpStream> {
    slots: Slots<S>,
    id: u64,
}

impl<S> InFlightGuard<S> {
    fn register(slots: &Slots<S>, id: u64, socket: S) -> Self {
        lock_slots(slots).insert(id, socket);
        Self {
            slots: Arc::clone(slots),
            id,
        }
    }
}

impl<S> Drop for InFlightGuard<S> {
    fn drop(&mut self) {
        lock_slots(&self.slots).remove(&self.id);
    }
}

struct ShutdownInFlightOnDrop(Slots<TcpStream>);

impl Drop for ShutdownInFlightOnDrop {
    fn drop(&mut self) {
        for sock in take_slots(&self.0).into_values() {
            let _ = sock.shutdown(Shutdown::Both);
        }
    }
}

struct AcceptedHello {
    origin: SocketAddr,
    auth_rank: Option<usize>,
    bytes: Vec<u8>,
    stream: RankStream,
    guard: InFlightGuard,
}

fn is_transient_accept_error(error: &IoError) -> bool {
    if matches!(
        error.kind(),
        ErrorKind::Interrupted
            | ErrorKind::ConnectionAborted
            | ErrorKind::ConnectionReset
            | ErrorKind::OutOfMemory
    ) {
        return true;
    }
    #[cfg(unix)]
    if matches!(
        error.raw_os_error(),
        Some(
            libc::EMFILE
                | libc::ENFILE
                | libc::ENOBUFS
                | libc::ENOMEM
                | libc::EPROTO
                | libc::ENETDOWN
                | libc::EHOSTUNREACH
                | libc::ENETUNREACH
                | libc::EHOSTDOWN
                | libc::ENOPROTOOPT
                | libc::EOPNOTSUPP
        )
    ) {
        return true;
    }
    #[cfg(target_os = "linux")]
    if matches!(error.raw_os_error(), Some(libc::ENONET)) {
        return true;
    }
    false
}

fn is_retryable_io_kind(kind: ErrorKind) -> bool {
    matches!(
        kind,
        ErrorKind::TimedOut
            | ErrorKind::WouldBlock
            | ErrorKind::UnexpectedEof
            | ErrorKind::ConnectionReset
            | ErrorKind::BrokenPipe
            | ErrorKind::ConnectionAborted
            | ErrorKind::Interrupted
    )
}

#[derive(Debug)]
enum AttemptError {
    Connect,
    Retry,
    Fatal(Error),
}

type AttemptResult<T> = std::result::Result<T, AttemptError>;

fn classify_attempt_io(context: &'static str, error: IoError) -> AttemptError {
    if is_retryable_io_kind(error.kind()) {
        AttemptError::Retry
    } else {
        AttemptError::Fatal(io(context, error))
    }
}

fn target_window(
    now: Instant,
    deadline: Instant,
    targets_left: usize,
) -> Option<(Duration, Instant)> {
    let remaining = deadline.saturating_duration_since(now);
    if remaining.is_zero() {
        return None;
    }
    let divisor = u32::try_from(targets_left).unwrap_or(u32::MAX).max(1);
    let share = (remaining / divisor)
        .max(Duration::from_nanos(1))
        .min(remaining);
    let target_deadline = now.checked_add(share).map_or(deadline, |d| d.min(deadline));
    Some((CONNECT_TIMEOUT.min(share), target_deadline))
}

fn parse_admission_reply(rank: usize, reply: &[u8]) -> Result<()> {
    match reply {
        [ADMITTED] => Ok(()),
        [REFUSED, reason @ ..] => Err(failure(format!(
            "rank zero refused rank {rank}: {}",
            String::from_utf8_lossy(reason)
        ))),
        _ => Err(failure("rank zero's rendezvous reply is malformed")),
    }
}

fn knock_targets<T>(
    address: &str,
    targets: &[SocketAddr],
    timeout: Duration,
    deadline: Instant,
    now: impl Fn() -> Instant,
    mut sleep: impl FnMut(Duration),
    mut attempt: impl FnMut(&SocketAddr, Duration, Instant) -> AttemptResult<T>,
) -> Result<T> {
    if targets.is_empty() {
        return Err(failure(format!(
            "cannot resolve {address}: no socket addresses"
        )));
    }
    let timeout_error = || {
        failure(format!(
            "rank zero did not answer at {address} within {} s",
            timeout.as_secs()
        ))
    };
    loop {
        if deadline.saturating_duration_since(now()).is_zero() {
            return Err(timeout_error());
        }
        let mut had_retry = false;
        for (index, target) in targets.iter().enumerate() {
            let Some((connect_wait, target_deadline)) =
                target_window(now(), deadline, targets.len() - index)
            else {
                return Err(timeout_error());
            };
            match attempt(target, connect_wait, target_deadline) {
                Ok(value) => return Ok(value),
                Err(AttemptError::Connect) => {}
                Err(AttemptError::Retry) => {
                    had_retry = true;
                }
                Err(AttemptError::Fatal(error)) => return Err(error),
            }
        }
        let left = deadline.saturating_duration_since(now());
        if left.is_zero() {
            return Err(timeout_error());
        }
        let delay = if had_retry {
            RETRY_DELAY
        } else {
            CONNECT_RETRY_DELAY
        };
        sleep(delay.min(left));
    }
}

/// Admit ranks 1..world at `address`; returns their streams in rank order.
pub fn accept(
    address: &str,
    world: usize,
    export_id: &str,
    timeout: Duration,
    report: impl FnMut(usize),
) -> Result<Vec<RankStream>> {
    accept_impl(address, world, export_id, timeout, None, report)
}

/// Admit ranks 1..world at `address`, optionally requiring mutual `FLAREAU1` authentication
/// under `token` and encrypting every subsequent frame on the returned streams.
#[cfg(feature = "runtime-core")]
pub fn accept_with_token(
    address: &str,
    world: usize,
    export_id: &str,
    timeout: Duration,
    token: Option<&[u8; 32]>,
    report: impl FnMut(usize),
) -> Result<Vec<RankStream>> {
    accept_impl(address, world, export_id, timeout, token, report)
}

fn accept_impl(
    address: &str,
    world: usize,
    export_id: &str,
    timeout: Duration,
    token: Option<&[u8; 32]>,
    mut report: impl FnMut(usize),
) -> Result<Vec<RankStream>> {
    validate_rendezvous(world, export_id)?;
    let deadline = deadline_after(timeout)?;
    let mut peers: BTreeMap<usize, RankStream> = BTreeMap::new();
    remaining_or_timeout(deadline, timeout, world, &peers)?;

    let listener =
        TcpListener::bind(address).map_err(|e| io(&format!("cannot listen on {address}"), e))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| io("rendezvous listener", e))?;
    let max_in_flight = world.saturating_mul(2).max(16);
    let slots: Slots<TcpStream> = Arc::new(Mutex::new(HashMap::new()));
    let (tx, rx) = mpsc::channel::<AcceptedHello>();
    // Declared after `rx` so unadmitted sockets are shut down before channel teardown.
    let _cleanup = ShutdownInFlightOnDrop(Arc::clone(&slots));
    let mut next_id = 0u64;
    let owned_token = token.copied();

    let mut handle_hello =
        |msg: AcceptedHello, peers: &mut BTreeMap<usize, RankStream>| -> Result<()> {
            let AcceptedHello {
                origin,
                auth_rank,
                bytes,
                mut stream,
                guard,
            } = msg;
            let validated = validate_peer_hello(&bytes, world, export_id, auth_rank, |r| {
                peers.contains_key(&r)
            });
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                drop(guard);
                return Ok(());
            }
            match validated {
                Err(reason) => {
                    eprintln!("Refused a rank from {origin}: {reason}");
                    let mut reply = Vec::with_capacity(1 + reason.len());
                    reply.push(REFUSED);
                    reply.extend_from_slice(reason.as_bytes());
                    let refusal_deadline = Instant::now()
                        .checked_add(REFUSAL_TIMEOUT)
                        .map_or(deadline, |d| d.min(deadline));
                    let _ = write_frame_io(&mut stream, &reply, Some(refusal_deadline));
                    drop(guard);
                }
                Ok(rank) => {
                    if let Err(error) = stream.set_read_timeout(Some(EXCHANGE_READ_TIMEOUT)) {
                        eprintln!("Refused a rank from {origin}: {error}");
                        drop(guard);
                        return Ok(());
                    }
                    let admit_deadline = Instant::now()
                        .checked_add(HELLO_TIMEOUT)
                        .map_or(deadline, |d| d.min(deadline));
                    if write_frame_io(&mut stream, &[ADMITTED], Some(admit_deadline)).is_err() {
                        eprintln!("Refused a rank from {origin}: failed to confirm admission");
                        drop(guard);
                        return Ok(());
                    }
                    stream
                        .set_write_timeout(Some(EXCHANGE_WRITE_TIMEOUT))
                        .map_err(|e| io("rendezvous connection", e))?;
                    drop(guard);
                    peers.insert(rank, stream);
                    report(rank);
                }
            }
            Ok(())
        };

    while peers.len() + 1 < world {
        remaining_or_timeout(deadline, timeout, world, &peers)?;
        while let Ok(msg) = rx.try_recv() {
            handle_hello(msg, &mut peers)?;
            if peers.len() + 1 >= world {
                break;
            }
        }
        if peers.len() + 1 >= world {
            break;
        }
        let available = max_in_flight.saturating_sub(lock_slots(&slots).len());
        let mut accepted_any = false;
        let mut backoff = false;
        for _ in 0..available {
            remaining_or_timeout(deadline, timeout, world, &peers)?;
            match listener.accept() {
                Ok((tcp, origin)) => {
                    accepted_any = true;
                    let Ok(clone) = tcp.try_clone() else {
                        eprintln!("Refused a rank from {origin}: could not track socket");
                        backoff = true;
                        break;
                    };
                    let id = next_id;
                    next_id = next_id.wrapping_add(1);
                    let guard = InFlightGuard::register(&slots, id, clone);
                    let tx = tx.clone();
                    let worker_token = owned_token;
                    let spawned = std::thread::Builder::new()
                        .name("flare-rendezvous-hello".into())
                        .spawn(move || {
                            #[cfg_attr(not(feature = "runtime-core"), allow(unused_mut))]
                            let mut tcp = tcp;
                            if let Err(e) = tcp
                                .set_nonblocking(false)
                                .and_then(|_| tcp.set_nodelay(true))
                            {
                                eprintln!("Refused a rank from {origin}: {e}");
                                return;
                            }
                            let remaining_total =
                                deadline.saturating_duration_since(Instant::now());
                            if remaining_total.is_zero() {
                                return;
                            }
                            let (auth_rank, mut stream) = match worker_token {
                                Some(tok) => {
                                    #[cfg(feature = "runtime-core")]
                                    {
                                        let auth_timeout =
                                            super::DEFAULT_HANDSHAKE_TIMEOUT.min(remaining_total);
                                        match super::authenticate_root(
                                            &mut tcp,
                                            &tok,
                                            world,
                                            auth_timeout,
                                            false,
                                        ) {
                                            Ok((r, cipher)) => {
                                                match RankStream::from_tcp_encrypted(tcp, cipher) {
                                                    Ok(stream) => (Some(r), stream),
                                                    Err(e) => {
                                                        eprintln!(
                                                            "Refused a rank from {origin}: {e}"
                                                        );
                                                        return;
                                                    }
                                                }
                                            }
                                            Err(e) => {
                                                eprintln!(
                                                    "Refused an unauthenticated connection from {origin}: {e}"
                                                );
                                                return;
                                            }
                                        }
                                    }
                                    #[cfg(not(feature = "runtime-core"))]
                                    {
                                        let _ = tok;
                                        unreachable!(
                                            "token authentication requires runtime-core"
                                        )
                                    }
                                }
                                None => (None, RankStream::from(tcp)),
                            };
                            // Re-arm a fresh hello deadline after authentication succeeds so a
                            // slow handshake never squeezes the FLARERV5 hello read.
                            let remaining_after_auth =
                                deadline.saturating_duration_since(Instant::now());
                            if remaining_after_auth.is_zero() {
                                return;
                            }
                            let hello_deadline = Instant::now()
                                .checked_add(HELLO_TIMEOUT)
                                .map_or(deadline, |d| d.min(deadline));
                            let Ok(bytes) =
                                read_frame_io(&mut stream, FRAME_LIMIT, Some(hello_deadline))
                            else {
                                return;
                            };
                            let _ = tx.send(AcceptedHello {
                                origin,
                                auth_rank,
                                bytes,
                                stream,
                                guard,
                            });
                        });
                    if let Err(error) = spawned {
                        eprintln!("Could not start rendezvous worker for {origin}: {error}");
                        backoff = true;
                        break;
                    }
                }
                Err(error) if error.kind() == ErrorKind::WouldBlock => break,
                Err(error) if is_transient_accept_error(&error) => {
                    eprintln!("Transient rendezvous accept error: {error}");
                    backoff = true;
                    break;
                }
                Err(error) => return Err(io("rendezvous accept failed", error)),
            }
        }
        if !accepted_any || backoff {
            let wait = ACCEPT_POLL.min(remaining_or_timeout(deadline, timeout, world, &peers)?);
            match rx.recv_timeout(wait) {
                Ok(msg) => handle_hello(msg, &mut peers)?,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => unreachable!("tx is still held"),
            }
        }
    }
    Ok(peers.into_values().collect())
}

/// Knock on rank zero's rendezvous until admitted or `timeout` passes.
pub fn knock(
    address: &str,
    rank: usize,
    world: usize,
    export_id: &str,
    timeout: Duration,
) -> Result<RankStream> {
    knock_impl(address, rank, world, export_id, timeout, None)
}

/// Knock on rank zero's rendezvous, optionally authenticating mutually under `token` and
/// encrypting every subsequent frame on the returned stream.
#[cfg(feature = "runtime-core")]
pub fn knock_with_token(
    address: &str,
    rank: usize,
    world: usize,
    export_id: &str,
    timeout: Duration,
    token: Option<&[u8; 32]>,
) -> Result<RankStream> {
    knock_impl(address, rank, world, export_id, timeout, token)
}

fn knock_target(
    target: &SocketAddr,
    connect_wait: Duration,
    deadline: Instant,
    rank: usize,
    world: usize,
    token: Option<&[u8; 32]>,
    hello_bytes: &[u8],
) -> AttemptResult<RankStream> {
    #[cfg_attr(not(feature = "runtime-core"), allow(unused_mut))]
    let Ok(mut tcp) = TcpStream::connect_timeout(target, connect_wait) else {
        return Err(AttemptError::Connect);
    };
    #[cfg(not(feature = "runtime-core"))]
    let _ = world;
    if let Err(error) = tcp.set_nodelay(true) {
        return Err(classify_attempt_io("rendezvous connection", error));
    }
    let mut stream = match token {
        Some(tok) => {
            #[cfg(feature = "runtime-core")]
            {
                let auth_remaining = deadline.saturating_duration_since(Instant::now());
                if auth_remaining.is_zero() {
                    return Err(AttemptError::Retry);
                }
                let auth_timeout = super::DEFAULT_HANDSHAKE_TIMEOUT.min(auth_remaining);
                match super::authenticate_peer(&mut tcp, tok, rank, world, auth_timeout) {
                    Ok(cipher) => RankStream::from_tcp_encrypted(tcp, cipher)
                        .map_err(|e| classify_attempt_io("rendezvous connection", e))?,
                    Err(error) => {
                        return Err(classify_attempt_io(
                            "rendezvous authentication failed",
                            error,
                        ));
                    }
                }
            }
            #[cfg(not(feature = "runtime-core"))]
            {
                let _ = tok;
                unreachable!("token authentication requires runtime-core")
            }
        }
        None => RankStream::from(tcp),
    };
    // Re-arm a fresh hello deadline after authentication succeeds, bounded by target deadline.
    let hello_remaining = deadline.saturating_duration_since(Instant::now());
    if hello_remaining.is_zero() {
        return Err(AttemptError::Retry);
    }
    let hello_deadline = Instant::now()
        .checked_add(HELLO_TIMEOUT)
        .map_or(deadline, |d| d.min(deadline));
    write_frame_io(&mut stream, hello_bytes, Some(hello_deadline))
        .map_err(|e| classify_attempt_io("rendezvous write failed", e))?;
    let reply = read_frame_io(&mut stream, FRAME_LIMIT, Some(hello_deadline))
        .map_err(|e| classify_attempt_io("rendezvous read failed", e))?;
    parse_admission_reply(rank, &reply).map_err(AttemptError::Fatal)?;
    stream
        .set_read_timeout(Some(EXCHANGE_READ_TIMEOUT))
        .and_then(|_| stream.set_write_timeout(Some(EXCHANGE_WRITE_TIMEOUT)))
        .map_err(|e| AttemptError::Fatal(io("rendezvous connection", e)))?;
    Ok(stream)
}

fn knock_impl(
    address: &str,
    rank: usize,
    world: usize,
    export_id: &str,
    timeout: Duration,
    token: Option<&[u8; 32]>,
) -> Result<RankStream> {
    let hello_bytes = hello(rank, world, export_id)?;
    let deadline = deadline_after(timeout)?;
    if deadline.saturating_duration_since(Instant::now()).is_zero() {
        return Err(failure(format!(
            "rank zero did not answer at {address} within {} s",
            timeout.as_secs()
        )));
    }
    let targets: Vec<SocketAddr> = address
        .to_socket_addrs()
        .map_err(|e| io(&format!("cannot resolve {address}"), e))?
        .collect();
    knock_targets(
        address,
        &targets,
        timeout,
        deadline,
        Instant::now,
        std::thread::sleep,
        |target, connect_wait, target_deadline| {
            knock_target(
                target,
                connect_wait,
                target_deadline,
                rank,
                world,
                token,
                &hello_bytes,
            )
        },
    )
}

fn encode_capacity((rows, pages): (u64, u64)) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&rows.to_le_bytes());
    bytes[8..].copy_from_slice(&pages.to_le_bytes());
    bytes
}

fn decode_capacity(bytes: &[u8]) -> Result<(u64, u64)> {
    if bytes.len() != 16 {
        return Err(failure("rendezvous cache capacity is malformed"));
    }
    let word = |range: std::ops::Range<usize>| u64::from_le_bytes(bytes[range].try_into().unwrap());
    let capacity = (word(0..8), word(8..16));
    if capacity.0 == 0 || capacity.1 == 0 {
        return Err(failure("rank cache capacity must be positive"));
    }
    Ok(capacity)
}

/// Rank zero: agree on the continuation rows and KV pages every rank allocates, the smallest any
/// rank can back, and send them to each peer. Ranks size from their own free memory, but every
/// rank must hold the same rows and pages: rank zero's scheduler addresses all of them.
pub fn agree_capacity(peers: &mut [RankStream], local: (u64, u64)) -> Result<(u64, u64)> {
    if local.0 == 0 || local.1 == 0 {
        return Err(failure("rank cache capacity must be positive"));
    }
    let mut agreed = local;
    for peer in peers.iter_mut() {
        let (rows, pages) = decode_capacity(&read_frame(peer)?)?;
        agreed = (agreed.0.min(rows), agreed.1.min(pages));
    }
    let encoded = encode_capacity(agreed);
    for peer in peers.iter_mut() {
        write_frame(peer, &encoded)?;
    }
    Ok(agreed)
}

/// A peer: propose the rows and pages this rank can back and receive what every rank allocates.
pub fn propose_capacity(stream: &mut RankStream, local: (u64, u64)) -> Result<(u64, u64)> {
    if local.0 == 0 || local.1 == 0 {
        return Err(failure("rank cache capacity must be positive"));
    }
    write_frame(stream, &encode_capacity(local))?;
    let agreed = decode_capacity(&read_frame(stream)?)?;
    if agreed.0 > local.0 || agreed.1 > local.1 {
        return Err(failure(
            "rank zero agreed on more cache than this rank can back",
        ));
    }
    Ok(agreed)
}

fn device_pool_bytes(count: usize) -> Result<usize> {
    count
        .checked_mul(8)
        .filter(|&length| length <= FRAME_LIMIT)
        .ok_or_else(|| failure("rendezvous device pools exceed the frame limit"))
}

fn encode_device_pools(pools: &[u64]) -> Result<Vec<u8>> {
    let expected_bytes = device_pool_bytes(pools.len())?;
    let mut bytes = Vec::with_capacity(expected_bytes);
    for &size in pools {
        bytes.extend_from_slice(&size.to_le_bytes());
    }
    Ok(bytes)
}

fn decode_device_pools(bytes: &[u8], expected_len: usize) -> Result<Vec<u64>> {
    let expected_bytes = device_pool_bytes(expected_len)?;
    if bytes.len() != expected_bytes {
        return Err(failure("rendezvous device pool sizes are malformed"));
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|chunk| u64::from_le_bytes(chunk.try_into().unwrap()))
        .collect())
}

/// Rank zero: agree on the elementwise minimum byte size of every runtime-sized `DEVICE_POOL`
/// allocation across all ranks, then broadcast the agreed vector to each peer.
pub fn agree_device_pools(peers: &mut [RankStream], local: &[u64]) -> Result<Vec<u64>> {
    device_pool_bytes(local.len())?;
    let mut agreed = local.to_vec();
    for peer in peers.iter_mut() {
        let remote = decode_device_pools(&read_frame(peer)?, local.len())?;
        for (dst, src) in agreed.iter_mut().zip(remote) {
            *dst = (*dst).min(src);
        }
    }
    let encoded = encode_device_pools(&agreed)?;
    for peer in peers.iter_mut() {
        write_frame(peer, &encoded)?;
    }
    Ok(agreed)
}

/// A peer: propose this rank's local `DEVICE_POOL` sizes and receive the cluster-wide minimum.
pub fn propose_device_pools(stream: &mut RankStream, local: &[u64]) -> Result<Vec<u64>> {
    let encoded = encode_device_pools(local)?;
    write_frame(stream, &encoded)?;
    let agreed = decode_device_pools(&read_frame(stream)?, local.len())?;
    if agreed.iter().zip(local).any(|(&a, &l)| a > l) {
        return Err(failure(
            "rank zero agreed on a larger device pool than this rank can back",
        ));
    }
    Ok(agreed)
}

/// Rank zero: agree on the cluster-wide minimum device-VRAM KV page boundary
/// (`0..device_pages` in device memory) across all ranks, then broadcast the agreed count.
pub fn agree_device_pages(peers: &mut [RankStream], local: u64) -> Result<u64> {
    let mut agreed = local;
    for peer in peers.iter_mut() {
        let remote = decode_device_pools(&read_frame(peer)?, 1)?[0];
        agreed = agreed.min(remote);
    }
    let encoded = encode_device_pools(&[agreed])?;
    for peer in peers.iter_mut() {
        write_frame(peer, &encoded)?;
    }
    Ok(agreed)
}

/// A peer: propose this rank's local device-VRAM KV page count and receive the cluster-wide minimum.
pub fn propose_device_pages(stream: &mut RankStream, local: u64) -> Result<u64> {
    write_frame(stream, &encode_device_pools(&[local])?)?;
    let agreed = decode_device_pools(&read_frame(stream)?, 1)?[0];
    if agreed > local {
        return Err(failure(
            "rank zero agreed on more device KV pages than this rank can back",
        ));
    }
    Ok(agreed)
}

fn record_room(world: usize, reserved_payload: usize) -> Result<usize> {
    world
        .checked_mul(8)
        .and_then(|headers| FRAME_LIMIT.checked_sub(headers))
        .and_then(|room| room.checked_sub(reserved_payload))
        .ok_or_else(|| failure("transport records exceed the rendezvous frame limit"))
}

struct EncodedRecords {
    bytes: Vec<u8>,
    root_end: usize,
}

impl EncodedRecords {
    fn encode(max_root_len: usize, others: &[Vec<u8>]) -> Result<Self> {
        let world = others
            .len()
            .checked_add(1)
            .ok_or_else(|| failure("transport records exceed the rendezvous frame limit"))?;
        let room = record_room(world, max_root_len)?;
        let others_payload: usize = others
            .iter()
            .try_fold(0usize, |acc, rec| acc.checked_add(rec.len()))
            .filter(|&sum| sum <= room)
            .ok_or_else(|| failure("transport records exceed the rendezvous frame limit"))?;
        let root_end = 8usize
            .checked_add(max_root_len)
            .ok_or_else(|| failure("transport records exceed the rendezvous frame limit"))?;
        let tail_len = others
            .len()
            .checked_mul(8)
            .and_then(|h| h.checked_add(others_payload))
            .ok_or_else(|| failure("transport records exceed the rendezvous frame limit"))?;
        let mut bytes = Vec::with_capacity(root_end + tail_len);
        bytes.resize(root_end, 0);
        for record in others {
            bytes.extend_from_slice(&(record.len() as u64).to_le_bytes());
            bytes.extend_from_slice(record);
        }
        Ok(Self { bytes, root_end })
    }

    fn with_root(&mut self, root: &[u8]) -> Result<&[u8]> {
        let needed = 8usize
            .checked_add(root.len())
            .filter(|&n| n <= self.root_end)
            .ok_or_else(|| failure("transport records exceed the rendezvous frame limit"))?;
        let start = self.root_end - needed;
        self.bytes[start..start + 8].copy_from_slice(&(root.len() as u64).to_le_bytes());
        self.bytes[start + 8..self.root_end].copy_from_slice(root);
        Ok(&self.bytes[start..])
    }
}

fn gather_records(
    peers: &mut [RankStream],
    local: Vec<u8>,
    max_sent_root_len: usize,
) -> Result<Vec<Vec<u8>>> {
    let mut room = record_room(peers.len() + 1, max_sent_root_len)?;
    let mut records = Vec::with_capacity(peers.len() + 1);
    records.push(local);
    for peer in peers.iter_mut() {
        let record =
            read_frame_io(peer, room, None).map_err(|e| io("rendezvous read failed", e))?;
        room -= record.len();
        records.push(record);
    }
    Ok(records)
}

/// Rank zero: collect every peer's transport record and send all of them, in rank order, to each.
pub fn share_records(peers: &mut [RankStream], local: Vec<u8>) -> Result<Vec<Vec<u8>>> {
    if peers.is_empty() {
        return Ok(vec![local]);
    }
    let root_len = local.len();
    let records = gather_records(peers, local, root_len)?;
    let mut encoded = EncodedRecords::encode(root_len, &records[1..])?;
    let frame = encoded.with_root(&records[0])?;
    for peer in peers.iter_mut() {
        write_frame(peer, frame)?;
    }
    Ok(records)
}

/// Rank zero: like [`share_records`], with a different rank-zero record for each peer.
///
/// `local` holds one entry per rank: entry zero is rank zero's own record, and
/// entry `i + 1` is the record sent to peer `i`. A record that names an address
/// can therefore name the address that peer reaches rank zero on.
pub fn share_records_each(peers: &mut [RankStream], local: Vec<Vec<u8>>) -> Result<Vec<Vec<u8>>> {
    if local.len() != peers.len() + 1 {
        return Err(failure("rank zero prepared records for a different world"));
    }
    let mut local_iter = local.into_iter();
    let own = local_iter.next().unwrap();
    if peers.is_empty() {
        return Ok(vec![own]);
    }
    let per_peer: Vec<Vec<u8>> = local_iter.collect();
    let max_sent_root_len = per_peer.iter().map(Vec::len).max().unwrap_or(0);
    let records = gather_records(peers, own, max_sent_root_len)?;
    let mut encoded = EncodedRecords::encode(max_sent_root_len, &records[1..])?;
    for (root, peer) in per_peer.iter().zip(peers.iter_mut()) {
        let frame = encoded.with_root(root)?;
        write_frame(peer, frame)?;
    }
    Ok(records)
}

/// A peer: send this rank's transport record and receive every rank's.
pub fn exchange_record(
    stream: &mut RankStream,
    local: &[u8],
    world: usize,
) -> Result<Vec<Vec<u8>>> {
    validate_world(world)?;
    record_room(world, local.len())?;
    write_frame(stream, local)?;
    decode(&read_frame(stream)?, world)
}

/// A peer: confirm that its transport is connected; no graph runs until every rank did.
pub fn report_connected(stream: &mut RankStream) -> Result<()> {
    write_frame(stream, CONNECTED)
}

/// Rank zero: wait for every peer's transport.
pub fn await_connected(peers: &mut [RankStream]) -> Result<()> {
    for (index, peer) in peers.iter_mut().enumerate() {
        if read_frame(peer)? != CONNECTED {
            return Err(failure(format!(
                "rank {} did not connect its transport",
                index + 1
            )));
        }
    }
    Ok(())
}

fn decode(mut bytes: &[u8], world: usize) -> Result<Vec<Vec<u8>>> {
    if bytes.len() > FRAME_LIMIT {
        return Err(failure(
            "transport records exceed the rendezvous frame limit",
        ));
    }
    if world > bytes.len() / 8 {
        return Err(failure(
            "rank zero sent transport records for a different world",
        ));
    }
    let mut records = Vec::with_capacity(world);
    for _ in 0..world {
        let (length, rest) = bytes
            .split_first_chunk::<8>()
            .ok_or_else(|| failure("truncated transport records"))?;
        let length = usize::try_from(u64::from_le_bytes(*length))
            .map_err(|_| failure("truncated transport records"))?;
        if rest.len() < length {
            return Err(failure("truncated transport records"));
        }
        records.push(rest[..length].to_vec());
        bytes = &rest[length..];
    }
    if !bytes.is_empty() {
        return Err(failure(
            "rank zero sent transport records for a different world",
        ));
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::io::Cursor;

    #[test]
    fn ranks_join_once_from_one_export_and_exchange_records() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        drop(listener);
        let zero = {
            let address = address.clone();
            std::thread::spawn(move || {
                let mut peers =
                    accept(&address, 3, "export-a", Duration::from_secs(20), |_| {}).unwrap();
                let capacity = agree_capacity(&mut peers, (54, 4096)).unwrap();
                let records = share_records(&mut peers, b"zero".to_vec()).unwrap();
                await_connected(&mut peers).unwrap();
                (capacity, records)
            })
        };
        // A rank from another export is refused, then the real ranks join out of order.
        match knock(&address, 1, 3, "export-b", Duration::from_secs(20)) {
            Err(error) => assert!(error.to_string().contains("different export"), "{error}"),
            Ok(_) => panic!("a rank from another export joined"),
        }
        let joins: Vec<_> = [2usize, 1]
            .into_iter()
            .map(|rank| {
                let address = address.clone();
                std::thread::spawn(move || {
                    let mut stream =
                        knock(&address, rank, 3, "export-a", Duration::from_secs(20)).unwrap();
                    // Every rank allocates the fewest rows and pages any rank can back.
                    let local = [(0, 0), (50, 4352), (60, 3840)][rank];
                    let capacity = propose_capacity(&mut stream, local).unwrap();
                    let records =
                        exchange_record(&mut stream, format!("rank{rank}").as_bytes(), 3).unwrap();
                    report_connected(&mut stream).unwrap();
                    (capacity, records)
                })
            })
            .collect();
        let expected: Vec<Vec<u8>> = vec![b"zero".to_vec(), b"rank1".to_vec(), b"rank2".to_vec()];
        assert_eq!(zero.join().unwrap(), ((50, 3840), expected.clone()));
        for join in joins {
            assert_eq!(join.join().unwrap(), ((50, 3840), expected.clone()));
        }
    }

    #[test]
    fn a_peer_refuses_more_cache_than_it_can_back() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        drop(listener);
        let zero = {
            let address = address.clone();
            std::thread::spawn(move || {
                let mut peers =
                    accept(&address, 2, "export", Duration::from_secs(20), |_| {}).unwrap();
                // A corrupted rank zero answers with more than the peer proposed.
                let _ = read_frame(&mut peers[0]).unwrap();
                write_frame(&mut peers[0], &encode_capacity((64, 4096))).unwrap();
            })
        };
        let mut stream = knock(&address, 1, 2, "export", Duration::from_secs(20)).unwrap();
        let error = propose_capacity(&mut stream, (54, 4096)).unwrap_err();
        assert!(error.to_string().contains("more cache"), "{error}");
        zero.join().unwrap();
    }

    #[test]
    fn cache_negotiation_rejects_malformed_or_invalid_limits() {
        use super::super::rank_stream::test_pair;

        for capacity in [(81, 100), (80, 101), (0, 100), (80, 0)] {
            let (mut root, mut peer) = test_pair().unwrap();
            let sender = std::thread::spawn(move || {
                assert_eq!(
                    decode_capacity(&read_frame(&mut root).unwrap()).unwrap(),
                    (80, 100)
                );
                write_frame(&mut root, &encode_capacity(capacity)).unwrap();
            });
            assert!(propose_capacity(&mut peer, (80, 100)).is_err());
            sender.join().unwrap();
        }
        for capacity in [(0, 100), (80, 0)] {
            assert!(agree_capacity(&mut [], capacity).is_err());
            let (_root, mut peer) = test_pair().unwrap();
            assert!(propose_capacity(&mut peer, capacity).is_err());
        }
        assert!(decode_capacity(&[0; 15]).is_err());
        assert!(decode_capacity(&[0; 17]).is_err());
    }

    #[test]
    fn rendezvous_version_matches_the_capacity_and_fabric_exchange() {
        assert_eq!(
            parse_hello(&hello(1, 2, "export-a").unwrap()),
            Some((1, 2, "export-a"))
        );
        for version in [b"FLARERV1", b"FLARERV2", b"FLARERV3", b"FLARERV4"] {
            let mut old = hello(1, 2, "export-a").unwrap();
            old[..8].copy_from_slice(version);
            assert!(parse_hello(&old).is_none());
        }
    }

    #[test]
    fn admitted_streams_keep_bounded_read_and_write_timeouts() {
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = probe.local_addr().unwrap().to_string();
        drop(probe);
        let target = address.clone();
        let peer = std::thread::spawn(move || {
            knock(&target, 1, 2, "export-timeout", Duration::from_secs(5)).unwrap()
        });
        let accepted = accept(
            &address,
            2,
            "export-timeout",
            Duration::from_secs(5),
            |_| {},
        )
        .unwrap();
        let peer_stream = peer.join().unwrap();
        for stream in [&accepted[0], &peer_stream] {
            let RankStream::Tcp(tcp) = stream else {
                panic!("expected TCP rendezvous stream");
            };
            assert_eq!(tcp.read_timeout().unwrap(), Some(EXCHANGE_READ_TIMEOUT));
            assert_eq!(tcp.write_timeout().unwrap(), Some(EXCHANGE_WRITE_TIMEOUT));
        }

        // Verify a stalled peer fails exchange cleanly once the stream read deadline elapses.
        let (mut root, _silent_peer) = super::super::rank_stream::test_pair().unwrap();
        root.set_read_timeout(Some(Duration::from_millis(50)))
            .unwrap();
        let error = agree_capacity(std::slice::from_mut(&mut root), (80, 100))
            .err()
            .expect("stalled peer must time out instead of hanging");
        assert!(
            error.to_string().contains("rendezvous read failed"),
            "{error}"
        );
    }

    #[test]
    fn device_pools_agree_on_elementwise_minimum_and_reject_oversize_or_mismatch() {
        use super::super::rank_stream::test_pair;

        // 3-rank agreement takes elementwise minimum across all pools, including zero sizes.
        let (r0_p1, mut p1) = test_pair().unwrap();
        let (r0_p2, mut p2) = test_pair().unwrap();
        let mut peers = vec![r0_p1, r0_p2];
        let zero = std::thread::spawn(move || {
            agree_device_pools(&mut peers, &[64 << 30, 8 << 30, 0]).unwrap()
        });
        let h1 = std::thread::spawn(move || {
            propose_device_pools(&mut p1, &[48 << 30, 12 << 30, 4 << 30]).unwrap()
        });
        let h2 = std::thread::spawn(move || {
            propose_device_pools(&mut p2, &[56 << 30, 6 << 30, 0]).unwrap()
        });
        let expected = vec![48 << 30, 6 << 30, 0];
        assert_eq!(zero.join().unwrap(), expected);
        assert_eq!(h1.join().unwrap(), expected);
        assert_eq!(h2.join().unwrap(), expected);

        // Peer rejects rank-zero answer exceeding what the peer proposed.
        let (mut root, mut peer) = test_pair().unwrap();
        let sender = std::thread::spawn(move || {
            let _ = read_frame(&mut root).unwrap();
            write_frame(&mut root, &encode_device_pools(&[64 << 30]).unwrap()).unwrap();
        });
        let err = propose_device_pools(&mut peer, &[32 << 30]).unwrap_err();
        assert!(err.to_string().contains("larger device pool"), "{err}");
        sender.join().unwrap();

        // Rank zero rejects mismatched pool vector length.
        let (mut root, mut peer) = test_pair().unwrap();
        let sender = std::thread::spawn(move || {
            write_frame(
                &mut peer,
                &encode_device_pools(&[16 << 30, 8 << 30]).unwrap(),
            )
            .unwrap();
        });
        let err = agree_device_pools(std::slice::from_mut(&mut root), &[16 << 30]).unwrap_err();
        assert!(err.to_string().contains("malformed"), "{err}");
        sender.join().unwrap();
    }

    #[test]
    fn device_pages_agree_on_cluster_minimum_and_reject_oversize() {
        use super::super::rank_stream::test_pair;

        let (r0_p1, mut p1) = test_pair().unwrap();
        let (r0_p2, mut p2) = test_pair().unwrap();
        let mut peers = vec![r0_p1, r0_p2];
        let zero = std::thread::spawn(move || agree_device_pages(&mut peers, 1024).unwrap());
        let h1 = std::thread::spawn(move || propose_device_pages(&mut p1, 640).unwrap());
        let h2 = std::thread::spawn(move || propose_device_pages(&mut p2, 896).unwrap());
        assert_eq!(zero.join().unwrap(), 640);
        assert_eq!(h1.join().unwrap(), 640);
        assert_eq!(h2.join().unwrap(), 640);

        let (mut root, mut peer) = test_pair().unwrap();
        let sender = std::thread::spawn(move || {
            let _ = read_frame(&mut root).unwrap();
            write_frame(&mut root, &encode_device_pools(&[900]).unwrap()).unwrap();
        });
        let err = propose_device_pages(&mut peer, 640).unwrap_err();
        assert!(err.to_string().contains("more device KV pages"), "{err}");
        sender.join().unwrap();
    }

    #[cfg(feature = "runtime-core")]
    #[test]
    fn authenticated_rendezvous_drops_bad_probes_and_encrypts_exchanges() {
        let token = [0x11u8; 32];
        let wrong_token = [0x22u8; 32];
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = probe.local_addr().unwrap().to_string();
        drop(probe);

        let root_addr = address.clone();
        let zero = std::thread::spawn(move || {
            let mut peers = accept_with_token(
                &root_addr,
                2,
                "export-auth",
                Duration::from_secs(10),
                Some(&token),
                |_| {},
            )
            .unwrap();
            assert!(peers[0].is_encrypted());
            let capacity = agree_capacity(&mut peers, (64, 4096)).unwrap();
            let records = share_records(&mut peers, b"root-rec".to_vec()).unwrap();
            await_connected(&mut peers).unwrap();
            (capacity, records)
        });

        // Wrong-token probe is refused without aborting rank zero's listener.
        let deadline = Instant::now() + Duration::from_secs(5);
        while TcpStream::connect(&address).is_err() {
            assert!(Instant::now() < deadline, "listener never opened");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            knock_with_token(
                &address,
                1,
                2,
                "export-auth",
                Duration::from_secs(2),
                Some(&wrong_token),
            )
            .is_err()
        );

        // Hold a silent TCP probe open before the real peer knocks; concurrent handshakes must
        // admit the legitimate peer promptly instead of blocking for DEFAULT_HANDSHAKE_TIMEOUT.
        let silent_probe = TcpStream::connect(&address).unwrap();

        let started = Instant::now();
        let mut peer_stream = knock_with_token(
            &address,
            1,
            2,
            "export-auth",
            Duration::from_secs(10),
            Some(&token),
        )
        .unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "silent TCP probe head-of-line blocked legitimate peer: {:?}",
            started.elapsed()
        );
        drop(silent_probe);
        assert!(peer_stream.is_encrypted());
        // Oversized plaintext must fail before cipher sealing so the nonce stream stays in sync
        // for subsequent encrypted exchanges.
        let oversize_err = write_frame(&mut peer_stream, &vec![0u8; FRAME_LIMIT + 1]).unwrap_err();
        assert!(
            oversize_err.to_string().contains("frame exceeds its limit"),
            "{oversize_err}"
        );
        let peer_capacity = propose_capacity(&mut peer_stream, (48, 2048)).unwrap();
        let peer_records = exchange_record(&mut peer_stream, b"peer-rec", 2).unwrap();
        report_connected(&mut peer_stream).unwrap();

        let expected = vec![b"root-rec".to_vec(), b"peer-rec".to_vec()];
        assert_eq!(zero.join().unwrap(), ((48, 2048), expected.clone()));
        assert_eq!(peer_capacity, (48, 2048));
        assert_eq!(peer_records, expected);
    }

    #[test]
    fn validation_enforces_world_rank_hello_bytes_and_deadline_bounds() {
        assert!(validate_world(0).is_err());
        assert!(validate_world(1).is_err());
        assert_eq!(validate_world(2).unwrap(), 2);

        for (rank, world) in [(0, 2), (2, 2), (3, 2)] {
            assert!(hello(rank, world, "exp").is_err(), "({rank}, {world})");
        }
        assert_eq!(
            hello(1, 2, "export").unwrap(),
            b"FLARERV5\x02\0\0\0\x01\0\0\0export"
        );
        #[cfg(target_pointer_width = "64")]
        {
            let over_u32 = u32::MAX as usize + 1;
            assert!(validate_world(over_u32).is_err());
            assert!(hello(over_u32, over_u32, "exp").is_err());
        }

        let exact_ascii = "a".repeat(FRAME_LIMIT - HELLO_HEADER_LEN);
        assert_eq!(hello(1, 2, &exact_ascii).unwrap().len(), FRAME_LIMIT);
        let over_ascii = "a".repeat(FRAME_LIMIT - HELLO_HEADER_LEN + 1);
        assert!(hello(1, 2, &over_ascii).is_err());

        // Multibyte UTF-8 export length is checked by byte length, not char count.
        let mut multibyte = "\u{00e9}".repeat((FRAME_LIMIT - HELLO_HEADER_LEN) / 2);
        assert_eq!(hello(1, 2, &multibyte).unwrap().len(), FRAME_LIMIT);
        multibyte.push('x');
        assert!(hello(1, 2, &multibyte).is_err());

        // Truncated headers and invalid UTF-8 fail parsing.
        for len in 0..HELLO_HEADER_LEN {
            assert!(parse_hello(&b"FLARERV5\x02\0\0\0\x01\0\0\0"[..len]).is_none());
        }
        let mut bad_utf8 = hello(1, 2, "ok").unwrap();
        *bad_utf8.last_mut().unwrap() = 0xFF;
        assert!(parse_hello(&bad_utf8).is_none());

        // Public entry points reject invalid world/rank/timeout before touching sockets.
        assert!(accept("127.0.0.1:0", 1, "exp", Duration::from_secs(1), |_| {}).is_err());
        assert!(
            accept(
                "127.0.0.1:0",
                2,
                &over_ascii,
                Duration::from_secs(1),
                |_| {}
            )
            .is_err()
        );
        assert!(accept("127.0.0.1:0", 2, "exp", Duration::ZERO, |_| {}).is_err());
        assert!(knock("127.0.0.1:1", 0, 2, "exp", Duration::from_secs(1)).is_err());
        assert!(knock("127.0.0.1:1", 2, 2, "exp", Duration::from_secs(1)).is_err());
        assert!(knock("127.0.0.1:1", 1, 2, &over_ascii, Duration::from_secs(1)).is_err());
        assert!(knock("127.0.0.1:1", 1, 2, "exp", Duration::ZERO).is_err());
        assert!(deadline_after_from(Instant::now(), Duration::MAX).is_err());
    }

    #[test]
    fn raw_framing_enforces_bounds_and_preserves_typed_io_errors() {
        for size in [0usize, 1, FRAME_LIMIT] {
            let payload = vec![0x5Au8; size];
            let mut wire = Vec::new();
            write_raw_frame_io(&mut wire, &payload, FRAME_LIMIT).unwrap();
            let mut cursor = Cursor::new(wire);
            assert_eq!(
                read_raw_frame_io(&mut cursor, FRAME_LIMIT).unwrap(),
                payload
            );
        }

        let mut exact = Vec::new();
        write_raw_frame_io(&mut exact, b"abc", FRAME_LIMIT).unwrap();
        let mut expected = 3u64.to_le_bytes().to_vec();
        expected.extend_from_slice(b"abc");
        assert_eq!(exact, expected);

        let oversized = vec![0u8; FRAME_LIMIT + 1];
        let mut empty = Vec::new();
        let err = write_raw_frame_io(&mut empty, &oversized, FRAME_LIMIT).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        assert!(empty.is_empty());

        for bad_len in [(FRAME_LIMIT + 1) as u64, 1u64 << 32, u64::MAX] {
            let mut wire = bad_len.to_le_bytes().to_vec();
            wire.extend_from_slice(b"tail");
            let mut cursor = Cursor::new(wire);
            let err = read_raw_frame_io(&mut cursor, FRAME_LIMIT).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidData);
            assert_eq!(cursor.position(), 8);
        }

        let mut short_hdr = Cursor::new(vec![0u8; 7]);
        assert_eq!(
            read_raw_frame_io(&mut short_hdr, FRAME_LIMIT)
                .unwrap_err()
                .kind(),
            ErrorKind::UnexpectedEof
        );
        let mut short_body = 4u64.to_le_bytes().to_vec();
        short_body.extend_from_slice(b"abc");
        let mut cursor = Cursor::new(short_body);
        assert_eq!(
            read_raw_frame_io(&mut cursor, FRAME_LIMIT)
                .unwrap_err()
                .kind(),
            ErrorKind::UnexpectedEof
        );

        let now = Instant::now();
        assert_eq!(
            io_time_left(now, now).unwrap_err().kind(),
            ErrorKind::TimedOut
        );
        assert_eq!(
            io_time_left(now + Duration::from_nanos(1), now)
                .unwrap_err()
                .kind(),
            ErrorKind::TimedOut
        );
        assert_eq!(
            io_time_left(now, now + Duration::from_nanos(1)).unwrap(),
            Duration::from_nanos(1)
        );

        #[cfg(feature = "runtime-core")]
        {
            let tag_limit = FRAME_LIMIT + super::super::rank_stream::RankCipher::TAG_LEN;
            let mut buf = Vec::new();
            write_raw_frame_io(&mut buf, &vec![0u8; tag_limit], tag_limit).unwrap();
            let err = write_raw_frame_io(&mut Vec::new(), &vec![0u8; tag_limit + 1], tag_limit)
                .unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidInput);
        }
    }

    #[test]
    fn knock_targets_shares_budget_retries_transient_io_and_fails_fast_on_fatal() {
        let a1: SocketAddr = "127.0.0.1:10001".parse().unwrap();
        let a2: SocketAddr = "127.0.0.1:10002".parse().unwrap();
        let a3: SocketAddr = "127.0.0.1:10003".parse().unwrap();

        // Empty targets fail immediately without attempting or sleeping.
        let now = Instant::now();
        let called = Cell::new(false);
        let err = knock_targets::<()>(
            "empty:1",
            &[],
            Duration::from_secs(5),
            now + Duration::from_secs(5),
            || now,
            |_| called.set(true),
            |_, _, _| {
                called.set(true);
                Err(AttemptError::Connect)
            },
        )
        .unwrap_err();
        assert!(!called.get());
        assert!(err.to_string().contains("no socket addresses"), "{err}");

        // Fair per-target share and 5s connect cap.
        let start = Instant::now();
        let deadline = start + Duration::from_secs(6);
        assert_eq!(
            target_window(start, deadline, 3),
            Some((Duration::from_secs(2), start + Duration::from_secs(2)))
        );
        let after_one = start + Duration::from_secs(1);
        assert_eq!(
            target_window(after_one, deadline, 2),
            Some((
                Duration::from_millis(2500),
                after_one + Duration::from_millis(2500)
            ))
        );
        assert_eq!(
            target_window(start, start + Duration::from_secs(30), 2),
            Some((CONNECT_TIMEOUT, start + Duration::from_secs(15)))
        );
        assert_eq!(
            target_window(start, start + Duration::from_nanos(1), 4),
            Some((Duration::from_nanos(1), start + Duration::from_nanos(1)))
        );
        assert_eq!(target_window(start, start, 1), None);

        // Expired first attempt prevents attempting subsequent targets.
        let clock = Cell::new(start);
        let mut seen = Vec::new();
        let err = knock_targets::<()>(
            "pair:1",
            &[a1, a2],
            Duration::from_secs(2),
            start + Duration::from_secs(2),
            || clock.get(),
            |_| panic!("must not sleep after deadline"),
            |target, _, _| {
                seen.push(*target);
                clock.set(start + Duration::from_secs(3));
                Err(AttemptError::Retry)
            },
        )
        .unwrap_err();
        assert_eq!(seen, vec![a1]);
        assert!(err.to_string().contains("did not answer"), "{err}");

        // Transient failure moves straight to the next target without sleeping.
        let clock = Cell::new(start);
        let mut sleeps = Vec::new();
        let mut attempts = 0usize;
        let ok = knock_targets(
            "pair:1",
            &[a1, a2, a3],
            Duration::from_secs(6),
            start + Duration::from_secs(6),
            || clock.get(),
            |d| sleeps.push(d),
            |target, _, _| {
                attempts += 1;
                if *target == a1 {
                    Err(AttemptError::Retry)
                } else {
                    Ok(*target)
                }
            },
        )
        .unwrap();
        assert_eq!(ok, a2);
        assert_eq!(attempts, 2);
        assert!(sleeps.is_empty());

        // Retry delays are capped to remaining deadline (40 ms for connect, 25 ms for retry).
        for (err_kind, remain_ms, expected_ms) in [(false, 40u64, 40u64), (true, 25u64, 25u64)] {
            let clock = Cell::new(start);
            let deadline = start + Duration::from_millis(remain_ms);
            let mut sleeps = Vec::new();
            let _ = knock_targets::<()>(
                "cap:1",
                &[a1],
                Duration::from_secs(1),
                deadline,
                || clock.get(),
                |d| {
                    sleeps.push(d);
                    clock.set(clock.get() + d);
                },
                |_, _, _| {
                    if err_kind {
                        Err(AttemptError::Retry)
                    } else {
                        Err(AttemptError::Connect)
                    }
                },
            );
            assert_eq!(sleeps, vec![Duration::from_millis(expected_ms)]);
        }

        // All seven retryable I/O kinds retry and recover; permanent kinds fail after one attempt.
        for kind in [
            ErrorKind::TimedOut,
            ErrorKind::WouldBlock,
            ErrorKind::UnexpectedEof,
            ErrorKind::ConnectionReset,
            ErrorKind::BrokenPipe,
            ErrorKind::ConnectionAborted,
            ErrorKind::Interrupted,
        ] {
            let clock = Cell::new(start);
            let mut tries = 0usize;
            let val = knock_targets(
                "retry:1",
                &[a1],
                Duration::from_secs(5),
                start + Duration::from_secs(5),
                || clock.get(),
                |d| clock.set(clock.get() + d),
                |_, _, _| {
                    tries += 1;
                    if tries == 1 {
                        Err(classify_attempt_io("ctx", IoError::new(kind, "transient")))
                    } else {
                        Ok(tries)
                    }
                },
            )
            .unwrap();
            assert_eq!(val, 2, "kind={kind:?}");
        }
        for kind in [
            ErrorKind::InvalidData,
            ErrorKind::InvalidInput,
            ErrorKind::PermissionDenied,
            ErrorKind::WriteZero,
            ErrorKind::Other,
        ] {
            let mut tries = 0usize;
            let err = knock_targets::<()>(
                "fatal:1",
                &[a1],
                Duration::from_secs(5),
                start + Duration::from_secs(5),
                || start,
                |_| panic!("permanent error must not sleep"),
                |_, _, _| {
                    tries += 1;
                    Err(classify_attempt_io("ctx", IoError::new(kind, "permanent")))
                },
            );
            assert!(err.is_err());
            assert_eq!(tries, 1, "kind={kind:?}");
        }
    }

    #[test]
    fn knock_retries_after_post_connect_drop_and_fails_fast_on_refusal() {
        // Real loopback: first connection drops after reading hello; second admits cleanly.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let server = std::thread::spawn(move || {
            // Attempt 1: read hello length and drop without replying (UnexpectedEof on peer).
            let (mut first, _) = listener.accept().unwrap();
            let mut len = [0u8; 8];
            first.read_exact(&mut len).unwrap();
            drop(first);

            // Attempt 2: read full hello and send ADMITTED.
            let (second, _) = listener.accept().unwrap();
            let mut stream = RankStream::from(second);
            let bytes = read_frame(&mut stream).unwrap();
            assert_eq!(parse_hello(&bytes), Some((1, 2, "export-retry")));
            write_frame(&mut stream, &[ADMITTED]).unwrap();
            stream
        });

        let mut peer = knock(&address, 1, 2, "export-retry", Duration::from_secs(5)).unwrap();
        let mut root = server.join().unwrap();
        write_frame(&mut peer, b"ping").unwrap();
        assert_eq!(read_frame(&mut root).unwrap(), b"ping");

        // Admission reply parser and hello validator edge cases.
        assert!(parse_admission_reply(1, &[ADMITTED]).is_ok());
        for bad in [&[][..], &[ADMITTED, 0][..], &[2][..], &[255][..]] {
            assert!(parse_admission_reply(1, bad).is_err(), "{bad:?}");
        }
        assert!(
            parse_admission_reply(1, &[REFUSED])
                .unwrap_err()
                .to_string()
                .contains("refused rank 1")
        );
        assert!(
            parse_admission_reply(1, &[REFUSED, b'n', b'o'])
                .unwrap_err()
                .to_string()
                .contains("no")
        );

        let good = hello(1, 3, "exp-ok").unwrap();
        assert_eq!(
            validate_peer_hello(&good, 3, "exp-ok", Some(1), |_| false).unwrap(),
            1
        );
        assert!(validate_peer_hello(&good, 2, "exp-ok", None, |_| false).is_err());
        assert!(validate_peer_hello(&good, 3, "exp-other", None, |_| false).is_err());
        assert!(validate_peer_hello(&good, 3, "exp-ok", Some(2), |_| false).is_err());
        assert!(validate_peer_hello(&good, 3, "exp-ok", None, |r| r == 1).is_err());
        let mut old = good.clone();
        old[..8].copy_from_slice(b"FLARERV4");
        assert!(
            validate_peer_hello(&old, 3, "exp-ok", None, |_| false)
                .unwrap_err()
                .contains("incompatible rendezvous protocol")
        );
    }

    #[test]
    fn in_flight_guard_lifecycle_poison_recovery_and_accept_error_policy() {
        // Queued hello retains its in-flight slot until handled and dropped.
        let slots: Slots<u8> = Arc::new(Mutex::new(HashMap::new()));
        let guard = InFlightGuard::register(&slots, 7, 42u8);
        let (tx, rx) = mpsc::channel();
        tx.send(guard).unwrap();
        assert_eq!(lock_slots(&slots).get(&7), Some(&42));
        let received = rx.try_recv().unwrap();
        assert_eq!(lock_slots(&slots).get(&7), Some(&42));
        drop(received);
        assert!(lock_slots(&slots).is_empty());

        // Failed channel send and dropped unstarted closure both release slots.
        let guard = InFlightGuard::register(&slots, 8, 99u8);
        drop(rx);
        assert!(tx.send(guard).is_err());
        assert!(lock_slots(&slots).is_empty());

        let guard = InFlightGuard::register(&slots, 9, 11u8);
        let closure = move || {
            let _g = guard;
        };
        assert_eq!(lock_slots(&slots).len(), 1);
        drop(closure);
        assert!(lock_slots(&slots).is_empty());

        // Cleanup takes only unadmitted entries, and late guard drops stay safe.
        let g1 = InFlightGuard::register(&slots, 1, 1u8);
        let g2 = InFlightGuard::register(&slots, 2, 2u8);
        let g3 = InFlightGuard::register(&slots, 3, 3u8);
        drop(g2);
        let taken = take_slots(&slots);
        assert_eq!(taken.len(), 2);
        assert_eq!(taken.get(&1), Some(&1));
        assert_eq!(taken.get(&3), Some(&3));
        drop(g1);
        drop(g3);
        assert!(lock_slots(&slots).is_empty());

        // Poisoned mutex recovers cleanly during registration, drop, and cleanup.
        let poisoned: Slots<u8> = Arc::new(Mutex::new(HashMap::new()));
        let cloned = Arc::clone(&poisoned);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _lock = cloned.lock().unwrap();
            panic!("poison slots");
        }));
        assert!(poisoned.is_poisoned());
        let gp = InFlightGuard::register(&poisoned, 5, 55u8);
        assert_eq!(lock_slots(&poisoned).get(&5), Some(&55));
        drop(gp);
        assert!(take_slots(&poisoned).is_empty());

        // Transient vs fatal accept error policy.
        for kind in [
            ErrorKind::Interrupted,
            ErrorKind::ConnectionAborted,
            ErrorKind::ConnectionReset,
            ErrorKind::OutOfMemory,
        ] {
            assert!(is_transient_accept_error(&IoError::new(kind, "transient")));
        }
        #[cfg(unix)]
        for errno in [
            libc::EMFILE,
            libc::ENFILE,
            libc::ENOBUFS,
            libc::ENOMEM,
            libc::EPROTO,
            libc::ENETDOWN,
            libc::EHOSTUNREACH,
            libc::ENETUNREACH,
            libc::EHOSTDOWN,
            libc::ENOPROTOOPT,
            libc::EOPNOTSUPP,
        ] {
            assert!(is_transient_accept_error(&IoError::from_raw_os_error(
                errno
            )));
        }
        #[cfg(target_os = "linux")]
        assert!(is_transient_accept_error(&IoError::from_raw_os_error(
            libc::ENONET
        )));
        for kind in [
            ErrorKind::WouldBlock,
            ErrorKind::InvalidInput,
            ErrorKind::PermissionDenied,
        ] {
            assert!(!is_transient_accept_error(&IoError::new(
                kind,
                "not transient"
            )));
        }
    }

    #[test]
    fn record_encoding_decoding_and_collective_boundaries_fail_closed() {
        // Record budgets include every 8-byte length prefix and prevent overflow.
        assert_eq!(record_room(2, FRAME_LIMIT - 16).unwrap(), 0);
        assert!(record_room(2, FRAME_LIMIT - 15).is_err());
        assert_eq!(record_room(FRAME_LIMIT / 8, 0).unwrap(), 0);
        assert!(record_room(FRAME_LIMIT / 8 + 1, 0).is_err());
        assert!(record_room(usize::MAX, 0).is_err());

        // Round-trip empty and nonempty records in rank order.
        let others = vec![Vec::new(), b"two".to_vec()];
        let mut encoded = EncodedRecords::encode(4, &others).unwrap();
        let frame = encoded.with_root(b"zero").unwrap();
        assert_eq!(
            decode(frame, 3).unwrap(),
            vec![b"zero".to_vec(), Vec::new(), b"two".to_vec()]
        );

        // Per-peer root variants preserve the shared peer tail without copying peers.
        let peer_tail = vec![b"p1".to_vec(), b"p2".to_vec()];
        let mut shared = EncodedRecords::encode(9, &peer_tail).unwrap();
        for root in [&b"x"[..], &b"long-root"[..], &b""[..]] {
            let f = shared.with_root(root).unwrap();
            assert_eq!(
                decode(f, 3).unwrap(),
                vec![root.to_vec(), b"p1".to_vec(), b"p2".to_vec()]
            );
        }

        // Decoder rejects truncated prefixes, unrepresentable lengths, short payloads,
        // world mismatch, and trailing data.
        for prefix_len in 1..8 {
            assert!(decode(&vec![0u8; prefix_len], 1).is_err());
        }
        for bad_len in [u64::MAX, 1u64 << 32] {
            assert!(decode(&bad_len.to_le_bytes(), 1).is_err());
        }
        let mut short_payload = 4u64.to_le_bytes().to_vec();
        short_payload.extend_from_slice(b"abc");
        assert!(decode(&short_payload, 1).is_err());

        let mut two = EncodedRecords::encode(1, &[b"b".to_vec()]).unwrap();
        let two_bytes = two.with_root(b"a").unwrap().to_vec();
        assert!(decode(&two_bytes, 1).is_err());
        assert!(decode(&two_bytes, 3).is_err());
        let mut with_extra = two_bytes.clone();
        with_extra.push(0);
        assert!(decode(&with_extra, 2).is_err());
        let mut with_extra_rec = two_bytes;
        with_extra_rec.extend_from_slice(&0u64.to_le_bytes());
        assert!(decode(&with_extra_rec, 2).is_err());

        // Empty-peer collectives preserve local values; share_records_each validates length.
        assert_eq!(agree_capacity(&mut [], (4, 8)).unwrap(), (4, 8));
        assert_eq!(agree_device_pools(&mut [], &[0, 16]).unwrap(), vec![0, 16]);
        assert_eq!(agree_device_pools(&mut [], &[]).unwrap(), Vec::<u64>::new());
        assert_eq!(agree_device_pages(&mut [], 0).unwrap(), 0);
        assert_eq!(
            share_records(&mut [], b"solo".to_vec()).unwrap(),
            vec![b"solo".to_vec()]
        );
        assert_eq!(
            share_records_each(&mut [], vec![b"solo".to_vec()]).unwrap(),
            vec![b"solo".to_vec()]
        );
        assert!(share_records_each(&mut [], Vec::new()).is_err());
        assert!(share_records_each(&mut [], vec![vec![], vec![]]).is_err());
        assert!(await_connected(&mut []).is_ok());

        // Per-peer budget preflight uses largest transmitted root variant.
        let (mut root, _peer) = super::super::rank_stream::test_pair().unwrap();
        let huge = vec![0u8; FRAME_LIMIT];
        assert!(
            share_records_each(std::slice::from_mut(&mut root), vec![b"own".to_vec(), huge])
                .is_err()
        );
        assert!(exchange_record(&mut root, b"x", 1).is_err());
        assert!(exchange_record(&mut root, &vec![0u8; FRAME_LIMIT], 2).is_err());

        // Device pool encoding enforces FRAME_LIMIT and rejects count overflow.
        assert_eq!(device_pool_bytes(0).unwrap(), 0);
        assert_eq!(device_pool_bytes(FRAME_LIMIT / 8).unwrap(), FRAME_LIMIT);
        assert!(device_pool_bytes(FRAME_LIMIT / 8 + 1).is_err());
        assert!(device_pool_bytes(usize::MAX).is_err());
        assert!(encode_device_pools(&[]).unwrap().is_empty());
        assert!(decode_device_pools(&[], 0).unwrap().is_empty());
    }
}
