/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! An encrypted, mutually authenticated session between two identities over TCP.
//!
//! Handshake (three messages):
//!
//! 1. Initiator: `FLAREFLT` magic, protocol version, ephemeral X25519 public key.
//! 2. Responder: its ephemeral X25519 public key, then one record encrypted under the
//!    responder-to-initiator key carrying its Ed25519 public key and a signature over the
//!    transcript so far.
//! 3. Initiator: one record under the initiator-to-responder key carrying its Ed25519 public key
//!    and a signature over the transcript including message 2.
//!
//! Session keys come from HKDF-SHA256 over the X25519 shared secret, salted with the hash of the
//! two ephemeral messages; each direction has its own ChaCha20-Poly1305 key and a counter nonce.
//! Each party signs the transcript, so a party that relays the connection cannot present either
//! identity. Identities travel only encrypted. The handshake hash, the SHA-256 of every
//! handshake byte, is the channel binding that pairing proofs include.
//!
//! Records are `u16` big-endian length plus ciphertext of at most 65535 bytes, so a record
//! carries at most 65519 plaintext bytes. A frame is a tag byte, a little-endian `u64` body
//! length, and the body; its header starts a record and the body spans as many records as it
//! needs, so a frame of many gigabytes streams without buffering.

use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, TcpStream};
use std::time::{Duration, Instant};

use ring::aead::{self, Aad, LessSafeKey, Nonce, UnboundKey};
use ring::agreement::{self, EphemeralPrivateKey, X25519};
use ring::digest::{Context, SHA256};
use ring::hkdf;

use super::identity::{Key, PublicKey};
use super::{Failure, PROTOCOL_VERSION, frame};

const MAGIC: &[u8; 8] = b"FLAREFLT";
const RECORD_LIMIT: usize = 65535;
const TAG_LEN: usize = 16;
/// Plaintext a record carries.
pub const RECORD_PLAINTEXT: usize = RECORD_LIMIT - TAG_LEN;
const HEADER_LEN: usize = 9;
/// Bodies read whole with [`Session::read_frame`] may not exceed this.
pub const FRAME_LIMIT: u64 = 1 << 20;
/// Pre-auth JSON bodies (`HELLO` and `PAIR`) are bounded below [`FRAME_LIMIT`].
pub const PREAUTH_FRAME_LIMIT: u64 = 128 * 1024;
/// Initial capacity of [`Session::read_body`]; larger bodies grow as authenticated records arrive.
const READ_BODY_INITIAL_CAP: u64 = 16 * 1024;
pub(crate) const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);

struct Len(usize);
impl hkdf::KeyType for Len {
    fn len(&self) -> usize {
        self.0
    }
}

struct Direction {
    key: LessSafeKey,
    counter: u64,
}

impl Direction {
    fn new(key: &[u8]) -> Result<Self, Failure> {
        Ok(Self {
            key: LessSafeKey::new(
                UnboundKey::new(&aead::CHACHA20_POLY1305, key).map_err(|_| "bad session key")?,
            ),
            counter: 0,
        })
    }

    fn nonce(&mut self) -> Result<Nonce, Failure> {
        let mut bytes = [0u8; aead::NONCE_LEN];
        bytes[4..].copy_from_slice(&self.counter.to_be_bytes());
        self.counter = self
            .counter
            .checked_add(1)
            .ok_or("session nonce space exhausted")?;
        Ok(Nonce::assume_unique_for_key(bytes))
    }

    fn seal(&mut self, plaintext: &[u8]) -> Result<Vec<u8>, Failure> {
        let mut buffer = plaintext.to_vec();
        let nonce = self.nonce()?;
        self.key
            .seal_in_place_append_tag(nonce, Aad::empty(), &mut buffer)
            .map_err(|_| "record encryption failed")?;
        Ok(buffer)
    }

    fn open(&mut self, mut ciphertext: Vec<u8>) -> Result<Vec<u8>, Failure> {
        let nonce = self.nonce()?;
        let length = self
            .key
            .open_in_place(nonce, Aad::empty(), &mut ciphertext)
            .map_err(|_| "record authentication failed")?
            .len();
        ciphertext.truncate(length);
        Ok(ciphertext)
    }
}

/// Which side of the handshake this session took.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    Initiator,
    Responder,
}

pub struct Session {
    stream: TcpStream,
    send: Direction,
    receive: Direction,
    remote: PublicKey,
    handshake_hash: [u8; 32],
    role: Role,
    /// Decrypted bytes of the record that carried the current frame header, not yet consumed.
    pending: Vec<u8>,
    /// Body bytes of the current frame not yet consumed.
    remaining: u64,
    /// A failed streaming write must close the connection, never append another frame.
    incomplete_write: bool,
    /// Cumulative wall-clock deadline covering the handshake and pre-authorization reads/writes.
    auth_deadline: Option<Instant>,
}

fn io_error(context: &str, error: io::Error) -> Failure {
    format!("{context}: {error}").into()
}

fn deadline_after(timeout: Duration) -> Result<Instant, Failure> {
    Instant::now()
        .checked_add(timeout)
        .ok_or_else(|| "session timeout overflows clock".into())
}

fn remaining_until(deadline: Instant, context: &str) -> Result<Duration, Failure> {
    remaining_until_from(Instant::now(), deadline, context)
}

fn remaining_until_from(
    now: Instant,
    deadline: Instant,
    context: &str,
) -> Result<Duration, Failure> {
    let remaining = deadline.saturating_duration_since(now);
    if remaining.is_zero() {
        return Err(format!("{context}: deadline exceeded").into());
    }
    Ok(remaining)
}

fn attempt_budget(remaining: Duration, attempts_left: usize) -> Duration {
    let divisor = u32::try_from(attempts_left).unwrap_or(u32::MAX).max(1);
    (remaining / divisor)
        .max(Duration::from_nanos(1))
        .min(remaining)
}

fn read_exact_deadline(
    stream: &mut TcpStream,
    buf: &mut [u8],
    deadline: Option<Instant>,
    context: &str,
) -> Result<(), Failure> {
    let Some(deadline) = deadline else {
        return stream.read_exact(buf).map_err(|e| io_error(context, e));
    };
    let mut read = 0;
    while read < buf.len() {
        let remaining = remaining_until(deadline, context)?;
        stream
            .set_read_timeout(Some(remaining))
            .map_err(|e| io_error(context, e))?;
        match stream.read(&mut buf[read..]) {
            Ok(0) => {
                return Err(io_error(
                    context,
                    io::Error::new(io::ErrorKind::UnexpectedEof, "failed to fill whole buffer"),
                ));
            }
            Ok(n) => read += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                return Err(format!("{context}: deadline exceeded").into());
            }
            Err(e) => return Err(io_error(context, e)),
        }
    }
    Ok(())
}

fn write_all_deadline(
    stream: &mut TcpStream,
    buf: &[u8],
    deadline: Option<Instant>,
    context: &str,
) -> Result<(), Failure> {
    let Some(deadline) = deadline else {
        return stream.write_all(buf).map_err(|e| io_error(context, e));
    };
    let mut written = 0;
    while written < buf.len() {
        let remaining = remaining_until(deadline, context)?;
        stream
            .set_write_timeout(Some(remaining))
            .map_err(|e| io_error(context, e))?;
        match stream.write(&buf[written..]) {
            Ok(0) => {
                return Err(io_error(
                    context,
                    io::Error::new(io::ErrorKind::WriteZero, "failed to write whole buffer"),
                ));
            }
            Ok(n) => written += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                return Err(format!("{context}: deadline exceeded").into());
            }
            Err(e) => return Err(io_error(context, e)),
        }
    }
    Ok(())
}

fn write_record(
    stream: &mut TcpStream,
    ciphertext: &[u8],
    deadline: Option<Instant>,
) -> Result<(), Failure> {
    let length = u16::try_from(ciphertext.len())
        .map_err(|_| Failure::from("session record exceeds maximum length"))?;
    write_all_deadline(
        stream,
        &length.to_be_bytes(),
        deadline,
        "session write failed",
    )?;
    write_all_deadline(stream, ciphertext, deadline, "session write failed")
}

fn read_record(stream: &mut TcpStream, deadline: Option<Instant>) -> Result<Vec<u8>, Failure> {
    let mut length = [0u8; 2];
    read_exact_deadline(stream, &mut length, deadline, "session read failed")?;
    let mut ciphertext = vec![0u8; u16::from_be_bytes(length) as usize];
    read_exact_deadline(stream, &mut ciphertext, deadline, "session read failed")?;
    Ok(ciphertext)
}

/// Both directions' keys from the shared secret and the transcript of the ephemeral messages.
fn derive(shared: &[u8], transcript: &[u8]) -> Result<([u8; 32], [u8; 32]), Failure> {
    let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, transcript).extract(shared);
    let mut i2r = [0u8; 32];
    let mut r2i = [0u8; 32];
    prk.expand(&[b"flare-fleet initiator"], Len(32))
        .and_then(|okm| okm.fill(&mut i2r))
        .map_err(|_| "key derivation failed")?;
    prk.expand(&[b"flare-fleet responder"], Len(32))
        .and_then(|okm| okm.fill(&mut r2i))
        .map_err(|_| "key derivation failed")?;
    Ok((i2r, r2i))
}

fn transcript_hash(parts: &[&[u8]]) -> [u8; 32] {
    let mut context = Context::new(&SHA256);
    for part in parts {
        context.update(part);
    }
    context.finish().as_ref().try_into().unwrap()
}

fn authenticate(identity: &[u8], transcript: &[u8; 32], label: &[u8]) -> Vec<u8> {
    [label, transcript, identity].concat()
}

/// What a party proves in its authentication record: its public key and a signature over the
/// labelled transcript.
fn proof(key: &Key, transcript: &[u8; 32], label: &[u8]) -> Vec<u8> {
    let public = key.public();
    let message = authenticate(public.as_bytes(), transcript, label);
    [public.as_bytes().as_slice(), &key.sign(&message)].concat()
}

fn verify_proof(record: &[u8], transcript: &[u8; 32], label: &[u8]) -> Result<PublicKey, Failure> {
    if record.len() != 96 {
        return Err("malformed authentication record".into());
    }
    let public = PublicKey::from_bytes(&record[..32])?;
    public
        .verify(
            &authenticate(public.as_bytes(), transcript, label),
            &record[32..],
        )
        .map_err(|_| "peer authentication failed")?;
    Ok(public)
}

impl Session {
    /// Connect only through the selected fabric address; never retry on management Ethernet.
    pub fn connect_from(local: Ipv4Addr, remote: SocketAddrV4, key: &Key) -> Result<Self, Failure> {
        let socket = socket2::Socket::new(
            socket2::Domain::IPV4,
            socket2::Type::STREAM,
            Some(socket2::Protocol::TCP),
        )?;
        socket.bind(&SocketAddr::V4(SocketAddrV4::new(local, 0)).into())?;
        socket
            .connect_timeout(&SocketAddr::V4(remote).into(), Duration::from_secs(10))
            .map_err(|e| format!("cannot reach fabric agent {remote} from {local}: {e}"))?;
        let stream: TcpStream = socket.into();
        stream.set_write_timeout(Some(Duration::from_secs(120)))?;
        let mut session = Self::initiate(stream, key)?;
        session.transfer_timeout()?;
        Ok(session)
    }

    pub fn transfer_timeout(&mut self) -> Result<(), Failure> {
        self.auth_deadline = None;
        self.stream
            .set_read_timeout(Some(Duration::from_secs(120)))?;
        self.stream
            .set_write_timeout(Some(Duration::from_secs(120)))?;
        Ok(())
    }

    pub fn addresses(&self) -> Result<(SocketAddr, SocketAddr), Failure> {
        Ok((self.stream.local_addr()?, self.stream.peer_addr()?))
    }

    /// Set both read and write timeouts on the underlying TCP stream.
    pub(crate) fn set_io_timeout(&self, timeout: Option<Duration>) -> Result<(), Failure> {
        self.stream.set_read_timeout(timeout)?;
        self.stream.set_write_timeout(timeout)?;
        Ok(())
    }

    /// Arm or clear the cumulative wall-clock deadline used by frame reads and writes.
    pub(crate) fn set_auth_deadline(&mut self, deadline: Option<Instant>) {
        self.auth_deadline = deadline;
    }

    /// Open a session to `address` as the initiator.
    pub fn connect(address: &str, key: &Key) -> Result<Self, Failure> {
        Self::connect_with_timeouts(address, key, Duration::from_secs(10), HANDSHAKE_TIMEOUT)
    }

    /// Open a session to `address` with one cumulative deadline spanning TCP connect and handshake.
    pub(crate) fn connect_with_timeout(
        address: &str,
        key: &Key,
        timeout: Duration,
    ) -> Result<Self, Failure> {
        let deadline = deadline_after(timeout)?;
        let stream = Self::connect_tcp(address, deadline)?;
        let _ = remaining_until(deadline, "handshake timed out")?;
        Self::initiate_with_deadline(stream, key, deadline)
    }

    fn connect_with_timeouts(
        address: &str,
        key: &Key,
        connect_timeout: Duration,
        handshake_timeout: Duration,
    ) -> Result<Self, Failure> {
        let connect_deadline = deadline_after(connect_timeout)?;
        let stream = Self::connect_tcp(address, connect_deadline)?;
        Self::initiate_with_timeout(stream, key, handshake_timeout)
    }

    fn connect_tcp(address: &str, deadline: Instant) -> Result<TcpStream, Failure> {
        let addrs: Vec<SocketAddr> = address
            .to_socket_addrs()
            .map_err(|e| format!("cannot resolve {address}: {e}"))?
            .collect();
        Self::connect_addrs(&addrs, address, deadline)
    }

    fn connect_addrs(
        addrs: &[SocketAddr],
        address: &str,
        deadline: Instant,
    ) -> Result<TcpStream, Failure> {
        Self::connect_addrs_with(
            addrs,
            address,
            deadline,
            Instant::now,
            TcpStream::connect_timeout,
        )
    }

    fn connect_addrs_with<N, F>(
        addrs: &[SocketAddr],
        address: &str,
        deadline: Instant,
        mut now: N,
        mut connect: F,
    ) -> Result<TcpStream, Failure>
    where
        N: FnMut() -> Instant,
        F: FnMut(&SocketAddr, Duration) -> io::Result<TcpStream>,
    {
        if addrs.is_empty() {
            return Err(format!("cannot resolve {address}").into());
        }
        let context = format!("cannot reach flare agent at {address}");
        let mut last_error = None;
        for (idx, &addr) in addrs.iter().enumerate() {
            let remaining = remaining_until_from(now(), deadline, &context)?;
            let budget = attempt_budget(remaining, addrs.len() - idx);
            match connect(&addr, budget) {
                Ok(stream) => return Ok(stream),
                Err(error) => last_error = Some(error),
            }
        }
        let error = last_error.expect("non-empty address list attempted");
        Err(format!("{context}: {error}").into())
    }

    pub fn initiate(stream: TcpStream, key: &Key) -> Result<Self, Failure> {
        Self::initiate_with_timeout(stream, key, HANDSHAKE_TIMEOUT)
    }

    fn initiate_with_timeout(
        stream: TcpStream,
        key: &Key,
        timeout: Duration,
    ) -> Result<Self, Failure> {
        let deadline = deadline_after(timeout)?;
        Self::initiate_with_deadline(stream, key, deadline)
    }

    fn initiate_with_deadline(
        mut stream: TcpStream,
        key: &Key,
        deadline: Instant,
    ) -> Result<Self, Failure> {
        stream.set_nodelay(true)?;
        let deadline = Some(deadline);
        let rng = ring::rand::SystemRandom::new();
        let ephemeral = EphemeralPrivateKey::generate(&X25519, &rng).map_err(|_| "no entropy")?;
        let mine = ephemeral
            .compute_public_key()
            .map_err(|_| "bad ephemeral key")?;
        let message1 = [
            MAGIC.as_slice(),
            &PROTOCOL_VERSION.to_le_bytes(),
            mine.as_ref(),
        ]
        .concat();
        write_all_deadline(&mut stream, &message1, deadline, "handshake write failed")?;
        let mut theirs = [0u8; 32];
        read_exact_deadline(&mut stream, &mut theirs, deadline, "handshake read failed")?;
        let shared = agreement::agree_ephemeral(
            ephemeral,
            &agreement::UnparsedPublicKey::new(&X25519, &theirs),
            |secret| secret.to_vec(),
        )
        .map_err(|_| "key agreement failed")?;
        let ephemerals = transcript_hash(&[&message1, &theirs]);
        let (i2r, r2i) = derive(&shared, &ephemerals)?;
        let mut send = Direction::new(&i2r)?;
        let mut receive = Direction::new(&r2i)?;
        let record2 = read_record(&mut stream, deadline)?;
        let remote = verify_proof(&receive.open(record2.clone())?, &ephemerals, b"responder")?;
        let transcript = transcript_hash(&[&message1, &theirs, &record2]);
        let record3 = send.seal(&proof(key, &transcript, b"initiator"))?;
        write_record(&mut stream, &record3, deadline)?;
        stream.set_read_timeout(None)?;
        stream.set_write_timeout(None)?;
        Ok(Self {
            stream,
            send,
            receive,
            remote,
            handshake_hash: transcript_hash(&[&message1, &theirs, &record2, &record3]),
            role: Role::Initiator,
            pending: Vec::new(),
            remaining: 0,
            incomplete_write: false,
            auth_deadline: None,
        })
    }

    /// Complete the handshake on an accepted connection as the responder.
    ///
    /// Leaves a cumulative wall-clock deadline armed across both the handshake and subsequent
    /// pre-authorization reads and writes until the caller authorizes the peer and calls
    /// [`Session::clear_timeouts`] or [`Session::transfer_timeout`].
    pub fn accept(stream: TcpStream, key: &Key) -> Result<Self, Failure> {
        Self::accept_with_timeout(stream, key, HANDSHAKE_TIMEOUT)
    }

    pub(crate) fn accept_with_timeout(
        mut stream: TcpStream,
        key: &Key,
        timeout: Duration,
    ) -> Result<Self, Failure> {
        stream.set_nodelay(true)?;
        let deadline = Some(deadline_after(timeout)?);
        // Read the 8-byte magic first so short non-Orbit LAN probes fail immediately instead of
        // waiting for the full 44-byte ClientHello.
        let mut magic = [0u8; MAGIC.len()];
        read_exact_deadline(&mut stream, &mut magic, deadline, "handshake read failed")?;
        if &magic != MAGIC {
            return Err("not a flare orbit connection".into());
        }
        let mut rest = [0u8; 4 + 32];
        read_exact_deadline(&mut stream, &mut rest, deadline, "handshake read failed")?;
        let mut message1 = [0u8; MAGIC.len() + 4 + 32];
        message1[..MAGIC.len()].copy_from_slice(&magic);
        message1[MAGIC.len()..].copy_from_slice(&rest);
        let version = u32::from_le_bytes(message1[8..12].try_into().unwrap());
        if version != PROTOCOL_VERSION {
            return Err(format!(
                "peer speaks agent protocol {version}; this agent speaks {PROTOCOL_VERSION}"
            )
            .into());
        }
        let rng = ring::rand::SystemRandom::new();
        let ephemeral = EphemeralPrivateKey::generate(&X25519, &rng).map_err(|_| "no entropy")?;
        let mine = ephemeral
            .compute_public_key()
            .map_err(|_| "bad ephemeral key")?;
        let shared = agreement::agree_ephemeral(
            ephemeral,
            &agreement::UnparsedPublicKey::new(&X25519, &message1[12..]),
            |secret| secret.to_vec(),
        )
        .map_err(|_| "key agreement failed")?;
        let ephemerals = transcript_hash(&[&message1, mine.as_ref()]);
        let (i2r, r2i) = derive(&shared, &ephemerals)?;
        let mut send = Direction::new(&r2i)?;
        let mut receive = Direction::new(&i2r)?;
        let record2 = send.seal(&proof(key, &ephemerals, b"responder"))?;
        write_all_deadline(
            &mut stream,
            mine.as_ref(),
            deadline,
            "handshake write failed",
        )?;
        write_record(&mut stream, &record2, deadline)?;
        let transcript = transcript_hash(&[&message1, mine.as_ref(), &record2]);
        let record3 = read_record(&mut stream, deadline)?;
        let remote = verify_proof(&receive.open(record3.clone())?, &transcript, b"initiator")?;
        Ok(Self {
            stream,
            send,
            receive,
            remote,
            handshake_hash: transcript_hash(&[&message1, mine.as_ref(), &record2, &record3]),
            role: Role::Responder,
            pending: Vec::new(),
            remaining: 0,
            incomplete_write: false,
            auth_deadline: deadline,
        })
    }

    /// Clear handshake and pre-authorization deadlines after the peer has been authorized.
    pub fn clear_timeouts(&mut self) -> Result<(), Failure> {
        self.auth_deadline = None;
        self.stream.set_read_timeout(None)?;
        self.stream.set_write_timeout(None)?;
        Ok(())
    }

    /// The authenticated identity on the other side.
    pub fn remote(&self) -> PublicKey {
        self.remote
    }

    /// SHA-256 of every handshake byte: the channel binding for proofs sent inside the session.
    pub fn handshake_hash(&self) -> &[u8; 32] {
        &self.handshake_hash
    }

    pub fn role(&self) -> Role {
        self.role
    }

    /// Clone the underlying TCP socket so another thread can shut down a blocking read immediately.
    pub fn shutdown_handle(&self) -> io::Result<TcpStream> {
        self.stream.try_clone()
    }

    /// Set the underlying TCP socket read timeout. While `auth_deadline` is armed, pre-auth reads
    /// overwrite the socket read timeout on each syscall with the remaining deadline, and
    /// [`Session::clear_timeouts`] or [`Session::transfer_timeout`] resets it to `None` or the
    /// transfer timeout rather than restoring an earlier caller timeout.
    pub fn set_read_timeout(&mut self, timeout: Option<Duration>) -> Result<(), Failure> {
        self.stream.set_read_timeout(timeout)?;
        Ok(())
    }

    /// Set the underlying TCP socket write timeout. While `auth_deadline` is armed, pre-auth
    /// writes overwrite the socket write timeout on each syscall with the remaining deadline, and
    /// [`Session::clear_timeouts`] or [`Session::transfer_timeout`] resets it to `None` or the
    /// transfer timeout rather than restoring an earlier caller timeout.
    pub fn set_write_timeout(&mut self, timeout: Option<Duration>) -> Result<(), Failure> {
        self.stream.set_write_timeout(timeout)?;
        Ok(())
    }

    /// A shutdown handle for the connection; framed reads and writes stay with the session.
    pub fn try_clone_stream(&self) -> Result<TcpStream, Failure> {
        Ok(self.stream.try_clone()?)
    }

    fn write_plain(&mut self, plaintext: &[u8]) -> Result<(), Failure> {
        let record = self.send.seal(plaintext)?;
        write_record(&mut self.stream, &record, self.auth_deadline)
    }

    /// Write a complete frame.
    pub fn write_frame(&mut self, tag: u8, body: &[u8]) -> Result<(), Failure> {
        if self.incomplete_write {
            return Err("session stream corrupted by prior incomplete write".into());
        }
        let split = body.len().min(RECORD_PLAINTEXT - HEADER_LEN);
        let mut first = Vec::with_capacity(HEADER_LEN + split);
        first.push(tag);
        first.extend((body.len() as u64).to_le_bytes());
        first.extend(&body[..split]);
        self.incomplete_write = true;
        self.write_plain(&first)?;
        for chunk in body[split..].chunks(RECORD_PLAINTEXT) {
            self.write_plain(chunk)?;
        }
        self.stream.flush()?;
        self.incomplete_write = false;
        Ok(())
    }

    /// Write a frame whose `length` body bytes come from `source`.
    pub fn write_frame_from(
        &mut self,
        tag: u8,
        length: u64,
        source: &mut dyn Read,
    ) -> Result<(), Failure> {
        if self.incomplete_write {
            return Err("session stream corrupted by prior incomplete write".into());
        }
        let mut buffer = vec![0u8; RECORD_PLAINTEXT];
        buffer[0] = tag;
        buffer[1..HEADER_LEN].copy_from_slice(&length.to_le_bytes());
        let mut remaining = length;
        let mut offset = HEADER_LEN;
        loop {
            let want = ((buffer.len() - offset) as u64).min(remaining) as usize;
            if want > 0 {
                source
                    .read_exact(&mut buffer[offset..offset + want])
                    .map_err(|e| io_error("frame source read failed", e))?;
                remaining -= want as u64;
            }
            self.incomplete_write = true;
            self.write_plain(&buffer[..offset + want])?;
            offset = 0;
            if remaining == 0 {
                break;
            }
        }
        self.stream.flush()?;
        self.incomplete_write = false;
        Ok(())
    }

    /// Read the next frame's header. Its body is then read with [`Self::body`] or
    /// [`Self::read_body`]; a body left unread is skipped by the next header read.
    pub fn read_header(&mut self) -> Result<(u8, u64), Failure> {
        self.skip_body()?;
        let raw = read_record(&mut self.stream, self.auth_deadline)?;
        let record = self.receive.open(raw)?;
        if record.len() < HEADER_LEN {
            return Err("truncated frame header".into());
        }
        let tag = record[0];
        let length = u64::from_le_bytes(record[1..HEADER_LEN].try_into().unwrap());
        if (record.len() - HEADER_LEN) as u64 > length {
            return Err("frame body exceeds its declared length".into());
        }
        self.pending = record[HEADER_LEN..].to_vec();
        self.remaining = length - self.pending.len() as u64;
        Ok((tag, length))
    }

    fn skip_body(&mut self) -> Result<(), Failure> {
        self.pending.clear();
        while self.remaining > 0 {
            let raw = read_record(&mut self.stream, self.auth_deadline)?;
            let record = self.receive.open(raw)?;
            if record.is_empty() {
                return Err("empty frame body record".into());
            }
            self.remaining = self
                .remaining
                .checked_sub(record.len() as u64)
                .ok_or("frame body exceeds its declared length")?;
        }
        Ok(())
    }

    /// A reader over the current frame's body.
    pub fn body(&mut self) -> Body<'_> {
        Body { session: self }
    }

    /// Consume a fetch connection as a reader; dropping it closes the transfer.
    pub fn into_body(self) -> impl Read {
        OwnedBody(self)
    }

    /// The current frame's body, which must not exceed `limit` bytes.
    pub fn read_body(&mut self, length: u64, limit: u64) -> Result<Vec<u8>, Failure> {
        if length > limit {
            return Err(format!("frame body of {length} bytes exceeds {limit}").into());
        }
        let mut body = Vec::with_capacity(length.min(READ_BODY_INITIAL_CAP) as usize);
        self.body().read_to_end(&mut body)?;
        if body.len() as u64 != length {
            return Err(format!(
                "frame body length mismatch: read {} bytes, expected {length}",
                body.len()
            )
            .into());
        }
        Ok(body)
    }

    /// Read a complete frame whose body fits `limit`.
    pub fn read_frame_with_limit(&mut self, limit: u64) -> Result<(u8, Vec<u8>), Failure> {
        let (tag, length) = self.read_header()?;
        Ok((tag, self.read_body(length, limit)?))
    }

    /// Read a complete frame whose body fits [`FRAME_LIMIT`].
    pub fn read_frame(&mut self) -> Result<(u8, Vec<u8>), Failure> {
        self.read_frame_with_limit(FRAME_LIMIT)
    }

    /// Read a frame that must carry `tag` and fit `limit`; an ERROR frame becomes its error.
    pub fn expect_with_limit(&mut self, tag: u8, limit: u64) -> Result<Vec<u8>, Failure> {
        match self.read_frame_with_limit(limit)? {
            (found, body) if found == tag => Ok(body),
            (frame::ERROR, body) => Err(String::from_utf8_lossy(&body).into_owned().into()),
            (found, _) => Err(format!("unexpected frame {found}, expected {tag}").into()),
        }
    }

    /// Read a frame that must carry `tag`; an ERROR frame becomes the error it carries.
    pub fn expect(&mut self, tag: u8) -> Result<Vec<u8>, Failure> {
        self.expect_with_limit(tag, FRAME_LIMIT)
    }

    /// Send `request` as `tag` with a JSON body and return the OK body.
    pub fn request(&mut self, tag: u8, request: &serde_json::Value) -> Result<Vec<u8>, Failure> {
        self.write_frame(tag, &serde_json::to_vec(request)?)?;
        self.expect(frame::OK)
    }

    /// Send a request and pass any `progress_tag` bodies to `progress` before
    /// the final OK or ERROR. Used only after the peer's HELLO negotiated that
    /// frame; a peer that did not negotiate never sends one.
    pub fn request_with_progress(
        &mut self,
        tag: u8,
        request: &serde_json::Value,
        progress_tag: u8,
        mut progress: impl FnMut(&[u8]),
    ) -> Result<Vec<u8>, Failure> {
        self.write_frame(tag, &serde_json::to_vec(request)?)?;
        loop {
            let (found, body) = self.read_frame()?;
            match found {
                frame::OK => return Ok(body),
                frame::ERROR => return Err(String::from_utf8_lossy(&body).into_owned().into()),
                found if found == progress_tag => progress(&body),
                found => return Err(format!("unexpected frame {found}").into()),
            }
        }
    }

    pub fn ok(&mut self, body: &[u8]) -> Result<(), Failure> {
        self.write_frame(frame::OK, body)
    }

    pub fn error(&mut self, message: &str) -> Result<(), Failure> {
        if self.incomplete_write {
            match self.stream.shutdown(std::net::Shutdown::Both) {
                Ok(()) => return Ok(()),
                Err(error) if error.kind() == io::ErrorKind::NotConnected => return Ok(()),
                Err(error) => return Err(error.into()),
            }
        }
        self.write_frame(frame::ERROR, message.as_bytes())
    }
}

use std::net::ToSocketAddrs;

/// Reads the current frame's body.
pub struct Body<'a> {
    session: &'a mut Session,
}

struct OwnedBody(Session);

impl Read for OwnedBody {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.0.body().read(buffer)
    }
}

impl Read for Body<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if buffer.is_empty() {
            return Ok(0);
        }
        let session = &mut *self.session;
        if session.pending.is_empty() {
            if session.remaining == 0 {
                return Ok(0);
            }
            let record = read_record(&mut session.stream, session.auth_deadline)
                .and_then(|record| session.receive.open(record))
                .map_err(|e| io::Error::other(e.to_string()))?;
            if record.is_empty() {
                return Err(io::Error::other("empty frame body record"));
            }
            if record.len() as u64 > session.remaining {
                return Err(io::Error::other("frame body exceeds its declared length"));
            }
            session.remaining -= record.len() as u64;
            session.pending = record;
        }
        let count = buffer.len().min(session.pending.len());
        buffer[..count].copy_from_slice(&session.pending[..count]);
        session.pending.drain(..count);
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    fn pair() -> (Session, Session) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let server_key = Key::from_seed(&[1; 32]).unwrap();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            Session::accept(stream, &server_key).unwrap()
        });
        let client = Session::connect(&address, &Key::from_seed(&[2; 32]).unwrap()).unwrap();
        (client, server.join().unwrap())
    }

    #[test]
    fn a_failed_relay_stream_closes_instead_of_inserting_an_error_into_payload() {
        let (mut client, mut server) = pair();
        let length = (RECORD_PLAINTEXT * 3) as u64;
        let writer = thread::spawn(move || {
            let bytes = vec![42u8; RECORD_PLAINTEXT * 2];
            let error = server
                .write_frame_from(frame::OK, length, &mut bytes.as_slice())
                .unwrap_err();
            server.error(&error.to_string()).unwrap();
        });
        assert_eq!(client.read_header().unwrap(), (frame::OK, length));
        let mut received = Vec::new();
        assert!(client.body().read_to_end(&mut received).is_err());
        assert!(!received.is_empty());
        assert!(received.iter().all(|b| *b == 42));
        writer.join().unwrap();
    }

    #[test]
    fn both_sides_learn_the_other_identity_and_the_same_binding() {
        let (client, server) = pair();
        assert_eq!(client.remote(), Key::from_seed(&[1; 32]).unwrap().public());
        assert_eq!(server.remote(), Key::from_seed(&[2; 32]).unwrap().public());
        assert_eq!(client.handshake_hash(), server.handshake_hash());
        assert_eq!(client.role(), Role::Initiator);
        assert_eq!(server.role(), Role::Responder);
    }

    #[test]
    fn frames_round_trip_across_record_boundaries() {
        let (mut client, mut server) = pair();
        let body: Vec<u8> = (0..(3 * RECORD_PLAINTEXT + 17)).map(|i| i as u8).collect();
        let sent = body.clone();
        let writer = thread::spawn(move || {
            client.write_frame(frame::PUT, &sent).unwrap();
            client.write_frame(frame::OK, b"").unwrap();
            client
                .write_frame_from(frame::LOG, sent.len() as u64, &mut sent.as_slice())
                .unwrap();
            client
        });
        let (tag, length) = server.read_header().unwrap();
        assert_eq!((tag, length), (frame::PUT, body.len() as u64));
        let mut received = Vec::new();
        server.body().read_to_end(&mut received).unwrap();
        assert_eq!(received, body);
        assert_eq!(server.read_frame().unwrap(), (frame::OK, Vec::new()));
        // An unread body is skipped by the next header read.
        let (tag, _) = server.read_header().unwrap();
        assert_eq!(tag, frame::LOG);
        let mut client = writer.join().unwrap();
        client.write_frame(frame::EXIT, &[1, 2, 3]).unwrap();
        assert_eq!(server.read_frame().unwrap(), (frame::EXIT, vec![1, 2, 3]));
        assert!(server.read_body(FRAME_LIMIT + 1, FRAME_LIMIT).is_err());
    }

    #[test]
    fn a_request_can_consume_progress_before_its_reply() {
        let (mut client, mut server) = pair();
        let writer = thread::spawn(move || {
            let (tag, _) = server.read_header().unwrap();
            assert_eq!(tag, frame::DOWNLOAD);
            server
                .write_frame(frame::DOWNLOAD_PROGRESS, b"one")
                .unwrap();
            server
                .write_frame(frame::DOWNLOAD_PROGRESS, b"two")
                .unwrap();
            server.write_frame(frame::OK, b"done").unwrap();
        });
        let mut seen = Vec::new();
        let reply = client
            .request_with_progress(
                frame::DOWNLOAD,
                &serde_json::json!({}),
                frame::DOWNLOAD_PROGRESS,
                |body| seen.push(String::from_utf8(body.to_vec()).unwrap()),
            )
            .unwrap();
        assert_eq!(reply, b"done");
        assert_eq!(seen, ["one", "two"]);
        writer.join().unwrap();
    }

    #[test]
    fn tampered_records_and_wrong_versions_are_refused() {
        // A peer one protocol behind (a build without five-field RoCE endpoint records) or ahead.
        for version in [PROTOCOL_VERSION - 1, PROTOCOL_VERSION + 1] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let server = thread::spawn(move || {
                let (stream, _) = listener.accept().unwrap();
                Session::accept(stream, &Key::from_seed(&[1; 32]).unwrap())
                    .err()
                    .unwrap()
                    .to_string()
            });
            let mut stream = TcpStream::connect(address).unwrap();
            stream.write_all(MAGIC).unwrap();
            stream.write_all(&version.to_le_bytes()).unwrap();
            stream.write_all(&[0; 32]).unwrap();
            let error = server.join().unwrap();
            assert!(
                error.contains(&format!("peer speaks agent protocol {version}")),
                "{error}"
            );
        }

        let (mut client, mut server) = pair();
        client.write_frame(frame::OK, b"fine").unwrap();
        assert_eq!(server.read_frame().unwrap(), (frame::OK, b"fine".to_vec()));
        // A replayed or corrupted record fails authentication.
        let mut raw = client.try_clone_stream().unwrap();
        let record = client.send.seal(b"x").unwrap();
        let mut corrupted = record.clone();
        corrupted[0] ^= 1;
        write_record(&mut raw, &corrupted, None).unwrap();
        assert!(server.read_frame().is_err());
    }

    #[test]
    fn short_non_orbit_probe_fails_immediately_without_waiting_handshake_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let started = std::time::Instant::now();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            Session::accept(stream, &Key::from_seed(&[2; 32]).unwrap())
                .err()
                .unwrap()
                .to_string()
        });
        let mut probe = TcpStream::connect(address).unwrap();
        // Send only 8 non-magic bytes and hold the socket open; accept must reject immediately.
        probe.write_all(b"GET / HT").unwrap();
        let error = server.join().unwrap();
        assert!(error.contains("not a flare orbit connection"), "{error}");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "probe rejection stalled for {:?}",
            started.elapsed()
        );
        drop(probe);
    }

    #[test]
    fn handshake_and_preauth_enforce_cumulative_wall_clock_deadline() {
        // 1. Slow-trickle during handshake: 1 byte every 35 ms must fail once the 150 ms
        // cumulative deadline elapses rather than resetting per read.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let started = Instant::now();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            Session::accept_with_timeout(
                stream,
                &Key::from_seed(&[11; 32]).unwrap(),
                Duration::from_millis(150),
            )
            .err()
            .unwrap()
            .to_string()
        });
        let mut trickle = TcpStream::connect(address).unwrap();
        let mut payload = Vec::new();
        payload.extend_from_slice(MAGIC);
        payload.extend_from_slice(&PROTOCOL_VERSION.to_le_bytes());
        payload.extend_from_slice(&[7u8; 32]);
        for byte in payload {
            if trickle.write_all(&[byte]).is_err() {
                break;
            }
            thread::sleep(Duration::from_millis(35));
        }
        let error = server.join().unwrap();
        assert!(error.contains("deadline exceeded"), "{error}");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "handshake trickle stalled for {:?}",
            started.elapsed()
        );

        // 2. Slow-trickle after handshake before `clear_timeouts` shares the same deadline.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let started = Instant::now();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut session = Session::accept_with_timeout(
                stream,
                &Key::from_seed(&[12; 32]).unwrap(),
                Duration::from_millis(180),
            )
            .unwrap();
            session.read_header().err().unwrap().to_string()
        });
        let client =
            Session::connect(&address.to_string(), &Key::from_seed(&[13; 32]).unwrap()).unwrap();
        let mut raw = client.try_clone_stream().unwrap();
        let record = [0x01u8; 32];
        let mut framed = Vec::with_capacity(2 + record.len());
        framed.extend_from_slice(&(record.len() as u16).to_be_bytes());
        framed.extend_from_slice(&record);
        for byte in framed {
            if raw.write_all(&[byte]).is_err() {
                break;
            }
            thread::sleep(Duration::from_millis(35));
        }
        let error = server.join().unwrap();
        assert!(error.contains("deadline exceeded"), "{error}");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "post-handshake trickle stalled for {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn read_body_enforces_limit_and_grows_incrementally_above_initial_cap() {
        let (mut client, mut server) = pair();
        let size = (READ_BODY_INITIAL_CAP as usize) + 4096;
        let payload: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        let sent = payload.clone();
        let writer = thread::spawn(move || {
            client.write_frame(frame::PAIR, &sent).unwrap();
            client
        });
        let (tag, length) = server.read_header().unwrap();
        assert_eq!((tag, length), (frame::PAIR, size as u64));
        assert_eq!(
            server.read_body(length, PREAUTH_FRAME_LIMIT).unwrap(),
            payload
        );
        let mut client = writer.join().unwrap();

        // Declaring more than `limit` is rejected immediately without waiting for body bytes.
        let oversized_err = server
            .read_body(PREAUTH_FRAME_LIMIT + 1, PREAUTH_FRAME_LIMIT)
            .unwrap_err()
            .to_string();
        assert!(oversized_err.contains("exceeds"), "{oversized_err}");

        let body_too_large = vec![0u8; (PREAUTH_FRAME_LIMIT as usize) + 1];
        let writer = thread::spawn(move || {
            let _ = client.write_frame(frame::HELLO, &body_too_large);
        });
        let err = server
            .expect_with_limit(frame::HELLO, PREAUTH_FRAME_LIMIT)
            .unwrap_err()
            .to_string();
        assert!(err.contains("exceeds"), "{err}");
        writer.join().unwrap();
    }

    #[test]
    fn connect_with_timeout_bounds_combined_connect_and_handshake() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 44];
            let _ = stream.read_exact(&mut buf);
            thread::sleep(Duration::from_millis(600));
        });
        let started = Instant::now();
        let err = Session::connect_with_timeout(
            &address.to_string(),
            &Key::from_seed(&[14; 32]).unwrap(),
            Duration::from_millis(200),
        )
        .err()
        .expect("connect_with_timeout should fail when peer stalls handshake")
        .to_string();
        let elapsed = started.elapsed();
        assert!(
            err.contains("deadline exceeded")
                || err.contains("handshake")
                || err.contains("timed out"),
            "{err}"
        );
        assert!(
            elapsed < Duration::from_millis(450),
            "connect_with_timeout exceeded single budget: {elapsed:?}"
        );
        server.join().unwrap();
    }

    #[test]
    fn empty_continuation_record_is_rejected_by_body_read_and_skip_body() {
        // 1. Body::read and read_body must reject a 0-byte continuation record instead of
        // returning premature Ok(0) EOF.
        let (mut client, mut server) = pair();
        let mut raw = client.try_clone_stream().unwrap();
        let mut first = Vec::with_capacity(HEADER_LEN + 10);
        first.push(frame::OK);
        first.extend_from_slice(&100u64.to_le_bytes());
        first.extend_from_slice(&[b'a'; 10]);
        let r1 = client.send.seal(&first).unwrap();
        let r_empty = client.send.seal(b"").unwrap();
        write_record(&mut raw, &r1, None).unwrap();
        write_record(&mut raw, &r_empty, None).unwrap();

        let (tag, length) = server.read_header().unwrap();
        assert_eq!((tag, length), (frame::OK, 100));
        // Drain the 10 pending bytes so pending is empty while remaining > 0.
        let mut head = [0u8; 10];
        server.body().read_exact(&mut head).unwrap();
        assert_eq!(&head, &[b'a'; 10]);
        // Zero-length buffer read with empty pending and unread continuation must return Ok(0)
        // without consuming the wire record.
        assert_eq!(server.body().read(&mut []).unwrap(), 0);
        // The next non-empty read hits the authenticated 0-byte continuation record and fails.
        let err = server
            .read_body(length, FRAME_LIMIT)
            .unwrap_err()
            .to_string();
        assert!(err.contains("empty frame body record"), "{err}");

        // 2. skip_body (via read_header) must reject a 0-byte continuation record instead of
        // spinning forever with remaining > 0.
        let (mut client2, mut server2) = pair();
        let mut raw2 = client2.try_clone_stream().unwrap();
        let r1 = client2.send.seal(&first).unwrap();
        let r_empty = client2.send.seal(b"").unwrap();
        write_record(&mut raw2, &r1, None).unwrap();
        write_record(&mut raw2, &r_empty, None).unwrap();

        assert_eq!(server2.read_header().unwrap(), (frame::OK, 100));
        let err = server2.read_header().unwrap_err().to_string();
        assert!(err.contains("empty frame body record"), "{err}");
    }

    #[test]
    fn failed_write_frame_marks_stream_incomplete_and_rejects_further_writes() {
        let (mut client, mut server) = pair();
        // Clear the responder's 30 s auth_deadline before arming a short write timeout and
        // shrink socket buffers so write_frame fails deterministically after sending initial records.
        server.clear_timeouts().unwrap();
        socket2::SockRef::from(&server.stream)
            .set_send_buffer_size(4096)
            .unwrap();
        socket2::SockRef::from(&client.stream)
            .set_recv_buffer_size(4096)
            .unwrap();
        server
            .set_write_timeout(Some(Duration::from_millis(50)))
            .unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let (err_tx, err_rx) = std::sync::mpsc::channel::<()>();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let payload = vec![0x5Au8; 16 << 20];
        let writer = thread::spawn(move || {
            let err = server.write_frame(frame::OK, &payload).unwrap_err();
            assert!(
                server.incomplete_write,
                "failed write_frame must mark stream incomplete"
            );
            let follow_up = server
                .write_frame(frame::OK, b"after-failure")
                .unwrap_err()
                .to_string();
            assert!(
                follow_up.contains("corrupted by prior incomplete write"),
                "{follow_up}"
            );
            let follow_up_from = server
                .write_frame_from(frame::OK, 3, &mut b"abc".as_slice())
                .unwrap_err()
                .to_string();
            assert!(
                follow_up_from.contains("corrupted by prior incomplete write"),
                "{follow_up_from}"
            );
            // error() must actively shut down the socket while `server` stays alive (not rely on Drop).
            server.error(&err.to_string()).unwrap();
            let _ = err_tx.send(());
            let _ = done_rx.recv();
            drop(server);
        });

        fn is_eof_error(msg: &str) -> bool {
            msg.contains("failed to fill whole buffer")
                || msg.contains("unexpected end of file")
                || msg.contains("early eof")
        }

        match client.read_header() {
            Ok((tag, length)) => {
                assert_eq!((tag, length), (frame::OK, (16 << 20) as u64));
                err_rx.recv().unwrap();
                let mut received = Vec::new();
                let read_err = client.body().read_to_end(&mut received).unwrap_err();
                let read_err_msg = read_err.to_string();
                assert!(
                    is_eof_error(&read_err_msg),
                    "expected shutdown EOF before server drop, got: {read_err_msg}"
                );
                assert!(!received.is_empty());
                assert!(received.iter().all(|b| *b == 0x5A));
            }
            Err(header_err) => {
                err_rx.recv().unwrap();
                let header_err_msg = header_err.to_string();
                assert!(
                    is_eof_error(&header_err_msg),
                    "expected shutdown EOF during first record before server drop, got: {header_err_msg}"
                );
            }
        }
        let _ = done_tx.send(());
        writer.join().unwrap();
    }

    #[test]
    fn connect_addrs_reserves_budget_when_first_address_times_out() {
        let live = TcpListener::bind("127.0.0.1:0").unwrap();
        let live_addr = live.local_addr().unwrap();
        let stalled_addr: SocketAddr = "127.0.0.1:1".parse().unwrap();
        assert_ne!(stalled_addr, live_addr);

        let clock = std::cell::Cell::new(Instant::now());
        let deadline = clock.get() + Duration::from_secs(10);
        let mut observed_budgets = Vec::new();
        let stream = Session::connect_addrs_with(
            &[stalled_addr, live_addr],
            "dual-stack:0",
            deadline,
            || clock.get(),
            |addr, budget| {
                observed_budgets.push((*addr, budget));
                if *addr == stalled_addr {
                    // Simulate a silently-dropping address consuming its full allotted share.
                    clock.set(clock.get() + budget);
                    Err(io::Error::new(io::ErrorKind::TimedOut, "connect timed out"))
                } else {
                    TcpStream::connect_timeout(addr, budget)
                }
            },
        )
        .unwrap();
        assert_eq!(stream.peer_addr().unwrap(), live_addr);
        let (_accepted, _) = live.accept().unwrap();
        assert_eq!(
            observed_budgets,
            vec![
                (stalled_addr, Duration::from_secs(5)),
                (live_addr, Duration::from_secs(5)),
            ]
        );

        // Three-address sequence: first consumes its 1/3 share, second fails fast, third gets
        // the remaining budget and connects.
        let clock3 = std::cell::Cell::new(Instant::now());
        let deadline3 = clock3.get() + Duration::from_secs(9);
        let refused_addr: SocketAddr = "127.0.0.1:2".parse().unwrap();
        let mut observed3 = Vec::new();
        let stream3 = Session::connect_addrs_with(
            &[stalled_addr, refused_addr, live_addr],
            "triple:0",
            deadline3,
            || clock3.get(),
            |addr, budget| {
                observed3.push((*addr, budget));
                if *addr == stalled_addr {
                    clock3.set(clock3.get() + budget);
                    Err(io::Error::new(io::ErrorKind::TimedOut, "connect timed out"))
                } else if *addr == refused_addr {
                    Err(io::Error::new(
                        io::ErrorKind::ConnectionRefused,
                        "connection refused",
                    ))
                } else {
                    TcpStream::connect_timeout(addr, budget)
                }
            },
        )
        .unwrap();
        assert_eq!(stream3.peer_addr().unwrap(), live_addr);
        let (_accepted, _) = live.accept().unwrap();
        assert_eq!(
            observed3,
            vec![
                (stalled_addr, Duration::from_secs(3)),
                (refused_addr, Duration::from_secs(3)),
                (live_addr, Duration::from_secs(6)),
            ]
        );

        // Never produce a zero timeout when remaining time is non-zero.
        assert_eq!(
            attempt_budget(Duration::from_nanos(1), 4),
            Duration::from_nanos(1)
        );
        assert_eq!(
            attempt_budget(Duration::from_secs(10), 1),
            Duration::from_secs(10)
        );
        assert_eq!(
            attempt_budget(Duration::from_secs(10), 2),
            Duration::from_secs(5)
        );
    }

    #[test]
    fn connect_addrs_falls_back_past_refused_address_within_deadline() {
        // Bind the live listener first so the closed listener gets a distinct port that `live`
        // cannot reuse.
        let live = TcpListener::bind("127.0.0.1:0").unwrap();
        let live_addr = live.local_addr().unwrap();
        let closed = TcpListener::bind("127.0.0.1:0").unwrap();
        let refused_addr = closed.local_addr().unwrap();
        assert_ne!(refused_addr, live_addr);
        drop(closed);

        let deadline = deadline_after(Duration::from_secs(2)).unwrap();
        let stream =
            Session::connect_addrs(&[refused_addr, live_addr], "example:0", deadline).unwrap();
        assert_eq!(stream.peer_addr().unwrap(), live_addr);
        let (_accepted, _) = live.accept().unwrap();

        assert!(
            Session::connect_addrs(&[], "empty:0", deadline)
                .unwrap_err()
                .to_string()
                .contains("cannot resolve")
        );
        let expired = Instant::now()
            .checked_sub(Duration::from_millis(1))
            .unwrap_or_else(Instant::now);
        assert!(
            Session::connect_addrs(&[live_addr], "expired:0", expired)
                .unwrap_err()
                .to_string()
                .contains("deadline exceeded")
        );
    }

    #[test]
    fn overflowing_timeouts_and_oversized_records_fail_without_panicking() {
        let key = Key::from_seed(&[21; 32]).unwrap();
        assert!(
            deadline_after(Duration::MAX)
                .unwrap_err()
                .to_string()
                .contains("overflows clock")
        );
        assert!(
            Session::connect_with_timeout("127.0.0.1:1", &key, Duration::MAX)
                .err()
                .unwrap()
                .to_string()
                .contains("overflows clock")
        );

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let _client_stream = TcpStream::connect(addr).unwrap();
        let (mut server_stream, _) = listener.accept().unwrap();

        let oversized = vec![0u8; RECORD_LIMIT + 1];
        assert!(
            write_record(&mut server_stream, &oversized, None)
                .unwrap_err()
                .to_string()
                .contains("exceeds maximum length")
        );
        assert!(
            Session::accept_with_timeout(server_stream, &key, Duration::MAX)
                .err()
                .unwrap()
                .to_string()
                .contains("overflows clock")
        );
    }

    #[test]
    fn read_body_rejects_length_mismatch_after_partial_body_read() {
        let (mut client, mut server) = pair();
        client.write_frame(frame::OK, b"0123456789").unwrap();
        let (tag, length) = server.read_header().unwrap();
        assert_eq!((tag, length), (frame::OK, 10));
        let mut head = [0u8; 3];
        server.body().read_exact(&mut head).unwrap();
        assert_eq!(&head, b"012");
        let err = server
            .read_body(length, FRAME_LIMIT)
            .unwrap_err()
            .to_string();
        assert!(err.contains("length mismatch"), "{err}");
    }
}
