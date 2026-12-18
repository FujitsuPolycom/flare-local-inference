/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! TCP backing for the immutable byte ranges of an external transfer table.
//! A channel's identity commits to its ordered lengths and SHA-256 hashes.
//! Peers exchange only that identity and little-endian extent indices.

use super::{
    AuthorizedCore,
    format::{Core, ExternalExtentTable, invalid},
    payload::Files,
    protection::AuthorizedKind,
};
use crate::{
    Result,
    async_transfer::{
        ExtentEntry, OpId, decode_extent_directory,
        io_backend::{IoBackend, IoCompletion},
    },
    os::FileReadAt,
};
use ring::digest::{Context, SHA256};
use std::{
    collections::{HashMap, VecDeque},
    io::{self, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    sync::Arc,
    time::{Duration, Instant},
};

const VERSION: &[u8; 8] = b"FLREXT\0\x01";
const TIMEOUT: Duration = Duration::from_secs(10);
const CHUNK: usize = 64 << 10;
type Key = [u8; 32];

/// Resolve the signed directory identically for local reads and remote mirrors.
pub(super) fn resolve<'a>(
    files: &'a impl Files,
    core: &Core,
    table: &ExternalExtentTable,
    alignment: u32,
    mut register: impl FnMut(usize, &'a std::fs::File) -> Result<u32>,
) -> Result<Vec<ExtentEntry>> {
    let directory = files.read(core, &table.directory)?;
    let mut segments = Vec::with_capacity(table.segments.len());
    for key in &table.segments {
        let span = files.span(core, key)?;
        let (source, offset) = files.source(span)?;
        let id = register(files.source_index(span)?, &source.file)?;
        segments.push((id, offset, span.nbytes));
    }
    decode_extent_directory(&directory, &segments, alignment).map_err(invalid)
}

struct Catalog {
    id: Key,
    hashes: Vec<Key>,
    extents: Vec<ExtentEntry>,
}

impl Catalog {
    // The client streams through bounded scratch. Only the storage host keeps the bytes.
    fn load(
        files: &impl Files,
        core: &Core,
        table: &ExternalExtentTable,
        alignment: u32,
        mut retain: Option<(&mut u64, &mut Vec<Vec<u8>>)>,
    ) -> Result<Self> {
        let mut sources = Vec::new();
        let mut extents = resolve(files, core, table, alignment, |_, file| {
            let id =
                u32::try_from(sources.len()).map_err(|_| invalid("too many extent segments"))?;
            sources.push(file);
            Ok(id)
        })?;
        if extents.is_empty() {
            return Err(invalid("remote transfer table is empty"));
        }
        let mut catalog = Context::new(&SHA256);
        let mut hashes = Vec::with_capacity(extents.len());
        let mut scratch = vec![0u8; CHUNK];
        for (index, extent) in extents.iter_mut().enumerate() {
            let file = sources[extent.file_index as usize];
            let mut hash = Context::new(&SHA256);
            let mut retained = Vec::new();
            if let Some((remaining, _)) = &mut retain {
                **remaining = remaining
                    .checked_sub(extent.nbytes)
                    .ok_or_else(|| invalid("remote extent data exceeds --memory-limit"))?;
                retained
                    .try_reserve_exact(super::protobuf::size(extent.nbytes)?)
                    .map_err(|e| invalid(format!("allocate remote extent: {e}")))?;
            }
            let mut pos = 0;
            while pos < extent.nbytes {
                let n = (extent.nbytes - pos).min(CHUNK as u64) as usize;
                let offset = extent
                    .offset
                    .checked_add(pos)
                    .ok_or_else(|| invalid("extent offset overflow"))?;
                FileReadAt::read_exact_at(file, &mut scratch[..n], offset)
                    .map_err(|e| invalid(format!("read extent {index}: {e}")))?;
                hash.update(&scratch[..n]);
                if retain.is_some() {
                    retained.extend_from_slice(&scratch[..n]);
                }
                pos += n as u64;
            }
            if let Some((_, blocks)) = &mut retain {
                blocks.push(retained);
            }
            let digest = hash.finish();
            catalog.update(&extent.nbytes.to_le_bytes());
            catalog.update(digest.as_ref());
            hashes.push(digest.as_ref().try_into().unwrap());
            // The transfer scheduler addresses each remote extent as one complete object.
            extent.file_index =
                u32::try_from(index).map_err(|_| invalid("too many remote extents"))?;
            extent.offset = 0;
        }
        Ok(Self {
            id: catalog.finish().as_ref().try_into().unwrap(),
            hashes,
            extents,
        })
    }
}

/// A read-only RAM mirror of a selected deployment's external transfer tables.
pub struct ExtentStore {
    channels: HashMap<Key, Vec<Vec<u8>>>,
}

impl ExtentStore {
    /// Read only directory-listed ranges. No CUDA context or model execution is needed.
    pub fn load(core: &AuthorizedCore, mut remaining: u64) -> Result<Self> {
        core.require_loadable()?;
        let AuthorizedKind::Payload(payload) = &core.kind else {
            return Err(invalid("remote extents require a payload-format core"));
        };
        let mut channels = HashMap::new();
        for rank in payload.rank_cores() {
            for table in &rank.external_extents {
                let channel = rank
                    .execution
                    .iter()
                    .flat_map(|e| &e.async_transfers)
                    .find(|ch| ch.name == table.channel)
                    .ok_or_else(|| invalid("external extent table has no transfer channel"))?;
                let mut blocks = Vec::new();
                let catalog = Catalog::load(
                    payload.source(),
                    rank,
                    table,
                    channel.alignment,
                    Some((&mut remaining, &mut blocks)),
                )?;
                channels.insert(catalog.id, blocks);
            }
        }
        if channels.is_empty() {
            return Err(invalid("deployment has no external transfer tables"));
        }
        Ok(Self { channels })
    }

    /// Serve a trusted private network. Each connection addresses one immutable channel.
    pub fn serve(self, listener: TcpListener) -> io::Result<()> {
        let store = Arc::new(self);
        for stream in listener.incoming() {
            let stream = stream?;
            // Limit live connection threads and their socket buffers.
            if Arc::strong_count(&store) > 64 {
                continue;
            }
            let store = store.clone();
            std::thread::Builder::new()
                .name("flare-extent".into())
                .spawn(move || {
                    if let Err(error) = store.session(stream) {
                        eprintln!("remote extent connection: {error}");
                    }
                })?;
        }
        Ok(())
    }

    pub(super) fn session(&self, mut stream: TcpStream) -> io::Result<()> {
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(TIMEOUT))?;
        stream.set_write_timeout(Some(TIMEOUT))?;
        let mut hello = [0; 40];
        stream.read_exact(&mut hello)?;
        let blocks = self
            .channels
            .get(&hello[8..])
            .filter(|_| &hello[..8] == VERSION);
        stream.write_all(&[u8::from(blocks.is_some())])?;
        let Some(blocks) = blocks else { return Ok(()) };
        loop {
            // Idle models may leave a connection unused between requests.
            stream.set_read_timeout(None)?;
            let mut id = [0; 4];
            if stream.read(&mut id[..1])? == 0 {
                return Ok(());
            }
            stream.set_read_timeout(Some(TIMEOUT))?;
            stream.read_exact(&mut id[1..])?;
            let block = blocks
                .get(u32::from_le_bytes(id) as usize)
                .ok_or_else(|| io::Error::other("remote extent index out of bounds"))?;
            stream.write_all(block)?;
        }
    }
}

pub(super) fn connect(
    files: &impl Files,
    core: &Core,
    table: &ExternalExtentTable,
    alignment: u32,
    address: SocketAddr,
) -> Result<(Vec<ExtentEntry>, Box<dyn IoBackend>)> {
    let catalog = Catalog::load(files, core, table, alignment, None)?;
    let reader = Reader::open(address, &catalog).map_err(|e| {
        invalid(format!(
            "connect remote transfer channel {:?} at {address}: {e}",
            table.channel
        ))
    })?;
    Ok((catalog.extents, Box::new(reader)))
}

struct ReadOp {
    id: OpId,
    request: [u8; 4],
    sent: usize,
    dst: usize,
    remaining: usize,
    expected: Key,
    hash: Context,
    started: Instant,
}

struct Reader {
    address: SocketAddr,
    channel: Key,
    entries: Vec<(Key, u64)>,
    socket: Option<TcpStream>,
    queue: VecDeque<ReadOp>,
    scratch: Vec<u8>,
}

impl Reader {
    fn open(address: SocketAddr, catalog: &Catalog) -> io::Result<Self> {
        let entries = catalog
            .hashes
            .iter()
            .copied()
            .zip(catalog.extents.iter().map(|e| e.nbytes))
            .collect();
        Ok(Self {
            address,
            channel: catalog.id,
            entries,
            socket: Some(Self::handshake(address, &catalog.id)?),
            queue: VecDeque::new(),
            scratch: vec![0; CHUNK],
        })
    }

    fn handshake(address: SocketAddr, channel: &Key) -> io::Result<TcpStream> {
        let mut socket = TcpStream::connect_timeout(&address, TIMEOUT)?;
        socket.set_read_timeout(Some(TIMEOUT))?;
        socket.set_write_timeout(Some(TIMEOUT))?;
        socket.set_nodelay(true)?;
        socket.write_all(VERSION)?;
        socket.write_all(channel)?;
        let mut ack = [0];
        socket.read_exact(&mut ack)?;
        if ack != [1] {
            return Err(io::Error::other(
                "remote store lacks the requested extent catalog",
            ));
        }
        socket.set_nonblocking(true)?;
        Ok(socket)
    }
}

impl IoBackend for Reader {
    fn bind_worker_thread(&mut self) -> io::Result<()> {
        if self.socket.is_none() {
            self.socket = Some(Self::handshake(self.address, &self.channel)?);
        }
        Ok(())
    }

    unsafe fn submit_read(
        &mut self,
        id: OpId,
        index: u32,
        offset: u64,
        dst: *mut u8,
        nbytes: u64,
    ) -> io::Result<()> {
        let Some(&(expected, len)) = self.entries.get(index as usize) else {
            return Err(io::Error::other("unknown remote extent"));
        };
        if offset != 0 || nbytes != len || dst.is_null() || self.socket.is_none() {
            return Err(io::Error::other(
                "invalid remote extent request or disconnected store",
            ));
        }
        self.queue.push_back(ReadOp {
            id,
            request: index.to_le_bytes(),
            sent: 0,
            dst: dst as usize,
            remaining: usize::try_from(len).map_err(|_| io::Error::other("extent too large"))?,
            expected,
            hash: Context::new(&SHA256),
            started: Instant::now(),
        });
        Ok(())
    }

    fn pending_submissions(&self) -> usize {
        self.queue.iter().filter(|op| op.sent < 4).count()
    }

    fn flush(&mut self) -> io::Result<()> {
        let socket = self
            .socket
            .as_mut()
            .ok_or_else(|| io::Error::other("remote store disconnected"))?;
        for op in &mut self.queue {
            while op.sent < 4 {
                match socket.write(&op.request[op.sent..]) {
                    Ok(0) => return Err(io::Error::other("remote request write stopped")),
                    Ok(n) => op.sent += n,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(()),
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(())
    }

    fn poll_completions(&mut self, out: &mut Vec<IoCompletion>) -> io::Result<()> {
        let Some(op) = self.queue.front_mut() else {
            return Ok(());
        };
        if op.started.elapsed() >= TIMEOUT {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "remote extent read timed out",
            ));
        }
        if op.sent < 4 {
            return Ok(());
        }
        let socket = self
            .socket
            .as_mut()
            .ok_or_else(|| io::Error::other("remote store disconnected"))?;
        // Bound each poll so the same worker can still service DMA and cancellation.
        let limit = op.remaining.min(self.scratch.len());
        let n = match socket.read(&mut self.scratch[..limit]) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short remote extent",
                ));
            }
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(()),
            Err(e) => return Err(e),
        };
        op.hash.update(&self.scratch[..n]);
        // SAFETY: submit_read grants exclusive access until completion or drain.
        // Only this worker writes the destination and n never exceeds the remaining length.
        unsafe { std::ptr::copy_nonoverlapping(self.scratch.as_ptr(), op.dst as *mut u8, n) };
        op.dst += n;
        op.remaining -= n;
        if op.remaining == 0 {
            if op.hash.clone().finish().as_ref() != op.expected {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "remote extent digest mismatch",
                ));
            }
            let op = self.queue.pop_front().unwrap();
            out.push(IoCompletion {
                op_id: op.id,
                ok: true,
            });
        }
        Ok(())
    }

    fn in_flight(&self) -> usize {
        self.queue.len()
    }

    fn cancel_and_drain(&mut self, _: Duration, out: &mut Vec<IoCompletion>) -> bool {
        // The kernel only writes into socket buffers. Dropping a partially read stream
        // also prevents late replies from satisfying requests after wake.
        self.socket.take();
        out.extend(self.queue.drain(..).map(|op| IoCompletion {
            op_id: op.id,
            ok: false,
        }));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn collect(reader: &mut dyn IoBackend, out: &mut Vec<IoCompletion>) -> io::Result<()> {
        let deadline = Instant::now() + Duration::from_secs(3);
        while reader.in_flight() > 0 {
            assert!(Instant::now() < deadline, "stalled loopback read");
            reader.flush()?;
            reader.poll_completions(out)?;
            thread::yield_now();
        }
        Ok(())
    }

    fn catalog(bytes: &[u8]) -> Catalog {
        Catalog {
            id: [7; 32],
            hashes: vec![
                ring::digest::digest(&SHA256, bytes)
                    .as_ref()
                    .try_into()
                    .unwrap(),
            ],
            extents: vec![ExtentEntry {
                file_index: 0,
                offset: 0,
                nbytes: bytes.len() as u64,
            }],
        }
    }

    #[test]
    fn mismatch_refused_before_any_reads() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let store = ExtentStore {
                channels: HashMap::from([([8; 32], vec![vec![0; 4096]])]),
            };
            store.session(listener.accept().unwrap().0).unwrap();
        });
        assert!(Reader::open(addr, &catalog(&[0; 4096])).is_err());
        server.join().unwrap();
    }

    #[test]
    fn short_and_corrupt_replies_never_publish_success() {
        for (n, kind) in [
            (4095, io::ErrorKind::UnexpectedEof),
            (4096, io::ErrorKind::InvalidData),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let server = thread::spawn(move || {
                let (mut socket, _) = listener.accept().unwrap();
                socket.read_exact(&mut [0; 40]).unwrap();
                socket.write_all(&[1]).unwrap();
                socket.read_exact(&mut [0; 4]).unwrap();
                socket.write_all(&vec![9; n]).unwrap();
            });
            let mut reader = Reader::open(addr, &catalog(&[5; 4096])).unwrap();
            let mut dst = [0; 4096];
            let mut out = Vec::new();
            unsafe {
                assert!(reader.submit_read(0, 1, 0, dst.as_mut_ptr(), 4096).is_err());
                assert!(reader.submit_read(0, 0, 0, dst.as_mut_ptr(), 4095).is_err());
                reader.submit_read(1, 0, 0, dst.as_mut_ptr(), 4096).unwrap();
            }
            assert_eq!(collect(&mut reader, &mut out).unwrap_err().kind(), kind);
            assert!(reader.cancel_and_drain(Duration::ZERO, &mut out));
            assert_eq!(
                out,
                [IoCompletion {
                    op_id: 1,
                    ok: false
                }]
            );
            server.join().unwrap();
        }
    }

    #[test]
    fn partial_read_cancellation_discards_stream_before_wake() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let bytes = vec![19; CHUNK * 3];
        let mut dst = vec![0; bytes.len()];
        let catalog = catalog(&bytes);
        let store = ExtentStore {
            channels: HashMap::from([(catalog.id, vec![bytes.clone()])]),
        };
        let server = thread::spawn(move || {
            // Cancelling after a partial reply can close the connection during write_all.
            let _ = store.session(listener.accept().unwrap().0);
            store.session(listener.accept().unwrap().0).unwrap();
        });
        let mut reader = Reader::open(addr, &catalog).unwrap();
        let mut out = Vec::new();
        unsafe {
            reader
                .submit_read(1, 0, 0, dst.as_mut_ptr(), dst.len() as u64)
                .unwrap()
        };
        let deadline = Instant::now() + Duration::from_secs(3);
        while reader.queue.front().unwrap().remaining == bytes.len() {
            assert!(Instant::now() < deadline);
            reader.flush().unwrap();
            reader.poll_completions(&mut out).unwrap();
            thread::yield_now();
        }
        assert!(reader.cancel_and_drain(Duration::ZERO, &mut out));
        assert_eq!(
            out,
            [IoCompletion {
                op_id: 1,
                ok: false
            }]
        );
        assert_eq!(reader.in_flight(), 0);
        dst.fill(0);
        reader.bind_worker_thread().unwrap();
        unsafe {
            reader
                .submit_read(2, 0, 0, dst.as_mut_ptr(), dst.len() as u64)
                .unwrap()
        };
        collect(&mut reader, &mut out).unwrap();
        assert_eq!(out[1], IoCompletion { op_id: 2, ok: true });
        assert_eq!(dst, bytes);
        drop(reader);
        server.join().unwrap();
    }

    #[test]
    fn stalled_request_fails_even_if_no_reply_arrives() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket.read_exact(&mut [0; 40]).unwrap();
            socket.write_all(&[1]).unwrap();
            socket.read_exact(&mut [0; 4]).unwrap();
            assert_eq!(socket.read(&mut [0; 1]).unwrap(), 0);
        });
        let mut reader = Reader::open(addr, &catalog(&[0; 4096])).unwrap();
        let mut dst = [0u8; 4096];
        unsafe {
            reader
                .submit_read(77, 0, 0, dst.as_mut_ptr(), 4096)
                .unwrap()
        };
        reader.flush().unwrap();
        reader.queue[0].started -= TIMEOUT;
        let mut out = Vec::new();
        assert_eq!(
            reader.poll_completions(&mut out).unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
        assert!(reader.cancel_and_drain(Duration::ZERO, &mut out));
        assert_eq!(
            out,
            [IoCompletion {
                op_id: 77,
                ok: false
            }]
        );
        server.join().unwrap();
    }
}
