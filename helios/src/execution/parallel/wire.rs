/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::io::{ErrorKind, Read, Write};
use std::time::Duration;

use crate::cache::Fence;
use crate::execution::{ExecutionManifest, FrameCompletion, OwnedUpload, RankStream, Upload};
use crate::{Error, ExecutionError, Failure, Result};

pub(super) const HELLO: u8 = 1;
pub(super) const PREPARE: u8 = 2;
pub(super) const READY: u8 = 3;
pub(super) const COMMIT: u8 = 4;
pub(super) const COMPLETE: u8 = 5;
pub(super) const DRAIN: u8 = 6;
pub(super) const DRAINED: u8 = 7;
pub(super) const RELEASE: u8 = 8;
pub(super) const FAILED: u8 = 9;
pub(super) const PREPARE_MORE: u8 = 10;
pub(super) const TUNE: u8 = 11;
pub(super) const TUNED: u8 = 12;
pub(super) const STARTED: u8 = 13;
const MAX_PACKET: usize = 64 * 1024 * 1024;
const SEND_BUF_RETAIN_LIMIT: usize = 64 * 1024;
pub(super) const TIMEOUT: Duration = Duration::from_secs(120);

pub(super) fn invalid(message: impl Into<String>) -> Error {
    Error::execution(ExecutionError::Worker, message)
}

fn io(error: std::io::Error) -> Error {
    ExecutionError::Worker(Failure::caused_by(
        "tensor-parallel control socket failed",
        error,
    ))
    .into()
}

trait ControlStream: Write {
    fn set_blocking(&self) -> std::io::Result<()>;
}

impl ControlStream for RankStream {
    fn set_blocking(&self) -> std::io::Result<()> {
        self.set_nonblocking(false)
    }
}

fn write_framed_packet(
    stream: &mut impl ControlStream,
    nonblocking: &mut bool,
    bytes: &[u8],
    #[cfg(test)] nonblocking_transitions: &mut usize,
    #[cfg(test)] write_calls: &mut usize,
) -> Result<()> {
    let mut written = 0;
    while written < bytes.len() {
        #[cfg(test)]
        {
            *write_calls += 1;
        }
        match stream.write(&bytes[written..]) {
            Ok(0) => {
                return Err(io(std::io::Error::new(
                    ErrorKind::WriteZero,
                    "failed to write whole tensor-parallel control packet",
                )));
            }
            Ok(count) => written += count,
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) if error.kind() == ErrorKind::WouldBlock && *nonblocking => {
                stream.set_blocking().map_err(io)?;
                *nonblocking = false;
                #[cfg(test)]
                {
                    *nonblocking_transitions += 1;
                }
            }
            Err(error) => return Err(io(error)),
        }
    }
    Ok(())
}

pub(super) struct Channel {
    #[cfg(test)]
    pub(super) stream: RankStream,
    #[cfg(not(test))]
    stream: RankStream,
    received: Vec<u8>,
    send_buf: Vec<u8>,
    nonblocking: bool,
    #[cfg(test)]
    nonblocking_transitions: usize,
    #[cfg(test)]
    write_calls: usize,
}

impl Channel {
    pub fn new(stream: impl Into<RankStream>) -> Result<Self> {
        let stream = stream.into();
        stream.set_read_timeout(Some(TIMEOUT)).map_err(io)?;
        stream.set_write_timeout(Some(TIMEOUT)).map_err(io)?;
        stream.set_nonblocking(false).map_err(io)?;
        Ok(Self {
            stream,
            received: Vec::new(),
            send_buf: Vec::new(),
            nonblocking: false,
            #[cfg(test)]
            nonblocking_transitions: 0,
            #[cfg(test)]
            write_calls: 0,
        })
    }

    pub fn nonblocking(&mut self, enabled: bool) -> Result<()> {
        if self.nonblocking == enabled {
            return Ok(());
        }
        self.stream.set_nonblocking(enabled).map_err(io)?;
        self.nonblocking = enabled;
        #[cfg(test)]
        {
            self.nonblocking_transitions += 1;
        }
        Ok(())
    }

    pub fn idle(&self, enabled: bool) -> Result<()> {
        self.stream
            .set_read_timeout(if enabled { None } else { Some(TIMEOUT) })
            .map_err(io)
    }

    pub fn shutdown(&self, how: std::net::Shutdown) -> std::io::Result<()> {
        self.stream.shutdown(how)
    }

    pub fn send(&mut self, tag: u8, data: &[u8]) -> Result<()> {
        if data.len() > MAX_PACKET {
            return Err(invalid(
                "tensor-parallel control packet exceeds its size limit",
            ));
        }
        let payload_len = u32::try_from(data.len()).map_err(|_| {
            invalid("tensor-parallel control packet exceeds its size limit")
        })?;
        self.send_buf.clear();
        self.send_buf.reserve(5 + data.len());
        self.send_buf.push(tag);
        self.send_buf.extend_from_slice(&payload_len.to_le_bytes());
        self.send_buf.extend_from_slice(data);
        let result = write_framed_packet(
            &mut self.stream,
            &mut self.nonblocking,
            &self.send_buf,
            #[cfg(test)]
            &mut self.nonblocking_transitions,
            #[cfg(test)]
            &mut self.write_calls,
        );
        self.send_buf.clear();
        if self.send_buf.capacity() > SEND_BUF_RETAIN_LIMIT {
            self.send_buf.shrink_to(SEND_BUF_RETAIN_LIMIT);
        }
        result
    }

    pub fn poll(&mut self) -> Result<Option<(u8, Vec<u8>)>> {
        loop {
            let needed = if self.received.len() < 5 {
                5
            } else {
                let size = u32::from_le_bytes(self.received[1..5].try_into().unwrap()) as usize;
                if size > MAX_PACKET {
                    return Err(invalid("oversized tensor-parallel control packet"));
                }
                5 + size
            };
            if self.received.len() == needed && needed >= 5 {
                let bytes = std::mem::take(&mut self.received);
                if bytes[0] == FAILED {
                    return Err(invalid(format!(
                        "tensor-parallel peer failed: {}",
                        String::from_utf8_lossy(&bytes[5..])
                    )));
                }
                return Ok(Some((bytes[0], bytes[5..].to_vec())));
            }
            let mut bytes = [0; 8192];
            let count = bytes.len().min(needed - self.received.len());
            match self.stream.read(&mut bytes[..count]) {
                Ok(0) => return Err(invalid("tensor-parallel peer disconnected")),
                Ok(count) => self.received.extend_from_slice(&bytes[..count]),
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Err(error) if error.kind() == ErrorKind::WouldBlock => return Ok(None),
                Err(error) => return Err(io(error)),
            }
        }
    }

    /// Wait for the next message, without a deadline when `idle`.
    pub fn wait(&mut self, idle: bool) -> Result<(u8, Vec<u8>)> {
        self.nonblocking(false)?;
        self.idle(idle)?;
        let message = self.poll();
        self.idle(false)?;
        message?.ok_or_else(|| invalid("tensor-parallel control deadline expired"))
    }

    pub fn receive(&mut self, expected: u8) -> Result<Vec<u8>> {
        let (tag, data) = self.wait(false)?;
        if tag != expected {
            return Err(invalid(format!(
                "expected rank message {expected}, received {tag}"
            )));
        }
        Ok(data)
    }
}

pub(super) fn number(bytes: &mut Vec<u8>, value: usize) {
    bytes.extend_from_slice(&(value as u64).to_le_bytes());
}

fn string(bytes: &mut Vec<u8>, value: &str) {
    number(bytes, value.len());
    bytes.extend_from_slice(value.as_bytes());
}

pub(super) struct Reader<'a>(pub &'a [u8]);
impl<'a> Reader<'a> {
    pub fn bytes(&mut self, count: usize) -> Result<&'a [u8]> {
        if count > self.0.len() {
            return Err(invalid("truncated tensor-parallel control packet"));
        }
        let (value, rest) = self.0.split_at(count);
        self.0 = rest;
        Ok(value)
    }
    pub fn number(&mut self) -> Result<usize> {
        usize::try_from(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
            .map_err(|_| invalid("unaddressable tensor-parallel control value"))
    }
    pub fn end(self) -> Result<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(invalid("trailing tensor-parallel control bytes"))
        }
    }
}

pub(super) fn validate_completion_packet(manifest: &ExecutionManifest) -> Result<()> {
    let readiness = manifest.buffers.iter().find(|buffer| buffer.name == "readiness_timestamps")
        .map_or(0, |buffer| buffer.shape[1] / 3);
    let sidecars = usize::from(manifest.graphs.iter().any(|graph| graph.confidence_width > 0))
        + usize::from(manifest.buffers.iter().any(|buffer| buffer.name == "completion_speculative_survival"));
    let bytes = manifest.request_capacity().checked_mul(manifest.completion_fields())
        .and_then(|n| n.checked_mul(8))
        .and_then(|n| manifest.request_capacity().checked_mul(manifest.completion_token_capacity - 1)
            .and_then(|sidecar| sidecar.checked_mul(4 * sidecars)).and_then(|sidecar| n.checked_add(sidecar)))
        .and_then(|n| n.checked_add((9 + 2 * readiness) * 8));
    if bytes.is_none_or(|bytes| bytes > MAX_PACKET) {
        return Err(invalid("prepared completion frame exceeds the tensor-parallel control packet capacity"));
    }
    Ok(())
}

/// Logical I/O schema only; CUDA addresses and handles never cross processes.
pub(super) fn layout(manifest: &ExecutionManifest) -> Vec<u8> {
    let mut bytes = Vec::new();
    for value in [
        6,
        manifest.completion_token_capacity,
        manifest.max_active,
        manifest.input_frame_bytes,
        manifest.buffers.len(),
        manifest.graphs.len(),
    ] {
        number(&mut bytes, value);
    }
    for buffer in &manifest.buffers {
        string(&mut bytes, &buffer.name);
        string(&mut bytes, &format!("{:?}", buffer.dtype));
        number(&mut bytes, buffer.nbytes);
        number(&mut bytes, buffer.shape.len());
        for value in buffer.shape.iter().chain(&buffer.strides) {
            number(&mut bytes, *value);
        }
    }
    for graph in &manifest.graphs {
        string(&mut bytes, &graph.name);
        string(
            &mut bytes,
            &format!("{:?}/{:?}", graph.kind, graph.sampling_mode),
        );
        for value in [
            graph.batch_capacity,
            graph.token_capacity,
            graph.confidence_width,
            graph.packed_token_capacity,
            graph.prefill_capacity,
            graph.input_bindings.len(),
        ] {
            number(&mut bytes, value);
        }
        if graph.kind == super::super::GraphKind::Speculative {
            number(&mut bytes, graph.draft_tokens);
        }
        number(&mut bytes, graph.tuned_bindings.len());
        for binding in &graph.tuned_bindings {
            string(&mut bytes, &binding.buffer);
            string(&mut bytes, &binding.tuning_graph);
        }
        for binding in &graph.input_bindings {
            string(&mut bytes, &binding.buffer_name);
            number(&mut bytes, binding.host_offset);
            number(&mut bytes, binding.nbytes);
        }
    }
    number(&mut bytes, manifest.tuning_graphs.len());
    for graph in &manifest.tuning_graphs {
        string(&mut bytes, &graph.name);
        string(&mut bytes, &graph.status_buffer);
        number(&mut bytes, graph.outputs.len());
        for output in &graph.outputs { string(&mut bytes, output); }
    }
    number(&mut bytes, manifest.persistent_workers.len());
    for worker in &manifest.persistent_workers {
        number(&mut bytes, worker.worker_sm_count as usize);
        string(&mut bytes, &worker.graph);
        number(&mut bytes, worker.metrics_count);
    }
    number(&mut bytes, usize::from(manifest.cache.is_some()));
    if let Some(cache) = &manifest.cache {
        for value in [cache.page_tokens, cache.page_capacity, cache.row_capacity] {
            number(&mut bytes, value as usize);
        }
        number(&mut bytes, cache.snapshot_pages.len());
        for range in &cache.snapshot_pages {
            number(&mut bytes, range.start as usize);
            number(&mut bytes, range.end as usize);
        }
    }
    bytes
}

/// Split validated uploads into bounded packets while preserving element alignment.
pub(super) fn prepare(
    manifest: &ExecutionManifest,
    fence: Fence,
    graph: usize,
    grammar: bool,
    uploads: &[Upload<'_>],
    mut send: impl FnMut(u8, &[u8]) -> Result<()>,
) -> Result<()> {
    let capacity = uploads.iter().fold(32usize, |size, upload| {
        size.saturating_add(24).saturating_add(upload.bytes.len())
    }).min(MAX_PACKET);
    let mut packet = Vec::with_capacity(capacity);
    for value in [fence.0 as usize, graph, usize::from(grammar), 0] {
        number(&mut packet, value);
    }
    let mut count = 0;
    let mut flush = |packet: &mut Vec<u8>, count: &mut usize, tag| -> Result<()> {
        packet[24..32].copy_from_slice(&(*count as u64).to_le_bytes());
        send(tag, packet)?;
        packet.truncate(32);
        *count = 0;
        Ok(())
    };
    for upload in uploads {
        let index = manifest.buffers.iter()
            .position(|buffer| buffer.name == upload.buffer)
            .ok_or_else(|| invalid("rank upload buffer is absent"))?;
        let alignment = manifest.buffers[index].dtype.size();
        let mut offset = upload.offset;
        let mut bytes = upload.bytes;
        while !bytes.is_empty() {
            let available = MAX_PACKET.saturating_sub(packet.len() + 24);
            let size = (available / alignment * alignment).min(bytes.len());
            if size == 0 {
                flush(&mut packet, &mut count, PREPARE_MORE)?;
                continue;
            }
            for value in [index, offset, size] {
                number(&mut packet, value);
            }
            packet.extend_from_slice(&bytes[..size]);
            count += 1;
            offset += size;
            bytes = &bytes[size..];
        }
    }
    flush(&mut packet, &mut count, PREPARE)
}

pub(super) fn receive_prepare(
    channel: &mut Channel,
    manifest: &ExecutionManifest,
    mut tag: u8,
    mut bytes: Vec<u8>,
) -> Result<(Fence, usize, bool, Vec<OwnedUpload>)> {
    let mut identity = None;
    let mut remaining = manifest.input_frame_bytes;
    let mut owned: Vec<OwnedUpload> = Vec::new();
    loop {
        if ![PREPARE, PREPARE_MORE].contains(&tag) {
            return Err(invalid("expected rank prepare packet"));
        }
        let mut reader = Reader(&bytes);
        let fence = Fence(reader.number()? as u64);
        let graph = reader.number()?;
        let grammar = match reader.number()? {
            0 => false,
            1 => true,
            _ => return Err(invalid("invalid grammar flag")),
        };
        let received = (fence, graph, grammar);
        if identity.is_some_and(|expected| expected != received) {
            return Err(invalid("rank prepare packet identity differs"));
        }
        identity = Some(received);
        let part = uploads(manifest, &mut reader, &mut remaining)?;
        reader.end()?;
        if tag == PREPARE_MORE && part.is_empty() {
            return Err(invalid("empty rank prepare continuation"));
        }
        for upload in part {
            if let Some(previous) = owned.last_mut().filter(|previous| {
                previous.buffer == upload.buffer
                    && previous.offset.checked_add(previous.bytes.len()) == Some(upload.offset)
            }) {
                previous.bytes.extend_from_slice(&upload.bytes);
            } else {
                owned.push(upload);
            }
        }
        if tag == PREPARE {
            return Ok((fence, graph, grammar, owned));
        }
        (tag, bytes) = channel.wait(false)?;
    }
}

pub(super) fn uploads(
    manifest: &ExecutionManifest,
    data: &mut Reader<'_>,
    remaining: &mut usize,
) -> Result<Vec<OwnedUpload>> {
    let count = data.number()?;
    if count > manifest.input_frame_bytes || count > data.0.len() / 24 {
        return Err(invalid("invalid rank upload count"));
    }
    let mut uploads = Vec::with_capacity(count);
    for _ in 0..count {
        let buffer = manifest
            .buffers
            .get(data.number()?)
            .ok_or_else(|| invalid("rank upload buffer index out of range"))?;
        let offset = data.number()?;
        let count = data.number()?;
        if count == 0 || count > *remaining {
            return Err(invalid("rank uploads exceed the input-frame extent"));
        }
        *remaining -= count;
        uploads.push(OwnedUpload {
            buffer: buffer.name.clone(),
            offset,
            bytes: data.bytes(count)?.to_vec(),
        });
    }
    Ok(uploads)
}

pub(super) fn completion(value: &FrameCompletion) -> Vec<u8> {
    let mut bytes = Vec::new();
    number(&mut bytes, value.fence.0 as usize);
    number(&mut bytes, value.graph_index);
    number(&mut bytes, usize::from(value.timing.gpu_ns[0].is_some()));
    number(&mut bytes, value.timing.gpu_ns[0].unwrap_or(0) as usize);
    number(&mut bytes, value.timing.wall_ns as usize);
    number(&mut bytes, usize::from(value.timing.queued));
    number(&mut bytes, value.timing.readiness.map_or(0, |samples| samples.len));
    if let Some(samples) = value.timing.readiness {
        for pair in &samples.intervals[..samples.len] {
            number(&mut bytes, pair[0] as usize);
            number(&mut bytes, pair[1] as usize);
        }
    }
    number(&mut bytes, usize::from(value.proposal_confidence.is_some()));
    if let Some(rows) = &value.proposal_confidence {
        for value in rows.iter().flatten() {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    number(&mut bytes, usize::from(value.speculative_survival.is_some()));
    if let Some(rows) = &value.speculative_survival {
        for value in rows.iter().flatten() {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    for record in value.records.iter() {
        for field in record.fields() {
            bytes.extend_from_slice(&field.to_le_bytes());
        }
    }
    bytes
}

pub(super) fn proposal_confidence(reader: &mut Reader<'_>, slots: usize, token_capacity: usize) -> Result<Option<Vec<Vec<f32>>>> {
    match reader.number()? {
        0 => Ok(None),
        1 => {
            let mut rows = vec![vec![0.0; token_capacity - 1]; slots];
            for value in rows.iter_mut().flatten() {
                *value = f32::from_le_bytes(reader.bytes(4)?.try_into().unwrap());
            }
            Ok(Some(rows))
        }
        _ => Err(invalid("invalid proposal confidence presence")),
    }
}

pub(super) fn speculative_survival(reader: &mut Reader<'_>, slots: usize, token_capacity: usize) -> Result<Option<Vec<Vec<f32>>>> {
    match reader.number()? {
        0 => Ok(None),
        1 => {
            let mut rows = vec![vec![-1.0; token_capacity - 1]; slots];
            for value in rows.iter_mut().flatten() {
                *value = f32::from_le_bytes(reader.bytes(4)?.try_into().unwrap());
            }
            Ok(Some(rows))
        }
        _ => Err(invalid("invalid speculative survival presence")),
    }
}

pub(super) fn timing(reader: &mut Reader<'_>) -> Result<super::super::ExecutionTiming> {
    let present = reader.number()?;
    let gpu_ns = reader.number()? as u64;
    let wall_ns = reader.number()? as u64;
    let queued = reader.number()?;
    if present > 1 || queued > 1 || (present == 0 && gpu_ns != 0) {
        return Err(invalid("invalid rank timing interval"));
    }
    let count = reader.number()?;
    if count > super::super::MAX_READINESS_INTERVALS {
        return Err(invalid("rank readiness interval count exceeds capacity"));
    }
    let readiness = if count == 0 { None } else {
        let mut samples = super::super::ReadinessIntervals { len: count, ..Default::default() };
        for pair in &mut samples.intervals[..count] {
            *pair = [reader.number()? as u64, reader.number()? as u64];
            if pair[0] < pair[1] {
                return Err(invalid("rank readiness interval excludes part of its barrier"));
            }
        }
        Some(samples)
    };
    Ok(super::super::ExecutionTiming {
        readiness,
        gpu_ns: [
            (present == 1).then_some(gpu_ns),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ],
        wall_ns,
        queued: queued == 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::collections::VecDeque;
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Instant;

    fn tcp_nodelay_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        client.set_nodelay(true).unwrap();
        server.set_nodelay(true).unwrap();
        (client, server)
    }

    #[cfg(unix)]
    fn socket_is_nonblocking(channel: &Channel) -> bool {
        use std::os::fd::AsRawFd;
        let fd = match &channel.stream {
            RankStream::Unix(stream) => stream.as_raw_fd(),
            RankStream::Tcp(stream) => stream.as_raw_fd(),
        };
        // SAFETY: F_GETFL reads flags from the live socket without retaining its descriptor.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        assert!(flags >= 0);
        (flags & libc::O_NONBLOCK) != 0
    }

    #[test]
    fn channel_send_coalesces_single_write_preserves_wire_format_and_bounds_buffer() {
        let (client, mut server) = tcp_nodelay_pair();
        let mut sender = Channel::new(client).unwrap();

        let cases: &[(u8, Vec<u8>, bool)] = &[
            (DRAIN, Vec::new(), true),
            (READY, (0u8..64).collect(), true),
            (COMPLETE, (0u8..=255).cycle().take(512).collect(), true),
            (
                PREPARE,
                (0u8..=255).cycle().take(SEND_BUF_RETAIN_LIMIT - 5).collect(),
                false,
            ),
            (
                PREPARE,
                (0u8..=255).cycle().take(128 * 1024).collect(),
                false,
            ),
        ];

        for (tag, payload, expect_single_write) in cases {
            let writes_before = sender.write_calls;
            let expected_len = payload.len();
            let mut expected_wire = Vec::with_capacity(5 + expected_len);
            expected_wire.push(*tag);
            expected_wire.extend_from_slice(&(expected_len as u32).to_le_bytes());
            expected_wire.extend_from_slice(payload);

            std::thread::scope(|scope| {
                let reader = scope.spawn(|| {
                    let mut raw = vec![0u8; 5 + expected_len];
                    server.read_exact(&mut raw).unwrap();
                    raw
                });
                sender.send(*tag, payload).unwrap();
                let raw = reader.join().unwrap();
                assert_eq!(raw, expected_wire);
            });

            if *expect_single_write {
                assert_eq!(
                    sender.write_calls - writes_before,
                    1,
                    "control packet of {} bytes must emit a single write call",
                    payload.len()
                );
            }
            assert!(sender.send_buf.is_empty());
            assert!(
                sender.send_buf.capacity() <= SEND_BUF_RETAIN_LIMIT,
                "send_buf capacity {} exceeded retain limit {} after {} byte send",
                sender.send_buf.capacity(),
                SEND_BUF_RETAIN_LIMIT,
                payload.len()
            );
        }
    }

    #[test]
    fn channel_nonblocking_caches_transitions_across_spin_polls_and_wait_handoff() {
        let (client, server) = tcp_nodelay_pair();
        let mut sender = Channel::new(client).unwrap();
        let mut receiver = Channel::new(server).unwrap();
        assert!(!receiver.nonblocking);
        assert_eq!(receiver.nonblocking_transitions, 0);

        for _ in 0..1000 {
            receiver.nonblocking(true).unwrap();
            assert!(receiver.poll().unwrap().is_none());
        }
        assert_eq!(
            receiver.nonblocking_transitions, 1,
            "1,000 nonblocking spin polls must execute at most one mode transition"
        );
        #[cfg(unix)]
        assert!(socket_is_nonblocking(&receiver));

        sender.nonblocking(true).unwrap();
        assert_eq!(sender.nonblocking_transitions, 1);
        let payload = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let writes_before = sender.write_calls;
        sender.send(READY, &payload).unwrap();
        assert_eq!(sender.write_calls - writes_before, 1);
        assert_eq!(
            sender.nonblocking_transitions, 1,
            "small nonblocking send must not toggle socket mode when buffer has room"
        );

        assert_eq!(receiver.receive(READY).unwrap(), payload);
        assert!(!receiver.nonblocking);
        assert_eq!(receiver.nonblocking_transitions, 2);
        #[cfg(unix)]
        assert!(!socket_is_nonblocking(&receiver));

        receiver.nonblocking(false).unwrap();
        assert_eq!(receiver.nonblocking_transitions, 2);
    }

    #[test]
    fn channel_send_handles_large_payload_in_nonblocking_mode_over_loopback_tcp() {
        let (client, server) = tcp_nodelay_pair();
        let mut sender = Channel::new(client).unwrap();
        let mut receiver = Channel::new(server).unwrap();
        sender.nonblocking(true).unwrap();

        let payload: Vec<u8> = (0u8..=255).cycle().take(4 * 1024 * 1024).collect();
        let expected = payload.clone();
        let reader = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            receiver.receive(PREPARE).unwrap()
        });

        sender.send(PREPARE, &payload).unwrap();
        let received = reader.join().unwrap();
        assert_eq!(received, expected);
        assert!(sender.send_buf.capacity() <= SEND_BUF_RETAIN_LIMIT);
        #[cfg(unix)]
        assert_eq!(socket_is_nonblocking(&sender), sender.nonblocking);
    }

    struct ScriptedStream {
        outcomes: VecDeque<std::io::Result<usize>>,
        written: Vec<u8>,
        set_blocking_calls: Cell<usize>,
        fail_set_blocking: bool,
    }

    impl Write for ScriptedStream {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            match self.outcomes.pop_front().unwrap_or(Ok(buf.len())) {
                Ok(n) => {
                    let count = n.min(buf.len());
                    self.written.extend_from_slice(&buf[..count]);
                    Ok(count)
                }
                Err(error) => Err(error),
            }
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl ControlStream for ScriptedStream {
        fn set_blocking(&self) -> std::io::Result<()> {
            self.set_blocking_calls
                .set(self.set_blocking_calls.get() + 1);
            if self.fail_set_blocking {
                Err(std::io::Error::other("set_blocking failed"))
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn write_framed_packet_handles_partial_interrupted_wouldblock_and_errors() {
        let frame = b"0123456789abcdef";

        // Partial write + Interrupted + WouldBlock triggers blocking fallback and completes cleanly.
        let mut stream = ScriptedStream {
            outcomes: VecDeque::from([
                Ok(3),
                Err(std::io::Error::from(ErrorKind::Interrupted)),
                Err(std::io::Error::from(ErrorKind::WouldBlock)),
                Ok(5),
                Ok(8),
            ]),
            written: Vec::new(),
            set_blocking_calls: Cell::new(0),
            fail_set_blocking: false,
        };
        let mut nonblocking = true;
        let mut transitions = 0;
        let mut write_calls = 0;
        write_framed_packet(
            &mut stream,
            &mut nonblocking,
            frame,
            &mut transitions,
            &mut write_calls,
        )
        .unwrap();
        assert_eq!(stream.written, frame);
        assert!(!nonblocking);
        assert_eq!(stream.set_blocking_calls.get(), 1);
        assert_eq!(transitions, 1);
        assert_eq!(write_calls, 5);

        // Blocking-mode WouldBlock (SO_SNDTIMEO expiry) must propagate as an error.
        let mut timeout_stream = ScriptedStream {
            outcomes: VecDeque::from([Err(std::io::Error::from(ErrorKind::WouldBlock))]),
            written: Vec::new(),
            set_blocking_calls: Cell::new(0),
            fail_set_blocking: false,
        };
        let mut nonblocking = false;
        let mut transitions = 0;
        let mut write_calls = 0;
        assert!(write_framed_packet(
            &mut timeout_stream,
            &mut nonblocking,
            frame,
            &mut transitions,
            &mut write_calls,
        )
        .is_err());
        assert!(!nonblocking);
        assert_eq!(timeout_stream.set_blocking_calls.get(), 0);
        assert_eq!(transitions, 0);

        // WriteZero must propagate as an error.
        let mut zero_stream = ScriptedStream {
            outcomes: VecDeque::from([Ok(0)]),
            written: Vec::new(),
            set_blocking_calls: Cell::new(0),
            fail_set_blocking: false,
        };
        let mut nonblocking = false;
        let mut transitions = 0;
        let mut write_calls = 0;
        assert!(write_framed_packet(
            &mut zero_stream,
            &mut nonblocking,
            frame,
            &mut transitions,
            &mut write_calls,
        )
        .is_err());

        // Failed set_blocking must preserve cached nonblocking=true.
        let mut failing_switch = ScriptedStream {
            outcomes: VecDeque::from([Err(std::io::Error::from(ErrorKind::WouldBlock))]),
            written: Vec::new(),
            set_blocking_calls: Cell::new(0),
            fail_set_blocking: true,
        };
        let mut nonblocking = true;
        let mut transitions = 0;
        let mut write_calls = 0;
        assert!(write_framed_packet(
            &mut failing_switch,
            &mut nonblocking,
            frame,
            &mut transitions,
            &mut write_calls,
        )
        .is_err());
        assert!(nonblocking);
        assert_eq!(failing_switch.set_blocking_calls.get(), 1);
        assert_eq!(transitions, 0);
    }

    fn legacy_send(
        stream: &mut RankStream,
        tag: u8,
        data: &[u8],
        write_counter: &mut usize,
    ) -> Result<()> {
        let mut header = [0u8; 5];
        header[0] = tag;
        header[1..].copy_from_slice(&(data.len() as u32).to_le_bytes());
        *write_counter += 1;
        stream.write_all(&header).map_err(io)?;
        *write_counter += 1;
        stream.write_all(data).map_err(io)
    }

    fn percentile_us(sorted_ns: &[u64], pct: usize) -> f64 {
        let idx = ((sorted_ns.len() - 1) * pct) / 100;
        sorted_ns[idx] as f64 / 1000.0
    }

    /// Standalone 4-rank (rank 0 + 3 peers) loopback TCP (`TCP_NODELAY = true`) control
    /// round-trip benchmark (`PREPARE` -> `READY` -> `COMMIT` -> `COMPLETE`).
    /// Run with:
    /// `cargo test --locked --release --manifest-path helios/Cargo.toml --features runtime-core,server bench_four_peer_loopback_control_round_trip -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_four_peer_loopback_control_round_trip() {
        const PEERS: usize = 3;
        const WARMUP: usize = 200;
        const STEPS: usize = 2000;
        let prepare_payload = vec![0x11u8; 256];
        let ready_payload = vec![0x22u8; 16];
        let commit_payload = vec![0x33u8; 16];
        let complete_payload = vec![0x44u8; 512];

        // Arm A: uncached set_nonblocking toggle per poll + split two-write send.
        let legacy_writes = Arc::new(AtomicUsize::new(0));
        let legacy_toggles = Arc::new(AtomicUsize::new(0));
        let mut legacy_root_channels = Vec::with_capacity(PEERS);
        let mut legacy_peer_channels = Vec::with_capacity(PEERS);
        for _ in 0..PEERS {
            let (root, peer) = tcp_nodelay_pair();
            legacy_root_channels.push(Channel::new(root).unwrap());
            legacy_peer_channels.push(Channel::new(peer).unwrap());
        }
        let mut legacy_latencies_ns = Vec::with_capacity(STEPS);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(PEERS);
            for mut peer in legacy_peer_channels {
                let writes = Arc::clone(&legacy_writes);
                let toggles = Arc::clone(&legacy_toggles);
                let ready = ready_payload.clone();
                let complete = complete_payload.clone();
                handles.push(scope.spawn(move || {
                    let mut local_writes = 0usize;
                    let mut local_toggles = 0usize;
                    for _ in 0..(WARMUP + STEPS) {
                        loop {
                            peer.stream.set_nonblocking(true).unwrap();
                            local_toggles += 1;
                            let msg = peer.poll().unwrap();
                            peer.stream.set_nonblocking(false).unwrap();
                            local_toggles += 1;
                            if let Some((tag, _)) = msg {
                                assert_eq!(tag, PREPARE);
                                break;
                            }
                            std::thread::yield_now();
                        }
                        legacy_send(&mut peer.stream, READY, &ready, &mut local_writes).unwrap();
                        loop {
                            peer.stream.set_nonblocking(true).unwrap();
                            local_toggles += 1;
                            let msg = peer.poll().unwrap();
                            peer.stream.set_nonblocking(false).unwrap();
                            local_toggles += 1;
                            if let Some((tag, _)) = msg {
                                assert_eq!(tag, COMMIT);
                                break;
                            }
                            std::thread::yield_now();
                        }
                        legacy_send(&mut peer.stream, COMPLETE, &complete, &mut local_writes)
                            .unwrap();
                    }
                    writes.fetch_add(local_writes, Ordering::Relaxed);
                    toggles.fetch_add(local_toggles, Ordering::Relaxed);
                    assert!(peer.receive(DRAIN).unwrap().is_empty());
                }));
            }
            let mut root_writes = 0usize;
            let mut root_toggles = 0usize;
            for step in 0..(WARMUP + STEPS) {
                let start = Instant::now();
                for peer in &mut legacy_root_channels {
                    legacy_send(&mut peer.stream, PREPARE, &prepare_payload, &mut root_writes)
                        .unwrap();
                }
                let mut ready_seen = [false; PEERS];
                while !ready_seen.iter().all(|r| *r) {
                    for (idx, peer) in legacy_root_channels.iter_mut().enumerate() {
                        if ready_seen[idx] {
                            continue;
                        }
                        peer.stream.set_nonblocking(true).unwrap();
                        root_toggles += 1;
                        while let Some((tag, _)) = peer.poll().unwrap() {
                            assert_eq!(tag, READY);
                            ready_seen[idx] = true;
                        }
                        peer.stream.set_nonblocking(false).unwrap();
                        root_toggles += 1;
                    }
                }
                for peer in &mut legacy_root_channels {
                    legacy_send(&mut peer.stream, COMMIT, &commit_payload, &mut root_writes)
                        .unwrap();
                }
                let mut done_seen = [false; PEERS];
                while !done_seen.iter().all(|d| *d) {
                    for (idx, peer) in legacy_root_channels.iter_mut().enumerate() {
                        if done_seen[idx] {
                            continue;
                        }
                        peer.stream.set_nonblocking(true).unwrap();
                        root_toggles += 1;
                        while let Some((tag, _)) = peer.poll().unwrap() {
                            assert_eq!(tag, COMPLETE);
                            done_seen[idx] = true;
                        }
                        peer.stream.set_nonblocking(false).unwrap();
                        root_toggles += 1;
                    }
                }
                if step >= WARMUP {
                    legacy_latencies_ns.push(start.elapsed().as_nanos() as u64);
                }
            }
            for peer in &mut legacy_root_channels {
                peer.send(DRAIN, &[]).unwrap();
            }
            for handle in handles {
                handle.join().unwrap();
            }
            legacy_writes.fetch_add(root_writes, Ordering::Relaxed);
            legacy_toggles.fetch_add(root_toggles, Ordering::Relaxed);
        });

        // Arm B: coalesced single-packet Channel::send + cached nonblocking state.
        let mut opt_root_channels = Vec::with_capacity(PEERS);
        let mut opt_peer_channels = Vec::with_capacity(PEERS);
        for _ in 0..PEERS {
            let (root, peer) = tcp_nodelay_pair();
            opt_root_channels.push(Channel::new(root).unwrap());
            opt_peer_channels.push(Channel::new(peer).unwrap());
        }
        let opt_peer_writes = Arc::new(AtomicUsize::new(0));
        let opt_peer_toggles = Arc::new(AtomicUsize::new(0));
        let mut opt_latencies_ns = Vec::with_capacity(STEPS);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(PEERS);
            for mut peer in opt_peer_channels {
                let writes = Arc::clone(&opt_peer_writes);
                let toggles = Arc::clone(&opt_peer_toggles);
                let ready = ready_payload.clone();
                let complete = complete_payload.clone();
                handles.push(scope.spawn(move || {
                    for _ in 0..(WARMUP + STEPS) {
                        loop {
                            peer.nonblocking(true).unwrap();
                            if let Some((tag, _)) = peer.poll().unwrap() {
                                assert_eq!(tag, PREPARE);
                                break;
                            }
                            std::thread::yield_now();
                        }
                        peer.send(READY, &ready).unwrap();
                        loop {
                            peer.nonblocking(true).unwrap();
                            if let Some((tag, _)) = peer.poll().unwrap() {
                                assert_eq!(tag, COMMIT);
                                break;
                            }
                            std::thread::yield_now();
                        }
                        peer.send(COMPLETE, &complete).unwrap();
                    }
                    writes.fetch_add(peer.write_calls, Ordering::Relaxed);
                    toggles.fetch_add(peer.nonblocking_transitions, Ordering::Relaxed);
                    assert!(peer.receive(DRAIN).unwrap().is_empty());
                }));
            }
            for step in 0..(WARMUP + STEPS) {
                let start = Instant::now();
                for peer in &mut opt_root_channels {
                    peer.send(PREPARE, &prepare_payload).unwrap();
                }
                let mut ready_seen = [false; PEERS];
                while !ready_seen.iter().all(|r| *r) {
                    for (idx, peer) in opt_root_channels.iter_mut().enumerate() {
                        if ready_seen[idx] {
                            continue;
                        }
                        peer.nonblocking(true).unwrap();
                        while let Some((tag, _)) = peer.poll().unwrap() {
                            assert_eq!(tag, READY);
                            ready_seen[idx] = true;
                        }
                    }
                }
                for peer in &mut opt_root_channels {
                    peer.send(COMMIT, &commit_payload).unwrap();
                }
                let mut done_seen = [false; PEERS];
                while !done_seen.iter().all(|d| *d) {
                    for (idx, peer) in opt_root_channels.iter_mut().enumerate() {
                        if done_seen[idx] {
                            continue;
                        }
                        peer.nonblocking(true).unwrap();
                        while let Some((tag, _)) = peer.poll().unwrap() {
                            assert_eq!(tag, COMPLETE);
                            done_seen[idx] = true;
                        }
                    }
                }
                if step >= WARMUP {
                    opt_latencies_ns.push(start.elapsed().as_nanos() as u64);
                }
            }
            let root_writes: usize = opt_root_channels.iter().map(|c| c.write_calls).sum();
            let root_toggles: usize = opt_root_channels
                .iter()
                .map(|c| c.nonblocking_transitions)
                .sum();
            for peer in &mut opt_root_channels {
                peer.send(DRAIN, &[]).unwrap();
            }
            for handle in handles {
                handle.join().unwrap();
            }
            opt_peer_writes.fetch_add(root_writes, Ordering::Relaxed);
            opt_peer_toggles.fetch_add(root_toggles, Ordering::Relaxed);
        });

        let opt_writes = opt_peer_writes.load(Ordering::Relaxed);
        let opt_toggles = opt_peer_toggles.load(Ordering::Relaxed);
        let leg_writes = legacy_writes.load(Ordering::Relaxed);
        let leg_toggles = legacy_toggles.load(Ordering::Relaxed);

        legacy_latencies_ns.sort_unstable();
        opt_latencies_ns.sort_unstable();
        let leg_mean = legacy_latencies_ns.iter().sum::<u64>() as f64
            / legacy_latencies_ns.len() as f64
            / 1000.0;
        let opt_mean =
            opt_latencies_ns.iter().sum::<u64>() as f64 / opt_latencies_ns.len() as f64 / 1000.0;

        eprintln!(
            "4-rank loopback TCP_NODELAY control round-trip ({WARMUP} warmup + {STEPS} steps):"
        );
        eprintln!(
            "  baseline (2-write + uncached set_nonblocking): median={:.2} us  p95={:.2} us  p99={:.2} us  mean={:.2} us  writes={}  set_nonblocking={}",
            percentile_us(&legacy_latencies_ns, 50),
            percentile_us(&legacy_latencies_ns, 95),
            percentile_us(&legacy_latencies_ns, 99),
            leg_mean,
            leg_writes,
            leg_toggles,
        );
        eprintln!(
            "  candidate (1-write + cached set_nonblocking):  median={:.2} us  p95={:.2} us  p99={:.2} us  mean={:.2} us  writes={}  set_nonblocking={}",
            percentile_us(&opt_latencies_ns, 50),
            percentile_us(&opt_latencies_ns, 95),
            percentile_us(&opt_latencies_ns, 99),
            opt_mean,
            opt_writes,
            opt_toggles,
        );
        assert!(opt_writes * 2 <= leg_writes);
        assert!(opt_toggles <= PEERS * 2);
    }
}
