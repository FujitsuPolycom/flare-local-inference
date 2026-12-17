/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Standalone remote Engram table client and pure-CPU TCP server.
//!
//! The remote Engram wire protocol (magic `FLENG\x01`) decouples table identity from
//! single-export envelopes and tensor-parallel sharding:
//! - Every table is addressed by a canonical `logical_table_id: [u8; 32]` (SHA-256 of
//!   model identity, layer, full table rows, encoding, global scale, and `EngramHash` geometry).
//! - All gathers operate in unified global row space `[0 .. total_rows)`. Clients translate
//!   shard-local row IDs via `first_row + local_id`, and servers resolve signed slices
//!   (`ServedSlice`) backed by single-pass SHA-256 verified read-only DRAM (`--storage ram`).
//! - Clients query `CATALOG` once per load across configured endpoints, verify aggregate
//!   connection capacity, select one server per reader for its exact signed interval and
//!   `fleng-slice-v1` payload digest, verify startup boundary/interior samples, and serve
//!   gathers through bounded preallocated scratch and persistent TCP lanes.

use super::{
    Stats,
    reader::{Planes, Resident, gather_resident, gather_resident_pair_default},
};
use crate::Result;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    io::{self, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const MAGIC: [u8; 6] = *b"FLENG\x01";
const MSG_HELLO: u8 = 1;
const MSG_HELLO_ACK: u8 = 2;
const MSG_GATHER: u8 = 3;
const MSG_GATHER_RESP: u8 = 4;
const MSG_CATALOG: u8 = 5;
const MSG_CATALOG_RESP: u8 = 6;
const FLAG_FETCH_SCALES: u8 = 1;
const FRAME_PREFIX_LEN: usize = 8;
const HELLO_LEN: usize = 104;
const HELLO_ACK_HDR: usize = 10;
const GATHER_HDR: usize = 14;
pub(crate) const GATHER_RESP_HDR: usize = 15;
const CATALOG_REQ_LEN: usize = 8;
pub(crate) const CATALOG_RESP_HDR: usize = 26;
pub(crate) const CATALOG_ENTRY_LEN: usize = 96;
pub(crate) const MAX_CATALOG_ENTRIES: usize = 4096;
const MAX_ERR_LEN: usize = 512;
const MAX_WORKERS: usize = 8;
const PARALLEL_MIN_ROWS_PER_LANE: usize = 64;
const SAMPLE_MAX_ROWS: usize = 8;
const IO_TIMEOUT: Duration = Duration::from_secs(30);
const KEEPALIVE_IDLE: Duration = Duration::from_secs(30);
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);
const KEEPALIVE_PROBES: u32 = 3;
const POLL_SLICE: Duration = Duration::from_millis(20);
const ACCEPT_POLL: Duration = Duration::from_millis(10);
const MIN_DISCOVERY_CONNS: usize = 4;
const MAX_DISCOVERY_CONNS: usize = 64;
/// Default standalone remote Engram server data-lane limit when `--max-connections` is omitted.
pub const DEFAULT_MAX_CONNECTIONS: usize = 256;

/// Maximum row IDs accepted in a single `GATHER` frame.
pub const MAX_BATCH_ROWS: u32 = 1 << 20;
const MAX_RESPONSE_BYTES: usize = 256 << 20;
pub(crate) const MAX_AGGREGATE_RESPONSE_BYTES: usize = 512 << 20;
/// Maximum retained client network scratch payload bytes per table reader.
pub(crate) const REMOTE_SCRATCH_CAP_BYTES: usize = 4 << 20;

/// Exact server working-memory charge for a single `GATHER` frame of `row_count` rows with
/// `wire_row_bytes` payload bytes per row (`weight_row_bytes + optional scale_row_bytes`).
///
/// The server drops `raw_ids` (`8 * n`) before allocating `resp_buf` (`GATHER_RESP_HDR + n * wire_row_bytes`),
/// while holding `local_ids` (`8 * n`) across both phases, so peak live heap capacity is
/// `8 * n + max(8 * n, GATHER_RESP_HDR + n * wire_row_bytes)`.
pub(crate) fn gather_working_bytes(row_count: usize, wire_row_bytes: usize) -> Option<u64> {
    let n = row_count as u64;
    let id_bytes = n.checked_mul(std::mem::size_of::<u64>() as u64)?;
    let local_bytes = n.checked_mul(std::mem::size_of::<i64>() as u64)?;
    let payload_bytes = n.checked_mul(wire_row_bytes as u64)?;
    let frame_bytes = (GATHER_RESP_HDR as u64).checked_add(payload_bytes)?;
    local_bytes.checked_add(id_bytes.max(frame_bytes))
}

/// Largest `GATHER` row count whose server working memory fits within `max_frame_working_bytes`,
/// response payload fits within `MAX_RESPONSE_BYTES`, and batch length fits in `MAX_BATCH_ROWS`.
/// Returns `0` when even a single row exceeds `max_frame_working_bytes`.
pub(crate) fn max_gather_rows_for_working_budget(
    wire_row_bytes: usize,
    max_frame_working_bytes: u64,
) -> usize {
    let hdr = GATHER_RESP_HDR as u64;
    if max_frame_working_bytes < hdr {
        return 0;
    }
    let id_pair = (std::mem::size_of::<u64>() + std::mem::size_of::<i64>()) as u64;
    let by_ids = max_frame_working_bytes / id_pair;
    let payload_side_per_row = (std::mem::size_of::<i64>() as u64).saturating_add(wire_row_bytes as u64);
    let by_frame = (max_frame_working_bytes - hdr) / payload_side_per_row;
    let by_resp_cap = if wire_row_bytes > 0 {
        (MAX_RESPONSE_BYTES / wire_row_bytes) as u64
    } else {
        MAX_BATCH_ROWS as u64
    };
    let rows = by_ids
        .min(by_frame)
        .min(by_resp_cap)
        .min(MAX_BATCH_ROWS as u64);
    let out = usize::try_from(rows).unwrap_or(MAX_BATCH_ROWS as usize);
    debug_assert!(
        out == 0
            || gather_working_bytes(out, wire_row_bytes)
                .is_some_and(|used| used <= max_frame_working_bytes)
    );
    out
}

/// Bounded transient handshake concurrency paired with `data_connections` persistent data lanes.
pub(crate) fn handshake_cap_for_data_connections(data_connections: usize) -> usize {
    if data_connections == 0 {
        0
    } else {
        data_connections.clamp(MIN_DISCOVERY_CONNS, MAX_DISCOVERY_CONNS)
    }
}

/// Conservative physical memory reserve for kernel page tables backing `mapped_bytes` across
/// `mapping_count` private anonymous mappings populated with `page_size`-byte base pages
/// (`4 / 16 / 64 KiB`, e.g. when transparent huge pages are disabled or fragmented).
///
/// Accounts for 4-level page-table pages (8-byte entries per `page_size` table page) plus
/// up to two boundary leaf-table pages per separate mapping.
pub(crate) fn mapping_page_table_bytes(
    mapped_bytes: u64,
    mapping_count: usize,
    page_size: usize,
) -> Option<u64> {
    if page_size < 4096 || !page_size.is_power_of_two() {
        return None;
    }
    if mapped_bytes == 0 {
        return Some(0);
    }
    let ps = page_size as u64;
    let entries_per_table = ps / 8;
    let mut level_pages = mapped_bytes.div_ceil(ps);
    let mut total_pt_pages = 0u64;
    for _ in 0..4 {
        let tables = level_pages.div_ceil(entries_per_table);
        total_pt_pages = total_pt_pages.checked_add(tables)?;
        level_pages = tables;
    }
    let boundary_pages = (mapping_count as u64).checked_mul(2)?;
    total_pt_pages.checked_add(boundary_pages)?.checked_mul(ps)
}

/// Conservative per-connection physical memory reserve for handler stack pages, TLS, kernel
/// TCP receive/send socket buffers, and per-handler allocator retention on a host with
/// `page_size`-byte base pages (`4 / 16 / 64 KiB`).
pub(crate) fn server_connection_overhead_bytes(
    data_connections: usize,
    handshake_connections: usize,
    page_size: usize,
) -> Option<u64> {
    if page_size == 0 || !page_size.is_power_of_two() {
        return None;
    }
    let min_pages = (page_size as u64).checked_mul(4)?;
    let per_data = (256u64 << 10).max(min_pages);
    let per_handshake = (128u64 << 10).max(min_pages);
    let data_bytes = (data_connections as u64).checked_mul(per_data)?;
    let hs_bytes = (handshake_connections as u64).checked_mul(per_handshake)?;
    data_bytes.checked_add(hs_bytes)
}

/// Compute the canonical `FLENG\x01` logical table identity shared across all TP widths
/// and GPU architectures (`SM120`, `SM121`, `SM103`) for the same underlying model table.
#[allow(clippy::too_many_arguments)]
pub fn compute_logical_table_id(
    model_identity: &str,
    layer: u32,
    total_rows: u64,
    encoding: i32,
    global_scale: f32,
    hash_method: i32,
    orders: &[u32],
    multipliers: &[u64],
    primes: &[u64],
    offsets: &[u64],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"fleng-table-v1");
    h.update(&(model_identity.len() as u64).to_le_bytes());
    h.update(model_identity.as_bytes());
    h.update(&layer.to_le_bytes());
    h.update(&total_rows.to_le_bytes());
    h.update(&encoding.to_le_bytes());
    let scale_bits = if global_scale == 0.0 { 0u32 } else { global_scale.to_bits() };
    h.update(&scale_bits.to_le_bytes());
    h.update(&hash_method.to_le_bytes());
    h.update(&(orders.len() as u32).to_le_bytes());
    for &o in orders {
        h.update(&o.to_le_bytes());
    }
    for slice in [multipliers, primes, offsets] {
        h.update(&(slice.len() as u32).to_le_bytes());
        for &v in slice {
            h.update(&v.to_le_bytes());
        }
    }
    h.finalize().into()
}

/// One authenticated signed byte range backing part of an Engram plane slice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SignedSliceRange {
    pub payload_id: [u8; 32],
    pub offset: u64,
    pub nbytes: u64,
}

/// Compute the canonical `FLENG\x01` slice content digest binding the exact global row interval
/// `[row_start, row_end)` and ordered signed payload byte ranges `(payload_id, offset, nbytes)`.
pub fn compute_slice_payload_digest(
    row_start: u64,
    row_end: u64,
    weight_ranges: &[SignedSliceRange],
    scale_ranges: &[SignedSliceRange],
) -> [u8; 32] {
    if weight_ranges.is_empty() || row_start >= row_end {
        return [0u8; 32];
    }
    let mut h = Sha256::new();
    h.update(b"fleng-slice-v1");
    h.update(&row_start.to_le_bytes());
    h.update(&row_end.to_le_bytes());
    for ranges in [weight_ranges, scale_ranges] {
        h.update(&(ranges.len() as u32).to_le_bytes());
        for r in ranges {
            h.update(&r.payload_id);
            h.update(&r.offset.to_le_bytes());
            h.update(&r.nbytes.to_le_bytes());
        }
    }
    h.finalize().into()
}

/// Static geometry of one table reader for unified client network scratch sizing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RemoteTableScratchSpec {
    pub weight_row_bytes: usize,
    pub scale_row_bytes: usize,
    pub max_rows: usize,
}

/// Exact preallocated client scratch layout shared by `RemoteTcpReader::connect`,
/// `runtime_core::deployment_select`, `runtime_core::plan`, and `runtime_core::model`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RemoteTableScratchLayout {
    pub chunk_rows: usize,
    pub weight_row_bytes: usize,
    pub wire_scale_row_bytes: usize,
    pub wire_row_bytes: usize,
    pub primary_req_cap: usize,
    pub helper_count: usize,
    pub helper_max_ids: usize,
    pub helper_req_cap: usize,
    pub total_bytes: u64,
}

impl RemoteTableScratchLayout {
    pub(crate) fn compute(
        spec: RemoteTableScratchSpec,
        resident_scales: bool,
        workers: usize,
    ) -> Result<Self> {
        Self::compute_with_frame_cap(spec, resident_scales, workers, None)
    }

    pub(crate) fn compute_with_frame_cap(
        spec: RemoteTableScratchSpec,
        resident_scales: bool,
        workers: usize,
        max_frame_working_bytes: Option<u64>,
    ) -> Result<Self> {
        let ovf = || "remote Engram scratch budget overflow";
        let workers = workers.max(1);
        let wire_scale_row_bytes = if resident_scales { 0 } else { spec.scale_row_bytes };
        let wire_row_bytes = spec
            .weight_row_bytes
            .checked_add(wire_scale_row_bytes)
            .ok_or_else(ovf)?
            .max(1);
        let working_limit_rows = match max_frame_working_bytes {
            Some(server_cap) => {
                let server_rows = max_gather_rows_for_working_budget(wire_row_bytes, server_cap);
                if server_rows == 0 {
                    let needed = gather_working_bytes(1, wire_row_bytes).unwrap_or(u64::MAX);
                    return Err(format!(
                        "remote Engram server max_frame_working_bytes ({server_cap}) cannot fit one {wire_row_bytes}-byte row (requires {needed} working bytes)"
                    ).into());
                }
                let local_rows = max_gather_rows_for_working_budget(
                    wire_row_bytes,
                    server_cap.min(REMOTE_SCRATCH_CAP_BYTES as u64),
                )
                .max(1);
                local_rows.min(server_rows)
            }
            None => max_gather_rows_for_working_budget(
                wire_row_bytes,
                REMOTE_SCRATCH_CAP_BYTES as u64,
            )
            .max(1),
        };
        let chunk_rows = spec
            .max_rows
            .min(working_limit_rows)
            .min(MAX_BATCH_ROWS as usize)
            .max(1);
        let helper_count = workers.saturating_sub(1);
        let helper_max_ids = if helper_count > 0 { chunk_rows.div_ceil(workers) } else { 0 };
        let serial_max_ids = if helper_count == 0 {
            chunk_rows
        } else {
            chunk_rows
                .min(PARALLEL_MIN_ROWS_PER_LANE.saturating_mul(workers).saturating_sub(1))
                .max(helper_max_ids)
        };
        let primary_max_ids = serial_max_ids.max(SAMPLE_MAX_ROWS);
        let req_bytes = |n: usize| {
            n.checked_mul(std::mem::size_of::<u64>())
                .and_then(|b| GATHER_HDR.checked_add(b))
                .ok_or_else(ovf)
        };
        let primary_req_cap = req_bytes(primary_max_ids)?;
        let helper_req_cap = if helper_count > 0 { req_bytes(helper_max_ids)? } else { 0 };
        let scatter_bytes = chunk_rows
            .checked_mul(std::mem::size_of::<u64>() + std::mem::size_of::<usize>() + wire_row_bytes)
            .ok_or_else(ovf)?;
        let one_helper = helper_max_ids
            .checked_mul(std::mem::size_of::<u64>() + spec.weight_row_bytes + wire_scale_row_bytes)
            .and_then(|n| n.checked_add(helper_req_cap))
            .ok_or_else(ovf)?;
        let total_bytes = (scatter_bytes as u64)
            .checked_add(primary_req_cap as u64)
            .and_then(|n| n.checked_add((helper_count as u64).checked_mul(one_helper as u64)?))
            .ok_or_else(ovf)?;
        Ok(Self {
            chunk_rows,
            weight_row_bytes: spec.weight_row_bytes,
            wire_scale_row_bytes,
            wire_row_bytes,
            primary_req_cap,
            helper_count,
            helper_max_ids,
            helper_req_cap,
            total_bytes,
        })
    }
}

/// Compute exact preallocated client network scratch bytes across a slice of table specs.
pub(crate) fn remote_scratch_bytes_from_specs(
    specs: &[RemoteTableScratchSpec],
    workers: usize,
    resident_scales: bool,
) -> Result<u64> {
    specs.iter().try_fold(0u64, |total, &spec| {
        let layout = RemoteTableScratchLayout::compute(spec, resident_scales, workers)?;
        total
            .checked_add(layout.total_bytes)
            .ok_or_else(|| "remote Engram scratch budget overflow".into())
    })
}

/// Compute exact preallocated client network scratch bytes across all tables in `index`.
pub(crate) fn remote_scratch_bytes(
    index: &super::Index,
    max_tokens: usize,
    workers: usize,
    resident_scales: bool,
) -> Result<u64> {
    index.tables.iter().try_fold(0u64, |total, table| {
        let max_rows = max_tokens
            .checked_mul(table.heads)
            .ok_or("remote Engram row capacity overflow")?;
        let layout = RemoteTableScratchLayout::compute(
            RemoteTableScratchSpec {
                weight_row_bytes: table.planes.weights.row_bytes,
                scale_row_bytes: table.planes.scale_row_bytes(),
                max_rows,
            },
            resident_scales,
            workers,
        )?;
        total
            .checked_add(layout.total_bytes)
            .ok_or_else(|| "remote Engram scratch budget overflow".into())
    })
}

/// Deterministic sample of up to 8 global row IDs covering exact boundaries `[row_start, row_end - 1]`
/// and 6 evenly strided interior rows for fast startup connectivity and resident-scale checks.
pub fn sample_global_rows(row_start: u64, row_end: u64) -> Vec<u64> {
    if row_end <= row_start {
        return Vec::new();
    }
    let len = row_end - row_start;
    if len <= SAMPLE_MAX_ROWS as u64 {
        return (row_start..row_end).collect();
    }
    let mut out = Vec::with_capacity(SAMPLE_MAX_ROWS);
    let last = row_end - 1;
    out.push(row_start);
    for step in 1..=(SAMPLE_MAX_ROWS as u64 - 2) {
        let id = row_start + (len - 1).saturating_mul(step) / (SAMPLE_MAX_ROWS as u64 - 1);
        if out.last().copied() != Some(id) && id < last {
            out.push(id);
        }
    }
    if out.last().copied() != Some(last) {
        out.push(last);
    }
    out
}

/// One authenticated global row slice `[row_start, row_end)` served from read-only host DRAM.
pub struct ServedSlice {
    pub row_start: u64,
    pub row_end: u64,
    pub payload_digest: [u8; 32],
    weights: Arc<Resident>,
    scales: Option<Arc<Resident>>,
}

impl ServedSlice {
    pub(crate) fn new(
        row_start: u64,
        row_end: u64,
        weight_row_bytes: usize,
        scale_row_bytes: usize,
        weights: Arc<Resident>,
        scales: Option<Arc<Resident>>,
        payload_digest: [u8; 32],
    ) -> Result<Self> {
        if row_start >= row_end {
            return Err("remote Engram served slice must be non-empty".into());
        }
        if payload_digest == [0u8; 32] {
            return Err("remote Engram served slice requires a nonzero signed payload digest".into());
        }
        let rows = usize::try_from(row_end - row_start)
            .map_err(|_| "remote Engram served slice exceeds host range")?;
        if weights.bytes().len() != rows.checked_mul(weight_row_bytes).ok_or("weight overflow")? {
            return Err("remote Engram served slice weight length mismatch".into());
        }
        match (scale_row_bytes > 0, scales.as_ref()) {
            (true, Some(s_plane)) => {
                if s_plane.bytes().len() != rows.checked_mul(scale_row_bytes).ok_or("scale overflow")? {
                    return Err("remote Engram served slice scale length mismatch".into());
                }
            }
            (false, None) => {}
            _ => return Err("remote Engram served slice scale presence mismatch".into()),
        }
        Ok(Self {
            row_start,
            row_end,
            payload_digest,
            weights,
            scales,
        })
    }

    fn gather_local_rows(
        &self,
        local_ids: &[i64],
        fetch_scales: bool,
        w_bytes: usize,
        s_bytes: usize,
        output: &mut [u8],
    ) {
        if fetch_scales && let Some(scales) = self.scales.as_ref() {
            gather_resident_pair_default(&self.weights, w_bytes, scales, s_bytes, local_ids, output);
        } else {
            gather_resident(&self.weights, w_bytes, local_ids, output);
        }
    }
}

/// One logical Engram table hosted by [`RemoteEngramServer`], composed of non-overlapping slices.
pub struct ServedTable {
    pub logical_table_id: [u8; 32],
    pub total_rows: u64,
    pub weight_row_bytes: usize,
    pub scale_row_bytes: usize,
    pub slices: Vec<ServedSlice>,
}

impl ServedTable {
    pub(crate) fn new(
        logical_table_id: [u8; 32],
        total_rows: u64,
        weight_row_bytes: usize,
        scale_row_bytes: usize,
        mut slices: Vec<ServedSlice>,
    ) -> Result<Self> {
        if total_rows == 0 || weight_row_bytes == 0 || slices.is_empty() {
            return Err("remote Engram served table requires non-empty geometry and slices".into());
        }
        slices.sort_by_key(|s| s.row_start);
        for (i, slice) in slices.iter().enumerate() {
            if slice.row_end > total_rows {
                return Err("remote Engram served slice exceeds table total_rows".into());
            }
            if i > 0 && slices[i - 1].row_end > slice.row_start {
                return Err("remote Engram served slices overlap".into());
            }
        }
        Ok(Self {
            logical_table_id,
            total_rows,
            weight_row_bytes,
            scale_row_bytes,
            slices,
        })
    }

    pub(crate) fn has_scales(&self) -> bool {
        self.scale_row_bytes > 0
    }

    pub(crate) fn find_authenticated_slice(
        &self,
        row_start: u64,
        row_end: u64,
        payload_digest: [u8; 32],
    ) -> Option<&ServedSlice> {
        if payload_digest == [0u8; 32] || row_start >= row_end || row_end > self.total_rows {
            return None;
        }
        let idx = self.slices.partition_point(|s| s.row_end <= row_start);
        let slice = self.slices.get(idx)?;
        (slice.row_start == row_start
            && slice.row_end == row_end
            && slice.payload_digest == payload_digest)
            .then_some(slice)
    }


}

/// One advertised entry returned by `MSG_CATALOG_RESP`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogEntry {
    pub logical_table_id: [u8; 32],
    pub row_start: u64,
    pub row_end: u64,
    pub total_rows: u64,
    pub weight_row_bytes: u32,
    pub scale_row_bytes: u32,
    pub payload_digest: [u8; 32],
}

impl CatalogEntry {
    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.logical_table_id);
        out.extend_from_slice(&self.row_start.to_le_bytes());
        out.extend_from_slice(&self.row_end.to_le_bytes());
        out.extend_from_slice(&self.total_rows.to_le_bytes());
        out.extend_from_slice(&self.weight_row_bytes.to_le_bytes());
        out.extend_from_slice(&self.scale_row_bytes.to_le_bytes());
        out.extend_from_slice(&self.payload_digest);
    }

    fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != CATALOG_ENTRY_LEN {
            return Err("invalid FLENG catalog entry length".into());
        }
        let mut logical_table_id = [0u8; 32];
        logical_table_id.copy_from_slice(&bytes[0..32]);
        let mut payload_digest = [0u8; 32];
        payload_digest.copy_from_slice(&bytes[64..96]);
        Ok(Self {
            logical_table_id,
            row_start: u64::from_le_bytes(bytes[32..40].try_into().unwrap()),
            row_end: u64::from_le_bytes(bytes[40..48].try_into().unwrap()),
            total_rows: u64::from_le_bytes(bytes[48..56].try_into().unwrap()),
            weight_row_bytes: u32::from_le_bytes(bytes[56..60].try_into().unwrap()),
            scale_row_bytes: u32::from_le_bytes(bytes[60..64].try_into().unwrap()),
            payload_digest,
        })
    }
}

/// Discovered catalog and connection capacity for one configured server endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DiscoveredServer {
    pub address: String,
    pub resolved_addr: SocketAddr,
    pub max_connections: u32,
    pub max_frame_working_bytes: u64,
    pub entries: Vec<CatalogEntry>,
}

fn is_stopped(stop: Option<&AtomicBool>, local_stop: Option<&AtomicBool>) -> bool {
    stop.is_some_and(|s| s.load(Ordering::Acquire))
        || local_stop.is_some_and(|s| s.load(Ordering::Acquire))
}

struct SetOnDrop<'a>(&'a AtomicBool);
impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Read the beginning of a wire frame. When `allow_idle_before_first_byte` is true, an idle lane
/// waits indefinitely between frames while polling `stop`/`local_stop`. Once byte 0 arrives (or
/// immediately otherwise), one single absolute deadline governs the entire remainder of the frame.
fn configure_nonblocking_stream(stream: &TcpStream) -> io::Result<()> {
    stream.set_nodelay(true)?;
    // Keep native blocking socket timeouts unset so Winsock never leaves a stream indeterminate
    // after a blocking timeout; all deadlines use non-blocking readiness waits.
    stream.set_read_timeout(None)?;
    stream.set_write_timeout(None)?;
    stream.set_nonblocking(true)?;
    Ok(())
}

fn read_exact_frame_start(
    stream: &mut TcpStream,
    buf: &mut [u8],
    timeout: Duration,
    stop: Option<&AtomicBool>,
    local_stop: Option<&AtomicBool>,
    allow_idle_before_first_byte: bool,
) -> io::Result<Option<Instant>> {
    if buf.is_empty() {
        return Ok(Some(Instant::now() + timeout));
    }
    let (filled, deadline) = if allow_idle_before_first_byte {
        loop {
            if is_stopped(stop, local_stop) {
                return Ok(None);
            }
            match stream.read(&mut buf[..1]) {
                Ok(0) => return Ok(None),
                Ok(n) => break (n, Instant::now() + timeout),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    match crate::os::wait_socket_ready(stream, false, POLL_SLICE, stop.or(local_stop)) {
                        Ok(_) => {}
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e),
                    }
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
    } else {
        (0, Instant::now() + timeout)
    };
    if filled < buf.len()
        && !read_exact_deadline(stream, &mut buf[filled..], deadline, stop, local_stop)?
    {
        return Ok(None);
    }
    Ok(Some(deadline))
}

fn read_exact_deadline(
    stream: &mut TcpStream,
    buf: &mut [u8],
    deadline: Instant,
    stop: Option<&AtomicBool>,
    local_stop: Option<&AtomicBool>,
) -> io::Result<bool> {
    let mut filled = 0usize;
    while filled < buf.len() {
        if is_stopped(stop, local_stop) {
            return Ok(false);
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "remote Engram frame read deadline exceeded"));
        }
        match stream.read(&mut buf[filled..]) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated remote Engram frame")),
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                match crate::os::wait_socket_ready(stream, false, rem.min(POLL_SLICE), stop.or(local_stop)) {
                    Ok(_) => {}
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
                continue;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

fn write_all_deadline(
    stream: &mut TcpStream,
    buf: &[u8],
    deadline: Instant,
    stop: Option<&AtomicBool>,
    local_stop: Option<&AtomicBool>,
) -> io::Result<bool> {
    let mut written = 0usize;
    while written < buf.len() {
        if is_stopped(stop, local_stop) {
            return Ok(false);
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "remote Engram frame write deadline exceeded"));
        }
        match stream.write(&buf[written..]) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::WriteZero, "zero-byte write on remote Engram socket")),
            Ok(n) => written += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                match crate::os::wait_socket_ready(stream, true, rem.min(POLL_SLICE), stop.or(local_stop)) {
                    Ok(_) => {}
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
                continue;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

const MAX_DNS_INFLIGHT: usize = 32;
static DNS_SLOTS: crate::os::BoundedSlots = crate::os::BoundedSlots::new(MAX_DNS_INFLIGHT);

fn resolve_addrs_interruptible(
    address: &str,
    deadline: Instant,
    stop: Option<&AtomicBool>,
) -> Result<Vec<SocketAddr>> {
    resolve_addrs_with_slots(address, deadline, stop, &DNS_SLOTS, |owned| {
        owned.to_socket_addrs().map(|it| it.collect::<Vec<_>>())
    })
}

fn resolve_addrs_with_slots<F>(
    address: &str,
    deadline: Instant,
    stop: Option<&AtomicBool>,
    slots: &'static crate::os::BoundedSlots,
    resolver: F,
) -> Result<Vec<SocketAddr>>
where
    F: FnOnce(String) -> io::Result<Vec<SocketAddr>> + Send + 'static,
{
    if let Ok(addr) = address.parse::<SocketAddr>() {
        return Ok(vec![addr]);
    }
    let dns_guard = slots.acquire(deadline, stop).map_err(|e| {
        if e.kind() == io::ErrorKind::Interrupted {
            "remote Engram connection cancelled during shutdown".to_string()
        } else {
            format!("resolve remote Engram server {address}: {e}")
        }
    })?;
    let owned = address.to_owned();
    let (tx, rx) = mpsc::sync_channel(1);
    thread::Builder::new()
        .name("flare-engram-dns".into())
        .spawn(move || {
            let _guard = dns_guard;
            let _ = tx.send(resolver(owned));
        })
        .map_err(|e| format!("spawn remote Engram DNS resolver for {address}: {e}"))?;
    loop {
        if is_stopped(stop, None) {
            return Err("remote Engram connection cancelled during shutdown".into());
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(format!("resolve remote Engram server {address}: timed out").into());
        }
        match rx.recv_timeout(rem.min(POLL_SLICE)) {
            Ok(Ok(addrs)) if addrs.is_empty() => {
                return Err(format!("remote Engram server {address} resolved to no addresses").into());
            }
            Ok(Ok(addrs)) => return Ok(addrs),
            Ok(Err(e)) => return Err(format!("resolve remote Engram server {address}: {e}").into()),
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(format!("resolve remote Engram server {address}: resolver failed").into());
            }
        }
    }
}

fn connect_resolved_addr_deadline(
    addr: SocketAddr,
    display_address: &str,
    deadline: Instant,
    stop: Option<&AtomicBool>,
) -> Result<TcpStream> {
    if is_stopped(stop, None) {
        return Err("remote Engram connection cancelled during shutdown".into());
    }
    if deadline.saturating_duration_since(Instant::now()).is_zero() {
        return Err(format!("connect remote Engram server {display_address} ({addr}): timed out").into());
    }
    let stream = crate::os::connect_tcp_interruptible(addr, deadline, stop).map_err(|e| {
        if is_stopped(stop, None) {
            "remote Engram connection cancelled during shutdown".to_string()
        } else {
            format!("connect remote Engram server {display_address} ({addr}): {e}")
        }
    })?;
    configure_nonblocking_stream(&stream)
        .map_err(|e| format!("configure remote Engram socket {addr}: {e}"))?;
    Ok(stream)
}

fn connect_stream_with_peer_deadline(
    address: &str,
    deadline: Instant,
    stop: Option<&AtomicBool>,
) -> Result<(TcpStream, SocketAddr)> {
    if is_stopped(stop, None) {
        return Err("remote Engram connection cancelled during shutdown".into());
    }
    let addrs = resolve_addrs_interruptible(address, deadline, stop)?;
    let mut last_err = None;
    for addr in addrs {
        if is_stopped(stop, None) {
            return Err("remote Engram connection cancelled during shutdown".into());
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(format!("connect remote Engram server {address}: timed out").into());
        }
        match crate::os::connect_tcp_interruptible(addr, deadline, stop) {
            Ok(stream) => {
                configure_nonblocking_stream(&stream)
                    .map_err(|e| format!("configure remote Engram socket {addr}: {e}"))?;
                return Ok((stream, addr));
            }
            Err(e) if is_stopped(stop, None) => {
                let _ = e;
                return Err("remote Engram connection cancelled during shutdown".into());
            }
            Err(e) => last_err = Some(e),
        }
    }
    Err(format!("connect remote Engram server {address}: {}", last_err.unwrap()).into())
}

#[cfg(all(test, unix))]
fn connect_stream(address: &str, timeout: Duration, stop: Option<&AtomicBool>) -> Result<TcpStream> {
    Ok(connect_stream_with_peer_deadline(address, Instant::now() + timeout, stop)?.0)
}

fn encode_hello(fetch_scales: bool, entry: &CatalogEntry) -> [u8; HELLO_LEN] {
    let mut out = Vec::with_capacity(HELLO_LEN);
    out.extend_from_slice(&MAGIC);
    out.push(MSG_HELLO);
    out.push(if fetch_scales { FLAG_FETCH_SCALES } else { 0 });
    entry.encode(&mut out);
    out.try_into()
        .expect("HELLO frame matches header + CatalogEntry length")
}

fn read_bounded_err_deadline(
    stream: &mut TcpStream,
    err_len: usize,
    deadline: Instant,
    stop: Option<&AtomicBool>,
) -> Result<String> {
    if err_len > MAX_ERR_LEN {
        return Err(format!("remote Engram protocol error length {err_len} exceeds {MAX_ERR_LEN}").into());
    }
    if err_len == 0 {
        return Ok(String::new());
    }
    let mut err_buf = vec![0u8; err_len];
    match read_exact_deadline(stream, &mut err_buf, deadline, stop, None)
        .map_err(|e| format!("read remote Engram error message: {e}"))?
    {
        true => Ok(String::from_utf8_lossy(&err_buf).into_owned()),
        false => Err("remote Engram request cancelled during shutdown".into()),
    }
}

/// Catalog response metadata including server-advertised connection and per-frame working-byte capacity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogResponse {
    pub max_connections: u32,
    pub max_frame_working_bytes: u64,
    pub entries: Vec<CatalogEntry>,
}

/// Query one `FLENG\x01` server's served catalog and capacity limits under a single absolute deadline
/// spanning DNS resolution, TCP connect, and `CATALOG` frame exchange.
fn query_catalog_with_peer(
    address: &str,
    timeout: Duration,
    stop: Option<&AtomicBool>,
) -> Result<(SocketAddr, CatalogResponse)> {
    query_catalog_with_peer_via(address, timeout, stop, connect_stream_with_peer_deadline)
}

fn query_catalog_with_peer_via<F>(
    address: &str,
    timeout: Duration,
    stop: Option<&AtomicBool>,
    connect: F,
) -> Result<(SocketAddr, CatalogResponse)>
where
    F: FnOnce(&str, Instant, Option<&AtomicBool>) -> Result<(TcpStream, SocketAddr)>,
{
    let deadline = Instant::now() + timeout;
    let (mut stream, resolved_addr) = connect(address, deadline, stop)?;
    let mut req = [0u8; CATALOG_REQ_LEN];
    req[0..6].copy_from_slice(&MAGIC);
    req[6] = MSG_CATALOG;
    if !write_all_deadline(&mut stream, &req, deadline, stop, None)
        .map_err(|e| format!("send remote Engram CATALOG to {address}: {e}"))?
    {
        return Err("remote Engram CATALOG cancelled during shutdown".into());
    }
    let mut hdr = [0u8; CATALOG_RESP_HDR];
    if !read_exact_deadline(&mut stream, &mut hdr, deadline, stop, None)
        .map_err(|e| format!("read remote Engram CATALOG_RESP from {address}: {e}"))?
    {
        return Err("remote Engram CATALOG_RESP cancelled during shutdown".into());
    }
    if hdr[0..6] != MAGIC || hdr[6] != MSG_CATALOG_RESP {
        return Err(format!("invalid remote Engram CATALOG_RESP header from {address}").into());
    }
    let status = hdr[7];
    let err_len = u16::from_le_bytes([hdr[8], hdr[9]]) as usize;
    let entry_count = u32::from_le_bytes([hdr[10], hdr[11], hdr[12], hdr[13]]) as usize;
    let max_connections = u32::from_le_bytes([hdr[14], hdr[15], hdr[16], hdr[17]]);
    let max_frame_working_bytes = u64::from_le_bytes(hdr[18..26].try_into().unwrap());
    let msg = read_bounded_err_deadline(&mut stream, err_len, deadline, stop)?;
    if status != 0 {
        return Err(format!("remote Engram server {address} rejected CATALOG (status {status}): {msg}").into());
    }
    if max_frame_working_bytes == 0 {
        return Err(format!("remote Engram server {address} advertised zero max_frame_working_bytes").into());
    }
    if entry_count > MAX_CATALOG_ENTRIES {
        return Err(format!("remote Engram server {address} returned {entry_count} catalog entries (limit {MAX_CATALOG_ENTRIES})").into());
    }
    let mut raw = vec![0u8; entry_count * CATALOG_ENTRY_LEN];
    if !raw.is_empty()
        && !read_exact_deadline(&mut stream, &mut raw, deadline, stop, None)
            .map_err(|e| format!("read remote Engram CATALOG entries from {address}: {e}"))?
    {
        return Err("remote Engram CATALOG entries cancelled during shutdown".into());
    }
    let entries = raw
        .chunks_exact(CATALOG_ENTRY_LEN)
        .map(CatalogEntry::decode)
        .collect::<Result<Vec<_>>>()?;
    Ok((
        resolved_addr,
        CatalogResponse {
            max_connections,
            max_frame_working_bytes,
            entries,
        },
    ))
}

/// Query one `FLENG\x01` server's served catalog and connection capacity under a single deadline.
pub fn query_catalog_with_capacity(
    address: &str,
    timeout: Duration,
    stop: Option<&AtomicBool>,
) -> Result<CatalogResponse> {
    Ok(query_catalog_with_peer(address, timeout, stop)?.1)
}

/// Query one `FLENG\x01` server's served catalog of logical tables and global row slices.
pub fn query_catalog(address: &str) -> Result<Vec<CatalogEntry>> {
    Ok(query_catalog_with_capacity(address, IO_TIMEOUT, None)?.entries)
}

/// Discover catalogs once across all configured remote endpoints, retaining the exact `SocketAddr`
/// that answered `CATALOG` so subsequent primary and helper lanes avoid per-lane DNS lookups.
pub(crate) fn discover_remote_catalogs(
    addresses: &[String],
    timeout: Duration,
    stop: Option<&AtomicBool>,
) -> Result<Vec<DiscoveredServer>> {
    if addresses.is_empty() {
        return Err("remote Engram client requires at least one server endpoint".into());
    }
    addresses
        .iter()
        .map(|address| {
            let (resolved_addr, cat) = query_catalog_with_peer(address, timeout, stop)?;
            Ok(DiscoveredServer {
                address: address.clone(),
                resolved_addr,
                max_connections: cat.max_connections,
                max_frame_working_bytes: cat.max_frame_working_bytes,
                entries: cat.entries,
            })
        })
        .collect()
}

/// Match one client table identity to the unique server advertising its exact signed interval
/// and `fleng-slice-v1` payload digest.
pub(crate) fn select_exact_server_index(
    discovered: &[DiscoveredServer],
    identity: &RemoteTableIdentity,
    weight_row_bytes: usize,
    scale_row_bytes: usize,
) -> Result<usize> {
    if identity.payload_digest == [0u8; 32] {
        return Err("remote Engram client requires a nonzero signed payload digest from model.safetensors".into());
    }
    let req_start = identity.first_row;
    let req_end = req_start
        .checked_add(identity.stored_rows)
        .ok_or("remote Engram global row range overflow")?;
    if identity.stored_rows == 0 || req_end > identity.total_rows {
        return Err("remote Engram global row range exceeds total table rows".into());
    }
    let mut matched: Option<(usize, CatalogEntry)> = None;
    for (server_idx, server) in discovered.iter().enumerate() {
        for &entry in &server.entries {
            if entry.logical_table_id != identity.logical_table_id {
                continue;
            }
            if entry.total_rows != identity.total_rows
                || entry.weight_row_bytes as usize != weight_row_bytes
                || entry.scale_row_bytes as usize != scale_row_bytes
            {
                return Err(format!("remote Engram server {} advertises incompatible geometry for logical table", server.address).into());
            }
            if entry.row_start >= entry.row_end || entry.row_end > entry.total_rows {
                return Err(format!("remote Engram server {} advertises invalid slice range [{}..{})", server.address, entry.row_start, entry.row_end).into());
            }
            if entry.payload_digest == [0u8; 32] {
                return Err(format!("remote Engram server {} advertises zero payload digest for slice [{}..{})", server.address, entry.row_start, entry.row_end).into());
            }
            if entry.row_start.max(req_start) >= entry.row_end.min(req_end) {
                continue;
            }
            if entry.row_start != req_start || entry.row_end != req_end {
                return Err(format!(
                    "remote Engram server {} slice [{}..{}) does not match exact signed client interval [{}..{})",
                    server.address, entry.row_start, entry.row_end, req_start, req_end
                ).into());
            }
            if matched.is_some() {
                return Err(format!("ambiguous remote Engram servers both advertise slice [{req_start}..{req_end})").into());
            }
            matched = Some((server_idx, entry));
        }
    }
    let Some((server_idx, entry)) = matched else {
        return Err(format!("no remote Engram server provides logical table slice [{req_start}..{req_end})").into());
    };
    if entry.payload_digest != identity.payload_digest {
        return Err(format!(
            "remote Engram server {} slice [{}..{}) payload digest differs from signed model.safetensors",
            discovered[server_idx].address, entry.row_start, entry.row_end
        ).into());
    }
    Ok(server_idx)
}

/// Validate aggregate `table Ã— rank Ã— workers` lane demand against each server's advertised
/// `max_connections` before opening any persistent data lane.
pub(crate) fn validate_discovered_capacity(
    discovered: &[DiscoveredServer],
    requests: &[(&RemoteTableIdentity, usize, usize, usize)],
) -> Result<()> {
    let mut demand = vec![0usize; discovered.len()];
    for &(identity, weight_row_bytes, scale_row_bytes, workers) in requests {
        let idx = select_exact_server_index(discovered, identity, weight_row_bytes, scale_row_bytes)?;
        demand[idx] = demand[idx]
            .checked_add(workers.max(1))
            .ok_or("remote Engram connection demand overflow")?;
    }
    for (idx, &needed) in demand.iter().enumerate() {
        let advertised = discovered[idx].max_connections as usize;
        if needed > 0 && advertised > 0 && needed > advertised {
            return Err(format!(
                "remote Engram server {} max_connections ({advertised}) is below aggregate local lane requirement ({needed}); raise --max-connections or lower --embedding-table-workers",
                discovered[idx].address
            ).into());
        }
    }
    Ok(())
}

struct TcpLane {
    stream: TcpStream,
    req_buf: Vec<u8>,
    io_timeout: Duration,
    broken: Option<String>,
}

impl TcpLane {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn connect(
        address: &str,
        logical_table_id: [u8; 32],
        row_start: u64,
        row_end: u64,
        total_rows: u64,
        weight_row_bytes: u32,
        scale_row_bytes: u32,
        payload_digest: [u8; 32],
        fetch_scales: bool,
        req_cap: usize,
        io_timeout: Duration,
        stop: Option<&AtomicBool>,
    ) -> Result<Self> {
        let deadline = Instant::now() + io_timeout;
        let (stream, _) = connect_stream_with_peer_deadline(address, deadline, stop)?;
        let entry = CatalogEntry {
            logical_table_id,
            row_start,
            row_end,
            total_rows,
            weight_row_bytes,
            scale_row_bytes,
            payload_digest,
        };
        Self::handshake(stream, address, &entry, fetch_scales, req_cap, io_timeout, deadline, stop)
    }

    #[allow(clippy::too_many_arguments)]
    fn connect_resolved(
        resolved_addr: SocketAddr,
        display_address: &str,
        entry: &CatalogEntry,
        fetch_scales: bool,
        req_cap: usize,
        io_timeout: Duration,
        stop: Option<&AtomicBool>,
    ) -> Result<Self> {
        let deadline = Instant::now() + io_timeout;
        let stream = connect_resolved_addr_deadline(resolved_addr, display_address, deadline, stop)?;
        Self::handshake(
            stream,
            display_address,
            entry,
            fetch_scales,
            req_cap,
            io_timeout,
            deadline,
            stop,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn handshake(
        mut stream: TcpStream,
        address: &str,
        entry: &CatalogEntry,
        fetch_scales: bool,
        req_cap: usize,
        io_timeout: Duration,
        deadline: Instant,
        stop: Option<&AtomicBool>,
    ) -> Result<Self> {
        let hello = encode_hello(fetch_scales, entry);
        if !write_all_deadline(&mut stream, &hello, deadline, stop, None)
            .map_err(|e| format!("send remote Engram HELLO to {address}: {e}"))?
        {
            return Err("remote Engram HELLO cancelled during shutdown".into());
        }
        let mut ack = [0u8; HELLO_ACK_HDR];
        if !read_exact_deadline(&mut stream, &mut ack, deadline, stop, None)
            .map_err(|e| format!("read remote Engram HELLO_ACK from {address}: {e}"))?
        {
            return Err("remote Engram HELLO_ACK cancelled during shutdown".into());
        }
        if ack[0..6] != MAGIC || ack[6] != MSG_HELLO_ACK {
            return Err(format!("invalid remote Engram HELLO_ACK header from {address}").into());
        }
        let status = ack[7];
        let err_len = u16::from_le_bytes([ack[8], ack[9]]) as usize;
        let msg = read_bounded_err_deadline(&mut stream, err_len, deadline, stop)?;
        if status != 0 {
            return Err(format!("remote Engram server {address} rejected HELLO (status {status}): {msg}").into());
        }
        let mut req_buf = Vec::new();
        req_buf
            .try_reserve_exact(req_cap)
            .map_err(|e| format!("reserve remote Engram request scratch: {e}"))?;
        Ok(Self { stream, req_buf, io_timeout, broken: None })
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_ids(
        &mut self,
        global_ids: &[u64],
        out_weights: &mut [u8],
        out_scales: Option<&mut [u8]>,
        w_bytes: usize,
        s_bytes: usize,
        force_fetch_scales: bool,
        stats: &Stats,
        stop: Option<&AtomicBool>,
    ) -> Result<()> {
        if let Some(reason) = &self.broken {
            return Err(format!("remote Engram TCP lane poisoned: {reason}").into());
        }
        let result = self.gather_ids_inner(
            global_ids, out_weights, out_scales, w_bytes, s_bytes, force_fetch_scales, stats, stop,
        );
        if let Err(ref error) = result {
            self.broken = Some(error.to_string());
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_ids_inner(
        &mut self,
        global_ids: &[u64],
        out_weights: &mut [u8],
        out_scales: Option<&mut [u8]>,
        w_bytes: usize,
        s_bytes: usize,
        force_fetch_scales: bool,
        stats: &Stats,
        stop: Option<&AtomicBool>,
    ) -> Result<()> {
        let count = global_ids.len();
        if count == 0 {
            return Ok(());
        }
        let count_u32 = u32::try_from(count)
            .ok()
            .filter(|&n| n <= MAX_BATCH_ROWS)
            .ok_or("remote Engram gather exceeds MAX_BATCH_ROWS")?;
        let expected_w = count.checked_mul(w_bytes).ok_or("remote weight overflow")?;
        let expected_s = if out_scales.is_some() {
            count.checked_mul(s_bytes).ok_or("remote scale overflow")?
        } else {
            0
        };
        if out_weights.len() != expected_w
            || out_scales.as_ref().is_some_and(|os| os.len() != expected_s)
        {
            return Err("remote Engram gather output buffer length mismatch".into());
        }
        let expected_payload = expected_w
            .checked_add(expected_s)
            .filter(|&n| n <= MAX_RESPONSE_BYTES)
            .ok_or("remote Engram gather response exceeds MAX_RESPONSE_BYTES")?;

        self.req_buf.clear();
        self.req_buf.extend_from_slice(&MAGIC);
        self.req_buf.push(MSG_GATHER);
        self.req_buf.push(if force_fetch_scales { FLAG_FETCH_SCALES } else { 0 });
        self.req_buf.extend_from_slice(&0u16.to_le_bytes());
        self.req_buf.extend_from_slice(&count_u32.to_le_bytes());
        for &id in global_ids {
            self.req_buf.extend_from_slice(&id.to_le_bytes());
        }

        let start = Instant::now();
        let deadline = start + self.io_timeout;
        if !write_all_deadline(&mut self.stream, &self.req_buf, deadline, stop, None)
            .map_err(|e| format!("send remote Engram GATHER: {e}"))?
        {
            return Err("remote Engram GATHER cancelled during shutdown".into());
        }
        let mut resp_hdr = [0u8; GATHER_RESP_HDR];
        if !read_exact_deadline(&mut self.stream, &mut resp_hdr, deadline, stop, None)
            .map_err(|e| format!("read remote Engram GATHER_RESP header: {e}"))?
        {
            return Err("remote Engram GATHER_RESP cancelled during shutdown".into());
        }
        if resp_hdr[0..6] != MAGIC || resp_hdr[6] != MSG_GATHER_RESP {
            return Err("invalid remote Engram GATHER_RESP header".into());
        }
        let status = resp_hdr[7];
        let err_len = u16::from_le_bytes([resp_hdr[9], resp_hdr[10]]) as usize;
        let payload_len = u32::from_le_bytes([resp_hdr[11], resp_hdr[12], resp_hdr[13], resp_hdr[14]]) as usize;
        let msg = read_bounded_err_deadline(&mut self.stream, err_len, deadline, stop)?;
        if status != 0 {
            return Err(format!("remote Engram server rejected GATHER (status {status}): {msg}").into());
        }
        if payload_len != expected_payload {
            return Err(format!("remote Engram GATHER_RESP payload length {payload_len} differs from expected {expected_payload}").into());
        }
        if !read_exact_deadline(&mut self.stream, out_weights, deadline, stop, None)
            .map_err(|e| format!("read remote Engram weights: {e}"))?
        {
            return Err("remote Engram weight read cancelled during shutdown".into());
        }
        if let Some(out_s) = out_scales
            && !read_exact_deadline(&mut self.stream, out_s, deadline, stop, None)
                .map_err(|e| format!("read remote Engram scales: {e}"))?
        {
            return Err("remote Engram scale read cancelled during shutdown".into());
        }
        let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        stats.remote_requests.fetch_add(1, Ordering::Relaxed);
        stats.remote_rows.fetch_add(count as u64, Ordering::Relaxed);
        stats.remote_bytes.fetch_add(expected_payload as u64, Ordering::Relaxed);
        stats.remote_wait_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        Ok(())
    }
}

struct LaneWorkerState {
    ids: Vec<u64>,
    w_buf: Vec<u8>,
    s_buf: Vec<u8>,
    fetch_scales: bool,
    pending: bool,
    done: bool,
    shutdown: bool,
    broken: bool,
    io_timeout: Duration,
    stop: Option<Arc<AtomicBool>>,
    result: Option<Result<()>>,
    #[cfg(test)]
    lane_req_cap: usize,
}

struct LaneWorker {
    shared: Arc<(Mutex<LaneWorkerState>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl LaneWorker {
    fn spawn(
        mut lane: TcpLane,
        layout: RemoteTableScratchLayout,
        stats: Arc<Stats>,
        stop: Option<Arc<AtomicBool>>,
    ) -> Result<Self> {
        let mut ids = Vec::new();
        ids.try_reserve_exact(layout.helper_max_ids).map_err(|e| format!("reserve lane IDs: {e}"))?;
        let mut w_buf = Vec::new();
        w_buf
            .try_reserve_exact(layout.helper_max_ids.checked_mul(layout.weight_row_bytes).ok_or("lane weight overflow")?)
            .map_err(|e| format!("reserve lane weights: {e}"))?;
        let mut s_buf = Vec::new();
        if layout.wire_scale_row_bytes > 0 {
            s_buf
                .try_reserve_exact(layout.helper_max_ids.checked_mul(layout.wire_scale_row_bytes).ok_or("lane scale overflow")?)
                .map_err(|e| format!("reserve lane scales: {e}"))?;
        }
        #[cfg(test)]
        let lane_req_cap = lane.req_buf.capacity();
        let shared = Arc::new((
            Mutex::new(LaneWorkerState {
                ids,
                w_buf,
                s_buf,
                fetch_scales: false,
                pending: false,
                done: false,
                shutdown: false,
                broken: false,
                io_timeout: lane.io_timeout,
                stop,
                result: None,
                #[cfg(test)]
                lane_req_cap,
            }),
            Condvar::new(),
        ));
        let worker_shared = shared.clone();
        let (w_row, s_row) = (layout.weight_row_bytes, layout.wire_scale_row_bytes);
        let handle = thread::Builder::new()
            .name("flare-engram-lane".into())
            .spawn(move || {
                let (lock, cv) = &*worker_shared;
                loop {
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while !st.pending && !st.shutdown {
                        st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    if st.shutdown {
                        break;
                    }
                    let count = st.ids.len();
                    let want_scales = st.fetch_scales && s_row > 0;
                    st.w_buf.resize(count * w_row, 0);
                    if want_scales {
                        st.s_buf.resize(count * s_row, 0);
                    }
                    lane.io_timeout = st.io_timeout;
                    let stop = st.stop.clone();
                    let (ids, mut w_buf, mut s_buf) = (
                        std::mem::take(&mut st.ids),
                        std::mem::take(&mut st.w_buf),
                        std::mem::take(&mut st.s_buf),
                    );
                    drop(st);

                    let res = lane.gather_ids(
                        &ids,
                        &mut w_buf,
                        want_scales.then_some(s_buf.as_mut_slice()),
                        w_row,
                        s_row,
                        false,
                        &stats,
                        stop.as_deref(),
                    );
                    let broken = lane.broken.is_some();
                    #[cfg(test)]
                    let req_cap = lane.req_buf.capacity();

                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    (st.ids, st.w_buf, st.s_buf, st.broken) = (ids, w_buf, s_buf, broken);
                    #[cfg(test)]
                    {
                        st.lane_req_cap = req_cap;
                    }
                    st.result = Some(res);
                    st.pending = false;
                    st.done = true;
                    cv.notify_one();
                }
            })
            .map_err(|e| format!("start persistent remote Engram TCP lane worker: {e}"))?;
        Ok(Self { shared, handle: Some(handle) })
    }

    fn is_poisoned(&self) -> bool {
        self.shared.0.lock().unwrap_or_else(|e| e.into_inner()).broken
    }

    fn set_stop(&self, stop: Option<Arc<AtomicBool>>) {
        self.shared.0.lock().unwrap_or_else(|e| e.into_inner()).stop = stop;
    }

    #[cfg(test)]
    fn set_io_timeout(&self, timeout: Duration) {
        self.shared.0.lock().unwrap_or_else(|e| e.into_inner()).io_timeout = timeout;
    }

    #[cfg(test)]
    fn retained_bytes(&self) -> usize {
        let st = self.shared.0.lock().unwrap_or_else(|e| e.into_inner());
        st.ids.capacity() * std::mem::size_of::<u64>()
            + st.w_buf.capacity()
            + st.s_buf.capacity()
            + st.lane_req_cap
    }

    fn submit(&self, ids: &[u64], fetch_scales: bool) {
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.ids.clear();
        st.ids.extend_from_slice(ids);
        st.fetch_scales = fetch_scales;
        st.done = false;
        st.result = None;
        st.pending = true;
        cv.notify_one();
    }

    fn collect(&self, out_w: &mut [u8], out_s: Option<&mut [u8]>) -> Result<()> {
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !st.done {
            st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.done = false;
        let res = st
            .result
            .take()
            .unwrap_or_else(|| Err("remote Engram lane worker missing result".into()));
        if res.is_ok() {
            out_w.copy_from_slice(&st.w_buf);
            if let Some(dst_s) = out_s {
                dst_s.copy_from_slice(&st.s_buf);
            }
        }
        res
    }
}

impl Drop for LaneWorker {
    fn drop(&mut self) {
        let (lock, cv) = &*self.shared;
        {
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            cv.notify_one();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Identity and global row range of one client table or shard connecting via `FLENG\x01`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RemoteTableIdentity {
    pub logical_table_id: [u8; 32],
    pub first_row: u64,
    pub stored_rows: u64,
    pub total_rows: u64,
    pub payload_digest: [u8; 32],
}

/// Persistent `FLENG\x01` TCP client for one exact signed Engram table interval with bounded
/// preallocated scratch and persistent multi-lane workers.
pub(crate) struct RemoteTcpReader {
    primary_lane: TcpLane,
    helper_lanes: Vec<LaneWorker>,
    fetch_scales: bool,
    first_row: u64,
    stored_rows: u64,
    weight_row_bytes: usize,
    scale_row_bytes: usize,
    chunk_rows: usize,
    resident_scales: Option<Resident>,
    scatter_ids: Vec<u64>,
    scatter_positions: Vec<usize>,
    scatter_buf: Vec<u8>,
    stop: Option<Arc<AtomicBool>>,
    stats: Arc<Stats>,
}

impl RemoteTcpReader {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn connect(
        addresses: &[String],
        identity: RemoteTableIdentity,
        planes: &Planes,
        workers: usize,
        max_rows: usize,
        resident_scales: Option<Resident>,
        stats: Arc<Stats>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Self> {
        let discovered = discover_remote_catalogs(addresses, IO_TIMEOUT, cancel)?;
        Self::connect_discovered(
            &discovered, identity, planes, workers, max_rows, resident_scales, stats, IO_TIMEOUT, cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn connect_discovered(
        discovered: &[DiscoveredServer],
        identity: RemoteTableIdentity,
        planes: &Planes,
        workers: usize,
        max_rows: usize,
        resident_scales: Option<Resident>,
        stats: Arc<Stats>,
        io_timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<Self> {
        if !matches!(workers, 1 | 2 | 4 | 8) {
            return Err("embedding table workers must be 1, 2, 4, or 8".into());
        }
        let weight_row_bytes = planes.weights.row_bytes;
        let scale_row_bytes = planes.scale_row_bytes();
        let plane_rows = (planes.weights.nbytes / weight_row_bytes) as u64;
        if identity.stored_rows == 0 || identity.stored_rows != plane_rows {
            return Err("remote Engram stored row count differs from plane geometry".into());
        }
        let server_idx = select_exact_server_index(discovered, &identity, weight_row_bytes, scale_row_bytes)?;
        let server = &discovered[server_idx];
        let advertised_cap = server.max_connections as usize;
        if advertised_cap > 0 && workers > advertised_cap {
            return Err(format!(
                "remote Engram server {} max_connections ({advertised_cap}) is below required lane count ({workers}); raise --max-connections or lower --embedding-table-workers",
                server.address
            ).into());
        }

        let fetch_scales = planes.scales.is_some() && resident_scales.is_none();
        let check_local_scales = resident_scales.is_some() && scale_row_bytes > 0;
        let want_sample_scales = fetch_scales || check_local_scales;
        let sample_wire_row = weight_row_bytes
            .checked_add(if want_sample_scales { scale_row_bytes } else { 0 })
            .ok_or("remote Engram sample wire row overflow")?;
        let sample_max_rows =
            max_gather_rows_for_working_budget(sample_wire_row, server.max_frame_working_bytes);
        if sample_max_rows == 0 {
            let needed = gather_working_bytes(1, sample_wire_row).unwrap_or(u64::MAX);
            return Err(format!(
                "remote Engram server {} max_frame_working_bytes ({}) cannot fit one startup sample row ({sample_wire_row} wire bytes, requires {needed} working bytes)",
                server.address, server.max_frame_working_bytes
            ).into());
        }
        let req_start = identity.first_row;
        let req_end = req_start + identity.stored_rows;
        let layout = RemoteTableScratchLayout::compute_with_frame_cap(
            RemoteTableScratchSpec { weight_row_bytes, scale_row_bytes, max_rows },
            resident_scales.is_some(),
            workers,
            Some(server.max_frame_working_bytes),
        )?;

        let hello_entry = CatalogEntry {
            logical_table_id: identity.logical_table_id,
            row_start: req_start,
            row_end: req_end,
            total_rows: identity.total_rows,
            weight_row_bytes: weight_row_bytes as u32,
            scale_row_bytes: scale_row_bytes as u32,
            payload_digest: identity.payload_digest,
        };
        let mut primary_lane = TcpLane::connect_resolved(
            server.resolved_addr,
            &server.address,
            &hello_entry,
            fetch_scales,
            layout.primary_req_cap,
            io_timeout,
            cancel,
        )?;
        let mut helper_lanes = Vec::with_capacity(layout.helper_count);
        for _ in 0..layout.helper_count {
            let lane = TcpLane::connect_resolved(
                server.resolved_addr,
                &server.address,
                &hello_entry,
                fetch_scales,
                layout.helper_req_cap,
                io_timeout,
                cancel,
            )?;
            helper_lanes.push(LaneWorker::spawn(lane, layout, stats.clone(), None)?);
        }

        // Startup connectivity and resident-scale parity check on up to 8 boundary/interior rows,
        // chunked to never exceed the server's advertised `max_frame_working_bytes`.
        let sample_ids = sample_global_rows(req_start, req_end);
        if !sample_ids.is_empty() {
            let mut remote_w = vec![0u8; sample_ids.len() * weight_row_bytes];
            let mut remote_s = vec![0u8; if want_sample_scales { sample_ids.len() * scale_row_bytes } else { 0 }];
            for (chunk_idx, chunk_ids) in sample_ids.chunks(sample_max_rows).enumerate() {
                let row_off = chunk_idx * sample_max_rows;
                let w_slice = &mut remote_w[row_off * weight_row_bytes..(row_off + chunk_ids.len()) * weight_row_bytes];
                let s_slice = want_sample_scales.then(|| {
                    &mut remote_s[row_off * scale_row_bytes..(row_off + chunk_ids.len()) * scale_row_bytes]
                });
                primary_lane.gather_ids(
                    chunk_ids,
                    w_slice,
                    s_slice,
                    weight_row_bytes,
                    scale_row_bytes,
                    check_local_scales,
                    &stats,
                    cancel,
                )?;
            }
            if check_local_scales && let Some(ref res_scales) = resident_scales {
                let sbytes = res_scales.bytes();
                for (i, &gid) in sample_ids.iter().enumerate() {
                    let local_row = (gid - req_start) as usize;
                    let expected = &sbytes[local_row * scale_row_bytes..(local_row + 1) * scale_row_bytes];
                    if &remote_s[i * scale_row_bytes..(i + 1) * scale_row_bytes] != expected {
                        return Err(format!("remote Engram startup sample mismatch on global row {gid}: remote scale bytes differ from local resident scales").into());
                    }
                }
            }
        }

        let mut scatter_ids = Vec::new();
        scatter_ids.try_reserve_exact(layout.chunk_rows).map_err(|e| format!("reserve scatter IDs: {e}"))?;
        let mut scatter_positions = Vec::new();
        scatter_positions.try_reserve_exact(layout.chunk_rows).map_err(|e| format!("reserve scatter positions: {e}"))?;
        let mut scatter_buf = Vec::new();
        scatter_buf
            .try_reserve_exact(layout.chunk_rows.checked_mul(layout.wire_row_bytes).ok_or("scatter buffer overflow")?)
            .map_err(|e| format!("reserve scatter buffer: {e}"))?;

        Ok(Self {
            primary_lane,
            helper_lanes,
            fetch_scales,
            first_row: req_start,
            stored_rows: identity.stored_rows,
            weight_row_bytes,
            scale_row_bytes,
            chunk_rows: layout.chunk_rows,
            resident_scales,
            scatter_ids,
            scatter_positions,
            scatter_buf,
            stop: None,
            stats,
        })
    }

    pub(crate) fn set_stop(&mut self, stop: Arc<AtomicBool>) {
        for helper in &self.helper_lanes {
            helper.set_stop(Some(stop.clone()));
        }
        self.stop = Some(stop);
    }

    #[cfg(test)]
    pub(crate) fn set_io_timeout(&mut self, timeout: Duration) {
        self.primary_lane.io_timeout = timeout;
        for helper in &self.helper_lanes {
            helper.set_io_timeout(timeout);
        }
    }

    #[cfg(test)]
    pub(crate) fn retained_scratch_bytes(&self) -> usize {
        let scatter = self.scatter_ids.capacity() * std::mem::size_of::<u64>()
            + self.scatter_positions.capacity() * std::mem::size_of::<usize>()
            + self.scatter_buf.capacity();
        let helpers: usize = self.helper_lanes.iter().map(LaneWorker::retained_bytes).sum();
        scatter + self.primary_lane.req_buf.capacity() + helpers
    }

    #[cfg(test)]
    pub(crate) fn primary_req_capacity(&self) -> usize {
        self.primary_lane.req_buf.capacity()
    }

    pub(super) fn is_poisoned(&self) -> bool {
        self.primary_lane.broken.is_some() || self.helper_lanes.iter().any(LaneWorker::is_poisoned)
    }

    pub(super) fn stats(&self) -> &Arc<Stats> {
        &self.stats
    }

    fn dispatch(
        primary: &mut TcpLane,
        helpers: &[LaneWorker],
        ids: &[u64],
        out_weights: &mut [u8],
        out_scales: Option<&mut [u8]>,
        w: usize,
        s: usize,
        stats: &Stats,
        stop: Option<&AtomicBool>,
    ) -> Result<()> {
        let lane_count = 1 + helpers.len();
        if lane_count <= 1 || ids.len() < PARALLEL_MIN_ROWS_PER_LANE * lane_count {
            return primary.gather_ids(ids, out_weights, out_scales, w, s, false, stats, stop);
        }
        let chunk = ids.len().div_ceil(lane_count);
        let fetch_scales = out_scales.is_some();
        let mut id_parts = ids.chunks(chunk);
        let mut w_parts = out_weights.chunks_mut(chunk * w);
        let mut s_parts = out_scales.map(|buf| buf.chunks_mut(chunk * s));

        let (first_ids, first_w, first_s) = (
            id_parts.next().unwrap(),
            w_parts.next().unwrap(),
            s_parts.as_mut().and_then(Iterator::next),
        );
        let mut helper_outputs: [Option<(&mut [u8], Option<&mut [u8]>)>; MAX_WORKERS] =
            std::array::from_fn(|_| None);
        let mut helper_count = 0usize;
        for (helper, part_ids) in helpers.iter().zip(id_parts) {
            helper.submit(part_ids, fetch_scales);
            helper_outputs[helper_count] = Some((w_parts.next().unwrap(), s_parts.as_mut().and_then(Iterator::next)));
            helper_count += 1;
        }
        let mut result = primary.gather_ids(first_ids, first_w, first_s, w, s, false, stats, stop);
        for (helper, slot) in helpers[..helper_count].iter().zip(helper_outputs[..helper_count].iter_mut()) {
            let (part_w, part_s) = slot.take().unwrap();
            let next = helper.collect(part_w, part_s);
            if result.is_ok() {
                result = next;
            }
        }
        result
    }

    pub(crate) fn gather(&mut self, planes: &Planes, ids: &[i64], output: &mut [u8]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let (w, s) = (self.weight_row_bytes, self.scale_row_bytes);
        if planes.weights.row_bytes != w || planes.scale_row_bytes() != s {
            return Err("remote Engram gather plane geometry mismatch".into());
        }
        let total = ids.len();
        if output.len() != total.checked_mul(w + s).ok_or("remote gather output overflow")? {
            return Err("remote Engram gather output buffer length mismatch".into());
        }
        let (all_out_w, all_out_s) = output.split_at_mut(total * w);

        let mut offset = 0usize;
        while offset < total {
            let chunk_len = (total - offset).min(self.chunk_rows);
            let chunk_ids = &ids[offset..offset + chunk_len];
            let out_w = &mut all_out_w[offset * w..(offset + chunk_len) * w];
            let out_s = &mut all_out_s[offset * s..(offset + chunk_len) * s];
            if !chunk_ids.iter().any(|&id| id < 0) {
                self.scatter_ids.clear();
                for &id in chunk_ids {
                    if (id as u64) >= self.stored_rows {
                        return Err("Engram row exceeds its table".into());
                    }
                    self.scatter_ids.push(self.first_row + id as u64);
                }
                Self::dispatch(
                    &mut self.primary_lane, &self.helper_lanes, &self.scatter_ids,
                    out_w, self.fetch_scales.then_some(out_s), w, s, &self.stats, self.stop.as_deref(),
                )?;
            } else {
                let wire_row = w + if self.fetch_scales { s } else { 0 };
                self.scatter_ids.clear();
                self.scatter_positions.clear();
                for (pos, &id) in chunk_ids.iter().enumerate() {
                    if id < -1 {
                        return Err("Engram row exceeds its table".into());
                    }
                    if id < 0 {
                        out_w[pos * w..(pos + 1) * w].fill(0);
                        if s > 0 {
                            out_s[pos * s..(pos + 1) * s].fill(0);
                        }
                        continue;
                    }
                    if (id as u64) >= self.stored_rows {
                        return Err("Engram row exceeds its table".into());
                    }
                    self.scatter_ids.push(self.first_row + id as u64);
                    self.scatter_positions.push(pos);
                }
                let valid = self.scatter_ids.len();
                if valid > 0 {
                    self.scatter_buf.resize(valid * wire_row, 0);
                    let (bw, bs) = self.scatter_buf.split_at_mut(valid * w);
                    Self::dispatch(
                        &mut self.primary_lane, &self.helper_lanes, &self.scatter_ids,
                        bw, self.fetch_scales.then_some(bs), w, s, &self.stats, self.stop.as_deref(),
                    )?;
                    let (bw, bs) = self.scatter_buf.split_at(valid * w);
                    for (i, &pos) in self.scatter_positions.iter().enumerate() {
                        out_w[pos * w..(pos + 1) * w].copy_from_slice(&bw[i * w..(i + 1) * w]);
                        if self.fetch_scales {
                            out_s[pos * s..(pos + 1) * s].copy_from_slice(&bs[i * s..(i + 1) * s]);
                        }
                    }
                }
            }
            if !self.fetch_scales && s > 0 && let Some(ref res_scales) = self.resident_scales {
                let sbytes = res_scales.bytes();
                for (pos, &id) in chunk_ids.iter().enumerate() {
                    if id >= 0 {
                        let local = id as usize;
                        out_s[pos * s..(pos + 1) * s].copy_from_slice(&sbytes[local * s..(local + 1) * s]);
                    }
                }
            }
            offset += chunk_len;
        }
        Ok(())
    }
}

/// Bounded aggregate in-flight working-buffer memory budget shared across all server connections.
struct ResponseBudget {
    cap: usize,
    used: Mutex<usize>,
    cv: Condvar,
    #[cfg(test)]
    peak_used: AtomicUsize,
}

struct ResponseBudgetGuard<'a> {
    budget: &'a ResponseBudget,
    bytes: usize,
}

impl Drop for ResponseBudgetGuard<'_> {
    fn drop(&mut self) {
        let mut used = self.budget.used.lock().unwrap_or_else(|e| e.into_inner());
        *used = used.saturating_sub(self.bytes);
        self.budget.cv.notify_all();
    }
}

impl ResponseBudget {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            used: Mutex::new(0),
            cv: Condvar::new(),
            #[cfg(test)]
            peak_used: AtomicUsize::new(0),
        }
    }

    fn acquire<'a>(
        &'a self,
        bytes: usize,
        deadline: Instant,
        stop: &AtomicBool,
        local_stop: &AtomicBool,
    ) -> std::result::Result<ResponseBudgetGuard<'a>, &'static str> {
        if bytes > self.cap {
            return Err("response frame exceeds server aggregate memory budget");
        }
        let mut used = self.used.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if is_stopped(Some(stop), Some(local_stop)) {
                return Err("server shutting down");
            }
            if used.saturating_add(bytes) <= self.cap {
                *used += bytes;
                #[cfg(test)]
                self.peak_used.fetch_max(*used, Ordering::Relaxed);
                return Ok(ResponseBudgetGuard { budget: self, bytes });
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err("server aggregate response memory budget exhausted");
            }
            used = self.cv.wait_timeout(used, rem.min(POLL_SLICE)).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
}

/// Pure-CPU standalone `FLENG\x01` remote Engram TCP server.
pub struct RemoteEngramServer {
    tables: Arc<HashMap<[u8; 32], ServedTable>>,
    catalog: Arc<Vec<CatalogEntry>>,
    io_timeout: Duration,
    keepalive_idle: Duration,
    keepalive_interval: Duration,
    keepalive_probes: u32,
    aggregate_response_cap: usize,
    budgeted_max_connections: Option<usize>,
    budgeted_handshake_cap: Option<usize>,
    #[cfg(test)]
    last_peak_budget: Arc<AtomicUsize>,
    #[cfg(test)]
    last_peak_live_cap: Arc<AtomicUsize>,
    #[cfg(test)]
    transient_accept_errnos: Arc<(Mutex<Vec<i32>>, Condvar)>,
    #[cfg(test)]
    injected_accept_errors: Arc<Mutex<std::collections::VecDeque<io::Error>>>,
}

struct ConnectionGuard {
    active: Arc<AtomicUsize>,
}

impl Drop for ConnectionGuard {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
}

fn try_acquire_connection(active: &Arc<AtomicUsize>, max: usize) -> Option<ConnectionGuard> {
    let mut cur = active.load(Ordering::Acquire);
    while cur < max {
        match active.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some(ConnectionGuard { active: active.clone() }),
            Err(observed) => cur = observed,
        }
    }
    None
}

/// Bounded handshake concurrency semaphore used to apply backpressure at `accept()` instead of
/// accepting and immediately dropping valid connections during connection bursts.
struct HandshakePermits {
    cap: usize,
    active: Mutex<usize>,
    cv: Condvar,
}

struct HandshakeGuard<'a> {
    permits: &'a HandshakePermits,
}

impl Drop for HandshakeGuard<'_> {
    fn drop(&mut self) {
        let mut active = self.permits.active.lock().unwrap_or_else(|e| e.into_inner());
        *active = active.saturating_sub(1);
        self.permits.cv.notify_one();
    }
}

impl HandshakePermits {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            active: Mutex::new(0),
            cv: Condvar::new(),
        }
    }

    fn acquire_until_stop<'a>(&'a self, stop: &AtomicBool) -> Option<HandshakeGuard<'a>> {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if stop.load(Ordering::Acquire) {
                return None;
            }
            if *active < self.cap {
                *active += 1;
                return Some(HandshakeGuard { permits: self });
            }
            active = self
                .cv
                .wait_timeout(active, ACCEPT_POLL)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}

fn send_frame(
    stream: &mut TcpStream,
    msg_type: u8,
    status: u8,
    err: &str,
    extra: &[u8],
    deadline: Instant,
    stop: &AtomicBool,
    local_stop: &AtomicBool,
) -> io::Result<()> {
    let err_bytes = &err.as_bytes()[..err.len().min(MAX_ERR_LEN)];
    let mut buf = Vec::with_capacity(GATHER_RESP_HDR + extra.len() + err_bytes.len());
    buf.extend_from_slice(&MAGIC);
    buf.push(msg_type);
    buf.push(status);
    buf.extend_from_slice(extra);
    buf.extend_from_slice(err_bytes);
    let _ = write_all_deadline(stream, &buf, deadline, Some(stop), Some(local_stop))?;
    Ok(())
}

fn send_hello_ack(stream: &mut TcpStream, status: u8, err: &str, deadline: Instant, stop: &AtomicBool, local_stop: &AtomicBool) -> io::Result<()> {
    let len = (err.len().min(MAX_ERR_LEN) as u16).to_le_bytes();
    send_frame(stream, MSG_HELLO_ACK, status, err, &len, deadline, stop, local_stop)
}

fn send_gather_error(stream: &mut TcpStream, status: u8, err: &str, deadline: Instant, stop: &AtomicBool, local_stop: &AtomicBool) -> io::Result<()> {
    let mut extra = [0u8; 7];
    extra[1..3].copy_from_slice(&(err.len().min(MAX_ERR_LEN) as u16).to_le_bytes());
    send_frame(stream, MSG_GATHER_RESP, status, err, &extra, deadline, stop, local_stop)
}

#[allow(clippy::too_many_arguments)]
fn handle_connection(
    mut stream: TcpStream,
    tables: &HashMap<[u8; 32], ServedTable>,
    encoded_catalog: &[u8],
    active_data: &Arc<AtomicUsize>,
    max_connections: usize,
    discovery_guard: HandshakeGuard<'_>,
    budget: &ResponseBudget,
    #[cfg(test)] peak_live_cap: &AtomicUsize,
    io_timeout: Duration,
    keepalive: (Duration, Duration, u32),
    stop: &AtomicBool,
    local_stop: &AtomicBool,
) {
    if configure_nonblocking_stream(&stream).is_err() {
        return;
    }

    let mut prefix = [0u8; FRAME_PREFIX_LEN];
    let Ok(Some(init_dl)) = read_exact_frame_start(&mut stream, &mut prefix, io_timeout, Some(stop), Some(local_stop), false) else {
        return;
    };
    if prefix[0..6] != MAGIC {
        let _ = send_hello_ack(&mut stream, 1, "invalid FLENG magic", init_dl, stop, local_stop);
        return;
    }
    match prefix[6] {
        MSG_CATALOG => {
            if prefix[7] != 0 {
                return;
            }
            let _ = write_all_deadline(&mut stream, encoded_catalog, init_dl, Some(stop), Some(local_stop));
            return;
        }
        MSG_HELLO => {}
        _ => {
            let _ = send_hello_ack(&mut stream, 1, "expected CATALOG or HELLO", init_dl, stop, local_stop);
            return;
        }
    }

    let mut hello_rest = [0u8; HELLO_LEN - FRAME_PREFIX_LEN];
    if !matches!(read_exact_deadline(&mut stream, &mut hello_rest, init_dl, Some(stop), Some(local_stop)), Ok(true)) {
        return;
    }
    let Some(_data_guard) = try_acquire_connection(active_data, max_connections) else {
        let _ = send_hello_ack(&mut stream, 2, "remote Engram server at max_connections", init_dl, stop, local_stop);
        return;
    };
    drop(discovery_guard);

    if crate::os::enable_tcp_keepalive(&stream, keepalive.0, keepalive.1, keepalive.2).is_err() {
        return;
    }

    if prefix[7] & !FLAG_FETCH_SCALES != 0 {
        let _ = send_hello_ack(&mut stream, 1, "unsupported HELLO flags", init_dl, stop, local_stop);
        return;
    }
    let default_fetch_scales = (prefix[7] & FLAG_FETCH_SCALES) != 0;
    let Ok(hello_entry) = CatalogEntry::decode(&hello_rest) else {
        let _ = send_hello_ack(&mut stream, 1, "invalid HELLO body", init_dl, stop, local_stop);
        return;
    };

    let Some(table) = tables.get(&hello_entry.logical_table_id) else {
        let _ = send_hello_ack(&mut stream, 3, "unknown logical_table_id", init_dl, stop, local_stop);
        return;
    };
    if table.total_rows != hello_entry.total_rows
        || table.weight_row_bytes != hello_entry.weight_row_bytes as usize
        || table.scale_row_bytes != hello_entry.scale_row_bytes as usize
    {
        let _ = send_hello_ack(&mut stream, 3, "table geometry mismatch", init_dl, stop, local_stop);
        return;
    }
    if default_fetch_scales && !table.has_scales() {
        let _ = send_hello_ack(&mut stream, 4, "table has no scale plane", init_dl, stop, local_stop);
        return;
    }
    let Some(slice) = table.find_authenticated_slice(
        hello_entry.row_start,
        hello_entry.row_end,
        hello_entry.payload_digest,
    ) else {
        let _ = send_hello_ack(&mut stream, 3, "requested row slice or signed payload digest is not hosted on this server", init_dl, stop, local_stop);
        return;
    };
    if send_hello_ack(&mut stream, 0, "", init_dl, stop, local_stop).is_err() {
        return;
    }

    let mut hdr = [0u8; GATHER_HDR];
    while !is_stopped(Some(stop), Some(local_stop)) {
        let Ok(Some(dl)) = read_exact_frame_start(&mut stream, &mut hdr, io_timeout, Some(stop), Some(local_stop), true) else {
            break;
        };
        if hdr[0..6] != MAGIC || hdr[6] != MSG_GATHER || hdr[8] != 0 || hdr[9] != 0 {
            let _ = send_gather_error(&mut stream, 1, "invalid GATHER header", dl, stop, local_stop);
            break;
        }
        if hdr[7] & !FLAG_FETCH_SCALES != 0 {
            let _ = send_gather_error(&mut stream, 1, "unsupported GATHER flags", dl, stop, local_stop);
            break;
        }
        let fetch_scales = default_fetch_scales || (hdr[7] & FLAG_FETCH_SCALES) != 0;
        if fetch_scales && !table.has_scales() {
            let _ = send_gather_error(&mut stream, 4, "requested scales on single-plane table", dl, stop, local_stop);
            break;
        }
        let row_count = u32::from_le_bytes([hdr[10], hdr[11], hdr[12], hdr[13]]);
        if row_count > MAX_BATCH_ROWS {
            let _ = send_gather_error(&mut stream, 2, "batch row count exceeds MAX_BATCH_ROWS", dl, stop, local_stop);
            break;
        }
        let count = row_count as usize;
        let wire_row = table.weight_row_bytes + if fetch_scales { table.scale_row_bytes } else { 0 };
        let Some(payload_bytes) = count.checked_mul(wire_row).filter(|&n| n <= MAX_RESPONSE_BYTES).and_then(|n| u32::try_from(n).ok()) else {
            let _ = send_gather_error(&mut stream, 2, "response payload exceeds MAX_RESPONSE_BYTES", dl, stop, local_stop);
            break;
        };
        let Some(id_bytes) = count.checked_mul(std::mem::size_of::<u64>()) else {
            let _ = send_gather_error(&mut stream, 2, "row ID byte count overflow", dl, stop, local_stop);
            break;
        };
        let frame_bytes = GATHER_RESP_HDR + payload_bytes as usize;
        let Some(working_bytes) = gather_working_bytes(count, wire_row)
            .and_then(|b| usize::try_from(b).ok())
        else {
            let _ = send_gather_error(&mut stream, 2, "working buffer size overflow", dl, stop, local_stop);
            break;
        };
        let budget_guard = match budget.acquire(working_bytes, dl, stop, local_stop) {
            Ok(g) => g,
            Err(msg) => {
                let _ = send_gather_error(&mut stream, 2, msg, dl, stop, local_stop);
                break;
            }
        };
        // Allocate exact-capacity frame-local buffers inside an inner scope so all heap storage is
        // freed before `budget_guard` refunds credit and idle lanes retain zero buffer capacity.
        let keep_open = {
            let mut raw_ids = Vec::<u8>::new();
            if raw_ids.try_reserve_exact(id_bytes).is_err() {
                let _ = send_gather_error(&mut stream, 2, "server out of memory for row IDs", dl, stop, local_stop);
                false
            } else {
                raw_ids.resize(id_bytes, 0);
                if !matches!(read_exact_deadline(&mut stream, &mut raw_ids, dl, Some(stop), Some(local_stop)), Ok(true)) {
                    false
                } else {
                    let mut local_ids = Vec::<i64>::new();
                    if local_ids.try_reserve_exact(count).is_err() {
                        let _ = send_gather_error(&mut stream, 2, "server out of memory for local indices", dl, stop, local_stop);
                        false
                    } else {
                        #[cfg(test)]
                        {
                            let live_phase1 = raw_ids.capacity() + local_ids.capacity() * std::mem::size_of::<i64>();
                            peak_live_cap.fetch_max(live_phase1, Ordering::Relaxed);
                        }
                        let mut oob = false;
                        for chunk in raw_ids.chunks_exact(8) {
                            let gid = u64::from_le_bytes(chunk.try_into().unwrap());
                            if gid < hello_entry.row_start || gid >= hello_entry.row_end {
                                oob = true;
                                break;
                            }
                            local_ids.push((gid - hello_entry.row_start) as i64);
                        }
                        drop(raw_ids);
                        if oob {
                            let _ = send_gather_error(&mut stream, 3, "global row id out of bounds", dl, stop, local_stop);
                            false
                        } else {
                            let mut resp_buf = Vec::<u8>::new();
                            if resp_buf.try_reserve_exact(frame_bytes).is_err() {
                                let _ = send_gather_error(&mut stream, 2, "server out of memory for response", dl, stop, local_stop);
                                false
                            } else {
                                resp_buf.resize(frame_bytes, 0);
                                #[cfg(test)]
                                {
                                    let live_phase2 = resp_buf.capacity() + local_ids.capacity() * std::mem::size_of::<i64>();
                                    peak_live_cap.fetch_max(live_phase2, Ordering::Relaxed);
                                }
                                resp_buf[0..6].copy_from_slice(&MAGIC);
                                resp_buf[6] = MSG_GATHER_RESP;
                                resp_buf[7..11].fill(0);
                                resp_buf[11..15].copy_from_slice(&payload_bytes.to_le_bytes());
                                if count > 0 {
                                    slice.gather_local_rows(
                                        &local_ids,
                                        fetch_scales,
                                        table.weight_row_bytes,
                                        table.scale_row_bytes,
                                        &mut resp_buf[GATHER_RESP_HDR..],
                                    );
                                }
                                drop(local_ids);
                                matches!(write_all_deadline(&mut stream, &resp_buf, dl, Some(stop), Some(local_stop)), Ok(true))
                            }
                        }
                    }
                }
            }
        };
        drop(budget_guard);
        if !keep_open {
            break;
        }
    }
}

fn encode_catalog_response(
    catalog: &[CatalogEntry],
    max_connections: usize,
    max_frame_working_bytes: u64,
) -> Arc<[u8]> {
    let max_conn_u32 = u32::try_from(max_connections).unwrap_or(u32::MAX);
    let mut frame = Vec::with_capacity(CATALOG_RESP_HDR + catalog.len() * CATALOG_ENTRY_LEN);
    frame.extend_from_slice(&MAGIC);
    frame.push(MSG_CATALOG_RESP);
    frame.push(0); // status OK
    frame.extend_from_slice(&0u16.to_le_bytes()); // err_len = 0
    frame.extend_from_slice(&(catalog.len() as u32).to_le_bytes());
    frame.extend_from_slice(&max_conn_u32.to_le_bytes());
    frame.extend_from_slice(&max_frame_working_bytes.to_le_bytes());
    for entry in catalog {
        entry.encode(&mut frame);
    }
    Arc::from(frame)
}

fn is_transient_accept_error(err: &io::Error) -> bool {
    if matches!(
        err.kind(),
        io::ErrorKind::WouldBlock
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::TimedOut
    ) {
        return true;
    }
    #[cfg(unix)]
    if let Some(code) = err.raw_os_error() {
        #[cfg(target_os = "linux")]
        if matches!(
            code,
            libc::ENETDOWN
                | libc::ENOPROTOOPT
                | libc::EHOSTDOWN
                | libc::ENONET
                | libc::EOPNOTSUPP
        ) {
            return true;
        }
        return matches!(
            code,
            libc::EMFILE
                | libc::ENFILE
                | libc::ECONNABORTED
                | libc::EAGAIN
                | libc::ENOBUFS
                | libc::ENOMEM
                | libc::EPROTO
                | libc::EHOSTUNREACH
                | libc::ENETUNREACH
        );
    }
    #[cfg(windows)]
    if let Some(code) = err.raw_os_error() {
        use windows_sys::Win32::Networking::WinSock::{
            WSAECONNRESET, WSAEMFILE, WSAENETDOWN, WSAENETRESET, WSAENOBUFS, WSAETIMEDOUT,
        };
        return matches!(
            code,
            WSAECONNRESET
                | WSAEMFILE
                | WSAENETDOWN
                | WSAENETRESET
                | WSAENOBUFS
                | WSAETIMEDOUT
        );
    }
    false
}

/// Inspect process open-file headroom, subtracting `reclaimed_fds` descriptors that will be closed
/// before binding, and return `(sustainable_data_lanes, effective_live_fds, fd_limit)`.
/// Returns `None` when the platform does not expose a finite open-file limit.
pub(crate) fn sustainable_socket_budget_with_reclaimed(
    listener_open: bool,
    reclaimed_fds: usize,
) -> Option<(usize, usize, usize)> {
    #[cfg(unix)]
    {
        let raw_limit = crate::os::raise_open_file_limit(0)?;
        if raw_limit == libc::RLIM_INFINITY as u64 {
            return None;
        }
        let limit = usize::try_from(raw_limit).unwrap_or(usize::MAX);
        #[cfg(target_os = "linux")]
        let raw_live_fds = std::fs::read_dir("/proc/self/fd")
            .ok()
            .map(|entries| entries.filter_map(|e| e.ok()).count())
            .unwrap_or(16);
        #[cfg(not(target_os = "linux"))]
        let raw_live_fds = 16usize;
        let live_fds = raw_live_fds.saturating_sub(reclaimed_fds);
        let listener_extra = usize::from(!listener_open);
        let free = limit.saturating_sub(live_fds.saturating_add(listener_extra));
        // Reserve 4 descriptors for stdio/runtime/transient ops and at least 1..=MAX_DISCOVERY_CONNS
        // descriptors for discovery/handshake sockets so data lanes never starve CATALOG/accept.
        const SAFETY_RESERVE: usize = 4;
        let usable = free.saturating_sub(SAFETY_RESERVE);
        if usable < 2 {
            return Some((0, live_fds, limit));
        }
        let discovery_reserve = (usable / 4).clamp(1, MAX_DISCOVERY_CONNS);
        let max_data = usable.saturating_sub(discovery_reserve);
        Some((max_data, live_fds, limit))
    }
    #[cfg(not(unix))]
    {
        let _ = (listener_open, reclaimed_fds);
        None
    }
}

/// Inspect process open-file headroom (post-load) and return the maximum sustainable concurrent
/// data-lane count after reserving descriptors for the listener, runtime overhead, and discovery
/// handshakes. Returns `None` when the platform does not expose a finite open-file limit.
pub fn sustainable_socket_budget(listener_open: bool) -> Option<(usize, usize, usize)> {
    sustainable_socket_budget_with_reclaimed(listener_open, 0)
}

/// Raise soft `RLIMIT_NOFILE` toward `target + 128` and resolve FD-sustainable data connections,
/// rejecting unsustainable explicit `--max-connections` before loading or binding.
pub fn resolve_socket_connection_budget(
    explicit: Option<usize>,
    reclaimed_fds: usize,
) -> Result<Option<usize>> {
    let target = explicit.unwrap_or(DEFAULT_MAX_CONNECTIONS);
    let desired = (target as u64).saturating_add(128);
    let _ = crate::os::raise_open_file_limit(desired);
    let Some((sustainable, live_fds, limit)) =
        sustainable_socket_budget_with_reclaimed(false, reclaimed_fds)
    else {
        return Ok(None);
    };
    if let Some(req) = explicit {
        if req > sustainable {
            return Err(format!(
                "requested --max-connections {req} exceeds sustainable socket capacity ({sustainable} data lanes with {live_fds} open descriptors and RLIMIT_NOFILE={limit}); raise `ulimit -n` or lower --max-connections"
            )
            .into());
        }
        return Ok(Some(sustainable));
    }
    if sustainable == 0 {
        return Err(format!(
            "insufficient open-file limit ({limit}) with {live_fds} open descriptors to serve remote Engram connections"
        )
        .into());
    }
    Ok(Some(sustainable))
}

fn compute_effective_socket_limits(
    requested_data: usize,
    budgeted_handshake_cap: Option<usize>,
    listener_open: bool,
) -> Result<(usize, usize)> {
    let default_handshake = budgeted_handshake_cap.map_or_else(
        || handshake_cap_for_data_connections(requested_data),
        |cap| cap.min(handshake_cap_for_data_connections(requested_data)).max(1),
    );
    let Some((sustainable_data, live_fds, limit)) = sustainable_socket_budget(listener_open) else {
        return Ok((requested_data, default_handshake));
    };
    if sustainable_data == 0 {
        return Err(format!(
            "insufficient open-file limit ({limit}) with {live_fds} open descriptors to serve remote Engram connections"
        )
        .into());
    }
    let effective_data = requested_data.min(sustainable_data);
    let free = limit.saturating_sub(live_fds.saturating_add(usize::from(!listener_open)));
    let remaining_for_handshakes = free.saturating_sub(4 + effective_data).max(1);
    let handshake_cap = default_handshake.min(remaining_for_handshakes);
    Ok((effective_data, handshake_cap))
}

impl RemoteEngramServer {
    pub(crate) fn new(tables: HashMap<[u8; 32], ServedTable>) -> Self {
        let mut catalog: Vec<CatalogEntry> = tables
            .values()
            .flat_map(|t| {
                t.slices.iter().map(move |s| CatalogEntry {
                    logical_table_id: t.logical_table_id,
                    row_start: s.row_start,
                    row_end: s.row_end,
                    total_rows: t.total_rows,
                    weight_row_bytes: t.weight_row_bytes as u32,
                    scale_row_bytes: t.scale_row_bytes as u32,
                    payload_digest: s.payload_digest,
                })
            })
            .collect();
        catalog.sort_by_key(|e| (e.logical_table_id, e.row_start, e.row_end));
        Self {
            tables: Arc::new(tables),
            catalog: Arc::new(catalog),
            io_timeout: IO_TIMEOUT,
            keepalive_idle: KEEPALIVE_IDLE,
            keepalive_interval: KEEPALIVE_INTERVAL,
            keepalive_probes: KEEPALIVE_PROBES,
            aggregate_response_cap: MAX_AGGREGATE_RESPONSE_BYTES,
            budgeted_max_connections: None,
            budgeted_handshake_cap: None,
            #[cfg(test)]
            last_peak_budget: Arc::new(AtomicUsize::new(0)),
            #[cfg(test)]
            last_peak_live_cap: Arc::new(AtomicUsize::new(0)),
            #[cfg(test)]
            transient_accept_errnos: Arc::new((Mutex::new(Vec::new()), Condvar::new())),
            #[cfg(test)]
            injected_accept_errors: Arc::new(Mutex::new(std::collections::VecDeque::new())),
        }
    }

    pub(crate) fn with_aggregate_response_cap(mut self, aggregate_cap: usize) -> Self {
        self.aggregate_response_cap = aggregate_cap.max(1);
        self
    }

    pub(crate) fn with_budgeted_concurrency(
        mut self,
        max_connections: usize,
        handshake_cap: usize,
    ) -> Self {
        self.budgeted_max_connections = Some(max_connections.max(1));
        self.budgeted_handshake_cap = Some(handshake_cap.max(1));
        self
    }

    #[cfg(test)]
    pub(crate) fn with_test_limits(mut self, io_timeout: Duration, aggregate_cap: usize) -> Self {
        self.io_timeout = io_timeout;
        self.aggregate_response_cap = aggregate_cap;
        self
    }

    #[cfg(test)]
    pub(crate) fn peak_budget_counter(&self) -> Arc<AtomicUsize> {
        self.last_peak_budget.clone()
    }

    #[cfg(test)]
    pub(crate) fn peak_live_cap_counter(&self) -> Arc<AtomicUsize> {
        self.last_peak_live_cap.clone()
    }

    #[cfg(test)]
    pub(crate) fn with_test_keepalive(
        mut self,
        idle: Duration,
        interval: Duration,
        probes: u32,
    ) -> Self {
        self.keepalive_idle = idle;
        self.keepalive_interval = interval;
        self.keepalive_probes = probes;
        self
    }

    #[cfg(test)]
    pub(crate) fn transient_accept_errno_tracker(&self) -> Arc<(Mutex<Vec<i32>>, Condvar)> {
        self.transient_accept_errnos.clone()
    }

    #[cfg(test)]
    pub(crate) fn accept_error_injector(&self) -> Arc<Mutex<std::collections::VecDeque<io::Error>>> {
        self.injected_accept_errors.clone()
    }

    pub fn table_count(&self) -> usize {
        self.tables.len()
    }

    pub fn slice_count(&self) -> usize {
        self.catalog.len()
    }

    /// Accept persistent client lanes and `CATALOG` discovery queries until `stop` becomes true.
    /// `CATALOG` queries use a bounded discovery pool so discovery never contends with
    /// `max_connections` persistent data lanes. Sustainable socket capacity is computed from
    /// post-load `RLIMIT_NOFILE`, transient `accept()` errors back off without dropping healthy
    /// readers, and fatal listener errors signal all scoped handlers on exit.
    pub fn serve(&self, listener: TcpListener, max_connections: usize, stop: &AtomicBool) -> Result<()> {
        if max_connections == 0 {
            return Err("remote Engram server max_connections must be positive".into());
        }
        if self.catalog.len() > MAX_CATALOG_ENTRIES {
            return Err(format!(
                "remote Engram catalog has {} entries (exceeds maximum {MAX_CATALOG_ENTRIES})",
                self.catalog.len()
            )
            .into());
        }
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("configure remote Engram listener: {e}"))?;
        let bounded_requested = self
            .budgeted_max_connections
            .map_or(max_connections, |cap| max_connections.min(cap));
        let (effective_max_connections, handshake_cap) = compute_effective_socket_limits(
            bounded_requested,
            self.budgeted_handshake_cap,
            true,
        )?;
        let encoded_catalog = encode_catalog_response(
            &self.catalog,
            effective_max_connections,
            self.aggregate_response_cap as u64,
        );
        let active_data = Arc::new(AtomicUsize::new(0));
        let handshake_permits = HandshakePermits::new(handshake_cap);
        let budget = ResponseBudget::new(self.aggregate_response_cap);
        let local_stop = AtomicBool::new(false);
        let io_timeout = self.io_timeout;
        let keepalive = (
            self.keepalive_idle,
            self.keepalive_interval,
            self.keepalive_probes,
        );
        #[cfg(test)]
        let peak_live_cap = self.last_peak_live_cap.as_ref();
        let res = std::thread::scope(|scope| {
            let _stop_guard = SetOnDrop(&local_stop);
            while !stop.load(Ordering::Acquire) {
                // Acquire a bounded handshake permit BEFORE `accept()` so bursts above
                // `handshake_cap` queue in the kernel listen backlog instead of being accepted
                // and dropped.
                let Some(discovery_guard) = handshake_permits.acquire_until_stop(stop) else {
                    break;
                };
                #[cfg(test)]
                let accept_res = {
                    let injected = self
                        .injected_accept_errors
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .pop_front();
                    match injected {
                        Some(err) => Err(err),
                        None => listener.accept(),
                    }
                };
                #[cfg(not(test))]
                let accept_res = listener.accept();
                match accept_res {
                    Ok((stream, _)) => {
                        let (tables, encoded_catalog, active_data) = (
                            self.tables.clone(),
                            encoded_catalog.clone(),
                            active_data.clone(),
                        );
                        let (budget_ref, local_stop_ref) = (&budget, &local_stop);
                        if std::thread::Builder::new()
                            .name("flare-engram-srv".into())
                            .spawn_scoped(scope, move || {
                                handle_connection(
                                    stream,
                                    &tables,
                                    &encoded_catalog,
                                    &active_data,
                                    effective_max_connections,
                                    discovery_guard,
                                    budget_ref,
                                    #[cfg(test)]
                                    peak_live_cap,
                                    io_timeout,
                                    keepalive,
                                    stop,
                                    local_stop_ref,
                                );
                            })
                            .is_err()
                        {
                            thread::sleep(ACCEPT_POLL);
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                        drop(discovery_guard);
                        continue;
                    }
                    Err(e) if is_transient_accept_error(&e) => {
                        #[cfg(test)]
                        if e.kind() != io::ErrorKind::WouldBlock {
                            let code = e.raw_os_error().unwrap_or(0);
                            let (lock, cv) = &*self.transient_accept_errnos;
                            let mut list = lock.lock().unwrap_or_else(|p| p.into_inner());
                            list.push(code);
                            cv.notify_all();
                        }
                        drop(discovery_guard);
                        thread::sleep(ACCEPT_POLL);
                    }
                    Err(e) => return Err(format!("accept remote Engram connection: {e}").into()),
                }
            }
            Ok(())
        });
        #[cfg(test)]
        self.last_peak_budget
            .store(budget.peak_used.load(Ordering::Relaxed), Ordering::Relaxed);
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engram::{
        Plane, Planes, Reader, reader::RowCacheInit,
    };
    use crate::os::ThpAdvice;
    use std::{
        fs::{self, File},
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "flare-remote-engram-test-{}-{}-{n}",
                std::process::id(),
                tag
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn synth_bytes(len: usize, seed: usize) -> Vec<u8> {
        (0..len)
            .map(|i| ((i.wrapping_mul(37).wrapping_add(seed * 13 + 7)) & 0xff) as u8)
            .collect()
    }

    fn test_slice_digest(
        row_start: u64,
        row_end: u64,
        w_bytes: &[u8],
        s_bytes: Option<&[u8]>,
    ) -> [u8; 32] {
        let mut hw = Sha256::new();
        hw.update(w_bytes);
        let wp: [u8; 32] = hw.finalize().into();
        let wr = [SignedSliceRange {
            payload_id: wp,
            offset: 0,
            nbytes: w_bytes.len() as u64,
        }];
        let sr = s_bytes.map(|sb| {
            let mut hs = Sha256::new();
            hs.update(sb);
            let sp: [u8; 32] = hs.finalize().into();
            [SignedSliceRange {
                payload_id: sp,
                offset: 0,
                nbytes: sb.len() as u64,
            }]
        });
        compute_slice_payload_digest(
            row_start,
            row_end,
            &wr,
            sr.as_ref().map_or(&[][..], |r| &r[..]),
        )
    }

    fn build_fixture_plane(
        dir: &TempDir,
        name: &str,
        rows: usize,
        w_bytes: usize,
        s_bytes: usize,
        seed: usize,
    ) -> (Vec<Arc<File>>, Planes, Vec<u8>, Option<Vec<u8>>) {
        let w_data = synth_bytes(rows * w_bytes, seed);
        let w_path = dir.0.join(format!("{name}_w.bin"));
        fs::write(&w_path, &w_data).unwrap();
        let w_direct = Arc::new(File::open(&w_path).unwrap());
        let mut files = vec![w_direct];
        let s_data = if s_bytes > 0 {
            let sd = synth_bytes(rows * s_bytes, seed + 101);
            let s_path = dir.0.join(format!("{name}_s.bin"));
            fs::write(&s_path, &sd).unwrap();
            files.push(Arc::new(File::open(&s_path).unwrap()));
            Some(sd)
        } else {
            None
        };
        let w_plane = Plane::single(0, 0, rows * w_bytes, w_bytes);
        let planes = match s_data {
            Some(_) => Planes::two(w_plane, Plane::single(1, 0, rows * s_bytes, s_bytes)),
            None => Planes {
                weights: w_plane,
                scales: None,
            },
        };
        (files, planes, w_data, s_data)
    }

    fn make_slice(
        files: &[Arc<File>],
        planes: &Planes,
        row_start: u64,
        row_end: u64,
        payload_digest: [u8; 32],
    ) -> ServedSlice {
        let weights = Arc::new(
            Resident::load_plane_scoped(
                files,
                &planes.weights,
                ThpAdvice::Default,
                1,
                None,
                None,
                None,
                None,
            )
            .unwrap(),
        );
        let scales = planes.scales.as_ref().map(|sp| {
            Arc::new(
                Resident::load_plane_scoped(
                    files,
                    sp,
                    ThpAdvice::Default,
                    1,
                    None,
                    None,
                    None,
                    None,
                )
                .unwrap(),
            )
        });
        ServedSlice::new(
            row_start,
            row_end,
            planes.weights.row_bytes,
            planes.scale_row_bytes(),
            weights,
            scales,
            payload_digest,
        )
        .unwrap()
    }

    fn start_server(
        server: RemoteEngramServer,
        max_connections: usize,
    ) -> (String, Arc<AtomicBool>, JoinHandle<Result<()>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let handle = thread::spawn(move || server.serve(listener, max_connections, &stop_bg));
        (addr, stop, handle)
    }

    fn test_logical_id(model: &str, layer: u32, total_rows: u64) -> [u8; 32] {
        compute_logical_table_id(
            model,
            layer,
            total_rows,
            1,
            0.0,
            1,
            &[2, 3],
            &[11, 29],
            &[997, 991],
            &[0, 500],
        )
    }

    #[test]
    fn logical_id_and_slice_digest_are_deterministic_and_offset_sensitive() {
        let id_a = test_logical_id("model-a", 1, 1024);
        let id_b = test_logical_id("model-a", 1, 1024);
        let id_other = test_logical_id("model-b", 1, 1024);
        assert_eq!(id_a, id_b);
        assert_ne!(id_a, id_other);

        let r0 = [SignedSliceRange {
            payload_id: [0x11; 32],
            offset: 0,
            nbytes: 1024,
        }];
        let r1 = [SignedSliceRange {
            payload_id: [0x11; 32],
            offset: 1024,
            nbytes: 1024,
        }];
        let d0 = compute_slice_payload_digest(0, 16, &r0, &[]);
        let d1 = compute_slice_payload_digest(0, 16, &r1, &[]);
        assert_ne!(d0, [0u8; 32]);
        assert_ne!(d0, d1, "offset change with identical payload_id must change digest");
        assert_eq!(compute_slice_payload_digest(16, 16, &r0, &[]), [0u8; 32]);
        assert_eq!(compute_slice_payload_digest(0, 16, &[], &[]), [0u8; 32]);



        let samples = sample_global_rows(100, 1000);
        assert_eq!(samples.len(), 8);
        assert_eq!(samples[0], 100);
        assert_eq!(*samples.last().unwrap(), 999);
        assert_eq!(sample_global_rows(5, 8), vec![5, 6, 7]);
    }

    #[test]
    fn remote_parity_ram_across_lanes_padding_and_duplicates() {
        let dir = TempDir::new("parity");
        let rows = 128usize;
        let w_bytes = 64usize;
        let s_bytes = 8usize;
        let (files, planes, w_data, s_data) =
            build_fixture_plane(&dir, "tbl0", rows, w_bytes, s_bytes, 1);
        let lid = test_logical_id("parity-model", 0, rows as u64);
        let digest = test_slice_digest(0, rows as u64, &w_data, s_data.as_deref());
        let slice = make_slice(&files, &planes, 0, rows as u64, digest);
        let mut tables = HashMap::new();
        tables.insert(
            lid,
            ServedTable::new(lid, rows as u64, w_bytes, s_bytes, vec![slice]).unwrap(),
        );
        let (addr, stop, srv_handle) = start_server(RemoteEngramServer::new(tables), 32);

        let identity = RemoteTableIdentity {
            logical_table_id: lid,
            first_row: 0,
            stored_rows: rows as u64,
            total_rows: rows as u64,
            payload_digest: digest,
        };
        let mut ids: Vec<i64> = Vec::with_capacity(320);
        for i in 0..320 {
            if i % 11 == 0 {
                ids.push(-1);
            } else {
                ids.push(((i * 7) % rows) as i64);
            }
        }
        let s_ref = s_data.as_ref().unwrap();
        for workers in [1usize, 4usize] {
            for resident_scales in [false, true] {
                let res_s = resident_scales.then(|| {
                    Resident::load_plane_scoped(
                        &files,
                        planes.scales.as_ref().unwrap(),
                        ThpAdvice::Default,
                        1,
                        None,
                        None,
                        None,
                        None,
                    )
                    .unwrap()
                });
                let stats = Arc::new(Stats::default());
                let mut reader = RemoteTcpReader::connect(
                    std::slice::from_ref(&addr),
                    identity,
                    &planes,
                    workers,
                    ids.len(),
                    res_s,
                    stats.clone(),
                    None,
                )
                .unwrap();
                let mut out = vec![0xaa; ids.len() * (w_bytes + s_bytes)];
                reader.gather(&planes, &ids, &mut out).unwrap();
                let (out_w, out_s) = out.split_at(ids.len() * w_bytes);
                for (pos, &id) in ids.iter().enumerate() {
                    if id < 0 {
                        assert!(out_w[pos * w_bytes..(pos + 1) * w_bytes].iter().all(|&b| b == 0));
                        assert!(out_s[pos * s_bytes..(pos + 1) * s_bytes].iter().all(|&b| b == 0));
                    } else {
                        let r = id as usize;
                        assert_eq!(
                            &out_w[pos * w_bytes..(pos + 1) * w_bytes],
                            &w_data[r * w_bytes..(r + 1) * w_bytes]
                        );
                        assert_eq!(
                            &out_s[pos * s_bytes..(pos + 1) * s_bytes],
                            &s_ref[r * s_bytes..(r + 1) * s_bytes]
                        );
                    }
                }
                assert!(stats.remote_requests.load(Ordering::Relaxed) >= 1);
            }
        }

        stop.store(true, Ordering::Release);
        srv_handle.join().unwrap().unwrap();
    }

    #[test]
    fn cross_tp_split_partial_zero_and_changed_peer_identities_fail_closed() {
        let dir = TempDir::new("cross_tp");
        let w_bytes = 32usize;
        let s_bytes = 4usize;
        let total_rows = 32u64;
        let lid = test_logical_id("cross-tp", 1, total_rows);

        // Server hosts TP4 slices [0..8), [8..16), [16..24), [24..32).
        let mut slices = Vec::new();
        let mut tp4_digests = Vec::new();
        for rank in 0..4u64 {
            let (files, planes, w_data, s_data) =
                build_fixture_plane(&dir, &format!("r{rank}"), 8, w_bytes, s_bytes, rank as usize);
            let d = test_slice_digest(rank * 8, (rank + 1) * 8, &w_data, s_data.as_deref());
            tp4_digests.push((d, planes));
            slices.push(make_slice(&files, &tp4_digests[rank as usize].1, rank * 8, (rank + 1) * 8, d));
        }
        let mut tables = HashMap::new();
        tables.insert(
            lid,
            ServedTable::new(lid, total_rows, w_bytes, s_bytes, slices).unwrap(),
        );
        let (addr, stop, srv_handle) = start_server(RemoteEngramServer::new(tables), 16);

        // 1. TP2 client requesting [0..16) across two TP4 slices must fail closed.
        let (_, tp2_planes, tp2_w, tp2_s) = build_fixture_plane(&dir, "tp2", 16, w_bytes, s_bytes, 99);
        let tp2_digest = test_slice_digest(0, 16, &tp2_w, tp2_s.as_deref());
        let err = RemoteTcpReader::connect(
            std::slice::from_ref(&addr),
            RemoteTableIdentity {
                logical_table_id: lid,
                first_row: 0,
                stored_rows: 16,
                total_rows,
                payload_digest: tp2_digest,
            },
            &tp2_planes,
            1,
            16,
            None,
            Arc::new(Stats::default()),
            None,
        )
        .err()
        .expect("TP2 across TP4 slices must fail")
        .to_string();
        assert!(err.contains("exact signed client interval"), "{err}");

        // 2. Zero client digest must fail closed.
        let err_zero = RemoteTcpReader::connect(
            std::slice::from_ref(&addr),
            RemoteTableIdentity {
                logical_table_id: lid,
                first_row: 0,
                stored_rows: 8,
                total_rows,
                payload_digest: [0u8; 32],
            },
            &tp4_digests[0].1,
            1,
            8,
            None,
            Arc::new(Stats::default()),
            None,
        )
        .err()
        .expect("zero digest must fail")
        .to_string();
        assert!(err_zero.contains("nonzero signed payload digest"), "{err_zero}");

        // 3. Wrong digest on matching [0..8) interval fails closed at catalog validation.
        let mut bad_digest = tp4_digests[0].0;
        bad_digest[0] ^= 0xff;
        let err_bad = RemoteTcpReader::connect(
            std::slice::from_ref(&addr),
            RemoteTableIdentity {
                logical_table_id: lid,
                first_row: 0,
                stored_rows: 8,
                total_rows,
                payload_digest: bad_digest,
            },
            &tp4_digests[0].1,
            1,
            8,
            None,
            Arc::new(Stats::default()),
            None,
        )
        .err()
        .expect("digest mismatch must fail")
        .to_string();
        assert!(err_bad.contains("payload digest differs"), "{err_bad}");

        // 4. Changed peer between CATALOG and HELLO: direct HELLO with stale digest rejected with status 3.
        let hello_err = TcpLane::connect(
            &addr,
            lid,
            0,
            8,
            total_rows,
            w_bytes as u32,
            s_bytes as u32,
            bad_digest,
            true,
            GATHER_HDR + 64,
            Duration::from_secs(2),
            None,
        )
        .err()
        .expect("stale HELLO digest must be rejected by server")
        .to_string();
        assert!(hello_err.contains("status 3"), "{hello_err}");

        // 5. Unknown logical_table_id rejected cleanly.
        let wrong_lid = test_logical_id("other-model", 1, total_rows);
        assert!(
            RemoteTcpReader::connect(
                std::slice::from_ref(&addr),
                RemoteTableIdentity {
                    logical_table_id: wrong_lid,
                    first_row: 0,
                    stored_rows: 8,
                    total_rows,
                    payload_digest: tp4_digests[0].0,
                },
                &tp4_digests[0].1,
                1,
                8,
                None,
                Arc::new(Stats::default()),
                None,
            )
            .is_err()
        );

        stop.store(true, Ordering::Release);
        srv_handle.join().unwrap().unwrap();
    }

    #[test]
    fn s2_disjoint_catalog_discovery_and_aggregate_lane_capacity_check() {
        let dir = TempDir::new("s2_discovery");
        let w_bytes = 32usize;
        let s_bytes = 4usize;
        let total_rows = 16u64;
        let lid = test_logical_id("s2-model", 0, total_rows);

        let (f0, p0, w0, s0) = build_fixture_plane(&dir, "r0", 8, w_bytes, s_bytes, 10);
        let d0 = test_slice_digest(0, 8, &w0, s0.as_deref());
        let mut t0 = HashMap::new();
        t0.insert(
            lid,
            ServedTable::new(lid, total_rows, w_bytes, s_bytes, vec![make_slice(&f0, &p0, 0, 8, d0)])
                .unwrap(),
        );
        // Server A allows ONLY 1 persistent data lane!
        let (addr_a, stop_a, h_a) = start_server(RemoteEngramServer::new(t0), 1);

        let (f1, p1, w1, s1) = build_fixture_plane(&dir, "r1", 8, w_bytes, s_bytes, 20);
        let d1 = test_slice_digest(8, 16, &w1, s1.as_deref());
        let mut t1 = HashMap::new();
        t1.insert(
            lid,
            ServedTable::new(lid, total_rows, w_bytes, s_bytes, vec![make_slice(&f1, &p1, 8, 16, d1)])
                .unwrap(),
        );
        // Server B allows 8 persistent data lanes.
        let (addr_b, stop_b, h_b) = start_server(RemoteEngramServer::new(t1), 8);

        let id0 = RemoteTableIdentity {
            logical_table_id: lid,
            first_row: 0,
            stored_rows: 8,
            total_rows,
            payload_digest: d0,
        };
        let id1 = RemoteTableIdentity {
            logical_table_id: lid,
            first_row: 8,
            stored_rows: 8,
            total_rows,
            payload_digest: d1,
        };
        let both = vec![addr_a.clone(), addr_b.clone()];

        // Rank 0 holds A's sole data lane.
        let mut r0 = RemoteTcpReader::connect(
            &both,
            id0,
            &p0,
            1,
            8,
            None,
            Arc::new(Stats::default()),
            None,
        )
        .unwrap();

        // Rank 1 queries [A, B] while A's data slot is full: A's discovery pool answers CATALOG
        // cleanly without contention, so Rank 1 finds its disjoint slice on B and gathers!
        let mut r1 = RemoteTcpReader::connect(
            &both,
            id1,
            &p1,
            1,
            8,
            None,
            Arc::new(Stats::default()),
            None,
        )
        .unwrap();

        let mut out0 = vec![0u8; 2 * (w_bytes + s_bytes)];
        r0.gather(&p0, &[0, 7], &mut out0).unwrap();
        assert_eq!(&out0[..w_bytes], &w0[..w_bytes]);
        let mut out1 = vec![0u8; 2 * (w_bytes + s_bytes)];
        r1.gather(&p1, &[0, 7], &mut out1).unwrap();
        assert_eq!(&out1[..w_bytes], &w1[..w_bytes]);

        // A second data lane HELLO to A must still be rejected with status 2 (max_connections).
        let err_cap = TcpLane::connect(
            &addr_a,
            lid,
            0,
            8,
            total_rows,
            w_bytes as u32,
            s_bytes as u32,
            d0,
            true,
            GATHER_HDR + 64,
            Duration::from_secs(2),
            None,
        )
        .err()
        .expect("second data lane on max_connections=1 server must fail")
        .to_string();
        assert!(err_cap.contains("status 2"), "{err_cap}");

        // Aggregate local demand check: three tables Ã— 4 workers on B (max_connections = 8) fails up front
        // even though each single reader only asks for 4 <= 8 lanes.
        let discovered = discover_remote_catalogs(&both, Duration::from_secs(2), None).unwrap();
        let err_agg = validate_discovered_capacity(
            &discovered,
            &[
                (&id1, w_bytes, s_bytes, 4),
                (&id1, w_bytes, s_bytes, 4),
                (&id1, w_bytes, s_bytes, 4),
            ],
        )
        .err()
        .expect("aggregate 12 > 8 lanes must fail up front")
        .to_string();
        assert!(err_agg.contains("aggregate local lane requirement (12)"), "{err_agg}");

        drop(r0);
        drop(r1);
        stop_a.store(true, Ordering::Release);
        stop_b.store(true, Ordering::Release);
        h_a.join().unwrap().unwrap();
        h_b.join().unwrap().unwrap();
    }

    #[test]
    fn b5_exact_scratch_layout_and_zero_post_connect_growth() {
        let dir = TempDir::new("b5_scratch");
        let rows = 512usize;
        let w_bytes = 256usize;
        let s_bytes = 16usize;
        let (files, planes, w_data, s_data) =
            build_fixture_plane(&dir, "b5", rows, w_bytes, s_bytes, 7);
        let lid = test_logical_id("b5-model", 0, rows as u64);
        let digest = test_slice_digest(0, rows as u64, &w_data, s_data.as_deref());
        let mut tables = HashMap::new();
        tables.insert(
            lid,
            ServedTable::new(
                lid,
                rows as u64,
                w_bytes,
                s_bytes,
                vec![make_slice(&files, &planes, 0, rows as u64, digest)],
            )
            .unwrap(),
        );
        let (addr, stop, srv_handle) = start_server(RemoteEngramServer::new(tables), 32);
        let identity = RemoteTableIdentity {
            logical_table_id: lid,
            first_row: 0,
            stored_rows: rows as u64,
            total_rows: rows as u64,
            payload_digest: digest,
        };

        // Serial below parallel threshold: 64-row max_rows, 256B weights, 4 workers.
        for &(max_rows, workers, resident_scales) in &[
            (64usize, 4usize, false),
            (64usize, 4usize, true),
            (300usize, 4usize, false),
            (300usize, 4usize, true),
            (4usize, 1usize, false),
        ] {
            let layout = RemoteTableScratchLayout::compute(
                RemoteTableScratchSpec {
                    weight_row_bytes: w_bytes,
                    scale_row_bytes: s_bytes,
                    max_rows,
                },
                resident_scales,
                workers,
            )
            .unwrap();
            let res_s = resident_scales.then(|| {
                Resident::load_plane_scoped(
                    &files,
                    planes.scales.as_ref().unwrap(),
                    ThpAdvice::Default,
                    1,
                    None,
                    None,
                    None,
                    None,
                )
                .unwrap()
            });
            let mut reader = RemoteTcpReader::connect(
                std::slice::from_ref(&addr),
                identity,
                &planes,
                workers,
                max_rows,
                res_s,
                Arc::new(Stats::default()),
                None,
            )
            .unwrap();
            let initial_total = reader.retained_scratch_bytes();
            let initial_primary_req = reader.primary_req_capacity();
            assert_eq!(
                initial_total, layout.total_bytes as usize,
                "initial retained scratch must exactly match RemoteTableScratchLayout ({max_rows}/{workers}/{resident_scales})"
            );

            // Exercise 1, 8, serial-threshold (64), parallel (>256), padded (-1), and full max_rows batches.
            let batch_sizes = [1usize, 8, 64, 255, 256, 300, max_rows];
            for &n in &batch_sizes {
                let n = n.min(max_rows);
                let mut ids = vec![0i64; n];
                for (i, slot) in ids.iter_mut().enumerate() {
                    *slot = if i % 9 == 0 { -1 } else { (i % rows) as i64 };
                }
                let mut out = vec![0u8; n * (w_bytes + s_bytes)];
                reader.gather(&planes, &ids, &mut out).unwrap();
                assert_eq!(
                    reader.primary_req_capacity(),
                    initial_primary_req,
                    "primary req_buf grew after gather of {n} rows (max_rows={max_rows}, workers={workers})"
                );
                assert_eq!(
                    reader.retained_scratch_bytes(),
                    initial_total,
                    "retained scratch grew after gather of {n} rows (max_rows={max_rows}, workers={workers})"
                );
            }
        }

        stop.store(true, Ordering::Release);
        srv_handle.join().unwrap().unwrap();
    }

    #[test]
    fn b6_setup_cancellation_single_frame_deadline_and_shutdown() {
        let dir = TempDir::new("b6_stop");
        let rows = 32usize;
        let w_bytes = 32usize;
        let s_bytes = 4usize;
        let (files, planes, w_data, s_data) =
            build_fixture_plane(&dir, "b6", rows, w_bytes, s_bytes, 3);
        let lid = test_logical_id("b6-model", 0, rows as u64);
        let digest = test_slice_digest(0, rows as u64, &w_data, s_data.as_deref());

        // 1. Setup cancellation during CATALOG:
        // Listener accepts CATALOG and holds the socket open for 1s; cancel fires at 40ms.
        let stall_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stall_addr = stall_listener.local_addr().unwrap().to_string();
        let stall_srv = thread::spawn(move || {
            let (mut sock, _) = stall_listener.accept().unwrap();
            let mut req = [0u8; CATALOG_REQ_LEN];
            let _ = sock.read_exact(&mut req);
            thread::sleep(Duration::from_secs(1));
        });
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = cancel.clone();
        let stopper = thread::spawn(move || {
            thread::sleep(Duration::from_millis(40));
            cancel_bg.store(true, Ordering::Release);
        });
        let t0 = Instant::now();
        let err = discover_remote_catalogs(&[stall_addr], Duration::from_secs(5), Some(&cancel))
            .err()
            .expect("cancelled remote discovery must fail")
            .to_string();
        let elapsed = t0.elapsed();
        assert!(err.contains("cancelled"), "expected cancellation error, got: {err}");
        assert!(
            elapsed < Duration::from_millis(400),
            "setup cancellation took {:?} (should wake promptly without waiting 1s)",
            elapsed
        );
        stopper.join().unwrap();
        stall_srv.join().unwrap();

        // 2. Single absolute frame deadline across trickled GATHER header + body:
        // Server io_timeout = 240ms. Client sends 7 bytes of GATHER header at t=0,
        // waits 150ms, sends remaining 7 header bytes, then waits without sending body.
        // Server must close at ~240ms from byte 0 (NOT 150 + 240 = 390ms).
        let mut tables = HashMap::new();
        tables.insert(
            lid,
            ServedTable::new(
                lid,
                rows as u64,
                w_bytes,
                s_bytes,
                vec![make_slice(&files, &planes, 0, rows as u64, digest)],
            )
            .unwrap(),
        );
        let server = RemoteEngramServer::new(tables)
            .with_test_limits(Duration::from_millis(240), MAX_AGGREGATE_RESPONSE_BYTES);
        let (addr, stop, srv_handle) = start_server(server, 8);

        // Keep one idle lane open to also verify clean shutdown with an idle lane attached.
        let _idle_lane = TcpLane::connect(
            &addr,
            lid,
            0,
            rows as u64,
            rows as u64,
            w_bytes as u32,
            s_bytes as u32,
            digest,
            true,
            GATHER_HDR + 64,
            Duration::from_secs(2),
            None,
        )
        .unwrap();

        let mut raw = TcpStream::connect(&addr).unwrap();
        raw.set_nodelay(true).unwrap();
        let hello = encode_hello(
            true,
            &CatalogEntry {
                logical_table_id: lid,
                row_start: 0,
                row_end: rows as u64,
                total_rows: rows as u64,
                weight_row_bytes: w_bytes as u32,
                scale_row_bytes: s_bytes as u32,
                payload_digest: digest,
            },
        );
        raw.write_all(&hello).unwrap();
        let mut ack = [0u8; HELLO_ACK_HDR];
        raw.read_exact(&mut ack).unwrap();
        assert_eq!(ack[7], 0);

        let mut gather_hdr = [0u8; GATHER_HDR];
        gather_hdr[0..6].copy_from_slice(&MAGIC);
        gather_hdr[6] = MSG_GATHER;
        gather_hdr[7] = 0;
        gather_hdr[10..14].copy_from_slice(&2u32.to_le_bytes());

        let trickle_start = Instant::now();
        raw.write_all(&gather_hdr[..7]).unwrap();
        thread::sleep(Duration::from_millis(140));
        raw.write_all(&gather_hdr[7..]).unwrap();
        // Now do NOT send the 16-byte ID body; wait for server to drop connection on deadline.
        raw.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut probe = [0u8; 1];
        let closed_res = raw.read(&mut probe);
        let trickle_elapsed = trickle_start.elapsed();
        assert!(
            matches!(closed_res, Ok(0) | Err(_)),
            "server must close timed-out trickled frame, got {closed_res:?}"
        );
        assert!(
            trickle_elapsed >= Duration::from_millis(210)
                && trickle_elapsed < Duration::from_millis(360),
            "single absolute frame deadline expected ~240ms from byte 0 (not 380ms reset), got {:?}",
            trickle_elapsed
        );

        // 3. Shutdown wakes idle lane cleanly.
        let stop_start = Instant::now();
        stop.store(true, Ordering::Release);
        srv_handle.join().unwrap().unwrap();
        assert!(stop_start.elapsed() < Duration::from_millis(500));
    }

    #[test]
    fn s2_aggregate_response_budget_two_simultaneous_legal_frames() {
        let dir = TempDir::new("s2_budget");
        let rows = 64usize;
        let w_bytes = 128usize;
        let s_bytes = 0usize;
        let (files, planes, w_data, _) = build_fixture_plane(&dir, "bud", rows, w_bytes, s_bytes, 5);
        let lid = test_logical_id("budget-model", 0, rows as u64);
        let digest = test_slice_digest(0, rows as u64, &w_data, None);
        let mut tables = HashMap::new();
        tables.insert(
            lid,
            ServedTable::new(
                lid,
                rows as u64,
                w_bytes,
                s_bytes,
                vec![make_slice(&files, &planes, 0, rows as u64, digest)],
            )
            .unwrap(),
        );
        // Each 64-row gather working set is: 15 + 64*128 (8207) + 64*8 (512) + 64*8 (512) + 64*8 (512) = 9,743 B.
        // Cap at 14,000 B: one 64-row frame (9,743 B) is legal, two simultaneous (19,486 B) exceed cap!
        let cap = 14_000usize;
        let server = RemoteEngramServer::new(tables)
            .with_test_limits(Duration::from_millis(400), cap);
        let peak = server.peak_budget_counter();
        let (addr, stop, srv_handle) = start_server(server, 8);

        let identity = RemoteTableIdentity {
            logical_table_id: lid,
            first_row: 0,
            stored_rows: rows as u64,
            total_rows: rows as u64,
            payload_digest: digest,
        };

        // 1a. Production RemoteTcpReader automatically splits a 128-row gather under the
        //     server-advertised 14 KiB working-byte cap and returns exact bytes without poisoning.
        let mut chunked = RemoteTcpReader::connect(
            std::slice::from_ref(&addr),
            identity,
            &planes,
            1,
            128,
            None,
            Arc::new(Stats::default()),
            None,
        )
        .unwrap();
        let big_ids: Vec<i64> = (0..128).map(|i| (i % rows) as i64).collect();
        let mut big_out = vec![0u8; 128 * w_bytes];
        chunked.gather(&planes, &big_ids, &mut big_out).unwrap();
        assert!(!chunked.is_poisoned());
        for i in 0..128 {
            let row = i % rows;
            assert_eq!(&big_out[i * w_bytes..(i + 1) * w_bytes], &w_data[row * w_bytes..(row + 1) * w_bytes]);
        }
        drop(chunked);

        // 1b. A raw oversized single frame (128 rows => ~19.5 KiB > 14 KiB cap) bypassing client
        //     chunking is still rejected immediately by the server's aggregate memory budget.
        let mut raw_lane = TcpLane::connect(
            &addr,
            lid,
            0,
            rows as u64,
            rows as u64,
            w_bytes as u32,
            0,
            digest,
            false,
            GATHER_HDR + 128 * 8,
            Duration::from_secs(2),
            None,
        )
        .unwrap();
        let raw_ids: Vec<u64> = (0..128).map(|i| (i % rows) as u64).collect();
        let err = raw_lane
            .gather_ids(
                &raw_ids,
                &mut big_out,
                None,
                w_bytes,
                0,
                false,
                &Stats::default(),
                None,
            )
            .err()
            .expect("raw oversized frame must exceed server aggregate budget")
            .to_string();
        assert!(err.contains("aggregate memory budget"), "{err}");
        drop(raw_lane);

        // 2. Two simultaneous individually legal 64-row frames on two connections serialize cleanly
        // under the 14 KiB cap and NEVER exceed peak <= cap.
        let ids64: Vec<i64> = (0..64).map(|i| i as i64).collect();
        let a1 = addr.clone();
        let a2 = addr.clone();
        let p1 = planes.clone();
        let p2 = planes.clone();
        let i1 = ids64.clone();
        let i2 = ids64.clone();
        let w_expected = w_data.clone();
        let t1 = thread::spawn(move || {
            let mut r = RemoteTcpReader::connect(
                std::slice::from_ref(&a1),
                identity,
                &p1,
                1,
                64,
                None,
                Arc::new(Stats::default()),
                None,
            )
            .unwrap();
            let mut out = vec![0u8; 64 * w_bytes];
            for _ in 0..8 {
                r.gather(&p1, &i1, &mut out).unwrap();
                assert_eq!(out, w_expected);
            }
        });
        let w_expected2 = w_data.clone();
        let t2 = thread::spawn(move || {
            let mut r = RemoteTcpReader::connect(
                std::slice::from_ref(&a2),
                identity,
                &p2,
                1,
                64,
                None,
                Arc::new(Stats::default()),
                None,
            )
            .unwrap();
            let mut out = vec![0u8; 64 * w_bytes];
            for _ in 0..8 {
                r.gather(&p2, &i2, &mut out).unwrap();
                assert_eq!(out, w_expected2);
            }
        });
        t1.join().unwrap();
        t2.join().unwrap();

        // 3. Deterministic simultaneous contention: raw client 1 sends 14-byte GATHER header
        // (acquiring 9,743 B of the 14,000 B cap) and stalls before sending its ID body.
        // Client 2 simultaneously sends an individually legal 64-row GATHER and must hit
        // budget exhaustion (status 2) rather than allocating past the 14 KiB cap.
        let mut raw1 = TcpStream::connect(&addr).unwrap();
        raw1.set_nodelay(true).unwrap();
        let hello1 = encode_hello(
            false,
            &CatalogEntry {
                logical_table_id: lid,
                row_start: 0,
                row_end: rows as u64,
                total_rows: rows as u64,
                weight_row_bytes: w_bytes as u32,
                scale_row_bytes: 0,
                payload_digest: digest,
            },
        );
        raw1.write_all(&hello1).unwrap();
        let mut ack1 = [0u8; HELLO_ACK_HDR];
        raw1.read_exact(&mut ack1).unwrap();
        assert_eq!(ack1[7], 0);
        let mut g1 = [0u8; GATHER_HDR];
        g1[0..6].copy_from_slice(&MAGIC);
        g1[6] = MSG_GATHER;
        g1[10..14].copy_from_slice(&64u32.to_le_bytes());
        raw1.write_all(&g1).unwrap();
        thread::sleep(Duration::from_millis(40));

        let mut c2 = RemoteTcpReader::connect(
            std::slice::from_ref(&addr),
            identity,
            &planes,
            1,
            64,
            None,
            Arc::new(Stats::default()),
            None,
        )
        .unwrap();
        let mut out2 = vec![0u8; 64 * w_bytes];
        // Client 1's server deadline expires at ~400ms; c2 starts ~40ms later, so ResponseBudget
        // must block c2 for >=250ms until Client 1 releases its 9,743 B credit, then serve c2
        // cleanly without ever exceeding the 14,000 B aggregate cap.
        let t_wait = Instant::now();
        c2.gather(&planes, &ids64, &mut out2).unwrap();
        let waited = t_wait.elapsed();
        assert!(
            waited >= Duration::from_millis(250),
            "second simultaneous legal frame must wait for first to release budget, got {waited:?}"
        );
        assert_eq!(out2, w_data);
        drop(raw1);

        // And with a tighter client timeout (150ms < server 400ms), a blocked second frame fails
        // promptly on deadline instead of allocating past the cap.
        let mut raw2 = TcpStream::connect(&addr).unwrap();
        raw2.set_nodelay(true).unwrap();
        raw2.write_all(&hello1).unwrap();
        let mut ack2 = [0u8; HELLO_ACK_HDR];
        raw2.read_exact(&mut ack2).unwrap();
        assert_eq!(ack2[7], 0);
        raw2.write_all(&g1).unwrap();
        thread::sleep(Duration::from_millis(40));
        c2.set_io_timeout(Duration::from_millis(150));
        let err_contention = c2
            .gather(&planes, &ids64, &mut out2)
            .err()
            .expect("tight-deadline second legal frame must time out while first holds budget")
            .to_string();
        assert!(
            err_contention.contains("deadline") || err_contention.contains("budget"),
            "{err_contention}"
        );
        drop(raw2);

        stop.store(true, Ordering::Release);
        srv_handle.join().unwrap().unwrap();
        let observed_peak = peak.load(Ordering::Relaxed);
        assert!(observed_peak > 0 && observed_peak <= cap, "peak={observed_peak} cap={cap}");
    }

    #[test]
    fn resident_scales_mismatch_disconnect_poison_and_deferred_row_cache() {
        let dir = TempDir::new("cached_and_misc");
        let rows = 32usize;
        let w_bytes = 64usize;
        let s_bytes = 8usize;
        let (files, planes, w_data, s_data) =
            build_fixture_plane(&dir, "misc", rows, w_bytes, s_bytes, 11);
        let lid = test_logical_id("misc-model", 0, rows as u64);
        let digest = test_slice_digest(0, rows as u64, &w_data, s_data.as_deref());
        let mut tables = HashMap::new();
        tables.insert(
            lid,
            ServedTable::new(
                lid,
                rows as u64,
                w_bytes,
                s_bytes,
                vec![make_slice(&files, &planes, 0, rows as u64, digest)],
            )
            .unwrap(),
        );
        let (addr, stop, srv_handle) = start_server(RemoteEngramServer::new(tables), 16);

        let identity = RemoteTableIdentity {
            logical_table_id: lid,
            first_row: 0,
            stored_rows: rows as u64,
            total_rows: rows as u64,
            payload_digest: digest,
        };

        // 1. Corrupt local resident scales on row 0 (boundary sample) -> startup parity fails closed.
        let mut bad_s = s_data.clone().unwrap();
        bad_s[0] ^= 0xff;
        let bad_s_path = dir.0.join("bad_s.bin");
        fs::write(&bad_s_path, &bad_s).unwrap();
        let bad_s_file = Arc::new(File::open(&bad_s_path).unwrap());
        let bad_res = Resident::load_plane_scoped(
            &[bad_s_file],
            &Plane::single(0, 0, rows * s_bytes, s_bytes),
            ThpAdvice::Default,
            1,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let err_s = RemoteTcpReader::connect(
            std::slice::from_ref(&addr),
            identity,
            &planes,
            1,
            rows,
            Some(bad_res),
            Arc::new(Stats::default()),
            None,
        )
        .err()
        .expect("corrupted boundary resident scale must fail startup sampling")
        .to_string();
        assert!(err_s.contains("startup sample mismatch"), "{err_s}");

        // 2. Deferred RowCache over remote reader materializes and hits cache on repeat gathers.
        let cli_planes = Planes {
            weights: Plane::single(usize::MAX, 0, rows * w_bytes, w_bytes),
            scales: Some(Plane::single(usize::MAX, 0, rows * s_bytes, s_bytes)),
        };
        let stats = Arc::new(Stats::default());
        let discovered = discover_remote_catalogs(std::slice::from_ref(&addr), Duration::from_secs(5), None).unwrap();
        let deferred = Reader::from_remote_scoped(
            &discovered,
            identity,
            &[],
            &cli_planes,
            RowCacheInit::Deferred,
            16,
            stats.clone(),
            1,
            false,
            ThpAdvice::Default,
            1,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(stats.cache_bytes.load(Ordering::Relaxed), 0);
        let mut cached = deferred.into_cached(&cli_planes, 1 << 20, 16).unwrap();
        assert!(stats.cache_bytes.load(Ordering::Relaxed) > 0);
        let mut out = vec![0u8; 4 * (w_bytes + s_bytes)];
        cached.gather(&cli_planes, &[0, 1, 2, 3], &mut out).unwrap();
        let misses_after_first = stats.misses.load(Ordering::Relaxed);
        assert_eq!(misses_after_first, 4);
        cached.gather(&cli_planes, &[0, 1, 2, 3], &mut out).unwrap();
        assert_eq!(stats.hits.load(Ordering::Relaxed), 4);
        assert_eq!(stats.misses.load(Ordering::Relaxed), misses_after_first);

        // 3. Disconnect mid-session poisons reader and fails closed.
        let mut reader = RemoteTcpReader::connect(
            std::slice::from_ref(&addr),
            identity,
            &planes,
            1,
            rows,
            None,
            Arc::new(Stats::default()),
            None,
        )
        .unwrap();
        reader.set_io_timeout(Duration::from_millis(300));
        stop.store(true, Ordering::Release);
        srv_handle.join().unwrap().unwrap();
        let mut out2 = vec![0u8; 2 * (w_bytes + s_bytes)];
        assert!(reader.gather(&planes, &[0, 1], &mut out2).is_err());
        assert!(reader.is_poisoned());
        assert!(reader.gather(&planes, &[0, 1], &mut out2).is_err());
    }

    #[test]
    fn r5_frame_local_buffers_enforce_exact_live_capacity_under_64_to_65_growth() {
        let rows = 128usize;
        let w_bytes = 128usize;
        let w_raw: Vec<u8> = (0..rows * w_bytes).map(|i| ((i * 13 + 5) & 0xff) as u8).collect();
        let planes = Planes {
            weights: Plane::single(usize::MAX, 0, w_raw.len(), w_bytes),
            scales: None,
        };
        let lid = compute_logical_table_id("owner/r5-cap", 0, rows as u64, 0, 1.0, 0, &[], &[], &[], &[]);
        let digest = compute_slice_payload_digest(
            0,
            rows as u64,
            &[SignedSliceRange {
                payload_id: [0x91; 32],
                offset: 0,
                nbytes: w_raw.len() as u64,
            }],
            &[],
        );
        let mut unsealed =
            crate::engram::UnsealedResident::allocate_private(&planes.weights, ThpAdvice::Default, None)
                .unwrap();
        unsealed.bytes_mut().copy_from_slice(&w_raw);
        let resident_w = Arc::new(unsealed.seal().unwrap());
        let slice = ServedSlice::new(0, rows as u64, w_bytes, 0, resident_w, None, digest).unwrap();
        let table = ServedTable::new(lid, rows as u64, w_bytes, 0, vec![slice]).unwrap();
        let mut map = HashMap::new();
        map.insert(lid, table);
        // 65 rows: frame_bytes = 15 + 65*128 = 8335, local_ids = 65*8 = 520, working = 8855 <= 14000.
        // Geometric Vec doubling on 64 -> 65 would jump resp_buf capacity to 16414 (> 14000 cap).
        let cap = 14_000usize;
        let server = RemoteEngramServer::new(map).with_test_limits(Duration::from_secs(5), cap);
        let peak_budget = server.peak_budget_counter();
        let peak_live = server.peak_live_cap_counter();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let srv = thread::spawn(move || server.serve(listener, 4, &stop_bg));

        let identity = RemoteTableIdentity {
            logical_table_id: lid,
            first_row: 0,
            stored_rows: rows as u64,
            total_rows: rows as u64,
            payload_digest: digest,
        };
        let mut reader = RemoteTcpReader::connect(
            std::slice::from_ref(&addr),
            identity,
            &planes,
            1,
            rows,
            None,
            Arc::new(Stats::default()),
            None,
        )
        .unwrap();
        let ids64: Vec<i64> = (0..64).collect();
        let mut out64 = vec![0u8; 64 * w_bytes];
        reader.gather(&planes, &ids64, &mut out64).unwrap();
        let ids65: Vec<i64> = (0..65).collect();
        let mut out65 = vec![0u8; 65 * w_bytes];
        reader.gather(&planes, &ids65, &mut out65).unwrap();
        assert_eq!(out65, w_raw[..65 * w_bytes]);

        drop(reader);
        stop.store(true, Ordering::Release);
        srv.join().unwrap().unwrap();
        let observed_live = peak_live.load(Ordering::Relaxed);
        let observed_budget = peak_budget.load(Ordering::Relaxed);
        assert!(observed_live > 0 && observed_live <= cap, "live cap {observed_live} exceeded cap {cap}");
        assert!(observed_budget > 0 && observed_budget <= cap, "budget {observed_budget} exceeded cap {cap}");
    }

    #[cfg(unix)]
    #[test]
    fn f2_pre_connect_full_accept_queue_cancels_promptly() {
        use std::os::fd::AsRawFd as _;
        // Force backlog=0 on the non-accepting listener so the second connection deterministically
        // stalls in the TCP handshake queue, then cancel at 40 ms and require prompt cancellation.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        // SAFETY: Reduces listen backlog on the open listener owned by `listener`.
        assert_eq!(unsafe { libc::listen(listener.as_raw_fd(), 0) }, 0);
        let _first = connect_stream(&addr.to_string(), Duration::from_millis(800), None).unwrap();

        let probe_stop = Arc::new(AtomicBool::new(false));
        let probe_stop_bg = probe_stop.clone();
        let stopper = thread::spawn(move || {
            thread::sleep(Duration::from_millis(40));
            probe_stop_bg.store(true, Ordering::Release);
        });
        let t0 = Instant::now();
        let err = connect_stream(&addr.to_string(), Duration::from_millis(800), Some(&probe_stop))
            .err()
            .expect("second connection behind backlog=0 listener must stall until cancelled")
            .to_string();
        let elapsed = t0.elapsed();
        stopper.join().unwrap();
        assert!(err.contains("cancelled"), "expected cancellation, got: {err}");
        assert!(
            elapsed < Duration::from_millis(400),
            "cancelled pre-connect took {elapsed:?} (expected < 400ms)"
        );

        // Also verify already-cancelled stop fails immediately before resolution/connect.
        let stopped = AtomicBool::new(true);
        let t1 = Instant::now();
        let err = connect_stream("127.0.0.1:1", Duration::from_secs(5), Some(&stopped))
            .err()
            .expect("pre-cancelled connect must fail")
            .to_string();
        assert!(err.contains("cancelled"), "{err}");
        assert!(t1.elapsed() < Duration::from_millis(100));
    }

    #[test]
    fn f9_overlapping_handshakes_above_64_do_not_drop_valid_lanes() {
        let rows = 16usize;
        let w_bytes = 64usize;
        let w_raw: Vec<u8> = (0..rows * w_bytes).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
        let planes = Planes {
            weights: Plane::single(usize::MAX, 0, w_raw.len(), w_bytes),
            scales: None,
        };
        let lid = compute_logical_table_id("owner/f9", 0, rows as u64, 0, 1.0, 0, &[], &[], &[], &[]);
        let digest = compute_slice_payload_digest(
            0,
            rows as u64,
            &[SignedSliceRange {
                payload_id: [0x92; 32],
                offset: 0,
                nbytes: w_raw.len() as u64,
            }],
            &[],
        );
        let mut unsealed =
            crate::engram::UnsealedResident::allocate_private(&planes.weights, ThpAdvice::Default, None)
                .unwrap();
        unsealed.bytes_mut().copy_from_slice(&w_raw);
        let slice = ServedSlice::new(
            0,
            rows as u64,
            w_bytes,
            0,
            Arc::new(unsealed.seal().unwrap()),
            None,
            digest,
        )
        .unwrap();
        let table = ServedTable::new(lid, rows as u64, w_bytes, 0, vec![slice]).unwrap();
        let mut map = HashMap::new();
        map.insert(lid, table);
        let server = RemoteEngramServer::new(map);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        // Allow 80 simultaneous valid lanes (> MAX_DISCOVERY_CONNS=64).
        let srv = thread::spawn(move || server.serve(listener, 80, &stop_bg));

        let barrier = Arc::new(std::sync::Barrier::new(80));
        let identity = RemoteTableIdentity {
            logical_table_id: lid,
            first_row: 0,
            stored_rows: rows as u64,
            total_rows: rows as u64,
            payload_digest: digest,
        };
        let discovered = discover_remote_catalogs(std::slice::from_ref(&addr), Duration::from_secs(5), None).unwrap();
        let handles: Vec<_> = (0..80)
            .map(|_| {
                let b = barrier.clone();
                let disc = discovered.clone();
                let p = planes.clone();
                thread::spawn(move || {
                    b.wait();
                    let mut reader = RemoteTcpReader::connect_discovered(
                        &disc,
                        identity,
                        &p,
                        1,
                        rows,
                        None,
                        Arc::new(Stats::default()),
                        Duration::from_secs(5),
                        None,
                    )?;
                    let mut out = vec![0u8; w_bytes];
                    reader.gather(&p, &[0], &mut out)?;
                    Ok::<_, crate::Error>(out)
                })
            })
            .collect();
        for h in handles {
            let out = h.join().unwrap().unwrap();
            assert_eq!(out, w_raw[..w_bytes]);
        }

        stop.store(true, Ordering::Release);
        srv.join().unwrap().unwrap();
    }

    #[test]
    fn b2_socket_budget_clamps_under_low_fd_and_transient_accept_keeps_existing_reader_alive() {
        let dir = TempDir::new("b2_fd_sat");
        let (files, planes, w_raw, _) = build_fixture_plane(&dir, "b2", 16, 128, 0, 5);
        let lid = test_logical_id("b2-fd", 0, 16);
        let digest = test_slice_digest(0, 16, &w_raw, None);
        let slice = make_slice(&files, &planes, 0, 16, digest);
        drop(files);
        let table = ServedTable::new(lid, 16, 128, 0, vec![slice]).unwrap();
        let (addr, stop, srv) = start_server(RemoteEngramServer::new(HashMap::from([(lid, table)])), 256);

        let servers = discover_remote_catalogs(std::slice::from_ref(&addr), Duration::from_secs(2), None).unwrap();
        let advertised = servers[0].max_connections as usize;
        if let Some((sustainable, _, limit)) = sustainable_socket_budget(true)
            && limit <= 64
        {
            assert!(
                advertised < 256 && advertised <= sustainable + 2,
                "under tight RLIMIT_NOFILE={limit}, advertised {advertised} must be bounded by sustainable budget (~{sustainable})"
            );
        }
        let identity = RemoteTableIdentity {
            logical_table_id: lid,
            first_row: 0,
            stored_rows: 16,
            total_rows: 16,
            payload_digest: digest,
        };
        // Open one healthy reader and confirm it serves.
        let mut healthy = RemoteTcpReader::connect_discovered(
            &servers,
            identity,
            &planes,
            1,
            16,
            None,
            Arc::new(Stats::default()),
            Duration::from_secs(2),
            None,
        )
        .unwrap();
        let mut out = vec![0u8; 128];
        healthy.gather(&planes, &[1], &mut out).unwrap();
        assert_eq!(out, w_raw[128..256]);

        // Saturate additional connections up to and past the advertised limit; excess lanes must
        // fail cleanly while the existing healthy reader continues serving without interruption.
        let mut extra = Vec::new();
        let attempts = advertised.min(24) + 4;
        for _ in 0..attempts {
            match RemoteTcpReader::connect_discovered(
                &servers,
                identity,
                &planes,
                1,
                16,
                None,
                Arc::new(Stats::default()),
                Duration::from_secs(1),
                None,
            ) {
                Ok(r) => extra.push(r),
                Err(_) => break,
            }
        }
        // Existing reader must still complete gathers cleanly even after saturation.
        out.fill(0);
        healthy.gather(&planes, &[2], &mut out).unwrap();
        assert_eq!(out, w_raw[256..384]);

        drop(extra);
        drop(healthy);
        stop.store(true, Ordering::Release);
        srv.join().unwrap().unwrap();
    }

    #[test]
    fn sf2_sibling_failure_cancels_stalled_table_promptly_and_returns_causal_error() {
        let stall = TcpListener::bind("127.0.0.1:0").unwrap();
        let reject = TcpListener::bind("127.0.0.1:0").unwrap();
        let sa = stall.local_addr().unwrap().to_string();
        let ra = reject.local_addr().unwrap().to_string();
        let begin = Instant::now();
        let (tx, rx) = mpsc::channel();
        let sleeper = thread::spawn(move || {
            let (mut s, _) = stall.accept().unwrap();
            let mut bytes = [0u8; HELLO_LEN];
            s.read_exact(&mut bytes).unwrap();
            tx.send(()).unwrap();
            let mut x = [0u8; 1];
            let _ = s.read(&mut x);
        });
        let immediate = thread::spawn(move || {
            let (mut s, _) = reject.accept().unwrap();
            let mut bytes = [0u8; HELLO_LEN];
            s.read_exact(&mut bytes).unwrap();
            rx.recv().unwrap();
            configure_nonblocking_stream(&s).unwrap();
            let stop = AtomicBool::new(false);
            send_hello_ack(
                &mut s,
                3,
                "fixture rejection",
                Instant::now() + Duration::from_secs(2),
                &stop,
                &stop,
            )
            .unwrap();
        });
        let cancel = AtomicBool::new(false);
        let flag = &cancel;
        let work: Vec<(usize, Box<dyn FnOnce() -> Result<()> + Send + '_>)> = [sa, ra]
            .into_iter()
            .enumerate()
            .map(|(i, addr)| {
                let f: Box<dyn FnOnce() -> Result<()> + Send + '_> = Box::new(move || {
                    TcpLane::connect(
                        &addr,
                        [7; 32],
                        0,
                        8,
                        8,
                        64,
                        0,
                        [12; 32],
                        false,
                        128,
                        Duration::from_millis(800),
                        Some(flag),
                    )
                    .map(|_| ())
                });
                (i, f)
            })
            .collect();
        let err = super::super::run_scoped_indexed("sf2-test", "loader", Some(flag), work)
            .err()
            .expect("sibling HELLO rejection must fail")
            .to_string();
        let elapsed = begin.elapsed();
        immediate.join().unwrap();
        sleeper.join().unwrap();
        assert!(
            cancel.load(Ordering::Acquire),
            "failing sibling must signal cancellation flag immediately"
        );
        assert!(
            err.contains("fixture rejection"),
            "must return causal sibling error instead of stalled timeout, got: {err}"
        );
        assert!(
            elapsed < Duration::from_millis(400),
            "stalled sibling must abort promptly after causal failure, took {elapsed:?}"
        );
    }

    #[test]
    fn sf7_small_row_gather_chunks_at_max_batch_rows_boundary() {
        let dir = TempDir::new("sf7_small_row");
        let (files, p, w, _) = build_fixture_plane(&dir, "r", 16, 2, 0, 7);
        let lid = test_logical_id("small", 0, 16);
        let d = test_slice_digest(0, 16, &w, None);
        let slice = make_slice(&files, &p, 0, 16, d);
        let table = ServedTable::new(lid, 16, 2, 0, vec![slice]).unwrap();
        let (addr, stop, h) = start_server(RemoteEngramServer::new(HashMap::from([(lid, table)])), 4);
        let id = RemoteTableIdentity {
            logical_table_id: lid,
            first_row: 0,
            stored_rows: 16,
            total_rows: 16,
            payload_digest: d,
        };
        let n = MAX_BATCH_ROWS as usize;
        for workers in [1usize, 2] {
            let mut r = RemoteTcpReader::connect(
                std::slice::from_ref(&addr),
                id,
                &p,
                workers,
                n + 1,
                None,
                Arc::new(Stats::default()),
                None,
            )
            .unwrap();
            assert!(
                r.chunk_rows <= n,
                "chunk_rows ({}) must not exceed MAX_BATCH_ROWS ({n})",
                r.chunk_rows
            );
            for rows in [n, n + 1, 1] {
                let ids = vec![1i64; rows];
                let mut out = vec![0u8; rows * 2];
                r.gather(&p, &ids, &mut out).unwrap();
                assert!(out.chunks_exact(2).all(|v| v == &w[2..4]));
            }
        }
        stop.store(true, Ordering::Release);
        h.join().unwrap().unwrap();
    }

    #[test]
    fn s3_healthy_idle_reader_survives_timeouts_and_dead_peers_reclaim_permits() {
        let dir = TempDir::new("s3_keepalive_liveness");
        let (files, p, w, _) = build_fixture_plane(&dir, "s3", 16, 64, 0, 11);
        let lid = test_logical_id("s3-keepalive", 0, 16);
        let d = test_slice_digest(0, 16, &w, None);
        let slice = make_slice(&files, &p, 0, 16, d);
        let table = ServedTable::new(lid, 16, 64, 0, vec![slice]).unwrap();
        let server = RemoteEngramServer::new(HashMap::from([(lid, table)]))
            .with_test_limits(Duration::from_millis(120), MAX_AGGREGATE_RESPONSE_BYTES)
            .with_test_keepalive(Duration::from_secs(1), Duration::from_secs(1), 2);
        let (addr, stop, h) = start_server(server, 1);
        let id = RemoteTableIdentity {
            logical_table_id: lid,
            first_row: 0,
            stored_rows: 16,
            total_rows: 16,
            payload_digest: d,
        };

        // 1. Healthy idle reader survives multiple io_timeout intervals AND past the 1s OS TCP
        //    keepalive idle period without sending application frames while holding the sole permit.
        let mut r1 = RemoteTcpReader::connect(
            std::slice::from_ref(&addr),
            id,
            &p,
            1,
            8,
            None,
            Arc::new(Stats::default()),
            None,
        )
        .unwrap();
        let mut out = vec![0u8; 64];
        r1.gather(&p, &[0], &mut out).unwrap();
        assert_eq!(out, w[0..64]);

        thread::sleep(Duration::from_millis(380));
        let err_busy = RemoteTcpReader::connect(
            std::slice::from_ref(&addr),
            id,
            &p,
            1,
            8,
            None,
            Arc::new(Stats::default()),
            None,
        )
        .err()
        .expect("sole data permit must still be held by healthy idle reader")
        .to_string();
        assert!(err_busy.contains("status 2"), "expected status 2 busy, got: {err_busy}");

        thread::sleep(Duration::from_millis(850));
        out.fill(0);
        r1.gather(&p, &[1], &mut out).unwrap();
        assert_eq!(out, w[64..128]);

        // 2. Clean peer drop reclaims the permit promptly.
        drop(r1);
        let mut r2 = None;
        for _ in 0..40 {
            if let Ok(reader) = RemoteTcpReader::connect(
                std::slice::from_ref(&addr),
                id,
                &p,
                1,
                8,
                None,
                Arc::new(Stats::default()),
                None,
            ) {
                r2 = Some(reader);
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        let mut r2 = r2.expect("permit must be reclaimed after clean disconnect");
        out.fill(0);
        r2.gather(&p, &[2], &mut out).unwrap();
        assert_eq!(out, w[128..192]);
        drop(r2);

        // 2b. Abrupt peer reset (TCP RST via SO_LINGER=0 on Unix) also reclaims the permit.
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd as _;
            let mut reset_lane = None;
            for _ in 0..40 {
                if let Ok(lane) = TcpLane::connect(
                    &addr,
                    lid,
                    0,
                    16,
                    16,
                    64,
                    0,
                    d,
                    false,
                    128,
                    Duration::from_secs(1),
                    None,
                ) {
                    reset_lane = Some(lane);
                    break;
                }
                thread::sleep(Duration::from_millis(20));
            }
            let reset_lane = reset_lane.expect("reset peer should acquire freed permit");
            let linger = libc::linger {
                l_onoff: 1,
                l_linger: 0,
            };
            // SAFETY: Sets SO_LINGER with zero timeout on open socket owned by `reset_lane`.
            assert_eq!(
                unsafe {
                    libc::setsockopt(
                        reset_lane.stream.as_raw_fd(),
                        libc::SOL_SOCKET,
                        libc::SO_LINGER,
                        (&linger as *const libc::linger).cast(),
                        std::mem::size_of::<libc::linger>() as libc::socklen_t,
                    )
                },
                0
            );
            drop(reset_lane);
        }

        // 3. Unresponsive peer stalling mid-frame past io_timeout releases the permit cleanly.
        let mut stalled = None;
        for _ in 0..40 {
            if let Ok(lane) = TcpLane::connect(
                &addr,
                lid,
                0,
                16,
                16,
                64,
                0,
                d,
                false,
                128,
                Duration::from_secs(1),
                None,
            ) {
                stalled = Some(lane);
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        let mut stalled = stalled.expect("stalled peer should acquire freed permit");
        stalled.stream.write_all(&MAGIC[..2]).unwrap();
        // Keep `stalled` open without finishing the frame; server must time out the half-frame
        // and reclaim the permit without waiting for the client to drop.
        let mut r3 = None;
        for _ in 0..40 {
            if let Ok(reader) = RemoteTcpReader::connect(
                std::slice::from_ref(&addr),
                id,
                &p,
                1,
                8,
                None,
                Arc::new(Stats::default()),
                None,
            ) {
                r3 = Some(reader);
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        let mut r3 = r3.expect("permit must be reclaimed after unresponsive stalled peer");
        out.fill(0);
        r3.gather(&p, &[3], &mut out).unwrap();
        assert_eq!(out, w[192..256]);
        drop(stalled);
        drop(r3);

        stop.store(true, Ordering::Release);
        h.join().unwrap().unwrap();
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "spawned by s5_isolated_server_recovers_from_transient_emfile_accept_errors"]
    fn s5_isolated_server_emfile_child() {
        use std::io::{BufRead, BufReader, Write as _};
        let rows = 16usize;
        let w_bytes = 128usize;
        let w_raw: Vec<u8> = (0..rows * w_bytes)
            .map(|i| ((i.wrapping_mul(13).wrapping_add(5)) & 0xff) as u8)
            .collect();
        let planes = Planes {
            weights: Plane::single(usize::MAX, 0, w_raw.len(), w_bytes),
            scales: None,
        };
        let lid = test_logical_id("s5-emfile", 0, rows as u64);
        let digest = test_slice_digest(0, rows as u64, &w_raw, None);
        let mut unsealed =
            crate::engram::UnsealedResident::allocate_private(&planes.weights, ThpAdvice::Default, None)
                .unwrap();
        unsealed.bytes_mut().copy_from_slice(&w_raw);
        let slice = ServedSlice::new(
            0,
            rows as u64,
            w_bytes,
            0,
            Arc::new(unsealed.seal().unwrap()),
            None,
            digest,
        )
        .unwrap();
        let table = ServedTable::new(lid, rows as u64, w_bytes, 0, vec![slice]).unwrap();
        let server = RemoteEngramServer::new(HashMap::from([(lid, table)]));
        let transient_errnos = server.transient_accept_errno_tracker();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let srv = thread::spawn(move || server.serve(listener, 256, &stop_bg));

        println!("\nADDR {addr}");
        std::io::stdout().flush().unwrap();

        let stdin = std::io::stdin();
        let mut held_fds: Vec<File> = Vec::new();
        for line in BufReader::new(stdin.lock()).lines() {
            let cmd = line.unwrap();
            match cmd.trim() {
                "SATURATE" => {
                    while let Ok(f) = File::open("/dev/null") {
                        held_fds.push(f);
                        if held_fds.len() >= 128 {
                            break;
                        }
                    }
                    println!("\nSATURATED {}", held_fds.len());
                    std::io::stdout().flush().unwrap();
                }
                "WAIT_EMFILE" => {
                    let (lock, cv) = &*transient_errnos;
                    let deadline = Instant::now() + Duration::from_secs(2);
                    let mut list = lock.lock().unwrap_or_else(|p| p.into_inner());
                    while !list.contains(&libc::EMFILE) {
                        let rem = deadline.saturating_duration_since(Instant::now());
                        if rem.is_zero() {
                            break;
                        }
                        list = cv.wait_timeout(list, rem).unwrap_or_else(|p| p.into_inner()).0;
                    }
                    let emfile_count = list.iter().filter(|&&c| c == libc::EMFILE).count();
                    println!("\nEMFILE_OBSERVED {emfile_count}");
                    std::io::stdout().flush().unwrap();
                }
                "RELEASE" => {
                    held_fds.clear();
                    let (lock, _) = &*transient_errnos;
                    let emfile_count = lock
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .iter()
                        .filter(|&&c| c == libc::EMFILE)
                        .count();
                    println!("\nRELEASED {emfile_count}");
                    std::io::stdout().flush().unwrap();
                }
                "STOP" => break,
                _ => {}
            }
        }
        stop.store(true, Ordering::Release);
        srv.join().unwrap().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn s5_isolated_server_recovers_from_transient_emfile_accept_errors() {
        use std::{
            io::{BufRead, BufReader, Write as _},
            os::unix::process::CommandExt as _,
            process::{Command, Stdio},
        };
        let exe = std::env::current_exe().unwrap();
        let mut cmd = Command::new(exe);
        cmd.args([
            "--exact",
            "engram::remote::tests::s5_isolated_server_emfile_child",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
        // SAFETY: `setrlimit` is async-signal-safe and applies strictly to the child server
        // process so parallel tests in the parent process are unaffected.
        unsafe {
            cmd.pre_exec(|| {
                let mut cur = libc::rlimit {
                    rlim_cur: 0,
                    rlim_max: 0,
                };
                if libc::getrlimit(libc::RLIMIT_NOFILE, &mut cur) != 0 {
                    return Err(io::Error::last_os_error());
                }
                let target = (32 as libc::rlim_t).min(cur.rlim_max);
                let lim = libc::rlimit {
                    rlim_cur: target,
                    rlim_max: target,
                };
                if libc::setrlimit(libc::RLIMIT_NOFILE, &lim) != 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let mut child = cmd.spawn().unwrap();
        let mut child_in = child.stdin.take().unwrap();
        let mut child_out = BufReader::new(child.stdout.take().unwrap());

        let mut addr = String::new();
        let mut line = String::new();
        while child_out.read_line(&mut line).unwrap() > 0 {
            if let Some(rest) = line.trim().strip_prefix("ADDR ") {
                addr = rest.to_string();
                break;
            }
            line.clear();
        }
        assert!(!addr.is_empty(), "isolated server child did not report listen address");

        let rows = 16usize;
        let w_bytes = 128usize;
        let w_raw: Vec<u8> = (0..rows * w_bytes)
            .map(|i| ((i.wrapping_mul(13).wrapping_add(5)) & 0xff) as u8)
            .collect();
        let planes = Planes {
            weights: Plane::single(usize::MAX, 0, w_raw.len(), w_bytes),
            scales: None,
        };
        let lid = test_logical_id("s5-emfile", 0, rows as u64);
        let digest = test_slice_digest(0, rows as u64, &w_raw, None);
        let id = RemoteTableIdentity {
            logical_table_id: lid,
            first_row: 0,
            stored_rows: rows as u64,
            total_rows: rows as u64,
            payload_digest: digest,
        };

        let servers =
            discover_remote_catalogs(std::slice::from_ref(&addr), Duration::from_secs(2), None)
                .unwrap();
        assert!(
            (servers[0].max_connections as usize) < 256,
            "isolated 32-FD server must clamp advertised max_connections below 256, got {}",
            servers[0].max_connections
        );
        let mut healthy = RemoteTcpReader::connect_discovered(
            &servers,
            id,
            &planes,
            1,
            16,
            None,
            Arc::new(Stats::default()),
            Duration::from_secs(2),
            None,
        )
        .unwrap();
        let mut out = vec![0u8; w_bytes];
        healthy.gather(&planes, &[1], &mut out).unwrap();
        assert_eq!(out, w_raw[w_bytes..2 * w_bytes]);

        // Exhaust the isolated server process's remaining FDs so incoming TCP connections trigger
        // real kernel `EMFILE` inside `listener.accept()`.
        writeln!(child_in, "SATURATE").unwrap();
        child_in.flush().unwrap();
        line.clear();
        while child_out.read_line(&mut line).unwrap() > 0 {
            if line.trim().starts_with("SATURATED ") {
                break;
            }
            line.clear();
        }

        // Queue a new connection while the server is out of FDs so `accept()` hits EMFILE, then
        // wait on the child's bounded Condvar acknowledgment for exact `libc::EMFILE`.
        let addr_clone = addr.clone();
        let probe = thread::spawn(move || {
            query_catalog_with_capacity(&addr_clone, Duration::from_secs(3), None)
        });
        writeln!(child_in, "WAIT_EMFILE").unwrap();
        child_in.flush().unwrap();
        let mut acked_emfile = 0usize;
        line.clear();
        while child_out.read_line(&mut line).unwrap() > 0 {
            if let Some(rest) = line.trim().strip_prefix("EMFILE_OBSERVED ") {
                acked_emfile = rest.parse().unwrap();
                break;
            }
            line.clear();
        }
        assert!(
            acked_emfile >= 1,
            "expected isolated server to observe exact libc::EMFILE before release, got {acked_emfile}"
        );

        // Existing healthy reader must continue serving exact bytes during accept() EMFILE errors.
        out.fill(0);
        healthy.gather(&planes, &[2], &mut out).unwrap();
        assert_eq!(out, w_raw[2 * w_bytes..3 * w_bytes]);

        // Release server FDs and confirm exact EMFILE count was recorded.
        writeln!(child_in, "RELEASE").unwrap();
        child_in.flush().unwrap();
        let mut observed_emfile = 0usize;
        line.clear();
        while child_out.read_line(&mut line).unwrap() > 0 {
            if let Some(rest) = line.trim().strip_prefix("RELEASED ") {
                observed_emfile = rest.parse().unwrap();
                break;
            }
            line.clear();
        }
        assert!(
            observed_emfile >= 1,
            "expected isolated server to hit transient EMFILE accept() branch at least once, got {observed_emfile}"
        );

        // Queued catalog discovery and a brand-new reader must both succeed after recovery.
        let recovered_cat = probe.join().unwrap().unwrap();
        assert_eq!(recovered_cat.entries.len(), 1);
        let mut fresh = RemoteTcpReader::connect_discovered(
            &servers,
            id,
            &planes,
            1,
            16,
            None,
            Arc::new(Stats::default()),
            Duration::from_secs(2),
            None,
        )
        .unwrap();
        out.fill(0);
        fresh.gather(&planes, &[3], &mut out).unwrap();
        assert_eq!(out, w_raw[3 * w_bytes..4 * w_bytes]);
        out.fill(0);
        healthy.gather(&planes, &[4], &mut out).unwrap();
        assert_eq!(out, w_raw[4 * w_bytes..5 * w_bytes]);

        drop(fresh);
        drop(healthy);
        writeln!(child_in, "STOP").unwrap();
        child_in.flush().unwrap();
        assert!(child.wait().unwrap().success());
    }

    #[cfg(feature = "runtime-core")]
    #[test]
    fn r6_b1_working_byte_contract_tight_vs_control_and_boundaries() {
        let dir = TempDir::new("r6_b1_paired");
        let rows = 16_384usize;
        let (files, planes, w_raw, s_raw) = build_fixture_plane(&dir, "fp8", rows, 256, 8, 7);
        let s_raw = s_raw.unwrap();
        let lid = test_logical_id("r6-b1-fp8", 0, rows as u64);
        let digest = test_slice_digest(0, rows as u64, &w_raw, Some(&s_raw));
        let resident = (planes.weights.private_resident_bytes().unwrap()
            + planes.scales.as_ref().unwrap().private_resident_bytes().unwrap()) as u64;
        let single_row_work = gather_working_bytes(1, 256 + 8).unwrap();
        assert_eq!(single_row_work, 287);

        let tight_base_free = resident + (2 << 20) + (4 << 20) + (1600 << 10);
        let control_free = tight_base_free + (1 << 20);

        for (label, free_bytes) in [("tight", tight_base_free), ("control", control_free)] {
            let budget = crate::runtime_core::plan_remote_server_memory_budget(
                resident,
                1,
                single_row_work,
                Some(4),
                None,
                4096,
                Ok(crate::runtime_core::MemorySnapshot {
                    free: free_bytes,
                    total: 1 << 30,
                }),
            )
            .unwrap_or_else(|e| panic!("{label} budget unexpectedly rejected: {e}"));
            let slice = make_slice(&files, &planes, 0, rows as u64, digest);
            let table = ServedTable::new(lid, rows as u64, 256, 8, vec![slice]).unwrap();
            let server = RemoteEngramServer::new(HashMap::from([(lid, table)]))
                .with_aggregate_response_cap(budget.working_response_allowance_bytes as usize)
                .with_budgeted_concurrency(
                    budget.effective_max_connections,
                    budget.effective_handshake_cap,
                );
            let (addr, stop, handle) = start_server(server, budget.effective_max_connections);
            let id = RemoteTableIdentity {
                logical_table_id: lid,
                first_row: 0,
                stored_rows: rows as u64,
                total_rows: rows as u64,
                payload_digest: digest,
            };

            let cat = query_catalog_with_capacity(&addr, Duration::from_secs(2), None).unwrap();
            assert_eq!(cat.max_frame_working_bytes, budget.working_response_allowance_bytes);

            for workers in [1usize, 4] {
                let mut reader = RemoteTcpReader::connect(
                    std::slice::from_ref(&addr),
                    id,
                    &planes,
                    workers,
                    rows,
                    None,
                    Arc::new(Stats::default()),
                    None,
                )
                .unwrap();
                assert!(
                    gather_working_bytes(reader.chunk_rows, 264).unwrap()
                        <= budget.working_response_allowance_bytes,
                    "{label} workers={workers}: chunk_rows={} exceeds server working cap {}",
                    reader.chunk_rows,
                    budget.working_response_allowance_bytes
                );
                let all_ids: Vec<i64> = (0..rows as i64).collect();
                let mut out = vec![0u8; rows * (256 + 8)];
                reader
                    .gather(&planes, &all_ids, &mut out)
                    .unwrap_or_else(|e| panic!("{label} workers={workers} full gather failed: {e}"));
                let (out_w, out_s) = out.split_at(rows * 256);
                assert_eq!(out_w, w_raw.as_slice());
                assert_eq!(out_s, s_raw.as_slice());
                assert!(!reader.is_poisoned(), "{label} workers={workers} must not poison");

                // Follow-up gather proves lane stays healthy and exact.
                let mut out0 = vec![0u8; 256 + 8];
                reader.gather(&planes, &[0], &mut out0).unwrap();
                assert_eq!(&out0[..256], &w_raw[..256]);
                assert_eq!(&out0[256..], &s_raw[..8]);
                assert!(!reader.is_poisoned());
            }

            // Resident-scales mode: startup sample fetches weights+scales and splits if needed.
            let res_scales = Resident::load(&files[1], planes.scales.as_ref().unwrap()).unwrap();
            let mut res_reader = RemoteTcpReader::connect(
                std::slice::from_ref(&addr),
                id,
                &planes,
                1,
                rows,
                Some(res_scales),
                Arc::new(Stats::default()),
                None,
            )
            .unwrap();
            let mut row_out = vec![0u8; 256 + 8];
            res_reader.gather(&planes, &[17], &mut row_out).unwrap();
            assert_eq!(&row_out[..256], &w_raw[17 * 256..18 * 256]);
            assert_eq!(&row_out[256..], &s_raw[17 * 8..18 * 8]);
            assert!(!res_reader.is_poisoned());

            // Permit & memory reuse after disconnect: disconnecting frees lanes for fresh readers.
            drop(res_reader);
            let mut reused = RemoteTcpReader::connect(
                std::slice::from_ref(&addr),
                id,
                &planes,
                4,
                rows,
                None,
                Arc::new(Stats::default()),
                None,
            )
            .unwrap();
            reused.gather(&planes, &[3], &mut row_out).unwrap();
            assert_eq!(&row_out[..256], &w_raw[3 * 256..4 * 256]);
            assert_eq!(&row_out[256..], &s_raw[3 * 8..4 * 8]);
            assert!(!reused.is_poisoned());

            stop.store(true, Ordering::Release);
            handle.join().unwrap().unwrap();
        }

        // Exact boundary tests: 1 row fits (cap == gather_working_bytes(1, 264)), 1 byte less rejects.
        let exact_1_row_cap = gather_working_bytes(1, 264).unwrap();
        assert_eq!(max_gather_rows_for_working_budget(264, exact_1_row_cap), 1);
        assert_eq!(max_gather_rows_for_working_budget(264, exact_1_row_cap - 1), 0);
        let slice_1 = make_slice(&files, &planes, 0, rows as u64, digest);
        let table_1 = ServedTable::new(lid, rows as u64, 256, 8, vec![slice_1]).unwrap();
        let srv_1 = RemoteEngramServer::new(HashMap::from([(lid, table_1)]))
            .with_aggregate_response_cap(exact_1_row_cap as usize);
        let (addr_1, stop_1, h_1) = start_server(srv_1, 4);
        let id_1 = RemoteTableIdentity {
            logical_table_id: lid,
            first_row: 0,
            stored_rows: rows as u64,
            total_rows: rows as u64,
            payload_digest: digest,
        };
        let res_scales_1 = Resident::load(&files[1], planes.scales.as_ref().unwrap()).unwrap();
        let mut r_1 = RemoteTcpReader::connect(
            std::slice::from_ref(&addr_1),
            id_1,
            &planes,
            1,
            32,
            Some(res_scales_1),
            Arc::new(Stats::default()),
            None,
        )
        .unwrap();
        assert_eq!(r_1.chunk_rows, 1);
        let mut out_1 = vec![0u8; 3 * (256 + 8)];
        r_1.gather(&planes, &[0, 5, 10], &mut out_1).unwrap();
        let (w_1, s_1) = out_1.split_at(3 * 256);
        assert_eq!(&w_1[..256], &w_raw[..256]);
        assert_eq!(&s_1[..8], &s_raw[..8]);
        assert!(!r_1.is_poisoned());
        stop_1.store(true, Ordering::Release);
        h_1.join().unwrap().unwrap();

        let slice_0 = make_slice(&files, &planes, 0, rows as u64, digest);
        let table_0 = ServedTable::new(lid, rows as u64, 256, 8, vec![slice_0]).unwrap();
        let srv_0 = RemoteEngramServer::new(HashMap::from([(lid, table_0)]))
            .with_aggregate_response_cap((exact_1_row_cap - 1) as usize);
        let (addr_0, stop_0, h_0) = start_server(srv_0, 4);
        let err_0 = RemoteTcpReader::connect(
            std::slice::from_ref(&addr_0),
            id_1,
            &planes,
            1,
            32,
            None,
            Arc::new(Stats::default()),
            None,
        )
        .err()
        .expect("server cap below 1 row must be rejected at connect")
        .to_string();
        assert!(err_0.contains("cannot fit one"), "{err_0}");
        stop_0.store(true, Ordering::Release);
        h_0.join().unwrap().unwrap();

        // Small 2-byte rows dominated by 16-byte ID+index overhead under tight 64 KiB cap.
        let (files_s, planes_s, w_s, _) = build_fixture_plane(&dir, "small2", 16, 2, 0, 13);
        let lid_s = test_logical_id("r6-b1-small2", 0, 16);
        let dig_s = test_slice_digest(0, 16, &w_s, None);
        let slice_s = make_slice(&files_s, &planes_s, 0, 16, dig_s);
        let table_s = ServedTable::new(lid_s, 16, 2, 0, vec![slice_s]).unwrap();
        let tight_id_cap = 64 << 10;
        let srv_s = RemoteEngramServer::new(HashMap::from([(lid_s, table_s)]))
            .with_aggregate_response_cap(tight_id_cap);
        let (addr_s, stop_s, h_s) = start_server(srv_s, 4);
        let id_s = RemoteTableIdentity {
            logical_table_id: lid_s,
            first_row: 0,
            stored_rows: 16,
            total_rows: 16,
            payload_digest: dig_s,
        };
        let mut r_s = RemoteTcpReader::connect(
            std::slice::from_ref(&addr_s),
            id_s,
            &planes_s,
            2,
            20_000,
            None,
            Arc::new(Stats::default()),
            None,
        )
        .unwrap();
        assert_eq!(r_s.chunk_rows, tight_id_cap / 16);
        let ids_s = vec![3i64; 10_000];
        let mut out_s = vec![0u8; 20_000];
        r_s.gather(&planes_s, &ids_s, &mut out_s).unwrap();
        assert!(out_s.chunks_exact(2).all(|c| c == &w_s[6..8]));
        assert!(!r_s.is_poisoned());
        r_s.gather(&planes_s, &[0], &mut out_s[..2]).unwrap();
        assert_eq!(&out_s[..2], &w_s[..2]);
        assert!(!r_s.is_poisoned());
        stop_s.store(true, Ordering::Release);
        h_s.join().unwrap().unwrap();
    }

    #[test]
    fn r6_s2_catalog_discovery_enforces_single_shared_deadline() {
        // Two-stage delayed discovery: stage 1 (resolve/connect) sleeps 75 ms and stage 2
        // (server CATALOG_RESP) sleeps 75 ms. Each stage fits alone inside 120 ms, but their
        // 150 ms sum exceeds a single 120 ms shared deadline and MUST time out during stage 2
        // (if the deadline were reset after connect, stage 2 would spuriously succeed).
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let done = Arc::new(AtomicBool::new(false));
        let done_bg = Arc::clone(&done);
        let catalog_frame = encode_catalog_response(&[], 8, 64 << 10);
        let server = thread::spawn(move || {
            let _ = listener.set_nonblocking(true);
            while !done_bg.load(Ordering::Acquire) {
                if let Ok((mut s, _)) = listener.accept() {
                    let frame = Arc::clone(&catalog_frame);
                    thread::spawn(move || {
                        let _ = s.set_read_timeout(Some(Duration::from_secs(1)));
                        let mut req = [0u8; CATALOG_REQ_LEN];
                        if s.read_exact(&mut req).is_ok() {
                            thread::sleep(Duration::from_millis(75));
                            let _ = s.write_all(&frame);
                        }
                    });
                } else {
                    thread::sleep(Duration::from_millis(2));
                }
            }
        });

        let delayed_connect = |a: &str, dl: Instant, st: Option<&AtomicBool>| {
            thread::sleep(Duration::from_millis(75));
            connect_stream_with_peer_deadline(a, dl, st)
        };

        // Tight 120 ms shared budget: stage 1 (75 ms) succeeds, stage 2 (75 ms) exceeds remaining
        // 45 ms and MUST fail with a timeout error.
        let err = query_catalog_with_peer_via(&addr, Duration::from_millis(120), None, delayed_connect)
            .err()
            .expect("75ms connect + 75ms CATALOG must exceed 120ms shared deadline")
            .to_string();
        assert!(
            err.contains("deadline exceeded") || err.contains("timed out") || err.contains("timeout"),
            "expected second-stage timeout error, got: {err}"
        );

        // Generous 350 ms control: the exact same two-stage delayed path succeeds cleanly.
        let (_peer, resp) =
            query_catalog_with_peer_via(&addr, Duration::from_millis(350), None, delayed_connect)
                .expect("75ms connect + 75ms CATALOG must fit within 350ms shared deadline");
        assert_eq!(resp.max_connections, 8);
        assert_eq!(resp.max_frame_working_bytes, 64 << 10);

        done.store(true, Ordering::Release);
        server.join().unwrap();
    }

    #[test]
    fn r6_s2_delayed_dns_resolution_above_32_cap_bounds_in_flight_and_honors_expiry() {
        static TEST_DNS_SLOTS: crate::os::BoundedSlots = crate::os::BoundedSlots::new(32);
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let release = Arc::new(AtomicBool::new(false));

        let mut handles = Vec::new();
        for i in 0..48usize {
            let active = Arc::clone(&active);
            let peak = Arc::clone(&peak);
            let release = Arc::clone(&release);
            // First 32 saturate slots with a delayed resolver; extra 16 have a short 60 ms deadline
            // and must fail TimedOut without exceeding 32 live resolver threads.
            let dl = if i < 32 {
                Instant::now() + Duration::from_secs(2)
            } else {
                Instant::now() + Duration::from_millis(60)
            };
            handles.push(thread::spawn(move || {
                resolve_addrs_with_slots("delayed.local:29700", dl, None, &TEST_DNS_SLOTS, move |_| {
                    let cur = active.fetch_add(1, Ordering::AcqRel) + 1;
                    peak.fetch_max(cur, Ordering::AcqRel);
                    while !release.load(Ordering::Acquire) {
                        thread::sleep(Duration::from_millis(5));
                    }
                    active.fetch_sub(1, Ordering::AcqRel);
                    Ok(vec!["127.0.0.1:29700".parse().unwrap()])
                })
            }));
        }
        // Wait briefly so all 32 slots fill and the 16 overflow callers hit timeout.
        thread::sleep(Duration::from_millis(120));
        assert!(
            peak.load(Ordering::Acquire) <= 32,
            "delayed DNS resolver exceeded 32-slot cap: peak={}",
            peak.load(Ordering::Acquire)
        );
        release.store(true, Ordering::Release);
        let mut ok_count = 0usize;
        let mut timeout_count = 0usize;
        for h in handles {
            match h.join().unwrap() {
                Ok(addrs) => {
                    assert_eq!(addrs.len(), 1);
                    ok_count += 1;
                }
                Err(e) => {
                    let msg = e.to_string();
                    assert!(msg.contains("timed out"), "unexpected overflow error: {msg}");
                    timeout_count += 1;
                }
            }
        }
        assert!(ok_count >= 32 && timeout_count >= 1, "ok={ok_count}, timeout={timeout_count}");
        assert_eq!(TEST_DNS_SLOTS.in_flight(), 0);
    }

    #[test]
    fn r6_s3_injected_transient_accept_errors_preserve_active_reader_and_allow_new_clients() {
        let dir = TempDir::new("r6_s3_accept");
        let (files, planes, w_raw, _) = build_fixture_plane(&dir, "acc", 16, 64, 0, 19);
        let lid = test_logical_id("r6-s3-accept", 0, 16);
        let digest = test_slice_digest(0, 16, &w_raw, None);
        let slice = make_slice(&files, &planes, 0, 16, digest);
        let table = ServedTable::new(lid, 16, 64, 0, vec![slice]).unwrap();
        let server = RemoteEngramServer::new(HashMap::from([(lid, table)]));
        let injector = server.accept_error_injector();
        let tracker = server.transient_accept_errno_tracker();
        let (addr, stop, handle) = start_server(server, 4);
        let id = RemoteTableIdentity {
            logical_table_id: lid,
            first_row: 0,
            stored_rows: 16,
            total_rows: 16,
            payload_digest: digest,
        };

        let mut active = RemoteTcpReader::connect(
            std::slice::from_ref(&addr),
            id,
            &planes,
            1,
            16,
            None,
            Arc::new(Stats::default()),
            None,
        )
        .unwrap();
        let mut out = vec![0u8; 64];
        active.gather(&planes, &[1], &mut out).unwrap();
        assert_eq!(out, w_raw[64..128]);

        #[cfg(target_os = "linux")]
        let transient_codes = [
            libc::EHOSTUNREACH,
            libc::ENETUNREACH,
            libc::ENETDOWN,
            libc::ENOPROTOOPT,
            libc::EHOSTDOWN,
            libc::ENONET,
            libc::EOPNOTSUPP,
            libc::EMFILE,
            libc::ECONNABORTED,
            libc::ENOBUFS,
        ];
        #[cfg(all(unix, not(target_os = "linux")))]
        let transient_codes = [
            libc::EHOSTUNREACH,
            libc::ENETUNREACH,
            libc::EMFILE,
            libc::ECONNABORTED,
            libc::ENOBUFS,
        ];
        #[cfg(windows)]
        let transient_codes = [
            windows_sys::Win32::Networking::WinSock::WSAEMFILE,
            windows_sys::Win32::Networking::WinSock::WSAENOBUFS,
            windows_sys::Win32::Networking::WinSock::WSAECONNRESET,
            windows_sys::Win32::Networking::WinSock::WSAENETDOWN,
            windows_sys::Win32::Networking::WinSock::WSAENETRESET,
            windows_sys::Win32::Networking::WinSock::WSAETIMEDOUT,
        ];

        for &code in &transient_codes {
            assert!(
                is_transient_accept_error(&io::Error::from_raw_os_error(code)),
                "expected errno {code} to classify as transient"
            );
        }
        #[cfg(unix)]
        assert!(!is_transient_accept_error(&io::Error::from_raw_os_error(libc::EBADF)));
        #[cfg(windows)]
        assert!(!is_transient_accept_error(&io::Error::from_raw_os_error(
            windows_sys::Win32::Networking::WinSock::WSAENOTSOCK
        )));

        {
            let mut q = injector.lock().unwrap();
            for &code in &transient_codes {
                q.push_back(io::Error::from_raw_os_error(code));
            }
        }
        let (lock, cv) = &*tracker;
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut seen = lock.lock().unwrap();
        while seen.len() < transient_codes.len() {
            let rem = deadline.saturating_duration_since(Instant::now());
            assert!(!rem.is_zero(), "timed out waiting for injected accept() errors, saw {seen:?}");
            seen = cv.wait_timeout(seen, rem).unwrap().0;
        }
        for &code in &transient_codes {
            assert!(seen.contains(&code), "missing recorded transient errno {code} in {seen:?}");
        }
        drop(seen);

        out.fill(0);
        active.gather(&planes, &[2], &mut out).unwrap();
        assert_eq!(out, w_raw[128..192]);
        assert!(!active.is_poisoned());

        let mut fresh = RemoteTcpReader::connect(
            std::slice::from_ref(&addr),
            id,
            &planes,
            1,
            16,
            None,
            Arc::new(Stats::default()),
            None,
        )
        .unwrap();
        out.fill(0);
        fresh.gather(&planes, &[3], &mut out).unwrap();
        assert_eq!(out, w_raw[192..256]);
        assert!(!fresh.is_poisoned());

        #[cfg(unix)]
        let fatal_code = libc::EBADF;
        #[cfg(windows)]
        let fatal_code = windows_sys::Win32::Networking::WinSock::WSAENOTSOCK;
        injector.lock().unwrap().push_back(io::Error::from_raw_os_error(fatal_code));
        drop(fresh);
        drop(active);
        let srv_err = handle
            .join()
            .unwrap()
            .err()
            .expect("fatal listener error must terminate server loop")
            .to_string();
        assert!(srv_err.contains("accept remote Engram connection"), "{srv_err}");
        stop.store(true, Ordering::Release);
    }
}
