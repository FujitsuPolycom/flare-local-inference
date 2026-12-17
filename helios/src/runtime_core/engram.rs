/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{
    format::{Memory, Core, invalid},
    protobuf::wire,
};
use crate::{
    Result,
    engram::{Index, Plane, PlaneSegment, Planes, Table},
    execution::GraphKind,
};
use std::collections::HashSet;

/// Payload ownership follows the table layout; absent partitions retain shared storage.
pub(super) fn spans(
    index: &wire::ModelIndex,
    selected: Option<usize>,
) -> Result<Vec<(Option<usize>, &wire::Span)>> {
    let world = index
        .cluster
        .as_ref()
        .map_or(index.ranks.len(), |c| c.world as usize);
    let mut result = Vec::new();
    for table in index.engram.iter().flat_map(|e| &e.tables) {
        // Legacy pre-encoding `ModelIndex` fixtures leave `encoding == 0` with two planes.
        let encoding = if table.encoding == wire::engram_table::Encoding::Unspecified as i32 {
            wire::engram_table::Encoding::Fp8E4m3E8m0 as i32
        } else {
            table.encoding
        };
        let has_scales = crate::core::schema::engram_encoding_has_scales(encoding)?;
        validate_shards(table, world, has_scales)?;
        if table.shards.is_empty() {
            result.push((
                None,
                table
                    .weights
                    .as_ref()
                    .ok_or_else(|| invalid("missing table plane"))?,
            ));
            if let Some(scales) = crate::core::schema::engram_scales(encoding, &table.scales)? {
                result.push((None, scales));
            }
        } else {
            for shard in &table.shards {
                if selected.is_none_or(|rank| rank == shard.rank as usize) {
                    result.push((
                        Some(shard.rank as usize),
                        shard
                            .weights
                            .as_ref()
                            .ok_or_else(|| invalid("missing table partition plane"))?,
                    ));
                    if let Some(scales) =
                        crate::core::schema::engram_scales(encoding, &shard.scales)?
                    {
                        result.push((Some(shard.rank as usize), scales));
                    }
                }
            }
        }
    }
    Ok(result)
}

/// Sentinel prefix for Engram spans intentionally omitted from local disk in remote mode.
pub(super) const REMOTE_SPAN_PREFIX: &str = "remote:";

fn span_payload_id(span: &wire::Span) -> Option<[u8; 32]> {
    let raw = span
        .filename
        .strip_prefix(REMOTE_SPAN_PREFIX)
        .unwrap_or(span.filename.as_str());
    crate::core::PayloadId::parse(raw).ok().map(|id| *id.as_bytes())
}

/// Compute the canonical `FLENG\x01` `logical_table_id` for a wire `EngramTable`.
pub fn logical_table_id(model_identity: &str, table: &wire::EngramTable) -> Result<[u8; 32]> {
    let encoding = if table.encoding == wire::engram_table::Encoding::Unspecified as i32 {
        wire::engram_table::Encoding::Fp8E4m3E8m0 as i32
    } else {
        table.encoding
    };
    let hash = table
        .hash
        .as_ref()
        .ok_or_else(|| invalid("Engram table lacks hash geometry"))?;
    Ok(crate::engram::remote::compute_logical_table_id(
        model_identity,
        table.layer,
        table.rows,
        encoding,
        table.global_scale,
        hash.method,
        &hash.orders,
        &hash.multipliers,
        &hash.primes,
        &hash.offsets,
    ))
}

fn validate_shards(table: &wire::EngramTable, world: usize, has_scales: bool) -> Result<()> {
    if table.shards.is_empty() {
        return Ok(());
    }
    if table.weights.is_some()
        || table.scales.is_some()
        || table.request_buffer.is_empty()
        || world == 0
        || table.shards.len() < world
    {
        return Err(invalid("invalid partitioned embedding storage"));
    }
    let mut end = 0u64;
    let mut current_rank: Option<u32> = None;
    let mut rank_has_planes: Option<bool> = None;
    for shard in &table.shards {
        let rank_changed = match current_rank {
            None => {
                if shard.rank != 0 {
                    return Err(invalid(
                        "embedding partitions must cover table rows in rank order",
                    ));
                }
                true
            }
            Some(prev) if shard.rank == prev => false,
            Some(prev) if shard.rank == prev + 1 => true,
            Some(_) => {
                return Err(invalid(
                    "embedding partitions must cover table rows in rank order",
                ));
            }
        };
        if shard.rank as usize >= world || shard.first_row != end || shard.rows == 0 {
            return Err(invalid(
                "embedding partitions must cover table rows in rank order",
            ));
        }
        current_rank = Some(shard.rank);
        end = end
            .checked_add(shard.rows)
            .ok_or_else(|| invalid("embedding partition overflow"))?;
        if has_scales {
            // Sibling partitions absent from a rank-selective copy carry neither plane; the
            // owning rank still requires both (decode and `spans` reject a missing plane).
            if shard.weights.is_none() != shard.scales.is_none() {
                return Err(invalid("missing embedding partition plane"));
            }
        } else if shard.scales.is_some() {
            return Err(invalid(
                "single-plane embedding partition cannot carry scales",
            ));
        }
        let shard_has_planes = shard.weights.is_some();
        if rank_changed {
            rank_has_planes = Some(shard_has_planes);
        } else if rank_has_planes != Some(shard_has_planes) {
            return Err(invalid("missing embedding partition plane"));
        }
    }
    if current_rank.is_none_or(|last| last as usize + 1 != world) {
        return Err(invalid(
            "embedding partitions must cover every deployment rank",
        ));
    }
    if end != table.rows {
        return Err(invalid("embedding partitions must cover all table rows"));
    }
    Ok(())
}

fn single_plane_geometry(
    embedding_width: u32,
    bytes_per_element: usize,
    label: &str,
) -> Result<(u32, u32, usize, Option<usize>)> {
    let row_bytes = usize::try_from(embedding_width)
        .ok()
        .and_then(|width| width.checked_mul(bytes_per_element))
        .ok_or_else(|| invalid(format!("{label} embedding row width overflow")))?;
    Ok((embedding_width, 0, row_bytes, None))
}

/// Row byte widths `(weight_row_bytes, scale_row_bytes)` for a payload or legacy Engram table
/// encoding, matching [`decode`]. Legacy pre-encoding tables (`Unspecified`) use `Fp8E4m3E8m0`.
pub(super) fn table_row_bytes(encoding: i32, embedding_width: u32) -> Result<(u64, Option<u64>)> {
    let resolved = if encoding == wire::engram_table::Encoding::Unspecified as i32 {
        wire::engram_table::Encoding::Fp8E4m3E8m0
    } else {
        wire::engram_table::Encoding::try_from(encoding)
            .map_err(|_| invalid("unknown n-gram encoding"))?
    };
    match resolved {
        wire::engram_table::Encoding::Fp8E4m3E8m0 => Ok((256, Some(8))),
        wire::engram_table::Encoding::Nvfp4E4m3Global
            if embedding_width > 0 && embedding_width % 16 == 0 =>
        {
            Ok((u64::from(embedding_width / 2), Some(u64::from(embedding_width / 16))))
        }
        wire::engram_table::Encoding::Bf16 if embedding_width > 0 => {
            let row_bytes = u64::from(embedding_width)
                .checked_mul(2)
                .ok_or_else(|| invalid("BF16 embedding row width overflow"))?;
            Ok((row_bytes, None))
        }
        wire::engram_table::Encoding::Fp8E4m3Global if embedding_width > 0 => {
            Ok((u64::from(embedding_width), None))
        }
        _ => Err(invalid("invalid n-gram encoding or embedding width")),
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn decode<F: super::payload::Files>(
    value: wire::Engram,
    archive: &F,
    cores: &[Core],
    rank: usize,
    world: usize,
) -> Result<Index> {
    decode_for_model("", value, archive, cores, rank, world)
}

pub(super) fn decode_for_model<F: super::payload::Files>(
    model_identity: &str,
    value: wire::Engram,
    archive: &F,
    cores: &[Core],
    rank: usize,
    world: usize,
) -> Result<Index> {
    if value.compressed_vocabulary == 0
        || value
            .token_map
            .iter()
            .any(|n| *n >= value.compressed_vocabulary)
        || value.pad_token_id
            >= if value.token_map.is_empty() {
                value.compressed_vocabulary
            } else {
                value.token_map.len() as u32
            }
        || value.tables.is_empty()
    {
        return Err(invalid("invalid Engram vocabulary or table catalog"));
    }
    let mut layers = HashSet::new();
    let mut buffers = HashSet::new();
    let mut events = HashSet::new();
    let mut tables = Vec::new();
    for table in value.tables {
        let gpu = !table.request_buffer.is_empty();
        let encoding = wire::engram_table::Encoding::try_from(table.encoding)
            .map_err(|_| invalid("unknown n-gram encoding"))?;
        let (width, block, row_bytes, scale_bytes) = match encoding {
            wire::engram_table::Encoding::Fp8E4m3E8m0 => (256, 32, 256usize, Some(8usize)),
            wire::engram_table::Encoding::Nvfp4E4m3Global
                if table.global_scale.is_finite()
                    && table.global_scale > 0.0
                    && table.embedding_width > 0
                    && table.embedding_width % 16 == 0 =>
            {
                let width = table.embedding_width;
                (width, 16, (width / 2) as usize, Some((width / 16) as usize))
            }
            wire::engram_table::Encoding::Bf16
                if table.embedding_width > 0 && table.global_scale.to_bits() == 0 =>
            {
                single_plane_geometry(table.embedding_width, 2, "BF16")?
            }
            wire::engram_table::Encoding::Fp8E4m3Global
                if table.embedding_width > 0
                    && table.global_scale.is_finite()
                    && table.global_scale > 0.0 =>
            {
                single_plane_geometry(table.embedding_width, 1, "FP8 global")?
            }
            _ => return Err(invalid("invalid n-gram encoding or global scale")),
        };
        let has_scales = scale_bytes.is_some();
        validate_shards(&table, world, has_scales)?;
        let geometry = table
            .hash
            .as_ref()
            .ok_or_else(|| invalid("n-gram table lacks hash geometry"))?;
        let method = wire::engram_hash::Method::try_from(geometry.method)
            .map_err(|_| invalid("unsupported n-gram hash method or request source"))?;
        let (order, heads) = match method {
            wire::engram_hash::Method::XorModulo if !value.token_map.is_empty() => (Some(4usize), 24usize),
            wire::engram_hash::Method::EosXorModulo if gpu && value.token_map.is_empty() => {
                (Some(3usize), 16usize)
            }
            wire::engram_hash::Method::Identity if gpu && value.token_map.is_empty() => {
                (None, 1usize)
            }
            _ => return Err(invalid("unsupported n-gram hash method or request source")),
        };
        if !layers.insert(table.layer)
            || table.rows == 0
            || table.embedding_width != width
            || table.scale_block != block
            || !events.insert(table.ready_event.clone())
            || table.ready_event.is_empty()
            || [&table.weight_buffer, &table.hash_buffer]
                .iter()
                .any(|name| name.is_empty() || !buffers.insert((*name).clone()))
        {
            return Err(invalid("invalid Engram table encoding or bindings"));
        }
        if has_scales {
            if table.scale_buffer.is_empty() || !buffers.insert(table.scale_buffer.clone()) {
                return Err(invalid("invalid Engram table encoding or bindings"));
            }
        } else if !table.scale_buffer.is_empty() || table.scales.is_some() {
            return Err(invalid("single-plane Engram table cannot carry scale bindings"));
        }
        if gpu && !buffers.insert(table.request_buffer.clone()) {
            return Err(invalid("n-gram mailbox aliases another binding"));
        }
        let has_prefetch = !table.prefetch_buffer.is_empty();
        if has_prefetch {
            if !gpu {
                return Err(invalid("n-gram prefetch mailbox requires request delivery"));
            }
            if !buffers.insert(table.prefetch_buffer.clone()) {
                return Err(invalid("n-gram prefetch mailbox aliases another binding"));
            }
        }
        let logical_id = logical_table_id(model_identity, &table)?;
        let geometry = table
            .hash
            .ok_or_else(|| invalid("Engram table lacks hash geometry"))?;
        if let Some(order) = order {
            if geometry.orders != (2..=order as u32).flat_map(|n| [n; 8]).collect::<Vec<_>>()
                || geometry.multipliers.len() != order
                || geometry.primes.len() != heads
                || geometry.offsets.len() != heads
                || geometry.multipliers.iter().any(|m| {
                    *m == 0
                        || m.checked_mul(value.compressed_vocabulary as u64)
                            .is_none_or(|n| n > i64::MAX as u64)
                })
                || geometry.primes.iter().zip(&geometry.offsets).any(|(p, o)| {
                    *p < 2
                        || o.checked_add(*p)
                            .is_none_or(|n| n > table.rows || n > i64::MAX as u64)
                })
            {
                return Err(invalid("invalid Engram hash geometry"));
            }
        } else if !geometry.orders.is_empty()
            || !geometry.multipliers.is_empty()
            || !geometry.primes.is_empty()
            || !geometry.offsets.is_empty()
            || value.compressed_vocabulary as u64 != table.rows
        {
            return Err(invalid("invalid identity Engram geometry"));
        }
        let make_plane = |segments: &[(u64, Option<wire::Span>)],
                          row_bytes: usize|
         -> Result<(Plane, Vec<crate::engram::remote::SignedSliceRange>)> {
            let mut built = Vec::with_capacity(segments.len());
            let mut ranges = Vec::with_capacity(segments.len());
            for (stored_rows, span) in segments {
                let span = span
                    .as_ref()
                    .ok_or_else(|| invalid("Engram table lacks a payload plane"))?;
                if stored_rows.checked_mul(row_bytes as u64) != Some(span.nbytes) {
                    return Err(invalid("Engram payload geometry mismatch"));
                }
                if let Some(pid) = span_payload_id(span) {
                    ranges.push(crate::engram::remote::SignedSliceRange {
                        payload_id: pid,
                        offset: span.offset,
                        nbytes: span.nbytes,
                    });
                }
                let nbytes = usize::try_from(span.nbytes)
                    .map_err(|_| invalid("Engram plane exceeds host range"))?;
                if span.filename.starts_with(REMOTE_SPAN_PREFIX) {
                    built.push(PlaneSegment {
                        file: usize::MAX,
                        offset: 0,
                        nbytes,
                    });
                } else {
                    built.push(PlaneSegment {
                        file: archive.source_index(span)?,
                        offset: archive.source(span)?.1,
                        nbytes,
                    });
                }
            }
            Ok((Plane::from_segments(built, row_bytes)?, ranges))
        };
        let (first_row, stored_rows, weight_segments, scale_segments): (u64, u64, Vec<_>, Vec<_>) =
            if table.shards.is_empty() {
                (
                    0,
                    table.rows,
                    vec![(table.rows, table.weights.clone())],
                    vec![(table.rows, table.scales.clone())],
                )
            } else {
                let rank_shards: Vec<_> = table
                    .shards
                    .iter()
                    .filter(|shard| shard.rank as usize == rank)
                    .collect();
                if rank_shards.is_empty() {
                    return Err(invalid("embedding partition rank is absent"));
                }
                let first_row = rank_shards[0].first_row;
                let mut stored_rows = 0u64;
                for shard in &rank_shards {
                    stored_rows = stored_rows
                        .checked_add(shard.rows)
                        .ok_or_else(|| invalid("embedding partition row count overflow"))?;
                }
                let weights = rank_shards
                    .iter()
                    .map(|shard| (shard.rows, shard.weights.clone()))
                    .collect();
                let scales = rank_shards
                    .iter()
                    .map(|shard| (shard.rows, shard.scales.clone()))
                    .collect();
                (first_row, stored_rows, weights, scales)
            };
        let (weights_plane, weight_ranges) = make_plane(&weight_segments, row_bytes)?;
        let (scales_plane, scale_ranges) = match scale_bytes {
            Some(bytes) => {
                let (plane, ranges) = make_plane(&scale_segments, bytes)?;
                (Some(plane), ranges)
            }
            None => (None, Vec::new()),
        };
        let row_end = first_row
            .checked_add(stored_rows)
            .ok_or_else(|| invalid("embedding partition row end overflow"))?;
        let payload_digest = crate::engram::remote::compute_slice_payload_digest(
            first_row,
            row_end,
            &weight_ranges,
            &scale_ranges,
        );
        let planes = Planes {
            weights: weights_plane,
            scales: scales_plane,
        };
        let compact_heads = (gpu && world > 1 && heads % world == 0).then_some(heads / world);
        let mut staged_heads: Option<usize> = None;
        let mut prefetch_max_rows = 0usize;
        for core in cores {
            if !core.events.contains(&table.ready_event) {
                return Err(invalid("rank lacks Engram readiness event"));
            }
            let execution = core
                .execution
                .as_ref()
                .ok_or_else(|| invalid("Engram rank lacks execution bindings"))?;
            let tokens = execution
                .graphs
                .iter()
                .filter(|g| GraphKind::try_from(g.kind.as_str()).is_ok_and(crate::engram::consumes))
                .map(|g| g.packed_tokens())
                .max()
                .ok_or_else(|| invalid("Engram catalog lacks consumers"))?;
            let hash_buffer = execution
                .buffers
                .iter()
                .find(|b| b.name == table.hash_buffer)
                .ok_or_else(|| invalid("rank lacks Engram input buffer"))?;
            let core_heads = match hash_buffer.shape.as_slice() {
                [_, columns] => usize::try_from(*columns)
                    .map_err(|_| invalid("invalid Engram staged head width"))?,
                _ => return Err(invalid("invalid Engram buffer layout")),
            };
            if core_heads != heads && compact_heads != Some(core_heads) {
                return Err(invalid("invalid Engram staged head width"));
            }
            if let Some(prev) = staged_heads
                && prev != core_heads
            {
                return Err(invalid("ranks declare different Engram staged head widths"));
            }
            staged_heads = Some(core_heads);
            let max_staged_rows = tokens
                .checked_mul(core_heads as u64)
                .ok_or_else(|| invalid("Engram staging row count overflow"))?;
            let validate_buffer = |buffer: &wire::Buffer, dtype: &str, rows: u64, columns: u64| {
                let [buf_rows, buf_cols] = match buffer.shape.as_slice() {
                    [r, c] => [*r, *c],
                    _ => return Err(invalid("invalid Engram buffer layout")),
                };
                let expected_nbytes = columns
                    .checked_mul(if dtype == "int64" { 8 } else { 1 })
                    .and_then(|row_bytes| buf_rows.checked_mul(row_bytes));
                if buffer.dtype != dtype
                    || buf_rows < rows
                    || buf_cols != columns
                    || buffer.strides != [columns, 1]
                    || expected_nbytes != Some(buffer.nbytes)
                {
                    return Err(invalid("invalid Engram buffer layout"));
                }
                Ok(())
            };
            validate_buffer(hash_buffer, "int64", tokens, core_heads as u64)?;
            let mut required_buffers = vec![(&table.weight_buffer, "uint8", row_bytes as u64)];
            if let Some(bytes) = scale_bytes {
                required_buffers.push((&table.scale_buffer, "uint8", bytes as u64));
            }
            for (name, dtype, columns) in required_buffers {
                let buffer = execution
                    .buffers
                    .iter()
                    .find(|b| &b.name == name)
                    .ok_or_else(|| invalid("rank lacks Engram input buffer"))?;
                validate_buffer(buffer, dtype, max_staged_rows, columns)?;
            }
            let validate_mailbox = |name: &str, min_len: u64, max_len: Option<u64>, label: &str| {
                let mailbox = execution
                    .buffers
                    .iter()
                    .find(|b| b.name == name)
                    .ok_or_else(|| invalid(format!("rank lacks {label}")))?;
                let reference = mailbox
                    .reference
                    .as_ref()
                    .ok_or_else(|| invalid(format!("{label} lacks storage")))?;
                if mailbox.dtype != "int64"
                    || mailbox.shape.len() != 1
                    || mailbox.strides != [1]
                    || mailbox.shape[0] < min_len
                    || max_len.is_some_and(|limit| mailbox.shape[0] > limit)
                    || mailbox.shape[0].checked_mul(8) != Some(mailbox.nbytes)
                    || !reference.offset.is_multiple_of(8)
                    || !core.allocations.iter().any(|a| {
                        a.name == reference.allocation
                            && matches!(a.memory, Memory::MappedHost)
                            && reference
                                .offset
                                .checked_add(mailbox.nbytes)
                                .is_some_and(|end| end <= a.nbytes as u64)
                    })
                {
                    return Err(invalid(format!("invalid mapped {label}")));
                }
                Ok(mailbox.shape[0])
            };
            if gpu {
                let min_request_len = max_staged_rows
                    .checked_add(1)
                    .ok_or_else(|| invalid("Engram request mailbox length overflow"))?;
                validate_mailbox(
                    &table.request_buffer,
                    min_request_len,
                    None,
                    "n-gram request mailbox",
                )?;
            }
            if has_prefetch {
                let max_prefetch_len = max_staged_rows
                    .checked_add(2)
                    .ok_or_else(|| invalid("Engram prefetch mailbox length overflow"))?;
                let len = validate_mailbox(
                    &table.prefetch_buffer,
                    3,
                    Some(max_prefetch_len),
                    "n-gram prefetch mailbox",
                )?;
                let cap = usize::try_from(len - 2)
                    .map_err(|_| invalid("n-gram prefetch mailbox exceeds host range"))?;
                if prefetch_max_rows != 0 && prefetch_max_rows != cap {
                    return Err(invalid("ranks declare different n-gram prefetch capacities"));
                }
                prefetch_max_rows = cap;
            }
            for graph in execution
                .graphs
                .iter()
                .filter(|g| GraphKind::try_from(g.kind.as_str()).is_ok_and(crate::engram::consumes))
            {
                let needed_bytes = graph
                    .packed_tokens()
                    .checked_mul(core_heads as u64)
                    .and_then(|rows| rows.checked_mul(8));
                if !gpu
                    && !graph.input_bindings.iter().any(|b| {
                        b.buffer_name == table.hash_buffer
                            && needed_bytes.is_some_and(|need| b.nbytes >= need)
                    })
                {
                    return Err(invalid("Engram graph lacks hash input binding"));
                }
            }
        }
        let table_heads = staged_heads.unwrap_or(heads);
        tables.push(Table {
            layer: table.layer,
            remote: crate::engram::remote::RemoteTableIdentity {
                logical_table_id: logical_id,
                first_row,
                stored_rows,
                total_rows: table.rows,
                payload_digest,
            },
            planes,
            partition: (!table.shards.is_empty()).then_some(rank),
            heads: table_heads,
            per_rank: table_heads < heads,
            weights: table.weight_buffer,
            scales: has_scales.then_some(table.scale_buffer),
            hashes: table.hash_buffer,
            event: table.ready_event,
            request: gpu.then_some(table.request_buffer),
            prefetch: has_prefetch.then_some((table.prefetch_buffer, prefetch_max_rows)),
        });
    }
    Ok(Index { tables })
}

/// Options controlling how `flare engram-serve` loads verified cores into `RemoteEngramServer`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RemoteEngramLoadOptions {
    /// Optional table indices to include (`None` = all tables).
    pub tables: Option<Vec<usize>>,
    /// Optional shard ranks to include for partitioned tables (`None` = all shards).
    pub shards: Option<Vec<usize>>,
    /// Optional explicit data-connection limit (`None` = clamp default to FD and RAM headroom).
    pub max_connections: Option<usize>,
}

/// Summary of Engram tables loaded into a standalone `RemoteEngramServer`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteEngramSummary {
    pub tables: usize,
    pub shards: usize,
    pub total_bytes: u64,
    pub max_connections: usize,
    pub max_frame_working_bytes: u64,
}

/// Load Engram tables from one verified payload-format core into a standalone `FLENG\x01`
/// `RemoteEngramServer` keyed by canonical `logical_table_id` and global row ranges `[0..rows)`.
///
/// Each selected payload is streamed from disk in a single pass: hashed against its signed
/// SHA-256 identity while copying directly into private anonymous RAM and sealed read-only
/// before serving. Legacy cores, corrupt bytes, and conflicting or overlapping slices fail closed.
pub fn load_remote_engram_server(
    verified: &super::protection::VerifiedCore,
    options: &RemoteEngramLoadOptions,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<(crate::engram::remote::RemoteEngramServer, RemoteEngramSummary)> {
    use crate::engram::{
        Resident, UnsealedResident,
        remote::{
            RemoteEngramServer, ServedSlice, ServedTable, SignedSliceRange,
            compute_slice_payload_digest,
        },
    };
    use std::{
        collections::{BTreeMap, HashMap},
        sync::Arc,
    };

    let super::protection::VerifiedCore::Payload(payload) = verified else {
        return Err(invalid(
            "remote Engram server requires payload-format cores with signed payload identities",
        ));
    };
    let table_filter: Option<HashSet<usize>> = options
        .tables
        .as_ref()
        .filter(|v| !v.is_empty())
        .map(|v| v.iter().copied().collect());
    let shard_filter: Option<HashSet<usize>> = options
        .shards
        .as_ref()
        .filter(|v| !v.is_empty())
        .map(|v| v.iter().copied().collect());

    let model_identity = verified.identity()?.model;
    let catalog = payload.engram_catalog()?;
    let world = payload.engram_world();
    if catalog.tables.is_empty() {
        return Err(invalid("model core has an empty embedding table catalog"));
    }

    struct PendingPlane {
        plane: Plane,
        ranges: Vec<SignedSliceRange>,
    }
    struct PendingSlice {
        logical_id: [u8; 32],
        total_rows: u64,
        row_start: u64,
        row_end: u64,
        weight_row_bytes: usize,
        scale_row_bytes: usize,
        w_plane: PendingPlane,
        s_plane: Option<PendingPlane>,
        payload_digest: [u8; 32],
    }

    let build_plane = |segments: &[(u64, &wire::Span)], row_bytes: usize| -> Result<PendingPlane> {
        let mut built = Vec::with_capacity(segments.len());
        let mut ranges = Vec::with_capacity(segments.len());
        for &(stored_rows, span) in segments {
            if stored_rows.checked_mul(row_bytes as u64) != Some(span.nbytes) {
                return Err(invalid("Engram payload geometry mismatch"));
            }
            if span.filename.starts_with(REMOTE_SPAN_PREFIX) {
                return Err(invalid("Engram payload span is omitted from local disk"));
            }
            let pid = span_payload_id(span)
                .ok_or_else(|| invalid("Engram payload span lacks a signed payload identity"))?;
            let nbytes = usize::try_from(span.nbytes)
                .map_err(|_| invalid("Engram plane exceeds host range"))?;
            ranges.push(SignedSliceRange {
                payload_id: pid,
                offset: span.offset,
                nbytes: span.nbytes,
            });
            built.push(PlaneSegment {
                file: 0,
                offset: 0,
                nbytes,
            });
        }
        Ok(PendingPlane {
            plane: Plane::from_segments(built, row_bytes)?,
            ranges,
        })
    };

    let mut pending: Vec<PendingSlice> = Vec::new();
    let mut total_bytes = 0u64;

    for (idx, table) in catalog.tables.iter().enumerate() {
        if let Some(filter) = &table_filter
            && !filter.contains(&idx)
        {
            continue;
        }
        let (w_bytes_u64, s_bytes_opt) = table_row_bytes(table.encoding, table.embedding_width)?;
        let weight_row_bytes = usize::try_from(w_bytes_u64)
            .map_err(|_| invalid("embedding row width overflow"))?;
        let scale_row_bytes = s_bytes_opt
            .map(usize::try_from)
            .transpose()
            .map_err(|_| invalid("embedding scale width overflow"))?;
        validate_shards(table, world, scale_row_bytes.is_some())?;
        let logical_id = logical_table_id(&model_identity, table)?;

        let mut push_slice = |row_start: u64,
                              row_end: u64,
                              w_segs: &[(u64, &wire::Span)],
                              s_segs: &[(u64, &wire::Span)]|
         -> Result<()> {
            let w_plane = build_plane(w_segs, weight_row_bytes)?;
            let s_plane = match scale_row_bytes {
                Some(sb) => Some(build_plane(s_segs, sb)?),
                None => None,
            };
            let payload_digest = compute_slice_payload_digest(
                row_start,
                row_end,
                &w_plane.ranges,
                s_plane.as_ref().map_or(&[], |s| s.ranges.as_slice()),
            );
            total_bytes = total_bytes
                .checked_add(w_plane.plane.nbytes as u64)
                .and_then(|n| n.checked_add(s_plane.as_ref().map_or(0, |s| s.plane.nbytes as u64)))
                .ok_or_else(|| invalid("remote Engram total bytes overflow"))?;
            pending.push(PendingSlice {
                logical_id,
                total_rows: table.rows,
                row_start,
                row_end,
                weight_row_bytes,
                scale_row_bytes: scale_row_bytes.unwrap_or(0),
                w_plane,
                s_plane,
                payload_digest,
            });
            Ok(())
        };

        if table.shards.is_empty() {
            if shard_filter.is_some() {
                continue;
            }
            let Some(w_span) = table.weights.as_ref() else {
                continue;
            };
            let w_segs = [(table.rows, w_span)];
            let s_segs: Vec<(u64, &wire::Span)> = match (scale_row_bytes, table.scales.as_ref()) {
                (Some(_), Some(s_span)) => vec![(table.rows, s_span)],
                (Some(_), None) => return Err(invalid("Engram table lacks scales plane")),
                (None, _) => Vec::new(),
            };
            push_slice(0, table.rows, &w_segs, &s_segs)?;
        } else {
            let mut by_rank: BTreeMap<u32, Vec<&wire::EngramTableShard>> = BTreeMap::new();
            for shard in &table.shards {
                by_rank.entry(shard.rank).or_default().push(shard);
            }
            for (rank, shards) in by_rank {
                if let Some(filter) = &shard_filter
                    && !filter.contains(&(rank as usize))
                {
                    continue;
                }
                if shards.iter().all(|s| s.weights.is_none()) {
                    continue;
                }
                let row_start = shards[0].first_row;
                let mut rows = 0u64;
                let mut w_segs = Vec::with_capacity(shards.len());
                let mut s_segs = Vec::with_capacity(shards.len());
                for shard in shards {
                    rows = rows
                        .checked_add(shard.rows)
                        .ok_or_else(|| invalid("embedding partition row count overflow"))?;
                    let w_span = shard
                        .weights
                        .as_ref()
                        .ok_or_else(|| invalid("Engram partition lacks weights plane"))?;
                    w_segs.push((shard.rows, w_span));
                    if scale_row_bytes.is_some() {
                        let s_span = shard
                            .scales
                            .as_ref()
                            .ok_or_else(|| invalid("Engram partition lacks scales plane"))?;
                        s_segs.push((shard.rows, s_span));
                    }
                }
                let row_end = row_start
                    .checked_add(rows)
                    .ok_or_else(|| invalid("embedding partition row end overflow"))?;
                push_slice(row_start, row_end, &w_segs, &s_segs)?;
            }
        }
    }

    if pending.is_empty() {
        return Err(invalid(
            "selected core and filters contain no local Engram planes to serve",
        ));
    }

    // Fail closed on conflicting geometry or overlapping row slices before allocating RAM.
    {
        let mut by_table: HashMap<[u8; 32], (u64, usize, usize, Vec<(u64, u64)>)> = HashMap::new();
        for item in &pending {
            let entry = by_table.entry(item.logical_id).or_insert_with(|| {
                (
                    item.total_rows,
                    item.weight_row_bytes,
                    item.scale_row_bytes,
                    Vec::new(),
                )
            });
            if entry.0 != item.total_rows
                || entry.1 != item.weight_row_bytes
                || entry.2 != item.scale_row_bytes
            {
                return Err(invalid(
                    "conflicting table geometry for the same logical_table_id",
                ));
            }
            if item.row_start >= item.row_end || item.row_end > item.total_rows {
                return Err(invalid("Engram slice row range exceeds table bounds"));
            }
            entry.3.push((item.row_start, item.row_end));
        }
        for (_, (_, _, _, mut ranges)) in by_table {
            ranges.sort_unstable();
            for pair in ranges.windows(2) {
                if pair[0].1 > pair[1].0 {
                    return Err(invalid(
                        "overlapping Engram row slices configured for the same logical_table_id",
                    ));
                }
            }
        }
    }

    if pending.len() > crate::engram::remote::MAX_CATALOG_ENTRIES {
        return Err(invalid(format!(
            "selected Engram tables produce {} catalog slices (exceeds protocol maximum {})",
            pending.len(),
            crate::engram::remote::MAX_CATALOG_ENTRIES,
        )));
    }

    // Check host-page-rounded private mapping extents plus peak verification/serving headroom
    // against a required host/cgroup memory snapshot before allocating buffers or binding TCP.
    let mut required_resident_bytes = 0u64;
    let mut max_single_row_working_bytes = 0u64;
    for item in &pending {
        let w_ext = item.w_plane.plane.private_resident_bytes()? as u64;
        required_resident_bytes = required_resident_bytes
            .checked_add(w_ext)
            .ok_or_else(|| invalid("remote Engram resident allocation overflow"))?;
        if let Some(sp) = &item.s_plane {
            let s_ext = sp.plane.private_resident_bytes()? as u64;
            required_resident_bytes = required_resident_bytes
                .checked_add(s_ext)
                .ok_or_else(|| invalid("remote Engram resident allocation overflow"))?;
        }
        let wire_row = item
            .weight_row_bytes
            .checked_add(item.scale_row_bytes)
            .ok_or_else(|| invalid("remote Engram wire row overflow"))?;
        let one_row_work = crate::engram::remote::gather_working_bytes(1, wire_row)
            .ok_or_else(|| invalid("remote Engram working buffer overflow"))?;
        max_single_row_working_bytes = max_single_row_working_bytes.max(one_row_work);
    }
    let fd_sustainable = crate::engram::remote::resolve_socket_connection_budget(
        options.max_connections,
        payload.open_file_count(),
    )?;
    let server_budget = plan_remote_server_memory_budget(
        required_resident_bytes,
        pending.len(),
        max_single_row_working_bytes,
        options.max_connections,
        fd_sustainable,
        crate::os::page_size(),
        super::memory::host_ram_snapshot_checked(),
    )?;

    #[cfg(target_os = "linux")]
    let thp =
        crate::os::anon_thp_advice(usize::try_from(required_resident_bytes).unwrap_or(usize::MAX));
    #[cfg(not(target_os = "linux"))]
    let thp = crate::os::ThpAdvice::Default;

    // Allocate private anonymous RAM buffers and split each final plane once in checked segment
    // order, grouping disjoint destination slices by signed payload_id (zero staging copies).
    let mut unsealed: Vec<UnsealedResident> = Vec::with_capacity(pending.len() * 2);
    let mut plane_ranges: Vec<&[SignedSliceRange]> = Vec::with_capacity(pending.len() * 2);
    let mut slice_buf_indices: Vec<(usize, Option<usize>)> = Vec::with_capacity(pending.len());
    for item in &pending {
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Acquire)) {
            return Err(invalid("remote Engram load cancelled"));
        }
        let w_idx = unsealed.len();
        unsealed.push(UnsealedResident::allocate_private(&item.w_plane.plane, thp, cancel)?);
        plane_ranges.push(&item.w_plane.ranges);
        let s_idx = match &item.s_plane {
            Some(sp) => {
                let idx = unsealed.len();
                unsealed.push(UnsealedResident::allocate_private(&sp.plane, thp, cancel)?);
                plane_ranges.push(&sp.ranges);
                Some(idx)
            }
            None => None,
        };
        slice_buf_indices.push((w_idx, s_idx));
    }

    // Single-pass verified RAM load: read each selected payload ONCE, hash against its signed
    // SHA-256 identity, and copy directly into the disjoint destination slices.
    {
        let mut by_payload: BTreeMap<[u8; 32], Vec<(u64, &mut [u8])>> = BTreeMap::new();
        for (resident, ranges) in unsealed.iter_mut().zip(plane_ranges) {
            let mut rest = resident.bytes_mut();
            for range in ranges {
                let nbytes = usize::try_from(range.nbytes)
                    .map_err(|_| invalid("Engram destination range exceeds host range"))?;
                if nbytes > rest.len() {
                    return Err(invalid("Engram destination range exceeds resident buffer"));
                }
                let (slice, tail) = rest.split_at_mut(nbytes);
                by_payload
                    .entry(range.payload_id)
                    .or_default()
                    .push((range.offset, slice));
                rest = tail;
            }
            if !rest.is_empty() {
                return Err(invalid("Engram segment total does not cover resident buffer"));
            }
        }
        for (payload_id, mut targets) in by_payload {
            payload.load_and_verify_payload_slices_cancel(&payload_id, &mut targets, cancel)?;
        }
    }

    // Seal every populated private RAM buffer read-only before exposing to the TCP server.
    let mut sealed: Vec<Option<Arc<Resident>>> = unsealed
        .into_iter()
        .map(|buf| buf.seal().map(|r| Some(Arc::new(r))))
        .collect::<Result<Vec<_>>>()?;

    struct TableAcc {
        total_rows: u64,
        weight_row_bytes: usize,
        scale_row_bytes: usize,
        slices: Vec<ServedSlice>,
    }
    let mut grouped: HashMap<[u8; 32], TableAcc> = HashMap::new();
    let mut total_slices = 0usize;

    for (item, (w_idx, s_idx)) in pending.into_iter().zip(slice_buf_indices) {
        let weights = sealed[w_idx]
            .take()
            .ok_or_else(|| invalid("missing sealed remote Engram weights buffer"))?;
        let scales = match s_idx {
            Some(idx) => Some(
                sealed[idx]
                    .take()
                    .ok_or_else(|| invalid("missing sealed remote Engram scales buffer"))?,
            ),
            None => None,
        };
        let slice = ServedSlice::new(
            item.row_start,
            item.row_end,
            item.weight_row_bytes,
            item.scale_row_bytes,
            weights,
            scales,
            item.payload_digest,
        )?;
        let entry = grouped.entry(item.logical_id).or_insert_with(|| TableAcc {
            total_rows: item.total_rows,
            weight_row_bytes: item.weight_row_bytes,
            scale_row_bytes: item.scale_row_bytes,
            slices: Vec::new(),
        });
        entry.slices.push(slice);
        total_slices += 1;
    }

    let mut served = HashMap::with_capacity(grouped.len());
    for (logical_id, acc) in grouped {
        served.insert(
            logical_id,
            ServedTable::new(
                logical_id,
                acc.total_rows,
                acc.weight_row_bytes,
                acc.scale_row_bytes,
                acc.slices,
            )?,
        );
    }

    payload.release_page_cache();

    let cap = usize::try_from(server_budget.working_response_allowance_bytes).unwrap_or(usize::MAX);
    let summary = RemoteEngramSummary {
        tables: served.len(),
        shards: total_slices,
        total_bytes,
        max_connections: server_budget.effective_max_connections,
        max_frame_working_bytes: server_budget.working_response_allowance_bytes,
    };
    Ok((
        RemoteEngramServer::new(served)
            .with_aggregate_response_cap(cap)
            .with_budgeted_concurrency(
                server_budget.effective_max_connections,
                server_budget.effective_handshake_cap,
            ),
        summary,
    ))
}

/// Minimum sustainable working response allowance required to bind a remote Engram server.
const MIN_SERVER_WORKING_RESPONSE_BYTES: u64 = 4 << 20;
/// Base handler, socket, and runtime overhead reserved alongside catalog storage.
const SERVER_HANDLER_BASE_OVERHEAD_BYTES: u64 = 2 << 20;
/// Per-catalog-entry metadata and pre-encoded `CATALOG` frame overhead bytes.
const SERVER_CATALOG_ENTRY_OVERHEAD_BYTES: u64 =
    (crate::engram::remote::CATALOG_ENTRY_LEN as u64) * 2 + 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RemoteServerMemoryBudget {
    pub(crate) resident_mapping_bytes: u64,
    pub(crate) page_table_bytes: u64,
    pub(crate) verify_buffer_bytes: u64,
    pub(crate) catalog_and_handler_overhead_bytes: u64,
    pub(crate) connection_overhead_bytes: u64,
    pub(crate) effective_max_connections: usize,
    pub(crate) effective_handshake_cap: usize,
    pub(crate) working_response_allowance_bytes: u64,
    pub(crate) required_peak_bytes: u64,
}

/// Budget page-aligned private resident mappings plus the larger of streaming verification and
/// peak serving memory (base/catalog overhead + page-scaled data & handshake handler concurrency +
/// working response allowance) against a strict host/cgroup memory snapshot.
///
/// Fails closed when the snapshot is unavailable or zero, clamps default concurrency to fit
/// available FD and RAM headroom, rejects unsustainable explicit `--max-connections` before
/// allocation or `TcpListener::bind`, and caps aggregate responses at remaining headroom.
pub(crate) fn plan_remote_server_memory_budget(
    resident_mapping_bytes: u64,
    catalog_entries: usize,
    max_single_row_working_bytes: u64,
    explicit_max_connections: Option<usize>,
    fd_sustainable_connections: Option<usize>,
    page_size: usize,
    ram: Result<super::memory::MemorySnapshot>,
) -> Result<RemoteServerMemoryBudget> {
    let ram = ram?;
    if ram.total == 0 {
        return Err(invalid(
            "host/cgroup memory snapshot reported zero total RAM",
        ));
    }
    if page_size == 0 || !page_size.is_power_of_two() {
        return Err(invalid("invalid host page size for remote Engram budget"));
    }
    if explicit_max_connections == Some(0) {
        return Err(invalid("remote Engram server --max-connections must be positive"));
    }
    let verify_buffer_bytes = super::protection::CHUNK as u64;
    let mapping_count = catalog_entries.saturating_mul(2).max(1);
    let page_table_bytes = crate::engram::remote::mapping_page_table_bytes(
        resident_mapping_bytes,
        mapping_count,
        page_size,
    )
    .ok_or_else(|| invalid("remote Engram page-table memory overflow"))?;
    let resident_footprint_bytes = resident_mapping_bytes
        .checked_add(page_table_bytes)
        .ok_or_else(|| invalid("remote Engram resident memory overflow"))?;
    let catalog_bytes = (crate::engram::remote::CATALOG_RESP_HDR as u64)
        .checked_add(
            (catalog_entries as u64)
                .checked_mul(SERVER_CATALOG_ENTRY_OVERHEAD_BYTES)
                .ok_or_else(|| invalid("remote Engram catalog overhead overflow"))?,
        )
        .ok_or_else(|| invalid("remote Engram catalog overhead overflow"))?;
    let base_overhead_bytes = catalog_bytes
        .checked_add(SERVER_HANDLER_BASE_OVERHEAD_BYTES)
        .ok_or_else(|| invalid("remote Engram handler overhead overflow"))?;
    let min_working = MIN_SERVER_WORKING_RESPONSE_BYTES.max(max_single_row_working_bytes);

    let conn_overhead = |data: usize, handshake: usize| -> Result<u64> {
        crate::engram::remote::server_connection_overhead_bytes(data, handshake, page_size)
            .ok_or_else(|| invalid("remote Engram connection overhead overflow"))
    };

    let fd_cap = match fd_sustainable_connections {
        Some(0) => {
            return Err(invalid(
                "insufficient open-file descriptor headroom to serve remote Engram connections",
            ));
        }
        Some(cap) => cap,
        None => usize::MAX,
    };

    let (effective_max_connections, effective_handshake_cap, connection_overhead_bytes) =
        if let Some(req) = explicit_max_connections {
            if req > fd_cap {
                return Err(invalid(format!(
                    "requested --max-connections {req} exceeds sustainable socket capacity ({fd_cap} data lanes)"
                )));
            }
            let handshake = crate::engram::remote::handshake_cap_for_data_connections(req);
            let c_ov = conn_overhead(req, handshake)?;
            let min_serving = base_overhead_bytes
                .checked_add(c_ov)
                .and_then(|b| b.checked_add(min_working))
                .ok_or_else(|| invalid("remote Engram serving memory overflow"))?;
            let min_peak = resident_footprint_bytes
                .checked_add(verify_buffer_bytes.max(min_serving))
                .ok_or_else(|| invalid("remote Engram startup memory overflow"))?;
            if min_peak > ram.free {
                return Err(invalid(format!(
                    "requested --max-connections {req} requires at least {min_peak} bytes of host RAM (resident {resident_mapping_bytes} + page tables {page_table_bytes} + handler concurrency {c_ov} for {req} data + {handshake} handshake threads at {page_size}-byte pages + base/min response allowance), exceeding available host/cgroup RAM ({} free of {} total)",
                    ram.free, ram.total,
                )));
            }
            (req, handshake, c_ov)
        } else {
            let max_default = crate::engram::remote::DEFAULT_MAX_CONNECTIONS.min(fd_cap);
            let min_1_overhead = conn_overhead(1, 1)?;
            let min_1_serving = base_overhead_bytes
                .checked_add(min_1_overhead)
                .and_then(|b| b.checked_add(min_working))
                .ok_or_else(|| invalid("remote Engram serving memory overflow"))?;
            let min_1_peak = resident_footprint_bytes
                .checked_add(verify_buffer_bytes.max(min_1_serving))
                .ok_or_else(|| invalid("remote Engram startup memory overflow"))?;
            if min_1_peak > ram.free {
                return Err(invalid(format!(
                    "selected Engram tables require at least {min_1_peak} bytes of host RAM (page-aligned resident mappings {resident_mapping_bytes} + page tables {page_table_bytes} + peak verify/serving allowance), exceeding available host/cgroup RAM ({} free of {} total)",
                    ram.free, ram.total,
                )));
            }
            let avail_for_conns = ram
                .free
                .saturating_sub(resident_footprint_bytes)
                .saturating_sub(base_overhead_bytes)
                .saturating_sub(min_working);
            let mut chosen = (1usize, 1usize, min_1_overhead);
            for data in (1..=max_default).rev() {
                let desired_hs = crate::engram::remote::handshake_cap_for_data_connections(data);
                if let Ok(ov) = conn_overhead(data, desired_hs)
                    && ov <= avail_for_conns
                {
                    chosen = (data, desired_hs, ov);
                    break;
                }
                if data == 1 {
                    for hs in (1..=desired_hs).rev() {
                        if let Ok(ov) = conn_overhead(1, hs)
                            && ov <= avail_for_conns
                        {
                            chosen = (1, hs, ov);
                            break;
                        }
                    }
                }
            }
            chosen
        };

    let catalog_and_handler_overhead_bytes = base_overhead_bytes
        .checked_add(connection_overhead_bytes)
        .ok_or_else(|| invalid("remote Engram handler overhead overflow"))?;
    let remaining_for_responses = ram
        .free
        .saturating_sub(resident_footprint_bytes)
        .saturating_sub(catalog_and_handler_overhead_bytes);
    let working_response_allowance_bytes = remaining_for_responses
        .min(crate::engram::remote::MAX_AGGREGATE_RESPONSE_BYTES as u64);
    let serving_work = working_response_allowance_bytes
        .checked_add(catalog_and_handler_overhead_bytes)
        .ok_or_else(|| invalid("remote Engram serving memory overflow"))?;
    let required_peak_bytes = resident_footprint_bytes
        .checked_add(verify_buffer_bytes.max(serving_work))
        .ok_or_else(|| invalid("remote Engram peak memory overflow"))?;
    Ok(RemoteServerMemoryBudget {
        resident_mapping_bytes,
        page_table_bytes,
        verify_buffer_bytes,
        catalog_and_handler_overhead_bytes,
        connection_overhead_bytes,
        effective_max_connections,
        effective_handshake_cap,
        working_response_allowance_bytes,
        required_peak_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message;

    fn partitioned() -> wire::EngramTable {
        wire::EngramTable {
            rows: 40,
            request_buffer: "requests".into(),
            shards: (0..4)
                .map(|rank| wire::EngramTableShard {
                    rank,
                    first_row: rank as u64 * 10,
                    rows: 10,
                    weights: Some(wire::Span {
                        nbytes: 2560,
                        ..Default::default()
                    }),
                    scales: Some(wire::Span {
                        nbytes: 80,
                        ..Default::default()
                    }),
                })
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn table_partitions_cover_rows_exactly_once() {
        let table = partitioned();
        assert!(validate_shards(&table, 4, true).is_ok());
        assert!(validate_shards(&table, 2, true).is_err());
        for change in 0..7 {
            let mut invalid = table.clone();
            match change {
                0 => invalid.shards[1].first_row += 1,
                1 => invalid.shards[1].first_row -= 1,
                2 => invalid.shards[2].rank = 0,
                3 => invalid.shards[3].rows = 0,
                4 => invalid.weights = Some(wire::Span::default()),
                5 => invalid.shards[1].scales = None,
                _ => invalid.request_buffer.clear(),
            }
            assert!(
                validate_shards(&invalid, 4, true).is_err(),
                "mutation {change}"
            );
        }
    }

    #[test]
    fn rank_selected_partitions_omit_sibling_planes_but_keep_their_rows() {
        let mut table = partitioned();
        for rank in [0, 2, 3] {
            table.shards[rank].weights = None;
            table.shards[rank].scales = None;
        }
        assert!(validate_shards(&table, 4, true).is_ok());
        let mut one_plane = table.clone();
        one_plane.shards[0].weights = Some(wire::Span::default());
        assert!(validate_shards(&one_plane, 4, true).is_err());
        let mut gap = table;
        gap.shards[2].first_row += 1;
        assert!(validate_shards(&gap, 4, true).is_err());
    }

    #[test]
    fn metadata_without_partitions_retains_shared_planes() {
        // EngramTable encoded before field 15 existed: rows=40, weight/scales spans.
        let bytes = [
            0x10, 0x28, 0x2a, 0x04, 0x08, 0x00, 0x10, 0x20, 0x32, 0x04, 0x08, 0x20, 0x10, 0x08,
        ];
        let table = wire::EngramTable::decode(bytes.as_slice()).unwrap();
        assert!(table.shards.is_empty());
        assert!(validate_shards(&table, 4, true).is_ok());
        let index = wire::ModelIndex {
            ranks: vec![wire::BundleIndex::default(); 4],
            engram: Some(wire::Engram {
                tables: vec![table],
                ..Default::default()
            }),
            ..Default::default()
        };
        for rank in 0..4 {
            let planes = spans(&index, Some(rank)).unwrap();
            assert_eq!(planes.len(), 2);
            assert!(planes.iter().all(|(owner, _)| owner.is_none()));
            assert_eq!((planes[0].1.offset, planes[0].1.nbytes), (0, 32));
            assert_eq!((planes[1].1.offset, planes[1].1.nbytes), (32, 8));
        }
    }

    struct StubFiles(super::super::archive::PayloadFile);

    impl StubFiles {
        fn new() -> Self {
            let file = std::fs::File::open(std::env::current_exe().unwrap()).unwrap();
            Self(super::super::archive::PayloadFile::new(
                std::sync::Arc::new(file),
                0,
                0,
            ))
        }
    }

    impl super::super::payload::Files for StubFiles {
        fn span<'a>(&self, _: &'a Core, _: &str) -> Result<&'a wire::Span> { unimplemented!() }
        fn source(&self, span: &wire::Span) -> Result<(&super::super::archive::PayloadFile, u64)> { Ok((&self.0, span.offset)) }
        fn read(&self, _: &Core, _: &str) -> Result<Vec<u8>> { unimplemented!() }
        fn records<'a>(&'a self, _: &Core, _: &str) -> Result<super::super::payload::RecordReader<'a>> { unimplemented!() }
        fn path(&self) -> &std::path::Path { std::path::Path::new("") }
        fn source_index(&self, _: &wire::Span) -> Result<usize> { Ok(0) }
        fn asset_path(&self, _: &wire::Span) -> Result<std::path::PathBuf> { unimplemented!() }
        fn release_page_cache(&self) {}
        fn retained_files(&self) -> Result<Vec<std::sync::Arc<std::fs::File>>> { Ok(vec![]) }
        fn direct_files(&self) -> Box<dyn Iterator<Item = Result<std::sync::Arc<std::fs::File>>> + '_> { Box::new(std::iter::empty()) }
        fn validate(&self, _: &Core) -> Result<()> { Ok(()) }
        fn resource_reader<'a>(&'a self, _: &Core, _: &str) -> Result<Box<dyn std::io::Read + 'a>> { unimplemented!() }
    }

    fn decode_fixture(world: usize, staged_heads: u64, partitioned: bool, gpu: bool) -> (wire::Engram, Core) {
        let tokens = 128u64;
        let rows_per_head = 4u64;
        let total_rows = 24 * rows_per_head;
        let mut table = wire::EngramTable {
            layer: 1,
            rows: total_rows,
            embedding_width: 256,
            scale_block: 32,
            hash: Some(wire::EngramHash {
                method: wire::engram_hash::Method::XorModulo as i32,
                orders: (2..=4u32).flat_map(|n| [n; 8]).collect(),
                multipliers: vec![1, 3, 5, 7],
                primes: vec![rows_per_head; 24],
                offsets: (0..24u64).map(|i| i * rows_per_head).collect(),
            }),
            weight_buffer: "engram_1_weights".into(),
            scale_buffer: "engram_1_scales".into(),
            hash_buffer: "engram_1_hashes".into(),
            ready_event: "engram_1_ready".into(),
            encoding: wire::engram_table::Encoding::Fp8E4m3E8m0 as i32,
            request_buffer: if gpu { "engram_1_requests".into() } else { String::new() },
            ..Default::default()
        };
        if partitioned {
            let shard_rows = total_rows / world as u64;
            table.shards = (0..world as u32)
                .map(|rank| wire::EngramTableShard {
                    rank,
                    first_row: rank as u64 * shard_rows,
                    rows: shard_rows,
                    weights: Some(wire::Span {
                        offset: 0,
                        nbytes: shard_rows * 256,
                        ..Default::default()
                    }),
                    scales: Some(wire::Span {
                        offset: shard_rows * 256,
                        nbytes: shard_rows * 8,
                        ..Default::default()
                    }),
                })
                .collect();
        } else {
            table.weights = Some(wire::Span {
                offset: 0,
                nbytes: total_rows * 256,
                ..Default::default()
            });
            table.scales = Some(wire::Span {
                offset: total_rows * 256,
                nbytes: total_rows * 8,
                ..Default::default()
            });
        }
        let catalog = wire::Engram {
            token_map: vec![0, 1, 2, 3],
            pad_token_id: 2,
            compressed_vocabulary: 4,
            tables: vec![table],
        };
        let mut buffers = vec![
            wire::Buffer {
                name: "engram_1_weights".into(),
                dtype: "uint8".into(),
                shape: vec![tokens * staged_heads, 256],
                strides: vec![256, 1],
                nbytes: tokens * staged_heads * 256,
                reference: None,
            },
            wire::Buffer {
                name: "engram_1_scales".into(),
                dtype: "uint8".into(),
                shape: vec![tokens * staged_heads, 8],
                strides: vec![8, 1],
                nbytes: tokens * staged_heads * 8,
                reference: None,
            },
            wire::Buffer {
                name: "engram_1_hashes".into(),
                dtype: "int64".into(),
                shape: vec![tokens, staged_heads],
                strides: vec![staged_heads, 1],
                nbytes: tokens * staged_heads * 8,
                reference: None,
            },
        ];
        let mut allocations = Vec::new();
        if gpu {
            buffers.push(wire::Buffer {
                name: "engram_1_requests".into(),
                dtype: "int64".into(),
                shape: vec![tokens * staged_heads + 1],
                strides: vec![1],
                nbytes: (tokens * staged_heads + 1) * 8,
                reference: Some(wire::Reference {
                    allocation: "host-0".into(),
                    offset: 0,
                }),
            });
            allocations.push(super::super::format::Allocation {
                name: "host-0".into(),
                nbytes: ((tokens * staged_heads + 1) * 8) as usize,
                alignment: 4096,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: None,
                memory: Memory::MappedHost,
                sizing: None,
            });
        }
        let mut input_bindings = Vec::new();
        if !gpu {
            input_bindings.push(wire::InputBinding {
                buffer_name: "engram_1_hashes".into(),
                host_offset: 0,
                nbytes: tokens * staged_heads * 8,
            });
        }
        let core = Core {
            resources: Default::default(),
            architecture: [12, 0],
            allocations,
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: Some(wire::Execution {
                grammar_delivery: None,
                abi_version: 1,
                completion_token_capacity: 8,
                max_active: 1,
                input_frame_bytes: 64,
                buffers,
                graphs: vec![wire::ExecutionGraph {
                    name: "decode128".into(),
                    kind: "decode".into(),
                    batch_capacity: 128,
                    token_capacity: 1,
                    packed_token_capacity: 128,
                    input_bindings,
                    ..Default::default()
                }],
                tuning_graphs: vec![],
                persistent_workers: vec![],
                async_transfers: vec![],
            }),
            context: Default::default(),
            strided_initializers: vec![],
            external_extents: vec![],
            events: vec!["engram_1_ready".into()],
        };
        (catalog, core)
    }

    #[test]
    fn partitioned_gpu_tables_accept_both_legacy_and_compact_local_head_staging() {
        let archive = StubFiles::new();
        let (legacy_catalog, legacy_core) = decode_fixture(4, 24, true, true);
        let legacy = decode(legacy_catalog, &archive, &[legacy_core], 0, 4).unwrap();
        assert_eq!(legacy.tables[0].heads, 24);
        assert!(!legacy.tables[0].per_rank);
        let legacy_staging = crate::engram::staging_bytes(&legacy, 16384, 1).unwrap();

        let (compact_catalog, compact_core) = decode_fixture(4, 6, true, true);
        let compact = decode(compact_catalog, &archive, &[compact_core], 0, 4).unwrap();
        assert_eq!(compact.tables[0].heads, 6);
        assert!(compact.tables[0].per_rank);
        let compact_staging = crate::engram::staging_bytes(&compact, 16384, 1).unwrap();
        // 4x fewer staged payload bytes per frame (99.0 MiB -> 24.75 MiB at 16,384 tokens).
        assert_eq!(legacy_staging, 2 * (103_809_024 + 4));
        assert_eq!(compact_staging, 2 * (25_952_256 + 4));

        for bad_heads in [0, 12] {
            let (bad_catalog, bad_core) = decode_fixture(4, bad_heads, true, true);
            assert!(
                decode(bad_catalog, &archive, &[bad_core], 0, 4).is_err(),
                "expected rejection for bad_heads={bad_heads}"
            );
        }

        // Compact shared unpartitioned GPU tables accept local-head staging (`per_rank = true`);
        // host-hashed tables still require all 24 canonical heads.
        let (unpart_catalog, unpart_core) = decode_fixture(4, 6, false, true);
        let unpart = decode(unpart_catalog, &archive, &[unpart_core], 0, 4).unwrap();
        assert_eq!(unpart.tables[0].heads, 6);
        assert!(unpart.tables[0].per_rank);
        let (host_catalog, host_core) = decode_fixture(4, 6, false, false);
        assert!(decode(host_catalog, &archive, &[host_core], 0, 1).is_err());
    }

    #[test]
    fn prefetch_mailbox_validation_enforces_workspace_bound_and_rank_uniformity() {
        let archive = StubFiles::new();
        let make = |prefetch_len: u64| {
            let (mut catalog, mut core) = decode_fixture(4, 6, true, true);
            catalog.tables[0].prefetch_buffer = "engram_1_prefetch".into();
            core.allocations.push(super::super::format::Allocation {
                name: "prefetch_host".into(),
                nbytes: (prefetch_len * 8) as usize,
                alignment: 4096,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: None,
                memory: Memory::MappedHost,
                sizing: None,
            });
            core.execution.as_mut().unwrap().buffers.push(wire::Buffer {
                name: "engram_1_prefetch".into(),
                dtype: "int64".into(),
                shape: vec![prefetch_len],
                strides: vec![1],
                nbytes: prefetch_len * 8,
                reference: Some(wire::Reference {
                    allocation: "prefetch_host".into(),
                    offset: 0,
                }),
            });
            (catalog, core)
        };
        // Fixture has tokens = 128, staged_heads = 6 -> max_staged_rows = 768 -> max len = 770.
        let (ok_cat, ok_core) = make(770);
        let decoded = decode(ok_cat, &archive, &[ok_core], 0, 4).unwrap();
        assert_eq!(
            decoded.tables[0].prefetch,
            Some(("engram_1_prefetch".into(), 768))
        );
        assert_eq!(crate::engram::prefetch_queue_bytes(&decoded, 1).unwrap(), 768 * 8);
        assert_eq!(crate::engram::prefetch_queue_bytes(&decoded, 4).unwrap(), 768 * 4 * 8);

        // Below minimum (3) and above workspace ceiling (max_staged_rows + 2 = 770) must reject.
        for bad_len in [2, 771] {
            let (bad_cat, bad_core) = make(bad_len);
            assert!(
                decode(bad_cat, &archive, &[bad_core], 0, 4).is_err(),
                "expected rejection for prefetch_len={bad_len}"
            );
        }

        // Different prefetch capacities across ranks must reject.
        let (cat_a, core_a) = make(100);
        let (_, core_b) = make(200);
        assert!(decode(cat_a, &archive, &[core_a, core_b], 0, 4).is_err());
    }

    #[test]
    fn mailbox_validation_rejects_u64_byte_length_overflow_and_allocation_overrun() {
        let archive = StubFiles::new();
        // shape[0] = (1 << 61) + 1 wraps `shape[0] * 8` to 8; shape[0] = 1 << 61 wraps to 0.
        for (bad_shape, wrapped_nbytes) in [((1u64 << 61) + 1, 8u64), (1u64 << 61, 0u64)] {
            let (catalog, mut core) = decode_fixture(4, 6, true, true);
            let mailbox = core
                .execution
                .as_mut()
                .unwrap()
                .buffers
                .iter_mut()
                .find(|b| b.name == "engram_1_requests")
                .unwrap();
            mailbox.shape = vec![bad_shape];
            mailbox.nbytes = wrapped_nbytes;
            assert!(
                decode(catalog, &archive, &[core], 0, 4).is_err(),
                "overflowing mailbox shape {bad_shape} must be rejected"
            );
        }

        // Valid shape/nbytes that overruns its MappedHost allocation via offset must reject.
        let (catalog, mut core) = decode_fixture(4, 6, true, true);
        let mailbox = core
            .execution
            .as_mut()
            .unwrap()
            .buffers
            .iter_mut()
            .find(|b| b.name == "engram_1_requests")
            .unwrap();
        mailbox.reference.as_mut().unwrap().offset = 8;
        assert!(decode(catalog, &archive, &[core], 0, 4).is_err());
    }

    #[test]
    fn scored_prefill_graphs_participate_in_capacity_and_hash_binding_validation() {
        let archive = StubFiles::new();
        // Host-hashed catalog containing only scored_prefill must be accepted when bound...
        let (catalog, mut core) = decode_fixture(1, 24, false, false);
        core.execution.as_mut().unwrap().graphs[0].kind = "scored_prefill".into();
        assert!(decode(catalog, &archive, &[core], 0, 1).is_ok());

        // ...and rejected if the scored_prefill graph lacks its hash input binding.
        let (catalog, mut missing_binding) = decode_fixture(1, 24, false, false);
        missing_binding.execution.as_mut().unwrap().graphs[0].kind = "scored_prefill".into();
        missing_binding.execution.as_mut().unwrap().graphs[0]
            .input_bindings
            .clear();
        assert!(decode(catalog, &archive, &[missing_binding], 0, 1).is_err());

        // A scored_prefill graph wider than decode must increase the required staging capacity.
        let (gpu_cat, mut gpu_core) = decode_fixture(4, 6, true, true);
        gpu_core
            .execution
            .as_mut()
            .unwrap()
            .graphs
            .push(wire::ExecutionGraph {
                name: "scored_prefill256".into(),
                kind: "scored_prefill".into(),
                batch_capacity: 1,
                token_capacity: 256,
                packed_token_capacity: 256,
                input_bindings: vec![],
                ..Default::default()
            });
        // Fixture buffers are sized for 128 tokens, so adding a 256-token scored_prefill must reject.
        assert!(decode(gpu_cat, &archive, &[gpu_core], 0, 4).is_err());
    }

    #[test]
    fn bf16_identity_single_plane_decodes_and_enforces_strict_contract() {
        let archive = StubFiles::new();
        let rows = 64u64;
        let width = 8960u32;
        let row_bytes = width as u64 * 2;
        let make = || {
            let table = wire::EngramTable {
                layer: 0,
                rows,
                embedding_width: width,
                scale_block: 0,
                weights: Some(wire::Span {
                    offset: 0,
                    nbytes: rows * row_bytes,
                    ..Default::default()
                }),
                scales: None,
                hash: Some(wire::EngramHash {
                    method: wire::engram_hash::Method::Identity as i32,
                    ..Default::default()
                }),
                weight_buffer: "ple_weights".into(),
                scale_buffer: String::new(),
                hash_buffer: "ple_hashes".into(),
                request_buffer: "ple_requests".into(),
                prefetch_buffer: "ple_prefetch".into(),
                ready_event: "ple_ready".into(),
                encoding: wire::engram_table::Encoding::Bf16 as i32,
                global_scale: 0.0,
                ..Default::default()
            };
            let catalog = wire::Engram {
                token_map: vec![],
                pad_token_id: 0,
                compressed_vocabulary: rows as u32,
                tables: vec![table],
            };
            let core = Core {
                resources: Default::default(),
                architecture: [12, 0],
                allocations: vec![
                    super::super::format::Allocation {
                        name: "requests_alloc".into(),
                        nbytes: (128 + 1) * 8,
                        alignment: 4096,
                        file: None,
                        data_spans: vec![],
                        sources: vec![],
                        relocations: vec![],
                        address: None,
                        memory: Memory::MappedHost,
                        sizing: None,
                    },
                    super::super::format::Allocation {
                        name: "prefetch_alloc".into(),
                        nbytes: (128 + 2) * 8,
                        alignment: 4096,
                        file: None,
                        data_spans: vec![],
                        sources: vec![],
                        relocations: vec![],
                        address: None,
                        memory: Memory::MappedHost,
                        sizing: None,
                    },
                ],
                strided_initializers: vec![],
                modules: vec![],
                functions: vec![],
                graphs: vec![],
                reservations: vec![],
                execution: Some(wire::Execution {
                    grammar_delivery: None,
                    abi_version: 1,
                    completion_token_capacity: 8,
                    max_active: 1,
                    input_frame_bytes: 64,
                    buffers: vec![
                        wire::Buffer {
                            name: "ple_hashes".into(),
                            dtype: "int64".into(),
                            shape: vec![128, 1],
                            strides: vec![1, 1],
                            nbytes: 128 * 8,
                            reference: None,
                        },
                        wire::Buffer {
                            name: "ple_weights".into(),
                            dtype: "uint8".into(),
                            shape: vec![128, row_bytes],
                            strides: vec![row_bytes, 1],
                            nbytes: 128 * row_bytes,
                            reference: None,
                        },
                        wire::Buffer {
                            name: "ple_requests".into(),
                            dtype: "int64".into(),
                            shape: vec![129],
                            strides: vec![1],
                            nbytes: 129 * 8,
                            reference: Some(wire::Reference {
                                allocation: "requests_alloc".into(),
                                offset: 0,
                            }),
                        },
                        wire::Buffer {
                            name: "ple_prefetch".into(),
                            dtype: "int64".into(),
                            shape: vec![130],
                            strides: vec![1],
                            nbytes: 130 * 8,
                            reference: Some(wire::Reference {
                                allocation: "prefetch_alloc".into(),
                                offset: 0,
                            }),
                        },
                    ],
                    graphs: vec![wire::ExecutionGraph {
                        name: "prefill128".into(),
                        kind: "prefill".into(),
                        batch_capacity: 1,
                        token_capacity: 128,
                        packed_token_capacity: 128,
                        ..Default::default()
                    }],
                    tuning_graphs: vec![],
                    persistent_workers: vec![],
                    async_transfers: vec![],
                }),
                context: Default::default(),
                events: vec!["ple_ready".into()],
                external_extents: vec![],
            };
            (catalog, core)
        };

        let (catalog, core) = make();
        let decoded = decode(catalog.clone(), &archive, &[core], 0, 1).unwrap();
        assert_eq!(decoded.tables.len(), 1);
        assert_eq!(decoded.tables[0].heads, 1);
        assert_eq!(decoded.tables[0].planes.weights.row_bytes, row_bytes as usize);
        assert!(decoded.tables[0].planes.scales.is_none());
        assert!(decoded.tables[0].scales.is_none());
        assert_eq!(
            decoded.tables[0].prefetch,
            Some(("ple_prefetch".into(), 128))
        );

        let index = wire::ModelIndex {
            ranks: vec![wire::BundleIndex::default()],
            engram: Some(catalog),
            ..Default::default()
        };
        assert_eq!(spans(&index, Some(0)).unwrap().len(), 1);

        for (bad, needle) in [
            (0, "invalid Engram table encoding or bindings"),
            (1, "invalid n-gram encoding or global scale"),
            (2, "cannot carry scale bindings"),
            (3, "cannot carry scale bindings"),
            (4, "invalid identity Engram geometry"),
            (5, "invalid n-gram encoding or global scale"),
            (6, "invalid identity Engram geometry"),
        ] {
            let (mut cat, core) = make();
            match bad {
                0 => cat.tables[0].scale_block = 16,
                1 => cat.tables[0].global_scale = 1.0,
                2 => cat.tables[0].scale_buffer = "ple_scales".into(),
                3 => cat.tables[0].scales = Some(wire::Span { nbytes: 8, ..Default::default() }),
                4 => cat.tables[0].hash.as_mut().unwrap().primes = vec![61],
                5 => cat.tables[0].global_scale = -0.0,
                _ => cat.compressed_vocabulary = 32,
            }
            let err = decode(cat, &archive, &[core], 0, 1).unwrap_err().to_string();
            assert!(err.contains(needle), "bad={bad}: expected {needle:?}, got {err:?}");
        }

        let (mut pcat, pcore) = make();
        let half_rows = rows / 2;
        let half_bytes = half_rows * row_bytes;
        pcat.tables[0].weights = None;
        pcat.tables[0].shards = vec![
            wire::EngramTableShard {
                rank: 0,
                first_row: 0,
                rows: half_rows,
                weights: Some(wire::Span {
                    offset: 0,
                    nbytes: half_bytes,
                    ..Default::default()
                }),
                scales: None,
            },
            wire::EngramTableShard {
                rank: 1,
                first_row: half_rows,
                rows: half_rows,
                weights: Some(wire::Span {
                    offset: half_bytes,
                    nbytes: half_bytes,
                    ..Default::default()
                }),
                scales: None,
            },
        ];
        assert!(validate_shards(&pcat.tables[0], 2, false).is_ok());
        for rank in 0..2 {
            let decoded = decode(pcat.clone(), &archive, std::slice::from_ref(&pcore), rank, 2).unwrap();
            assert_eq!(decoded.tables[0].partition, Some(rank));
            assert_eq!(decoded.tables[0].planes.weights.nbytes, half_bytes as usize);
            assert!(decoded.tables[0].planes.scales.is_none());
            let pindex = wire::ModelIndex {
                ranks: vec![wire::BundleIndex::default(); 2],
                engram: Some(pcat.clone()),
                ..Default::default()
            };
            let rank_spans = spans(&pindex, Some(rank)).unwrap();
            assert_eq!(rank_spans.len(), 1);
            assert_eq!(rank_spans[0].0, Some(rank));
        }

        // Identical shard spans on two ranks must remain distinct delivery groups.
        let mut identical = pcat.clone();
        identical.tables[0].shards[1].weights = identical.tables[0].shards[0].weights.clone();
        let r0 = decode(identical.clone(), &archive, std::slice::from_ref(&pcore), 0, 2).unwrap();
        let r1 = decode(identical, &archive, std::slice::from_ref(&pcore), 1, 2).unwrap();
        assert!(!r0.shares_delivery_with(&r1));

        let mut selective = pcat.clone();
        selective.tables[0].shards[1].weights = None;
        assert!(validate_shards(&selective.tables[0], 2, false).is_ok());
        assert!(decode(selective, &archive, std::slice::from_ref(&pcore), 0, 2).is_ok());

        let mut shard_scales = pcat.clone();
        shard_scales.tables[0].shards[0].scales = Some(wire::Span { nbytes: 8, ..Default::default() });
        assert!(validate_shards(&shard_scales.tables[0], 2, false).unwrap_err().to_string().contains("cannot carry scales"));
        assert!(decode(shard_scales, &archive, std::slice::from_ref(&pcore), 0, 2).unwrap_err().to_string().contains("cannot carry scales"));

        let mut shard_bad_size = pcat;
        shard_bad_size.tables[0].shards[1].weights.as_mut().unwrap().nbytes -= row_bytes;
        assert!(decode(shard_bad_size, &archive, &[pcore], 1, 2).unwrap_err().to_string().contains("payload geometry mismatch"));
    }

    #[test]
    fn nvfp4_tables_accept_width_128_and_160_and_reject_unaligned_widths() {
        let archive = StubFiles::new();
        let make = |width: u32, row_bytes: u64, scale_bytes: u64| {
            let (mut catalog, mut core) = decode_fixture(1, 24, false, false);
            let total_rows = catalog.tables[0].rows;
            let tokens = 128u64;
            let heads = 24u64;
            let table = &mut catalog.tables[0];
            table.encoding = wire::engram_table::Encoding::Nvfp4E4m3Global as i32;
            table.embedding_width = width;
            table.scale_block = 16;
            table.global_scale = 0.001;
            table.weights = Some(wire::Span {
                offset: 0,
                nbytes: total_rows * row_bytes,
                ..Default::default()
            });
            table.scales = Some(wire::Span {
                offset: total_rows * row_bytes,
                nbytes: total_rows * scale_bytes,
                ..Default::default()
            });
            let buffers = &mut core.execution.as_mut().unwrap().buffers;
            let w = buffers.iter_mut().find(|b| b.name == "engram_1_weights").unwrap();
            w.shape = vec![tokens * heads, row_bytes];
            w.strides = vec![row_bytes, 1];
            w.nbytes = tokens * heads * row_bytes;
            let s = buffers.iter_mut().find(|b| b.name == "engram_1_scales").unwrap();
            s.shape = vec![tokens * heads, scale_bytes];
            s.strides = vec![scale_bytes, 1];
            s.nbytes = tokens * heads * scale_bytes;
            (catalog, core)
        };

        for (width, row_bytes, scale_bytes) in [(128u32, 64u64, 8u64), (160, 80, 10)] {
            let (catalog, core) = make(width, row_bytes, scale_bytes);
            let decoded = decode(catalog, &archive, &[core], 0, 1).unwrap();
            assert_eq!(decoded.tables[0].planes.weights.row_bytes, row_bytes as usize);
            assert_eq!(decoded.tables[0].planes.scales.as_ref().unwrap().row_bytes, scale_bytes as usize);
        }

        for bad_width in [0u32, 8, 120] {
            let (catalog, core) = make(bad_width, 64, 8);
            assert!(
                decode(catalog, &archive, &[core], 0, 1).is_err(),
                "expected rejection for bad_width={bad_width}"
            );
        }
    }

    #[test]
    fn fp8_global_single_plane_tables_decode_shared_and_partitioned() {
        let archive = StubFiles::new();
        let make = |global_scale: f32, width: u32, partitioned: bool| {
            let (mut catalog, mut core) = decode_fixture(if partitioned { 2 } else { 1 }, 16, partitioned, true);
            let total_rows = catalog.tables[0].rows;
            let tokens = 128u64;
            let heads = 16u64;
            let row_bytes = u64::from(width);
            catalog.token_map.clear();
            catalog.pad_token_id = 0;
            catalog.compressed_vocabulary = 256;
            let table = &mut catalog.tables[0];
            table.encoding = wire::engram_table::Encoding::Fp8E4m3Global as i32;
            table.embedding_width = width;
            table.scale_block = 0;
            table.global_scale = global_scale;
            table.scale_buffer.clear();
            table.scales = None;
            table.hash = Some(wire::EngramHash {
                method: wire::engram_hash::Method::EosXorModulo as i32,
                orders: (2..=3u32).flat_map(|n| [n; 8]).collect(),
                multipliers: vec![1, 3, 5],
                primes: vec![3; 16],
                offsets: vec![0; 16],
            });
            if partitioned {
                let half = total_rows / 2;
                table.weights = None;
                table.shards = vec![
                    wire::EngramTableShard {
                        rank: 0,
                        first_row: 0,
                        rows: half,
                        weights: Some(wire::Span { offset: 0, nbytes: half * row_bytes, ..Default::default() }),
                        scales: None,
                    },
                    wire::EngramTableShard {
                        rank: 1,
                        first_row: half,
                        rows: total_rows - half,
                        weights: Some(wire::Span { offset: half * row_bytes, nbytes: (total_rows - half) * row_bytes, ..Default::default() }),
                        scales: None,
                    },
                ];
            } else {
                table.weights = Some(wire::Span { offset: 0, nbytes: total_rows * row_bytes, ..Default::default() });
            }
            let buffers = &mut core.execution.as_mut().unwrap().buffers;
            buffers.retain(|b| b.name != "engram_1_scales");
            let w = buffers.iter_mut().find(|b| b.name == "engram_1_weights").unwrap();
            w.shape = vec![tokens * heads, row_bytes];
            w.strides = vec![row_bytes, 1];
            w.nbytes = tokens * heads * row_bytes;
            (catalog, core)
        };

        let (catalog, core) = make(0.125, 128, false);
        let decoded = decode(catalog, &archive, &[core], 0, 1).unwrap();
        assert_eq!(decoded.tables[0].planes.weights.row_bytes, 128);
        assert!(decoded.tables[0].planes.scales.is_none());

        let (pcat, pcore) = make(0.125, 128, true);
        let pdec = decode(pcat, &archive, &[pcore], 1, 2).unwrap();
        assert_eq!(pdec.tables[0].planes.weights.row_bytes, 128);
        assert!(pdec.tables[0].planes.scales.is_none());

        for bad_scale in [0.0f32, -0.5, f32::NAN, f32::INFINITY] {
            let (bad_cat, bad_core) = make(bad_scale, 128, false);
            assert!(
                decode(bad_cat, &archive, &[bad_core], 0, 1).is_err(),
                "expected rejection for global_scale={bad_scale}"
            );
        }
    }

    #[test]
    fn multi_segment_shards_per_rank_validate_and_decode_for_tp1_and_tp2() {
        let archive = StubFiles::new();
        let make_multi = |world: usize, shard_ranks: [u32; 4]| {
            let heads = if world == 1 { 24u64 } else { 24u64 / world as u64 };
            let (mut catalog, core) = decode_fixture(world, heads, true, true);
            let total_rows = catalog.tables[0].rows;
            let chunk_rows = total_rows / 4;
            let row_bytes = 256u64;
            let scale_bytes = 8u64;
            let table = &mut catalog.tables[0];
            table.weights = None;
            table.scales = None;
            let mut cursor = 0u64;
            table.shards = shard_ranks
                .into_iter()
                .enumerate()
                .map(|(i, rank)| {
                    let rows = if i == 3 {
                        total_rows - cursor
                    } else {
                        chunk_rows
                    };
                    let shard = wire::EngramTableShard {
                        rank,
                        first_row: cursor,
                        rows,
                        weights: Some(wire::Span {
                            offset: cursor * row_bytes,
                            nbytes: rows * row_bytes,
                            ..Default::default()
                        }),
                        scales: Some(wire::Span {
                            offset: total_rows * row_bytes + cursor * scale_bytes,
                            nbytes: rows * scale_bytes,
                            ..Default::default()
                        }),
                    };
                    cursor += rows;
                    shard
                })
                .collect();
            (catalog, core)
        };

        // TP1 with 4 canonical shards all assigned to rank 0 keeps all 24 uncompacted heads.
        let (tp1_cat, tp1_core) = make_multi(1, [0, 0, 0, 0]);
        assert!(validate_shards(&tp1_cat.tables[0], 1, true).is_ok());
        assert!(validate_shards(&tp1_cat.tables[0], 2, true).is_err());
        let tp1_decoded = decode(tp1_cat.clone(), &archive, &[tp1_core], 0, 1).unwrap();
        assert_eq!(tp1_decoded.tables[0].heads, 24);
        assert_eq!(tp1_decoded.tables[0].planes.weights.segments.len(), 4);
        assert_eq!(
            tp1_decoded.tables[0].planes.weights.nbytes,
            tp1_cat.tables[0].rows as usize * 256
        );
        assert_eq!(
            tp1_decoded.tables[0].planes.scales.as_ref().unwrap().segments.len(),
            4
        );
        let tp1_index = wire::ModelIndex {
            ranks: vec![wire::BundleIndex::default(); 1],
            engram: Some(tp1_cat),
            ..Default::default()
        };
        let tp1_spans = spans(&tp1_index, Some(0)).unwrap();
        assert_eq!(tp1_spans.len(), 8);

        // TP2 with 2 canonical shards per rank splits compactly into 12 heads and 2 segments/rank.
        let (tp2_cat, tp2_core) = make_multi(2, [0, 0, 1, 1]);
        assert!(validate_shards(&tp2_cat.tables[0], 2, true).is_ok());
        for rank in 0..2 {
            let decoded = decode(
                tp2_cat.clone(),
                &archive,
                std::slice::from_ref(&tp2_core),
                rank,
                2,
            )
            .unwrap();
            assert_eq!(decoded.tables[0].heads, 12);
            assert_eq!(decoded.tables[0].partition, Some(rank));
            assert_eq!(decoded.tables[0].planes.weights.segments.len(), 2);
            assert_eq!(
                decoded.tables[0].planes.scales.as_ref().unwrap().segments.len(),
                2
            );
            let tp2_index = wire::ModelIndex {
                ranks: vec![wire::BundleIndex::default(); 2],
                engram: Some(tp2_cat.clone()),
                ..Default::default()
            };
            let rank_spans = spans(&tp2_index, Some(rank)).unwrap();
            assert_eq!(rank_spans.len(), 4);
            assert!(rank_spans.iter().all(|(owner, _)| *owner == Some(rank)));
        }

        // Rank-selective copy: omitting both shards of rank 1 succeeds, omitting only one fails.
        let mut selective = tp2_cat.clone();
        for idx in [2, 3] {
            selective.tables[0].shards[idx].weights = None;
            selective.tables[0].shards[idx].scales = None;
        }
        assert!(validate_shards(&selective.tables[0], 2, true).is_ok());
        assert!(decode(selective.clone(), &archive, std::slice::from_ref(&tp2_core), 0, 2).is_ok());
        assert!(decode(selective.clone(), &archive, std::slice::from_ref(&tp2_core), 1, 2).is_err());

        let mut partial_missing = tp2_cat;
        partial_missing.tables[0].shards[3].weights = None;
        partial_missing.tables[0].shards[3].scales = None;
        assert!(validate_shards(&partial_missing.tables[0], 2, true).is_err());
    }

    #[test]
    fn r5_b2_private_mapping_extent_accounts_for_4k_16k_64k_pages_and_preserves_file_layout() {
        let weights = Plane::single(0, 0, 512, 256);
        let scales = Plane::single(0, 0, 16, 8);

        // File I/O layout and local Hybrid accounting stay 4 KiB block-aligned (8 KiB total).
        assert_eq!(weights.resident_bytes().unwrap(), 4096);
        assert_eq!(scales.resident_bytes().unwrap(), 4096);

        // Private anonymous mappings round each plane to the host page size (4 / 16 / 64 KiB).
        for (page_size, expected_pair) in [
            (4096usize, 8 * 1024usize),
            (16384usize, 32 * 1024usize),
            (65536usize, 128 * 1024usize),
        ] {
            let pair = weights
                .private_resident_bytes_for_page_size(page_size)
                .unwrap()
                + scales
                    .private_resident_bytes_for_page_size(page_size)
                    .unwrap();
            assert_eq!(pair, expected_pair, "page_size={page_size}");
        }

        // At the 4,096-entry protocol ceiling, 4,096 short weight+scale slices cost 512 MiB in
        // 64 KiB base pages vs 32 MiB under 4 KiB rounding.
        let slices = crate::engram::remote::MAX_CATALOG_ENTRIES as u64;
        let total_64k = slices
            * (weights.private_resident_bytes_for_page_size(65536).unwrap() as u64
                + scales.private_resident_bytes_for_page_size(65536).unwrap() as u64);
        assert_eq!(total_64k, 512 << 20);
        assert!(crate::engram::private_mapping_extent_for_page_size(0, 4096).is_err());
        assert!(crate::engram::private_mapping_extent_for_page_size(4096, 0).is_err());
        assert!(crate::engram::private_mapping_extent_for_page_size(4096, 6000).is_err());
        assert!(
            crate::engram::private_mapping_extent_for_page_size(usize::MAX, 65536).is_err()
        );
    }

    #[test]
    fn r5_b2_server_memory_admission_fails_closed_and_tightens_under_cgroup_headroom() {
        assert!(
            plan_remote_server_memory_budget(
                64 << 10,
                1,
                1024,
                None,
                None,
                4096,
                Err(invalid("simulated /proc/meminfo error")),
            )
            .is_err()
        );
        assert!(
            plan_remote_server_memory_budget(
                64 << 10,
                1,
                1024,
                None,
                None,
                4096,
                Ok(super::super::memory::MemorySnapshot { free: 0, total: 0 }),
            )
            .is_err()
        );

        let resident = 100 << 20;
        let one_row = 4096;
        let tight_ok = plan_remote_server_memory_budget(
            resident,
            4,
            one_row,
            None,
            None,
            4096,
            Ok(super::super::memory::MemorySnapshot {
                free: resident + (8 << 20),
                total: 256 << 20,
            }),
        )
        .unwrap();
        assert_eq!(tight_ok.verify_buffer_bytes, super::super::protection::CHUNK as u64);
        assert!(tight_ok.effective_max_connections < crate::engram::remote::DEFAULT_MAX_CONNECTIONS);
        assert!(tight_ok.effective_max_connections >= 1);
        assert!(
            tight_ok.working_response_allowance_bytes >= (4 << 20)
                && tight_ok.working_response_allowance_bytes < (6 << 20),
            "tight cgroup must clamp working allowance to remaining headroom: {tight_ok:?}"
        );
        assert!(tight_ok.required_peak_bytes <= resident + (8 << 20));

        let explicit_err = plan_remote_server_memory_budget(
            resident,
            4,
            one_row,
            Some(256),
            None,
            4096,
            Ok(super::super::memory::MemorySnapshot {
                free: resident + (8 << 20),
                total: 256 << 20,
            }),
        )
        .unwrap_err()
        .to_string();
        assert!(explicit_err.contains("requested --max-connections 256"), "{explicit_err}");

        let grace_err = plan_remote_server_memory_budget(
            resident,
            4,
            one_row,
            Some(256),
            None,
            65536,
            Ok(super::super::memory::MemorySnapshot {
                free: resident + (30 << 20),
                total: 256 << 20,
            }),
        )
        .unwrap_err()
        .to_string();
        assert!(grace_err.contains("65536-byte pages"), "{grace_err}");
        let grace_clamped = plan_remote_server_memory_budget(
            resident,
            4,
            one_row,
            None,
            None,
            65536,
            Ok(super::super::memory::MemorySnapshot {
                free: resident + (30 << 20),
                total: 256 << 20,
            }),
        )
        .unwrap();
        assert!(
            grace_clamped.effective_max_connections < 256
                && grace_clamped.effective_max_connections > 1
                && grace_clamped.required_peak_bytes <= resident + (30 << 20),
            "64 KiB default must clamp within 30 MiB headroom: {grace_clamped:?}"
        );

        let err = plan_remote_server_memory_budget(
            resident,
            4,
            one_row,
            None,
            None,
            4096,
            Ok(super::super::memory::MemorySnapshot {
                free: resident + (5 << 20),
                total: 256 << 20,
            }),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("exceeding available host/cgroup RAM"), "{err}");

        let ample = plan_remote_server_memory_budget(
            resident,
            4,
            one_row,
            None,
            None,
            4096,
            Ok(super::super::memory::MemorySnapshot {
                free: 8 << 30,
                total: 16 << 30,
            }),
        )
        .unwrap();
        assert_eq!(ample.effective_max_connections, crate::engram::remote::DEFAULT_MAX_CONNECTIONS);
        assert_eq!(
            ample.working_response_allowance_bytes,
            crate::engram::remote::MAX_AGGREGATE_RESPONSE_BYTES as u64
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn r6_b2_helios_checked_snapshot_rejects_broken_v1_and_v2_cgroups_before_bind() {
        let base = std::env::temp_dir().join(format!("helios-r6-b2-cgroup-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let resident = 512 * mib;

        let v2_root = base.join("v2");
        let v2_parent = v2_root.join("slice");
        let v2_leaf = v2_parent.join("leaf");
        std::fs::create_dir_all(&v2_leaf).unwrap();
        std::fs::write(v2_root.join("cgroup.controllers"), "memory\n").unwrap();
        std::fs::write(v2_parent.join("cgroup.controllers"), "memory\n").unwrap();
        std::fs::write(v2_leaf.join("cgroup.controllers"), "memory\n").unwrap();
        std::fs::write(v2_leaf.join("memory.max"), "max\n").unwrap();
        std::fs::write(v2_parent.join("memory.max"), format!("{gib}\n")).unwrap();
        std::fs::write(v2_parent.join("memory.current"), format!("{}\n", 960 * mib)).unwrap();
        let proc_v2 = base.join("proc_v2");
        std::fs::write(&proc_v2, "0::/slice/leaf\n").unwrap();

        let snap = super::super::memory::host_ram_snapshot_checked_from_cgroup_at(
            32 * gib,
            64 * gib,
            &proc_v2,
            &v2_root,
        )
        .unwrap();
        assert_eq!((snap.free, snap.total), (64 * mib, gib));
        assert!(
            plan_remote_server_memory_budget(resident, 1, 287, None, None, 4096, Ok(snap)).is_err()
        );

        std::fs::remove_file(v2_parent.join("memory.current")).unwrap();
        let err_snap = super::super::memory::host_ram_snapshot_checked_from_cgroup_at(
            32 * gib,
            64 * gib,
            &proc_v2,
            &v2_root,
        );
        assert!(err_snap.is_err());
        assert!(
            plan_remote_server_memory_budget(resident, 1, 287, None, None, 4096, err_snap).is_err()
        );

        std::fs::write(v2_parent.join("memory.current"), "bogus\n").unwrap();
        let bad_snap = super::super::memory::host_ram_snapshot_checked_from_cgroup_at(
            32 * gib,
            64 * gib,
            &proc_v2,
            &v2_root,
        );
        assert!(
            plan_remote_server_memory_budget(resident, 1, 287, None, None, 4096, bad_snap).is_err()
        );

        std::fs::write(v2_parent.join("memory.max"), "0\n").unwrap();
        let zero_snap = super::super::memory::host_ram_snapshot_checked_from_cgroup_at(
            32 * gib,
            64 * gib,
            &proc_v2,
            &v2_root,
        );
        assert!(
            plan_remote_server_memory_budget(resident, 1, 287, None, None, 4096, zero_snap).is_err()
        );

        std::fs::write(v2_parent.join("memory.max"), "max\n").unwrap();
        std::fs::remove_file(v2_parent.join("memory.current")).unwrap();
        let unb_snap = super::super::memory::host_ram_snapshot_checked_from_cgroup_at(
            32 * gib,
            64 * gib,
            &proc_v2,
            &v2_root,
        );
        assert!(
            plan_remote_server_memory_budget(resident, 1, 287, None, None, 4096, unb_snap).is_ok()
        );

        let v1_base = base.join("v1");
        let v1_root = v1_base.join("memory");
        let v1_parent = v1_root.join("grp");
        let v1_leaf = v1_parent.join("leaf");
        std::fs::create_dir_all(&v1_leaf).unwrap();
        let proc_v1 = base.join("proc_v1");
        std::fs::write(&proc_v1, "4:memory:/grp/leaf\n").unwrap();
        std::fs::write(v1_root.join("memory.limit_in_bytes"), "9223372036854771712\n").unwrap();
        std::fs::write(v1_leaf.join("memory.limit_in_bytes"), "9223372036854771712\n").unwrap();
        std::fs::write(v1_parent.join("memory.limit_in_bytes"), format!("{gib}\n")).unwrap();
        let v1_missing = super::super::memory::host_ram_snapshot_checked_from_cgroup_at(
            32 * gib,
            64 * gib,
            &proc_v1,
            &v1_base,
        );
        assert!(
            plan_remote_server_memory_budget(resident, 1, 287, None, None, 4096, v1_missing)
                .is_err()
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn b4_page_table_and_handler_headroom_rejects_64g_8mib_tight_snapshot_and_fits_realistic_controls() {
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let resident = 64 * gib;

        let tight_err = plan_remote_server_memory_budget(
            resident,
            4,
            287,
            None,
            Some(256),
            4096,
            Ok(super::super::memory::MemorySnapshot {
                free: resident + 8 * mib,
                total: 128 * gib,
            }),
        )
        .unwrap_err()
        .to_string();
        assert!(
            tight_err.contains("page tables") && tight_err.contains("exceeding available host/cgroup RAM"),
            "64 GiB @ 4 KiB with 8 MiB headroom must reject for page tables, got: {tight_err}"
        );

        let fit_4k = plan_remote_server_memory_budget(
            resident,
            4,
            287,
            None,
            Some(256),
            4096,
            Ok(super::super::memory::MemorySnapshot {
                free: resident + 160 * mib,
                total: 128 * gib,
            }),
        )
        .unwrap();
        assert!(
            fit_4k.page_table_bytes >= 128 * mib,
            "64 GiB @ 4 KiB must reserve >= 128 MiB page tables, got {}",
            fit_4k.page_table_bytes
        );
        assert!(fit_4k.required_peak_bytes <= resident + 160 * mib);

        assert!(
            plan_remote_server_memory_budget(
                resident,
                4,
                287,
                None,
                Some(256),
                4096,
                Ok(super::super::memory::MemorySnapshot {
                    free: resident + 32 * mib,
                    total: 128 * gib,
                }),
            )
            .is_err()
        );
        let fit_64k = plan_remote_server_memory_budget(
            resident,
            4,
            287,
            None,
            Some(256),
            65536,
            Ok(super::super::memory::MemorySnapshot {
                free: resident + 32 * mib,
                total: 128 * gib,
            }),
        )
        .unwrap();
        assert!(
            fit_64k.page_table_bytes >= 8 * mib && fit_64k.page_table_bytes < 16 * mib,
            "64 GiB @ 64 KiB page tables unexpected: {}",
            fit_64k.page_table_bytes
        );
        assert!(fit_64k.required_peak_bytes <= resident + 32 * mib);
    }
}
