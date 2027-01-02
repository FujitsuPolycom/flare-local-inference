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
/// encoding, matching [`decode_rank`]. Legacy pre-encoding tables (`Unspecified` with
/// `embedding_width == 0`) use `Fp8E4m3E8m0` width 256.
pub(super) fn table_row_bytes(encoding: i32, embedding_width: u32) -> Result<(u64, Option<u64>)> {
    match wire::engram_table::Encoding::try_from(encoding)
        .map_err(|_| invalid("unknown n-gram encoding"))?
    {
        wire::engram_table::Encoding::Unspecified if embedding_width == 0 => Ok((256, Some(8))),
        wire::engram_table::Encoding::Fp8E4m3E8m0
            if embedding_width > 0 && embedding_width.is_multiple_of(32) =>
        {
            Ok((u64::from(embedding_width), Some(u64::from(embedding_width / 32))))
        }
        wire::engram_table::Encoding::Nvfp4E4m3Global
            if embedding_width > 0 && embedding_width.is_multiple_of(16) =>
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

#[derive(Clone, Copy)]
pub(super) struct PrefetchLayout {
    staged_heads: usize,
    mailbox_len: u64,
    queue_rows: usize,
}

impl PrefetchLayout {
    fn new(
        staged_heads: usize,
        mailbox_len: u64,
        workspace_rows: u64,
        selected_rows: u64,
    ) -> Result<Self> {
        let rows = mailbox_len
            .checked_sub(2)
            .filter(|rows| (1..=workspace_rows).contains(rows))
            .ok_or_else(|| invalid("invalid mapped n-gram prefetch mailbox"))?;
        let queue_rows = usize::try_from(rows.min(selected_rows))
            .map_err(|_| invalid("n-gram prefetch mailbox exceeds host range"))?;
        Ok(Self {
            staged_heads,
            mailbox_len,
            queue_rows,
        })
    }

    fn check_local(self, expected: &mut Option<Self>) -> Result<()> {
        let first = expected.get_or_insert(self);
        if self.staged_heads != first.staged_heads {
            return Err(invalid("ranks declare different Engram staged head widths"));
        }
        if self.mailbox_len != first.mailbox_len {
            return Err(invalid(
                "local ranks declare different n-gram prefetch mailbox lengths",
            ));
        }
        if self.queue_rows != first.queue_rows {
            return Err(invalid(
                "local ranks require different n-gram prefetch queue capacities",
            ));
        }
        Ok(())
    }
}

fn hash_rows(
    hash_buffer: &wire::Buffer,
    gpu: bool,
    world: usize,
    heads: usize,
) -> Result<(usize, u64)> {
    let [_, columns] = hash_buffer.shape.as_slice() else {
        return Err(invalid("invalid Engram buffer layout"));
    };
    let core_heads =
        usize::try_from(*columns).map_err(|_| invalid("invalid Engram staged head width"))?;
    let compact = gpu && world > 1 && heads % world == 0 && core_heads == heads / world;
    if core_heads != heads && !compact {
        return Err(invalid("invalid Engram staged head width"));
    }
    let rows = hash_buffer.shape[0]
        .checked_mul(core_heads as u64)
        .ok_or_else(|| invalid("Engram hash row count overflow"))?;
    Ok((core_heads, rows))
}

pub(super) fn decode_rank<F: super::payload::Files>(
    value: wire::Engram,
    archive: &F,
    core: &Core,
    rank: usize,
    world: usize,
    explicit_consumers: Option<&std::collections::HashSet<&str>>,
    prefetch: &mut [Option<PrefetchLayout>],
) -> Result<Index> {
    decode_with_locations(
        value,
        core,
        rank,
        world,
        explicit_consumers,
        prefetch,
        |span| Ok((archive.source_index(span)?, archive.source(span)?.1)),
    )
}

/// A serving plan needs only the identities and offsets of embedding planes.
/// Opening table readers and allocating staging memory are loader operations.
pub(super) fn decode_with_locations(
    value: wire::Engram,
    core: &Core,
    rank: usize,
    world: usize,
    explicit_consumers: Option<&std::collections::HashSet<&str>>,
    prefetch: &mut [Option<PrefetchLayout>],
    location: impl Fn(&wire::Span) -> Result<(usize, u64)>,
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
    for (i, table) in value.tables.into_iter().enumerate() {
        let gpu = !table.request_buffer.is_empty();
        let encoding = wire::engram_table::Encoding::try_from(table.encoding)
            .map_err(|_| invalid("unknown n-gram encoding"))?;
        let (_width, block, row_bytes, scale_bytes) = match encoding {
            wire::engram_table::Encoding::Fp8E4m3E8m0
                if table.scale_block == 32
                    && table.embedding_width > 0
                    && table.embedding_width.is_multiple_of(32) =>
            {
                let width = table.embedding_width;
                (width, 32u32, width as usize, Some((width / 32) as usize))
            }
            wire::engram_table::Encoding::Nvfp4E4m3Global
                if table.global_scale.is_finite()
                    && table.global_scale > 0.0
                    && table.scale_block == 16
                    && table.embedding_width > 0
                    && table.embedding_width.is_multiple_of(16) =>
            {
                let width = table.embedding_width;
                (width, 16u32, (width / 2) as usize, Some((width / 16) as usize))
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
            wire::engram_table::Encoding::Fp8E4m3E8m0 => {
                return Err(invalid("invalid FP8 n-gram width or scale block"));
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
            wire::engram_hash::Method::XorModulo
                if !value.token_map.is_empty()
                    && matches!(geometry.multipliers.len(), 3 | 4) =>
            {
                let order = geometry.multipliers.len();
                (Some(order), (order - 1) * 8)
            }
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
        let make_plane = |segments: &[(u64, Option<wire::Span>)], row_bytes: usize| -> Result<Plane> {
            let mut built = Vec::with_capacity(segments.len());
            for (stored_rows, span) in segments {
                let span = span
                    .as_ref()
                    .ok_or_else(|| invalid("Engram table lacks a payload plane"))?;
                if stored_rows.checked_mul(row_bytes as u64) != Some(span.nbytes) {
                    return Err(invalid("Engram payload geometry mismatch"));
                }
                let (file, offset) = location(span)?;
                built.push(PlaneSegment {
                    file,
                    offset,
                    nbytes: usize::try_from(span.nbytes)
                        .map_err(|_| invalid("Engram plane exceeds host range"))?,
                });
            }
            Plane::from_segments(built, row_bytes)
        };
        let (weight_segments, scale_segments): (Vec<_>, Vec<_>) = if table.shards.is_empty() {
            (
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
            let weights = rank_shards
                .iter()
                .map(|shard| (shard.rows, shard.weights.clone()))
                .collect();
            let scales = rank_shards
                .iter()
                .map(|shard| (shard.rows, shard.scales.clone()))
                .collect();
            (weights, scales)
        };
        let planes = Planes {
            weights: make_plane(&weight_segments, row_bytes)?,
            scales: scale_bytes
                .map(|bytes| make_plane(&scale_segments, bytes))
                .transpose()?,
        };
        let (table_heads, queue_rows) = {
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
                .filter(|g| crate::engram::graph_consumes(g, explicit_consumers))
                .map(|g| g.packed_tokens())
                .max()
                .filter(|&tokens| tokens > 0)
                .ok_or_else(|| invalid("Engram catalog lacks consumers"))?;
            let hash_buffer = execution
                .buffers
                .iter()
                .find(|b| b.name == table.hash_buffer)
                .ok_or_else(|| invalid("rank lacks Engram input buffer"))?;
            let (core_heads, mut workspace_rows) = hash_rows(hash_buffer, gpu, world, heads)?;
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
                workspace_rows = workspace_rows.min(buffer.shape[0]);
            }
            let validate_mailbox = |name: &str, min_len: u64, label: &str| {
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
                let request_len = validate_mailbox(
                    &table.request_buffer,
                    min_request_len,
                    "n-gram request mailbox",
                )?;
                workspace_rows = workspace_rows.min(request_len - 1);
            }
            let queue_rows = if has_prefetch {
                let len = validate_mailbox(&table.prefetch_buffer, 3, "n-gram prefetch mailbox")?;
                let layout = PrefetchLayout::new(core_heads, len, workspace_rows, max_staged_rows)?;
                layout.check_local(&mut prefetch[i])?;
                Some(layout.queue_rows)
            } else {
                None
            };
            for graph in execution
                .graphs
                .iter()
                .filter(|g| crate::engram::graph_consumes(g, explicit_consumers))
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
            (core_heads, queue_rows)
        };
        tables.push(Table {
            layer: table.layer,
            planes,
            partition: (!table.shards.is_empty()).then_some(rank),
            heads: table_heads,
            per_rank: table_heads < heads,
            weights: table.weight_buffer,
            scales: has_scales.then_some(table.scale_buffer),
            hashes: table.hash_buffer,
            event: table.ready_event,
            request: gpu.then_some(table.request_buffer),
            prefetch: queue_rows.map(|cap| (table.prefetch_buffer, cap)),
        });
    }
    Ok(Index { tables })
}

#[cfg(test)]
pub(super) fn decode<F: super::payload::Files>(
    value: wire::Engram,
    archive: &F,
    core: &Core,
    rank: usize,
    world: usize,
) -> Result<Index> {
    let mut prefetch = vec![None; value.tables.len()];
    decode_rank(value, archive, core, rank, world, None, &mut prefetch)
}

#[cfg(test)]
pub(super) mod tests {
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

    pub(in crate::runtime_core) struct StubFiles(super::super::archive::PayloadFile);

    impl StubFiles {
        pub(in crate::runtime_core) fn new() -> Self {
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

    pub(in crate::runtime_core) fn xor_modulo_table(
        layer: u32,
        rows_per_head: u64,
        partitioned_world: Option<usize>,
        gpu: bool,
    ) -> wire::EngramTable {
        let total_rows = 24 * rows_per_head;
        let mut table = wire::EngramTable {
            layer,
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
            weight_buffer: format!("engram_{layer}_weights"),
            scale_buffer: format!("engram_{layer}_scales"),
            hash_buffer: format!("engram_{layer}_hashes"),
            ready_event: format!("engram_{layer}_ready"),
            encoding: wire::engram_table::Encoding::Fp8E4m3E8m0 as i32,
            request_buffer: if gpu {
                format!("engram_{layer}_requests")
            } else {
                String::new()
            },
            ..Default::default()
        };
        if let Some(world) = partitioned_world {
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
        table
    }

    pub(in crate::runtime_core) fn engram_stage_buffers(
        layer: u32,
        tokens: u64,
        staged_heads: u64,
    ) -> Vec<wire::Buffer> {
        vec![
            wire::Buffer {
                name: format!("engram_{layer}_weights"),
                dtype: "uint8".into(),
                shape: vec![tokens * staged_heads, 256],
                strides: vec![256, 1],
                nbytes: tokens * staged_heads * 256,
                reference: None,
            },
            wire::Buffer {
                name: format!("engram_{layer}_scales"),
                dtype: "uint8".into(),
                shape: vec![tokens * staged_heads, 8],
                strides: vec![8, 1],
                nbytes: tokens * staged_heads * 8,
                reference: None,
            },
            wire::Buffer {
                name: format!("engram_{layer}_hashes"),
                dtype: "int64".into(),
                shape: vec![tokens, staged_heads],
                strides: vec![staged_heads, 1],
                nbytes: tokens * staged_heads * 8,
                reference: None,
            },
        ]
    }

    fn decode_fixture(world: usize, staged_heads: u64, partitioned: bool, gpu: bool) -> (wire::Engram, Core) {
        let tokens = 128u64;
        let table = xor_modulo_table(1, 4, partitioned.then_some(world), gpu);
        let catalog = wire::Engram {
            token_map: vec![0, 1, 2, 3],
            pad_token_id: 2,
            compressed_vocabulary: 4,
            tables: vec![table],
        };
        let mut buffers = engram_stage_buffers(1, tokens, staged_heads);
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
        let legacy = decode(legacy_catalog, &archive, &legacy_core, 0, 4).unwrap();
        assert_eq!(legacy.tables[0].heads, 24);
        assert!(!legacy.tables[0].per_rank);
        let legacy_staging = crate::engram::staging_bytes(&legacy, 16384, 1).unwrap();

        let (compact_catalog, compact_core) = decode_fixture(4, 6, true, true);
        let compact = decode(compact_catalog, &archive, &compact_core, 0, 4).unwrap();
        assert_eq!(compact.tables[0].heads, 6);
        assert!(compact.tables[0].per_rank);
        let compact_staging = crate::engram::staging_bytes(&compact, 16384, 1).unwrap();
        // 4x fewer staged payload bytes per frame (99.0 MiB -> 24.75 MiB at 16,384 tokens).
        assert_eq!(legacy_staging, 2 * (103_809_024 + 4));
        assert_eq!(compact_staging, 2 * (25_952_256 + 4));

        for bad_heads in [0, 12] {
            let (bad_catalog, bad_core) = decode_fixture(4, bad_heads, true, true);
            assert!(
                decode(bad_catalog, &archive, &bad_core, 0, 4).is_err(),
                "expected rejection for bad_heads={bad_heads}"
            );
        }

        // Compact shared unpartitioned GPU tables accept local-head staging (`per_rank = true`);
        // host-hashed tables still require all 24 canonical heads.
        let (unpart_catalog, unpart_core) = decode_fixture(4, 6, false, true);
        let unpart = decode(unpart_catalog, &archive, &unpart_core, 0, 4).unwrap();
        assert_eq!(unpart.tables[0].heads, 6);
        assert!(unpart.tables[0].per_rank);
        let (host_catalog, host_core) = decode_fixture(4, 6, false, false);
        assert!(decode(host_catalog, &archive, &host_core, 0, 1).is_err());
    }

    #[test]
    fn compact_hash_rows_bound_prefetch_by_local_heads() {
        let (gpu, world, heads) = (true, 4, 8);
        let hash_buffer = wire::Buffer {
            dtype: "int64".into(),
            shape: vec![128, 2],
            strides: vec![2, 1],
            nbytes: 128 * 2 * 8,
            ..Default::default()
        };
        let (core_heads, rows) = hash_rows(&hash_buffer, gpu, world, heads).unwrap();
        assert_eq!((core_heads, rows), (2, 256));
        let selected_rows = 64 * core_heads as u64;
        let check = |len| PrefetchLayout::new(core_heads, len, rows, selected_rows);
        let layout = check(258).unwrap();
        assert_eq!(layout.queue_rows, 128);
        assert!(check(259).is_err());
        assert!(check(1026).is_err());
    }

    #[test]
    fn prefetch_mailbox_validation_enforces_workspace_bound_and_rank_uniformity() {
        let archive = StubFiles::new();
        let with_heads = |prefetch_len: u64, tokens: u64, heads| {
            let (mut catalog, mut core) = decode_fixture(4, heads, true, true);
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
            let execution = core.execution.as_mut().unwrap();
            execution.graphs[0] = wire::ExecutionGraph {
                name: format!("prefill{tokens}"),
                kind: "prefill".into(),
                batch_capacity: 1,
                token_capacity: tokens,
                ..Default::default()
            };
            execution.buffers.push(wire::Buffer {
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
        let make = |len, tokens| with_heads(len, tokens, 6);
        let (ok_cat, ok_core) = make(770, 128);
        let decoded = decode(ok_cat, &archive, &ok_core, 0, 4).unwrap();
        assert_eq!(
            decoded.tables[0].prefetch,
            Some(("engram_1_prefetch".into(), 768))
        );
        assert_eq!(crate::engram::prefetch_queue_bytes(&decoded, 1).unwrap(), 768 * 8);
        assert_eq!(crate::engram::prefetch_queue_bytes(&decoded, 4).unwrap(), 768 * 4 * 8);

        // Keep storage for 128 tokens and six heads, but select only a 64-token prefill.
        for (len, cap) in [(3, 1), (100, 98), (770, 384)] {
            let (catalog, core) = make(len, 64);
            let index = decode(catalog, &archive, &core, 0, 4).unwrap();
            assert_eq!(
                index.tables[0].prefetch,
                Some(("engram_1_prefetch".into(), cap))
            );
            assert_eq!(
                crate::engram::prefetch_queue_bytes(&index, 4).unwrap(),
                cap as u64 * 4 * 8
            );
        }

        let reject = |(catalog, core)| {
            let err = decode(catalog, &archive, &core, 0, 4).unwrap_err();
            assert!(
                err.to_string()
                    .contains("invalid mapped n-gram prefetch mailbox"),
                "{err}"
            );
        };
        for bad_len in [0, 1, 2, 771] {
            reject(make(bad_len, 64));
        }

        for change in 0..5 {
            let (catalog, mut core) = make(770, 64);
            let mailbox = core.execution.as_mut().unwrap().buffers.last_mut().unwrap();
            match change {
                0 => mailbox.dtype = "float64".into(),
                1 => mailbox.shape = vec![770, 1],
                2 => mailbox.strides = vec![2],
                3 => mailbox.nbytes -= 8,
                _ => core.allocations.last_mut().unwrap().memory = Memory::Device,
            }
            reject((catalog, core));
        }

        // Padding in the other bindings cannot enlarge a smaller exported workspace.
        for (name, rows) in [
            ("hashes", 64),
            ("weights", 384),
            ("scales", 384),
            ("requests", 385),
        ] {
            let (catalog, mut core) = make(770, 64);
            let execution = core.execution.as_mut().unwrap();
            let buffer = execution
                .buffers
                .iter_mut()
                .find(|b| b.name.ends_with(name))
                .unwrap();
            buffer.nbytes = buffer.nbytes / buffer.shape[0] * rows;
            buffer.shape[0] = rows;
            reject((catalog, core));
        }

        let pair = |len, tokens_a, tokens_b| {
            let (mut catalog, a) = make(770, tokens_a);
            let (_, b) = make(len, tokens_b);
            catalog.tables[0].shards[1].weights.as_mut().unwrap().offset = 8192;
            let mut prefetch = [None];
            decode_rank(catalog.clone(), &archive, &a, 0, 4, None, &mut prefetch).unwrap();
            decode_rank(catalog, &archive, &b, 1, 4, None, &mut prefetch)
        };
        let second = pair(770, 64, 64).unwrap();
        assert_eq!(second.tables[0].partition, Some(1));
        assert_eq!(second.tables[0].planes.weights.segments[0].offset, 8192);

        // Both ranks clamp to 384 rows, but their physical lengths differ.
        let err = pair(769, 64, 64).unwrap_err();
        assert!(
            err.to_string()
                .contains("different n-gram prefetch mailbox lengths"),
            "{err}"
        );

        // Equal physical mailbox lengths with different selected token capacities must reject
        // regardless of rank slice order.
        for (tok_a, tok_b) in [(64, 128), (128, 64)] {
            let err = pair(770, tok_a, tok_b).unwrap_err();
            assert!(
                err.to_string()
                    .contains("different n-gram prefetch queue capacities"),
                "{err}"
            );
        }

        let (catalog, compact) = make(100, 64);
        let (_, full) = with_heads(100, 64, 24);
        let mut prefetch = [None];
        decode_rank(catalog.clone(), &archive, &compact, 0, 4, None, &mut prefetch).unwrap();
        let err = decode_rank(catalog, &archive, &full, 1, 4, None, &mut prefetch).unwrap_err();
        assert!(
            err.to_string()
                .contains("different Engram staged head widths")
        );

        // Zero-token consuming graphs must not decode to a zero-capacity prefetch queue.
        let (zero_cat, zero_core) = make(770, 0);
        let err = decode(zero_cat, &archive, &zero_core, 0, 4).unwrap_err();
        assert!(
            err.to_string().contains("Engram catalog lacks consumers"),
            "{err}"
        );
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
                decode(catalog, &archive, &core, 0, 4).is_err(),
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
        assert!(decode(catalog, &archive, &core, 0, 4).is_err());
    }

    #[test]
    fn scored_prefill_graphs_participate_in_capacity_and_hash_binding_validation() {
        let archive = StubFiles::new();
        // Host-hashed catalog containing only scored_prefill must be accepted when bound...
        let (catalog, mut core) = decode_fixture(1, 24, false, false);
        core.execution.as_mut().unwrap().graphs[0].kind = "scored_prefill".into();
        assert!(decode(catalog, &archive, &core, 0, 1).is_ok());

        // ...and rejected if the scored_prefill graph lacks its hash input binding.
        let (catalog, mut missing_binding) = decode_fixture(1, 24, false, false);
        missing_binding.execution.as_mut().unwrap().graphs[0].kind = "scored_prefill".into();
        missing_binding.execution.as_mut().unwrap().graphs[0]
            .input_bindings
            .clear();
        assert!(decode(catalog, &archive, &missing_binding, 0, 1).is_err());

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
        assert!(decode(gpu_cat, &archive, &gpu_core, 0, 4).is_err());
    }

    fn bf16_identity_fixture(
        width: u32,
        prefix: &str,
        tokens: u64,
        with_prefetch: bool,
        graphs: Vec<wire::ExecutionGraph>,
    ) -> (wire::Engram, Core) {
        let rows = 64u64;
        let row_bytes = width as u64 * 2;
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
            weight_buffer: format!("{prefix}_weights"),
            scale_buffer: String::new(),
            hash_buffer: format!("{prefix}_hashes"),
            request_buffer: format!("{prefix}_requests"),
            prefetch_buffer: if with_prefetch {
                format!("{prefix}_prefetch")
            } else {
                String::new()
            },
            ready_event: format!("{prefix}_ready"),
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
        let mut allocations = Vec::new();
        let mut buffers = vec![
            wire::Buffer {
                name: format!("{prefix}_hashes"),
                dtype: "int64".into(),
                shape: vec![tokens, 1],
                strides: vec![1, 1],
                nbytes: tokens * 8,
                reference: None,
            },
            wire::Buffer {
                name: format!("{prefix}_weights"),
                dtype: "uint8".into(),
                shape: vec![tokens, row_bytes],
                strides: vec![row_bytes, 1],
                nbytes: tokens * row_bytes,
                reference: None,
            },
        ];
        let mut add_mailbox = |alloc_name: &str, suffix: &str, len: u64| {
            allocations.push(super::super::format::Allocation {
                name: alloc_name.into(),
                nbytes: (len * 8) as usize,
                alignment: 4096,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: None,
                memory: Memory::MappedHost,
                sizing: None,
            });
            buffers.push(wire::Buffer {
                name: format!("{prefix}_{suffix}"),
                dtype: "int64".into(),
                shape: vec![len],
                strides: vec![1],
                nbytes: len * 8,
                reference: Some(wire::Reference {
                    allocation: alloc_name.into(),
                    offset: 0,
                }),
            });
        };
        add_mailbox("requests_alloc", "requests", tokens + 1);
        if with_prefetch {
            add_mailbox("prefetch_alloc", "prefetch", tokens + 2);
        }
        let core = Core {
            resources: Default::default(),
            architecture: [12, 0],
            allocations,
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
                buffers,
                graphs,
                tuning_graphs: vec![],
                persistent_workers: vec![],
                async_transfers: vec![],
            }),
            context: Default::default(),
            events: vec![format!("{prefix}_ready")],
            external_extents: vec![],
        };
        (catalog, core)
    }

    #[test]
    fn bf16_identity_single_plane_decodes_and_enforces_strict_contract() {
        let archive = StubFiles::new();
        let rows = 64u64;
        let width = 8960u32;
        let row_bytes = width as u64 * 2;
        let make = || {
            bf16_identity_fixture(
                width,
                "ple",
                128,
                true,
                vec![wire::ExecutionGraph {
                    name: "prefill128".into(),
                    kind: "prefill".into(),
                    batch_capacity: 1,
                    token_capacity: 128,
                    packed_token_capacity: 128,
                    ..Default::default()
                }],
            )
        };

        let (catalog, core) = make();
        let decoded = decode(catalog.clone(), &archive, &core, 0, 1).unwrap();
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

        let (catalog, mut core) = make();
        let graph = &mut core.execution.as_mut().unwrap().graphs[0];
        graph.token_capacity = 64;
        graph.packed_token_capacity = 0;
        let selected = decode(catalog, &archive, &core, 0, 1).unwrap();
        assert_eq!(
            selected.tables[0].prefetch,
            Some(("ple_prefetch".into(), 64))
        );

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
            let err = decode(cat, &archive, &core, 0, 1).unwrap_err().to_string();
            assert!(
                err.contains(needle),
                "bad={bad}: expected {needle:?}, got {err:?}"
            );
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
            let decoded = decode(pcat.clone(), &archive, &pcore, rank, 2).unwrap();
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
        let r0 = decode(identical.clone(), &archive, &pcore, 0, 2).unwrap();
        let r1 = decode(identical, &archive, &pcore, 1, 2).unwrap();
        assert!(!r0.shares_delivery_with(&r1));

        let mut selective = pcat.clone();
        selective.tables[0].shards[1].weights = None;
        assert!(validate_shards(&selective.tables[0], 2, false).is_ok());
        assert!(decode(selective, &archive, &pcore, 0, 2).is_ok());

        let mut shard_scales = pcat.clone();
        shard_scales.tables[0].shards[0].scales = Some(wire::Span {
            nbytes: 8,
            ..Default::default()
        });
        assert!(
            validate_shards(&shard_scales.tables[0], 2, false)
                .unwrap_err()
                .to_string()
                .contains("cannot carry scales")
        );
        assert!(
            decode(shard_scales, &archive, &pcore, 0, 2)
                .unwrap_err()
                .to_string()
                .contains("cannot carry scales")
        );

        let mut shard_bad_size = pcat;
        shard_bad_size.tables[0].shards[1]
            .weights
            .as_mut()
            .unwrap()
            .nbytes -= row_bytes;
        assert!(
            decode(shard_bad_size, &archive, &pcore, 1, 2)
                .unwrap_err()
                .to_string()
                .contains("payload geometry mismatch")
        );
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
            let decoded = decode(catalog, &archive, &core, 0, 1).unwrap();
            assert_eq!(decoded.tables[0].planes.weights.row_bytes, row_bytes as usize);
            assert_eq!(decoded.tables[0].planes.scales.as_ref().unwrap().row_bytes, scale_bytes as usize);
        }

        for bad_width in [0u32, 8, 120] {
            let (catalog, core) = make(bad_width, 64, 8);
            assert!(
                decode(catalog, &archive, &core, 0, 1).is_err(),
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
        let decoded = decode(catalog, &archive, &core, 0, 1).unwrap();
        assert_eq!(decoded.tables[0].planes.weights.row_bytes, 128);
        assert!(decoded.tables[0].planes.scales.is_none());

        let (pcat, pcore) = make(0.125, 128, true);
        let pdec = decode(pcat, &archive, &pcore, 1, 2).unwrap();
        assert_eq!(pdec.tables[0].planes.weights.row_bytes, 128);
        assert!(pdec.tables[0].planes.scales.is_none());

        for bad_scale in [0.0f32, -0.5, f32::NAN, f32::INFINITY] {
            let (bad_cat, bad_core) = make(bad_scale, 128, false);
            assert!(
                decode(bad_cat, &archive, &bad_core, 0, 1).is_err(),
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
        let tp1_decoded = decode(tp1_cat.clone(), &archive, &tp1_core, 0, 1).unwrap();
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
            let decoded = decode(tp2_cat.clone(), &archive, &tp2_core, rank, 2).unwrap();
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
        assert!(decode(selective.clone(), &archive, &tp2_core, 0, 2).is_ok());
        assert!(decode(selective.clone(), &archive, &tp2_core, 1, 2).is_err());

        let mut partial_missing = tp2_cat;
        partial_missing.tables[0].shards[3].weights = None;
        partial_missing.tables[0].shards[3].scales = None;
        assert!(validate_shards(&partial_missing.tables[0], 2, true).is_err());
    }

    #[test]
    fn engram_accepts_generalized_widths_and_order3_or_order4_hashing() {
        use super::super::format::{Allocation, Context};
        use std::collections::HashMap;

        let files = StubFiles::new();

        let make_core = |heads: u64, row_bytes: u64, scale_bytes: u64, with_mailbox: bool| {
            let mut buffers = vec![
                wire::Buffer {
                    name: "weights".into(),
                    dtype: "uint8".into(),
                    shape: vec![heads, row_bytes],
                    strides: vec![row_bytes, 1],
                    nbytes: heads * row_bytes,
                    reference: None,
                },
                wire::Buffer {
                    name: "scales".into(),
                    dtype: "uint8".into(),
                    shape: vec![heads, scale_bytes],
                    strides: vec![scale_bytes, 1],
                    nbytes: heads * scale_bytes,
                    reference: None,
                },
                wire::Buffer {
                    name: "hashes".into(),
                    dtype: "int64".into(),
                    shape: vec![1, heads],
                    strides: vec![heads, 1],
                    nbytes: heads * 8,
                    reference: None,
                },
            ];
            let mut allocations = vec![];
            let mut input_bindings = vec![];
            if with_mailbox {
                allocations.push(Allocation {
                    name: "mailbox_alloc".into(),
                    sizing: None,
                    nbytes: (heads as usize + 1) * 8,
                    alignment: 64,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::MappedHost,
                });
                buffers.push(wire::Buffer {
                    name: "requests".into(),
                    dtype: "int64".into(),
                    shape: vec![heads + 1],
                    strides: vec![1],
                    nbytes: (heads + 1) * 8,
                    reference: Some(wire::Reference {
                        allocation: "mailbox_alloc".into(),
                        offset: 0,
                    }),
                });
            } else {
                input_bindings.push(wire::InputBinding {
                    buffer_name: "hashes".into(),
                    host_offset: 0,
                    nbytes: heads * 8,
                });
            }
            Core {
                resources: HashMap::new(),
                architecture: [12, 0],
                allocations,
                modules: vec![],
                functions: vec![],
                graphs: vec![],
                reservations: vec![],
                context: Context::default(),
                strided_initializers: vec![],
                external_extents: vec![],
                events: vec!["engram_ready".into()],
                execution: Some(wire::Execution {
                    graphs: vec![wire::ExecutionGraph {
                        name: "decode1".into(),
                        kind: "decode".into(),
                        batch_capacity: 1,
                        token_capacity: 1,
                        packed_token_capacity: 1,
                        input_bindings,
                        ..Default::default()
                    }],
                    buffers,
                    ..Default::default()
                }),
            }
        };

        let make_engram = |encoding: wire::engram_table::Encoding,
                           width: u32,
                           scale_block: u32,
                           global_scale: f32,
                           order: usize,
                           with_mailbox: bool| {
            let heads = (order - 1) * 8;
            let (row_bytes, scale_bytes) = match encoding {
                wire::engram_table::Encoding::Fp8E4m3E8m0 => (width as u64, (width / scale_block) as u64),
                _ => ((width / 2) as u64, (width / scale_block) as u64),
            };
            wire::Engram {
                token_map: vec![0, 1, 2],
                pad_token_id: 2,
                compressed_vocabulary: 3,
                tables: vec![wire::EngramTable {
                    layer: 1,
                    rows: 500,
                    embedding_width: width,
                    scale_block,
                    encoding: encoding as i32,
                    global_scale,
                    hash: Some(wire::EngramHash {
                        method: wire::engram_hash::Method::XorModulo as i32,
                        orders: (2..=order as u32).flat_map(|n| [n; 8]).collect(),
                        multipliers: vec![3; order],
                        primes: vec![17; heads],
                        offsets: (0..heads as u64).map(|i| i * 17).collect(),
                    }),
                    weights: Some(wire::Span {
                        filename: "w.bin".into(),
                        offset: 0,
                        nbytes: 500 * row_bytes,
                    }),
                    scales: Some(wire::Span {
                        filename: "s.bin".into(),
                        offset: 0,
                        nbytes: 500 * scale_bytes,
                    }),
                    weight_buffer: "weights".into(),
                    scale_buffer: "scales".into(),
                    hash_buffer: "hashes".into(),
                    ready_event: "engram_ready".into(),
                    request_buffer: if with_mailbox { "requests".into() } else { String::new() },
                    ..Default::default()
                }],
            }
        };

        assert_eq!(
            table_row_bytes(wire::engram_table::Encoding::Fp8E4m3E8m0 as i32, 96).unwrap(),
            (96, Some(3))
        );
        assert_eq!(
            table_row_bytes(wire::engram_table::Encoding::Nvfp4E4m3Global as i32, 96).unwrap(),
            (48, Some(6))
        );
        assert_eq!(
            table_row_bytes(wire::engram_table::Encoding::Unspecified as i32, 0).unwrap(),
            (256, Some(8))
        );
        assert!(table_row_bytes(wire::engram_table::Encoding::Unspecified as i32, 96).is_err());
        assert!(table_row_bytes(wire::engram_table::Encoding::Unspecified as i32, 256).is_err());
        assert!(table_row_bytes(wire::engram_table::Encoding::Fp8E4m3E8m0 as i32, 0).is_err());
        assert!(table_row_bytes(wire::engram_table::Encoding::Fp8E4m3E8m0 as i32, 80).is_err());
        assert!(table_row_bytes(wire::engram_table::Encoding::Nvfp4E4m3Global as i32, 0).is_err());

        // Generalized host-hash geometry: FP8_E4M3_E8M0 width 96, block 32 (96B + 3B), order-3 (16 heads).
        let idx = decode(
            make_engram(wire::engram_table::Encoding::Fp8E4m3E8m0, 96, 32, 0.0, 3, false),
            &files,
            &make_core(16, 96, 3, false),
            0,
            1,
        )
        .unwrap();
        assert_eq!(idx.tables.len(), 1);
        assert_eq!(idx.tables[0].heads, 16);
        assert!(!idx.tables[0].per_rank);
        assert_eq!(idx.tables[0].planes.weights.row_bytes, 96);
        assert_eq!(idx.tables[0].planes.scales.as_ref().unwrap().row_bytes, 3);
        assert!(idx.tables[0].request.is_none());

        // Existing order-4 host-hash geometry: FP8_E4M3_E8M0 width 256, block 32 (256B + 8B), 24 heads.
        let ds_idx = decode(
            make_engram(wire::engram_table::Encoding::Fp8E4m3E8m0, 256, 32, 0.0, 4, false),
            &files,
            &make_core(24, 256, 8, false),
            0,
            1,
        )
        .unwrap();
        assert_eq!(ds_idx.tables[0].heads, 24);
        assert_eq!(ds_idx.tables[0].planes.weights.row_bytes, 256);
        assert_eq!(ds_idx.tables[0].planes.scales.as_ref().unwrap().row_bytes, 8);

        // Order-3 (16 heads) width-96 GPU-mailbox geometry for both FP8_E4M3_E8M0 and NVFP4_E4M3_GLOBAL.
        let fp8_mb = decode(
            make_engram(wire::engram_table::Encoding::Fp8E4m3E8m0, 96, 32, 0.0, 3, true),
            &files,
            &make_core(16, 96, 3, true),
            0,
            1,
        )
        .unwrap();
        assert_eq!(fp8_mb.tables[0].heads, 16);
        assert_eq!(fp8_mb.tables[0].planes.weights.row_bytes, 96);
        assert_eq!(fp8_mb.tables[0].planes.scales.as_ref().unwrap().row_bytes, 3);
        assert_eq!(fp8_mb.tables[0].request.as_deref(), Some("requests"));

        let fp4_mb = decode(
            make_engram(wire::engram_table::Encoding::Nvfp4E4m3Global, 96, 16, 1.5, 3, true),
            &files,
            &make_core(16, 48, 6, true),
            0,
            1,
        )
        .unwrap();
        assert_eq!(fp4_mb.tables[0].heads, 16);
        assert_eq!(fp4_mb.tables[0].planes.weights.row_bytes, 48);
        assert_eq!(fp4_mb.tables[0].planes.scales.as_ref().unwrap().row_bytes, 6);
        assert_eq!(fp4_mb.tables[0].request.as_deref(), Some("requests"));

        // Compact TP2 GPU-mailbox staging for order-3 (8 of 16 heads) marks per_rank = true.
        let tp2_mb = decode(
            make_engram(wire::engram_table::Encoding::Nvfp4E4m3Global, 96, 16, 1.5, 3, true),
            &files,
            &make_core(8, 48, 6, true),
            0,
            2,
        )
        .unwrap();
        assert_eq!(tp2_mb.tables[0].heads, 8);
        assert!(tp2_mb.tables[0].per_rank);

        // Width not divisible by scale_block 32 is rejected with updated diagnostic text.
        let bad_width = decode(
            make_engram(wire::engram_table::Encoding::Fp8E4m3E8m0, 80, 32, 0.0, 3, false),
            &files,
            &make_core(16, 80, 2, false),
            0,
            1,
        )
        .unwrap_err();
        assert!(bad_width.to_string().contains("width"));

        // Wrong scale_block is rejected for both FP8_E4M3_E8M0 and NVFP4_E4M3_GLOBAL.
        let bad_fp8_block = decode(
            make_engram(wire::engram_table::Encoding::Fp8E4m3E8m0, 96, 16, 0.0, 3, false),
            &files,
            &make_core(16, 96, 6, false),
            0,
            1,
        )
        .unwrap_err();
        assert!(bad_fp8_block.to_string().contains("scale block"));
        assert!(decode(
            make_engram(wire::engram_table::Encoding::Nvfp4E4m3Global, 96, 32, 1.5, 3, true),
            &files,
            &make_core(16, 48, 3, true),
            0,
            1,
        )
        .is_err());

        // Unsupported order 2 is rejected.
        assert!(decode(
            make_engram(wire::engram_table::Encoding::Fp8E4m3E8m0, 96, 32, 0.0, 2, false),
            &files,
            &make_core(8, 96, 3, false),
            0,
            1,
        )
        .is_err());

        // ScoredPrefill is counted as an Engram consumer for both compact buffer sizing
        // and per-graph host-hash binding validation (matching crate::engram::consumes).
        let mut core_under = make_core(16, 96, 3, false);
        core_under.execution.as_mut().unwrap().graphs.push(wire::ExecutionGraph {
            name: "scored4".into(),
            kind: "scored_prefill".into(),
            batch_capacity: 1,
            token_capacity: 4,
            packed_token_capacity: 4,
            input_bindings: vec![wire::InputBinding {
                buffer_name: "hashes".into(),
                host_offset: 0,
                nbytes: 4 * 16 * 8,
            }],
            ..Default::default()
        });
        assert!(decode(
            make_engram(wire::engram_table::Encoding::Fp8E4m3E8m0, 96, 32, 0.0, 3, false),
            &files,
            &core_under,
            0,
            1,
        )
        .is_err());

        // Sizing compact buffers to match scored_prefill succeeds, while omitting
        // scored_prefill's host hash binding is rejected.
        let make_scored_core = |with_binding: bool| {
            let mut core = make_core(16, 96, 3, false);
            for buf in &mut core.execution.as_mut().unwrap().buffers {
                if buf.name == "weights" {
                    buf.shape = vec![4 * 16, 96];
                    buf.nbytes = 4 * 16 * 96;
                } else if buf.name == "scales" {
                    buf.shape = vec![4 * 16, 3];
                    buf.nbytes = 4 * 16 * 3;
                } else if buf.name == "hashes" {
                    buf.shape = vec![4, 16];
                    buf.nbytes = 4 * 16 * 8;
                }
            }
            core.execution.as_mut().unwrap().graphs.push(wire::ExecutionGraph {
                name: "scored4".into(),
                kind: "scored_prefill".into(),
                batch_capacity: 1,
                token_capacity: 4,
                packed_token_capacity: 4,
                input_bindings: if with_binding {
                    vec![wire::InputBinding {
                        buffer_name: "hashes".into(),
                        host_offset: 0,
                        nbytes: 4 * 16 * 8,
                    }]
                } else {
                    vec![]
                },
                ..Default::default()
            });
            core
        };
        assert!(decode(
            make_engram(wire::engram_table::Encoding::Fp8E4m3E8m0, 96, 32, 0.0, 3, false),
            &files,
            &make_scored_core(true),
            0,
            1,
        )
        .is_ok());

        let missing_err = decode(
            make_engram(wire::engram_table::Encoding::Fp8E4m3E8m0, 96, 32, 0.0, 3, false),
            &files,
            &make_scored_core(false),
            0,
            1,
        )
        .unwrap_err();
        assert!(missing_err.to_string().contains("hash input binding"));
    }

    #[test]
    fn diffusion_and_omni_cores_decode_embedding_tables_per_graph() {
        let archive = StubFiles::new();
        let width = 2560u32;
        let row_bytes = width as u64 * 2;
        let encode_tokens = 128u64;
        let diffusion_graphs = || {
            vec![
                wire::ExecutionGraph {
                    name: "diffusion_encode_128".into(),
                    kind: "diffusion_encode".into(),
                    batch_capacity: 1,
                    token_capacity: encode_tokens,
                    packed_token_capacity: 0,
                    ..Default::default()
                },
                wire::ExecutionGraph {
                    name: "diffusion_denoise_256".into(),
                    kind: "diffusion_denoise".into(),
                    batch_capacity: 1,
                    token_capacity: 256,
                    packed_token_capacity: 0,
                    ..Default::default()
                },
                wire::ExecutionGraph {
                    name: "diffusion_decode_256".into(),
                    kind: "diffusion_decode".into(),
                    batch_capacity: 1,
                    token_capacity: 256,
                    packed_token_capacity: 0,
                    ..Default::default()
                },
            ]
        };
        let encode_only = std::collections::HashSet::from(["diffusion_encode_128"]);

        let make_diffusion = || {
            bf16_identity_fixture(width, "embed", encode_tokens, false, diffusion_graphs())
        };

        let decode_for = |cat: wire::Engram, core: &Core, consumers: Option<&HashSet<&str>>| {
            let mut prefetch = vec![None; cat.tables.len()];
            decode_rank(cat, &archive, core, 0, 1, consumers, &mut prefetch)
        };

        // Diffusion-only core with explicit DiffusionEncode consumer decodes and ignores wider denoise/decode.
        let (catalog, core) = make_diffusion();
        let decoded = decode_for(catalog.clone(), &core, Some(&encode_only)).unwrap();
        assert_eq!(decoded.tables.len(), 1);
        assert_eq!(decoded.tables[0].heads, 1);
        assert_eq!(decoded.tables[0].planes.weights.row_bytes, row_bytes as usize);
        let (tokens, staging_bytes) = super::super::model::embedding_geometry(
            &[(decoded, vec![0])],
            &[core],
            Some(&encode_only),
        )
        .unwrap();
        assert_eq!(tokens, vec![encode_tokens as usize]);
        assert_eq!(staging_bytes, 2 * (encode_tokens * row_bytes + 4));

        // Legacy fallback (explicit_consumers = None) never silently opts DiffusionEncode in.
        let (catalog, core) = make_diffusion();
        let err = decode(catalog, &archive, &core, 0, 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("lacks consumers"), "unexpected error: {err}");

        // Without DiffusionEncode, denoise and decode alone cannot satisfy the Engram catalog.
        let (catalog, mut no_encode) = make_diffusion();
        no_encode
            .execution
            .as_mut()
            .unwrap()
            .graphs
            .retain(|g| g.kind != "diffusion_encode");
        let err = decode_for(catalog, &no_encode, Some(&encode_only))
            .unwrap_err()
            .to_string();
        assert!(err.contains("lacks consumers"), "unexpected error: {err}");

        // Adding a wider participating DiffusionEncode graph rejects buffers sized only for 128 tokens.
        let (catalog, mut wider_encode) = make_diffusion();
        wider_encode
            .execution
            .as_mut()
            .unwrap()
            .graphs
            .push(wire::ExecutionGraph {
                name: "diffusion_encode_256".into(),
                kind: "diffusion_encode".into(),
                batch_capacity: 1,
                token_capacity: 256,
                packed_token_capacity: 0,
                ..Default::default()
            });
        let both_encodes =
            std::collections::HashSet::from(["diffusion_encode_128", "diffusion_encode_256"]);
        assert!(decode_for(catalog, &wider_encode, Some(&both_encodes)).is_err());

        // Legacy text-Engram Omni (explicit = None, host-hash XorModulo mode): Prefill(128) has
        // hash binding, while wider DiffusionEncode(256) has no hash binding; decode and sizing
        // ignore DiffusionEncode.
        let (omni_cat, mut omni_core) = decode_fixture(1, 24, false, false);
        omni_core
            .execution
            .as_mut()
            .unwrap()
            .graphs
            .push(wire::ExecutionGraph {
                name: "diffusion_encode_256".into(),
                kind: "diffusion_encode".into(),
                batch_capacity: 1,
                token_capacity: 256,
                packed_token_capacity: 0,
                ..Default::default()
            });
        let legacy_decoded = decode(omni_cat, &archive, &omni_core, 0, 1).unwrap();
        let (legacy_tokens, _) =
            super::super::model::embedding_geometry(&[(legacy_decoded, vec![0])], &[omni_core], None)
                .unwrap();
        assert_eq!(legacy_tokens, vec![128]);

        // DiffusionEncode-Engram Omni (explicit = {diffusion_encode_128}): wider text Prefill(256)
        // is ignored; decode and sizing stay bound to DiffusionEncode(128).
        let mut diff_omni_graphs = diffusion_graphs();
        diff_omni_graphs.push(wire::ExecutionGraph {
            name: "prefill_256".into(),
            kind: "prefill".into(),
            batch_capacity: 1,
            token_capacity: 256,
            packed_token_capacity: 256,
            ..Default::default()
        });
        let (diff_omni_cat, diff_omni_core) =
            bf16_identity_fixture(width, "embed", encode_tokens, false, diff_omni_graphs);
        let diff_decoded = decode_for(diff_omni_cat, &diff_omni_core, Some(&encode_only)).unwrap();
        let (diff_tokens, _) = super::super::model::embedding_geometry(
            &[(diff_decoded, vec![0])],
            &[diff_omni_core],
            Some(&encode_only),
        )
        .unwrap();
        assert_eq!(diff_tokens, vec![encode_tokens as usize]);
    }
}
