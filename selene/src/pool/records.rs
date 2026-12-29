/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{Checksums, RankRecords, wire};
use crate::{
    CacheGeometry, Layout, PrefixKey, Result,
    geometry::invalid,
    record::{self, Header},
};
use std::{
    collections::{HashMap, VecDeque},
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
    sync::{Arc, Mutex},
};

const MAX_CACHED_RECORDS: usize = 32;

fn checked_raw_slice_bytes(
    pages: u32,
    page_bytes: u64,
    row: bool,
    row_bytes: u64,
) -> Result<(usize, usize)> {
    let page_len_u64 = u64::from(pages)
        .checked_mul(page_bytes)
        .ok_or_else(|| invalid("rank record slice byte length overflow"))?;
    let page_len = usize::try_from(page_len_u64)
        .map_err(|_| invalid("rank record slice byte length exceeds address space"))?;
    let total_len = if row {
        let row_len = usize::try_from(row_bytes)
            .map_err(|_| invalid("rank record row byte length exceeds address space"))?;
        page_len
            .checked_add(row_len)
            .ok_or_else(|| invalid("rank record slice byte length overflow"))?
    } else {
        page_len
    };
    Ok((page_len, total_len))
}

fn checked_checksum_buf_len(pages: u32) -> Result<usize> {
    let count = usize::try_from(pages)
        .map_err(|_| invalid("rank record checksum table size exceeds address space"))?;
    let layout = std::alloc::Layout::array::<u64>(count)
        .map_err(|_| invalid("rank record checksum table size overflow"))?;
    Ok(layout.size())
}

fn try_reserve_exact_err<T>(buf: &mut Vec<T>, additional: usize) -> Result<()> {
    buf.try_reserve_exact(additional)
        .map_err(|_| invalid("rank record buffer exceeds available memory"))
}

fn read_page_checksums(
    file: &mut std::fs::File,
    header: &Header,
    first: u32,
    pages: u32,
) -> Result<Vec<u64>> {
    if pages == 0 {
        return Ok(Vec::new());
    }
    let byte_len = checked_checksum_buf_len(pages)?;
    let offset = u64::from(first)
        .checked_mul(8)
        .and_then(|off| header.checksum_segment().checked_add(off))
        .ok_or_else(|| invalid("rank record checksum offset overflow"))?;
    let mut stored = Vec::new();
    try_reserve_exact_err(&mut stored, byte_len)?;
    stored.resize(byte_len, 0);
    file.seek(SeekFrom::Start(offset))
        .and_then(|_| file.read_exact(&mut stored))
        .map_err(|e| record::io_failure("read rank record checksums", e))?;
    let mut sums = Vec::new();
    try_reserve_exact_err(&mut sums, pages as usize)?;
    sums.extend(
        stored
            .chunks_exact(8)
            .map(|chunk| u64::from_le_bytes(chunk.try_into().unwrap())),
    );
    Ok(sums)
}

fn record_first_page(header: &Header) -> Result<u64> {
    match header.parent {
        Some(parent) => parent
            .consumed_tokens
            .checked_div(header.page_tokens)
            .ok_or_else(|| invalid("a pool rank record has zero page tokens")),
        None => Ok(0),
    }
}

struct CachedRecord {
    file: std::fs::File,
    header: Header,
    file_len: u64,
    #[cfg(unix)]
    file_id: (u64, u64),
    #[cfg(not(unix))]
    modified: Option<std::time::SystemTime>,
    #[cfg(not(unix))]
    created: Option<std::time::SystemTime>,
}

/// Filled after cache allocation and scanning, before the peer can serve a pool command.
#[derive(Clone, Default)]
pub struct DeferredRecords(Arc<Mutex<Option<Records>>>);

struct Records {
    directory: PathBuf,
    identity: [u8; 32],
    fingerprint: [u8; 16],
    geometry: Vec<CacheGeometry>,
    layout: Layout,
    _lock: record::DirectoryLock,
    cache: HashMap<PrefixKey, CachedRecord>,
    cache_order: VecDeque<PrefixKey>,
    #[cfg(test)]
    metadata_reads: usize,
}

impl DeferredRecords {
    pub fn bind(
        &self,
        directory: PathBuf,
        identity: [u8; 32],
        fingerprint: [u8; 16],
        geometry: Vec<CacheGeometry>,
        lock: record::DirectoryLock,
    ) -> Result<()> {
        *self.0.lock().unwrap() = Some(Records {
            directory,
            identity,
            fingerprint,
            layout: Layout::new(&geometry)?,
            geometry,
            _lock: lock,
            cache: HashMap::new(),
            cache_order: VecDeque::new(),
            #[cfg(test)]
            metadata_reads: 0,
        });
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn metadata_reads(&self) -> usize {
        self.0
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, |r| r.metadata_reads)
    }
}

impl Records {
    fn clear_cache(&mut self) {
        self.cache.clear();
        self.cache_order.clear();
    }

    fn evict_cached(&mut self, key: PrefixKey) {
        if self.cache.remove(&key).is_some() {
            self.cache_order.retain(|k| *k != key);
        }
    }

    fn open_cached(&mut self, key: PrefixKey) -> Result<&mut CachedRecord> {
        let path = self.directory.join(record::file_name(&key));
        let meta = match std::fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(e) => {
                self.evict_cached(key);
                return Err(record::io_failure("stat a rank record", e));
            }
        };
        if !meta.is_file() {
            self.evict_cached(key);
            return Err(invalid("a pool rank record path is not a regular file"));
        }
        let file_len = meta.len();
        let hit = self.cache.get(&key).is_some_and(|cached| {
            if cached.file_len != file_len {
                return false;
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                cached.file_id == (meta.dev(), meta.ino())
            }
            #[cfg(not(unix))]
            {
                // Preserve handle/header caching on non-Unix targets (such as native Windows)
                // without adding extra syscalls beyond the initial `symlink_metadata` stat.
                cached.modified == meta.modified().ok() && cached.created == meta.created().ok()
            }
        });
        if !hit {
            self.evict_cached(key);
            let mut file = record::open_read_nofollow_nonblock(&path)
                .map_err(|e| record::io_failure("open a rank record", e))?;
            let open_meta = file
                .metadata()
                .map_err(|e| record::io_failure("stat a rank record", e))?;
            if !open_meta.is_file() {
                return Err(invalid("a pool rank record is not a regular file"));
            }
            let open_len = open_meta.len();
            #[cfg(unix)]
            let open_id = {
                use std::os::unix::fs::MetadataExt;
                (open_meta.dev(), open_meta.ino())
            };
            #[cfg(not(unix))]
            let (open_modified, open_created) =
                (open_meta.modified().ok(), open_meta.created().ok());
            let metadata = Header::read_metadata(&mut file)
                .map_err(|e| record::io_failure("read a rank record header", e))?;
            #[cfg(test)]
            {
                self.metadata_reads += 1;
            }
            let header = Header::decode(&metadata)?;
            if header.key != key
                || header.identity != self.identity
                || header.fingerprint != self.fingerprint
                || !header.matches(&self.geometry)
            {
                return Err(invalid(
                    "a pool rank record has a different identity or layout",
                ));
            }
            while self.cache.len() >= MAX_CACHED_RECORDS {
                if let Some(oldest) = self.cache_order.pop_front() {
                    self.cache.remove(&oldest);
                } else {
                    break;
                }
            }
            self.cache.insert(
                key,
                CachedRecord {
                    file,
                    header,
                    file_len: open_len,
                    #[cfg(unix)]
                    file_id: open_id,
                    #[cfg(not(unix))]
                    modified: open_modified,
                    #[cfg(not(unix))]
                    created: open_created,
                },
            );
            self.cache_order.push_back(key);
        }
        Ok(self.cache.get_mut(&key).expect("cached"))
    }

    fn packed_offer(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
    ) -> Result<(bool, Option<wire::PackedOffer>)> {
        let page_bytes = self.layout.page_record_bytes;
        let row_bytes = self.layout.row_record_bytes;
        let cached = self.open_cached(key)?;
        let file = &mut cached.file;
        let header = &cached.header;
        let file_len = cached.file_len;
        if let Some(layout) = &header.packed {
            let first_idx = first as usize;
            let count = pages as usize;
            let end = first_idx
                .checked_add(count)
                .ok_or_else(|| invalid("packed rank record slice overflow"))?;
            if end > layout.page_count()
                || (row && (layout.row_bytes() == 0 || end != layout.page_count()))
            {
                return Err(invalid(
                    "a packed pool rank record slice exceeds its record",
                ));
            }
            let required_rel = if row {
                layout.physical_bytes()
            } else {
                layout.page_offset(end)
            };
            let required_end = header
                .page_segment
                .checked_add(required_rel)
                .ok_or_else(|| invalid("packed rank record end overflow"))?;
            if file_len < required_end {
                return Err(invalid("a packed pool rank record is truncated on disk"));
            }
            let units = layout
                .units(first_idx, count, row)
                .ok_or_else(|| invalid("packed rank record units out of bounds"))?
                .to_vec();
            let offer_first = layout
                .offer()
                .first_page
                .checked_add(u64::from(first))
                .ok_or_else(|| invalid("packed rank record first page overflow"))?;
            return Ok((
                true,
                Some(wire::PackedOffer {
                    first_page: offer_first,
                    units,
                }),
            ));
        }
        let end = first
            .checked_add(pages)
            .ok_or_else(|| invalid("rank record slice overflow"))?;
        if end > header.tail_pages || (row && end != header.tail_pages) {
            return Err(invalid("a pool rank record slice exceeds its record"));
        }
        let required_end = if row {
            header.length_with_row()
        } else {
            u64::from(end)
                .checked_mul(page_bytes)
                .and_then(|bytes| header.page_segment.checked_add(bytes))
                .ok_or_else(|| invalid("rank record end overflow"))?
        };
        if file_len < required_end {
            return Err(invalid("a pool rank record is truncated on disk"));
        }
        let record_first = record_first_page(header)?;
        let offer_first = record_first
            .checked_add(u64::from(first))
            .ok_or_else(|| invalid("rank record first page overflow"))?;
        if offer_first.checked_add(u64::from(pages)).is_none() {
            return Err(invalid("rank record offer page range overflow"));
        }
        if !crate::shared::packed::fits_units(pages as usize, row, 1) {
            return Ok((false, None));
        }
        let page_checksums = read_page_checksums(file, header, first, pages)?;
        Ok((
            false,
            Some(crate::shared::packed::literal_offer(
                offer_first,
                page_bytes,
                row_bytes,
                &page_checksums,
                row.then_some(header.row_checksum),
            )),
        ))
    }

    fn read_packed(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<usize> {
        let is_raw = {
            let cached = self.open_cached(key)?;
            if cached.header.packed.is_none() {
                let end = first
                    .checked_add(pages)
                    .ok_or_else(|| invalid("rank record slice overflow"))?;
                if end > cached.header.tail_pages || (row && end != cached.header.tail_pages) {
                    return Err(invalid(
                        "a packed pool rank record slice exceeds its record",
                    ));
                }
                true
            } else {
                false
            }
        };
        if is_raw {
            self.read(key, first, pages, row, dst)?;
            return Ok(dst.len());
        }
        let cached = self.cache.get_mut(&key).expect("cached");
        let file = &mut cached.file;
        let header = &cached.header;
        let layout = header.packed.as_ref().expect("packed");
        let first_idx = first as usize;
        let count = pages as usize;
        let end = first_idx
            .checked_add(count)
            .ok_or_else(|| invalid("packed rank record slice overflow"))?;
        if end > layout.page_count()
            || (row && (layout.row_bytes() == 0 || end != layout.page_count()))
        {
            return Err(invalid(
                "a packed pool rank record slice exceeds its record",
            ));
        }
        let start_rel = if count == 0 && row {
            layout.page_offset(layout.page_count())
        } else {
            layout.page_offset(first_idx)
        };
        let end_rel = if row {
            layout.physical_bytes()
        } else {
            layout.page_offset(end)
        };
        let len = end_rel
            .checked_sub(start_rel)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| invalid("packed rank record range is inverted"))?;
        if dst.len() != len {
            return Err(invalid(
                "a packed pool rank record slice disagrees with its destination",
            ));
        }
        if len > 0 {
            let at = header
                .page_segment
                .checked_add(start_rel)
                .ok_or_else(|| invalid("packed rank record offset overflow"))?;
            file.seek(SeekFrom::Start(at))
                .and_then(|_| file.read_exact(dst))
                .map_err(|e| record::io_failure("read packed rank record bytes", e))?;
        }
        Ok(len)
    }

    fn fill_packed(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<usize> {
        let mut chain = Vec::new();
        let mut cursor = key;
        loop {
            let header = self.open_cached(cursor)?.header.clone();
            let parent = header.parent;
            let record_first = record_first_page(&header)?;
            chain.push(header);
            if (pages == 0 && row) || u64::from(first) >= record_first {
                break;
            }
            let Some(parent) = parent else { break };
            if parent.consumed_tokens >= cursor.consumed_tokens {
                return Err(invalid("a pool rank record chain does not decrease"));
            }
            cursor = parent;
        }
        chain.reverse();
        let end = u64::from(first) + u64::from(pages);
        let endpoint = chain
            .last()
            .ok_or_else(|| invalid("empty pool rank record chain"))?;
        let chain_total = record_first_page(endpoint)?
            .checked_add(u64::from(endpoint.tail_pages))
            .ok_or_else(|| invalid("pool rank record chain page overflow"))?;
        if end > chain_total || (row && end != chain_total) {
            return Err(invalid("a packed pool rank spill exceeds its record"));
        }
        let start_base = match chain.first() {
            Some(header) => record_first_page(header)?,
            None => 0,
        };
        let (mut base, mut offset) = (start_base, 0usize);
        for header in &chain {
            let next_base = base
                .checked_add(u64::from(header.tail_pages))
                .ok_or_else(|| invalid("pool rank record chain page overflow"))?;
            let from = u64::from(first).max(base);
            let to = end.min(next_base);
            let count = to.saturating_sub(from) as u32;
            let with_row = row && header.key == key;
            if count > 0 || with_row {
                let local_first = if count > 0 {
                    (from - base) as u32
                } else {
                    header.tail_pages
                };
                let bytes = match &header.packed {
                    Some(layout) => {
                        let lf = local_first as usize;
                        let lc = count as usize;
                        let lend = lf
                            .checked_add(lc)
                            .ok_or_else(|| invalid("packed chain slice overflow"))?;
                        if lend > layout.page_count()
                            || (with_row
                                && (layout.row_bytes() == 0 || lend != layout.page_count()))
                        {
                            return Err(invalid("a packed pool rank spill exceeds its record"));
                        }
                        let start_rel = if lc == 0 && with_row {
                            layout.page_offset(layout.page_count())
                        } else {
                            layout.page_offset(lf)
                        };
                        let end_rel = if with_row {
                            layout.physical_bytes()
                        } else {
                            layout.page_offset(lend)
                        };
                        end_rel
                            .checked_sub(start_rel)
                            .and_then(|n| usize::try_from(n).ok())
                            .ok_or_else(|| invalid("packed chain range is inverted"))?
                    }
                    None => {
                        checked_raw_slice_bytes(
                            count,
                            self.layout.page_record_bytes,
                            with_row,
                            self.layout.row_record_bytes,
                        )?
                        .1
                    }
                };
                let next_offset = offset
                    .checked_add(bytes)
                    .ok_or_else(|| invalid("a packed pool rank spill destination overflow"))?;
                let chunk = dst
                    .get_mut(offset..next_offset)
                    .ok_or_else(|| invalid("a packed pool rank spill destination is too small"))?;
                let written = self.read_packed(header.key, local_first, count, with_row, chunk)?;
                offset = offset
                    .checked_add(written)
                    .ok_or_else(|| invalid("a packed pool rank spill destination overflow"))?;
            }
            base = next_base;
        }
        if end > base || offset != dst.len() {
            return Err(invalid(
                "a packed pool rank spill exceeds its chain or destination",
            ));
        }
        Ok(offset)
    }

    fn read(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<Checksums> {
        let page_bytes = self.layout.page_record_bytes;
        let row_bytes = self.layout.row_record_bytes;
        let cached = self.open_cached(key)?;
        let file = &mut cached.file;
        let header = &cached.header;
        if header.packed.is_some() {
            return Err(invalid("cannot raw-read a v4 packed pool rank record"));
        }
        if first
            .checked_add(pages)
            .is_none_or(|end| end > header.tail_pages)
        {
            return Err(invalid(
                "a pool rank record slice exceeds its record or destination",
            ));
        }
        let (page_length, length) = checked_raw_slice_bytes(pages, page_bytes, row, row_bytes)?;
        if dst.len() != length {
            return Err(invalid(
                "a pool rank record slice exceeds its record or destination",
            ));
        }
        let page_sums = read_page_checksums(file, header, first, pages)?;
        let sums = Checksums {
            pages: page_sums,
            row: row.then_some(header.row_checksum),
        };
        if pages > 0 {
            let page_offset = u64::from(first)
                .checked_mul(page_bytes)
                .and_then(|off| header.page_segment.checked_add(off))
                .ok_or_else(|| invalid("rank record page offset overflow"))?;
            file.seek(SeekFrom::Start(page_offset))
                .and_then(|_| file.read_exact(&mut dst[..page_length]))
                .map_err(|e| record::io_failure("read rank record pages", e))?;
        }
        if row {
            file.seek(SeekFrom::Start(header.row_segment))
                .and_then(|_| file.read_exact(&mut dst[page_length..]))
                .map_err(|e| record::io_failure("read a rank record row", e))?;
        }
        Ok(sums)
    }

    fn fill(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<Checksums> {
        let mut chain = Vec::new();
        let mut cursor = key;
        loop {
            let header = self.open_cached(cursor)?.header.clone();
            let parent = header.parent;
            let record_first = record_first_page(&header)?;
            chain.push(header);
            if (pages == 0 && row) || u64::from(first) >= record_first {
                break;
            }
            let Some(parent) = parent else { break };
            if parent.consumed_tokens >= cursor.consumed_tokens {
                return Err(invalid("a pool rank record chain does not decrease"));
            }
            cursor = parent;
        }
        chain.reverse();
        let end = u64::from(first) + u64::from(pages);
        let endpoint = chain
            .last()
            .ok_or_else(|| invalid("empty pool rank record chain"))?;
        let chain_total = record_first_page(endpoint)?
            .checked_add(u64::from(endpoint.tail_pages))
            .ok_or_else(|| invalid("pool rank record chain page overflow"))?;
        if end > chain_total {
            return Err(invalid(
                "a pool rank spill exceeds its chain or destination",
            ));
        }
        let start_base = match chain.first() {
            Some(header) => record_first_page(header)?,
            None => 0,
        };
        let (_, expected_dst_len) = checked_raw_slice_bytes(
            pages,
            self.layout.page_record_bytes,
            row,
            self.layout.row_record_bytes,
        )?;
        if dst.len() != expected_dst_len {
            return Err(invalid(
                "a pool rank spill exceeds its chain or destination",
            ));
        }
        let (mut base, mut offset) = (start_base, 0usize);
        let mut sums = Checksums {
            pages: Vec::new(),
            row: None,
        };
        if pages > 0 {
            let pages_usize = usize::try_from(pages)
                .map_err(|_| invalid("rank record checksum table size exceeds address space"))?;
            try_reserve_exact_err(&mut sums.pages, pages_usize)?;
        }
        for header in &chain {
            let next_base = base
                .checked_add(u64::from(header.tail_pages))
                .ok_or_else(|| invalid("pool rank record chain page overflow"))?;
            let from = u64::from(first).max(base);
            let to = end.min(next_base);
            let count = to.saturating_sub(from) as u32;
            let with_row = row && header.key == key;
            if count > 0 || with_row {
                let local_first = if count > 0 {
                    (from - base) as u32
                } else {
                    header.tail_pages
                };
                let (_, bytes) = checked_raw_slice_bytes(
                    count,
                    self.layout.page_record_bytes,
                    with_row,
                    self.layout.row_record_bytes,
                )?;
                let next_offset = offset
                    .checked_add(bytes)
                    .ok_or_else(|| invalid("a pool rank spill destination overflow"))?;
                let chunk = dst
                    .get_mut(offset..next_offset)
                    .ok_or_else(|| invalid("a pool rank spill destination is too small"))?;
                let read = self.read(header.key, local_first, count, with_row, chunk)?;
                sums.pages.extend(read.pages);
                if with_row {
                    sums.row = read.row;
                }
                offset = next_offset;
            }
            base = next_base;
        }
        if end > base || offset != dst.len() {
            return Err(invalid(
                "a pool rank spill exceeds its chain or destination",
            ));
        }
        Ok(sums)
    }
}

impl RankRecords for DeferredRecords {
    fn read(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<Checksums> {
        // Rank zero holds every shard until the agent's read drains.
        self.0
            .lock()
            .unwrap()
            .as_mut()
            .ok_or_else(|| invalid("pool rank records are not initialized"))?
            .read(key, first, pages, row, dst)
    }

    fn fill(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<Checksums> {
        self.0
            .lock()
            .unwrap()
            .as_mut()
            .ok_or_else(|| invalid("pool rank records are not initialized"))?
            .fill(key, first, pages, row, dst)
    }

    fn packed_offer(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
    ) -> Result<(bool, Option<wire::PackedOffer>)> {
        self.0
            .lock()
            .unwrap()
            .as_mut()
            .ok_or_else(|| invalid("pool rank records are not initialized"))?
            .packed_offer(key, first, pages, row)
    }

    fn read_packed(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<usize> {
        self.0
            .lock()
            .unwrap()
            .as_mut()
            .ok_or_else(|| invalid("pool rank records are not initialized"))?
            .read_packed(key, first, pages, row, dst)
    }

    fn fill_packed(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<usize> {
        self.0
            .lock()
            .unwrap()
            .as_mut()
            .ok_or_else(|| invalid("pool rank records are not initialized"))?
            .fill_packed(key, first, pages, row, dst)
    }

    fn clear_cache(&mut self) {
        if let Some(records) = self.0.lock().unwrap().as_mut() {
            records.clear_cache();
        }
    }
}

#[cfg(test)]
mod tests;
