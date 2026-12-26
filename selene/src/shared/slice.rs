/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Rank slices of windows.
//!
//! A window holds whole page records, then optionally the row record. Within a page record
//! the ranks follow each other, each rank's planes padded to a block (the record layout of
//! [`crate::geometry::Layout`]), so one rank's slice of one page is contiguous, and the
//! slices of one rank in a window are `pages` strided pieces plus one row piece. When the
//! ranks of an instance are separate processes, each reads and writes only its own slices of
//! the manager's windows; the records at rest are the ordinary composite records.
//!
//! [`SliceLayout`] is the one place that arithmetic lives, for the manager and the instance.

use super::identity::Geometry;
use crate::{Error, Result, geometry::padded_bytes, record::checksum};

/// Where one rank's bytes lie in a page record and in the row record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankSlice {
    pub page_offset: u64,
    pub page_len: u64,
    pub row_offset: u64,
    pub row_len: u64,
}

/// Transfer checksums of one rank's slices of a window: one xxh3 per page and one for the
/// row when the window has it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SliceSums {
    pub pages: Vec<u64>,
    pub row: Option<u64>,
}

/// The slices of every rank of a geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceLayout {
    ranks: Vec<RankSlice>,
    page_record: u64,
    row_record: u64,
}

impl SliceLayout {
    pub fn new(geometry: &Geometry) -> Result<Self> {
        if geometry.ranks.is_empty() {
            return Err(Error::new("a geometry has at least one rank"));
        }
        let (mut page, mut row) = (0u64, 0u64);
        let mut ranks = Vec::with_capacity(geometry.ranks.len());
        for rank in &geometry.ranks {
            let page_len = rank.plane_bytes.iter().try_fold(0u64, |acc, &b| {
                if b == 0 {
                    return Err(Error::new("a rank has an empty plane or row"));
                }
                let p = padded_bytes(b).ok_or_else(|| Error::new("plane padded byte overflow"))?;
                acc.checked_add(p)
                    .ok_or_else(|| Error::new("page padded byte overflow"))
            })?;
            let row_len = padded_bytes(rank.row_bytes)
                .ok_or_else(|| Error::new("row padded byte overflow"))?;
            if page_len == 0 || row_len == 0 {
                return Err(Error::new("a rank has an empty plane or row"));
            }
            ranks.push(RankSlice {
                page_offset: page,
                page_len,
                row_offset: row,
                row_len,
            });
            page = page
                .checked_add(page_len)
                .ok_or_else(|| Error::new("page record size overflow"))?;
            row = row
                .checked_add(row_len)
                .ok_or_else(|| Error::new("row record size overflow"))?;
        }
        if page != geometry.page_record_bytes || row != geometry.row_record_bytes {
            return Err(Error::new(
                "the geometry's record sizes disagree with its ranks",
            ));
        }
        Ok(Self {
            ranks,
            page_record: page,
            row_record: row,
        })
    }

    /// The same record transferred by one process as one rank.
    pub fn whole(&self) -> Self {
        Self {
            ranks: vec![RankSlice {
                page_offset: 0,
                page_len: self.page_record,
                row_offset: 0,
                row_len: self.row_record,
            }],
            page_record: self.page_record,
            row_record: self.row_record,
        }
    }

    /// Ranks of the instance.
    pub fn world(&self) -> usize {
        self.ranks.len()
    }

    pub fn rank(&self, rank: usize) -> &RankSlice {
        &self.ranks[rank]
    }

    pub fn page_record_bytes(&self) -> u64 {
        self.page_record
    }

    pub fn row_record_bytes(&self) -> u64 {
        self.row_record
    }

    fn rank_checked(&self, rank: usize) -> Result<&RankSlice> {
        self.ranks
            .get(rank)
            .ok_or_else(|| Error::new("no such rank"))
    }

    fn checked_slice_bytes_for(rank: &RankSlice, pages: u32, row: bool) -> Option<u64> {
        let page_bytes = u64::from(pages).checked_mul(rank.page_len)?;
        page_bytes.checked_add(if row { rank.row_len } else { 0 })
    }

    fn checked_page_at_for(&self, rank: &RankSlice, page: u32) -> Option<u64> {
        u64::from(page)
            .checked_mul(self.page_record)?
            .checked_add(rank.page_offset)
    }

    fn checked_row_at_for(&self, rank: &RankSlice, pages: u32) -> Option<u64> {
        u64::from(pages)
            .checked_mul(self.page_record)?
            .checked_add(rank.row_offset)
    }

    /// Checked bytes of a whole window of `pages` page records and the row if `row`.
    pub fn checked_window_bytes(&self, pages: u32, row: bool) -> Option<u64> {
        u64::from(pages)
            .checked_mul(self.page_record)?
            .checked_add(if row { self.row_record } else { 0 })
    }

    /// Bytes of a whole window of `pages` page records and the row if `row`.
    pub fn window_bytes(&self, pages: u32, row: bool) -> u64 {
        self.checked_window_bytes(pages, row)
            .expect("window byte length overflow")
    }

    /// Checked bytes of one rank's slices of such a window, packed back to back.
    pub fn checked_slice_bytes(&self, rank: usize, pages: u32, row: bool) -> Option<u64> {
        Self::checked_slice_bytes_for(self.ranks.get(rank)?, pages, row)
    }

    /// Bytes of one rank's slices of such a window, packed back to back (its pages in order,
    /// then its row): the length of that rank's data-channel shape.
    pub fn slice_bytes(&self, rank: usize, pages: u32, row: bool) -> u64 {
        self.checked_slice_bytes(rank, pages, row)
            .expect("slice byte length overflow")
    }

    /// Checked offset inside the window of rank `rank`'s slice of page `page`.
    pub fn checked_page_at(&self, rank: usize, page: u32) -> Option<u64> {
        self.checked_page_at_for(self.ranks.get(rank)?, page)
    }

    /// Offset inside the window of rank `rank`'s slice of page `page`.
    pub fn page_at(&self, rank: usize, page: u32) -> u64 {
        self.checked_page_at(rank, page)
            .expect("page slice offset overflow")
    }

    /// Checked offset inside a window of `pages` pages of rank `rank`'s slice of the row.
    pub fn checked_row_at(&self, rank: usize, pages: u32) -> Option<u64> {
        self.checked_row_at_for(self.ranks.get(rank)?, pages)
    }

    /// Offset inside a window of `pages` pages of rank `rank`'s slice of the row.
    pub fn row_at(&self, rank: usize, pages: u32) -> u64 {
        self.checked_row_at(rank, pages)
            .expect("row slice offset overflow")
    }

    fn check(&self, rank: usize, window: usize, pages: u32, row: bool) -> Result<&RankSlice> {
        let r = self.rank_checked(rank)?;
        let expected = self
            .checked_window_bytes(pages, row)
            .ok_or_else(|| Error::new("a window's length overflows"))?;
        let expected =
            usize::try_from(expected).map_err(|_| Error::new("a window's length overflows"))?;
        if expected != window {
            return Err(Error::new("a window's length does not fit its pages"));
        }
        Ok(r)
    }

    fn check_slice(
        rank: &RankSlice,
        packed: usize,
        pages: u32,
        row: bool,
        mismatch_msg: &'static str,
    ) -> Result<()> {
        let expected = Self::checked_slice_bytes_for(rank, pages, row)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or_else(|| Error::new("a packed slice's length overflows"))?;
        if expected != packed {
            return Err(Error::new(mismatch_msg));
        }
        Ok(())
    }

    /// Copy rank `rank`'s slices out of `window` into `out`, packed: pages in order, then
    /// the row.
    pub fn gather(
        &self,
        rank: usize,
        window: &[u8],
        pages: u32,
        row: bool,
        out: &mut [u8],
    ) -> Result<()> {
        let r = self.check(rank, window.len(), pages, row)?;
        Self::check_slice(
            r,
            out.len(),
            pages,
            row,
            "a packed slice's length does not fit its pages",
        )?;
        let mut at = 0usize;
        for page in 0..pages {
            let from = self.page_at(rank, page) as usize;
            let len = r.page_len as usize;
            out[at..at + len].copy_from_slice(&window[from..from + len]);
            at += len;
        }
        if row {
            let from = self.row_at(rank, pages) as usize;
            let len = r.row_len as usize;
            out[at..].copy_from_slice(&window[from..from + len]);
        }
        Ok(())
    }

    /// The inverse of [`gather`](Self::gather): write packed bytes into rank `rank`'s slices.
    pub fn scatter(
        &self,
        rank: usize,
        window: &mut [u8],
        pages: u32,
        row: bool,
        packed: &[u8],
    ) -> Result<()> {
        let r = self.check(rank, window.len(), pages, row)?;
        Self::check_slice(
            r,
            packed.len(),
            pages,
            row,
            "a packed slice's length does not fit its pages",
        )?;
        let mut at = 0usize;
        for page in 0..pages {
            let to = self.page_at(rank, page) as usize;
            let len = r.page_len as usize;
            window[to..to + len].copy_from_slice(&packed[at..at + len]);
            at += len;
        }
        if row {
            let to = self.row_at(rank, pages) as usize;
            let len = r.row_len as usize;
            window[to..to + len].copy_from_slice(&packed[at..]);
        }
        Ok(())
    }

    /// Write packed bytes into rank `rank`'s slices of a shared window buffer
    /// without forming a mutable reference over other ranks' slices.
    ///
    /// Always validates `rank`, `window_len`, and `packed.len()` against the
    /// layout first. When `pages == 0` and `row == false` (so `window_len == 0`
    /// and `packed.is_empty()`), returns `Ok(())` without inspecting or
    /// dereferencing `window`. For nonempty windows (`pages > 0 || row`),
    /// returns `Err` before writing when `window` is null,
    /// `window_len > isize::MAX`, the window address range overflows `usize`,
    /// or `packed` overlaps rank `rank`'s destination slices.
    ///
    /// # Safety
    /// Whenever the call passes the runtime checks above and writes bytes
    /// (`pages > 0 || row`):
    /// - `window` must point to a single allocated object covering at least
    ///   `window_len` bytes valid for this call (so `window.add(offset)` stays
    ///   within bounds).
    /// - Every byte in rank `rank`'s slices inside `window..window + window_len`
    ///   must be writable, with no concurrent reader or writer and no live Rust
    ///   reference (`&` or `&mut`) aliasing those bytes.
    pub unsafe fn scatter_disjoint(
        &self,
        rank: usize,
        window: *mut u8,
        window_len: usize,
        pages: u32,
        row: bool,
        packed: &[u8],
    ) -> Result<()> {
        let r = self.check(rank, window_len, pages, row)?;
        Self::check_slice(
            r,
            packed.len(),
            pages,
            row,
            "a packed slice's length does not fit its pages",
        )?;
        if window_len == 0 {
            return Ok(());
        }
        if window.is_null() {
            return Err(Error::new("null shared window pointer"));
        }
        if window_len > isize::MAX as usize {
            return Err(Error::new("shared window length exceeds isize::MAX"));
        }
        let page_len = usize::try_from(r.page_len)
            .map_err(|_| Error::new("a page slice's length exceeds address space"))?;
        let row_len = usize::try_from(r.row_len)
            .map_err(|_| Error::new("a row slice's length exceeds address space"))?;
        let window_start = window.addr();
        let Some(window_end) = window_start.checked_add(window_len) else {
            return Err(Error::new("shared window address range overflow"));
        };
        let packed_start = packed.as_ptr().addr();
        let packed_end = packed_start.saturating_add(packed.len());
        if packed_start < window_end && window_start < packed_end {
            for page in 0..pages {
                let to = self
                    .checked_page_at_for(r, page)
                    .and_then(|off| usize::try_from(off).ok())
                    .filter(|&off| {
                        off.checked_add(page_len)
                            .is_some_and(|end| end <= window_len)
                    })
                    .ok_or_else(|| Error::new("a page slice offset exceeds window bounds"))?;
                let dst_start = window_start + to;
                let dst_end = dst_start + page_len;
                if packed_start < dst_end && dst_start < packed_end {
                    return Err(Error::new(
                        "packed slice overlaps rank destination in shared window",
                    ));
                }
            }
            if row {
                let to = self
                    .checked_row_at_for(r, pages)
                    .and_then(|off| usize::try_from(off).ok())
                    .filter(|&off| {
                        off.checked_add(row_len)
                            .is_some_and(|end| end <= window_len)
                    })
                    .ok_or_else(|| Error::new("a row slice offset exceeds window bounds"))?;
                let dst_start = window_start + to;
                let dst_end = dst_start + row_len;
                if packed_start < dst_end && dst_start < packed_end {
                    return Err(Error::new(
                        "packed slice overlaps rank destination in shared window",
                    ));
                }
            }
        }
        let mut at = 0usize;
        for page in 0..pages {
            let to = self
                .checked_page_at_for(r, page)
                .and_then(|off| usize::try_from(off).ok())
                .filter(|&off| {
                    off.checked_add(page_len)
                        .is_some_and(|end| end <= window_len)
                })
                .ok_or_else(|| Error::new("a page slice offset exceeds window bounds"))?;
            // SAFETY: `check`, `check_slice`, and the bounds check above verified
            // `[to..to + page_len]` lies inside `window_len <= isize::MAX` and `packed.len()`
            // without overflow, `window` is non-null, `packed` does not overlap rank `rank`'s
            // destination slices, and rank `rank`'s slices are disjoint from other ranks' slices.
            unsafe {
                std::ptr::copy_nonoverlapping(packed.as_ptr().add(at), window.add(to), page_len);
            }
            at += page_len;
        }
        if row {
            let to = self
                .checked_row_at_for(r, pages)
                .and_then(|off| usize::try_from(off).ok())
                .filter(|&off| {
                    off.checked_add(row_len)
                        .is_some_and(|end| end <= window_len)
                })
                .ok_or_else(|| Error::new("a row slice offset exceeds window bounds"))?;
            // SAFETY: as above.
            unsafe {
                std::ptr::copy_nonoverlapping(packed.as_ptr().add(at), window.add(to), row_len);
            }
        }
        Ok(())
    }

    /// Transfer checksums of rank `rank`'s slice of one page of `window`.
    pub fn page_sum(&self, rank: usize, window: &[u8], page: u32) -> u64 {
        let from =
            usize::try_from(self.page_at(rank, page)).expect("page slice offset exceeds usize");
        let len =
            usize::try_from(self.ranks[rank].page_len).expect("page slice length exceeds usize");
        let end = from.checked_add(len).expect("page slice end overflow");
        checksum(&window[from..end])
    }

    /// Transfer checksum of rank `rank`'s slice of the row of a window of `pages` pages.
    pub fn row_sum(&self, rank: usize, window: &[u8], pages: u32) -> u64 {
        let from =
            usize::try_from(self.row_at(rank, pages)).expect("row slice offset exceeds usize");
        let len =
            usize::try_from(self.ranks[rank].row_len).expect("row slice length exceeds usize");
        let end = from.checked_add(len).expect("row slice end overflow");
        checksum(&window[from..end])
    }

    /// All of rank `rank`'s transfer checksums for `window`.
    pub fn slice_sums(
        &self,
        rank: usize,
        window: &[u8],
        pages: u32,
        row: bool,
    ) -> Result<SliceSums> {
        let _ = self.check(rank, window.len(), pages, row)?;
        Ok(SliceSums {
            pages: (0..pages).map(|p| self.page_sum(rank, window, p)).collect(),
            row: row.then(|| self.row_sum(rank, window, pages)),
        })
    }

    /// Checksums of a channel window holding one rank's packed records.
    pub fn packed_sums(
        &self,
        rank: usize,
        window: &[u8],
        pages: u32,
        row: bool,
    ) -> Result<SliceSums> {
        let mine = self.rank_checked(rank)?;
        Self::check_slice(
            mine,
            window.len(),
            pages,
            row,
            "a window's length does not fit its slices",
        )?;
        let (page_sums, page_bytes) = if pages == 0 {
            (Vec::new(), 0usize)
        } else {
            let stride = mine.page_len as usize;
            let page_bytes = (u64::from(pages) * mine.page_len) as usize;
            (
                window[..page_bytes]
                    .chunks_exact(stride)
                    .map(checksum)
                    .collect(),
                page_bytes,
            )
        };
        Ok(SliceSums {
            pages: page_sums,
            row: row.then(|| checksum(&window[page_bytes..])),
        })
    }

    /// The stored checksums of `window`: one xxh3 per whole page record, and one over the
    /// whole row record.
    pub fn whole_sums(&self, window: &[u8], pages: u32, row: bool) -> Result<SliceSums> {
        let expected = self
            .checked_window_bytes(pages, row)
            .and_then(|bytes| usize::try_from(bytes).ok());
        if expected != Some(window.len()) {
            return Err(Error::new("a window's length does not fit its pages"));
        }
        let (page_sums, page_bytes) = if pages == 0 {
            (Vec::new(), 0usize)
        } else {
            let stride = self.page_record as usize;
            let page_bytes = (u64::from(pages) * self.page_record) as usize;
            (
                window[..page_bytes]
                    .chunks_exact(stride)
                    .map(checksum)
                    .collect(),
                page_bytes,
            )
        };
        Ok(SliceSums {
            pages: page_sums,
            row: row.then(|| checksum(&window[page_bytes..])),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::identity::RankPlanes;

    fn geometry(world: usize) -> Geometry {
        let rank = RankPlanes {
            plane_bytes: vec![4096, 5000],
            row_bytes: 4096,
        };
        Geometry {
            page_tokens: 64,
            ranks: vec![rank; world],
            page_record_bytes: world as u64 * 12288,
            row_record_bytes: world as u64 * 4096,
        }
    }

    fn window(layout: &SliceLayout, pages: u32, row: bool) -> Vec<u8> {
        // Every byte says which rank, page and offset it belongs to.
        let mut bytes = vec![0u8; layout.window_bytes(pages, row) as usize];
        for rank in 0..layout.world() {
            for page in 0..pages {
                let at = layout.page_at(rank, page) as usize;
                for i in 0..layout.rank(rank).page_len as usize {
                    bytes[at + i] = (rank * 31 + page as usize * 7 + i) as u8;
                }
            }
            if row {
                let at = layout.row_at(rank, pages) as usize;
                for i in 0..layout.rank(rank).row_len as usize {
                    bytes[at + i] = (rank * 13 + 200 + i) as u8;
                }
            }
        }
        bytes
    }

    #[test]
    fn slices_tile_the_record_and_pad_to_blocks() {
        for world in 1..=8 {
            let layout = SliceLayout::new(&geometry(world)).unwrap();
            assert_eq!(layout.world(), world);
            let mut next = 0;
            for rank in 0..world {
                let r = layout.rank(rank);
                assert_eq!(r.page_offset, next);
                assert_eq!(r.page_len, 12288);
                assert_eq!(r.row_len, 4096);
                next += r.page_len;
            }
            assert_eq!(next, layout.page_record_bytes());
            assert_eq!(layout.slice_bytes(0, 3, true), 3 * 12288 + 4096);
            assert_eq!(layout.slice_bytes(0, 0, true), 4096);
            let whole = layout.whole();
            assert_eq!(whole.world(), 1);
            assert_eq!(whole.rank(0).page_offset, 0);
            assert_eq!(whole.rank(0).page_len, layout.page_record_bytes());
            assert_eq!(whole.rank(0).row_offset, 0);
            assert_eq!(whole.rank(0).row_len, layout.row_record_bytes());
            assert_eq!(whole.page_record_bytes(), layout.page_record_bytes());
            assert_eq!(whole.row_record_bytes(), layout.row_record_bytes());
        }
    }

    #[test]
    fn mismatched_sizes_are_refused() {
        let mut g = geometry(2);
        g.page_record_bytes += 4096;
        assert!(SliceLayout::new(&g).is_err());
        let mut g = geometry(2);
        g.row_record_bytes += 4096;
        assert!(SliceLayout::new(&g).is_err());
        let mut g = geometry(2);
        g.ranks.clear();
        assert!(SliceLayout::new(&g).is_err());
    }

    #[test]
    fn gather_and_scatter_round_trip_every_rank_without_touching_the_others() {
        for world in [1usize, 2, 3, 4, 8] {
            for (pages, row) in [(0u32, true), (1, false), (3, true), (5, false)] {
                let layout = SliceLayout::new(&geometry(world)).unwrap();
                let source = window(&layout, pages, row);
                let mut rebuilt = vec![0xEEu8; source.len()];
                for rank in 0..world {
                    let mut packed = vec![0u8; layout.slice_bytes(rank, pages, row) as usize];
                    layout
                        .gather(rank, &source, pages, row, &mut packed)
                        .unwrap();
                    // Scatter into a window where every other rank's bytes are a sentinel.
                    let mut one = vec![0xEEu8; source.len()];
                    layout.scatter(rank, &mut one, pages, row, &packed).unwrap();
                    for other in 0..world {
                        for page in 0..pages {
                            let at = layout.page_at(other, page) as usize;
                            let len = layout.rank(other).page_len as usize;
                            let expect = if other == rank { &source } else { &one };
                            if other == rank {
                                assert_eq!(&one[at..at + len], &expect[at..at + len]);
                            } else {
                                assert!(one[at..at + len].iter().all(|b| *b == 0xEE));
                            }
                        }
                    }
                    layout
                        .scatter(rank, &mut rebuilt, pages, row, &packed)
                        .unwrap();
                }
                assert_eq!(rebuilt, source, "world {world} pages {pages} row {row}");
            }
        }
    }

    #[test]
    fn slice_and_whole_sums_cover_what_they_name() {
        let layout = SliceLayout::new(&geometry(3)).unwrap();
        let mut bytes = window(&layout, 2, true);
        let whole = layout.whole_sums(&bytes, 2, true).unwrap();
        let slices: Vec<_> = (0..3)
            .map(|r| layout.slice_sums(r, &bytes, 2, true).unwrap())
            .collect();
        // One flipped byte in rank 1's slice of page 1 changes that slice's sum, the
        // page's whole sum, and nothing else.
        bytes[layout.page_at(1, 1) as usize + 5] ^= 1;
        let whole2 = layout.whole_sums(&bytes, 2, true).unwrap();
        assert_eq!(whole.pages[0], whole2.pages[0]);
        assert_ne!(whole.pages[1], whole2.pages[1]);
        assert_eq!(whole.row, whole2.row);
        for (r, before) in slices.iter().enumerate() {
            let now = layout.slice_sums(r, &bytes, 2, true).unwrap();
            if r == 1 {
                assert_eq!(before.pages[0], now.pages[0]);
                assert_ne!(before.pages[1], now.pages[1]);
            } else {
                assert_eq!(*before, now);
            }
        }
        assert!(layout.slice_sums(3, &bytes, 2, true).is_err());
        assert!(layout.slice_sums(0, &bytes, 1, true).is_err());
    }

    #[test]
    fn scatter_disjoint_matches_gather_across_ranks() {
        let layout = SliceLayout::new(&geometry(3)).unwrap();
        let expected = window(&layout, 2, true);
        let mut out = vec![0u8; expected.len()];
        let base = out.as_mut_ptr();
        let len = out.len();
        for rank in 0..3 {
            let mut packed = vec![0u8; layout.slice_bytes(rank, 2, true) as usize];
            layout
                .gather(rank, &expected, 2, true, &mut packed)
                .unwrap();
            // SAFETY: `out` is valid for `len` bytes and each rank's slices are disjoint.
            unsafe {
                layout
                    .scatter_disjoint(rank, base, len, 2, true, &packed)
                    .unwrap();
            }
        }
        assert_eq!(out, expected);
    }

    #[test]
    fn new_rejects_empty_individual_plane_and_size_overflows() {
        let zero_plane = Geometry {
            page_tokens: 64,
            ranks: vec![RankPlanes {
                plane_bytes: vec![4096, 0],
                row_bytes: 4096,
            }],
            page_record_bytes: 4096,
            row_record_bytes: 4096,
        };
        assert!(SliceLayout::new(&zero_plane).is_err());

        let no_planes = Geometry {
            page_tokens: 64,
            ranks: vec![RankPlanes {
                plane_bytes: Vec::new(),
                row_bytes: 4096,
            }],
            page_record_bytes: 0,
            row_record_bytes: 4096,
        };
        assert!(SliceLayout::new(&no_planes).is_err());

        let zero_row = Geometry {
            page_tokens: 64,
            ranks: vec![RankPlanes {
                plane_bytes: vec![4096],
                row_bytes: 0,
            }],
            page_record_bytes: 4096,
            row_record_bytes: 0,
        };
        assert!(SliceLayout::new(&zero_row).is_err());

        let padded_overflow = Geometry {
            page_tokens: 64,
            ranks: vec![RankPlanes {
                plane_bytes: vec![u64::MAX],
                row_bytes: 4096,
            }],
            page_record_bytes: 0,
            row_record_bytes: 4096,
        };
        assert!(SliceLayout::new(&padded_overflow).is_err());

        let sum_overflow = Geometry {
            page_tokens: 64,
            ranks: vec![
                RankPlanes {
                    plane_bytes: vec![1u64 << 63],
                    row_bytes: 4096,
                },
                RankPlanes {
                    plane_bytes: vec![1u64 << 63],
                    row_bytes: 4096,
                },
            ],
            page_record_bytes: 0,
            row_record_bytes: 8192,
        };
        assert!(SliceLayout::new(&sum_overflow).is_err());

        let row_sum_overflow = Geometry {
            page_tokens: 64,
            ranks: vec![
                RankPlanes {
                    plane_bytes: vec![4096],
                    row_bytes: 1u64 << 63,
                },
                RankPlanes {
                    plane_bytes: vec![4096],
                    row_bytes: 1u64 << 63,
                },
            ],
            page_record_bytes: 8192,
            row_record_bytes: 0,
        };
        assert!(SliceLayout::new(&row_sum_overflow).is_err());
    }

    #[test]
    fn packed_sums_matches_slice_sums_and_rejects_bad_rank_or_length() {
        let asymmetric = Geometry {
            page_tokens: 64,
            ranks: vec![
                RankPlanes {
                    plane_bytes: vec![4096],
                    row_bytes: 4096,
                },
                RankPlanes {
                    plane_bytes: vec![4096, 5000],
                    row_bytes: 8192,
                },
            ],
            page_record_bytes: 4096 + 12288,
            row_record_bytes: 4096 + 8192,
        };
        let layout = SliceLayout::new(&asymmetric).unwrap();
        for (pages, row) in [(0u32, false), (0, true), (2, false), (2, true)] {
            let bytes = window(&layout, pages, row);
            for rank in 0..layout.world() {
                let mut packed = vec![0u8; layout.slice_bytes(rank, pages, row) as usize];
                layout
                    .gather(rank, &bytes, pages, row, &mut packed)
                    .unwrap();
                let from_packed = layout.packed_sums(rank, &packed, pages, row).unwrap();
                let from_window = layout.slice_sums(rank, &bytes, pages, row).unwrap();
                assert_eq!(from_packed, from_window);
            }
            let whole = layout.whole_sums(&bytes, pages, row).unwrap();
            assert_eq!(whole.pages.len(), pages as usize);
            assert_eq!(whole.row.is_some(), row);
        }
        assert!(layout.packed_sums(layout.world(), &[], 0, false).is_err());
        assert!(layout.packed_sums(0, &[0u8; 4096], 1, true).is_err());
        assert!(layout.whole_sums(&[0u8; 4096], 1, false).is_err());
    }

    #[test]
    fn byte_math_overflow_fails_closed_without_wraparound() {
        let huge = Geometry {
            page_tokens: 64,
            ranks: vec![RankPlanes {
                plane_bytes: vec![1u64 << 62],
                row_bytes: 4096,
            }],
            page_record_bytes: 1u64 << 62,
            row_record_bytes: 4096,
        };
        let layout = SliceLayout::new(&huge).unwrap();
        // Unchecked u64 arithmetic for 4 * (1 << 62) + 4096 wraps to 4096 in release builds.
        let mut buf = vec![0x5Au8; 4096];
        let mut out = vec![0xA5u8; 4096];
        assert!(layout.gather(0, &buf, 4, true, &mut out).is_err());
        assert!(layout.scatter(0, &mut buf, 4, true, &out).is_err());
        assert!(layout.slice_sums(0, &buf, 4, true).is_err());
        assert!(layout.packed_sums(0, &buf, 4, true).is_err());
        assert!(layout.whole_sums(&buf, 4, true).is_err());
        // SAFETY: `buf` is valid for 4096 bytes and disjoint from `out`; overflow must fail
        // before any copy runs.
        let err = unsafe { layout.scatter_disjoint(0, buf.as_mut_ptr(), buf.len(), 4, true, &out) };
        assert!(err.is_err());
        assert!(buf.iter().all(|&b| b == 0x5A));
        assert!(std::panic::catch_unwind(|| layout.window_bytes(4, true)).is_err());
        assert!(std::panic::catch_unwind(|| layout.slice_bytes(0, 4, true)).is_err());
        assert!(std::panic::catch_unwind(|| layout.page_at(0, 4)).is_err());
        assert!(std::panic::catch_unwind(|| layout.row_at(0, 4)).is_err());
        assert!(std::panic::catch_unwind(|| layout.page_sum(0, &buf, 4)).is_err());
        assert!(std::panic::catch_unwind(|| layout.row_sum(0, &buf, 4)).is_err());
    }

    #[test]
    fn scatter_disjoint_rejects_null_and_overlapping_buffers_and_allows_empty_window() {
        let layout = SliceLayout::new(&geometry(3)).unwrap();
        // SAFETY: zero-length window performs no pointer arithmetic or copies.
        unsafe {
            layout
                .scatter_disjoint(0, std::ptr::null_mut(), 0, 0, false, &[])
                .unwrap();
        }

        let window_len = layout.window_bytes(1, false) as usize;
        let packed = vec![0x33u8; layout.slice_bytes(0, 1, false) as usize];
        // SAFETY: null pointer must be rejected before entering the copy loop.
        let null_err = unsafe {
            layout.scatter_disjoint(0, std::ptr::null_mut(), window_len, 1, false, &packed)
        };
        assert!(null_err.is_err());
        assert!(
            unsafe {
                layout.scatter_disjoint(layout.world(), std::ptr::null_mut(), 0, 0, false, &[])
            }
            .is_err()
        );

        // Overlap strictly on page 1 (not page 0) must be rejected before any write runs,
        // leaving page 0 untouched.
        let layout2 = SliceLayout::new(&geometry(2)).unwrap();
        let mut shared = vec![0x7Cu8; layout2.window_bytes(2, false) as usize];
        let rank0_page0_len = layout2.rank(0).page_len as usize;
        let rank0_len = layout2.slice_bytes(0, 2, false) as usize;
        shared[rank0_page0_len..rank0_page0_len + rank0_len].fill(0x33);
        let base = shared.as_mut_ptr();
        let len = shared.len();
        // SAFETY: `overlap` is within `shared` and rejected before any write occurs.
        let overlap_err = unsafe {
            let overlap = std::slice::from_raw_parts(base.add(rank0_page0_len), rank0_len);
            layout2.scatter_disjoint(0, base, len, 2, false, overlap)
        };
        assert!(overlap_err.is_err());
        assert!(shared[..rank0_page0_len].iter().all(|&b| b == 0x7C));

        // Overlap strictly on the trailing row (not page 0) must also fail before copying page 0.
        let mut shared_row = vec![0x7Cu8; layout.window_bytes(1, true) as usize];
        let row_overlap_len = layout.slice_bytes(0, 1, true) as usize;
        let row_overlap_start = layout.page_at(2, 0) as usize;
        shared_row[row_overlap_start..row_overlap_start + row_overlap_len].fill(0x44);
        let base_row = shared_row.as_mut_ptr();
        let len_row = shared_row.len();
        // SAFETY: `overlap` is within `shared_row` and rejected before any write occurs.
        let row_overlap_err = unsafe {
            let overlap =
                std::slice::from_raw_parts(base_row.add(row_overlap_start), row_overlap_len);
            layout.scatter_disjoint(0, base_row, len_row, 1, true, overlap)
        };
        assert!(row_overlap_err.is_err());
        assert!(
            shared_row[..layout.rank(0).page_len as usize]
                .iter()
                .all(|&b| b == 0x7C)
        );

        // Adjacent non-overlapping slices inside the same allocation (packed_end == dst_start
        // and dst_end == packed_start) must succeed without falsely triggering overlap.
        let mut adj = vec![0x11u8; layout2.window_bytes(1, false) as usize];
        let half = layout2.rank(0).page_len as usize;
        adj[half..].fill(0x22);
        let adj_base = adj.as_mut_ptr();
        let adj_len = adj.len();
        // SAFETY: rank 0 owns `[0..half)` while `packed` reads `[half..adj_len)`.
        unsafe {
            let src = std::slice::from_raw_parts(adj_base.add(half), half);
            layout2
                .scatter_disjoint(0, adj_base, adj_len, 1, false, src)
                .unwrap();
        }
        assert!(adj[..half].iter().all(|&b| b == 0x22));
        adj[..half].fill(0x55);
        let adj_base = adj.as_mut_ptr();
        // SAFETY: rank 1 owns `[half..adj_len)` while `packed` reads `[0..half)`.
        unsafe {
            let src = std::slice::from_raw_parts(adj_base, half);
            layout2
                .scatter_disjoint(1, adj_base, adj_len, 1, false, src)
                .unwrap();
        }
        assert!(adj[half..].iter().all(|&b| b == 0x55));

        // Window length exceeding `isize::MAX` must be rejected before pointer arithmetic or
        // copying, even when rank 0's own packed slice is a single 4 KiB page.
        let half_addr_space = (isize::MAX as u64) + 1;
        let oversize_layout = SliceLayout::new(&Geometry {
            page_tokens: 64,
            ranks: vec![
                RankPlanes {
                    plane_bytes: vec![4096],
                    row_bytes: 4096,
                },
                RankPlanes {
                    plane_bytes: vec![half_addr_space],
                    row_bytes: 4096,
                },
            ],
            page_record_bytes: half_addr_space + 4096,
            row_record_bytes: 8192,
        })
        .unwrap();
        let tiny_packed = vec![0x99u8; 4096];
        let oversize_window_len = usize::try_from(half_addr_space + 4096).unwrap();
        let non_null = std::ptr::without_provenance_mut::<u8>(4096);
        // SAFETY: `window_len > isize::MAX` fails before pointer arithmetic or copying runs.
        let isize_err = unsafe {
            oversize_layout.scatter_disjoint(
                0,
                non_null,
                oversize_window_len,
                1,
                false,
                &tiny_packed,
            )
        }
        .unwrap_err();
        assert!(isize_err.to_string().contains("isize::MAX"), "{isize_err}");

        // Address range wraparound (`window.addr() + window_len > usize::MAX`) must fail
        // before pointer arithmetic or copying runs.
        let wrap_ptr = std::ptr::without_provenance_mut::<u8>(usize::MAX - 4095);
        let wrap_packed = vec![0x66u8; layout2.slice_bytes(0, 1, false) as usize];
        let wrap_window_len = layout2.window_bytes(1, false) as usize;
        // SAFETY: `window.addr().checked_add(window_len)` fails before any copy runs.
        let wrap_err = unsafe {
            layout2.scatter_disjoint(0, wrap_ptr, wrap_window_len, 1, false, &wrap_packed)
        }
        .unwrap_err();
        assert!(
            wrap_err.to_string().contains("address range overflow"),
            "{wrap_err}"
        );
    }

    #[test]
    fn checked_arithmetic_and_scatter_disjoint_reject_overflow_and_null() {
        let huge = Geometry {
            page_tokens: 64,
            ranks: vec![
                RankPlanes {
                    plane_bytes: vec![1u64 << 32],
                    row_bytes: 4096,
                },
                RankPlanes {
                    plane_bytes: vec![1u64 << 32],
                    row_bytes: 4096,
                },
            ],
            page_record_bytes: 1u64 << 33,
            row_record_bytes: 8192,
        };
        let huge_layout = SliceLayout::new(&huge).unwrap();
        // 2^31 * 2^33 == 2^64 overflows u64 (would wrap to 0 without checked arithmetic).
        assert_eq!(huge_layout.checked_window_bytes(1u32 << 31, false), None);
        assert_eq!(
            huge_layout.checked_window_bytes((1u32 << 31) - 1, true),
            Some(u64::MAX - (1u64 << 33) + 1 + 8192)
        );
        assert_eq!(
            huge_layout.checked_slice_bytes(0, 1u32 << 31, false),
            Some(1u64 << 63)
        );
        assert_eq!(huge_layout.checked_page_at(0, 1u32 << 31), None);
        assert_eq!(huge_layout.checked_row_at(0, 1u32 << 31), None);

        // Even with window_len = 0 matching the wrapped u64 result, scatter_disjoint must
        // fail closed on overflow before touching any pointer.
        let mut scratch = [0xAAu8; 16];
        let err = unsafe {
            huge_layout.scatter_disjoint(0, scratch.as_mut_ptr(), 0, 1u32 << 31, false, &[])
        }
        .unwrap_err();
        assert!(err.to_string().contains("overflow"));
        assert_eq!(scratch, [0xAAu8; 16]);

        let layout = SliceLayout::new(&geometry(2)).unwrap();
        let len = layout.window_bytes(1, false) as usize;
        let packed = vec![0x5Au8; layout.slice_bytes(0, 1, false) as usize];
        let null_err =
            unsafe { layout.scatter_disjoint(0, std::ptr::null_mut(), len, 1, false, &packed) }
                .unwrap_err();
        assert!(null_err.to_string().contains("null"));
    }
}
