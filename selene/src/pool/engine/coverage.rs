/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Exact coverage of a claim or export by its windows.

use super::{super::wire, requester::ExpectedRecord};

/// Tracks which pages and row the windows issued so far have covered. A window
/// is accepted only if it extends the coverage exactly: ordinal order, inside the
/// record being filled, the row only in the window that completes the last
/// record's pages or in a window of its own after them (the manager keeps a row
/// out of a window that its pages already fill), and a length that matches its
/// pages.
pub(crate) struct Coverage {
    pub(crate) expected: Vec<ExpectedRecord>,
    packed: Vec<Option<crate::shared::packed::Layout>>,
    pub(crate) channel_rank: Option<u32>,
    pub(crate) outbound: bool,
    taken: Vec<u32>,
    cursor: usize,
    windows: u64,
}

impl Coverage {
    pub(crate) fn new(expected: Vec<ExpectedRecord>) -> Self {
        Self {
            packed: vec![None; expected.len()],
            channel_rank: None,
            outbound: false,
            taken: vec![0; expected.len()],
            expected,
            cursor: 0,
            windows: 0,
        }
    }

    fn validate_selection_records(&self, records: &[wire::Record]) -> Result<(), &'static str> {
        if self.windows != 0 {
            return Err("cannot change packed selection after windows have been accepted");
        }
        if records.len() != self.expected.len() {
            return Err("packed selection record count mismatch");
        }
        for (expected, r) in self.expected.iter().zip(records) {
            if r.first_page != expected.first_page
                || r.pages != expected.pages
                || r.row != expected.row
            {
                return Err("packed selection does not match expected record");
            }
        }
        Ok(())
    }

    pub(crate) fn select_packed(
        &mut self,
        records: &[wire::Record],
        caps: Option<&wire::CodecCaps>,
        page_tokens: u64,
        ranks: impl FnOnce() -> Vec<crate::record::RankSizes>,
    ) -> Result<(), &'static str> {
        self.validate_selection_records(records)?;
        if records.iter().all(|r| r.packed.is_none()) {
            self.packed.fill(None);
            return Ok(());
        }
        let caps = caps.ok_or("packed selection requires a negotiated profile")?;
        self.select_packed_inner(records, Some(caps), page_tokens, ranks)
    }

    pub(crate) fn select_packed_outbound(
        &mut self,
        records: &[wire::Record],
        page_tokens: u64,
        ranks: impl FnOnce() -> Vec<crate::record::RankSizes>,
    ) -> Result<(), &'static str> {
        self.validate_selection_records(records)?;
        self.select_packed_inner(records, None, page_tokens, ranks)
    }

    fn select_packed_inner(
        &mut self,
        records: &[wire::Record],
        inbound_caps: Option<&wire::CodecCaps>,
        page_tokens: u64,
        ranks: impl FnOnce() -> Vec<crate::record::RankSizes>,
    ) -> Result<(), &'static str> {
        if records.iter().all(|r| r.packed.is_none()) {
            self.packed.fill(None);
            return Ok(());
        }
        if page_tokens == 0 {
            return Err("zero page token count");
        }
        let ranks = ranks();
        let mut next = vec![None; self.expected.len()];
        for (i, (expected, r)) in self.expected.iter().zip(records).enumerate() {
            let Some(offer) = &r.packed else { continue };
            let first = (expected.key.consumed_tokens / page_tokens)
                .checked_sub(expected.pages.into())
                .ok_or("invalid packed first page")?;
            let layout =
                crate::shared::packed::Layout::new(offer.clone(), &ranks, first, expected.pages)
                    .map_err(|_| "invalid packed selection")?;
            let authorized = inbound_caps.is_none_or(|caps| layout.permits(caps, expected.row));
            if !authorized || expected.row != (layout.row_bytes() != 0) {
                return Err("incompatible packed selection");
            }
            next[i] = Some(layout);
        }
        self.packed = next;
        Ok(())
    }

    pub(crate) fn set_packed_layout(
        &mut self,
        record: usize,
        layout: crate::shared::packed::Layout,
    ) {
        if self.windows != 0 {
            return;
        }
        if let Some(slot) = self.packed.get_mut(record) {
            *slot = Some(layout);
        }
    }

    pub(crate) fn pinned_units(&self, spec: &wire::WindowSpec) -> Option<Vec<wire::PackedUnit>> {
        let r = usize::try_from(spec.record).ok()?;
        let layout = self.packed.get(r)?.as_ref()?;
        if spec.row && layout.row_bytes() == 0 {
            return None;
        }
        let first = if spec.page_count == 0 && spec.row {
            layout.page_count()
        } else {
            usize::try_from(spec.first_page.checked_sub(self.expected[r].first_page)?).ok()?
        };
        let count = usize::try_from(spec.page_count).ok()?;
        Some(
            layout
                .units(first, count, spec.row)?
                .iter()
                .filter(|u| {
                    self.channel_rank.is_none_or(|r| {
                        r == u.stored_rank || (!self.outbound && u.replicas.contains(&r))
                    })
                })
                .cloned()
                .collect(),
        )
    }

    /// Every record, page and the row has been covered once.
    pub(crate) fn complete(&self) -> bool {
        self.cursor == self.expected.len()
    }

    /// Accept `spec` as the next window and return the claim-order index of
    /// its first page.
    pub(crate) fn accept(
        &mut self,
        spec: &wire::WindowSpec,
        page_bytes: u64,
        row_bytes: u64,
    ) -> Result<u64, String> {
        if u64::from(spec.index) != self.windows {
            return Err(format!("window {} out of order or repeated", spec.index));
        }
        let record = usize::try_from(spec.record).map_err(|_| {
            format!(
                "window {} names record {}, expected {}",
                spec.index, spec.record, self.cursor
            )
        })?;
        if self.cursor >= self.expected.len() || record != self.cursor {
            return Err(format!(
                "window {} names record {record}, expected {}",
                spec.index, self.cursor
            ));
        }
        let expected = &self.expected[record];
        let taken = self.taken[record];
        let last = record + 1 == self.expected.len();
        let remaining = expected.pages - taken;
        // A window without pages carries only the row, once every page is in.
        let row_alone = spec.page_count == 0 && spec.row && last && expected.row && remaining == 0;
        // A row alone names no page, so no first page is checked for it.
        if (!row_alone
            && (expected.first_page.checked_add(taken) != Some(spec.first_page)
                || (spec.page_count != 0
                    && spec.first_page.checked_add(spec.page_count - 1).is_none())))
            || spec.page_count > remaining
            || (spec.page_count == 0 && !row_alone)
        {
            return Err(format!(
                "window {} does not extend the coverage",
                spec.index
            ));
        }
        let completes = spec.page_count == remaining;
        if spec.row && !(last && completes && expected.row) {
            return Err(format!("window {} carries the row wrongly", spec.index));
        }
        let row = if spec.row { row_bytes } else { 0 };
        let length = match (&self.packed[record], &spec.packed) {
            (None, None) => u64::from(spec.page_count)
                .checked_mul(page_bytes)
                .and_then(|bytes| bytes.checked_add(row))
                .ok_or_else(|| format!("window {} byte length overflow", spec.index))?,
            (Some(_), Some(window)) => {
                let units = self
                    .pinned_units(spec)
                    .ok_or("window outside packed selection")?;
                if units != window.units {
                    return Err("window differs from pinned selection".into());
                }
                units
                    .iter()
                    .try_fold(0u64, |acc, u| acc.checked_add(u.stored_length))
                    .ok_or_else(|| format!("window {} packed byte length overflow", spec.index))?
            }
            _ => return Err("window representation differs from pinned selection".into()),
        };
        if spec.length != length {
            return Err(format!("window {} has the wrong length", spec.index));
        }
        let dest = self.expected[..record]
            .iter()
            .try_fold(0u64, |acc, r| acc.checked_add(u64::from(r.pages)))
            .and_then(|before| before.checked_add(u64::from(taken)))
            .ok_or_else(|| format!("window {} claim page offset overflow", spec.index))?;
        self.taken[record] += spec.page_count;
        // The record is covered when its pages are in and, for the last, its row too.
        if completes && (!(last && expected.row) || spec.row) {
            self.cursor += 1;
        }
        self.windows += 1;
        Ok(dest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PrefixKey;

    const PAGE: u64 = 100;
    const ROW: u64 = 40;

    fn record(first_page: u32, pages: u32, row: bool) -> ExpectedRecord {
        ExpectedRecord {
            key: PrefixKey {
                consumed_tokens: 64,
                digest: [1; 16],
            },
            first_page,
            pages,
            row,
        }
    }

    fn window(index: u32, record: u32, first_page: u32, pages: u32, row: bool) -> wire::WindowSpec {
        wire::WindowSpec {
            index,
            record,
            first_page,
            page_count: pages,
            row,
            length: u64::from(pages) * PAGE + if row { ROW } else { 0 },
            ..Default::default()
        }
    }

    #[test]
    fn the_row_rides_with_the_last_pages_or_follows_in_a_window_of_its_own() {
        let mut together = Coverage::new(vec![record(0, 2, true)]);
        together
            .accept(&window(0, 0, 0, 2, true), PAGE, ROW)
            .unwrap();
        assert!(together.complete());

        let mut apart = Coverage::new(vec![record(0, 2, true)]);
        apart.accept(&window(0, 0, 0, 2, false), PAGE, ROW).unwrap();
        assert!(!apart.complete());
        // The manager names no page for a window that carries only the row.
        apart.accept(&window(1, 0, 0, 0, true), PAGE, ROW).unwrap();
        assert!(apart.complete());
    }

    #[test]
    fn a_misplaced_row_or_an_empty_window_is_refused() {
        let mut early = Coverage::new(vec![record(0, 2, true)]);
        assert!(early.accept(&window(0, 0, 0, 1, true), PAGE, ROW).is_err());
        // Pages cannot follow a record's row, and an ancestor never carries one.
        let mut ancestor = Coverage::new(vec![record(0, 1, true), record(1, 1, true)]);
        assert!(
            ancestor
                .accept(&window(0, 0, 0, 1, true), PAGE, ROW)
                .is_err()
        );
        let mut empty = Coverage::new(vec![record(0, 2, true)]);
        assert!(empty.accept(&window(0, 0, 0, 0, true), PAGE, ROW).is_err());
        // A row-only window needs a row to carry.
        let mut rowless = Coverage::new(vec![record(0, 2, false)]);
        rowless
            .accept(&window(0, 0, 0, 2, false), PAGE, ROW)
            .unwrap();
        assert!(rowless.complete());
        let mut without = Coverage::new(vec![record(0, 1, false), record(1, 1, false)]);
        without
            .accept(&window(0, 0, 0, 1, false), PAGE, ROW)
            .unwrap();
        assert!(
            without
                .accept(&window(1, 1, 1, 0, true), PAGE, ROW)
                .is_err()
        );
    }

    #[test]
    fn a_row_only_tail_is_one_window_with_no_pages() {
        let mut tail = Coverage::new(vec![record(3, 0, true)]);
        tail.accept(&window(0, 0, 3, 0, true), PAGE, ROW).unwrap();
        assert!(tail.complete());
    }

    fn expected_tokens(
        consumed_tokens: u64,
        first_page: u32,
        pages: u32,
        row: bool,
    ) -> ExpectedRecord {
        ExpectedRecord {
            key: PrefixKey {
                consumed_tokens,
                digest: [2; 16],
            },
            first_page,
            pages,
            row,
        }
    }

    fn one_rank_sizes() -> Vec<crate::record::RankSizes> {
        vec![crate::record::RankSizes {
            planes: vec![4096],
            row_bytes: 4096,
        }]
    }

    fn packed_caps() -> wire::CodecCaps {
        wire::CodecCaps {
            envelope_revision: crate::shared::packed::REVISION,
            receive_profiles: vec![vec![7u8; 32]],
        }
    }

    fn wire_record(
        first_page: u32,
        pages: u32,
        row: bool,
        packed: Option<wire::PackedOffer>,
    ) -> wire::Record {
        wire::Record {
            packed,
            key: None,
            first_page,
            pages,
            row,
        }
    }

    #[test]
    fn select_packed_validates_bounds_page_tokens_record_match_and_is_atomic() {
        let offer_p0 = crate::shared::packed::literal_offer(0, 4096, 4096, &[11], None);
        let offer_p1_row = crate::shared::packed::literal_offer(1, 4096, 4096, &[22], Some(33));
        let offer_two_pages = crate::shared::packed::literal_offer(0, 4096, 4096, &[11, 22], None);
        let caps = packed_caps();

        // 1. page_tokens == 0 fails closed without panicking or calling ranks().
        let mut cov = Coverage::new(vec![expected_tokens(64, 0, 1, false)]);
        let mut ranks_called = false;
        let err = cov
            .select_packed(
                &[wire_record(0, 1, false, Some(offer_p0.clone()))],
                Some(&caps),
                0,
                || {
                    ranks_called = true;
                    one_rank_sizes()
                },
            )
            .unwrap_err();
        assert_eq!(err, "zero page token count");
        assert!(!ranks_called);
        assert!(cov.packed[0].is_none());

        // 2. Record length mismatch (longer and shorter, packed and all-raw) fails closed in
        //    both select_packed and select_packed_outbound without panicking.
        let mut cov = Coverage::new(vec![expected_tokens(64, 0, 1, false)]);
        assert_eq!(
            cov.select_packed(
                &[
                    wire_record(0, 1, false, None),
                    wire_record(0, 1, false, Some(offer_p0.clone())),
                ],
                Some(&caps),
                64,
                one_rank_sizes,
            )
            .unwrap_err(),
            "packed selection record count mismatch"
        );
        assert_eq!(
            cov.select_packed(&[], Some(&caps), 64, one_rank_sizes)
                .unwrap_err(),
            "packed selection record count mismatch"
        );
        assert_eq!(
            cov.select_packed_outbound(
                &[
                    wire_record(0, 1, false, None),
                    wire_record(0, 1, false, Some(offer_p0.clone())),
                ],
                64,
                one_rank_sizes,
            )
            .unwrap_err(),
            "packed selection record count mismatch"
        );
        assert_eq!(
            cov.select_packed_outbound(&[], 64, one_rank_sizes)
                .unwrap_err(),
            "packed selection record count mismatch"
        );

        // 3. Wire record metadata mismatch (pages, row, first_page) fails closed.
        let mut cov = Coverage::new(vec![expected_tokens(128, 1, 1, false)]);
        assert_eq!(
            cov.select_packed(
                &[wire_record(1, 2, false, Some(offer_two_pages.clone()))],
                Some(&caps),
                64,
                one_rank_sizes,
            )
            .unwrap_err(),
            "packed selection does not match expected record"
        );
        assert_eq!(
            cov.select_packed(
                &[wire_record(1, 1, true, Some(offer_p1_row.clone()))],
                Some(&caps),
                64,
                one_rank_sizes,
            )
            .unwrap_err(),
            "packed selection does not match expected record"
        );
        assert_eq!(
            cov.select_packed(
                &[wire_record(0, 1, false, Some(offer_p0.clone()))],
                Some(&caps),
                64,
                one_rank_sizes,
            )
            .unwrap_err(),
            "packed selection does not match expected record"
        );
        assert!(cov.packed[0].is_none());

        // 4. Multi-record failure is atomic: record 0 valid + record 1 invalid leaves self.packed
        //    unchanged.
        let mut cov = Coverage::new(vec![
            expected_tokens(64, 0, 1, false),
            expected_tokens(128, 0, 1, true),
        ]);
        let bad_rowless = crate::shared::packed::literal_offer(1, 4096, 4096, &[22], None);
        assert!(
            cov.select_packed(
                &[
                    wire_record(0, 1, false, Some(offer_p0.clone())),
                    wire_record(0, 1, true, Some(bad_rowless)),
                ],
                Some(&caps),
                64,
                one_rank_sizes,
            )
            .is_err()
        );
        assert!(cov.packed[0].is_none());
        assert!(cov.packed[1].is_none());

        // 5. Valid selection installs both layouts; pinned_units rejects spec.row == true on the
        //    row-less record 0 and produces matching packed manifests for valid windows;
        //    subsequent failed re-selection preserves the valid layouts; subsequent all-raw and
        //    mixed re-selections clear obsolete layouts cleanly.
        assert_eq!(
            cov.select_packed(
                &[
                    wire_record(0, 1, false, Some(offer_p0.clone())),
                    wire_record(0, 1, true, Some(offer_p1_row.clone())),
                ],
                None,
                64,
                one_rank_sizes,
            )
            .unwrap_err(),
            "packed selection requires a negotiated profile"
        );
        cov.select_packed(
            &[
                wire_record(0, 1, false, Some(offer_p0.clone())),
                wire_record(0, 1, true, Some(offer_p1_row.clone())),
            ],
            Some(&caps),
            64,
            one_rank_sizes,
        )
        .unwrap();
        assert!(cov.packed[0].is_some());
        assert!(cov.packed[1].is_some());
        let bad_row_spec = wire::WindowSpec {
            index: 0,
            record: 0,
            first_page: 0,
            page_count: 0,
            row: true,
            ..Default::default()
        };
        assert!(cov.pinned_units(&bad_row_spec).is_none());

        // Verify packed accept() succeeds with pinned units, rejects raw window representation,
        // and rejects any packed/raw reselection or set_packed_layout after a window is accepted.
        let mut packed_cov = Coverage::new(vec![expected_tokens(128, 0, 2, false)]);
        packed_cov
            .select_packed(
                &[wire_record(0, 2, false, Some(offer_two_pages.clone()))],
                Some(&caps),
                64,
                one_rank_sizes,
            )
            .unwrap();
        let mut page0_spec = wire::WindowSpec {
            index: 0,
            record: 0,
            first_page: 0,
            page_count: 1,
            row: false,
            length: 4096,
            ..Default::default()
        };
        assert!(packed_cov.accept(&page0_spec, 4096, 4096).is_err());
        let expected_unit0 = vec![offer_two_pages.units[0].clone()];
        let expected_unit1 = vec![offer_two_pages.units[1].clone()];
        assert_eq!(
            packed_cov.pinned_units(&page0_spec),
            Some(expected_unit0.clone())
        );
        page0_spec.packed = Some(wire::PackedWindow {
            units: expected_unit0.clone(),
        });
        assert_eq!(packed_cov.accept(&page0_spec, 4096, 4096), Ok(0));
        assert_eq!(packed_cov.taken[0], 1);
        assert_eq!(packed_cov.windows, 1);

        // Reselection after window 0 is rejected and preserves the pinned layout and counters.
        assert_eq!(
            packed_cov
                .select_packed(&[wire_record(0, 2, false, None)], None, 64, one_rank_sizes)
                .unwrap_err(),
            "cannot change packed selection after windows have been accepted"
        );
        assert_eq!(
            packed_cov
                .select_packed_outbound(&[wire_record(0, 2, false, None)], 64, one_rank_sizes)
                .unwrap_err(),
            "cannot change packed selection after windows have been accepted"
        );
        assert!(packed_cov.packed[0].is_some());
        assert_eq!(packed_cov.taken[0], 1);
        assert_eq!(packed_cov.windows, 1);

        // A raw second page or mismatched packed units (page 0's units for page 1) are rejected
        // without mutating state; the independent page 1 unit completes cleanly.
        let mut page1_spec = wire::WindowSpec {
            index: 1,
            record: 0,
            first_page: 1,
            page_count: 1,
            row: false,
            length: 4096,
            ..Default::default()
        };
        assert!(packed_cov.accept(&page1_spec, 4096, 4096).is_err());
        page1_spec.packed = Some(wire::PackedWindow {
            units: expected_unit0,
        });
        assert!(packed_cov.accept(&page1_spec, 4096, 4096).is_err());
        assert_eq!(packed_cov.taken[0], 1);
        assert_eq!(packed_cov.windows, 1);
        assert_eq!(
            packed_cov.pinned_units(&page1_spec),
            Some(expected_unit1.clone())
        );
        page1_spec.packed = Some(wire::PackedWindow {
            units: expected_unit1,
        });
        assert_eq!(packed_cov.accept(&page1_spec, 4096, 4096), Ok(1));
        assert!(packed_cov.complete());

        // set_packed_layout installs a layout before windows are accepted, and is ignored once
        // any window has been accepted.
        let layout_two =
            crate::shared::packed::Layout::new(offer_two_pages, &one_rank_sizes(), 0, 2).unwrap();
        let mut before_win = Coverage::new(vec![expected_tokens(128, 0, 2, false)]);
        before_win.set_packed_layout(0, layout_two.clone());
        assert!(before_win.packed[0].is_some());

        let mut raw_mid = Coverage::new(vec![expected_tokens(128, 0, 2, false)]);
        assert_eq!(raw_mid.accept(&window(0, 0, 0, 1, false), PAGE, ROW), Ok(0));
        raw_mid.set_packed_layout(0, layout_two);
        assert!(raw_mid.packed[0].is_none());
        assert_eq!(raw_mid.accept(&window(1, 0, 1, 1, false), PAGE, ROW), Ok(1));
        assert!(raw_mid.complete());

        // Failed re-selection with wrong length, mismatched all-raw metadata, or mismatched
        // raw entry in a mixed selection keeps existing layouts intact.
        assert!(
            cov.select_packed(&[wire_record(0, 1, false, None)], None, 64, one_rank_sizes)
                .is_err()
        );
        assert_eq!(
            cov.select_packed(
                &[
                    wire_record(99, 1, false, None),
                    wire_record(0, 1, true, None),
                ],
                None,
                64,
                one_rank_sizes,
            )
            .unwrap_err(),
            "packed selection does not match expected record"
        );
        assert_eq!(
            cov.select_packed_outbound(
                &[
                    wire_record(0, 2, false, None),
                    wire_record(0, 1, true, None),
                ],
                64,
                one_rank_sizes,
            )
            .unwrap_err(),
            "packed selection does not match expected record"
        );
        assert_eq!(
            cov.select_packed(
                &[
                    wire_record(0, 1, true, None),
                    wire_record(0, 1, true, Some(offer_p1_row.clone())),
                ],
                Some(&caps),
                64,
                one_rank_sizes,
            )
            .unwrap_err(),
            "packed selection does not match expected record"
        );
        assert!(cov.packed[0].is_some());
        assert!(cov.packed[1].is_some());

        // Mixed re-selection (record 0 raw, record 1 packed) clears record 0's old layout.
        cov.select_packed(
            &[
                wire_record(0, 1, false, None),
                wire_record(0, 1, true, Some(offer_p1_row.clone())),
            ],
            Some(&caps),
            64,
            one_rank_sizes,
        )
        .unwrap();
        assert!(cov.packed[0].is_none());
        assert!(cov.packed[1].is_some());

        // All-raw re-selection via select_packed_outbound clears record 1 too.
        cov.select_packed_outbound(
            &[
                wire_record(0, 1, false, None),
                wire_record(0, 1, true, None),
            ],
            64,
            one_rank_sizes,
        )
        .unwrap();
        assert!(cov.packed[0].is_none());
        assert!(cov.packed[1].is_none());

        // Re-install packed via select_packed_outbound, then clear via all-raw select_packed
        // with caps = None and verify raw windows are accepted end-to-end.
        cov.select_packed_outbound(
            &[
                wire_record(0, 1, false, Some(offer_p0)),
                wire_record(0, 1, true, Some(offer_p1_row)),
            ],
            64,
            one_rank_sizes,
        )
        .unwrap();
        assert!(cov.packed[0].is_some());
        cov.select_packed(
            &[
                wire_record(0, 1, false, None),
                wire_record(0, 1, true, None),
            ],
            None,
            64,
            one_rank_sizes,
        )
        .unwrap();
        assert!(cov.packed[0].is_none());
        assert!(cov.packed[1].is_none());
        assert_eq!(cov.accept(&window(0, 0, 0, 1, false), PAGE, ROW), Ok(0));
        assert_eq!(cov.accept(&window(1, 1, 0, 1, true), PAGE, ROW), Ok(1));
        assert!(cov.complete());
    }

    #[test]
    fn accept_rejects_first_page_overflow_and_allows_u32_max_single_page_with_row_alone() {
        // Valid u32::MAX single page followed by a separate row-only window completes cleanly.
        let mut single = Coverage::new(vec![record(u32::MAX, 1, true)]);
        assert_eq!(
            single.accept(&window(0, 0, u32::MAX, 1, false), PAGE, ROW),
            Ok(0)
        );
        assert!(!single.complete());
        assert_eq!(single.accept(&window(1, 0, 0, 0, true), PAGE, ROW), Ok(1));
        assert!(single.complete());

        // A 2-page window starting at u32::MAX overflows u32 and is rejected without mutation.
        let mut wrapping = Coverage::new(vec![record(u32::MAX, 2, false)]);
        assert!(
            wrapping
                .accept(&window(0, 0, u32::MAX, 2, false), PAGE, ROW)
                .is_err()
        );
        assert_eq!(wrapping.taken[0], 0);
        assert_eq!(wrapping.windows, 0);

        // After taking page u32::MAX, a wrapped follow-up at first_page == 0 is rejected.
        assert_eq!(
            wrapping.accept(&window(0, 0, u32::MAX, 1, false), PAGE, ROW),
            Ok(0)
        );
        assert!(
            wrapping
                .accept(&window(1, 0, 0, 1, false), PAGE, ROW)
                .is_err()
        );
        assert_eq!(wrapping.taken[0], 1);
        assert_eq!(wrapping.windows, 1);
        assert!(!wrapping.complete());
    }

    #[test]
    fn accept_rejects_raw_byte_length_overflow_without_mutating_state() {
        // Multiplication overflow: 2 * ((1 << 63) + 1) wraps to 2 in unchecked u64 arithmetic.
        let mut mul_cov = Coverage::new(vec![record(0, 2, false)]);
        let mul_spec = wire::WindowSpec {
            index: 0,
            record: 0,
            first_page: 0,
            page_count: 2,
            row: false,
            length: 2,
            ..Default::default()
        };
        assert!(
            mul_cov
                .accept(&mul_spec, (1u64 << 63) + 1, ROW)
                .unwrap_err()
                .contains("overflow")
        );
        assert_eq!(mul_cov.taken[0], 0);
        assert_eq!(mul_cov.windows, 0);

        // Addition overflow: u64::MAX + 2 wraps to 1 in unchecked u64 arithmetic.
        let mut add_cov = Coverage::new(vec![record(0, 1, true)]);
        let add_spec = wire::WindowSpec {
            index: 0,
            record: 0,
            first_page: 0,
            page_count: 1,
            row: true,
            length: 1,
            ..Default::default()
        };
        assert!(
            add_cov
                .accept(&add_spec, u64::MAX, 2)
                .unwrap_err()
                .contains("overflow")
        );
        assert_eq!(add_cov.taken[0], 0);
        assert_eq!(add_cov.windows, 0);
    }

    #[test]
    fn accept_handles_u32_max_window_ordinal_without_wraparound_replay() {
        // Two-record coverage positioned at ordinal u32::MAX: accepting index u32::MAX advances
        // self.windows to u32::MAX + 1 so a wrapped replay at index 0 is rejected.
        let mut cov = Coverage::new(vec![record(0, 1, false), record(0, 1, false)]);
        cov.windows = u64::from(u32::MAX);
        assert_eq!(
            cov.accept(&window(u32::MAX, 0, 0, 1, false), PAGE, ROW),
            Ok(0)
        );
        assert_eq!(cov.cursor, 1);
        assert_eq!(cov.windows, u64::from(u32::MAX) + 1);
        assert!(
            cov.accept(&window(0, 1, 0, 1, false), PAGE, ROW)
                .unwrap_err()
                .contains("out of order")
        );
        assert_eq!(cov.cursor, 1);
        assert_eq!(cov.taken[1], 0);
        assert!(!cov.complete());

        // A final row-only window at ordinal u32::MAX completes cleanly without overflowing.
        let mut row_cov = Coverage::new(vec![record(0, 1, true)]);
        row_cov.taken[0] = 1;
        row_cov.windows = u64::from(u32::MAX);
        assert_eq!(
            row_cov.accept(&window(u32::MAX, 0, 0, 0, true), PAGE, ROW),
            Ok(1)
        );
        assert!(row_cov.complete());
        assert_eq!(row_cov.windows, u64::from(u32::MAX) + 1);
    }

    #[test]
    fn accept_rejects_raw_length_overflow() {
        let mut cov = Coverage::new(vec![record(0, 1u32 << 31, false)]);
        let spec = wire::WindowSpec {
            index: 0,
            record: 0,
            first_page: 0,
            page_count: 1u32 << 31,
            row: false,
            length: 0,
            ..Default::default()
        };
        let err = cov.accept(&spec, 1u64 << 33, ROW).unwrap_err();
        assert!(err.contains("overflow"), "unexpected error: {err}");
    }
}
