/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Streaming repetition and reasoning-loop detector for mid-turn `CancelTurn` recovery.

use std::collections::{HashMap, VecDeque};

/// Minimum length (in Unicode scalar values) of a consecutively repeated substring that trips the
/// substring loop detector.
pub const MIN_REPEAT_SUBSTRING_CHARS: usize = 40;
/// Minimum consecutive repetitions of a substring of at least [`MIN_REPEAT_SUBSTRING_CHARS`]
/// characters required to trigger detection.
pub const MIN_CONSECUTIVE_SUBSTRING_REPEATS: usize = 4;
/// Minimum length (in Unicode scalar values) for short-period high-repetition detection.
pub const MIN_SHORT_REPEAT_SUBSTRING_CHARS: usize = 12;
/// Minimum consecutive repetitions required for short periods (`12..40` chars).
pub const MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS: usize = 8;
/// Minimum word-sequence length for sliding-window cycle detection.
pub const MIN_NGRAM_WORDS: usize = 16;
/// Minimum non-overlapping occurrences of a [`MIN_NGRAM_WORDS`]-word n-gram inside the sliding
/// window required to trigger detection.
pub const MIN_NGRAM_REPEATS: usize = 5;
/// Minimum distinct lowercased alphanumeric characters required in a repeated period before
/// substring or n-gram thresholds apply. Prevents pixel-art fills (`..KGGGG..`)
/// and zero-padding from tripping prose repetition rules.
const MIN_PERIOD_DISTINCT_ALNUM: usize = 4;
/// Minimum consecutive repeats required for `write`/`edit` file-content tool arguments when the
/// repeated period is at least [`MIN_REPEAT_SUBSTRING_CHARS`] characters.
const FILE_MIN_CONSECUTIVE_SUBSTRING_REPEATS: usize = 16;
/// Minimum consecutive repeats required for `write`/`edit` file-content tool arguments when the
/// repeated period is in `12..40` characters.
const FILE_MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS: usize = 48;
/// Minimum total repeated run length (in characters) before a `write`/`edit` file-content payload
/// is classified as a runaway loop rather than dense literal data (sprite grids, tables, fixtures).
const FILE_MIN_REPEAT_RUN_CHARS: usize = 2048;
/// Runaway character-run safety floor for low-diversity alphanumeric fills (`< 4` distinct chars)
/// in prose/reasoning/non-file tool arguments.
const LOW_DIVERSITY_RUNAWAY_CHARS: usize = 2048;
/// Runaway character-run safety floor for low-diversity alphanumeric fills in `write`/`edit`
/// file-content tool arguments.
const FILE_LOW_DIVERSITY_RUNAWAY_CHARS: usize = 3072;
/// Maximum recent characters scanned for consecutive substring repetition in prose/reasoning.
const SUBSTRING_WINDOW_CHARS: usize = 4096;
/// Maximum recent characters scanned for consecutive substring repetition in `write`/`edit` args.
const FILE_SUBSTRING_WINDOW_CHARS: usize = 8192;
/// Maximum normalized byte length compared byte-for-byte on hash match; longer words rely on
/// their dual 64-bit hashes and normalized byte length to keep scans bounded.
const MAX_EXACT_COMPARE_BYTES: usize = 256;
/// Maximum recent words scanned for n-gram cycles per update.
const NGRAM_WINDOW_WORDS: usize = 400;
/// Maximum unique-to-total word ratio across the span of a candidate n-gram cycle. Productive
/// code-shaped reasoning (e.g. enumerating distinct `impl` blocks or test cases that share a
/// boilerplate signature) maintains high lexical novelty, whereas true periodic cycles do not.
const NGRAM_SPAN_MAX_NOVELTY_RATIO: f64 = 0.28;
/// Minimum reasoning characters accumulated before low-novelty progress checks run.
const LOW_NOVELTY_MIN_CHARS: usize = 12 * 1024;
/// Recent word count inspected for low-novelty reasoning loops.
const LOW_NOVELTY_WINDOW_WORDS: usize = 300;
/// Unique-to-total word ratio below which long reasoning is classified as stalled.
const LOW_NOVELTY_MAX_RATIO: f64 = 0.15;
/// Minimum newly appended bytes between full-window substring Z-array scans in prose/reasoning
/// and non-file tool arguments.
const SUBSTRING_SCAN_STRIDE_BYTES: usize = 16;
/// Minimum newly appended bytes between full-window substring Z-array scans in `write`/`edit`
/// file-content tool arguments.
const FILE_SUBSTRING_SCAN_STRIDE_BYTES: usize = 64;
/// Minimum newly completed words between sliding-window n-gram and low-novelty scans.
const WORD_SCAN_STRIDE: usize = 4;
/// Power-of-two bucket count for the flat n-gram hash table (at most 385 n-grams in the window).
const NGRAM_TABLE_BUCKETS: usize = 1024;
/// Power-of-two slot count for the open-addressed unique-word novelty table (at most 400 words).
const NOVELTY_TABLE_SIZE: usize = 1024;
/// Odd polynomial base for O(1)-step rolling n-gram hashes mod 2^64.
const ROLLING_HASH_BASE: u64 = 0x9e37_79b9_7f4a_7c15;
const ROLLING_HASH_HIGH_POW: u64 = {
    let mut pow = 1u64;
    let mut i = 1usize;
    while i < MIN_NGRAM_WORDS {
        pow = pow.wrapping_mul(ROLLING_HASH_BASE);
        i += 1;
    }
    pow
};

/// Diagnostic returned when [`LoopGuard`] detects degenerate repetition in a live turn stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopDetection {
    /// True when the loop occurred while streaming `ReasoningDelta` rather than `TextDelta`.
    pub in_reasoning: bool,
    /// Short machine- and human-readable explanation of the triggered rule.
    pub reason: String,
    /// Clean stream prefix before the first repetition began.
    pub pre_loop_prefix: String,
}

/// Reusable scratch buffers for linear-time reversed Z-array substring repetition scans.
#[derive(Clone, Debug, Default)]
struct SubstringScratch {
    tail_chars: Vec<(usize, char)>,
    z_rev: Vec<usize>,
}

/// One exact n-gram equivalence class inside [`NgramScratch`], storing its last
/// [`MIN_NGRAM_REPEATS`] non-overlapping starting word indices inline.
#[derive(Clone, Debug)]
struct NgramGroup {
    hash: u64,
    first_start: u16,
    last_start: u16,
    count: u16,
    next: u16,
    recent: [u16; MIN_NGRAM_REPEATS],
}

/// Reusable flat hash-table scratch space for n-gram cycle and unique-word novelty checks so
/// steady-state streaming scans perform zero heap allocations.
#[derive(Clone, Debug, Default)]
struct NgramScratch {
    heads: Vec<u16>,
    groups: Vec<NgramGroup>,
    novelty_table: Vec<u16>,
}

impl NgramScratch {
    fn reset_buckets(&mut self) {
        if self.heads.len() != NGRAM_TABLE_BUCKETS {
            self.heads.resize(NGRAM_TABLE_BUCKETS, u16::MAX);
        } else {
            self.heads.fill(u16::MAX);
        }
        self.groups.clear();
        if self.groups.capacity() < NGRAM_WINDOW_WORDS {
            self.groups
                .reserve(NGRAM_WINDOW_WORDS - self.groups.capacity());
        }
    }

    fn count_unique_words(
        &mut self,
        buf: &str,
        words: &VecDeque<WordSpan>,
        start: usize,
        end: usize,
    ) -> usize {
        if self.novelty_table.len() != NOVELTY_TABLE_SIZE {
            self.novelty_table.resize(NOVELTY_TABLE_SIZE, u16::MAX);
        } else {
            self.novelty_table.fill(u16::MAX);
        }
        let mask = NOVELTY_TABLE_SIZE - 1;
        let mut unique = 0usize;
        for idx in start..end {
            let word = &words[idx];
            let mut slot = (word.key.hash1 as usize) & mask;
            loop {
                let existing = self.novelty_table[slot];
                if existing == u16::MAX {
                    self.novelty_table[slot] = idx as u16;
                    unique += 1;
                    break;
                }
                let prev = &words[existing as usize];
                if words_equal(buf, prev, word) {
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        unique
    }
}

/// Incremental single-pass state for an unfinished whitespace-delimited word.
#[derive(Clone, Copy, Debug)]
struct ActiveWord {
    byte_start: usize,
    has_core: bool,
    norm_start: usize,
    norm_end: usize,
    run_h1: u64,
    run_h2: u64,
    comm_h1: u64,
    comm_h2: u64,
    alnum: [char; MIN_PERIOD_DISTINCT_ALNUM],
    alnum_count: u8,
}

impl ActiveWord {
    fn new(byte_start: usize) -> Self {
        Self {
            byte_start,
            has_core: false,
            norm_start: byte_start,
            norm_end: byte_start,
            run_h1: FNV1A64_OFFSET,
            run_h2: ALT_HASH64_SEED,
            comm_h1: FNV1A64_OFFSET,
            comm_h2: ALT_HASH64_SEED,
            alnum: ['\0'; MIN_PERIOD_DISTINCT_ALNUM],
            alnum_count: 0,
        }
    }

    fn push_char(&mut self, byte_pos: usize, ch: char) {
        let ch_end = byte_pos + ch.len_utf8();
        let mut enc = [0u8; 4];
        let bytes = ch.encode_utf8(&mut enc).as_bytes();
        if is_word_core(ch) {
            if !self.has_core {
                self.has_core = true;
                self.norm_start = byte_pos;
                self.run_h1 = FNV1A64_OFFSET;
                self.run_h2 = ALT_HASH64_SEED;
            }
            for &b in bytes {
                hash_step(&mut self.run_h1, &mut self.run_h2, b);
            }
            self.comm_h1 = self.run_h1;
            self.comm_h2 = self.run_h2;
            self.norm_end = ch_end;
            if ch.is_alphanumeric() && (self.alnum_count as usize) < MIN_PERIOD_DISTINCT_ALNUM {
                let lower = ch.to_ascii_lowercase();
                let count = self.alnum_count as usize;
                if !self.alnum[..count].contains(&lower) {
                    self.alnum[count] = lower;
                    self.alnum_count += 1;
                }
            }
        } else {
            for &b in bytes {
                hash_step(&mut self.run_h1, &mut self.run_h2, b);
            }
            if !self.has_core {
                self.comm_h1 = self.run_h1;
                self.comm_h2 = self.run_h2;
                self.norm_end = ch_end;
            }
        }
    }

    fn finish(self) -> WordSpan {
        WordSpan {
            byte_start: self.byte_start,
            norm_start: self.norm_start,
            norm_end: self.norm_end,
            key: WordKey {
                hash1: self.comm_h1,
                hash2: self.comm_h2,
                norm_len: self.norm_end - self.norm_start,
            },
            alnum: self.alnum,
            alnum_count: self.alnum_count,
        }
    }
}

/// Per-stream incremental buffer and bounded word ring so streaming checks stay O(W) per scan
/// without rescanning or re-tokenizing from byte 0.
#[derive(Clone, Debug, Default)]
struct StreamTracker {
    buf: String,
    words: VecDeque<WordSpan>,
    /// In-progress whitespace-delimited word accumulated incrementally without rescanning.
    active_word: Option<ActiveWord>,
    /// `buf.len()` at the previous substring Z-array scan (`0` before the first scan).
    last_substring_scan_len: usize,
    /// Monotonic count of completed words observed across the stream.
    completed_words: usize,
    /// `completed_words` snapshot at the previous word-window scan (`0` before the first scan).
    last_word_scan_at: usize,
    #[cfg(test)]
    scanned_bytes: usize,
}

impl StreamTracker {
    fn clear(&mut self) {
        self.buf.clear();
        self.words.clear();
        self.active_word = None;
        self.last_substring_scan_len = 0;
        self.completed_words = 0;
        self.last_word_scan_at = 0;
        #[cfg(test)]
        {
            self.scanned_bytes = 0;
        }
    }

    /// Appends `delta`, incrementally updates the bounded word ring, and returns
    /// `(run_substring_scan, run_word_scans)` throttled by byte and word strides.
    fn push(&mut self, delta: &str) -> (bool, bool) {
        let base = self.buf.len();
        self.buf.push_str(delta);

        for (rel, ch) in delta.char_indices() {
            #[cfg(test)]
            {
                self.scanned_bytes += ch.len_utf8();
            }
            let byte_pos = base + rel;
            if ch.is_whitespace() {
                if let Some(active) = self.active_word.take() {
                    if self.words.len() >= NGRAM_WINDOW_WORDS {
                        self.words.pop_front();
                    }
                    self.words.push_back(active.finish());
                    self.completed_words = self.completed_words.saturating_add(1);
                }
            } else {
                let active = self
                    .active_word
                    .get_or_insert_with(|| ActiveWord::new(byte_pos));
                active.push_char(byte_pos, ch);
            }
        }

        let min_short_total =
            MIN_SHORT_REPEAT_SUBSTRING_CHARS * MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS;
        let run_substring_scan = self.buf.len() >= min_short_total
            && (self.last_substring_scan_len == 0
                || self.buf.len().saturating_sub(self.last_substring_scan_len)
                    >= SUBSTRING_SCAN_STRIDE_BYTES);
        if run_substring_scan {
            self.last_substring_scan_len = self.buf.len();
        }

        let min_ngram_words = MIN_NGRAM_WORDS * MIN_NGRAM_REPEATS;
        let eligible_for_words = self.words.len() >= min_ngram_words
            || (self.buf.len() >= LOW_NOVELTY_MIN_CHARS
                && self.words.len() >= LOW_NOVELTY_WINDOW_WORDS);
        let run_word_scans = eligible_for_words
            && (self.last_word_scan_at == 0
                || self.completed_words.saturating_sub(self.last_word_scan_at) >= WORD_SCAN_STRIDE);
        if run_word_scans {
            self.last_word_scan_at = self.completed_words.max(1);
        }

        (run_substring_scan, run_word_scans)
    }
}

#[derive(Clone, Debug, Default)]
struct ToolArgTracker {
    buf: String,
    last_scan_len: usize,
}

/// Per-turn streaming monitor for `ReasoningDelta`, `TextDelta`, and `ToolCallDelta` chunks.
#[derive(Clone, Debug, Default)]
pub struct LoopGuard {
    reasoning: StreamTracker,
    text: StreamTracker,
    tool_args_bufs: HashMap<u32, ToolArgTracker>,
    substring_scratch: SubstringScratch,
    ngram_scratch: NgramScratch,
}

impl LoopGuard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets accumulated reasoning, text, and tool-argument buffers before a restarted or new
    /// round while retaining scratch capacities.
    pub fn reset(&mut self) {
        self.reasoning.clear();
        self.text.clear();
        self.tool_args_bufs.clear();
    }

    pub fn reasoning(&self) -> &str {
        &self.reasoning.buf
    }

    pub fn text(&self) -> &str {
        &self.text.buf
    }

    /// Appends a streaming `ReasoningDelta` chunk and returns a [`LoopDetection`] if repetition
    /// thresholds are crossed.
    pub fn push_reasoning(&mut self, delta: &str) -> Option<LoopDetection> {
        if delta.is_empty() {
            return None;
        }
        let (run_substring_scan, run_word_scans) = self.reasoning.push(delta);
        detect_loop(
            &self.reasoning,
            true,
            run_substring_scan,
            run_word_scans,
            &mut self.substring_scratch,
            &mut self.ngram_scratch,
        )
    }

    /// Appends a streaming `TextDelta` chunk and returns a [`LoopDetection`] if repetition
    /// thresholds are crossed.
    pub fn push_text(&mut self, delta: &str) -> Option<LoopDetection> {
        if delta.is_empty() {
            return None;
        }
        let (run_substring_scan, run_word_scans) = self.text.push(delta);
        detect_loop(
            &self.text,
            false,
            run_substring_scan,
            run_word_scans,
            &mut self.substring_scratch,
            &mut self.ngram_scratch,
        )
    }

    /// Appends a streaming `ToolCallDelta.arguments_delta` chunk for `call_index` and detects
    /// runaway consecutive substring repetition without applying word n-gram checks to structured
    /// JSON payloads. File-content tools (`write`, `edit`) use higher, data-safe thresholds so
    /// dense literal grids, lookup tables, and test fixtures do not false-positive.
    pub fn push_tool_args(
        &mut self,
        call_index: u32,
        tool_name: &str,
        delta: &str,
    ) -> Option<LoopDetection> {
        if delta.is_empty() {
            return None;
        }
        let tracker = self.tool_args_bufs.entry(call_index).or_default();
        tracker.buf.push_str(delta);
        let is_file_content = matches!(tool_name, "write" | "edit");
        let (min_total, stride) = if is_file_content {
            (
                FILE_MIN_REPEAT_RUN_CHARS.min(
                    MIN_SHORT_REPEAT_SUBSTRING_CHARS * FILE_MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS,
                ),
                FILE_SUBSTRING_SCAN_STRIDE_BYTES,
            )
        } else {
            (
                MIN_SHORT_REPEAT_SUBSTRING_CHARS * MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS,
                SUBSTRING_SCAN_STRIDE_BYTES,
            )
        };
        if tracker.buf.len() < min_total {
            return None;
        }
        if tracker.last_scan_len != 0
            && tracker.buf.len().saturating_sub(tracker.last_scan_len) < stride
        {
            return None;
        }
        tracker.last_scan_len = tracker.buf.len();
        let (period, repeats, prefix_end) = if is_file_content {
            detect_file_content_repeat(&tracker.buf, &mut self.substring_scratch)?
        } else {
            detect_consecutive_substring_repeat(&tracker.buf, &mut self.substring_scratch)?
        };
        let prefix = tracker.buf[..prefix_end].trim_end().to_owned();
        Some(LoopDetection {
            in_reasoning: false,
            reason: format!(
                "consecutive {period}-char substring repeated {repeats} times in tool arguments"
            ),
            pre_loop_prefix: prefix,
        })
    }
}

fn detect_loop(
    tracker: &StreamTracker,
    in_reasoning: bool,
    run_substring_scan: bool,
    run_word_scans: bool,
    substring_scratch: &mut SubstringScratch,
    ngram_scratch: &mut NgramScratch,
) -> Option<LoopDetection> {
    let buf = &tracker.buf;
    if run_substring_scan
        && let Some((period, repeats, prefix_end)) =
            detect_consecutive_substring_repeat(buf, substring_scratch)
    {
        let prefix = buf[..prefix_end].trim_end().to_owned();
        return Some(LoopDetection {
            in_reasoning,
            reason: format!(
                "consecutive {period}-char substring repeated {repeats} times in {}",
                if in_reasoning { "reasoning" } else { "text" }
            ),
            pre_loop_prefix: prefix,
        });
    }

    if run_word_scans {
        if let Some((occurrences, prefix_end)) =
            detect_ngram_cycle(buf, &tracker.words, ngram_scratch)
        {
            let prefix = buf[..prefix_end].trim_end().to_owned();
            return Some(LoopDetection {
                in_reasoning,
                reason: format!(
                    "{MIN_NGRAM_WORDS}-word n-gram cycle repeated {occurrences} times in {}",
                    if in_reasoning { "reasoning" } else { "text" }
                ),
                pre_loop_prefix: prefix,
            });
        }

        if in_reasoning
            && let Some(prefix_end) =
                detect_low_novelty_reasoning(buf, &tracker.words, ngram_scratch)
        {
            let prefix_end = extend_low_novelty_start(buf, prefix_end, &tracker.words);
            let prefix = buf[..prefix_end].trim_end().to_owned();
            return Some(LoopDetection {
                in_reasoning: true,
                reason: "excessive low-novelty reasoning loop without progress".into(),
                pre_loop_prefix: prefix,
            });
        }
    }

    None
}

/// Finds a suffix period repeated consecutively in prose/reasoning or non-file tool arguments
/// (`>= 40` chars repeated `>= 4` times or `12..40` chars repeated `>= 8` times when the period
/// has at least [`MIN_PERIOD_DISTINCT_ALNUM`] distinct alphanumeric characters, plus a
/// [`LOW_DIVERSITY_RUNAWAY_CHARS`] safety cap for low-diversity alphanumeric fills).
fn detect_consecutive_substring_repeat(
    buf: &str,
    scratch: &mut SubstringScratch,
) -> Option<(usize, usize, usize)> {
    let min_short_total =
        MIN_SHORT_REPEAT_SUBSTRING_CHARS * MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS;
    if buf.len() < min_short_total {
        return None;
    }

    collect_tail_chars_into(buf, SUBSTRING_WINDOW_CHARS, &mut scratch.tail_chars);
    let n = scratch.tail_chars.len();
    if n < min_short_total {
        return None;
    }

    compute_z_reversed_into(&scratch.tail_chars, &mut scratch.z_rev);

    if let Some(hit) = scan_consecutive_period_range_z(
        &scratch.tail_chars,
        &scratch.z_rev,
        MIN_REPEAT_SUBSTRING_CHARS,
        n / MIN_CONSECUTIVE_SUBSTRING_REPEATS,
        MIN_CONSECUTIVE_SUBSTRING_REPEATS,
        0,
        MIN_PERIOD_DISTINCT_ALNUM,
    ) {
        return Some(hit);
    }

    let short_max =
        (MIN_REPEAT_SUBSTRING_CHARS - 1).min(n / MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS);
    if let Some(hit) = scan_consecutive_period_range_z(
        &scratch.tail_chars,
        &scratch.z_rev,
        MIN_SHORT_REPEAT_SUBSTRING_CHARS,
        short_max,
        MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS,
        0,
        MIN_PERIOD_DISTINCT_ALNUM,
    ) {
        return Some(hit);
    }

    detect_low_diversity_runaway(
        &scratch.tail_chars,
        &scratch.z_rev,
        LOW_DIVERSITY_RUNAWAY_CHARS,
    )
}

/// Finds runaway repetition in `write`/`edit` file-content payloads without false-positiving on
/// dense literal data such as pixel-art grids, tilemaps, lookup tables, or test fixtures.
fn detect_file_content_repeat(
    buf: &str,
    scratch: &mut SubstringScratch,
) -> Option<(usize, usize, usize)> {
    let min_total = FILE_MIN_REPEAT_RUN_CHARS.min(
        MIN_SHORT_REPEAT_SUBSTRING_CHARS * FILE_MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS,
    );
    if buf.len() < min_total {
        return None;
    }

    collect_tail_chars_into(buf, FILE_SUBSTRING_WINDOW_CHARS, &mut scratch.tail_chars);
    let n = scratch.tail_chars.len();
    if n < min_total {
        return None;
    }

    compute_z_reversed_into(&scratch.tail_chars, &mut scratch.z_rev);

    if let Some(hit) = scan_consecutive_period_range_z(
        &scratch.tail_chars,
        &scratch.z_rev,
        MIN_REPEAT_SUBSTRING_CHARS,
        n / FILE_MIN_CONSECUTIVE_SUBSTRING_REPEATS,
        FILE_MIN_CONSECUTIVE_SUBSTRING_REPEATS,
        FILE_MIN_REPEAT_RUN_CHARS,
        MIN_PERIOD_DISTINCT_ALNUM,
    ) {
        return Some(hit);
    }

    let short_max =
        (MIN_REPEAT_SUBSTRING_CHARS - 1).min(n / FILE_MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS);
    if let Some(hit) = scan_consecutive_period_range_z(
        &scratch.tail_chars,
        &scratch.z_rev,
        MIN_SHORT_REPEAT_SUBSTRING_CHARS,
        short_max,
        FILE_MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS,
        FILE_MIN_REPEAT_RUN_CHARS,
        MIN_PERIOD_DISTINCT_ALNUM,
    ) {
        return Some(hit);
    }

    detect_low_diversity_runaway(
        &scratch.tail_chars,
        &scratch.z_rev,
        FILE_LOW_DIVERSITY_RUNAWAY_CHARS,
    )
}

fn collect_tail_chars_into(buf: &str, window_chars: usize, out: &mut Vec<(usize, char)>) {
    out.clear();
    let start_byte = tail_start_byte(buf, window_chars);
    let needed = window_chars.min(buf.len() - start_byte);
    if out.capacity() < needed {
        out.reserve(needed - out.capacity());
    }
    for (rel, ch) in buf[start_byte..].char_indices() {
        out.push((start_byte + rel, ch));
    }
}

/// Computes the linear-time Z-array over the reversed character sequence of `tail_chars` into `z`.
///
/// `z[period]` equals the longest suffix run where `tail_chars[n - offset] == tail_chars[n - offset - period]`
/// for `offset = 1..=z[period]`, guaranteeing O(W) worst-case period scanning even on repeating-character tails.
fn compute_z_reversed_into(tail_chars: &[(usize, char)], z: &mut Vec<usize>) {
    let n = tail_chars.len();
    z.clear();
    z.resize(n, 0);
    if n == 0 {
        return;
    }
    z[0] = n;
    let mut l = 0usize;
    let mut r = 0usize;
    for i in 1..n {
        if i < r {
            z[i] = (r - i).min(z[i - l]);
        }
        while i + z[i] < n
            && tail_chars[n - 1 - z[i]].1 == tail_chars[n - 1 - (i + z[i])].1
        {
            z[i] += 1;
        }
        if i + z[i] > r {
            l = i;
            r = i + z[i];
        }
    }
}

/// Catches extreme runaway repetition even when the repeating unit has `< 4` distinct alphanumeric
/// characters (for example, a stuck model emitting thousands of `'a'`s or identical monochrome
/// rows), while still ignoring pure punctuation/whitespace dividers.
fn detect_low_diversity_runaway(
    tail_chars: &[(usize, char)],
    z_rev: &[usize],
    min_run_chars: usize,
) -> Option<(usize, usize, usize)> {
    let n = tail_chars.len();
    if n < min_run_chars {
        return None;
    }
    // Check small periods (`1..=128`) whose consecutive run spans at least `min_run_chars`.
    let max_period = 128usize.min(n / 8);
    for period in 1..=max_period {
        let min_repeats = min_run_chars.div_ceil(period).max(8);
        if period * min_repeats > n {
            continue;
        }
        if let Some(hit) = scan_consecutive_period_range_z(
            tail_chars,
            z_rev,
            period,
            period,
            min_repeats,
            min_run_chars,
            1,
        ) {
            return Some(hit);
        }
    }
    None
}

fn has_min_distinct_alnum(chars: impl Iterator<Item = char>, min_distinct: usize) -> bool {
    if min_distinct == 0 {
        return true;
    }
    let mut seen = ['\0'; MIN_PERIOD_DISTINCT_ALNUM];
    let target = min_distinct.min(MIN_PERIOD_DISTINCT_ALNUM);
    let mut count = 0usize;
    for ch in chars {
        if !ch.is_alphanumeric() {
            continue;
        }
        let lower = ch.to_ascii_lowercase();
        if !seen[..count].contains(&lower) {
            seen[count] = lower;
            count += 1;
            if count >= target {
                return true;
            }
        }
    }
    false
}

fn scan_consecutive_period_range_z(
    tail_chars: &[(usize, char)],
    z_rev: &[usize],
    min_period: usize,
    max_period: usize,
    min_repeats: usize,
    min_run_chars: usize,
    min_distinct_alnum: usize,
) -> Option<(usize, usize, usize)> {
    let n = tail_chars.len();
    if min_period > max_period {
        return None;
    }

    for period in min_period..=max_period {
        let req_repeats = if min_run_chars > 0 {
            min_repeats.max(min_run_chars.div_ceil(period))
        } else {
            min_repeats
        };
        let min_run_len = period * req_repeats;
        if min_run_len > n {
            continue;
        }
        let check_span = period * (req_repeats - 1);
        if z_rev[period] < check_span {
            continue;
        }
        // Ignore pure punctuation/whitespace dividers and low-diversity fills below the diversity
        // threshold (e.g. `========`, `....GGGGGGGG....`, or `0, 0, 0, 0,`).
        let chars = tail_chars[n - period..n].iter().map(|&(_, ch)| ch);
        if !has_min_distinct_alnum(chars, min_distinct_alnum) {
            continue;
        }

        let full_run_len = period + z_rev[period];
        let mut run_start_idx = n - full_run_len;
        // If prefix and cycle share trailing punctuation/newlines (for example `.\n`), keep
        // the boundary at the start of the cycle rather than clipping the preceding sentence.
        while n - run_start_idx > min_run_len
            && matches!(
                tail_chars[run_start_idx].1,
                '.' | '!' | '?' | ',' | ';' | ':' | '\n' | '\r' | ' ' | '\t'
            )
        {
            run_start_idx += 1;
        }
        let run_len = n - run_start_idx;
        let repeats = run_len / period;
        let prefix_end_byte = tail_chars[run_start_idx].0;
        return Some((period, repeats, prefix_end_byte));
    }

    None
}

const FNV1A64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A64_PRIME: u64 = 0x0000_0100_0000_01b3;
const ALT_HASH64_SEED: u64 = 0x517c_c1b7_2722_0a95;
const ALT_HASH64_MULT: u64 = 0x9e37_79b9_7f4a_7c15;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct WordKey {
    hash1: u64,
    hash2: u64,
    norm_len: usize,
}

#[derive(Clone, Copy, Debug)]
struct WordSpan {
    byte_start: usize,
    norm_start: usize,
    norm_end: usize,
    key: WordKey,
    alnum: [char; MIN_PERIOD_DISTINCT_ALNUM],
    alnum_count: u8,
}

#[inline]
fn is_word_core(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn normalized_slice(token: &str) -> &str {
    let trimmed = token.trim_matches(|c: char| !is_word_core(c));
    if trimmed.is_empty() { token } else { trimmed }
}

#[inline]
fn hash_step(h1: &mut u64, h2: &mut u64, byte: u8) {
    let b = u64::from(byte.to_ascii_lowercase());
    *h1 ^= b;
    *h1 = h1.wrapping_mul(FNV1A64_PRIME);
    *h2 = (*h2 ^ b).wrapping_mul(ALT_HASH64_MULT).rotate_left(13);
}

#[inline]
fn words_equal(buf: &str, a: &WordSpan, b: &WordSpan) -> bool {
    a.key == b.key
        && (a.key.norm_len > MAX_EXACT_COMPARE_BYTES
            || buf[a.norm_start..a.norm_end].eq_ignore_ascii_case(&buf[b.norm_start..b.norm_end]))
}

#[inline]
fn ngrams_equal(buf: &str, words: &VecDeque<WordSpan>, a: usize, b: usize) -> bool {
    for offset in 0..MIN_NGRAM_WORDS {
        if !words_equal(buf, &words[a + offset], &words[b + offset]) {
            return false;
        }
    }
    true
}

fn ngram_has_min_distinct_alnum(words: &VecDeque<WordSpan>, start: usize) -> bool {
    let chars = words
        .range(start..start + MIN_NGRAM_WORDS)
        .flat_map(|word| word.alnum[..word.alnum_count as usize].iter().copied());
    has_min_distinct_alnum(chars, MIN_PERIOD_DISTINCT_ALNUM)
}

/// Detects `MIN_NGRAM_REPEATS` non-overlapping copies of a `MIN_NGRAM_WORDS`-word sequence.
/// The sequence must contain at least `MIN_PERIOD_DISTINCT_ALNUM` distinct alphanumeric characters
/// and the repeats must span low-novelty text to distinguish loops from fills and shared code
/// boilerplate.
fn detect_ngram_cycle(
    buf: &str,
    words: &VecDeque<WordSpan>,
    scratch: &mut NgramScratch,
) -> Option<(usize, usize)> {
    if words.len() < MIN_NGRAM_WORDS * MIN_NGRAM_REPEATS {
        return None;
    }

    scratch.reset_buckets();
    let bucket_mask = NGRAM_TABLE_BUCKETS - 1;
    let mut rolling_hash = 0u64;
    for word in words.iter().take(MIN_NGRAM_WORDS) {
        rolling_hash = rolling_hash
            .wrapping_mul(ROLLING_HASH_BASE)
            .wrapping_add(word.key.hash1);
    }

    let max_start = words.len() - MIN_NGRAM_WORDS;
    for start in 0..=max_start {
        if start > 0 {
            let outgoing = words[start - 1]
                .key
                .hash1
                .wrapping_mul(ROLLING_HASH_HIGH_POW);
            rolling_hash = rolling_hash
                .wrapping_sub(outgoing)
                .wrapping_mul(ROLLING_HASH_BASE)
                .wrapping_add(words[start + MIN_NGRAM_WORDS - 1].key.hash1);
        }

        let bucket = (rolling_hash as usize) & bucket_mask;
        let mut group_idx = scratch.heads[bucket];
        let mut matched_idx = u16::MAX;
        while group_idx != u16::MAX {
            let group = &scratch.groups[group_idx as usize];
            if group.hash == rolling_hash
                && ngrams_equal(buf, words, group.first_start as usize, start)
            {
                matched_idx = group_idx;
                break;
            }
            group_idx = group.next;
        }

        if matched_idx == u16::MAX {
            let new_idx = scratch.groups.len() as u16;
            let mut recent = [0u16; MIN_NGRAM_REPEATS];
            recent[0] = start as u16;
            scratch.groups.push(NgramGroup {
                hash: rolling_hash,
                first_start: start as u16,
                last_start: start as u16,
                count: 1,
                next: scratch.heads[bucket],
                recent,
            });
            scratch.heads[bucket] = new_idx;
            continue;
        }

        let candidate_span = {
            let group = &mut scratch.groups[matched_idx as usize];
            if start >= group.last_start as usize + MIN_NGRAM_WORDS {
                let count_before = group.count as usize;
                group.recent[count_before % MIN_NGRAM_REPEATS] = start as u16;
                group.count = group.count.saturating_add(1);
                group.last_start = start as u16;
                if group.count as usize >= MIN_NGRAM_REPEATS {
                    let oldest_slot = (group.count as usize) % MIN_NGRAM_REPEATS;
                    Some(group.recent[oldest_slot] as usize)
                } else {
                    None
                }
            } else {
                None
            }
        };

        if let Some(first_word_idx) = candidate_span
            && ngram_has_min_distinct_alnum(words, start)
        {
            let span_end = start + MIN_NGRAM_WORDS;
            let span_len = span_end - first_word_idx;
            let unique = scratch.count_unique_words(buf, words, first_word_idx, span_end);
            let novelty = unique as f64 / span_len as f64;
            if novelty < NGRAM_SPAN_MAX_NOVELTY_RATIO {
                return Some((MIN_NGRAM_REPEATS, words[first_word_idx].byte_start));
            }
        }
    }

    None
}

/// Flags excessively long reasoning whose recent word window exhibits very low lexical novelty.
fn detect_low_novelty_reasoning(
    buf: &str,
    words: &VecDeque<WordSpan>,
    scratch: &mut NgramScratch,
) -> Option<usize> {
    if buf.len() < LOW_NOVELTY_MIN_CHARS || words.len() < LOW_NOVELTY_WINDOW_WORDS {
        return None;
    }
    let start_idx = words.len() - LOW_NOVELTY_WINDOW_WORDS;
    let unique = scratch.count_unique_words(buf, words, start_idx, words.len());
    let ratio = unique as f64 / LOW_NOVELTY_WINDOW_WORDS as f64;
    if ratio < LOW_NOVELTY_MAX_RATIO {
        Some(words[start_idx].byte_start)
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug)]
struct NormalizedWord<'a>(&'a str);

impl PartialEq for NormalizedWord<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.0.eq_ignore_ascii_case(other.0)
    }
}

impl Eq for NormalizedWord<'_> {}

impl std::hash::Hash for NormalizedWord<'_> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        for &b in self.0.as_bytes() {
            state.write_u8(b.to_ascii_lowercase());
        }
        state.write_u8(0xff);
    }
}

fn is_line_break_char(ch: char) -> bool {
    matches!(ch, '\n' | '\r' | '\u{0085}' | '\u{2028}' | '\u{2029}')
}

fn line_break_count(gap: &str) -> usize {
    let mut count = 0usize;
    let mut chars = gap.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            count += 1;
        } else if is_line_break_char(ch) {
            count += 1;
        }
    }
    count
}

fn token_is_at_line_start(buf: &str, token_start: usize) -> bool {
    let before = buf[..token_start]
        .trim_end_matches(|ch: char| ch.is_whitespace() && !is_line_break_char(ch));
    before.is_empty() || before.chars().next_back().is_some_and(is_line_break_char)
}

fn is_dotted_abbreviation(token: &str, at_line_start: bool) -> bool {
    const ABBREVIATIONS: &[&str] = &[
        "e.g.", "i.e.", "etc.", "vs.", "fig.", "dr.", "mr.", "mrs.", "ms.", "prof.", "st.", "no.",
        "approx.", "cf.", "inc.",
    ];
    let core = token.trim_start_matches(|c: char| {
        matches!(
            c,
            '(' | '[' | '{' | '"' | '\'' | '`' | '*' | '_' | '\u{201c}' | '\u{2018}' | '\u{00ab}'
        )
    });
    if ABBREVIATIONS
        .iter()
        .any(|abbr| core.eq_ignore_ascii_case(abbr))
    {
        return true;
    }
    let Some(stem) = core.strip_suffix('.') else {
        return false;
    };
    if stem.is_empty() {
        return true;
    }
    if at_line_start && stem.bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    stem.contains('.')
        && stem
            .split('.')
            .all(|part| part.chars().count() == 1 && part.chars().all(char::is_alphabetic))
}

fn ends_sentence(raw: &str, at_line_start: bool) -> bool {
    let core = raw.trim_end_matches(|c: char| {
        matches!(
            c,
            ')' | ']' | '}' | '"' | '\'' | '`' | '*' | '_' | '\u{201d}' | '\u{2019}' | '\u{00bb}'
        )
    });
    let Some(last) = core.chars().next_back() else {
        return false;
    };
    match last {
        '!' | '?' | '\u{3002}' | '\u{ff01}' | '\u{ff1f}' => true,
        '.' => !core.ends_with("..") && !is_dotted_abbreviation(core, at_line_start),
        _ => false,
    }
}

fn has_wrapped_sentence_end(tail: &str) -> bool {
    let mut at_line_start = false;
    let mut seen_line_break = false;
    let mut prev_end = 0usize;
    for token in tail.split_whitespace().take(64) {
        let tok_start = token.as_ptr() as usize - tail.as_ptr() as usize;
        let gap = &tail[prev_end..tok_start];
        let breaks = line_break_count(gap);
        if breaks >= 2 {
            return false;
        }
        if breaks == 1 {
            at_line_start = true;
            seen_line_break = true;
        }
        let token_at_line_start = at_line_start;
        if at_line_start {
            let starts_lower = token
                .chars()
                .find(|c| c.is_alphabetic())
                .is_some_and(char::is_lowercase);
            if !starts_lower {
                return false;
            }
            at_line_start = false;
        }
        if ends_sentence(token, token_at_line_start) {
            return seen_line_break;
        }
        prev_end = tok_start + token.len();
    }
    false
}

/// Excludes contiguous repeated loop vocabulary before the detection window while preserving
/// completed clean sentences and lines.
fn extend_low_novelty_start(buf: &str, start: usize, words: &VecDeque<WordSpan>) -> usize {
    let mut counts: HashMap<NormalizedWord<'_>, usize> = HashMap::new();
    for word in words.range(words.len() - LOW_NOVELTY_WINDOW_WORDS..) {
        *counts
            .entry(NormalizedWord(&buf[word.norm_start..word.norm_end]))
            .or_insert(0) += 1;
    }
    let mut next_token_start = start;
    let mut next_token_starts_lowercase = buf[start..]
        .split_whitespace()
        .next()
        .and_then(|token| token.chars().find(|c| c.is_alphabetic()))
        .is_some_and(char::is_lowercase);
    let mut boundary: Option<usize> = None;
    let mut boundary_from_sentence = false;
    let mut found_clean = false;

    for token in buf[..start].split_whitespace().rev() {
        let token_start = token.as_ptr() as usize - buf.as_ptr() as usize;
        let token_end = token_start + token.len();
        let gap_after = &buf[token_end..next_token_start];
        let at_line_start = token_is_at_line_start(buf, token_start);
        let sentence_end = ends_sentence(token, at_line_start);
        let breaks = line_break_count(gap_after);
        let line_break = breaks > 0;
        let paragraph_break = breaks >= 2;
        // Do not let a soft line wrap before a lowercase continuation split a wrapped sentence
        // (for example, `Deploy the migration\nonly after backup\nverification.`). Paragraph
        // breaks (blank lines) remain unconditional boundaries.
        let wrapped_sentence_break = line_break
            && !paragraph_break
            && !sentence_end
            && next_token_starts_lowercase
            && (boundary_from_sentence
                || (boundary.is_none() && has_wrapped_sentence_end(&buf[token_end..])));
        let is_boundary =
            sentence_end || paragraph_break || (line_break && !wrapped_sentence_break);

        if !found_clean {
            if is_boundary {
                boundary = Some(token_end);
                boundary_from_sentence = sentence_end;
            }
            let is_loop_word = counts
                .get(&NormalizedWord(normalized_slice(token)))
                .copied()
                .unwrap_or(0)
                >= 2;
            if !is_loop_word {
                if let Some(end) = boundary {
                    return end;
                }
                // The clean word sits inside an incomplete sentence/line straddling `start`;
                // walk back to the preceding completed boundary rather than returning a fragment.
                found_clean = true;
            }
        } else if sentence_end || paragraph_break || (line_break && !next_token_starts_lowercase) {
            return token_end;
        }

        next_token_starts_lowercase = token
            .chars()
            .find(|c| c.is_alphabetic())
            .is_some_and(char::is_lowercase);
        next_token_start = token_start;
    }
    0
}

fn tail_start_byte(s: &str, max_chars: usize) -> usize {
    let mut count = 0usize;
    for (idx, _) in s.char_indices().rev() {
        count += 1;
        if count >= max_chars {
            return idx;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_consecutive_substring_repetition_and_extracts_clean_prefix() {
        let mut guard = LoopGuard::new();
        let prefix = "First I inspected src/lib.rs and confirmed parse_config ignores timeout_seconds.\n";
        let repeated = "Let me double-check the exact struct definition again before editing.\n";
        assert!(repeated.chars().count() >= MIN_REPEAT_SUBSTRING_CHARS);

        assert!(guard.push_reasoning(prefix).is_none());
        assert!(guard.push_reasoning(repeated).is_none());
        assert!(guard.push_reasoning(repeated).is_none());
        assert!(guard.push_reasoning(repeated).is_none());

        let detected = guard
            .push_reasoning(repeated)
            .expect("4th consecutive repetition must trigger loop guard");
        assert!(detected.in_reasoning);
        assert!(detected.reason.contains("substring"));
        assert_eq!(detected.pre_loop_prefix, prefix.trim_end());
    }

    #[test]
    fn detects_consecutive_repetition_even_when_chunk_overshoots_boundary() {
        let mut guard = LoopGuard::new();
        let prefix = "Checked Cargo.toml and verified edition 2024 settings.\n";
        let repeated = "Re-evaluating whether to call search or read next for this module. ";
        let full = format!("{prefix}{repeated}{repeated}{repeated}{repeated}Re-evalu");
        let detected = guard
            .push_text(&full)
            .expect("overshot partial 5th copy must still trigger detection");
        assert!(!detected.in_reasoning);
        assert_eq!(detected.pre_loop_prefix, prefix.trim_end());
    }

    #[test]
    fn detects_sixteen_word_ngram_cycle_with_interleaved_text() {
        let mut guard = LoopGuard::new();
        let prefix = "Found the root cause in session_store.rs line 88 where index locks leak.\n";
        let cycle = "We should carefully verify every single boundary condition and check every invariant before applying the final patch";
        assert!(cycle.split_whitespace().count() >= MIN_NGRAM_WORDS);

        assert!(guard.push_reasoning(prefix).is_none());
        for label in ["alpha", "beta", "gamma", "delta"] {
            assert!(
                guard
                    .push_reasoning(&format!("{cycle} for case {label}. "))
                    .is_none()
            );
        }

        let detected = guard
            .push_reasoning(&format!("{cycle} for case epsilon. "))
            .expect("5th non-overlapping 16-word n-gram occurrence must trigger");
        assert!(detected.in_reasoning);
        assert!(detected.reason.contains("n-gram"));
        assert_eq!(detected.pre_loop_prefix, prefix.trim_end());
    }

    #[test]
    fn zero_matrix_and_spaced_dividers_do_not_trip_ngram_guard() {
        for fill in [
            "[0, 0, 0, 0, 0, 0, 0, 0, 0],\n".repeat(9),
            "- ".repeat(96),
            "| --- ".repeat(48),
            "a B c A ".repeat(24),
        ] {
            let mut guard = LoopGuard::new();
            assert!(guard.push_text(&fill).is_none());
            assert!(guard.push_reasoning(&fill).is_none());
        }

        let runaway = "0 ".repeat(LOW_DIVERSITY_RUNAWAY_CHARS / 2);
        let cycle = "we need to test the code and see if it can read the file on disk";
        let mut prose = String::new();
        for i in 0..MIN_NGRAM_REPEATS {
            prose.push_str(cycle);
            prose.push_str(&format!(" {i} "));
        }
        for push in [LoopGuard::push_text, LoopGuard::push_reasoning] {
            let hit = push(&mut LoopGuard::new(), &runaway).unwrap();
            assert!(hit.reason.contains("substring"));
            let hit = push(&mut LoopGuard::new(), &prose).unwrap();
            assert!(hit.reason.contains("n-gram"));
        }
    }

    #[test]
    fn parallel_test_case_planning_does_not_false_positive_ngram_guard() {
        let mut guard = LoopGuard::new();
        let template = "create a temp SessionStore and call prune_old_sessions with exclude_session_id and assert remaining";
        for case in ["keep_two", "keep_zero", "keep_older"] {
            assert!(
                guard
                    .push_reasoning(&format!("Test {case}: {template} matches expected ids.\n"))
                    .is_none(),
                "legitimate 3-case Rust test planning must not false-positive LoopGuard"
            );
        }
    }

    #[test]
    fn clean_non_repeating_engineering_text_and_code_pass_without_false_positives() {
        let mut guard = LoopGuard::new();
        let chunks = [
            "Inspecting `src/grammar.rs` to verify path-trie collapsing and schema invariance.\n",
            "The radix trie merges common path prefixes while keeping regex escapes intact.\n",
            "Next I will check `src/tools.rs` for atomic file writes and PTY spill handling.\n",
            "```rust\npub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n```\n",
            "All 14 unit tests in `tools::tests` cover line-patch validation and ANSI stripping.\n",
            "Finally I will summarize the verified findings and exit cleanly.\n",
        ];
        for chunk in chunks {
            assert!(
                guard.push_reasoning(chunk).is_none(),
                "unexpected loop detection on clean reasoning chunk"
            );
            assert!(
                guard.push_text(chunk).is_none(),
                "unexpected loop detection on clean text chunk"
            );
        }
    }

    #[test]
    fn detects_low_novelty_excessive_reasoning_loop() {
        let mut guard = LoopGuard::new();
        let mut text = String::from(
            "Initial observation: the build script compiles continuations.proto cleanly.\n",
        );
        // Generate > 12 KiB of varied but ultra-low-novelty filler that avoids exact 40-char periods.
        let words = ["wait", "hmm", "check", "again", "maybe", "line", "next", "recheck"];
        for i in 0..2600 {
            text.push_str(words[(i + (i / 7)) % words.len()]);
            text.push(' ');
            if i % 19 == 0 {
                text.push('\n');
            }
        }
        let detected = guard
            .push_reasoning(&text)
            .expect("low-novelty excessive reasoning must trigger");
        assert!(detected.in_reasoning);
    }

    #[test]
    fn low_novelty_prefix_excludes_preceding_loop_tokens() {
        let prefix = "Verified the parser accepts \u{03bb} identifiers.\n";
        let mut text = String::from(prefix);
        text.push_str("(WAIT!)\t");
        let words = [
            "wait", "hmm", "check", "again", "maybe", "line", "next", "recheck",
        ];
        let mut state = 1u32;
        let mut inserted_stray = false;
        while text.len() < LOW_NOVELTY_MIN_CHARS {
            if !inserted_stray && text.len() + 256 >= LOW_NOVELTY_MIN_CHARS {
                // One occurrence inside the final window must not trim the matching clean word.
                text.push_str("identifiers ");
                inserted_stray = true;
            }
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            text.push_str(words[(state >> 29) as usize]);
            text.push(' ');
        }
        let hit = LoopGuard::new().push_reasoning(&text).unwrap();
        assert!(hit.reason.contains("low-novelty"));
        assert_eq!(hit.pre_loop_prefix, prefix.trim_end());
    }

    #[test]
    fn detects_short_phrase_and_tool_arg_loops_while_ignoring_punctuation_dividers() {
        let mut guard = LoopGuard::new();
        // Pure divider lines must not false-positive.
        let divider = "=".repeat(240);
        assert!(guard.push_text(&divider).is_none());
        assert!(guard.push_tool_args(0, "finish", &divider).is_none());

        // Short 20-char phrase repeated 8 times triggers quickly in text.
        let mut short_guard = LoopGuard::new();
        let phrase = "Wait, let me check. ";
        let mut hit = None;
        for _ in 0..8 {
            if let Some(det) = short_guard.push_text(phrase) {
                hit = Some(det);
                break;
            }
        }
        assert!(hit.is_some(), "short 20-char phrase x8 must trigger");

        // Degenerate tool-argument repetition (e.g. stuck finish.summary) triggers immediately.
        let mut args_guard = LoopGuard::new();
        let repeat_seg = "checked src/lib.rs line 42 and confirmed it matches; ";
        assert!(args_guard.push_tool_args(0, "finish", r#"{"summary":""#).is_none());
        let mut arg_hit = None;
        for _ in 0..5 {
            if let Some(det) = args_guard.push_tool_args(0, "finish", repeat_seg) {
                arg_hit = Some(det);
                break;
            }
        }
        let det = arg_hit.expect("repeating tool argument stream must trigger");
        assert!(det.reason.contains("tool arguments"));
    }

    #[test]
    fn dense_pixel_art_grids_in_write_args_do_not_false_positive_while_runaway_writes_still_trip() {
        let mut guard = LoopGuard::new();
        assert!(guard.push_tool_args(0, "write", r#"{"path":"src/art_decor.js","content":""#).is_none());
        // 80-px monochrome hill rows (8 identical rows + 78 consecutive 'G' pixels per row).
        let mono_row = "      'KGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGK',\\n";
        for _ in 0..8 {
            assert!(
                guard.push_tool_args(0, "write", mono_row).is_none(),
                "legitimate 80-px sprite hill rows must not trip LoopGuard"
            );
        }
        // Multicolor 48-px sprite rows with 6 distinct palette letters repeated 12 times.
        let color_row = "      '..KKRRRRTTTTOOOOGGGGBBBBWWWWKKKKRRRRTTTTOOOO..',\\n";
        for _ in 0..12 {
            assert!(
                guard.push_tool_args(0, "write", color_row).is_none(),
                "legitimate 12-row multicolor sprite block must not trip LoopGuard"
            );
        }

        // Genuine runaway loop in `write.content` (>= 2048 chars and >= 16 consecutive repeats).
        let mut runaway = LoopGuard::new();
        let stuck_line = "    render_tile(ctx, x, y, palette.ground_dark, camera.scroll_x);\\n";
        let mut hit = None;
        for _ in 0..40 {
            if let Some(det) = runaway.push_tool_args(0, "write", stuck_line) {
                hit = Some(det);
                break;
            }
        }
        assert!(
            hit.is_some(),
            "runaway 2+ KiB identical line loop in write.content must still trigger"
        );
    }

    #[test]
    fn code_shaped_reasoning_with_repeated_boilerplate_signatures_does_not_false_positive() {
        let mut guard = LoopGuard::new();
        let shared = "handle_key_event(&mut state, KeyEvent::new(KeyCode::Down, KeyModifiers::NONE), &cmd_tx, &mut btw, &mut active_cancel, &mut should_quit);";
        let blocks = [
            "First test verifies the theme picker highlights Tokyo Night and previews palette colors accurately before pressing Escape to restore Flare Dark.\n",
            "Second test checks the auto-approve toggle writes auto_approve_all into config.toml and sends WorkerCommand::ApplyConfig over cmd_tx immediately.\n",
            "Third test exercises worker pane height presets cycling from Standard seven rows to Tall ten rows and verifying active_lane_body_rows updates.\n",
            "Fourth test steps compaction threshold downward from eighty-five percent to eighty percent while preserving every committed transcript line intact.\n",
            "Fifth test disables repository AGENTS.md guidance loading and confirms subsequent clear commands start with an empty workspace guidance block.\n",
        ];
        for block in blocks {
            assert!(
                guard
                    .push_reasoning(&format!("{block}\n{shared}\n"))
                    .is_none(),
                "high-novelty code-shaped reasoning sharing a 16-word call boilerplate must not false-positive"
            );
        }
    }

    #[test]
    fn incremental_streaming_handles_long_turns_and_divider_runs_without_quadratic_slowdown() {
        let mut guard = LoopGuard::new();
        for i in 0..4000 {
            let chunk = format!("tok{i} ");
            assert!(
                guard.push_reasoning(&chunk).is_none(),
                "distinct reasoning token stream should not trigger"
            );
        }
        // Long punctuation divider run must stay linear-time via Z-array and not false-positive.
        let mut divider_guard = LoopGuard::new();
        for _ in 0..500 {
            assert!(divider_guard.push_text("========").is_none());
        }
    }

    #[test]
    fn unbroken_whitespace_free_token_scans_linearly_as_one_logical_word() {
        for delta in ["========", "=\u{1d11e}\u{1d11e}"] {
            let mut guard = LoopGuard::new();
            for _ in 0..2048 {
                assert!(guard.push_text(delta).is_none());
                assert_eq!(guard.text.scanned_bytes, guard.text.buf.len());
                assert!(guard.text.active_word.is_some());
                assert!(guard.text.words.is_empty());
                assert_eq!(guard.text.completed_words, 0);
            }
            assert!(guard.push_text(" ").is_none());
            assert_eq!(guard.text.scanned_bytes, guard.text.buf.len());
            assert!(guard.text.active_word.is_none());
            assert_eq!(guard.text.words.len(), 1);
            assert_eq!(guard.text.completed_words, 1);
        }

        // A single long punctuation token stays one logical word and does not fabricate a
        // 300-word low-novelty window.
        let text = format!(
            "Checked the parser.\n{}",
            "=".repeat(MAX_EXACT_COMPARE_BYTES * (LOW_NOVELTY_WINDOW_WORDS + 10))
        );
        assert!(LoopGuard::new().push_reasoning(&text).is_none());
    }

    #[test]
    fn long_urls_with_shared_prefix_preserve_logical_word_identity() {
        let boilerplate = "This test completed successfully and wrote its detailed diagnostic report for inspection at the URL";
        assert_eq!(boilerplate.split_whitespace().count(), 15);
        let shared_prefix = format!(
            "https://reports.example.test/{}/artifacts/",
            "segment/".repeat(28)
        );
        assert!(shared_prefix.len() >= MAX_EXACT_COMPARE_BYTES);

        // Five lines with distinct suffixes after a shared 256+ byte URL prefix must not trip.
        let mut guard = LoopGuard::new();
        for idx in 1..=5 {
            let line = format!("{boilerplate} {shared_prefix}case-{idx}\n");
            assert!(
                guard.push_text(&line).is_none(),
                "distinct URL suffix case-{idx} must not cancel a healthy report"
            );
        }

        // An unfinished 5th URL temporarily matching an earlier URL before its suffix arrives
        // must not trigger prematurely either (distinct line labels avoid exact substring repeats).
        let mut partial_guard = LoopGuard::new();
        for label in ["alpha", "beta", "gamma", "delta"] {
            let line = format!("({label}) {boilerplate} {shared_prefix}case-1\n");
            assert!(partial_guard.push_text(&line).is_none());
        }
        assert!(
            partial_guard
                .push_text(&format!("(epsilon) {boilerplate} {shared_prefix}case-1"))
                .is_none()
        );
        assert!(partial_guard.push_text("0\n").is_none());

        // Positive control: five identical long URLs with distinct separators defeating exact
        // substring repetition still trigger n-gram cycle detection.
        let mut cycle_guard = LoopGuard::new();
        let mut hit = None;
        for label in ["alpha", "beta", "gamma", "delta", "epsilon"] {
            let line = format!("{boilerplate} {shared_prefix}case-1 ({label})\n");
            if let Some(det) = cycle_guard.push_text(&line) {
                hit = Some(det);
                break;
            }
        }
        let det = hit.expect("five identical long-URL lines must still trigger n-gram detection");
        assert!(det.reason.contains("n-gram"));
    }

    #[test]
    fn streamed_word_normalization_matches_whole_token_across_arbitrary_splits() {
        let samples = [
            "(WAIT!)",
            "...abc!!!",
            "a...b!!!",
            "===",
            "___",
            "!!_!!",
            "FOO-Bar",
            "caf\u{00e9}",
            "\u{03bb}_id",
            "https://example.test/a/b/c?x=1&y=2#frag.",
        ];
        for token in samples {
            let mut whole = StreamTracker::default();
            whole.push(token);
            whole.push(" ");
            let expected = whole.words.pop_back().expect("whole token completed");
            assert_eq!(
                &whole.buf[expected.norm_start..expected.norm_end],
                normalized_slice(token)
            );

            // Independent whole-token hash oracle against `normalized_slice`.
            let norm = normalized_slice(token);
            let mut oracle_h1 = FNV1A64_OFFSET;
            let mut oracle_h2 = ALT_HASH64_SEED;
            for &b in norm.as_bytes() {
                hash_step(&mut oracle_h1, &mut oracle_h2, b);
            }
            assert_eq!(expected.key.hash1, oracle_h1);
            assert_eq!(expected.key.hash2, oracle_h2);
            assert_eq!(expected.key.norm_len, norm.len());

            // Stream the same token one UTF-8 scalar at a time and verify identical identity.
            let mut streamed = StreamTracker::default();
            for ch in token.chars() {
                let mut buf = [0u8; 4];
                streamed.push(ch.encode_utf8(&mut buf));
            }
            assert!(streamed.words.is_empty());
            streamed.push("\n");
            let actual = streamed.words.pop_back().expect("streamed token completed");
            assert_eq!(actual.byte_start, expected.byte_start);
            assert_eq!(actual.norm_start, expected.norm_start);
            assert_eq!(actual.norm_end, expected.norm_end);
            assert_eq!(actual.key, expected.key);
            assert_eq!(actual.alnum_count, expected.alnum_count);
            assert_eq!(
                &actual.alnum[..actual.alnum_count as usize],
                &expected.alnum[..expected.alnum_count as usize]
            );
        }

        // Verify `words_equal` across case/punctuation equivalence and the 255/256/257-byte
        // exact-compare boundary.
        for len in [
            MAX_EXACT_COMPARE_BYTES - 1,
            MAX_EXACT_COMPARE_BYTES,
            MAX_EXACT_COMPARE_BYTES + 1,
        ] {
            let base = "a".repeat(len - 1);
            let mut tracker = StreamTracker::default();
            tracker.push(&format!("({base}x!) {base}X {base}y "));
            assert_eq!(tracker.words.len(), 3);
            assert!(words_equal(
                &tracker.buf,
                &tracker.words[0],
                &tracker.words[1]
            ));
            assert!(!words_equal(
                &tracker.buf,
                &tracker.words[0],
                &tracker.words[2]
            ));
        }

        // Resetting mid-token must not leak active-word state into the next turn.
        let mut guard = LoopGuard::new();
        assert!(guard.push_text("unfinished_token").is_none());
        assert!(guard.text.active_word.is_some());
        guard.reset();
        assert!(guard.text.active_word.is_none());
        assert!(guard.push_text("fresh ").is_none());
        assert_eq!(guard.text.words.len(), 1);
        let span = guard.text.words[0];
        assert_eq!(&guard.text.buf[span.norm_start..span.norm_end], "fresh");
    }

    #[test]
    fn low_novelty_prefix_preserves_completed_sentences_and_lines() {
        let loop_words = [
            "only",
            "after",
            "backup",
            "verification",
            "wait",
            "check",
            "again",
            "hmm",
        ];
        let build_loop = |prefix: &str, sep: &str| {
            let mut text = format!("{prefix}{sep}");
            let mut state = 1u32;
            while text.len() < LOW_NOVELTY_MIN_CHARS {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                text.push_str(loop_words[(state >> 29) as usize]);
                text.push(' ');
            }
            text
        };

        // 1. Conditional instruction ending in repeated loop vocabulary followed by newline.
        let conditional = "I verified that the original rows were restored in the dry run. Deploy only after backup verification.";
        let hit = LoopGuard::new()
            .push_reasoning(&build_loop(conditional, "\n"))
            .expect("low-novelty loop must trigger");
        assert!(hit.in_reasoning);
        assert!(hit.reason.contains("low-novelty"));
        assert_eq!(hit.pre_loop_prefix, conditional);

        // 2. Same conditional instruction followed by a space on the same line.
        let hit = LoopGuard::new()
            .push_reasoning(&build_loop(conditional, " "))
            .expect("low-novelty loop must trigger");
        assert!(hit.reason.contains("low-novelty"));
        assert_eq!(hit.pre_loop_prefix, conditional);

        // 3. Completed clean line without terminal punctuation before newline.
        let unterminated_line = "Step 2: deploy only after backup verification";
        let hit = LoopGuard::new()
            .push_reasoning(&build_loop(unterminated_line, "\n"))
            .expect("low-novelty loop must trigger");
        assert!(hit.reason.contains("low-novelty"));
        assert_eq!(hit.pre_loop_prefix, unterminated_line);

        // 4. Dotted abbreviations (bare and parenthesized) inside a clean sentence must not
        // truncate it.
        for with_abbr in [
            "Check e.g. only after backup verification.",
            "I verified that the original rows were restored in the dry run. Deploy once safe (i.e. only after backup verification).",
        ] {
            let hit = LoopGuard::new()
                .push_reasoning(&build_loop(with_abbr, "\n"))
                .expect("low-novelty loop must trigger");
            assert!(hit.reason.contains("low-novelty"));
            assert_eq!(hit.pre_loop_prefix, with_abbr);
        }

        // 4b. Hard-wrapped sentences (single or multi-wrap) whose lowercase continuation lines
        // hold loop vocabulary must survive intact.
        for wrapped in [
            "I verified that the original rows were restored in the dry run. Deploy the migration\nonly after backup verification.",
            "I verified that the original rows were restored in the dry run. Deploy the migration\nonly after backup\nverification.",
        ] {
            let hit = LoopGuard::new()
                .push_reasoning(&build_loop(wrapped, "\n"))
                .expect("low-novelty loop must trigger");
            assert!(hit.reason.contains("low-novelty"));
            assert_eq!(hit.pre_loop_prefix, wrapped);
        }

        // 4c. Sentence-final numbers and dotted versions end sentences, whereas line-start
        // numbered-list markers (`1.`) do not split the list item.
        for version_case in [
            "Snapshot verified. Restore the database to version 2.",
            "Snapshot verified. Upgrade to 1.2.",
            "1. only after backup verification.",
        ] {
            let hit = LoopGuard::new()
                .push_reasoning(&build_loop(version_case, " "))
                .expect("low-novelty loop must trigger");
            assert!(hit.reason.contains("low-novelty"));
            assert_eq!(hit.pre_loop_prefix, version_case);
        }

        // 4d. Paragraph breaks (blank lines) remain hard boundaries even when followed by a
        // lowercase loop sentence or a lowercase straddling line.
        let para_prefix = "Step 2: deploy only after backup verification";
        let para_loop = format!("{para_prefix}\n\nwait check again. {}", build_loop("", ""));
        let hit = LoopGuard::new()
            .push_reasoning(&para_loop)
            .expect("paragraph-separated low-novelty loop must trigger");
        assert!(hit.reason.contains("low-novelty"));
        assert_eq!(hit.pre_loop_prefix, para_prefix);

        // 5. Punctuated multi-line loop sentences are still stripped after a clean sentence.
        let clean = "Confirmed the snapshot checksum matches.";
        let mut punctuated = format!("{clean}\nWait, check again. Hmm, only after backup.\n");
        let mut state = 7u32;
        while punctuated.len() < LOW_NOVELTY_MIN_CHARS {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            punctuated.push_str(loop_words[(state >> 29) as usize]);
            if state & 31 == 0 {
                punctuated.push_str(".\n");
            } else if state & 7 == 0 {
                punctuated.push_str(". ");
            } else {
                punctuated.push(' ');
            }
        }
        let hit = LoopGuard::new()
            .push_reasoning(&punctuated)
            .expect("punctuated low-novelty loop must trigger");
        assert!(hit.reason.contains("low-novelty"));
        assert_eq!(hit.pre_loop_prefix, clean);

        // 6. Detection window straddling a conditional sentence (single-line, wrapped with loop
        // tail, or wrapped with clean continuation) must never return a truncated instruction.
        let mut long_clean = String::new();
        for i in 0..400 {
            long_clean.push_str(&format!(
                "Verified migration step {i} against archive snapshot_{i}. "
            ));
        }
        let prior_complete = long_clean.trim_end().to_owned();
        for (straddling_sentence, tail_words_in_window) in [
            ("Deploy only after backup verification.\n", 3usize),
            ("Deploy the migration\nonly after backup verification.\n", 3),
            ("Deploy the migration\nonly after backup verification.\n", 4),
            (
                "Deploy the migration\nonly after backup\nverification.\n",
                1,
            ),
            (
                "Deploy the migration\nonly after the operator confirms backup verification.\n",
                2,
            ),
        ] {
            let mut straddle = format!("{long_clean}{straddling_sentence}");
            let mut state = 3u32;
            for _ in 0..(LOW_NOVELTY_WINDOW_WORDS - tail_words_in_window) {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                straddle.push_str(loop_words[(state >> 29) as usize]);
                straddle.push(' ');
            }
            let hit = LoopGuard::new()
                .push_reasoning(&straddle)
                .expect("straddling low-novelty loop must trigger");
            assert!(hit.reason.contains("low-novelty"));
            assert_eq!(hit.pre_loop_prefix, prior_complete);
        }

        // 6b. Paragraph break before a lowercase straddling line preserves the preceding paragraph.
        let para_prior = format!("{long_clean}\nDeployment prohibited");
        let mut para_straddle = format!("{para_prior}\n\nreview pending only after backup ");
        let mut state = 3u32;
        for _ in 0..(LOW_NOVELTY_WINDOW_WORDS - 3) {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            para_straddle.push_str(loop_words[(state >> 29) as usize]);
            para_straddle.push(' ');
        }
        let hit = LoopGuard::new()
            .push_reasoning(&para_straddle)
            .expect("paragraph-straddling low-novelty loop must trigger");
        assert!(hit.reason.contains("low-novelty"));
        assert_eq!(hit.pre_loop_prefix, para_prior);
    }

    #[test]
    fn streaming_reuses_scratch_buffers_without_steady_state_reallocation() {
        let mut guard = LoopGuard::new();
        // Warm past both the 4096-char substring window and the 12 KiB low-novelty threshold.
        for i in 0..2200 {
            assert!(guard.push_reasoning(&format!("token_{i:04} ")).is_none());
        }
        let tail_cap = guard.substring_scratch.tail_chars.capacity();
        let z_cap = guard.substring_scratch.z_rev.capacity();
        let heads_cap = guard.ngram_scratch.heads.capacity();
        let groups_cap = guard.ngram_scratch.groups.capacity();
        let novelty_cap = guard.ngram_scratch.novelty_table.capacity();
        assert!(tail_cap >= SUBSTRING_WINDOW_CHARS);
        assert!(z_cap >= SUBSTRING_WINDOW_CHARS);
        assert_eq!(heads_cap, NGRAM_TABLE_BUCKETS);
        assert!(groups_cap >= NGRAM_WINDOW_WORDS);
        assert_eq!(novelty_cap, NOVELTY_TABLE_SIZE);

        for i in 2200..3000 {
            assert!(guard.push_reasoning(&format!("token_{i:04} ")).is_none());
        }
        assert_eq!(guard.substring_scratch.tail_chars.capacity(), tail_cap);
        assert_eq!(guard.substring_scratch.z_rev.capacity(), z_cap);
        assert_eq!(guard.ngram_scratch.heads.capacity(), heads_cap);
        assert_eq!(guard.ngram_scratch.groups.capacity(), groups_cap);
        assert_eq!(guard.ngram_scratch.novelty_table.capacity(), novelty_cap);
    }
}
