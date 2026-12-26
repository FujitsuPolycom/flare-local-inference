/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pre-initialization Linux virtual-address bookend guards for fixed-address core loading.
//!
//! On Linux, the process's first `cuInit(0)` can map a randomized `8.0625 GiB` (`0x204000000`)
//! anonymous `PROT_NONE` host virtual-address reservation via `mmap(NULL, ...)`, which can overlap
//! a recorded high `1 GiB` external device reservation or fixed `Memory::MappedHost` range.
//!
//! On tested Linux CUDA drivers (observed on CUDA 13.2 / driver 620.85.02), OS VMAs already
//! mapped during `cuInit(0)` are excluded from subsequent `cuMemAddressReserve` calls: mapping a full-span shield *inside* `[start, end)` before
//! `cuInit(0)` caused `cuMemAddressReserve(start, len)` to shift away from `start` even after
//! that shield was `munmap`ped.
//!
//! To deflect large top-down `mmap(NULL, ...)` placements without mapping the recorded interiors
//! themselves, [`acquire`] makes a best-effort attempt to place one-page `PROT_NONE`
//! `MAP_FIXED_NOREPLACE | MAP_NORESERVE` bookend guards strictly *outside* each merged protected
//! interval at `[start - page, start)` and `[end, end + page)`:
//! - Recorded device reservations (page-aligned outward) and fixed `Memory::MappedHost` ranges
//!   (aligned outward to `max(page, 32 MiB)` to stay clear of both standard 2 MiB native Linux
//!   CUDA VMM granules and WSL2's 32 MiB internal host-VMM reservation blocks; note that
//!   `cuMemGetAllocationGranularity` cannot be queried before `cuInit(0)`) are never mapped by
//!   this guard.
//! - While both exterior boundary pages remain occupied (by `acquire` or an existing mapping), no
//!   contiguous non-replacing mapping strictly larger than the merged interval span can overlap
//!   that merged interval (for example `cuInit`'s `8.0625 GiB` reservation over a `< 8.0625 GiB`
//!   merged window). Smaller mappings can still fit inside, `acquire` is best-effort (skipping
//!   occupied or unmappable bookends), and earlier `cuInit(0)` calls cannot be steered.
//! - Pre-existing mappings at a bookend address are never displaced (`MAP_FIXED_NOREPLACE`) and
//!   never unmapped on `Drop`.

use super::format::Core;
#[cfg(target_os = "linux")]
use super::format::Memory;

/// Host-backed CUDA VMM (`cuMemAddressReserve(host)`) rounds `Memory::MappedHost` spans outward to
/// `cuMemGetAllocationGranularity` (2 MiB on standard native Linux x86_64/arm64 configurations),
/// while under WSL2 `libcuda` backs host-VMM `cuMemAddressReserve` calls with 32 MiB-aligned
/// anonymous mappings whose length is rounded up to a multiple of 32 MiB even when
/// `cuMemGetAllocationGranularity` reports 2 MiB. Because CUDA cannot be queried before
/// `cuInit(0)`, aligning `MappedHost` spans outward to at least 32 MiB keeps exterior bookends
/// outside both standard 2 MiB native Linux granules and 32 MiB WSL2 host-VMM blocks while still
/// bracketing spans far narrower than `cuInit(0)`'s 8.0625 GiB reservation.
#[cfg(target_os = "linux")]
const HOST_VMM_BOOKEND_ALIGN: usize = 32 << 20;

/// Best-effort exterior `PROT_NONE` bookend guards released automatically on `Drop`.
#[derive(Default)]
pub(super) struct VaGuard {
    #[cfg(target_os = "linux")]
    bookends: Vec<(u64, usize)>,
}

#[cfg(target_os = "linux")]
fn align_down(value: u64, align: usize) -> Option<u64> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = (align as u64) - 1;
    Some(value & !mask)
}

#[cfg(target_os = "linux")]
fn align_up(value: u64, align: usize) -> Option<u64> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = (align as u64) - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

#[cfg(target_os = "linux")]
fn outward_aligned_span(address: u64, nbytes: usize, align: usize) -> Option<(u64, u64)> {
    if address == 0 || nbytes == 0 {
        return None;
    }
    let start = align_down(address, align)?;
    let end = address.checked_add(nbytes as u64)?;
    let aligned_end = align_up(end, align)?;
    (aligned_end > start).then_some((start, aligned_end))
}

#[cfg(target_os = "linux")]
fn checked_mmap_addr(address: u64, len: usize) -> Option<*mut libc::c_void> {
    if address == 0 || len == 0 {
        return None;
    }
    address.checked_add(len as u64)?;
    let ptr = usize::try_from(address).ok()? as *mut libc::c_void;
    if ptr.is_null() || ptr == libc::MAP_FAILED {
        return None;
    }
    Some(ptr)
}

/// Collect and merge all protected intervals across `cores`, returning deduplicated one-page
/// exterior bookend addresses guaranteed not to overlap any protected interval.
#[cfg(target_os = "linux")]
fn plan_bookends(cores: &[Core], page: usize) -> Vec<u64> {
    if page == 0 || !page.is_power_of_two() {
        return Vec::new();
    }
    let host_align = page.max(HOST_VMM_BOOKEND_ALIGN);
    let mut protected: Vec<(u64, u64)> = Vec::new();
    for core in cores {
        for reservation in &core.reservations {
            if let Some(span) = outward_aligned_span(reservation.address, reservation.nbytes, page)
            {
                protected.push(span);
            }
        }
        for allocation in &core.allocations {
            if matches!(allocation.memory, Memory::MappedHost)
                && let Some(address) = allocation.address
                && let Some(span) = outward_aligned_span(address, allocation.nbytes, host_align)
            {
                protected.push(span);
            }
        }
    }
    if protected.is_empty() {
        return Vec::new();
    }
    protected.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(protected.len());
    for (start, end) in protected {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }

    let page_u64 = page as u64;
    let overlaps_any = |candidate_start: u64, candidate_end: u64| {
        let idx = merged.partition_point(|&(_, end)| end <= candidate_start);
        idx < merged.len() && merged[idx].0 < candidate_end
    };

    let mut bookends = Vec::with_capacity(merged.len() * 2);
    for &(start, end) in &merged {
        if let Some(low) = start.checked_sub(page_u64)
            && low != 0
            && !overlaps_any(low, start)
        {
            bookends.push(low);
        }
        if let Some(high_end) = end.checked_add(page_u64)
            && !overlaps_any(end, high_end)
        {
            bookends.push(end);
        }
    }
    bookends.sort_unstable();
    bookends.dedup();
    bookends
}

/// Place best-effort exterior `PROT_NONE` bookend guards around every recorded fixed device
/// reservation and fixed `Memory::MappedHost` allocation across `cores` before `cuInit(0)`.
///
/// Off Linux this is a zero-sized no-op.
pub(super) fn acquire(cores: &[Core]) -> VaGuard {
    #[cfg(target_os = "linux")]
    {
        let page = crate::os::page_size();
        let addresses = plan_bookends(cores, page);
        let mut bookends = Vec::with_capacity(addresses.len());
        for address in addresses {
            let Some(requested) = checked_mmap_addr(address, page) else {
                continue;
            };
            // SAFETY: `MAP_FIXED_NOREPLACE` fails with `EEXIST` instead of replacing any existing
            // VMA; `PROT_NONE | MAP_NORESERVE` consumes no physical pages or swap accounting.
            let mapped = unsafe {
                libc::mmap(
                    requested,
                    page,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE
                        | libc::MAP_ANONYMOUS
                        | libc::MAP_FIXED_NOREPLACE
                        | libc::MAP_NORESERVE,
                    -1,
                    0,
                )
            };
            if mapped == requested {
                bookends.push((address, page));
            } else if mapped != libc::MAP_FAILED {
                // Defensive cleanup for kernels ignoring `MAP_FIXED_NOREPLACE`.
                unsafe {
                    libc::munmap(mapped, page);
                }
            }
        }
        VaGuard { bookends }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cores;
        VaGuard {}
    }
}

#[cfg(target_os = "linux")]
impl Drop for VaGuard {
    fn drop(&mut self) {
        for (address, len) in self.bookends.drain(..).rev() {
            if let Some(ptr) = checked_mmap_addr(address, len) {
                // SAFETY: Every recorded `(address, len)` was mapped exclusively by `acquire`.
                unsafe {
                    libc::munmap(ptr, len);
                }
            }
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::runtime_core::format::{Allocation, Context, Reservation};

    const VA_RETRY_ATTEMPTS: usize = 32;

    // Serialize tests that punch temporary anonymous VA holes via `ProbeWindow` so
    // parallel test threads cannot nest one probe inside another thread's unmapped hole.
    static VA_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn empty_core(reservations: Vec<Reservation>, allocations: Vec<Allocation>) -> Core {
        Core {
            resources: std::collections::HashMap::new(),
            architecture: [12, 0],
            context: Context {
                flags: 0,
                cache: 0,
                limits: Vec::new(),
            },
            reservations,
            allocations,
            modules: Vec::new(),
            functions: Vec::new(),
            events: Vec::new(),
            graphs: Vec::new(),
            execution: None,
            external_extents: Vec::new(),
            strided_initializers: Vec::new(),
        }
    }

    fn fixed_host_allocation(name: &str, address: u64, nbytes: usize) -> Allocation {
        Allocation {
            name: name.into(),
            nbytes,
            alignment: 4096,
            memory: Memory::MappedHost,
            address: Some(address),
            file: None,
            data_spans: Vec::new(),
            sources: Vec::new(),
            relocations: Vec::new(),
            sizing: None,
        }
    }

    /// Reserves an anonymous `PROT_NONE` window, bookends its outer edges so concurrent test
    /// threads cannot reuse the interior, and punches a guaranteed-free interior hole of `len`
    /// bytes at `start`.
    struct ProbeWindow {
        base: u64,
        total: usize,
        hole_start: u64,
        hole_len: usize,
    }

    impl ProbeWindow {
        fn new(hole_len: usize, align: usize) -> Self {
            let page = crate::os::page_size();
            let guard = page.max(align);
            let total = hole_len + 3 * guard;
            let raw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    total,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                    -1,
                    0,
                )
            };
            assert_ne!(raw, libc::MAP_FAILED, "probe window mmap failed");
            let base = raw as u64;
            let hole_start = align_up(base + guard as u64, align).unwrap();
            assert!(hole_start + hole_len as u64 + guard as u64 <= base + total as u64);
            // Leave outer bookends mapped and punch the aligned interior hole.
            assert_eq!(
                unsafe { libc::munmap(hole_start as *mut libc::c_void, hole_len) },
                0
            );
            Self {
                base,
                total,
                hole_start,
                hole_len,
            }
        }
    }

    impl Drop for ProbeWindow {
        fn drop(&mut self) {
            // Unmap only the two outer guard strips that `ProbeWindow` still owns.
            // Never unmap the punched interior hole `[hole_start, hole_start + hole_len)`,
            // because libc/runtime helpers (e.g. glibc vDSO `getrandom` state) may legitimately
            // map unrelated pages inside an unmapped VA gap during the test.
            let lower_len = (self.hole_start - self.base) as usize;
            let hole_end = self.hole_start + self.hole_len as u64;
            let upper_len = ((self.base + self.total as u64) - hole_end) as usize;
            unsafe {
                if lower_len > 0 {
                    libc::munmap(self.base as *mut libc::c_void, lower_len);
                }
                if upper_len > 0 {
                    libc::munmap(hole_end as *mut libc::c_void, upper_len);
                }
            }
        }
    }

    fn is_unmapped(address: u64, len: usize) -> bool {
        let ptr = address as *mut libc::c_void;
        let mapped = unsafe {
            libc::mmap(
                ptr,
                len,
                libc::PROT_NONE,
                libc::MAP_PRIVATE
                    | libc::MAP_ANONYMOUS
                    | libc::MAP_FIXED_NOREPLACE
                    | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if mapped == ptr {
            unsafe {
                libc::munmap(mapped, len);
            }
            true
        } else {
            if mapped != libc::MAP_FAILED {
                unsafe {
                    libc::munmap(mapped, len);
                }
            }
            false
        }
    }

    #[test]
    fn alignment_and_checked_addr_reject_zero_and_overflow() {
        assert_eq!(outward_aligned_span(0, 4096, 4096), None);
        assert_eq!(outward_aligned_span(0x10000, 0, 4096), None);
        assert_eq!(outward_aligned_span(u64::MAX - 16, 4096, 4096), None);
        assert_eq!(checked_mmap_addr(0, 4096), None);
        assert_eq!(checked_mmap_addr(u64::MAX, 4096), None);
        assert_eq!(checked_mmap_addr(0x10000, 0), None);
        assert_eq!(
            outward_aligned_span(0xc00_0000_1000, 4096, HOST_VMM_BOOKEND_ALIGN),
            Some((0xc00_0000_0000, 0xc00_0200_0000))
        );
        assert_eq!(
            outward_aligned_span(u64::MAX - (16 << 20), 4096, HOST_VMM_BOOKEND_ALIGN),
            None
        );
        assert_eq!(
            outward_aligned_span(0x1000, 4096, HOST_VMM_BOOKEND_ALIGN),
            Some((0, 32 << 20))
        );
    }

    #[test]
    fn plan_bookends_merges_adjacent_and_multi_rank_ranges_without_interior_overlap() {
        let page = 4096usize;
        let rank0 = empty_core(
            vec![
                Reservation {
                    address: 0x800_0000_0000,
                    nbytes: 1 << 30,
                },
                // Contiguous with rank0's first reservation -> must merge, no bookend between.
                Reservation {
                    address: 0x800_4000_0000,
                    nbytes: 1 << 30,
                },
            ],
            vec![fixed_host_allocation("host-0", 0xc00_0000_1000, 4096)],
        );
        let rank1 = empty_core(
            vec![Reservation {
                address: 0x7f65_c000_0000,
                nbytes: 1 << 30,
            }],
            vec![fixed_host_allocation("host-1", 0xc00_0010_0000, 8192)],
        );
        let bookends = plan_bookends(&[rank0, rank1], page);
        assert_eq!(
            bookends,
            vec![
                0x800_0000_0000 - 4096,
                0x800_8000_0000,
                0xc00_0000_0000 - 4096,
                0xc00_0200_0000,
                0x7f65_c000_0000 - 4096,
                0x7f66_0000_0000,
            ]
        );
    }

    #[test]
    fn mapped_host_bookends_clear_32mib_vmm_blocks_across_page_sizes() {
        const MIB: u64 = 1 << 20;
        for page in [4096usize, 65536usize] {
            let page_u64 = page as u64;

            // Single 2 MiB span rounds outward to 32 MiB (clears WSL2 32 MiB host-VMM blocks).
            let single_2m = empty_core(
                Vec::new(),
                vec![fixed_host_allocation(
                    "host-2m",
                    0xc00_0000_0000,
                    (2 * MIB) as usize,
                )],
            );
            assert_eq!(
                plan_bookends(&[single_2m], page),
                vec![0xc00_0000_0000 - page_u64, 0xc00_0000_0000 + 32 * MIB]
            );

            // Exact 32 MiB and 64 MiB spans stay tightly bracketed on 32 MiB boundaries.
            let exact_32m = empty_core(
                Vec::new(),
                vec![fixed_host_allocation(
                    "host-32m",
                    0xc00_0000_0000,
                    (32 * MIB) as usize,
                )],
            );
            assert_eq!(
                plan_bookends(&[exact_32m], page),
                vec![0xc00_0000_0000 - page_u64, 0xc00_0000_0000 + 32 * MIB]
            );
            let exact_64m = empty_core(
                Vec::new(),
                vec![fixed_host_allocation(
                    "host-64m",
                    0xc00_0000_0000,
                    (64 * MIB) as usize,
                )],
            );
            assert_eq!(
                plan_bookends(&[exact_64m], page),
                vec![0xc00_0000_0000 - page_u64, 0xc00_0000_0000 + 64 * MIB]
            );

            // 34 MiB span rounds outward to 64 MiB so no bookend lands inside the second 32 MiB block.
            let span_34m = empty_core(
                Vec::new(),
                vec![fixed_host_allocation(
                    "host-34m",
                    0xc00_0000_0000,
                    (34 * MIB) as usize,
                )],
            );
            assert_eq!(
                plan_bookends(&[span_34m], page),
                vec![0xc00_0000_0000 - page_u64, 0xc00_0000_0000 + 64 * MIB]
            );

            // Base misaligned within a 32 MiB block rounds both ends outward to the 32 MiB block.
            let unaligned_in_block = empty_core(
                Vec::new(),
                vec![fixed_host_allocation(
                    "host-offset-2m",
                    0xc00_0000_0000 + 2 * MIB,
                    (2 * MIB) as usize,
                )],
            );
            assert_eq!(
                plan_bookends(&[unaligned_in_block], page),
                vec![0xc00_0000_0000 - page_u64, 0xc00_0000_0000 + 32 * MIB]
            );

            // Span straddling a 32 MiB boundary clears both enclosing 32 MiB blocks (64 MiB total).
            let straddling = empty_core(
                Vec::new(),
                vec![fixed_host_allocation(
                    "host-straddle",
                    0xc00_0000_0000 + 30 * MIB,
                    (4 * MIB) as usize,
                )],
            );
            assert_eq!(
                plan_bookends(&[straddling], page),
                vec![0xc00_0000_0000 - page_u64, 0xc00_0000_0000 + 64 * MIB]
            );

            // Two spans <32 MiB apart within one 32 MiB block coalesce with no interior bookends.
            let same_block = empty_core(
                Vec::new(),
                vec![
                    fixed_host_allocation("host-a", 0xc00_0000_0000, (2 * MIB) as usize),
                    fixed_host_allocation("host-b", 0xc00_0000_0000 + 4 * MIB, (2 * MIB) as usize),
                ],
            );
            assert_eq!(
                plan_bookends(&[same_block], page),
                vec![0xc00_0000_0000 - page_u64, 0xc00_0000_0000 + 32 * MIB]
            );

            // Spans in adjacent 32 MiB blocks merge across the shared boundary so span A's upper
            // bookend never lands inside span B's 32 MiB block.
            let adjacent_blocks = empty_core(
                Vec::new(),
                vec![
                    fixed_host_allocation("host-a", 0xc00_0000_0000, (2 * MIB) as usize),
                    fixed_host_allocation("host-b", 0xc00_0000_0000 + 34 * MIB, (2 * MIB) as usize),
                ],
            );
            assert_eq!(
                plan_bookends(&[adjacent_blocks], page),
                vec![0xc00_0000_0000 - page_u64, 0xc00_0000_0000 + 64 * MIB]
            );

            // Spans separated by a full empty 32 MiB block keep distinct exterior bookends in the gap.
            let gapped_blocks = empty_core(
                Vec::new(),
                vec![
                    fixed_host_allocation("host-a", 0xc00_0000_0000, (2 * MIB) as usize),
                    fixed_host_allocation("host-b", 0xc00_0000_0000 + 64 * MIB, (2 * MIB) as usize),
                ],
            );
            assert_eq!(
                plan_bookends(&[gapped_blocks], page),
                vec![
                    0xc00_0000_0000 - page_u64,
                    0xc00_0000_0000 + 32 * MIB,
                    0xc00_0000_0000 + 64 * MIB - page_u64,
                    0xc00_0000_0000 + 96 * MIB,
                ]
            );

            // A device reservation overlapping a MappedHost span's 32 MiB tail merges cleanly
            // without placing any bookend inside the 32 MiB host block.
            let mixed_host_and_device = empty_core(
                vec![Reservation {
                    address: 0xc00_0000_0000 + 16 * MIB,
                    nbytes: (64 * MIB) as usize,
                }],
                vec![fixed_host_allocation(
                    "host-near-dev",
                    0xc00_0000_0000,
                    (2 * MIB) as usize,
                )],
            );
            assert_eq!(
                plan_bookends(&[mixed_host_and_device], page),
                vec![0xc00_0000_0000 - page_u64, 0xc00_0000_0000 + 80 * MIB]
            );

            // A MappedHost allocation inside [0, 32 MiB) rounds start down to 0 and omits the
            // lower bookend instead of wrapping below zero.
            let near_zero = empty_core(
                Vec::new(),
                vec![fixed_host_allocation("host-low", page_u64, page)],
            );
            assert_eq!(plan_bookends(&[near_zero], page), vec![32 * MIB]);
        }
    }

    #[test]
    fn acquire_leaves_full_32mib_mapped_host_block_unmapped() {
        let _va_lock = VA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let page = crate::os::page_size();
        const HOST_BLOCK: usize = 32 << 20;
        let mut verified = false;
        for _ in 0..VA_RETRY_ATTEMPTS {
            // Punch a 2 * 32 MiB + page hole aligned to 32 MiB so `target` is 32 MiB aligned
            // with free space for both exterior bookends (`target - page` and `target + 32 MiB`).
            let probe = ProbeWindow::new(2 * HOST_BLOCK + page, HOST_BLOCK);
            let target = probe.hole_start + HOST_BLOCK as u64;
            if !is_unmapped(target - page as u64, HOST_BLOCK + 2 * page) {
                continue;
            }
            let core = empty_core(
                Vec::new(),
                vec![fixed_host_allocation("host-mailbox", target, 2 << 20)],
            );
            let guard = acquire(&[core]);
            let expected = vec![
                (target - page as u64, page),
                (target + HOST_BLOCK as u64, page),
            ];
            // Must fail directly (not retry) if bookends land inside the 32 MiB host-VMM block.
            assert!(
                guard
                    .bookends
                    .iter()
                    .all(|&(addr, _)| addr < target || addr >= target + HOST_BLOCK as u64),
                "bookend landed inside 32 MiB host-VMM block: {:?}",
                guard.bookends
            );
            if guard.bookends != expected {
                continue;
            }
            // The entire 32 MiB host-VMM block (including the 2 MiB boundary) must remain unmapped.
            if !is_unmapped(target, HOST_BLOCK) {
                continue;
            }
            assert!(!is_unmapped(target - page as u64, page));
            assert!(!is_unmapped(target + HOST_BLOCK as u64, page));
            drop(guard);
            if !is_unmapped(target - page as u64, page)
                || !is_unmapped(target + HOST_BLOCK as u64, page)
            {
                continue;
            }
            verified = true;
            break;
        }
        assert!(
            verified,
            "failed to verify 32 MiB MappedHost bookend clearance within retry budget"
        );
    }

    #[test]
    fn bookends_leave_target_window_unmapped_while_blocking_larger_anon_mmap() {
        let _va_lock = VA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let page = crate::os::page_size();
        let window_bytes = 64 << 20;
        let cuinit_like_bytes = 128 << 20;
        // Punch a free hole strictly larger than `cuinit_like_bytes` (192 MiB > 128 MiB) so
        // `ProbeWindow`'s outer strips do NOT by themselves block a 128 MiB overlapping mapping.
        let hole_bytes = 3 * window_bytes;
        let mut verified = false;
        for _ in 0..VA_RETRY_ATTEMPTS {
            let probe = ProbeWindow::new(hole_bytes, 2 << 20);
            let target = probe.hole_start + window_bytes as u64;
            let overlap_start = target - (window_bytes / 2) as u64;

            // Negative control (no bookends): confirm a contiguous 128 MiB non-replacing mapping
            // spanning `[target, target + window_bytes)` fits cleanly in the unguarded 192 MiB hole.
            if !is_unmapped(overlap_start, cuinit_like_bytes) {
                continue;
            }

            let core = empty_core(
                vec![Reservation {
                    address: target,
                    nbytes: window_bytes,
                }],
                Vec::new(),
            );
            let guard = acquire(&[core]);
            if guard.bookends
                != vec![
                    (target - page as u64, page),
                    (target + window_bytes as u64, page),
                ]
            {
                continue;
            }

            // If an unrelated test thread placed a small mapping inside `[target, target + window)`
            // before we checked, retry instead of flaking.
            if !is_unmapped(target, window_bytes) {
                continue;
            }
            // Exterior bookends MUST be mapped while the guard is held.
            assert!(!is_unmapped(target - page as u64, page));
            assert!(!is_unmapped(target + window_bytes as u64, page));

            // Positive control (with bookends): the same 128 MiB contiguous non-replacing mapping
            // spanning `target` is now blocked by the exterior bookends, and a 128 MiB `mmap(NULL)`
            // cannot overlap `[target, target + window_bytes)`.
            assert!(
                !is_unmapped(overlap_start, cuinit_like_bytes),
                "bookends must block contiguous 128 MiB mapping overlapping 64 MiB target window"
            );
            let large = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    cuinit_like_bytes,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                    -1,
                    0,
                )
            };
            assert_ne!(large, libc::MAP_FAILED);
            let large_start = large as u64;
            let large_end = large_start + cuinit_like_bytes as u64;
            assert!(
                large_end <= target || large_start >= target + window_bytes as u64,
                "large anon mmap overlapped bookended target window"
            );
            unsafe {
                libc::munmap(large, cuinit_like_bytes);
            }

            drop(guard);
            // Both exterior bookends are released on Drop; retry if another thread concurrently
            // reused either released page in the meantime.
            if !is_unmapped(target - page as u64, page)
                || !is_unmapped(target + window_bytes as u64, page)
            {
                continue;
            }
            verified = true;
            break;
        }
        assert!(
            verified,
            "failed to verify bookend deflection within retry budget"
        );
    }

    #[test]
    fn preexisting_mapping_at_bookend_is_preserved_across_acquire_and_drop() {
        let _va_lock = VA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let page = crate::os::page_size();
        let mut verified = false;
        for _ in 0..VA_RETRY_ATTEMPTS {
            let probe = ProbeWindow::new(4 * page, page);
            let low_bookend = probe.hole_start;
            let target = low_bookend + page as u64;
            // Pre-map the lower bookend page with a sentinel byte.
            let pre = unsafe {
                libc::mmap(
                    low_bookend as *mut libc::c_void,
                    page,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
            };
            if pre != low_bookend as *mut libc::c_void {
                if pre != libc::MAP_FAILED {
                    unsafe {
                        libc::munmap(pre, page);
                    }
                }
                continue;
            }
            unsafe {
                *(pre as *mut u8) = 0x5a;
            }
            let core = empty_core(
                vec![Reservation {
                    address: target,
                    nbytes: page,
                }],
                Vec::new(),
            );
            let guard = acquire(&[core]);
            // Lower bookend was pre-occupied so it must never be owned by the guard.
            assert!(guard.bookends.iter().all(|&(addr, _)| addr != low_bookend));
            let acquired_upper = guard.bookends == vec![(target + page as u64, page)];
            drop(guard);
            // Pre-existing mapping and its sentinel byte MUST survive `Drop`.
            assert_eq!(unsafe { *(pre as *const u8) }, 0x5a);
            unsafe {
                libc::munmap(pre, page);
            }
            if acquired_upper {
                verified = true;
                break;
            }
        }
        assert!(verified, "failed to stage pre-existing bookend test");
    }
}

#[cfg(all(test, not(target_os = "linux")))]
mod non_linux_tests {
    use super::*;

    #[test]
    fn acquire_is_zero_sized_noop_off_linux() {
        assert_eq!(std::mem::size_of::<VaGuard>(), 0);
        let guard = acquire(&[]);
        drop(guard);
    }
}
