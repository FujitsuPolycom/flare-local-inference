/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::execution::PrefixAllocation;

fn planning_scheduler(active: usize, allocation: PrefixAllocation) -> RequestScheduler {
    let mut scheduler = engine(active, true);
    let mut graphs = super::super::tests::duration_graphs(active);
    let rectangular = graphs.clone();
    for graph in rectangular.iter().filter(|g| g.kind == GraphKind::Speculative) {
        for rows in [1, 2, 4] {
            let packed = graph.batch_capacity * rows;
            if packed >= graph.packed_token_capacity { continue; }
            let mut graph = graph.clone();
            graph.name = format!("{}-p{packed}", graph.name);
            graph.packed_token_capacity = packed;
            graphs.push(graph);
        }
    }
    for graph in &mut graphs {
        graph.estimated_duration_ns = if graph.kind == GraphKind::Speculative {
            100_000 + graph.batch_capacity as u64 * 10_000
                + graph.draft_tokens as u64 * 15_000 + graph.packed_token_capacity as u64 * 2_000
        } else { MS };
        if graph.kind == GraphKind::Speculative {
            graph.confidence_width = if allocation == PrefixAllocation::Gpu { graph.draft_tokens } else { 0 };
            scheduler.capabilities.speculative_allocations.push((graph.batch_capacity,
                graph.draft_tokens, graph.token_capacity, graph.packed_token_capacity, allocation));
        }
    }
    scheduler.measured_graph_durations(&graphs).unwrap();
    for id in 0..active {
        let handle = add(&mut scheduler, id as u32, 64, 256);
        let request = scheduler.request_mut(handle).unwrap();
        request.phase = RequestPhase::Decode;
        request.consumed_tokens = 80;
        request.scheduled_consumed = 80;
        request.generated_tokens = 17;
        for sample in 0..8 {
            let accepted = (id + sample) % 8;
            request.acceptance.observe(17,
                7, accepted, accepted < 7, None);
        }
    }
    scheduler
}

fn greedy_lengths(scheduler: &RequestScheduler, mask: u64, batch: usize, drafts: usize,
    width: usize, packed: usize, preserve: bool, values: &[utility::LaneValue; REQUEST_LANES],
    optimistic: bool) -> [usize; REQUEST_LANES] {
    let ceilings: [_; REQUEST_LANES] = std::array::from_fn(|slot| {
        if mask & (1 << slot) == 0 { 0 }
        else { scheduler.speculative_tokens(scheduler.slots[slot].request.as_ref().unwrap(), width.min(drafts + 1)) }
    });
    let gpu = scheduler.gpu_prefix_allocation(batch, drafts, width, packed);
    if (gpu && preserve) || (!gpu && scheduler.speculative_fixed_width.is_some())
        || ceilings.iter().sum::<usize>() <= packed { return ceilings; }
    let probabilities: [Vec<f64>; REQUEST_LANES] = std::array::from_fn(|slot| {
        let Some(request) = scheduler.slots.get(slot).and_then(|slot| slot.request.as_ref()) else { return Vec::new(); };
        if gpu { scheduler.speculative_curve(request, optimistic) }
        else { request.acceptance.curve(request.generated_tokens, optimistic)
            .into_iter().map(|p| p.powf(scheduler.policy.adaptive_verification_alpha) * values[slot].output_token).collect() }
    });
    let mut lengths = [0; REQUEST_LANES];
    for slot in policy::bits(mask) { lengths[slot] = 1; }
    for _ in 0..packed.saturating_sub(mask.count_ones() as usize) {
        let Some(slot) = policy::bits(mask).filter(|&slot| lengths[slot] < ceilings[slot])
            .max_by(|&a, &b| probabilities[a][lengths[a] - 1].total_cmp(&probabilities[b][lengths[b] - 1])
                .then_with(|| lengths[b].cmp(&lengths[a])).then_with(|| b.cmp(&a))) else { break; };
        lengths[slot] += 1;
    }
    lengths
}

#[test]
fn ranked_prefix_allocation_matches_greedy_frontiers() {
    for active in [1, 3, 8, 32, 64] {
        for allocation in [PrefixAllocation::Host, PrefixAllocation::Gpu] {
            let mut scheduler = planning_scheduler(active, allocation);
            let round = ScheduledStep {
                kind: GraphKind::Speculative, batch_capacity: active.next_power_of_two(),
                draft_tokens: 7, token_capacity: 8, packed_token_capacity: active.next_power_of_two() * 8,
                mixed: None, requires_feedback: false,
                lanes: scheduler.slots.iter().filter_map(|slot| slot.request.as_ref()).map(|request|
                    ScheduledLane { request: request.handle, start_position: request.consumed_tokens, tokens: 8 }).collect(),
            };
            let mut records = vec![CompletionRecord::default(); scheduler.limits.request_capacity()];
            let confidence: Vec<_> = round.lanes.iter().enumerate().map(|(row, lane)| {
                records[lane.request.slot as usize] = CompletionRecord {
                    status: 1, generated_tokens: 18, vector: Some(TokenVector {
                        emitted_count: 1, offered_drafts: 7, verification_width: 8, ..Default::default()
                    }), ..Default::default()
                };
                (0..7).map(|depth| [0.0, 0.25, 0.75, 1.0][(row + depth) % 4]).collect::<Vec<_>>()
            }).collect();
            scheduler.observe_packed_forecasts(&round, &records, &confidence, &[]);
            for seed in 0..4 {
                scheduler.policy.adaptive_verification_alpha = [0.5, 1.0, 2.0, 4.0][seed];
                let mut mask = 0u64;
                let mut values = [utility::LaneValue::default(); REQUEST_LANES];
                for (slot, entry) in scheduler.slots.iter_mut().enumerate() {
                    let Some(request) = entry.request.as_mut() else { continue; };
                    if (slot + seed) % 3 != 1 { mask |= 1 << slot; }
                    request.max_new_tokens = request.generated_tokens + 1 + ((slot + seed) % 8) as u32;
                    request.grammar_constrained = seed == 3 && slot % 11 == 0;
                    if seed == 0 { request.acceptance = Default::default(); }
                    else { request.acceptance.observe(request.generated_tokens,
                        7, slot % 8, slot % 8 < 7, None); }
                    values[slot].output_token = [0.0, 1.0, 1.0, 4.0][(slot + seed) % 4];
                }
                scheduler.limits.max_sequence_tokens = if seed == 3 { 83 } else { 8192 };
                scheduler.forecasts.population = vec![0.9, 0.9, 0.5, 0.5, 0.25, 0.0, 0.0];
                let lanes = mask.count_ones() as usize;
                for width in [1, 2, 4, 8] {
                    for drafts in [width - 1, 7] {
                        for packed in lanes..=lanes * width {
                            scheduler.capabilities.speculative_allocations = vec![
                                (active.next_power_of_two(), drafts, width, packed, allocation)];
                            for (fixed, preserve, optimistic) in [
                                (false, false, false), (false, false, true),
                                (false, true, false), (true, false, false),
                            ] {
                                scheduler.speculative_fixed_width = fixed.then_some(width);
                                let expected = greedy_lengths(&scheduler, mask, active.next_power_of_two(),
                                    drafts, width, packed, preserve, &values, optimistic);
                                let actual = scheduler.prefix_lengths_with_values(mask, active.next_power_of_two(),
                                    drafts, width, packed, preserve, &values, optimistic);
                                assert_eq!(actual, expected,
                                    "active={active} allocation={allocation:?} seed={seed} width={width} drafts={drafts} packed={packed} fixed={fixed} preserve={preserve} optimistic={optimistic}");
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn host_cohort_ranking_matches_greedy_reallocation() {
    for active in [3, 8, 32, 64] {
        let scheduler = planning_scheduler(active, PrefixAllocation::Host);
        let (values, _, _) = scheduler.lane_values(scheduler.window_remaining().unwrap());
        let available: Vec<_> = (0..active).rev().collect();
        for optimistic in [false, true] {
            let ranking = scheduler.host_prefix_ranking(&available, active, 7, 8, &values, optimistic);
            for packed in [active, active * 2, active * 4] {
                let mut lengths = [0; REQUEST_LANES];
                let mut frontier = std::collections::BinaryHeap::new();
                let mut mask = 0;
                for (count, &slot) in available.iter().enumerate() {
                    mask |= 1 << slot;
                    ranking.extend_cohort(slot, &mut lengths, &mut frontier, packed - count - 1);
                    assert_eq!(lengths, greedy_lengths(&scheduler, mask, active.next_power_of_two(),
                        7, 8, packed, false, &values, optimistic));
                }
            }
        }
    }
}

#[test]
fn host_ranking_scratch_reuse_matches_fresh_scratch_across_changing_cohorts() {
    let mut scheduler = planning_scheduler(16, PrefixAllocation::Host);
    let (values, age, _) = scheduler.lane_values(scheduler.window_remaining().unwrap());
    let mut reused = Vec::new();
    scheduler.packed_round_candidates(&mut reused, &values, age, false);
    assert!(!reused.is_empty());
    let initial_high_water = scheduler.rounds_scratch.borrow().host_rankings_allocated();
    assert!(initial_high_water > 0);

    // Cancel half the active slots so the next planning step has a strictly smaller cohort
    // and different acceptance profiles; reused `HostPrefixRanking` entries must not retain
    // stale probabilities, slot ranks, or rank-to-slot entries from removed lanes.
    let cancelled: Vec<_> = scheduler
        .slots
        .iter()
        .enumerate()
        .filter_map(|(slot, entry)| (slot % 2 == 0).then(|| entry.request.as_ref().map(|r| r.handle)))
        .flatten()
        .collect();
    for handle in cancelled {
        scheduler.cancel(handle).unwrap();
    }
    let (values_after, age_after, _) = scheduler.lane_values(scheduler.window_remaining().unwrap());
    let mut with_reuse = Vec::new();
    scheduler.packed_round_candidates(&mut with_reuse, &values_after, age_after, true);
    assert_eq!(
        scheduler.rounds_scratch.borrow().host_rankings_allocated(),
        initial_high_water,
        "host_rankings high-water allocation should be reused in place"
    );

    // Compare against a completely fresh `RoundsScratch`.
    *scheduler.rounds_scratch.borrow_mut() = rounds::RoundsScratch::default();
    let mut fresh = Vec::new();
    scheduler.packed_round_candidates(&mut fresh, &values_after, age_after, true);
    assert_eq!(with_reuse.len(), fresh.len());
    for (a, b) in with_reuse.iter().zip(&fresh) {
        assert_eq!(a.mask, b.mask);
        assert_eq!(a.batch, b.batch);
        assert_eq!(a.capacity, b.capacity);
        assert_eq!(a.packed_token_capacity, b.packed_token_capacity);
        assert_eq!(a.duration_ns, b.duration_ns);
        assert_eq!(a.host_lengths, b.host_lengths);
        assert_eq!(a.rate.score.to_bits(), b.rate.score.to_bits());
    }
}

#[test]
#[ignore = "CPU planning benchmark; run in release mode with --ignored --nocapture --test-threads=1"]
fn benchmark_packed_planning() {
    assert!(!cfg!(debug_assertions), "planning measurements require a release build");
    for active in [8, 16, 32, 64] {
        for allocation in [PrefixAllocation::Host, PrefixAllocation::Gpu] {
            let mut scheduler = planning_scheduler(active, allocation);
            let first = scheduler.plan().unwrap();
            assert!(!first.requires_feedback);
            scheduler.commit(&first, Fence(scheduler.submitted.0 + 1)).unwrap();
            for probe in [false, true] {
                scheduler.refresh.acceptance_credit_ns = if probe { refresh::CREDIT_CAP_NS } else { 0.0 };
                for _ in 0..10 { std::hint::black_box(scheduler.plan()); }
                let samples: Vec<_> = (0..9).map(|_| {
                    let start = std::time::Instant::now();
                    for _ in 0..50 { std::hint::black_box(scheduler.plan()); }
                    start.elapsed().as_nanos() / 50
                }).collect();
                println!("planning requests={active} allocation={allocation:?} queued=1 probe={probe} ns={samples:?}");
            }
        }
    }
}

fn gpu_packed_round(active: usize) -> (RequestScheduler, ScheduledStep) {
    let mut sched = planning_scheduler(active, PrefixAllocation::Gpu);
    sched.forecasts.population = vec![0.8; 7];
    let lanes = sched
        .slots
        .iter()
        .filter_map(|slot| slot.request.as_ref())
        .map(|req| ScheduledLane {
            request: req.handle,
            start_position: req.consumed_tokens,
            tokens: 8,
        })
        .collect();
    let round = ScheduledStep {
        kind: GraphKind::Speculative,
        batch_capacity: active,
        draft_tokens: 7,
        token_capacity: 8,
        packed_token_capacity: 12,
        mixed: None,
        requires_feedback: false,
        lanes,
    };
    (sched, round)
}

fn commit_packed_round(
    scheduler: &mut RequestScheduler,
    accepted: usize,
) -> (ScheduledPlan, Fence, Vec<CompletionRecord>) {
    let plan = scheduler.plan().unwrap();
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&plan, fence).unwrap();
    let records = completion_records(scheduler, &plan, fence, accepted);
    (plan, fence, records)
}

fn confidence_rows(batch: usize, rows: &[&[f32]]) -> Vec<Vec<f32>> {
    let mut conf = vec![vec![0.0f32; 15]; batch];
    for (row, values) in rows.iter().enumerate() {
        conf[row][..values.len()].copy_from_slice(values);
    }
    conf
}

fn speculative_priced_engine(
    active: usize,
    specs: &[(usize, usize, usize, usize, u64)],
) -> RequestScheduler {
    let mut sched = engine(active, true);
    let mut graphs: Vec<_> = super::super::tests::duration_graphs(active)
        .into_iter()
        .filter(|g| g.kind != GraphKind::Speculative)
        .collect();
    graphs.iter_mut().for_each(|g| g.estimated_duration_ns = 100 * MS);
    for &(batch, drafts, width, packed, dur) in specs {
        if batch > active.next_power_of_two() {
            continue;
        }
        graphs.push(crate::execution::GraphDescriptor {
            grammar_delivery: false, output_bindings: vec![], tuned_bindings: vec![],
            confidence_width: drafts, name: format!("spec-b{batch}-d{drafts}-w{width}-p{packed}"),
            kind: GraphKind::Speculative, sampling_mode: crate::execution::SamplingMode::General,
            draft_tokens: drafts, handle: 1, batch_capacity: batch, token_capacity: width,
            packed_token_capacity: packed, prefill_capacity: 0,
            estimated_duration_ns: dur, input_bindings: vec![],
        });
        sched.capabilities.speculative_allocations.push((batch, drafts, width, packed, PrefixAllocation::Gpu));
    }
    sched.measured_graph_durations(&graphs).unwrap();
    sched.forecasts.population = vec![0.85; 7];
    sched
}

fn observe_packed_rounds(
    sched: &mut RequestScheduler,
    round: &ScheduledStep,
    lanes: &[(i64, i64, &[f32; 7])],
    realized: &[(usize, usize, f64)],
    iters: usize,
) {
    let mut records = vec![CompletionRecord::default(); sched.limits.request_capacity()];
    let mut conf = Vec::with_capacity(lanes.len());
    for (lane, &(status, offered, row_conf)) in round.lanes.iter().zip(lanes) {
        records[lane.request.slot as usize] = CompletionRecord {
            status,
            generated_tokens: 18,
            vector: Some(TokenVector {
                emitted_count: 1,
                offered_drafts: offered,
                verification_width: offered + 1,
                ..Default::default()
            }),
            ..Default::default()
        };
        conf.push(row_conf.to_vec());
    }
    for _ in 0..iters {
        sched.observe_packed_forecasts(round, &records, &conf, realized);
    }
}

#[test]
fn economic_cut_sentinel_separates_cuts_from_raw_zero_and_p_contention() {
    // 1. P-contention at B=4 with positive confidence on depths 2..7 preserves tail forecasts
    // and global population.
    let (mut cont, round) = gpu_packed_round(4);
    let high = [0.9f32; 7];
    observe_packed_rounds(&mut cont, &round, &[(1, 2, &high); 4], &[], 8);
    for lane in &round.lanes {
        let curve = cont.speculative_curve(cont.request(lane.request).unwrap(), false);
        assert!(curve[6] > 0.4, "P-contention must preserve tail forecast: {}", curve[6]);
    }
    assert!(cont.forecasts.population[6] > 0.4, "P-contention keeps population: {}", cont.forecasts.population[6]);

    // 2. Natural raw 0.0 / -0.0 at depth >= offered follows the unmodified stock path.
    let (mut raw_zero, rz_round) = gpu_packed_round(4);
    let pos_zero = [0.9, 0.0, 0.9, 0.9, 0.9, 0.9, 0.9];
    let neg_zero = [0.9, -0.0, 0.9, 0.9, 0.9, 0.9, 0.9];
    observe_packed_rounds(
        &mut raw_zero,
        &rz_round,
        &[(1, 1, &pos_zero), (1, 1, &neg_zero), (1, 1, &pos_zero), (1, 1, &neg_zero)],
        &[],
        16,
    );
    assert!(
        raw_zero.forecasts.population[1] < 0.25 && raw_zero.forecasts.population[6] < 0.25,
        "natural 0.0/-0.0 must update population like stock cores: d1={} d6={}",
        raw_zero.forecasts.population[1],
        raw_zero.forecasts.population[6]
    );
    let rz_curve0 = raw_zero.speculative_curve(raw_zero.request(rz_round.lanes[0].request).unwrap(), false);
    assert!(rz_curve0[1] < 0.25 && rz_curve0[6] < 0.25, "natural 0.0/-0.0 shrinks curve: {:?}", rz_curve0);

    // 3. Hybrid lane at saturated B=4: offered=1, d=1..2 P-contention (> 0.0), d=3..6 economic cut
    // (-1.0 latches mixed suffix entry at d=5). Non-unit realized/predicted ratio on offered d=0
    // verifies DepthCalibration runs there while cut depths 3..7 stay untouched.
    let (mut hyb, h_round) = gpu_packed_round(4);
    let acceptance_before = hyb.request(h_round.lanes[0].request).unwrap().acceptance.curve(17, false);
    for d in 3..7 {
        hyb.forecasts.observe_calibration(d, 0.45, 0.50);
    }
    let cal_before: Vec<f64> = (0..7).map(|d| hyb.forecasts.calibration_factor(d)).collect();
    let hyb_cut = [0.9, 0.9, 0.9, -1.0, -1.0, 0.8, -1.0];
    observe_packed_rounds(
        &mut hyb,
        &h_round,
        &[(1, 1, &hyb_cut), (1, 3, &high), (1, 3, &high), (1, 3, &high)],
        &[(0, 0, 0.45), (0, 3, 0.0)],
        16,
    );
    let req0 = hyb.request(h_round.lanes[0].request).unwrap();
    let curve0 = hyb.speculative_curve(req0, false);
    assert!(curve0[0] > 0.40 && curve0[1] > 0.20 && curve0[2] > 0.10, "offered/contended preserved: {:?}", curve0);
    assert!(curve0[3] < 0.05 && curve0[5] < 0.05 && curve0[6] < 0.05, "cut/latched depths shrink: {:?}", curve0);
    assert_eq!(req0.acceptance.curve(17, false), acceptance_before);
    assert!(hyb.forecasts.population[3] > 0.55 && hyb.forecasts.population[6] > 0.40);
    assert!(
        hyb.forecasts.calibration_factor(0) < cal_before[0] - 0.05,
        "positive control: offered depth 0 calibration must shift on 0.45/0.9 ratio: before={} after={}",
        cal_before[0],
        hyb.forecasts.calibration_factor(0)
    );
    assert!(
        (3..7).all(|d| (hyb.forecasts.calibration_factor(d) - cal_before[d]).abs() < 1e-12),
        "cut depths 3..7 must never mutate global DepthCalibration"
    );
    assert_eq!(hyb.forecasts.surplus_deep_entries(), 64);

    // Cancel lane 0 and admit a fresh request in its slot: zero cross-request bleed.
    hyb.cancel(h_round.lanes[0].request).unwrap();
    let fresh_handle = add(&mut hyb, 99, 64, 256);
    let fresh_curve = hyb.speculative_curve(hyb.request(fresh_handle).unwrap(), false);
    assert!(
        fresh_curve[3] > 5.0 * curve0[3] && fresh_curve[6] > 4.0 * curve0[6],
        "fresh request inherits unpolluted population without cut bleed: fresh={:?} cut={:?}",
        fresh_curve,
        curve0
    );
}

#[test]
fn economic_cut_sentinel_ignores_terminal_error_max_tokens_offered_and_invalid_suffixes() {
    // Lane 0: EOS (status=2); Lane 1: error (status=3); Lane 2: max_new_tokens reached;
    // Lane 3: invalid non-sentinel negative/NaN before -1.0; Lane 4: -1.0 at depth 0 < offered=1.
    let (mut sched, round) = gpu_packed_round(5);
    sched.request_mut(round.lanes[2].request).unwrap().max_new_tokens = 18;
    let cut1 = [0.9, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0];
    let bad_mid = [0.9, 0.9, -0.5, f32::NAN, -1.0, -1.0, -1.0];
    let cut0 = [-1.0; 7];
    observe_packed_rounds(
        &mut sched,
        &round,
        &[(2, 1, &cut1), (3, 1, &cut1), (1, 1, &cut1), (1, 1, &bad_mid), (1, 1, &cut0)],
        &[],
        16,
    );
    for (idx, lane) in round.lanes.iter().enumerate() {
        let curve = sched.speculative_curve(sched.request(lane.request).unwrap(), false);
        assert!(curve[3].is_finite() && curve[3] > 0.70 && curve[6].is_finite() && curve[6] > 0.70,
            "lane {idx} must not shrink on terminal/error/invalid suffix: {:?}", curve);
    }
    assert!(sched.forecasts.population[3..7].iter().all(|&p| (p - 0.8).abs() < 1e-6));
    assert_eq!(sched.forecasts.surplus_deep_entries(), 0);
    assert_eq!(sched.forecasts.surplus_depth_one_entries(), 0);

    // Corrupted NaN appearing after a valid -1.0 breaks cleanly without touching population or surplus.
    let (mut corrupt, c_round) = gpu_packed_round(1);
    let corrupt_conf = [0.9, -1.0, f32::NAN, -1.0, -1.0, -1.0, -1.0];
    observe_packed_rounds(&mut corrupt, &c_round, &[(1, 1, &corrupt_conf)], &[], 16);
    let c_curve = corrupt.speculative_curve(corrupt.request(c_round.lanes[0].request).unwrap(), false);
    assert!(c_curve.iter().all(|v| v.is_finite()) && c_curve[1] < 0.25);
    assert!(corrupt.forecasts.population[1..7].iter().all(|&p| (p - 0.8).abs() < 1e-6));
    assert_eq!(corrupt.forecasts.surplus_deep_entries(), 0);
}

#[test]
fn complete_packed_round_with_survival_accepts_active_economic_cut_sentinel() {
    let mut scheduler = joined_round_engine(PrefixAllocation::Gpu);
    let handle = add(&mut scheduler, 1, 64, 128);
    ready(&mut scheduler, &[handle]);
    let slots = scheduler.limits.request_capacity();
    scheduler.forecasts.population = vec![0.8; 7];

    for _ in 0..16 {
        let (plan, fence, mut records) = commit_packed_round(&mut scheduler, 1);
        assert_eq!((plan.kind, plan.draft_tokens), (GraphKind::Speculative, 7));
        records[handle.slot as usize].vector.as_mut().unwrap().offered_drafts = 1;
        let mut surv = vec![vec![-1.0f32; 15]; slots];
        surv[handle.slot as usize][0] = 0.9;
        let confidence = confidence_rows(plan.batch_capacity, &[&[0.9, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]]);
        let generated = scheduler
            .complete_packed_round_with_survival(fence, &records, gpu_time(MS), &confidence, Some(&surv))
            .expect("active packed round with -1.0 at depth >= offered must succeed");
        assert_eq!(generated.len(), 2);
        assert!(generated.iter().all(|tok| !tok.finished));
    }

    let curve = scheduler.speculative_curve(scheduler.request(handle).unwrap(), false);
    assert!(curve[0] > 0.75 && curve[1..7].iter().all(|&v| v < 0.2), "cut curve: {:?}", curve);
    assert!(scheduler.forecasts.population[1..7].iter().all(|&p| (p - 0.8).abs() < 1e-6));
    // Active -1.0 cuts record 0.0 attainable yield into SurplusHistory for depth < realized_limit.
    assert_eq!(scheduler.forecasts.surplus_deep_entries(), 16);
    let surplus = scheduler.forecasts.surplus_table(7).expect("deep surplus table populated");
    assert!(
        surplus.factor(2, 2, 1.0) > 1.05,
        "cut suffix recorded into SurplusHistory must concentrate actual yield at offered depth 0: {}",
        surplus.factor(2, 2, 1.0)
    );
}

#[test]
fn complete_packed_round_with_survival_accepts_terminal_economic_cut_sentinel() {
    let assert_terminal_ignores_cut = |sched: &mut RequestScheduler,
                                       handle: RequestHandle,
                                       status: i64,
                                       with_survival: bool,
                                       expected_generated_tokens: Option<i64>| {
        sched.forecasts.population = vec![0.8; 7];
        let (plan, fence, mut records) = commit_packed_round(sched, 1);
        assert_eq!(plan.draft_tokens, 7);
        if let Some(expected) = expected_generated_tokens {
            assert_eq!(records[handle.slot as usize].generated_tokens, expected);
        }
        records[handle.slot as usize].status = status;
        records[handle.slot as usize].vector.as_mut().unwrap().offered_drafts = 1;
        let surv = with_survival.then(|| {
            let mut rows = vec![vec![-1.0f32; 15]; sched.limits.request_capacity()];
            rows[handle.slot as usize][0] = 0.9;
            rows
        });
        let confidence = confidence_rows(plan.batch_capacity, &[&[0.9, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]]);
        let generated = sched
            .complete_packed_round_with_survival(fence, &records, gpu_time(MS), &confidence, surv.as_deref())
            .expect("terminal packed round with -1.0 at depth >= offered must succeed");
        assert_eq!(generated.len(), 2);
        assert!(generated.last().unwrap().finished);
        assert!(sched.forecasts.population[1..7].iter().all(|&p| (p - 0.8).abs() < 1e-6));
        assert_eq!(sched.forecasts.surplus_deep_entries(), 0);
        assert_eq!(sched.forecasts.surplus_depth_one_entries(), 0);
    };

    // 1. EOS (status == 2) with -1.0 at depth >= offered.
    let mut eos_sched = joined_round_engine(PrefixAllocation::Gpu);
    let eos_handle = add(&mut eos_sched, 1, 64, 32);
    ready(&mut eos_sched, &[eos_handle]);
    assert_terminal_ignores_cut(&mut eos_sched, eos_handle, 2, true, None);

    // 2. max_new_tokens reached (status == 1, generated_tokens == max_new_tokens) on draft_tokens=7.
    let mut max_sched = speculative_priced_engine(2, &[(2, 7, 8, 5, MS)]);
    let max_handle = add(&mut max_sched, 2, 64, 3);
    ready(&mut max_sched, &[max_handle]);
    assert_terminal_ignores_cut(&mut max_sched, max_handle, 1, false, Some(3));

    // 3. Error lane (status == 3, valid TokenVector with emitted_count == 0) with -1.0 at depth 0
    // completes cleanly, retires the lane, and leaves forecasts.population and SurplusHistory unchanged.
    let mut err_sched = joined_round_engine(PrefixAllocation::Gpu);
    let err_handle = add(&mut err_sched, 3, 64, 32);
    ready(&mut err_sched, &[err_handle]);
    err_sched.forecasts.population = vec![0.8; 7];
    let (plan, fence, mut records) = commit_packed_round(&mut err_sched, 0);
    let req = err_sched.request(err_handle).unwrap();
    let rec = &mut records[err_handle.slot as usize];
    rec.status = 3;
    rec.error_code = 7;
    rec.token_id = -1;
    rec.consumed_tokens = req.consumed_tokens as i64;
    rec.generated_tokens = req.generated_tokens as i64;
    let vec = rec.vector.as_mut().unwrap();
    vec.emitted_count = 0;
    vec.offered_drafts = 0;
    vec.accepted_drafts = 0;
    vec.tokens.fill(-1);
    let confidence = confidence_rows(plan.batch_capacity, &[&[-1.0; 7]]);
    let generated = err_sched
        .complete_packed_round_with_survival(fence, &records, gpu_time(MS), &confidence, None)
        .expect("error packed round with -1.0 at depth 0 must succeed");
    assert!(generated.is_empty());
    let err_req = err_sched.request(err_handle).unwrap();
    assert_eq!(err_req.error_code, Some(7));
    assert_eq!(err_req.phase, RequestPhase::Finishing);
    assert!(err_sched.plan().is_none(), "errored lane must not be planned again");
    err_sched.finish(err_handle).expect("errored lane must retire cleanly");
    assert!(err_sched.request(err_handle).is_err());
    assert!(err_sched.forecasts.population.iter().all(|&p| (p - 0.8).abs() < 1e-6));
    assert_eq!(err_sched.forecasts.surplus_deep_entries(), 0);
    assert_eq!(err_sched.forecasts.surplus_depth_one_entries(), 0);
}

#[test]
fn complete_packed_round_with_survival_rejects_invalid_confidence_values() {
    let valid_row = [0.9f32, 0.8, -1.0, -1.0, -1.0, -1.0, -1.0];
    let assert_atomic_reject = |sched: &mut RequestScheduler,
                                handles: &[RequestHandle],
                                fence: Fence,
                                records: &[CompletionRecord],
                                confidence: &[Vec<f32>],
                                msg: &str| {
        let before_gen: Vec<_> = handles
            .iter()
            .map(|&h| sched.request(h).ok().map(|r| r.generated_tokens))
            .collect();
        let before_pop = sched.forecasts.population.clone();
        let before_surplus = (
            sched.forecasts.surplus_deep_entries(),
            sched.forecasts.surplus_depth_one_entries(),
        );
        let err = sched
            .complete_packed_round_with_survival(fence, records, gpu_time(MS), confidence, None)
            .expect_err(msg);
        assert!(err.to_string().contains("invalid speculative round confidence sidecar"));
        assert!(sched.submissions.contains_key(&fence));
        let after_gen: Vec<_> = handles
            .iter()
            .map(|&h| sched.request(h).ok().map(|r| r.generated_tokens))
            .collect();
        assert_eq!(after_gen, before_gen);
        assert_eq!(sched.forecasts.population, before_pop);
        assert_eq!(sched.forecasts.surplus_deep_entries(), before_surplus.0);
        assert_eq!(sched.forecasts.surplus_depth_one_entries(), before_surplus.1);
    };
    let assert_rejects_offered_sentinel = |sched: &mut RequestScheduler,
                                           handles: &[RequestHandle],
                                           bad_row: usize,
                                           bad_handle: RequestHandle,
                                           plan: &ScheduledPlan,
                                           fence: Fence,
                                           records: &mut [CompletionRecord],
                                           label: &str| {
        let base_rows: Vec<&[f32]> = vec![&valid_row; plan.lanes.len()];
        for status in [1i64, 2] {
            records[bad_handle.slot as usize].status = status;
            for pos in [0usize, 1] {
                let mut confidence = confidence_rows(plan.batch_capacity, &base_rows);
                confidence[bad_row][pos] = -1.0;
                assert_atomic_reject(
                    sched, handles, fence, records, &confidence,
                    &format!("{label} -1.0 at offered depth {pos} (status={status}) must be rejected"),
                );
            }
        }
        records[bad_handle.slot as usize].status = 1;
    };

    let mut scheduler = joined_round_engine(PrefixAllocation::Gpu);
    let handle = add(&mut scheduler, 1, 64, 32);
    ready(&mut scheduler, &[handle]);
    scheduler.forecasts.population = vec![0.8; 7];

    let (plan, fence, mut records) = commit_packed_round(&mut scheduler, 0);
    records[handle.slot as usize].vector.as_mut().unwrap().offered_drafts = 2;

    // 1. Invalid non-sentinel values anywhere in draft_tokens are rejected atomically.
    for invalid in [-0.000001f32, -0.5, -2.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.000001] {
        for pos in [0, 1, plan.draft_tokens - 1] {
            let mut confidence = confidence_rows(plan.batch_capacity, &[&valid_row]);
            confidence[0][pos] = invalid;
            assert_atomic_reject(
                &mut scheduler, &[handle], fence, &records, &confidence,
                &format!("invalid confidence {invalid:?} at pos {pos} must be rejected"),
            );
        }
    }

    // 2. Exact -1.0 at depth < offered_drafts is rejected atomically on active and terminal lanes.
    assert_rejects_offered_sentinel(&mut scheduler, &[handle], 0, handle, &plan, fence, &mut records, "live");

    // 3. Valid -1.0 only at depth >= offered_drafts completes cleanly afterward.
    let valid_confidence = confidence_rows(plan.batch_capacity, &[&valid_row]);
    let generated = scheduler
        .complete_packed_round_with_survival(fence, &records, gpu_time(MS), &valid_confidence, None)
        .expect("valid -1.0 economic-cut sidecar should complete after prior rejections");
    assert_eq!(generated.len(), 1);

    // 4. Cancelled-in-flight retiring lane still rejects -1.0 at depth < offered_drafts atomically.
    let (cancel_plan, cancel_fence, mut cancel_records) = commit_packed_round(&mut scheduler, 0);
    cancel_records[handle.slot as usize].vector.as_mut().unwrap().offered_drafts = 2;
    scheduler.cancel(handle).unwrap();
    assert!(scheduler.request(handle).is_err(), "cancelled lane must be retiring");
    assert_rejects_offered_sentinel(
        &mut scheduler, &[handle], 0, handle, &cancel_plan, cancel_fence, &mut cancel_records, "cancelled-in-flight",
    );
    let drain_conf = confidence_rows(cancel_plan.batch_capacity, &[&valid_row]);
    let drained = scheduler
        .complete_packed_round_with_survival(cancel_fence, &cancel_records, gpu_time(MS), &drain_conf, None)
        .expect("cancelled-in-flight lane with valid -1.0 at depth >= offered must drain cleanly");
    assert!(drained.is_empty());
    assert!(!scheduler.submissions.contains_key(&cancel_fence));

    // 5. Multi-lane row != slot (slots 0..=1 cancelled so active lanes sit at row 0 -> slot 2,
    // row 1 -> slot 3): valid row 0 and invalid row 1 reject atomically across all lanes.
    let mut multi = speculative_priced_engine(4, &[(4, 7, 8, 16, MS)]);
    let retired0 = add(&mut multi, 10, 64, 32);
    let retired1 = add(&mut multi, 11, 64, 32);
    let lane0 = add(&mut multi, 12, 64, 32);
    let lane1 = add(&mut multi, 13, 64, 32);
    ready(&mut multi, &[retired0, retired1, lane0, lane1]);
    multi.cancel(retired0).unwrap();
    multi.cancel(retired1).unwrap();
    let (multi_plan, multi_fence, mut multi_records) = commit_packed_round(&mut multi, 0);
    assert_eq!(multi_plan.lanes.len(), 2);
    assert_eq!(multi_plan.lanes[0].request, lane0);
    assert_eq!(multi_plan.lanes[1].request, lane1);
    assert_eq!((lane0.slot, lane1.slot), (2, 3));
    for h in [lane0, lane1] {
        multi_records[h.slot as usize].vector.as_mut().unwrap().offered_drafts = 2;
    }
    assert_rejects_offered_sentinel(
        &mut multi, &[lane0, lane1], 1, lane1, &multi_plan, multi_fence, &mut multi_records, "multi-lane row!=slot",
    );
    let multi_valid = confidence_rows(multi_plan.batch_capacity, &[&valid_row, &valid_row]);
    let multi_out = multi
        .complete_packed_round_with_survival(multi_fence, &multi_records, gpu_time(MS), &multi_valid, None)
        .expect("multi-lane row!=slot valid -1.0 sidecar must complete after atomic rejections");
    assert_eq!(multi_out.len(), 2);
    assert!(!multi.submissions.contains_key(&multi_fence));
}

#[test]
fn complete_packed_round_with_survival_multi_lane_zero_offer_and_plan_pricing() {
    let pricing_specs = [
        (1, 0, 1, 1, MS),
        (1, 7, 8, 8, 3 * MS),
        (4, 0, 1, 4, MS),
        (4, 7, 8, 8, 1_500_000),
        (4, 7, 8, 16, 2_800_000),
    ];

    // 1. Single-lane offered_drafts == 0 (all 7 drafts cut via -1.0): completes cleanly,
    // keeps global population untouched, and shifts subsequent plan() from wide p8 to narrow p1.
    let mut zero_sched = speculative_priced_engine(1, &pricing_specs);
    let zh = add(&mut zero_sched, 1, 64, 128);
    ready(&mut zero_sched, &[zh]);
    let initial = zero_sched.plan().unwrap();
    assert_eq!((initial.draft_tokens, initial.packed_token_capacity), (7, 8));
    for _ in 0..16 {
        let plan = zero_sched.plan().unwrap();
        if plan.draft_tokens == 0 {
            break;
        }
        let fence = Fence(zero_sched.submitted.0 + 1);
        zero_sched.commit(&plan, fence).unwrap();
        let mut records = completion_records(&zero_sched, &plan, fence, 0);
        records[zh.slot as usize].vector.as_mut().unwrap().offered_drafts = 0;
        let confidence = confidence_rows(plan.batch_capacity, &[&[-1.0; 7]]);
        let out = zero_sched
            .complete_packed_round_with_survival(fence, &records, gpu_time(3 * MS), &confidence, None)
            .expect("offered_drafts == 0 with all -1.0 must succeed");
        assert_eq!(out.len(), 1);
    }
    let next_zero = zero_sched.plan().unwrap();
    assert_eq!(
        next_zero.packed_token_capacity, 1,
        "after offered_drafts == 0 cuts, plan() must price down to narrow width-1 graph: {:?}",
        next_zero
    );
    assert!(zero_sched.forecasts.population.iter().all(|&p| (p - 0.85).abs() < 1e-6));

    // 2. Multi-lane mixed cohort (B=4): active -1.0 cut lanes + P-contention lane + EOS -1.0 lane.
    // Subsequent plan() selects a strictly smaller packed capacity than an uncut control cohort.
    let run_cohort = |apply_cuts: bool| -> (RequestScheduler, [RequestHandle; 4], ScheduledPlan) {
        let mut sched = speculative_priced_engine(4, &pricing_specs);
        let handles = [
            add(&mut sched, 1, 64, 128),
            add(&mut sched, 2, 64, 128),
            add(&mut sched, 3, 64, 128),
            add(&mut sched, 4, 64, 128),
        ];
        ready(&mut sched, &handles);
        for round_idx in 0..12 {
            let plan = sched.plan().unwrap();
            assert_eq!(plan.kind, GraphKind::Speculative);
            if plan.draft_tokens == 0 {
                return (sched, handles, plan);
            }
            let fence = Fence(sched.submitted.0 + 1);
            sched.commit(&plan, fence).unwrap();
            let mut records = completion_records(&sched, &plan, fence, 0);
            let mut rows_conf: Vec<&[f32]> = Vec::with_capacity(plan.lanes.len());
            for lane in &plan.lanes {
                let (offered, status, conf): (usize, i64, &[f32]) = if lane.request == handles[0] {
                    if apply_cuts { (1, 1, &[0.9, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]) } else { (3, 1, &[0.9; 7]) }
                } else if lane.request == handles[1] {
                    if apply_cuts { (0, 1, &[-1.0; 7]) } else { (3, 1, &[0.9; 7]) }
                } else if lane.request == handles[2] {
                    (2, 1, &[0.9; 7])
                } else {
                    // Lane 3 hits EOS on round 0 with -1.0 at depth >= offered.
                    (1, 2, &[0.9, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0])
                };
                let req = sched.request(lane.request).unwrap();
                let emitted = offered + 1;
                let rec = &mut records[lane.request.slot as usize];
                rec.status = status;
                rec.consumed_tokens = (req.consumed_tokens + emitted as u64) as i64;
                rec.generated_tokens = (req.generated_tokens + emitted as u32) as i64;
                let vec = rec.vector.as_mut().unwrap();
                vec.emitted_count = emitted as i64;
                vec.offered_drafts = offered as i64;
                vec.accepted_drafts = offered as i64;
                vec.tokens.fill(-1);
                vec.tokens[..emitted].fill(99);
                rows_conf.push(conf);
            }
            let confidence = confidence_rows(plan.batch_capacity, &rows_conf);
            let dur = if plan.packed_token_capacity >= 16 { 2_800_000 } else { 1_500_000 };
            let out = sched
                .complete_packed_round_with_survival(fence, &records, gpu_time(dur), &confidence, None)
                .expect("multi-lane mixed packed round must succeed");
            if round_idx == 0 {
                assert!(out.iter().any(|t| t.request == handles[3] && t.finished), "EOS lane must retire");
            }
        }
        let next = sched.plan().unwrap();
        (sched, handles, next)
    };

    let (cut_sched, cut_handles, cut_next) = run_cohort(true);
    let (_ctrl_sched, _ctrl_handles, ctrl_next) = run_cohort(false);
    assert_eq!(cut_next.lanes.len(), 3);
    assert!(
        cut_next.packed_token_capacity < ctrl_next.packed_token_capacity,
        "cut cohort must plan strictly smaller packed capacity than uncut control: cut={} ctrl={}",
        cut_next.packed_token_capacity,
        ctrl_next.packed_token_capacity
    );
    let p_cont_curve = cut_sched.speculative_curve(cut_sched.request(cut_handles[2]).unwrap(), false);
    assert!(p_cont_curve[6] > 0.45, "P-contention lane keeps high tail forecast: {:?}", p_cont_curve);
    assert!(cut_sched.forecasts.population[1..7].iter().all(|&p| p > 0.55));
}
