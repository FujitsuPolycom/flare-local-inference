/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use super::{policy::Candidate, utility::ValueRate};
use crate::execution::{ExecutionTiming, SamplingMode, TokenVector};

const MS: u64 = 1_000_000;

#[path = "planning_tests.rs"]
mod planning_tests;

#[test]
fn padding_pruning_keeps_three_requests_on_batch_four_and_two_requests_on_batch_two() {
    let mut s = engine(8, false);
    let handles = (0..3).map(|id| add(&mut s, id, 64, 4096)).collect::<Vec<_>>();
    for handle in handles {
        let request = s.request_mut(handle).unwrap();
        request.phase = RequestPhase::Decode;
        request.consumed_tokens = 64;
        request.scheduled_consumed = 64;
        request.generated_tokens = 1;
    }
    let (values, age, _) = s.lane_values(s.window_remaining().unwrap());
    let mut candidates = Vec::new();
    s.candidates(&mut candidates, &values, age);
    assert!(candidates.iter().any(|c| c.kind == GraphKind::Decode && c.batch == 8 && c.mask.count_ones() == 3));
    let count = s.prune_padding(&mut candidates);
    candidates.truncate(count);
    assert!(candidates.iter().any(|c| c.kind == GraphKind::Decode && c.batch == 4 && c.mask.count_ones() == 3));
    assert!(candidates.iter().any(|c| c.kind == GraphKind::Decode && c.batch == 2 && c.mask.count_ones() == 2));
    assert!(!candidates.iter().any(|c| c.kind == GraphKind::Decode && c.batch == 8));
}

#[test]
fn faster_padded_estimates_do_not_displace_equivalent_unpadded_work() {
    let mut s = engine(8, false);
    let h = add(&mut s, 1, 64, 128);
    ready(&mut s, &[h]);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 10 * MS);
    for batch in [2, 4, 8] {
        set_cost(&mut s, GraphKind::Decode, batch, 1, MS);
    }
    let plan = s.plan().unwrap();
    assert_eq!((plan.kind, plan.batch_capacity, plan.lanes.len()), (GraphKind::Decode, 1, 1));
}

#[test]
fn equal_counts_from_different_cohorts_and_different_logical_prefixes_are_not_pruned() {
    let mut s = engine(4, true);
    let handles = (0..2).map(|id| add(&mut s, id, 64, 128)).collect::<Vec<_>>();
    ready(&mut s, &handles);
    let candidate = Candidate { host_lengths: None, draft_tokens: 0, kind: GraphKind::Speculative, mask: 1 << handles[0].slot,
        batch: 1, capacity: 1, packed_token_capacity: 1, prefill_capacity: 0, prefill_slot: None,
        work: 0, duration_ns: MS, rate: ValueRate::new(MS, 1.0, 0.0), feedback: true,
        };
    assert!(!s.dominates_padding(candidate, Candidate { batch: 4, capacity: 4, draft_tokens: 3, packed_token_capacity: 16, ..candidate }));
    assert!(!s.dominates_padding(candidate, Candidate { batch: 4, packed_token_capacity: 4, mask: 1 << handles[1].slot, ..candidate }));
}

#[test]
fn prefill_keeps_candidate_without_resized_duration() {
    let mut s = engine(1, false);
    s.prefill_graphs(&[128, 256, 512]).unwrap();
    let mut graphs = super::tests::duration_graphs(1);
    graphs.retain(|graph| graph.kind != GraphKind::Prefill || graph.token_capacity != 256);
    s.measured_graph_durations(&graphs).unwrap();
    let handle = add(&mut s, 1, 200, 1);
    s.request_mut(handle).unwrap().phase = RequestPhase::Prefill;
    let (values, age_price, scale) = s.lane_values(s.window_remaining().unwrap());
    let mut candidates = Vec::new();
    s.candidates(&mut candidates, &values, age_price);
    let mut candidate = *candidates.iter()
        .find(|c| c.kind == GraphKind::Prefill && c.capacity == 128)
        .unwrap();
    // The retained estimate stopped at a cut that the quoted selection omits.
    candidate.work = 100;
    assert_eq!(s.costs.duration(GraphKind::Prefill, 1, 256), None);
    let plan = s.available_plan(candidate, &values, age_price, scale, PlanOrigin::Ordinary)
        .unwrap();
    assert_eq!((plan.token_capacity, plan.lanes[0].tokens), (128, 128));
    assert_eq!(plan.estimated_duration_ns(), candidate.duration_ns);
    assert_eq!(plan.selected_cost.retained_ns, candidate.duration_ns);
    assert_eq!(plan.selection_value_rate(), candidate.rate.score);
    assert_eq!(plan.origin, PlanOrigin::Ordinary);
}

fn engine(active: usize, speculative: bool) -> RequestScheduler {
    engine_with_geometry(active, speculative, 64, None)
}

fn engine_with_geometry(
    active: usize, speculative: bool, page_tokens: usize, state_rows_per_request: Option<usize>,
) -> RequestScheduler {
    let mut s = RequestScheduler::new(
        [7; 32],
        SchedulerLimits {
            max_active: active,
            request_slots: active.next_power_of_two(),
            max_sequence_tokens: 8192,
            prefill_chunk_size: 512,
            pages: 1024,
            snapshots: 256,
        },
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 1024,
            page_tokens,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request,
        },
    )
    .unwrap();
    let mut graphs = super::tests::duration_graphs(active);
    for g in &mut graphs {
        g.estimated_duration_ns = match g.kind {
            GraphKind::Prefill => (g.token_capacity as u64 / 64 + 1) * MS,
            GraphKind::Decode => MS + (g.batch_capacity as u64 - 1) * MS / 4,
            GraphKind::Speculative => {
                MS + (g.batch_capacity as u64 - 1) * MS / 4 + (g.token_capacity as u64 - 1) * MS / 2
            }
            _ => MS / 10,
        };
    }
    s.measured_graph_durations(&graphs).unwrap();
    if speculative {
        s.enable_speculation(&[1, 2, 4, 8]).unwrap();
    }
    s
}

fn add(s: &mut RequestScheduler, id: u32, prompt: usize, output: u32) -> RequestHandle {
    s.admit(RequestSpec {
        prompt: vec![id; prompt],
        message_boundaries: vec![],
        conditioning: vec![],
        max_new_tokens: output,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: false,
    })
    .unwrap()
}

fn complete(
    s: &mut RequestScheduler,
    plan: &ScheduledPlan,
    fence: Fence,
    accepted: usize,
    publish: bool,
) {
    complete_timed(s, plan, fence, accepted, publish, Default::default());
}

fn completion_records(
    s: &RequestScheduler,
    plan: &ScheduledPlan,
    fence: Fence,
    accepted: usize,
) -> Vec<CompletionRecord> {
    let mut records = vec![CompletionRecord::default(); s.limits.request_capacity()];
    for (row, lane) in plan.lanes.iter().enumerate() {
        let kind = plan.lane_kind(row);
        let Ok(r) = s.request(lane.request) else {
            continue;
        };
        let count = match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                usize::from(r.consumed_tokens + lane.tokens as u64 == r.prompt_tokens as u64)
            }
            GraphKind::Resume | GraphKind::Decode => 1,
            GraphKind::Speculative => lane.tokens.min(accepted + 1),
            _ => 0,
        };
        let consumed = if kind == GraphKind::Speculative {
            r.consumed_tokens + count as u64
        } else {
            lane.start_position + lane.tokens as u64
        };
        let generated = r.generated_tokens + count as u32;
        let mut record = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: fence.0 as i64,
            consumed_tokens: consumed as i64,
            generated_tokens: generated as i64,
            token_id: if count == 0 { -1 } else { 99 },
            status: if count > 0 && generated == r.max_new_tokens {
                2
            } else {
                1
            },
            ..Default::default()
        };
        if kind == GraphKind::Speculative {
            let mut tokens = vec![-1; 16];
            tokens[..count].fill(99);
            record.vector = Some(TokenVector {
                emitted_count: count as i64,
                offered_drafts: (plan.token_capacity - 1) as i64,
                accepted_drafts: (count - 1) as i64,
                verification_width: plan.token_capacity as i64,
                draft_cache_consumed: -1,
                tokens,
                ..Default::default()
            });
        }
        records[lane.request.slot as usize] = record;
    }
    records
}

fn complete_timed(
    s: &mut RequestScheduler,
    plan: &ScheduledPlan,
    fence: Fence,
    accepted: usize,
    publish: bool,
    timing: ExecutionTiming,
) {
    let records = completion_records(s, plan, fence, accepted);
    let output = s.complete(fence, &records, timing).unwrap();
    if publish {
        for token in output {
            s.published_output(token.request, fence).unwrap();
        }
    }
    let finished: Vec<_> = s
        .slots
        .iter()
        .filter_map(|slot| slot.request.as_ref())
        .filter(|r| r.phase == RequestPhase::Finishing && r.pending == 0)
        .map(|r| r.handle)
        .collect();
    for h in finished {
        s.finish(h).unwrap();
    }
}

fn step(s: &mut RequestScheduler, accepted: usize) -> ScheduledPlan {
    let plan = s.plan().expect("runnable trace must make progress");
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    s.advance_to(s.now_ns + plan.estimated_duration_ns())
        .unwrap();
    complete_timed(
        s,
        &plan,
        fence,
        accepted,
        true,
        gpu_time(plan.estimated_duration_ns()),
    );
    plan
}

fn ready(s: &mut RequestScheduler, handles: &[RequestHandle]) {
    for _ in 0..200 {
        if handles
            .iter()
            .all(|h| s.request(*h).unwrap().phase == RequestPhase::Decode)
        {
            return;
        }
        step(s, 0);
    }
    panic!("requests did not reach decode");
}

#[test]
fn a_speculative_burst_counts_one_published_delivery() {
    let mut s = engine(1, true);
    s.fixed_speculative_width(Some(8)).unwrap();
    let h = add(&mut s, 1, 65, 64);
    ready(&mut s, &[h]);
    let deliveries = s.request(h).unwrap().accounting.published_deliveries;
    let output = s.request(h).unwrap().generated_tokens;
    step(&mut s, 7);
    let request = s.request(h).unwrap();
    assert_eq!(request.generated_tokens, output + 8);
    assert_eq!(request.accounting.published_deliveries, deliveries + 1);
    assert_eq!(request.accounting.last_output_fence, Some(s.completed));
}

#[test]
fn publication_requires_a_matching_output_completion() {
    let mut s = engine(1, true);
    let h = add(&mut s, 1, 65, 64);
    assert!(s.published_output(h, Fence(0)).is_err());
    step(&mut s, 0);
    assert!(s.published_output(h, s.completed).is_err());
    ready(&mut s, &[h]);
    let earlier = s.request(h).unwrap().accounting.last_output_fence.unwrap();
    step(&mut s, 1);
    let before = *s.request(h).unwrap().accounting();
    assert!(s.published_output(h, earlier).is_err());
    assert!(s.published_output(h, Fence(s.submitted.0 + 1)).is_err());
    assert_eq!(
        s.request(h).unwrap().accounting.last_output_ns,
        before.last_output_ns
    );
    assert_eq!(
        s.request(h).unwrap().accounting.published_deliveries,
        before.published_deliveries
    );
}

#[test]
fn large_cohort_search_covers_high_slots_without_growing_scratch() {
    let mut s = engine(64, true);
    let handles: Vec<_> = (1..=64).map(|id| add(&mut s, id, 1, 64)).collect();
    for h in &handles {
        let r = s.request_mut(*h).unwrap();
        r.phase = RequestPhase::Decode;
        r.consumed_tokens = 1;
        r.scheduled_consumed = 1;
        r.generated_tokens = 1;
    }
    s.advance_to(100 * MS).unwrap();
    for h in &handles[..63] {
        s.request_mut(*h).unwrap().accounting.last_output_ns = Some(s.now_ns);
    }
    let capacity = s.candidates.borrow().capacity();
    let plan = s.plan().unwrap();
    assert!(plan.lanes.iter().any(|l| l.request == handles[63]));
    assert!(plan.selection_value_rate().is_finite());
    assert_eq!(s.candidates.borrow().capacity(), capacity);
    assert!(plan.lanes.iter().all(|l| l.tokens <= plan.token_capacity));
}

#[test]
fn prefix_restore_earns_no_credit_for_reused_prompt_tokens() {
    let mut s = engine(1, false);
    let seed = add(&mut s, 1, 65, 1);
    while s.request(seed).is_ok() {
        step(&mut s, 0);
    }
    let h = add(&mut s, 1, 65, 32);
    assert_eq!(s.request(h).unwrap().reused_prompt_tokens(), 65);
    assert_eq!(s.request(h).unwrap().accounting.committed_prefill_tokens, 0);
    let restore = step(&mut s, 0);
    assert_eq!(restore.kind, GraphKind::Restore);
    assert_eq!(s.request(h).unwrap().accounting.committed_output_tokens, 0);
    let resume = step(&mut s, 0);
    assert_eq!(resume.kind, GraphKind::Resume);
    let r = s.request(h).unwrap();
    assert_eq!(r.accounting.committed_output_tokens, 1);
}

#[test]
fn host_delays_do_not_change_speculative_graph_selection() {
    for queued in [false, true] {
        for stale in [false, true] {
            let mut s = engine(1, true);
            s.configure_policy(PolicyConfig::throughput()).unwrap();
            let handle = add(&mut s, 1, 64, 4096);
            ready(&mut s, &[handle]);
            if stale {
                s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
            }
            let plan = s.plan().unwrap();
            let key = cost::Key::from_step(&plan);
            let gpu_ns = plan.estimated_duration_ns();
            let mut timing = gpu_time(gpu_ns);
            timing.wall_ns = 100 * gpu_ns;
            timing.queued = queued;
            s.observe_execution(&plan, timing);
            assert_eq!(s.estimated_duration_ns(&plan), Some(gpu_ns));
            assert_eq!(cost::Key::from_step(&s.plan().unwrap()), key);
        }
    }
}

#[test]
fn a_plan_keeps_its_duration_when_the_graph_estimate_changes() {
    let mut s = engine(1, false);
    add(&mut s, 1, 1, 32);
    let plan = s.plan().unwrap();
    let estimate = plan.estimated_duration_ns();
    let selected = plan.selected_cost;
    s.advance_to(1).unwrap();
    s.observe_execution(
        &plan,
        ExecutionTiming {
            gpu_ns: [
                Some(80 * MS),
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
            ..Default::default()
        },
    );
    assert_ne!(s.estimated_duration_ns(&plan), Some(estimate));
    assert_eq!(plan.estimated_duration_ns(), estimate);
    s.commit(&plan, Fence(1)).unwrap();
    let timing = s.submitted_timing(Fence(1)).unwrap();
    assert_eq!(timing.retained_ns, selected.retained_ns);
    assert_eq!(timing.observed_at_ns, selected.observed_at_ns);
    assert_eq!(timing.freshness, selected.freshness);
    assert_eq!(timing.selected_at_ns, 0);
    assert_eq!(timing.commit_ns, 1);
    assert_ne!(timing.retained_ns, s.estimated_duration_ns(&plan).unwrap());
    assert_eq!(s.window_remaining(), Some(estimate));
}

#[test]
fn atomic_prefill_respects_spans_without_a_duration_cap() {
    let mut s = engine(1, false);
    let h = add(&mut s, 1, 256, 32);
    s.set_prefill_spans(h, &[0..256]).unwrap();
    step(&mut s, 0);
    let plan = s.plan().unwrap();
    assert_eq!(
        (plan.kind, plan.token_capacity, plan.lanes[0].tokens),
        (GraphKind::Prefill, 256, 256)
    );
    step(&mut s, 0);
    assert_eq!(s.request(h).unwrap().consumed_tokens, 256);
}

#[test]
fn short_prefill_does_not_explore_padding_after_the_smallest_shape_is_measured() {
    let mut s = cold_engine(1, false);
    s.prefill_graphs(&[64, 128, 512]).unwrap();
    let h = add(&mut s, 1, 130, 32);
    s.request_mut(h).unwrap().message_boundaries = vec![17];
    assert_eq!(measured_step(&mut s, MS / 10, 0).kind, GraphKind::Init);
    let first = measured_step(&mut s, MS, 0);
    assert_eq!((first.token_capacity, first.lanes[0].tokens), (64, 17));
    assert_eq!(measured_step(&mut s, MS / 10, 0).kind, GraphKind::Snapshot);
    let second = measured_step(&mut s, 2 * MS, 0);
    assert_eq!((second.token_capacity, second.lanes[0].tokens), (128, 113));
    s.cancel(h).unwrap();
    let h = add(&mut s, 2, 48, 32);
    assert_eq!(measured_step(&mut s, MS / 10, 0).kind, GraphKind::Init);
    let tail = s.plan().unwrap();
    assert_eq!((tail.token_capacity, tail.lanes[0].tokens), (64, 48));
    s.cancel(h).unwrap();
}

#[test]
fn indeterminate_and_equal_costs_naturally_choose_full_useful_prefill() {
    for known in [false, true] {
        let mut s = cold_engine(1, false);
        if known {
            let mut graphs = super::tests::duration_graphs(1);
            for graph in &mut graphs {
                graph.estimated_duration_ns = MS;
            }
            s.measured_graph_durations(&graphs).unwrap();
        }
        let h = add(&mut s, 1, 4096, 64);
        measured_step(&mut s, MS / 10, 0);
        let plan = measured_step(&mut s, 5 * MS, 0);
        assert_eq!(plan.kind, GraphKind::Prefill);
        assert_eq!((plan.token_capacity, plan.lanes[0].tokens), (512, 512));
        let credit = s.request(h).unwrap().accounting();
        assert_eq!(credit.committed_prefill_tokens, 512);
        assert_eq!(credit.committed_output_tokens, 0);
    }
}

#[test]
fn indeterminate_and_equal_costs_naturally_choose_full_useful_speculation() {
    for known in [false, true] {
        for (limit, width) in [(64, 8), (3, 2)] {
            let mut s = cold_engine(1, true);
            if known {
                let mut graphs = super::tests::duration_graphs(1);
                for graph in &mut graphs {
                    graph.estimated_duration_ns = MS;
                }
                s.measured_graph_durations(&graphs).unwrap();
            }
            add(&mut s, 1, 1, limit);
            for kind in [GraphKind::Init, GraphKind::Prefill, GraphKind::Snapshot] {
                assert_eq!(measured_step(&mut s, MS / 10, 0).kind, kind);
            }
            let plan = s.plan().unwrap();
            assert_eq!(plan.kind, GraphKind::Speculative);
            assert_eq!((plan.token_capacity, plan.lanes[0].tokens), (width, width));
        }
    }
}

#[test]
fn indeterminate_execution_occupies_the_submission_window_until_completion() {
    let mut s = cold_engine(2, false);
    add(&mut s, 1, 1, 64);
    let plan = s.plan().unwrap();
    assert_eq!(plan.estimated_duration_ns(), 0);
    assert!(plan.requires_feedback);
    s.commit(&plan, Fence(1)).unwrap();
    add(&mut s, 2, 1, 64);
    assert!(!s.submission_window_available(0));
    assert!(!s.submission_window_available(MS));
    assert!(s.plan().is_none());
    s.advance_to(MS).unwrap();
    complete(&mut s, &plan, Fence(1), 0, true);
    s.observe_execution(
        &plan,
        ExecutionTiming {
            gpu_ns: [
                Some(MS),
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
            ..Default::default()
        },
    );
    assert_eq!(s.estimated_duration_ns(&plan), Some(MS));
    assert!(s.plan().is_some());
}

#[test]
fn stale_graph_cost_retains_its_last_valid_observation_and_resets_the_median() {
    let mut s = cold_engine(1, false);
    add(&mut s, 1, 1, 64);
    let plan = s.plan().unwrap();
    let ttl = s.policy.estimate_ttl_ns;
    s.advance_to(10 * MS).unwrap();
    s.observe_execution(
        &plan,
        ExecutionTiming {
            gpu_ns: [
                Some(MS),
                Some(2 * MS),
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
            ..Default::default()
        },
    );
    assert_eq!(s.estimated_duration_ns(&plan), Some(2 * MS));
    s.advance_to(10 * MS + ttl - 1).unwrap();
    assert_eq!(s.estimated_duration_ns(&plan), Some(2 * MS));
    s.observe_execution(
        &plan,
        ExecutionTiming {
            gpu_ns: [
                Some(0),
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
            ..Default::default()
        },
    );
    s.advance_to(10 * MS + ttl).unwrap();
    assert_eq!(s.estimated_duration_ns(&plan), Some(2 * MS));
    assert!(!s.costs.is_fresh(cost::Key::from_step(&plan)));
    s.observe_execution(
        &plan,
        ExecutionTiming {
            wall_ns: MS,
            ..Default::default()
        },
    );
    assert_eq!(s.estimated_duration_ns(&plan), Some(2 * MS));
    s.observe_execution(
        &plan,
        ExecutionTiming {
            gpu_ns: [
                Some(8 * MS),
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
            ..Default::default()
        },
    );
    assert_eq!(s.estimated_duration_ns(&plan), Some(8 * MS));
    s.observe_execution(
        &plan,
        ExecutionTiming {
            gpu_ns: [
                Some(16 * MS),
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
            ..Default::default()
        },
    );
    assert_eq!(s.estimated_duration_ns(&plan), Some(12 * MS));
}

#[test]
fn funded_stale_graph_recheck_recovers_a_poisoned_observation() {
    let mut s = engine(1, true);
    let h = add(&mut s, 1, 1, 64);
    ready(&mut s, &[h]);
    let mut graphs = super::tests::duration_graphs(1);
    for graph in &mut graphs {
        graph.estimated_duration_ns = if graph.token_capacity == 8 {
            2 * MS
        } else {
            4 * MS
        };
    }
    s.costs = super::tests::measured_costs(&graphs);
    let plan = s.plan().unwrap();
    assert_eq!(plan.token_capacity, 8);
    s.observe_execution(
        &plan,
        ExecutionTiming {
            gpu_ns: [
                Some(1_000 * MS),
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
            ..Default::default()
        },
    );
    assert_eq!(s.estimated_duration_ns(&plan), Some(501_000_000));
    assert_ne!(s.plan().unwrap().token_capacity, 8);
    let ttl = s.policy.estimate_ttl_ns;
    s.advance_to(ttl / 2).unwrap();
    for width in [1, 2, 4] {
        let mut other = (*plan).clone();
        other.token_capacity = width;
        other.draft_tokens = width - 1;
        other.packed_token_capacity = other.batch_capacity * width;
        s.observe_execution(
            &other,
            ExecutionTiming {
                gpu_ns: [
                    Some(4 * MS),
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
                ..Default::default()
            },
        );
    }
    s.advance_to(ttl).unwrap();
    assert_ne!(s.plan().unwrap().token_capacity, 8);
    s.refresh.credit_ns = refresh::CREDIT_CAP_NS;
    let retry = measured_step(&mut s, 2 * MS, 7);
    assert_eq!(
        (retry.token_capacity, retry.estimated_duration_ns()),
        (8, 501_000_000)
    );
    assert!(matches!(retry.origin, PlanOrigin::RefreshStart(_)));
    assert_eq!(s.estimated_duration_ns(&retry), Some(2 * MS));
}

#[test]
fn neglected_stale_shapes_require_funding_while_the_winner_stays_fresh() {
    let mut s = cold_engine(1, true);
    s.configure_policy(PolicyConfig {
        estimate_ttl_ns: 20 * MS,
        ..s.policy
    })
    .unwrap();
    let h = add(&mut s, 1, 1, 1024);
    for _ in 0..3 {
        measured_step(&mut s, MS / 10, 0);
    }
    let mut widths = Vec::new();
    for _ in 0..4 {
        widths.push(measured_step(&mut s, MS, 7).token_capacity);
    }
    assert_eq!(widths, [8, 4, 2, 1]);
    for _ in 0..15 {
        assert_eq!(measured_step(&mut s, MS, 7).token_capacity, 8);
    }
    for _ in 0..10 {
        let plan = measured_step(&mut s, MS, 7);
        assert_eq!(plan.token_capacity, 8);
        assert_eq!(plan.origin, PlanOrigin::Ordinary);
    }
    let mut retried = Vec::new();
    for _ in 0..3 {
        s.refresh.credit_ns = refresh::CREDIT_CAP_NS;
        let plan = measured_step(&mut s, MS, 7);
        if matches!(plan.origin, PlanOrigin::RefreshStart(_)) {
            retried.push(plan.token_capacity);
        }
    }
    assert!(retried.contains(&4) && retried.contains(&2) && retried.contains(&1));
    assert!(!retried.contains(&8));
    assert!(s.request(h).unwrap().accounting.committed_output_tokens > 0);
}

fn gpu_time(ns: u64) -> ExecutionTiming {
    let mut gpu_ns = [None; 16];
    gpu_ns[0] = Some(ns);
    ExecutionTiming {
        gpu_ns,
        ..Default::default()
    }
}

fn price_close(actual: utility::ServicePrice, expected: utility::ServicePrice) {
    assert!((actual.log_price(1.0) - expected.log_price(1.0)).abs() < 1e-12);
}

#[test]
fn service_uses_validated_progress_and_serial_execution_time_once() {
    let mut s = engine(1, false);
    let h = add(&mut s, 1, 4096, 32);
    step(&mut s, 0);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Prefill);
    let rate = s.service_rates(s.request(h).unwrap()).0.unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let mut expected = s.request(h).unwrap().accounting.service.tokens.unwrap();
    expected.observe(
        500.0,
        plan.lanes[0].tokens as f64,
        rate,
        s.policy.adaptation_ms,
    );
    let mut timing = gpu_time(2 * MS);
    timing.gpu_ns[1] = Some(3 * MS);
    timing.wall_ns = 500 * MS;
    s.advance_to(s.now_ns + timing.wall_ns).unwrap();
    complete_timed(&mut s, &plan, fence, 0, true, timing);
    price_close(
        s.request(h).unwrap().accounting.service.tokens.unwrap(),
        expected,
    );
    s.advance_to(s.now_ns + 100 * MS).unwrap();
    price_close(
        s.request(h).unwrap().accounting.service.tokens.unwrap(),
        expected,
    );
}

#[test]
fn pipelined_frames_use_ordered_completion_deltas_and_one_delivery_per_frame() {
    let mut s = engine(1, false);
    let h = add(&mut s, 1, 65, 32);
    ready(&mut s, &[h]);
    let (token_rate, _) = s.service_rates(s.request(h).unwrap());
    let first = s.plan().unwrap();
    let a = Fence(s.submitted.0 + 1);
    s.commit(&first, a).unwrap();
    let second = s.plan().unwrap();
    let b = Fence(a.0 + 1);
    s.commit(&second, b).unwrap();
    let before = s.request(h).unwrap().accounting;
    let mut tokens = before.service.tokens.unwrap();
    let mut deliveries = before.service.deliveries.unwrap();
    for (plan, fence, ms) in [(&first, a, 2), (&second, b, 3)] {
        tokens.observe(ms as f64, 1.0, token_rate.unwrap(), s.policy.adaptation_ms);
        deliveries.observe(ms as f64, ms as f64, 1.0, s.policy.adaptation_ms);
        complete_timed(&mut s, plan, fence, 0, true, gpu_time(ms * MS));
        let after = s.request(h).unwrap().accounting;
        price_close(after.service.tokens.unwrap(), tokens);
        price_close(after.service.deliveries.unwrap(), deliveries);
    }
    assert_eq!(
        s.request(h).unwrap().accounting.published_deliveries,
        before.published_deliveries + 2
    );
}

#[test]
fn speculative_token_volume_and_visible_burst_service_have_separate_prices() {
    let mut s = engine(1, true);
    s.fixed_speculative_width(Some(8)).unwrap();
    let h = add(&mut s, 1, 65, 64);
    ready(&mut s, &[h]);
    let (token_rate, _) = s.service_rates(s.request(h).unwrap());
    let plan = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let before = s.request(h).unwrap().accounting.service;
    let mut token_price = before.tokens.unwrap();
    token_price.observe(30.0, 8.0, token_rate.unwrap(), s.policy.adaptation_ms);
    let mut hidden_price = before.deliveries.unwrap();
    hidden_price.observe(30.0, 0.0, 1.0, s.policy.adaptation_ms);
    complete_timed(&mut s, &plan, fence, 7, false, gpu_time(30 * MS));
    price_close(
        s.request(h).unwrap().accounting.service.tokens.unwrap(),
        token_price,
    );
    price_close(
        s.request(h).unwrap().accounting.service.deliveries.unwrap(),
        hidden_price,
    );
    let mut published_price = before.deliveries.unwrap();
    published_price.observe(30.0, 30.0, 1.0, s.policy.adaptation_ms);
    for _ in 0..8 {
        s.published_output(h, fence).unwrap();
        price_close(
            s.request(h).unwrap().accounting.service.deliveries.unwrap(),
            published_price,
        );
    }
}

#[test]
fn invalid_completion_changes_neither_prices_nor_cost_estimates() {
    let mut s = engine(1, false);
    let h = add(&mut s, 1, 65, 32);
    ready(&mut s, &[h]);
    let plan = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let before = s.request(h).unwrap().accounting.service;
    let cost = s.estimated_duration_ns(&plan);
    let mut records = completion_records(&s, &plan, fence, 0);
    records[h.slot as usize].generation += 1;
    assert!(s.complete(fence, &records, gpu_time(100 * MS)).is_err());
    price_close(
        s.request(h).unwrap().accounting.service.tokens.unwrap(),
        before.tokens.unwrap(),
    );
    price_close(
        s.request(h).unwrap().accounting.service.deliveries.unwrap(),
        before.deliveries.unwrap(),
    );
    assert_eq!(s.estimated_duration_ns(&plan), cost);
    assert_eq!(s.submitted_step(fence).unwrap(), &plan.step);
}

#[test]
fn missing_device_timing_does_not_substitute_host_or_estimated_time() {
    for gpu_ns in [None, Some(0)] {
        let mut s = engine(1, false);
        let h = add(&mut s, 1, 65, 32);
        ready(&mut s, &[h]);
        let plan = s.plan().unwrap();
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        let before = s.request(h).unwrap().accounting.service;
        let mut timing = gpu_time(0);
        timing.gpu_ns[0] = gpu_ns;
        timing.wall_ns = 500 * MS;
        complete_timed(&mut s, &plan, fence, 0, true, timing);
        price_close(
            s.request(h).unwrap().accounting.service.tokens.unwrap(),
            before.tokens.unwrap(),
        );
        price_close(
            s.request(h).unwrap().accounting.service.deliveries.unwrap(),
            before.deliveries.unwrap(),
        );
    }
}

#[test]
fn an_arrival_during_a_graph_is_not_charged_for_unavailable_service() {
    let mut s = engine(2, false);
    let first = add(&mut s, 1, 65, 32);
    ready(&mut s, &[first]);
    let plan = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let arrival = add(&mut s, 2, 65, 32);
    complete_timed(&mut s, &plan, fence, 0, true, gpu_time(10 * MS));
    assert!(
        s.request(arrival)
            .unwrap()
            .accounting
            .service
            .tokens
            .is_none()
    );
}

#[test]
fn service_snapshot_does_not_update_a_reused_request_slot() {
    let mut s = engine(2, false);
    let first = add(&mut s, 1, 65, 32);
    ready(&mut s, &[first]);
    let plan = s.plan().unwrap();
    let cancelled = add(&mut s, 2, 65, 32);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    assert!(
        s.request(cancelled)
            .unwrap()
            .accounting
            .service
            .tokens
            .is_some()
    );
    s.cancel(cancelled).unwrap();
    let replacement = add(&mut s, 3, 65, 32);
    assert_eq!(replacement.slot, cancelled.slot);
    assert_ne!(replacement.generation, cancelled.generation);
    complete_timed(&mut s, &plan, fence, 0, true, gpu_time(10 * MS));
    assert!(
        s.request(replacement)
            .unwrap()
            .accounting
            .service
            .tokens
            .is_none()
    );
}

#[test]
fn stale_costs_remain_available_as_service_normalizers() {
    let mut s = engine(1, true);
    let h = add(&mut s, 1, 65, 32);
    ready(&mut s, &[h]);
    assert!(s.service_rates(s.request(h).unwrap()).0.is_some());
    let rates = s.service_rates(s.request(h).unwrap());
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    assert_eq!(s.service_rates(s.request(h).unwrap()), rates);
}

#[test]
fn unserved_prices_grow_with_device_time_and_inbound_waiters_are_excluded() {
    let mut s = engine(3, false);
    let first = add(&mut s, 1, 65, 64);
    ready(&mut s, &[first]);
    let plan = s.plan().unwrap();
    let waiting = add(&mut s, 2, 4096, 64);
    let inbound = add(&mut s, 3, 4096, 64);
    s.request_mut(inbound).unwrap().phase = RequestPhase::Inbound;
    let rate = s.service_rates(s.request(waiting).unwrap()).0.unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let mut expected = s
        .request(waiting)
        .unwrap()
        .accounting
        .service
        .tokens
        .unwrap();
    expected.observe(50.0, 0.0, rate, s.policy.adaptation_ms);
    complete_timed(&mut s, &plan, fence, 0, true, gpu_time(50 * MS));
    price_close(
        s.request(waiting)
            .unwrap()
            .accounting
            .service
            .tokens
            .unwrap(),
        expected,
    );
    assert!(
        s.request(inbound)
            .unwrap()
            .accounting
            .service
            .tokens
            .is_none()
    );
    assert!(
        s.request(inbound)
            .unwrap()
            .accounting
            .service
            .deliveries
            .is_none()
    );
}

#[test]
fn price_updates_preserve_an_unrelated_immutable_plan() {
    let mut s = engine(2, false);
    let first = add(&mut s, 1, 65, 64);
    ready(&mut s, &[first]);
    let plan = s.plan().unwrap();
    let second = add(&mut s, 2, 4096, 64);
    s.request_mut(second).unwrap().phase = RequestPhase::Prefill;
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let other = s.phase_plan(GraphKind::Prefill, Some(second));
    assert_eq!(other.lanes.len(), 1);
    assert_eq!(other.lanes[0].request, second);
    complete_timed(&mut s, &plan, fence, 0, true, gpu_time(MS));
    s.commit(&other, Fence(fence.0 + 1)).unwrap();
}

#[test]
fn late_publication_cannot_rewind_prices_past_another_completion() {
    let mut s = engine(1, false);
    let h = add(&mut s, 1, 65, 64);
    ready(&mut s, &[h]);
    let first = s.plan().unwrap();
    let a = Fence(s.submitted.0 + 1);
    s.commit(&first, a).unwrap();
    complete_timed(&mut s, &first, a, 0, false, gpu_time(MS));
    let second = s.plan().unwrap();
    let b = Fence(a.0 + 1);
    s.commit(&second, b).unwrap();
    complete_timed(&mut s, &second, b, 0, false, gpu_time(MS));
    let before = s.request(h).unwrap().accounting.service.deliveries.unwrap();
    assert!(s.published_output(h, a).is_err());
    price_close(
        s.request(h).unwrap().accounting.service.deliveries.unwrap(),
        before,
    );
    s.published_output(h, b).unwrap();
}

#[test]
fn first_published_output_initializes_delivery_history_and_preserves_token_price() {
    let mut s = engine(1, false);
    let h = add(&mut s, 1, 65, 64);
    step(&mut s, 0);
    let prefill = s.plan().unwrap();
    let a = Fence(s.submitted.0 + 1);
    s.commit(&prefill, a).unwrap();
    let mut tokens = s.request(h).unwrap().accounting.service.tokens.unwrap();
    let rate = s.service_rates(s.request(h).unwrap()).0.unwrap();
    tokens.observe(3.0, 66.0, rate, s.policy.adaptation_ms);
    complete_timed(&mut s, &prefill, a, 0, true, gpu_time(3 * MS));
    let service = s.request(h).unwrap().accounting.service;
    price_close(service.tokens.unwrap(), tokens);
    let deliveries = utility::ServicePrice::initial(1.0);
    price_close(service.deliveries.unwrap(), deliveries);
    let snapshot = s.plan().unwrap();
    assert_eq!(snapshot.kind, GraphKind::Snapshot);
    s.commit(&snapshot, Fence(a.0 + 1)).unwrap();
    let service = s.request(h).unwrap().accounting.service;
    price_close(service.tokens.unwrap(), tokens);
    price_close(service.deliveries.unwrap(), deliveries);
}

fn cold_engine(active: usize, speculative: bool) -> RequestScheduler {
    let mut s = engine(active, speculative);
    s.graph_durations(&super::tests::duration_graphs(active))
        .unwrap();
    s
}

fn measured_step(s: &mut RequestScheduler, duration_ns: u64, accepted: usize) -> ScheduledPlan {
    let plan = s.plan().expect("runnable request must make progress");
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    s.advance_to(s.now_ns + duration_ns).unwrap();
    complete_timed(s, &plan, fence, accepted, true, gpu_time(duration_ns));
    plan
}

fn interactive_engine(active: usize, speculative: bool) -> RequestScheduler {
    let mut s = RequestScheduler::new(
        [17; 32],
        SchedulerLimits {
            max_active: active,
            request_slots: active.next_power_of_two(),
            max_sequence_tokens: 65536,
            prefill_chunk_size: 4096,
            pages: 32768,
            snapshots: 256,
        },
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
        },
    )
    .unwrap();
    s.prefill_graphs(&[64, 128, 256, 512, 1024, 2048, 4096])
        .unwrap();
    if speculative {
        s.enable_speculation(&[1, 3, 8]).unwrap();
    }
    let mut graphs = super::tests::duration_graphs(active);
    for g in &mut graphs {
        g.estimated_duration_ns = match g.kind {
            GraphKind::Prefill => 2 * MS + g.token_capacity as u64 * MS / 64,
            GraphKind::Decode => (15 + 2 * (g.batch_capacity as u64 - 1)) * MS,
            GraphKind::Speculative => {
                let solo = match g.token_capacity {
                    1 => 15 * MS,
                    3 => 17_300_000,
                    8 => 30 * MS,
                    n => (15 + 2 * n as u64) * MS,
                };
                solo + 2 * (g.batch_capacity as u64 - 1) * MS
            }
            _ => MS / 10,
        };
    }
    s.measured_graph_durations(&graphs).unwrap();
    s
}

fn set_cost(s: &mut RequestScheduler, kind: GraphKind, batch: usize, capacity: usize, nanos: u64) {
    let step = ScheduledStep {
        draft_tokens: if kind == GraphKind::Speculative { capacity - 1 } else { 0 },
        packed_token_capacity: if kind == GraphKind::Speculative { batch * capacity } else { 0 },
        kind,
        batch_capacity: batch,
        token_capacity: capacity,
        mixed: None,
        lanes: Vec::new(),
        requires_feedback: false,
    };
    s.costs.set_measured(&step, nanos);
}

#[test]
fn long_conversations_use_work_budget_and_cross_unselected_messages() {
    let mut s = interactive_engine(32, false);
    let mut handles = Vec::new();
    for id in 1..=4 {
        handles.push(s.admit(RequestSpec {
            prompt: vec![id; 32768],
            message_boundaries: (32..32768).step_by(32).collect(),
            conditioning: vec![],
            max_new_tokens: 2,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
        }).unwrap());
    }
    let mut full_chunks = 0;
    let mut prefill_calls = 0;
    for _ in 0..10000 {
        if handles.iter().all(|&h| s.request(h).is_err()) {
            break;
        }
        let plan = step(&mut s, 0);
        if plan.kind == GraphKind::Prefill {
            prefill_calls += 1;
            full_chunks += usize::from(plan.lanes[0].tokens == 4096);
        }
    }
    assert!(handles.iter().all(|&h| s.request(h).is_err()));
    assert!(s.stats().message_checkpoints >= 4);
    assert!(s.stats().checkpoint_extra_work_ns <= 4 * (8 * 66 + 15) * MS / 20);
    assert!(full_chunks >= 4 * 6);
    assert!(prefill_calls <= 4 * 24, "{prefill_calls} prefill calls, {full_chunks} full chunks");
    assert_eq!(s.stats().snapshot_evictions, 0);
}

#[test]
fn one_two_and_sixteen_long_prefills_use_full_efficient_chunks() {
    for count in [1, 2, 16] {
        let mut s = interactive_engine(count, true);
        let handles: Vec<_> = (1..=count as u32)
            .map(|id| add(&mut s, id, 32768, 128))
            .collect();
        let mut chunks = 0;
        while chunks < count * 3 {
            let plan = step(&mut s, 0);
            if plan.kind == GraphKind::Prefill {
                assert_eq!((plan.token_capacity, plan.lanes[0].tokens), (4096, 4096));
                chunks += 1;
            }
            assert!(
                handles
                    .iter()
                    .all(|h| s.request(*h).unwrap().generated_tokens == 0)
            );
        }
        assert!(
            handles
                .iter()
                .all(|h| s.request(*h).unwrap().consumed_tokens > 0)
        );
    }
}

#[test]
fn small_prefill_tails_choose_the_best_effective_value_rate() {
    for (prompt, capacity) in [(64, 64), (511, 512), (4095, 4096)] {
        let mut s = interactive_engine(1, false);
        add(&mut s, 1, prompt, 128);
        assert_eq!(step(&mut s, 0).kind, GraphKind::Init);
        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Prefill);
        assert_eq!(
            (plan.token_capacity, plan.lanes[0].tokens),
            (capacity, prompt)
        );
    }
}

#[test]
fn equivalent_prefill_tails_use_the_smaller_graph_despite_a_faster_padded_estimate() {
    let mut s = interactive_engine(1, false);
    set_cost(&mut s, GraphKind::Prefill, 1, 4096, MS);
    add(&mut s, 1, 64, 128);
    step(&mut s, 0);
    let plan = s.plan().unwrap();
    assert_eq!((plan.token_capacity, plan.lanes[0].tokens), (64, 64));
}

#[test]
fn efficient_thirty_millisecond_speculation_beats_seventeen_millisecond_rounds() {
    let mut s = interactive_engine(1, true);
    let h = add(&mut s, 1, 64, 2048);
    ready(&mut s, &[h]);
    for _ in 0..128 {
        s.request_mut(h).unwrap().acceptance.observe(0, 7, 7, true, None);
    }
    let plan = s.plan().unwrap();
    assert_eq!(
        (plan.kind, plan.token_capacity, plan.estimated_duration_ns()),
        (GraphKind::Speculative, 8, 30 * MS)
    );
    for _ in 0..256 {
        s.request_mut(h).unwrap().acceptance.observe(0, 7, 0, true, None);
    }
    assert!(s.plan().unwrap().token_capacity < 8);
}

#[test]
fn equivalent_decode_work_uses_the_smaller_batch_despite_a_faster_padded_estimate() {
    let mut s = interactive_engine(4, false);
    let h = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[h]);
    set_cost(&mut s, GraphKind::Decode, 4, 1, 10 * MS);
    let plan = s.plan().unwrap();
    assert_eq!((plan.batch_capacity, plan.lanes.len()), (1, 1));
    assert_eq!(plan.lanes[0].request, h);
}

#[test]
fn speculative_cohorts_are_selected_by_expected_lane_value() {
    let mut s = interactive_engine(8, true);
    let handles: Vec<_> = (1..=8).map(|id| add(&mut s, id, 64, 2048)).collect();
    for (index, h) in handles.iter().enumerate() {
        let r = s.request_mut(*h).unwrap();
        r.phase = RequestPhase::Decode;
        r.consumed_tokens = 64;
        r.scheduled_consumed = 64;
        r.generated_tokens = 1;
        for _ in 0..128 {
            r.acceptance
                .observe(0, 7, if index >= 6 { 7 } else { 0 }, true, None);
        }
    }
    for batch in [1, 2, 4, 6, 8] {
        for width in [1, 3, 8] {
            set_cost(&mut s, GraphKind::Speculative, batch, width, 200 * MS);
        }
    }
    set_cost(&mut s, GraphKind::Speculative, 2, 8, 30 * MS);
    let plan = s.plan().unwrap();
    assert_eq!((plan.batch_capacity, plan.token_capacity), (2, 8));
    assert_eq!(
        plan.lanes.iter().map(|l| l.request).collect::<Vec<_>>(),
        handles[6..]
    );
}

#[test]
fn two_long_decodes_keep_both_streams_flowing() {
    for accepted in [0, 7] {
        let mut s = interactive_engine(2, true);
        let handles = [add(&mut s, 1, 64, 2048), add(&mut s, 2, 64, 2048)];
        let mut last = [None; 2];
        let mut gaps = [0; 2];
        for _ in 0..200 {
            let plan = step(&mut s, accepted);
            if plan.kind == GraphKind::Speculative {
                for lane in &plan.lanes {
                    let i = handles.iter().position(|h| *h == lane.request).unwrap();
                    if let Some(t) = last[i] {
                        gaps[i] = gaps[i].max(s.now_ns - t);
                    }
                    last[i] = Some(s.now_ns);
                }
            }
        }
        assert!(
            handles
                .iter()
                .all(|h| s.request(*h).unwrap().generated_tokens > 100)
        );
        assert!(gaps.iter().all(|g| *g <= 2 * 32 * MS), "gaps={gaps:?}");
    }
}

#[test]
fn long_prefill_and_low_acceptance_decode_both_make_progress() {
    let mut s = interactive_engine(2, true);
    let decode = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[decode]);
    for _ in 0..128 {
        s.request_mut(decode)
            .unwrap()
            .acceptance
            .observe(0, 7, 0, true, None);
    }
    let prefill = add(&mut s, 2, 32768, 128);
    let mut last = s.now_ns;
    let mut gap = 0;
    let mut prefill_chunks = 0;
    for _ in 0..400 {
        let plan = step(&mut s, 0);
        if plan.lanes.iter().any(|l| l.request == decode) && plan.kind == GraphKind::Speculative {
            gap = gap.max(s.now_ns - last);
            last = s.now_ns;
        }
        if plan.kind == GraphKind::Prefill {
            prefill_chunks += 1;
        }
        if s.request(prefill).is_ok_and(|r| r.consumed_tokens >= 32768) {
            break;
        }
    }
    assert!(s.request(prefill).unwrap().consumed_tokens >= 32768);
    assert!(s.request(decode).unwrap().generated_tokens > 1);
    gap = gap.max(s.now_ns - last);
    assert!(prefill_chunks >= 8);
    assert!(gap < 300 * MS, "output gap={} ms", gap / MS);
}

#[test]
fn nonterminal_prefill_frames_pipeline_two_deep_and_terminal_chunks_drain() {
    let mut s = interactive_engine(2, false);
    let h1 = add(&mut s, 1, 32768, 128);
    let h2 = add(&mut s, 2, 32768, 128);
    step(&mut s, 0);
    let first = s.plan().unwrap();
    assert_eq!((first.kind, first.token_capacity), (GraphKind::Prefill, 4096));
    assert!(!s.plan_requires_feedback(&first));
    let fence1 = Fence(s.submitted.0 + 1);
    s.commit(&first, fence1).unwrap();
    assert!(first.estimated_duration_ns() > 10 * MS);

    // Second nonterminal prefill pipelines into the second execution frame without draining.
    let second = s.plan().unwrap();
    assert_eq!((second.kind, second.token_capacity), (GraphKind::Prefill, 4096));
    assert!(!s.plan_requires_feedback(&second));
    if second.lanes[0].request == first.lanes[0].request {
        assert_eq!(second.lanes[0].start_position, 4096);
    }
    let fence2 = Fence(fence1.0 + 1);
    s.commit(&second, fence2).unwrap();
    // Window of 2 frames is now full.
    assert!(s.plan().is_none());

    // Completing frame 1 frees a slot immediately while frame 2 remains in flight.
    complete(&mut s, &first, fence1, 0, false);
    let third = s.plan().unwrap();
    assert_eq!((third.kind, third.token_capacity), (GraphKind::Prefill, 4096));
    complete(&mut s, &second, fence2, 0, false);
    assert!(s.request(h1).is_ok() && s.request(h2).is_ok());

    // A terminal prefill chunk reaching prompt_tokens still drains as a feedback barrier.
    let mut term = interactive_engine(2, false);
    let short = add(&mut term, 1, 4096, 128);
    add(&mut term, 2, 32768, 128);
    initialize(&mut term, short);
    let terminal = term.plan().unwrap();
    assert_eq!((terminal.kind, terminal.token_capacity), (GraphKind::Prefill, 4096));
    assert_eq!(terminal.lanes[0].tokens, 4096);
    assert!(term.plan_requires_feedback(&terminal));
    let tfence = Fence(term.submitted.0 + 1);
    term.commit(&terminal, tfence).unwrap();
    assert!(term.plan().is_none());

    // Single-request pipelining across consecutive nonterminal chunks + mid-flight cancellation.
    let mut single = interactive_engine(1, false);
    let solo = add(&mut single, 1, 16384, 64);
    initialize(&mut single, solo);
    let p1 = single.plan().unwrap();
    assert_eq!((p1.kind, p1.lanes[0].start_position, p1.lanes[0].tokens), (GraphKind::Prefill, 0, 4096));
    assert!(!single.plan_requires_feedback(&p1));
    let f1 = Fence(single.submitted.0 + 1);
    single.commit(&p1, f1).unwrap();
    let p2 = single.plan().unwrap();
    assert_eq!((p2.kind, p2.lanes[0].start_position, p2.lanes[0].tokens), (GraphKind::Prefill, 4096, 4096));
    assert!(!single.plan_requires_feedback(&p2));
    let f2 = Fence(f1.0 + 1);
    single.commit(&p2, f2).unwrap();
    assert!(single.plan().is_none());
    single.cancel(solo).unwrap();
    complete(&mut single, &p1, f1, 0, false);
    complete(&mut single, &p2, f2, 0, false);
    single.assert_idle().unwrap();
}

#[test]
fn decode_waiting_selects_a_smaller_prefill_at_the_efficiency_knee() {
    let mut s = interactive_engine(5, true);
    s.prefill_graphs(&[64, 512, 4096]).unwrap();
    s.configure_policy(PolicyConfig {
        output_token_value: 16.0,
        token_fairness: 0.0,
        delivery_fairness: 0.0,
        decode_age_price: 0.04,
        ..s.policy
    })
    .unwrap();
    set_cost(&mut s, GraphKind::Prefill, 1, 512, 8 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 4096, 62 * MS);
    let prefill = add(&mut s, 1, 32768, 128);
    step(&mut s, 0);
    let decodes: Vec<_> = (2..=5).map(|id| add(&mut s, id, 64, 2048)).collect();
    for h in &decodes {
        let now = s.now_ns;
        let r = s.request_mut(*h).unwrap();
        r.phase = RequestPhase::Decode;
        r.consumed_tokens = 64;
        r.scheduled_consumed = 64;
        r.generated_tokens = 1;
        r.accounting.last_output_ns = Some(now);
        for _ in 0..128 {
            r.acceptance.observe(0, 7, 7, true, None);
        }
    }
    let smaller = s.plan().unwrap();
    assert_eq!(
        (smaller.kind, smaller.token_capacity),
        (GraphKind::Prefill, 512)
    );
    assert_eq!(smaller.lanes[0].request, prefill);
    s.advance_to(s.now_ns + 1000 * MS).unwrap();
    assert_eq!(s.plan().unwrap().kind, GraphKind::Speculative);
    for h in decodes {
        s.cancel(h).unwrap();
    }
    let larger = s.plan().unwrap();
    assert_eq!(
        (larger.kind, larger.token_capacity),
        (GraphKind::Prefill, 4096)
    );
}

#[test]
fn terminal_snapshot_completes_while_another_long_prompt_is_still_prefilling() {
    let mut s = interactive_engine(2, false);
    let short = add(&mut s, 1, 64, 1);
    step(&mut s, 0);
    step(&mut s, 0);
    assert_eq!(s.request(short).unwrap().phase, RequestPhase::Snapshot);
    let long = add(&mut s, 2, 32768, 128);
    let start = s.now_ns;
    while s.request(short).is_ok() && s.now_ns - start < 1000 * MS {
        step(&mut s, 0);
    }
    assert!(s.request(short).is_err());
    assert!(s.request(long).unwrap().consumed_tokens < 32768);
}

#[test]
fn five_and_sixteen_streams_receive_repeated_output_service() {
    for (count, accepted, known_acceptance) in [5, 16].into_iter().flat_map(|n| {
        [0, 3, 7]
            .into_iter()
            .flat_map(move |a| [false, true].map(|k| (n, a, k)))
    }) {
        let mut s = interactive_engine(count, true);
        let handles: Vec<_> = (1..=count as u32)
            .map(|id| add(&mut s, id, 64, 4096))
            .collect();
        if known_acceptance {
            for &h in &handles {
                for _ in 0..128 {
                    s.request_mut(h)
                        .unwrap()
                        .acceptance
                        .observe(0, 7, accepted, true, None);
                }
            }
        }
        let mut first = vec![None; count];
        let mut last = vec![None; count];
        let mut gap = vec![0; count];
        for _ in 0..150 {
            let plan = step(&mut s, accepted);
            if matches!(plan.kind, GraphKind::Prefill | GraphKind::Speculative) {
                for lane in &plan.lanes {
                    let i = handles.iter().position(|h| *h == lane.request).unwrap();
                    first[i].get_or_insert(s.now_ns);
                    if let Some(at) = last[i] {
                        gap[i] = gap[i].max(s.now_ns - at);
                    }
                    last[i] = Some(s.now_ns);
                }
            }
        }
        for (i, at) in last.iter().enumerate() {
            gap[i] = gap[i].max(s.now_ns - at.unwrap_or(0));
        }
        assert!(
            first.iter().all(|t| t.is_some_and(|t| t < 100 * MS)),
            "count={count} accepted={accepted} known={known_acceptance} first={first:?}"
        );
        assert!(
            gap.iter().all(|g| *g < 150 * MS),
            "count={count} accepted={accepted} known={known_acceptance} gaps={gap:?}"
        );
        let before: Vec<_> = handles
            .iter()
            .map(|h| s.request(*h).unwrap().generated_tokens)
            .collect();
        for _ in 0..100 {
            step(&mut s, accepted);
        }
        let progress: Vec<_> = handles
            .iter()
            .enumerate()
            .map(|(i, h)| s.request(*h).unwrap().generated_tokens - before[i])
            .collect();
        assert!(
            *progress.iter().min().unwrap() >= 50,
            "progress={progress:?}"
        );
        assert!(
            progress.iter().max().unwrap() - progress.iter().min().unwrap() <= 8,
            "count={count} accepted={accepted} known={known_acceptance} progress={progress:?}"
        );
    }
}

#[test]
fn delivery_reference_uses_batch_throughput_and_excludes_prefill_only_requests() {
    let mut s = interactive_engine(16, true);
    let handles: Vec<_> = (1..=2).map(|id| add(&mut s, id, 64, 4096)).collect();
    ready(&mut s, &handles);
    let references = |s: &RequestScheduler| {
        let rates = std::array::from_fn(|slot| {
            s.slots
                .get(slot)
                .and_then(|s| s.request.as_ref())
                .and_then(|r| s.service_rates(r).1)
        });
        s.delivery_references(&rates)
    };
    // Both decoders fit in a single batch (b = 2, K = 2): zero excluded wait and full served share.
    assert_eq!(
        references(&s)[handles[0].slot as usize],
        Some(service::DeliveryReference {
            excluded_wait_ms: 0.0,
            served_share: 1.0,
        })
    );
    for id in 3..=16 {
        add(&mut s, id, 32768, 128);
    }
    // Prefill-only requests do not enter the delivery-bearing set K.
    assert_eq!(
        references(&s)[handles[0].slot as usize],
        Some(service::DeliveryReference {
            excluded_wait_ms: 0.0,
            served_share: 1.0,
        })
    );
    // When batch-1 has lower per-delivery cost than batch-2, b = 1 < K = 2 gives positive excluded wait.
    set_cost(&mut s, GraphKind::Speculative, 1, 1, 4 * MS);
    assert_eq!(
        references(&s)[handles[0].slot as usize],
        Some(service::DeliveryReference {
            excluded_wait_ms: 4.0,
            served_share: 0.5,
        })
    );
    set_cost(&mut s, GraphKind::Speculative, 16, 1, MS);
    assert_eq!(
        references(&s)[handles[0].slot as usize],
        Some(service::DeliveryReference {
            excluded_wait_ms: 0.0,
            served_share: 1.0,
        })
    );
    let retained = references(&s);
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    assert_eq!(references(&s), retained);
}

#[test]
fn snapshot_enabling_a_shared_decode_batch_competes_by_the_complete_sequence_cost() {
    let mut s = interactive_engine(16, true);
    let mut handles: Vec<_> = (1..=15).map(|id| add(&mut s, id, 64, 4096)).collect();
    for &h in &handles {
        for _ in 0..128 {
            s.request_mut(h).unwrap().acceptance.observe(0, 7, 7, true, None);
        }
    }
    ready(&mut s, &handles);
    let sixteenth = add(&mut s, 16, 64, 4096);
    for _ in 0..128 {
        s.request_mut(sixteenth)
            .unwrap()
            .acceptance
            .observe(0, 7, 7, true, None);
    }
    handles.push(sixteenth);
    let mut reached = false;
    for _ in 0..200 {
        let decoding = handles
            .iter()
            .filter(|h| s.request(**h).unwrap().phase == RequestPhase::Decode)
            .count();
        let copying = handles
            .iter()
            .filter(|h| s.request(**h).unwrap().phase == RequestPhase::Snapshot)
            .count();
        if decoding == 15 && copying == 1 {
            reached = true;
            break;
        }
        step(&mut s, 7);
    }
    assert!(reached, "expected 15 decoding and 1 copying request");
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Snapshot);
    assert_eq!(plan.lanes.len(), 1);
    assert_eq!(plan.estimated_duration_ns(), MS / 10);
    let handle = plan.lanes[0].request;
    let tokens = s.request(handle).unwrap().generated_tokens;
    for batch in [1, 2, 4, 6, 8, 12, 16] {
        set_cost(&mut s, GraphKind::Snapshot, batch, 1, 1000 * MS);
    }
    assert_eq!(s.plan().unwrap().kind, GraphKind::Speculative);
    for batch in [1, 2, 4, 6, 8, 12, 16] {
        set_cost(&mut s, GraphKind::Snapshot, batch, 1, MS / 10);
    }
    assert_eq!(step(&mut s, 7).kind, GraphKind::Snapshot);
    assert_eq!(s.request(handle).unwrap().generated_tokens, tokens);
    let batch = s.plan().unwrap();
    assert_eq!(batch.kind, GraphKind::Speculative);
    assert_eq!(batch.lanes.len(), 16);
}

#[test]
fn equally_costly_snapshot_can_finish_one_request_and_enable_another() {
    let mut s = interactive_engine(2, true);
    let terminal = add(&mut s, 1, 64, 1);
    let continuing = add(&mut s, 2, 64, 4096);
    step(&mut s, 7);
    for handle in [terminal, continuing] {
        let plan = s.phase_plan(GraphKind::Prefill, Some(handle));
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        s.advance_to(s.now_ns + plan.estimated_duration_ns())
            .unwrap();
        complete_timed(
            &mut s,
            &plan,
            fence,
            7,
            true,
            gpu_time(plan.estimated_duration_ns()),
        );
    }
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Snapshot);
    assert_eq!(plan.lanes.len(), 2);
    step(&mut s, 7);
    assert!(s.request(terminal).is_err());
    assert_eq!(s.request(continuing).unwrap().phase, RequestPhase::Decode);
    assert_eq!(s.request(continuing).unwrap().generated_tokens, 1);
}

#[test]
fn prerequisite_cohort_accounts_for_ready_batch_mates() {
    let mut s = interactive_engine(16, true);
    s.configure_policy(PolicyConfig {
        token_fairness: 0.0,
        delivery_fairness: 0.0,
        decode_age_price: 0.0,
        ..Default::default()
    })
    .unwrap();
    let execute = |s: &mut RequestScheduler, kind, handle| {
        let plan = s.phase_plan(kind, Some(handle));
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        s.advance_to(s.now_ns + plan.estimated_duration_ns())
            .unwrap();
        complete_timed(
            s,
            &plan,
            fence,
            7,
            true,
            gpu_time(plan.estimated_duration_ns()),
        );
    };
    let ready_handles: Vec<_> = (1..=14).map(|id| add(&mut s, id, 64, 4096)).collect();
    for &handle in &ready_handles {
        for kind in [GraphKind::Init, GraphKind::Prefill, GraphKind::Snapshot] {
            execute(&mut s, kind, handle);
        }
    }
    for &handle in &ready_handles {
        for _ in 0..128 {
            s.request_mut(handle)
                .unwrap()
                .acceptance
                .observe(0, 7, 7, true, None);
        }
    }
    let decode = add(&mut s, 15, 64, 4096);
    let prefill = s
        .admit(RequestSpec {
            prompt: vec![16; 32768],
            message_boundaries: vec![512],
            conditioning: vec![],
            max_new_tokens: 128,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
        })
        .unwrap();
    for handle in [decode, prefill] {
        for kind in [GraphKind::Init, GraphKind::Prefill] {
            execute(&mut s, kind, handle);
        }
    }
    for batch in [2, 4, 8, 16] {
        set_cost(&mut s, GraphKind::Snapshot, batch, 1, 1000 * MS);
    }
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Snapshot);
    assert_eq!(plan.batch_capacity, 1);
    assert_eq!(plan.lanes[0].request, decode);
}

#[test]
fn invalid_utility_configuration_is_rejected_before_admission() {
    for fraction in [-0.1, 1.1, f64::INFINITY, f64::NAN] {
        assert!(engine(1, false).configure_policy(PolicyConfig {
            checkpoint_extra_work_fraction: fraction, ..Default::default()
        }).is_err());
    }
    for policy in [
        PolicyConfig {
            output_token_value: f64::INFINITY,
            ..Default::default()
        },
        PolicyConfig {
            token_fairness: -1.0,
            ..Default::default()
        },
        PolicyConfig {
            delivery_fairness: f64::NAN,
            ..Default::default()
        },
        PolicyConfig {
            decode_age_price: -1.0,
            ..Default::default()
        },
        PolicyConfig {
            terminal_value: -1.0,
            ..Default::default()
        },
        PolicyConfig {
            terminal_age_price: f64::NAN,
            ..Default::default()
        },
        PolicyConfig {
            terminal_value: f64::INFINITY,
            ..Default::default()
        },
        PolicyConfig {
            adaptation_ms: 0.0,
            ..Default::default()
        },
        PolicyConfig {
            estimate_ttl_ns: 0,
            ..Default::default()
        },
    ] {
        assert!(engine(1, false).configure_policy(policy).is_err());
    }
}

fn mixed_engine(
    active: usize,
    speculative: bool,
    shapes: &[(usize, usize, usize, u64)],
) -> RequestScheduler {
    let mut s = interactive_engine(active, speculative);
    let mut graphs = super::tests::duration_graphs(active);
    for g in &mut graphs {
        g.estimated_duration_ns = s
            .costs
            .duration(g.kind, g.batch_capacity, g.token_capacity)
            .unwrap();
    }
    for &(batch, width, prefill, nanos) in shapes {
        graphs.push(crate::execution::GraphDescriptor { tuned_bindings: vec![], confidence_width: 0, draft_tokens: 0, packed_token_capacity: 0,
            name: format!("mixed-{batch}-{prefill}-{width}"),
            kind: GraphKind::Mixed,
            sampling_mode: SamplingMode::General,
            handle: graphs.len() + 1,
            batch_capacity: batch,
            token_capacity: width,
            prefill_capacity: prefill,
            estimated_duration_ns: nanos,
            input_bindings: vec![],
        });
    }
    s.measured_graph_durations(&graphs).unwrap();
    s.mixed_graphs(
        &shapes
            .iter()
            .map(|&(b, w, p, _)| (b, w, p))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    s
}

fn throughput_only(s: &mut RequestScheduler) {
    s.configure_policy(PolicyConfig {
        token_fairness: 0.0,
        delivery_fairness: 0.0,
        decode_age_price: 0.0,
        coalescing_horizon_tokens: 0.0,
        decode_rate_floor_tok_s: 0.0,
        ..Default::default()
    })
    .unwrap();
}

fn initialize(s: &mut RequestScheduler, handle: RequestHandle) {
    let plan = s.phase_plan(GraphKind::Init, Some(handle));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    complete(s, &plan, fence, 0, true);
}

#[test]
fn mixed_prefill_exploration_requires_additional_useful_tokens() {
    for prompt_tokens in [0, 17, 512] {
        let mut s = mixed_engine(2, false, &[(2, 1, 64, MS), (2, 1, 512, 0)]);
        throughput_only(&mut s);
        let decoder = add(&mut s, 1, 64, 1024);
        ready(&mut s, &[decoder]);
        if prompt_tokens > 0 {
            let prompt = add(&mut s, 2, prompt_tokens, 128);
            initialize(&mut s, prompt);
        }
        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Mixed);
        assert_eq!(plan.prefill_capacity(), if prompt_tokens > 64 { 512 } else { 64 });
    }
}

#[test]
fn mixed_prefill_capacity_matches_quoted_work_without_snapshot_storage() {
    for speculative in [false, true] {
        for (prompt_tokens, capacity, missing_duration) in [
            (200, 256, false), (300, 512, false), (1024, 512, false), (200, 128, true),
        ] {
            let width = if speculative { 8 } else { 1 };
            let shapes = [
                (2, width, 128, 128_000),
                (2, width, 256, 256_000),
                (2, width, 512, 512_000),
            ];
            let measured: Vec<_> = shapes.iter().copied()
                .filter(|&(_, _, prefill, _)| !missing_duration || prefill != 256).collect();
            let mut s = mixed_engine(2, speculative, &measured);
            s.mixed_graphs(&shapes.map(|(batch, width, prefill, _)| (batch, width, prefill))).unwrap();
            throughput_only(&mut s);
            s.policy.checkpoint_extra_work_fraction = 0.5;
            let decoder = add(&mut s, 1, 64, 1024);
            ready(&mut s, &[decoder]);
            let mut spec = super::tests::spec(prompt_tokens, 1);
            spec.message_boundaries = vec![100, prompt_tokens];
            let prompt = s.admit(spec).unwrap();
            initialize(&mut s, prompt);
            let before = s.plan().unwrap();
            assert_eq!(before.kind, GraphKind::Mixed);
            assert_eq!((before.prefill_capacity(), before.lanes[1].tokens), (128, 100));
            let mut held = Vec::new();
            while let Some(snapshot) = s.reserve_snapshot(0) {
                held.push(snapshot);
            }
            assert!(!held.is_empty());
            assert!(s.free_snapshots.is_empty());
            let request = s.request(prompt).unwrap();
            assert_eq!(s.estimated_checkpoint_cut(request), Some(100));
            assert_eq!(s.checkpoint_cut(request), Some(prompt_tokens));
            let plan = s.plan().unwrap();
            assert_eq!(plan.kind, GraphKind::Mixed);
            assert_eq!((plan.prefill_capacity(), plan.lanes[1].tokens),
                (capacity, prompt_tokens.min(capacity)));
            assert_eq!((plan.batch_capacity, plan.token_capacity), (2, width));
            assert_eq!(plan.mixed.as_ref().unwrap().prefill_row, Some(1));
            assert_eq!(plan.mixed.as_ref().unwrap().speculative, speculative);
            assert_eq!(plan.lanes[0].request, decoder);
            assert_eq!(plan.lanes[0].tokens, before.lanes[0].tokens);
            assert_eq!(plan.lanes[0].start_position, before.lanes[0].start_position);
            assert_eq!(plan.lanes[1].request, prompt);
            assert_eq!(plan.estimated_duration_ns(), capacity as u64 * 1000);
            assert_eq!(plan.selected_cost.retained_ns, capacity as u64 * 1000);
            assert_eq!(plan.origin, PlanOrigin::Ordinary);
            if missing_duration {
                assert_eq!(plan.selection_value_rate(), before.selection_value_rate());
                continue;
            }
            let output = s.expected_speculative_tokens(s.request(decoder).unwrap(), plan.lanes[0].tokens);
            let expected = (plan.lanes[1].tokens as f64 + 64.0 * output
                + if prompt_tokens <= 512 { 64.0 } else { 0.0 })
                / (plan.estimated_duration_ns() as f64 / 1e6);
            assert!((plan.selection_value_rate() * plan.selection_log_scale().exp() - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn mixed_value_selects_an_efficiency_knee_and_a_fitting_prompt_tail() {
    for prompt_tokens in [64, 8192] {
        let mut s = mixed_engine(
            2,
            false,
            &[
                (2, 1, 64, 2 * MS),
                (2, 1, 512, 8 * MS),
                (2, 1, 4096, 80 * MS),
            ],
        );
        throughput_only(&mut s);
        let d = add(&mut s, 1, 64, 1024);
        ready(&mut s, &[d]);
        let p = add(&mut s, 2, prompt_tokens, 128);
        initialize(&mut s, p);
        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Mixed);
        assert_eq!(
            plan.prefill_capacity(),
            if prompt_tokens == 64 { 64 } else { 512 }
        );
        assert_eq!(plan.mixed.as_ref().unwrap().prefill_row, Some(1));
        assert_eq!(plan.lanes[0].request, d);
        assert_eq!(plan.lanes[0].tokens, 1);
        assert_eq!(plan.lanes[1].request, p);
        assert_eq!(plan.lanes[1].tokens, plan.prefill_capacity());
        let expected =
            (plan.lanes[1].tokens as f64 + 64.0 + if prompt_tokens == 64 { 64.0 } else { 0.0 })
                / (plan.estimated_duration_ns() as f64 / 1e6);
        assert!(
            (plan.selection_value_rate() * plan.selection_log_scale().exp() - expected).abs()
                < 1e-10
        );
    }
}

#[test]
fn mixed_shapes_can_win_with_either_phase_unoccupied() {
    let mut s = mixed_engine(2, false, &[(2, 1, 4096, MS)]);
    throughput_only(&mut s);
    let p = add(&mut s, 1, 8192, 1024);
    initialize(&mut s, p);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Mixed);
    assert_eq!(plan.lanes.len(), 1);
    assert_eq!(plan.lanes[0].tokens, 4096);
    assert_eq!(plan.mixed.as_ref().unwrap().prefill_row, Some(0));
    ready(&mut s, &[p]);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Mixed);
    assert_eq!(plan.lanes.len(), 1);
    assert_eq!(plan.mixed.as_ref().unwrap().prefill_row, None);
    assert_eq!(plan.lane_kind(0), GraphKind::Decode);
}

#[test]
fn mixed_prefill_and_verification_commit_distinct_progress_and_reject_bad_records_atomically() {
    let mut s = mixed_engine(2, true, &[(2, 8, 512, MS)]);
    let d = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[d]);
    let p = add(&mut s, 2, 8192, 128);
    initialize(&mut s, p);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Mixed);
    assert_eq!(plan.token_capacity, 8);
    let consumed = s.request(d).unwrap().consumed_tokens;
    let output = s.request(d).unwrap().generated_tokens;
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    assert!(s.plan().is_none());
    let records = completion_records(&s, &plan, fence, 0);
    let mut broken = records.clone();
    broken[p.slot as usize].consumed_tokens -= 1;
    assert!(s.complete(fence, &broken, gpu_time(200 * MS)).is_err());
    assert_eq!(s.request(d).unwrap().consumed_tokens, consumed);
    assert_eq!(s.request(p).unwrap().consumed_tokens, 0);
    assert_eq!(s.estimated_duration_ns(&plan), Some(MS));
    broken = records;
    broken[d.slot as usize]
        .vector
        .as_mut()
        .unwrap()
        .verification_width = 1;
    assert!(s.complete(fence, &broken, gpu_time(200 * MS)).is_err());
    complete_timed(&mut s, &plan, fence, 0, true, gpu_time(2 * MS));
    assert_eq!(s.request(p).unwrap().consumed_tokens, 512);
    assert_eq!(
        s.request(p).unwrap().accounting.committed_prefill_tokens,
        512
    );
    assert_eq!(s.request(p).unwrap().generated_tokens, 0);
    assert_eq!(s.request(d).unwrap().consumed_tokens, consumed + 1);
    assert_eq!(s.request(d).unwrap().generated_tokens, output + 1);
    assert_eq!(
        s.request(d).unwrap().accounting.committed_prefill_tokens,
        64
    );
    assert_eq!(s.request(d).unwrap().pending, 0);
}

#[test]
fn mixed_prompt_tail_publishes_first_output_and_preserves_its_snapshot_boundary() {
    let mut s = mixed_engine(2, true, &[(2, 8, 64, MS)]);
    let d = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[d]);
    let p = add(&mut s, 2, 64, 128);
    initialize(&mut s, p);
    let output = s.request(d).unwrap().generated_tokens;
    let plan = step(&mut s, 3);
    assert_eq!(plan.kind, GraphKind::Mixed);
    let request = s.request(p).unwrap();
    assert_eq!(request.generated_tokens, 1);
    assert_eq!(request.accounting.published_deliveries, 1);
    assert_eq!(request.phase, RequestPhase::Snapshot);
    assert_eq!(
        request.boundary_capture.unwrap().resume,
        RequestPhase::Decode
    );
    assert_eq!(s.request(d).unwrap().generated_tokens, output + 4);
    ready(&mut s, &[p, d]);
    assert!(s.plan().unwrap().lanes.iter().all(|l| l.tokens <= 8));
}

#[test]
fn mixed_cost_observations_and_expiry_are_specific_to_both_token_capacities() {
    let mut s = mixed_engine(
        2,
        true,
        &[(2, 1, 64, MS), (2, 8, 64, 2 * MS), (2, 8, 512, 3 * MS)],
    );
    let make = |width, prefill| ScheduledStep { draft_tokens: 0, packed_token_capacity: 0,
        kind: GraphKind::Mixed,
        batch_capacity: 2,
        token_capacity: width,
        mixed: Some(MixedStep {
            prefill_capacity: prefill,
            prefill_row: None,
            speculative: true,
        }),
        lanes: vec![],
        requires_feedback: true,
    };
    s.advance_to(10 * MS).unwrap();
    s.observe_execution(&make(8, 64), gpu_time(10 * MS));
    assert_eq!(s.estimated_duration_ns(&make(1, 64)), Some(MS));
    assert_eq!(s.estimated_duration_ns(&make(8, 64)), Some(6 * MS));
    assert_eq!(s.estimated_duration_ns(&make(8, 512)), Some(3 * MS));
    s.advance_to(s.policy.estimate_ttl_ns).unwrap();
    assert_eq!(s.estimated_duration_ns(&make(8, 512)), Some(3 * MS));
    assert!(!s.costs.is_fresh(cost::Key::from_step(&make(8, 512))));
    assert_eq!(s.estimated_duration_ns(&make(8, 64)), Some(6 * MS));
    s.advance_to(s.policy.estimate_ttl_ns + 10 * MS).unwrap();
    assert_eq!(s.estimated_duration_ns(&make(8, 64)), Some(6 * MS));
    s.observe_execution(&make(8, 64), gpu_time(MS));
    assert_eq!(s.estimated_duration_ns(&make(8, 64)), Some(MS));
}

#[test]
fn mixed_and_separate_selection_matches_exhaustive_useful_work_per_time() {
    #[derive(Clone, Copy)]
    struct Alternative { kind: u8, mask: u64, prompt: usize, batch: usize, prefill: usize, rate: f64 }
    for seed in 0..16usize {
        let shapes: Vec<_> = [2, 4, 8]
            .into_iter()
            .flat_map(|batch| {
                [64, 512, 4096].into_iter().map(move |p| {
                    (
                        batch,
                        1,
                        p,
                        (3 + (seed * 7 + batch * 3 + p / 64) % 79) as u64 * MS,
                    )
                })
            })
            .collect();
        let mut s = mixed_engine(6, false, &shapes);
        throughput_only(&mut s);
        for slot in 0..6 {
            let prompt = if slot < 2 {
                [64, 129, 320, 900][(seed + slot) % 4]
            } else {
                64
            };
            let h = add(&mut s, slot as u32 + 1, prompt, 1024);
            let r = s.request_mut(h).unwrap();
            if slot < 2 {
                r.phase = RequestPhase::Prefill;
            } else {
                r.phase = RequestPhase::Decode;
                r.consumed_tokens = 64;
                r.scheduled_consumed = 64;
                r.generated_tokens = 1;
            }
        }
        let mut alternatives = Vec::<Alternative>::new();
        let mut consider = |batch: usize, pcap: usize, ns: u64, allow_p: bool, allow_d: bool| {
            let mut best = [None::<Alternative>; 2];
            for mask in 1u64..64 {
                let ps = (mask & 3).count_ones() as usize;
                let ds = (mask & !3).count_ones() as usize;
                if ps > 1 || ps + ds > batch || (!allow_p && ps > 0) || (!allow_d && ds > 0) {
                    continue;
                }
                let mut value = 64.0 * ds as f64;
                let mut prompt_work = 0;
                for slot in 0..2 {
                    if mask & (1 << slot) == 0 {
                        continue;
                    }
                    let prompt = s.slots[slot].request.as_ref().unwrap().prompt_tokens;
                    prompt_work = prompt.min(pcap);
                    value += prompt.min(pcap) as f64 + if prompt <= pcap { 64.0 } else { 0.0 };
                }
                let alternative = Alternative { kind: if allow_p && allow_d { 2 } else { u8::from(allow_p) },
                    mask, prompt: prompt_work, batch, prefill: pcap, rate: value * 1e6 / ns as f64 };
                let entry = &mut best[usize::from(ps != 0)];
                if entry.is_none_or(|old| alternative.rate > old.rate
                    || (alternative.rate == old.rate && (mask.count_ones() > old.mask.count_ones()
                        || (mask.count_ones() == old.mask.count_ones() && mask < old.mask)))) {
                    *entry = Some(alternative);
                }
            }
            alternatives.extend(best.into_iter().flatten());
        };
        for &p in &s.prefill_catalog {
            consider(
                1,
                p,
                s.costs.duration(GraphKind::Prefill, 1, p).unwrap(),
                true,
                false,
            );
        }
        for b in [1, 2, 4, 8] {
            consider(
                b,
                0,
                s.costs.duration(GraphKind::Decode, b, 1).unwrap(),
                false,
                true,
            );
        }
        for &(b, _, p, t) in &shapes {
            consider(b, p, t, true, true);
        }
        let expected = alternatives.iter().filter(|candidate| !alternatives.iter().any(|other| {
            other.kind == candidate.kind && other.mask == candidate.mask && other.prompt == candidate.prompt
                && other.batch <= candidate.batch && other.prefill <= candidate.prefill
                && (other.batch < candidate.batch || other.prefill < candidate.prefill)
        })).map(|candidate| candidate.rate).fold(0.0f64, f64::max);
        let plan = s.plan().unwrap();
        let actual = plan.selection_value_rate() * plan.selection_log_scale().exp();
        assert!(
            (actual - expected).abs() < 1e-9,
            "seed {seed}: {actual} != {expected}; {plan:?}"
        );
        assert_eq!(
            plan.lanes
                .iter()
                .enumerate()
                .filter(|(row, _)| plan.lane_kind(*row) == GraphKind::Prefill)
                .count(),
            usize::from(
                plan.kind == GraphKind::Prefill
                    || plan.mixed.as_ref().is_some_and(|m| m.prefill_row.is_some())
            )
        );
    }
}

#[test]
fn mixed_catalog_completes_common_concurrent_workloads_without_decode_starvation() {
    for (prefills, decoders, accepted) in [
        (2, 0, 0),
        (1, 1, 0),
        (1, 1, 7),
        (1, 4, 3),
        (1, 5, 3),
        (0, 2, 0),
        (0, 2, 7),
        (0, 16, 3),
    ] {
        let active: usize = prefills + decoders;
        let mut shapes = Vec::new();
        for b in [2, 4, 6, 8, 12, 16, 24, 32, 64]
            .into_iter()
            .filter(|b| *b <= active.next_power_of_two())
        {
            for p in [64, 512, 4096] {
                for w in [1, 3, 8] {
                    let decode = match w {
                        1 => 15 * MS,
                        3 => 17_300_000,
                        _ => 30 * MS,
                    } + 2 * (b as u64 - 2) * MS;
                    shapes.push((b, w, p, (2 * MS + p as u64 * MS / 64 + decode) * 4 / 5));
                }
            }
        }
        let mut s = mixed_engine(active, true, &shapes);
        let handles: Vec<_> = (0..active)
            .map(|i| {
                add(
                    &mut s,
                    i as u32 + 1,
                    if i < prefills { 32768 } else { 64 },
                    128,
                )
            })
            .collect();
        let mut maximum_gap = 0;
        let mut launches = 0;
        while s.slots.iter().any(|slot| slot.request.is_some()) && launches < 20_000 {
            step(&mut s, accepted);
            launches += 1;
            for &h in &handles {
                if let Ok(r) = s.request(h) {
                    if r.generated_tokens < r.max_new_tokens {
                        if let Some(last) = r.accounting.last_output_ns {
                            maximum_gap = maximum_gap.max(s.now_ns - last);
                        }
                    }
                }
            }
        }
        assert_eq!(
            s.slots.iter().filter(|slot| slot.request.is_some()).count(),
            0,
            "prefills={prefills}, decoders={decoders}, accepted={accepted}"
        );
        assert!(
            maximum_gap < 1000 * MS,
            "prefills={prefills}, decoders={decoders}, accepted={accepted}, gap={maximum_gap}"
        );
    }
}

#[test]
fn mixed_prerequisite_values_a_new_prompt_with_ready_decoders() {
    let mut s = mixed_engine(2, false, &[(2, 1, 512, MS)]);
    throughput_only(&mut s);
    let d = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[d]);
    let p = add(&mut s, 2, 8192, 128);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Init);
    assert_eq!(plan.lanes[0].request, p);
    let expected = (512.0 + 64.0) / 1.1;
    assert!(
        (plan.selection_value_rate() * plan.selection_log_scale().exp() - expected).abs() < 1e-9
    );
    assert_eq!(plan.estimated_duration_ns(), MS / 10);
    step(&mut s, 0);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Mixed);
    assert_eq!(plan.lanes.len(), 2);
}

#[test]
fn mixed_verification_width_reserves_state_even_when_separate_graphs_are_narrower() {
    let mut s = interactive_engine(2, true);
    s.speculative_graphs(&[(1, 1), (2, 1)]).unwrap();
    assert_eq!(s.execution_width(), 1);
    s.mixed_graphs(&[(2, 8, 512)]).unwrap();
    assert_eq!(s.execution_width(), 8);
    assert_eq!(s.execution_rows(), 8);
    assert!(s.fixed_speculative_width(Some(1)).is_err());
    assert!(s.enable_speculation(&[]).is_err());
    let first = add(&mut s, 1, 65, 128);
    let second = add(&mut s, 2, 65, 128);
    assert_eq!(
        s.request(second).unwrap().state_slot.0 - s.request(first).unwrap().state_slot.0,
        8
    );
}

#[test]
fn stale_mixed_catalog_preserves_retained_useful_value_selection() {
    let mut s = mixed_engine(
        4,
        true,
        &[(4, 1, 64, MS), (4, 3, 512, MS), (4, 8, 4096, MS)],
    );
    let decoders: Vec<_> = (1..=3).map(|id| add(&mut s, id, 64, 1024)).collect();
    ready(&mut s, &decoders);
    let p = add(&mut s, 4, 8192, 128);
    initialize(&mut s, p);
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Mixed);
    assert_eq!(
        (
            plan.batch_capacity,
            plan.prefill_capacity(),
            plan.token_capacity
        ),
        (4, 4096, 8)
    );
    assert_eq!(plan.estimated_duration_ns(), MS);
    assert_eq!(plan.origin, PlanOrigin::Ordinary);
    assert_eq!(plan.lanes.len(), 4);
    assert_eq!(plan.lanes.last().unwrap().tokens, 4096);
}

#[test]
fn mixed_cancellation_keeps_other_rows_live_and_retires_pages_only_after_completion() {
    let mut s = mixed_engine(2, true, &[(2, 8, 512, MS)]);
    let d = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[d]);
    let p = add(&mut s, 2, 8192, 128);
    initialize(&mut s, p);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Mixed);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let records = completion_records(&s, &plan, fence, 3);
    let free = s.free_pages.len();
    let output = s.request(d).unwrap().generated_tokens;
    s.cancel(p).unwrap();
    assert_eq!(s.free_pages.len(), free);
    assert!(
        s.admit(RequestSpec {
            prompt: vec![3; 64],
            message_boundaries: vec![],
            conditioning: vec![],
            max_new_tokens: 128,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
        })
        .is_err()
    );
    let generated = s.complete(fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(generated.len(), 4);
    assert!(generated.iter().all(|t| t.request == d));
    assert_eq!(s.request(d).unwrap().generated_tokens, output + 4);
    assert!(s.free_pages.len() > free);
    let replacement = add(&mut s, 3, 64, 128);
    assert_eq!(replacement.slot, p.slot);
    assert_ne!(replacement.generation, p.generation);
    assert_eq!(
        s.request(replacement)
            .unwrap()
            .accounting
            .committed_prefill_tokens,
        0
    );
}

#[test]
fn refresh_skips_infeasible_ages_and_resolves_the_oldest_feasible_utility_group() {
    let mut s = engine(1, true);
    let h = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[h]);
    let key = |width| cost::Key { drafts: width - 1, kind: GraphKind::Speculative, batch: 1,
        tokens: width, prefill: 0, packed: width };
    let infeasible = cost::Key { drafts: 0, kind: GraphKind::Prefill, batch: 1,
        tokens: 64, prefill: 0, packed: 0 };
    let base = s.now_ns;
    s.advance_to(base + MS).unwrap();
    for width in [2, 4] { set_cost(&mut s, GraphKind::Speculative, 1, width, 100 * MS); }
    s.advance_to(base + 2 * MS).unwrap();
    set_cost(&mut s, GraphKind::Speculative, 1, 1, MS);
    s.advance_to(base + s.policy.estimate_ttl_ns + 2 * MS).unwrap();
    let others: Vec<_> = s.costs.stale_keys()
        .filter(|candidate| ![infeasible, key(1), key(2), key(4)].contains(candidate))
        .map(|candidate| (candidate, s.costs.duration_key(candidate).unwrap())).collect();
    for (candidate, nanos) in others {
        set_cost(&mut s, candidate.kind, candidate.batch, candidate.tokens, nanos);
    }
    set_cost(&mut s, GraphKind::Speculative, 1, 8, MS / 10);
    assert_eq!(s.plan().unwrap().token_capacity, 8);
    assert!(s.costs.refresh_order(infeasible) < s.costs.refresh_order(key(2)));
    assert!(s.costs.refresh_order(key(2)) < s.costs.refresh_order(key(1)));
    s.refresh.credit_ns = refresh::CREDIT_CAP_NS;
    assert_eq!(s.plan().unwrap().origin, PlanOrigin::RefreshStart(key(4)));
    s.costs.record_attempt(key(4));
    assert_eq!(s.plan().unwrap().origin, PlanOrigin::RefreshStart(key(2)));
}

#[test]
fn refresh_commit_rechecks_credit_and_freezes_physical_cost_context() {
    let mut s = engine(2, false);
    let a = add(&mut s, 1, 64, 4096);
    let b = add(&mut s, 2, 64, 4096);
    ready(&mut s, &[a, b]);
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    let mut first = s.phase_plan(GraphKind::Decode, Some(a));
    let key = cost::Key::from_step(&first);
    first.origin = PlanOrigin::RefreshStart(key);
    let mut saved = s.phase_plan(GraphKind::Decode, Some(b));
    saved.origin = PlanOrigin::RefreshStart(key);
    s.refresh.credit_ns = refresh::CREDIT_CAP_NS;
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    let context = s.submitted_timing(fence).unwrap();
    assert_eq!(context.retained_ns, MS);
    assert_eq!(context.freshness, CostFreshness::Stale);
    assert_eq!(context.origin, TimingOrigin::Refresh);
    assert_eq!(context.credit_ns, refresh::CREDIT_CAP_NS);
    assert!(s.submitted_step(fence).unwrap().requires_feedback);
    let mut timing = gpu_time(8 * MS);
    timing.gpu_ns[15] = Some(9 * MS);
    timing.wall_ns = 12 * MS;
    s.advance_to(s.now_ns + timing.wall_ns).unwrap();
    complete_timed(&mut s, &first, fence, 0, false, timing);
    assert_eq!(s.refresh_credit_ns(), -7_000_000.0);
    assert!(!s.refresh.active());
    let order = s.costs.refresh_order(key);
    let pending = s.request(b).unwrap().pending;
    assert!(s.commit(&saved, Fence(fence.0 + 1)).is_err());
    assert_eq!(s.costs.refresh_order(key), order);
    assert_eq!(s.request(b).unwrap().pending, pending);
    assert_eq!(s.refresh_credit_ns(), -7_000_000.0);
    assert_eq!(s.submitted, fence);
}

#[test]
fn invalid_refresh_timing_pays_isolated_wall_time_once_without_refreshing_cost() {
    let mut s = engine(1, false);
    let h = add(&mut s, 1, 1, 4096);
    ready(&mut s, &[h]);
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    let mut plan = s.phase_plan(GraphKind::Decode, Some(h));
    let key = cost::Key::from_step(&plan);
    plan.origin = PlanOrigin::RefreshStart(key);
    s.refresh.credit_ns = refresh::CREDIT_CAP_NS;
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let records = completion_records(&s, &plan, fence, 0);
    let before = s.costs.observation(key);
    let timing = ExecutionTiming { wall_ns: 100 * MS, queued: true, ..Default::default() };
    assert!(s.complete(fence, &records, timing).is_err());
    assert_eq!(s.refresh_credit_ns(), refresh::CREDIT_CAP_NS);
    assert!(s.submitted_step(fence).is_ok());
    s.advance_to(s.now_ns + timing.wall_ns).unwrap();
    s.complete(fence, &records, ExecutionTiming { queued: false, ..timing }).unwrap();
    assert_eq!(s.refresh_credit_ns(), -95_000_000.0);
    assert_eq!(s.costs.observation(key), before);
    assert!(s.complete(fence, &records, timing).is_err());
    assert_eq!(s.refresh_credit_ns(), -95_000_000.0);
    s.assert_idle().unwrap();
    assert_eq!(s.refresh_credit_ns(), -95_000_000.0);
}

#[test]
fn ordinary_income_excludes_queued_wall_wait_and_idle_retains_credit_while_abort_discards_positive() {
    let mut s = engine(2, false);
    let a = add(&mut s, 1, 64, 4096);
    let b = add(&mut s, 2, 64, 4096);
    ready(&mut s, &[a, b]);
    s.refresh.credit_ns = 0.0;
    s.refresh.acceptance_credit_ns = 0.0;
    let first = s.phase_plan(GraphKind::Decode, Some(a));
    let second = s.phase_plan(GraphKind::Decode, Some(b));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    s.commit(&second, Fence(fence.0 + 1)).unwrap();
    assert!(s.assert_idle().is_err());
    let frozen = s.submitted_timing(Fence(fence.0 + 1)).unwrap();
    let mut timing = gpu_time(10 * MS);
    timing.wall_ns = 50 * MS;
    complete_timed(&mut s, &first, fence, 0, false, timing);
    assert_eq!(s.submitted_timing(Fence(fence.0 + 1)).unwrap().retained_ns, frozen.retained_ns);
    timing.gpu_ns[15] = Some(20 * MS);
    timing.wall_ns = 200 * MS;
    timing.queued = true;
    complete_timed(&mut s, &second, Fence(fence.0 + 1), 0, false, timing);
    let earned = 70_000_000.0 * 0.002 / 0.998;
    let acceptance_earned = 70_000_000.0 * 0.01 / 0.99;
    assert!((s.refresh_credit_ns() - earned).abs() < 1e-8);
    assert!((s.acceptance_credit_ns() - acceptance_earned).abs() < 1e-8);
    s.assert_idle().unwrap();
    assert!((s.refresh_credit_ns() - earned).abs() < 1e-8);
    assert!((s.acceptance_credit_ns() - acceptance_earned).abs() < 1e-8);
    s.refresh.abort();
    assert_eq!(s.refresh_credit_ns(), 0.0);
    assert_eq!(s.acceptance_credit_ns(), 0.0);
    s.refresh.credit_ns = -5_000_000.0;
    s.refresh.acceptance_credit_ns = -4_000_000.0;
    s.refresh.abort();
    assert_eq!(s.refresh_credit_ns(), -5_000_000.0);
    assert_eq!(s.acceptance_credit_ns(), -4_000_000.0);
}

#[test]
fn saved_fresh_plans_gain_a_physical_staleness_feedback_barrier_at_commit() {
    let mut s = engine(2, false);
    let a = add(&mut s, 1, 64, 4096);
    let b = add(&mut s, 2, 64, 4096);
    ready(&mut s, &[a, b]);
    let first = s.phase_plan(GraphKind::Decode, Some(a));
    let second = s.phase_plan(GraphKind::Decode, Some(b));
    assert!(!first.requires_feedback);
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    assert!(s.plan_requires_feedback(&first));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    assert!(s.submitted_step(fence).unwrap().requires_feedback);
    assert_eq!(s.submitted_timing(fence).unwrap().freshness, CostFreshness::Fresh);
    let order = s.costs.refresh_order(cost::Key::from_step(&second));
    let pending = s.request(b).unwrap().pending;
    assert!(s.commit(&second, Fence(fence.0 + 1)).is_err());
    assert_eq!(s.request(b).unwrap().pending, pending);
    assert_eq!(s.costs.refresh_order(cost::Key::from_step(&second)), order);
}

#[test]
fn initial_unknown_graph_completions_neither_earn_nor_spend_refresh_credit() {
    let mut s = cold_engine(1, false);
    add(&mut s, 1, 64, 64);
    for _ in 0..3 {
        let plan = measured_step(&mut s, 10 * MS, 0);
        assert_eq!(plan.origin, PlanOrigin::Discovery);
        assert_eq!(s.refresh_credit_ns(), 0.0);
        assert!(!s.refresh.active());
    }
}

#[test]
fn refresh_funding_requires_earned_credit_and_accounts_for_repeated_attempts_and_idle() {
    let mut s = engine(2, false);
    let h = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[h]);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 10 * MS);
    set_cost(&mut s, GraphKind::Decode, 2, 1, 100 * MS);
    s.refresh.credit_ns = 0.0;
    s.assert_idle().unwrap();
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    let ordinary = |s: &mut RequestScheduler, duration| {
        let plan = measured_step(s, duration, 0);
        assert_eq!(plan.origin, PlanOrigin::Ordinary);
        assert_eq!((plan.kind, plan.batch_capacity), (GraphKind::Decode, 1));
    };
    ordinary(&mut s, 10 * MS);
    let retained = s.refresh_credit_ns();
    assert!(retained > 0.0);
    s.assert_idle().unwrap();
    assert_eq!(s.refresh_credit_ns(), retained);

    let mut ordinary_ns = 10 * MS;
    for _ in 0..248 {
        ordinary(&mut s, 10 * MS);
        ordinary_ns += 10 * MS;
    }
    ordinary(&mut s, 4 * MS);
    ordinary_ns += 4 * MS;
    assert!(s.refresh_credit_ns() < refresh::CREDIT_CAP_NS);
    assert_eq!(s.plan().unwrap().origin, PlanOrigin::Ordinary);
    ordinary(&mut s, MS);
    ordinary_ns += MS;
    assert_eq!(s.refresh_credit_ns(), refresh::CREDIT_CAP_NS);

    let first = s.plan().unwrap();
    let key = cost::Key::from_step(&first);
    assert_eq!(first.origin, PlanOrigin::RefreshStart(key));
    assert_eq!((first.kind, first.batch_capacity), (GraphKind::Decode, 2));
    let before = s.costs.observation(key);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    s.advance_to(s.now_ns + 8 * MS).unwrap();
    complete_timed(&mut s, &first, fence, 0, false,
        ExecutionTiming { wall_ns: 8 * MS, ..Default::default() });
    assert_eq!(s.costs.observation(key), before);
    assert_eq!(s.refresh_credit_ns(), -3_000_000.0);
    assert!(!s.refresh.active());
    let mut refresh_ns = 8 * MS;
    assert!(refresh_ns as f64 <= ordinary_ns as f64 * 0.002 / 0.998 + (8 * MS) as f64);
    s.assert_idle().unwrap();
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    assert_eq!(s.refresh_credit_ns(), -3_000_000.0);

    for _ in 0..399 {
        ordinary(&mut s, 10 * MS);
        ordinary_ns += 10 * MS;
    }
    assert!(s.refresh_credit_ns() < refresh::CREDIT_CAP_NS);
    assert_eq!(s.plan().unwrap().origin, PlanOrigin::Ordinary);
    ordinary(&mut s, 2 * MS);
    ordinary_ns += 2 * MS;
    assert_eq!(s.refresh_credit_ns(), refresh::CREDIT_CAP_NS);
    let second = measured_step(&mut s, 20 * MS, 0);
    assert_eq!(second.origin, PlanOrigin::RefreshStart(key));
    refresh_ns += 20 * MS;
    assert_eq!(s.refresh_credit_ns(), -15_000_000.0);
    assert!(!s.refresh.active());
    assert!(refresh_ns as f64 <= ordinary_ns as f64 * 0.002 / 0.998 + (20 * MS) as f64);
    assert!((s.refresh_credit_ns()
        - (ordinary_ns as f64 * 0.002 / 0.998 - refresh_ns as f64)).abs() < 1e-6);
    s.assert_idle().unwrap();
    assert_eq!(s.refresh_credit_ns(), -15_000_000.0);
}

#[test]
fn acceptance_learning_escapes_width_one_and_pays_for_complete_rounds() {
    let mut s = engine(1, true);
    let handle = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[handle]);
    for width in 1..=8 { set_cost(&mut s, GraphKind::Speculative, 1, width, (9 + width as u64) * MS); }
    let generated = s.request(handle).unwrap().generated_tokens;
    for _ in 0..256 {
        s.request_mut(handle).unwrap().acceptance.observe(
            generated, 7, 0, true, None);
    }
    s.refresh.acceptance_credit_ns = 0.0;
    assert_eq!(s.plan().unwrap().token_capacity, 1);
    let mut ordinary_ns = 0;
    let mut probe_ns = 0;
    let mut recovered = false;
    for _ in 0..1800 {
        let plan = s.plan().unwrap();
        let duration = plan.estimated_duration_ns();
        if plan.origin.is_acceptance() { probe_ns += duration; }
        else { ordinary_ns += duration; }
        let accepted = if s.request(handle).unwrap().generated_tokens < generated + 512 { 0 } else { 7 };
        if accepted == 7 && plan.origin == PlanOrigin::Ordinary && plan.token_capacity >= 6 {
            recovered = true;
        }
        step(&mut s, accepted);
        assert!(probe_ns as f64 <= ordinary_ns as f64 * 0.01 / 0.99 + 17.0 * MS as f64 + 1.0);
        if recovered { break; }
    }
    assert!(recovered, "an improved request must escape width one");
    assert!(probe_ns > 0);
}

#[test]
fn host_rounds_move_the_population_and_seed_later_requests() {
    let mut s = engine(2, true);
    s.fixed_speculative_width(Some(4)).unwrap();
    let geometric = s.forecasts.population.clone();
    let first = add(&mut s, 1, 64, 4096);
    let mtp = |s: &RequestScheduler, h: RequestHandle| (0..7).map(|depth|
        s.request(h).unwrap().acceptance.prefix_probability(depth).unwrap())
        .collect::<Vec<_>>();
    let prior: Vec<f64> = geometric[..7].iter().map(|&p| f64::from(p)).collect();
    assert_eq!(mtp(&s, first), prior);
    ready(&mut s, &[first]);
    assert_eq!(s.forecasts.population, geometric);
    for _ in 0..64 { step(&mut s, 3); }
    // Width four offers three drafts, all accepted: depths 0 to 2 move toward one, deeper depths are not offered.
    let population = s.forecasts.population.clone();
    let remaining = (1.0f32 - 1.0 / 64.0).powi(64);
    for depth in 0..3 {
        assert!((population[depth] - (1.0 - (1.0 - geometric[depth]) * remaining)).abs() < 1e-4, "depth {depth}");
    }
    assert_eq!(population[3..], geometric[3..]);
    let second = add(&mut s, 2, 64, 4096);
    let seeded = mtp(&s, second);
    for depth in 0..7 { assert_eq!(seeded[depth], f64::from(population[depth])); }
    assert_eq!(s.request(second).unwrap().acceptance.rounds(), 0);
}

/// Plans, commits and completes one speculative round on a live request of a host-estimated scheduler.
fn host_round(s: &mut RequestScheduler, accepted: usize, survival: Option<(RequestHandle, &[f32])>) {
    let plan = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    s.advance_to(s.now_ns + plan.estimated_duration_ns()).unwrap();
    let records = completion_records(s, &plan, fence, accepted);
    let rows = survival.map(|(handle, row)| {
        let mut rows = vec![vec![-1.0f32; 15]; s.limits.request_capacity()];
        rows[handle.slot as usize] = row.to_vec();
        rows
    });
    let output = s.complete_with_survival(fence, &records, gpu_time(plan.estimated_duration_ns()), rows.as_deref()).unwrap();
    for token in output { s.published_output(token.request, fence).unwrap(); }
}

fn moved(population: f32, observed: f32) -> f32 { population + (observed - population) / 64.0 }

#[test]
fn rejected_and_survival_rounds_move_the_population_by_the_observed_values() {
    let mut s = engine(1, true);
    s.fixed_speculative_width(Some(4)).unwrap();
    let handle = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[handle]);
    let start = s.forecasts.population.clone();
    // Three drafts offered, one accepted, then rejected: depth 0 observed true, depths 1 and 2 observed false.
    host_round(&mut s, 1, None);
    let rejected = s.forecasts.population.clone();
    assert_eq!(rejected[..3], [moved(start[0], 1.0), moved(start[1], 0.0), moved(start[2], 0.0)]);
    assert_eq!(rejected[3..], start[3..]);
    // The same rejected round with survival feedback: the reported values replace the 0 and 1 samples.
    let mut row = [-1.0f32; 15];
    row[..3].copy_from_slice(&[0.9, 0.6, 0.2]);
    host_round(&mut s, 1, Some((handle, &row)));
    let soft = s.forecasts.population.clone();
    assert_eq!(soft[..3], [moved(rejected[0], 0.9), moved(rejected[1], 0.6), moved(rejected[2], 0.2)]);
    assert_eq!(soft[3..], start[3..]);
    // The request's own profile saw the same two rounds.
    assert_eq!(s.request(handle).unwrap().acceptance.rounds(), 2);
}

/// Completes a round whose request was cancelled in flight, with the lane's record built by `record`.
fn cancelled_lane_round(record: impl Fn(&RequestScheduler, &ScheduledPlan, Fence) -> Vec<CompletionRecord>) {
    let mut s = engine(1, true);
    s.fixed_speculative_width(Some(4)).unwrap();
    let handle = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[handle]);
    let before = s.forecasts.population.clone();
    let plan = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let records = record(&s, &plan, fence);
    s.cancel(handle).unwrap();
    assert!(s.request(handle).is_err());
    s.complete(fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(s.forecasts.population, before);
}

#[test]
fn a_lane_whose_request_is_gone_leaves_the_population_unchanged() {
    // A full record: the request completed a round with three offered drafts before it was cancelled.
    cancelled_lane_round(|s, plan, fence| completion_records(s, plan, fence, 1));
    // A failed lane: status 3 with a vector that emitted nothing.
    cancelled_lane_round(|s, plan, fence| {
        let mut records = completion_records(s, plan, fence, 0);
        for lane in &plan.lanes {
            let record = &mut records[lane.request.slot as usize];
            let vector = record.vector.as_mut().unwrap();
            (record.status, record.error_code, record.token_id) = (3, 1, -1);
            (vector.emitted_count, vector.accepted_drafts, vector.offered_drafts) = (0, 0, 0);
            vector.tokens.fill(-1);
        }
        records
    });
}

#[test]
fn a_failed_lane_of_a_live_request_leaves_the_population_and_profile_unchanged() {
    let mut s = engine(1, true);
    s.fixed_speculative_width(Some(4)).unwrap();
    let handle = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[handle]);
    let before = s.forecasts.population.clone();
    let plan = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let request = s.request(handle).unwrap();
    let (consumed, generated) = (request.consumed_tokens as i64, request.generated_tokens as i64);
    let mut records = completion_records(&s, &plan, fence, 0);
    let record = &mut records[handle.slot as usize];
    (record.status, record.error_code, record.token_id) = (3, 1, -1);
    (record.consumed_tokens, record.generated_tokens) = (consumed, generated);
    let vector = record.vector.as_mut().unwrap();
    (vector.emitted_count, vector.accepted_drafts) = (0, 0);
    vector.tokens.fill(-1);
    assert_eq!(vector.offered_drafts, 3);
    s.complete(fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(s.request(handle).unwrap().error_code, Some(1));
    assert_eq!(s.request(handle).unwrap().acceptance.rounds(), 0);
    assert_eq!(s.forecasts.population, before);
}

/// The population after `rounds` fully accepted width-8 host rounds of one request.
fn population_after_full_acceptance(rounds: usize) -> Vec<f32> {
    let mut s = engine(1, true);
    s.fixed_speculative_width(Some(8)).unwrap();
    let handle = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[handle]);
    for _ in 0..rounds { step(&mut s, 7); }
    s.forecasts.population.clone()
}

/// Width of the first round of a new request when the scheduler starts from `population` and picks widths itself.
fn adaptive_width(population: Option<Vec<f32>>) -> usize {
    let mut s = engine(1, true);
    if let Some(population) = population { s.forecasts.population = population; }
    let handle = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[handle]);
    s.plan().unwrap().token_capacity
}

#[test]
fn a_request_admitted_after_high_survival_plans_a_wider_round_than_on_a_fresh_scheduler() {
    // No fixed width in either case: only the request's starting estimate differs.
    let learned = population_after_full_acceptance(300);
    assert!(learned.iter().take(7).all(|&p| p > 0.97), "{learned:?}");
    let fresh = adaptive_width(None);
    let seeded = adaptive_width(Some(learned));
    assert!(seeded > fresh, "seeded width {seeded}, fresh width {fresh}");
}

/// A scheduler whose catalog has host-allocated shapes at every width and one GPU-allocated shape (width 8).
fn mixed_catalog_engine(width: usize) -> RequestScheduler {
    let mut s = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    s.capabilities.speculative_allocations.push((1, 3, 4, 4, crate::execution::PrefixAllocation::Host));
    s.fixed_speculative_width(Some(width)).unwrap();
    assert!(s.gpu_confidence());
    s
}

fn assert_new_request_keeps_the_geometric_prior(s: &mut RequestScheduler) {
    let handle = add(s, 9, 64, 4096);
    let fresh = speculation::AcceptanceProfile::new(16);
    for depth in 0..15 {
        assert_eq!(s.request(handle).unwrap().acceptance.prefix_probability(depth),
            fresh.prefix_probability(depth), "depth {depth}");
    }
}

#[test]
fn a_catalog_with_host_and_gpu_shapes_is_gpu_confidence_and_moves_the_population_once_per_gpu_round() {
    // A round on a host-allocated shape completes without a sidecar and leaves the population alone.
    let mut s = mixed_catalog_engine(4);
    let handle = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[handle]);
    let geometric = s.forecasts.population.clone();
    let plan = s.plan().unwrap();
    assert_eq!((plan.batch_capacity, plan.token_capacity), (1, 4));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let records = completion_records(&s, &plan, fence, 1);
    s.complete(fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(s.forecasts.population, geometric);
    s.cancel(handle).unwrap();
    assert_new_request_keeps_the_geometric_prior(&mut s);
    // A round on the GPU-allocated shape moves each reported depth once.
    let mut s = mixed_catalog_engine(8);
    let handle = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[handle]);
    let mut expected = s.forecasts.population.clone();
    let observed = gpu_confidence_round(&mut s, 0.9);
    assert!(!observed.is_empty());
    for (depth, prefix) in observed.into_iter().enumerate() { expected[depth] = moved(expected[depth], prefix); }
    assert_eq!(s.forecasts.population, expected);
    s.cancel(handle).unwrap();
    assert_new_request_keeps_the_geometric_prior(&mut s);
}

/// A GPU-confidence scheduler with one decoding request.
fn gpu_confidence_round(s: &mut RequestScheduler, confidence: f32) -> Vec<f32> {
    let plan = s.plan().unwrap();
    assert_eq!(plan.lanes.len(), 1);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let mut records = completion_records(s, &plan, fence, 0);
    records[plan.lanes[0].request.slot as usize].vector.as_mut().unwrap().offered_drafts = 4;
    s.complete_packed_round(fence, &records, gpu_time(MS), &vec![vec![confidence; 15]; 2]).unwrap();
    // The depths this lane reports confidence for, as joint prefix products.
    let mut prefix = 1.0f32;
    (0..plan.lanes[0].tokens.saturating_sub(1).min(plan.draft_tokens)).map(|_| { prefix *= confidence; prefix }).collect()
}

#[test]
fn gpu_confidence_models_keep_the_geometric_prior_and_one_population_update_per_round() {
    let mut s = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let first = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[first]);
    let geometric = s.forecasts.population.clone();
    let mut expected = geometric.clone();
    for _ in 0..3 {
        let observed = gpu_confidence_round(&mut s, 0.9);
        assert!(!observed.is_empty());
        for (depth, prefix) in observed.into_iter().enumerate() { expected[depth] = moved(expected[depth], prefix); }
        // One update per depth and round from the confidence sidecar; the rejected host outcomes add nothing.
        assert_eq!(s.forecasts.population, expected);
    }
    assert_ne!(s.forecasts.population, geometric);
    let second = add(&mut s, 2, 64, 4096);
    let fresh = speculation::AcceptanceProfile::new(16);
    for depth in 0..15 {
        assert_eq!(s.request(second).unwrap().acceptance.prefix_probability(depth),
            fresh.prefix_probability(depth), "depth {depth}");
    }
}

#[test]
fn survival_feedback_is_transactional_and_replaces_binary_acceptance() {
    let mut s = engine(1, true);
    s.fixed_speculative_width(Some(4)).unwrap();
    let handle = add(&mut s, 1, 64, 128);
    ready(&mut s, &[handle]);
    let plan = s.plan().unwrap();
    assert_eq!(plan.token_capacity, 4);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let records = completion_records(&s, &plan, fence, 0);
    let before = s.request(handle).unwrap().generated_tokens;
    for row in [[0.75, -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.],
        [0.75, 0.8, 0.25, -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.], [f32::NAN; 15]] {
        assert!(s.complete_with_survival(fence, &records, gpu_time(MS), Some(&[row.to_vec()])).is_err());
        assert_eq!(s.request(handle).unwrap().generated_tokens, before);
        assert_eq!(s.request(handle).unwrap().acceptance.rounds(), 0);
        assert!(s.submissions.contains_key(&fence));
    }
    let row = [0.75, 0.5, 0.25, -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.];
    s.complete_with_survival(fence, &records, gpu_time(MS), Some(&[row.to_vec()])).unwrap();
    let request = s.request(handle).unwrap();
    assert_eq!(request.generated_tokens, before + 1);
    assert_eq!(request.acceptance.rounds(), 1);
    assert!(request.acceptance.prefix_probability(0).unwrap() > 0.5);
    assert!(s.complete_with_survival(fence, &records, gpu_time(MS), Some(&[row.to_vec()])).is_err());
    assert_eq!(s.request(handle).unwrap().acceptance.rounds(), 1);
}

fn terminal_snapshot_progress_with_ready_decode(policy: PolicyConfig) {
    let mut s = interactive_engine(2, false);
    s.configure_policy(policy).unwrap();
    let continuing = add(&mut s, 1, 64, 4096);
    let terminal = add(&mut s, 2, 64, 1);
    let execute = |s: &mut RequestScheduler, kind, handle| {
        let plan = s.phase_plan(kind, Some(handle));
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        s.advance_to(s.now_ns + plan.estimated_duration_ns()).unwrap();
        complete_timed(s, &plan, fence, 0, true, gpu_time(plan.estimated_duration_ns()));
    };
    for handle in [continuing, terminal] {
        execute(&mut s, GraphKind::Init, handle);
    }
    execute(&mut s, GraphKind::Prefill, continuing);
    execute(&mut s, GraphKind::Snapshot, continuing);
    execute(&mut s, GraphKind::Prefill, terminal);
    assert_eq!(s.request(continuing).unwrap().phase, RequestPhase::Decode);
    assert_eq!(s.request(terminal).unwrap().phase, RequestPhase::Snapshot);
    assert_eq!(s.request(terminal).unwrap().generated_tokens, 1);
    assert_eq!(s.request(terminal).unwrap().pending, 0);
    assert_eq!(s.costs.duration(GraphKind::Snapshot, 1, 1), Some(MS / 10));
    assert_eq!(s.costs.duration(GraphKind::Decode, 1, 1), Some(15 * MS));

    // Both requests reached these phases through ordinary completion records.
    // Only the policy chooses subsequent work; the helper retires requests
    // after Finishing, which is also the runtime's terminal-publication gate.
    let start = s.now_ns;
    let mut decode_steps = 0;
    let mut snapshot_steps = 0;
    while s.request(terminal).is_ok() && s.now_ns - start < 1000 * MS {
        match step(&mut s, 0).kind {
            GraphKind::Decode => decode_steps += 1,
            GraphKind::Snapshot => snapshot_steps += 1,
            kind => panic!("unexpected operation while terminal snapshot competes with decode: {kind:?}"),
        }
    }
    eprintln!(
        "terminal snapshot: elapsed_ns={}, decode_steps={decode_steps}, snapshot_steps={snapshot_steps}, terminal_phase={:?}, continuing_generated={}",
        s.now_ns - start,
        s.request(terminal).ok().map(|r| r.phase),
        s.request(continuing).unwrap().generated_tokens,
    );
    assert!(s.request(continuing).unwrap().generated_tokens < 4096);
    assert!(
        s.request(terminal).is_err(),
        "terminal snapshot did not complete within one simulated second while another request continued decoding"
    );
}

#[test]
fn terminal_snapshot_progresses_with_ready_decode_under_balanced_policy() {
    terminal_snapshot_progress_with_ready_decode(PolicyConfig::default());
}

#[test]
fn terminal_snapshot_progresses_with_ready_decode_under_throughput_policy() {
    terminal_snapshot_progress_with_ready_decode(PolicyConfig::throughput());
}

fn execute_phase(s: &mut RequestScheduler, kind: GraphKind, handle: RequestHandle) {
    let plan = s.phase_plan(kind, Some(handle));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    s.advance_to(s.now_ns + plan.estimated_duration_ns()).unwrap();
    complete_timed(s, &plan, fence, 0, true, gpu_time(plan.estimated_duration_ns()));
}

#[test]
fn terminal_snapshot_drains_queued_decode_before_another_submission() {
    let mut s = engine(2, false);
    s.configure_policy(PolicyConfig::throughput()).unwrap();
    let terminal = add(&mut s, 1, 64, 2);
    let continuing = add(&mut s, 2, 64, 4096);
    for handle in [terminal, continuing] {
        for kind in [GraphKind::Init, GraphKind::Prefill, GraphKind::Snapshot] {
            execute_phase(&mut s, kind, handle);
        }
    }
    let finish = s.phase_plan(GraphKind::Decode, Some(terminal));
    assert!(!s.plan_requires_feedback(&finish));
    let a = Fence(s.submitted.0 + 1);
    s.commit(&finish, a).unwrap();
    let other = s.phase_plan(GraphKind::Decode, Some(continuing));
    assert!(!s.plan_requires_feedback(&other));
    let b = Fence(a.0 + 1);
    s.commit(&other, b).unwrap();
    complete_timed(&mut s, &finish, a, 0, true, gpu_time(MS));
    assert_eq!(s.request(terminal).unwrap().phase, RequestPhase::Snapshot);
    assert_eq!(s.submissions.len(), 1);
    assert!(s.plan().is_none(), "terminal cleanup must stop refilling the pipeline");
    complete_timed(&mut s, &other, b, 0, true, gpu_time(MS));
    let publications = s.stats().snapshot_publications;
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Snapshot);
    assert_eq!(plan.lanes[0].request, terminal);
    let c = Fence(b.0 + 1);
    s.commit(&plan, c).unwrap();
    assert_eq!(s.request(terminal).unwrap().phase, RequestPhase::Snapshot);
    assert_eq!(s.stats().snapshot_publications, publications);
    complete_timed(&mut s, &plan, c, 0, true, gpu_time(MS / 10));
    assert!(s.request(terminal).is_err());
    assert_eq!(s.stats().snapshot_publications, publications + 1);
    assert_eq!(s.plan().unwrap().kind, GraphKind::Decode);
}

#[test]
fn terminal_snapshot_batch_includes_other_ready_checkpoints() {
    let mut s = engine(4, false);
    s.configure_policy(PolicyConfig::throughput()).unwrap();
    let handles = [add(&mut s, 1, 64, 1), add(&mut s, 2, 64, 1),
        add(&mut s, 3, 64, 1), add(&mut s, 4, 64, 4096)];
    for handle in handles {
        execute_phase(&mut s, GraphKind::Init, handle);
        execute_phase(&mut s, GraphKind::Prefill, handle);
    }
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Snapshot);
    assert_eq!(plan.batch_capacity, 4);
    assert_eq!(plan.lanes.len(), 4);
    step(&mut s, 0);
    assert!(handles[..3].iter().all(|h| s.request(*h).is_err()));
    assert_eq!(s.request(handles[3]).unwrap().phase, RequestPhase::Decode);
}

#[test]
fn terminal_snapshot_publishes_exact_partial_page_for_shared_cache_geometries() {
    for (page_tokens, state_rows) in [(64, None), (128, Some(1)), (256, Some(3))] {
        let mut s = engine_with_geometry(4, false, page_tokens, state_rows);
        s.configure_policy(PolicyConfig::throughput()).unwrap();
        let terminal = add(&mut s, 1, page_tokens + 1, 1);
        let continuing = add(&mut s, 2, 64, 4096);
        for handle in [terminal, continuing] {
            execute_phase(&mut s, GraphKind::Init, handle);
            while s.request(handle).unwrap().phase == RequestPhase::Prefill {
                execute_phase(&mut s, GraphKind::Prefill, handle);
            }
        }
        assert_eq!(s.request(terminal).unwrap().phase, RequestPhase::Snapshot);
        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Snapshot);
        let publications = s.stats().snapshot_publications;
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        let spec = RequestSpec { prompt: vec![1; page_tokens + 1], message_boundaries: vec![],
            conditioning: vec![], max_new_tokens: 1, grammar_constrained: false,
            prompt_logprobs: false, growable_output: false };
        assert_eq!(s.plan_admission(&spec).unwrap().resident_tokens(), 0);
        assert_eq!(s.stats().snapshot_publications, publications);
        complete_timed(&mut s, &plan, fence, 0, true, gpu_time(MS / 10));
        assert!(s.request(terminal).is_err());
        assert_eq!(s.plan_admission(&spec).unwrap().resident_tokens(), (page_tokens + 1) as u64);
    }
}

#[test]
fn terminal_snapshot_uses_loaded_shape_with_known_or_unknown_timing() {
    for nanos in [0, MS / 10] {
        let mut s = engine(2, false);
        let mut graphs = super::tests::duration_graphs(2);
        graphs.retain(|g| g.kind != GraphKind::Snapshot || g.batch_capacity == 2);
        for graph in &mut graphs {
            if graph.kind == GraphKind::Snapshot {
                graph.estimated_duration_ns = nanos;
            }
        }
        s.measured_graph_durations(&graphs).unwrap();
        s.configure_policy(PolicyConfig::throughput()).unwrap();
        let terminal = add(&mut s, 1, 64, 1);
        execute_phase(&mut s, GraphKind::Init, terminal);
        execute_phase(&mut s, GraphKind::Prefill, terminal);
        assert_eq!(s.costs.duration(GraphKind::Snapshot, 1, 1), None);
        assert_eq!(s.costs.duration(GraphKind::Snapshot, 2, 1), Some(nanos));
        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Snapshot);
        assert_eq!(plan.batch_capacity, 2);
        assert_eq!(plan.lanes.len(), 1);
        assert_eq!(plan.origin, if nanos == 0 { PlanOrigin::Discovery } else { PlanOrigin::Ordinary });
        step(&mut s, 0);
        assert!(s.request(terminal).is_err());
    }
}


fn feedback_window_engine(rows: Option<usize>, policy: PolicyConfig) -> RequestScheduler {
    let mut s = RequestScheduler::new(
        [7; 32],
        SchedulerLimits {
            max_active: 4,
            request_slots: 4,
            max_sequence_tokens: 8192,
            prefill_chunk_size: 512,
            pages: 1024,
            snapshots: 256,
        },
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: rows,
        },
    )
    .unwrap();
    let mut graphs = super::tests::duration_graphs(4);
    graphs.retain(|g| g.kind != GraphKind::Speculative);
    s.measured_graph_durations(&graphs).unwrap();
    s.configure_policy(policy).unwrap();
    s
}

#[test]
fn feedback_prefill_tails_progress_before_existing_generations_finish() {
    for rows in [None, Some(1), Some(2)] {
        for policy in [PolicyConfig::throughput(), PolicyConfig::default()] {
            let mut s = feedback_window_engine(rows, policy);
            for capacity in [64, 128, 256, 512] {
                set_cost(&mut s, GraphKind::Prefill, 1, capacity, 31 * MS);
            }
            for batch in [1, 2, 4] {
                set_cost(
                    &mut s,
                    GraphKind::Decode,
                    batch,
                    1,
                    (22 + batch as u64 / 2) * MS,
                );
            }
            let handles = (0..4)
                .map(|id| {
                    s.admit(RequestSpec {
                        prompt: vec![id; 87],
                        message_boundaries: vec![42, 82, 87],
                        conditioning: vec![],
                        max_new_tokens: 256,
                        grammar_constrained: false,
                        prompt_logprobs: false,
                        growable_output: true,
                    })
                    .unwrap()
                })
                .collect::<Vec<_>>();
            let mut running = std::collections::VecDeque::new();
            let mut first_output = [false; 4];
            let started = s.now_ns;
            let mut launches = 0;
            let mut drains = 0;
            let mut draining = false;
            while s.slots.iter().any(|slot| slot.request.is_some()) && launches < 4096 {
                while running.len() < 2 {
                    let Some(plan) = s.plan() else {
                        if !first_output.iter().all(|v| *v)
                            && !draining
                            && !s.submissions.is_empty()
                            && !s.submissions.values().any(|v| v.requires_feedback)
                        {
                            drains += 1;
                            draining = true;
                        }
                        break;
                    };
                    draining = false;
                    let fence = Fence(s.submitted.0 + 1);
                    s.commit(&plan, fence).unwrap();
                    running.push_back((plan, fence));
                    launches += 1;
                }
                let (plan, fence) = running
                    .pop_front()
                    .expect("live requests must make progress");
                let finish = s.submissions[&fence].expected_finish_ns.max(s.now_ns);
                s.advance_to(finish).unwrap();
                complete_timed(
                    &mut s,
                    &plan,
                    fence,
                    0,
                    true,
                    gpu_time(plan.estimated_duration_ns()),
                );
                if plan.kind == GraphKind::Prefill {
                    for lane in &plan.lanes {
                        if lane.start_position + lane.tokens as u64 == 87 {
                            let index = handles.iter().position(|h| *h == lane.request).unwrap();
                            first_output[index] = true;
                            // Four three-chunk prompts cost 372ms of prefill.
                            // Allow lifecycle work and drain latency, but never
                            // a generation-sized wait for an eligible tail.
                            assert!(s.now_ns - started <= 1_000 * MS);
                        }
                    }
                }
                if handles
                    .iter()
                    .any(|h| s.request(*h).map_or(true, |r| r.generated_tokens >= 256))
                {
                    assert!(
                        first_output.iter().all(|v| *v),
                        "a feedback-only prompt tail was hidden behind an entire generation"
                    );
                }
            }
            assert!(first_output.iter().all(|v| *v));
            assert!(
                drains <= 4,
                "feedback drain/refill oscillated without serving the prompt tails"
            );
            assert!(!s.slots.iter().any(|slot| slot.request.is_some()));
        }
    }
}

#[test]
fn higher_value_feedback_work_drains_but_never_crosses_an_inflight_barrier() {
    let mut s = feedback_window_engine(None, PolicyConfig::throughput());
    set_cost(&mut s, GraphKind::Decode, 1, 1, 10 * MS);
    let existing = add(&mut s, 1, 64, 128);
    ready(&mut s, &[existing]);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Decode);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    for capacity in [64, 128, 256, 512] {
        set_cost(&mut s, GraphKind::Prefill, 1, capacity, MS);
    }
    let waiting = add(&mut s, 2, 54, 128);
    assert!(
        s.plan().is_none(),
        "refilling decode hides higher-value feedback work"
    );
    let finish = s.submissions[&fence].expected_finish_ns;
    s.advance_to(finish).unwrap();
    complete_timed(
        &mut s,
        &plan,
        fence,
        0,
        true,
        gpu_time(plan.estimated_duration_ns()),
    );
    let feedback = s.plan().unwrap();
    // The arriving request first needs its feedback-only initialization.
    assert_eq!(feedback.kind, GraphKind::Init);
    assert!(feedback.requires_feedback && feedback.lanes.iter().any(|l| l.request == waiting));
    let next = Fence(s.submitted.0 + 1);
    s.commit(&feedback, next).unwrap();
    assert!(s.plan().is_none(), "feedback still owns the entire window");
}

#[test]
fn stale_feedback_winner_drains_once_then_rejoins_the_pipeline() {
    let mut policy = PolicyConfig::throughput();
    policy.estimate_ttl_ns = 3 * MS;
    let mut s = feedback_window_engine(None, policy);
    let handles = (0..2)
        .map(|id| add(&mut s, id + 1, 64, 128))
        .collect::<Vec<_>>();
    ready(&mut s, &handles);
    for batch in [1, 2] {
        set_cost(&mut s, GraphKind::Decode, batch, 1, 10 * MS);
    }
    set_cost(&mut s, GraphKind::Decode, 4, 1, 100 * MS);
    let first = s.phase_plan(GraphKind::Decode, Some(handles[0]));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    s.advance_to(s.now_ns + 4 * MS).unwrap();
    set_cost(&mut s, GraphKind::Decode, 1, 1, 10 * MS);
    assert!(
        s.plan().is_none(),
        "a stale higher-value cohort must drain rather than be hidden by a fresh alternative"
    );
    s.advance_to(s.submissions[&fence].expected_finish_ns)
        .unwrap();
    complete_timed(
        &mut s,
        &first,
        fence,
        0,
        true,
        gpu_time(first.estimated_duration_ns()),
    );
    let probe = s.plan().unwrap();
    assert_eq!(probe.batch_capacity, 2);
    assert!(s.plan_requires_feedback(&probe));
    let next = Fence(s.submitted.0 + 1);
    s.commit(&probe, next).unwrap();
    s.advance_to(s.submissions[&next].expected_finish_ns)
        .unwrap();
    complete_timed(
        &mut s,
        &probe,
        next,
        0,
        true,
        gpu_time(probe.estimated_duration_ns()),
    );
    for _ in 0..2 {
        let plan = s.plan().expect("refreshed work must not repeatedly drain");
        assert!(!s.plan_requires_feedback(&plan));
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
    }
    assert_eq!(s.submissions.len(), 2);
}

fn terminal_competition(policy: PolicyConfig) -> (RequestScheduler, RequestHandle, RequestHandle) {
    let mut s = engine(2, false);
    s.configure_policy(policy).unwrap();
    let continuing = add(&mut s, 1, 64, 4096);
    let terminal = add(&mut s, 2, 64, 1);
    for kind in [GraphKind::Init, GraphKind::Prefill, GraphKind::Snapshot] {
        execute_phase(&mut s, kind, continuing);
    }
    for kind in [GraphKind::Init, GraphKind::Prefill] {
        execute_phase(&mut s, kind, terminal);
    }
    for batch in [1, 2] {
        set_cost(&mut s, GraphKind::Snapshot, batch, 1, 10 * MS);
    }
    (s, terminal, continuing)
}

#[test]
fn terminal_value_competes_with_decode_without_an_unconditional_priority() {
    for (value, expected) in [(1.0, GraphKind::Decode), (1024.0, GraphKind::Snapshot)] {
        let (mut s, terminal, _) = terminal_competition(PolicyConfig {
            token_fairness: 0.0, terminal_value: value, terminal_age_price: 0.0,
            ..PolicyConfig::throughput()
        });
        assert_eq!(s.plan().unwrap().kind, expected);
        let since = s.request(terminal).unwrap().accounting.terminal_since_ns.unwrap();
        s.advance_to(since + 1000 * MS).unwrap();
        assert_eq!(s.plan().unwrap().kind, expected);
    }
}

#[test]
fn terminal_age_changes_the_winner_independently_of_streaming_delivery() {
    let (mut s, terminal, _) = terminal_competition(PolicyConfig {
        token_fairness: 0.0, terminal_value: 1.0, terminal_age_price: 1.0,
        ..PolicyConfig::throughput()
    });
    assert_eq!(s.plan().unwrap().kind, GraphKind::Decode);
    let since = s.request(terminal).unwrap().accounting.terminal_since_ns.unwrap();
    s.advance_to(since + 30 * MS).unwrap();
    s.published_output(terminal, s.completed).unwrap();
    let (values, _, scale) = s.lane_values(0);
    let value = values[terminal.slot as usize];
    assert_eq!(value.age_ms, 30.0);
    assert_eq!(value.delivery, 0.0);
    assert!((value.terminal * scale.exp() - 1.0).abs() < 1e-12);
    assert_eq!(s.plan().unwrap().kind, GraphKind::Snapshot);
}

#[test]
fn terminal_age_starts_at_eos_and_survives_an_already_queued_decode() {
    let mut s = engine(1, false);
    let handle = add(&mut s, 1, 64, 128);
    for kind in [GraphKind::Init, GraphKind::Prefill, GraphKind::Snapshot] {
        execute_phase(&mut s, kind, handle);
    }
    let a = s.phase_plan(GraphKind::Decode, Some(handle));
    let first = Fence(s.submitted.0 + 1);
    s.commit(&a, first).unwrap();
    let b = s.phase_plan(GraphKind::Decode, Some(handle));
    let second = Fence(first.0 + 1);
    s.commit(&b, second).unwrap();
    s.advance_to(s.now_ns + MS).unwrap();
    let mut records = completion_records(&s, &a, first, 0);
    records[handle.slot as usize].status = 2;
    s.complete(first, &records, gpu_time(MS)).unwrap();
    let since = s.now_ns;
    assert_eq!(s.request(handle).unwrap().accounting.terminal_since_ns, Some(since));
    assert!(s.plan().is_none());
    s.advance_to(s.now_ns + 5 * MS).unwrap();
    records[handle.slot as usize].submission_sequence = second.0 as i64;
    s.complete(second, &records, gpu_time(MS)).unwrap();
    assert_eq!(s.request(handle).unwrap().accounting.terminal_since_ns, Some(since));
    assert_eq!(s.lane_values(0).0[handle.slot as usize].age_ms, 5.0);
    assert_eq!(s.plan().unwrap().kind, GraphKind::Snapshot);
}

#[test]
fn retiring_boundary_capture_stamps_terminal_start_and_resuming_capture_leaves_it_unset() {
    // Only capacity 512 splits into non-terminal Prefill / TerminalPrefill (window = 256).
    let mut s = engine_with_terminal_prefill(&[512]);
    // Start with an expensive Snapshot estimate so chunk 0 skips the optional message cut at 768
    // and selects non-terminal Prefill(512), setting deferred_prefill.
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 10 * MS);

    let handle = s
        .admit(RequestSpec {
            prompt: vec![1; 1024],
            message_boundaries: vec![768, 1024],
            conditioning: vec![],
            max_new_tokens: 1,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
        })
        .unwrap();
    initialize(&mut s, handle);

    let first = s.plan().unwrap();
    assert_eq!(
        (first.kind, first.token_capacity, first.lanes[0].tokens),
        (GraphKind::Prefill, 512, 512)
    );
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    complete(&mut s, &first, fence, 0, false);
    assert!(s.request(handle).unwrap().deferred_prefill);

    // Once Snapshot timing drops within the checkpoint budget, chunk 1 cuts at message boundary
    // 768 (256 tokens). Because deferred_prefill is set, it must run TerminalPrefill(512) to
    // rebuild complete continuation state before capturing the message checkpoint.
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, MS / 10);

    let second = s.plan().unwrap();
    assert_eq!(
        (second.kind, second.token_capacity, second.lanes[0].tokens),
        (GraphKind::TerminalPrefill, 512, 256)
    );
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&second, fence).unwrap();
    complete(&mut s, &second, fence, 0, false);
    // Mid-request message boundary capture resumes Prefill and must not stamp terminal_since_ns.
    let request = s.request(handle).unwrap();
    assert!(!request.deferred_prefill);
    assert_eq!(request.phase, RequestPhase::Snapshot);
    assert_eq!(request.boundary_capture.unwrap().resume, RequestPhase::Prefill);
    assert_eq!(request.accounting.terminal_since_ns, None);

    let msg_snap = s.plan().unwrap();
    assert_eq!(msg_snap.kind, GraphKind::Snapshot);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&msg_snap, fence).unwrap();
    complete(&mut s, &msg_snap, fence, 0, false);
    assert!(!s.request(handle).unwrap().deferred_prefill);

    // Final prefill finishes max_new_tokens=1 with deferred_prefill cleared, so the armed prompt
    // capture transitions into a retiring Snapshot capture and stamps terminal_since_ns.
    let third = s.plan().unwrap();
    assert_eq!(
        (third.kind, third.token_capacity, third.lanes[0].tokens),
        (GraphKind::Prefill, 256, 256)
    );
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&third, fence).unwrap();
    s.advance_to(s.now_ns + 5 * MS).unwrap();
    complete(&mut s, &third, fence, 0, false);

    let since = s.now_ns;
    let request = s.request(handle).unwrap();
    assert_eq!(request.phase, RequestPhase::Snapshot);
    assert_eq!(
        request.boundary_capture.unwrap().resume,
        RequestPhase::Snapshot
    );

    s.advance_to(since + 5 * MS).unwrap();
    assert_eq!(s.lane_values(0).0[handle.slot as usize].age_ms, 5.0);
    assert_eq!(
        s.request(handle).unwrap().accounting.terminal_since_ns,
        Some(since)
    );
    let snap = s.plan().unwrap();
    assert_eq!(snap.kind, GraphKind::Snapshot);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&snap, fence).unwrap();
    let records = completion_records(&s, &snap, fence, 0);
    s.complete(fence, &records, Default::default()).unwrap();
    assert_eq!(s.request(handle).unwrap().phase, RequestPhase::Finishing);
    assert!(s.finish(handle).unwrap().is_some());

    // A prompt boundary capture that resumes Decode must also leave terminal_since_ns unset.
    let continuing = add(&mut s, 2, 256, 8);
    initialize(&mut s, continuing);
    let prefill = s.plan().unwrap();
    assert_eq!(prefill.kind, GraphKind::Prefill);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&prefill, fence).unwrap();
    complete(&mut s, &prefill, fence, 0, false);
    let request = s.request(continuing).unwrap();
    assert_eq!(request.phase, RequestPhase::Snapshot);
    assert_eq!(request.boundary_capture.unwrap().resume, RequestPhase::Decode);
    assert_eq!(request.accounting.terminal_since_ns, None);
    assert_eq!(s.plan().unwrap().kind, GraphKind::Snapshot);
}

#[test]
fn terminal_cohort_matches_exhaustive_common_utility_scoring() {
    let mut s = engine(4, false);
    s.configure_policy(PolicyConfig::throughput()).unwrap();
    let handles: Vec<_> = (1..=4).map(|id| add(&mut s, id, 64, 1)).collect();
    for &handle in handles.iter().rev() {
        execute_phase(&mut s, GraphKind::Init, handle);
        execute_phase(&mut s, GraphKind::Prefill, handle);
    }
    for (batch, duration) in [(1, 4 * MS), (2, 5 * MS), (4, 30 * MS)] {
        set_cost(&mut s, GraphKind::Snapshot, batch, 1, duration);
    }
    let (values, age, _) = s.lane_values(0);
    let mut best = f64::NEG_INFINITY;
    for mask in 1u64..16 {
        let batch = (mask.count_ones() as usize).next_power_of_two();
        let ns = s.costs.duration(GraphKind::Snapshot, batch, 1).unwrap();
        let ms = ns as f64 / 1e6;
        let work = policy::bits(mask).map(|slot| values[slot].finish(ms, ms)).sum();
        best = best.max(ValueRate::new(ns, work, age).score);
    }
    let plan = s.plan().unwrap();
    assert!((plan.selection_value_rate() - best).abs() < 1e-12);
    assert_eq!(plan.batch_capacity, 2);
    assert!(!plan.lanes.iter().any(|lane| lane.request == handles[0]));
}

#[test]
fn speculative_lookahead_reuses_request_and_reconciles_variable_acceptance() {
    let mut scheduler = engine(1, true);
    let handle = add(&mut scheduler, 5, 64, 32);
    ready(&mut scheduler, &[handle]);
    for width in [1, 2, 4, 8] { set_cost(&mut scheduler, GraphKind::Speculative, 1, width, MS); }
    let first = scheduler.plan().unwrap();
    assert_eq!(first.kind, GraphKind::Speculative);
    assert!(first.token_capacity > 1);
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    let second = scheduler.plan().unwrap();
    assert_eq!(second.lanes[0].request, handle);
    assert_eq!(second.lanes[0].start_position, first.lanes[0].start_position + first.lanes[0].tokens as u64);
    let second_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&second, second_fence).unwrap();
    assert!(scheduler.plan().is_none());
    let records = completion_records(&scheduler, &first, first_fence, 0);
    scheduler.complete(first_fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(scheduler.request(handle).unwrap().scheduled_consumed,
        scheduler.request(handle).unwrap().consumed_tokens + second.lanes[0].tokens as u64);
    let records = completion_records(&scheduler, &second, second_fence, 0);
    scheduler.complete(second_fence, &records, gpu_time(MS)).unwrap();
    let request = scheduler.request(handle).unwrap();
    assert_eq!(request.pending, 0);
    assert_eq!(request.scheduled_consumed, request.consumed_tokens);
}

#[test]
fn speculative_lookahead_bounds_output_by_all_pending_lane_ceilings() {
    let mut scheduler = engine(1, true);
    let handle = add(&mut scheduler, 5, 64, 10);
    ready(&mut scheduler, &[handle]);
    for width in [1, 2, 4, 8] { set_cost(&mut scheduler, GraphKind::Speculative, 1, width, MS); }
    let before = scheduler.request(handle).unwrap().generated_tokens as usize;
    let first = scheduler.plan().unwrap();
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, fence).unwrap();
    let second = scheduler.plan().unwrap();
    assert!(before + first.lanes[0].tokens + second.lanes[0].tokens <= 10);
}

#[test]
fn projected_speculative_service_does_not_commit_output_or_publication() {
    let mut scheduler = engine(1, true);
    let handle = add(&mut scheduler, 5, 64, 32);
    ready(&mut scheduler, &[handle]);
    for width in [1, 2, 4, 8] { set_cost(&mut scheduler, GraphKind::Speculative, 1, width, MS); }
    let plan = scheduler.plan().unwrap();
    let before = scheduler.request(handle).unwrap().accounting;
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&plan, fence).unwrap();
    let request = scheduler.request(handle).unwrap();
    let projected = scheduler.projected_service(request);
    assert!(projected.tokens.is_some());
    let mut unserved = request.accounting.service.tokens.unwrap();
    unserved.observe(plan.estimated_duration_ns() as f64 / 1e6, 0.0,
        scheduler.service_rates(request).0.unwrap(), scheduler.policy.adaptation_ms);
    assert!(projected.tokens.unwrap().log_price(1.0) < unserved.log_price(1.0));
    assert_eq!(request.accounting.committed_output_tokens, before.committed_output_tokens);
    assert_eq!(request.accounting.published_deliveries, before.published_deliveries);
    assert!(scheduler.submissions[&fence].expected_tokens[handle.slot as usize] > 1.0);
}

#[test]
fn projected_delivery_age_uses_the_expected_delivery_endpoint() {
    let mut scheduler = engine(2, false);
    let handles = [add(&mut scheduler, 1, 64, 32), add(&mut scheduler, 2, 64, 32)];
    ready(&mut scheduler, &handles);
    let first = scheduler.plan().unwrap();
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, fence).unwrap();
    let finish = scheduler.submissions[&fence].expected_finish_ns;
    let (values, _, _) = scheduler.lane_values(finish - scheduler.now_ns + 3 * MS);
    assert_eq!(values[handles[0].slot as usize].age_ms, 3.0);
}

#[test]
fn host_prefix_allocator_honors_budget_and_gpu_allocator_preserves_lane_ceilings() {
    let mut scheduler = engine(2, true);
    let handles = [add(&mut scheduler, 1, 64, 32), add(&mut scheduler, 2, 64, 32)];
    ready(&mut scheduler, &handles);
    let mask = handles.iter().fold(0, |mask, handle| mask | 1 << handle.slot);
    let exact = scheduler.round_lengths(mask, 2, 7, 8, 5);
    assert_eq!(exact.iter().sum::<usize>(), 5);
    assert!(handles.iter().all(|handle| exact[handle.slot as usize] >= 1));
    scheduler.capabilities.speculative_allocations.push((2, 7, 8, 5, crate::execution::PrefixAllocation::Gpu));
    let ceilings = scheduler.round_lengths(mask, 2, 7, 8, 5);
    assert_eq!(ceilings[handles[0].slot as usize], 8);
    assert_eq!(ceilings[handles[1].slot as usize], 8);
}

#[test]
fn acceptance_probe_charges_one_round_preserves_timing_credit_and_carries_debt() {
    let mut state = refresh::RefreshState::default();
    state.complete(PlanOrigin::Ordinary, gpu_time(495 * MS));
    assert!(state.acceptance_ready());
    let timing_credit = state.credit_ns;
    let round = ScheduledStep { draft_tokens: 7, kind: GraphKind::Speculative,
        batch_capacity: 1, token_capacity: 8, packed_token_capacity: 8,
        mixed: None, requires_feedback: true,
        lanes: vec![ScheduledLane { request: RequestHandle { slot: 0, generation: 1 }, start_position: 65, tokens: 8 }] };
    state.validate(PlanOrigin::AcceptanceStart).unwrap();
    state.commit(PlanOrigin::AcceptanceStart, Fence(7), &round);
    assert!(!state.acceptance_ready());
    assert!(state.validate_completion(PlanOrigin::AcceptanceStart,
        ExecutionTiming { queued: true, ..gpu_time(10 * MS) }).is_err());
    state.complete(PlanOrigin::AcceptanceStart, gpu_time(10 * MS));
    assert_eq!(state.acceptance_credit_ns, -5.0 * MS as f64);
    assert_eq!(state.credit_ns, timing_credit);
    assert!(!state.active());
    state.abort();
    assert_eq!(state.acceptance_credit_ns, -5.0 * MS as f64);
    assert_eq!(state.credit_ns, 0.0);
}

fn joined_round_engine(allocation: crate::execution::PrefixAllocation) -> RequestScheduler {
    let mut scheduler = engine(2, true);
    let mut graphs = super::tests::duration_graphs(2);
    graphs.iter_mut().for_each(|graph| graph.estimated_duration_ns = 10 * MS);
    let graph = crate::execution::GraphDescriptor { tuned_bindings: vec![],
        confidence_width: if allocation == crate::execution::PrefixAllocation::Gpu { 7 } else { 0 },
        name: "speculative-b2-d7-w8-p5".into(),
        kind: GraphKind::Speculative, sampling_mode: SamplingMode::General,
        draft_tokens: 7, handle: 1, batch_capacity: 2, token_capacity: 8,
        packed_token_capacity: 5, prefill_capacity: 0, estimated_duration_ns: MS, input_bindings: vec![] };
    graphs.push(graph);
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler.capabilities.speculative_allocations = vec![(2, 7, 8, 5, allocation)];
    scheduler
}

#[test]
fn device_prefix_completion_validates_aggregate_budget_atomically() {
    let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let handles = [add(&mut scheduler, 1, 64, 32), add(&mut scheduler, 2, 64, 32)];
    ready(&mut scheduler, &handles);
    let plan = scheduler.plan().unwrap();
    assert_eq!(plan.packed_token_capacity, 5);
    assert!(plan.lanes.iter().all(|lane| lane.tokens == 8));
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&plan, fence).unwrap();
    let mut records = completion_records(&scheduler, &plan, fence, 0);
    for handle in handles { records[handle.slot as usize].vector.as_mut().unwrap().offered_drafts = 2; }
    let before = scheduler.request(handles[0]).unwrap().generated_tokens;
    assert!(scheduler.complete_packed_round(fence, &records, gpu_time(MS), &vec![vec![0.5; 15]; 2]).is_err());
    assert_eq!(scheduler.request(handles[0]).unwrap().generated_tokens, before);
    assert!(scheduler.submissions.contains_key(&fence));
    records[handles[1].slot as usize].vector.as_mut().unwrap().offered_drafts = 1;
    let output = scheduler.complete_packed_round(fence, &records, gpu_time(MS), &vec![vec![0.5; 15]; 2]).unwrap();
    assert_eq!(output.len(), 2);
}

#[test]
fn host_prefix_completion_uses_exact_lengths_without_confidence_sidecar() {
    let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Host);
    let handles = [add(&mut scheduler, 1, 64, 32), add(&mut scheduler, 2, 64, 32)];
    ready(&mut scheduler, &handles);
    let plan = scheduler.plan().unwrap();
    assert_eq!(plan.packed_token_capacity, 5);
    assert_eq!(plan.lanes.iter().map(|lane| lane.tokens).sum::<usize>(), 5);
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&plan, fence).unwrap();
    let mut records = completion_records(&scheduler, &plan, fence, 0);
    for lane in &plan.lanes { records[lane.request.slot as usize].vector.as_mut().unwrap().offered_drafts = lane.tokens as i64 - 1; }
    let output = scheduler.complete(fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(output.len(), 2);
}

#[test]
fn queued_completion_progress_is_bounded_by_lane_extent_not_reservation_cursor() {
    let mut scheduler = engine(1, true);
    let handle = add(&mut scheduler, 5, 64, 32);
    ready(&mut scheduler, &[handle]);
    for width in [1, 2, 4, 8] { set_cost(&mut scheduler, GraphKind::Speculative, 1, width, MS); }
    let first = scheduler.plan().unwrap();
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    let mut second = scheduler.plan().unwrap();
    second.step.lanes[0].tokens = 1;
    let second_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&second, second_fence).unwrap();
    let records = completion_records(&scheduler, &first, first_fence, 0);
    scheduler.complete(first_fence, &records, gpu_time(MS)).unwrap();
    let mut records = completion_records(&scheduler, &second, second_fence, 0);
    let record = &mut records[handle.slot as usize];
    record.consumed_tokens += 1;
    record.generated_tokens += 1;
    let vector = record.vector.as_mut().unwrap();
    vector.emitted_count = 2;
    vector.accepted_drafts = 1;
    vector.tokens[1] = 99;
    let before = scheduler.request(handle).unwrap().generated_tokens;
    assert!(scheduler.complete(second_fence, &records, gpu_time(MS)).is_err());
    assert_eq!(scheduler.request(handle).unwrap().generated_tokens, before);
}

#[test]
fn pending_advance_ceilings_follow_queued_rounds_and_retirement() {
    let mut scheduler = engine(1, true);
    let handle = add(&mut scheduler, 5, 64, 32);
    ready(&mut scheduler, &[handle]);
    for width in [1, 2, 4, 8] { set_cost(&mut scheduler, GraphKind::Speculative, 1, width, MS); }
    assert_eq!(scheduler.pending_token_ceiling(handle), 0);
    let first = scheduler.plan().unwrap();
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    let second = scheduler.plan().unwrap();
    let second_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&second, second_fence).unwrap();
    let ceilings = [first.lanes[0].tokens, second.lanes[0].tokens];
    assert_eq!(scheduler.pending_token_ceiling(handle), ceilings[0] + ceilings[1]);
    assert_eq!(scheduler.pending_ceiling(scheduler.request(handle).unwrap()), ceilings[0] + ceilings[1]);
    let records = completion_records(&scheduler, &first, first_fence, 0);
    scheduler.complete(first_fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(scheduler.pending_token_ceiling(handle), ceilings[1]);
    assert_eq!(scheduler.pending_ceiling(scheduler.request(handle).unwrap()), ceilings[1]);
    let records = completion_records(&scheduler, &second, second_fence, 0);
    scheduler.cancel(handle).unwrap();
    // A retired handle still reports the lanes its queued round retains.
    assert_eq!(scheduler.pending_token_ceiling(handle), ceilings[1]);
    scheduler.complete(second_fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(scheduler.pending_token_ceiling(handle), 0);
}

#[test]
fn queued_generation_acknowledges_a_finished_predecessor_without_more_output() {
    let mut scheduler = engine(1, true);
    let handle = add(&mut scheduler, 5, 64, 32);
    ready(&mut scheduler, &[handle]);
    for width in [1, 2, 4, 8] { set_cost(&mut scheduler, GraphKind::Speculative, 1, width, MS); }
    let first = scheduler.plan().unwrap();
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    let second = scheduler.plan().unwrap();
    let second_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&second, second_fence).unwrap();
    let mut records = completion_records(&scheduler, &first, first_fence, 0);
    records[handle.slot as usize].status = 2;
    let output = scheduler.complete(first_fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(output.len(), 1);
    assert!(scheduler.plan().is_none());
    let request = scheduler.request(handle).unwrap();
    let mut records = vec![CompletionRecord::default(); scheduler.limits.request_capacity()];
    records[handle.slot as usize] = CompletionRecord {
        generation: handle.generation as i64, submission_sequence: second_fence.0 as i64,
        consumed_tokens: request.consumed_tokens as i64, generated_tokens: request.generated_tokens as i64,
        token_id: -1, status: 2,
        vector: Some(TokenVector { verification_width: second.token_capacity as i64,
            draft_cache_consumed: -1, ..Default::default() }), ..Default::default()
    };
    let committed = request.accounting.committed_output_tokens;
    assert!(scheduler.complete(second_fence, &records, gpu_time(MS)).unwrap().is_empty());
    let request = scheduler.request(handle).unwrap();
    assert_eq!(request.pending, 0);
    assert_eq!(request.accounting.committed_output_tokens, committed);
    assert_eq!(scheduler.plan().unwrap().kind, GraphKind::Snapshot);
}

#[test]
fn funded_acceptance_probe_compares_offered_prefixes_across_equal_width_budgets() {
    let mut scheduler = engine(2, true);
    scheduler.configure_policy(PolicyConfig::throughput()).unwrap();
    scheduler.enable_speculation(&[1, 8]).unwrap();
    let mut graphs = super::tests::duration_graphs(2);
    graphs.iter_mut().for_each(|graph| graph.estimated_duration_ns = 10 * MS);
    for (packed, duration) in [(4, MS), (7, 13 * MS / 10)] {
        graphs.push(crate::execution::GraphDescriptor { tuned_bindings: vec![], confidence_width: 0,
            name: format!("speculative-b2-d7-w8-p{packed}"), kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General, draft_tokens: 7, handle: 1,
            batch_capacity: 2, token_capacity: 8, packed_token_capacity: packed,
            prefill_capacity: 0, estimated_duration_ns: duration, input_bindings: vec![] });
    }
    scheduler.measured_graph_durations(&graphs).unwrap();
    let handles = [add(&mut scheduler, 1, 64, 32), add(&mut scheduler, 2, 64, 32)];
    ready(&mut scheduler, &handles);
    scheduler.refresh.acceptance_credit_ns = 0.0;
    scheduler.refresh.credit_ns = 0.0;
    let ordinary = scheduler.plan().unwrap();
    assert_eq!((ordinary.token_capacity, ordinary.packed_token_capacity), (8, 4), "origin {:?}, duration {}", ordinary.origin, ordinary.estimated_duration_ns());
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&ordinary, fence).unwrap();
    scheduler.refresh.acceptance_credit_ns = refresh::CREDIT_CAP_NS;
    assert!(scheduler.plan().is_none());
    let mut records = completion_records(&scheduler, &ordinary, fence, 0);
    for lane in &ordinary.lanes {
        records[lane.request.slot as usize].vector.as_mut().unwrap().offered_drafts = lane.tokens as i64 - 1;
    }
    scheduler.complete(fence, &records, gpu_time(MS)).unwrap();
    let probe = scheduler.plan().unwrap();
    assert_eq!(probe.origin, PlanOrigin::AcceptanceStart);
    assert_eq!((probe.token_capacity, probe.packed_token_capacity), (8, 7));
    assert_eq!(probe.lanes.iter().map(|lane| lane.tokens).sum::<usize>(), 7);
}

#[test]
fn funded_refresh_winner_drains_a_busy_generation_queue() {
    let mut scheduler = engine(1, true);
    let handle = add(&mut scheduler, 5, 64, 32);
    ready(&mut scheduler, &[handle]);
    for width in [2, 4, 8] { set_cost(&mut scheduler, GraphKind::Speculative, 1, width, 100 * MS); }
    scheduler.advance_to(scheduler.now_ns + scheduler.policy.estimate_ttl_ns).unwrap();
    set_cost(&mut scheduler, GraphKind::Speculative, 1, 1, MS);
    scheduler.refresh.credit_ns = 0.0;
    scheduler.refresh.acceptance_credit_ns = 0.0;
    let ordinary = scheduler.plan().unwrap();
    assert_eq!(ordinary.token_capacity, 1);
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&ordinary, fence).unwrap();
    scheduler.refresh.credit_ns = refresh::CREDIT_CAP_NS;
    assert!(scheduler.plan().is_none());
    let records = completion_records(&scheduler, &ordinary, fence, 0);
    scheduler.complete(fence, &records, gpu_time(MS)).unwrap();
    let refresh = scheduler.plan().unwrap();
    assert!(matches!(refresh.origin, PlanOrigin::RefreshStart(_)));
    assert!(refresh.token_capacity > 1);
}

#[test]
fn finished_queued_round_does_not_observe_uncomputed_confidence() {
    let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let handle = add(&mut scheduler, 1, 64, 32);
    ready(&mut scheduler, &[handle]);
    let first = scheduler.plan().unwrap();
    assert_eq!(first.packed_token_capacity, 5);
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    let second = scheduler.plan().unwrap();
    let second_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&second, second_fence).unwrap();
    let mut records = completion_records(&scheduler, &first, first_fence, 0);
    records[handle.slot as usize].status = 2;
    records[handle.slot as usize].vector.as_mut().unwrap().offered_drafts = 4;
    scheduler.complete_packed_round(first_fence, &records, gpu_time(MS), &vec![vec![0.9; 15]; 2]).unwrap();
    let population = scheduler.forecasts.population.clone();
    let request = scheduler.request(handle).unwrap();
    let mut records = vec![CompletionRecord::default(); scheduler.limits.request_capacity()];
    records[handle.slot as usize] = CompletionRecord {
        generation: handle.generation as i64, submission_sequence: second_fence.0 as i64,
        consumed_tokens: request.consumed_tokens as i64, generated_tokens: request.generated_tokens as i64,
        token_id: -1, status: 2,
        vector: Some(TokenVector { verification_width: second.token_capacity as i64,
            draft_cache_consumed: -1, ..Default::default() }), ..Default::default()
    };
    scheduler.complete_packed_round(second_fence, &records, gpu_time(MS), &vec![vec![0.0; 15]; 2]).unwrap();
    assert_eq!(scheduler.forecasts.population, population);
    assert_eq!(scheduler.request(handle).unwrap().pending, 0);
}

#[test]
fn host_prefix_allocator_prices_the_configured_acceptance_transform() {
    let mut scheduler = engine(2, true);
    scheduler.configure_policy(PolicyConfig { adaptive_verification_alpha: 0.5, ..PolicyConfig::default() }).unwrap();
    let handles = [add(&mut scheduler, 1, 64, 32), add(&mut scheduler, 2, 64, 32)];
    ready(&mut scheduler, &handles);
    for (index, handle) in handles.into_iter().enumerate() {
        let profile = &mut scheduler.request_mut(handle).unwrap().acceptance;
        *profile = Default::default();
        for _ in 0..8 {
            if index == 0 { profile.observe(0, 1, 1, false, None); }
            else { profile.observe(0, 1, 0, true, Some(&[0.3; 15])); }
        }
    }
    let mask = handles.iter().fold(0, |mask, handle| mask | 1 << handle.slot);
    let mut values = [utility::LaneValue { output_token: 1.0, ..Default::default() }; REQUEST_LANES];
    values[handles[1].slot as usize].output_token = 2.0;
    let lengths = scheduler.prefix_lengths_with_values(mask, 2, 1, 2, 3, false, &values, false);
    assert_eq!(lengths[handles[0].slot as usize], 1);
    assert_eq!(lengths[handles[1].slot as usize], 2);
}

#[test]
fn terminal_decode_records_preserve_the_consumed_output_delta() {
    for (consumed, emitted) in [(0, 1), (1, 0)] {
        let mut scheduler = engine(1, false);
        let handle = add(&mut scheduler, 1, 64, 32);
        ready(&mut scheduler, &[handle]);
        let plan = scheduler.plan().unwrap();
        let fence = Fence(scheduler.submitted.0 + 1);
        scheduler.commit(&plan, fence).unwrap();
        let request = scheduler.request(handle).unwrap();
        let before = (request.consumed_tokens, request.generated_tokens);
        let mut records = vec![CompletionRecord::default(); scheduler.limits.request_capacity()];
        records[handle.slot as usize] = CompletionRecord {
            generation: handle.generation as i64, submission_sequence: fence.0 as i64,
            consumed_tokens: before.0 as i64 + consumed, generated_tokens: before.1 as i64 + emitted,
            token_id: if emitted == 0 { -1 } else { 99 }, status: 2, ..Default::default()
        };
        assert!(scheduler.complete(fence, &records, gpu_time(MS)).is_err());
        let request = scheduler.request(handle).unwrap();
        assert_eq!((request.consumed_tokens, request.generated_tokens), before);
        assert!(scheduler.submissions.contains_key(&fence));
    }
}

#[test]
fn registered_ragged_graphs_preserve_physical_width_above_average_row_budget() {
    use crate::execution::PrefixAllocation;
    for (batch, packed) in [(4, 5), (32, 128)] {
        for allocation in [PrefixAllocation::Host, PrefixAllocation::Gpu] {
            let mut scheduler = engine(batch, true);
            scheduler.enable_speculation(&[1, 8]).unwrap();
            let mut graphs = super::tests::duration_graphs(batch);
            graphs.retain(|graph| graph.kind != GraphKind::Speculative || graph.token_capacity == 1);
            for graph in &mut graphs { graph.estimated_duration_ns = 10 * MS; }
            graphs.push(crate::execution::GraphDescriptor { tuned_bindings: vec![],
                name: format!("speculative-b{batch}-d7-w8-p{packed}"),
                kind: GraphKind::Speculative, sampling_mode: SamplingMode::General,
                confidence_width: if allocation == PrefixAllocation::Gpu { 7 } else { 0 },
                draft_tokens: 7, handle: 1, batch_capacity: batch, token_capacity: 8,
                packed_token_capacity: packed, prefill_capacity: 0,
                estimated_duration_ns: MS, input_bindings: vec![],
            });
            scheduler.measured_graph_durations(&graphs).unwrap();
            scheduler.capabilities.speculative_allocations = vec![(batch, 7, 8, packed, allocation)];
            let registered: Vec<_> = [1, 2, 4, 6, 8, 12, 16, 24, 32, 64].into_iter()
                .take_while(|&capacity| capacity <= batch).map(|capacity| (capacity, 1))
                .chain(std::iter::once((batch, 8))).collect();
            scheduler.speculative_graphs(&registered).unwrap();
            for id in 0..batch {
                let handle = add(&mut scheduler, id as u32, 64, 32);
                let request = scheduler.request_mut(handle).unwrap();
                request.phase = RequestPhase::Decode;
                request.consumed_tokens = 64;
                request.scheduled_consumed = 64;
                request.generated_tokens = 1;
            }
            let plan = scheduler.plan().unwrap();
            assert_eq!((plan.batch_capacity, plan.draft_tokens, plan.token_capacity,
                plan.packed_token_capacity), (batch, 7, 8, packed));
            assert_eq!(plan.lanes.len(), batch);
            plan.validate_mixed().unwrap();
            match allocation {
                PrefixAllocation::Host => assert_eq!(plan.lanes.iter().map(|lane| lane.tokens).sum::<usize>(), packed),
                PrefixAllocation::Gpu => assert!(plan.lanes.iter().all(|lane| lane.tokens == 8)),
            }
        }
    }
}

#[test]
fn width_one_gpu_prefix_round_completes_without_a_confidence_sidecar() {
    let mut scheduler = engine(1, true);
    scheduler.fixed_speculative_width(Some(1)).unwrap();
    scheduler.capabilities.speculative_allocations = vec![(1, 0, 1, 1, crate::execution::PrefixAllocation::Gpu)];
    let handle = add(&mut scheduler, 5, 64, 32);
    ready(&mut scheduler, &[handle]);
    let plan = scheduler.plan().unwrap();
    assert_eq!((plan.draft_tokens, plan.token_capacity, plan.packed_token_capacity), (0, 1, 1));
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&plan, fence).unwrap();
    let records = completion_records(&scheduler, &plan, fence, 0);
    assert_eq!(scheduler.complete(fence, &records, gpu_time(MS)).unwrap().len(), 1);
}

fn fixed_host_round_engine(batch: usize, packed: usize) -> RequestScheduler {
    let mut scheduler = engine(4, true);
    scheduler.fixed_speculative_width(Some(8)).unwrap();
    let mut graphs = super::tests::duration_graphs(4);
    for graph in &mut graphs { graph.estimated_duration_ns = 10 * MS; }
    graphs.push(crate::execution::GraphDescriptor { tuned_bindings: vec![], confidence_width: 0,
        name: format!("speculative-b{batch}-d7-w8-p{packed}"), kind: GraphKind::Speculative,
        sampling_mode: SamplingMode::General, draft_tokens: 7, handle: 1,
        batch_capacity: batch, token_capacity: 8, packed_token_capacity: packed,
        prefill_capacity: 0, estimated_duration_ns: MS, input_bindings: vec![] });
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler
}

fn fixed_host_requests(scheduler: &mut RequestScheduler, tails: &[u32]) -> Vec<RequestHandle> {
    tails.iter().enumerate().map(|(id, &tail)| {
        let handle = add(scheduler, id as u32 + 1, 64, tail + 1);
        let request = scheduler.request_mut(handle).unwrap();
        request.phase = RequestPhase::Decode;
        request.consumed_tokens = 64;
        request.scheduled_consumed = 64;
        request.generated_tokens = 1;
        handle
    }).collect()
}

#[test]
fn fixed_host_round_does_not_shorten_prefixes_to_enter_a_smaller_physical_graph() {
    let mut scheduler = fixed_host_round_engine(4, 5);
    fixed_host_requests(&mut scheduler, &[8, 8]);
    let plan = scheduler.plan().unwrap();
    assert_eq!(plan.token_capacity, 8);
    assert_eq!(plan.lanes.len(), 2);
    assert!(plan.lanes.iter().all(|lane| lane.tokens == 8));
    assert!(plan.packed_token_capacity >= 16);
    let (values, age, _) = scheduler.lane_values(0);
    let mut candidates = Vec::new();
    scheduler.packed_round_candidates(&mut candidates, &values, age, false);
    assert!(!candidates.iter().any(|candidate| candidate.batch == 4 && candidate.packed_token_capacity == 5));
}

#[test]
fn fixed_host_round_selects_complete_request_tails_that_fit_the_physical_budget() {
    let mut scheduler = fixed_host_round_engine(4, 5);
    let handles = fixed_host_requests(&mut scheduler, &[8, 2, 3]);
    assert_eq!(scheduler.speculative_duration(scheduler.request(handles[1]).unwrap(), 4, 8), Some(MS));
    let plan = scheduler.plan().unwrap();
    assert_eq!((plan.token_capacity, plan.packed_token_capacity), (8, 5));
    assert_eq!(plan.lanes.iter().map(|lane| (lane.request, lane.tokens)).collect::<Vec<_>>(),
        vec![(handles[1], 2), (handles[2], 3)]);
    scheduler.commit(&plan, Fence(1)).unwrap();
    assert_eq!(scheduler.pending_token_ceiling(handles[0]), 0);
    assert_eq!(scheduler.pending_token_ceiling(handles[1]), 2);
    assert_eq!(scheduler.pending_token_ceiling(handles[2]), 3);
}

#[test]
fn fixed_host_cohort_competes_by_full_prefix_utility_within_the_row_budget() {
    let mut scheduler = fixed_host_round_engine(4, 8);
    let handles = fixed_host_requests(&mut scheduler, &[8, 4, 3, 1]);
    let mut values = [utility::LaneValue::default(); REQUEST_LANES];
    for (handle, value) in handles.iter().zip([11.0, 6.0, 5.0, 1.0]) {
        let request = scheduler.request(*handle).unwrap();
        let length = (request.max_new_tokens - request.generated_tokens) as usize;
        values[handle.slot as usize].output_token = value / scheduler.expected_speculative_tokens(request, length);
    }
    let mut candidates = Vec::new();
    scheduler.packed_round_candidates(&mut candidates, &values, 0.0, false);
    let candidate = candidates.iter().find(|candidate|
        candidate.batch == 4 && candidate.packed_token_capacity == 8).unwrap();
    let expected = handles[1..].iter().fold(0, |mask, handle| mask | 1 << handle.slot);
    assert_eq!(candidate.mask, expected);
    let lengths = scheduler.round_lengths(candidate.mask, candidate.batch, candidate.draft_tokens,
        candidate.capacity, candidate.packed_token_capacity);
    assert_eq!(handles.iter().map(|handle| lengths[handle.slot as usize]).collect::<Vec<_>>(), [0, 4, 3, 1]);
}

#[test]
fn fixed_host_speculative_duration_ignores_unmeasured_same_width_sibling() {
    let mut scheduler = engine(4, true);
    scheduler.fixed_speculative_width(Some(8)).unwrap();
    let mut graphs = super::tests::duration_graphs(4);
    for graph in &mut graphs {
        graph.estimated_duration_ns = if graph.kind == GraphKind::Speculative
            && graph.batch_capacity == 4
            && graph.token_capacity == 8
        {
            0
        } else {
            10 * MS
        };
    }
    graphs.push(crate::execution::GraphDescriptor {
        tuned_bindings: vec![],
        confidence_width: 0,
        name: "speculative-b4-d7-w8-p5".into(),
        kind: GraphKind::Speculative,
        sampling_mode: SamplingMode::General,
        draft_tokens: 7,
        handle: 1,
        batch_capacity: 4,
        token_capacity: 8,
        packed_token_capacity: 5,
        prefill_capacity: 0,
        estimated_duration_ns: MS,
        input_bindings: vec![],
    });
    scheduler.measured_graph_durations(&graphs).unwrap();
    let handles = fixed_host_requests(&mut scheduler, &[8, 2]);
    // Request with 2 remaining tokens fits both measured p=5 and unmeasured p=32;
    // the unmeasured sibling must not zero out the measured duration.
    assert_eq!(
        scheduler.speculative_duration(scheduler.request(handles[1]).unwrap(), 4, 8),
        Some(MS)
    );
    // Request with 8 remaining tokens only fits unmeasured p=32, so it remains unmeasured.
    assert_eq!(
        scheduler.speculative_duration(scheduler.request(handles[0]).unwrap(), 4, 8),
        Some(0)
    );
}

#[test]
fn continuation_candidate_ignores_unmeasured_full_speculative_sibling() {
    let mut scheduler = engine(4, true);
    let mut graphs = super::tests::duration_graphs(4);
    for graph in &mut graphs {
        graph.estimated_duration_ns = match (graph.kind, graph.batch_capacity, graph.token_capacity) {
            (GraphKind::Snapshot, 1, 1) => MS,
            (GraphKind::Speculative, 4, 8) => 0,
            _ => 10 * MS,
        };
    }
    graphs.push(crate::execution::GraphDescriptor {
        tuned_bindings: vec![],
        confidence_width: 0,
        name: "speculative-b4-d7-w8-p16".into(),
        kind: GraphKind::Speculative,
        sampling_mode: SamplingMode::General,
        draft_tokens: 7,
        handle: 1,
        batch_capacity: 4,
        token_capacity: 8,
        packed_token_capacity: 16,
        prefill_capacity: 0,
        estimated_duration_ns: 2 * MS,
        input_bindings: vec![],
    });
    scheduler.measured_graph_durations(&graphs).unwrap();
    let prompt = add(&mut scheduler, 1, 64, 128);
    initialize(&mut scheduler, prompt);
    let prefill = step(&mut scheduler, 0);
    assert_eq!(prefill.kind, GraphKind::Prefill);
    assert_eq!(scheduler.request(prompt).unwrap().phase, RequestPhase::Snapshot);
    assert_eq!(
        scheduler.request(prompt).unwrap().boundary_capture.unwrap().resume,
        RequestPhase::Decode
    );
    let (values, age_price, _) = scheduler.lane_values(0);
    let mut candidates = Vec::new();
    scheduler.candidates(&mut candidates, &values, age_price);
    let snapshot = candidates
        .iter()
        .find(|candidate| candidate.kind == GraphKind::Snapshot)
        .unwrap();
    // Unmeasured full b4w8p32 must not collapse the continuation horizon to 0 ns.
    assert_eq!(snapshot.rate.duration_ns, MS + 2 * MS);
}

#[test]
#[ignore = "manual CPU scheduler planning measurement"]
fn mixed_tail_planning_cpu_measurement() {
    use std::time::Instant;

    for (active, shapes) in [(32, vec![(1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (2, 3), (2, 4), (2, 5), (2, 6), (2, 7), (2, 8), (2, 9), (2, 11), (2, 13), (2, 16), (4, 5), (4, 6), (4, 7), (4, 8), (4, 10), (4, 11), (4, 13), (4, 16), (4, 20), (4, 25), (4, 28), (4, 32), (8, 9), (8, 10), (8, 12), (8, 15), (8, 19), (8, 24), (8, 27), (8, 31), (8, 39), (8, 44), (8, 50), (8, 64), (16, 17), (16, 19), (16, 22), (16, 28), (16, 32), (16, 36), (16, 41), (16, 47), (16, 54), (16, 61), (16, 78), (16, 88), (16, 100), (16, 128), (32, 33), (32, 39), (32, 46), (32, 55), (32, 65), (32, 77), (32, 91), (32, 108), (32, 128)]), (64, vec![(1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (2, 3), (2, 4), (2, 5), (2, 6), (2, 7), (2, 9), (2, 11), (2, 13), (2, 16), (4, 5), (4, 6), (4, 7), (4, 8), (4, 10), (4, 11), (4, 13), (4, 16), (4, 20), (4, 25), (4, 32), (8, 9), (8, 10), (8, 12), (8, 15), (8, 19), (8, 24), (8, 27), (8, 31), (8, 39), (8, 50), (8, 64), (16, 17), (16, 19), (16, 22), (16, 28), (16, 36), (16, 41), (16, 47), (16, 54), (16, 61), (16, 78), (16, 100), (16, 128), (32, 33), (32, 39), (32, 46), (32, 55), (32, 65), (32, 77), (32, 91), (32, 108), (32, 128), (64, 65), (64, 77), (64, 91), (64, 108), (64, 128)])] {
        for mode in ["fixed_host", "adaptive_host", "adaptive_gpu"] {
        let mut scheduler = engine(active, true);
        scheduler.enable_speculation(&[1, 8]).unwrap();
        if mode == "fixed_host" { scheduler.fixed_speculative_width(Some(8)).unwrap(); }
        let mut graphs = super::tests::duration_graphs(active);
        graphs.retain(|graph| graph.kind != GraphKind::Speculative || graph.token_capacity == 1);
        for &(batch, packed) in &shapes {
            graphs.push(crate::execution::GraphDescriptor { tuned_bindings: vec![], confidence_width: if mode == "adaptive_gpu" { 7 } else { 0 },
                name: format!("speculative-b{batch}-d7-w8-p{packed}"), kind: GraphKind::Speculative,
                sampling_mode: SamplingMode::General, draft_tokens: 7, handle: 1,
                batch_capacity: batch, token_capacity: 8, packed_token_capacity: packed,
                prefill_capacity: 0, estimated_duration_ns: MS + packed as u64 * 1_000,
                input_bindings: vec![] });
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        if mode == "adaptive_gpu" {
            scheduler.capabilities.speculative_allocations = shapes.iter()
                .map(|&(batch, packed)| (batch, 7, 8, packed, crate::execution::PrefixAllocation::Gpu)).collect();
        }
        let tails: Vec<_> = (0..active).map(|slot| 1 + (slot % 8) as u32).collect();
        fixed_host_requests(&mut scheduler, &tails);
        for _ in 0..3 { std::hint::black_box(scheduler.plan().unwrap()); }
        let mut durations = Vec::new();
        for _ in 0..30 {
            let start = Instant::now();
            std::hint::black_box(scheduler.plan().unwrap());
            durations.push(start.elapsed().as_nanos() as u64);
        }
        durations.sort_unstable();
        println!("{mode}_plan C={active} W=8 max_P=128 wider_graphs=64 cyclic_tails=1..8 iterations=30 ns min={} median={} p90={} max={}",
            durations[0], durations[15], durations[27], durations[29]);
        }
    }
}


#[test]
fn fixed_host_cohort_enforces_lane_capacity_when_three_short_tails_would_be_more_valuable() {
    let mut scheduler = fixed_host_round_engine(2, 8);
    let handles = fixed_host_requests(&mut scheduler, &[4, 3, 1, 1]);
    let mut values = [utility::LaneValue::default(); REQUEST_LANES];
    for (handle, value) in handles.iter().zip([6.0, 5.0, 4.0, 4.0]) {
        let request = scheduler.request(*handle).unwrap();
        let length = (request.max_new_tokens - request.generated_tokens) as usize;
        values[handle.slot as usize].output_token = value / scheduler.expected_speculative_tokens(request, length);
    }
    let mut candidates = Vec::new();
    scheduler.packed_round_candidates(&mut candidates, &values, 0.0, false);
    let candidate = candidates.iter().find(|candidate|
        candidate.batch == 2 && candidate.packed_token_capacity == 8).unwrap();
    assert_eq!(candidate.mask, (1 << handles[0].slot) | (1 << handles[1].slot));
}


#[test]
fn gpu_round_reassigns_a_finished_lanes_physical_row_to_a_progressing_request() {
    let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let handles = [add(&mut scheduler, 1, 64, 32), add(&mut scheduler, 2, 64, 32)];
    ready(&mut scheduler, &handles);
    let first = scheduler.plan().unwrap();
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    let second = scheduler.plan().unwrap();
    assert_eq!(second.packed_token_capacity, 5);
    assert_eq!(second.lanes.len(), 2);
    let second_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&second, second_fence).unwrap();
    let mut records = completion_records(&scheduler, &first, first_fence, 0);
    records[handles[0].slot as usize].status = 2;
    records[handles[0].slot as usize].vector.as_mut().unwrap().offered_drafts = 1;
    records[handles[1].slot as usize].vector.as_mut().unwrap().offered_drafts = 2;
    scheduler.complete_packed_round(first_fence, &records, gpu_time(MS), &vec![vec![0.5; 15]; 2]).unwrap();
    let request = scheduler.request(handles[0]).unwrap();
    let finished = CompletionRecord {
        generation: handles[0].generation as i64, submission_sequence: second_fence.0 as i64,
        consumed_tokens: request.consumed_tokens as i64, generated_tokens: request.generated_tokens as i64,
        token_id: -1, status: 2,
        vector: Some(TokenVector { verification_width: 8, draft_cache_consumed: -1,
            ..Default::default() }), ..Default::default()
    };
    let mut records = completion_records(&scheduler, &second, second_fence, 0);
    records[handles[0].slot as usize] = finished;
    records[handles[1].slot as usize].vector.as_mut().unwrap().offered_drafts = 4;
    let output = scheduler.complete_packed_round(second_fence, &records, gpu_time(MS), &[vec![0.0; 15], vec![0.5; 15]]).unwrap();
    assert_eq!(output.len(), 1);
    assert_eq!(output[0].request, handles[1]);
    assert_eq!(scheduler.request(handles[0]).unwrap().pending, 0);
}

#[test]
fn cached_host_prefix_ranks_match_greedy_allocation_for_every_small_cohort_order() {
    for alpha in [0.5, 1.0, 2.0] {
        for tails in [[8, 4, 3, 1], [2, 8, 1, 6], [1, 1, 1, 1]] {
            let mut scheduler = engine(4, true);
            scheduler.configure_policy(PolicyConfig { adaptive_verification_alpha: alpha, ..PolicyConfig::default() }).unwrap();
            let handles = fixed_host_requests(&mut scheduler, &tails);
            for (index, handle) in handles.iter().enumerate() {
                let profile = &mut scheduler.request_mut(*handle).unwrap().acceptance;
                let probability = [0.1, 0.9, 0.5, 0.5][index];
                let survival: [f32; 15] = std::array::from_fn(|depth| (probability as f32).powi(depth as i32 + 1));
                for _ in 0..8 { profile.observe(1, 7, 0, true, Some(&survival)); }
            }
            let available: Vec<_> = handles.iter().map(|handle| handle.slot as usize).collect();
            for weights in [[1.0; 4], [1.0, 2.0, 0.0, 3.0]] {
                let mut values = [utility::LaneValue::default(); REQUEST_LANES];
                for (&slot, weight) in available.iter().zip(weights) { values[slot].output_token = weight; }
                for optimistic in [false, true] {
                    let ranking = scheduler.host_prefix_ranking(&available, 7, 8, &values, optimistic);
                    for a in 0..4 { for b in 0..4 { for c in 0..4 { for d in 0..4 {
                        let order = [a, b, c, d];
                        if order.iter().fold(0, |mask, index| mask | 1 << index) != 15 { continue; }
                        for budget in [4, 5, 8, 13, 20, 32] {
                            let mut frontier = std::collections::BinaryHeap::new();
                            let mut lengths = [0; REQUEST_LANES];
                            let mut mask = 0;
                            for (count, index) in order.into_iter().enumerate() {
                                let slot = available[index];
                                mask |= 1 << slot;
                                ranking.extend_cohort(slot, &mut lengths, &mut frontier, budget - count - 1);
                                let reference = scheduler.prefix_lengths_with_values(mask, 4, 7, 8, budget,
                                    false, &values, optimistic);
                                assert_eq!(lengths, reference, "alpha={alpha} tails={tails:?} weights={weights:?} order={order:?} budget={budget} optimistic={optimistic}");
                            }
                        }
                    } } } }
                }
            }
        }
    }
}

fn single_lane_packed_engine(page_tokens: usize) -> RequestScheduler {
    let mut scheduler = engine_with_geometry(1, true, page_tokens, None);
    scheduler.enable_speculation(&[1, 8]).unwrap();
    let mut graphs = super::tests::duration_graphs(1);
    for graph in &mut graphs { graph.estimated_duration_ns = 10 * MS; }
    graphs.push(crate::execution::GraphDescriptor { tuned_bindings: vec![], confidence_width: 7,
        name: "speculative-b1-d7-w8-p3".into(), kind: GraphKind::Speculative,
        sampling_mode: SamplingMode::General, draft_tokens: 7, handle: 1,
        batch_capacity: 1, token_capacity: 8, packed_token_capacity: 3,
        prefill_capacity: 0, estimated_duration_ns: MS, input_bindings: vec![] });
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler.capabilities.speculative_allocations = vec![(1, 7, 8, 3, crate::execution::PrefixAllocation::Gpu)];
    scheduler
}

fn packed_completion_records(scheduler: &RequestScheduler, plan: &ScheduledPlan,
    fence: Fence, accepted: usize) -> Vec<CompletionRecord> {
    let mut records = completion_records(scheduler, plan, fence, accepted);
    for lane in &plan.lanes {
        records[lane.request.slot as usize].vector.as_mut().unwrap().offered_drafts =
            lane.tokens.min(plan.packed_token_capacity).saturating_sub(1) as i64;
    }
    records
}

#[test]
fn pending_packed_output_bound_preserves_wider_rounds_with_nine_tokens_remaining() {
    let mut scheduler = single_lane_packed_engine(64);
    let handle = add(&mut scheduler, 5, 64, 10);
    ready(&mut scheduler, &[handle]);
    let start = scheduler.request(handle).unwrap().consumed_tokens;
    assert_eq!(scheduler.request(handle).unwrap().generated_tokens, 1);
    let first = scheduler.plan().unwrap();
    assert_eq!((first.token_capacity, first.packed_token_capacity, first.lanes[0].tokens), (8, 3, 8));
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    assert_eq!(scheduler.pending_token_ceiling(handle), 3);
    assert_eq!(scheduler.request(handle).unwrap().scheduled_consumed, start + 3);
    let second = scheduler.plan().unwrap();
    assert_eq!((second.token_capacity, second.packed_token_capacity, second.lanes[0].tokens), (8, 3, 6));
    assert_eq!(second.lanes[0].start_position, start + 3);
    let second_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&second, second_fence).unwrap();
    assert_eq!(scheduler.pending_token_ceiling(handle), 6);
    assert_eq!(scheduler.request(handle).unwrap().scheduled_consumed, start + 6);
    for (plan, fence) in [(&first, first_fence), (&second, second_fence)] {
        scheduler.advance_to(scheduler.submissions[&fence].expected_finish_ns).unwrap();
        let records = packed_completion_records(&scheduler, plan, fence, 2);
        scheduler.complete_packed_round(fence, &records, gpu_time(MS), &[vec![0.5; 15]]).unwrap();
    }
    let tail = scheduler.plan().unwrap();
    assert_eq!((tail.token_capacity, tail.lanes[0].tokens), (8, 3));
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&tail, fence).unwrap();
    assert!(scheduler.plan().is_none());
    let records = packed_completion_records(&scheduler, &tail, fence, 2);
    scheduler.complete_packed_round(fence, &records, gpu_time(MS), &[vec![0.5; 15]]).unwrap();
    let request = scheduler.request(handle).unwrap();
    assert_eq!(request.generated_tokens, request.max_new_tokens);
    assert_eq!(request.pending, 0);
}

#[test]
fn pending_packed_context_bound_keeps_full_execution_prefix_inside_the_context() {
    let mut scheduler = single_lane_packed_engine(4);
    scheduler.limits.max_sequence_tokens = 576;
    scheduler.capabilities.draft_pages_per_request = 2;
    let handle = add(&mut scheduler, 5, 568, 8);
    ready(&mut scheduler, &[handle]);
    let first = scheduler.plan().unwrap();
    assert_eq!((first.token_capacity, first.lanes[0].tokens), (8, 7));
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    assert_eq!(scheduler.request(handle).unwrap().scheduled_consumed, 571);
    let second = scheduler.plan().unwrap();
    assert_eq!((second.token_capacity, second.lanes[0].start_position, second.lanes[0].tokens), (8, 571, 4));
    assert!(second.lanes[0].start_position + second.lanes[0].tokens as u64 <= 576);
    scheduler.commit(&second, Fence(first_fence.0 + 1)).unwrap();
    assert_eq!(scheduler.request(handle).unwrap().scheduled_consumed, 574);
}

#[test]
fn pending_packed_advance_keeps_full_page_and_draft_storage_fenced() {
    let mut scheduler = single_lane_packed_engine(4);
    scheduler.capabilities.draft_pages_per_request = 2;
    let handle = add(&mut scheduler, 5, 64, 10);
    ready(&mut scheduler, &[handle]);
    let first = scheduler.plan().unwrap();
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    let live = scheduler.request(handle).unwrap();
    let prefix_pages = live.prefix_tokens as usize / 4;
    let first_touch = first.lanes[0].start_position as usize + first.lanes[0].tokens;
    assert_eq!(live.private_pages.len(), first_touch.div_ceil(4) - prefix_pages + 2);
    assert!(live.scheduled_consumed < first_touch as u64);
    let second = scheduler.plan().unwrap();
    let second_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&second, second_fence).unwrap();
    let second_touch = second.lanes[0].start_position as usize + second.lanes[0].tokens;
    let expected_private = second_touch.div_ceil(4) - prefix_pages + 2;
    assert_eq!(scheduler.request(handle).unwrap().private_pages.len(), expected_private);
    let records = packed_completion_records(&scheduler, &first, first_fence, 0);
    scheduler.complete_packed_round(first_fence, &records, gpu_time(MS), &[vec![0.5; 15]]).unwrap();
    let live = scheduler.request(handle).unwrap();
    assert_eq!(live.scheduled_consumed, live.consumed_tokens + 3);
    assert_eq!(live.private_pages.len(), expected_private);
    let records = packed_completion_records(&scheduler, &second, second_fence, 2);
    let held = live.private_pages.len() + live.reserved_pages.len();
    let free = scheduler.free_pages.len();
    scheduler.cancel(handle).unwrap();
    assert_eq!(scheduler.free_pages.len(), free);
    scheduler.complete_packed_round(second_fence, &records, gpu_time(MS), &[vec![0.5; 15]]).unwrap();
    assert_eq!(scheduler.free_pages.len(), free + held);
}

#[test]
fn sixteen_wide_round_commits_fifteen_drafts_and_respects_output_limit() {
    for remaining in [1usize, 8, 16] {
        let mut s = engine(1, false);
        s.enable_speculation(&[1, 8, 16]).unwrap();
        s.fixed_speculative_width(Some(16)).unwrap();
        let mut graph = super::tests::duration_graphs(1).into_iter()
            .find(|g| g.kind == GraphKind::Speculative && g.token_capacity == 8).unwrap();
        graph.token_capacity = 16;
        graph.draft_tokens = 15;
        graph.packed_token_capacity = 16;
        let mut graphs = super::tests::duration_graphs(1);
        graphs.push(graph);
        s.measured_graph_durations(&graphs).unwrap();
        let handle = add(&mut s, 1, 64, (remaining + 1) as u32);
        ready(&mut s, &[handle]);
        let plan = s.plan().unwrap();
        assert_eq!(plan.token_capacity, 16);
        assert_eq!(plan.lanes[0].tokens, remaining);
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        let mut records = completion_records(&s, &plan, fence, 15);
        records[handle.slot as usize].vector.as_mut().unwrap().offered_drafts = (remaining - 1) as i64;
        s.complete(fence, &records, gpu_time(MS)).unwrap();
        assert_eq!(s.request(handle).unwrap().generated_tokens, (remaining + 1) as u32);
    }
}

#[test]
fn fixed_host_prefixes_preserve_lengths_above_255() {
    let fixture = engine(1, false);
    let mut capabilities = fixture.capabilities.clone();
    capabilities.completion_token_capacity = 257;
    let mut scheduler = RequestScheduler::new([0; 32], fixture.limits.clone(), capabilities).unwrap();
    scheduler.enable_speculation(&[1, 257]).unwrap();
    scheduler.fixed_speculative_width(Some(257)).unwrap();
    let graphs = vec![crate::execution::GraphDescriptor {
        tuned_bindings: vec![], confidence_width: 0, name: "speculative-b1-d256-w257-p257".into(),
        kind: GraphKind::Speculative, sampling_mode: SamplingMode::General, draft_tokens: 256,
        handle: 1, batch_capacity: 1, token_capacity: 257, packed_token_capacity: 257,
        prefill_capacity: 0, estimated_duration_ns: MS, input_bindings: vec![],
    }];
    scheduler.measured_graph_durations(&graphs).unwrap();
    let handles = fixed_host_requests(&mut scheduler, &[257]);
    let plan = scheduler.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Speculative);
    assert_eq!(plan.lanes[0].request, handles[0]);
    assert_eq!(plan.lanes[0].tokens, 257);
    assert_eq!(plan.token_capacity, 257);
}

fn prefill_catalog_engine(
    limits: SchedulerLimits,
    prefill: &[usize],
    terminal: &[usize],
    measured: bool,
    prefill_ns: impl Fn(usize) -> u64,
    terminal_ns: impl Fn(usize) -> u64,
) -> RequestScheduler {
    let mut s = RequestScheduler::new(
        [7; 32],
        limits,
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
        },
    )
    .unwrap();
    s.prefill_graphs(prefill).unwrap();
    s.terminal_prefill_graphs(terminal).unwrap();
    let mut graphs = super::tests::duration_graphs(1);
    graphs.retain(|g| g.kind != GraphKind::Prefill && g.kind != GraphKind::TerminalPrefill);
    for (kind, prefix, base, capacities, duration_ns) in [
        (GraphKind::Prefill, "prefill", 100, prefill, &prefill_ns as &dyn Fn(usize) -> u64),
        (GraphKind::TerminalPrefill, "terminal-prefill", 1000, terminal, &terminal_ns as &dyn Fn(usize) -> u64),
    ] {
        for &capacity in capacities {
            graphs.push(crate::execution::GraphDescriptor {
                tuned_bindings: vec![],
                confidence_width: 0,
                name: format!("{prefix}-{capacity}"),
                kind,
                sampling_mode: SamplingMode::General,
                draft_tokens: 0,
                handle: base + capacity,
                batch_capacity: 1,
                token_capacity: capacity,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: duration_ns(capacity),
                input_bindings: vec![],
            });
        }
    }
    if measured {
        s.measured_graph_durations(&graphs).unwrap();
    } else {
        s.graph_durations(&graphs).unwrap();
    }
    s
}

fn engine_with_terminal_prefill(terminal_capacities: &[usize]) -> RequestScheduler {
    prefill_catalog_engine(
        SchedulerLimits {
            max_active: 1,
            request_slots: 1,
            max_sequence_tokens: 8192,
            prefill_chunk_size: 512,
            pages: 1024,
            snapshots: 256,
        },
        &[64, 128, 256, 512],
        terminal_capacities,
        true,
        |capacity| (capacity as u64 / 64 + 1) * MS,
        |capacity| (capacity as u64 / 64 + 4) * MS,
    )
}

fn run_prefill_sequence(
    s: &mut RequestScheduler,
    handle: RequestHandle,
) -> Vec<(GraphKind, usize, usize)> {
    let init = s.plan().unwrap();
    assert_eq!(init.kind, GraphKind::Init);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&init, fence).unwrap();
    complete(s, &init, fence, 0, false);

    let mut steps = Vec::new();
    loop {
        let plan = s.plan().unwrap();
        if !plan.kind.is_prefill() {
            break;
        }
        steps.push((plan.kind, plan.token_capacity, plan.lanes[0].tokens));
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        complete(s, &plan, fence, 0, false);
        if s.request(handle).unwrap().phase != RequestPhase::Prefill {
            break;
        }
    }
    steps
}

#[test]
fn terminal_prefill_falls_back_to_prefill_when_unavailable() {
    let mut s = engine_with_terminal_prefill(&[]);
    let handle = add(&mut s, 1, 1024, 4);
    let steps = run_prefill_sequence(&mut s, handle);
    assert_eq!(
        steps,
        vec![
            (GraphKind::Prefill, 512, 512),
            (GraphKind::Prefill, 512, 512),
        ]
    );
}

#[test]
fn terminal_prefill_selects_last_chunk_and_protects_small_tail_window() {
    // 1536 = 3 * 512: first two chunks run encoder-only Prefill, final chunk runs TerminalPrefill.
    let mut s = engine_with_terminal_prefill(&[256, 512]);
    let handle = add(&mut s, 1, 1536, 4);
    assert_eq!(
        run_prefill_sequence(&mut s, handle),
        vec![
            (GraphKind::Prefill, 512, 512),
            (GraphKind::Prefill, 512, 512),
            (GraphKind::TerminalPrefill, 512, 512),
        ]
    );

    // 640 = 512 + 128 when TerminalPrefill(512) beats smaller chunks per token:
    // chunk 0 leaves 128 <= window (128), so chunk 0 uses TerminalPrefill(512) to populate
    // the tail SWA state; chunk 1 falls back to Prefill(128) (absent from terminal catalog).
    let mut s = engine_with_terminal_prefill(&[256, 512]);
    set_cost(&mut s, GraphKind::TerminalPrefill, 1, 512, 9 * MS);
    let handle = add(&mut s, 2, 640, 4);
    assert_eq!(
        run_prefill_sequence(&mut s, handle),
        vec![
            (GraphKind::TerminalPrefill, 512, 512),
            (GraphKind::Prefill, 128, 128),
        ]
    );

    // 640 = 512 + 128 when encoder-only Prefill(256) beats TerminalPrefill(512) per token:
    // chunk 0 runs Prefill(256) (leaving 384 > 128), then chunk 1 runs TerminalPrefill(512)
    // (384 > 128 -> fresh SWA boundary). Still never leaves <= 128 tokens after an encoder-only chunk.
    let mut s = engine_with_terminal_prefill(&[256, 512]);
    let handle = add(&mut s, 4, 640, 4);
    assert_eq!(
        run_prefill_sequence(&mut s, handle),
        vec![
            (GraphKind::Prefill, 256, 256),
            (GraphKind::TerminalPrefill, 512, 384),
        ]
    );

    // 641 = 512 + 129: chunk 0 leaves 129 > window (128), so chunk 0 runs encoder-only Prefill;
    // chunk 1 has 129 tokens and runs TerminalPrefill(256) with a fresh SWA replay boundary.
    let mut s = engine_with_terminal_prefill(&[256, 512]);
    let handle = add(&mut s, 3, 641, 4);
    assert_eq!(
        run_prefill_sequence(&mut s, handle),
        vec![
            (GraphKind::Prefill, 512, 512),
            (GraphKind::TerminalPrefill, 256, 129),
        ]
    );
}

#[test]
fn terminal_prefill_runs_at_checkpoint_boundary_cut() {
    let mut s = engine_with_terminal_prefill(&[256, 512]);
    let handle = s
        .admit(RequestSpec {
            prompt: vec![9; 1536],
            message_boundaries: vec![512],
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
        })
        .unwrap();
    let init = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&init, fence).unwrap();
    complete(&mut s, &init, fence, 0, false);

    // Chunk 0 terminates at message boundary 512 -> must run TerminalPrefill before Snapshot.
    let first = s.plan().unwrap();
    assert_eq!((first.kind, first.token_capacity, first.lanes[0].tokens), (GraphKind::TerminalPrefill, 512, 512));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    complete(&mut s, &first, fence, 0, false);

    let snap = s.plan().unwrap();
    assert_eq!(snap.kind, GraphKind::Snapshot);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&snap, fence).unwrap();
    complete(&mut s, &snap, fence, 0, false);

    // Chunk 1 (512..1024) has 512 remaining > 128 -> encoder-only Prefill.
    let second = s.plan().unwrap();
    assert_eq!((second.kind, second.token_capacity, second.lanes[0].tokens), (GraphKind::Prefill, 512, 512));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&second, fence).unwrap();
    complete(&mut s, &second, fence, 0, false);

    // Chunk 2 (1024..1536) is the terminal prompt chunk -> TerminalPrefill.
    let third = s.plan().unwrap();
    assert_eq!((third.kind, third.token_capacity, third.lanes[0].tokens), (GraphKind::TerminalPrefill, 512, 512));
    assert_eq!(third.lanes[0].request, handle);
}

#[test]
fn terminal_prefill_rejects_invalid_capacities_and_post_admission_registration() {
    let mut s = engine(1, false);
    assert!(s.terminal_prefill_graphs(&[0]).is_err());
    assert!(s.terminal_prefill_graphs(&[100]).is_err());
    assert!(s.terminal_prefill_graphs(&[256, 256]).is_err());
    assert!(s.terminal_prefill_graphs(&[1024]).is_err());
    s.terminal_prefill_graphs(&[256, 512]).unwrap();
    let _ = add(&mut s, 1, 64, 1);
    assert!(s.terminal_prefill_graphs(&[512]).is_err());
}

#[test]
fn terminal_prefill_rebases_service_price_when_rate_drops_from_intermediate_prefill() {
    let mut s = engine_with_terminal_prefill(&[256, 512]);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 10 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 128, 8 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 256, 8 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 512, 10 * MS);
    set_cost(&mut s, GraphKind::TerminalPrefill, 1, 256, 80 * MS);
    set_cost(&mut s, GraphKind::TerminalPrefill, 1, 512, 100 * MS);
    let prompt = add(&mut s, 1, 641, 16);
    let init = s.plan().unwrap();
    let init_fence = Fence(s.submitted.0 + 1);
    s.commit(&init, init_fence).unwrap();
    complete(&mut s, &init, init_fence, 0, false);

    // Run one fast intermediate Prefill chunk (512 tokens in 10 ms => 51.2 tok/ms).
    let first = s.plan().unwrap();
    assert_eq!((first.kind, first.token_capacity), (GraphKind::Prefill, 512));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    s.advance_to(s.now_ns + 10 * MS).unwrap();
    complete_timed(&mut s, &first, fence, 0, true, gpu_time(10 * MS));

    // 129 tokens remain (> window 128), so TerminalPrefill(256) is required
    // (130 useful tokens in 80 ms => 1.625 tok/ms, >31x slower than intermediate Prefill).
    // Rebased prefill_token price must preserve normalized GPU-time share.
    let (values, _, scale) = s.lane_values(0);
    let unscaled_prefill_price = values[prompt.slot as usize].prefill_token * scale.exp();
    let expected = 1.0 + s.policy.token_fairness / (130.0 / 80.0);
    assert!(
        (unscaled_prefill_price - expected).abs() < 1e-6,
        "terminal prefill price should rebase to terminal feasible rate: got {unscaled_prefill_price}, expected {expected}"
    );

    // Completing TerminalPrefill moves through any prompt Snapshot to Decode and clears prefill_rate.
    let terminal = s.plan().unwrap();
    assert_eq!(
        (terminal.kind, terminal.token_capacity),
        (GraphKind::TerminalPrefill, 256)
    );
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&terminal, fence).unwrap();
    s.advance_to(s.now_ns + 80 * MS).unwrap();
    complete_timed(&mut s, &terminal, fence, 1, true, gpu_time(80 * MS));
    if s.request(prompt).unwrap().phase == RequestPhase::Snapshot {
        let snap = s.plan().unwrap();
        assert_eq!(snap.kind, GraphKind::Snapshot);
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&snap, fence).unwrap();
        complete(&mut s, &snap, fence, 0, false);
    }
    assert_eq!(s.request(prompt).unwrap().phase, RequestPhase::Decode);
    let decode = s.plan().unwrap();
    assert_eq!(decode.kind, GraphKind::Decode);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&decode, fence).unwrap();
    assert!(s.request(prompt).unwrap().accounting.service.prefill_rate.is_none());
}

#[test]
fn deferred_prefill_finish_early_skips_incomplete_terminal_snapshot() {
    let mut s = engine_with_terminal_prefill(&[256, 512]);
    let handle = add(&mut s, 1, 1536, 4);
    let init = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&init, fence).unwrap();
    complete(&mut s, &init, fence, 0, false);

    // Chunk 0 runs non-terminal Prefill(512), leaving deferred continuation state.
    let first = s.plan().unwrap();
    assert_eq!((first.kind, first.token_capacity), (GraphKind::Prefill, 512));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    assert!(s.request(handle).unwrap().deferred_prefill);
    complete(&mut s, &first, fence, 0, false);
    assert!(s.request(handle).unwrap().deferred_prefill);

    // Ending early during deferred prefill must not retain a snapshot of incomplete state.
    s.finish_early(handle, false).unwrap();
    let request = s.request(handle).unwrap();
    assert_eq!(request.phase, RequestPhase::Finishing);
    assert!(request.terminal_snapshot.is_none());
    assert!(s.finish(handle).unwrap().is_none());

    // After TerminalPrefill completes, deferred state clears and finish_early retains a snapshot.
    let second = add(&mut s, 2, 1024, 4);
    let init = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&init, fence).unwrap();
    complete(&mut s, &init, fence, 0, false);
    for expected in [GraphKind::Prefill, GraphKind::TerminalPrefill] {
        let plan = s.plan().unwrap();
        assert_eq!((plan.kind, plan.token_capacity), (expected, 512));
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        complete(
            &mut s,
            &plan,
            fence,
            usize::from(expected == GraphKind::TerminalPrefill),
            false,
        );
    }
    assert!(!s.request(second).unwrap().deferred_prefill);
    s.finish_early(second, false).unwrap();
    let request = s.request(second).unwrap();
    assert_eq!(request.phase, RequestPhase::Snapshot);
    assert!(request.terminal_snapshot.is_some());
}

#[test]
fn deferred_prefill_requires_terminal_prefill_for_small_cuts_refresh_and_decode() {
    // Only capacity 512 has a TerminalPrefill graph (window = 256).
    let mut s = engine_with_terminal_prefill(&[512]);
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 10 * MS);
    let handle = s
        .admit(RequestSpec {
            prompt: vec![5; 1024],
            message_boundaries: vec![768, 1024],
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
        })
        .unwrap();
    initialize(&mut s, handle);

    // Chunk 0 (0..512) skips the expensive 768 cut and runs non-terminal Prefill(512).
    let first = s.plan().unwrap();
    assert_eq!(
        (first.kind, first.token_capacity, first.lanes[0].tokens),
        (GraphKind::Prefill, 512, 512)
    );
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    complete(&mut s, &first, fence, 0, false);
    assert!(s.request(handle).unwrap().deferred_prefill);
    assert!(s.allocate_terminal_capture(handle).unwrap().is_none());

    // Make Prefill(256) stale + refresh-ready while keeping Snapshot fresh and cheap so 768
    // becomes a cut (256 remaining, outside the terminal catalog [512]) and RefreshStart would
    // pick Prefill(256) if deferred_prefill were ignored.
    s.advance_to(s.now_ns + 60_000 * MS).unwrap();
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, MS / 10);
    s.refresh.credit_ns = (100 * MS) as f64;

    let second = s.plan().unwrap();
    assert_eq!(
        (second.kind, second.token_capacity, second.lanes[0].tokens),
        (GraphKind::TerminalPrefill, 512, 256),
        "deferred_prefill must force TerminalPrefill even for a 256-token cut and stale Prefill(256)"
    );
    assert!(!matches!(second.origin, PlanOrigin::RefreshStart(_)));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&second, fence).unwrap();
    // Completing TerminalPrefill clears deferred_prefill before the message Snapshot runs.
    complete(&mut s, &second, fence, 0, false);
    assert!(!s.request(handle).unwrap().deferred_prefill);
    assert_eq!(s.request(handle).unwrap().phase, RequestPhase::Snapshot);

    let snap = s.plan().unwrap();
    assert_eq!(snap.kind, GraphKind::Snapshot);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&snap, fence).unwrap();
    complete(&mut s, &snap, fence, 0, false);

    // The remaining 256 tokens now run with deferred_prefill cleared (so RefreshStart may select
    // a smaller Prefill capacity) and enter Decode without deferred_prefill stuck true.
    while s.request(handle).unwrap().phase != RequestPhase::Decode {
        let step = s.plan().unwrap();
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&step, fence).unwrap();
        let emitted = usize::from(
            step.kind.is_prefill()
                && step.lanes[0].start_position + step.lanes[0].tokens as u64 == 1024,
        );
        complete_timed(&mut s, &step, fence, emitted, false, gpu_time(MS));
    }
    let request = s.request(handle).unwrap();
    assert_eq!(request.phase, RequestPhase::Decode);
    assert!(!request.deferred_prefill);
}

#[test]
fn mixed_graphs_excluded_for_deferred_prefill_and_prompt_logprobs() {
    let mut s = engine(2, false);
    s.prefill_graphs(&[64, 128, 256, 512]).unwrap();
    s.terminal_prefill_graphs(&[256, 512]).unwrap();
    s.scored_prefill_graphs(&[64, 128, 256, 512]).unwrap();
    s.mixed_graphs(&[(2, 1, 512)]).unwrap();
    let mut graphs = super::tests::duration_graphs(2);
    graphs.retain(|g| g.kind != GraphKind::Prefill);
    for &capacity in &[64usize, 128, 256, 512] {
        graphs.push(crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 0,
            name: format!("prefill-{capacity}"),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            draft_tokens: 0,
            handle: 100 + capacity,
            batch_capacity: 1,
            token_capacity: capacity,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: (capacity as u64 / 64 + 1) * MS,
            input_bindings: vec![],
        });
        graphs.push(crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 0,
            name: format!("scored-prefill-{capacity}"),
            kind: GraphKind::ScoredPrefill,
            sampling_mode: SamplingMode::General,
            draft_tokens: 0,
            handle: 200 + capacity,
            batch_capacity: 1,
            token_capacity: capacity,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 20 * MS,
            input_bindings: vec![],
        });
    }
    for &capacity in &[256usize, 512] {
        graphs.push(crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 0,
            name: format!("terminal-prefill-{capacity}"),
            kind: GraphKind::TerminalPrefill,
            sampling_mode: SamplingMode::General,
            draft_tokens: 0,
            handle: 1000 + capacity,
            batch_capacity: 1,
            token_capacity: capacity,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 40 * MS,
            input_bindings: vec![],
        });
    }
    graphs.push(crate::execution::GraphDescriptor {
        tuned_bindings: vec![],
        confidence_width: 0,
        name: "mixed-2-1-512".into(),
        kind: GraphKind::Mixed,
        sampling_mode: SamplingMode::General,
        draft_tokens: 0,
        handle: 2000,
        batch_capacity: 2,
        token_capacity: 1,
        packed_token_capacity: 0,
        prefill_capacity: 512,
        estimated_duration_ns: MS,
        input_bindings: vec![],
    });
    s.measured_graph_durations(&graphs).unwrap();
    s.configure_policy(PolicyConfig {
        decode_rate_floor_tok_s: 0.0,
        ..Default::default()
    })
    .unwrap();

    // 1. prompt_logprobs requests exclude fast Mixed durations (1 ms) and price only ScoredPrefill (20 ms).
    let scored = s
        .admit(RequestSpec {
            prompt: vec![7; 512],
            message_boundaries: vec![],
            conditioning: vec![],
            max_new_tokens: 1,
            grammar_constrained: false,
            prompt_logprobs: true,
            growable_output: false,
        })
        .unwrap();
    let (scored_rate, _) = s.service_rates(s.request(scored).unwrap());
    let expected_scored_rate = 513.0 / 20.0;
    assert!(
        (scored_rate.unwrap() - expected_scored_rate).abs() < 1e-9,
        "prompt_logprobs service rate must exclude Mixed: got {scored_rate:?}, expected {expected_scored_rate}"
    );
    s.cancel(scored).unwrap();

    // 2. A deferred-prefill request excludes Mixed in service_rates and candidate generation.
    let decoder = add(&mut s, 10, 64, 8);
    let init = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&init, fence).unwrap();
    complete(&mut s, &init, fence, 0, false);
    let pre = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&pre, fence).unwrap();
    complete(&mut s, &pre, fence, 1, false);
    if s.request(decoder).unwrap().phase == RequestPhase::Snapshot {
        let snap = s.plan().unwrap();
        assert_eq!(snap.kind, GraphKind::Snapshot);
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&snap, fence).unwrap();
        complete(&mut s, &snap, fence, 0, false);
    }
    assert_eq!(s.request(decoder).unwrap().phase, RequestPhase::Decode);

    let deferred = add(&mut s, 20, 1024, 4);
    let init = s.phase_plan(GraphKind::Init, Some(deferred));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&init, fence).unwrap();
    complete(&mut s, &init, fence, 0, false);

    // Run non-terminal Prefill(512) to enter deferred_prefill state with 512 tokens remaining.
    let first = s.phase_plan(GraphKind::Prefill, Some(deferred));
    assert_eq!((first.kind, first.token_capacity), (GraphKind::Prefill, 512));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    complete(&mut s, &first, fence, 0, false);
    assert!(s.request(deferred).unwrap().deferred_prefill);

    // service_rates must use TerminalPrefill(512) (40 ms => 513/40), not Mixed (1 ms => 513/1).
    let (deferred_rate, _) = s.service_rates(s.request(deferred).unwrap());
    let expected_deferred_rate = 513.0 / 40.0;
    assert!(
        (deferred_rate.unwrap() - expected_deferred_rate).abs() < 1e-9,
        "deferred prefill service rate must exclude Mixed: got {deferred_rate:?}, expected {expected_deferred_rate}"
    );

    // mixed_candidates must not pair the deferred-prefill request into a Mixed step.
    let (values, age_price, _) = s.lane_values(0);
    let mut mixed_out = Vec::new();
    s.mixed_candidates(&mut mixed_out, &values, age_price, false);
    assert!(
        mixed_out
            .iter()
            .all(|candidate| candidate.prefill_slot != Some(deferred.slot as usize)),
        "deferred prefill request must not appear as a Mixed prefill lane"
    );
}

#[test]
fn short_prefill_tail_caps_service_price_on_decode_transition() {
    let mut s = engine(4, true);
    let caps = [128usize, 256, 512];
    s.prefill_graphs(&caps).unwrap();
    s.terminal_prefill_graphs(&caps).unwrap();
    let mut graphs = super::tests::duration_graphs(4);
    let terminal: Vec<_> = graphs
        .iter()
        .filter(|g| g.kind == GraphKind::Prefill && caps.contains(&g.token_capacity))
        .cloned()
        .map(|mut g| {
            g.kind = GraphKind::TerminalPrefill;
            g.name = format!("terminal-{}", g.token_capacity);
            g
        })
        .collect();
    graphs.extend(terminal);
    s.measured_graph_durations(&graphs).unwrap();
    for batch in [1usize, 2, 4] {
        set_cost(&mut s, GraphKind::Init, batch, 1, MS);
        set_cost(&mut s, GraphKind::Snapshot, batch, 1, 2 * MS);
        for &w in &[1usize, 2, 4, 8] {
            set_cost(&mut s, GraphKind::Speculative, batch, w, 8 * MS);
        }
    }
    set_cost(&mut s, GraphKind::TerminalPrefill, 1, 128, 25 * MS);
    let mut sp = super::tests::spec(30, 64);
    sp.message_boundaries = vec![28];
    let handle = s.admit(sp).unwrap();
    initialize(&mut s, handle);
    // Run 0..28 anchor chunk, anchor snapshot, and 2-token tail (3 useful tokens in 25 ms = 0.12 tok/ms).
    for _ in 0..3 {
        let plan = s.plan().unwrap();
        let dt = plan.estimated_duration_ns();
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        s.advance_to(s.now_ns + dt).unwrap();
        let mut records = completion_records(&s, &plan, fence, 0);
        if plan.kind == GraphKind::TerminalPrefill {
            let r = s.request(handle).unwrap();
            let lane = &plan.lanes[0];
            let end = lane.start_position + lane.tokens as u64;
            let emitted = u32::from(end == r.prompt_tokens as u64);
            records[handle.slot as usize].consumed_tokens = end as i64;
            records[handle.slot as usize].generated_tokens = (r.generated_tokens + emitted) as i64;
            records[handle.slot as usize].token_id = if emitted > 0 { 99 } else { -1 };
            records[handle.slot as usize].status = 1;
        }
        let out = s.complete(fence, &records, gpu_time(dt)).unwrap();
        for tok in out {
            s.published_output(tok.request, fence).unwrap();
        }
    }
    let req = s.request(handle).unwrap();
    assert_eq!(req.phase, RequestPhase::Decode);
    assert!(req.accounting.service.prefill_rate.is_some());
    let (decode_rate, _) = s.service_rates(req);
    let decode_rate = decode_rate.unwrap();
    assert!(
        decode_rate > 0.12,
        "decode feasible rate should exceed 2-token padded tail rate"
    );
    // lane_values must cap upward rate jumps before the first decode commit.
    let (values, _, scale) = s.lane_values(0);
    let unscaled_token_price = (values[handle.slot as usize].output_token
        - s.policy.output_token_value * (-scale).exp())
        * scale.exp();
    let normalized_share = unscaled_token_price * decode_rate;
    assert!(
        normalized_share <= s.policy.token_fairness + 1e-6,
        "lane_values decode transition must not inflate normalized token share: got {normalized_share}, limit {}",
        s.policy.token_fairness
    );

    // Committing the first decode step rebases upward in service_participants and clears prefill_rate.
    let decode_plan = s.plan().unwrap();
    assert_eq!(decode_plan.kind, GraphKind::Speculative);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&decode_plan, fence).unwrap();
    assert!(s.request(handle).unwrap().accounting.service.prefill_rate.is_none());
    let (post_values, _, post_scale) = s.lane_values(0);
    let post_unscaled_price = (post_values[handle.slot as usize].output_token
        - s.policy.output_token_value * (-post_scale).exp())
        * post_scale.exp();
    let post_normalized_share = post_unscaled_price * decode_rate;
    assert!(
        post_normalized_share <= s.policy.token_fairness + 1e-6,
        "service_participants decode transition must not inflate normalized token share: got {post_normalized_share}, limit {}",
        s.policy.token_fairness
    );
}

#[test]
fn gpu_confidence_calibration_corrects_overconfident_forecasts_for_binary_and_survival_paths() {
    for use_survival in [false, true] {
        let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
        let handle = add(&mut scheduler, 1, 64, 512);
        ready(&mut scheduler, &[handle]);
        let slots = scheduler.limits.request_capacity();
        // GPU confidence claims 0.95 per draft step, while realized survival drops sharply after depth 0.
        for _ in 0..32 {
            let plan = scheduler.plan().unwrap();
            let fence = Fence(scheduler.submitted.0 + 1);
            scheduler.commit(&plan, fence).unwrap();
            let mut records = completion_records(&scheduler, &plan, fence, 1);
            let offered = plan.lanes[0].tokens.saturating_sub(1).min(4);
            records[handle.slot as usize].vector.as_mut().unwrap().offered_drafts = offered as i64;
            let confidence = vec![vec![0.95; 15]; plan.batch_capacity];
            if use_survival {
                let mut surv = vec![vec![-1.0f32; 15]; slots];
                for d in 0..offered {
                    surv[handle.slot as usize][d] = if d == 0 { 0.92 } else { 0.08 };
                }
                scheduler
                    .complete_packed_round_with_survival(fence, &records, gpu_time(MS), &confidence, Some(&surv))
                    .unwrap();
            } else {
                scheduler
                    .complete_packed_round(fence, &records, gpu_time(MS), &confidence)
                    .unwrap();
            }
        }
        let request = scheduler.request(handle).unwrap();
        let curve = scheduler.speculative_curve(request, false);
        assert!(curve[0] > 0.8, "use_survival={use_survival}: depth 0 should stay high, got {:?}", &curve[..4]);
        assert!(curve[1] < 0.25, "use_survival={use_survival}: depth 1 should calibrate down, got {:?}", &curve[..4]);
        assert!(curve[2] <= curve[1], "calibrated curve must stay nonincreasing, got {:?}", &curve[..4]);
    }
}

#[test]
fn gpu_confidence_calibration_keeps_calibrated_drafter_near_unity() {
    let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let handle = add(&mut scheduler, 1, 64, 512);
    ready(&mut scheduler, &[handle]);
    let slots = scheduler.limits.request_capacity();
    let per_step = 0.8f32;
    for _ in 0..32 {
        let plan = scheduler.plan().unwrap();
        let fence = Fence(scheduler.submitted.0 + 1);
        scheduler.commit(&plan, fence).unwrap();
        let mut records = completion_records(&scheduler, &plan, fence, 1);
        let offered = plan.lanes[0].tokens.saturating_sub(1).min(4);
        records[handle.slot as usize].vector.as_mut().unwrap().offered_drafts = offered as i64;
        let mut surv = vec![vec![-1.0f32; 15]; slots];
        let mut prefix = 1.0f32;
        for d in 0..offered {
            prefix *= per_step;
            surv[handle.slot as usize][d] = prefix;
        }
        scheduler
            .complete_packed_round_with_survival(
                fence, &records, gpu_time(MS), &vec![vec![per_step; 15]; plan.batch_capacity], Some(&surv),
            )
            .unwrap();
    }
    for d in 0..4 {
        let f = scheduler.forecasts.calibration_factor(d);
        assert!((f - 1.0).abs() < 0.03, "calibrated drafter factor at depth {d} drifted: {f}");
    }
}

#[test]
fn gpu_confidence_calibration_isolates_two_lane_observations() {
    let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let a = add(&mut scheduler, 1, 64, 512);
    let b = add(&mut scheduler, 2, 64, 512);
    ready(&mut scheduler, &[a, b]);
    let slots = scheduler.limits.request_capacity();
    for _ in 0..24 {
        let plan = scheduler.plan().unwrap();
        let fence = Fence(scheduler.submitted.0 + 1);
        scheduler.commit(&plan, fence).unwrap();
        let mut records = completion_records(&scheduler, &plan, fence, 1);
        let mut surv = vec![vec![-1.0f32; 15]; slots];
        let mut confidence = vec![vec![0.8f32; 15]; plan.batch_capacity];
        let mut remaining = plan.packed_token_capacity.saturating_sub(plan.lanes.len());
        for (row, lane) in plan.lanes.iter().enumerate() {
            let max_off = lane.tokens.saturating_sub(1).min(remaining);
            let offered = if row == 0 { max_off.min(2) } else { max_off.min(1) };
            remaining = remaining.saturating_sub(offered);
            let emitted = (offered.min(1) + 1) as i64;
            {
                let vec = records[lane.request.slot as usize].vector.as_mut().unwrap();
                vec.offered_drafts = offered as i64;
                vec.accepted_drafts = offered.min(1) as i64;
                vec.emitted_count = emitted;
            }
            records[lane.request.slot as usize].generated_tokens =
                scheduler.request(lane.request).unwrap().generated_tokens as i64 + emitted;
            records[lane.request.slot as usize].consumed_tokens =
                scheduler.request(lane.request).unwrap().consumed_tokens as i64 + emitted;
            confidence[row] = vec![if row == 0 { 0.9 } else { 0.5 }; 15];
            for d in 0..offered {
                surv[lane.request.slot as usize][d] = if d == 0 {
                    if row == 0 { 0.9 } else { 0.5 }
                } else {
                    0.1
                };
            }
        }
        scheduler
            .complete_packed_round_with_survival(fence, &records, gpu_time(MS), &confidence, Some(&surv))
            .unwrap();
    }
    // Depth 0 matched predictions on both lanes (~1.0); depth 1 was only offered on lane 0 with 0.1 vs 0.81.
    assert!((scheduler.forecasts.calibration_factor(0) - 1.0).abs() < 0.05);
    assert!(scheduler.forecasts.calibration_factor(1) < 0.35);
}

#[test]
fn gpu_confidence_per_step_calibration_recovers_underconfident_and_unobserved_depths() {
    // Case 1: Underconfident per-step proxy (e.g. Simpson index 0.45 vs true conditional 0.80).
    // Cumulative ratio at depth 4 is (0.80/0.45)^5 = 17.8, which a cumulative 2x clamp would crush.
    let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let handle = add(&mut scheduler, 1, 64, 1024);
    ready(&mut scheduler, &[handle]);
    let slots = scheduler.limits.request_capacity();
    for _ in 0..32 {
        let plan = scheduler.plan().unwrap();
        let fence = Fence(scheduler.submitted.0 + 1);
        scheduler.commit(&plan, fence).unwrap();
        let mut records = completion_records(&scheduler, &plan, fence, 1);
        let offered = plan.lanes[0].tokens.saturating_sub(1).min(plan.packed_token_capacity.saturating_sub(1));
        records[handle.slot as usize].vector.as_mut().unwrap().offered_drafts = offered as i64;
        let confidence = vec![vec![0.45f32; 15]; plan.batch_capacity];
        let mut surv = vec![vec![-1.0f32; 15]; slots];
        let mut prefix = 1.0f32;
        for d in 0..offered {
            prefix *= 0.80;
            surv[handle.slot as usize][d] = prefix;
        }
        scheduler
            .complete_packed_round_with_survival(fence, &records, gpu_time(MS), &confidence, Some(&surv))
            .unwrap();
    }
    let curve = scheduler.speculative_curve(scheduler.request(handle).unwrap(), false);
    assert!(curve[0] > 0.72, "depth 0 should calibrate up to ~0.80, got {:?}", &curve[..5]);
    assert!(curve[3] > 0.32, "depth 3 should calibrate up to ~0.41 without cumulative clamp collapse, got {:?}", &curve[..5]);

    // Case 2: Overconfident drafter verified only through depth 1 (offered=2). Unobserved deeper
    // steps inherit the deepest verified per-step factor instead of defaulting to unity.
    let mut shallow = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let req = add(&mut shallow, 1, 64, 1024);
    ready(&mut shallow, &[req]);
    for _ in 0..32 {
        let plan = shallow.plan().unwrap();
        let fence = Fence(shallow.submitted.0 + 1);
        shallow.commit(&plan, fence).unwrap();
        let mut records = completion_records(&shallow, &plan, fence, 1);
        let offered = plan.lanes[0].tokens.saturating_sub(1).min(2);
        records[req.slot as usize].vector.as_mut().unwrap().offered_drafts = offered as i64;
        let confidence = vec![vec![0.85f32; 15]; plan.batch_capacity];
        let mut surv = vec![vec![-1.0f32; 15]; slots];
        let mut prefix = 1.0f32;
        for d in 0..offered {
            prefix *= 0.55;
            surv[req.slot as usize][d] = prefix;
        }
        shallow
            .complete_packed_round_with_survival(fence, &records, gpu_time(MS), &confidence, Some(&surv))
            .unwrap();
    }
    let shallow_curve = shallow.speculative_curve(shallow.request(req).unwrap(), false);
    assert!(shallow_curve[1] < 0.36, "verified depth 1 should be ~0.30, got {:?}", &shallow_curve[..5]);
    assert!(shallow_curve[2] < 0.22, "unobserved depth 2 must inherit per-step calibration (~0.17), got {:?}", &shallow_curve[..5]);
    assert!(shallow_curve[3] < 0.14, "unobserved depth 3 must inherit per-step calibration (~0.09), got {:?}", &shallow_curve[..5]);
}

#[test]
fn gpu_allocation_surplus_invariants_and_within_request_variance() {
    // 1. Pure between-request heterogeneity (zero step-to-step variance): actual == forecast => factor == 1.0.
    let mut forecasts = rounds::Forecasts::new(8);
    let easy = vec![0.95f32, 0.90, 0.85, 0.80, 0.72, 0.65, 0.58];
    let hard = vec![0.35f32, 0.10, 0.02, 0.0, 0.0, 0.0, 0.0];
    for i in 0..32 {
        let curve = if i % 2 == 0 { easy.clone() } else { hard.clone() };
        forecasts.observe_surplus(curve.clone(), curve);
    }
    let table = forecasts.surplus_table(7).unwrap();
    for lanes in [1, 2, 8, 16, 32] {
        for budget in [0, lanes, 2 * lanes, 4 * lanes, 7 * lanes] {
            let f = table.factor(lanes, budget, 1.0);
            assert!((f - 1.0).abs() < 1e-9, "heterogeneity-only must stay 1.0 (lanes={lanes} budget={budget}): {f}");
        }
    }

    // 2. Pure level shift (constant multiple, zero variance): factor == 1.0 everywhere.
    let mut shifted = rounds::Forecasts::new(8);
    for _ in 0..16 {
        shifted.observe_surplus(
            vec![0.80, 0.60, 0.40, 0.24, 0.12, 0.06, 0.02],
            vec![0.40, 0.30, 0.20, 0.12, 0.06, 0.03, 0.01],
        );
    }
    let shifted_table = shifted.surplus_table(7).unwrap();
    assert!((shifted_table.factor(16, 32, 1.0) - 1.0).abs() < 1e-9);

    // 3. Real within-request step-to-step burstiness: easy & hard steps share the same time-averaged forecast.
    let mut bursty = rounds::Forecasts::new(8);
    let mean: Vec<f32> = easy.iter().zip(&hard).map(|(a, b)| 0.5 * (a + b)).collect();
    for i in 0..64 {
        let actual = if i % 2 == 0 { easy.clone() } else { hard.clone() };
        bursty.observe_surplus(actual, mean.clone());
    }
    let bursty_table = bursty.surplus_table(7).unwrap();
    assert_eq!(bursty_table.factor(1, 2, 1.0), 1.0, "single lane has no cross-lane cherry-picking");
    assert_eq!(bursty_table.factor(16, 16 * 7, 1.0), 1.0, "uncrowded shape has no cherry-picking surplus");
    let packed_f = bursty_table.factor(16, 32, 1.0);
    assert!(packed_f > 1.25 && packed_f < 1.60, "expected strong positive surplus at B=16, r=2, got {packed_f}");
    let alpha06_f = bursty_table.factor(16, 32, 0.6);
    assert!(alpha06_f > 1.0 && alpha06_f < packed_f, "smaller alpha should naturally reduce surplus: {alpha06_f} vs {packed_f}");
}

#[test]
fn gpu_allocation_surplus_rescues_packed_speculative_at_alpha_one_and_falls_back_when_broken() {
    let mut scheduler = engine(16, true);
    throughput_only(&mut scheduler);
    let mut graphs = super::tests::duration_graphs(16);
    for g in &mut graphs {
        g.estimated_duration_ns = match (g.kind, g.batch_capacity, g.token_capacity) {
            (GraphKind::Init | GraphKind::Prefill, _, _) => MS,
            (GraphKind::Speculative, 16, 1) => 10 * MS,
            _ => 50 * MS,
        };
    }
    // Add a packed B=16, D=7, W=8, P=48 GPU-allocated graph (22 ms) competing against B=16, W=1 (10 ms).
    graphs.push(crate::execution::GraphDescriptor {
        name: "packed-16x8-p48".into(),
        kind: GraphKind::Speculative,
        sampling_mode: SamplingMode::General,
        handle: graphs.len() + 1,
        batch_capacity: 16,
        draft_tokens: 7,
        token_capacity: 8,
        packed_token_capacity: 48,
        prefill_capacity: 0,
        estimated_duration_ns: 22 * MS,
        confidence_width: 7,
        tuned_bindings: vec![],
        input_bindings: vec![],
    });
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler.capabilities.speculative_allocations =
        vec![(16, 7, 8, 48, crate::execution::PrefixAllocation::Gpu)];
    let handles: Vec<_> = (0..16).map(|i| add(&mut scheduler, i + 1, 64, 512)).collect();
    ready(&mut scheduler, &handles);

    // Mean curve [0.60, 0.47, 0.425, ...]:
    //   without surplus: 16 + 16*(0.60+0.47) = 33.12 tok / 22ms = 1.505 tok/ms < B16xW1 (16 / 10ms = 1.60 tok/ms)
    //   with bursty step-to-step variance (surplus ~1.49x): 16 + 17.12*1.49 = 41.5 tok / 22ms = 1.89 > 1.60
    let easy = vec![0.95f32, 0.90, 0.85, 0.78, 0.70, 0.60, 0.50];
    let hard = vec![0.25f32, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mean: Vec<f32> = easy.iter().zip(&hard).map(|(a, b)| 0.5 * (a + b)).collect();
    scheduler.forecasts.population = mean.clone();
    let without_surplus = scheduler.plan().unwrap();
    assert_eq!((without_surplus.batch_capacity, without_surplus.token_capacity), (16, 1),
        "without variance surplus, mean-only pricing should underprice P=48 below B16xW1");
    for i in 0..64 {
        let actual = if i % 2 == 0 { easy.clone() } else { hard.clone() };
        scheduler.forecasts.observe_surplus(actual, mean.clone());
    }
    let plan = scheduler.plan().unwrap();
    assert_eq!((plan.batch_capacity, plan.token_capacity, plan.packed_token_capacity), (16, 8, 48),
        "order-statistic surplus should select packed B16xW8 P=48 at alpha=1.0");

    // Now simulate a broken drafter (realized survival ~0 despite high predicted confidence):
    // calibration pulls expected drafts near 0, so scheduler must cleanly fall back to W=1.
    for _ in 0..64 {
        for d in 0..7 {
            scheduler.forecasts.observe_calibration(d, 0.0, f64::from(mean[d]));
        }
    }
    let fallback = scheduler.plan().unwrap();
    assert_eq!((fallback.batch_capacity, fallback.token_capacity), (16, 1),
        "broken drafter must fall back cleanly to B16xW1 even with positive surplus history");
}

#[test]
fn gpu_confidence_calibration_is_per_request_and_resists_cross_workload_bleed() {
    let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let slots = scheduler.limits.request_capacity();

    // Simulate a preceding C=32 hard/overconfident workload that depresses global calibration to ~0.50.
    for _ in 0..64 {
        for d in 0..4 {
            scheduler.forecasts.observe_calibration(d, 0.40, 0.80);
        }
    }
    for d in 0..4 {
        assert!(scheduler.forecasts.calibration_factor(d) < 0.55,
            "precondition: global depth {d} should be depressed");
    }

    // Launch two concurrent fresh requests: A is well-calibrated (true f=1.0), B is overconfident (true f=0.5).
    let a = add(&mut scheduler, 1, 64, 1024);
    let b = add(&mut scheduler, 2, 64, 1024);
    ready(&mut scheduler, &[a, b]);

    // Before observing any rounds, fresh requests inherit the global prior (preserving instant broken-drafter safety).
    assert!((scheduler.forecasts.request_calibration_factor(a, 0) - scheduler.forecasts.calibration_factor(0)).abs() < 1e-9);
    assert!((scheduler.forecasts.request_calibration_factor(b, 0) - scheduler.forecasts.calibration_factor(0)).abs() < 1e-9);

    let step_pair = |scheduler: &mut RequestScheduler, max_depth: usize| {
        let plan = scheduler.plan().unwrap();
        let fence = Fence(scheduler.submitted.0 + 1);
        scheduler.commit(&plan, fence).unwrap();
        let mut records = completion_records(scheduler, &plan, fence, 1);
        let mut surv = vec![vec![-1.0f32; 15]; slots];
        let mut confidence = vec![vec![0.85f32; 15]; plan.batch_capacity];
        let mut remaining = plan.packed_token_capacity.saturating_sub(plan.lanes.len());
        for (row, lane) in plan.lanes.iter().enumerate() {
            let offered = lane.tokens.saturating_sub(1).min(max_depth).min(remaining);
            remaining = remaining.saturating_sub(offered);
            let emitted = (offered + 1) as i64;
            {
                let rec = &mut records[lane.request.slot as usize];
                let vec = rec.vector.as_mut().unwrap();
                vec.verification_width = lane.tokens as i64;
                vec.offered_drafts = offered as i64;
                vec.accepted_drafts = offered as i64;
                vec.emitted_count = emitted;
                for idx in 0..emitted as usize {
                    vec.tokens[idx] = 1;
                }
                for idx in emitted as usize..vec.tokens.len() {
                    vec.tokens[idx] = -1;
                }
                rec.token_id = 1;
            }
            records[lane.request.slot as usize].generated_tokens =
                scheduler.request(lane.request).unwrap().generated_tokens as i64 + emitted;
            records[lane.request.slot as usize].consumed_tokens =
                scheduler.request(lane.request).unwrap().consumed_tokens as i64 + emitted;
            confidence[row] = vec![0.85f32; 15];
            let true_scale = if lane.request == a { 1.0f32 } else { 0.5f32 };
            let mut prefix = 1.0f32;
            for d in 0..offered {
                prefix *= 0.85;
                surv[lane.request.slot as usize][d] = prefix * true_scale;
            }
        }
        scheduler
            .complete_packed_round_with_survival(fence, &records, gpu_time(MS), &confidence, Some(&surv))
            .unwrap();
    };

    // Run 20 rounds offering at most depths 0..2 (censoring depth 2).
    for _ in 0..20 {
        step_pair(&mut scheduler, 2);
    }

    // Lane A must escape the depressed global prior AND remain isolated from concurrent overconfident Lane B.
    let a_f0 = scheduler.forecasts.request_calibration_factor(a, 0);
    let b_f0 = scheduler.forecasts.request_calibration_factor(b, 0);
    assert!(a_f0 > 0.90, "well-calibrated lane A should recover near 1.0, got {a_f0}");
    assert!(b_f0 < 0.58, "overconfident lane B should stay near 0.5, got {b_f0}");
    assert!(a_f0 - b_f0 > 0.35, "per-request calibration must isolate heterogeneous lanes: a={a_f0} b={b_f0}");

    // Advance Lane A past 256+ generated tokens while keeping depth 2 censored, then deliver ONE probe at depth 2.
    // Because Lane A's unobserved prior at depth 2 ages with a 128-token half-life, one probe escapes the
    // depressed global prior (>0.78) instead of crawling by 1/32 (~+0.015).
    for _ in 0..90 {
        step_pair(&mut scheduler, 2);
    }
    let before_probe = scheduler.forecasts.request_calibration_factor(a, 2);
    assert!(before_probe < 0.55, "depth 2 was never offered yet, should still reflect prior: {before_probe}");
    step_pair(&mut scheduler, 3);
    let after_probe = scheduler.forecasts.request_calibration_factor(a, 2);
    assert!(after_probe > 0.78, "single probe after aging should rapidly escape censoring trap, got {after_probe}");
}

#[test]
fn gpu_allocation_surplus_supports_width_two_depth_one_and_falls_back_conservatively() {
    // 1. Pure between-request heterogeneity at depth=1 (width=2): factor == 1.0 identically.
    let mut hetero = rounds::Forecasts::new(8);
    for i in 0..32 {
        let v = if i % 2 == 0 { vec![0.95f32] } else { vec![0.25f32] };
        hetero.observe_surplus(v.clone(), v);
    }
    let hetero_table = hetero.surplus_table(1).unwrap();
    assert!((hetero_table.factor(32, 16, 1.0) - 1.0).abs() < 1e-9);

    // 2. Within-request step-to-step burstiness at depth=1 (e.g. crowded B=32, W=2, P=48):
    //    realizes strong surplus at quota=0.5, returns 1.0 at uncrowded quota=1.0 or single lane.
    let mut bursty = rounds::Forecasts::new(8);
    for i in 0..64 {
        let actual = if i % 2 == 0 { vec![0.95f32] } else { vec![0.25f32] };
        bursty.observe_surplus(actual, vec![0.60f32]);
    }
    let table_d1 = bursty.surplus_table(1).unwrap();
    assert_eq!(table_d1.factor(1, 1, 1.0), 1.0);
    assert_eq!(table_d1.factor(32, 32, 1.0), 1.0, "uncrowded B=32xW=2 P=64 has zero surplus");
    let f_w2 = table_d1.factor(32, 16, 1.0);
    assert!(f_w2 > 1.45 && f_w2 < 1.65, "crowded B=32xW=2 P=48 should capture depth-1 Lorenz surplus, got {f_w2}");
    let f_w2_a06 = table_d1.factor(32, 16, 0.6);
    assert!(f_w2_a06 > 1.0 && f_w2_a06 < f_w2);

    // 3. Conservative fallback: when only depth-1 history exists, surplus_table(7) falls back to eff_depth=1
    //    (still pricing quota < 1.0 accurately, and returning 1.0 without extrapolating for quota >= 1.0).
    let fallback_d7 = bursty.surplus_table(7).unwrap();
    assert!((fallback_d7.factor(32, 16, 1.0) - f_w2).abs() < 1e-9);
    assert_eq!(fallback_d7.factor(32, 32, 1.0), 1.0, "must not extrapolate beyond observed eff_depth=1");

    // 4. End-to-end: crowded B=16, D=1, W=2, P=24 (draft_budget=8) beats B=16, W=1 once depth-1 surplus
    //    is populated by completed W=2 rounds.
    let mut scheduler = engine(16, true);
    throughput_only(&mut scheduler);
    let mut graphs = super::tests::duration_graphs(16);
    for g in &mut graphs {
        g.estimated_duration_ns = match (g.kind, g.batch_capacity, g.token_capacity) {
            (GraphKind::Init | GraphKind::Prefill, _, _) => MS,
            (GraphKind::Speculative, 16, 1) => 10 * MS,
            _ => 50 * MS,
        };
    }
    graphs.push(crate::execution::GraphDescriptor {
        name: "packed-16x2-p24".into(),
        kind: GraphKind::Speculative,
        sampling_mode: SamplingMode::General,
        handle: graphs.len() + 1,
        batch_capacity: 16,
        draft_tokens: 1,
        token_capacity: 2,
        packed_token_capacity: 24,
        prefill_capacity: 0,
        estimated_duration_ns: 135 * MS / 10, // 13.5 ms
        confidence_width: 1,
        tuned_bindings: vec![],
        input_bindings: vec![],
    });
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler.capabilities.speculative_allocations =
        vec![(16, 1, 2, 24, crate::execution::PrefixAllocation::Gpu)];
    let handles: Vec<_> = (0..16).map(|i| add(&mut scheduler, i + 1, 64, 512)).collect();
    ready(&mut scheduler, &handles);
    scheduler.forecasts.population = vec![0.60, 0.30, 0.15, 0.08, 0.04, 0.02, 0.01];
    // Without surplus: 16 + 8*0.60 = 20.8 / 13.5ms = 1.54 tok/ms < B16xW1 (16 / 10ms = 1.60 tok/ms).
    let before = scheduler.plan().unwrap();
    assert_eq!((before.batch_capacity, before.token_capacity), (16, 1));
    // With depth-1 surplus (~1.55x): 16 + 4.8*1.55 = 23.44 / 13.5ms = 1.74 > 1.60.
    for i in 0..32 {
        let actual = if i % 2 == 0 { vec![0.95f32] } else { vec![0.25f32] };
        scheduler.forecasts.observe_surplus(actual, vec![0.60f32]);
    }
    let after = scheduler.plan().unwrap();
    assert_eq!((after.batch_capacity, after.token_capacity, after.packed_token_capacity), (16, 2, 24),
        "depth-1 surplus should rescue crowded B=16xW=2 P=24 at alpha=1.0");

    // Completing a W=2 (depth_limit=1) round must also push entries into the depth-1 surplus ring
    // without touching the deeper surplus ring.
    let before_d1 = scheduler.forecasts.surplus_depth_one_entries();
    let before_deep = scheduler.forecasts.surplus_deep_entries();
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&after, fence).unwrap();
    let mut records = completion_records(&scheduler, &after, fence, 0);
    let mut remaining = after.packed_token_capacity.saturating_sub(after.lanes.len());
    for lane in &after.lanes {
        let offered = lane.tokens.saturating_sub(1).min(remaining);
        remaining = remaining.saturating_sub(offered);
        let vec = records[lane.request.slot as usize].vector.as_mut().unwrap();
        vec.verification_width = lane.tokens as i64;
        vec.offered_drafts = offered as i64;
    }
    let width = scheduler.capabilities.completion_token_capacity - 1;
    let confidence = vec![vec![0.8f32; width]; after.batch_capacity];
    scheduler.complete_packed_round(fence, &records, gpu_time(135 * MS / 10), &confidence).unwrap();
    assert_eq!(scheduler.forecasts.surplus_depth_one_entries(), before_d1 + 16,
        "completed W=2 packed round should feed depth-1 surplus ring");
    assert_eq!(scheduler.forecasts.surplus_deep_entries(), before_deep,
        "completed W=2 packed round must not evict or pollute deep surplus ring");
}

#[test]
fn gpu_surplus_history_retains_256_lane_steps_and_isolates_depth_one_from_deep_ring() {
    let mut forecasts = rounds::Forecasts::new(8);
    let easy = vec![0.95f32, 0.90, 0.85, 0.78];
    let hard = vec![0.25f32, 0.04, 0.0, 0.0];
    let mean: Vec<f32> = easy.iter().zip(&hard).map(|(a, b)| 0.5 * (a + b)).collect();
    for i in 0..256 {
        let actual = if i % 2 == 0 { easy.clone() } else { hard.clone() };
        forecasts.observe_surplus(actual, mean.clone());
    }
    assert_eq!(forecasts.surplus_deep_entries(), 256, "deep ring should retain 8 full C=32 rounds");
    assert_eq!(forecasts.surplus_depth_one_entries(), 256, "depth-1 ring should retain 8 full C=32 rounds");

    // 512 consecutive W=2 (depth=1) lane-steps must keep depth-1 fresh WITHOUT evicting deep curves,
    // so querying depth=7 still falls back to observed depth=4 rather than starving deeper shapes.
    for i in 0..512 {
        let a0 = if i % 2 == 0 { 0.95f32 } else { 0.25f32 };
        forecasts.observe_surplus(vec![a0], vec![0.60f32]);
    }
    assert_eq!(forecasts.surplus_deep_entries(), 256, "W=2 traffic must not evict deeper curves");
    assert_eq!(forecasts.surplus_depth_one_entries(), 256, "depth-1 ring should cap cleanly at 256 entries");

    let table_d7 = forecasts.surplus_table(7).expect("should fall back to observed depth 4");
    let packed_f = table_d7.factor(16, 31, 1.0);
    assert!(packed_f > 1.20 && packed_f < 1.60, "expected positive surplus at B=16, budget=31, got {packed_f}");
    assert_eq!(table_d7.factor(16, 64, 1.0), 1.0, "uncrowded relative to observed depth 4 must stay 1.0");
    assert_eq!(table_d7.factor(1, 2, 1.0), 1.0);
}

#[test]
fn large_batch_single_low_acceptance_round_does_not_collapse_calibration() {
    let mut scheduler = engine(32, true);
    throughput_only(&mut scheduler);
    let mut graphs = super::tests::duration_graphs(32);
    for g in &mut graphs {
        g.estimated_duration_ns = match (g.kind, g.batch_capacity, g.token_capacity) {
            (GraphKind::Init | GraphKind::Prefill, _, _) => MS,
            (GraphKind::Speculative, 32, 1) => 9 * MS,
            (GraphKind::Speculative, 32, 2) => 12 * MS,
            _ => 50 * MS,
        };
    }
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler.capabilities.speculative_allocations =
        vec![(32, 1, 2, 64, crate::execution::PrefixAllocation::Gpu)];
    let handles: Vec<_> = (0..32).map(|i| add(&mut scheduler, i + 1, 64, 512)).collect();
    ready(&mut scheduler, &handles);
    let slots = scheduler.limits.request_capacity();

    // Establish 16 well-calibrated B=32 W=2 rounds (predicted=0.70, realized=0.68).
    for _ in 0..16 {
        let plan = scheduler.plan().unwrap();
        assert_eq!((plan.batch_capacity, plan.token_capacity), (32, 2));
        let fence = Fence(scheduler.submitted.0 + 1);
        scheduler.commit(&plan, fence).unwrap();
        let mut records = completion_records(&scheduler, &plan, fence, 1);
        let mut surv = vec![vec![-1.0f32; 15]; slots];
        let confidence = vec![vec![0.70; 15]; plan.batch_capacity];
        for lane in &plan.lanes {
            records[lane.request.slot as usize].vector.as_mut().unwrap().offered_drafts = 1;
            surv[lane.request.slot as usize][0] = 0.68;
        }
        scheduler
            .complete_packed_round_with_survival(fence, &records, gpu_time(12 * MS), &confidence, Some(&surv))
            .unwrap();
    }

    // One correlated low-acceptance B=32 round (all 32 lanes drop to realized=0.05).
    let plan = scheduler.plan().unwrap();
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&plan, fence).unwrap();
    let mut records = completion_records(&scheduler, &plan, fence, 1);
    let mut surv = vec![vec![-1.0f32; 15]; slots];
    let confidence = vec![vec![0.70; 15]; plan.batch_capacity];
    for lane in &plan.lanes {
        records[lane.request.slot as usize].vector.as_mut().unwrap().offered_drafts = 1;
        surv[lane.request.slot as usize][0] = 0.05;
    }
    scheduler
        .complete_packed_round_with_survival(fence, &records, gpu_time(12 * MS), &confidence, Some(&surv))
        .unwrap();

    // Both the once-per-round population prior and every lane's calibrated forecast must stay
    // above the W=2 vs W=1 threshold (32*1.60/12ms > 32/9ms) instead of collapsing into W=1.
    assert!(scheduler.forecasts.calibration_factor(0) > 0.85,
        "single correlated B=32 round must not collapse population prior: {}",
        scheduler.forecasts.calibration_factor(0));
    let next = scheduler.plan().unwrap();
    assert_eq!((next.batch_capacity, next.token_capacity), (32, 2),
        "single correlated B=32 dip must not trap scheduler in W=1");
}

const DEEPSEEK_16K_PREFILL_CATALOG: [usize; 11] = [
    256, 512, 1024, 2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384,
];

fn realistic_sm120_duration_ns(kind: GraphKind, capacity: usize) -> u64 {
    match kind {
        GraphKind::Prefill => 15_000_000 + (capacity as u64 * 230_000_000) / 16_384,
        GraphKind::TerminalPrefill => 18_000_000 + (capacity as u64 * 230_000_000) / 16_384,
        GraphKind::ScoredPrefill => 20_000_000 + (capacity as u64 * 230_000_000) / 16_384,
        GraphKind::Init | GraphKind::Restore => 150_000,
        GraphKind::Snapshot => 500_000,
        GraphKind::Decode | GraphKind::Resume => 12_000_000,
        _ => 1_000_000,
    }
}

fn cold_deepseek_16k_engine(with_terminal: bool) -> RequestScheduler {
    prefill_catalog_engine(
        SchedulerLimits {
            max_active: 1,
            request_slots: 1,
            max_sequence_tokens: 131_072,
            prefill_chunk_size: 16_384,
            pages: 4096,
            snapshots: 32,
        },
        &DEEPSEEK_16K_PREFILL_CATALOG,
        if with_terminal { &DEEPSEEK_16K_PREFILL_CATALOG } else { &[] },
        false,
        |_| 0,
        |_| 0,
    )
}

#[derive(Debug)]
struct PrefillRunMetrics {
    launches: usize,
    prefill_discoveries: usize,
    total_discoveries: usize,
    init_origin: PlanOrigin,
    prefill_ns: u64,
    sequence: Vec<(GraphKind, usize, usize, PlanOrigin)>,
}

fn run_cold_request_metrics(
    s: &mut RequestScheduler,
    req_id: u32,
    prompt_tokens: usize,
) -> PrefillRunMetrics {
    let handle = add(s, req_id, prompt_tokens, 1);
    let mut launches = 0usize;
    let mut prefill_discoveries = 0usize;
    let mut total_discoveries = 0usize;
    let mut init_origin = PlanOrigin::Ordinary;
    let mut prefill_ns = 0u64;
    let mut sequence = Vec::new();
    while s.request(handle).is_ok() {
        let plan = s.plan().expect("request must make progress");
        let dur = realistic_sm120_duration_ns(plan.kind, plan.token_capacity);
        if plan.origin == PlanOrigin::Discovery {
            total_discoveries += 1;
        }
        if plan.kind == GraphKind::Init {
            init_origin = plan.origin;
        }
        if plan.kind.is_prefill() {
            launches += 1;
            if plan.origin == PlanOrigin::Discovery {
                prefill_discoveries += 1;
            }
            prefill_ns += dur;
            sequence.push((plan.kind, plan.token_capacity, plan.lanes[0].tokens, plan.origin));
        }
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        s.advance_to(s.now_ns + dur).unwrap();
        complete_timed(s, &plan, fence, 0, true, gpu_time(dur));
    }
    PrefillRunMetrics {
        launches,
        prefill_discoveries,
        total_discoveries,
        init_origin,
        prefill_ns,
        sequence,
    }
}

#[test]
fn cold_deepseek_16k_prefill_uses_natural_fit_discovery() {
    let cases: [(&str, usize, usize, usize, usize); 6] = [
        // (label, prompt_tokens, expected_launches, expected_req1_prefill_disc, expected_tail_cap)
        ("8K", 8_192, 1, 1, 8_192),
        ("16K", 16_384, 1, 1, 16_384),
        ("32K", 32_768, 2, 2, 16_384),
        ("64K", 65_536, 4, 2, 16_384),
        ("124K", 126_976, 8, 2, 12_288),
        ("124000", 124_000, 8, 2, 10_240),
    ];
    for (label, prompt, expected_launches, expected_req1_disc, expected_tail_cap) in cases {
        let mut s = cold_deepseek_16k_engine(true);
        for req in 1..=3u32 {
            let m = run_cold_request_metrics(&mut s, req, prompt);
            let ms = m.prefill_ns as f64 / 1e6;
            let tok_s = prompt as f64 / (ms / 1e3);
            let seq: Vec<String> = m
                .sequence
                .iter()
                .map(|(k, c, t, o)| {
                    let tag = match k {
                        GraphKind::TerminalPrefill => "T",
                        _ => "P",
                    };
                    let d = if *o == PlanOrigin::Discovery { "*" } else { "" };
                    format!("{tag}{c}({t}){d}")
                })
                .collect();
            println!(
                "AB prompt={label}({prompt}) req={req} launches={} prefill_disc={} total_disc={} init={:?} ms={ms:.2} tok_s={tok_s:.0} seq=[{}]",
                m.launches,
                m.prefill_discoveries,
                m.total_discoveries,
                m.init_origin,
                seq.join(",")
            );
            assert_eq!(m.launches, expected_launches, "{label} req={req} launches");
            assert_eq!(
                m.prefill_discoveries,
                if req == 1 { expected_req1_disc } else { 0 },
                "{label} req={req} prefill discoveries"
            );
            assert_eq!(
                m.init_origin,
                if req == 1 { PlanOrigin::Discovery } else { PlanOrigin::Ordinary },
                "{label} req={req} init origin"
            );
            for &(kind, cap, _, _) in &m.sequence[..m.sequence.len() - 1] {
                assert_eq!((kind, cap), (GraphKind::Prefill, 16_384), "{label} req={req} full chunk");
            }
            let &(last_kind, last_cap, _, _) = m.sequence.last().unwrap();
            assert_eq!(
                (last_kind, last_cap),
                (GraphKind::TerminalPrefill, expected_tail_cap),
                "{label} req={req} terminal chunk"
            );
        }
    }

    // Without TerminalPrefill catalog, a cold 124K prompt also runs 7x Prefill(16384) + Prefill(12288).
    let mut no_term = cold_deepseek_16k_engine(false);
    let r1 = run_cold_request_metrics(&mut no_term, 1, 126_976);
    assert_eq!((r1.launches, r1.prefill_discoveries), (8, 2));
    assert_eq!(
        r1.sequence.iter().map(|&(_, cap, _, _)| cap).collect::<Vec<_>>(),
        vec![16_384, 16_384, 16_384, 16_384, 16_384, 16_384, 16_384, 12_288]
    );
    let r2 = run_cold_request_metrics(&mut no_term, 2, 126_976);
    assert_eq!((r2.launches, r2.prefill_discoveries, r2.total_discoveries), (8, 0, 0));
}

#[test]
fn measured_faster_smaller_prefill_still_beats_larger_natural_fit_by_value_rate() {
    let mut s = cold_deepseek_16k_engine(false);
    // Measure Prefill(8192) at 100 ms (81.92 tok/ms), leaving every other prefill unmeasured.
    set_cost(&mut s, GraphKind::Init, 1, 1, 150_000);
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 500_000);
    set_cost(&mut s, GraphKind::Prefill, 1, 8_192, 100 * MS);

    let handle = add(&mut s, 1, 32_768, 1);
    let init = measured_step(&mut s, 150_000, 0);
    assert_eq!(init.kind, GraphKind::Init);

    // Chunk 1 discovers the unmeasured natural-fit Prefill(16384) at 245 ms (66.87 tok/ms).
    let first = measured_step(&mut s, 245 * MS, 0);
    assert_eq!(
        (first.kind, first.token_capacity, first.origin),
        (GraphKind::Prefill, 16_384, PlanOrigin::Discovery)
    );

    // Chunks 2 and 3 have 16384 and 8192 remaining: measured Prefill(8192) beats Prefill(16384)
    // by ordinary ValueRate (81.92 vs 66.87 tok/ms), and unmeasured smaller shapes do not preempt.
    let second = measured_step(&mut s, 100 * MS, 0);
    assert_eq!(
        (second.kind, second.token_capacity, second.origin),
        (GraphKind::Prefill, 8_192, PlanOrigin::Ordinary)
    );
    let third = measured_step(&mut s, 100 * MS, 0);
    assert_eq!(
        (third.kind, third.token_capacity, third.origin),
        (GraphKind::Prefill, 8_192, PlanOrigin::Ordinary)
    );
    assert_eq!(s.request(handle).unwrap().consumed_tokens, 32_768);
}

#[test]
fn refresh_start_still_calibrates_stale_smaller_prefill_shapes() {
    let mut s = cold_deepseek_16k_engine(false);
    set_cost(&mut s, GraphKind::Init, 1, 1, 150_000);
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 500_000);
    set_cost(&mut s, GraphKind::Prefill, 1, 8_192, 130 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 16_384, 245 * MS);

    // Expire Prefill(8192) while keeping Init, Snapshot, and Prefill(16384) fresh.
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    set_cost(&mut s, GraphKind::Init, 1, 1, 150_000);
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 500_000);
    set_cost(&mut s, GraphKind::Prefill, 1, 16_384, 245 * MS);

    let handle = add(&mut s, 1, 32_768, 1);
    let init = measured_step(&mut s, 150_000, 0);
    assert_eq!((init.kind, init.origin), (GraphKind::Init, PlanOrigin::Ordinary));

    // With full refresh credit, RefreshStart probes stale Prefill(8192); unmeasured smaller
    // capacities (256..6144, 10240..14336) never trigger Discovery.
    s.refresh.credit_ns = refresh::CREDIT_CAP_NS;
    let probe = measured_step(&mut s, 130 * MS, 0);
    let key_8k = cost::Key {
        drafts: 0,
        kind: GraphKind::Prefill,
        batch: 1,
        tokens: 8_192,
        prefill: 0,
        packed: 0,
    };
    assert_eq!(
        (probe.kind, probe.token_capacity, probe.origin),
        (GraphKind::Prefill, 8_192, PlanOrigin::RefreshStart(key_8k))
    );
    let next = measured_step(&mut s, 245 * MS, 0);
    assert_eq!(
        (next.kind, next.token_capacity, next.origin),
        (GraphKind::Prefill, 16_384, PlanOrigin::Ordinary)
    );
    assert_eq!(s.request(handle).unwrap().consumed_tokens, 24_576);
}

#[test]
fn cold_scored_prefill_checkpoint_cuts_and_atomic_spans_use_natural_fit_discovery() {
    // 1. Cold ScoredPrefill runs 32K in two 16384 chunks without stepping down.
    let mut scored = cold_deepseek_16k_engine(false);
    scored.scored_prefill_graphs(&DEEPSEEK_16K_PREFILL_CATALOG).unwrap();
    let mut graphs = super::tests::duration_graphs(1);
    graphs.retain(|g| g.kind != GraphKind::Prefill);
    for &capacity in &DEEPSEEK_16K_PREFILL_CATALOG {
        for (kind, base) in [(GraphKind::Prefill, 100usize), (GraphKind::ScoredPrefill, 2000)] {
            graphs.push(crate::execution::GraphDescriptor {
                tuned_bindings: vec![],
                confidence_width: 0,
                name: format!("{kind:?}-{capacity}"),
                kind,
                sampling_mode: SamplingMode::General,
                draft_tokens: 0,
                handle: base + capacity,
                batch_capacity: 1,
                token_capacity: capacity,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
            });
        }
    }
    scored.graph_durations(&graphs).unwrap();
    let h = scored
        .admit(RequestSpec {
            prompt: vec![7; 32_768],
            message_boundaries: vec![],
            conditioning: vec![],
            max_new_tokens: 1,
            grammar_constrained: false,
            prompt_logprobs: true,
            growable_output: false,
        })
        .unwrap();
    assert_eq!(measured_step(&mut scored, 150_000, 0).kind, GraphKind::Init);
    let c1 = measured_step(&mut scored, 250 * MS, 0);
    assert_eq!(
        (c1.kind, c1.token_capacity, c1.lanes[0].tokens, c1.origin),
        (GraphKind::ScoredPrefill, 16_384, 16_384, PlanOrigin::Discovery)
    );
    let c2 = measured_step(&mut scored, 250 * MS, 0);
    assert_eq!(
        (c2.kind, c2.token_capacity, c2.lanes[0].tokens, c2.origin),
        (GraphKind::ScoredPrefill, 16_384, 16_384, PlanOrigin::Ordinary)
    );
    assert_eq!(scored.request(h).unwrap().consumed_tokens, 32_768);

    // 2. Cold checkpoint anchor cut discovers tightest fit (1024 for 1000), then tightest fit
    // for remaining tail (4096 for 3096), without probing 256/512/2048.
    let mut cut_sched = cold_deepseek_16k_engine(false);
    let h = cut_sched
        .admit(RequestSpec {
            prompt: vec![8; 4_096],
            message_boundaries: vec![1_000],
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
        })
        .unwrap();
    assert_eq!(measured_step(&mut cut_sched, 150_000, 0).kind, GraphKind::Init);
    let anchor_chunk = measured_step(&mut cut_sched, 30 * MS, 0);
    assert_eq!(
        (anchor_chunk.token_capacity, anchor_chunk.lanes[0].tokens, anchor_chunk.origin),
        (1_024, 1_000, PlanOrigin::Discovery)
    );
    assert_eq!(measured_step(&mut cut_sched, 500_000, 0).kind, GraphKind::Snapshot);
    let tail_chunk = measured_step(&mut cut_sched, 72 * MS, 0);
    assert_eq!(
        (tail_chunk.token_capacity, tail_chunk.lanes[0].tokens, tail_chunk.origin),
        (4_096, 3_096, PlanOrigin::Discovery)
    );
    assert_eq!(cut_sched.request(h).unwrap().consumed_tokens, 4_096);

    // 3. Cold atomic prefill span (10000..17000 inside 20000) achieves max single-step work
    // 10000, so natural-fit discovery picks 10240 first, then 10240 for the remaining 10000.
    let mut span_sched = cold_deepseek_16k_engine(false);
    let h = add(&mut span_sched, 9, 20_000, 4);
    span_sched.set_prefill_spans(h, &[10_000..17_000]).unwrap();
    assert_eq!(measured_step(&mut span_sched, 150_000, 0).kind, GraphKind::Init);
    let s1 = measured_step(&mut span_sched, 158 * MS, 0);
    assert_eq!(
        (s1.token_capacity, s1.lanes[0].tokens, s1.origin),
        (10_240, 10_000, PlanOrigin::Discovery)
    );
    let s2 = measured_step(&mut span_sched, 158 * MS, 0);
    assert_eq!(
        (s2.token_capacity, s2.lanes[0].tokens, s2.origin),
        (10_240, 10_000, PlanOrigin::Ordinary)
    );
    assert_eq!(span_sched.request(h).unwrap().consumed_tokens, 20_000);
}

fn retention_engine(pages: u32, snapshots: u32) -> RequestScheduler {
    let mut s = RequestScheduler::new(
        [19; 32],
        SchedulerLimits {
            max_active: 2,
            request_slots: 2,
            max_sequence_tokens: 16_384,
            prefill_chunk_size: 512,
            pages,
            snapshots,
        },
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
        },
    )
    .unwrap();
    s.prefill_graphs(&[64, 128, 256, 512]).unwrap();
    let mut graphs = super::tests::duration_graphs(2);
    for g in &mut graphs {
        g.estimated_duration_ns = match g.kind {
            GraphKind::Prefill => 2 * MS + g.token_capacity as u64 * MS / 64,
            GraphKind::Decode => 10 * MS,
            GraphKind::Snapshot => MS,
            _ => MS / 10,
        };
    }
    s.measured_graph_durations(&graphs).unwrap();
    s
}

/// Drives one request end-to-end through `admit`, `plan`, `commit`, `complete`, and `finish`,
/// returning `(admission_reused_tokens, emitted_tokens)`.
fn run_turn_to_completion(
    s: &mut RequestScheduler,
    prompt: Vec<u32>,
    message_boundaries: Vec<usize>,
    max_new_tokens: u32,
) -> (u64, Vec<u32>) {
    let h = s
        .admit(RequestSpec {
            prompt,
            message_boundaries,
            conditioning: vec![],
            max_new_tokens,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
        })
        .unwrap();
    let reused = s.request(h).unwrap().admission_reused_tokens;
    let mut emitted = Vec::new();
    while s.request(h).is_ok() {
        let plan = s.plan().expect("active request must make progress");
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        let dur = plan.estimated_duration_ns();
        s.advance_to(s.now_ns + dur).unwrap();
        let records = completion_records(s, &plan, fence, 0);
        let tokens = s.complete(fence, &records, gpu_time(dur)).unwrap();
        for token in tokens {
            if token.request == h {
                emitted.push(token.token);
            }
            s.published_output(token.request, fence).unwrap();
        }
        if s.request(h)
            .is_ok_and(|r| r.phase == RequestPhase::Finishing && r.pending == 0)
        {
            s.finish(h).unwrap();
        }
    }
    (reused, emitted)
}

#[test]
fn policy_reverse_order_large_document_revisits_preserve_anchors_under_short_answers() {
    // 12-snapshot pool serving 8 distinct 1,536-token document+question requests (Anchor at
    // prompt end 1,536, short 24-token JSON reply). Under pure-LRU terminal eviction, 12 rows
    // hold only 6 documents (6 anchors + 6 terminal endpoints). With age-discounted marginal-value
    // budgeting on Endpoint captures, short 24-token replies skip recent 1,536-token Anchors and
    // evict older Endpoint leaves instead, preserving 7/8 document Anchors on reverse revisit
    // while still letting doc 7's Anchor reap doc 0's oldest Anchor by LRU.
    let mut s = retention_engine(256, 12);
    let docs: Vec<Vec<u32>> = (0..8u32)
        .map(|i| {
            let mut d = vec![100 + i; 1_536];
            d[0] = 500 + i;
            d
        })
        .collect();

    for doc in &docs {
        let (reused, emitted) = run_turn_to_completion(&mut s, doc.clone(), vec![1_536], 25);
        assert_eq!(reused, 0);
        assert_eq!(emitted.len(), 25);
    }

    let mut full_doc_hits = 0usize;
    for (i, doc) in docs.iter().enumerate().rev() {
        let mut prompt = doc.clone();
        prompt.extend(vec![800 + i as u32; 32]);
        let (reused, _) = run_turn_to_completion(&mut s, prompt, vec![1_536], 25);
        if reused == 1_536 {
            full_doc_hits += 1;
        }
    }
    assert!(
        full_doc_hits >= 7,
        "expected at least 7/8 document anchors to survive short 24-token terminal captures, got {full_doc_hits}/8"
    );
}

#[test]
fn policy_steady_state_multiturn_chat_retains_terminal_checkpoints_without_starvation() {
    // 3 interleaved multi-turn chat sessions over 6 turns each (18 turns total) in a small
    // 8-snapshot pool that fills completely by turn 2. Active sessions must keep reusing prior
    // turns' 128-token assistant replies in steady state via interior compaction and Endpoint LRU.
    let mut s = retention_engine(512, 8);
    let mut histories: Vec<Vec<u32>> = (0..3u32)
        .map(|session| vec![100 + session; 128])
        .collect();
    let mut boundaries: Vec<Vec<usize>> = vec![vec![128]; 3];

    let mut steady_state_terminal_hits = 0usize;
    for turn in 0..6u32 {
        for session in 0..3usize {
            let mut prompt = histories[session].clone();
            let user_msg = vec![200 + turn * 10 + session as u32; 64];
            prompt.extend(&user_msg);
            let mut msg_bounds = boundaries[session].clone();
            msg_bounds.push(prompt.len());
            let prior_consumed = histories[session].len() as u64;

            let (reused, emitted) = run_turn_to_completion(&mut s, prompt.clone(), msg_bounds.clone(), 129);
            assert_eq!(emitted.len(), 129);
            if turn >= 3 {
                // Terminal capture saves prompt + first 128 emitted tokens (excluding final pending token).
                let expected_terminal = prior_consumed - 1;
                assert_eq!(
                    reused, expected_terminal,
                    "steady-state turn {turn} of session {session} must reuse prior 128-token reply"
                );
                steady_state_terminal_hits += 1;
            }
            // Append full emitted assistant reply for the next turn's history.
            prompt.extend(&emitted);
            histories[session] = prompt;
            boundaries[session] = msg_bounds;
        }
    }
    assert_eq!(steady_state_terminal_hits, 9);
}

#[test]
fn policy_regime_shift_ages_out_old_large_documents_for_newer_chat_workload() {
    // Phase 1 loads 4 distinct 1,536-token documents into a 6-snapshot pool.
    // Phase 2 shifts to 16 newer 256-token chats with 64-token replies, followed by a 2-turn
    // conversation. Old Phase-1 documents must age out cleanly rather than pinning the pool.
    let mut s = retention_engine(512, 6);
    let old_docs: Vec<Vec<u32>> = (0..4u32)
        .map(|i| vec![100 + i; 1_536])
        .collect();
    for (i, doc) in old_docs.iter().enumerate() {
        let mut prompt = doc.clone();
        prompt.extend(vec![300 + i as u32; 32]);
        let (reused, _) = run_turn_to_completion(&mut s, prompt, vec![1_536], 17);
        assert_eq!(reused, 0);
    }

    for i in 0..16u32 {
        let prompt = vec![400 + i; 256];
        let _ = run_turn_to_completion(&mut s, prompt, vec![224], 65);
    }

    // Old Phase-1 documents should have aged out and been reaped by the newer workload.
    let mut surviving_old = 0usize;
    for doc in &old_docs {
        let mut history = PrefixHistory::new([19; 32]);
        history.append(doc, &[]).unwrap();
        if s.cache.lookup(&history).unwrap().checkpoint.is_some() {
            surviving_old += 1;
        }
    }
    assert_eq!(
        surviving_old, 0,
        "stale Phase-1 document anchors must age out and be reaped by newer traffic"
    );

    // A fresh multi-turn conversation in Phase 2 must retain its 64-token terminal reply.
    let turn1_prompt = vec![900; 256];
    let (reused1, emitted1) = run_turn_to_completion(&mut s, turn1_prompt.clone(), vec![256], 65);
    assert_eq!(reused1, 0);
    let mut turn2_prompt = turn1_prompt;
    turn2_prompt.extend(&emitted1);
    turn2_prompt.extend(vec![901; 32]);
    let (reused2, _) = run_turn_to_completion(&mut s, turn2_prompt, vec![256, 353], 33);
    assert_eq!(
        reused2,
        256 + 64,
        "Phase-2 multi-turn continuation must restore full prompt plus 64-token reply"
    );
}

#[test]
fn policy_long_reasoning_reply_reclaims_stale_short_anchors_for_next_turn() {
    // 5-snapshot pool: 4 rows hold older trivial 128-token short-chat Anchors.
    // A new reasoning turn uses the 5th row for its 256-token Anchor and generates 256 consumed
    // reasoning tokens; its terminal capture must outweigh and reap the oldest 128-token Anchor
    // so Turn 2 restores all 512 tokens instead of re-prefilling 256 reasoning tokens.
    let mut s = retention_engine(512, 5);
    for i in 0..4u32 {
        let prompt = vec![100 + i; 128];
        let _ = run_turn_to_completion(&mut s, prompt, vec![128], 1);
    }

    let turn1_prompt = vec![500; 256];
    let (reused1, emitted1) = run_turn_to_completion(&mut s, turn1_prompt.clone(), vec![256], 257);
    assert_eq!(reused1, 0);
    assert_eq!(emitted1.len(), 257);

    let mut turn2_prompt = turn1_prompt;
    turn2_prompt.extend(&emitted1);
    turn2_prompt.extend(vec![501; 32]);
    let (reused2, _) = run_turn_to_completion(&mut s, turn2_prompt, vec![256, 545], 17);
    assert_eq!(
        reused2, 512,
        "Turn 2 must restore prompt (256) plus full reasoning output (256)"
    );
}

#[test]
fn policy_hot_document_anchors_survive_burst_of_short_single_turn_noise() {
    // 6-snapshot pool: 3 hot 2,048-token shared documents (Anchor at 2,048, 16-token reply)
    // fill all 6 rows (A0, T0, A1, T1, A2, T2). A one-off short 128-token chat arrives: its
    // Anchor evicts T0 by LRU, and then its 16-token terminal Endpoint must NOT evict A0
    // (2,048 / (1 + age) > 16), evicting T1 instead so all 3 hot 2,048-token documents survive.
    // Re-visiting each hot document between further noisy short chats keeps all 3 hot Anchors
    // intact while short noisy terminal replies rotate through Endpoint rows.
    let mut s = retention_engine(512, 6);
    let hot_docs: Vec<Vec<u32>> = (0..3u32)
        .map(|i| vec![100 + i; 2_048])
        .collect();
    for doc in &hot_docs {
        let _ = run_turn_to_completion(&mut s, doc.clone(), vec![2_048], 17);
    }

    // One noisy short chat: Anchor evicts T0, 16-token terminal evicts T1 rather than A0.
    let _ = run_turn_to_completion(&mut s, vec![400; 128], vec![128], 17);

    // Every hot 2,048-token document survives and hits its full Anchor prefix.
    for (i, doc) in hot_docs.iter().enumerate() {
        let mut prompt = doc.clone();
        prompt.extend(vec![600 + i as u32; 32]);
        let (reused, _) = run_turn_to_completion(&mut s, prompt, vec![2_048], 17);
        assert_eq!(
            reused, 2_048,
            "hot 2,048-token document {i} must survive a short-reply single-turn interruption"
        );
    }
}

fn large_prefill_engine(prefill_capacities: &[usize], terminal_capacities: &[usize]) -> RequestScheduler {
    prefill_catalog_engine(
        SchedulerLimits {
            max_active: 1,
            request_slots: 1,
            max_sequence_tokens: 131_072,
            prefill_chunk_size: 8192,
            pages: 4096,
            snapshots: 64,
        },
        prefill_capacities,
        terminal_capacities,
        true,
        |_| 10 * MS,
        |_| 12 * MS,
    )
}

#[test]
fn idle_separated_short_requests_accumulate_refresh_credit_and_recover_stale_shape() {
    let prefill_caps = [4096, 6144, 8192];
    let terminal_caps = [128, 4096, 6144, 8192];
    let mut s = large_prefill_engine(&prefill_caps, &terminal_caps);
    let key = |kind, cap| cost::Key { drafts: 0, kind, batch: 1, tokens: cap, prefill: 0, packed: 0 };
    let fast_prefill_ns = |cap: usize| match cap {
        4096 => 88 * MS,
        6144 => 119 * MS,
        8192 => 145 * MS,
        _ => unreachable!(),
    };
    let fast_terminal_ns = |cap: usize| match cap {
        128 => 14 * MS,
        _ => fast_prefill_ns(cap) + 27 * MS,
    };

    // Prefill(8192) is the oldest stale shape with a poisoned 250 ms estimate; Prefill(4096),
    // Prefill(6144), and TerminalPrefill shapes are fresh with Prefill(6144) winning Ordinary.
    let ttl = s.policy.estimate_ttl_ns;
    s.advance_to(1_000 * MS).unwrap();
    set_cost(&mut s, GraphKind::Prefill, 1, 8192, 250 * MS);
    s.advance_to(1_000 * MS + ttl + 1_000 * MS).unwrap();
    set_cost(&mut s, GraphKind::Prefill, 1, 4096, fast_prefill_ns(4096));
    set_cost(&mut s, GraphKind::Prefill, 1, 6144, fast_prefill_ns(6144));
    for &cap in &terminal_caps {
        set_cost(&mut s, GraphKind::TerminalPrefill, 1, cap, fast_terminal_ns(cap));
    }
    s.refresh.credit_ns = 0.0;
    s.assert_idle().unwrap();

    // Serve sequential 64,000-token prompts (< 2,495 ms each) separated by idle gaps.
    // Credit earned across idle gaps funds the refresh of stale Prefill(8192), which then wins.
    let mut ordinary_ns = 0u64;
    let mut refresh_ns = 0u64;
    let mut last_refresh_ns = 0u64;
    let mut first_refresh: Option<cost::Key> = None;
    let mut ordinary_8192_after_recovery = 0usize;

    for req_id in 1u32..=5 {
        let handle = add(&mut s, req_id, 64_000, 1);
        while s.request(handle).is_ok() {
            let plan = s.plan().unwrap();
            let duration = match plan.kind {
                GraphKind::Prefill => fast_prefill_ns(plan.token_capacity),
                GraphKind::TerminalPrefill => fast_terminal_ns(plan.token_capacity),
                _ => MS,
            };
            match plan.origin {
                PlanOrigin::Ordinary => {
                    ordinary_ns += duration;
                    if first_refresh.is_some()
                        && plan.kind == GraphKind::Prefill
                        && plan.token_capacity == 8192
                    {
                        ordinary_8192_after_recovery += 1;
                    }
                }
                PlanOrigin::RefreshStart(target) => {
                    if first_refresh.is_none() {
                        first_refresh = Some(target);
                    }
                    refresh_ns += duration;
                    last_refresh_ns = duration;
                }
                _ => {}
            }
            let fence = Fence(s.submitted.0 + 1);
            s.commit(&plan, fence).unwrap();
            s.advance_to(s.now_ns + duration).unwrap();
            complete_timed(&mut s, &plan, fence, 0, true, gpu_time(duration));
        }
        s.assert_idle().unwrap();
        if req_id == 1 {
            assert!(s.refresh_credit_ns() > 0.0 && s.refresh_credit_ns() < refresh::CREDIT_CAP_NS);
            assert!(first_refresh.is_none());
        }
    }

    assert_eq!(first_refresh, Some(key(GraphKind::Prefill, 8192)));
    assert!(ordinary_8192_after_recovery >= 12);
    // Bound P <= (0.002 / 0.998) * O + D uses the most recent refresh episode duration D.
    assert!(refresh_ns as f64 <= ordinary_ns as f64 * 0.002 / 0.998 + last_refresh_ns as f64);
}

#[test]
fn expensive_stale_shape_does_not_starve_smaller_stale_shapes_under_credit_refill() {
    // Reproduces the D > ttl_ns / 499 starvation hazard: Prefill(8192) costs 145 ms (> 60.12 ms),
    // so repaying its -140 ms refresh debt requires ~72.3 s (> 30 s TTL) of ordinary compute.
    // By the time credit refills to 5 ms, Prefill(8192) has expired again. Oldest-last-touch
    // ordering (observed_at_ns.max(last_attempt_ns)) must still advance to stale Prefill(2048),
    // allowing Prefill(2048) (now genuinely fastest at 30 ms -> 68.3 tok/ms) to recover.
    let prefill_caps = [2048, 6144, 8192];
    let terminal_caps = [128, 2048, 6144, 8192];
    let mut s = large_prefill_engine(&prefill_caps, &terminal_caps);
    let key = |cap| cost::Key { drafts: 0, kind: GraphKind::Prefill, batch: 1, tokens: cap, prefill: 0, packed: 0 };
    let actual_prefill_ns = |cap: usize| match cap {
        2048 => 30 * MS,  // 68.27 tok/ms (true fastest after recovery)
        6144 => 100 * MS, // 61.44 tok/ms (fresh incumbent; faster than 8192 even after 8192 refreshes)
        8192 => 145 * MS, // 56.50 tok/ms (stays slower than 6144, so it re-expires during debt refill)
        _ => unreachable!(),
    };
    let actual_terminal_ns = |cap: usize| match cap {
        128 => 14 * MS,
        _ => actual_prefill_ns(cap) + 20 * MS,
    };

    let ttl = s.policy.estimate_ttl_ns;
    // Prefill(8192) observed at t=1s (stale 300ms); Prefill(2048) at t=2s (stale 200ms > 100ms
    // so it cannot win a 2048-token checkpoint cut as Ordinary before being refreshed).
    s.advance_to(1_000 * MS).unwrap();
    set_cost(&mut s, GraphKind::Prefill, 1, 8192, 300 * MS);
    s.advance_to(2_000 * MS).unwrap();
    set_cost(&mut s, GraphKind::Prefill, 1, 2048, 200 * MS);
    // Advance past TTL so both 8192 and 2048 are stale; keep 6144 and TerminalPrefill fresh.
    s.advance_to(2_000 * MS + ttl + 1_000 * MS).unwrap();
    set_cost(&mut s, GraphKind::Prefill, 1, 6144, actual_prefill_ns(6144));
    for &cap in &terminal_caps {
        set_cost(&mut s, GraphKind::TerminalPrefill, 1, cap, actual_terminal_ns(cap));
    }
    s.refresh.credit_ns = 0.0;

    let mut probed_targets = Vec::new();
    let mut saw_8192_stale_again_before_2048_probe = false;
    let mut ordinary_ns = 0u64;
    let mut refresh_ns = 0u64;
    let mut last_refresh_ns = 0u64;
    let mut saw_ordinary_2048 = false;

    for req_id in 1u32..=120 {
        let handle = add(&mut s, req_id, 65_536, 1);
        while s.request(handle).is_ok() {
            let plan = s.plan().unwrap();
            let duration = match plan.kind {
                GraphKind::Prefill => actual_prefill_ns(plan.token_capacity),
                GraphKind::TerminalPrefill => actual_terminal_ns(plan.token_capacity),
                _ => MS,
            };
            match plan.origin {
                PlanOrigin::Ordinary => {
                    ordinary_ns += duration;
                    if plan.kind == GraphKind::Prefill && plan.token_capacity == 2048 {
                        saw_ordinary_2048 = true;
                    }
                }
                PlanOrigin::RefreshStart(target) => {
                    if target == key(2048) && !s.costs.is_fresh(key(8192)) {
                        saw_8192_stale_again_before_2048_probe = true;
                    }
                    if target.kind == GraphKind::Prefill {
                        probed_targets.push(target);
                    }
                    refresh_ns += duration;
                    last_refresh_ns = duration;
                }
                _ => {}
            }
            let fence = Fence(s.submitted.0 + 1);
            s.commit(&plan, fence).unwrap();
            s.advance_to(s.now_ns + duration).unwrap();
            complete_timed(&mut s, &plan, fence, 0, true, gpu_time(duration));
        }
        s.assert_idle().unwrap();
        if saw_ordinary_2048 {
            break;
        }
    }

    assert!(
        probed_targets.len() >= 2 && probed_targets[0] == key(8192) && probed_targets[1] == key(2048),
        "expected first probe on oldest stale 8192, then second probe on 2048 without starvation; got {probed_targets:?}"
    );
    assert!(
        saw_8192_stale_again_before_2048_probe,
        "Prefill(8192) must have re-expired during credit refill before Prefill(2048) was probed"
    );
    assert!(saw_ordinary_2048, "smaller stale shape 2048 must recover and become Ordinary winner");
    // Bound P <= (0.002 / 0.998) * O + D uses the most recent refresh episode duration D.
    assert!(refresh_ns as f64 <= ordinary_ns as f64 * 0.002 / 0.998 + last_refresh_ns as f64);
}

#[test]
fn balanced_unexcluded_decoders_maximize_throughput_without_delivery_or_age_penalty() {
    // Without excluded decoders, served-time delivery fairness (+q_i) and excluded-only
    // waiting age (sigma_i = 0, zero excluded wait) add no T-dependent penalty against
    // deeper speculation that yields higher tok/s (P=6: 2.75/38ms = 72.4 tok/s vs P=3: 2.15/31ms = 69.4 tok/s).
    let mut s = interactive_engine(4, true);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 22 * MS);
    set_cost(&mut s, GraphKind::Speculative, 1, 3, 31 * MS);
    set_cost(&mut s, GraphKind::Speculative, 1, 8, 38 * MS);
    set_cost(&mut s, GraphKind::Speculative, 4, 3, 34 * MS);
    set_cost(&mut s, GraphKind::Speculative, 4, 8, 41 * MS);

    let add_decoder = |s: &mut RequestScheduler, id: u32| {
        let h = add(s, id, 64, 512);
        let now = s.now_ns;
        let r = s.request_mut(h).unwrap();
        r.phase = RequestPhase::Decode;
        r.consumed_tokens = 64;
        r.scheduled_consumed = 64;
        r.generated_tokens = 1;
        r.accounting.last_output_ns = Some(now);
        // Survival ~ [0.70, 0.45, 0.25, 0.20, 0.15, 0.0, 0.0] -> E(3)=2.15, E(8)=2.75.
        for _ in 0..64 {
            r.acceptance
                .observe(0, 7, 1, true, Some(&[0.70, 0.45, 0.25, 0.20, 0.15, 0.0, 0.0]));
        }
        h
    };

    // 1) Solo decoder: delivery fairness and age price remain active in lane_values,
    //    sigma_i = 0, and balanced policy picks max-tok/s width 8.
    let h1 = add_decoder(&mut s, 1);
    let (values, age_price, _) = s.lane_values(0);
    assert!(values[h1.slot as usize].delivery > 0.0);
    assert!(age_price > 0.0);
    assert_eq!(values[h1.slot as usize].reference_delivery_ms, 0.0);
    let solo_plan = s.plan().unwrap();
    assert_eq!(solo_plan.kind, GraphKind::Speculative);
    assert_eq!(solo_plan.token_capacity, 8);

    // 2) Full uncontended batch (B=4 decoders all served by batch=4 graph):
    //    zero excluded decoders -> sigma_i = 0, and balanced policy STILL picks max-tok/s width 8.
    let _h2 = add_decoder(&mut s, 2);
    let _h3 = add_decoder(&mut s, 3);
    let _h4 = add_decoder(&mut s, 4);
    let batch_plan = s.plan().unwrap();
    assert_eq!(batch_plan.kind, GraphKind::Speculative);
    assert_eq!(batch_plan.batch_capacity, 4);
    assert_eq!(batch_plan.token_capacity, 8);
}

#[test]
fn oversubscribed_decoders_incur_excluded_wait_and_protect_skipped_lanes() {
    // With 8 active decoders and max batch 4, 4 decoders are genuinely excluded each round.
    // The reference excluded wait is sigma_i = (8 - 4) * (T_ref / 4) > 0, and skipped
    // decoders accumulate higher delivery prices and waiting ages than served decoders.
    let mut s = interactive_engine(8, true);
    set_cost(&mut s, GraphKind::Speculative, 4, 1, 20 * MS);
    set_cost(&mut s, GraphKind::Speculative, 4, 8, 40 * MS);
    // Disable larger batch shapes so K = 8 genuinely exceeds max batch capacity 4.
    s.speculative_catalog.retain(|&(batch, _)| batch <= 4);

    let handles: Vec<_> = (1..=8)
        .map(|id| {
            let h = add(&mut s, id, 64, 512);
            let now = s.now_ns;
            let r = s.request_mut(h).unwrap();
            r.phase = RequestPhase::Decode;
            r.consumed_tokens = 64;
            r.scheduled_consumed = 64;
            r.generated_tokens = 1;
            r.accounting.last_output_ns = Some(now);
            h
        })
        .collect();

    let (values, _, _) = s.lane_values(0);
    // Best per-delivery graph is batch=4, T=20ms -> sigma_i = (8 - 4) * (20 / 4) = 20ms.
    assert!((values[handles[0].slot as usize].reference_delivery_ms - 20.0).abs() < 1e-9);

    // Execute one round serving 4 decoders; the 4 excluded decoders must be selected next.
    let first = s.plan().unwrap();
    assert_eq!(first.lanes.len(), 4);
    let served_first: Vec<_> = first.lanes.iter().map(|l| l.request).collect();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    s.advance_to(s.now_ns + 40 * MS).unwrap();
    complete_timed(&mut s, &first, fence, 0, true, gpu_time(40 * MS));

    let second = s.plan().unwrap();
    assert_eq!(second.lanes.len(), 4);
    for lane in &second.lanes {
        assert!(
            !served_first.contains(&lane.request),
            "skipped decoder must be prioritized ahead of just-served cohort"
        );
    }
}

#[test]
fn simultaneous_burst_coalesces_prefills_into_full_decode_batches() {
    assert!(engine(2, false)
        .configure_policy(PolicyConfig {
            coalescing_horizon_tokens: -1.0,
            ..Default::default()
        })
        .is_err());

    let run_burst = |coalescing_horizon_tokens: f64| {
        let mut s = interactive_engine(8, false);
        s.prefill_graphs(&[512, 1024, 2048, 4096]).unwrap();
        s.configure_policy(PolicyConfig {
            coalescing_horizon_tokens,
            decode_rate_floor_tok_s: 0.0,
            ..Default::default()
        })
        .unwrap();
        set_cost(&mut s, GraphKind::Prefill, 1, 512, 144 * MS);
        set_cost(&mut s, GraphKind::Prefill, 1, 1024, 280 * MS);
        set_cost(&mut s, GraphKind::Prefill, 1, 2048, 550 * MS);
        set_cost(&mut s, GraphKind::Prefill, 1, 4096, 1080 * MS);
        set_cost(&mut s, GraphKind::Decode, 1, 1, 27 * MS);
        set_cost(&mut s, GraphKind::Decode, 2, 1, 30 * MS);
        set_cost(&mut s, GraphKind::Decode, 4, 1, 37 * MS);
        set_cost(&mut s, GraphKind::Decode, 8, 1, 48_500_000);
        let handles: Vec<_> = (1..=4).map(|id| add(&mut s, id, 512, 128)).collect();
        let mut sub_batch_decodes = 0usize;
        let mut full_batch_decodes = 0usize;
        for _ in 0..400 {
            if handles.iter().all(|h| s.request(*h).is_err()) {
                break;
            }
            let plan = step(&mut s, 0);
            if plan.kind == GraphKind::Decode {
                if plan.lanes.len() == 4 {
                    full_batch_decodes += 1;
                } else {
                    sub_batch_decodes += 1;
                }
            }
        }
        (sub_batch_decodes, full_batch_decodes, s.now_ns)
    };

    let (base_sub, _, base_ns) = run_burst(0.0);
    let (coal_sub, coal_full, coal_ns) = run_burst(PolicyConfig::default().coalescing_horizon_tokens);
    assert!(
        base_sub > coal_sub && coal_sub == 0,
        "expected coalescing to eliminate sub-batch decode fragmentation: base_sub={base_sub}, coal_sub={coal_sub}"
    );
    assert!(coal_full >= 120, "expected full B=4 decode rounds, got {coal_full}");
    assert!(coal_ns < base_ns, "coalesced burst makespan {coal_ns} should beat baseline {base_ns}");
}

#[test]
fn short_prefill_tails_do_not_poison_full_chunk_graph_selection() {
    let mut s = interactive_engine(2, false);
    s.prefill_graphs(&[128, 3584, 4096]).unwrap();
    let observe_prefill = |s: &mut RequestScheduler, cap: usize, work: usize, ns: u64| {
        let step = ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position: 0,
                tokens: work,
            }],
            requires_feedback: true,
        };
        s.observe_execution(&step, gpu_time(ns));
    };
    observe_prefill(&mut s, 128, 128, 900 * MS);
    observe_prefill(&mut s, 3584, 3584, 7_810 * MS);
    observe_prefill(&mut s, 4096, 4096, 1_760 * MS);
    // Repeated 128-token tails running in the 3584 graph at 1.51 s must not trick the
    // scheduler into choosing 3584 over 4096 for a full 16K prefill.
    for _ in 0..20 {
        observe_prefill(&mut s, 3584, 128, 1_510 * MS);
    }
    let handle = add(&mut s, 1, 16_384, 32);
    initialize(&mut s, handle);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Prefill);
    assert_eq!(plan.token_capacity, 4096);
    assert_eq!(plan.lanes[0].tokens, 4096);
}

#[test]
fn unmeasured_terminal_prefill_discovery_uses_terminal_catalog_and_mixed_respects_alpha() {
    // Unmeasured TerminalPrefill(4096) with prefill catalog [64, 512, 4096] must still
    // be discovered when a 512-token prompt requires terminal completion.
    let mut s = interactive_engine(2, false);
    s.prefill_graphs(&[64, 512, 4096]).unwrap();
    s.terminal_prefill_graphs(&[4096]).unwrap();
    let mut graphs = super::tests::duration_graphs(2);
    graphs.retain(|g| !g.kind.is_prefill() || matches!(g.token_capacity, 64 | 512 | 4096));
    graphs.push(crate::execution::GraphDescriptor {
        name: "terminal-4096".into(),
        kind: GraphKind::TerminalPrefill,
        sampling_mode: SamplingMode::General,
        confidence_width: 0,
        draft_tokens: 0,
        handle: 99,
        batch_capacity: 1,
        token_capacity: 4096,
        packed_token_capacity: 0,
        prefill_capacity: 0,
        estimated_duration_ns: 0,
        input_bindings: vec![],
        tuned_bindings: vec![],
    });
    for g in &mut graphs {
        if g.kind == GraphKind::TerminalPrefill {
            g.estimated_duration_ns = 0;
        }
    }
    s.measured_graph_durations(&graphs).unwrap();
    // 1024 > 512 (the largest non-terminal capacity), so completion requires TerminalPrefill(4096);
    // even when deferred_prefill forces a 512-token tail onto TerminalPrefill(4096), discovery must
    // use terminal_prefill_catalog rather than prefill_catalog.
    let handle = add(&mut s, 1, 512, 32);
    s.request_mut(handle).unwrap().deferred_prefill = true;
    initialize(&mut s, handle);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::TerminalPrefill);
    assert_eq!(plan.token_capacity, 4096);

    // Mixed service_rates and optimistic_tokens must apply adaptive_verification_alpha.
    let mut m = mixed_engine(2, true, &[(2, 8, 512, 10 * MS)]);
    m.configure_policy(PolicyConfig {
        adaptive_verification_alpha: 2.0,
        ..Default::default()
    })
    .unwrap();
    let d = add(&mut m, 1, 64, 1024);
    ready(&mut m, &[d]);
    for _ in 0..32 {
        m.request_mut(d).unwrap().acceptance.observe(0, 7, 3, true, None);
    }
    let req = m.request(d).unwrap();
    let opt = m.optimistic_tokens(req, 8);
    let expected_opt = super::rounds::forecast_tokens(&m.powered_curve(req, true), 8);
    assert!((opt - expected_opt).abs() < 1e-12, "opt={opt} != expected={expected_opt}");
}

#[test]
fn coalescing_cohort_average_and_time_potential_prevent_tail_collapse_and_slicing() {
    // Catalog modeled after SM120 TP4: prefill 128=18ms, 512=29ms, 1024=39ms;
    // speculative decode B=4 W=4=8ms vs B=8 W=4=11ms.
    let mut s = interactive_engine(8, true);
    s.prefill_graphs(&[128, 512, 1024, 4096]).unwrap();
    let mut graphs = super::tests::duration_graphs(8);
    graphs.retain(|g| {
        !g.kind.is_prefill()
            || matches!(g.token_capacity, 128 | 512 | 1024 | 4096)
    });
    for g in &mut graphs {
        match (g.kind, g.batch_capacity, g.token_capacity) {
            (GraphKind::Prefill, _, 128) => g.estimated_duration_ns = 18 * MS,
            (GraphKind::Prefill, _, 512) => g.estimated_duration_ns = 29 * MS,
            (GraphKind::Prefill, _, 1024) => g.estimated_duration_ns = 39 * MS,
            (GraphKind::Prefill, _, 4096) => g.estimated_duration_ns = 83 * MS,
            (GraphKind::Speculative, 4, 4) => g.estimated_duration_ns = 8 * MS,
            (GraphKind::Speculative, 8, 4) => g.estimated_duration_ns = 11 * MS,
            (GraphKind::Speculative, b, w) => {
                g.estimated_duration_ns = (6 + b as u64 + w as u64) * MS;
            }
            _ => {}
        }
    }
    s.measured_graph_durations(&graphs).unwrap();
    s.configure_policy(PolicyConfig::throughput()).unwrap();

    // 4 active staggered decoders: one nearly finished (rem=2), three with rem=200.
    let d0 = add(&mut s, 1, 128, 3);
    let d1 = add(&mut s, 2, 128, 201);
    let d2 = add(&mut s, 3, 128, 201);
    let d3 = add(&mut s, 4, 128, 201);
    ready(&mut s, &[d0, d1, d2, d3]);
    for &h in &[d0, d1, d2, d3] {
        for _ in 0..16 {
            s.request_mut(h).unwrap().acceptance.observe(0, 7, 3, true, None);
        }
    }
    // 4 queued 550-token prefills.
    let p0 = add(&mut s, 5, 550, 200);
    let p1 = add(&mut s, 6, 550, 200);
    let p2 = add(&mut s, 7, 550, 200);
    let p3 = add(&mut s, 8, 550, 200);
    for &h in &[p0, p1, p2, p3] {
        initialize(&mut s, h);
    }

    // 1. Cohort-averaged horizon must stay large (~48.5/64) instead of collapsing to 2/64.
    let (tok_log, time_log) = s.coalescing_prefill_log_bonus();
    assert!(tok_log[p0.slot as usize].is_infinite());
    assert!(time_log[p0.slot as usize].is_finite());
    let rate_staggered = time_log[p0.slot as usize].exp();

    // Compare with a full-budget cohort (rem=200 for all 4 decoders).
    s.request_mut(d0).unwrap().max_new_tokens = 201;
    let (_, time_log_full) = s.coalescing_prefill_log_bonus();
    let rate_full = time_log_full[p0.slot as usize].exp();
    // Staggered rate must retain >70% of full-budget rate (exact cohort-avg ratio ~48.5/64 = 0.758
    // modulated by mean_capped_output for W=4 on rem=2 vs 200).
    assert!(
        rate_staggered > rate_full * 0.70,
        "staggered coalescing rate {rate_staggered} collapsed relative to full {rate_full}"
    );

    // 2. For a 550-token prompt (512=29ms + 128=18ms = 47ms vs 1024=39ms), time-potential
    // delta_ms credits 39ms on full 1024 vs 21ms on tail-creating 512, so coalescing rate
    // strictly favors finishing in prefill-1024 (39/39 = 1.0x) over slicing (21/29 = 0.724x).
    let (values, _, scale_full) = s.lane_values(0);
    let r = s.request(p0).unwrap();
    let delta_1024 = s.prefill_coalescing_delta_ms(r, 0, 550, values[p0.slot as usize]);
    let delta_512 = s.prefill_coalescing_delta_ms(r, 0, 512, values[p0.slot as usize]);
    assert!((delta_1024 - 39.0).abs() < 1e-9, "delta_1024={delta_1024}");
    assert!((delta_512 - 21.0).abs() < 1e-9, "delta_512={delta_512}");
    let coal_rate_1024 = values[p0.slot as usize].coalesce_per_ms * scale_full.exp() * delta_1024 / 39.0;
    let coal_rate_512 = values[p0.slot as usize].coalesce_per_ms * scale_full.exp() * delta_512 / 29.0;
    assert!(
        coal_rate_1024 > coal_rate_512 * 1.35,
        "expected full 1024 coalescing rate ({coal_rate_1024}) to beat 512 slice ({coal_rate_512})"
    );

    // 3. A 5-token residual tail (e.g. after an anchor split) retains delta_ms = T_min(5) = 18ms,
    // earning the full coalescing unlock rate (V_unlock / T_min(550)) rather than 5/550 (~0.9%).
    {
        let r_mut = s.request_mut(p0).unwrap();
        r_mut.consumed_tokens = 545;
        r_mut.scheduled_consumed = 545;
    }
    let (values_tail, _, scale_tail) = s.lane_values(0);
    let r_tail = s.request(p0).unwrap();
    let delta_tail = s.prefill_coalescing_delta_ms(r_tail, 545, 5, values_tail[p0.slot as usize]);
    assert!((delta_tail - 18.0).abs() < 1e-9, "delta_tail={delta_tail}");
    let tail_coal_rate =
        (values_tail[p0.slot as usize].coalesce_per_ms * scale_tail.exp() * delta_tail) / 18.0;
    assert!(
        (tail_coal_rate - rate_full).abs() / rate_full < 1e-9,
        "tail_coal_rate={tail_coal_rate} != rate_full={rate_full}"
    );

    // 4. End-to-end select_plan(): on the 5-token residual tail, the scheduler selects
    // prefill-128 for p0 to complete cleanly into decode rather than stalling behind decoders.
    let tail_plan = s.select_plan().expect("tail prefill plan");
    assert_eq!(tail_plan.step.kind, GraphKind::Prefill);
    assert_eq!(tail_plan.step.token_capacity, 128);
    assert_eq!(tail_plan.step.lanes.len(), 1);
    assert_eq!(tail_plan.step.lanes[0].request, p0);
    assert_eq!(tail_plan.step.lanes[0].tokens, 5);

    // On a fresh 550-token prompt at intrinsic + coalescing pricing (without the 8x step-0
    // fairness initialization burst), select_plan() chooses whole-prompt prefill-1024 (550 tokens)
    // rather than tail-creating prefill-512 (512 tokens).
    let mut s_full = interactive_engine(8, true);
    s_full.prefill_graphs(&[128, 512, 1024, 4096]).unwrap();
    s_full.measured_graph_durations(&graphs).unwrap();
    s_full
        .configure_policy(PolicyConfig {
            token_fairness: 0.0,
            ..PolicyConfig::throughput()
        })
        .unwrap();
    let d_full: Vec<_> = (1..=4).map(|id| add(&mut s_full, id, 128, 201)).collect();
    ready(&mut s_full, &d_full);
    for &h in &d_full {
        for _ in 0..16 {
            s_full.request_mut(h).unwrap().acceptance.observe(0, 7, 3, true, None);
        }
    }
    for id in 5..=8 {
        let h = add(&mut s_full, id, 550, 200);
        initialize(&mut s_full, h);
    }
    let full_plan = s_full.select_plan().expect("full 550-token prefill plan");
    assert_eq!(full_plan.step.kind, GraphKind::Prefill);
    assert_eq!(full_plan.step.token_capacity, 1024);
    assert_eq!(full_plan.step.lanes[0].tokens, 550);

    // 5. Heterogeneous acceptance curves with staggered output budgets cap expected output
    // per decoder before averaging (matching scripts/scheduling_sim/utility.py).
    s.request_mut(d0).unwrap().max_new_tokens = 2; // rem = 1
    for _ in 0..32 {
        s.request_mut(d0).unwrap().acceptance.observe(0, 7, 0, false, None);
    }
    let (_, time_log_het) = s.coalescing_prefill_log_bonus();
    assert!(time_log_het[p0.slot as usize].is_finite());
}

#[test]
fn coalescing_cold_start_unmeasured_catalog_falls_back_to_token_amortization() {
    let mut s = interactive_engine(8, false);
    s.prefill_graphs(&[128, 512, 1024, 4096]).unwrap();
    let mut graphs = super::tests::duration_graphs(8);
    graphs.retain(|g| !g.kind.is_prefill() || matches!(g.token_capacity, 128 | 512 | 1024 | 4096));
    for g in &mut graphs {
        match (g.kind, g.batch_capacity) {
            (GraphKind::Prefill, _) => g.estimated_duration_ns = 0,
            (GraphKind::Decode, 4) => g.estimated_duration_ns = 20 * MS,
            (GraphKind::Decode, 8) => g.estimated_duration_ns = 28 * MS,
            (GraphKind::Decode, b) => g.estimated_duration_ns = (16 + b as u64) * MS,
            _ => {}
        }
    }
    s.measured_graph_durations(&graphs).unwrap();
    s.configure_policy(PolicyConfig::throughput()).unwrap();

    let decoders: Vec<_> = (1..=4).map(|id| add(&mut s, id, 128, 200)).collect();
    ready(&mut s, &decoders);
    let prefills: Vec<_> = (5..=8).map(|id| add(&mut s, id, 550, 200)).collect();
    for &h in &prefills {
        initialize(&mut s, h);
    }

    let (tok_log, time_log) = s.coalescing_prefill_log_bonus();
    assert!(tok_log[prefills[0].slot as usize].is_finite());
    assert!(time_log[prefills[0].slot as usize].is_infinite());
    let plan = s.select_plan().expect("cold-start plan");
    assert_eq!(plan.step.kind, GraphKind::Prefill);
    assert_eq!(plan.step.token_capacity, 1024);
}

#[test]
fn coalescing_time_potential_exact_multi_bucket_dp_avoids_cliff() {
    // Standard 2 + p/64 ms catalog: T_min(4096) = 66 ms, T_min(3072) = 34 + 18 = 52 ms,
    // T_min(3584) = 34 + 18 + 10 = 62 ms.
    let mut s = interactive_engine(8, false);
    s.prefill_graphs(&[64, 128, 256, 512, 1024, 2048, 4096]).unwrap();
    let mut graphs = super::tests::duration_graphs(8);
    graphs.retain(|g| {
        !g.kind.is_prefill() || matches!(g.token_capacity, 64 | 128 | 256 | 512 | 1024 | 2048 | 4096)
    });
    for g in &mut graphs {
        match (g.kind, g.batch_capacity, g.token_capacity) {
            (GraphKind::Prefill, _, cap) => {
                g.estimated_duration_ns = (2 + (cap as u64) / 64) * MS;
            }
            (GraphKind::Decode, 4, _) => g.estimated_duration_ns = 20 * MS,
            (GraphKind::Decode, 8, _) => g.estimated_duration_ns = 28 * MS,
            (GraphKind::Decode, b, _) => g.estimated_duration_ns = (16 + b as u64) * MS,
            _ => {}
        }
    }
    s.measured_graph_durations(&graphs).unwrap();
    s.configure_policy(PolicyConfig::throughput()).unwrap();

    let decoders: Vec<_> = (1..=4).map(|id| add(&mut s, id, 64, 200)).collect();
    ready(&mut s, &decoders);
    let p0 = add(&mut s, 5, 4096, 200);
    let p1 = add(&mut s, 6, 4096, 200);
    let p2 = add(&mut s, 7, 4096, 200);
    let p3 = add(&mut s, 8, 4096, 200);
    for &h in &[p0, p1, p2, p3] {
        initialize(&mut s, h);
    }

    let (values, _, _) = s.lane_values(0);
    let r = s.request(p0).unwrap();
    let delta_1024 = s.prefill_coalescing_delta_ms(r, 0, 1024, values[p0.slot as usize]);
    assert!((delta_1024 - 14.0).abs() < 1e-9, "expected 66 - 52 = 14ms, got {delta_1024}");
    let delta_512 = s.prefill_coalescing_delta_ms(r, 0, 512, values[p0.slot as usize]);
    assert!((delta_512 - 4.0).abs() < 1e-9, "expected 66 - 62 = 4ms, got {delta_512}");

    // Wide bucket gap [128:18, 512:29, 1024:39, 4096:150]:
    // T_min(2500) = 1024 + 1024 + 512 = 107 ms, T_min(1476) = 1024 + 512 = 68 ms.
    let mut s2 = interactive_engine(8, false);
    s2.prefill_graphs(&[128, 512, 1024, 4096]).unwrap();
    let mut g2 = super::tests::duration_graphs(8);
    g2.retain(|g| !g.kind.is_prefill() || matches!(g.token_capacity, 128 | 512 | 1024 | 4096));
    for g in &mut g2 {
        match (g.kind, g.batch_capacity, g.token_capacity) {
            (GraphKind::Prefill, _, 128) => g.estimated_duration_ns = 18 * MS,
            (GraphKind::Prefill, _, 512) => g.estimated_duration_ns = 29 * MS,
            (GraphKind::Prefill, _, 1024) => g.estimated_duration_ns = 39 * MS,
            (GraphKind::Prefill, _, 4096) => g.estimated_duration_ns = 150 * MS,
            (GraphKind::Decode, 4, _) => g.estimated_duration_ns = 20 * MS,
            (GraphKind::Decode, 8, _) => g.estimated_duration_ns = 28 * MS,
            (GraphKind::Decode, b, _) => g.estimated_duration_ns = (16 + b as u64) * MS,
            _ => {}
        }
    }
    s2.measured_graph_durations(&g2).unwrap();
    s2.configure_policy(PolicyConfig::throughput()).unwrap();
    let d2: Vec<_> = (1..=4).map(|id| add(&mut s2, id, 128, 200)).collect();
    ready(&mut s2, &d2);
    let q0 = add(&mut s2, 5, 2500, 200);
    for id in 6..=8 {
        let h = add(&mut s2, id, 2500, 200);
        initialize(&mut s2, h);
    }
    initialize(&mut s2, q0);
    let (v2, _, _) = s2.lane_values(0);
    let rq = s2.request(q0).unwrap();
    let full_2500 = s2.prefill_coalescing_delta_ms(rq, 0, 2500, v2[q0.slot as usize]);
    let slice_1024 = s2.prefill_coalescing_delta_ms(rq, 0, 1024, v2[q0.slot as usize]);
    assert!((full_2500 - 107.0).abs() < 1e-9, "expected T_min(2500)=107ms, got {full_2500}");
    assert!((slice_1024 - 39.0).abs() < 1e-9, "expected 107 - 68 = 39ms, got {slice_1024}");
}

#[test]
fn coalescing_time_potential_strict_telescoping_and_deferred_terminal_pricing() {
    // 1. Context-dependent PrefillPredictor + constant Mixed shape at deep context:
    // fixed reference context guarantees exact <= 1x telescoping across arbitrary chunks.
    let mut s = interactive_engine(8, false);
    s.prefill_graphs(&[128, 512, 4096]).unwrap();
    s.mixed_graphs(&[(4, 1, 512), (4, 1, 4096)]).unwrap();
    let mut graphs = super::tests::duration_graphs(8);
    graphs.retain(|g| !g.kind.is_prefill() || matches!(g.token_capacity, 128 | 512 | 4096));
    for g in &mut graphs {
        match (g.kind, g.batch_capacity, g.token_capacity) {
            (GraphKind::Prefill, _, 128) => g.estimated_duration_ns = 18 * MS,
            (GraphKind::Prefill, _, 512) => g.estimated_duration_ns = 29 * MS,
            (GraphKind::Prefill, _, 4096) => g.estimated_duration_ns = 80 * MS,
            (GraphKind::Decode, 4, _) => g.estimated_duration_ns = 20 * MS,
            (GraphKind::Decode, 8, _) => g.estimated_duration_ns = 28 * MS,
            (GraphKind::Decode, b, _) => g.estimated_duration_ns = (16 + b as u64) * MS,
            _ => {}
        }
    }
    for (idx, &(b, w, p)) in [(4usize, 1usize, 512usize), (4, 1, 4096)].iter().enumerate() {
        graphs.push(crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 0,
            name: format!("mixed-{p}"),
            kind: GraphKind::Mixed,
            sampling_mode: SamplingMode::General,
            draft_tokens: 0,
            handle: 900 + idx,
            batch_capacity: b,
            token_capacity: w,
            packed_token_capacity: 0,
            prefill_capacity: p,
            estimated_duration_ns: 60 * MS,
            input_bindings: vec![],
        });
    }
    s.measured_graph_durations(&graphs).unwrap();
    s.configure_policy(PolicyConfig::throughput()).unwrap();

    // Feed deep-context observations for Prefill(4096) via observe_execution so slope > 0.
    for &(pos, ns) in &[(0u64, 80 * MS), (8192, 92 * MS), (32768, 128 * MS)] {
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(ns);
        s.observe_execution(
            &ScheduledStep {
                draft_tokens: 0,
                kind: GraphKind::Prefill,
                batch_capacity: 1,
                token_capacity: 4096,
                packed_token_capacity: 0,
                mixed: None,
                lanes: vec![ScheduledLane {
                    request: RequestHandle { slot: 0, generation: 1 },
                    start_position: pos,
                    tokens: 4096,
                }],
                requires_feedback: true,
            },
            crate::execution::ExecutionTiming {
                gpu_ns,
                wall_ns: ns,
                queued: false,
                readiness: None,
            },
        );
    }

    let decoders: Vec<_> = (1..=4).map(|id| add(&mut s, id, 128, 200)).collect();
    ready(&mut s, &decoders);
    let p0 = add(&mut s, 5, 4096, 200);
    for id in 6..=8 {
        let h = add(&mut s, id, 4096, 200);
        initialize(&mut s, h);
    }
    initialize(&mut s, p0);

    let (values, _, _) = s.lane_values(0);
    let init_ms = values[p0.slot as usize].coalesce_before_ms;
    assert!(init_ms > 0.0);
    let r = s.request(p0).unwrap();
    let d1 = s.prefill_coalescing_delta_ms(r, 0, 128, values[p0.slot as usize]);
    let d2 = s.prefill_coalescing_delta_ms(r, 128, 3968, values[p0.slot as usize]);
    assert!(d1 >= 0.0 && d2 >= 0.0);
    assert!(
        (d1 + d2) / init_ms <= 1.0 + 1e-9,
        "context-dependent telescoping exceeded 1x: ({d1} + {d2}) / {init_ms} = {}",
        (d1 + d2) / init_ms
    );
    // Toggling deferred_prefill when pure prefill is measured must not jump init_ms due to Mixed.
    s.request_mut(p0).unwrap().deferred_prefill = true;
    let (values_def, _, _) = s.lane_values(0);
    assert!(
        (values_def[p0.slot as usize].coalesce_before_ms - init_ms).abs() < 1e-9,
        "mixed duration perturbed init_ms across deferred_prefill toggle"
    );

    // 2. TerminalPrefill strict <= 1x telescoping on initial_prefill = 4097 (4097 -> 4096 -> 0).
    let limits = SchedulerLimits {
        max_active: 8,
        request_slots: 8,
        pages: 2048,
        prefill_chunk_size: 4096,
        max_sequence_tokens: 8192,
        snapshots: 4,
    };
    let mut s_term = prefill_catalog_engine(
        limits,
        &[128, 4096],
        &[128, 4096],
        true,
        |cap| if cap == 128 { 10 * MS } else { 80 * MS },
        |cap| if cap == 128 { 10 * MS } else { 100 * MS },
    );
    let mut tgraphs = super::tests::duration_graphs(8);
    tgraphs.retain(|g| !g.kind.is_prefill());
    for g in &mut tgraphs {
        match (g.kind, g.batch_capacity) {
            (GraphKind::Decode, 4) => g.estimated_duration_ns = 20 * MS,
            (GraphKind::Decode, 8) => g.estimated_duration_ns = 28 * MS,
            (GraphKind::Decode, b) => g.estimated_duration_ns = (16 + b as u64) * MS,
            _ => {}
        }
    }
    for (kind, prefix, base, cap, dur) in [
        (GraphKind::Prefill, "prefill", 100, 128, 10 * MS),
        (GraphKind::Prefill, "prefill", 100, 4096, 80 * MS),
        (GraphKind::TerminalPrefill, "terminal-prefill", 1000, 128, 10 * MS),
        (GraphKind::TerminalPrefill, "terminal-prefill", 1000, 4096, 100 * MS),
    ] {
        tgraphs.push(crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 0,
            name: format!("{prefix}-{cap}"),
            kind,
            sampling_mode: SamplingMode::General,
            draft_tokens: 0,
            handle: base + cap,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: dur,
            input_bindings: vec![],
        });
    }
    s_term.measured_graph_durations(&tgraphs).unwrap();
    s_term.configure_policy(PolicyConfig::throughput()).unwrap();
    let d_term: Vec<_> = (1..=4).map(|id| add(&mut s_term, id, 128, 200)).collect();
    ready(&mut s_term, &d_term);
    let pt0 = add(&mut s_term, 5, 4097, 200);
    for id in 6..=8 {
        let h = add(&mut s_term, id, 4097, 200);
        initialize(&mut s_term, h);
    }
    initialize(&mut s_term, pt0);

    // Step 1: rem = 4097 -> 4096
    let (v_step1, _, scale1) = s_term.lane_values(0);
    let per_ms1 = v_step1[pt0.slot as usize].coalesce_per_ms * scale1.exp();
    let d_step1 = s_term.prefill_coalescing_delta_ms(
        s_term.request(pt0).unwrap(),
        0,
        1,
        v_step1[pt0.slot as usize],
    );
    // Advance request to rem = 4096 (where terminal_only becomes true) and re-evaluate lane_values.
    {
        let r_mut = s_term.request_mut(pt0).unwrap();
        r_mut.consumed_tokens = 1;
        r_mut.scheduled_consumed = 1;
        r_mut.deferred_prefill = true;
    }
    let (v_step2, _, scale2) = s_term.lane_values(0);
    let per_ms2 = v_step2[pt0.slot as usize].coalesce_per_ms * scale2.exp();
    let d_step2 = s_term.prefill_coalescing_delta_ms(
        s_term.request(pt0).unwrap(),
        1,
        4096,
        v_step2[pt0.slot as usize],
    );
    let total_award = per_ms1 * d_step1 + per_ms2 * d_step2;
    let init_unlock = per_ms1 * v_step1[pt0.slot as usize].coalesce_before_ms;
    assert!(
        total_award / init_unlock <= 1.0 + 1e-9,
        "TerminalPrefill telescoping exceeded 1x: ratio={}",
        total_award / init_unlock
    );

    // 3. deferred_prefill tail pricing (prefill=[512:29, 4096:80], terminal=[4096:95], rem=500 -> 95ms)
    // and terminal-only capacity absent from prefill_catalog (terminal=[256:20, 4096:95], rem=200 -> 20ms).
    for (terminal_caps, rem_tokens, expected_ms) in [
        (vec![4096usize], 500usize, 95.0f64),
        (vec![256usize, 4096usize], 200usize, 20.0f64),
    ] {
        let mut s_def = prefill_catalog_engine(
            limits,
            &[512, 4096],
            &terminal_caps,
            true,
            |cap| if cap == 512 { 29 * MS } else { 80 * MS },
            |cap| if cap == 256 { 20 * MS } else { 95 * MS },
        );
        let mut dg = super::tests::duration_graphs(8);
        dg.retain(|g| !g.kind.is_prefill());
        for g in &mut dg {
            match (g.kind, g.batch_capacity) {
                (GraphKind::Decode, 4) => g.estimated_duration_ns = 20 * MS,
                (GraphKind::Decode, 8) => g.estimated_duration_ns = 28 * MS,
                (GraphKind::Decode, b) => g.estimated_duration_ns = (16 + b as u64) * MS,
                _ => {}
            }
        }
        for &(cap, dur) in &[(512usize, 29 * MS), (4096, 80 * MS)] {
            dg.push(crate::execution::GraphDescriptor {
                tuned_bindings: vec![],
                confidence_width: 0,
                name: format!("prefill-{cap}"),
                kind: GraphKind::Prefill,
                sampling_mode: SamplingMode::General,
                draft_tokens: 0,
                handle: 100 + cap,
                batch_capacity: 1,
                token_capacity: cap,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: dur,
                input_bindings: vec![],
                });
        }
        for &cap in &terminal_caps {
            dg.push(crate::execution::GraphDescriptor {
                tuned_bindings: vec![],
                confidence_width: 0,
                name: format!("terminal-prefill-{cap}"),
                kind: GraphKind::TerminalPrefill,
                sampling_mode: SamplingMode::General,
                draft_tokens: 0,
                handle: 1000 + cap,
                batch_capacity: 1,
                token_capacity: cap,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: if cap == 256 { 20 * MS } else { 95 * MS },
                input_bindings: vec![],
                });
        }
        s_def.measured_graph_durations(&dg).unwrap();
        s_def.configure_policy(PolicyConfig::throughput()).unwrap();
        let decs: Vec<_> = (1..=4).map(|id| add(&mut s_def, id, 512, 200)).collect();
        ready(&mut s_def, &decs);
        let req = add(&mut s_def, 5, 4096 + rem_tokens, 200);
        for id in 6..=8 {
            let h = add(&mut s_def, id, 4096 + rem_tokens, 200);
            initialize(&mut s_def, h);
        }
        initialize(&mut s_def, req);
        {
            let r_mut = s_def.request_mut(req).unwrap();
            r_mut.consumed_tokens = 4096;
            r_mut.scheduled_consumed = 4096;
            r_mut.deferred_prefill = true;
        }
        let (v_def, _, _) = s_def.lane_values(0);
        let delta = s_def.prefill_coalescing_delta_ms(
            s_def.request(req).unwrap(),
            4096,
            rem_tokens,
            v_def[req.slot as usize],
        );
        assert!(
            (delta - expected_ms).abs() < 1e-9,
            "terminal_caps={terminal_caps:?} rem={rem_tokens}: expected {expected_ms}ms, got {delta}ms"
        );
    }
}

#[test]
fn coalescing_long_prompt_select_plan_bounds_cost_lookups() {
    // 16 queued 256K-1M prompts + 2 active decoders + 8 mixed shapes:
    // verify ENTRY_LOOKUPS stays O(|catalog|) per select_plan() in both warmed and cold-start states.
    for &(prompt_tokens, cold_start) in &[(262_144usize, false), (1_000_000, false), (1_000_000, true)] {
        let template = super::tests::scheduler(18, 128, 16);
        let mut s = RequestScheduler::new(
            [19; 32],
            SchedulerLimits {
                max_active: 18,
                request_slots: 18,
                max_sequence_tokens: prompt_tokens + 512,
                prefill_chunk_size: 4096,
                pages: 300_000,
                snapshots: 4,
            },
            template.capabilities.clone(),
        )
        .unwrap();
        let prefill_caps = [128usize, 256, 512, 1024, 2048, 4096];
        s.prefill_graphs(&prefill_caps).unwrap();
        let mixed_shapes = [
            (2usize, 1usize, 128usize),
            (2, 1, 256),
            (2, 1, 512),
            (2, 1, 1024),
            (4, 1, 128),
            (4, 1, 256),
            (4, 1, 512),
            (4, 1, 1024),
        ];
        s.mixed_graphs(&mixed_shapes).unwrap();
        let mut graphs = super::tests::duration_graphs(18);
        graphs.retain(|g| !g.kind.is_prefill() || prefill_caps.contains(&g.token_capacity));
        for g in &mut graphs {
            match (g.kind, g.batch_capacity, g.token_capacity) {
                (GraphKind::Prefill, _, cap) => {
                    g.estimated_duration_ns = if cold_start && cap != 128 {
                        0
                    } else {
                        (10 + cap as u64 / 64) * MS
                    };
                }
                (GraphKind::Decode, b, _) => g.estimated_duration_ns = (12 + b as u64) * MS,
                _ => {}
            }
        }
        for (idx, &(b, w, p)) in mixed_shapes.iter().enumerate() {
            graphs.push(crate::execution::GraphDescriptor {
                tuned_bindings: vec![],
                confidence_width: 0,
                name: format!("mixed-{b}-{w}-{p}"),
                kind: GraphKind::Mixed,
                sampling_mode: SamplingMode::General,
                draft_tokens: 0,
                handle: 700 + idx,
                batch_capacity: b,
                token_capacity: w,
                packed_token_capacity: 0,
                prefill_capacity: p,
                estimated_duration_ns: (20 + p as u64 / 64 + b as u64) * MS,
                input_bindings: vec![],
                });
        }
        let build_sched = |horizon: f64| {
            let mut sched = RequestScheduler::new(
                [19; 32],
                SchedulerLimits {
                    max_active: 18,
                    request_slots: 18,
                    max_sequence_tokens: prompt_tokens + 512,
                    prefill_chunk_size: 4096,
                    pages: 300_000,
                    snapshots: 4,
                },
                template.capabilities.clone(),
            )
            .unwrap();
            sched.prefill_graphs(&prefill_caps).unwrap();
            sched.mixed_graphs(&mixed_shapes).unwrap();
            sched.measured_graph_durations(&graphs).unwrap();
            sched
                .configure_policy(PolicyConfig {
                    coalescing_horizon_tokens: horizon,
                    ..PolicyConfig::throughput()
                })
                .unwrap();
            let d0 = add(&mut sched, 1, 128, 200);
            let d1 = add(&mut sched, 2, 128, 200);
            ready(&mut sched, &[d0, d1]);
            for id in 3..=18 {
                let h = add(&mut sched, id, prompt_tokens, 200);
                initialize(&mut sched, h);
            }
            sched
        };
        drop(s);

        let s_base = build_sched(0.0);
        super::cost::ENTRY_LOOKUPS.set(0);
        let t0 = std::time::Instant::now();
        let _ = s_base.select_plan();
        let base_us = t0.elapsed().as_micros();
        let base_lookups = super::cost::ENTRY_LOOKUPS.get();

        let s_coal = build_sched(64.0);
        super::cost::ENTRY_LOOKUPS.set(0);
        let t1 = std::time::Instant::now();
        let plan = s_coal.select_plan().expect("long-prompt select_plan");
        let coal_us = t1.elapsed().as_micros();
        let coal_lookups = super::cost::ENTRY_LOOKUPS.get();
        println!(
            "LONG_PROMPT_COALESCING prompt={prompt_tokens} cold_start={cold_start} lookups={base_lookups}->{coal_lookups} us={base_us}->{coal_us}"
        );
        let extra = coal_lookups.saturating_sub(base_lookups);
        // Catalog bound covers one pass over decode + prefill + mixed catalogs plus checkpoint
        // planning if coalescing switches the winning plan from Decode to Prefill.
        let catalog_bound =
            s_coal.costs.batches(GraphKind::Decode).len() + prefill_caps.len() * 3 + mixed_shapes.len() + 24;
        assert!(
            extra <= catalog_bound,
            "prompt={prompt_tokens} cold_start={cold_start}: extra ENTRY_LOOKUPS={extra} exceeded catalog bound {catalog_bound} (base={base_lookups}, coal={coal_lookups}, plan={:?})",
            plan.step.kind
        );
    }
}


#[test]
fn coalescing_bounded_1d_dp_adversarial_catalogs_and_large_catalog_truncation() {
    // 1. Adversarial 25-bucket 64-aligned catalog that caused exponential branch-and-bound blowup:
    //    [16000, 16064, ..., 16000 + 64 * 23, 262144], rem = 192064.
    let mut caps_64: Vec<usize> = (0..24).map(|i| 16000 + 64 * i).collect();
    caps_64.push(262_144);
    let buckets_64: Vec<(usize, u64)> = caps_64
        .iter()
        .enumerate()
        .map(|(i, &cap)| {
            let rate = if i == 0 {
                0.010002
            } else if i == caps_64.len() - 1 {
                0.010000
            } else {
                0.010050
            };
            (cap, (cap as f64 * rate * MS as f64).round() as u64)
        })
        .collect();

    assert_eq!(super::policy::test_min_prefill_time_ms(&buckets_64, 0), Some(0.0));
    let t0 = std::time::Instant::now();
    let res_64 = super::policy::test_min_prefill_time_ms(&buckets_64, 192_064)
        .expect("bounded 1D DP must solve 25-bucket 64-aligned catalog");
    let elapsed_64 = t0.elapsed();
    assert!(res_64.is_finite() && res_64 > 0.0);
    assert!(
        elapsed_64 < std::time::Duration::from_millis(5),
        "25-bucket 64-aligned DP took {:?} (must be < 5ms)",
        elapsed_64
    );

    // Exercise the exact same 25-bucket 64-aligned catalog end-to-end through RequestScheduler.
    let template = super::tests::scheduler(8, 128, 16);
    let mut s = RequestScheduler::new(
        [23; 32],
        SchedulerLimits {
            max_active: 8,
            request_slots: 8,
            max_sequence_tokens: 300_000,
            prefill_chunk_size: 262_144,
            pages: 64_000,
            snapshots: 4,
        },
        template.capabilities.clone(),
    )
    .unwrap();
    s.prefill_graphs(&caps_64).unwrap();
    let mut graphs = super::tests::duration_graphs(8);
    graphs.retain(|g| !g.kind.is_prefill());
    for g in &mut graphs {
        match (g.kind, g.batch_capacity) {
            (GraphKind::Decode, 4) => g.estimated_duration_ns = 20 * MS,
            (GraphKind::Decode, 8) => g.estimated_duration_ns = 28 * MS,
            (GraphKind::Decode, b) => g.estimated_duration_ns = (16 + b as u64) * MS,
            _ => {}
        }
    }
    for (idx, &(cap, nanos)) in buckets_64.iter().enumerate() {
        graphs.push(crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 0,
            name: format!("prefill-{cap}"),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            draft_tokens: 0,
            handle: 300 + idx,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: nanos,
            input_bindings: vec![],
        });
    }
    s.measured_graph_durations(&graphs).unwrap();
    s.configure_policy(PolicyConfig::throughput()).unwrap();
    let decs: Vec<_> = (1..=4).map(|id| add(&mut s, id, 128, 200)).collect();
    ready(&mut s, &decs);
    let p0 = add(&mut s, 5, 192_064, 200);
    for id in 6..=8 {
        let h = add(&mut s, id, 192_064, 200);
        initialize(&mut s, h);
    }
    initialize(&mut s, p0);
    let t_sched = std::time::Instant::now();
    let (vals, _, _) = s.lane_values(0);
    let delta = s.prefill_coalescing_delta_ms(
        s.request(p0).unwrap(),
        0,
        16_000,
        vals[p0.slot as usize],
    );
    let elapsed_sched = t_sched.elapsed();
    assert!(vals[p0.slot as usize].coalesce_before_ms > 0.0 && delta > 0.0);
    assert!(
        elapsed_sched < std::time::Duration::from_millis(5),
        "scheduler 25-bucket 64-aligned lane_values + delta took {:?} (must be < 5ms)",
        elapsed_sched
    );

    // Verify strict monotonicity across remainders and chunk boundaries.
    let mut prev = 0.0f64;
    for rem in (512..=262_144 * 2).step_by(512) {
        let cur = super::policy::test_min_prefill_time_ms(&buckets_64, rem).unwrap();
        assert!(cur.is_finite() && cur > 0.0);
        assert!(cur >= prev - 1e-12, "non-monotone at rem={rem}: {cur} < {prev}");
        prev = cur;
    }
    let b_lo = super::policy::test_min_prefill_time_ms(&buckets_64, 262_143).unwrap();
    let b_eq = super::policy::test_min_prefill_time_ms(&buckets_64, 262_144).unwrap();
    let b_hi = super::policy::test_min_prefill_time_ms(&buckets_64, 262_145).unwrap();
    assert!(b_lo <= b_eq + 1e-12 && b_eq <= b_hi + 1e-12);

    // 2. Adversarial 25-bucket gcd=2 catalog: [500, 502, ..., 546, 8192], rem in {4001, 6001, 7501}.
    let mut caps_2: Vec<usize> = (0..24).map(|i| 500 + 2 * i).collect();
    caps_2.push(8192);
    let buckets_2: Vec<(usize, u64)> = caps_2
        .iter()
        .enumerate()
        .map(|(i, &cap)| {
            let rate = if i == 0 {
                0.010002
            } else if i == caps_2.len() - 1 {
                0.010000
            } else {
                0.010050
            };
            (cap, (cap as f64 * rate * MS as f64).round() as u64)
        })
        .collect();
    let t2 = std::time::Instant::now();
    for rem in [4001usize, 6001, 7501] {
        let v = super::policy::test_min_prefill_time_ms(&buckets_2, rem).unwrap();
        assert!(v.is_finite() && v > 0.0);
    }
    let elapsed_2 = t2.elapsed();
    assert!(
        elapsed_2 < std::time::Duration::from_millis(5),
        "25-bucket gcd=2 DP took {:?} (must be < 5ms)",
        elapsed_2
    );
    let mut prev2 = 0.0f64;
    for rem in (1..=8192 * 2).step_by(17) {
        let cur = super::policy::test_min_prefill_time_ms(&buckets_2, rem).unwrap();
        assert!(cur >= prev2 - 1e-12, "gcd=2 non-monotone at rem={rem}: {cur} < {prev2}");
        prev2 = cur;
    }

    // 3. Oversized catalog (> 32 capacities) must retain the largest (highest-throughput) capacities.
    let big_caps: Vec<usize> = (1..=36).map(|i| i * 64).collect();
    let mut s_big = RequestScheduler::new(
        [24; 32],
        SchedulerLimits {
            max_active: 8,
            request_slots: 8,
            max_sequence_tokens: 4096,
            prefill_chunk_size: 2304,
            pages: 2048,
            snapshots: 4,
        },
        template.capabilities.clone(),
    )
    .unwrap();
    s_big.prefill_graphs(&big_caps).unwrap();
    let mut bg = super::tests::duration_graphs(8);
    bg.retain(|g| !g.kind.is_prefill());
    for g in &mut bg {
        match (g.kind, g.batch_capacity) {
            (GraphKind::Decode, 4) => g.estimated_duration_ns = 20 * MS,
            (GraphKind::Decode, 8) => g.estimated_duration_ns = 28 * MS,
            (GraphKind::Decode, b) => g.estimated_duration_ns = (16 + b as u64) * MS,
            _ => {}
        }
    }
    for (idx, &cap) in big_caps.iter().enumerate() {
        bg.push(crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 0,
            name: format!("prefill-{cap}"),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            draft_tokens: 0,
            handle: 400 + idx,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: (20 + cap as u64 / 64) * MS,
            input_bindings: vec![],
        });
    }
    s_big.measured_graph_durations(&bg).unwrap();
    s_big.configure_policy(PolicyConfig::throughput()).unwrap();
    let decs_big: Vec<_> = (1..=4).map(|id| add(&mut s_big, id, 128, 200)).collect();
    ready(&mut s_big, &decs_big);
    let req_big = add(&mut s_big, 5, 2304, 200);
    for id in 6..=8 {
        let h = add(&mut s_big, id, 2304, 200);
        initialize(&mut s_big, h);
    }
    initialize(&mut s_big, req_big);
    let (v_big, _, _) = s_big.lane_values(0);
    // Largest capacity 2304 = 36 * 64 has duration 20 + 36 = 56 ms; if truncated ascending it
    // would be dropped and 2304 would need two smaller chunks (>= 76 ms).
    assert!(
        (v_big[req_big.slot as usize].coalesce_before_ms - 56.0).abs() < 1e-9,
        "expected largest capacity 2304 (56ms) to be retained, got {}ms",
        v_big[req_big.slot as usize].coalesce_before_ms
    );
}

#[test]
fn coalescing_terminal_prefill_subset_catalog_phase_invariant_telescoping() {
    // Exact subset-terminal catalog: prefill=[512: 29 ms, 4096: 80 ms], terminal=[4096: 95 ms].
    // Verify phase-invariant potential on BOTH:
    //   1. Normal multi-chunk path (5000 -> 904 -> 0, deferred_prefill=false)
    //   2. Deferred multi-chunk path (4596 -> 500 -> 0, deferred_prefill=false -> true)
    //   3. Long prompt (40960 = 10 * 4096) priced with 9 * Prefill(80) + 1 * Terminal(95) = 815ms.
    let limits = SchedulerLimits {
        max_active: 8,
        request_slots: 8,
        pages: 8192,
        prefill_chunk_size: 4096,
        max_sequence_tokens: 49_152,
        snapshots: 4,
    };
    let build_subset_sched = || {
        let mut s = prefill_catalog_engine(
            limits,
            &[512, 4096],
            &[4096],
            true,
            |cap| if cap == 512 { 29 * MS } else { 80 * MS },
            |_| 95 * MS,
        );
        let mut dg = super::tests::duration_graphs(8);
        dg.retain(|g| !g.kind.is_prefill());
        for g in &mut dg {
            match (g.kind, g.batch_capacity) {
                (GraphKind::Decode, 4) => g.estimated_duration_ns = 20 * MS,
                (GraphKind::Decode, 8) => g.estimated_duration_ns = 28 * MS,
                (GraphKind::Decode, b) => g.estimated_duration_ns = (16 + b as u64) * MS,
                _ => {}
            }
        }
        for &(cap, dur) in &[(512usize, 29 * MS), (4096, 80 * MS)] {
            dg.push(crate::execution::GraphDescriptor {
                tuned_bindings: vec![],
                confidence_width: 0,
                name: format!("prefill-{cap}"),
                kind: GraphKind::Prefill,
                sampling_mode: SamplingMode::General,
                draft_tokens: 0,
                handle: 100 + cap,
                batch_capacity: 1,
                token_capacity: cap,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: dur,
                input_bindings: vec![],
            });
        }
        dg.push(crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 0,
            name: "terminal-prefill-4096".into(),
            kind: GraphKind::TerminalPrefill,
            sampling_mode: SamplingMode::General,
            draft_tokens: 0,
            handle: 14096,
            batch_capacity: 1,
            token_capacity: 4096,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 95 * MS,
            input_bindings: vec![],
        });
        s.measured_graph_durations(&dg).unwrap();
        s.configure_policy(PolicyConfig::throughput()).unwrap();
        s
    };

    // Case 1 & Case 2: normal (5000 -> 904 -> 0) and deferred (4596 -> 500 -> 0).
    for &(prompt, first_chunk, second_chunk, set_deferred, expected_init_ms, expected_d1, expected_d2) in &[
        (5000usize, 4096usize, 904usize, false, 153.0f64, 58.0f64, 95.0f64),
        (4596usize, 4096usize, 500usize, true, 124.0f64, 29.0f64, 95.0f64),
    ] {
        let mut s = build_subset_sched();
        let decs: Vec<_> = (1..=4).map(|id| add(&mut s, id, 512, 200)).collect();
        ready(&mut s, &decs);
        let req = add(&mut s, 5, prompt, 200);
        for id in 6..=8 {
            let h = add(&mut s, id, prompt, 200);
            initialize(&mut s, h);
        }
        initialize(&mut s, req);

        let (v1, _, scale1) = s.lane_values(0);
        let lv1 = v1[req.slot as usize];
        let per_ms1 = lv1.coalesce_per_ms * scale1.exp();
        let init_unlock = per_ms1 * lv1.coalesce_before_ms;
        assert!(
            (lv1.coalesce_before_ms - expected_init_ms).abs() < 1e-9,
            "prompt={prompt}: expected init_ms={expected_init_ms}, got {}",
            lv1.coalesce_before_ms
        );
        let d1 = s.prefill_coalescing_delta_ms(s.request(req).unwrap(), 0, first_chunk, lv1);
        assert!(
            (d1 - expected_d1).abs() < 1e-9,
            "prompt={prompt}: expected d1={expected_d1}, got {d1}"
        );

        {
            let r_mut = s.request_mut(req).unwrap();
            r_mut.consumed_tokens = first_chunk as u64;
            r_mut.scheduled_consumed = first_chunk as u64;
            r_mut.deferred_prefill = set_deferred;
        }
        let (v2, _, scale2) = s.lane_values(0);
        let lv2 = v2[req.slot as usize];
        let per_ms2 = lv2.coalesce_per_ms * scale2.exp();
        let d2 = s.prefill_coalescing_delta_ms(
            s.request(req).unwrap(),
            first_chunk as u64,
            second_chunk,
            lv2,
        );
        assert!(
            (d2 - expected_d2).abs() < 1e-9,
            "prompt={prompt} deferred={set_deferred}: expected d2={expected_d2}, got {d2}"
        );
        let total_credit = per_ms1 * d1 + per_ms2 * d2;
        assert!(
            total_credit / init_unlock <= 1.0 + 1e-9 && total_credit / init_unlock >= 1.0 - 1e-9,
            "prompt={prompt} deferred={set_deferred}: total_credit/V_unlock = {}",
            total_credit / init_unlock
        );
    }

    // Case 3: 40960-token prompt uses 9 * Prefill(80ms) + 1 * TerminalPrefill(95ms) = 815ms.
    let mut s_long = build_subset_sched();
    let decs: Vec<_> = (1..=4).map(|id| add(&mut s_long, id, 512, 200)).collect();
    ready(&mut s_long, &decs);
    let req_long = add(&mut s_long, 5, 40_960, 200);
    for id in 6..=8 {
        let h = add(&mut s_long, id, 40_960, 200);
        initialize(&mut s_long, h);
    }
    initialize(&mut s_long, req_long);
    let (v_long, _, _) = s_long.lane_values(0);
    assert!(
        (v_long[req_long.slot as usize].coalesce_before_ms - 815.0).abs() < 1e-9,
        "expected 9*80 + 95 = 815ms, got {}ms",
        v_long[req_long.slot as usize].coalesce_before_ms
    );
}

#[test]
fn coalescing_context_scaled_remainder_eliminates_chunk_multiple_cliff() {
    // Prefill(128)=18ms (constant), Prefill(4096) observed at (0, 80ms), (8192, 92ms), (32768, 128ms).
    // Evaluating remainder DP at ref_pos + full_chunks * chunk_cap eliminates the 3.67x boundary
    // cliff at exact multiples of 4096 (32K, 128K, 256K) while keeping T_min strictly monotone
    // and telescoping <= 1x.
    let template = super::tests::scheduler(8, 128, 16);
    let mut s = RequestScheduler::new(
        [25; 32],
        SchedulerLimits {
            max_active: 8,
            request_slots: 8,
            max_sequence_tokens: 300_000,
            prefill_chunk_size: 4096,
            pages: 64_000,
            snapshots: 4,
        },
        template.capabilities.clone(),
    )
    .unwrap();
    s.prefill_graphs(&[128, 4096]).unwrap();
    let mut graphs = super::tests::duration_graphs(8);
    graphs.retain(|g| !g.kind.is_prefill() || matches!(g.token_capacity, 128 | 4096));
    for g in &mut graphs {
        match (g.kind, g.batch_capacity, g.token_capacity) {
            (GraphKind::Prefill, _, 128) => g.estimated_duration_ns = 18 * MS,
            (GraphKind::Prefill, _, 4096) => g.estimated_duration_ns = 80 * MS,
            (GraphKind::Decode, 4, _) => g.estimated_duration_ns = 20 * MS,
            (GraphKind::Decode, 8, _) => g.estimated_duration_ns = 28 * MS,
            (GraphKind::Decode, b, _) => g.estimated_duration_ns = (16 + b as u64) * MS,
            _ => {}
        }
    }
    s.measured_graph_durations(&graphs).unwrap();
    s.configure_policy(PolicyConfig::throughput()).unwrap();
    for &(pos, ns) in &[(0u64, 80 * MS), (8192, 92 * MS), (32768, 128 * MS)] {
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(ns);
        s.observe_execution(
            &ScheduledStep {
                draft_tokens: 0,
                kind: GraphKind::Prefill,
                batch_capacity: 1,
                token_capacity: 4096,
                packed_token_capacity: 0,
                mixed: None,
                lanes: vec![ScheduledLane {
                    request: RequestHandle { slot: 0, generation: 1 },
                    start_position: pos,
                    tokens: 4096,
                }],
                requires_feedback: true,
            },
            crate::execution::ExecutionTiming {
                gpu_ns,
                wall_ns: ns,
                queued: false,
                readiness: None,
            },
        );
    }

    let decs: Vec<_> = (1..=4).map(|id| add(&mut s, id, 128, 200)).collect();
    ready(&mut s, &decs);
    let p_32k = add(&mut s, 5, 32_768, 200);
    let p_128k = add(&mut s, 6, 131_072, 200);
    let p_256k = add(&mut s, 7, 262_144, 200);
    let p_256k_plus = add(&mut s, 8, 262_144 + 128, 200);
    for h in [p_32k, p_128k, p_256k, p_256k_plus] {
        initialize(&mut s, h);
    }
    let (vals, _, _) = s.lane_values(0);
    for (label, handle, tokens) in [
        ("32K", p_32k, 32_768usize),
        ("128K", p_128k, 131_072usize),
        ("256K", p_256k, 262_144usize),
    ] {
        let lv = vals[handle.slot as usize];
        let r = s.request(handle).unwrap();
        let d_128 = s.prefill_coalescing_delta_ms(r, 0, 128, lv);
        let d_4096 = s.prefill_coalescing_delta_ms(r, 0, 4096, lv);
        assert!(
            d_128 / 18.0 <= d_4096 / 80.0 + 1e-9,
            "{label}: context-scaled remainder cliff persisted (d_128={d_128}, d_4096={d_4096})"
        );
        // Verify strict <= 1x telescoping across 128 + rest.
        let d_rest = s.prefill_coalescing_delta_ms(r, 128, tokens - 128, lv);
        assert!(
            (d_128 + d_rest) / lv.coalesce_before_ms <= 1.0 + 1e-9,
            "{label}: telescoping exceeded 1x: ({d_128} + {d_rest}) / {}",
            lv.coalesce_before_ms
        );
    }
    // Verify monotonicity across the 256K boundary: T_min(256K - 128) <= T_min(256K) < T_min(256K + 128).
    let t_256k = vals[p_256k.slot as usize].coalesce_before_ms;
    let t_256k_plus = vals[p_256k_plus.slot as usize].coalesce_before_ms;
    let d_step_down = s.prefill_coalescing_delta_ms(
        s.request(p_256k).unwrap(),
        0,
        128,
        vals[p_256k.slot as usize],
    );
    let t_256k_minus = t_256k - d_step_down;
    assert!(t_256k_minus <= t_256k + 1e-9 && t_256k < t_256k_plus);
}


#[test]
fn coalescing_coarse_dp_downward_quantization_prevents_phantom_slicing_and_prices_small_tails() {
    // 1. Coarse 64-aligned catalogs (step = 512, limit = 512):
    //    [16000..17472, 262144] and [512, 16000..17472, 262144].
    //    Conservative downward quantization must yield T_min(m*262144 - 1) == T_min(m*262144)
    //    (zero phantom 1-token cliff) and RequestScheduler::select_plan() must pick Prefill(262144)
    //    on an exact 262144-token prompt rather than slicing a 16000- or 512-token sliver.
    let base_caps: Vec<usize> = (0..24).map(|i| 16_000 + 64 * i).chain([262_144]).collect();
    let with_512_caps: Vec<usize> = std::iter::once(512).chain(base_caps.iter().copied()).collect();
    for (label, caps) in [("no_512", &base_caps), ("with_512", &with_512_caps)] {
        let buckets: Vec<(usize, u64)> = caps
            .iter()
            .enumerate()
            .map(|(i, &cap)| {
                let rate = if cap == 262_144 {
                    0.010000
                } else if cap == 16_000 {
                    0.010002
                } else if cap == 512 {
                    0.010060
                } else {
                    let _ = i;
                    0.010050
                };
                (cap, (cap as f64 * rate * MS as f64).round() as u64)
            })
            .collect();
        let t_262143 = super::policy::test_min_prefill_time_ms(&buckets, 262_143).unwrap();
        let t_262144 = super::policy::test_min_prefill_time_ms(&buckets, 262_144).unwrap();
        let t_524287 = super::policy::test_min_prefill_time_ms(&buckets, 524_287).unwrap();
        let t_524288 = super::policy::test_min_prefill_time_ms(&buckets, 524_288).unwrap();
        assert!(
            (t_262143 - t_262144).abs() < 1e-9,
            "{label}: phantom 1-token cliff at chunk_cap: T(262143)={t_262143} != T(262144)={t_262144}"
        );
        assert!(
            (t_524287 - t_524288).abs() < 1e-9,
            "{label}: phantom 1-token cliff at 2*chunk_cap: T(524287)={t_524287} != T(524288)={t_524288}"
        );

        // End-to-end select_plan() on an exact 262144-token prompt must choose Prefill(262144).
        let template = super::tests::scheduler(8, 128, 16);
        let mut s = RequestScheduler::new(
            [31; 32],
            SchedulerLimits {
                max_active: 8,
                request_slots: 8,
                max_sequence_tokens: 300_000,
                prefill_chunk_size: 262_144,
                pages: 64_000,
                snapshots: 4,
            },
            template.capabilities.clone(),
        )
        .unwrap();
        s.prefill_graphs(caps).unwrap();
        let mut graphs = super::tests::duration_graphs(8);
        graphs.retain(|g| !g.kind.is_prefill());
        for g in &mut graphs {
            match (g.kind, g.batch_capacity) {
                (GraphKind::Decode, 4) => g.estimated_duration_ns = 20 * MS,
                (GraphKind::Decode, 8) => g.estimated_duration_ns = 28 * MS,
                (GraphKind::Decode, b) => g.estimated_duration_ns = (16 + b as u64) * MS,
                _ => {}
            }
        }
        for (idx, &(cap, nanos)) in buckets.iter().enumerate() {
            graphs.push(crate::execution::GraphDescriptor {
                tuned_bindings: vec![],
                confidence_width: 0,
                name: format!("prefill-{cap}"),
                kind: GraphKind::Prefill,
                sampling_mode: SamplingMode::General,
                draft_tokens: 0,
                handle: 400 + idx,
                batch_capacity: 1,
                token_capacity: cap,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: nanos,
                input_bindings: vec![],
            });
        }
        s.measured_graph_durations(&graphs).unwrap();
        s.configure_policy(PolicyConfig {
            token_fairness: 0.0,
            delivery_fairness: 0.0,
            decode_age_price: 0.0,
            coalescing_horizon_tokens: 64.0,
            ..PolicyConfig::default()
        })
        .unwrap();
        let decs: Vec<_> = (1..=4).map(|id| add(&mut s, id, 128, 200)).collect();
        ready(&mut s, &decs);
        for id in 5..=8 {
            let h = add(&mut s, id, 262_144, 200);
            initialize(&mut s, h);
        }
        let plan = s.select_plan().expect("select_plan on exact 262144 prompt");
        assert_eq!(
            (plan.step.kind, plan.step.token_capacity),
            (GraphKind::Prefill, 262_144),
            "{label}: expected Prefill(262144), got {:?}({})",
            plan.step.kind,
            plan.step.token_capacity
        );
    }

    // 2. Exact single-launch remainder pricing for rem <= cap < step (rem=5, cap=128, step=512).
    let small_tail_buckets = [
        (128usize, 18 * MS),
        (16_000, 160_032_000),
        (262_144, 2_621_440_000),
    ];
    let t_rem5 = super::policy::test_min_prefill_time_ms(&small_tail_buckets, 5).unwrap();
    let t_rem128 = super::policy::test_min_prefill_time_ms(&small_tail_buckets, 128).unwrap();
    let t_rem129 = super::policy::test_min_prefill_time_ms(&small_tail_buckets, 129).unwrap();
    let t_rem262143 = super::policy::test_min_prefill_time_ms(&small_tail_buckets, 262_143).unwrap();
    let t_rem262144 = super::policy::test_min_prefill_time_ms(&small_tail_buckets, 262_144).unwrap();
    assert!((t_rem5 - 18.0).abs() < 1e-9, "expected exact single-launch 18ms for rem=5, got {t_rem5}");
    assert!((t_rem128 - 18.0).abs() < 1e-9, "expected exact single-launch 18ms for rem=128, got {t_rem128}");
    assert!((t_rem129 - 72.0).abs() < 1e-9, "expected feasible 4*18=72ms for rem=129, got {t_rem129}");
    assert!((t_rem262143 - t_rem262144).abs() < 1e-9);

    // 3. Adversarial small-bucket coarse catalogs (step=32, limit=512): zero phantom cliffs
    //    and feasible pricing for intermediate remainders.
    let tiny_33 = [(33usize, 300_000u64), (16_384, 100 * MS)];
    assert!((super::policy::test_min_prefill_time_ms(&tiny_33, 16_383).unwrap() - 100.0).abs() < 1e-9);
    assert!((super::policy::test_min_prefill_time_ms(&tiny_33, 33).unwrap() - 0.30).abs() < 1e-9);

    let tiny_floor = [
        (1usize, 10 * MS),
        (3, 10_200_000),
        (7, 10_500_000),
        (16_384, 100 * MS),
    ];
    assert!((super::policy::test_min_prefill_time_ms(&tiny_floor, 1).unwrap() - 10.0).abs() < 1e-9);
    assert!((super::policy::test_min_prefill_time_ms(&tiny_floor, 5).unwrap() - 10.5).abs() < 1e-9);
    assert!((super::policy::test_min_prefill_time_ms(&tiny_floor, 100).unwrap() - 100.0).abs() < 1e-9);
    assert!((super::policy::test_min_prefill_time_ms(&tiny_floor, 16_383).unwrap() - 100.0).abs() < 1e-9);

    let tiny_low = [
        (1usize, 150_000u64),
        (3, 200_000),
        (7, 250_000),
        (16_384, 100 * MS),
    ];
    assert!((super::policy::test_min_prefill_time_ms(&tiny_low, 16_383).unwrap() - 100.0).abs() < 1e-9);
    assert!((super::policy::test_min_prefill_time_ms(&tiny_low, 7).unwrap() - 0.25).abs() < 1e-9);
}

#[test]
fn coalescing_scope_cache_invalidates_across_select_plan_duration_updates() {
    // Verify that CoalescingScopeCache invalidates across PlanningScope boundaries so
    // updated graph durations immediately take effect in both scoped lane_values()
    // and select_plan() candidate ranking (including when only an unselected tail
    // bucket changes duration while competing candidates' own denominators stay fixed).
    let build_scheduler = || {
        let template = super::tests::scheduler(8, 128, 16);
        let mut s = RequestScheduler::new(
            [33; 32],
            SchedulerLimits {
                max_active: 8,
                request_slots: 8,
                max_sequence_tokens: 4096,
                prefill_chunk_size: 1024,
                pages: 4096,
                snapshots: 4,
            },
            template.capabilities.clone(),
        )
        .unwrap();
        s.prefill_graphs(&[128, 512, 1024]).unwrap();
        let mut graphs = super::tests::duration_graphs(8);
        graphs.retain(|g| !g.kind.is_prefill() || matches!(g.token_capacity, 128 | 512 | 1024));
        for g in &mut graphs {
            match (g.kind, g.batch_capacity, g.token_capacity) {
                (GraphKind::Prefill, _, 128) => g.estimated_duration_ns = 18 * MS,
                (GraphKind::Prefill, _, 512) => g.estimated_duration_ns = 29 * MS,
                (GraphKind::Prefill, _, 1024) => g.estimated_duration_ns = 39 * MS,
                (GraphKind::Decode, 4, _) => g.estimated_duration_ns = 20 * MS,
                (GraphKind::Decode, 8, _) => g.estimated_duration_ns = 28 * MS,
                (GraphKind::Decode, b, _) => g.estimated_duration_ns = (16 + b as u64) * MS,
                _ => {}
            }
        }
        s.measured_graph_durations(&graphs).unwrap();
        s.configure_policy(PolicyConfig {
            token_fairness: 0.0,
            delivery_fairness: 0.0,
            decode_age_price: 0.0,
            coalescing_horizon_tokens: 64.0,
            ..PolicyConfig::default()
        })
        .unwrap();
        let decs: Vec<_> = (1..=4).map(|id| add(&mut s, id, 128, 200)).collect();
        ready(&mut s, &decs);
        let mut prefs = Vec::new();
        for id in 5..=8 {
            let h = add(&mut s, id, 550, 200);
            initialize(&mut s, h);
            prefs.push(h);
        }
        (s, prefs)
    };

    let observe_prefill = |s: &mut RequestScheduler, cap: usize, dur_ns: u64| {
        for _ in 0..8 {
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(dur_ns);
            s.observe_execution(
                &ScheduledStep {
                    draft_tokens: 0,
                    kind: GraphKind::Prefill,
                    batch_capacity: 1,
                    token_capacity: cap,
                    packed_token_capacity: 0,
                    mixed: None,
                    lanes: vec![ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position: 0,
                        tokens: cap,
                    }],
                    requires_feedback: true,
                },
                crate::execution::ExecutionTiming {
                    gpu_ns,
                    wall_ns: dur_ns,
                    queued: false,
                    readiness: None,
                },
            );
        }
    };

    // Part (a): Direct DP cache check inside a second PlanningScope after slowing
    // Prefill(1024) from 39ms to 250ms; T_min(550) must move from 39.0ms to 47.0ms
    // (Prefill(512)=29ms + Prefill(128)=18ms) rather than returning stale 39.0ms.
    let (mut s, prefs) = build_scheduler();
    let plan1 = s.select_plan().expect("first select_plan");
    assert_eq!((plan1.step.kind, plan1.step.token_capacity), (GraphKind::Prefill, 1024));
    let before_update_ms = {
        let _scope = s.checkpoint_planning_scope();
        s.lane_values(0).0[prefs[0].slot as usize].coalesce_before_ms
    };
    assert!(
        (before_update_ms - 39.0).abs() < 1e-6,
        "expected initial T_min(550)=39.0ms, got {before_update_ms}"
    );

    observe_prefill(&mut s, 1024, 250 * MS);
    let after_update_ms = {
        let _scope = s.checkpoint_planning_scope();
        s.lane_values(0).0[prefs[0].slot as usize].coalesce_before_ms
    };
    assert!(
        (after_update_ms - 47.0).abs() < 1e-6,
        "stale PlanningScope cache kept T_min(550)={after_update_ms}ms instead of 47.0ms"
    );
    let plan2 = s.select_plan().expect("second select_plan after duration observation");
    assert_ne!(
        (plan2.step.kind, plan2.step.token_capacity),
        (GraphKind::Prefill, 1024),
        "stale PlanningScope cache kept selecting slow Prefill(1024)"
    );

    // Part (b): Unselected tail bucket invalidation across select_plan() calls.
    // Prefill(512)=29ms and Prefill(1024)=39ms stay unchanged while only the
    // unselected tail bucket Prefill(128) speeds up from 18ms -> 8ms.
    // T_min(550) drops 39 -> 37ms and T_min(38) drops 18 -> 8ms, lifting
    // Prefill(512)'s coalescing rate from 21/29 (0.724) to 29/29 (1.000) above
    // Prefill(1024)'s 37/39 (0.949) strictly through CoalescingScopeCache invalidation.
    let (mut s_tail, prefs_tail) = build_scheduler();
    let plan_before = s_tail.select_plan().expect("select_plan before tail update");
    assert_eq!(
        (plan_before.step.kind, plan_before.step.token_capacity),
        (GraphKind::Prefill, 1024)
    );
    observe_prefill(&mut s_tail, 128, 8 * MS);
    let updated_tail_ms = {
        let _scope = s_tail.checkpoint_planning_scope();
        s_tail.lane_values(0).0[prefs_tail[0].slot as usize].coalesce_before_ms
    };
    assert!(
        (updated_tail_ms - 37.0).abs() < 1e-6,
        "expected invalidated T_min(550)=37.0ms (29+8ms), got {updated_tail_ms}"
    );
    let plan_after = s_tail.select_plan().expect("select_plan after unselected tail update");
    assert_eq!(
        (plan_after.step.kind, plan_after.step.token_capacity),
        (GraphKind::Prefill, 512),
        "select_plan() failed to flip Prefill(1024) -> Prefill(512) after unselected tail bucket speedup"
    );
}

#[test]
fn coalescing_scope_cache_zero_intercept_context_scaled_no_order_poisoning() {
    // Regression test for order-dependent CoalescingScopeCache poisoning when a
    // context-scaled predictor has intercept_ns == 0.0 and slope_per_pos_ns > 0.0.
    // Evaluating Request A (ref_pos=0) before Request B (ref_pos=4096) inside a
    // PlanningScope must never poison cache.model_state to Ready or None.
    let run_case = |measure_2048: bool| {
        let template = super::tests::scheduler(8, 128, 16);
        let mut s = RequestScheduler::new(
            [34; 32],
            SchedulerLimits {
                max_active: 8,
                request_slots: 8,
                max_sequence_tokens: 65_536,
                prefill_chunk_size: 2048,
                pages: 8192,
                snapshots: 4,
            },
            template.capabilities.clone(),
        )
        .unwrap();
        s.prefill_graphs(&[1024, 2048]).unwrap();
        let mut graphs = super::tests::duration_graphs(8);
        graphs.retain(|g| !g.kind.is_prefill() || matches!(g.token_capacity, 1024 | 2048));
        for g in &mut graphs {
            match (g.kind, g.batch_capacity, g.token_capacity) {
                (GraphKind::Prefill, _, 1024) => g.estimated_duration_ns = 0,
                (GraphKind::Prefill, _, 2048) => {
                    g.estimated_duration_ns = if measure_2048 { 30 * MS } else { 0 }
                }
                (GraphKind::Decode, 4, _) => g.estimated_duration_ns = 20 * MS,
                (GraphKind::Decode, 8, _) => g.estimated_duration_ns = 28 * MS,
                (GraphKind::Decode, b, _) => g.estimated_duration_ns = (16 + b as u64) * MS,
                _ => {}
            }
        }
        s.measured_graph_durations(&graphs).unwrap();
        s.configure_policy(PolicyConfig::throughput()).unwrap();

        let decs: Vec<_> = (1..=4).map(|id| add(&mut s, id, 128, 200)).collect();
        ready(&mut s, &decs);

        // Reset costs after bringing decoders to Decode so ready()'s prefill steps do
        // not inject a pos=0 sample into Prefill(1024), then observe Prefill(1024)
        // strictly at positive positions (10ms @ pos=4096, 80ms @ pos=32768) so NNLS
        // fits intercept_ns == 0.0, slope_per_pos_ns > 0.0.
        s.costs = super::tests::measured_costs(&graphs);
        s.costs.advance_to(s.now_ns, s.policy.estimate_ttl_ns);
        for &(pos, ns) in &[(4096u64, 10 * MS), (32_768u64, 80 * MS)] {
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(ns);
            s.observe_execution(
                &ScheduledStep {
                    draft_tokens: 0,
                    kind: GraphKind::Prefill,
                    batch_capacity: 1,
                    token_capacity: 1024,
                    packed_token_capacity: 0,
                    mixed: None,
                    lanes: vec![ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position: pos,
                        tokens: 1024,
                    }],
                    requires_feedback: true,
                },
                crate::execution::ExecutionTiming {
                    gpu_ns,
                    wall_ns: ns,
                    queued: false,
                    readiness: None,
                },
            );
        }

        // Request A at ref_pos = 0 precedes Request B at ref_pos = 4096 in slot order.
        let req_a = add(&mut s, 5, 1024, 200);
        initialize(&mut s, req_a);
        let req_b = add(&mut s, 6, 4096 + 1024, 200);
        initialize(&mut s, req_b);
        {
            let rb = s.slots[req_b.slot as usize].request.as_mut().unwrap();
            rb.admission_reused_tokens = 4096;
            rb.scheduled_consumed = 4096;
        }
        assert!(req_a.slot < req_b.slot);

        let aff = s
            .costs
            .prefill_predictor(GraphKind::Prefill, 1024)
            .expect("Prefill(1024) predictor fitted")
            .full_chunk_affine();
        assert_eq!(
            aff.intercept_ns, 0.0,
            "test precondition failed: expected zero-intercept fit, got {aff:?}"
        );
        assert!(
            aff.slope_per_pos_ns > 0.0,
            "test precondition failed: expected positive context slope, got {aff:?}"
        );

        let (uncached, _, _) = s.lane_values(0);
        let (scoped, _, _) = {
            let _scope = s.checkpoint_planning_scope();
            s.lane_values(0)
        };

        let a_uncached = uncached[req_a.slot as usize];
        let a_scoped = scoped[req_a.slot as usize];
        let b_uncached = uncached[req_b.slot as usize];
        let b_scoped = scoped[req_b.slot as usize];

        assert_eq!(
            a_scoped.coalesce_before_ms.to_bits(),
            a_uncached.coalesce_before_ms.to_bits(),
            "measure_2048={measure_2048}: Request A coalesce_before_ms diverged"
        );
        assert_eq!(
            b_scoped.coalesce_before_ms.to_bits(),
            b_uncached.coalesce_before_ms.to_bits(),
            "measure_2048={measure_2048}: Request B coalesce_before_ms poisoned (scoped={}, uncached={})",
            b_scoped.coalesce_before_ms,
            b_uncached.coalesce_before_ms
        );
        assert_eq!(
            b_scoped.coalesce_per_ms.to_bits(),
            b_uncached.coalesce_per_ms.to_bits(),
            "measure_2048={measure_2048}: Request B coalesce_per_ms diverged"
        );
        assert!(
            (b_scoped.coalesce_before_ms - 10.0).abs() < 1e-9,
            "measure_2048={measure_2048}: expected Request B T_min(1024 @ pos=4096)=10.0ms, got {}",
            b_scoped.coalesce_before_ms
        );
        if measure_2048 {
            assert!(
                (a_scoped.coalesce_before_ms - 30.0).abs() < 1e-9,
                "expected Request A T_min(1024 @ pos=0)=30.0ms, got {}",
                a_scoped.coalesce_before_ms
            );
        } else {
            assert_eq!(a_scoped.coalesce_before_ms, 0.0);
        }
    };

    // Guard both CachedModelState::Ready (with Prefill(2048)=30ms present) and
    // CachedModelState::None (only zero-intercept Prefill(1024) measured).
    run_case(true);
    run_case(false);
}

#[test]
fn cohort_shadow_qos_config_validation_and_policy_defaults() {
    assert_eq!(PolicyConfig::default().decode_rate_floor_tok_s, 20.0);
    assert_eq!(PolicyConfig::throughput().decode_rate_floor_tok_s, 0.0);
    for invalid in [-1.0, -0.001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            engine(2, false)
                .configure_policy(PolicyConfig {
                    decode_rate_floor_tok_s: invalid,
                    ..Default::default()
                })
                .is_err(),
            "expected invalid decode_rate_floor_tok_s={invalid} to fail"
        );
    }
    for valid in [0.0, 15.5, 20.0, 40.0] {
        assert!(
            engine(2, false)
                .configure_policy(PolicyConfig {
                    decode_rate_floor_tok_s: valid,
                    ..Default::default()
                })
                .is_ok()
        );
    }
}

#[test]
fn cohort_shadow_qos_bit_identical_when_disabled_or_pure_decode() {
    let build = |floor: f64| {
        let mut s = interactive_engine(8, false);
        s.configure_policy(PolicyConfig {
            decode_rate_floor_tok_s: floor,
            ..Default::default()
        })
        .unwrap();
        s
    };
    // 1. 220 stationary pure-decode steps (prefillers == 0): floor=20.0 is bit-for-bit identical to floor=0.0.
    let mut s_qos = build(20.0);
    let mut s_base = build(0.0);
    let d_qos: Vec<_> = (1..=6).map(|id| add(&mut s_qos, id, 64, 300)).collect();
    let d_base: Vec<_> = (1..=6).map(|id| add(&mut s_base, id, 64, 300)).collect();
    ready(&mut s_qos, &d_qos);
    ready(&mut s_base, &d_base);
    for step_idx in 0..220 {
        assert!(s_qos.cohort_qos_state(0).is_none());
        let (vq, aq, sq) = s_qos.lane_values(0);
        let (vb, ab, sb) = s_base.lane_values(0);
        assert_eq!(aq.to_bits(), ab.to_bits(), "step {step_idx} age_price mismatch");
        assert_eq!(sq.to_bits(), sb.to_bits(), "step {step_idx} scale mismatch");
        for slot in 0..8 {
            assert_eq!(vq[slot].output_token.to_bits(), vb[slot].output_token.to_bits());
            assert_eq!(vq[slot].delivery.to_bits(), vb[slot].delivery.to_bits());
            assert_eq!(vq[slot].guard_budget_ms.to_bits(), 0.0_f64.to_bits());
        }
        let pq = s_qos.select_plan().unwrap();
        let pb = s_base.select_plan().unwrap();
        assert_eq!(pq.step.kind, pb.step.kind);
        assert_eq!(pq.step.batch_capacity, pb.step.batch_capacity);
        assert_eq!(pq.step.lanes.len(), pb.step.lanes.len());
        assert_eq!(
            pq.selection_value_rate().to_bits(),
            pb.selection_value_rate().to_bits(),
            "step {step_idx} score mismatch"
        );
        let f = Fence(s_qos.submitted.0 + 1);
        s_qos.commit(&pq, f).unwrap();
        s_base.commit(&pb, f).unwrap();
        complete(&mut s_qos, &pq, f, 0, false);
        complete(&mut s_base, &pb, f, 0, false);
    }

    // 2. Under throughput policy (floor == 0.0) with mixed decoders + prefillers, qos is inactive.
    let mut tp = interactive_engine(8, false);
    tp.configure_policy(PolicyConfig::throughput()).unwrap();
    let td: Vec<_> = (1..=4).map(|id| add(&mut tp, id, 64, 200)).collect();
    ready(&mut tp, &td);
    let tp_p = add(&mut tp, 5, 512, 200);
    initialize(&mut tp, tp_p);
    assert!(tp.cohort_qos_state(0).is_none());
    let (vtp, _, _) = tp.lane_values(0);
    assert!(vtp.iter().all(|v| v.guard_budget_ms == 0.0));
}

#[test]
fn cohort_shadow_qos_self_calibrates_sm120_vs_gb10_and_handles_cold_start() {
    // 1. SM120-like speculative catalog: B=16, W=4, T_opt=15.6 ms, E[out]=2.62 ->
    //    R_solo = 2.62 / 15.6 = 0.16795 tok/ms (167.95 tok/s),
    //    r_floor = min(0.020, 0.72 * 0.16795) = 0.020 tok/ms (20.0 tok/s),
    //    B_guard = min(max(2.5*15.6=39, 2.62/0.020=131), 4.5*15.6=70.2) = 70.2 ms.
    let mut sm120 = interactive_engine(32, true);
    sm120.enable_speculation(&[1, 2, 4]).unwrap();
    let mut graphs = super::tests::duration_graphs(32);
    for g in &mut graphs {
        if g.kind == GraphKind::Speculative {
            g.estimated_duration_ns = match (g.batch_capacity, g.token_capacity) {
                (16, 4) => 15_600_000,
                (b, w) => (40 + b as u64 * 4 + w as u64 * 5) * MS,
            };
        }
    }
    sm120.measured_graph_durations(&graphs).unwrap();
    let decs: Vec<_> = (1..=16).map(|id| add(&mut sm120, id, 64, 200)).collect();
    ready(&mut sm120, &decs);
    let mut sm_pop = vec![0.0f32; 15];
    sm_pop[0] = 0.80;
    sm_pop[1] = 0.52;
    sm_pop[2] = 0.30;
    for &h in &decs {
        sm120.request_mut(h).unwrap().acceptance =
            super::speculation::AcceptanceProfile::seeded(16, &sm_pop);
    }
    let pre = add(&mut sm120, 17, 512, 200);
    initialize(&mut sm120, pre);
    let qos = sm120.cohort_qos_state(0).expect("SM120 cohort_qos_state");
    assert!((qos.r_floor_tok_ms - 0.020).abs() < 1e-9, "r_floor={}", qos.r_floor_tok_ms);
    assert!((qos.guard_budget_ms - 70.2).abs() < 1e-6, "b_guard={}", qos.guard_budget_ms);

    // 2. 4x GB10-like speculative catalog: B=12, W=4, T_opt=108 ms, E[out]=2.50 ->
    //    R_solo = 2.50 / 108 = 0.023148 tok/ms (23.15 tok/s),
    //    r_floor = min(0.020, 0.72 * 0.023148) = 0.016667 tok/ms (16.67 tok/s),
    //    B_guard = min(max(2.5*108=270, 2.50/0.016667=150), 4.5*108=486) = 270.0 ms.
    let mut gb10 = interactive_engine(16, true);
    gb10.enable_speculation(&[1, 2, 4]).unwrap();
    let mut g_gb10 = super::tests::duration_graphs(16);
    for g in &mut g_gb10 {
        if g.kind == GraphKind::Speculative {
            g.estimated_duration_ns = match (g.batch_capacity, g.token_capacity) {
                (12, 4) => 108 * MS,
                (b, w) => (250 + b as u64 * 20 + w as u64 * 30) * MS,
            };
        }
    }
    gb10.measured_graph_durations(&g_gb10).unwrap();
    let gdecs: Vec<_> = (1..=12).map(|id| add(&mut gb10, id, 64, 200)).collect();
    ready(&mut gb10, &gdecs);
    let mut gb_pop = vec![0.0f32; 15];
    gb_pop[0] = 0.75;
    gb_pop[1] = 0.50;
    gb_pop[2] = 0.25;
    for &h in &gdecs {
        gb10.request_mut(h).unwrap().acceptance =
            super::speculation::AcceptanceProfile::seeded(16, &gb_pop);
    }
    let gpre = add(&mut gb10, 13, 512, 200);
    initialize(&mut gb10, gpre);
    let gqos = gb10.cohort_qos_state(0).expect("GB10 cohort_qos_state");
    let expected_r_floor = 0.72 * (2.50 / 108.0);
    assert!(
        (gqos.r_floor_tok_ms - expected_r_floor).abs() < 1e-4,
        "gb10 r_floor={} vs expected={expected_r_floor}",
        gqos.r_floor_tok_ms
    );
    assert!(
        (gqos.guard_budget_ms - 270.0).abs() < 1e-4,
        "gb10 b_guard={} vs expected=270.0",
        gqos.guard_budget_ms
    );

    // 3. Cold-start unmeasured decode & prefill catalogs fall back cleanly without NaN/Inf.
    let mut cold = interactive_engine(4, false);
    let mut cgraphs = super::tests::duration_graphs(4);
    for g in &mut cgraphs {
        if g.kind == GraphKind::Decode || g.kind.is_prefill() {
            g.estimated_duration_ns = 0;
        }
    }
    cold.measured_graph_durations(&cgraphs).unwrap();
    let cd = add(&mut cold, 1, 64, 100);
    ready(&mut cold, &[cd]);
    let cp = add(&mut cold, 2, 128, 100);
    initialize(&mut cold, cp);
    assert!(cold.cohort_qos_state(0).is_none());
    let (cv, cage, cscale) = cold.lane_values(0);
    assert!(cage.is_finite() && cscale.is_finite());
    assert!(cv.iter().all(|v| v.prefill_token.is_finite() && v.output_token.is_finite() && v.coalesce_per_ms.is_finite()));
}

#[test]
fn cohort_shadow_qos_uniform_scalar_prevents_decode_batch_fracturing() {
    // 8 active decoders with heterogeneous rates (one freshly dipped, seven fast) plus a waiting prefill:
    // uniform phi_cohort keeps all 8 decoders batched in Decode(8) instead of cherry-picking the dipped lane.
    let mut s = interactive_engine(16, false);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 10 * MS);
    set_cost(&mut s, GraphKind::Decode, 2, 1, 11 * MS);
    set_cost(&mut s, GraphKind::Decode, 4, 1, 12 * MS);
    set_cost(&mut s, GraphKind::Decode, 8, 1, 14 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 512, 30 * MS);
    let decs: Vec<_> = (1..=8).map(|id| add(&mut s, id, 64, 200)).collect();
    ready(&mut s, &decs);
    // 1. Single-lane stochastic dip (1 of 8 at 12 tok/s, 7 of 8 at 90 tok/s):
    //    p25 cohort rate stays at 90 tok/s > r_floor so phi_cohort stays attenuated (< 1.0).
    for (idx, &h) in decs.iter().enumerate() {
        let rate = if idx == 7 { 0.012 } else { 0.090 };
        let req = s.request_mut(h).unwrap();
        req.accounting.service.tokens = Some(super::utility::ServicePrice::initial(rate));
        req.accounting.service.prefill_rate = None;
    }
    let p = add(&mut s, 9, 512, 200);
    initialize(&mut s, p);

    let qos_single_dip = s.cohort_qos_state(0).expect("qos active");
    assert!(
        qos_single_dip.phi_cohort < 1.0,
        "single-lane stochastic dip must not defeat p25 attenuation: {}",
        qos_single_dip.phi_cohort
    );

    // 2. Cohort lower-quartile dip (3 of 8 at 12 tok/s < 20 tok/s floor):
    //    phi_cohort restores cleanly to 1.0 (never > 1.0) and keeps all 8 decoders batched together.
    for (idx, &h) in decs.iter().enumerate() {
        let rate = if idx >= 5 { 0.012 } else { 0.090 };
        let req = s.request_mut(h).unwrap();
        req.accounting.service.tokens = Some(super::utility::ServicePrice::initial(rate));
        req.accounting.service.prefill_rate = None;
    }
    let qos = s.cohort_qos_state(0).expect("qos active");
    assert!(
        (qos.phi_cohort - 1.0).abs() < 1e-12,
        "lower-quartile rate below floor must restore full fairness (phi=1.0) without amplifying heterogeneous per-lane fairness: {}",
        qos.phi_cohort
    );

    // Every active decoder must get identical phi_cohort scaling (no per-lane distortion).
    let plan = s.phase_plan(GraphKind::Decode, None);
    assert_eq!(plan.kind, GraphKind::Decode);
    assert_eq!(plan.batch_capacity, 8);
    assert_eq!(
        plan.lanes.len(),
        8,
        "uniform cohort scalar must batch all 8 decoders together without fracturing"
    );
}

#[test]
fn cohort_shadow_qos_aged_smith_rule_orders_short_first_and_prevents_heavy_starvation() {
    let template = super::tests::scheduler(16, 128, 16);
    let mut s = RequestScheduler::new(
        [23; 32],
        SchedulerLimits {
            max_active: 16,
            request_slots: 16,
            max_sequence_tokens: 70_000,
            prefill_chunk_size: 16_384,
            pages: 8192,
            snapshots: 16,
        },
        template.capabilities.clone(),
    )
    .unwrap();
    let caps = [128usize, 512, 1024, 2048, 4096, 8192, 16_384];
    s.prefill_graphs(&caps).unwrap();
    let mut graphs = super::tests::duration_graphs(16);
    graphs.retain(|g| !g.kind.is_prefill() || caps.contains(&g.token_capacity));
    graphs.push(crate::execution::GraphDescriptor {
        tuned_bindings: vec![],
        confidence_width: 0,
        draft_tokens: 0,
        packed_token_capacity: 0,
        name: "prefill-16384".into(),
        kind: GraphKind::Prefill,
        sampling_mode: SamplingMode::General,
        handle: 999,
        batch_capacity: 1,
        token_capacity: 16_384,
        prefill_capacity: 0,
        estimated_duration_ns: 228 * MS,
        input_bindings: vec![],
    });
    for g in &mut graphs {
        match (g.kind, g.batch_capacity, g.token_capacity) {
            (GraphKind::Prefill, _, 128) => g.estimated_duration_ns = 18 * MS,
            (GraphKind::Prefill, _, 512) => g.estimated_duration_ns = 29 * MS,
            (GraphKind::Prefill, _, 1024) => g.estimated_duration_ns = 39 * MS,
            (GraphKind::Prefill, _, 2048) => g.estimated_duration_ns = 54 * MS,
            (GraphKind::Prefill, _, 4096) => g.estimated_duration_ns = 83 * MS,
            (GraphKind::Prefill, _, 8192) => g.estimated_duration_ns = 135 * MS,
            (GraphKind::Prefill, _, 16_384) => g.estimated_duration_ns = 228 * MS,
            (GraphKind::Decode, b, _) => g.estimated_duration_ns = (10 + b as u64) * MS,
            _ => {}
        }
    }
    s.measured_graph_durations(&graphs).unwrap();

    // Saturated decode batch (12 active decoders, Decode(12) fastest per-stream) so coalescing vanishes
    // and bounded aged-SRPT crossover matches exact t_cross = 4 * 228 * sqrt(912 / 29 - 1) = 5,032 ms.
    set_cost(&mut s, GraphKind::Decode, 12, 1, 15 * MS);
    set_cost(&mut s, GraphKind::Decode, 16, 1, 40 * MS);
    let decs: Vec<_> = (1..=12).map(|id| add(&mut s, id, 128, 200)).collect();
    ready(&mut s, &decs);
    for &d in &decs {
        s.request_mut(d).unwrap().accounting.service.tokens =
            Some(super::utility::ServicePrice::initial(0.10));
        s.request_mut(d).unwrap().accounting.service.prefill_rate = None;
    }

    // 1. Fresh 64K heavy prompt vs fresh 450-token short turn: bounded aged SRPT orders short first
    //    (priority ratio = (1 + 912/228) / (1 + 29/228) = 4.436x).
    let heavy = add(&mut s, 13, 65_536, 128);
    let short = add(&mut s, 14, 450, 128);
    initialize(&mut s, heavy);
    initialize(&mut s, short);
    let (v_fresh, _, _) = s.lane_values(0);
    assert!(
        v_fresh[short.slot as usize].coalesce_per_ms
            > v_fresh[heavy.slot as usize].coalesce_per_ms * 4.0,
        "fresh short SRPT rate must exceed fresh 64K heavy by >4x: short={}, heavy={}",
        v_fresh[short.slot as usize].coalesce_per_ms,
        v_fresh[heavy.slot as usize].coalesce_per_ms
    );
    let first_pick = s.phase_plan(GraphKind::Prefill, None);
    assert_eq!(
        first_pick.lanes[0].request, short,
        "fresh short prompt must outrank fresh 64K heavy prompt under bounded aged SRPT"
    );

    // 2. Past the exact crossover (t = 12 s > 5.032 s), the aged 64K heavy prompt overtakes newly
    //    arrived short prompts in SRPT priority while remaining strictly bounded below the ceiling
    //    (8 * output_token_value / T_prefill_max), even after extreme waiting.
    let crossover_ns = s.now_ns + 12_000 * MS;
    s.advance_to(crossover_ns).unwrap();
    for &d in &decs {
        s.request_mut(d).unwrap().accounting.last_output_ns = Some(crossover_ns);
    }
    s.cancel(short).unwrap();
    let fresh_short = add(&mut s, 15, 450, 128);
    initialize(&mut s, fresh_short);
    assert!(s.request(fresh_short).unwrap().accounting.arrival_ns >= crossover_ns);
    assert!(s.request(heavy).unwrap().accounting.arrival_ns < crossover_ns);
    let (v_aged, _, scale_aged) = s.lane_values(0);
    let ceiling_unscaled = s.policy.output_token_value * 8.0 / 228.0;
    assert!(
        v_aged[heavy.slot as usize].coalesce_per_ms
            > v_aged[fresh_short.slot as usize].coalesce_per_ms,
        "aged 64K heavy prompt SRPT rate must exceed fresh 450-tok arrival after crossover"
    );
    assert!(
        v_aged[heavy.slot as usize].coalesce_per_ms <= ceiling_unscaled * scale_aged * (1.0 + 1e-9),
        "aged SRPT rate must remain strictly bounded below ceiling"
    );

    // Against an equal-chunk fresh prefiller (16K tokens), the aged heavy prompt wins phase selection.
    s.cancel(fresh_short).unwrap();
    let fresh_chunk = add(&mut s, 16, 16_384, 128);
    initialize(&mut s, fresh_chunk);
    let aged_pick = s.phase_plan(GraphKind::Prefill, None);
    assert_eq!(
        aged_pick.lanes[0].request, heavy,
        "bounded aging must break starvation and advance aged heavy prompt over fresh full-chunk arrivals"
    );

    // 3. Even after 1,000,000 ms wait, SRPT remains strictly bounded and drops to 0.0 whenever
    //    any decoder exceeds 0.8 * B_guard (headroom = 1 - phi_cohort == 0).
    let extreme_ns = crossover_ns + 1_000_000 * MS;
    s.advance_to(extreme_ns).unwrap();
    for &d in &decs {
        s.request_mut(d).unwrap().accounting.last_output_ns = Some(extreme_ns);
    }
    let (v_extreme, _, scale_extreme) = s.lane_values(0);
    assert!(
        v_extreme[heavy.slot as usize].coalesce_per_ms
            <= ceiling_unscaled * scale_extreme * (1.0 + 1e-9),
        "extreme wait_ms must stay strictly bounded by ceiling (no quadratic explosion)"
    );
    let qos = s.cohort_qos_state(0).expect("qos active");
    let over_escape_ns = ((0.85 * qos.guard_budget_ms) * 1e6) as u64;
    s.request_mut(decs[0]).unwrap().accounting.last_output_ns =
        Some(extreme_ns.saturating_sub(over_escape_ns));
    let (v_guarded, _, _) = s.lane_values(0);
    assert_eq!(
        v_guarded[heavy.slot as usize].coalesce_per_ms, 0.0,
        "SRPT credit must vanish when u_max > 0.8 restores phi_cohort = 1.0"
    );
}

#[test]
fn cohort_shadow_qos_age_escape_large_cohort_and_max_prefill_ms_boundaries() {
    // 1. u_max > 0.8 age-escape boundary: age < 0.8 * B_guard preserves phi_cohort < 1.0 and
    //    active headroom; age > 0.8 * B_guard restores phi_cohort == 1.0 and zeroes SRPT.
    let mut s = interactive_engine(16, false);
    set_cost(&mut s, GraphKind::Decode, 8, 1, 14 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 512, 30 * MS);
    let decs: Vec<_> = (1..=8).map(|id| add(&mut s, id, 64, 200)).collect();
    ready(&mut s, &decs);
    for &h in &decs {
        let req = s.request_mut(h).unwrap();
        req.accounting.service.tokens = Some(super::utility::ServicePrice::initial(0.10));
        req.accounting.service.prefill_rate = None;
    }
    let p = add(&mut s, 9, 512, 200);
    initialize(&mut s, p);
    let base_qos = s.cohort_qos_state(0).expect("qos active");
    assert!(base_qos.phi_cohort < 1.0);
    let b_guard_ms = base_qos.guard_budget_ms;
    let now_ns = s.now_ns + 500 * MS;
    s.advance_to(now_ns).unwrap();
    for &h in &decs {
        s.request_mut(h).unwrap().accounting.last_output_ns = Some(now_ns);
    }
    // At 0.75 * B_guard (< 0.8): phi_cohort remains attenuated (< 1.0).
    let age_below_ns = ((0.75 * b_guard_ms) * 1e6) as u64;
    s.request_mut(decs[0]).unwrap().accounting.last_output_ns = Some(now_ns - age_below_ns);
    let qos_below = s.cohort_qos_state(0).expect("qos active below 0.8*B_guard");
    assert!(
        qos_below.phi_cohort < 1.0,
        "u_max = 0.75 must keep phi_cohort attenuated: {}",
        qos_below.phi_cohort
    );
    // At 0.85 * B_guard (> 0.8): age-escape valve restores phi_cohort == 1.0.
    let age_above_ns = ((0.85 * b_guard_ms) * 1e6) as u64;
    s.request_mut(decs[0]).unwrap().accounting.last_output_ns = Some(now_ns - age_above_ns);
    let qos_above = s.cohort_qos_state(0).expect("qos active above 0.8*B_guard");
    assert!(
        (qos_above.phi_cohort - 1.0).abs() < 1e-12,
        "u_max = 0.85 must trigger age-escape and restore phi_cohort = 1.0: {}",
        qos_above.phi_cohort
    );

    // 2. Large cohort (rate_count = 40 > 32) p25 boundary over stack [f64; REQUEST_LANES].
    let template = super::tests::scheduler(48, 128, 48);
    let mut big = RequestScheduler::new(
        [29; 32],
        SchedulerLimits {
            max_active: 48,
            request_slots: 48,
            max_sequence_tokens: 4096,
            prefill_chunk_size: 512,
            pages: 4096,
            snapshots: 8,
        },
        template.capabilities.clone(),
    )
    .unwrap();
    big.prefill_graphs(&[512]).unwrap();
    let mut big_graphs = super::tests::duration_graphs(48);
    big_graphs.retain(|g| !g.kind.is_prefill() || g.token_capacity == 512);
    for g in &mut big_graphs {
        if g.kind == GraphKind::Prefill {
            g.estimated_duration_ns = 30 * MS;
        } else if g.kind == GraphKind::Decode {
            g.estimated_duration_ns = (12 + g.batch_capacity as u64) * MS;
        }
    }
    big.measured_graph_durations(&big_graphs).unwrap();
    let big_decs: Vec<_> = (1..=40).map(|id| add(&mut big, id, 64, 200)).collect();
    ready(&mut big, &big_decs);
    let big_p = add(&mut big, 41, 512, 200);
    initialize(&mut big, big_p);
    let set_dipped = |sched: &mut RequestScheduler, dipped: usize| {
        let now = sched.now_ns;
        for (idx, &h) in big_decs.iter().enumerate() {
            let req = sched.request_mut(h).unwrap();
            req.accounting.last_output_ns = Some(now);
            let rate = if idx < dipped { 0.010 } else { 0.090 };
            req.accounting.service.tokens = Some(super::utility::ServicePrice::initial(rate));
            req.accounting.service.prefill_rate = None;
        }
    };
    set_dipped(&mut big, 10); // index 40/4 = 10 is fast (0.090) -> phi < 1.0
    assert!(
        big.cohort_qos_state(0).expect("40-lane qos").phi_cohort < 1.0,
        "10/40 dipped lanes must keep p25 above floor"
    );
    set_dipped(&mut big, 11); // index 40/4 = 10 is dipped (0.010) -> phi == 1.0
    assert!(
        (big.cohort_qos_state(0).expect("40-lane qos").phi_cohort - 1.0).abs() < 1e-12,
        "11/40 dipped lanes must drop p25 below floor and restore phi = 1.0"
    );

    // 3. Zero-intercept context-scaled pure predictor still produces positive max_prefill_ms()
    //    and active bounded SRPT (does not silently disable SRPT).
    let tmpl_zi = super::tests::scheduler(8, 128, 16);
    let mut zi = RequestScheduler::new(
        [35; 32],
        SchedulerLimits {
            max_active: 8,
            request_slots: 8,
            max_sequence_tokens: 65_536,
            prefill_chunk_size: 1024,
            pages: 8192,
            snapshots: 4,
        },
        tmpl_zi.capabilities.clone(),
    )
    .unwrap();
    zi.prefill_graphs(&[1024]).unwrap();
    let mut zi_graphs = super::tests::duration_graphs(8);
    zi_graphs.retain(|g| !g.kind.is_prefill() || g.token_capacity == 1024);
    for g in &mut zi_graphs {
        if g.kind == GraphKind::Prefill {
            g.estimated_duration_ns = 0;
        } else if g.kind == GraphKind::Decode {
            g.estimated_duration_ns = (10 + g.batch_capacity as u64) * MS;
        }
    }
    zi.measured_graph_durations(&zi_graphs).unwrap();
    let zi_decs: Vec<_> = (1..=4).map(|id| add(&mut zi, id, 128, 200)).collect();
    ready(&mut zi, &zi_decs);
    zi.costs = super::tests::measured_costs(&zi_graphs);
    zi.costs.advance_to(zi.now_ns, zi.policy.estimate_ttl_ns);
    for &(pos, ns) in &[(4096u64, 10 * MS), (32_768u64, 80 * MS)] {
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(ns);
        zi.observe_execution(
            &ScheduledStep {
                draft_tokens: 0,
                kind: GraphKind::Prefill,
                batch_capacity: 1,
                token_capacity: 1024,
                packed_token_capacity: 0,
                mixed: None,
                lanes: vec![ScheduledLane {
                    request: RequestHandle { slot: 0, generation: 1 },
                    start_position: pos,
                    tokens: 1024,
                }],
                requires_feedback: true,
            },
            crate::execution::ExecutionTiming {
                gpu_ns,
                wall_ns: ns,
                queued: false,
                readiness: None,
            },
        );
    }
    for &h in &zi_decs {
        let req = zi.request_mut(h).unwrap();
        req.accounting.service.tokens = Some(super::utility::ServicePrice::initial(0.10));
        req.accounting.service.prefill_rate = None;
    }
    let zi_p = add(&mut zi, 5, 8192, 128);
    initialize(&mut zi, zi_p);
    zi.request_mut(zi_p).unwrap().admission_reused_tokens = 4096;
    let tmax_zi = zi.max_prefill_ms();
    assert!(
        tmax_zi > 2.0 && tmax_zi < 3.0,
        "zero-intercept context-scaled predictor (10ms@4096 -> slope 2.44us/tok * 1024 = 2.5ms) must yield positive max_prefill_ms: {}",
        tmax_zi
    );
    let (v_zi, _, _) = zi.lane_values(0);
    assert!(
        v_zi[zi_p.slot as usize].coalesce_per_ms > 0.0,
        "zero-intercept context-scaled predictor must keep bounded SRPT active"
    );

    // 4. Pure prefill duration takes priority over slower mixed graph duration in max_prefill_ms().
    let mixed_s = mixed_engine(16, false, &[(4, 1, 512, 95 * MS)]);
    assert!(
        (mixed_s.max_prefill_ms() - 66.0).abs() < 1e-9,
        "pure prefill-4096 duration (66ms) must take priority over slower mixed duration (95ms): {}",
        mixed_s.max_prefill_ms()
    );
}

#[test]
fn cohort_shadow_qos_long_prompt_select_plan_bounds_cost_lookups() {
    // 16 queued 1M prompts + 2 active decoders under balanced default (decode_rate_floor_tok_s = 20.0):
    // verify ENTRY_LOOKUPS stays O(|catalog|) with zero O(N) lookup blowup.
    let prompt_tokens = 1_000_000usize;
    let template = super::tests::scheduler(18, 128, 16);
    let prefill_caps = [128usize, 256, 512, 1024, 2048, 4096];
    let mixed_shapes = [
        (2usize, 1usize, 128usize),
        (2, 1, 256),
        (2, 1, 512),
        (2, 1, 1024),
        (4, 1, 128),
        (4, 1, 256),
        (4, 1, 512),
        (4, 1, 1024),
    ];
    let mut graphs = super::tests::duration_graphs(18);
    graphs.retain(|g| !g.kind.is_prefill() || prefill_caps.contains(&g.token_capacity));
    for g in &mut graphs {
        match (g.kind, g.batch_capacity, g.token_capacity) {
            (GraphKind::Prefill, _, cap) => {
                g.estimated_duration_ns = (10 + cap as u64 / 64) * MS;
            }
            (GraphKind::Decode, b, _) => g.estimated_duration_ns = (12 + b as u64) * MS,
            _ => {}
        }
    }
    for (idx, &(b, w, p)) in mixed_shapes.iter().enumerate() {
        graphs.push(crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 0,
            name: format!("mixed-{b}-{w}-{p}"),
            kind: GraphKind::Mixed,
            sampling_mode: SamplingMode::General,
            draft_tokens: 0,
            handle: 700 + idx,
            batch_capacity: b,
            token_capacity: w,
            packed_token_capacity: 0,
            prefill_capacity: p,
            estimated_duration_ns: (20 + p as u64 / 64 + b as u64) * MS,
            input_bindings: vec![],
        });
    }
    let build = |floor: f64| {
        let mut sched = RequestScheduler::new(
            [29; 32],
            SchedulerLimits {
                max_active: 18,
                request_slots: 18,
                max_sequence_tokens: prompt_tokens + 512,
                prefill_chunk_size: 4096,
                pages: 300_000,
                snapshots: 4,
            },
            template.capabilities.clone(),
        )
        .unwrap();
        sched.prefill_graphs(&prefill_caps).unwrap();
        sched.mixed_graphs(&mixed_shapes).unwrap();
        sched.measured_graph_durations(&graphs).unwrap();
        sched
            .configure_policy(PolicyConfig {
                decode_rate_floor_tok_s: floor,
                ..Default::default()
            })
            .unwrap();
        let d0 = add(&mut sched, 1, 128, 200);
        let d1 = add(&mut sched, 2, 128, 200);
        ready(&mut sched, &[d0, d1]);
        for id in 3..=18 {
            let h = add(&mut sched, id, prompt_tokens, 200);
            initialize(&mut sched, h);
        }
        sched
    };
    let s_base = build(0.0);
    super::cost::ENTRY_LOOKUPS.set(0);
    let _ = s_base.select_plan();
    let base_lookups = super::cost::ENTRY_LOOKUPS.get();

    let s_qos = build(20.0);
    super::cost::ENTRY_LOOKUPS.set(0);
    let plan = s_qos.select_plan().expect("qos 16x1M select_plan");
    let qos_lookups = super::cost::ENTRY_LOOKUPS.get();
    let extra = qos_lookups.saturating_sub(base_lookups);
    let catalog_bound = s_qos.costs.batches(GraphKind::Decode).len() + prefill_caps.len() * 3 + mixed_shapes.len() + 24;
    assert!(
        extra <= catalog_bound,
        "16x1M Cohort-Shadow-QoS extra ENTRY_LOOKUPS={extra} exceeded catalog bound {catalog_bound} (base={base_lookups}, qos={qos_lookups}, plan={:?})",
        plan.step.kind
    );
}

#[test]
fn cohort_shadow_qos_floor_budget_clawback_guards_above_floor_burst_prefills() {
    // Model above-floor WLB with physically consistent rates: 6 healthy decoders
    // (b=8 -> 25ms, o_bar = 1 -> r_solo = 40 tok/s, r_floor = 20 tok/s, T_floor = 50ms, B_guard = 112.5ms)
    // facing a 4K burst prefill (720ms >> T_floor) and back-to-back 2K chunk chaining (220ms)
    // at age = 0.70 * B_guard (still below 0.80 so phi_cohort stays relaxed), plus a starved
    // WLA cohort (12 tok/s < 20 tok/s -> phi_cohort == 1.0 and zero clawback).
    let template = super::tests::scheduler(16, 128, 8);
    let build = |floor: f64, include_mid_chunks: bool| {
        let caps: Vec<usize> = if include_mid_chunks {
            vec![128, 1024, 2048, 4096]
        } else {
            vec![128, 4096]
        };
        let mut sched = RequestScheduler::new(
            [41; 32],
            SchedulerLimits {
                max_active: 16,
                request_slots: 16,
                max_sequence_tokens: 32768,
                prefill_chunk_size: 4096,
                pages: 65536,
                snapshots: 4,
            },
            template.capabilities.clone(),
        )
        .unwrap();
        sched.prefill_graphs(&caps).unwrap();
        let mut graphs = super::tests::duration_graphs(16);
        graphs.retain(|g| !g.kind.is_prefill() || caps.contains(&g.token_capacity));
        for g in &mut graphs {
            match (g.kind, g.batch_capacity, g.token_capacity) {
                (GraphKind::Prefill, _, 128) => g.estimated_duration_ns = 35 * MS,
                (GraphKind::Prefill, _, 1024) => g.estimated_duration_ns = 150 * MS,
                (GraphKind::Prefill, _, 2048) => g.estimated_duration_ns = 220 * MS,
                (GraphKind::Prefill, _, 4096) => g.estimated_duration_ns = 720 * MS,
                (GraphKind::Decode, b, _) => g.estimated_duration_ns = (17 + b as u64) * MS,
                _ => {}
            }
        }
        sched.measured_graph_durations(&graphs).unwrap();
        sched
            .configure_policy(PolicyConfig {
                decode_rate_floor_tok_s: floor,
                ..Default::default()
            })
            .unwrap();
        let mut decoders = Vec::new();
        for id in 1..=6u32 {
            let h = add(&mut sched, id, 128, 200);
            decoders.push(h);
        }
        ready(&mut sched, &decoders);
        let now = sched.now_ns;
        for &h in &decoders {
            let req = sched.request_mut(h).unwrap();
            // Physically consistent healthy 38 tok/s decoder cohort (~1.9x the 20 tok/s floor).
            req.accounting.service.tokens = Some(utility::ServicePrice::initial(0.038));
            req.accounting.service.deliveries = Some(utility::ServicePrice::initial(1.0));
            req.accounting.service.prefill_rate = None;
            req.accounting.last_output_ns = Some(now);
        }
        let burst = add(&mut sched, 100, 4096, 48);
        initialize(&mut sched, burst);
        // Simulate a burst prefiller whose fairness price built up over ~400ms while decoders ran.
        {
            let req = sched.request_mut(burst).unwrap();
            let mut p = utility::ServicePrice::initial(4096.0 / 720.0 / 7.0);
            p.observe(400.0, 0.0, 4096.0 / 720.0, 100.0);
            req.accounting.service.tokens = Some(p);
        }
        (sched, decoders, burst)
    };

    // 1. Verify floor_budget_ms (T_floor = 1 / 0.020 = 50ms) and relaxed_fairness_per_ms populate cleanly.
    let (mut s_qos, decoders, _) = build(20.0, false);
    let qos = s_qos.cohort_qos_state(0).expect("above-floor cohort QoS active");
    assert!(qos.phi_cohort < 0.5, "expected relaxed phi_cohort above floor, got {}", qos.phi_cohort);
    assert!(
        (qos.floor_budget_ms - 50.0).abs() < 1e-6,
        "expected T_floor = 50.0ms, got {}",
        qos.floor_budget_ms
    );
    let (vals, age_p, _) = s_qos.lane_values(0);
    for &h in &decoders {
        let lv = vals[h.slot as usize];
        assert!((lv.floor_budget_ms - qos.floor_budget_ms).abs() < 1e-9);
        assert!(lv.relaxed_fairness_per_ms > 0.0);
    }

    // 2. A 720ms (4096-token) burst prefill (14.4x T_floor) must lose strictly to decode.
    let mut cands = Vec::new();
    s_qos.candidates(&mut cands, &vals, age_p);
    let best_4096 = cands
        .iter()
        .filter(|c| c.kind.is_prefill() && c.capacity == 4096)
        .map(|c| c.rate)
        .max_by(|a, b| a.compare(*b))
        .expect("4096 prefill candidate present");
    let best_decode = cands
        .iter()
        .filter(|c| matches!(c.kind, GraphKind::Decode | GraphKind::Speculative))
        .map(|c| c.rate)
        .max_by(|a, b| a.compare(*b))
        .expect("decode candidate present");
    assert!(
        best_decode.compare(best_4096).is_gt(),
        "decode ({:.4}) must strictly beat 720ms 4096-token prefill ({:.4}) under floor-budget clawback",
        best_decode.score,
        best_4096.score
    );

    // 3. After one prefill (age = 0.70 * B_guard = 79ms, below 0.80 so phi_cohort stays relaxed),
    //    chaining a 220ms (2048-token) chunk past T_floor must yield to decode.
    let (mut s_chain, decoders_c, _) = build(20.0, true);
    let qos_c = s_chain.cohort_qos_state(0).expect("chain cohort QoS");
    let age_chain_ms = (0.70 * qos_c.guard_budget_ms).round() as u64;
    s_chain.now_ns += age_chain_ms * MS;
    for &h in &decoders_c {
        s_chain.request_mut(h).unwrap().accounting.last_output_ns =
            Some(s_chain.now_ns - age_chain_ms * MS);
    }
    let qos_c_aged = s_chain.cohort_qos_state(0).expect("aged chain cohort QoS");
    assert!(
        qos_c_aged.phi_cohort < 0.5,
        "at 0.70 * B_guard phi_cohort stays relaxed so floor-budget clawback guards chaining"
    );
    let (vals_c, age_pc, _) = s_chain.lane_values(0);
    let mut cands_c = Vec::new();
    s_chain.candidates(&mut cands_c, &vals_c, age_pc);
    let best_2048_c = cands_c
        .iter()
        .filter(|c| c.kind.is_prefill() && c.capacity == 2048)
        .map(|c| c.rate)
        .max_by(|a, b| a.compare(*b))
        .expect("2048 prefill candidate present");
    let best_decode_c = cands_c
        .iter()
        .filter(|c| matches!(c.kind, GraphKind::Decode | GraphKind::Speculative))
        .map(|c| c.rate)
        .max_by(|a, b| a.compare(*b))
        .expect("decode candidate present");
    assert!(
        best_decode_c.compare(best_2048_c).is_gt(),
        "decode ({:.4}) must strictly beat chained 220ms 2048-token prefill ({:.4}) past T_floor",
        best_decode_c.score,
        best_2048_c.score
    );

    // 4. Below-floor starved cohort (WLA regime: 12 tok/s < 20 tok/s floor) has phi == 1.0 and zero clawback.
    for &h in &decoders {
        s_qos.request_mut(h).unwrap().accounting.service.tokens =
            Some(utility::ServicePrice::initial(0.012));
    }
    let qos_starved = s_qos.cohort_qos_state(0).expect("starved cohort QoS");
    assert!((qos_starved.phi_cohort - 1.0).abs() < 1e-12);
    let (vals_starved, _, _) = s_qos.lane_values(0);
    for &h in &decoders {
        assert_eq!(vals_starved[h.slot as usize].relaxed_fairness_per_ms, 0.0);
        assert_eq!(vals_starved[h.slot as usize].floor_budget_ms, 0.0);
    }
}
