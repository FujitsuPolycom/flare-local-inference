/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

fn history(blocks: u32, offset: u32) -> PrefixHistory {
    let mut history = PrefixHistory::new([7; 32]);
    history
        .append(
            &(0..blocks * 64)
                .map(|token| token + offset)
                .collect::<Vec<_>>(),
            &[],
        )
        .unwrap();
    history
}

fn cache() -> PrefixCheckpointCache {
    PrefixCheckpointCache::new([7; 32], 32, 32, 64).unwrap()
}

fn proposal(
    parent: Option<CheckpointId>,
    consumed_tokens: u64,
    pages: &[u32],
    snapshot: u32,
    fence: u64,
) -> Publication {
    Publication {
        parent,
        consumed_tokens,
        tail_pages: pages.iter().copied().map(PageId).collect(),
        snapshot: StateSnapshot {
            id: SnapshotId(snapshot),
            consumed_tokens,
        },
        ready_after: Fence(fence),
    }
}

fn created(
    cache: &mut PrefixCheckpointCache,
    history: &PrefixHistory,
    proposal: &Publication,
) -> CheckpointId {
    match cache.publish(history, proposal).unwrap() {
        PublishResult::Created { id, .. } => id,
        result => panic!("expected a created checkpoint, received {result:?}"),
    }
}

fn hexadecimal(digest: [u8; 16]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn physical_page_ownership_is_independent_of_prefix_hash_blocks() {
    let history = history(9, 0);
    let mut cache = PrefixCheckpointCache::new([7; 32], 8, 8, 256).unwrap();
    assert!(PrefixCheckpointCache::new([7; 32], 8, 8, 0).is_err());
    assert!(
        cache
            .publish(&history, &proposal(None, 65, &[0], 0, 0))
            .is_err()
    );
    let system = created(&mut cache, &history, &proposal(None, 65, &[], 0, 0));
    let aligned = created(
        &mut cache,
        &history,
        &proposal(Some(system), 256, &[0], 1, 0),
    );
    let prompt = created(
        &mut cache,
        &history,
        &proposal(Some(aligned), 300, &[], 2, 0),
    );
    let end = created(
        &mut cache,
        &history,
        &proposal(Some(prompt), 513, &[1], 3, 0),
    );
    assert_eq!(cache.page_chain(system).unwrap(), vec![]);
    assert_eq!(cache.page_chain(prompt).unwrap(), vec![PageId(0)]);
    assert_eq!(cache.page_chain(end).unwrap(), vec![PageId(0), PageId(1)]);
    let hit = cache.lookup(&history).unwrap();
    assert_eq!(hit.consumed_tokens, 513);
    assert_eq!(hit.pages, vec![PageId(0), PageId(1)]);
    assert_eq!(history.aligned_boundaries().len(), 9);
}

#[test]
fn hash_matches_independent_blake2b128_vectors() {
    let mut history = PrefixHistory::new([7; 32]);
    assert_eq!(
        hexadecimal(history.key_at(0).unwrap().digest),
        "6f0178338c96c0355272862173689b48"
    );
    history
        .append(
            &(0..128).collect::<Vec<_>>(),
            &[
                ConditioningEvent {
                    position: 3,
                    identity: [1; 32],
                },
                ConditioningEvent {
                    position: 64,
                    identity: [2; 32],
                },
            ],
        )
        .unwrap();
    assert_eq!(
        hexadecimal(history.key_at(64).unwrap().digest),
        "2b20a8f1daa365699d9a90bb10600d30"
    );
    assert_eq!(
        hexadecimal(history.key_at(128).unwrap().digest),
        "df75df435a8efc99d5e398479fdf2519"
    );
}

#[test]
fn core_parameter_names_fp32_bits_and_declaration_order_isolate_prefixes() {
    let tokens = (0..130).collect::<Vec<_>>();
    let build = |parameters: &[(&str, f32)]| {
        let mut history =
            PrefixHistory::with_core_parameters([7; 32], parameters.iter().copied());
        history.append(&tokens, &[]).unwrap();
        history
    };
    let baseline = build(&[]);
    let zero = build(&[("alpha", 0.), ("beta", -0.)]);
    let zero_pos = build(&[("alpha", 0.), ("beta", 0.)]);
    for endpoint in [0, 5, 64, 128, 130] {
        assert_ne!(baseline.key_at(endpoint), zero.key_at(endpoint));
        assert_eq!(zero.key_at(endpoint), zero_pos.key_at(endpoint));
    }
    let first = build(&[("alpha", 0.5), ("beta", 1.)]);
    let same = build(&[("alpha", 0.5), ("beta", 1.)]);
    let other_value = build(&[("alpha", 0.25), ("beta", 1.)]);
    let other_name = build(&[("gamma", 0.5), ("beta", 1.)]);
    let other_order = build(&[("beta", 1.), ("alpha", 0.5)]);
    for endpoint in [0, 5, 64, 128, 130] {
        assert_eq!(first.key_at(endpoint), same.key_at(endpoint));
        assert_ne!(first.key_at(endpoint), baseline.key_at(endpoint));
        assert_ne!(first.key_at(endpoint), other_value.key_at(endpoint));
        assert_ne!(first.key_at(endpoint), other_name.key_at(endpoint));
        assert_ne!(first.key_at(endpoint), other_order.key_at(endpoint));
    }
}

#[test]
fn chunking_retains_partial_tokens_and_conditioning_until_complete() {
    let mut whole = PrefixHistory::new([7; 32]);
    let events = [
        ConditioningEvent {
            position: 3,
            identity: [1; 32],
        },
        ConditioningEvent {
            position: 64,
            identity: [2; 32],
        },
    ];
    whole
        .append(&(0..128).collect::<Vec<_>>(), &events)
        .unwrap();
    let mut chunks = PrefixHistory::new([7; 32]);
    chunks
        .append(&(0..13).collect::<Vec<_>>(), &events[..1])
        .unwrap();
    assert_eq!(chunks.token_count(), 13);
    assert!(chunks.aligned_boundaries().is_empty());
    chunks
        .append(&(13..83).collect::<Vec<_>>(), &events[1..])
        .unwrap();
    assert_eq!(chunks.aligned_boundaries().len(), 1);
    assert_eq!(chunks.key_at(64), whole.key_at(64));
    assert_eq!(chunks.key_at(83), whole.key_at(83));
    chunks.append(&(83..128).collect::<Vec<_>>(), &[]).unwrap();
    assert_eq!(chunks.aligned_boundaries(), whole.aligned_boundaries());
}

#[test]
fn conditioning_and_model_identity_separate_keys_without_changing_earlier_prefixes() {
    let original = history(1, 0);
    let mut left = original.clone();
    let mut right = original.clone();
    left.append(
        &[11; 64],
        &[ConditioningEvent {
            position: 64,
            identity: [1; 32],
        }],
    )
    .unwrap();
    right
        .append(
            &[11; 64],
            &[ConditioningEvent {
                position: 64,
                identity: [2; 32],
            }],
        )
        .unwrap();
    assert_eq!(left.key_at(64), original.key_at(64));
    assert_eq!(right.key_at(64), original.key_at(64));
    assert_ne!(left.key_at(128), right.key_at(128));
    let mut cache = cache();
    let parent = created(&mut cache, &original, &proposal(None, 64, &[0], 0, 0));
    let image_checkpoint = created(&mut cache, &left, &proposal(Some(parent), 128, &[1], 1, 0));
    assert_eq!(
        cache.lookup(&left).unwrap().checkpoint,
        Some(image_checkpoint)
    );
    assert_eq!(cache.lookup(&right).unwrap().checkpoint, Some(parent));
    let mut other_model = PrefixHistory::new([8; 32]);
    other_model
        .append(&(0..64).collect::<Vec<_>>(), &[])
        .unwrap();
    assert_ne!(other_model.key_at(64), original.key_at(64));
    assert!(cache.lookup(&other_model).is_err());
}

#[test]
fn conditioning_order_is_significant_and_invalid_append_is_atomic() {
    let events = [
        ConditioningEvent {
            position: 5,
            identity: [1; 32],
        },
        ConditioningEvent {
            position: 5,
            identity: [2; 32],
        },
    ];
    let mut first = PrefixHistory::new([7; 32]);
    let mut second = first.clone();
    first.append(&[1; 64], &events).unwrap();
    second.append(&[1; 64], &[events[1], events[0]]).unwrap();
    assert_ne!(first.key_at(64), second.key_at(64));
    let before = first.aligned_boundaries().to_vec();
    assert!(first.append(&[2; 64], &events).is_err());
    assert_eq!(first.token_count(), 64);
    assert_eq!(first.aligned_boundaries(), before);
    assert!(
        first
            .append(
                &[],
                &[ConditioningEvent {
                    position: 64,
                    identity: [0; 32]
                }]
            )
            .is_err()
    );
}

#[test]
fn lookup_probes_absent_boundaries_and_returns_full_prompt_hit() {
    let mut cache = cache();
    let history = history(3, 0);
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, None);
    let id = created(&mut cache, &history, &proposal(None, 192, &[0, 1, 2], 0, 0));
    let hit = cache.lookup(&history).unwrap();
    assert_eq!(hit.checkpoint, Some(id));
    assert_eq!(hit.consumed_tokens, history.token_count());
    assert_eq!(hit.pages, [PageId(0), PageId(1), PageId(2)]);
    assert_eq!(hit.snapshot, Some(SnapshotId(0)));
}

#[test]
fn unaligned_suffix_is_not_part_of_checkpoint() {
    let mut cache = cache();
    let mut history = history(1, 0);
    let id = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    history.append(&[100; 17], &[]).unwrap();
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, Some(id));
    assert_eq!(cache.lookup(&history).unwrap().consumed_tokens, 64);
    let mut invalid = proposal(None, 64, &[1], 1, 0);
    invalid.snapshot.consumed_tokens = 81;
    let error = cache.publish(&history, &invalid).unwrap_err();
    assert!(matches!(
        error,
        crate::Error::Execution(crate::ExecutionError::State(_))
    ));
    assert_eq!(
        error.to_string(),
        "snapshot consumed-token length must exactly equal the checkpoint endpoint"
    );
}

#[test]
fn snapshots_stay_invisible_until_their_completion_fence() {
    let mut cache = cache();
    let history = history(2, 0);
    let id = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 5));
    assert_eq!(cache.stats().pending_checkpoints, 1);
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, None);
    assert!(cache.pin(id).is_err());
    assert!(cache.mark_used(id, Fence(6)).is_err());
    assert!(
        cache
            .publish(&history, &proposal(Some(id), 128, &[1], 1, 6))
            .is_err()
    );
    assert!(
        cache
            .advance_completed(Fence(4))
            .unwrap()
            .published
            .is_empty()
    );
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, None);
    assert_eq!(cache.advance_completed(Fence(5)).unwrap().published, [id]);
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, Some(id));
    let before = cache.stats();
    assert!(cache.advance_completed(Fence(4)).is_err());
    assert_eq!(cache.completed(), Fence(5));
    assert_eq!(cache.stats(), before);
}

#[test]
fn duplicate_publication_retains_unused_resources_with_caller() {
    let mut cache = cache();
    let history = history(1, 0);
    let id = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 4));
    let duplicate = proposal(None, 64, &[1], 1, 8);
    assert_eq!(
        cache.publish(&history, &duplicate).unwrap(),
        PublishResult::Existing { id, ready: false }
    );
    assert_eq!(cache.stats().owned_pages, 1);
    assert_eq!(cache.stats().owned_snapshots, 1);
    cache.advance_completed(Fence(4)).unwrap();
    assert_eq!(
        cache.publish(&history, &duplicate).unwrap(),
        PublishResult::Existing { id, ready: true }
    );
    let alternate = super::tests::history(1, 900);
    created(&mut cache, &alternate, &duplicate);
    assert_eq!(cache.stats().owned_pages, 2);
}

#[test]
fn branching_pins_ancestors_and_prevents_direct_ancestor_unpin() {
    let mut cache = cache();
    let left = history(2, 0);
    let mut right = history(1, 0);
    right.append(&[999; 64], &[]).unwrap();
    let parent = created(&mut cache, &left, &proposal(None, 64, &[0], 0, 0));
    let left_id = created(&mut cache, &left, &proposal(Some(parent), 128, &[1], 1, 0));
    let right_id = created(&mut cache, &right, &proposal(Some(parent), 128, &[2], 2, 0));
    assert_eq!(cache.page_chain(left_id).unwrap(), [PageId(0), PageId(1)]);
    assert_eq!(cache.page_chain(right_id).unwrap(), [PageId(0), PageId(2)]);
    cache.pin(left_id).unwrap();
    cache.pin(right_id).unwrap();
    assert_eq!(cache.checkpoint(parent).unwrap().pin_count(), 2);
    assert!(cache.unpin(parent).is_err());
    assert_eq!(cache.checkpoint(parent).unwrap().pin_count(), 2);
    cache.unpin(left_id).unwrap();
    assert_eq!(cache.checkpoint(parent).unwrap().pin_count(), 1);
    let evicted = cache.evict(EvictionTarget {
        pages: 99,
        snapshots: 99,
    });
    assert_eq!(evicted.retired.len(), 2);
    assert_eq!(evicted.retired[0].checkpoint, left_id);
    assert_eq!(evicted.retired[1].checkpoint, parent);
    assert!(evicted.retired[1].pages.is_empty());
    assert_eq!(cache.checkpoint(right_id).unwrap().parent(), None);
    assert_eq!(cache.page_chain(right_id).unwrap(), [PageId(0), PageId(2)]);
    assert_eq!(cache.lookup(&right).unwrap().checkpoint, Some(right_id));
    cache.unpin(right_id).unwrap();
    let evicted = cache.evict(EvictionTarget {
        pages: 2,
        snapshots: 2,
    });
    assert_eq!(
        evicted
            .retired
            .iter()
            .map(|record| record.checkpoint)
            .collect::<Vec<_>>(),
        [right_id]
    );
}

#[test]
fn ancestor_compaction_preserves_pins_page_order_and_pending_gpu_reads() {
    let mut cache = cache();
    let history = history(3, 0);
    let root = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let middle = created(&mut cache, &history, &proposal(Some(root), 128, &[1], 1, 0));
    let leaf = created(
        &mut cache,
        &history,
        &proposal(Some(middle), 192, &[2], 2, 0),
    );
    cache.pin(root).unwrap();
    cache.pin(middle).unwrap();
    cache.pin(leaf).unwrap();
    cache.mark_used(middle, Fence(20)).unwrap();
    assert!(
        cache
            .evict(EvictionTarget {
                pages: 0,
                snapshots: 1
            })
            .retired
            .is_empty()
    );
    cache.unpin(middle).unwrap();
    let retired = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(retired.retired[0].checkpoint, middle);
    assert_eq!(retired.pages_scheduled, 0);
    assert_eq!(retired.snapshots_scheduled, 1);
    assert_eq!(cache.checkpoint(root).unwrap().child_count(), 1);
    assert_eq!(cache.checkpoint(root).unwrap().pin_count(), 2);
    assert_eq!(cache.checkpoint(leaf).unwrap().parent(), Some(root));
    assert_eq!(cache.checkpoint(leaf).unwrap().pin_count(), 1);
    assert_eq!(
        cache.page_chain(leaf).unwrap(),
        [PageId(0), PageId(1), PageId(2)]
    );
    assert_eq!(
        cache.lookup(&history).unwrap().snapshot,
        Some(SnapshotId(2))
    );
    assert!(
        cache
            .lookup(&super::tests::history(2, 0))
            .unwrap()
            .consumed_tokens
            == 64
    );
    assert_eq!(cache.stats().owned_pages, 3);
    let duplicate = proposal(Some(root), 192, &[3, 4], 3, 0);
    assert_eq!(
        cache.publish(&history, &duplicate).unwrap(),
        PublishResult::Existing {
            id: leaf,
            ready: true
        }
    );
    assert_eq!(cache.stats().owned_pages, 3);
    assert_eq!(cache.stats().owned_snapshots, 3);
    assert!(
        cache
            .advance_completed(Fence(19))
            .unwrap()
            .reusable
            .snapshots
            .is_empty()
    );
    cache.unpin(leaf).unwrap();
    cache.unpin(root).unwrap();
    let retired = cache.evict(EvictionTarget {
        pages: 3,
        snapshots: 2,
    });
    assert!(
        retired
            .retired
            .iter()
            .all(|record| record.retire_after == Fence(20))
    );
    assert!(
        cache
            .advance_completed(Fence(19))
            .unwrap()
            .reusable
            .pages
            .is_empty()
    );
    let reclaimed = cache.advance_completed(Fence(20)).unwrap().reusable;
    assert_eq!(reclaimed.pages, [PageId(0), PageId(1), PageId(2)]);
    assert_eq!(
        reclaimed.snapshots,
        [SnapshotId(1), SnapshotId(0), SnapshotId(2)]
    );
    assert_eq!(cache.stats().owned_pages, 0);
    assert_eq!(cache.stats().owned_snapshots, 0);
}

#[test]
fn compacted_pending_child_retains_parent_pages_until_cancellation_completes() {
    let mut cache = cache();
    let history = history(2, 0);
    let parent = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let child = created(
        &mut cache,
        &history,
        &proposal(Some(parent), 128, &[1], 1, 9),
    );
    let retired = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(retired.retired[0].checkpoint, parent);
    assert!(retired.retired[0].pages.is_empty());
    assert_eq!(retired.retired[0].retire_after, Fence(9));
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, None);
    assert_eq!(cache.page_chain(child).unwrap(), [PageId(0), PageId(1)]);
    assert_eq!(
        cache.cancel_publication(child).unwrap().pages,
        [PageId(0), PageId(1)]
    );
    assert_eq!(
        cache.advance_completed(Fence(8)).unwrap().reusable,
        ReclaimedResources::default()
    );
    let reclaimed = cache.advance_completed(Fence(9)).unwrap().reusable;
    assert_eq!(reclaimed.pages, [PageId(0), PageId(1)]);
    assert_eq!(reclaimed.snapshots, [SnapshotId(0), SnapshotId(1)]);
}

#[test]
fn snapshot_pressure_compacts_equal_rank_ancestors_in_endpoint_order() {
    let mut cache = cache();
    let history = history(8, 0);
    let mut parent = None;
    let mut checkpoints = Vec::new();
    for index in 0..8 {
        let id = created(
            &mut cache,
            &history,
            &proposal(parent, u64::from(index + 1) * 64, &[index], index, 0),
        );
        checkpoints.push(id);
        parent = Some(id);
    }
    let report = cache.evict(EvictionTarget { pages: 0, snapshots: 4 });
    assert_eq!(report.pages_scheduled, 0);
    assert_eq!(report.snapshots_scheduled, 4);
    assert_eq!(
        report.retired.iter().map(|r| r.checkpoint).collect::<Vec<_>>(),
        [checkpoints[0], checkpoints[1], checkpoints[2], checkpoints[3]]
    );
    for index in [4, 5, 6, 7] {
        assert!(cache.checkpoint(checkpoints[index]).is_ok());
    }
    assert_eq!(cache.lookup(&history).unwrap().consumed_tokens, 512);
    assert_eq!(cache.page_chain(checkpoints[7]).unwrap(), (0..8).map(PageId).collect::<Vec<_>>());
    let reclaimed = cache.advance_completed(Fence(0)).unwrap().reusable;
    assert!(reclaimed.pages.is_empty());
    assert_eq!(reclaimed.snapshots.len(), 4);
}

#[test]
fn snapshot_pressure_prefers_demand_recency_over_checkpoint_spacing() {
    let mut cache = cache();
    let history = history(5, 0);
    let root = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let sparse = created(&mut cache, &history, &proposal(Some(root), 256, &[1, 2, 3], 1, 0));
    let dense = cache.publish_with_retention(&history, &proposal(Some(sparse), 272, &[], 2, 0), RetentionRole::Endpoint, 2).unwrap().id();
    let end = created(&mut cache, &history, &proposal(Some(dense), 288, &[], 3, 0));
    cache.promote(root, RetentionRole::Anchor, 1).unwrap();
    let report = cache.evict(EvictionTarget { pages: 0, snapshots: 1 });
    assert_eq!(report.retired[0].checkpoint, sparse);
    assert_eq!(cache.checkpoint(dense).unwrap().parent(), Some(root));
    assert_eq!(cache.checkpoint(end).unwrap().parent(), Some(dense));
}

#[test]
fn eviction_uses_admission_recency_and_honors_separate_snapshot_pressure() {
    let mut cache = cache();
    let first_history = history(1, 0);
    let first = created(&mut cache, &first_history, &proposal(None, 64, &[0], 0, 0));
    let second = created(
        &mut cache,
        &history(1, 1000),
        &proposal(None, 64, &[1], 1, 0),
    );
    let third = created(
        &mut cache,
        &history(1, 2000),
        &proposal(None, 64, &[2], 2, 0),
    );
    let epoch = cache.new_use_epoch().unwrap();
    cache.touch(first, epoch).unwrap();
    let report = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(report.retired[0].checkpoint, second);
    let report = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(report.retired[0].checkpoint, third);
    assert_eq!(
        cache.lookup(&first_history).unwrap().checkpoint,
        Some(first)
    );
    assert_eq!(cache.stats().retired_pages, 2);
    assert_eq!(cache.stats().owned_pages, 3);
}

#[test]
fn both_eviction_targets_must_be_met() {
    let mut cache = cache();
    created(
        &mut cache,
        &history(3, 0),
        &proposal(None, 192, &[0, 1, 2], 0, 0),
    );
    created(
        &mut cache,
        &history(1, 1000),
        &proposal(None, 64, &[3], 1, 0),
    );
    let report = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 2,
    });
    assert_eq!(report.pages_scheduled, 4);
    assert_eq!(report.snapshots_scheduled, 2);
    assert_eq!(cache.stats().cached_pages, 0);
}

#[test]
fn cancelled_request_unpins_but_shared_pages_wait_for_gpu_retirement() {
    let mut cache = cache();
    let history = history(2, 0);
    let parent = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let child = created(
        &mut cache,
        &history,
        &proposal(Some(parent), 128, &[1], 1, 0),
    );
    cache.pin(child).unwrap();
    cache.mark_used(child, Fence(20)).unwrap();
    cache.unpin(child).unwrap();
    let retired = cache
        .evict(EvictionTarget {
            pages: 2,
            snapshots: 2,
        })
        .retired;
    assert!(
        retired
            .iter()
            .all(|record| record.retire_after == Fence(20))
    );
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, None);
    assert!(
        cache
            .advance_completed(Fence(19))
            .unwrap()
            .reusable
            .pages
            .is_empty()
    );
    assert!(
        cache
            .publish(&history, &proposal(None, 64, &[0], 0, 0))
            .is_err()
    );
    assert!(
        cache
            .publish(&history, &proposal(None, 64, &[2], 0, 0))
            .is_err()
    );
    assert_eq!(cache.stats().owned_snapshots, 2);
    let reusable = cache.advance_completed(Fence(20)).unwrap().reusable;
    assert_eq!(reusable.pages, [PageId(0), PageId(1)]);
    assert_eq!(reusable.snapshots, [SnapshotId(0), SnapshotId(1)]);
    assert_eq!(cache.stats().owned_pages, 0);
    assert!(
        cache
            .advance_completed(Fence(20))
            .unwrap()
            .reusable
            .pages
            .is_empty()
    );
}

#[test]
fn cancelling_pending_child_protects_parent_until_snapshot_work_finishes() {
    let mut cache = cache();
    let history = history(2, 0);
    let parent = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let child = created(
        &mut cache,
        &history,
        &proposal(Some(parent), 128, &[1], 1, 9),
    );
    assert_eq!(cache.checkpoint(parent).unwrap().child_count(), 1);
    assert_eq!(
        cache.cancel_publication(child).unwrap().retire_after,
        Fence(9)
    );
    let report = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 1,
    });
    assert_eq!(report.retired[0].retire_after, Fence(9));
    assert!(
        cache
            .advance_completed(Fence(8))
            .unwrap()
            .reusable
            .pages
            .is_empty()
    );
    assert_eq!(
        cache
            .advance_completed(Fence(9))
            .unwrap()
            .reusable
            .pages
            .len(),
        2
    );
    assert!(cache.checkpoint(parent).is_err());
    assert!(cache.checkpoint(child).is_err());
}

#[test]
fn stale_ids_cannot_alias_reused_pages_or_snapshot_slots() {
    let mut cache = cache();
    let history = history(1, 0);
    let pending = proposal(None, 64, &[0], 0, 5);
    let stale = created(&mut cache, &history, &pending);
    cache.cancel_publication(stale).unwrap();
    assert!(cache.publish(&history, &pending).is_err());
    cache.advance_completed(Fence(5)).unwrap();
    let replacement = created(&mut cache, &history, &pending);
    assert!(replacement.value() > stale.value());
    assert!(cache.pin(stale).is_err());
    assert!(cache.unpin(stale).is_err());
    assert!(cache.mark_used(stale, Fence(10)).is_err());
    assert_eq!(
        cache.lookup(&history).unwrap().checkpoint,
        Some(replacement)
    );
}

#[test]
fn invalid_publications_leave_resources_and_ids_unchanged() {
    let mut cache = cache();
    let history = history(2, 0);
    let parent = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let baseline = cache.stats();
    let mut candidates = vec![
        proposal(None, 65, &[], 1, 0),
        proposal(None, 128, &[1], 1, 0),
        proposal(None, 128, &[1, 1], 1, 0),
        proposal(None, 64, &[0], 1, 0),
        proposal(None, 64, &[1], 0, 0),
        proposal(None, 64, &[32], 1, 0),
        proposal(None, 64, &[1], 32, 0),
        proposal(Some(parent), 64, &[], 1, 0),
    ];
    let mut wrong_snapshot = proposal(None, 128, &[1, 2], 1, 0);
    wrong_snapshot.snapshot.consumed_tokens = 129;
    candidates.push(wrong_snapshot);
    for invalid in candidates {
        assert!(cache.publish(&history, &invalid).is_err(), "{invalid:?}");
        assert_eq!(cache.stats(), baseline);
    }
    let valid_child = proposal(Some(parent), 128, &[1], 1, 0);
    let other_history = super::tests::history(2, 3000);
    assert!(cache.publish(&other_history, &valid_child).is_err());
    assert_eq!(cache.stats(), baseline);
    let child = created(&mut cache, &history, &valid_child);
    assert_eq!(child.value(), parent.value() + 1);
}

#[test]
fn exact_tail_keys_preserve_conditioning_order_and_append_boundaries() {
    let tokens: Vec<_> = (0..130).collect();
    let events = [
        ConditioningEvent {
            position: 2,
            identity: [1; 32],
        },
        ConditioningEvent {
            position: 63,
            identity: [2; 32],
        },
        ConditioningEvent {
            position: 64,
            identity: [3; 32],
        },
    ];
    let mut whole = PrefixHistory::new([7; 32]);
    whole.append(&tokens, &events).unwrap();
    for end in [1, 2, 3, 10, 15, 63, 64, 65, 66, 67, 127, 128, 129, 130] {
        let mut chunks = PrefixHistory::new([7; 32]);
        for start in 0..end {
            let local: Vec<_> = events
                .iter()
                .filter(|e| e.position == start as u64)
                .copied()
                .collect();
            chunks.append(&tokens[start..start + 1], &local).unwrap();
        }
        let key = chunks.key_at(end as u64).unwrap();
        assert_eq!(Some(key), whole.key_at(end as u64));
        chunks
            .append(
                &[999],
                &[ConditioningEvent {
                    position: end as u64,
                    identity: [9; 32],
                }],
            )
            .unwrap();
        assert_eq!(chunks.key_at(end as u64), Some(key));
    }
    let mut changed = events;
    changed[0].identity = [5; 32];
    let mut other = PrefixHistory::new([7; 32]);
    other.append(&tokens, &changed).unwrap();
    assert_eq!(whole.key_at(2), other.key_at(2));
    assert_ne!(whole.key_at(3), other.key_at(3));
    assert_ne!(whole.key_at(65), other.key_at(65));
}

#[test]
fn exact_zero_page_children_compact_without_losing_pages_or_read_fences() {
    let history = history(3, 0);
    let mut cache = cache();
    let first = created(&mut cache, &history, &proposal(None, 3, &[], 0, 0));
    let second = created(&mut cache, &history, &proposal(Some(first), 63, &[], 1, 0));
    let third = created(
        &mut cache,
        &history,
        &proposal(Some(second), 65, &[4], 2, 0),
    );
    cache.pin(third).unwrap();
    cache.mark_used(third, Fence(7)).unwrap();
    let evicted = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 2,
    });
    assert_eq!(evicted.snapshots_scheduled, 2);
    assert_eq!(evicted.pages_scheduled, 0);
    assert_eq!(cache.page_chain(third).unwrap(), vec![PageId(4)]);
    assert!(cache.checkpoint(first).is_err());
    assert!(cache.checkpoint(second).is_err());
    assert!(
        cache
            .advance_completed(Fence(6))
            .unwrap()
            .reusable
            .snapshots
            .is_empty()
    );
    let retired = cache.advance_completed(Fence(7)).unwrap().reusable;
    assert_eq!(retired.snapshots.len(), 2);
    assert!(retired.pages.is_empty());
    cache.unpin(third).unwrap();
    let evicted = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 1,
    });
    assert_eq!(evicted.pages_scheduled, 1);
    assert_eq!(
        cache.advance_completed(Fence(7)).unwrap().reusable.pages,
        vec![PageId(4)]
    );
}

#[test]
fn exact_pending_and_duplicate_checkpoints_keep_external_tail_ownership() {
    let history = history(2, 0);
    let mut cache = cache();
    let parent = created(&mut cache, &history, &proposal(None, 63, &[], 0, 0));
    let child = created(
        &mut cache,
        &history,
        &proposal(Some(parent), 65, &[4], 1, 7),
    );
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, Some(parent));
    let duplicate = cache
        .publish(&history, &proposal(Some(parent), 65, &[5], 2, 9))
        .unwrap();
    assert_eq!(
        duplicate,
        PublishResult::Existing {
            id: child,
            ready: false
        }
    );
    assert!(!cache.owned_pages.contains(&PageId(5)));
    assert!(!cache.owned_snapshots.contains(&SnapshotId(2)));
    cache.cancel_publication(child).unwrap();
    assert!(
        cache
            .advance_completed(Fence(6))
            .unwrap()
            .reusable
            .pages
            .is_empty()
    );
    assert_eq!(
        cache.advance_completed(Fence(7)).unwrap().reusable.pages,
        vec![PageId(4)]
    );
    let retired = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(retired.retired[0].retire_after, Fence(9));
    assert!(
        cache
            .advance_completed(Fence(8))
            .unwrap()
            .reusable
            .snapshots
            .is_empty()
    );
    assert_eq!(
        cache
            .advance_completed(Fence(9))
            .unwrap()
            .reusable
            .snapshots,
        vec![SnapshotId(0)]
    );
}

#[test]
fn bucket_digest_names_the_aligned_boundary_at_or_below_the_endpoint() {
    let mut cache = cache();
    let history = history(3, 0);
    let short = created(&mut cache, &history, &proposal(None, 3, &[], 0, 0));
    let aligned = created(
        &mut cache,
        &history,
        &proposal(Some(short), 128, &[0, 1], 1, 0),
    );
    let unaligned = created(
        &mut cache,
        &history,
        &proposal(Some(aligned), 150, &[], 2, 0),
    );
    let root = history.key_at(0).unwrap().digest;
    let block = history.key_at(128).unwrap().digest;
    assert_eq!(cache.checkpoint(short).unwrap().bucket(), root);
    assert_eq!(cache.checkpoint(aligned).unwrap().bucket(), block);
    assert_eq!(cache.checkpoint(unaligned).unwrap().bucket(), block);
    assert_eq!(history.bucket_at(150), Some(block));
    assert_ne!(root, block);
    assert_ne!(cache.checkpoint(unaligned).unwrap().prefix().digest, block);
}

#[test]
fn oldest_ancestor_compacts_before_a_newer_unpinned_leaf() {
    for target in [
        EvictionTarget {
            pages: 0,
            snapshots: 1,
        },
        EvictionTarget {
            pages: 1,
            snapshots: 0,
        },
    ] {
        let full = history(4, 0);
        let mut cache = cache();
        let root = created(&mut cache, &full, &proposal(None, 64, &[0], 0, 0));
        let child = created(&mut cache, &full, &proposal(Some(root), 128, &[1], 1, 0));
        let other = history(4, 9);
        let leaf = created(&mut cache, &other, &proposal(None, 64, &[2], 2, 0));
        let report = cache.evict(target);
        assert_eq!(report.retired[0].checkpoint, root);
        assert!(cache.checkpoint(leaf).is_ok());
        assert_eq!(cache.page_chain(child).unwrap(), [PageId(0), PageId(1)]);
    }
}

#[test]
fn retirement_names_the_key_and_the_compaction_heir() {
    let full = history(3, 0);
    let mut cache = cache();
    let root = created(&mut cache, &full, &proposal(None, 64, &[0], 0, 0));
    let child = created(&mut cache, &full, &proposal(Some(root), 128, &[1], 1, 0));
    let root_key = cache.checkpoint(root).unwrap().prefix();
    let child_key = cache.checkpoint(child).unwrap().prefix();
    let report = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(report.retired[0].checkpoint, root);
    assert_eq!(report.retired[0].key, root_key);
    assert_eq!(report.retired[0].heir, Some(child));
    let report = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(report.retired[0].key, child_key);
    assert_eq!(report.retired[0].heir, None);
    assert_eq!(cache.ready_by_prefix(&child_key), None);
}

#[test]
fn ready_by_prefix_skips_unready_checkpoints() {
    let full = history(2, 0);
    let mut cache = cache();
    let pending = created(&mut cache, &full, &proposal(None, 64, &[0], 0, 5));
    let key = cache.checkpoint(pending).unwrap().prefix();
    assert_eq!(cache.ready_by_prefix(&key), None);
    cache.advance_completed(Fence(5)).unwrap();
    assert_eq!(cache.ready_by_prefix(&key), Some(pending));
}

fn sorted<T: Ord>(mut values: Vec<T>) -> Vec<T> {
    values.sort();
    values
}

/// Pins `id`, evicts everything, and returns what retired: the oracle for the projection.
fn evicted_after_pin(cache: &mut PrefixCheckpointCache, id: CheckpointId) -> Reclaimable {
    cache.pin(id).unwrap();
    let mut out = Reclaimable::default();
    let report = cache.evict(EvictionTarget {
        pages: usize::MAX,
        snapshots: usize::MAX,
    });
    for retired in report.retired {
        out.snapshots.push(retired.snapshot);
        out.pages.extend(retired.pages);
    }
    out
}

#[test]
fn projection_matches_eviction_for_chains_branches_and_compaction() {
    // A chain of four with a branch off the second, a second tree, and an unready leaf.
    let build = || {
        let full = history(5, 0);
        let mut branch = PrefixHistory::new([7; 32]);
        let tokens: Vec<u32> = (0..64).chain(1000..1000 + 256).collect();
        branch.append(&tokens, &[]).unwrap();
        let other = history(3, 100);
        let mut cache = cache();
        let a = created(&mut cache, &full, &proposal(None, 64, &[0], 0, 0));
        let b = created(&mut cache, &full, &proposal(Some(a), 128, &[1], 1, 0));
        let c = created(&mut cache, &full, &proposal(Some(b), 192, &[3], 2, 0));
        let d = created(&mut cache, &full, &proposal(Some(c), 256, &[4], 3, 0));
        // Diverges after the first block, so it branches off `a`.
        let e = created(&mut cache, &branch, &proposal(Some(a), 128, &[5], 4, 0));
        let f = created(&mut cache, &other, &proposal(None, 64, &[7], 5, 0));
        let g = created(&mut cache, &other, &proposal(Some(f), 128, &[8], 6, 9));
        (cache, [a, b, c, d, e, f, g])
    };
    let (probe, ids) = build();
    for (n, id) in ids.into_iter().enumerate() {
        if !probe.checkpoint(id).unwrap().ready() {
            assert!(probe.reclaimable_if_pinned(id).is_ok());
            continue;
        }
        let (mut cache, ids) = build();
        let projected = cache.reclaimable_if_pinned(ids[n]).unwrap();
        let actual = evicted_after_pin(&mut cache, ids[n]);
        assert_eq!(
            sorted(projected.pages),
            sorted(actual.pages),
            "pages, pin {n}"
        );
        assert_eq!(
            sorted(projected.snapshots),
            sorted(actual.snapshots),
            "snapshots, pin {n}"
        );
    }
}

#[test]
fn projection_counts_running_pins_and_leaves_the_cache_untouched() {
    let full = history(3, 0);
    let mut cache = cache();
    let a = created(&mut cache, &full, &proposal(None, 64, &[0], 0, 0));
    let b = created(&mut cache, &full, &proposal(Some(a), 128, &[1], 1, 0));
    let c = created(&mut cache, &full, &proposal(Some(b), 192, &[2], 2, 0));
    cache.pin(b).unwrap();
    // Pinning the endpoint protects its whole chain; `b` is already protected.
    let projected = cache.reclaimable_if_pinned(c).unwrap();
    assert!(projected.pages.is_empty());
    // Nothing branches and only `b` is directly pinned, so the root compacts.
    assert_eq!(sorted(projected.snapshots), [SnapshotId(0)]);
    assert_eq!(cache.checkpoint(c).unwrap().pin_count(), 0);
    assert_eq!(cache.stats().owned_pages, 3);
    assert!(cache.reclaimable_if_pinned(CheckpointId::new(99)).is_err());
}

#[test]
fn eviction_preserves_direct_pins_and_compaction_rules() {
    let mut cache = cache();
    let h = history(3, 0);
    let parent = created(&mut cache, &h, &proposal(None, 64, &[0], 0, 0));
    let child = created(&mut cache, &h, &proposal(Some(parent), 128, &[1], 1, 0));
    let leaf = created(
        &mut cache,
        &history(1, 1000),
        &proposal(None, 64, &[2], 2, 0),
    );
    cache.pin(child).unwrap();
    let target = EvictionTarget {
        pages: 0,
        snapshots: 1,
    };
    let epoch = cache.new_use_epoch().unwrap();
    cache.touch(parent, epoch).unwrap();
    assert_eq!(
        cache
            .evict(EvictionTarget {
                pages: 1,
                snapshots: 0
            })
            .retired[0]
            .checkpoint,
        leaf
    );
    cache.pin(parent).unwrap();
    assert!(cache.evict(target).retired.is_empty());
    cache.unpin(parent).unwrap();
    let compacted = cache.evict(target).retired;
    assert_eq!(compacted[0].checkpoint, parent);
    assert_eq!(compacted[0].heir, Some(child));
    assert_eq!(cache.page_chain(child).unwrap(), [PageId(0), PageId(1)]);
    cache.unpin(child).unwrap();
    assert_eq!(cache.reclaimable(&[]).pages, [PageId(0), PageId(1)]);
}

#[test]
fn reclamation_excludes_pins_branches_and_unready_checkpoints() {
    let mut cache = cache();
    let h = history(3, 0);
    let a = created(&mut cache, &h, &proposal(None, 64, &[0], 0, 0));
    let b = created(&mut cache, &h, &proposal(Some(a), 128, &[1], 1, 0));
    let mut fork = history(1, 0);
    fork.append(&[99; 64], &[]).unwrap();
    created(&mut cache, &fork, &proposal(Some(a), 128, &[2], 2, 0));
    created(
        &mut cache,
        &history(1, 1000),
        &proposal(None, 64, &[3], 3, 1),
    );
    cache.pin(b).unwrap();
    let reclaimed = cache.reclaimable(&[]);
    assert_eq!(reclaimed.pages, [PageId(2)]);
    assert!(reclaimed.snapshots.contains(&SnapshotId(0))); // Compacting a retains its pages in b.
    cache.unpin(b).unwrap();
    let mut reclaimed = cache.reclaimable(&[]).pages;
    reclaimed.sort();
    assert_eq!(reclaimed, [PageId(0), PageId(1), PageId(2)]);
}

#[test]
fn retention_prioritizes_demand_epoch_before_role_and_promotes_duplicates() {
    let mut cache = cache();
    let a_history = history(1, 0);
    let b_history = history(1, 1000);
    let a = cache.publish_with_retention(&a_history, &proposal(None, 64, &[0], 0, 0), RetentionRole::Anchor, 1).unwrap().id();
    let b = cache.publish_with_retention(&b_history, &proposal(None, 64, &[1], 1, 0), RetentionRole::Endpoint, 2).unwrap().id();
    let result = cache.publish_with_retention(&b_history, &proposal(None, 64, &[2], 2, 0), RetentionRole::Message, 1).unwrap();
    assert_eq!(result.id(), b);
    assert_eq!(cache.checkpoint(b).unwrap().retention_rank(), RetentionRank { use_epoch: 2, role: RetentionRole::Message, consumed_tokens: 64 });
    assert_eq!(cache.evict(EvictionTarget { pages: 0, snapshots: 1 }).retired[0].checkpoint, a);
}

#[test]
fn lookup_is_read_only_and_touch_refreshes_only_the_selected_snapshot() {
    let mut cache = cache();
    let history = history(2, 0);
    let parent = cache
        .publish_with_retention(
            &history,
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Anchor,
            1,
        )
        .unwrap()
        .id();
    let child = cache
        .publish_with_retention(
            &history,
            &proposal(Some(parent), 128, &[1], 1, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    cache.lookup(&history).unwrap();
    assert_eq!(
        cache.checkpoint(child).unwrap().retention_rank().use_epoch,
        1
    );
    cache.new_use_epoch().unwrap();
    let epoch = cache.new_use_epoch().unwrap();
    cache.touch(child, epoch).unwrap();
    assert_eq!(
        cache.checkpoint(parent).unwrap().retention_rank().use_epoch,
        1
    );
    assert_eq!(
        cache.checkpoint(child).unwrap().retention_rank().use_epoch,
        epoch
    );
    cache.touch(child, 1).unwrap();
    assert_eq!(
        cache.checkpoint(child).unwrap().retention_rank().use_epoch,
        epoch
    );
    assert!(cache.touch(CheckpointId::new(999), epoch).is_err());
}

#[test]
fn duplicate_publication_and_promotion_do_not_refresh_ancestor_snapshots() {
    for page_tokens in [64, 128, 256, 2048] {
        let mut cache = PrefixCheckpointCache::new([7; 32], 32, 32, page_tokens).unwrap();
        let history = history((2 * page_tokens / 64) as u32, 0);
        let endpoint = page_tokens as u64;
        let parent = cache
            .publish_with_retention(
                &history,
                &proposal(None, endpoint, &[0], 0, 0),
                RetentionRole::Anchor,
                1,
            )
            .unwrap()
            .id();
        let child = cache
            .publish_with_retention(
                &history,
                &proposal(Some(parent), 2 * endpoint, &[1], 1, 0),
                RetentionRole::Endpoint,
                2,
            )
            .unwrap()
            .id();
        let duplicate = cache
            .publish_with_retention(
                &history,
                &proposal(Some(parent), 2 * endpoint, &[2], 2, 5),
                RetentionRole::Message,
                3,
            )
            .unwrap();
        assert_eq!(duplicate.id(), child);
        assert_eq!(
            cache.checkpoint(parent).unwrap().retention_rank().use_epoch,
            1
        );
        cache.promote(child, RetentionRole::Anchor, 4).unwrap();
        cache.promote(child, RetentionRole::Endpoint, 2).unwrap();
        assert_eq!(
            cache.checkpoint(parent).unwrap().retention_rank().use_epoch,
            1
        );
        assert_eq!(
            cache.checkpoint(child).unwrap().retention_rank(),
            RetentionRank {
                use_epoch: 4,
                role: RetentionRole::Anchor,
                consumed_tokens: 2 * endpoint,
            }
        );
        // Recency is local to the snapshot; outstanding GPU reads still protect shared pages.
        let retired = cache.evict(EvictionTarget {
            pages: 0,
            snapshots: 1,
        });
        assert_eq!(retired.retired[0].checkpoint, parent);
        assert_eq!(retired.retired[0].retire_after, Fence(5));
        assert_eq!(cache.page_chain(child).unwrap(), [PageId(0), PageId(1)]);
        assert!(
            cache
                .advance_completed(Fence(4))
                .unwrap()
                .reusable
                .snapshots
                .is_empty()
        );
        assert_eq!(
            cache
                .advance_completed(Fence(5))
                .unwrap()
                .reusable
                .snapshots,
            [SnapshotId(0)]
        );
    }
}

#[test]
fn equal_epoch_victims_use_role_and_preserve_direct_pins() {
    let mut cache = cache();
    let history = history(3, 0);
    let anchor = cache.publish_with_retention(&history, &proposal(None, 64, &[0], 0, 0), RetentionRole::Anchor, 7).unwrap().id();
    let message = cache.publish_with_retention(&history, &proposal(Some(anchor), 128, &[1], 1, 0), RetentionRole::Message, 7).unwrap().id();
    let endpoint = cache.publish_with_retention(&history, &proposal(Some(message), 192, &[2], 2, 0), RetentionRole::Endpoint, 7).unwrap().id();
    cache.pin(endpoint).unwrap();
    assert_eq!(cache.evict(EvictionTarget { pages: 0, snapshots: 1 }).retired[0].checkpoint, message);
    assert_eq!(cache.page_chain(endpoint).unwrap(), [PageId(0), PageId(1), PageId(2)]);
    assert_eq!(cache.evict(EvictionTarget { pages: 0, snapshots: 1 }).retired[0].checkpoint, anchor);
    assert!(cache.evict(EvictionTarget { pages: 0, snapshots: 1 }).retired.is_empty());
}

#[test]
fn scan_resistant_eviction_prefers_unreused_scan_over_older_reused_checkpoint() {
    let mut cache = cache();
    let hot = cache
        .publish_with_retention(
            &history(1, 0),
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(hot, 2).unwrap();
    let scan = cache
        .publish_with_retention(
            &history(4, 1000),
            &proposal(None, 256, &[1, 2, 3, 4], 1, 0),
            RetentionRole::Endpoint,
            5,
        )
        .unwrap()
        .id();
    // Creator completion recency refresh must not mark an un-reused scan as protected.
    cache.touch(scan, 6).unwrap();
    let report = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(report.retired[0].checkpoint, scan);
    assert!(cache.checkpoint(hot).is_ok());
}

#[test]
fn continuation_inherits_protection_while_low_reuse_boilerplate_scan_stays_probationary() {
    let mut cache = cache();
    let agent_hist = history(4, 0);
    let mut scan_hist = history(2, 0);
    scan_hist.append(&[999; 512], &[]).unwrap();

    let shared = cache
        .publish_with_retention(
            &agent_hist,
            &proposal(None, 128, &[0, 1], 0, 0),
            RetentionRole::Anchor,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(shared, 2).unwrap();

    // Agent turn reuses 128 tokens and appends 128 tokens (128 * 2 >= 128) -> protected.
    let agent = cache
        .publish_with_retention(
            &agent_hist,
            &proposal(Some(shared), 256, &[2, 3], 1, 0),
            RetentionRole::Endpoint,
            3,
        )
        .unwrap()
        .id();
    // Boilerplate scan reuses 128 tokens and appends 512 tokens (128 * 2 < 512) -> probationary.
    let scan = cache
        .publish_with_retention(
            &scan_hist,
            &proposal(Some(shared), 640, &[4, 5, 6, 7, 8, 9, 10, 11], 2, 0),
            RetentionRole::Endpoint,
            4,
        )
        .unwrap()
        .id();
    cache.touch(scan, 5).unwrap();

    let report = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(report.retired[0].checkpoint, scan);
    assert!(cache.checkpoint(agent).is_ok());
    assert!(cache.checkpoint(shared).is_ok());
}

#[test]
fn dual_turnover_aging_demotes_stale_reused_entry_after_page_and_node_turnover() {
    let mut cache = cache();
    let stale = cache
        .publish_with_retention(
            &history(1, 0),
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(stale, 2).unwrap();
    let kept = cache
        .publish_with_retention(
            &history(1, 500),
            &proposal(None, 64, &[1], 1, 0),
            RetentionRole::Endpoint,
            3,
        )
        .unwrap()
        .id();
    cache.touch_hit(kept, 4).unwrap();

    // One large scan eviction turns over pages (4 >= 3) but only 1 node (< 3 ready_checkpoints).
    let big_scan = cache
        .publish_with_retention(
            &history(4, 1000),
            &proposal(None, 256, &[2, 3, 4, 5], 2, 0),
            RetentionRole::Endpoint,
            5,
        )
        .unwrap()
        .id();
    assert_eq!(
        cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint,
        big_scan
    );
    cache.advance_completed(Fence(0)).unwrap();

    // Still protected against newer probationary scans until node turnover reaches ready_checkpoints.
    for (offset, epoch) in [(2000, 6), (2500, 7)] {
        let scan = cache
            .publish_with_retention(
                &history(1, offset),
                &proposal(None, 64, &[2], 2, 0),
                RetentionRole::Endpoint,
                epoch,
            )
            .unwrap()
            .id();
        assert_eq!(
            cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint,
            scan
        );
        cache.advance_completed(Fence(0)).unwrap();
    }

    // After 3 leaf evictions (6 pages >= 3 cached pages, and 3 nodes >= 3 cached nodes),
    // `stale` demotes to probationary and yields to newer demand while refreshed `kept` survives.
    let fresh = cache
        .publish_with_retention(
            &history(1, 3000),
            &proposal(None, 64, &[2], 2, 0),
            RetentionRole::Endpoint,
            10,
        )
        .unwrap()
        .id();
    cache.touch_hit(kept, 11).unwrap();
    let victim = cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint;
    assert_eq!(victim, stale);
    assert!(cache.checkpoint(fresh).is_ok());
    assert!(cache.checkpoint(kept).is_ok());
}

#[test]
fn sticky_demotion_does_not_reprotect_after_fresh_publications() {
    let mut cache = cache();
    let stale = cache
        .publish_with_retention(
            &history(1, 0),
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(stale, 2).unwrap();
    let kept = cache
        .publish_with_retention(
            &history(1, 500),
            &proposal(None, 64, &[1], 1, 0),
            RetentionRole::Endpoint,
            3,
        )
        .unwrap()
        .id();
    cache.touch_hit(kept, 4).unwrap();

    // Three leaf evictions turn over both pages (6 >= 3) and ready checkpoints (3 >= 3),
    // permanently demoting `stale`.
    let big_scan = cache
        .publish_with_retention(
            &history(4, 1000),
            &proposal(None, 256, &[2, 3, 4, 5], 2, 0),
            RetentionRole::Endpoint,
            5,
        )
        .unwrap()
        .id();
    assert_eq!(
        cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint,
        big_scan
    );
    cache.advance_completed(Fence(0)).unwrap();
    for (offset, epoch) in [(2000, 6), (2500, 7)] {
        let scan = cache
            .publish_with_retention(
                &history(1, offset),
                &proposal(None, 64, &[2], 2, 0),
                RetentionRole::Endpoint,
                epoch,
            )
            .unwrap()
            .id();
        assert_eq!(
            cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint,
            scan
        );
        cache.advance_completed(Fence(0)).unwrap();
    }
    assert!(!cache.is_protected(cache.checkpoint(stale).unwrap()));

    // Publishing multiple fresh checkpoints grows both ready_checkpoints and ready_tail_pages
    // beyond `stale`'s elapsed turnover; `stale` must remain probationary and evict first.
    let fresh1 = cache
        .publish_with_retention(
            &history(1, 3000),
            &proposal(None, 64, &[2], 2, 0),
            RetentionRole::Endpoint,
            10,
        )
        .unwrap()
        .id();
    let fresh2 = cache
        .publish_with_retention(
            &history(1, 3500),
            &proposal(None, 64, &[3], 3, 0),
            RetentionRole::Endpoint,
            11,
        )
        .unwrap()
        .id();
    let fresh3 = cache
        .publish_with_retention(
            &history(1, 4000),
            &proposal(None, 64, &[4], 4, 0),
            RetentionRole::Endpoint,
            12,
        )
        .unwrap()
        .id();
    cache.touch_hit(kept, 13).unwrap();
    assert!(!cache.is_protected(cache.checkpoint(stale).unwrap()));

    let victim = cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint;
    assert_eq!(victim, stale);
    assert!(cache.checkpoint(fresh1).is_ok());
    assert!(cache.checkpoint(fresh2).is_ok());
    assert!(cache.checkpoint(fresh3).is_ok());
    assert!(cache.checkpoint(kept).is_ok());
}

#[test]
fn compaction_pressure_ages_out_stale_protected_entry_without_page_evictions() {
    let mut cache = cache();
    let stale = cache
        .publish_with_retention(
            &history(1, 0),
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(stale, 2).unwrap();

    let mut chain_hist = history(1, 1000);
    let mut chain_head = cache
        .publish_with_retention(
            &chain_hist,
            &proposal(None, 64, &[1], 1, 0),
            RetentionRole::Endpoint,
            3,
        )
        .unwrap()
        .id();

    // Repeated snapshot-only ancestor compactions free 0 pages while turning over 2x the
    // 3-checkpoint cache (6 compactions), aging out `stale` without any page evictions.
    for step in 1..=6u32 {
        chain_hist.append(&[2000 + step; 64], &[]).unwrap();
        let next = cache
            .publish_with_retention(
                &chain_hist,
                &proposal(Some(chain_head), (step as u64 + 1) * 64, &[1 + step], 1 + step, 0),
                RetentionRole::Endpoint,
                3 + step as u64,
            )
            .unwrap()
            .id();
        let retired = cache.evict(EvictionTarget { pages: 0, snapshots: 1 }).retired;
        assert_eq!(retired.len(), 1);
        assert_eq!(retired[0].checkpoint, chain_head);
        assert_eq!(retired[0].heir, Some(next));
        assert!(retired[0].pages.is_empty());
        cache.advance_completed(Fence(0)).unwrap();
        chain_head = next;
    }

    assert_eq!(cache.evicted_pages, 0);
    assert!(!cache.is_protected(cache.checkpoint(stale).unwrap()));
    let fresh = cache
        .publish_with_retention(
            &history(1, 9000),
            &proposal(None, 64, &[20], 20, 0),
            RetentionRole::Endpoint,
            50,
        )
        .unwrap()
        .id();
    let victim = cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint;
    assert_eq!(victim, stale);
    assert!(cache.checkpoint(fresh).is_ok());
    assert!(cache.checkpoint(chain_head).is_ok());
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn range(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn history_from_tokens(tokens: &[u32], events: &[ConditioningEvent]) -> PrefixHistory {
    let mut history = PrefixHistory::new([7; 32]);
    history.append(tokens, events).unwrap();
    history
}

fn assert_lookup_matches_linear(cache: &PrefixCheckpointCache, query: &PrefixHistory) {
    let indexed = cache.lookup(query).unwrap();
    let linear = cache.lookup_linear(query);
    assert_eq!(
        indexed.checkpoint, linear,
        "indexed lookup {:?} disagreed with linear scan {:?}",
        indexed.checkpoint, linear
    );
    match linear {
        None => {
            assert_eq!(indexed.consumed_tokens, 0);
            assert!(indexed.pages.is_empty());
            assert_eq!(indexed.snapshot, None);
        }
        Some(id) => {
            let node = cache.checkpoint(id).unwrap();
            assert_eq!(indexed.consumed_tokens, node.prefix().consumed_tokens);
            assert_eq!(indexed.pages, cache.page_chain(id).unwrap());
            assert_eq!(indexed.snapshot, Some(node.snapshot()));
        }
    }
}

#[test]
fn indexed_lookup_covers_short_aligned_unready_collision_and_core_param_cases() {
    let mut cache = PrefixCheckpointCache::new([7; 32], 64, 64, 64).unwrap();

    // Empty history on empty cache and wrong identity.
    let empty = PrefixHistory::new([7; 32]);
    assert_lookup_matches_linear(&cache, &empty);
    assert!(cache.lookup(&PrefixHistory::new([9; 32])).is_err());

    // Sub-block (< 64 token) checkpoints live in the root bucket (boundaries[0]).
    let short_a: Vec<u32> = (10..70).collect();
    let mut short_b = short_a.clone();
    short_b[35] = 9_999;
    let hist_a = history_from_tokens(&short_a, &[]);
    let hist_b = history_from_tokens(&short_b, &[]);

    let cp7 = created(&mut cache, &hist_a, &proposal(None, 7, &[], 0, 0));
    let _cp23_unready = created(&mut cache, &hist_a, &proposal(Some(cp7), 23, &[], 1, 5));
    let cp31 = created(&mut cache, &hist_a, &proposal(Some(cp7), 31, &[], 2, 0));
    let _cp40_other = created(&mut cache, &hist_b, &proposal(Some(cp31), 40, &[], 3, 0));
    let _cp55_longer = created(&mut cache, &hist_a, &proposal(Some(cp31), 55, &[], 4, 0));

    assert_lookup_matches_linear(&cache, &empty);
    assert_eq!(
        cache.lookup(&history_from_tokens(&short_a[..6], &[])).unwrap().checkpoint,
        None
    );
    assert_eq!(
        cache.lookup(&history_from_tokens(&short_a[..20], &[])).unwrap().checkpoint,
        Some(cp7)
    );
    assert_eq!(
        cache.lookup(&history_from_tokens(&short_a[..45], &[])).unwrap().checkpoint,
        Some(cp31)
    );
    for len in [0, 6, 7, 20, 23, 31, 40, 45, 55, 60] {
        assert_lookup_matches_linear(&cache, &history_from_tokens(&short_a[..len], &[]));
        assert_lookup_matches_linear(&cache, &history_from_tokens(&short_b[..len], &[]));
    }

    // Exact 64-token multiples, unaligned tails in shared buckets, and unready deeper bucket.
    let long_a: Vec<u32> = (0..192).collect();
    let mut long_b = long_a.clone();
    for token in &mut long_b[64..] {
        *token += 10_000;
    }

    let h_long_a = history_from_tokens(&long_a, &[]);
    let h_long_b = history_from_tokens(&long_b, &[]);
    let cond_event = [ConditioningEvent {
        position: 70,
        identity: [3; 32],
    }];
    let cond_event_64 = [ConditioningEvent {
        position: 64,
        identity: [4; 32],
    }];
    let h_long_a_cond = history_from_tokens(&long_a, &cond_event);
    let h_long_a_cond64 = history_from_tokens(&long_a, &cond_event_64);

    let cp63 = created(&mut cache, &h_long_a, &proposal(None, 63, &[], 5, 0));
    let cp64 = created(&mut cache, &h_long_a, &proposal(Some(cp63), 64, &[0], 6, 0));
    let cp65_cond64 = created(
        &mut cache,
        &h_long_a_cond64,
        &proposal(Some(cp64), 65, &[], 13, 0),
    );
    let cp75_a = created(&mut cache, &h_long_a, &proposal(Some(cp64), 75, &[], 7, 0));
    let cp75_b = created(&mut cache, &h_long_b, &proposal(Some(cp64), 75, &[], 14, 0));
    let cp90_b = created(&mut cache, &h_long_b, &proposal(Some(cp75_b), 90, &[], 8, 0));
    let cp78_cond = created(
        &mut cache,
        &h_long_a_cond,
        &proposal(Some(cp64), 78, &[], 9, 0),
    );
    let cp128_a = created(&mut cache, &h_long_a, &proposal(Some(cp75_a), 128, &[1], 10, 0));
    let cp140_unready = created(
        &mut cache,
        &h_long_a,
        &proposal(Some(cp128_a), 140, &[], 11, 10),
    );

    assert_eq!(
        cache.lookup(&history_from_tokens(&long_a[..64], &[])).unwrap().checkpoint,
        Some(cp64)
    );
    assert_eq!(
        cache.lookup(&history_from_tokens(&long_a[..65], &[])).unwrap().checkpoint,
        Some(cp64)
    );
    assert_eq!(
        cache
            .lookup(&history_from_tokens(&long_a[..65], &cond_event_64))
            .unwrap()
            .checkpoint,
        Some(cp65_cond64)
    );
    assert_eq!(
        cache.lookup(&h_long_a_cond64).unwrap().checkpoint,
        Some(cp65_cond64)
    );
    assert_eq!(
        cache.lookup(&history_from_tokens(&long_a[..75], &[])).unwrap().checkpoint,
        Some(cp75_a)
    );
    assert_eq!(
        cache.lookup(&history_from_tokens(&long_b[..75], &[])).unwrap().checkpoint,
        Some(cp75_b)
    );
    assert_eq!(cache.lookup(&h_long_a).unwrap().checkpoint, Some(cp128_a));
    assert_eq!(cache.lookup(&h_long_b).unwrap().checkpoint, Some(cp90_b));
    assert_eq!(
        cache.lookup(&h_long_a_cond).unwrap().checkpoint,
        Some(cp78_cond)
    );
    for len in [63, 64, 65, 75, 78, 90, 127, 128, 129, 140, 192] {
        assert_lookup_matches_linear(&cache, &history_from_tokens(&long_a[..len], &[]));
        assert_lookup_matches_linear(&cache, &history_from_tokens(&long_b[..len], &[]));
    }
    assert_lookup_matches_linear(&cache, &history_from_tokens(&long_a[..65], &cond_event_64));
    assert_lookup_matches_linear(&cache, &h_long_a_cond64);

    // Advancing readiness exposes the deeper unready checkpoint in boundaries[2].
    cache.advance_completed(Fence(10)).unwrap();
    assert_eq!(
        cache.lookup(&h_long_a).unwrap().checkpoint,
        Some(cp140_unready)
    );
    assert_lookup_matches_linear(&cache, &h_long_a);

    // Different core parameters with the same model identity isolate root and block buckets.
    let mut alt_params = PrefixHistory::with_core_parameters([7; 32], [("scale", 1.5)]);
    alt_params.append(&long_a, &[]).unwrap();
    assert_eq!(cache.lookup(&alt_params).unwrap().checkpoint, None);
    assert_lookup_matches_linear(&cache, &alt_params);
    let cp_alt = created(&mut cache, &alt_params, &proposal(None, 73, &[2], 12, 10));
    assert_eq!(cache.lookup(&alt_params).unwrap().checkpoint, Some(cp_alt));
    assert_lookup_matches_linear(&cache, &alt_params);
    assert_lookup_matches_linear(&cache, &h_long_a);

    cache.assert_bucket_index_consistent();
}

#[test]
fn indexed_lookup_matches_linear_scan_across_randomized_trees() {
    let mut rng = SplitMix64(0x51a7_c0de_2026_0261);
    let page_geometries = [16usize, 64, 128];
    let roles = [
        RetentionRole::Endpoint,
        RetentionRole::Message,
        RetentionRole::Anchor,
    ];

    for trial in 0..1_024usize {
        let page_tokens = page_geometries[trial % page_geometries.len()];
        let page_cap = 128u32;
        let snap_cap = 64u32;
        let mut cache = PrefixCheckpointCache::new([7; 32], page_cap, snap_cap, page_tokens).unwrap();
        let mut free_pages: Vec<PageId> = (0..page_cap).map(PageId).collect();
        let mut free_snaps: Vec<SnapshotId> = (0..snap_cap).map(SnapshotId).collect();
        let mut completed = 0u64;

        // Build 4-6 correlated conversations sharing 0, 1, or 2 hash blocks before diverging.
        let num_convos = 4 + rng.range(3);
        let shared_root: Vec<u32> = (0..128)
            .map(|i| (trial as u32).wrapping_mul(31) ^ i as u32)
            .collect();
        let mut convos: Vec<(Vec<u32>, Vec<ConditioningEvent>, PrefixHistory)> = Vec::new();
        for c in 0..num_convos {
            let shared_len = match rng.range(4) {
                0 => 0,
                1 => 32,
                2 => 64,
                _ => 128,
            };
            let total_len = 24 + rng.range(240);
            let mut tokens = Vec::with_capacity(total_len);
            let copy_len = shared_len.min(total_len);
            tokens.extend_from_slice(&shared_root[..copy_len]);
            for pos in copy_len..total_len {
                tokens.push(
                    ((c as u32 + 1) << 16)
                        ^ (trial as u32).wrapping_mul(131)
                        ^ (pos as u32)
                        ^ (rng.next_u64() as u32 & 0x3f),
                );
            }
            let mut events = Vec::new();
            if total_len > 10 && rng.range(3) == 0 {
                let pos = rng.range(total_len) as u64;
                events.push(ConditioningEvent {
                    position: pos,
                    identity: [(c as u8).wrapping_add(1); 32],
                });
            }
            let hist = history_from_tokens(&tokens, &events);
            convos.push((tokens, events, hist));
        }

        // Track live checkpoints as (id, convo_index, consumed_tokens, pinned_count).
        let mut live: Vec<(CheckpointId, usize, u64, u32)> = Vec::new();

        for _step in 0..24 {
            match rng.range(10) {
                // Publish a new checkpoint (root or child of a ready ancestor on the same convo).
                0..=4 => {
                    let convo_idx = rng.range(convos.len());
                    let max_len = convos[convo_idx].0.len() as u64;
                    let parent = live
                        .iter()
                        .filter(|(id, c, len, _)| {
                            *c == convo_idx
                                && *len < max_len
                                && cache.checkpoint(*id).is_ok_and(Checkpoint::ready)
                        })
                        .max_by_key(|(_, _, len, _)| *len)
                        .copied();
                    let (parent_id, parent_len) = match parent {
                        Some((id, _, len, _)) if rng.range(5) != 0 => (Some(id), len),
                        _ => (None, 0),
                    };
                    if parent_len >= max_len {
                        continue;
                    }
                    let span = (max_len - parent_len) as usize;
                    let target_len = match rng.range(4) {
                        // Exact multiple of 64 if available in (parent_len, max_len].
                        0 => {
                            let next_aligned =
                                ((parent_len / HASH_BLOCK_TOKENS as u64) + 1) * HASH_BLOCK_TOKENS as u64;
                            if next_aligned <= max_len {
                                next_aligned
                            } else {
                                parent_len + 1 + rng.range(span) as u64
                            }
                        }
                        // Sub-64 token endpoint when publishing a root.
                        1 if parent_len == 0 => {
                            let cap = (max_len as usize).min(HASH_BLOCK_TOKENS - 1);
                            1 + rng.range(cap.max(1)) as u64
                        }
                        _ => parent_len + 1 + rng.range(span) as u64,
                    };
                    let needed_pages =
                        (target_len / page_tokens as u64 - parent_len / page_tokens as u64) as usize;
                    if free_pages.len() < needed_pages || free_snaps.is_empty() {
                        continue;
                    }
                    let tail_pages: Vec<PageId> =
                        free_pages.drain(free_pages.len() - needed_pages..).collect();
                    let snap = free_snaps.pop().unwrap();
                    let ready_after = if rng.range(3) == 0 {
                        completed + 1 + rng.range(2) as u64
                    } else {
                        completed
                    };
                    let role = roles[rng.range(roles.len())];
                    let epoch = cache.new_use_epoch().unwrap();
                    let prop = Publication {
                        parent: parent_id,
                        consumed_tokens: target_len,
                        tail_pages: tail_pages.clone(),
                        snapshot: StateSnapshot {
                            id: snap,
                            consumed_tokens: target_len,
                        },
                        ready_after: Fence(ready_after),
                    };
                    match cache.publish_with_retention(&convos[convo_idx].2, &prop, role, epoch) {
                        Ok(PublishResult::Created { id, .. }) => {
                            live.push((id, convo_idx, target_len, 0));
                        }
                        Ok(PublishResult::Existing { .. }) | Err(_) => {
                            free_pages.extend(tail_pages);
                            free_snaps.push(snap);
                        }
                    }
                }
                // Advance GPU completion fence and recycle retired resources.
                5 => {
                    completed += 1;
                    let update = cache.advance_completed(Fence(completed)).unwrap();
                    free_pages.extend(update.reusable.pages);
                    free_snaps.extend(update.reusable.snapshots);
                }
                // Trigger eviction (retires leaves and compacts single-child ancestors, exercising sticky dual-turnover eviction).
                6 => {
                    let target = match rng.range(3) {
                        0 => EvictionTarget { pages: 1, snapshots: 0 },
                        1 => EvictionTarget { pages: 0, snapshots: 1 },
                        _ => EvictionTarget { pages: 2, snapshots: 2 },
                    };
                    let report = cache.evict(target);
                    for retired in &report.retired {
                        live.retain(|(id, _, _, _)| *id != retired.checkpoint);
                    }
                }
                // Cancel an unready leaf publication.
                7 => {
                    if let Some(idx) = live.iter().position(|(id, _, _, _)| {
                        cache
                            .checkpoint(*id)
                            .is_ok_and(|n| !n.ready() && n.pin_count() == 0 && n.child_count() == 0)
                    }) {
                        let (id, _, _, _) = live.remove(idx);
                        cache.cancel_publication(id).unwrap();
                    }
                }
                // Pin, unpin, or record a reuse hit / promotion.
                8 => {
                    if live.is_empty() {
                        continue;
                    }
                    let idx = rng.range(live.len());
                    let (id, _, _, pins) = &mut live[idx];
                    if *pins > 0 && rng.range(2) == 0 {
                        cache.unpin(*id).unwrap();
                        *pins -= 1;
                    } else if cache.checkpoint(*id).is_ok_and(Checkpoint::ready) {
                        match rng.range(3) {
                            0 => {
                                cache.pin(*id).unwrap();
                                *pins += 1;
                            }
                            1 => {
                                let epoch = cache.new_use_epoch().unwrap();
                                cache.touch_hit(*id, epoch).unwrap();
                            }
                            _ => {
                                let epoch = cache.new_use_epoch().unwrap();
                                let role = roles[rng.range(roles.len())];
                                cache.promote(*id, role, epoch).unwrap();
                            }
                        }
                    }
                }
                // Check lookup equivalence across full and sliced histories.
                _ => {
                    for (tokens, events, full) in &convos {
                        assert_lookup_matches_linear(&cache, full);
                        let cut = rng.range(tokens.len() + 1);
                        let sliced_events: Vec<_> = events
                            .iter()
                            .copied()
                            .filter(|e| e.position < cut as u64)
                            .collect();
                        let sliced = history_from_tokens(&tokens[..cut], &sliced_events);
                        assert_lookup_matches_linear(&cache, &sliced);
                    }
                }
            }
        }

        cache.assert_bucket_index_consistent();
        for (tokens, events, full) in &convos {
            assert_lookup_matches_linear(&cache, full);
            for cut in [0usize, 1, 31, 63, 64, 65, 127, 128, tokens.len()] {
                if cut <= tokens.len() {
                    let sliced_events: Vec<_> = events
                        .iter()
                        .copied()
                        .filter(|e| e.position < cut as u64)
                        .collect();
                    let sliced = history_from_tokens(&tokens[..cut], &sliced_events);
                    assert_lookup_matches_linear(&cache, &sliced);
                }
            }
        }
        let unrelated = history_from_tokens(&[0xdead_beef; 97], &[]);
        assert_lookup_matches_linear(&cache, &unrelated);
    }
}

fn build_8192_unaligned_checkpoint_cache() -> (PrefixCheckpointCache, Vec<PrefixHistory>) {
    const SESSIONS: usize = 128;
    const TURNS: usize = 64;
    const PAGE_TOKENS: usize = 256;

    let mut cache = PrefixCheckpointCache::new([7; 32], 8_192, 16_384, PAGE_TOKENS).unwrap();
    let mut next_page = 0u32;
    let mut next_snap = 0u32;
    let mut histories = Vec::with_capacity(SESSIONS);

    for session in 0..SESSIONS {
        let mut history = PrefixHistory::new([7; 32]);
        // Groups of 4 sessions share a 192-token system prompt so shared buckets are exercised too.
        let group = (session / 4) as u32;
        let system_prompt: Vec<u32> = (0..192).map(|i| (group << 16) | i).collect();
        history.append(&system_prompt, &[]).unwrap();

        let mut parent: Option<CheckpointId> = None;
        let mut parent_len = 0u64;

        for turn in 0..TURNS {
            let mut turn_len = 37 + ((session * 7 + turn * 13) % 25);
            let mut next_len = history.token_count() + turn_len as u64;
            if next_len % HASH_BLOCK_TOKENS as u64 == 0 {
                turn_len += 1;
                next_len += 1;
            }
            assert_ne!(next_len % HASH_BLOCK_TOKENS as u64, 0);

            let turn_tokens: Vec<u32> = (0..turn_len)
                .map(|i| ((session as u32 + 1) << 20) ^ ((turn as u32) << 8) ^ i as u32)
                .collect();
            history.append(&turn_tokens, &[]).unwrap();

            let needed_pages =
                (next_len / PAGE_TOKENS as u64 - parent_len / PAGE_TOKENS as u64) as usize;
            let tail_pages: Vec<PageId> = (0..needed_pages)
                .map(|_| {
                    let id = PageId(next_page);
                    next_page += 1;
                    id
                })
                .collect();
            let snap = SnapshotId(next_snap);
            next_snap += 1;

            let prop = Publication {
                parent,
                consumed_tokens: next_len,
                tail_pages,
                snapshot: StateSnapshot {
                    id: snap,
                    consumed_tokens: next_len,
                },
                ready_after: Fence(0),
            };
            let id = created(&mut cache, &history, &prop);
            parent = Some(id);
            parent_len = next_len;
        }
        histories.push(history);
    }

    assert_eq!(cache.stats().published_checkpoints, SESSIONS * TURNS);
    (cache, histories)
}

#[test]
fn indexed_lookup_matches_linear_scan_at_8192_unaligned_checkpoints() {
    let (cache, histories) = build_8192_unaligned_checkpoint_cache();
    for session in [0usize, 1, 3, 4, 63, 64, 127] {
        assert_lookup_matches_linear(&cache, &histories[session]);
    }
    let miss = history_from_tokens(&vec![0x00ff_1234; 2_500], &[]);
    assert_lookup_matches_linear(&cache, &miss);
    cache.assert_bucket_index_consistent();
}

#[test]
#[ignore = "CPU timing microbenchmark; run with cargo test --locked --release -- --ignored --nocapture"]
fn bench_lookup_8192_unaligned_checkpoints() {
    use std::hint::black_box;
    use std::time::Instant;

    let (cache, histories) = build_8192_unaligned_checkpoint_cache();

    let hit_queries: Vec<&PrefixHistory> = (0..32).map(|i| &histories[i * 4]).collect();
    let mid_queries: Vec<PrefixHistory> = (0..32)
        .map(|i| {
            let session = i * 4;
            let group = (session / 4) as u32;
            let mut h = PrefixHistory::new([7; 32]);
            let system_prompt: Vec<u32> = (0..192).map(|k| (group << 16) | k).collect();
            h.append(&system_prompt, &[]).unwrap();
            for turn in 0..32 {
                let mut turn_len = 37 + ((session * 7 + turn * 13) % 25);
                let next_len = h.token_count() + turn_len as u64;
                if next_len % HASH_BLOCK_TOKENS as u64 == 0 {
                    turn_len += 1;
                }
                let turn_tokens: Vec<u32> = (0..turn_len)
                    .map(|k| ((session as u32 + 1) << 20) ^ ((turn as u32) << 8) ^ k as u32)
                    .collect();
                h.append(&turn_tokens, &[]).unwrap();
            }
            // Append an uncached user turn suffix so lookup falls back to turn 31.
            h.append(&[0x55aa_0001; 211], &[]).unwrap();
            h
        })
        .collect();
    let miss_queries: Vec<PrefixHistory> = (0..32)
        .map(|i| {
            let tokens: Vec<u32> = (0..2_800)
                .map(|t| 0x7000_0000u32 ^ ((i as u32) << 16) ^ t as u32)
                .collect();
            history_from_tokens(&tokens, &[])
        })
        .collect();

    for q in &hit_queries {
        assert_lookup_matches_linear(&cache, q);
    }
    for q in &mid_queries {
        assert_lookup_matches_linear(&cache, q);
    }
    for q in &miss_queries {
        assert_lookup_matches_linear(&cache, q);
    }

    let lookup_linear_full = |q: &PrefixHistory| -> Lookup {
        cache.history_matches(q).unwrap();
        match cache.lookup_linear(q) {
            None => Lookup {
                checkpoint: None,
                consumed_tokens: 0,
                pages: Vec::new(),
                snapshot: None,
            },
            Some(id) => {
                let node = &cache.nodes[&id];
                Lookup {
                    checkpoint: Some(id),
                    consumed_tokens: node.prefix.consumed_tokens,
                    pages: cache.page_chain(id).unwrap(),
                    snapshot: Some(node.snapshot),
                }
            }
        }
    };

    fn summarize(mut samples_ns: Vec<f64>) -> (f64, f64, f64, f64, f64) {
        samples_ns.sort_by(f64::total_cmp);
        let n = samples_ns.len();
        let mean = samples_ns.iter().sum::<f64>() / n as f64;
        let p50 = samples_ns[n / 2];
        let p95 = samples_ns[(n * 95) / 100];
        let min = samples_ns[0];
        let max = samples_ns[n - 1];
        (p50 / 1e3, p95 / 1e3, mean / 1e3, min / 1e3, max / 1e3)
    }

    let mid_refs: Vec<&PrefixHistory> = mid_queries.iter().collect();
    let miss_refs: Vec<&PrefixHistory> = miss_queries.iter().collect();
    for (label, queries) in [
        ("full-session hit (64 turns)", hit_queries.as_slice()),
        ("mid-session prefix hit (32 turns + 211 new tokens)", mid_refs.as_slice()),
        ("cold miss (2800-token prompt)", miss_refs.as_slice()),
    ] {
        // Warmup
        for q in queries.iter().take(4) {
            black_box(lookup_linear_full(black_box(q)));
            black_box(cache.lookup(black_box(q)).unwrap());
        }

        let mut linear_samples = Vec::with_capacity(queries.len());
        for q in queries {
            let t0 = Instant::now();
            let res = lookup_linear_full(black_box(q));
            black_box(res);
            linear_samples.push(t0.elapsed().as_nanos() as f64);
        }

        const INDEXED_REPS: usize = 200;
        let mut indexed_totals_ns = vec![0u128; queries.len()];
        for _ in 0..INDEXED_REPS {
            for (idx, q) in queries.iter().enumerate() {
                let t0 = Instant::now();
                let res = cache.lookup(black_box(q)).unwrap();
                black_box(res);
                indexed_totals_ns[idx] += t0.elapsed().as_nanos();
            }
        }
        let indexed_samples: Vec<f64> = indexed_totals_ns
            .into_iter()
            .map(|total| total as f64 / INDEXED_REPS as f64)
            .collect();

        let (l_p50, l_p95, l_mean, l_min, l_max) = summarize(linear_samples);
        let (i_p50, i_p95, i_mean, i_min, i_max) = summarize(indexed_samples);
        println!(
            "8192-checkpoint {label}: linear p50={l_p50:.2}us p95={l_p95:.2}us mean={l_mean:.2}us (min={l_min:.2}, max={l_max:.2}) | indexed p50={i_p50:.2}us p95={i_p95:.2}us mean={i_mean:.2}us (min={i_min:.2}, max={i_max:.2}) | speedup p50={:.1}x mean={:.1}x",
            l_p50 / i_p50,
            l_mean / i_mean
        );
    }
}
