/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Scheduler, packing, capability, and protocol tests for native audio input and simultaneous vision + audio.

use super::*;
use crate::{
    cache::Fence,
    execution::{CompletionRecord, GraphDescriptor, GraphKind, SamplingMode},
    model::{AudioCapabilities, VisionCapabilities},
};

fn audio_capabilities() -> AudioCapabilities {
    AudioCapabilities {
        feature_slots: 1,
        features_per_request: 750,
        max_clips: 4,
        frames_per_feature: 4,
        frame_capacities: vec![256, 512, 3000],
        mel_bins: 128,
    }
}

fn vision_capabilities() -> VisionCapabilities {
    VisionCapabilities {
        feature_slots: 1,
        features_per_request: 280,
        max_images: 4,
        patches_per_feature: 4,
        patch_capacities: vec![64, 256],
        patch_features: 768,
    }
}

fn make_multimodal_scheduler(with_vision: bool) -> RequestScheduler {
    make_multimodal_scheduler_with_options(with_vision, false, false)
}

fn make_multimodal_scheduler_with_packed(with_vision: bool, with_packed: bool) -> RequestScheduler {
    make_multimodal_scheduler_with_options(with_vision, with_packed, false)
}

fn make_multimodal_scheduler_with_options(
    with_vision: bool,
    with_packed: bool,
    measured: bool,
) -> RequestScheduler {
    let vision = if with_vision {
        vision_capabilities()
    } else {
        VisionCapabilities::disabled()
    };
    let audio = audio_capabilities();
    let limits = SchedulerLimits {
        request_slots: 4,
        max_active: 4,
        max_sequence_tokens: 1024,
        prefill_chunk_size: 256,
        pages: 64,
        snapshots: 8,
    };
    let caps = SchedulerCapabilities {
        completion_token_capacity: 1,
        vocabulary: 32000,
        page_tokens: 64,
        vision,
        audio,
        draft_pages_per_request: 0,
        completion_inputs: vec![],
        speculative_allocations: vec![],
        state_rows_per_request: Some(1),
        core_parameters: vec![],
    };
    let mut scheduler = RequestScheduler::new([7u8; 32], limits, caps).unwrap();
    let mut estimates = vec![
        (GraphKind::Init, 1, 1, 0, 0, 1000),
        (GraphKind::Restore, 1, 1, 0, 0, 1000),
        (GraphKind::Snapshot, 1, 1, 0, 0, 1000),
        (GraphKind::Resume, 1, 1, 0, 0, 1000),
        (GraphKind::Prefill, 1, 256, 0, 0, 5000),
        (GraphKind::Decode, 1, 1, 0, 0, 2000),
        (GraphKind::Audio, 1, 256, 0, 0, 3000),
        (GraphKind::Audio, 1, 512, 0, 0, 4000),
        (GraphKind::Audio, 1, 3000, 0, 0, 8000),
    ];
    if with_packed {
        scheduler
            .packed_prefill_graphs(&[(GraphKind::Prefill, 2, 128, 256)])
            .unwrap();
        estimates.push((GraphKind::Prefill, 2, 128, 0, 256, 4500));
    }
    if with_vision {
        estimates.push((GraphKind::Vision, 1, 64, 0, 0, 3000));
        estimates.push((GraphKind::Vision, 1, 256, 0, 0, 5000));
    }
    let descriptors: Vec<GraphDescriptor> = estimates
        .into_iter()
        .enumerate()
        .map(|(idx, (kind, batch, tokens, prefill, packed, est_ns))| GraphDescriptor {
            name: format!("g_{idx}"),
            kind,
            sampling_mode: SamplingMode::General,
            handle: idx + 1,
            batch_capacity: batch,
            token_capacity: tokens,
            prefill_capacity: prefill,
            packed_token_capacity: packed,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: est_ns,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: vec![],
        })
        .collect();
    if measured {
        scheduler.measured_graph_durations(&descriptors).unwrap();
    } else {
        scheduler.graph_durations(&descriptors).unwrap();
    }
    scheduler
}

fn req_spec(prompt: Vec<u32>, max_new_tokens: u32) -> RequestSpec {
    RequestSpec {
        prompt,
        message_boundaries: vec![],
        conditioning: vec![],
        max_new_tokens,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: false,
        preserve_message_anchor: false,
    }
}

fn state_transfer_records(
    request: RequestHandle,
    fence: Fence,
    consumed: i64,
    generated: i64,
    status: i64,
) -> Vec<CompletionRecord> {
    let mut records = tests::records(request, fence.0, consumed, generated, -1, status);
    if status == 3 {
        records[request.slot as usize].error_code = 129;
    }
    records
}

fn drive_state_step(
    scheduler: &mut RequestScheduler,
    handle: RequestHandle,
    fence: &mut u64,
    status: i64,
) -> ScheduledPlan {
    let plan = scheduler.plan().unwrap();
    let current = Fence(*fence);
    *fence += 1;
    scheduler.commit(&plan, current).unwrap();
    scheduler
        .complete(
            current,
            &state_transfer_records(handle, current, 0, 0, status),
            Default::default(),
        )
        .unwrap();
    plan
}

#[test]
fn audio_graph_dispatch_selects_smallest_frame_bucket_and_releases_slot_on_finish_and_cancel() {
    let mut scheduler = make_multimodal_scheduler(false);
    assert!(!scheduler.free_audio_slots.is_empty());

    let h1 = scheduler.admit(req_spec(vec![1, 2, 3, 4], 4)).unwrap();
    // Clip 1: 99 frames -> bucket 256; Clip 2: 300 frames -> bucket 512.
    scheduler.set_audio_clips(h1, &[99, 300], 0).unwrap();
    assert!(scheduler.free_audio_slots.is_empty());
    assert_eq!(scheduler.request(h1).unwrap().audio_slot, Some(0));

    // A second request trying to grab an audio slot must fail with AdmissionError::Capacity.
    let h2 = scheduler.admit(req_spec(vec![1, 2, 3, 5], 4)).unwrap();
    let cap_err = scheduler.set_audio_clips(h2, &[50], 0).unwrap_err();
    assert!(matches!(cap_err, crate::Error::Admission(crate::AdmissionError::Capacity(_))));
    scheduler.cancel(h2).unwrap();

    let mut fence = 1u64;
    // 1. Init
    assert_eq!(drive_state_step(&mut scheduler, h1, &mut fence, 1).kind, GraphKind::Init);
    assert_eq!(scheduler.request(h1).unwrap().phase, RequestPhase::Audio);

    // 2. First Audio clip (99 frames -> 256 bucket)
    let plan = drive_state_step(&mut scheduler, h1, &mut fence, 1);
    assert_eq!((plan.kind, plan.token_capacity), (GraphKind::Audio, 256));
    assert_eq!(scheduler.request(h1).unwrap().phase, RequestPhase::Audio);

    // 3. Second Audio clip (300 frames -> 512 bucket)
    let plan = drive_state_step(&mut scheduler, h1, &mut fence, 1);
    assert_eq!((plan.kind, plan.token_capacity), (GraphKind::Audio, 512));
    assert_eq!(scheduler.request(h1).unwrap().phase, RequestPhase::Prefill);

    // 4. Cancel before prefill -> slot must be released once fence 3 is already completed!
    scheduler.cancel(h1).unwrap();
    assert!(!scheduler.free_audio_slots.is_empty());

    // 5. Verify slot is reusable and also released after a GPU error during GraphKind::Audio.
    let h3 = scheduler.admit(req_spec(vec![1, 2, 3, 6], 4)).unwrap();
    scheduler.set_audio_clips(h3, &[100], 0).unwrap();
    assert!(scheduler.free_audio_slots.is_empty());
    assert_eq!(drive_state_step(&mut scheduler, h3, &mut fence, 1).kind, GraphKind::Init);
    // Simulate GPU error (status = 3) in GraphKind::Audio.
    assert_eq!(drive_state_step(&mut scheduler, h3, &mut fence, 3).kind, GraphKind::Audio);
    assert_eq!(scheduler.request(h3).unwrap().phase, RequestPhase::Finishing);
    scheduler.finish(h3).unwrap();
    assert!(!scheduler.free_audio_slots.is_empty());
}

#[test]
fn simultaneous_vision_and_audio_dispatches_both_encoders_before_prefill_with_disjoint_slots() {
    let mut scheduler = make_multimodal_scheduler(true);
    let handle = scheduler.admit(req_spec(vec![1, 10, 20, 30], 2)).unwrap();
    scheduler.set_vision_images(handle, &[64]).unwrap();
    scheduler.set_audio_clips(handle, &[99], 0).unwrap();
    assert_eq!(scheduler.request(handle).unwrap().image_slot, Some(0));
    assert_eq!(scheduler.request(handle).unwrap().audio_slot, Some(0));
    assert!(!scheduler.has_available_image_slot());
    assert!(scheduler.free_audio_slots.is_empty());

    let mut fence = 1u64;
    // Step 1: Init -> Step 2: Vision -> Step 3: Audio
    assert_eq!(drive_state_step(&mut scheduler, handle, &mut fence, 1).kind, GraphKind::Init);
    let plan = drive_state_step(&mut scheduler, handle, &mut fence, 1);
    assert_eq!((plan.kind, plan.token_capacity), (GraphKind::Vision, 64));
    let plan = drive_state_step(&mut scheduler, handle, &mut fence, 1);
    assert_eq!((plan.kind, plan.token_capacity), (GraphKind::Audio, 256));

    // Step 4: Prefill (both image_slot and audio_slot remain pinned for injection!)
    let plan = scheduler.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Prefill);
    assert_eq!(scheduler.request(handle).unwrap().image_slot, Some(0));
    assert_eq!(scheduler.request(handle).unwrap().audio_slot, Some(0));

    // Cancel releases BOTH image_slot and audio_slot.
    scheduler.cancel(handle).unwrap();
    assert!(scheduler.has_available_image_slot());
    assert!(!scheduler.free_audio_slots.is_empty());
}

#[test]
fn audio_slot_remains_retired_until_inflight_gpu_fence_completes() {
    let mut scheduler = make_multimodal_scheduler(false);
    let h1 = scheduler.admit(req_spec(vec![1, 2, 3, 4], 4)).unwrap();
    scheduler.set_audio_clips(h1, &[99], 0).unwrap();

    // Init completes at Fence(1).
    let mut fence = 1u64;
    assert_eq!(drive_state_step(&mut scheduler, h1, &mut fence, 1).kind, GraphKind::Init);

    // Commit GraphKind::Audio at Fence(2), then cancel BEFORE Fence(2) completes.
    let audio_plan = scheduler.plan().unwrap();
    assert_eq!(audio_plan.kind, GraphKind::Audio);
    scheduler.commit(&audio_plan, Fence(2)).unwrap();
    scheduler.cancel(h1).unwrap();

    // Slot 0 must remain held until Fence(2) completes; a second audio request sees Capacity.
    assert!(
        scheduler.free_audio_slots.is_empty(),
        "audio slot must remain retired while GPU fence is inflight"
    );
    let h2 = scheduler.admit(req_spec(vec![5, 6, 7, 8], 4)).unwrap();
    let err = scheduler.set_audio_clips(h2, &[50], 0).unwrap_err();
    assert!(matches!(err, crate::Error::Admission(crate::AdmissionError::Capacity(_))));

    // Completing Fence(2) releases the retired audio slot so h2 can now acquire it.
    scheduler
        .complete(Fence(2), &state_transfer_records(h1, Fence(2), 0, 0, 1), Default::default())
        .unwrap();
    assert!(
        !scheduler.free_audio_slots.is_empty(),
        "audio slot must be released when retired fence completes"
    );
    scheduler.set_audio_clips(h2, &[50], 0).unwrap();
    assert_eq!(scheduler.request(h2).unwrap().audio_slot, Some(0));
}

#[test]
fn multi_window_vision_plus_audio_is_rejected_at_admission() {
    let mut scheduler = make_multimodal_scheduler(true);
    // vision_capabilities() has features_per_request=280; 6 images * 64 features = 384 > 280 -> 2 windows.
    let images: Vec<ConditionedInput> = (0..6)
        .map(|i| {
            let tok_start = 4 + i * 66;
            let feat_start = i * 64;
            ConditionedInput {
                token_span: tok_start..tok_start + 64,
                feature_range: feat_start..feat_start + 64,
                patches: 256,
            }
        })
        .collect();
    let h = scheduler.admit(req_spec(vec![1; 500], 2)).unwrap();
    scheduler.set_conditioned_inputs(h, &images).unwrap();
    let err = scheduler.set_audio_clips(h, &[64], 0).unwrap_err();
    assert!(
        matches!(err, crate::Error::Admission(crate::AdmissionError::Feature(_))),
        "expected AdmissionError::Feature for multi-window vision + audio, got {err:?}"
    );
    assert!(!scheduler.free_audio_slots.is_empty());
    scheduler.cancel(h).unwrap();

    // Reverse call order (audio first, then multi-window vision) also rejects cleanly.
    let h2 = scheduler.admit(req_spec(vec![1; 500], 2)).unwrap();
    scheduler.set_audio_clips(h2, &[64], 0).unwrap();
    let err2 = scheduler.set_conditioned_inputs(h2, &images).unwrap_err();
    assert!(
        matches!(err2, crate::Error::Admission(crate::AdmissionError::Feature(_))),
        "expected AdmissionError::Feature in reverse call order, got {err2:?}"
    );
    assert!(scheduler.has_available_image_slot());
    scheduler.cancel(h2).unwrap();
}

#[cfg(feature = "frontend")]
#[test]
fn audio_contract_capabilities_and_zero_padded_packing_round_trip() {
    use crate::model::{
        CoreCapabilities, Inputs, Modality, PromptData, SamplingParameters,
        contract::{
            AudioTokenLayout,
        },
        inputs::pack_inputs,
        testing,
    };
    let mel_bins = 128usize;
    let frame_cap = 256usize;
    let mut config = crate::frontend::test_support::model_config(testing::metadata());
    config.limits.request_slots = 4;
    config.limits.max_active = 4;
    config.limits.prefill_chunk_size = 256;
    config.contract.vocabulary = 32_000;
    config.contract.input_vocabulary = 32_000;
    testing::attach_audio(
        &mut config.contract,
        AudioCapabilities {
            feature_slots: 2,
            frame_capacities: vec![frame_cap],
            mel_bins,
            ..audio_capabilities()
        },
        AudioTokenLayout {
            feature_token: 25_888,
            start_token: Some(25_600),
            end_token: Some(25_889),
        },
        true,
    );
    let manifest = testing::manifest(&config);

    // 1. Capabilities advertise text + audio input modalities, and input staging accounts for AudioTensor.
    let caps = CoreCapabilities::from_contract(&config.contract, &manifest).unwrap();
    assert!(caps.accepts(Modality::Text));
    assert!(caps.accepts(Modality::Audio));
    assert!(!caps.accepts(Modality::Image));
    let staging = crate::offload::input_staging_bytes(&config.contract, |name| {
        manifest.buffers.iter().find(|b| b.name == name).map(|b| b.nbytes as u64)
    })
    .unwrap();
    assert_eq!(staging, (frame_cap * mel_bins * 4 + 3 * 4 + 4096) as u64);

    // 2. Pack GraphKind::Audio and verify mel features are zero-padded to frame_capacity * mel_bins.
    let mut bad_shape_manifest = manifest.clone();
    bad_shape_manifest
        .buffers
        .iter_mut()
        .find(|b| b.name == "audio_mel_features")
        .unwrap()
        .shape = vec![mel_bins, frame_cap];
    assert!(Inputs::new(&config, &bad_shape_manifest).is_err());
    let mut inputs = Inputs::new(&config, &manifest).unwrap();
    let clip = crate::frontend::audio::ProcessedAudioClip {
        geometry: crate::frontend::audio::AudioGeometry { frames: 10, tokens: 3 },
        mel_features: std::sync::Arc::from(vec![1.5f32; 10 * mel_bins]),
        identity: [9u8; 32],
    };
    let handle = RequestHandle { slot: 0, generation: 1 };
    inputs.pack_audio_step(256, &config, handle, 1, &clip, 4).unwrap();
    let uploads = inputs.uploads();
    let mel_up = uploads.iter().find(|u| u.buffer == "audio_mel_features").unwrap();
    assert_eq!(mel_up.bytes.len(), frame_cap * mel_bins * 4);
    let first_f32 = f32::from_le_bytes(mel_up.bytes[0..4].try_into().unwrap());
    let padded_f32 = f32::from_le_bytes(mel_up.bytes[10 * mel_bins * 4..10 * mel_bins * 4 + 4].try_into().unwrap());
    assert_eq!(first_f32, 1.5);
    assert_eq!(padded_f32, 0.0);
    let slot_up = uploads.iter().find(|u| u.buffer == "audio_feature_slot").unwrap();
    assert_eq!(i32::from_le_bytes(slot_up.bytes.try_into().unwrap()), 1);
    let offset_up = uploads.iter().find(|u| u.buffer == "audio_feature_offset").unwrap();
    assert_eq!(i32::from_le_bytes(offset_up.bytes.try_into().unwrap()), 4);

    // 3. Verify prefill packs audio_feature_slot and audio_token_indices cleanly.
    let mut sched = make_multimodal_scheduler(false);
    let h = sched
        .admit(req_spec(vec![5, 25600, 25888, 25888, 25888, 25889], 4))
        .unwrap();
    sched.set_audio_clips(h, &[10], 0).unwrap();
    let mut fence = 1u64;
    drive_state_step(&mut sched, h, &mut fence, 1);
    drive_state_step(&mut sched, h, &mut fence, 1);
    let p_pre = sched.plan().unwrap();
    assert_eq!(p_pre.kind, GraphKind::Prefill);
    let make_admission = |handle, prompt: Vec<u32>, audio_token_indices: Vec<i32>| {
        let len = prompt.len();
        crate::model::Admission {
            handle,
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 4,
            prompt,
            data: PromptData {
                positions: (0..len).map(|n| [n as i64; 3]).collect(),
                vision_token_indices: vec![],
                audio_token_indices,
                spans: vec![],
            },
            grammar: crate::model::AdmissionGrammar::Disabled,
            ignore_eos: false,
            prompt_logprobs: false,
        }
    };
    let decode_i32_le = |bytes: &[u8]| -> Vec<i32> {
        bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };

    let mut admissions: Vec<Option<crate::model::Admission>> = (0..4).map(|_| None).collect();
    admissions[h.slot as usize] = Some(make_admission(
        h,
        vec![5, 25600, 25888, 25888, 25888, 25889],
        vec![-1, -1, 0, 1, 2, -1],
    ));
    pack_inputs(&mut inputs, &config, &sched, &p_pre, &admissions).unwrap();
    let pre_uploads = inputs.uploads();
    let pre_slot = pre_uploads.iter().find(|u| u.buffer == "prefill_audio_slot").unwrap();
    assert_eq!(i32::from_le_bytes(pre_slot.bytes.try_into().unwrap()), 0);
    let pre_idx = pre_uploads.iter().find(|u| u.buffer == "audio_token_indices").unwrap();
    assert_eq!(decode_i32_le(pre_idx.bytes), vec![-1, -1, 0, 1, 2, -1]);

    // 4. Multi-turn / multi-clip partial prefix-cache hit:
    //    Clip 0 (features 0..3) was covered by a cached prefix; Clip 1 (features 3..6) is uncached.
    //    Scheduler re-bases audio features by feature_base=3 so GraphKind::Audio writes at offset 0
    //    and prefill packs re-based indices [0, 1, 2].
    sched.cancel(h).unwrap();
    let h_turn2 = sched
        .admit(req_spec(
            vec![
                5, 25600, 25888, 25888, 25888, 25889, 7, 25600, 25888, 25888, 25888, 25889,
            ],
            4,
        ))
        .unwrap();
    sched.set_audio_clips(h_turn2, &[10], 3).unwrap();
    let live_turn2 = sched.request(h_turn2).unwrap();
    assert_eq!(live_turn2.audio_feature_base(), 3);
    assert_eq!(live_turn2.audio_feature_index(-1).unwrap(), -1);
    assert_eq!(live_turn2.audio_feature_index(3).unwrap(), 0);
    assert_eq!(live_turn2.audio_feature_index(5).unwrap(), 2);
    assert!(live_turn2.audio_feature_index(2).is_err());

    // GraphKind::Audio destination offset for Clip 1 is 3 - 3 == 0.
    let rebased_offset = 3usize.checked_sub(live_turn2.audio_feature_base()).unwrap();
    assert_eq!(rebased_offset, 0);
    inputs
        .pack_audio_step(256, &config, h_turn2, live_turn2.audio_slot.unwrap(), &clip, rebased_offset)
        .unwrap();
    let off_up = inputs
        .uploads()
        .into_iter()
        .find(|u| u.buffer == "audio_feature_offset")
        .unwrap();
    assert_eq!(i32::from_le_bytes(off_up.bytes.try_into().unwrap()), 0);

    // Prefill starting at token 6 (after cached Clip 0) packs re-based Clip 1 indices [0, 1, 2].
    admissions[h_turn2.slot as usize] = Some(make_admission(
        h_turn2,
        vec![
            5, 25600, 25888, 25888, 25888, 25889, 7, 25600, 25888, 25888, 25888, 25889,
        ],
        vec![-1, -1, 0, 1, 2, -1, -1, -1, 3, 4, 5, -1],
    ));
    let partial_step = ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::Prefill,
        batch_capacity: 1,
        token_capacity: 256,
        packed_token_capacity: 0,
        mixed: None,
        lanes: vec![ScheduledLane {
            request: h_turn2,
            start_position: 6,
            tokens: 6,
        }],
        requires_feedback: true,
    };
    pack_inputs(&mut inputs, &config, &sched, &partial_step, &admissions).unwrap();
    let pre_idx2 = inputs
        .uploads()
        .into_iter()
        .find(|u| u.buffer == "audio_token_indices")
        .unwrap();
    assert_eq!(decode_i32_le(pre_idx2.bytes), vec![-1, -1, 0, 1, 2, -1]);
}

#[test]
fn audio_conditioned_request_is_never_batched_into_packed_prefill() {
    let mut scheduler = make_multimodal_scheduler_with_packed(false, true);

    // 1. Control check: two concurrent text-only requests in Prefill ARE packed into B=2.
    let c1 = scheduler.admit(req_spec(vec![1, 2, 3, 4], 4)).unwrap();
    let c2 = scheduler.admit(req_spec(vec![5, 6, 7, 8], 4)).unwrap();
    let mut fence_id = 1u64;
    for _ in 0..4 {
        if scheduler.request(c1).unwrap().phase == RequestPhase::Prefill
            && scheduler.request(c2).unwrap().phase == RequestPhase::Prefill
        {
            break;
        }
        let plan = scheduler.plan().unwrap();
        let fence = Fence(fence_id);
        fence_id += 1;
        scheduler.commit(&plan, fence).unwrap();
        let recs = tests::state_records(&scheduler, &plan.step, fence.0);
        scheduler.complete(fence, &recs, Default::default()).unwrap();
    }
    let text_plan = scheduler.plan().unwrap();
    assert_eq!(
        (text_plan.kind, text_plan.batch_capacity),
        (GraphKind::Prefill, 2),
        "control check failed: two text-only prefill requests should use B=2 packed prefill"
    );
    scheduler.cancel(c1).unwrap();
    scheduler.cancel(c2).unwrap();

    // 2. Treatment check: drive an audio-conditioned request (64 tokens) through Init + Audio
    //    into Prefill, then admit a concurrent text-only request (64 tokens) and drive its Init
    //    so BOTH sit in Prefill simultaneously with 64 tokens each (eligible for B=2, W=128, P=256
    //    packed prefill if audio were not excluded).
    let h_audio = scheduler.admit(req_spec(vec![10; 64], 4)).unwrap();
    scheduler.set_audio_clips(h_audio, &[99], 0).unwrap();
    for expected_kind in [GraphKind::Init, GraphKind::Audio] {
        assert_eq!(
            drive_state_step(&mut scheduler, h_audio, &mut fence_id, 1).kind,
            expected_kind
        );
    }
    assert_eq!(scheduler.request(h_audio).unwrap().phase, RequestPhase::Prefill);

    let h_text = scheduler.admit(req_spec(vec![50; 64], 4)).unwrap();
    assert_eq!(
        drive_state_step(&mut scheduler, h_text, &mut fence_id, 1).kind,
        GraphKind::Init
    );
    assert_eq!(scheduler.request(h_audio).unwrap().phase, RequestPhase::Prefill);
    assert_eq!(scheduler.request(h_text).unwrap().phase, RequestPhase::Prefill);

    // Next planned step must NEVER pack the audio-conditioned request with the text request.
    let plan = scheduler.plan().unwrap();
    assert!(
        plan.kind != GraphKind::Prefill || plan.batch_capacity == 1,
        "planner illegally combined an audio-conditioned request into a B={} packed prefill step",
        plan.batch_capacity
    );
}

#[cfg(feature = "server")]
#[test]
fn audio_contract_catalog_and_continuation_negative_guards() {
    use crate::model::{
        AudioCapabilities, PromptData,
        admission::PromptMetadataMut,
        contract::AudioTokenLayout,
    };

    // AudioCapabilities::validate negative cases.
    let disabled_dirty = AudioCapabilities {
        feature_slots: 1,
        ..AudioCapabilities::disabled()
    };
    assert!(disabled_dirty.validate().is_err());

    let unsorted_caps = AudioCapabilities {
        feature_slots: 2,
        features_per_request: 64,
        max_clips: 2,
        frames_per_feature: 4,
        frame_capacities: vec![512, 256],
        mel_bins: 128,
    };
    assert!(unsorted_caps.validate().is_err());

    let zero_mel = AudioCapabilities {
        feature_slots: 2,
        features_per_request: 64,
        max_clips: 2,
        frames_per_feature: 4,
        frame_capacities: vec![256],
        mel_bins: 0,
    };
    assert!(zero_mel.validate().is_err());

    // PreparedContract::validate enforces audio.enabled() == frontend.audio_tokens.is_some()
    // and validates token bounds/distinctness.
    let mut base_config = crate::frontend::test_support::model_config(crate::model::testing::metadata());
    base_config.contract.vocabulary = 32_000;
    base_config.contract.input_vocabulary = 32_000;
    base_config.contract.frontend.position_dimensions = 0;
    crate::model::testing::attach_audio(
        &mut base_config.contract,
        AudioCapabilities {
            feature_slots: 2,
            features_per_request: 64,
            max_clips: 2,
            frame_capacities: vec![256],
            ..audio_capabilities()
        },
        AudioTokenLayout {
            feature_token: 25_888,
            start_token: Some(25_600),
            end_token: Some(25_889),
        },
        true,
    );
    let manifest = crate::model::testing::manifest(&base_config);
    base_config.contract.validate(&manifest).unwrap();

    // Missing audio encoder tensor (audio_feature_offset) must fail both contract and packing validation.
    let mut missing_tensor_cfg = base_config.clone();
    missing_tensor_cfg
        .contract
        .graphs
        .iter_mut()
        .find(|g| g.kind == crate::model::contract::GraphOperation::Audio)
        .unwrap()
        .inputs
        .retain(|b| b.tensor != "audio_feature_offset");
    assert!(missing_tensor_cfg.contract.validate(&manifest).is_err());
    assert!(crate::model::Inputs::new(&missing_tensor_cfg, &manifest).is_err());

    // Miswired/duplicate audio encoder tensor (audio_feature_offset -> audio_num_frames) must fail
    // both contract and packing validation.
    let mut miswired_tensor_cfg = base_config.clone();
    miswired_tensor_cfg
        .contract
        .graphs
        .iter_mut()
        .find(|g| g.kind == crate::model::contract::GraphOperation::Audio)
        .unwrap()
        .inputs
        .iter_mut()
        .find(|b| b.buffer == "audio_feature_offset")
        .unwrap()
        .tensor = "audio_num_frames".into();
    assert!(miswired_tensor_cfg.contract.validate(&manifest).is_err());
    assert!(crate::model::Inputs::new(&miswired_tensor_cfg, &manifest).is_err());

    // Audio encoder without prefill consumer bindings must fail contract validation.
    let mut no_consumer_cfg = base_config.clone();
    for g in &mut no_consumer_cfg.contract.graphs {
        if g.kind == crate::model::contract::GraphOperation::Prefill {
            g.inputs.retain(|b| {
                !matches!(
                    b.source,
                    crate::model::contract::ValueSource::AudioFeatureIndex
                        | crate::model::contract::ValueSource::AudioFeatureSlot
                )
            });
        }
    }
    assert!(no_consumer_cfg.contract.validate(&manifest).is_err());

    // Prefill binding only AudioFeatureSlot without AudioFeatureIndex must fail contract validation.
    let mut unpaired_consumer_cfg = base_config.clone();
    for g in &mut unpaired_consumer_cfg.contract.graphs {
        if g.kind == crate::model::contract::GraphOperation::Prefill {
            g.inputs
                .retain(|b| b.source != crate::model::contract::ValueSource::AudioFeatureIndex);
        }
    }
    assert!(unpaired_consumer_cfg.contract.validate(&manifest).is_err());

    // Missing audio_tokens when audio.enabled() must fail contract validation.
    let mut missing_tokens = base_config.contract.clone();
    missing_tokens.frontend.audio_tokens = None;
    assert!(missing_tokens.validate(&manifest).is_err());

    // audio_tokens present when audio is disabled must fail contract validation.
    let mut disabled_with_tokens = base_config.contract.clone();
    disabled_with_tokens.audio = AudioCapabilities::disabled();
    disabled_with_tokens.frontend.audio_preparation = None;
    assert!(disabled_with_tokens.validate(&manifest).is_err());

    // Mismatched start_token without end_token must fail contract validation.
    let mut half_bounds = base_config.contract.clone();
    half_bounds.frontend.audio_tokens.as_mut().unwrap().end_token = None;
    assert!(half_bounds.validate(&manifest).is_err());

    // Colliding start_token == feature_token must fail contract validation.
    let mut colliding = base_config.contract.clone();
    colliding.frontend.audio_tokens.as_mut().unwrap().start_token = Some(25_888);
    assert!(colliding.validate(&manifest).is_err());

    // Catalog validation rejects audio capabilities without a matching GraphKind::Audio entry.
    let mut missing_graph_manifest = manifest.clone();
    missing_graph_manifest
        .graphs
        .retain(|g| g.kind != GraphKind::Audio);
    assert!(crate::model::catalog::validate(&base_config, &missing_graph_manifest).is_err());

    // Continuation readmission: PromptMetadataMut::extend_text pads audio_token_indices with -1
    // and validate_continuation_prompt_data accepts generated tokens (even if a generated token
    // happens to equal feature_token) while rejecting non--1 indices past initial_prompt_tokens.
    let mut tokens = vec![5u32, 25_600, 25_888, 25_888, 25_889];
    let initial_prompt_tokens = tokens.len();
    let mut data = PromptData {
        positions: vec![],
        vision_token_indices: vec![],
        audio_token_indices: vec![-1, -1, 0, 1, -1],
        spans: vec![],
    };
    tokens.extend_from_slice(&[42, 25_888]);
    let meta = PromptMetadataMut {
        positions: None,
        vision_token_indices: None,
        audio_token_indices: Some(&mut data.audio_token_indices),
    };
    meta.extend_text(initial_prompt_tokens, tokens.len()).unwrap();
    assert_eq!(data.audio_token_indices, vec![-1, -1, 0, 1, -1, -1, -1]);
    crate::model::validate_continuation_prompt_data(
        &base_config,
        &tokens,
        &data,
        initial_prompt_tokens,
    )
    .unwrap();
    data.audio_token_indices[initial_prompt_tokens] = 2;
    assert!(
        crate::model::validate_continuation_prompt_data(
            &base_config,
            &tokens,
            &data,
            initial_prompt_tokens,
        )
        .is_err()
    );
}

#[test]
fn audio_overdue_request_protected_by_ttft_guard() {
    const MS: u64 = 1_000_000;
    let mut scheduler = make_multimodal_scheduler_with_options(false, false, true);
    scheduler
        .configure_policy(PolicyConfig {
            ttft_target_ms: 50.0,
            ttft_decode_interleave: 2,
            ttft_order: TtftOrder::Shortest,
            ..PolicyConfig::default()
        })
        .unwrap();

    // 1. Bring a decoder request into active Decode so non-TTFT scheduling sees decode demand.
    let mut fence = 1u64;
    let advance = |scheduler: &mut RequestScheduler, fence: &mut u64| {
        let plan = scheduler.plan().unwrap();
        let f = Fence(*fence);
        *fence += 1;
        scheduler.commit(&plan, f).unwrap();
        let recs = if plan.kind == GraphKind::Decode {
            let lane = &plan.lanes[0];
            let live = scheduler.request(lane.request).unwrap();
            tests::records(
                lane.request,
                f.0,
                live.consumed_tokens as i64,
                live.generated_tokens as i64 + 1,
                7,
                1,
            )
        } else if plan.kind == GraphKind::Prefill {
            let lane = &plan.lanes[0];
            let end = (lane.start_position + lane.tokens as u64) as i64;
            let live = scheduler.request(lane.request).unwrap();
            let generated = if end as usize == live.prompt_tokens { 1 } else { 0 };
            tests::records(
                lane.request,
                f.0,
                end,
                generated,
                if generated == 1 { 7 } else { -1 },
                1,
            )
        } else {
            tests::state_records(scheduler, &plan.step, f.0)
        };
        scheduler.complete(f, &recs, Default::default()).unwrap();
    };
    let h_dec = scheduler.admit(req_spec(vec![1; 16], 32)).unwrap();
    while scheduler.request(h_dec).unwrap().phase != RequestPhase::Decode {
        advance(&mut scheduler, &mut fence);
    }

    let init = |scheduler: &mut RequestScheduler, handle: RequestHandle, fence: &mut u64| {
        let plan = scheduler.phase_plan(GraphKind::Init, Some(handle));
        let f = Fence(*fence);
        *fence += 1;
        scheduler.commit(&plan, f).unwrap();
        scheduler
            .complete(f, &state_transfer_records(handle, f, 0, 0, 1), Default::default())
            .unwrap();
    };

    // 2. Admit an older long prefill request (512 tokens = 2 chunks) at t = 0 and a newer short
    //    audio request (1 chunk, clip of 300 frames -> bucket 512) at t = 10 ms.
    let h_old = scheduler.admit(req_spec(vec![2; 512], 8)).unwrap();
    init(&mut scheduler, h_old, &mut fence);
    assert_eq!(scheduler.request(h_old).unwrap().phase, RequestPhase::Prefill);

    scheduler.now_ns = 10 * MS;
    let h_aud = scheduler.admit(req_spec(vec![3; 32], 8)).unwrap();
    scheduler.set_audio_clips(h_aud, &[300], 0).unwrap();
    init(&mut scheduler, h_aud, &mut fence);
    assert_eq!(scheduler.request(h_aud).unwrap().phase, RequestPhase::Audio);

    // 3. Past ttft_target_ms (100 ms), the Audio request is recognized by awaiting_first_token,
    //    selected by TtftOrder::Shortest, given its Audio frame-capacity bucket by ttft_candidates,
    //    and refills ttft_interleave / sets ttft_owe_oldest via note_ttft_round.
    scheduler.now_ns = 100 * MS;
    assert!(policy::awaiting_first_token(scheduler.request(h_aud).unwrap()));
    assert_eq!(scheduler.ttft_overdue().map(|r| r.handle), Some(h_aud));
    assert_eq!(scheduler.ttft_oldest_overdue().map(|r| r.handle), Some(h_old));
    assert_eq!(scheduler.ttft_interleave, 0);

    let plan = scheduler.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Audio);
    assert_eq!(plan.token_capacity, 512);
    assert_eq!(plan.lanes.len(), 1);
    assert_eq!(plan.lanes[0].request, h_aud);

    let f_aud = Fence(fence);
    scheduler.commit(&plan, f_aud).unwrap();
    assert_eq!(scheduler.ttft_interleave, 2);
    assert!(scheduler.ttft_owe_oldest);
}
