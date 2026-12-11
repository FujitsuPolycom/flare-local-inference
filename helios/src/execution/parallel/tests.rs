/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::io::Write;
use std::time::Duration;

use super::*;
use crate::execution::{CompletionRecord, Dtype};

#[test]
fn logical_layout_excludes_process_addresses_and_detects_contract_changes() {
    let manifest = super::super::tests::manifest();
    let expected = layout(&manifest);
    let mut peer = manifest.clone();
    peer.abi_version = 5;
    peer.context += 10;
    peer.device += 1;
    for buffer in &mut peer.buffers {
        buffer.address += 0x10000;
    }
    peer.graphs[0].handle += 0x10000;
    assert_eq!(expected, layout(&peer));
    peer.buffers[3].dtype = Dtype::Float32;
    assert_ne!(expected, layout(&peer));
    peer = manifest.clone();
    peer.graphs[0].token_capacity += 1;
    assert_ne!(expected, layout(&peer));
    peer = manifest.clone();
    peer.graphs[0].prefill_capacity = 64;
    assert_ne!(expected, layout(&peer));
    peer = manifest;
    peer.graphs[0].input_bindings[2].host_offset += 8;
    assert_ne!(expected, layout(&peer));
}

#[test]
fn rank_layout_includes_resolved_completion_capacity() {
    let manifest = crate::execution::tests::manifest();
    let mut peer = manifest.clone();
    peer.completion_token_capacity = 33;
    assert_ne!(layout(&manifest), layout(&peer));
}

#[test]
fn rank_layout_requires_equal_cache_capacities_and_snapshot_exclusions() {
    let mut manifest = super::super::tests::manifest();
    let mut cache = flare_selene::testing::geometry(64, &[("kv", 4096)], 65536);
    cache.snapshot_pages = vec![100..120, 115..135];
    manifest.cache = Some(cache);
    let expected = layout(&manifest);
    let mut peer = manifest.clone();
    let cache = peer.cache.as_mut().unwrap();
    cache.row.address += 0x10000;
    cache.planes[0].address += 0x20000;
    assert_eq!(expected, layout(&peer));
    peer.cache.as_mut().unwrap().snapshot_pages[0].start += 1;
    assert_ne!(expected, layout(&peer));
    peer = manifest.clone();
    peer.cache.as_mut().unwrap().page_capacity -= 1;
    assert_ne!(expected, layout(&peer));
    peer = manifest.clone();
    peer.cache.as_mut().unwrap().row_capacity -= 1;
    assert_ne!(expected, layout(&peer));
    peer = manifest;
    peer.cache = None;
    assert_ne!(expected, layout(&peer));
}

#[test]
fn fragmented_completion_remains_pending_until_all_bytes_arrive() {
    let (mut sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
    let mut channel = Channel::new(receiver).unwrap();
    channel.nonblocking(true).unwrap();
    sender.write_all(&[COMPLETE, 3]).unwrap();
    assert!(channel.poll().unwrap().is_none());
    sender.write_all(&[0, 0, 0, 10]).unwrap();
    assert!(channel.poll().unwrap().is_none());
    sender.write_all(&[11, 12]).unwrap();
    assert_eq!(channel.poll().unwrap(), Some((COMPLETE, vec![10, 11, 12])));
    drop(sender);
    assert!(
        channel
            .poll()
            .unwrap_err()
            .to_string()
            .contains("disconnected")
    );
}

#[test]
fn packet_bounds_and_peer_errors_are_reported() {
    let (mut sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
    let mut channel = Channel::new(receiver).unwrap();
    sender.write_all(&[COMPLETE, 255, 255, 255, 255]).unwrap();
    assert!(
        channel
            .poll()
            .unwrap_err()
            .to_string()
            .contains("oversized")
    );
    let (sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
    let mut sender = Channel::new(sender).unwrap();
    let mut receiver = Channel::new(receiver).unwrap();
    sender.send(FAILED, b"rank fence differs").unwrap();
    assert!(
        receiver
            .receive(READY)
            .unwrap_err()
            .to_string()
            .contains("rank fence differs")
    );
}

#[cfg(unix)]
fn assert_blocking(channel: &Channel) {
    use std::os::fd::AsRawFd;
    let fd = match &channel.stream {
        RankStream::Unix(stream) => stream.as_raw_fd(),
        RankStream::Tcp(stream) => stream.as_raw_fd(),
    };
    // SAFETY: F_GETFL reads flags from the live socket without retaining its descriptor.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    assert!(flags >= 0);
    assert_eq!(flags & libc::O_NONBLOCK, 0);
}

#[test]
fn receive_preserves_control_tags_on_both_transports() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server, _) = listener.accept().unwrap();
    for (sender, receiver) in [crate::execution::rank_stream::test_pair().unwrap(),
                               (client.into(), server.into())] {
        let mut sender = Channel::new(sender).unwrap();
        let mut receiver = Channel::new(receiver).unwrap();
        for tag in [READY, COMMIT, PREPARE, DRAIN] {
            sender.send(tag, &[tag]).unwrap();
            assert_eq!(receiver.receive(tag).unwrap(), vec![tag]);
            #[cfg(unix)]
            assert_blocking(&receiver);
        }
    }
}

#[test]
fn nonblocking_poll_preserves_fragment_for_receive_and_idle_wait() {
    let (mut sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
    let mut receiver = Channel::new(receiver).unwrap();
    sender.write_all(&[PREPARE, 3, 0]).unwrap();
    receiver.nonblocking(true).unwrap();
    assert!(receiver.poll().unwrap().is_none());
    receiver.nonblocking(false).unwrap();
    #[cfg(unix)]
    assert_blocking(&receiver);
    let writer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(10));
        sender.write_all(&[0, 0, 10, 11, 12]).unwrap();
        let mut sender = Channel::new(sender).unwrap();
        sender.send(DRAIN, &[]).unwrap();
    });
    assert_eq!(receiver.receive(PREPARE).unwrap(), vec![10, 11, 12]);
    assert_eq!(receiver.wait(true).unwrap(), (DRAIN, vec![]));
    #[cfg(unix)]
    assert_blocking(&receiver);
    writer.join().unwrap();
}

#[test]
fn receive_reports_wrong_tags_peer_errors_and_disconnects() {
    for tag in [COMMIT, FAILED] {
        let (sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
        let mut sender = Channel::new(sender).unwrap();
        let mut receiver = Channel::new(receiver).unwrap();
        sender.send(tag, b"rank failed").unwrap();
        let error = receiver.receive(READY).unwrap_err().to_string();
        assert!(error.contains(if tag == FAILED { "rank failed" } else { "received 4" }), "{error}");
        #[cfg(unix)]
        assert_blocking(&receiver);
    }
    let (sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
    let mut receiver = Channel::new(receiver).unwrap();
    drop(sender);
    assert!(receiver.receive(READY).unwrap_err().to_string().contains("disconnected"));
    #[cfg(unix)]
    assert_blocking(&receiver);
}

#[test]
fn upload_decoder_rejects_unbounded_or_truncated_fragments() {
    let manifest = super::super::tests::manifest();
    let mut bytes = Vec::new();
    number(&mut bytes, usize::MAX);
    let mut remaining = manifest.input_frame_bytes;
    assert!(uploads(&manifest, &mut Reader(&bytes), &mut remaining).is_err());
    bytes.clear();
    for number_value in [1, 3, 8, 8] {
        number(&mut bytes, number_value);
    }
    bytes.extend_from_slice(&7_i64.to_le_bytes());
    let mut remaining = manifest.input_frame_bytes;
    let decoded = uploads(&manifest, &mut Reader(&bytes), &mut remaining).unwrap();
    assert_eq!(decoded[0].buffer, "tokens");
    assert_eq!(decoded[0].offset, 8);
    assert_eq!(decoded[0].bytes, 7_i64.to_le_bytes());
    let mut remaining = manifest.input_frame_bytes;
    assert!(uploads(&manifest, &mut Reader(&bytes[..bytes.len() - 1]), &mut remaining).is_err());
}

#[test]
fn prepare_packets_preserve_large_and_partial_uploads_on_both_transports() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server, _) = listener.accept().unwrap();
    let mut bytes = vec![0x5a; 80 * 1024 * 1024];
    bytes[..8].copy_from_slice(&1u64.to_le_bytes());
    let end = bytes.len();
    bytes[end - 8..].copy_from_slice(&2u64.to_le_bytes());
    let mut manifest = super::super::tests::manifest();
    let buffer = &mut manifest.buffers[3];
    buffer.nbytes = bytes.len() + 16;
    buffer.shape = vec![buffer.nbytes / 8];
    manifest.graphs[0].input_bindings[2].nbytes = buffer.nbytes;
    manifest.input_frame_bytes = 16 + buffer.nbytes;
    manifest.validate().unwrap();
    assert_eq!(u64::from_le_bytes(layout(&manifest)[..8].try_into().unwrap()), 10);
    for (sender, receiver) in [crate::execution::rank_stream::test_pair().unwrap(),
                               (client.into(), server.into())] {
        let mut sender = Channel::new(sender).unwrap();
        let mut receiver = Channel::new(receiver).unwrap();
        for parts in [1, 2] {
            std::thread::scope(|scope| {
                let writer = scope.spawn(|| {
                    let uploads: Vec<_> = bytes.chunks(bytes.len() / parts).enumerate()
                        .map(|(index, bytes)| Upload {
                            buffer: "tokens", offset: 8 + index * 80 * 1024 * 1024 / parts, bytes,
                        }).collect();
                    let mut packets = 0;
                    wire::prepare(&manifest, Fence(7), 0, true, &uploads, |tag, data| {
                        assert!(data.len() <= 64 * 1024 * 1024);
                        assert_eq!(tag, if packets == 0 { PREPARE_MORE } else { PREPARE });
                        packets += 1;
                        sender.send(tag, data)
                    }).unwrap();
                    assert_eq!(packets, 2);
                    sender.send(DRAIN, &[]).unwrap();
                });
                let (tag, packet) = receiver.wait(false).unwrap();
                let (fence, graph, grammar, owned) =
                    receive_prepare(&mut receiver, &manifest, tag, packet).unwrap();
                assert_eq!((fence, graph, grammar), (Fence(7), 0, true));
                assert_eq!(owned.len(), 1);
                let mut offset = 8;
                for upload in &owned {
                    assert_eq!(upload.buffer, "tokens");
                    assert_eq!(upload.offset, offset);
                    assert_eq!(upload.bytes.len() % 8, 0);
                    assert_eq!(upload.bytes, bytes[offset - 8..offset - 8 + upload.bytes.len()]);
                    offset += upload.bytes.len();
                }
                assert_eq!(offset, bytes.len() + 8);
                let borrowed: Vec<_> = owned.iter().map(|upload| Upload {
                    buffer: &upload.buffer, offset: upload.offset, bytes: &upload.bytes,
                }).collect();
                super::super::transport::validate_uploads(&manifest, graph, &borrowed, &mut Vec::new()).unwrap();
                assert!(receiver.receive(DRAIN).unwrap().is_empty());
                writer.join().unwrap();
            });
        }
    }
}

#[test]
fn small_prepare_preserves_one_packet_and_upload_extents() {
    let manifest = super::super::tests::manifest();
    let bytes = 7_i64.to_le_bytes();
    let input = [Upload { buffer: "tokens", offset: 8, bytes: &bytes }];
    let (sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
    let mut sender = Channel::new(sender).unwrap();
    let mut receiver = Channel::new(receiver).unwrap();
    wire::prepare(&manifest, Fence(3), 0, false, &input, |tag, data| {
        assert_eq!(tag, PREPARE);
        sender.send(tag, data)
    }).unwrap();
    let (tag, packet) = receiver.wait(false).unwrap();
    let (fence, graph, grammar, owned) = receive_prepare(&mut receiver, &manifest, tag, packet).unwrap();
    assert_eq!((fence, graph, grammar), (Fence(3), 0, false));
    assert_eq!(owned.len(), 1);
    assert_eq!(owned[0].offset, 8);
    assert_eq!(owned[0].bytes, bytes);
}

#[test]
fn prepare_continuations_reject_identity_changes_wrong_tags_and_frame_overflow() {
    let manifest = super::super::tests::manifest();
    let packet = |fence, graph, grammar, size: usize| {
        let mut bytes = Vec::new();
        for value in [fence, graph, grammar, 1, 3, 0, size] {
            number(&mut bytes, value);
        }
        bytes.resize(bytes.len() + size, 0);
        bytes
    };
    for (tag, next, expected) in [
        (PREPARE, packet(8, 0, 0, 8), "identity differs"),
        (PREPARE, packet(7, 1, 0, 8), "identity differs"),
        (PREPARE, packet(7, 0, 1, 8), "identity differs"),
        (PREPARE, packet(7, 0, 2, 8), "invalid grammar"),
        (COMMIT, vec![], "expected rank prepare"),
        (PREPARE, packet(7, 0, 0, 32), "input-frame extent"),
    ] {
        let (sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
        let mut sender = Channel::new(sender).unwrap();
        let mut receiver = Channel::new(receiver).unwrap();
        sender.send(tag, &next).unwrap();
        let error = receive_prepare(&mut receiver, &manifest, PREPARE_MORE, packet(7, 0, 0, 24))
            .err().unwrap().to_string();
        assert!(error.contains(expected), "{error}");
    }
    let (sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
    let mut receiver = Channel::new(receiver).unwrap();
    drop(sender);
    let error = receive_prepare(&mut receiver, &manifest, PREPARE_MORE, packet(7, 0, 0, 8))
        .err().unwrap().to_string();
    assert!(error.contains("disconnected"), "{error}");
    let mut empty = Vec::new();
    for value in [7, 0, 0, 0] { number(&mut empty, value); }
    let error = receive_prepare(&mut receiver, &manifest, PREPARE_MORE, empty).err().unwrap().to_string();
    assert!(error.contains("empty rank prepare"), "{error}");
}

fn completed(status: i64) -> FrameCompletion {
    let record = CompletionRecord {
        generation: 7,
        submission_sequence: 3,
        consumed_tokens: 65,
        generated_tokens: 0,
        token_id: -1,
        status,
        error_code: 0,
        reserved: 0,
        vector: Some(super::super::TokenVector { tokens: vec![-1; 16], ..Default::default() }),
    };
    FrameCompletion {
        logprobs: None,
        prompt_logprobs: None,
        proposal_confidence: None,
        speculative_survival: None,
        outputs: Vec::new(),
        fence: Fence(3),
        graph_index: 2,
        timing: Default::default(),
        records: vec![record.clone(); 4].into(),
    }
}

#[test]
fn peers_agree_on_request_consumption_without_sampling() {
    let mut root = completed(2);
    root.records[0].generated_tokens = 2;
    root.records[0].token_id = 19;
    let mut peer = completed(1);
    agree(&root, &peer).unwrap();
    peer.records[0].consumed_tokens -= 1;
    let error = agree(&root, &peer).unwrap_err().to_string();
    assert!(error.contains("graph 2, fence 3, lane 0"), "{error}");
    assert!(error.contains("consumed_tokens: 65"), "{error}");
    assert!(error.contains("consumed_tokens: 64"), "{error}");
    peer = completed(1);
    peer.records[0].generation += 1;
    assert!(agree(&root, &peer).is_err());
    peer = completed(3);
    assert!(agree(&root, &peer).is_err());
    root = completed(3);
    agree(&root, &peer).unwrap();
}

#[test]
fn completion_wire_preserves_the_execution_abi() {
    let mut root = completed(1);
    root.timing.gpu_ns[0] = Some(1250);
    root.timing.wall_ns = 2345;
    root.timing.queued = true;
    root.timing.readiness = Some(super::super::ReadinessIntervals::decode(
        &[100u64, 110, 111, 200, 210, 215].into_iter().flat_map(u64::to_ne_bytes).collect::<Vec<_>>()
    ).unwrap());
    let bytes = completion(&root);
    let mut reader = Reader(&bytes);
    assert_eq!(reader.number().unwrap(), 3);
    assert_eq!(reader.number().unwrap(), 2);
    assert_eq!(timing(&mut reader).unwrap(), root.timing);
    assert_eq!(proposal_confidence(&mut reader, 4, 16).unwrap(), root.proposal_confidence);
    assert_eq!(speculative_survival(&mut reader, 4, 16).unwrap(), root.speculative_survival);
    let records = super::super::transport::decode_records(reader.0, Fence(3), 4, 32).unwrap();
    for (expected, actual) in root.records.iter().zip(records.iter()) {
        assert_eq!(expected.fields(), actual.fields());
    }
}

#[test]
fn speculative_survival_is_optional_and_validated_per_rank_without_numeric_consensus() {
    let mut root = completed(1);
    for record in root.records.iter_mut() {
        record.vector = Some(crate::execution::TokenVector {
            emitted_count: 1, offered_drafts: 3, accepted_drafts: 0, verification_width: 4,
            tokens: vec![-1; 16],
            ..Default::default()
        });
    }
    let mut values = vec![vec![-1.; 15]; 4];
    values[..4].fill(vec![0.75, 0.5, 0.25, -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.]);
    root.speculative_survival = Some(values.clone());
    let mut peer = completed(1);
    peer.records = root.records.clone();
    assert!(agree(&root, &peer).is_err());
    peer.speculative_survival = Some(values.clone());
    peer.speculative_survival.as_mut().unwrap()[1][1] = 0.6;
    agree(&root, &peer).unwrap();
    assert_eq!(root.speculative_survival, Some(values.clone()));
    for (slot, depth, invalid) in [(0, 0, f32::NAN), (0, 0, 1.1), (0, 0, -0.1),
        (0, 1, 0.8), (0, 1, -1.), (0, 2, -1.), (0, 3, 0.1)] {
        peer.speculative_survival = Some(values.clone());
        peer.speculative_survival.as_mut().unwrap()[slot][depth] = invalid;
        assert!(agree(&root, &peer).is_err(), "slot {slot}, depth {depth}, value {invalid}");
    }
    let bytes = completion(&root);
    let mut reader = Reader(&bytes);
    reader.number().unwrap();
    reader.number().unwrap();
    timing(&mut reader).unwrap();
    proposal_confidence(&mut reader, 4, 16).unwrap();
    let offset = bytes.len() - reader.0.len();
    assert_eq!(speculative_survival(&mut reader, 4, 16).unwrap(), Some(values.clone()));
    for length in [0, 1, 7, 8, 9, 8 + 4 * 15 * 4 - 1] {
        assert!(speculative_survival(&mut Reader(&bytes[offset..offset + length]), 4, 16).is_err());
    }
}

#[test]
fn rank_timing_rejects_truncation_and_preserves_zero_duration() {
    for gpu in [None, Some(0), Some(731)] {
        let mut root = completed(1);
        root.timing.gpu_ns[0] = gpu;
        root.timing.wall_ns = 1234;
        let bytes = completion(&root);
        for length in 0..40 {
            assert!(timing(&mut Reader(&bytes[16..16 + length])).is_err());
        }
        assert_eq!(timing(&mut Reader(&bytes[16..])).unwrap(), root.timing);
    }
    let mut invalid = vec![];
    for value in [2, 0, 1234, 0] {
        number(&mut invalid, value);
    }
    assert!(timing(&mut Reader(&invalid)).is_err());
}

#[test]
fn rank_completion_requires_every_record() {
    let root = completed(1);
    let mut peer = completed(1);
    peer.records = vec![peer.records[0].clone(); 3].into();
    assert!(agree(&root, &peer).is_err());
}

#[test]
fn proposal_confidence_survives_rank_transport_without_numeric_consensus() {
    let mut root = completed(1);
    root.proposal_confidence = Some(vec![vec![0.5; 15]; 4]);
    let mut peer = completed(1);
    assert!(agree(&root, &peer).is_err());
    peer.proposal_confidence = root.proposal_confidence.clone();
    agree(&root, &peer).unwrap();
    peer.proposal_confidence.as_mut().unwrap()[3][2] = 0.6;
    agree(&root, &peer).unwrap();
    let bytes = completion(&root);
    let mut reader = Reader(&bytes);
    reader.number().unwrap();
    reader.number().unwrap();
    timing(&mut reader).unwrap();
    assert_eq!(proposal_confidence(&mut reader, 4, 16).unwrap(), root.proposal_confidence);
    assert_eq!(speculative_survival(&mut reader, 4, 16).unwrap(), root.speculative_survival);
    assert_eq!(reader.0.len(), 4 * 32 * 8);
}

#[test]
fn proposal_confidence_validates_each_rank_without_changing_root_values() {
    let mut root = completed(1);
    let mut peer = completed(1);
    root.proposal_confidence = Some(vec![vec![0.0; 15]; 4]);
    peer.proposal_confidence = root.proposal_confidence.clone();
    root.proposal_confidence.as_mut().unwrap()[1][2] = f32::from_bits(0x3f79148d);
    peer.proposal_confidence.as_mut().unwrap()[1][2] = f32::from_bits(0x3f79149e);
    agree(&root, &peer).unwrap();
    peer.proposal_confidence.as_mut().unwrap()[1][2] = 0.973;
    let authoritative = root.proposal_confidence.clone();
    agree(&root, &peer).unwrap();
    assert_eq!(root.proposal_confidence, authoritative);
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.000001, 1.000001] {
        root.proposal_confidence = authoritative.clone();
        peer.proposal_confidence = authoritative.clone();
        root.proposal_confidence.as_mut().unwrap()[1][2] = invalid;
        assert!(agree(&root, &peer).is_err());
        root.proposal_confidence = authoritative.clone();
        peer.proposal_confidence.as_mut().unwrap()[1][2] = invalid;
        assert!(agree(&root, &peer).is_err());
    }
}

#[test]
fn rank_zero_confidence_is_authoritative_without_relaxing_request_agreement() {
    let mut root = completed(1);
    let mut peer = completed(1);
    root.proposal_confidence = Some(vec![vec![0.5; 15]; 4]);
    peer.proposal_confidence = root.proposal_confidence.clone();
    root.proposal_confidence.as_mut().unwrap()[2][2] = 0.51028365;
    peer.proposal_confidence.as_mut().unwrap()[2][2] = 0.5102996;
    let authoritative = root.proposal_confidence.clone();
    agree(&root, &peer).unwrap();
    assert_eq!(root.proposal_confidence, authoritative);
    peer.records[0].consumed_tokens += 1;
    assert!(agree(&root, &peer).is_err());
}

#[test]
fn speculative_process_schema_rejects_a_different_proposal_depth() {
    let mut root = crate::execution::tests::manifest();
    let graph = &mut root.graphs[0];
    graph.kind = crate::execution::GraphKind::Speculative;
    graph.token_capacity = 6;
    graph.packed_token_capacity = 8;
    graph.draft_tokens = 1;
    let mut peer = root.clone();
    assert_eq!(layout(&root), layout(&peer));
    peer.graphs[0].draft_tokens = 3;
    assert_ne!(layout(&root), layout(&peer), "different proposal contracts must fail before any rank launch");
}

#[test]
fn logprob_uploads_budget_count_and_prefix_wire_bytes_separately() {
    let manifest = super::super::tests::with_logprobs(crate::execution::MAX_LOGPROB_TOKEN_IDS);
    let measure = |uploads: &[Upload<'_>]| {
        let mut size = 0;
        wire::prepare(&manifest, Fence(1), 0, false, uploads, |_, bytes| {
            size += bytes.len();
            Ok(())
        })
        .unwrap();
        size
    };
    let empty = measure(&[]);
    let counts = [0u8; 16];
    assert_eq!(
        measure(&[Upload {
            buffer: "logprob_token_id_counts",
            offset: 0,
            bytes: &counts
        }]) - empty,
        16 + 24
    );
    for count in [1, 20, 21, 127, 128] {
        let ids: Vec<_> = (0..count as i32).flat_map(i32::to_ne_bytes).collect();
        let additional = measure(&[
            Upload {
                buffer: "logprob_token_id_counts",
                offset: 0,
                bytes: &counts,
            },
            Upload {
                buffer: "logprob_token_ids",
                offset: 0,
                bytes: &ids,
            },
        ]) - empty;
        assert_eq!(additional, 16 + 24 + 4 * count + 24);
        eprintln!(
            "C=4 N={count}: H2D={} remote_peer={additional}",
            16 + 4 * count
        );
    }
}

#[test]
fn two_frame_window_retains_preparing_and_unconsumed_completions() {
    let mut manifest = crate::execution::tests::manifest();
    manifest.graphs[0].kind = crate::execution::GraphKind::Decode;
    let frame = |sequence| Pending {
        fence: Fence(sequence), graph: 0, grammar: false, uploads: Vec::new(),
        dispatched: Instant::now(), committed: false, queued: sequence > 1,
        ready: vec![false; 3], completions: (0..4).map(|_| None).collect(),
    };
    let mut pending = VecDeque::new();
    assert!(window_available(&pending, false, &manifest));
    pending.push_back(frame(1));
    assert!(!window_available(&pending, false, &manifest));
    for rank in 0..3 { ready_frame(&mut pending, rank, Fence(1), 0).unwrap(); }
    assert!(pending[0].ready.iter().all(|ready| *ready));
    pending[0].committed = true;
    assert!(window_available(&pending, false, &manifest));
    assert!(!window_available(&pending, true, &manifest));
    pending.push_back(frame(2));
    for rank in 0..3 { ready_frame(&mut pending, rank, Fence(2), 0).unwrap(); }
    pending[1].committed = true;
    assert!(!window_available(&pending, false, &manifest));
    for rank in 0..3 {
        assert!(completion_frame(&mut pending, rank, Fence(2), 0).is_err());
        let mut value = completed(1);
        value.graph_index = 0;
        value.fence = Fence(1);
        for record in value.records.iter_mut() { record.submission_sequence = 1; }
        completion_frame(&mut pending, rank, Fence(1), 0).unwrap().completions[rank + 1] = Some(value);
    }
    pending[0].completions[0] = Some(completed(1));
    assert!(!window_available(&pending, false, &manifest));
    pending.pop_front();
    assert!(window_available(&pending, false, &manifest));
    assert!(ready_frame(&mut pending, 0, Fence(2), 0).is_err());
    assert!(ready_frame(&mut pending, 0, Fence(3), 0).is_err());
    assert!(completion_frame(&mut pending, 0, Fence(1), 0).is_err());
    assert!(completion_frame(&mut pending, 0, Fence(2), 1).is_err());
    completion_frame(&mut pending, 0, Fence(2), 0).unwrap();
}

#[test]
fn rank_commit_identity_rejects_truncation_and_trailing_bytes() {
    let bytes = identity(Fence(7), 3);
    assert_eq!(read_identity(&bytes).unwrap(), (Fence(7), 3));
    assert!(read_identity(&bytes[..bytes.len() - 1]).is_err());
    let mut trailing = bytes;
    trailing.push(0);
    assert!(read_identity(&trailing).is_err());
}

#[test]
fn startup_tuning_rank_agreement_includes_producers_bindings_and_buffer_schemas() {
    let value = super::super::tests::tuning_manifest();
    let expected = layout(&value);
    let mut moved = value.clone();
    moved.tuning_graphs[0].handle += 32;
    assert_eq!(layout(&moved), expected);
    for mutation in 0..5 {
        let mut peer = value.clone();
        match mutation {
            0 => peer.tuning_graphs[0].name.push('x'),
            1 => peer.tuning_graphs[0].outputs[0].push('x'),
            2 => peer.tuning_graphs[0].status_buffer.push('x'),
            3 => peer.graphs[0].tuned_bindings[0].tuning_graph.push('x'),
            _ => peer.buffers.last_mut().unwrap().dtype = super::super::Dtype::Float32,
        }
        assert_ne!(layout(&peer), expected, "mutation {mutation}");
    }
}

#[test]
fn socket_completion_capacity_is_checked_before_rank_startup() {
    let mut manifest = crate::execution::tests::manifest();
    manifest.max_active = 64;
    manifest.completion_token_capacity = 65;
    validate_completion_packet(&manifest).unwrap();
    manifest.completion_token_capacity = 131072;
    assert!(validate_completion_packet(&manifest).unwrap_err().to_string().contains("packet capacity"));
    manifest.completion_token_capacity = 65536;
    validate_completion_packet(&manifest).unwrap();
    manifest.graphs[0].confidence_width = 1;
    manifest.buffers.push(crate::execution::BufferDescriptor {
        name: "completion_speculative_survival".into(), address: 1, nbytes: 1,
        dtype: crate::execution::Dtype::Float32, shape: vec![2, 64, 65535], strides: vec![64 * 65535, 65535, 1],
    });
    assert!(validate_completion_packet(&manifest).is_err());
}

#[test]
fn socket_parallel_execution_rejects_persistent_workers() {
    let mut manifest = crate::execution::tests::manifest();
    manifest.persistent_workers.push(crate::execution::PersistentWorkerDescriptor {
        worker_sm_count: 8,
        graph: "worker_loop".into(),
        handle: 0x99000,
        stop_flag_allocation: "worker_ctrl".into(),
        stop_flag_offset: 0,
        stop_flag_address: 0x2000_0000_0000,
        metrics_allocation: None,
        metrics_offset: 0,
        metrics_address: 0,
        metrics_count: 0,
        control: None,
    });
    let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
    let root_err = unsafe { TensorParallelExecutor::new(manifest.clone(), vec![root_stream]) }
        .err()
        .expect("TensorParallelExecutor::new must reject persistent workers");
    assert!(
        root_err.to_string().contains("single-rank"),
        "unexpected error: {root_err}"
    );
    let shutdown = unsafe { serve_rank(manifest, peer_stream, 1, 2) };
    assert!(shutdown.drained);
    let peer_err = shutdown
        .error
        .expect("serve_rank must reject persistent workers");
    assert!(
        peer_err.to_string().contains("single-rank"),
        "unexpected error: {peer_err}"
    );
}

#[test]
fn socket_parallel_execution_rejects_peer_output_readbacks() {
    let mut manifest = crate::execution::tests::manifest();
    manifest.buffers.push(crate::execution::BufferDescriptor {
        name: "rgb_out".into(),
        address: 0x10_0000,
        nbytes: 64 * 64 * 3,
        dtype: crate::execution::Dtype::Uint8,
        shape: vec![1, 64, 64, 3],
        strides: vec![64 * 64 * 3, 64 * 3, 3, 1],
    });
    manifest.graphs[0].output_bindings.push(crate::execution::OutputReadback {
        buffer_name: "rgb_out".into(),
        rank_zero_only: false,
    });
    let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
    let root_err = unsafe { TensorParallelExecutor::new(manifest.clone(), vec![root_stream]) }
        .err()
        .expect("TensorParallelExecutor::new must reject peer output readbacks");
    assert!(
        root_err.to_string().contains("rank_zero_only"),
        "unexpected error: {root_err}"
    );
    let shutdown = unsafe { serve_rank(manifest, peer_stream, 1, 2) };
    assert!(shutdown.drained);
    let peer_err = shutdown
        .error
        .expect("serve_rank must reject peer output readbacks");
    assert!(
        peer_err.to_string().contains("rank_zero_only"),
        "unexpected error: {peer_err}"
    );
}

#[test]
fn receive_prepare_coalesces_split_uploads_across_64mib_packet_boundaries() {
    let mut manifest = super::super::tests::with_logprobs(crate::execution::MAX_LOGPROB_TOKEN_IDS);
    let large_len = (64 << 20) + 4096;
    let host_offset = manifest.input_frame_bytes;
    manifest.buffers.push(crate::execution::BufferDescriptor {
        name: "engram_hashes".into(),
        address: 0x1_0000_0000,
        nbytes: large_len,
        dtype: Dtype::Int64,
        shape: vec![large_len / 8],
        strides: vec![1],
    });
    manifest.graphs[0].input_bindings.push(crate::execution::InputBinding {
        buffer_name: "engram_hashes".into(),
        host_offset,
        nbytes: large_len,
    });
    manifest.input_frame_bytes = host_offset + large_len;
    manifest.validate().unwrap();

    // Build a >64 MiB hash upload, followed by logprob gates/counts/ids (including two adjacent
    // full/partial rows of logprob_token_ids) so every boundary is exercised.
    let mut hashes = vec![0u8; large_len];
    for (i, chunk) in hashes.chunks_exact_mut(8).enumerate() {
        chunk.copy_from_slice(&(i as i64).to_le_bytes());
    }
    let requested: Vec<u8> = [1i32, 1, 0, 0]
        .into_iter()
        .flat_map(i32::to_ne_bytes)
        .collect();
    let counts: Vec<u8> = [crate::execution::MAX_LOGPROB_TOKEN_IDS as i32, 3, 0, 0]
        .into_iter()
        .flat_map(i32::to_ne_bytes)
        .collect();
    let slot0_ids: Vec<u8> = (0..crate::execution::MAX_LOGPROB_TOKEN_IDS as i32)
        .flat_map(i32::to_ne_bytes)
        .collect();
    let slot1_ids: Vec<u8> = [10i32, 20, 30]
        .into_iter()
        .flat_map(i32::to_ne_bytes)
        .collect();
    let uploads = [
        Upload { buffer: "engram_hashes", offset: 0, bytes: &hashes },
        Upload { buffer: "logprob_requested", offset: 0, bytes: &requested },
        Upload { buffer: "logprob_token_id_counts", offset: 0, bytes: &counts },
        Upload { buffer: "logprob_token_ids", offset: 0, bytes: &slot0_ids },
        Upload {
            buffer: "logprob_token_ids",
            offset: crate::execution::MAX_LOGPROB_TOKEN_IDS * 4,
            bytes: &slot1_ids,
        },
    ];

    let (client, server) = crate::execution::rank_stream::test_pair().unwrap();
    let mut tx = Channel::new(client).unwrap();
    let mut rx = Channel::new(server).unwrap();
    let rx_manifest = manifest.clone();
    let receiver = std::thread::spawn(move || {
        let (tag, bytes) = rx.wait(false).unwrap();
        receive_prepare(&mut rx, &rx_manifest, tag, bytes).unwrap()
    });
    let mut packet_count = 0usize;
    wire::prepare(&manifest, Fence(1), 0, false, &uploads, |tag, packet| {
        packet_count += 1;
        tx.send(tag, packet)
    })
    .unwrap();
    assert!(
        packet_count >= 2,
        "test must split uploads across multiple prepare packets"
    );

    let (fence, graph, grammar, received) = receiver.join().unwrap();
    assert_eq!((fence, graph, grammar), (Fence(1), 0, false));
    let received_hashes: Vec<_> = received
        .iter()
        .filter(|u| u.buffer == "engram_hashes")
        .collect();
    assert_eq!(
        received_hashes.len(),
        1,
        "split >64 MiB upload must coalesce into one contiguous entry"
    );
    assert_eq!(received_hashes[0].offset, 0);
    assert_eq!(received_hashes[0].bytes.len(), large_len);
    assert_eq!(received_hashes[0].bytes, hashes);

    let borrowed: Vec<_> = received
        .iter()
        .map(|u| Upload {
            buffer: &u.buffer,
            offset: u.offset,
            bytes: &u.bytes,
        })
        .collect();
    let mut storage = Vec::new();
    let resolved =
        crate::execution::transport::validate_uploads(&manifest, 0, &borrowed, &mut storage)
            .unwrap();
    assert_eq!(resolved.logprobs, 0b11);
    assert_eq!(
        resolved.logprob_token_ids[0].len(),
        crate::execution::MAX_LOGPROB_TOKEN_IDS
    );
    assert_eq!(resolved.logprob_token_ids[1], vec![10, 20, 30]);
}

#[test]
fn speculative_agreement_applies_to_speculative_and_speculative_mixed_graphs() {
    let mut manifest = crate::execution::tests::manifest();
    manifest.graphs[0].kind = crate::execution::GraphKind::Decode;
    manifest.graphs[0].token_capacity = 1;
    assert!(!uses_speculative_agreement(&manifest.graphs[0]));

    manifest.graphs[0].kind = crate::execution::GraphKind::Mixed;
    manifest.graphs[0].token_capacity = 1;
    assert!(!uses_speculative_agreement(&manifest.graphs[0]));

    manifest.graphs[0].kind = crate::execution::GraphKind::Mixed;
    manifest.graphs[0].token_capacity = 4;
    assert!(uses_speculative_agreement(&manifest.graphs[0]));

    manifest.graphs[0].kind = crate::execution::GraphKind::Speculative;
    manifest.graphs[0].token_capacity = 1;
    assert!(uses_speculative_agreement(&manifest.graphs[0]));
}

mod coordinator_tests {
    use super::*;
    use crate::execution::watchdog::WedgeReason;
    use std::sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    };

    #[derive(Default)]
    struct FakeTrace {
        submitted: Mutex<Vec<Fence>>,
        migrated: Mutex<Vec<Vec<(crate::cache::PageId, crate::cache::PageId)>>>,
        closed: AtomicBool,
        abandoned: Mutex<Option<String>>,
    }

    type SubmitHook = Box<dyn FnMut(Fence, usize) -> Result<()> + Send>;
    type CompleteHook = Box<dyn FnMut(Fence, usize) -> Result<FrameCompletion> + Send>;
    type ParkHook = Box<dyn FnMut() + Send>;
    type CloseHook = Box<dyn FnMut() -> Shutdown + Send>;
    type MigrateHook =
        Box<dyn FnMut(&[(crate::cache::PageId, crate::cache::PageId)]) -> Result<()> + Send>;
    type RolloverHook = Box<dyn FnMut() -> Result<()> + Send>;

    struct FakeParallelEngine {
        manifest: ExecutionManifest,
        next_fence: u64,
        in_flight: VecDeque<(Fence, usize)>,
        release_fence: Arc<AtomicU64>,
        trace: Arc<FakeTrace>,
        on_submit: Option<SubmitHook>,
        on_complete: Option<CompleteHook>,
        on_close: Option<CloseHook>,
        on_migrate: Option<MigrateHook>,
        needs_rollover: Arc<AtomicBool>,
        on_pause: Option<RolloverHook>,
        on_reset: Option<RolloverHook>,
        closed: bool,
    }

    impl FakeParallelEngine {
        fn new(manifest: ExecutionManifest, release_fence: Arc<AtomicU64>) -> (Self, Arc<FakeTrace>) {
            let trace = Arc::new(FakeTrace::default());
            (
                Self {
                    manifest,
                    next_fence: 1,
                    in_flight: VecDeque::new(),
                    release_fence,
                    trace: Arc::clone(&trace),
                    on_submit: None,
                    on_complete: None,
                    on_close: None,
                    on_migrate: None,
                    needs_rollover: Arc::new(AtomicBool::new(false)),
                    on_pause: None,
                    on_reset: None,
                    closed: false,
                },
                trace,
            )
        }
    }

    fn ok_completion(manifest: &ExecutionManifest, fence: Fence, graph: usize) -> FrameCompletion {
        let empty_vector = (manifest.completion_token_capacity > 0).then(|| {
            crate::execution::TokenVector {
                tokens: vec![-1; manifest.completion_token_capacity],
                ..Default::default()
            }
        });
        let mut records: Vec<CompletionRecord> = (0..manifest.request_capacity())
            .map(|_| CompletionRecord {
                vector: empty_vector.clone(),
                ..Default::default()
            })
            .collect();
        let active_vector = (manifest.completion_token_capacity > 0).then(|| {
            let mut tokens = vec![-1; manifest.completion_token_capacity];
            tokens[0] = 42;
            crate::execution::TokenVector {
                emitted_count: 1,
                tokens,
                ..Default::default()
            }
        });
        records[0] = CompletionRecord {
            generation: 1,
            submission_sequence: fence.0 as i64,
            consumed_tokens: 16 + fence.0 as i64,
            generated_tokens: fence.0 as i64,
            token_id: 42,
            status: 1,
            error_code: 0,
            reserved: 0,
            vector: active_vector,
        };
        FrameCompletion {
            fence,
            graph_index: graph,
            records: records.into(),
            logprobs: None,
            prompt_logprobs: None,
            proposal_confidence: None,
            speculative_survival: None,
            outputs: Vec::new(),
            timing: Default::default(),
        }
    }

    impl ParallelRankEngine for FakeParallelEngine {
        fn manifest(&self) -> &ExecutionManifest {
            &self.manifest
        }
        fn outstanding(&self) -> usize {
            self.in_flight.len()
        }
        fn park(&self) -> bool {
            // Hooks that simulate blocking inside CUDA park live behind interior mutability
            // in tests using on_park; here park() is a no-op unless wrapped.
            false
        }
        fn can_submit(&self, grammar: bool) -> bool {
            !self.closed && (self.in_flight.len() < 2 && (!grammar || self.in_flight.is_empty()))
        }
        fn next_fence(&self) -> Result<Fence> {
            Ok(Fence(self.next_fence))
        }
        fn validate_submission(
            &mut self,
            _graph: usize,
            _uploads: &[Upload<'_>],
            grammar: bool,
        ) -> Result<Option<Fence>> {
            if !self.can_submit(grammar) {
                return Ok(None);
            }
            Ok(Some(Fence(self.next_fence)))
        }
        fn submit(
            &mut self,
            graph: usize,
            _uploads: &[Upload<'_>],
            grammar: bool,
        ) -> Result<Option<Fence>> {
            if !self.can_submit(grammar) {
                return Ok(None);
            }
            let fence = Fence(self.next_fence);
            if let Some(hook) = &mut self.on_submit {
                hook(fence, graph)?;
            }
            self.next_fence += 1;
            self.in_flight.push_back((fence, graph));
            self.trace.submitted.lock().unwrap().push(fence);
            Ok(Some(fence))
        }
        fn poll(&mut self) -> Result<Option<FrameCompletion>> {
            let Some(&(fence, graph)) = self.in_flight.front() else {
                return Ok(None);
            };
            if self.release_fence.load(Ordering::Acquire) < fence.0 {
                return Ok(None);
            }
            self.in_flight.pop_front();
            if let Some(hook) = &mut self.on_complete {
                return hook(fence, graph).map(Some);
            }
            Ok(Some(ok_completion(&self.manifest, fence, graph)))
        }
        fn close(&mut self) -> Shutdown {
            self.closed = true;
            self.trace.closed.store(true, Ordering::Release);
            if let Some(hook) = &mut self.on_close {
                return hook();
            }
            Shutdown {
                drained: true,
                error: None,
            }
        }
        fn migrate_kv_pages(
            &mut self,
            pairs: &[(crate::cache::PageId, crate::cache::PageId)],
        ) -> Result<()> {
            if let Some(hook) = &mut self.on_migrate {
                hook(pairs)?;
            }
            self.trace.migrated.lock().unwrap().push(pairs.to_vec());
            Ok(())
        }
        fn needs_collective_rollover(&self) -> bool {
            self.needs_rollover.load(Ordering::Acquire)
        }
        fn pause_collectives(&mut self) -> Result<()> {
            assert_eq!(self.in_flight.len(), 0, "pause_collectives must run while idle");
            if let Some(hook) = &mut self.on_pause {
                hook()?;
            }
            Ok(())
        }
        fn reset_collectives(&mut self) -> Result<()> {
            assert_eq!(self.in_flight.len(), 0, "reset_collectives must run while idle");
            if let Some(hook) = &mut self.on_reset {
                hook()?;
            }
            self.needs_rollover.store(false, Ordering::Release);
            Ok(())
        }
        fn abandon(&mut self, error: Error) -> Shutdown {
            self.closed = true;
            *self.trace.abandoned.lock().unwrap() = Some(error.to_string());
            Shutdown {
                drained: false,
                error: Some(error),
            }
        }
    }

    struct BlockingParkEngine {
        inner: FakeParallelEngine,
        park_gate: Option<Arc<Mutex<Option<ParkHook>>>>,
    }

    impl ParallelRankEngine for BlockingParkEngine {
        fn manifest(&self) -> &ExecutionManifest {
            self.inner.manifest()
        }
        fn outstanding(&self) -> usize {
            self.inner.outstanding()
        }
        fn park(&self) -> bool {
            if let Some(gate) = &self.park_gate
                && let Some(mut hook) = gate.lock().unwrap().take()
            {
                hook();
                return true;
            }
            false
        }
        fn can_submit(&self, grammar: bool) -> bool {
            self.inner.can_submit(grammar)
        }
        fn next_fence(&self) -> Result<Fence> {
            self.inner.next_fence()
        }
        fn validate_submission(
            &mut self,
            graph: usize,
            uploads: &[Upload<'_>],
            grammar: bool,
        ) -> Result<Option<Fence>> {
            self.inner.validate_submission(graph, uploads, grammar)
        }
        fn submit(
            &mut self,
            graph: usize,
            uploads: &[Upload<'_>],
            grammar: bool,
        ) -> Result<Option<Fence>> {
            self.inner.submit(graph, uploads, grammar)
        }
        fn poll(&mut self) -> Result<Option<FrameCompletion>> {
            self.inner.poll()
        }
        fn close(&mut self) -> Shutdown {
            self.inner.close()
        }
        fn abandon(&mut self, error: Error) -> Shutdown {
            self.inner.abandon(error)
        }
    }

    fn spawn_peer<E: ParallelRankEngine + Send + 'static>(
        mut engine: E,
        socket: RankStream,
        watchdog_state: Arc<WatchdogState>,
        timeout: Duration,
    ) -> std::thread::JoinHandle<Shutdown> {
        std::thread::spawn(move || {
            let mut channel = Channel::new(socket).unwrap();
            let mut leases = crate::offload::PeerGraphLeases::default();
            let result = serve_rank_loop(
                &mut engine,
                &mut channel,
                &mut leases,
                &watchdog_state,
                timeout,
                None,
            );
            if let Err(error) = &result {
                watchdog_state.begin_close();
                let _ = channel.nonblocking(false);
                let _ = channel.send(FAILED, error.to_string().as_bytes());
            }
            watchdog_state.begin_close();
            let shutdown = match result {
                Ok(()) => engine.close(),
                Err(error) => engine.abandon(error),
            };
            leases.clear();
            shutdown
        })
    }

    fn poll_until<E: ParallelRankEngine>(
        coord: &mut ParallelCoordinator<E>,
        timeout: Duration,
    ) -> Result<FrameCompletion> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(completion) = coord.poll()? {
                return Ok(completion);
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for parallel coordinator completion"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn parallel_coordinator_and_serve_rank_pipeline_with_blocking_cross_rank_barrier() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        // Blocking 3-rank barrier inside submit() proves rank zero dispatches COMMIT to every
        // peer before launching its own local collective; inverting the order deadlocks here.
        let commit_barrier = Arc::new(Barrier::new(3));

        let (mut local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let b0 = Arc::clone(&commit_barrier);
        local.on_submit = Some(Box::new(move |_fence, _graph| {
            b0.wait();
            Ok(())
        }));

        let (mut peer1, peer1_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let b1 = Arc::clone(&commit_barrier);
        peer1.on_submit = Some(Box::new(move |_fence, _graph| {
            b1.wait();
            Ok(())
        }));

        let (mut peer2, peer2_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let b2 = Arc::clone(&commit_barrier);
        peer2.on_submit = Some(Box::new(move |_fence, _graph| {
            b2.wait();
            Ok(())
        }));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let watchdog_state = Arc::new(WatchdogState::new());
        let (wd_tx, wd_rx) = mpsc::channel();
        let watchdog = RankWedgeWatchdog::spawn(
            "test-parallel-wd",
            || false,
            Arc::clone(&watchdog_state),
            Duration::from_secs(5),
            Duration::from_secs(5),
            Duration::from_millis(5),
            move |reason| {
                let _ = wd_tx.send(reason);
            },
        )
        .unwrap();

        let mut coord = ParallelCoordinator {
            local,
            peers: vec![
                Peer { channel: Channel::new(root1).unwrap() },
                Peer { channel: Channel::new(root2).unwrap() },
            ],
            pending: VecDeque::with_capacity(2),
            watchdog_state,
            watchdog: Some(watchdog),
            reset_pending: false,
            poison: None,
            shutdown: None,
            timeout: Duration::from_secs(5),
        };

        // Submit frame 1, drive READY -> COMMIT -> barrier-synchronized submit on all 3 ranks.
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !coord.pending[0].committed {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        // Pipeline frame 2 while frame 1 is still in flight.
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(2)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !coord.pending[1].committed {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(coord.outstanding(), 2);

        release.store(1, Ordering::Release);
        let c1 = poll_until(&mut coord, Duration::from_secs(5)).unwrap();
        assert_eq!(c1.fence, Fence(1));
        assert_eq!(coord.outstanding(), 1);

        // Release frame 2 and let close() drain both pending work and peer sockets cleanly.
        release.store(2, Ordering::Release);
        let shutdown = coord.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
        assert!(wd_rx.try_recv().is_err());

        let peer1_shutdown = peer1_handle.join().unwrap();
        let peer2_shutdown = peer2_handle.join().unwrap();
        assert!(peer1_shutdown.drained && peer1_shutdown.error.is_none());
        assert!(peer2_shutdown.drained && peer2_shutdown.error.is_none());
        assert_eq!(*local_trace.submitted.lock().unwrap(), vec![Fence(1), Fence(2)]);
        assert_eq!(*peer1_trace.submitted.lock().unwrap(), vec![Fence(1), Fence(2)]);
        assert_eq!(*peer2_trace.submitted.lock().unwrap(), vec![Fence(1), Fence(2)]);
        assert!(local_trace.closed.load(Ordering::Acquire));
        assert!(peer1_trace.closed.load(Ordering::Acquire));
        assert!(peer2_trace.closed.load(Ordering::Acquire));
    }

    #[test]
    fn poisoned_close_with_empty_pending_drains_idle_peers_and_withholds_release() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(1));
        let (local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer1, peer1_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer2, peer2_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let m2 = manifest.clone();
        peer2.on_complete = Some(Box::new(move |fence, graph| {
            let mut c = ok_completion(&m2, fence, graph);
            c.records[0].consumed_tokens += 99;
            Ok(c)
        }));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = ParallelCoordinator {
            local,
            peers: vec![
                Peer { channel: Channel::new(root1).unwrap() },
                Peer { channel: Channel::new(root2).unwrap() },
            ],
            pending: VecDeque::with_capacity(2),
            watchdog_state: Arc::new(WatchdogState::new()),
            watchdog: None,
            reset_pending: false,
            poison: None,
            shutdown: None,
            timeout: Duration::from_secs(5),
        };

        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let err = poll_until(&mut coord, Duration::from_secs(5))
            .expect_err("disagreeing rank 2 record must poison coordinator");
        assert!(err.to_string().contains("rank 2:"), "unexpected error: {err}");
        assert_eq!(coord.outstanding(), 0);

        // With pending empty and poison set, close() must still DRAIN both idle peers so their
        // local streams synchronize, while abandoning local and withholding RELEASE.
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("rank 2:")),
            "expected preserved agreement error, got {shutdown:?}"
        );
        assert!(!local_trace.closed.load(Ordering::Acquire));
        assert!(local_trace.abandoned.lock().unwrap().is_some());

        let peer1_shutdown = peer1_handle.join().unwrap();
        let peer2_shutdown = peer2_handle.join().unwrap();
        assert!(
            peer1_trace.closed.load(Ordering::Acquire),
            "idle peer 1 must drain local streams on poisoned close"
        );
        assert!(
            peer2_trace.closed.load(Ordering::Acquire),
            "idle peer 2 must drain local streams on poisoned close"
        );
        assert!(
            !peer1_shutdown.drained && !peer2_shutdown.drained,
            "RELEASE must not be sent on poisoned close so peers retain IPC ownership"
        );
    }

    #[test]
    fn poisoned_close_with_empty_pending_still_drains_healthy_peer_when_sibling_disconnected() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let (local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer1, peer1_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, dead_peer_sock) = crate::execution::rank_stream::test_pair().unwrap();
        drop(dead_peer_sock);
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = ParallelCoordinator {
            local,
            peers: vec![
                Peer { channel: Channel::new(root2).unwrap() },
                Peer { channel: Channel::new(root1).unwrap() },
            ],
            pending: VecDeque::with_capacity(2),
            watchdog_state: Arc::new(WatchdogState::new()),
            watchdog: None,
            reset_pending: false,
            poison: Some(invalid("prior agreement failure")),
            shutdown: None,
            timeout: Duration::from_secs(5),
        };

        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("prior agreement failure"))
        );
        assert!(local_trace.abandoned.lock().unwrap().is_some());

        let peer1_shutdown = peer1_handle.join().unwrap();
        assert!(
            peer1_trace.closed.load(Ordering::Acquire),
            "healthy idle sibling must still receive DRAIN even when peer 0 socket is dead"
        );
        assert!(!peer1_shutdown.drained);
    }

    #[test]
    fn poisoned_close_with_nonempty_pending_does_not_drain_or_release_peers() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let (local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer1, peer1_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle =
            spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = ParallelCoordinator {
            local,
            peers: vec![Peer { channel: Channel::new(root1).unwrap() }],
            pending: VecDeque::with_capacity(2),
            watchdog_state: Arc::new(WatchdogState::new()),
            watchdog: None,
            reset_pending: false,
            poison: None,
            shutdown: None,
            timeout: Duration::from_secs(5),
        };

        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !coord.pending[0].committed {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        // Poison while frame 1 is still uncompleted in pending.
        coord.poison = Some(invalid("injected mid-flight poison"));
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("injected mid-flight poison"))
        );
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(!local_trace.closed.load(Ordering::Acquire));

        let peer1_shutdown = peer1_handle.join().unwrap();
        assert!(!peer1_shutdown.drained);
        assert!(
            !peer1_trace.closed.load(Ordering::Acquire),
            "poisoned close with in-flight frames must not send DRAIN to peers"
        );
    }

    #[test]
    fn parallel_coordinator_and_serve_rank_watchdogs_detect_stalls_and_stay_silent_when_idle() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));

        // 1. Peer watchdog stays silent while idle in channel.wait(true), then fires
        //    CoordinatorStalled when serve_rank_loop wedges inside executor.park().
        let park_release = Arc::new(Barrier::new(2));
        let park_entered = Arc::new(Barrier::new(2));
        let (peer_inner, _peer_trace) =
            FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let pe = Arc::clone(&park_entered);
        let pr = Arc::clone(&park_release);
        let peer_engine = BlockingParkEngine {
            inner: peer_inner,
            park_gate: Some(Arc::new(Mutex::new(Some(Box::new(move || {
                pe.wait();
                pr.wait();
            }))))),
        };

        let (root_sock, peer_sock) = crate::execution::rank_stream::test_pair().unwrap();
        let peer_wd_state = Arc::new(WatchdogState::new());
        let (peer_wd_tx, peer_wd_rx) = mpsc::channel();
        let peer_wd = RankWedgeWatchdog::spawn(
            "test-peer-wd",
            || false,
            Arc::clone(&peer_wd_state),
            Duration::from_millis(40),
            Duration::from_secs(5),
            Duration::from_millis(5),
            move |reason| {
                let _ = peer_wd_tx.send(reason);
            },
        )
        .unwrap();
        let peer_handle = spawn_peer(
            peer_engine,
            peer_sock,
            Arc::clone(&peer_wd_state),
            Duration::from_secs(5),
        );

        let coord_wd_state = Arc::new(WatchdogState::new());
        let (coord_wd_tx, coord_wd_rx) = mpsc::channel();
        let coord_wd = RankWedgeWatchdog::spawn(
            "test-coord-wd",
            || false,
            Arc::clone(&coord_wd_state),
            Duration::from_millis(40),
            Duration::from_secs(5),
            Duration::from_millis(5),
            move |reason| {
                let _ = coord_wd_tx.send(reason);
            },
        )
        .unwrap();
        let (mut local, _local_trace) =
            FakeParallelEngine::new(manifest, Arc::clone(&release));
        let close_entered = Arc::new(Barrier::new(2));
        let close_release = Arc::new(Barrier::new(2));
        let ce = Arc::clone(&close_entered);
        let cr = Arc::clone(&close_release);
        local.on_close = Some(Box::new(move || {
            ce.wait();
            cr.wait();
            Shutdown {
                drained: true,
                error: None,
            }
        }));

        let mut coord = ParallelCoordinator {
            local,
            peers: vec![Peer { channel: Channel::new(root_sock).unwrap() }],
            pending: VecDeque::with_capacity(2),
            watchdog_state: coord_wd_state,
            watchdog: Some(coord_wd),
            reset_pending: false,
            poison: None,
            shutdown: None,
            timeout: Duration::from_secs(5),
        };

        // Both watchdogs must remain completely silent while idle past stall_timeout.
        std::thread::sleep(Duration::from_millis(75));
        assert!(peer_wd_rx.try_recv().is_err(), "idle peer watchdog must not fire");
        assert!(coord_wd_rx.try_recv().is_err(), "idle coordinator watchdog must not fire");

        // Submit frame 1 -> peer commits and wedges inside park().
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !coord.pending[0].committed {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        park_entered.wait();
        let peer_reason = peer_wd_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("peer watchdog must detect serve_rank wedged in executor.park()");
        assert!(
            matches!(peer_reason, WedgeReason::CoordinatorStalled { .. }),
            "unexpected peer wedge reason: {peer_reason:?}"
        );
        // Coordinator watchdog also fires while frame 1 stays stalled with no progress.
        let coord_reason = coord_wd_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("coordinator watchdog must detect stalled in-flight frame");
        assert!(
            matches!(coord_reason, WedgeReason::CoordinatorStalled { .. }),
            "unexpected coordinator wedge reason: {coord_reason:?}"
        );

        // Unblock peer park, complete frame 1, and verify CloseStalled fires when close() wedges.
        park_release.wait();
        drop(peer_wd);
        release.store(1, Ordering::Release);
        assert_eq!(poll_until(&mut coord, Duration::from_secs(5)).unwrap().fence, Fence(1));

        drop(coord.watchdog.take());
        coord.watchdog_state = Arc::new(WatchdogState::new());
        let (close_wd_tx, close_wd_rx) = mpsc::channel();
        coord.watchdog = Some(
            RankWedgeWatchdog::spawn(
                "test-close-wd",
                || false,
                Arc::clone(&coord.watchdog_state),
                Duration::from_millis(40),
                Duration::from_secs(5),
                Duration::from_millis(5),
                move |reason| {
                    let _ = close_wd_tx.send(reason);
                },
            )
            .unwrap(),
        );
        let closer = std::thread::spawn(move || coord.close());
        close_entered.wait();
        let close_reason = close_wd_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("coordinator watchdog must detect stalled close()");
        assert!(
            matches!(close_reason, WedgeReason::CloseStalled { .. }),
            "unexpected close wedge reason: {close_reason:?}"
        );
        close_release.wait();
        let shutdown = closer.join().unwrap();
        assert!(shutdown.drained);
        assert!(peer_handle.join().unwrap().drained);
    }

    #[test]
    fn parallel_coordinator_migrate_kv_pages_runs_across_socket_peers_and_propagates_errors() {
        use crate::cache::PageId;

        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let (local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer1, peer1_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = ParallelCoordinator {
            local,
            peers: vec![Peer { channel: Channel::new(root1).unwrap() }],
            pending: VecDeque::with_capacity(2),
            watchdog_state: Arc::new(WatchdogState::new()),
            watchdog: None,
            reset_pending: false,
            poison: None,
            shutdown: None,
            timeout: Duration::from_secs(5),
        };

        let batch = vec![(PageId(0), PageId(32)), (PageId(3), PageId(33))];
        coord.migrate_kv_pages(&batch).unwrap();
        assert_eq!(*local_trace.migrated.lock().unwrap(), vec![batch.clone()]);
        assert_eq!(*peer1_trace.migrated.lock().unwrap(), vec![batch.clone()]);

        // Rejects migration while a frame is in flight without poisoning.
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let err = coord.migrate_kv_pages(&batch).unwrap_err();
        assert!(err.to_string().contains("frames are outstanding"), "{err}");
        release.store(1, Ordering::Release);
        assert_eq!(poll_until(&mut coord, Duration::from_secs(5)).unwrap().fence, Fence(1));
        assert!(coord.close().drained);
        assert!(peer1_handle.join().unwrap().drained);

        // Peer migration failure propagates back to rank zero and poisons the coordinator.
        let (local2, _) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer2, _) = FakeParallelEngine::new(manifest, Arc::clone(&release));
        peer2.on_migrate = Some(Box::new(|_| Err(invalid("socket peer KV migration failed"))));
        let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
        let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let mut coord2 = ParallelCoordinator {
            local: local2,
            peers: vec![Peer { channel: Channel::new(root2).unwrap() }],
            pending: VecDeque::with_capacity(2),
            watchdog_state: Arc::new(WatchdogState::new()),
            watchdog: None,
            reset_pending: false,
            poison: None,
            shutdown: None,
            timeout: Duration::from_secs(5),
        };
        let err = coord2.migrate_kv_pages(&batch).unwrap_err();
        assert!(err.to_string().contains("socket peer KV migration failed"), "{err}");
        assert!(!coord2.close().drained);
        assert!(!peer2_handle.join().unwrap().drained);
    }

    #[test]
    fn parallel_coordinator_migrate_kv_pages_dispatches_peers_before_local_copy() {
        use crate::cache::PageId;
        use std::sync::{Condvar, Mutex};

        struct LocalTimedBarrier {
            parties: usize,
            state: Mutex<(usize, usize)>,
            cv: Condvar,
        }
        impl LocalTimedBarrier {
            fn new(parties: usize) -> Self {
                Self {
                    parties,
                    state: Mutex::new((0, 0)),
                    cv: Condvar::new(),
                }
            }
            fn wait(&self, timeout: Duration) {
                let mut guard = self.state.lock().unwrap();
                let generation = guard.1;
                guard.0 += 1;
                if guard.0 == self.parties {
                    guard.0 = 0;
                    guard.1 += 1;
                    self.cv.notify_all();
                    return;
                }
                let deadline = Instant::now() + timeout;
                while guard.1 == generation {
                    let remaining = deadline
                        .checked_duration_since(Instant::now())
                        .unwrap_or(Duration::ZERO);
                    assert!(
                        !remaining.is_zero(),
                        "timed out waiting for peer KV migration; MIGRATE_KV send must precede local copy"
                    );
                    let (next, _) = self.cv.wait_timeout(guard, remaining).unwrap();
                    guard = next;
                }
            }
        }

        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let barrier = Arc::new(LocalTimedBarrier::new(2));
        let (mut local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer1, peer1_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));
        {
            let b = Arc::clone(&barrier);
            local.on_migrate = Some(Box::new(move |_| {
                b.wait(Duration::from_secs(5));
                Ok(())
            }));
        }
        {
            let b = Arc::clone(&barrier);
            peer1.on_migrate = Some(Box::new(move |_| {
                b.wait(Duration::from_secs(5));
                Ok(())
            }));
        }
        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let mut coord = ParallelCoordinator {
            local,
            peers: vec![Peer { channel: Channel::new(root1).unwrap() }],
            pending: VecDeque::with_capacity(2),
            watchdog_state: Arc::new(WatchdogState::new()),
            watchdog: None,
            reset_pending: false,
            poison: None,
            shutdown: None,
            timeout: Duration::from_secs(5),
        };
        let batch = vec![(PageId(0), PageId(32)), (PageId(1), PageId(33))];
        // Passes only if rank 0 sends MIGRATE_KV to the peer before executing local.migrate_kv_pages.
        coord.migrate_kv_pages(&batch).unwrap();
        assert_eq!(*local_trace.migrated.lock().unwrap(), vec![batch.clone()]);
        assert_eq!(*peer1_trace.migrated.lock().unwrap(), vec![batch.clone()]);
        assert!(coord.close().drained);
        assert!(peer1_handle.join().unwrap().drained);
    }

    #[test]
    fn roce_rollover_drains_inflight_frames_with_backpressure_and_enforces_two_phase_barrier() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let events: Arc<Mutex<Vec<(usize, &'static str)>>> = Arc::new(Mutex::new(Vec::new()));
        // Blocking 3-rank barriers inside pause_collectives and reset_collectives prove all ranks
        // execute each phase concurrently and strictly complete Barrier 1 before Barrier 2 begins.
        let pause_barrier = Arc::new(Barrier::new(3));
        let reset_barrier = Arc::new(Barrier::new(3));

        let make_engine = |rank: usize| {
            let (mut engine, trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            let ev_p = Arc::clone(&events);
            let pb = Arc::clone(&pause_barrier);
            engine.on_pause = Some(Box::new(move || {
                ev_p.lock().unwrap().push((rank, "pause"));
                pb.wait();
                Ok(())
            }));
            let ev_r = Arc::clone(&events);
            let rb = Arc::clone(&reset_barrier);
            engine.on_reset = Some(Box::new(move || {
                ev_r.lock().unwrap().push((rank, "reset"));
                rb.wait();
                Ok(())
            }));
            (engine, trace)
        };

        let (local, local_trace) = make_engine(0);
        let rollover_flag = Arc::clone(&local.needs_rollover);
        let (peer1, peer1_trace) = make_engine(1);
        let (peer2, peer2_trace) = make_engine(2);

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = ParallelCoordinator {
            local,
            peers: vec![
                Peer { channel: Channel::new(root1).unwrap() },
                Peer { channel: Channel::new(root2).unwrap() },
            ],
            pending: VecDeque::with_capacity(2),
            watchdog_state: Arc::new(WatchdogState::new()),
            watchdog: None,
            reset_pending: false,
            poison: None,
            shutdown: None,
            timeout: Duration::from_secs(5),
        };

        // Pipeline 2 frames so both slots are in flight.
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !coord.pending[0].committed {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(2)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !coord.pending[1].committed {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(coord.outstanding(), 2);

        // Threshold crossed while 2 frames are in flight.
        rollover_flag.store(true, Ordering::Release);
        release.store(1, Ordering::Release);
        let c1 = poll_until(&mut coord, Duration::from_secs(5)).unwrap();
        assert_eq!(c1.fence, Fence(1));
        assert_eq!(coord.outstanding(), 1);
        // Backpressure holds new submissions until frame 2 drains; no rollover yet.
        assert!(coord.reset_pending);
        assert!(!coord.can_submit(false));
        assert_eq!(coord.submit(0, &[], false).unwrap(), None);
        assert!(events.lock().unwrap().is_empty());

        // Frame 2 finishes and returns its completion before rollover runs so a rollover
        // failure can never discard an already-completed frame.
        release.store(2, Ordering::Release);
        let c2 = poll_until(&mut coord, Duration::from_secs(5)).unwrap();
        assert_eq!(c2.fence, Fence(2));
        assert_eq!(coord.outstanding(), 0);
        assert!(coord.reset_pending);
        assert!(events.lock().unwrap().is_empty());

        // Next idle poll executes the two-phase PAUSE_ROCE -> RESET_ROCE barrier cleanly.
        assert!(coord.poll().unwrap().is_none());
        assert!(!coord.reset_pending);
        assert!(coord.can_submit(false));

        {
            let log = events.lock().unwrap();
            assert_eq!(log.len(), 6, "expected 3 pause + 3 reset events: {log:?}");
            assert!(
                log[..3].iter().all(|(_, phase)| *phase == "pause"),
                "all ranks must finish PAUSE_ROCE before any rank enters RESET_ROCE: {log:?}"
            );
            assert!(
                log[3..].iter().all(|(_, phase)| *phase == "reset"),
                "second barrier must run RESET_ROCE on all ranks: {log:?}"
            );
            let mut pause_ranks: Vec<_> = log[..3].iter().map(|(r, _)| *r).collect();
            pause_ranks.sort();
            assert_eq!(pause_ranks, vec![0, 1, 2]);
            let mut reset_ranks: Vec<_> = log[3..].iter().map(|(r, _)| *r).collect();
            reset_ranks.sort();
            assert_eq!(reset_ranks, vec![0, 1, 2]);
        }

        // Normal submissions resume cleanly after rollover.
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(3)));
        release.store(3, Ordering::Release);
        let c3 = poll_until(&mut coord, Duration::from_secs(5)).unwrap();
        assert_eq!(c3.fence, Fence(3));

        let shutdown = coord.close();
        assert!(shutdown.drained && shutdown.error.is_none());
        assert!(peer1_handle.join().unwrap().drained);
        assert!(peer2_handle.join().unwrap().drained);
        assert_eq!(*local_trace.submitted.lock().unwrap(), vec![Fence(1), Fence(2), Fence(3)]);
        assert_eq!(*peer1_trace.submitted.lock().unwrap(), vec![Fence(1), Fence(2), Fence(3)]);
        assert_eq!(*peer2_trace.submitted.lock().unwrap(), vec![Fence(1), Fence(2), Fence(3)]);
    }

    #[test]
    fn roce_rollover_triggers_on_submit_when_idle_and_threshold_already_reached() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(1));
        let events: Arc<Mutex<Vec<(usize, &'static str)>>> = Arc::new(Mutex::new(Vec::new()));

        let make_engine = |rank: usize| {
            let (mut engine, _trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            let ev_p = Arc::clone(&events);
            engine.on_pause = Some(Box::new(move || {
                ev_p.lock().unwrap().push((rank, "pause"));
                Ok(())
            }));
            let ev_r = Arc::clone(&events);
            engine.on_reset = Some(Box::new(move || {
                ev_r.lock().unwrap().push((rank, "reset"));
                Ok(())
            }));
            let ev_s = Arc::clone(&events);
            engine.on_submit = Some(Box::new(move |_fence, _graph| {
                ev_s.lock().unwrap().push((rank, "submit"));
                Ok(())
            }));
            engine
        };

        let local = make_engine(0);
        local.needs_rollover.store(true, Ordering::Release);
        let peer1 = make_engine(1);

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = ParallelCoordinator {
            local,
            peers: vec![Peer { channel: Channel::new(root1).unwrap() }],
            pending: VecDeque::with_capacity(2),
            watchdog_state: Arc::new(WatchdogState::new()),
            watchdog: None,
            reset_pending: false,
            poison: None,
            shutdown: None,
            timeout: Duration::from_secs(5),
        };

        assert!(coord.can_submit(false));
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let c1 = poll_until(&mut coord, Duration::from_secs(5)).unwrap();
        assert_eq!(c1.fence, Fence(1));

        let log = events.lock().unwrap();
        assert_eq!(log.len(), 6, "{log:?}");
        assert!(log[..2].iter().all(|(_, p)| *p == "pause"), "{log:?}");
        assert!(log[2..4].iter().all(|(_, p)| *p == "reset"), "{log:?}");
        assert!(log[4..].iter().all(|(_, p)| *p == "submit"), "{log:?}");

        assert!(coord.close().drained);
        assert!(peer1_handle.join().unwrap().drained);
    }

    #[test]
    fn roce_rollover_pause_failure_skips_reset_and_poisons_coordinator() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(1));
        let reset_count = Arc::new(AtomicU64::new(0));

        let (mut local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let rc0 = Arc::clone(&reset_count);
        local.on_reset = Some(Box::new(move || {
            rc0.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));
        local.needs_rollover.store(true, Ordering::Release);

        let (mut peer1, _peer1_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        peer1.on_pause = Some(Box::new(|| Err(invalid("injected peer 1 pause drain failure"))));
        let rc1 = Arc::clone(&reset_count);
        peer1.on_reset = Some(Box::new(move || {
            rc1.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));

        let (mut peer2, _peer2_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));
        let rc2 = Arc::clone(&reset_count);
        peer2.on_reset = Some(Box::new(move || {
            rc2.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = ParallelCoordinator {
            local,
            peers: vec![
                Peer { channel: Channel::new(root1).unwrap() },
                Peer { channel: Channel::new(root2).unwrap() },
            ],
            pending: VecDeque::with_capacity(2),
            watchdog_state: Arc::new(WatchdogState::new()),
            watchdog: None,
            reset_pending: false,
            poison: None,
            shutdown: None,
            timeout: Duration::from_secs(5),
        };

        let err = coord
            .submit(0, &[], false)
            .expect_err("peer 1 pause failure must fail and poison coordinator");
        assert!(
            err.to_string().contains("injected peer 1 pause drain failure"),
            "unexpected error: {err}"
        );
        assert!(coord.poison.is_some());
        assert_eq!(
            reset_count.load(Ordering::Relaxed),
            0,
            "RESET_ROCE must never run when PAUSE_ROCE fails"
        );
        assert!(coord.submit(0, &[], false).is_err());
        assert!(coord.poll().is_err());

        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(!peer1_handle.join().unwrap().drained);
        assert!(!peer2_handle.join().unwrap().drained);
    }

    #[test]
    fn roce_rollover_reset_failure_poisons_coordinator_and_abandons_safely() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(1));
        let pause_count = Arc::new(AtomicU64::new(0));

        let (mut local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let pc0 = Arc::clone(&pause_count);
        local.on_pause = Some(Box::new(move || {
            pc0.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));
        local.needs_rollover.store(true, Ordering::Release);

        let (mut peer1, _peer1_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let pc1 = Arc::clone(&pause_count);
        peer1.on_pause = Some(Box::new(move || {
            pc1.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));

        let (mut peer2, _peer2_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));
        let pc2 = Arc::clone(&pause_count);
        peer2.on_pause = Some(Box::new(move || {
            pc2.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));
        peer2.on_reset = Some(Box::new(|| Err(invalid("injected peer 2 counters memset failure"))));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = ParallelCoordinator {
            local,
            peers: vec![
                Peer { channel: Channel::new(root1).unwrap() },
                Peer { channel: Channel::new(root2).unwrap() },
            ],
            pending: VecDeque::with_capacity(2),
            watchdog_state: Arc::new(WatchdogState::new()),
            watchdog: None,
            reset_pending: false,
            poison: None,
            shutdown: None,
            timeout: Duration::from_secs(5),
        };

        let err = coord
            .submit(0, &[], false)
            .expect_err("peer 2 reset failure must fail and poison coordinator");
        assert!(
            err.to_string().contains("injected peer 2 counters memset failure"),
            "unexpected error: {err}"
        );
        assert_eq!(pause_count.load(Ordering::Relaxed), 3);
        assert!(coord.poison.is_some());

        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(!peer1_handle.join().unwrap().drained);
        assert!(!peer2_handle.join().unwrap().drained);
    }

    #[test]
    fn close_with_reset_pending_drains_inflight_frames_without_running_rollover() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let pause_count = Arc::new(AtomicU64::new(0));
        let reset_count = Arc::new(AtomicU64::new(0));

        let make_engine = || {
            let (mut engine, trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            let pc = Arc::clone(&pause_count);
            engine.on_pause = Some(Box::new(move || {
                pc.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }));
            let rc = Arc::clone(&reset_count);
            engine.on_reset = Some(Box::new(move || {
                rc.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }));
            (engine, trace)
        };

        let (local, _local_trace) = make_engine();
        let rollover_flag = Arc::clone(&local.needs_rollover);
        let (peer1, _peer1_trace) = make_engine();
        let (peer2, _peer2_trace) = make_engine();

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = ParallelCoordinator {
            local,
            peers: vec![
                Peer { channel: Channel::new(root1).unwrap() },
                Peer { channel: Channel::new(root2).unwrap() },
            ],
            pending: VecDeque::with_capacity(2),
            watchdog_state: Arc::new(WatchdogState::new()),
            watchdog: None,
            reset_pending: false,
            poison: None,
            shutdown: None,
            timeout: Duration::from_secs(5),
        };

        // Pipeline 2 frames, trip rollover on frame 1 so `reset_pending` is armed with frame 2
        // still in flight, then close().
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !coord.pending[0].committed {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(2)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !coord.pending[1].committed {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }

        rollover_flag.store(true, Ordering::Release);
        release.store(1, Ordering::Release);
        assert_eq!(poll_until(&mut coord, Duration::from_secs(5)).unwrap().fence, Fence(1));
        assert!(coord.reset_pending);
        assert_eq!(coord.outstanding(), 1);

        // Close must drain frame 2 and shut down peers without executing a rollover barrier.
        release.store(2, Ordering::Release);
        let shutdown = coord.close();
        assert!(shutdown.drained && shutdown.error.is_none());
        assert!(peer1_handle.join().unwrap().drained);
        assert!(peer2_handle.join().unwrap().drained);
        assert_eq!(pause_count.load(Ordering::Relaxed), 0);
        assert_eq!(reset_count.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn roce_rollover_failure_during_poll_returns_error_poisons_and_abandons() {
        for fail_on_reset in [false, true] {
            let manifest = crate::execution::tests::manifest();
            let release = Arc::new(AtomicU64::new(0));
            let reset_count = Arc::new(AtomicU64::new(0));

            let (mut local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            let rollover_flag = Arc::clone(&local.needs_rollover);
            let rc0 = Arc::clone(&reset_count);
            local.on_reset = Some(Box::new(move || {
                rc0.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }));

            let (mut peer1, _peer1_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            if !fail_on_reset {
                peer1.on_pause = Some(Box::new(|| Err(invalid("poll-time peer 1 pause failure"))));
            }
            let rc1 = Arc::clone(&reset_count);
            peer1.on_reset = Some(Box::new(move || {
                rc1.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }));

            let (mut peer2, _peer2_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));
            if fail_on_reset {
                peer2.on_reset = Some(Box::new(|| Err(invalid("poll-time peer 2 reset failure"))));
            }

            let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
            let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
            let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
            let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));

            let mut coord = ParallelCoordinator {
                local,
                peers: vec![
                    Peer { channel: Channel::new(root1).unwrap() },
                    Peer { channel: Channel::new(root2).unwrap() },
                ],
                pending: VecDeque::with_capacity(2),
                watchdog_state: Arc::new(WatchdogState::new()),
                watchdog: None,
                reset_pending: false,
                poison: None,
                shutdown: None,
                timeout: Duration::from_secs(5),
            };

            assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
            rollover_flag.store(true, Ordering::Release);
            release.store(1, Ordering::Release);

            // Frame 1's already-completed result is returned first so a rollover failure never
            // discards a valid completed frame; the next idle poll runs the deferred rollover,
            // fails closed, and poisons the coordinator.
            let c1 = poll_until(&mut coord, Duration::from_secs(5))
                .expect("completed frame must be delivered before deferred rollover runs");
            assert_eq!(c1.fence, Fence(1));
            assert!(coord.reset_pending);
            let err = coord
                .poll()
                .expect_err("deferred rollover failure inside idle poll() must fail closed");
            let expected = if fail_on_reset {
                "poll-time peer 2 reset failure"
            } else {
                "poll-time peer 1 pause failure"
            };
            assert!(err.to_string().contains(expected), "unexpected error: {err}");
            assert!(coord.poison.is_some());
            if !fail_on_reset {
                assert_eq!(reset_count.load(Ordering::Relaxed), 0);
            }
            assert!(coord.poll().is_err());
            assert!(coord.submit(0, &[], false).is_err());

            let shutdown = coord.close();
            assert!(!shutdown.drained);
            assert!(local_trace.abandoned.lock().unwrap().is_some());
            assert!(!peer1_handle.join().unwrap().drained);
            assert!(!peer2_handle.join().unwrap().drained);
        }
    }

    #[test]
    fn roce_rollover_local_rank_zero_pause_failure_tears_down_without_hanging() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(1));
        let reset_count = Arc::new(AtomicU64::new(0));

        let (mut local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        local.needs_rollover.store(true, Ordering::Release);
        local.on_pause = Some(Box::new(|| Err(invalid("local rank 0 pause failed"))));
        let rc0 = Arc::clone(&reset_count);
        local.on_reset = Some(Box::new(move || {
            rc0.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));

        let (mut peer1, peer1_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let rc1 = Arc::clone(&reset_count);
        peer1.on_reset = Some(Box::new(move || {
            rc1.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));

        let (mut peer2, peer2_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));
        let rc2 = Arc::clone(&reset_count);
        peer2.on_reset = Some(Box::new(move || {
            rc2.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = ParallelCoordinator {
            local,
            peers: vec![
                Peer { channel: Channel::new(root1).unwrap() },
                Peer { channel: Channel::new(root2).unwrap() },
            ],
            pending: VecDeque::with_capacity(2),
            watchdog_state: Arc::new(WatchdogState::new()),
            watchdog: None,
            reset_pending: false,
            poison: None,
            shutdown: None,
            timeout: Duration::from_secs(5),
        };

        // Rank 0 broadcasts PAUSE_ROCE, then fails locally; peers have replied PAUSED_ROCE and
        // are waiting in serve_rank_loop with roce_paused == true.
        let err = coord
            .submit(0, &[], false)
            .expect_err("local rank 0 pause failure must fail closed");
        assert!(err.to_string().contains("local rank 0 pause failed"), "{err}");
        assert!(coord.poison.is_some());
        assert_eq!(reset_count.load(Ordering::Relaxed), 0);

        // close() must tear down promptly without hanging and preserve the original pause error.
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("local rank 0 pause failed")),
            "unexpected shutdown error: {shutdown:?}"
        );
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(!peer1_handle.join().unwrap().drained);
        assert!(!peer2_handle.join().unwrap().drained);
        // Both peers accepted DRAIN even while `roce_paused == true`.
        assert!(peer1_trace.closed.load(Ordering::Acquire));
        assert!(peer2_trace.closed.load(Ordering::Acquire));
    }

    #[test]
    fn peer_loop_enforces_roce_pause_reset_state_machine() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));

        // 1. RESET_ROCE without prior PAUSE_ROCE is rejected.
        {
            let (peer, _trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            let (root, sock) = crate::execution::rank_stream::test_pair().unwrap();
            let handle = spawn_peer(peer, sock, Arc::new(WatchdogState::new()), Duration::from_secs(5));
            let mut ch = Channel::new(root).unwrap();
            ch.send(RESET_ROCE, &[]).unwrap();
            let err = ch.receive(RESUMED_ROCE).unwrap_err().to_string();
            assert!(err.contains("without prior pause"), "{err}");
            assert!(!handle.join().unwrap().drained);
        }

        // 2. Duplicate PAUSE_ROCE is rejected.
        {
            let (peer, _trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            let (root, sock) = crate::execution::rank_stream::test_pair().unwrap();
            let handle = spawn_peer(peer, sock, Arc::new(WatchdogState::new()), Duration::from_secs(5));
            let mut ch = Channel::new(root).unwrap();
            ch.send(PAUSE_ROCE, &[]).unwrap();
            assert!(ch.receive(PAUSED_ROCE).unwrap().is_empty());
            ch.send(PAUSE_ROCE, &[]).unwrap();
            let err = ch.receive(PAUSED_ROCE).unwrap_err().to_string();
            assert!(err.contains("duplicate rank RoCE pause"), "{err}");
            assert!(!handle.join().unwrap().drained);
        }

        // 3. PREPARE / SLEEP / WAKE while paused for rollover are rejected.
        for (bad_tag, payload, reply_tag) in [
            (PREPARE, vec![0u8; 32], READY),
            (SLEEP, vec![SLEEP_OP_VALIDATE, 1], SLEPT),
            (WAKE, vec![], WOKEN),
            (MIGRATE_KV, encode_page_pairs(&[]), MIGRATED_KV),
        ] {
            let (peer, _trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            let (root, sock) = crate::execution::rank_stream::test_pair().unwrap();
            let handle = spawn_peer(peer, sock, Arc::new(WatchdogState::new()), Duration::from_secs(5));
            let mut ch = Channel::new(root).unwrap();
            ch.send(PAUSE_ROCE, &[]).unwrap();
            assert!(ch.receive(PAUSED_ROCE).unwrap().is_empty());
            ch.send(bad_tag, &payload).unwrap();
            let err = ch.receive(reply_tag).unwrap_err().to_string();
            assert!(err.contains("RoCE collectives are paused"), "tag {bad_tag}: {err}");
            assert!(!handle.join().unwrap().drained);
        }
    }
}
