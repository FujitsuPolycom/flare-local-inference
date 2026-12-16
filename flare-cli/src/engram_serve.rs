/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pure-CPU standalone remote Engram TCP server (`flare engram-serve`).

use std::{
    net::{SocketAddr, TcpListener},
    path::PathBuf,
    sync::{atomic::AtomicBool, mpsc},
};

use flare_helios::{
    core::cache::Entry,
    engram::remote::RemoteEngramServer,
    runtime_core::{
        CoreClaim, RemoteEngramLoadOptions, RemoteEngramSummary, VerifiedCore,
        load_remote_engram_server,
    },
};

use crate::cli::EngramServe;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn run(args: EngramServe, stop: &AtomicBool) -> Result<()> {
    run_reporting_addr(args, stop, None)
}

fn load_verified_server(
    args: &EngramServe,
    stop: &AtomicBool,
) -> Result<(PathBuf, Option<Entry>, RemoteEngramServer, RemoteEngramSummary)> {
    let (core_path, lease) =
        crate::inspect::resolve_local_core(&args.core, args.core_cache.as_deref())?;
    let claim = CoreClaim::read(&core_path)?;
    let mut profiles = flare::trust::publishers(
        &args.publisher_keys,
        claim.development,
        crate::environment::home_directory,
    )?;
    // Match remembered publishers by `(fingerprint, namespace)` so a supplied profile for another
    // namespace on the same promoted key never suppresses the remembered profile for `claim.namespace`.
    if let Some(profile) = flare::trust::remembered_profile(&claim, args.trust_store.as_deref())?
        && !profiles.iter().any(|publisher| {
            publisher.fingerprint() == profile.fingerprint()
                && publisher.namespace == profile.namespace
        })
    {
        profiles.push(profile);
    }
    let verified = VerifiedCore::open_engram_only_selected(
        &core_path,
        &profiles,
        args.deployment.as_deref(),
        args.tensor_parallel,
        None,
        args.tables.as_deref(),
        args.shards.as_deref(),
    )?;
    let load_options = RemoteEngramLoadOptions {
        tables: args.tables.clone(),
        shards: args.shards.clone(),
        max_connections: args.max_connections.map(std::num::NonZeroUsize::get),
    };
    let (server, summary) = load_remote_engram_server(&verified, &load_options, Some(stop))?;
    drop(verified);
    Ok((core_path, lease, server, summary))
}

fn run_reporting_addr(
    args: EngramServe,
    stop: &AtomicBool,
    bound_addr: Option<mpsc::Sender<SocketAddr>>,
) -> Result<()> {
    // Resolve FD + concurrency-scaled RAM budget, allocate, and SHA-256 verify all selected
    // payloads into private RAM BEFORE binding the TCP port.
    let (core_path, lease, server, summary) = load_verified_server(&args, stop)?;
    let max_connections = summary.max_connections;
    let listener = TcpListener::bind(args.listen)?;
    let local_addr = listener.local_addr()?;
    if let Some(tx) = bound_addr {
        let _ = tx.send(local_addr);
    }
    println!(
        "Serving {} Engram table(s) ({} slice(s), {:.2} GiB, storage=ram) from {} on {} (max_connections={})",
        summary.tables,
        summary.shards,
        summary.total_bytes as f64 / (1u64 << 30) as f64,
        core_path.display(),
        local_addr,
        max_connections,
    );
    let serve_result = server.serve(listener, max_connections, stop);
    drop(lease);
    serve_result?;
    Ok(())
}

#[cfg(all(test, unix))]
pub(crate) mod test_support {
    use flare_helios::{
        core::{PayloadId, container, export as publish, schema::wire},
        runtime_core::{Publisher, wire as rwire},
    };
    use ring::{
        rand::SystemRandom,
        signature::{Ed25519KeyPair, KeyPair},
    };
    use std::{
        fs::{self, File},
        path::Path,
        sync::Arc,
    };

    /// Build a signed TP1 payload-format Engram core shared by `engram_serve` and `plan_memory`
    /// tests, preserving destination, publisher, graph, execution, and companion controls.
    /// Returns `(signing_public_key, publisher)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_signed_tp1_engram_core(
        raw_dir: &Path,
        dest_dir: &Path,
        pub_path: Option<&Path>,
        namespace: &str,
        official_source: &str,
        development: bool,
        core_id: [u8; 32],
        rows: u64,
    ) -> ([u8; 32], Publisher) {
        fs::create_dir_all(raw_dir).unwrap();
        fs::create_dir_all(dest_dir).unwrap();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "EngramServeTest".into(),
            namespace: namespace.into(),
            public_key,
            development,
        };
        if let Some(path) = pub_path {
            fs::write(path, serde_json::to_vec(&vec![&publisher]).unwrap()).unwrap();
        }
        let use_of = |id: PayloadId, nbytes: u64, role: wire::PayloadRole| wire::PayloadUse {
            slice: Some(wire::PayloadSlice {
                payload_id: id.as_bytes().to_vec(),
                offset: 0,
                nbytes,
            }),
            role: role as i32,
        };
        let make_payload = |name: &str, bytes: &[u8], role: wire::PayloadRole| {
            let path = raw_dir.join(name.replace('/', "-"));
            fs::write(&path, bytes).unwrap();
            let id = PayloadId::of(bytes);
            let nbytes = bytes.len() as u64;
            let file = Arc::new(File::open(&path).unwrap());
            (
                id,
                nbytes,
                publish::PublishPayload {
                    role,
                    relative: name.into(),
                    source: container::Slice::new(file, 0, nbytes).unwrap().into(),
                    id,
                    tensor: None,
                },
            )
        };
        let graph = raw_dir.join("graph.bin");
        fs::write(&graph, b"graph-bytes").unwrap();
        let (w_id, w_len, w_payload) = make_payload(
            "weights/rank0.safetensors",
            b"engram-serve-rank0-weights-data-1234",
            wire::PayloadRole::Weights,
        );
        let (ew_id, ew_len, ew_payload) = make_payload(
            "engram/weights.safetensors",
            &vec![0x33u8; (rows as usize) * 256],
            wire::PayloadRole::Weights,
        );
        let (es_id, es_len, es_payload) = make_payload(
            "engram/scales.safetensors",
            &vec![0x77u8; (rows as usize) * 8],
            wire::PayloadRole::TunedWeights,
        );
        let rank0 = publish::PublishRank {
            body: wire::RankBody {
                rank: 0,
                deployment_id: "sm120-tp1".into(),
                context: Some(Default::default()),
                events: vec!["engram_ready".into()],
                reservations: vec![rwire::Reservation {
                    address: 0x2000_0000_0000,
                    nbytes: 0x2_0000_0000,
                }],
                allocations: vec![
                    wire::Allocation {
                        name: "device-0".into(),
                        nbytes: w_len,
                        alignment: 4096,
                        address: Some(0x2001_8000_0000),
                        ..Default::default()
                    },
                    wire::Allocation {
                        name: "kv-0".into(),
                        nbytes: 0,
                        alignment: 65536,
                        address: Some(0x2000_0000_0000),
                        sizing: Some(rwire::Sizing {
                            capacity: 1,
                            unit_bytes: 4096,
                            minimum: 0,
                            maximum: 100_000,
                            pin_in_device: false,
                        }),
                        ..Default::default()
                    },
                    wire::Allocation {
                        name: "state-0".into(),
                        nbytes: 0,
                        alignment: 65536,
                        address: Some(0x2001_0000_0000),
                        sizing: Some(rwire::Sizing {
                            capacity: 0,
                            unit_bytes: 32,
                            minimum: 0,
                            maximum: 4096,
                            pin_in_device: false,
                        }),
                        ..Default::default()
                    },
                ],
                initializers: vec![wire::Initializer {
                    allocation: "device-0".into(),
                    destination_offset: 0,
                    source: Some(use_of(w_id, w_len, wire::PayloadRole::Weights)),
                }],
                graphs: ["init", "restore", "snapshot", "resume", "decode"]
                    .into_iter()
                    .map(|name| wire::Graph {
                        name: name.into(),
                        resource: 0,
                        node_count: 1,
                        ..Default::default()
                    })
                    .collect(),
                execution: Some(rwire::Execution {
                    abi_version: 2,
                    max_active: 4,
                    buffers: vec![
                        rwire::Buffer {
                            name: "state_pool".into(),
                            dtype: "uint8".into(),
                            shape: vec![2, 32],
                            strides: vec![32, 1],
                            nbytes: 64,
                            reference: Some(rwire::Reference {
                                allocation: "state-0".into(),
                                offset: 0,
                            }),
                            ..Default::default()
                        },
                        rwire::Buffer {
                            name: "memory_capacity".into(),
                            dtype: "int64".into(),
                            shape: vec![2],
                            strides: vec![1],
                            nbytes: 16,
                            reference: Some(rwire::Reference {
                                allocation: "device-0".into(),
                                offset: 0,
                            }),
                            ..Default::default()
                        },
                        rwire::Buffer {
                            name: "engram_h".into(),
                            dtype: "int64".into(),
                            shape: vec![128, 24],
                            strides: vec![24, 1],
                            nbytes: 128 * 24 * 8,
                            ..Default::default()
                        },
                        rwire::Buffer {
                            name: "engram_w".into(),
                            dtype: "uint8".into(),
                            shape: vec![128 * 24, 256],
                            strides: vec![256, 1],
                            nbytes: 128 * 24 * 256,
                            ..Default::default()
                        },
                        rwire::Buffer {
                            name: "engram_s".into(),
                            dtype: "uint8".into(),
                            shape: vec![128 * 24, 8],
                            strides: vec![8, 1],
                            nbytes: 128 * 24 * 8,
                            ..Default::default()
                        },
                    ],
                    graphs: ["init", "restore", "snapshot", "resume", "decode"]
                        .into_iter()
                        .map(|kind| rwire::ExecutionGraph {
                            name: kind.into(),
                            kind: kind.into(),
                            sampling_mode: "general".into(),
                            batch_capacity: 1,
                            token_capacity: 1,
                            input_bindings: if kind == "decode" {
                                vec![rwire::InputBinding {
                                    buffer_name: "engram_h".into(),
                                    nbytes: 128 * 24 * 8,
                                    ..Default::default()
                                }]
                            } else {
                                vec![]
                            },
                            ..Default::default()
                        })
                        .collect(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![w_payload],
            resources: vec![publish::PublishResource {
                kind: wire::ExecutableKind::Graph,
                path: graph,
                nbytes: 11,
            }],
        };
        let engram = wire::Engram {
            token_map: vec![1, 2],
            pad_token_id: 0,
            compressed_vocabulary: rows.max(8) as u32,
            tables: vec![wire::EngramTable {
                layer: 1,
                rows,
                embedding_width: 256,
                scale_block: 32,
                hash: Some(wire::EngramHash {
                    method: wire::engram_hash::Method::XorModulo as i32,
                    orders: (2..=4u32).flat_map(|n| [n; 8]).collect(),
                    multipliers: vec![3, 5, 7, 11],
                    primes: vec![13; 24],
                    offsets: vec![0; 24],
                }),
                weight_buffer: "engram_w".into(),
                scale_buffer: "engram_s".into(),
                hash_buffer: "engram_h".into(),
                ready_event: "engram_ready".into(),
                encoding: wire::engram_table::Encoding::Fp8E4m3E8m0 as i32,
                global_scale: 1.0,
                weights: Some(use_of(ew_id, ew_len, wire::PayloadRole::Weights)),
                scales: Some(use_of(es_id, es_len, wire::PayloadRole::TunedWeights)),
                ..Default::default()
            }],
        };
        let contract = rwire::ServingContract {
            model_id: "owner/engram-serve-test".into(),
            identity: "engram-serve-sm120".into(),
            max_sequence_tokens: 128,
            prefill_chunk_size: 128,
            pages: 1,
            state_rows: 1,
            page_tokens: 128,
            model_contract: Some(rwire::ModelContract {
                version: 3,
                vocabulary: 8,
                input_vocabulary: 8,
                vision: Some(rwire::VisionCapacity::default()),
                frontend: Some(rwire::FrontendContract::default()),
                cache: Some(rwire::CacheContract {
                    page_tokens: 128,
                    ..Default::default()
                }),
                graphs: [
                    ("init", rwire::GraphOperation::Init as i32),
                    ("restore", rwire::GraphOperation::Restore as i32),
                    ("snapshot", rwire::GraphOperation::Snapshot as i32),
                    ("resume", rwire::GraphOperation::Resume as i32),
                    ("decode", rwire::GraphOperation::Decode as i32),
                ]
                .into_iter()
                .map(|(name, operation)| rwire::GraphContract {
                    graph: name.into(),
                    kind: operation,
                    state_rows_per_request: 1,
                    ..Default::default()
                })
                .collect(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let request = publish::PublishRequest {
            core: wire::CoreBody {
                model_identity: "owner/engram-serve-test".into(),
                hardware_identity: "sm120".into(),
                frontend: Some(rwire::FrontendSettings {
                    tokenizer: Some(rwire::TokenizerSettings::default()),
                    eos_token_ids: vec![1],
                    ..Default::default()
                }),
                sampling_defaults: Some(rwire::DefaultSamplingParameters {
                    seed: Some(0),
                    temperature: Some(1.0),
                    top_k: Some(1),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                    repetition_penalty: Some(1.0),
                    presence_penalty: Some(0.0),
                    frequency_penalty: Some(0.0),
                    ..Default::default()
                }),
                publisher: Some(wire::PublisherMetadata {
                    namespace: namespace.into(),
                    official_source: official_source.into(),
                    development,
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![],
            deployments: vec![publish::PublishDeployment {
                body: wire::DeploymentBody {
                    deployment_id: "sm120-tp1".into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: Some(contract),
                    engram: Some(engram),
                    ..Default::default()
                },
                ranks: vec![rank0],
                payloads: vec![ew_payload, es_payload],
            }],
            core_id,
            public_key,
            accepted: namespace.into(),
            no_weights: false,
        };
        publish::publish(&request, &key, publish::Destination::Directory(dest_dir)).unwrap();
        (public_key, publisher)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::test_support::write_signed_tp1_engram_core;
    use super::*;
    use flare_helios::{
        core::cache::Root,
        engram::remote::query_catalog,
        runtime_core::Publisher,
    };
    use std::{
        fs,
        num::NonZeroUsize,
        sync::{Arc, atomic::Ordering},
        thread,
        time::{Duration, Instant},
    };

    #[test]
    fn explicit_managed_cache_path_holds_lease_until_server_stops() {
        let work = tempfile::tempdir().unwrap();
        let cache_root = work.path().join("cores");
        let raw_dir = work.path().join("raw");
        let pub_path = work.path().join("publisher.json");
        let root = Root::open(&cache_root).unwrap();
        let staging = root.stage_named("lease-model", "sm120-tp1").unwrap();
        write_signed_tp1_engram_core(
            &raw_dir,
            staging.directory(),
            Some(&pub_path),
            "local-development",
            "local-development",
            true,
            [0x55; 32],
            4,
        );
        let committed = staging.commit().unwrap();
        let model_key = committed.model().to_owned();
        let entry_id = committed.id().to_owned();
        let explicit_primary = committed.directory().join("model.safetensors");
        drop(committed);

        let (addr_tx, addr_rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let args = EngramServe {
            core: explicit_primary,
            listen: "127.0.0.1:0".parse().unwrap(),
            storage: "ram".into(),
            tables: None,
            shards: None,
            deployment: None,
            tensor_parallel: None,
            max_connections: Some(NonZeroUsize::new(16).unwrap()),
            publisher_keys: vec![pub_path],
            trust_store: None,
            core_cache: Some(cache_root),
        };
        let srv_handle = thread::spawn(move || {
            run_reporting_addr(args, &stop_bg, Some(addr_tx)).map_err(|e| e.to_string())
        });

        let addr = addr_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let addr_str = addr.to_string();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Ok(entries) = query_catalog(&addr_str) {
                assert_eq!(entries.len(), 1);
                break;
            }
            assert!(
                Instant::now() < deadline,
                "engram-serve did not become ready in time"
            );
            thread::sleep(Duration::from_millis(20));
        }

        let err = root
            .remove(&model_key, &entry_id, true)
            .err()
            .expect("managed cache entry must remain leased while engram-serve is running")
            .to_string();
        assert!(err.contains("is leased"), "expected lease rejection, got: {err}");

        stop.store(true, Ordering::Release);
        srv_handle.join().unwrap().unwrap();
        root.remove(&model_key, &entry_id, true).unwrap();
    }

    #[test]
    fn f6_tampered_core_fails_before_binding_listen_socket() {
        let work = tempfile::tempdir().unwrap();
        let raw_dir = work.path().join("raw");
        let core_dir = work.path().join("core");
        let pub_path = work.path().join("publisher.json");
        write_signed_tp1_engram_core(
            &raw_dir,
            &core_dir,
            Some(&pub_path),
            "local-development",
            "local-development",
            true,
            [0x56; 32],
            4,
        );

        let weights_file = core_dir.join("engram/weights.safetensors");
        let mut bytes = fs::read(&weights_file).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        fs::write(&weights_file, &bytes).unwrap();

        let occupied = TcpListener::bind("127.0.0.1:0").unwrap();
        let occupied_addr = occupied.local_addr().unwrap();
        let stop = AtomicBool::new(false);
        let args = EngramServe {
            core: core_dir.join("model.safetensors"),
            listen: occupied_addr,
            storage: "ram".into(),
            tables: None,
            shards: None,
            deployment: None,
            tensor_parallel: None,
            max_connections: Some(NonZeroUsize::new(8).unwrap()),
            publisher_keys: vec![pub_path],
            trust_store: None,
            core_cache: None,
        };
        let err = run(args, &stop)
            .err()
            .expect("tampered core must fail verification before bind")
            .to_string();
        assert!(
            err.contains("payload content verification failed"),
            "expected verification failure before bind, got: {err}"
        );
        drop(occupied);
    }

    #[test]
    fn f7_remembered_publisher_matches_fingerprint_and_namespace_for_promoted_key() {
        let work = tempfile::tempdir().unwrap();
        let raw_dir = work.path().join("raw");
        let core_dir = work.path().join("core");
        let pub_other_ns_path = work.path().join("pub-other-ns.json");
        let trust_store_path = work.path().join("trust.toml");

        let (public_key, release_pub) = write_signed_tp1_engram_core(
            &raw_dir,
            &core_dir,
            None,
            "release-ns",
            "https://huggingface.co/release-ns/promoted-model",
            false,
            [0x88; 32],
            4,
        );
        let staging_pub = Publisher {
            name: "EngramServeTest".into(),
            namespace: "staging-ns".into(),
            public_key,
            development: false,
        };
        fs::write(
            &pub_other_ns_path,
            serde_json::to_vec(&vec![&staging_pub]).unwrap(),
        )
        .unwrap();
        let key_hex: String = public_key.iter().map(|b| format!("{b:02x}")).collect();
        let trust_toml = format!(
            "[[trusted]]\nfingerprint = {:?}\nnamespace = {:?}\npublic_key = {:?}\nname = {:?}\n",
            release_pub.fingerprint(),
            release_pub.namespace,
            key_hex,
            release_pub.name,
        );
        fs::write(&trust_store_path, trust_toml).unwrap();

        let stop = AtomicBool::new(false);
        let args = EngramServe {
            core: core_dir.join("model.safetensors"),
            listen: "127.0.0.1:0".parse().unwrap(),
            storage: "ram".into(),
            tables: None,
            shards: None,
            deployment: None,
            tensor_parallel: None,
            max_connections: Some(NonZeroUsize::new(8).unwrap()),
            publisher_keys: vec![pub_other_ns_path],
            trust_store: Some(trust_store_path),
            core_cache: None,
        };
        let (_path, _lease, _server, summary) = load_verified_server(&args, &stop).unwrap();
        assert_eq!((summary.tables, summary.shards), (1, 1));
    }

    fn run_fd_limit_child(mode: &str) {
        let exe = std::env::current_exe().unwrap();
        let output = std::process::Command::new(exe)
            .arg("--exact")
            .arg("engram_serve::tests::b8_fd_limit_child_entrypoint")
            .arg("--ignored")
            .arg("--nocapture")
            .env("FLARE_TEST_ENGRAM_FD_CHILD", mode)
            .output()
            .expect("spawn isolated FD limit child test");
        assert!(
            output.status.success(),
            "child mode={mode} failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    #[test]
    #[ignore]
    fn b8_fd_limit_child_entrypoint() {
        let Ok(mode) = std::env::var("FLARE_TEST_ENGRAM_FD_CHILD") else {
            return;
        };
        let mut lim = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        assert_eq!(unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim) }, 0);
        let max_finite_hard = if lim.rlim_max == libc::RLIM_INFINITY {
            128
        } else {
            (lim.rlim_max as u64).min(128)
        };

        let dir = tempfile::tempdir().unwrap();
        let raw_dir = dir.path().join("raw");
        let core_dir = dir.path().join("core");
        let pub_path = dir.path().join("pub.json");
        let _ = test_support::write_signed_tp1_engram_core(
            &raw_dir,
            &core_dir,
            Some(&pub_path),
            "local-development",
            "local-development",
            true,
            [0x44; 32],
            64,
        );
        let core_path = core_dir.join("model.safetensors");
        let stop = AtomicBool::new(false);

        match mode.as_str() {
            "equal_hard_reject_before_bind" | "low_soft_high_hard_reject_before_bind" => {
                let hard = max_finite_hard;
                let soft = if mode == "low_soft_high_hard_reject_before_bind" {
                    if hard < 96 {
                        return;
                    }
                    32
                } else {
                    hard
                };
                let new_lim = libc::rlimit {
                    rlim_cur: soft as libc::rlim_t,
                    rlim_max: hard as libc::rlim_t,
                };
                assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &new_lim) }, 0);

                let occupied = TcpListener::bind("127.0.0.1:0").unwrap();
                let occupied_addr = occupied.local_addr().unwrap();
                let impossible = (hard as usize) + 256;
                let args = EngramServe {
                    core: core_path,
                    listen: occupied_addr,
                    storage: "ram".into(),
                    tables: None,
                    shards: None,
                    deployment: None,
            tensor_parallel: None,
                    max_connections: Some(NonZeroUsize::new(impossible).unwrap()),
                    publisher_keys: vec![pub_path],
                    trust_store: None,
                    core_cache: None,
                };
                let err = run_reporting_addr(args, &stop, None)
                    .err()
                    .expect("impossible --max-connections must fail before bind")
                    .to_string();
                assert!(
                    err.contains("exceeds sustainable socket capacity"),
                    "mode={mode} soft={soft} hard={hard}: expected capacity rejection before AddrInUse, got: {err}"
                );
                drop(occupied);
            }
            "low_soft_raises_for_sustainable" => {
                if max_finite_hard < 96 {
                    return;
                }
                let hard = max_finite_hard;
                let soft = 32u64;
                let new_lim = libc::rlimit {
                    rlim_cur: soft as libc::rlim_t,
                    rlim_max: hard as libc::rlim_t,
                };
                assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &new_lim) }, 0);

                let args = EngramServe {
                    core: core_path,
                    listen: "127.0.0.1:0".parse().unwrap(),
                    storage: "ram".into(),
                    tables: None,
                    shards: None,
                    deployment: None,
            tensor_parallel: None,
                    max_connections: Some(NonZeroUsize::new(40).unwrap()),
                    publisher_keys: vec![pub_path],
                    trust_store: None,
                    core_cache: None,
                };
                let (_path, _lease, _server, summary) = load_verified_server(&args, &stop)
                    .expect("sustainable --max-connections above low soft limit must raise soft limit and succeed");
                assert_eq!(summary.max_connections, 40);
                let mut after = libc::rlimit {
                    rlim_cur: 0,
                    rlim_max: 0,
                };
                assert_eq!(unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut after) }, 0);
                assert!(
                    after.rlim_cur as u64 >= 40,
                    "soft FD limit must be raised to cover sustainable request, got {}",
                    after.rlim_cur
                );
            }
            other => panic!("unknown child mode {other}"),
        }
    }

    #[test]
    fn b2_explicit_impossible_max_connections_rejected_before_bind() {
        run_fd_limit_child("equal_hard_reject_before_bind");
        run_fd_limit_child("low_soft_high_hard_reject_before_bind");
    }

    #[test]
    fn b8_sustainable_max_connections_raises_low_soft_limit() {
        run_fd_limit_child("low_soft_raises_for_sustainable");
    }

    #[test]
    fn s1_deployment_id_selection_conflict_rejection_and_offline_trust_parity() {
        let dir = tempfile::tempdir().unwrap();
        let (core_dir, publisher, pub_file) =
            crate::distribution::tests::build_signed_two_deployment_tp2_engram_core(
                dir.path(),
                "s1-engram-serve-multi",
                [0x55; 32],
            );
        let core_path = core_dir.join("model.safetensors");
        let stop = AtomicBool::new(false);

        // 1. Multiple TP2 deployments without --deployment fail with an actionable error.
        let ambig = EngramServe {
            core: core_path.clone(),
            listen: "127.0.0.1:0".parse().unwrap(),
            storage: "ram".into(),
            tables: None,
            shards: None,
            deployment: None,
            tensor_parallel: Some(2),
            max_connections: Some(NonZeroUsize::new(4).unwrap()),
            publisher_keys: vec![pub_file.clone()],
            trust_store: None,
            core_cache: None,
        };
        let ambig_err = load_verified_server(&ambig, &stop).err().unwrap().to_string();
        assert!(ambig_err.contains("--deployment"), "{ambig_err}");

        // 2. Conflicting --deployment and --tensor-parallel are rejected explicitly.
        let conflict = EngramServe {
            core: core_path.clone(),
            listen: "127.0.0.1:0".parse().unwrap(),
            storage: "ram".into(),
            tables: None,
            shards: None,
            deployment: Some("sm120-tp2-b".into()),
            tensor_parallel: Some(4),
            max_connections: Some(NonZeroUsize::new(4).unwrap()),
            publisher_keys: vec![pub_file.clone()],
            trust_store: None,
            core_cache: None,
        };
        let conflict_err = load_verified_server(&conflict, &stop).err().unwrap().to_string();
        assert!(conflict_err.contains("conflicting with --tensor-parallel 4"), "{conflict_err}");

        // 3. Explicit --deployment selects one authenticated deployment from the multi-TP2 core.
        let selected = EngramServe {
            core: core_path.clone(),
            listen: "127.0.0.1:0".parse().unwrap(),
            storage: "ram".into(),
            tables: None,
            shards: None,
            deployment: Some("sm120-tp2-b".into()),
            tensor_parallel: Some(2),
            max_connections: Some(NonZeroUsize::new(4).unwrap()),
            publisher_keys: vec![pub_file.clone()],
            trust_store: None,
            core_cache: None,
        };
        let (_p, _l, _srv, summary) = load_verified_server(&selected, &stop).unwrap();
        assert_eq!((summary.tables, summary.shards), (1, 1));

        // 4. S2 offline-only remembered-key verification parity: removing explicit --publisher-keys
        //    and supplying only a locally remembered trust store verifies the signed core offline.
        let trust_store_path = dir.path().join("trust.toml");
        let key_hex: String = publisher.public_key.iter().map(|b| format!("{b:02x}")).collect();
        let remembered = format!(
            "[[trusted]]\nfingerprint = {:?}\nnamespace = {:?}\npublic_key = {:?}\nname = {:?}\n",
            publisher.fingerprint(),
            publisher.namespace,
            key_hex,
            publisher.name,
        );
        fs::write(&trust_store_path, remembered).unwrap();
        let offline_remembered = EngramServe {
            core: core_path,
            listen: "127.0.0.1:0".parse().unwrap(),
            storage: "ram".into(),
            tables: None,
            shards: None,
            deployment: Some("sm120-tp2-a".into()),
            tensor_parallel: None,
            max_connections: Some(NonZeroUsize::new(4).unwrap()),
            publisher_keys: vec![],
            trust_store: Some(trust_store_path),
            core_cache: None,
        };
        let (_p2, _l2, _srv2, summary2) = load_verified_server(&offline_remembered, &stop).unwrap();
        assert_eq!((summary2.tables, summary2.shards), (1, 1));
    }
}
