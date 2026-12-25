/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pool protocol over the network listener: sessions without shared memory, TLS, RDMA
//! and the startup warnings. What moves bytes over the data channel is in `pool_channel`.

mod support;

use selene_manager::proto::v2::{self, client_message as c, server_message::M};
use std::{
    path::PathBuf,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};
use support::{
    net::{Net, free_address},
    pool::{self, Ident, Pool, Session, chain, saved},
};
use tonic::transport::{Certificate, ClientTlsConfig, Endpoint};

async fn open(pool: &mut Pool, name: &str) -> Session {
    let mut session = pool.open(&Ident::new(name)).await;
    assert_eq!(session.opened.status, v2::OpenStatus::OpenOk as i32);
    session.snapshot(vec![]).await;
    session
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn h6_a_tcp_session_has_no_shared_memory_and_serves_exports_over_the_data_channel() {
    let net = Net::start(|_| {});
    let unix = net.unix().await;
    assert!(unix.hello.shared_memory.is_some());
    let mut tcp = net.tcp().await;
    assert!(
        tcp.hello.shared_memory.is_none(),
        "no shared memory over TCP"
    );
    assert_eq!(tcp.hello.encryption, v2::Encryption::Plaintext as i32);
    assert_eq!(
        tcp.hello.data_transports,
        vec![v2::DataTransport::Tcp as i32]
    );
    let session = tcp.open(&Ident::new("remote")).await;
    assert_eq!(
        session.opened.export_slots, 2,
        "an instance without shared memory is a source whose windows are relayed"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn l4_and_a22_remote_sessions_see_the_managers_records_as_level_five_and_instances_through_the_relay()
 {
    let net = Net::start(|_| {});
    let mut unix = net.unix().await;
    // A same-host source with shared memory, and a record in the manager's store.
    let mut source = open(&mut unix, "source").await;
    source
        .notices(
            chain(&[1024], v2::Tier::Dram)
                .into_iter()
                .map(saved)
                .collect(),
        )
        .await;
    let mut writer = open(&mut unix, "writer").await;
    let record = support::key(2048);
    match writer
        .put_record(1, support::key(1024), None, pool::Damage::default())
        .await
    {
        pool::PutResult::Stored(_) => {}
        other => panic!("{other:?}"),
    }
    let _ = record;
    // Same host: the manager's DRAM is level 3.
    let mut near = open(&mut unix, "near").await;
    let local = near.manager_candidate(1, 1024).await;
    assert_eq!(local.level, v2::Level::HostDram as i32);
    // Another host: every manager record is level 5, and an instance's records are offered
    // too, relayed through the manager.
    let mut tcp = net.tcp().await;
    let mut far = open(&mut tcp, "far").await;
    let remote = far.manager_candidate(2, 1024).await;
    assert_eq!(remote.level, v2::Level::RemoteNvme as i32);
    assert!(remote.source.as_ref().unwrap().instance_id.is_empty());
    let reply = far.lookup(3, 1024, 0).await;
    assert!(
        reply.candidates.iter().any(|candidate| candidate
            .source
            .as_ref()
            .is_some_and(|source| !source.instance_id.is_empty())),
        "the same-host instance's record is offered to the remote session"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_remote_session_cannot_use_shared_windows() {
    let net = Net::start(|_| {});
    let mut tcp = net.tcp().await;
    let mut far = open(&mut tcp, "far").await;
    let claim = v2::Claim {
        claim_id: 1,
        source: Some(v2::SourceRef::default()),
        tier: v2::Tier::Dram as i32,
        key: Some(pool::pkey(1024)),
        begin_tokens: 0,
        want_row: true,
        mode: v2::CopyMode::SharedWindows as i32,
        deadline_ms: 0,
    };
    far.claim(claim).await;
    assert_eq!(
        far.claim_terminal(1).await.reason,
        v2::ClaimReason::InvalidClaim as i32
    );
    // The same for a put, with the reason in the detail.
    far.send(c::M::PutBegin(v2::PutBegin {
        ancestor_keys: Vec::new(),
        put_id: 1,
        key: Some(pool::pkey(1024)),
        chain_pages: 16,
        capture_role: Default::default(),
        child_paths: 0,
        descendant_row: false,
        next_child: None,
        row: true,
        has_published_parent: false,
        published_parent: None,
        bucket: vec![4; 16],
        published_tail_pages: 16,
        mode: v2::CopyMode::SharedWindows as i32,
        packed: None,
    }))
    .await;
    let refused = far
        .take(|m| match m {
            M::PutRefused(refused) if refused.put_id == 1 => Some(refused.clone()),
            _ => None,
        })
        .await;
    assert_eq!(refused.reason, v2::Reason::Invalid as i32);
    assert!(
        refused.detail.contains("shared windows"),
        "{}",
        refused.detail
    );
}

/// A self-signed certificate for `localhost`, as PEM files in `dir`.
fn certificate(dir: &std::path::Path) -> (PathBuf, PathBuf, String) {
    let generated = selene_manager::testing::certificate();
    let cert = dir.join("server.pem");
    let key = dir.join("server-key.pem");
    let pem = generated.cert.pem();
    std::fs::write(&cert, &pem).unwrap();
    std::fs::write(&key, generated.signing_key.serialize_pem()).unwrap();
    (cert, key, pem)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn h4_a_tls_manager_declares_tls_and_offers_no_rdma() {
    let dir = std::env::temp_dir().join(format!("selene-tls-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (cert, key, pem) = certificate(&dir);
    let net = Net::start(|config| {
        config.tls_cert = Some(cert.clone());
        config.tls_key = Some(key.clone());
    });
    // A stalled TLS handshake must not block another client's session.
    let _idle = tokio::net::TcpStream::connect(net.address).await.unwrap();
    let channel = Endpoint::from_shared(format!("https://localhost:{}", net.address.port()))
        .unwrap()
        .connect_timeout(Duration::from_secs(2))
        .tls_config(
            ClientTlsConfig::new()
                .ca_certificate(Certificate::from_pem(pem.clone()))
                .domain_name("localhost"),
        )
        .unwrap()
        .connect()
        .await
        .expect("a client with the manager's CA connects");
    let mut tls = Pool::over(channel, &net.socket).await;
    assert_eq!(tls.hello.encryption, v2::Encryption::Tls as i32);
    assert!(
        !tls.hello
            .data_transports
            .contains(&(v2::DataTransport::Rdma as i32)),
        "RDMA is never offered by a TLS manager"
    );
    let session = tls.open(&Ident::new("far")).await;
    assert_eq!(session.opened.status, v2::OpenStatus::OpenOk as i32);
    // A client that does not hold the manager's CA is refused before any call.
    let other = selene_manager::testing::certificate();
    let refused = Endpoint::from_shared(format!("https://localhost:{}", net.address.port()))
        .unwrap()
        .tls_config(
            ClientTlsConfig::new()
                .ca_certificate(Certificate::from_pem(other.cert.pem()))
                .domain_name("localhost"),
        )
        .unwrap()
        .connect()
        .await;
    assert!(
        refused.is_err(),
        "a manager whose certificate the client does not trust"
    );
    let _ = std::fs::remove_dir_all(dir);
}

fn selene(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_selene"))
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .unwrap()
}

#[test]
fn rdma_with_tls_is_refused_at_startup_with_the_reason() {
    let dir = std::env::temp_dir().join(format!("selene-rdma-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (cert, key, _) = certificate(&dir);
    let socket = dir.join("run/m.sock");
    let output = selene(&[
        "--socket",
        socket.to_str().unwrap(),
        "--memory",
        "8M",
        "--staging",
        "8M",
        "--listen",
        "127.0.0.1:0",
        "--rdma",
        "--tls-cert",
        cert.to_str().unwrap(),
        "--tls-key",
        key.to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    let text = String::from_utf8_lossy(&output.stderr);
    if cfg!(feature = "rdma") {
        assert!(text.contains("not encrypted"), "{text}");
    } else {
        assert!(text.contains("`rdma` feature"), "{text}");
    }
    assert!(!socket.exists(), "nothing was started");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn startup_names_each_option_that_widens_the_exposure() {
    let dir = std::env::temp_dir().join(format!("selene-warn-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let socket = dir.join("run/m.sock");
    let address = free_address();
    let name = support::instance_name("warn");
    let _shm = support::ShmCleanup::new(&name, &socket);
    let child = Command::new(env!("CARGO_BIN_EXE_selene"))
        .args([
            "--name",
            &name,
            "--socket",
            socket.to_str().unwrap(),
            "--memory",
            "8M",
            "--staging",
            "8M",
            "--listen",
            &address.to_string(),
            "--listen-data",
            &free_address().to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(60);
    while !socket.exists() {
        assert!(Instant::now() < deadline, "the manager never started");
        thread::sleep(Duration::from_millis(20));
    }
    // The warning is printed while the manager starts up; stop it only once it has been
    // seen (or give up with what was printed), not when the socket first appears.
    let mut child = child;
    let stderr = child.stderr.take().unwrap();
    let (lines, seen) = std::sync::mpsc::channel();
    thread::spawn(move || {
        use std::io::BufRead;
        for line in std::io::BufReader::new(stderr)
            .lines()
            .map_while(|l| l.ok())
        {
            if lines.send(line).is_err() {
                return;
            }
        }
    });
    let mut text = String::new();
    let deadline = Instant::now() + Duration::from_secs(60);
    while !(text.contains("warning: network listening enabled on") && text.contains("plaintext"))
        && Instant::now() < deadline
    {
        if let Ok(line) = seen.recv_timeout(Duration::from_millis(100)) {
            text.push_str(&line);
            text.push('\n');
        }
    }
    unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
    let _ = child.wait();
    while let Ok(line) = seen.recv_timeout(Duration::from_millis(200)) {
        text.push_str(&line);
        text.push('\n');
    }
    assert!(
        text.contains("warning: network listening enabled on") && text.contains("plaintext"),
        "{text}"
    );
    assert!(!text.contains("RDMA"), "{text}");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn mtls_authenticates_control_and_data_channels_and_fast_fails_unauthenticated_clients() {
    use flare_selene::{
        History, PageId, StateSlotId,
        geometry::fingerprint,
        plan::{self, Identity, Request},
        pool::{
            FetchPart, LookupState, PoolAddress, PoolClient, PoolConfig, PoolEvent, PoolFetch,
            PoolOptions, PoolStatus, PutOutcome, PutRequest, PutSource, Roots,
        },
        record::checksum,
        shared::Scope,
        testing::{IdentityRegistrar, RecordBytes, SimulatedGpu, TestHistory, geometry},
    };
    use selene_manager::testing::wait;
    use std::sync::Arc;

    let bundle = selene_manager::testing::mtls_bundle();
    let dir = std::env::temp_dir().join(format!("selene-mtls-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ca = dir.join("ca.pem");
    let srv_cert = dir.join("server.pem");
    let srv_key = dir.join("server.key");
    let cli_cert = dir.join("client.pem");
    let cli_key = dir.join("client.key");
    let bad_cert = dir.join("bad.pem");
    let bad_key = dir.join("bad.key");
    std::fs::write(&ca, &bundle.ca_pem).unwrap();
    std::fs::write(&srv_cert, &bundle.server_cert_pem).unwrap();
    std::fs::write(&srv_key, &bundle.server_key_pem).unwrap();
    std::fs::write(&cli_cert, &bundle.client_cert_pem).unwrap();
    std::fs::write(&cli_key, &bundle.client_key_pem).unwrap();
    std::fs::write(&bad_cert, &bundle.untrusted_client_cert_pem).unwrap();
    std::fs::write(&bad_key, &bundle.untrusted_client_key_pem).unwrap();

    let net = Net::start(|config| {
        config.tls_cert = Some(srv_cert.clone());
        config.tls_key = Some(srv_key.clone());
        config.tls_client_ca = Some(ca.clone());
    });
    let tls_addr = format!("tls:localhost:{}", net.address.port());

    // 1. Client without a client certificate fails fast (not a 30s retry loop).
    let no_cert_opts = PoolOptions {
        address: tls_addr.clone(),
        ca: Some(ca.clone()),
        cert: None,
        key: None,
        token_file: None,
    };
    let start = Instant::now();
    let err = no_cert_opts.reach(Duration::from_secs(10)).unwrap_err();
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "missing client cert must fail fast, took {:?}: {err}",
        start.elapsed()
    );

    // 2. Client with an untrusted client certificate also fails fast.
    let bad_cert_opts = PoolOptions {
        address: tls_addr.clone(),
        ca: Some(ca.clone()),
        cert: Some(bad_cert),
        key: Some(bad_key),
        token_file: None,
    };
    let start = Instant::now();
    let err = bad_cert_opts.reach(Duration::from_secs(10)).unwrap_err();
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "untrusted client cert must fail fast, took {:?}: {err}",
        start.elapsed()
    );

    // 3. Legitimate client with CA-signed cert connects immediately (failed handshakes did not
    //    stall tonic's accept loop) and performs a full Put + Get over the mTLS data channel.
    let good_opts = PoolOptions {
        address: tls_addr.clone(),
        ca: Some(ca.clone()),
        cert: Some(cli_cert.clone()),
        key: Some(cli_key.clone()),
        token_file: None,
    };
    good_opts.reach(Duration::from_secs(5)).unwrap();

    let geo = vec![geometry(16, &[("kv", 8192)], 4096)];
    let scope = Scope::new([7; 32], fingerprint(&geo), &geo).unwrap();
    let make_client = |address: PoolAddress, with_tls: bool, gpu: u8| {
        let (copier, memory) = SimulatedGpu::shared(&geo).unwrap();
        let client = PoolClient::start(
            PoolConfig {
                address,
                ca: with_tls.then(|| ca.clone()),
                cert: with_tls.then(|| cli_cert.clone()),
                key: with_tls.then(|| cli_key.clone()),
                token_file: None,
                scope: scope.clone(),
                gpu_uuids: vec![[gpu; 16]],
                export_slots: 2,
                claim_slots: 2,
                registration_context: 0,
                approve: None,
            },
            None,
            copier,
            Arc::new(IdentityRegistrar),
            Roots::System,
            Duration::from_secs(10),
        )
        .unwrap();
        wait("client ready", || client.status() == PoolStatus::Ready);
        (client, memory)
    };

    let tls_pool_addr = PoolAddress::Tcp(format!("localhost:{}", net.address.port()));
    let (mut writer, _wmem) = make_client(tls_pool_addr.clone(), true, 1);
    let mut history = TestHistory::new([7; 32]);
    history.append(&(0..64u32).collect::<Vec<_>>(), &[]).unwrap();
    let key = history.key_at(64).unwrap();
    let pages = 4usize;
    let payload: Vec<u8> = (0..pages * 8192 + 4096)
        .map(|i| (i.wrapping_mul(17) + 3) as u8)
        .collect();
    let page_sums: Vec<u64> = (0..pages)
        .map(|p| checksum(&payload[p * 8192..(p + 1) * 8192]))
        .collect();
    let row_sum = checksum(&payload[pages * 8192..]);
    let put_id = writer
        .put(PutRequest {
            ancestor_keys: Vec::new(),
            key,
            parent: None,
            bucket: history.bucket_at(key.consumed_tokens).unwrap(),
            chain_pages: pages as u64,
            tail_pages: pages as u64,
            capture_role: Default::default(),
            child_paths: 0,
            descendant_row: false,
            next_child: None,
            row: true,
            packed: None,
            source: PutSource::Host(Box::new(RecordBytes {
                data: payload.clone(),
                sums: page_sums,
                row: row_sum,
                page_bytes: 8192,
                row_bytes: 4096,
            })),
        })
        .unwrap();
    let mut events = Vec::new();
    wait("mTLS put stored", || {
        writer.poll(&mut events).unwrap();
        events.iter().any(|e| {
            matches!(
                e,
                PoolEvent::Put {
                    id,
                    outcome: PutOutcome::Stored { .. }
                } if *id == put_id
            )
        })
    });

    // 4. Both another mTLS network client and a local Unix client (without client cert) fetch it.
    let (mut remote_reader, rmem) = make_client(tls_pool_addr, true, 2);
    let (mut unix_reader, umem) = make_client(PoolAddress::Unix(net.socket.clone()), false, 3);
    for (label, reader, mem) in [
        ("mTLS reader", &mut remote_reader, &rmem),
        ("Unix reader", &mut unix_reader, &umem),
    ] {
        let ticket = reader.begin_lookup(&history, 0);
        wait(label, || !matches!(ticket.state(), LookupState::Pending));
        let LookupState::Ready(answer) = ticket.state() else {
            panic!("{label}: expected lookup answer");
        };
        let req = Request {
            history: &history,
            identity: &Identity {
                model: [7; 32],
                layout: fingerprint(&geo),
            },
            page_tokens: 16,
            resident: 0,
            before: u64::MAX,
        };
        let plan = plan::plan(&req, &answer.plan_candidates()).expect("a plan");
        let part = plan.part.clone();
        let candidate = answer
            .candidates
            .iter()
            .find(|c| c.plan.source == part.source)
            .unwrap()
            .clone();
        reader
            .fetch(PoolFetch {
                id: 1,
                page_tokens: 16,
                part: FetchPart {
                    candidate,
                    part,
                    pages: (0..pages as u32).map(PageId).collect(),
                    slot: Some(StateSlotId(0)),
                },
            })
            .unwrap();
        let mut fevents = Vec::new();
        wait(label, || {
            reader.poll(&mut fevents).unwrap();
            fevents.iter().any(|e| {
                matches!(e, PoolEvent::Fetched { id: 1, result, .. } if result.is_ok())
            })
        });
        let gpu_pages = mem.pages.lock().unwrap();
        for p in 0..pages {
            assert_eq!(
                gpu_pages[&(p as u32)],
                payload[p * 8192..(p + 1) * 8192],
                "{label} page {p}"
            );
        }
        assert_eq!(
            mem.rows.lock().unwrap()[&0],
            payload[pages * 8192..],
            "{label} row"
        );
    }

    writer.close().unwrap();
    remote_reader.close().unwrap();
    unix_reader.close().unwrap();
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn bearer_token_authenticates_tcp_and_tls_clients_and_ranks_while_exempting_unix() {
    use flare_selene::{
        geometry::fingerprint,
        pool::{
            AgentConfig, PoolAddress, PoolClient, PoolConfig, PoolOptions, PoolStatus, RankAgent,
            Roots, rank::memory_links,
        },
        shared::Scope,
        testing::{IdentityRegistrar, SimulatedGpu, geometry},
    };
    use selene_manager::testing::wait;
    use std::sync::Arc;

    let dir = std::env::temp_dir().join(format!("selene-token-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let good_token = dir.join("good.token");
    let wrong_token = dir.join("wrong.token");
    std::fs::write(&good_token, "correct-horse-battery-staple\n").unwrap();
    std::fs::write(&wrong_token, "wrong-secret\n").unwrap();
    let (srv_cert, srv_key, srv_pem) = certificate(&dir);
    let ca_file = dir.join("ca.pem");
    std::fs::write(&ca_file, srv_pem).unwrap();

    for use_tls in [false, true] {
        let net = Net::start(|config| {
            config.auth_token_file = Some(good_token.clone());
            if use_tls {
                config.tls_cert = Some(srv_cert.clone());
                config.tls_key = Some(srv_key.clone());
            }
        });
        let (addr, pool_addr) = if use_tls {
            (
                format!("tls:localhost:{}", net.address.port()),
                PoolAddress::Tcp(format!("localhost:{}", net.address.port())),
            )
        } else {
            (
                net.address.to_string(),
                PoolAddress::TcpPlaintext(net.address.to_string()),
            )
        };
        let ca = use_tls.then(|| ca_file.clone());

        // Missing token fails fast with Unauthenticated.
        let start = Instant::now();
        let err = PoolOptions {
            address: addr.clone(),
            ca: ca.clone(),
            cert: None,
            key: None,
            token_file: None,
        }
        .reach(Duration::from_secs(10))
        .unwrap_err()
        .to_string();
        assert!(start.elapsed() < Duration::from_secs(5), "{err}");
        assert!(err.contains("--prefix-cache-pool-token-file"), "{err}");

        // Wrong token fails fast with Unauthenticated.
        let start = Instant::now();
        let err = PoolOptions {
            address: addr.clone(),
            ca: ca.clone(),
            cert: None,
            key: None,
            token_file: Some(wrong_token.clone()),
        }
        .reach(Duration::from_secs(10))
        .unwrap_err()
        .to_string();
        assert!(start.elapsed() < Duration::from_secs(5), "{err}");
        assert!(err.contains("--prefix-cache-pool-token-file"), "{err}");

        // Valid token succeeds on probe, PoolClient, and multi-rank RankAgent.
        PoolOptions {
            address: addr.clone(),
            ca: ca.clone(),
            cert: None,
            key: None,
            token_file: Some(good_token.clone()),
        }
        .reach(Duration::from_secs(5))
        .unwrap();

        let local_geo = geometry(16, &[("kv", 8192)], 4096);
        let tp2_geo = vec![local_geo.clone(), local_geo.clone()];
        let scope = Scope::new([8; 32], fingerprint(&tp2_geo), &tp2_geo).unwrap();
        let (zero_link, peer_link) = memory_links();
        let (copier0, _m0) = SimulatedGpu::shared(&[local_geo.clone()]).unwrap();
        let (copier1, _m1) = SimulatedGpu::shared(&[local_geo.clone()]).unwrap();

        // RankAgent with wrong token fails fast.
        let (_bad_zero, bad_peer) = memory_links();
        let (bad_copier, _bm) = SimulatedGpu::shared(&[local_geo.clone()]).unwrap();
        let start = Instant::now();
        let bad_agent = RankAgent::start(AgentConfig {
            address: pool_addr.clone(),
            ca: ca.clone(),
            cert: None,
            key: None,
            token_file: Some(wrong_token.clone()),
            scope: scope.clone(),
            rank: 1,
            world: 2,
            link: bad_peer,
            copier: bad_copier,
            registrar: Arc::new(IdentityRegistrar),
            registration_context: 0,
            gpu_uuid: [9; 16],
            records: None,
            approve: None,
        });
        assert!(bad_agent.is_err());
        assert!(start.elapsed() < Duration::from_secs(5));

        // Valid rank 0 + rank 1 attach over network with bearer token.
        let agent_addr = pool_addr.clone();
        let agent_ca = ca.clone();
        let agent_tok = good_token.clone();
        let agent_scope = scope.clone();
        let agent_thread = thread::spawn(move || {
            RankAgent::start(AgentConfig {
                address: agent_addr,
                ca: agent_ca,
                cert: None,
                key: None,
                token_file: Some(agent_tok),
                scope: agent_scope,
                rank: 1,
                world: 2,
                link: peer_link,
                copier: copier1,
                registrar: Arc::new(IdentityRegistrar),
                registration_context: 0,
                gpu_uuid: [2; 16],
                records: None,
                approve: None,
            })
        });
        let mut rank0 = PoolClient::start(
            PoolConfig {
                address: pool_addr,
                ca: ca.clone(),
                cert: None,
                key: None,
                token_file: Some(good_token.clone()),
                scope: scope.clone(),
                gpu_uuids: vec![[1; 16], [2; 16]],
                export_slots: 2,
                claim_slots: 2,
                registration_context: 0,
                approve: None,
            },
            Some(vec![zero_link]),
            copier0,
            Arc::new(IdentityRegistrar),
            Roots::System,
            Duration::from_secs(10),
        )
        .unwrap();
        let mut agent = agent_thread.join().unwrap().unwrap();
        wait("rank0 ready", || rank0.status() == PoolStatus::Ready);
        wait("agent ready", || agent.status() == PoolStatus::Ready);
        agent.close().unwrap();
        rank0.close().unwrap();

        // Unix-socket peer connects without any token.
        PoolOptions::new(format!("unix:{}", net.socket.display()))
            .reach(Duration::from_secs(5))
            .unwrap();
    }

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn mtls_and_bearer_token_together_require_both_credentials() {
    use flare_selene::pool::PoolOptions;

    let bundle = selene_manager::testing::mtls_bundle();
    let dir = std::env::temp_dir().join(format!("selene-both-auth-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ca = dir.join("ca.pem");
    let srv_cert = dir.join("server.pem");
    let srv_key = dir.join("server.key");
    let cli_cert = dir.join("client.pem");
    let cli_key = dir.join("client.key");
    let token = dir.join("pool.token");
    std::fs::write(&ca, &bundle.ca_pem).unwrap();
    std::fs::write(&srv_cert, &bundle.server_cert_pem).unwrap();
    std::fs::write(&srv_key, &bundle.server_key_pem).unwrap();
    std::fs::write(&cli_cert, &bundle.client_cert_pem).unwrap();
    std::fs::write(&cli_key, &bundle.client_key_pem).unwrap();
    std::fs::write(&token, "combined-auth-secret\n").unwrap();

    let net = Net::start(|config| {
        config.tls_cert = Some(srv_cert.clone());
        config.tls_key = Some(srv_key.clone());
        config.tls_client_ca = Some(ca.clone());
        config.auth_token_file = Some(token.clone());
    });
    let tls_addr = format!("tls:localhost:{}", net.address.port());

    // Valid client cert without token -> rejected.
    let err = PoolOptions {
        address: tls_addr.clone(),
        ca: Some(ca.clone()),
        cert: Some(cli_cert.clone()),
        key: Some(cli_key.clone()),
        token_file: None,
    }
    .reach(Duration::from_secs(10))
    .unwrap_err()
    .to_string();
    assert!(err.contains("--prefix-cache-pool-token-file"), "{err}");

    // Valid token without client cert -> rejected.
    assert!(
        PoolOptions {
            address: tls_addr.clone(),
            ca: Some(ca.clone()),
            cert: None,
            key: None,
            token_file: Some(token.clone()),
        }
        .reach(Duration::from_secs(10))
        .is_err()
    );

    // Both valid client cert and valid token -> succeeds.
    PoolOptions {
        address: tls_addr,
        ca: Some(ca),
        cert: Some(cli_cert),
        key: Some(cli_key),
        token_file: Some(token),
    }
    .reach(Duration::from_secs(5))
    .unwrap();

    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unauthenticated_network_peer_cannot_supersede_a_live_unix_session() {
    let dir = std::env::temp_dir().join(format!("selene-replay-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let token = dir.join("pool.token");
    std::fs::write(&token, "replay-guard-secret\n").unwrap();

    let net = Net::start(|config| {
        config.auth_token_file = Some(token.clone());
    });
    let mut unix = net.unix().await;
    let ident = Ident::new("local-worker");
    let mut local = unix.open(&ident).await;
    assert_eq!(local.opened.status, v2::OpenStatus::OpenOk as i32);
    local.snapshot(vec![]).await;

    // An unauthenticated network peer sending a populated OpenSession replaying the exact
    // same instance_id is rejected at gRPC auth before reaching Core::open.
    let deadline = Duration::from_secs(5);
    let channel = Endpoint::from_shared(format!("http://{}", net.address))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = v2::pool_client::PoolClient::new(channel);
    let (tx, rx) = tokio::sync::mpsc::channel(4);
    tx.send(v2::ClientMessage {
        header: None,
        m: Some(c::M::Open(v2::OpenSession {
            manager_incarnation: unix.hello.manager_incarnation,
            instance_id: ident.instance_id.to_vec(),
            scope: Some(pool::scope()),
            process_nonce: [0x99; 16].to_vec(),
            export_slots: 2,
            claim_slots: 2,
            rank_secret: Vec::new(),
            codec: None,
        })),
    })
    .await
    .unwrap();
    drop(tx);
    let err = tokio::time::timeout(
        deadline,
        client.session(tokio_stream::wrappers::ReceiverStream::new(rx)),
    )
    .await
    .expect("unauthenticated Session must reject promptly")
    .unwrap_err();
    assert_eq!(err.code(), tonic::Code::Unauthenticated, "{err}");

    // The original Unix session is still open and serves lookups cleanly.
    let reply = local.lookup(1, 1024, 0).await;
    assert_eq!(reply.lookup_id, 1);

    // Unauthenticated Hello and populated Rank RPCs are equally rejected within the deadline.
    let err = tokio::time::timeout(deadline, client.hello(v2::HelloRequest { protocol: 2 }))
        .await
        .expect("unauthenticated Hello must reject promptly")
        .unwrap_err();
    assert_eq!(err.code(), tonic::Code::Unauthenticated, "{err}");

    let (rtx, rrx) = tokio::sync::mpsc::channel(4);
    rtx.send(v2::RankClientMessage {
        m: Some(v2::rank_client_message::M::Attach(v2::RankAttach {
            manager_incarnation: unix.hello.manager_incarnation,
            instance_id: ident.instance_id.to_vec(),
            rank0_nonce: ident.nonce.to_vec(),
            rank: 1,
            agent_nonce: [0x77; 16].to_vec(),
            rank_secret: Vec::new(),
            codec: None,
        })),
    })
    .await
    .unwrap();
    drop(rtx);
    let err = tokio::time::timeout(
        deadline,
        client.rank(tokio_stream::wrappers::ReceiverStream::new(rrx)),
    )
    .await
    .expect("unauthenticated Rank must reject promptly")
    .unwrap_err();
    assert_eq!(err.code(), tonic::Code::Unauthenticated, "{err}");

    let _ = std::fs::remove_dir_all(dir);
}
