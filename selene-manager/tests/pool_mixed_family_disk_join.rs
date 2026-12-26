/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use flare_selene::{
    CacheGeometry, PageCopier, Result, SharedCopier,
    offload::{
        self, CopierFactory, PrefixCacheOffload, PrepareInputs, Startup,
        sharded::{join_peer, join_rank_zero},
    },
    pool::{Budget, PoolBuilder, PoolOffer, PoolOptions, pool_peer, pool_rank_zero},
    testing::{IdentityRegistrar, SimulatedGpu, geometry, ipv6_loopback_available},
};
use selene_manager::testing::Manager;
use std::{
    net::SocketAddr,
    path::PathBuf,
    sync::{Arc, mpsc},
    thread,
    time::Duration,
};

struct DirGuard(PathBuf);

impl Drop for DirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct TestCopiers;

impl CopierFactory for TestCopiers {
    fn mapped(
        &self,
        _: &[(usize, i32)],
        geo: Vec<CacheGeometry>,
        _: &flare_selene::slab::SlabPool,
    ) -> Result<SharedCopier> {
        let (copier, _) = SimulatedGpu::shared_mapped(&geo)?;
        Ok(copier)
    }

    fn unmapped(&self, _: &[(usize, i32)], geo: Vec<CacheGeometry>) -> Result<Box<dyn PageCopier>> {
        let (copier, _) = SimulatedGpu::new(&geo)?;
        Ok(Box::new(copier))
    }
}

fn unlimited() -> Budget {
    Budget {
        host: Ok(u64::MAX),
        devices: vec![(u64::MAX, false)],
    }
}

#[test]
fn mixed_ipv4_and_native_ipv6_pool_listener_completes_disk_join() {
    if !ipv6_loopback_available() {
        return;
    }

    let directory =
        DirGuard(flare_selene::testing::test_directory("pool", "mixed-family-disk-join").unwrap());
    let mut manager = Manager::new();
    manager.run();
    let pool_opts = PoolOptions::new(manager.address());
    let identity = [7; 32];
    let rank_geo = geometry(64, &[("kv", 4096)], 4096);
    let layout_fp = flare_selene::geometry::fingerprint(std::slice::from_ref(&rank_geo));

    let make_offer = |rank: usize| PoolOffer {
        enabled: true,
        identity,
        layout: layout_fp,
        codec_profile: None,
        rank,
        world: 3,
        gpu_uuid: [10 + rank as u8; 16],
    };

    let v4: SocketAddr = "127.0.0.1:42401".parse().unwrap();
    let native_v6: SocketAddr = "[::1]:42402".parse().unwrap();
    let addresses = [(v4, v4), (native_v6, native_v6)];

    // 1. Pool rendezvous with IPv4 rank 1 first and native IPv6 rank 2 second.
    let offer_records = vec![
        make_offer(0).encode().unwrap(),
        make_offer(1).encode().unwrap(),
        make_offer(2).encode().unwrap(),
    ];
    let (pool_tx1, pool_rx1) = mpsc::channel::<Vec<u8>>();
    let (pool_tx2, pool_rx2) = mpsc::channel::<Vec<u8>>();
    let (zero_peers, peer1_peers, peer2_peers) = thread::scope(|scope| {
        let recs1 = offer_records.clone();
        let recs2 = offer_records.clone();
        let h1 = scope.spawn(move || {
            pool_peer(make_offer(1), &recs1, || {
                Ok(vec![
                    pool_rx1.recv_timeout(Duration::from_secs(10)).unwrap(),
                ])
            })
            .unwrap()
            .unwrap()
        });
        let h2 = scope.spawn(move || {
            pool_peer(make_offer(2), &recs2, || {
                Ok(vec![
                    pool_rx2.recv_timeout(Duration::from_secs(10)).unwrap(),
                ])
            })
            .unwrap()
            .unwrap()
        });
        let z = pool_rank_zero(make_offer(0), &offer_records, &addresses, |offers| {
            pool_tx1.send(offers[1].clone()).unwrap();
            pool_tx2.send(offers[2].clone()).unwrap();
            Ok(())
        })
        .unwrap()
        .unwrap();
        (z, h1.join().unwrap(), h2.join().unwrap())
    });

    let handed_off = &zero_peers
        .listener
        .as_ref()
        .expect("rank zero must hand off its family-matched listeners")
        .0;
    let pool_v4_port = handed_off
        .v4_port()
        .expect("mixed-family handoff must include an IPv4 listener");
    let pool_v6_port = handed_off
        .v6_port()
        .expect("mixed-family handoff must include an IPv6 listener");

    // 2. Start pool + prepare disk-backed offload stores on all three ranks, passing the handed-off
    //    per-family pool listeners into rank zero's PreparedPool.
    let factory = Arc::new(TestCopiers);
    let make_offload = |rank: usize| PrefixCacheOffload {
        memory_bytes: Some(0),
        disk: Some(directory.0.join(format!("rank-{rank}"))),
        disk_limit: Some(1 << 20),
        pool: Some(pool_opts.clone()),
        drain_on_shutdown: Duration::from_secs(2),
        ..Default::default()
    };

    let start_peer = |rank: usize, peers| {
        let pool_opts = pool_opts.clone();
        let geo = rank_geo.clone();
        let opts = make_offload(rank);
        let factory = Arc::clone(&factory);
        thread::spawn(move || {
            let mut startup = Startup::default();
            startup
                .start_pool(
                    PoolBuilder {
                        options: &pool_opts,
                        identity,
                        geometry: std::slice::from_ref(&geo),
                        gpu_uuids: vec![[10 + rank as u8; 16]],
                        registration_context: rank,
                        budget: unlimited(),
                        peers: Some(peers),
                        disk: true,
                    },
                    Arc::new(IdentityRegistrar),
                    Ok,
                )
                .unwrap();
            let prep = offload::prepare_with_inputs(
                &opts,
                identity,
                vec![geo],
                vec![(rank, rank as i32)],
                PrepareInputs {
                    max_active: 4,
                    input_staging: 0,
                    shard: Some((rank, 3)),
                    integrated: false,
                    max_sequence_pages: None,
                },
                &IdentityRegistrar,
            )
            .unwrap();
            startup.attach(prep, factory.as_ref()).unwrap();
            startup
        })
    };

    let p1_init = start_peer(1, peer1_peers);
    let p2_init = start_peer(2, peer2_peers);

    let mut zero_startup = Startup::default();
    zero_startup
        .start_pool(
            PoolBuilder {
                options: &pool_opts,
                identity,
                geometry: std::slice::from_ref(&rank_geo),
                gpu_uuids: vec![[10; 16]],
                registration_context: 0,
                budget: unlimited(),
                peers: Some(zero_peers),
                disk: true,
            },
            Arc::new(IdentityRegistrar),
            Ok,
        )
        .unwrap();
    let zero_prep = offload::prepare_with_inputs(
        &make_offload(0),
        identity,
        vec![rank_geo.clone()],
        vec![(0, 0)],
        PrepareInputs {
            max_active: 4,
            input_staging: 0,
            shard: Some((0, 3)),
            integrated: false,
            max_sequence_pages: None,
        },
        &IdentityRegistrar,
    )
    .unwrap();
    zero_startup.attach(zero_prep, factory.as_ref()).unwrap();
    let peer1_startup = p1_init.join().unwrap();
    let peer2_startup = p2_init.join().unwrap();

    // 3. Complete sharded disk join reusing both handed-off per-family pool listeners for IPv4
    //    rank 1 and native IPv6 rank 2.
    let (offer1_tx, offer1_rx) = mpsc::channel::<Vec<u8>>();
    let (offer2_tx, offer2_rx) = mpsc::channel::<Vec<u8>>();
    let (rec1_tx, rec1_rx) = mpsc::channel::<Vec<u8>>();
    let (rec2_tx, rec2_rx) = mpsc::channel::<Vec<u8>>();
    let (all1_tx, all1_rx) = mpsc::channel::<Vec<Vec<u8>>>();
    let (all2_tx, all2_rx) = mpsc::channel::<Vec<Vec<u8>>>();

    let (summary, svc1, svc2) = thread::scope(|scope| {
        let f1 = Arc::clone(&factory);
        let f2 = Arc::clone(&factory);
        let s1 = peer1_startup.shared();
        let s2 = peer2_startup.shared();
        let h1 = scope.spawn(move || {
            join_peer(s1, 1, f1.as_ref(), |record| {
                rec1_tx.send(record.to_vec()).unwrap();
                let offer = offer1_rx.recv_timeout(Duration::from_secs(10)).unwrap();
                let peers = all1_rx.recv_timeout(Duration::from_secs(10)).unwrap();
                let mut records = vec![offer];
                records.extend(peers);
                Ok(records)
            })
            .unwrap()
            .unwrap()
        });
        let h2 = scope.spawn(move || {
            join_peer(s2, 2, f2.as_ref(), |record| {
                rec2_tx.send(record.to_vec()).unwrap();
                let offer = offer2_rx.recv_timeout(Duration::from_secs(10)).unwrap();
                let peers = all2_rx.recv_timeout(Duration::from_secs(10)).unwrap();
                let mut records = vec![offer];
                records.extend(peers);
                Ok(records)
            })
            .unwrap()
            .unwrap()
        });
        let summary = join_rank_zero(zero_startup.shared(), &addresses, |mut offers| {
            let r1 = rec1_rx.recv_timeout(Duration::from_secs(10)).unwrap();
            let r2 = rec2_rx.recv_timeout(Duration::from_secs(10)).unwrap();
            let o2 = offers.remove(2);
            let o1 = offers.remove(1);
            // Verify sharded disk join reused the handed-off per-family pool listener ports for
            // both the IPv4 peer (rank 1) and the native-IPv6 peer (rank 2).
            let expected_v4 = format!("127.0.0.1:{pool_v4_port}");
            let expected_v6 = format!("[::1]:{pool_v6_port}");
            assert!(
                o1.windows(expected_v4.len())
                    .any(|w| w == expected_v4.as_bytes()),
                "rank 1 disk offer did not advertise handed-off IPv4 port {pool_v4_port}"
            );
            assert!(
                o2.windows(expected_v6.len())
                    .any(|w| w == expected_v6.as_bytes()),
                "rank 2 disk offer did not advertise handed-off IPv6 port {pool_v6_port}"
            );
            offer1_tx.send(o1).unwrap();
            offer2_tx.send(o2).unwrap();
            all1_tx.send(vec![r1.clone(), r2.clone()]).unwrap();
            all2_tx.send(vec![r1.clone(), r2.clone()]).unwrap();
            Ok(vec![Vec::new(), r1, r2])
        })
        .unwrap()
        .unwrap();
        (summary, h1.join().unwrap(), h2.join().unwrap())
    });

    assert!(
        summary.contains("0 of 0 records on every rank"),
        "{summary}"
    );
    let zero_binding = zero_startup.binding(0).unwrap();
    let mut store = offload::open(zero_binding.take().unwrap(), factory.as_ref()).unwrap();
    store.close().unwrap();
    svc1.join().unwrap();
    svc2.join().unwrap();
}
