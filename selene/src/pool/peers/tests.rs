/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::testing::ipv6_loopback_available;
use std::io::Write;
use std::net::{IpAddr, Ipv4Addr, TcpListener};

fn offer(rank: usize, enabled: bool) -> PoolOffer {
    PoolOffer {
        enabled,
        identity: [3; 32],
        layout: [4; 16],
        codec_profile: None,
        rank,
        world: 2,
        gpu_uuid: [rank as u8 + 1; 16],
    }
}

#[test]
fn pool_agreement_checks_identity_layout_world_and_rank_bindings() {
    let zero = offer(0, true);
    let peer = offer(1, true);
    // Uncompressed offers omit the trailing codec profile bytes to stay wire-identical to legacy peers.
    assert_eq!(zero.encode().unwrap().len(), 1 + 32 + 16 + 4 + 4 + 16);
    let good = vec![zero.encode().unwrap(), peer.encode().unwrap()];
    assert_eq!(
        zero.agreement(&good).unwrap().unwrap(),
        vec![[1; 16], [2; 16]]
    );
    let with_codec = |rank| PoolOffer {
        codec_profile: Some([7; 32]),
        ..offer(rank, true)
    };
    assert_eq!(
        with_codec(0).encode().unwrap().len(),
        1 + 32 + 16 + 4 + 4 + 16 + 1 + 32
    );
    let good_codec = vec![
        with_codec(0).encode().unwrap(),
        with_codec(1).encode().unwrap(),
    ];
    assert_eq!(
        with_codec(0).agreement(&good_codec).unwrap().unwrap(),
        vec![[1; 16], [2; 16]]
    );
    for bad in [
        PoolOffer {
            enabled: false,
            ..peer.clone()
        },
        PoolOffer {
            identity: [9; 32],
            ..peer.clone()
        },
        PoolOffer {
            layout: [9; 16],
            ..peer.clone()
        },
        PoolOffer {
            codec_profile: Some([7; 32]),
            ..peer.clone()
        },
        PoolOffer {
            rank: 0,
            ..peer.clone()
        },
        PoolOffer {
            world: 3,
            ..peer.clone()
        },
    ] {
        assert!(
            zero.agreement(&[zero.encode().unwrap(), bad.encode().unwrap()])
                .is_err()
        );
        assert!(bad.agreement(&good).is_err());
    }
}

fn connected() -> (TcpStream, TcpStream) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    (client, listener.accept().unwrap().0)
}

fn ranks(enabled: bool) -> (Option<PoolPeers>, Option<PoolPeers>) {
    let (zero, peer) = connected();
    let addresses = vec![(zero.peer_addr().unwrap(), zero.local_addr().unwrap())];
    let records = vec![
        offer(0, enabled).encode().unwrap(),
        offer(1, enabled).encode().unwrap(),
    ];
    let peer_records = records.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let thread = std::thread::spawn(move || {
        pool_peer(offer(1, enabled), &peer_records, || Ok(rx.recv().unwrap())).unwrap()
    });
    let zero = pool_rank_zero(offer(0, enabled), &records, &addresses, |offers| {
        // The peer sees its own per-rank offer in position zero of the exchange result.
        tx.send(vec![offers[1].clone()]).unwrap();
        Ok(())
    })
    .unwrap();
    drop(peer);
    (zero, thread.join().unwrap())
}

#[test]
fn pool_only_ranks_exchange_whole_instance_identity_and_opaque_frames() {
    let (zero, peer) = ranks(true);
    let (mut zero, mut peer) = (zero.unwrap(), peer.unwrap());
    assert_eq!(zero.gpu_uuids, vec![[1; 16], [2; 16]]);
    assert_eq!(peer.gpu_uuids, zero.gpu_uuids);
    let mut zero = zero.links.remove(0);
    let mut peer = peer.links.remove(0);
    assert!(zero.receive().unwrap().is_none());
    let mut frame = Writer::new(POOL);
    frame.bytes(&[0, 1, 255]);
    zero.enqueue(&frame.finish()).unwrap();
    assert_eq!(
        peer.expect(POOL, Duration::from_secs(5)).unwrap(),
        [0, 1, 255]
    );
    let mut frame = Writer::new(POOL);
    frame.bytes(&vec![3; 65537]);
    peer.enqueue(&frame.finish()).unwrap();
    assert_eq!(
        zero.expect(POOL, Duration::from_secs(5)).unwrap(),
        vec![3; 65537]
    );
}

#[test]
fn a_link_preserves_frames_received_with_the_handshake() {
    let (zero, mut peer) = connected();
    let hello = Writer::new(HELLO).finish();
    let mut pool = Writer::new(POOL);
    pool.bytes(&[5, 7, 9]);
    peer.write_all(&[hello, pool.finish()].concat()).unwrap();
    let mut zero = Link::new(zero).unwrap();
    zero.expect(HELLO, Duration::from_secs(5)).unwrap();
    let mut link = zero;
    assert_eq!(
        link.expect(POOL, Duration::from_secs(5)).unwrap(),
        [5, 7, 9]
    );
}

#[test]
fn no_pool_creates_no_pool_links() {
    let (zero, peer) = ranks(false);
    assert!(zero.is_none() && peer.is_none());
}

fn offer_world(rank: usize, world: usize, enabled: bool) -> PoolOffer {
    PoolOffer {
        enabled,
        identity: [3; 32],
        layout: [4; 16],
        codec_profile: None,
        rank,
        world,
        gpu_uuid: [rank as u8 + 1; 16],
    }
}

#[test]
fn pool_rendezvous_rejects_wrong_role_and_mismatched_address_count() {
    let records2 = vec![
        offer(0, true).encode().unwrap(),
        offer(1, true).encode().unwrap(),
    ];
    let disabled2 = vec![
        offer(0, false).encode().unwrap(),
        offer(1, false).encode().unwrap(),
    ];
    let addr: SocketAddr = "127.0.0.1:42000".parse().unwrap();

    // pool_rank_zero requires rank 0 in both enabled and disabled modes.
    for (o, recs) in [(offer(1, true), &records2), (offer(1, false), &disabled2)] {
        let err = pool_rank_zero(o, recs, &[(addr, addr)], |_| {
            panic!("send must not run for non-zero rank")
        })
        .err()
        .expect("pool_rank_zero must reject non-zero rank");
        assert!(err.to_string().contains("requires rank 0"), "{err}");
    }

    // pool_peer requires a non-zero rank in both enabled and disabled modes.
    for (o, recs) in [(offer(0, true), &records2), (offer(0, false), &disabled2)] {
        let err = pool_peer(o, recs, || panic!("receive must not run for rank 0"))
            .err()
            .expect("pool_peer must reject rank 0");
        assert!(err.to_string().contains("non-zero rank"), "{err}");
    }

    // Disabled pool_rank_zero still accepts empty addresses (matching helios::offload::shard::pool).
    assert!(
        pool_rank_zero(offer(0, false), &disabled2, &[], |_| {
            panic!("disabled pool must not send offers")
        })
        .unwrap()
        .is_none()
    );

    // Enabled pool_rank_zero rejects empty addresses and any mismatch against world - 1 before send.
    let err = pool_rank_zero(offer(0, true), &records2, &[], |_| {
        panic!("send must not run with empty addresses")
    })
    .err()
    .expect("empty addresses must fail");
    assert!(err.to_string().contains("needs a peer rank"), "{err}");

    let records3 = vec![
        offer_world(0, 3, true).encode().unwrap(),
        offer_world(1, 3, true).encode().unwrap(),
        offer_world(2, 3, true).encode().unwrap(),
    ];
    let err = pool_rank_zero(offer_world(0, 3, true), &records3, &[(addr, addr)], |_| {
        panic!("send must not run with missing peer addresses")
    })
    .err()
    .expect("short addresses must fail");
    assert!(
        err.to_string().contains("disagrees with world size"),
        "{err}"
    );

    let err = pool_rank_zero(
        offer(0, true),
        &records2,
        &[(addr, addr), (addr, addr)],
        |_| panic!("send must not run with surplus peer addresses"),
    )
    .err()
    .expect("surplus addresses must fail");
    assert!(
        err.to_string().contains("disagrees with world size"),
        "{err}"
    );

    #[cfg(target_pointer_width = "64")]
    {
        let over_u32 = (u32::MAX as usize) + 1;
        let bad_rank = PoolOffer {
            rank: over_u32,
            world: 2,
            ..offer(1, true)
        };
        let bad_world = PoolOffer {
            rank: 0,
            world: over_u32,
            ..offer(0, true)
        };
        for bad in [&bad_rank, &bad_world] {
            let err = bad.encode().unwrap_err();
            assert!(err.to_string().contains("wire limit"), "{err}");
            let err = bad.agreement(&[]).unwrap_err();
            assert!(err.to_string().contains("wire limit"), "{err}");
        }
        let err = pool_peer(bad_rank, &[], || Ok(Vec::new()))
            .err()
            .expect("oversized peer rank must fail");
        assert!(err.to_string().contains("wire limit"), "{err}");
        let err = pool_rank_zero(bad_world, &[], &[(addr, addr)], |_| {
            panic!("oversized world must fail before send")
        })
        .err()
        .expect("oversized world must fail");
        assert!(err.to_string().contains("wire limit"), "{err}");
    }
}

#[test]
fn pool_rank_zero_accepts_ipv4_mapped_ipv6_peer_addresses() {
    let mapped_remote: SocketAddr = "[::ffff:127.0.0.1]:42100".parse().unwrap();
    let mapped_local: SocketAddr = "[::ffff:127.0.0.1]:42101".parse().unwrap();
    assert!(peer_ip_matches(
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        mapped_remote.ip()
    ));
    assert!(!peer_ip_matches(
        IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2)),
        mapped_remote.ip()
    ));
    let records = vec![
        offer(0, true).encode().unwrap(),
        offer(1, true).encode().unwrap(),
    ];
    let (tx, rx) = std::sync::mpsc::channel::<Vec<Vec<u8>>>();
    let (zero, peer) = std::thread::scope(|scope| {
        let peer_records = records.clone();
        let peer_handle = scope.spawn(move || {
            pool_peer(offer(1, true), &peer_records, || {
                Ok(rx.recv_timeout(Duration::from_secs(5)).unwrap())
            })
        });
        let zero_res = pool_rank_zero(
            offer(0, true),
            &records,
            &[(mapped_remote, mapped_local)],
            |offers| {
                let mut reader = Reader(&offers[1]);
                let _ = reader.take(16)?;
                let advertised: SocketAddr = reader.text()?.parse().unwrap();
                assert!(
                    advertised.is_ipv4(),
                    "expected canonical IPv4: {advertised}"
                );
                tx.send(vec![offers[1].clone()]).unwrap();
                Ok(())
            },
        );
        let peer_res = peer_handle.join().unwrap();
        (zero_res, peer_res)
    });
    let mut zero = zero.unwrap().unwrap();
    let mut peer = peer.unwrap().unwrap();
    let mut frame = Writer::new(POOL);
    frame.bytes(&[42, 99]);
    zero.links[0].enqueue(&frame.finish()).unwrap();
    assert_eq!(
        peer.links[0].expect(POOL, Duration::from_secs(5)).unwrap(),
        [42, 99]
    );
}

#[test]
fn pool_rank_zero_handles_mixed_ipv4_and_ipv6_peers_and_hands_off_both_family_listeners() {
    assert!(PeerListeners::bind(&[], None, "a multi-host pool needs a peer rank", "pool").is_err());

    if !ipv6_loopback_available() {
        return;
    }

    let v4: SocketAddr = "127.0.0.1:42201".parse().unwrap();
    let mapped_v4: SocketAddr = "[::ffff:127.0.0.1]:42201".parse().unwrap();
    let v6: SocketAddr = "[::1]:42202".parse().unwrap();

    // Mixed IPv4 (plain or mapped) + native IPv6 in either order binds portable per-family
    // listeners and reuses both slots when handed off into a subsequent bind().
    for locals in [[v4, v6], [mapped_v4, v6], [v6, v4]] {
        let listeners = PeerListeners::bind(&locals, None, "empty", "pool").unwrap();
        let adv4 = listeners.advertised_address(v4).unwrap();
        let adv6 = listeners.advertised_address(v6).unwrap();
        assert!(adv4.is_ipv4());
        assert!(adv6.is_ipv6());
        let p4 = listeners.v4_port().unwrap();
        let p6 = listeners.v6_port().unwrap();
        assert_eq!(adv4.port(), p4);
        assert_eq!(adv6.port(), p6);

        let reused = PeerListeners::bind(&locals, Some(listeners), "empty", "disk").unwrap();
        assert_eq!(reused.v4_port(), Some(p4));
        assert_eq!(reused.v6_port(), Some(p6));

        let _c4 = TcpStream::connect_timeout(&SocketAddr::new(v4.ip(), p4), Duration::from_secs(2))
            .unwrap();
        let (_, accepted4) = reused.v4().unwrap().accept().unwrap();
        assert!(peer_ip_matches(accepted4.ip(), v4.ip()));

        let _c6 = TcpStream::connect_timeout(&SocketAddr::new(v6.ip(), p6), Duration::from_secs(2))
            .unwrap();
        let (_, accepted6) = reused.v6().unwrap().accept().unwrap();
        assert!(peer_ip_matches(accepted6.ip(), v6.ip()));
    }

    // Handing off a single-family IPv4 listener into a mixed IPv4+IPv6 bind reuses the IPv4 slot
    // and binds a fresh IPv6 listener rather than dropping IPv6 reachability.
    let v4_only = PeerListeners::bind(&[v4], None, "empty", "pool").unwrap();
    let v4_port = v4_only.v4_port().unwrap();
    assert!(v4_only.v6_port().is_none());
    let upgraded = PeerListeners::bind(&[v4, v6], Some(v4_only), "empty", "disk").unwrap();
    assert_eq!(upgraded.v4_port(), Some(v4_port));
    assert!(upgraded.v6_port().is_some());

    // Full 3-rank join with rank 1 over mapped IPv4 and rank 2 over native IPv6, preceded by a
    // stray closed TCP connection and a trailing-byte HELLO frame, and verifying the returned
    // PeerListeners keeps both IPv4 and native IPv6 slots reachable on their handed-off ports.
    let records = vec![
        offer_world(0, 3, true).encode().unwrap(),
        offer_world(1, 3, true).encode().unwrap(),
        offer_world(2, 3, true).encode().unwrap(),
    ];
    let (tx1, rx1) = std::sync::mpsc::channel::<Vec<u8>>();
    let (tx2, rx2) = std::sync::mpsc::channel::<Vec<u8>>();
    let (zero, peer1, peer2) = std::thread::scope(|scope| {
        let peer1_records = records.clone();
        let peer2_records = records.clone();
        let h1 = scope.spawn(move || {
            pool_peer(offer_world(1, 3, true), &peer1_records, || {
                let offer_bytes = rx1.recv_timeout(Duration::from_secs(5)).unwrap();
                let mut reader = Reader(&offer_bytes);
                let token = reader.take(16)?;
                let address: SocketAddr = reader.text()?.parse().unwrap();
                // 1. Stray EOF connection.
                drop(TcpStream::connect_timeout(&address, Duration::from_secs(2)).unwrap());
                // 2. Trailing-byte HELLO frame that rank zero must ignore.
                let stray = TcpStream::connect_timeout(&address, Duration::from_secs(2)).unwrap();
                let mut bad_link = Link::new(stray).unwrap();
                let mut bad_hello = Writer::new(HELLO);
                bad_hello.bytes(token).u32(1).u8(0xEE);
                bad_link.send(&bad_hello.finish()).unwrap();
                Ok(vec![offer_bytes])
            })
        });
        let h2 = scope.spawn(move || {
            pool_peer(offer_world(2, 3, true), &peer2_records, || {
                Ok(vec![rx2.recv_timeout(Duration::from_secs(5)).unwrap()])
            })
        });
        let zero_res = pool_rank_zero(
            offer_world(0, 3, true),
            &records,
            &[(mapped_v4, mapped_v4), (v6, v6)],
            |offers| {
                tx1.send(offers[1].clone()).unwrap();
                tx2.send(offers[2].clone()).unwrap();
                Ok(())
            },
        );
        let p1_res = h1.join().unwrap();
        let p2_res = h2.join().unwrap();
        (zero_res, p1_res, p2_res)
    });
    let mut zero = zero.unwrap().unwrap();
    let mut peer1 = peer1.unwrap().unwrap();
    let mut peer2 = peer2.unwrap().unwrap();
    assert_eq!(zero.links.len(), 2);

    let mut frame1 = Writer::new(POOL);
    frame1.bytes(&[1, 11]);
    zero.links[0].enqueue(&frame1.finish()).unwrap();
    assert_eq!(
        peer1.links[0].expect(POOL, Duration::from_secs(5)).unwrap(),
        [1, 11]
    );

    let mut frame2 = Writer::new(POOL);
    frame2.bytes(&[2, 22]);
    zero.links[1].enqueue(&frame2.finish()).unwrap();
    assert_eq!(
        peer2.links[0].expect(POOL, Duration::from_secs(5)).unwrap(),
        [2, 22]
    );

    // Confirm both handed-off family listeners remain reachable on IPv4 and native IPv6.
    let (handed_off, _) = zero.listener.take().unwrap();
    let v4_listener = handed_off.v4().unwrap();
    let v6_listener = handed_off.v6().unwrap();
    v4_listener.set_nonblocking(false).unwrap();
    v6_listener.set_nonblocking(false).unwrap();
    let port4 = handed_off.v4_port().unwrap();
    let port6 = handed_off.v6_port().unwrap();
    let _c_v4 = TcpStream::connect_timeout(
        &SocketAddr::new(mapped_v4.ip().to_canonical(), port4),
        Duration::from_secs(2),
    )
    .unwrap();
    let (_, a_v4) = v4_listener.accept().unwrap();
    assert!(peer_ip_matches(a_v4.ip(), mapped_v4.ip()));
    let _c_v6 =
        TcpStream::connect_timeout(&SocketAddr::new(v6.ip(), port6), Duration::from_secs(2))
            .unwrap();
    let (_, a_v6) = v6_listener.accept().unwrap();
    assert!(peer_ip_matches(a_v6.ip(), v6.ip()));
}

#[test]
fn pool_rank_zero_caps_hello_wait_to_remaining_rendezvous_deadline() {
    let addr: SocketAddr = "127.0.0.1:42300".parse().unwrap();
    let records = vec![
        offer(0, true).encode().unwrap(),
        offer(1, true).encode().unwrap(),
    ];
    let mut held_silent: Option<TcpStream> = None;

    let started = Instant::now();
    let result = pool_rank_zero_with_timeouts(
        offer(0, true),
        &records,
        &[(addr, addr)],
        Duration::from_millis(120),
        Duration::from_secs(5),
        |offers| {
            let mut reader = Reader(&offers[1]);
            let _ = reader.take(16)?;
            let advertised: SocketAddr = reader.text()?.parse().unwrap();
            // Connect synchronously before the rendezvous deadline starts and stay silent so
            // rank zero always accepts the connection and enters `link.expect(HELLO, wait)`.
            let silent = TcpStream::connect_timeout(&advertised, Duration::from_secs(2)).unwrap();
            held_silent = Some(silent);
            Ok(())
        },
    );
    let elapsed = started.elapsed();
    drop(held_silent);

    let err = result
        .err()
        .expect("silent peer must fail at rendezvous deadline");
    assert!(
        err.to_string()
            .contains("peer ranks did not connect their pool links"),
        "{err}"
    );
    assert!(
        elapsed < Duration::from_secs(1),
        "HELLO wait was not capped to remaining rendezvous deadline: {elapsed:?}"
    );
}
