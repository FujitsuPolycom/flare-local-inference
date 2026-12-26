/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::execution::RankStream;
pub use flare_selene::pool::{PoolOffer, PoolPeers};
use flare_selene::{Result, record};

pub fn pool_rank_zero(offer: PoolOffer, peers: &mut [RankStream]) -> Result<Option<PoolPeers>> {
    use crate::execution::rendezvous;
    let encoded = offer.encode()?;
    let records = rendezvous::share_records(peers, encoded)?;
    // Disabled ranks do not need TCP addresses or a pool connection.
    let addresses = if offer.enabled {
        peers
            .iter()
            .map(|peer| peer.tcp_peer_and_local_addr())
            .collect::<std::io::Result<Vec<_>>>()
            .map_err(|e| record::io_failure("inspect pool rank connections", e))?
    } else {
        Vec::new()
    };
    flare_selene::pool::pool_rank_zero(offer, &records, &addresses, |offers| {
        rendezvous::share_records_each(peers, offers)?;
        Ok(())
    })
}

pub fn pool_peer(offer: PoolOffer, stream: &mut RankStream) -> Result<Option<PoolPeers>> {
    use crate::execution::rendezvous;
    let encoded = offer.encode()?;
    let records = rendezvous::exchange_record(stream, &encoded, offer.world)?;
    let world = offer.world;
    flare_selene::pool::pool_peer(offer, &records, || {
        Ok(rendezvous::exchange_record(stream, &[], world)?)
    })
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::*;
    use std::io::Read;
    use std::net::{TcpListener, TcpStream};
    use std::time::Duration;

    fn sample_offer(rank: usize, world: usize) -> PoolOffer {
        PoolOffer {
            enabled: true,
            identity: [3; 32],
            layout: [4; 16],
            codec_profile: None,
            rank,
            world,
            gpu_uuid: [1; 16],
        }
    }

    fn loopback_pair() -> (RankStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        (RankStream::from(client), server)
    }

    #[test]
    fn oversized_rank_and_world_fail_before_sending_pool_offers() {
        let over_u32 = (u32::MAX as usize) + 1;

        for bad in [sample_offer(over_u32, 2), sample_offer(0, over_u32)] {
            let (mut root, mut peer) = loopback_pair();
            peer.set_read_timeout(Some(Duration::from_millis(50)))
                .unwrap();
            let err = pool_rank_zero(bad.clone(), std::slice::from_mut(&mut root))
                .err()
                .expect("oversized offer must fail before exchange");
            assert!(err.to_string().contains("wire limit"), "{err}");
            let mut probe = [0u8; 1];
            let read_err = peer.read(&mut probe).unwrap_err();
            assert!(
                matches!(
                    read_err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ),
                "unexpected bytes sent on rank zero wire: {read_err}"
            );

            let (mut peer2, mut root2) = loopback_pair();
            root2
                .set_read_timeout(Some(Duration::from_millis(50)))
                .unwrap();
            let err = pool_peer(bad, &mut peer2)
                .err()
                .expect("oversized peer offer must fail before exchange");
            assert!(err.to_string().contains("wire limit"), "{err}");
            let read_err = root2.read(&mut probe).unwrap_err();
            assert!(
                matches!(
                    read_err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ),
                "unexpected bytes sent on peer wire: {read_err}"
            );
        }
    }
}
