/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::{
    Result,
    geometry::invalid,
    record,
    shard::{IDLE, Link, PeerListeners, Reader, Writer, nonce, peer_ip_matches},
};
use std::{
    io::ErrorKind,
    net::{SocketAddr, TcpStream},
    time::{Duration, Instant},
};
const HELLO: u8 = 1;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(60);
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

const POOL: u8 = 11;

/// Pool agreement before any rank sizes its cache. Disk agreement happens later.
#[derive(Clone)]
pub struct PoolOffer {
    pub enabled: bool,
    pub identity: [u8; 32],
    pub layout: [u8; 16],
    pub codec_profile: Option<[u8; 32]>,
    pub rank: usize,
    pub world: usize,
    pub gpu_uuid: [u8; 16],
}

/// Dedicated pool connections, in rank order, and the whole instance's GPU identity.
pub struct PoolPeers {
    pub links: Vec<Link>,
    pub gpu_uuids: Vec<[u8; 16]>,
    pub rank: usize,
    pub listener: Option<(PeerListeners, [u8; 16])>,
}

impl PoolOffer {
    /// Encode this offer after verifying that enabled rank and world values fit in the `u32`
    /// wire representation.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut writer = Writer::new(POOL);
        writer.u8(self.enabled as u8);
        if self.enabled {
            let rank = u32::try_from(self.rank)
                .map_err(|_| invalid("pool rank or world exceeds wire limit"))?;
            let world = u32::try_from(self.world)
                .map_err(|_| invalid("pool rank or world exceeds wire limit"))?;
            writer
                .bytes(&self.identity)
                .bytes(&self.layout)
                .u32(rank)
                .u32(world)
                .bytes(&self.gpu_uuid);
            if let Some(profile) = &self.codec_profile {
                writer.u8(1).bytes(profile);
            }
        }
        Ok(writer.finish()[5..].to_vec())
    }

    fn agreement(&self, records: &[Vec<u8>]) -> Result<Option<Vec<[u8; 16]>>> {
        let expected = self.encode()?;
        if records.len() != self.world || records.get(self.rank) != Some(&expected) {
            return Err(invalid("pool rendezvous describes a different world"));
        }
        let mut uuids = Vec::new();
        for (rank, record) in records.iter().enumerate() {
            let mut reader = Reader(record);
            let enabled = reader.u8()?;
            if enabled > 1 || (enabled == 1) != self.enabled {
                return Err(invalid(format!(
                    "rank {rank} selected different prefix pool settings; configure a pool on every rank or none"
                )));
            }
            if enabled == 1 {
                if reader.take(32)? != self.identity
                    || reader.take(16)? != self.layout
                    || reader.u32()? as usize != rank
                    || reader.u32()? as usize != self.world
                {
                    return Err(invalid(format!(
                        "rank {rank} describes a different pool identity, cache layout or rank binding"
                    )));
                }
                uuids.push(reader.take(16)?.try_into().unwrap());
                let profile = if reader.0.is_empty() {
                    None
                } else {
                    let has_codec = reader.u8()?;
                    if has_codec != 1 {
                        return Err(invalid(format!(
                            "rank {rank} sent an invalid codec profile flag"
                        )));
                    }
                    Some(<[u8; 32]>::try_from(reader.take(32)?).unwrap())
                };
                if profile != self.codec_profile {
                    return Err(invalid(format!(
                        "rank {rank} selected different lossless KV compression settings; configure the same mode on every rank"
                    )));
                }
            }
            reader.end()?;
        }
        Ok(self.enabled.then_some(uuids))
    }
}

/// Rank zero's pool-only rendezvous, before registration and cache sizing.
///
/// Role validation (`offer.rank == 0`) runs before checking `offer.enabled`, so calling
/// `pool_rank_zero` with a non-zero rank fails even when the pool is disabled.
pub fn pool_rank_zero(
    offer: PoolOffer,
    records: &[Vec<u8>],
    addresses: &[(SocketAddr, SocketAddr)],
    send: impl FnOnce(Vec<Vec<u8>>) -> Result<()>,
) -> Result<Option<PoolPeers>> {
    pool_rank_zero_with_timeouts(
        offer,
        records,
        addresses,
        CONNECT_TIMEOUT,
        HANDSHAKE_TIMEOUT,
        send,
    )
}

fn pool_rank_zero_with_timeouts(
    offer: PoolOffer,
    records: &[Vec<u8>],
    addresses: &[(SocketAddr, SocketAddr)],
    connect_timeout: Duration,
    handshake_timeout: Duration,
    send: impl FnOnce(Vec<Vec<u8>>) -> Result<()>,
) -> Result<Option<PoolPeers>> {
    if offer.rank != 0 {
        return Err(invalid("pool rank zero rendezvous requires rank 0"));
    }
    let Some(gpu_uuids) = offer.agreement(records)? else {
        return Ok(None);
    };
    if !addresses.is_empty() && addresses.len() + 1 != offer.world {
        return Err(invalid(format!(
            "pool peer address count ({}) disagrees with world size ({})",
            addresses.len(),
            offer.world
        )));
    }
    let local: Vec<SocketAddr> = addresses.iter().map(|(_, local)| *local).collect();
    let listeners = PeerListeners::bind(
        &local,
        None,
        "a multi-host pool needs a peer rank",
        "pool ranks",
    )?;
    let token = nonce()?;
    let mut offers = vec![Vec::new()];
    for peer_local in &local {
        let mut writer = Writer::new(POOL);
        writer
            .bytes(&token)
            .text(&listeners.advertised_address(*peer_local)?.to_string());
        offers.push(writer.finish()[5..].to_vec());
    }
    send(offers)?;
    listeners.set_nonblocking("pool")?;
    let mut links: Vec<Option<Link>> = (1..offer.world).map(|_| None).collect();
    let deadline = Instant::now() + connect_timeout;
    while links.iter().any(Option::is_none) {
        let mut accepted_any = false;
        for listener in listeners.listeners() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(invalid("peer ranks did not connect their pool links"));
            }
            let (stream, address) = match listener.accept() {
                Ok(pair) => {
                    accepted_any = true;
                    pair
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        ErrorKind::WouldBlock
                            | ErrorKind::Interrupted
                            | ErrorKind::ConnectionAborted
                            | ErrorKind::ConnectionReset
                    ) =>
                {
                    continue;
                }
                Err(e) => return Err(record::io_failure("accept a pool rank", e)),
            };
            let Ok(mut link) = Link::new(stream) else {
                continue;
            };
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(invalid("peer ranks did not connect their pool links"));
            }
            let Ok(hello) = link.expect(HELLO, handshake_timeout.min(remaining)) else {
                continue;
            };
            let mut reader = Reader(&hello);
            let (Ok(offered), Ok(rank)) = (reader.take(16), reader.u32()) else {
                continue;
            };
            let rank = rank as usize;
            if offered != token
                || !(1..offer.world).contains(&rank)
                || links[rank - 1].is_some()
                || !peer_ip_matches(address.ip(), addresses[rank - 1].0.ip())
                || reader.end().is_err()
            {
                continue;
            }
            if Instant::now() >= deadline {
                return Err(invalid("peer ranks did not connect their pool links"));
            }
            links[rank - 1] = Some(link);
            if links.iter().all(Option::is_some) {
                break;
            }
        }
        if !accepted_any && links.iter().any(Option::is_none) {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(invalid("peer ranks did not connect their pool links"));
            }
            std::thread::sleep(IDLE.min(remaining));
        }
    }
    Ok(Some(PoolPeers {
        links: links.into_iter().map(Option::unwrap).collect(),
        gpu_uuids,
        rank: 0,
        listener: Some((listeners, token)),
    }))
}

/// A peer's matching pool rendezvous. Selene exchanges session secrets and attachment bindings
/// over this link, using the agreed whole-instance identity.
///
/// Role validation (`offer.rank != 0`) and `u32` rank bounds run before checking `offer.enabled`,
/// so calling `pool_peer` with rank 0 fails even when the pool is disabled.
pub fn pool_peer(
    offer: PoolOffer,
    records: &[Vec<u8>],
    receive: impl FnOnce() -> Result<Vec<Vec<u8>>>,
) -> Result<Option<PoolPeers>> {
    if offer.rank == 0 {
        return Err(invalid("pool peer rendezvous requires a non-zero rank"));
    }
    let rank_u32 =
        u32::try_from(offer.rank).map_err(|_| invalid("pool peer rank exceeds wire limit"))?;
    let Some(gpu_uuids) = offer.agreement(records)? else {
        return Ok(None);
    };
    let records = receive()?;
    let first = records
        .first()
        .ok_or_else(|| invalid("empty pool rank rendezvous response"))?;
    let mut reader = Reader(first);
    let token = reader.take(16)?;
    let address: SocketAddr = reader
        .text()?
        .parse()
        .map_err(|_| invalid("malformed pool rank address"))?;
    reader.end()?;
    let connected = TcpStream::connect_timeout(&address, CONNECT_TIMEOUT)
        .map_err(|e| record::io_failure("connect a pool rank", e))?;
    let mut link = Link::new(connected)?;
    let mut hello = Writer::new(HELLO);
    hello.bytes(token).u32(rank_u32);
    link.send(&hello.finish())?;
    Ok(Some(PoolPeers {
        links: vec![link],
        gpu_uuids,
        rank: offer.rank,
        listener: None,
    }))
}

#[cfg(test)]
mod tests;
