/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Disk records of a model whose ranks run as separate processes on separate hosts.
//!
//! Each host keeps the record files of its own rank in its own record directory. A file holds
//! one rank's planes and row in the ordinary record format. Filenames match across ranks, but
//! packed lengths can differ. Rank zero's [`DiskStore`](super::disk_store::DiskStore) indexes, sizes,
//! evicts, and plans every record; [`Sharded`](crate::shard::Sharded) runs each of its transport jobs on rank zero's own
//! [`Staged`] transport and on every peer's, through a dedicated connection to each peer, and
//! reports the job only after every rank finished it. A fetch therefore completes only once every
//! rank's GPU holds its pages and row. A store that some rank failed removes the file from the
//! ranks that wrote it before the failure is reported, so no host keeps a record the index lacks.
//!
//! Before serving, the ranks agree on the records they scanned: rank zero keeps a record only
//! when every rank can read its copy of the same logical record and keeps its row only when every rank
//! holds the row. Every rank then deletes or truncates its files to match, so the index rank zero
//! builds describes every host's directory.

use super::{Prepared, Shared};
use crate::{
    PrefixKey, Result,
    disk_store::{DiskTransport, Staged, readable_records},
    geometry::invalid,
    record,
    shard::{
        AGREED, HANDSHAKE_TIMEOUT, HELLO, IDLE, Link, Peer, Reader, SUMMARY, Writer,
        agree_with_packed, decode_agreed, decode_summary, encode_agreed, nonce, serve, summary,
    },
};
use std::{
    collections::HashMap,
    io::ErrorKind,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream},
    sync::mpsc::Receiver,
    thread::JoinHandle,
    time::{Duration, Instant},
};
const CONNECT_TIMEOUT: Duration = Duration::from_secs(60);
const REPLY_TIMEOUT: Duration = Duration::from_secs(120);
const JOB_TIMEOUT: Duration = Duration::from_secs(120);
// ---------------------------------------------------------------------------------------------
// A peer's record service

/// A peer rank's record service: its staged transport, driven by rank zero over one connection.
pub struct Service {
    thread: Option<JoinHandle<Result<()>>>,
    finished: Option<Receiver<Result<()>>>,
    pool: Option<crate::pool::PreparedPool>,
    /// What this rank joined with, for the startup report.
    pub summary: String,
}

impl Service {
    /// Wait for rank zero to close the service, or for its connection to end.
    ///
    /// A rank zero that stays alive without closing cannot hold this rank's
    /// shutdown open: after [`JOB_TIMEOUT`] the service is reported as not
    /// drained, and its resources are retained by the caller.
    pub fn join(self) -> Result<()> {
        self.join_timeout(JOB_TIMEOUT)
    }

    fn join_timeout(mut self, timeout: Duration) -> Result<()> {
        // The agent drains before the record service can release its directory and transfers.
        if let Some(pool) = &mut self.pool {
            if let Err(error) = pool.close() {
                std::mem::forget(self);
                return Err(invalid(error.to_string()));
            }
        }
        let result = match &self.finished {
            None => Ok(()),
            Some(finished) => match finished.recv_timeout(timeout) {
                Ok(result) => result,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    std::mem::forget(self);
                    return Err(invalid(
                        "rank zero did not close the prefix record service in time",
                    ));
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    Err(invalid("the prefix record service ended without a result"))
                }
            },
        };
        if let Some(thread) = self.thread.take() {
            // The service reports its result before it returns.
            let _ = thread.join();
        }
        result
    }
}

/// Delete the files of records outside the agreement and truncate rows it does not keep.
fn retain(prepared: &mut Prepared, agreed: &HashMap<PrefixKey, bool>) -> Result<()> {
    let mut kept = Vec::with_capacity(agreed.len());
    for mut record in std::mem::take(&mut prepared.scanned) {
        match agreed.get(&record.header.key) {
            None => match std::fs::remove_file(&record.path) {
                Ok(()) => {}
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(record::io_failure(
                        format!("delete record file {}", record.path.display()),
                        error,
                    ));
                }
            },
            Some(&row) => {
                if record.row && !row {
                    std::fs::OpenOptions::new()
                        .write(true)
                        .open(&record.path)
                        .and_then(|file| file.set_len(record.header.row_segment))
                        .map_err(|error| {
                            record::io_failure(
                                format!("truncate record file {}", record.path.display()),
                                error,
                            )
                        })?;
                    record.row = false;
                    record.bytes = record.header.row_segment;
                }
                kept.push(record);
            }
        }
    }
    prepared
        .disk_budget
        .set_checkpoint(kept.iter().map(|record| record.bytes).sum());
    prepared.scanned = kept;
    Ok(())
}

fn compression_tag(mode: super::KvCompression) -> u8 {
    match mode {
        super::KvCompression::Off => 0,
        super::KvCompression::Cpu => 1,
        super::KvCompression::Gpu => 2,
    }
}

fn parse_compression_tag(tag: u8) -> Result<super::KvCompression> {
    match tag {
        0 => Ok(super::KvCompression::Off),
        1 => Ok(super::KvCompression::Cpu),
        2 => Ok(super::KvCompression::Gpu),
        _ => Err(invalid(
            "invalid lossless KV compression mode in rank handshake",
        )),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PeerRecord {
    Disabled,
    Enabled {
        layout: [u8; 16],
        limit: u64,
        compression: super::KvCompression,
    },
}

impl PeerRecord {
    fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled { .. })
    }
}

fn decode_peer_record(bytes: &[u8]) -> Result<PeerRecord> {
    let mut reader = Reader(bytes);
    match reader.u8()? {
        0 => {
            reader.end()?;
            Ok(PeerRecord::Disabled)
        }
        1 => {
            let layout: [u8; 16] = reader
                .take(16)?
                .try_into()
                .map_err(|_| invalid("invalid cache layout in rank handshake"))?;
            let limit = reader.u64()?;
            let compression = parse_compression_tag(reader.u8()?)?;
            reader.end()?;
            Ok(PeerRecord::Enabled {
                layout,
                limit,
                compression,
            })
        }
        _ => Err(invalid("invalid disk prefix store flag in rank handshake")),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RankZeroOffer<'a> {
    Disabled,
    Enabled {
        token: &'a [u8],
        layout: [u8; 16],
        limit: u64,
        compression: super::KvCompression,
        address: SocketAddr,
    },
}

fn decode_rank_zero_offer(bytes: &[u8]) -> Result<RankZeroOffer<'_>> {
    let mut reader = Reader(bytes);
    match reader.u8()? {
        0 => {
            reader.end()?;
            Ok(RankZeroOffer::Disabled)
        }
        1 => {
            let token = reader.take(16)?;
            let layout: [u8; 16] = reader
                .take(16)?
                .try_into()
                .map_err(|_| invalid("invalid cache layout in rank zero offer"))?;
            let limit = reader.u64()?;
            let compression = parse_compression_tag(reader.u8()?)?;
            let length = usize::try_from(reader.u32()?)
                .map_err(|_| invalid("rank zero's prefix record address is malformed"))?;
            let address = std::str::from_utf8(reader.take(length)?)
                .map_err(|_| invalid("rank zero's prefix record address is malformed"))?;
            reader.end()?;
            let address = address
                .parse()
                .map_err(|_| invalid("rank zero's prefix record address is malformed"))?;
            Ok(RankZeroOffer::Enabled {
                token,
                layout,
                limit,
                compression,
                address,
            })
        }
        _ => Err(invalid("invalid disk prefix store flag in rank zero offer")),
    }
}

struct PeerListeners {
    v4: Option<(TcpListener, u16)>,
    v6: Option<(TcpListener, u16)>,
}

impl PeerListeners {
    fn bind(local: &[SocketAddr], pool_listener: Option<TcpListener>) -> Result<Self> {
        if local.is_empty() {
            return Err(invalid("a multi-host prefix store needs a peer rank"));
        }
        let mut needs_v4 = false;
        let mut needs_v6 = false;
        for addr in local {
            match addr.ip().to_canonical() {
                IpAddr::V4(_) => needs_v4 = true,
                IpAddr::V6(_) => needs_v6 = true,
            }
        }
        let mut v4 = None;
        let mut v6 = None;
        if let Some(listener) = pool_listener {
            let bound = listener
                .local_addr()
                .map_err(|error| record::io_failure("inspect the prefix record listener", error))?;
            let bound_ip = bound.ip().to_canonical();
            match bound_ip {
                IpAddr::V4(_)
                    if needs_v4
                        && (bound_ip.is_unspecified()
                            || local
                                .iter()
                                .filter(|addr| addr.ip().to_canonical().is_ipv4())
                                .all(|addr| addr.ip().to_canonical() == bound_ip)) =>
                {
                    v4 = Some((listener, bound.port()));
                }
                IpAddr::V6(_)
                    if needs_v6
                        && (bound_ip.is_unspecified()
                            || local
                                .iter()
                                .filter(|addr| addr.ip().to_canonical().is_ipv6())
                                .all(|addr| addr.ip().to_canonical() == bound_ip)) =>
                {
                    v6 = Some((listener, bound.port()));
                }
                _ => {}
            }
        }
        if needs_v4 && v4.is_none() {
            let listener = TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0))
                .map_err(|error| record::io_failure("listen for prefix record peers", error))?;
            let port = listener
                .local_addr()
                .map_err(|error| record::io_failure("inspect the prefix record listener", error))?
                .port();
            v4 = Some((listener, port));
        }
        if needs_v6 && v6.is_none() {
            let listener = TcpListener::bind(SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 0))
                .map_err(|error| record::io_failure("listen for prefix record peers", error))?;
            let port = listener
                .local_addr()
                .map_err(|error| record::io_failure("inspect the prefix record listener", error))?
                .port();
            v6 = Some((listener, port));
        }
        Ok(Self { v4, v6 })
    }

    fn advertised_address(&self, peer_local: SocketAddr) -> Result<SocketAddr> {
        let ip = peer_local.ip().to_canonical();
        let port = match ip {
            IpAddr::V4(_) => self
                .v4
                .as_ref()
                .map(|(_, port)| *port)
                .ok_or_else(|| invalid("missing IPv4 prefix record listener"))?,
            IpAddr::V6(_) => self
                .v6
                .as_ref()
                .map(|(_, port)| *port)
                .ok_or_else(|| invalid("missing IPv6 prefix record listener"))?,
        };
        Ok(SocketAddr::new(ip, port))
    }

    fn set_nonblocking(&self) -> Result<()> {
        for listener in self.listeners() {
            listener.set_nonblocking(true).map_err(|error| {
                record::io_failure("configure the prefix record listener", error)
            })?;
        }
        Ok(())
    }

    fn listeners(&self) -> impl Iterator<Item = &TcpListener> {
        self.v4
            .as_ref()
            .map(|(listener, _)| listener)
            .into_iter()
            .chain(self.v6.as_ref().map(|(listener, _)| listener))
    }
}

/// Whether this rank serves a disk store its peers can mirror; a memory tier keeps records in
/// one process's memory, which other hosts cannot reach.
fn mirrored(prepared: &Prepared) -> Result<bool> {
    if prepared.warm_bytes != 0 {
        return Err(invalid(
            "a multi-host core keeps host prefix records on disk only; set --prefix-cache-memory 0",
        ));
    }
    Ok(prepared.directory_lock.is_some())
}

/// Rank zero, after its peers joined and before serving: agree with every peer on whether a disk
/// store exists, connect a record connection to each when mirrored on disk, or mark a multi-host
/// pool-only store joined once every peer agrees there is no disk store. Returns a summary for
/// the startup report when the ranks share a store.
/// Rank zero uses the profiles declared at [`super::Startup::attach`]. Direct callers of
/// [`super::Preparation::into_shared`] use the built-in codec profiles for the geometry.
pub fn join_rank_zero(
    store: Option<&Shared>,
    addresses: &[(SocketAddr, SocketAddr)],
    exchange: impl FnOnce(Vec<Vec<u8>>) -> Result<Vec<Vec<u8>>>,
) -> Result<Option<String>> {
    let mut prepared = store.map(Shared::lock);
    let mut prepared = prepared.as_mut().and_then(|guard| guard.as_mut());
    let pool_listener = prepared
        .as_mut()
        .and_then(|prepared| prepared.pool.as_mut())
        .and_then(crate::pool::PreparedPool::take_listener);
    let enabled = match &prepared {
        Some(prepared) => mirrored(prepared)?,
        None => false,
    };
    // Each peer's own view of this rank: the local address of the rendezvous
    // connection that peer opened, so a multi-homed rank zero is reachable
    // from every peer on the interface that peer already uses.
    let remote: Vec<SocketAddr> = addresses.iter().map(|(remote, _)| *remote).collect();
    let local: Vec<SocketAddr> = addresses.iter().map(|(_, local)| *local).collect();
    let (pool_listener, token) = match pool_listener {
        Some((listener, token)) => (Some(listener), token),
        None => (None, nonce()?),
    };
    let listeners = if enabled {
        Some(PeerListeners::bind(&local, pool_listener)?)
    } else {
        None
    };
    let world = addresses.len() + 1;
    let layout = prepared
        .as_ref()
        .map(|prepared| crate::geometry::fingerprint(&prepared.geometry));
    let limit = prepared
        .as_ref()
        .map(|prepared| prepared.resolved.disk_limit);
    let compression = prepared
        .as_ref()
        .and_then(|prepared| prepared.geometry.first())
        .map(|rank| rank.placement)
        .unwrap_or_default();
    let mut offers = vec![Vec::new()];
    for peer_local in &local {
        let mut offer = vec![enabled as u8];
        if let Some(listeners) = &listeners {
            let address = listeners.advertised_address(*peer_local)?.to_string();
            let address_len = u32::try_from(address.len())
                .map_err(|_| invalid("prefix record address exceeds wire limit"))?;
            offer.extend(token);
            offer.extend(layout.unwrap_or_default());
            offer.extend(limit.unwrap_or_default().to_le_bytes());
            offer.push(compression_tag(compression));
            offer.extend(address_len.to_le_bytes());
            offer.extend(address.as_bytes());
        }
        offers.push(offer);
    }
    let replies = exchange(offers)?;
    if replies.len() != world {
        return Err(invalid(format!(
            "prefix record exchange returned {} records for {} ranks",
            replies.len(),
            world
        )));
    }
    let decoded_replies = replies[1..]
        .iter()
        .map(|reply| decode_peer_record(reply))
        .collect::<Result<Vec<_>>>()?;
    if let Some(rank) = decoded_replies
        .iter()
        .position(|peer| peer.is_enabled() != enabled)
    {
        return Err(invalid(format!(
            "rank {} {} a disk prefix store and rank zero {}; give every rank the same --prefix-cache-disk settings",
            rank + 1,
            if enabled { "lacks" } else { "has" },
            if enabled { "has one" } else { "does not" },
        )));
    }
    let mut limits = Vec::with_capacity(addresses.len());
    for (index, peer) in decoded_replies.into_iter().enumerate() {
        if let PeerRecord::Enabled {
            layout: peer_layout,
            limit: peer_limit,
            compression: peer_compression,
        } = peer
        {
            if let Some(layout) = layout
                && peer_layout != layout
            {
                return Err(invalid(format!(
                    "rank {} describes a different cache layout than rank zero; every rank of a multi-host core must have the same plane and row sizes",
                    index + 1
                )));
            }
            if peer_compression != compression {
                return Err(invalid(format!(
                    "rank {} selected different lossless KV compression settings; configure the same mode on every rank",
                    index + 1
                )));
            }
            limits.push(peer_limit);
        }
    }
    let Some(prepared) = prepared else {
        return Ok(None);
    };
    let Some(listeners) = listeners else {
        if prepared.shard_rank.is_some()
            && prepared.memory_pool.is_none()
            && prepared.directory_lock.is_none()
        {
            let pool = prepared
                .pool
                .as_ref()
                .filter(|pool| pool.client.is_some())
                .ok_or_else(|| {
                    invalid("a multi-host pool-only rank zero requires an attached pool client")
                })?;
            if addresses.is_empty() || pool.peer_count() != addresses.len() {
                return Err(invalid(format!(
                    "pool peer count ({}) disagrees with rank peer count ({})",
                    pool.peer_count(),
                    addresses.len()
                )));
            }
            prepared.pool_joined = true;
            return Ok(Some("pool only, restores only".into()));
        }
        return Ok(None);
    };
    // The limit applies to every host's directory, so the smallest one bounds
    // the records every host can hold.
    if let Some(minimum) = limits.iter().copied().min() {
        prepared.resolved.disk_limit = prepared.resolved.disk_limit.min(minimum);
        prepared.disk_budget.set_limit(prepared.resolved.disk_limit);
    }
    let mut links: Vec<Option<Link>> = (1..world).map(|_| None).collect();
    listeners.set_nonblocking()?;
    let deadline = Instant::now() + CONNECT_TIMEOUT;
    while links.iter().any(Option::is_none) {
        if Instant::now() >= deadline {
            return Err(invalid(
                "peer ranks did not connect their prefix record connections",
            ));
        }
        let mut accepted_any = false;
        for listener in listeners.listeners() {
            let (stream, address) = match listener.accept() {
                Ok(pair) => {
                    accepted_any = true;
                    pair
                }
                Err(error) if error.kind() == ErrorKind::WouldBlock => continue,
                Err(error) => {
                    return Err(record::io_failure("accept a prefix record peer", error));
                }
            };
            let mut link = Link::new(stream)?;
            let Ok(hello) = link.expect(HELLO, HANDSHAKE_TIMEOUT) else {
                continue;
            };
            let mut reader = Reader(&hello);
            let (Ok(offered), Ok(rank), Ok(peer_layout)) =
                (reader.take(16), reader.u32(), reader.take(16))
            else {
                continue;
            };
            if reader.end().is_err() {
                continue;
            }
            let rank = rank as usize;
            if offered != token
                || !(1..world).contains(&rank)
                || links[rank - 1].is_some()
                || address.ip().to_canonical() != remote[rank - 1].ip().to_canonical()
                || Some(peer_layout) != layout.as_ref().map(|layout| layout.as_slice())
            {
                continue;
            }
            links[rank - 1] = Some(link);
            if !links.iter().any(Option::is_none) {
                break;
            }
        }
        if !accepted_any {
            std::thread::sleep(IDLE);
        }
    }
    let mut links: Vec<Link> = links.into_iter().map(Option::unwrap).collect();
    let summaries = links
        .iter_mut()
        .map(|link| decode_summary(&link.expect(SUMMARY, REPLY_TIMEOUT)?))
        .collect::<Result<Vec<_>>>()?;
    let readable = readable_records(&mut prepared.scanned, || {
        prepared
            .shard_receive_profiles
            .take()
            .unwrap_or_else(|| crate::codec_copy::receive_profiles(&prepared.geometry))
    });
    let (agreed, shard_packed) = agree_with_packed(readable, &summaries)?;
    let frame = encode_agreed(&agreed);
    for link in &mut links {
        link.send(&frame)?;
    }
    let scanned = prepared.scanned.len();
    retain(prepared, &agreed)?;
    prepared.shard_packed = shard_packed;
    prepared.shards = links;
    Ok(Some(format!(
        "{} of {scanned} records on every rank, limit {}",
        prepared.scanned.len(),
        super::gibibytes(prepared.resolved.disk_limit)
    )))
}

/// A peer, at the point where rank zero runs [`join_rank_zero`]: connect this rank's record
/// connection, apply the scan agreement, and start the service rank zero drives.
pub fn join_peer(
    store: Option<&Shared>,
    rank: usize,
    factory: &dyn super::CopierFactory,
    exchange: impl FnOnce(&[u8]) -> Result<Vec<Vec<u8>>>,
) -> Result<Option<Service>> {
    if rank == 0 {
        return Err(invalid("peer rank must be non-zero"));
    }
    let rank_u32 = u32::try_from(rank).map_err(|_| invalid("peer rank exceeds wire limit"))?;
    // Read what the offer needs, then release the guard: taking the prepared
    // resources below locks the same shared cell.
    let (enabled, layout, limit, compression, expected_world) =
        match store.map(Shared::lock).as_ref().and_then(|g| g.as_ref()) {
            Some(prepared) => (
                mirrored(prepared)?,
                crate::geometry::fingerprint(&prepared.geometry),
                prepared.resolved.disk_limit,
                prepared
                    .geometry
                    .first()
                    .map(|rank| rank.placement)
                    .unwrap_or_default(),
                prepared.pool.as_ref().map(|pool| pool.peer_count() + 1),
            ),
            None => (false, [0; 16], 0, super::KvCompression::Off, None),
        };
    let mut record = vec![enabled as u8];
    if enabled {
        record.extend(layout);
        record.extend(limit.to_le_bytes());
        record.push(compression_tag(compression));
    }
    let records = exchange(&record)?;
    let offer = records
        .first()
        .ok_or_else(|| invalid("prefix record exchange returned no rank zero offer"))?;
    if let Some(world) = expected_world
        && records.len() != world
    {
        return Err(invalid(format!(
            "prefix record exchange returned {} records for {} ranks",
            records.len(),
            world
        )));
    }
    if records.len() <= rank {
        return Err(invalid(format!(
            "prefix record exchange returned {} records, missing rank {rank}",
            records.len()
        )));
    }
    if records[rank] != record {
        return Err(invalid(format!(
            "prefix record exchange slot for rank {rank} disagrees with this rank's record"
        )));
    }
    let offer = decode_rank_zero_offer(offer)?;
    let peers = records[1..]
        .iter()
        .map(|record| decode_peer_record(record))
        .collect::<Result<Vec<_>>>()?;
    let zero = matches!(offer, RankZeroOffer::Enabled { .. });
    if zero != enabled {
        return Err(invalid(format!(
            "rank zero {} a disk prefix store and rank {rank} {}; give every rank the same --prefix-cache-disk settings",
            if zero { "has" } else { "lacks" },
            if enabled { "has one" } else { "does not" },
        )));
    }
    if peers.iter().any(|peer| peer.is_enabled() != enabled) {
        return Err(invalid(format!(
            "another peer rank {} a disk prefix store; give every rank the same --prefix-cache-disk settings",
            if enabled { "lacks" } else { "has" },
        )));
    }
    let RankZeroOffer::Enabled {
        token,
        layout: zero_layout,
        limit: zero_limit,
        compression: zero_compression,
        address,
    } = offer
    else {
        let pool = store
            .and_then(Shared::take)
            .and_then(|mut prepared| prepared.pool.take());
        return Ok(pool.map(|pool| Service {
            thread: None,
            finished: None,
            pool: Some(pool),
            summary: "pool rank agent".into(),
        }));
    };
    if zero_layout != layout {
        return Err(invalid(format!(
            "rank {rank} describes a different cache layout than rank zero; every rank of a multi-host core must have the same plane and row sizes"
        )));
    }
    if zero_compression != compression {
        return Err(invalid(format!(
            "rank {rank} selected different lossless KV compression settings; configure the same mode on every rank"
        )));
    }
    let mut limit = zero_limit.min(limit);
    for (index, peer) in peers.into_iter().enumerate() {
        let PeerRecord::Enabled {
            layout: peer_layout,
            limit: peer_limit,
            compression: peer_compression,
        } = peer
        else {
            unreachable!("peer disk-store agreement validated above");
        };
        if peer_layout != layout {
            return Err(invalid(format!(
                "rank {} describes a different cache layout than rank {rank}; every rank of a multi-host core must have the same plane and row sizes",
                index + 1
            )));
        }
        if peer_compression != compression {
            return Err(invalid(format!(
                "rank {} selected different lossless KV compression settings; configure the same mode on every rank",
                index + 1
            )));
        }
        limit = limit.min(peer_limit);
    }
    let connected = TcpStream::connect_timeout(&address, CONNECT_TIMEOUT).map_err(|error| {
        record::io_failure(
            format!("connect to rank zero's prefix records at {address}"),
            error,
        )
    })?;
    let mut link = Link::new(connected)?;
    let mut hello = Writer::new(HELLO);
    hello.bytes(token).u32(rank_u32).bytes(&layout);
    link.send(&hello.finish())?;
    let shared = store.ok_or_else(|| invalid("a peer's prefix store vanished"))?;
    let mut prepared = shared
        .take()
        .ok_or_else(|| invalid("a peer's prefix store was already opened"))?;
    // The smallest limit among the ranks bounds what every host can hold.
    if limit < prepared.resolved.disk_limit {
        prepared.resolved.disk_limit = limit;
        prepared.disk_budget.set_limit(limit);
    }
    // Start this rank's record transport before reporting the scan. A failure
    // to open the transfer threads, the disk thread, or the record directory
    // then fails the join instead of interrupting serving, when rank zero has
    // already treated this rank as joined.
    let pool = prepared
        .memory_pool
        .as_ref()
        .ok_or_else(|| invalid("a peer's prefix record service needs an intake pool"))?;
    let transfers = factory.mapped(&prepared.contexts, prepared.geometry.clone(), pool)?;
    let staged = Staged::start(
        prepared.memory_pool.take(),
        transfers,
        "flare-offload-disk",
    )?;
    let readable = readable_records(&mut prepared.scanned, || staged.codec_receive_profiles());
    link.send(&summary(readable)?)?;
    let agreed = decode_agreed(&link.expect(AGREED, REPLY_TIMEOUT)?)?;
    retain(&mut prepared, &agreed)?;
    let summary = format!(
        "serving rank zero, limit {}",
        super::gibibytes(prepared.resolved.disk_limit)
    );
    let directory = prepared
        .resolved
        .directory
        .clone()
        .ok_or_else(|| invalid("a peer's prefix record service needs a record directory"))?;
    let lock = prepared
        .directory_lock
        .take()
        .ok_or_else(|| invalid("a peer's prefix record service needs its directory lock"))?;
    let peer = Peer {
        staged,
        directory,
        fingerprint: prepared.fingerprint,
        geometry: prepared.geometry.clone(),
        link,
        _lock: lock,
    };
    let (finished, outcome) = std::sync::mpsc::channel();
    let thread = std::thread::Builder::new()
        .name("flare-offload-peer".into())
        .spawn(move || {
            let result = serve(peer);
            let _ = finished.send(result.clone());
            result
        })
        .map_err(|error| invalid(format!("cannot start the prefix record service: {error}")))?;
    Ok(Some(Service {
        thread: Some(thread),
        finished: Some(outcome),
        pool: prepared.pool.take(),
        summary,
    }))
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod handshake_tests {
    use super::*;
    use crate::{
        CacheGeometry, SharedCopier,
        offload::{self, CopierFactory, KvCompression, PrefixCacheOffload, PrepareInputs},
        testing::{IdentityRegistrar, SimulatedGpu, geometry},
    };
    use std::sync::{Arc, mpsc};

    struct DirGuard(std::path::PathBuf);

    impl Drop for DirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn accept_within(listener: &TcpListener, timeout: Duration) -> (TcpStream, SocketAddr) {
        listener.set_nonblocking(true).unwrap();
        let deadline = Instant::now() + timeout;
        loop {
            match listener.accept() {
                Ok(pair) => return pair,
                Err(error) if error.kind() == ErrorKind::WouldBlock => {
                    assert!(Instant::now() < deadline, "timed out waiting for accept");
                    std::thread::sleep(IDLE);
                }
                Err(error) => panic!("accept failed: {error}"),
            }
        }
    }

    struct NoopCopiers;
    impl CopierFactory for NoopCopiers {
        fn mapped(
            &self,
            _: &[(usize, i32)],
            geometry: Vec<CacheGeometry>,
            _: &crate::slab::SlabPool,
        ) -> Result<SharedCopier> {
            let (copier, _) = SimulatedGpu::shared_mapped(&geometry)?;
            Ok(copier)
        }

        fn unmapped(
            &self,
            _: &[(usize, i32)],
            _: Vec<CacheGeometry>,
        ) -> Result<Box<dyn crate::PageCopier>> {
            panic!("handshake test has no pool")
        }
    }

    fn encode_enabled_peer(layout: [u8; 16], limit: u64, compression: KvCompression) -> Vec<u8> {
        let mut record = vec![1u8];
        record.extend(layout);
        record.extend(limit.to_le_bytes());
        record.push(compression_tag(compression));
        record
    }

    fn encode_enabled_offer(
        token: [u8; 16],
        layout: [u8; 16],
        limit: u64,
        compression: KvCompression,
        address: &str,
    ) -> Vec<u8> {
        let mut offer = vec![1u8];
        offer.extend(token);
        offer.extend(layout);
        offer.extend(limit.to_le_bytes());
        offer.push(compression_tag(compression));
        offer.extend((address.len() as u32).to_le_bytes());
        offer.extend(address.as_bytes());
        offer
    }

    #[test]
    fn decode_peer_record_and_rank_zero_offer_reject_malformed_inputs() {
        let layout = [0x5Au8; 16];
        let valid_peer = encode_enabled_peer(layout, 4096, KvCompression::Cpu);
        assert_eq!(decode_peer_record(&[0]).unwrap(), PeerRecord::Disabled);
        assert_eq!(
            decode_peer_record(&valid_peer).unwrap(),
            PeerRecord::Enabled {
                layout,
                limit: 4096,
                compression: KvCompression::Cpu,
            }
        );

        let mut bad_compression = valid_peer.clone();
        *bad_compression.last_mut().unwrap() = 3;
        let mut trailing_peer = valid_peer.clone();
        trailing_peer.push(0);
        for malformed in [
            Vec::new(),
            vec![2],
            vec![255],
            vec![0, 99],
            vec![1],
            valid_peer[..17].to_vec(),
            valid_peer[..24].to_vec(),
            valid_peer[..25].to_vec(),
            bad_compression,
            trailing_peer,
        ] {
            assert!(
                decode_peer_record(&malformed).is_err(),
                "expected peer record decode failure for {malformed:?}"
            );
        }

        let token = [0x11u8; 16];
        let offer_v4 = encode_enabled_offer(token, layout, 8192, KvCompression::Off, "127.0.0.1:9");
        let offer_v6 = encode_enabled_offer(token, layout, 8192, KvCompression::Gpu, "[::1]:9");
        assert_eq!(
            decode_rank_zero_offer(&[0]).unwrap(),
            RankZeroOffer::Disabled
        );
        assert_eq!(
            decode_rank_zero_offer(&offer_v4).unwrap(),
            RankZeroOffer::Enabled {
                token: &token,
                layout,
                limit: 8192,
                compression: KvCompression::Off,
                address: "127.0.0.1:9".parse().unwrap(),
            }
        );
        assert_eq!(
            decode_rank_zero_offer(&offer_v6).unwrap(),
            RankZeroOffer::Enabled {
                token: &token,
                layout,
                limit: 8192,
                compression: KvCompression::Gpu,
                address: "[::1]:9".parse().unwrap(),
            }
        );

        let mut trailing_offer = offer_v4.clone();
        trailing_offer.push(0);
        let bad_addr_offer =
            encode_enabled_offer(token, layout, 8192, KvCompression::Off, "not-a-socket-addr");
        let mut bad_utf8_offer =
            encode_enabled_offer(token, layout, 8192, KvCompression::Off, "127.0.0.1:9");
        *bad_utf8_offer.last_mut().unwrap() = 0xFF;
        for malformed in [
            Vec::new(),
            vec![2],
            vec![0, 1],
            offer_v4[..17].to_vec(),
            offer_v4[..41].to_vec(),
            offer_v4[..45].to_vec(),
            bad_addr_offer,
            bad_utf8_offer,
            trailing_offer,
        ] {
            assert!(
                decode_rank_zero_offer(&malformed).is_err(),
                "expected rank-zero offer decode failure for {malformed:?}"
            );
        }
    }

    #[test]
    fn join_rank_zero_rejects_wrong_exchange_cardinality_and_malformed_replies() {
        let addr: SocketAddr = "127.0.0.1:1".parse().unwrap();
        let two_peers = [(addr, addr), (addr, addr)];

        // Empty exchange must fail cleanly instead of panicking on replies[1..].
        let err = join_rank_zero(None, &two_peers, |_| Ok(Vec::new())).unwrap_err();
        assert!(err.to_string().contains("returned 0 records"), "{err}");

        // Missing peer replies must fail instead of silently accepting disabled startup.
        for short in [vec![Vec::new()], vec![Vec::new(), vec![0]]] {
            let err = join_rank_zero(None, &two_peers, |_| Ok(short)).unwrap_err();
            assert!(err.to_string().contains("for 3 ranks"), "{err}");
        }

        // Surplus replies must also fail.
        let err = join_rank_zero(None, &[(addr, addr)], |_| {
            Ok(vec![Vec::new(), vec![0], vec![0]])
        })
        .unwrap_err();
        assert!(err.to_string().contains("for 2 ranks"), "{err}");

        // Malformed disabled-store replies must not be treated as valid disabled peers.
        for bad in [vec![], vec![2], vec![255], vec![0, 99], vec![1]] {
            assert!(
                join_rank_zero(None, &[(addr, addr)], |_| Ok(vec![Vec::new(), bad])).is_err(),
                "malformed peer reply must fail"
            );
        }

        // Enabled peer while rank zero has no store must report the disk mismatch first, even with
        // a non-default compression tag.
        let enabled_gpu = encode_enabled_peer([7u8; 16], 4096, KvCompression::Gpu);
        let err = join_rank_zero(None, &[(addr, addr)], |_| Ok(vec![Vec::new(), enabled_gpu]))
            .unwrap_err();
        assert!(err.to_string().contains("--prefix-cache-disk"), "{err}");

        // Complete disabled-store exchange succeeds.
        assert!(
            join_rank_zero(None, &two_peers, |_| Ok(vec![Vec::new(), vec![0], vec![0]]))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn join_peer_rejects_invalid_rank_wrong_cardinality_and_malformed_records() {
        let err = join_peer(None, 0, &NoopCopiers, |_| Ok(vec![vec![0]]))
            .err()
            .expect("rank zero must fail as peer");
        assert!(err.to_string().contains("non-zero"), "{err}");

        // Empty exchange must fail cleanly instead of panicking on records[0].
        let err = join_peer(None, 1, &NoopCopiers, |_| Ok(Vec::new()))
            .err()
            .expect("empty exchange must fail");
        assert!(err.to_string().contains("no rank zero offer"), "{err}");

        // Exchange missing this peer's slot must fail.
        let err = join_peer(None, 2, &NoopCopiers, |_| Ok(vec![vec![0], vec![0]]))
            .err()
            .expect("missing own slot must fail");
        assert!(err.to_string().contains("missing rank 2"), "{err}");

        // Exchange whose slot for this rank disagrees with the sent record must fail.
        let err = join_peer(None, 1, &NoopCopiers, |_| Ok(vec![vec![0], vec![1]]))
            .err()
            .expect("mismatched own slot must fail");
        assert!(err.to_string().contains("disagrees"), "{err}");

        // Malformed rank-zero offers must fail.
        for bad_offer in [vec![], vec![2], vec![255], vec![0, 99]] {
            assert!(
                join_peer(None, 1, &NoopCopiers, |_| Ok(vec![bad_offer, vec![0]])).is_err(),
                "malformed offer must fail"
            );
        }

        // Malformed or enabled peer records must fail even when this peer is disabled.
        let enabled_peer = encode_enabled_peer([3u8; 16], 4096, KvCompression::Off);
        for bad_peer in [vec![], vec![255], vec![0, 1], vec![1], enabled_peer] {
            assert!(
                join_peer(None, 1, &NoopCopiers, |_| {
                    Ok(vec![vec![0], vec![0], bad_peer])
                })
                .is_err(),
                "malformed or disagreeing peer record must fail in disabled mode"
            );
        }

        // Complete disabled-store exchange succeeds.
        assert!(
            join_peer(None, 1, &NoopCopiers, |_| {
                Ok(vec![vec![0], vec![0], vec![0]])
            })
            .unwrap()
            .is_none()
        );
    }

    #[test]
    fn join_peer_rejects_truncated_peer_record_and_applies_valid_minimum_limit() {
        let directory =
            DirGuard(crate::testing::test_directory("sharded", "peer-limit-strict").unwrap());
        let local = geometry(64, &[("kv", 4096)], 3 * 4096);
        let layout = crate::geometry::fingerprint(std::slice::from_ref(&local));
        let prepare = |name: &str, rank: usize, limit: u64| {
            let options = PrefixCacheOffload {
                memory_bytes: Some(0),
                disk: Some(directory.0.join(name)),
                disk_limit: Some(limit),
                ..Default::default()
            };
            offload::prepare_with_inputs(
                &options,
                [9; 32],
                vec![local.clone()],
                vec![(rank, 0)],
                PrepareInputs {
                    max_active: 4,
                    input_staging: 0,
                    shard: Some((rank, 3)),
                    integrated: false,
                    max_sequence_pages: None,
                },
                &IdentityRegistrar,
            )
            .unwrap()
            .into_shared()
            .unwrap()
        };

        // 1. Truncated peer records ([1] or 25-byte record missing compression) must fail instead
        //    of being silently skipped by limit negotiation.
        let dummy_offer = encode_enabled_offer(
            [1u8; 16],
            layout,
            2 << 20,
            KvCompression::Off,
            "127.0.0.1:9",
        );
        for truncated in [
            vec![1u8],
            encode_enabled_peer(layout, 64 << 10, KvCompression::Off)[..25].to_vec(),
        ] {
            let peer = prepare("truncated-rank-1", 1, 1 << 20);
            let err = join_peer(Some(&peer), 1, &NoopCopiers, |record| {
                Ok(vec![dummy_offer.clone(), record.to_vec(), truncated])
            })
            .err()
            .expect("truncated peer record must fail");
            assert!(err.to_string().contains("truncated"), "{err}");
            drop(peer);
            let _ = std::fs::remove_dir_all(directory.0.join("truncated-rank-1"));
        }

        // 2. A valid smaller limit from peer rank 2 propagates to rank 0 and rank 1.
        let zero = prepare("valid-rank-0", 0, 4 << 30);
        let peer1 = prepare("valid-rank-1", 1, 2 << 30);
        let peer2 = prepare("valid-rank-2", 2, 1 << 30);
        let addr: SocketAddr = "127.0.0.1:1".parse().unwrap();
        let (offer1_tx, offer1_rx) = mpsc::channel::<Vec<u8>>();
        let (offer2_tx, offer2_rx) = mpsc::channel::<Vec<u8>>();
        let (rec1_tx, rec1_rx) = mpsc::channel::<Vec<u8>>();
        let (rec2_tx, rec2_rx) = mpsc::channel::<Vec<u8>>();
        let (all1_tx, all1_rx) = mpsc::channel::<Vec<Vec<u8>>>();
        let (all2_tx, all2_rx) = mpsc::channel::<Vec<Vec<u8>>>();
        let factory = Arc::new(NoopCopiers);
        let f1 = factory.clone();
        let f2 = factory.clone();
        let h1 = std::thread::spawn(move || {
            join_peer(Some(&peer1), 1, f1.as_ref(), |record| {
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
        let h2 = std::thread::spawn(move || {
            join_peer(Some(&peer2), 2, f2.as_ref(), |record| {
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
        let summary = join_rank_zero(Some(&zero), &[(addr, addr), (addr, addr)], |mut offers| {
            let r1 = rec1_rx.recv_timeout(Duration::from_secs(10)).unwrap();
            let r2 = rec2_rx.recv_timeout(Duration::from_secs(10)).unwrap();
            let o2 = offers.remove(2);
            let o1 = offers.remove(1);
            offer1_tx.send(o1).unwrap();
            offer2_tx.send(o2).unwrap();
            all1_tx.send(vec![r1.clone(), r2.clone()]).unwrap();
            all2_tx.send(vec![r1.clone(), r2.clone()]).unwrap();
            Ok(vec![Vec::new(), r1, r2])
        })
        .unwrap()
        .unwrap();
        let s1 = h1.join().unwrap();
        let s2 = h2.join().unwrap();
        assert_eq!(zero.lock().as_ref().unwrap().resolved.disk_limit, 1 << 30);
        let expected_limit = crate::offload::gibibytes(1 << 30);
        assert!(summary.contains(&expected_limit), "{summary}");
        let expected_peer_summary = format!("serving rank zero, limit {expected_limit}");
        assert_eq!(s1.summary, expected_peer_summary);
        assert_eq!(s2.summary, expected_peer_summary);
        let mut store = offload::open(zero.take().unwrap(), &NoopCopiers).unwrap();
        store.close().unwrap();
        s1.join().unwrap();
        s2.join().unwrap();
    }

    #[test]
    fn peer_listeners_bind_matching_families_for_mixed_ipv4_and_ipv6_addresses() {
        assert!(PeerListeners::bind(&[], None).is_err());

        let v4_local: SocketAddr = "127.0.0.1:40000".parse().unwrap();
        let mapped_v4_local: SocketAddr = "[::ffff:127.0.0.1]:40001".parse().unwrap();
        let only_v4 = PeerListeners::bind(&[v4_local, mapped_v4_local], None).unwrap();
        assert!(only_v4.v4.is_some() && only_v4.v6.is_none());
        let adv_v4 = only_v4.advertised_address(v4_local).unwrap();
        let adv_mapped = only_v4.advertised_address(mapped_v4_local).unwrap();
        assert!(adv_v4.is_ipv4());
        assert_eq!(adv_v4, adv_mapped);
        let _c4 = TcpStream::connect_timeout(&adv_v4, Duration::from_secs(2)).unwrap();
        let _ = accept_within(&only_v4.v4.as_ref().unwrap().0, Duration::from_secs(2));

        // If a reused pool_listener is bound to a specific IPv4 address that does not match every
        // IPv4 peer's local address, PeerListeners binds a wildcard IPv4 listener instead.
        let specific_pool = TcpListener::bind("127.0.0.1:0").unwrap();
        let mismatched = PeerListeners::bind(
            &[v4_local, "127.0.0.2:40002".parse().unwrap()],
            Some(specific_pool),
        )
        .unwrap();
        assert!(
            mismatched
                .v4
                .as_ref()
                .unwrap()
                .0
                .local_addr()
                .unwrap()
                .ip()
                .is_unspecified()
        );

        // Exercise mixed IPv4 + native IPv6 in both orders when IPv6 loopback is available.
        let Ok(probe) = TcpListener::bind("[::1]:0") else {
            return;
        };
        drop(probe);
        let v6_local: SocketAddr = "[::1]:40003".parse().unwrap();
        for locals in [[v4_local, v6_local], [v6_local, v4_local]] {
            let reused_v4 = TcpListener::bind("0.0.0.0:0").unwrap();
            let reused_port = reused_v4.local_addr().unwrap().port();
            let listeners = PeerListeners::bind(&locals, Some(reused_v4)).unwrap();
            assert_eq!(listeners.v4.as_ref().unwrap().1, reused_port);
            assert!(listeners.v6.is_some());

            let adv4 = listeners.advertised_address(v4_local).unwrap();
            let adv6 = listeners.advertised_address(v6_local).unwrap();
            assert!(adv4.is_ipv4());
            assert!(adv6.is_ipv6());

            let _client4 = TcpStream::connect_timeout(&adv4, Duration::from_secs(2)).unwrap();
            let _client6 = TcpStream::connect_timeout(&adv6, Duration::from_secs(2)).unwrap();
            let _ = accept_within(&listeners.v4.as_ref().unwrap().0, Duration::from_secs(2));
            let _ = accept_within(&listeners.v6.as_ref().unwrap().0, Duration::from_secs(2));
        }
    }

    #[test]
    fn join_rank_zero_accepts_mixed_ipv4_and_ipv6_peers_and_ignores_trailing_hello_bytes() {
        let Ok(probe) = TcpListener::bind("[::1]:0") else {
            return;
        };
        drop(probe);

        let directory =
            DirGuard(crate::testing::test_directory("sharded", "mixed-family-join").unwrap());
        let local = geometry(64, &[("kv", 4096)], 3 * 4096);
        let layout = crate::geometry::fingerprint(std::slice::from_ref(&local));
        let prepare = |rank: usize| {
            let options = PrefixCacheOffload {
                memory_bytes: Some(0),
                disk: Some(directory.0.join(format!("rank-{rank}"))),
                disk_limit: Some(1 << 20),
                ..Default::default()
            };
            offload::prepare_with_inputs(
                &options,
                [5; 32],
                vec![local.clone()],
                vec![(rank, 0)],
                PrepareInputs {
                    max_active: 4,
                    input_staging: 0,
                    shard: Some((rank, 3)),
                    integrated: false,
                    max_sequence_pages: None,
                },
                &IdentityRegistrar,
            )
            .unwrap()
            .into_shared()
            .unwrap()
        };

        let zero = prepare(0);
        let peer1 = prepare(1);
        let peer2 = prepare(2);
        let v4: SocketAddr = "127.0.0.1:41001".parse().unwrap();
        let v6: SocketAddr = "[::1]:41002".parse().unwrap();
        let (offer1_tx, offer1_rx) = mpsc::channel::<Vec<u8>>();
        let (offer2_tx, offer2_rx) = mpsc::channel::<Vec<u8>>();
        let (rec1_tx, rec1_rx) = mpsc::channel::<Vec<u8>>();
        let (rec2_tx, rec2_rx) = mpsc::channel::<Vec<u8>>();
        let (all1_tx, all1_rx) = mpsc::channel::<Vec<Vec<u8>>>();
        let (all2_tx, all2_rx) = mpsc::channel::<Vec<Vec<u8>>>();
        let factory = Arc::new(NoopCopiers);
        let f1 = factory.clone();
        let f2 = factory.clone();
        let h1 = std::thread::spawn(move || {
            join_peer(Some(&peer1), 1, f1.as_ref(), |record| {
                rec1_tx.send(record.to_vec()).unwrap();
                let offer = offer1_rx.recv_timeout(Duration::from_secs(10)).unwrap();
                // Send one bogus HELLO with trailing bytes first; rank zero must ignore it and
                // still accept the real peer connection.
                if let RankZeroOffer::Enabled { token, address, .. } =
                    decode_rank_zero_offer(&offer).unwrap()
                {
                    let stream =
                        TcpStream::connect_timeout(&address, Duration::from_secs(2)).unwrap();
                    let mut bad_link = Link::new(stream).unwrap();
                    let mut bad_hello = Writer::new(HELLO);
                    bad_hello.bytes(token).u32(1).bytes(&layout).u8(0xAA);
                    bad_link.send(&bad_hello.finish()).unwrap();
                }
                let peers = all1_rx.recv_timeout(Duration::from_secs(10)).unwrap();
                let mut records = vec![offer];
                records.extend(peers);
                Ok(records)
            })
            .unwrap()
            .unwrap()
        });
        let h2 = std::thread::spawn(move || {
            join_peer(Some(&peer2), 2, f2.as_ref(), |record| {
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

        join_rank_zero(Some(&zero), &[(v4, v4), (v6, v6)], |mut offers| {
            let r1 = rec1_rx.recv_timeout(Duration::from_secs(10)).unwrap();
            let r2 = rec2_rx.recv_timeout(Duration::from_secs(10)).unwrap();
            let o2 = offers.remove(2);
            let o1 = offers.remove(1);
            offer1_tx.send(o1).unwrap();
            offer2_tx.send(o2).unwrap();
            all1_tx.send(vec![r1.clone(), r2.clone()]).unwrap();
            all2_tx.send(vec![r1.clone(), r2.clone()]).unwrap();
            Ok(vec![Vec::new(), r1, r2])
        })
        .unwrap()
        .unwrap();

        let s1 = h1.join().unwrap();
        let s2 = h2.join().unwrap();
        assert_eq!(zero.lock().as_ref().unwrap().shards.len(), 2);
        let mut store = offload::open(zero.take().unwrap(), &NoopCopiers).unwrap();
        store.close().unwrap();
        s1.join().unwrap();
        s2.join().unwrap();
    }
}
