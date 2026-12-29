/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Rank-owned TCP channels shared by preparation and serving core distribution.
//! Ignition authenticates checkpoint frames; serving validates received core signatures.

use std::collections::HashSet;
use std::io::{self, BufRead, Read, Write};
use std::net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::thread;
use std::time::Duration;

use crate::fabric::{self, Failure, Topology};
use flare_helios::execution::roce_fabric::Selection;
use serde::{Deserialize, Serialize};

#[derive(Clone, Deserialize)]
struct Config {
    rank: usize,
    world: usize,
    ring: bool,
    #[serde(default)]
    chain: bool,
    streams: usize,
    source_port: u16,
}

/// The helper's first input line: its relay configuration and the RoCE devices that the preparing
/// host's `[roce] devices` setting admits, empty for every eligible device, so that transfers use
/// the devices that carry the host's RDMA rails.
#[derive(Deserialize)]
struct Request {
    #[serde(flatten)]
    config: Config,
    #[serde(default)]
    devices: Vec<String>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Endpoint {
    pub record: Vec<u8>,
    pub port: u16,
}

/// A rank's in-process relay, retained until every core receiver has drained.
pub struct Relay {
    config: Config,
    topology: Topology,
    stopping: Arc<AtomicBool>,
    worker: Option<thread::JoinHandle<Result<(), Failure>>>,
}

impl Relay {
    pub fn start(
        rank: usize,
        streams: usize,
        topology: Topology,
        listener: TcpListener,
        source_port: u16,
    ) -> Result<Self, Failure> {
        topology.validate()?;
        let config = Config {
            rank,
            world: topology.links.len(),
            ring: topology.ring,
            chain: topology.chain,
            streams,
            source_port,
        };
        if rank >= config.world || !(1..=64).contains(&streams) || (rank == 0) != (source_port != 0)
        {
            return Err("invalid fabric relay rank or capacity".into());
        }
        listener.set_nonblocking(true)?;
        let stopping = Arc::new(AtomicBool::new(false));
        let (owned_config, owned_topology, stop) =
            (config.clone(), topology.clone(), stopping.clone());
        let worker =
            thread::spawn(move || serve(&owned_config, &owned_topology, listener, None, &stop));
        Ok(Self {
            config,
            topology,
            stopping,
            worker: Some(worker),
        })
    }

    pub fn connect(&self, stream: usize) -> Result<TcpStream, Failure> {
        if self.config.rank == 0 || stream >= self.config.streams {
            return Err("invalid fabric destination or stream".into());
        }
        upstream(
            &self.config,
            &self.topology,
            self.config.rank,
            stream,
            &Mutex::new(Connections::default()),
        )
    }

    pub fn finish(mut self) -> Result<(), Failure> {
        self.stopping.store(true, Ordering::Release);
        self.worker
            .take()
            .unwrap()
            .join()
            .map_err(|_| "fabric relay panicked")?
    }
}

impl Drop for Relay {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn read_json<T: serde::de::DeserializeOwned>(input: &mut impl BufRead) -> Result<T, Failure> {
    let mut bytes = Vec::new();
    input.take(65537).read_until(b'\n', &mut bytes)?;
    if bytes.len() > 65536 || bytes.last() != Some(&b'\n') {
        return Err("invalid preparation transport configuration".into());
    }
    Ok(serde_json::from_slice(&bytes)?)
}

fn write_reply(output: &mut impl Write, value: impl Serialize) -> Result<(), Failure> {
    writeln!(output, "{}", serde_json::to_string(&value)?)?;
    output.flush()?;
    Ok(())
}

fn reply(value: impl Serialize) -> Result<(), Failure> {
    write_reply(&mut io::stdout().lock(), value)
}

fn wait_for_eof(input: &mut impl Read) {
    while matches!(input.read(&mut [0; 1]), Err(e) if e.kind() == io::ErrorKind::Interrupted) {}
}

#[derive(Default)]
struct Connections {
    stopped: bool,
    tcp: Vec<TcpStream>,
    local: Vec<UnixStream>,
}

impl Connections {
    fn stop(&mut self) {
        self.stopped = true;
        for socket in &self.tcp {
            let _ = socket.shutdown(Shutdown::Both);
        }
        for socket in &self.local {
            let _ = socket.shutdown(Shutdown::Both);
        }
    }

    fn tcp(&mut self, socket: &TcpStream) -> io::Result<()> {
        if self.stopped {
            let _ = socket.shutdown(Shutdown::Both);
            return Err(io::ErrorKind::ConnectionAborted.into());
        }
        self.tcp.push(socket.try_clone()?);
        Ok(())
    }

    fn local(&mut self, socket: &UnixStream) -> io::Result<()> {
        if self.stopped {
            let _ = socket.shutdown(Shutdown::Both);
            return Err(io::ErrorKind::ConnectionAborted.into());
        }
        self.local.push(socket.try_clone()?);
        Ok(())
    }
}

const MIN_RELAY_BUFFER_BYTES: usize = 8 * 1024;
const MAX_RELAY_BUFFER_BYTES: usize = 512 * 1024;
const RELAY_BUFFER_BUDGET_BYTES: usize = 128 * 1024 * 1024;

/// Keep relay heap bounded across `(world - 1) * streams` bidirectional bridges while
/// preserving full 512 KiB buffers on typical cluster stream counts.
fn relay_buffer_bytes(world: usize, streams: usize) -> usize {
    let copiers = 2usize
        .saturating_mul(world.saturating_sub(1))
        .saturating_mul(streams)
        .max(1);
    (RELAY_BUFFER_BUDGET_BYTES / copiers).clamp(MIN_RELAY_BUFFER_BYTES, MAX_RELAY_BUFFER_BYTES)
}

fn copy_buffered(
    reader: &mut impl Read,
    writer: &mut impl Write,
    buffer_bytes: usize,
) -> io::Result<u64> {
    let mut buffer = vec![0u8; buffer_bytes.max(MIN_RELAY_BUFFER_BYTES)];
    let mut total = 0u64;
    loop {
        let read = match reader.read(&mut buffer) {
            Ok(0) => return Ok(total),
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        writer.write_all(&buffer[..read])?;
        total += read as u64;
    }
}

/// On EOF or error, close both directions before joining the other blocked copier.
fn bridge<A: Read + Write + Send, B: Read + Write + Send>(
    mut left: A,
    mut right: B,
    mut left_copy: A,
    mut right_copy: B,
    buffer_bytes: usize,
    stop: impl FnOnce(),
) -> Result<(), Failure> {
    thread::scope(|scope| {
        let (sender, receiver) = mpsc::channel();
        let second = sender.clone();
        let a = scope.spawn(move || {
            let _ = sender.send(copy_buffered(&mut left, &mut right, buffer_bytes));
        });
        let b = scope.spawn(move || {
            let _ = second.send(copy_buffered(&mut right_copy, &mut left_copy, buffer_bytes));
        });
        let result = receiver
            .recv()
            .map_err(|_| "preparation transfer worker stopped")?;
        stop();
        a.join()
            .map_err(|_| "preparation transfer worker panicked")?;
        b.join()
            .map_err(|_| "preparation transfer worker panicked")?;
        result?;
        Ok(())
    })
}

fn upstream(
    config: &Config,
    topology: &Topology,
    destination: usize,
    stream: usize,
    held: &Mutex<Connections>,
) -> Result<TcpStream, Failure> {
    let socket = if config.rank == 0 {
        let socket = TcpStream::connect((Ipv4Addr::LOCALHOST, config.source_port))?;
        held.lock().unwrap().tcp(&socket)?;
        socket
    } else {
        let path = topology.path(0, destination)?;
        let index = path
            .iter()
            .position(|&r| r == config.rank)
            .ok_or("rank is outside the transfer path")?;
        let previous = *path
            .get(index.checked_sub(1).ok_or("source has no upstream")?)
            .ok_or("missing upstream")?;
        let (local, remote) = topology.hop(config.rank, previous, stream)?;
        let socket = socket2::Socket::new(socket2::Domain::IPV4, socket2::Type::STREAM, None)?;
        socket.bind(&SocketAddr::from((local, 0)).into())?;
        held.lock().unwrap().tcp(&socket.try_clone()?.into())?;
        socket.connect_timeout(&SocketAddr::V4(remote).into(), Duration::from_secs(10))?;
        let socket: TcpStream = socket.into();
        socket
    };
    socket.set_nodelay(true)?;
    socket.set_write_timeout(Some(Duration::from_secs(30)))?;
    (&socket).write_all(&(destination as u32).to_le_bytes())?;
    (&socket).write_all(&(stream as u32).to_le_bytes())?;
    socket.set_write_timeout(None)?;
    Ok(socket)
}

fn header(socket: &mut impl Read, config: &Config) -> Result<(usize, usize), Failure> {
    let mut bytes = [0; 8];
    socket.read_exact(&mut bytes)?;
    let destination = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
    let stream = u32::from_le_bytes(bytes[4..].try_into().unwrap()) as usize;
    if destination == 0 || destination >= config.world || stream >= config.streams {
        return Err("preparation channel is outside its rank and stream slots".into());
    }
    Ok((destination, stream))
}

fn relay(
    mut socket: TcpStream,
    config: &Config,
    topology: &Topology,
    held: &Mutex<Connections>,
    slots: &Mutex<HashSet<(usize, usize)>>,
) -> Result<(), Failure> {
    let Ok(()) = socket.set_nodelay(true) else {
        return Ok(());
    };
    let Ok(()) = socket.set_read_timeout(Some(Duration::from_secs(5))) else {
        return Ok(());
    };
    // Stray LAN probes on the wildcard listener fail header or fabric-endpoint validation;
    // drop them quietly without aborting active transfers.
    let Ok((destination, stream)) = header(&mut socket, config) else {
        return Ok(());
    };
    let Ok(path) = topology.path(0, destination) else {
        return Ok(());
    };
    let Some(index) = path.iter().position(|&r| r == config.rank) else {
        return Ok(());
    };
    let Some(&downstream) = path.get(index + 1) else {
        return Ok(());
    };
    let Ok((from, to)) = topology.hop(downstream, config.rank, stream) else {
        return Ok(());
    };
    let Ok(local_addr) = socket.local_addr() else {
        return Ok(());
    };
    let Ok(peer_addr) = socket.peer_addr() else {
        return Ok(());
    };
    if local_addr != SocketAddr::V4(to) || peer_addr.ip() != from {
        return Ok(());
    }
    if !slots.lock().unwrap().insert((destination, stream)) {
        return Ok(());
    }
    held.lock().unwrap().tcp(&socket)?;
    socket.set_read_timeout(None)?;
    let upstream = upstream(config, topology, destination, stream, held)?;
    let buffer_bytes = relay_buffer_bytes(config.world, config.streams);
    bridge(&socket, &upstream, &socket, &upstream, buffer_bytes, || {
        let _ = socket.shutdown(Shutdown::Both);
        let _ = upstream.shutdown(Shutdown::Both);
    })
}

fn local(
    mut socket: UnixStream,
    config: &Config,
    topology: &Topology,
    held: &Mutex<Connections>,
    slots: &Mutex<HashSet<(usize, usize)>>,
) -> Result<(), Failure> {
    socket.set_read_timeout(Some(Duration::from_secs(30)))?;
    let (destination, stream) = header(&mut socket, config)?;
    if destination != config.rank || !slots.lock().unwrap().insert((destination, stream)) {
        return Err("invalid or duplicate local preparation channel".into());
    }
    socket.set_read_timeout(None)?;
    let upstream = upstream(config, topology, destination, stream, held)?;
    let buffer_bytes = relay_buffer_bytes(config.world, config.streams);
    bridge(&socket, &upstream, &socket, &upstream, buffer_bytes, || {
        let _ = socket.shutdown(Shutdown::Both);
        let _ = upstream.shutdown(Shutdown::Both);
    })
}

fn read_topology(input: &mut impl BufRead, config: &Config) -> Result<Topology, Failure> {
    let endpoints: Vec<Endpoint> = read_json(input)?;
    if endpoints.len() != config.world {
        return Err("fabric rank count differs".into());
    }
    let ports = endpoints.iter().map(|e| e.port).collect::<Vec<_>>();
    let records = endpoints.into_iter().map(|e| e.record).collect::<Vec<_>>();
    Topology::plan_shape(&records, &ports, config.ring, config.chain, false, false)
}

struct Unlink<'a>(&'a Path);

impl Drop for Unlink<'_> {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(self.0);
    }
}

pub fn run(path: &Path) -> Result<(), Failure> {
    let mut input = io::BufReader::new(io::stdin());
    let Request { config, devices } = read_json(&mut input)?;
    if !(2..=16).contains(&config.world)
        || config.rank >= config.world
        || !(1..=64).contains(&config.streams)
        || (config.rank == 0) != (config.source_port != 0)
    {
        return Err("invalid preparation transport rank or capacity".into());
    }
    let record = fabric::discover(&Selection {
        devices,
        ..Selection::default()
    })?;
    let network = TcpListener::bind((Ipv4Addr::UNSPECIFIED, 0))?;
    let local_listener = UnixListener::bind(path)?;
    let _unlink = Unlink(path);
    reply(Endpoint {
        record,
        port: network.local_addr()?.port(),
    })?;
    let topology = read_topology(&mut input, &config)?;
    network.set_nonblocking(true)?;
    local_listener.set_nonblocking(true)?;
    reply(serde_json::json!({"ready": true}))?;
    let stopping = Arc::new(AtomicBool::new(false));
    let parent_stopped = stopping.clone();
    thread::spawn(move || {
        wait_for_eof(&mut input);
        parent_stopped.store(true, Ordering::Release);
    });
    serve(&config, &topology, network, Some(local_listener), &stopping)
}

fn drain_results(receiver: &mpsc::Receiver<Result<(), Failure>>, error: &mut Option<Failure>) {
    while let Ok(result) = receiver.try_recv() {
        if let Err(failure) = result
            && error.is_none()
        {
            *error = Some(failure);
        }
    }
}

fn retry_accept(kind: io::ErrorKind) -> bool {
    matches!(kind, io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted)
}

fn serve(
    config: &Config,
    topology: &Topology,
    network: TcpListener,
    local_listener: Option<UnixListener>,
    stopping: &AtomicBool,
) -> Result<(), Failure> {
    let held = Mutex::new(Connections::default());
    let slots = Mutex::new(HashSet::new());
    thread::scope(|scope| -> Result<(), Failure> {
        let (sender, receiver) = mpsc::channel();
        let mut workers: Vec<thread::ScopedJoinHandle<'_, ()>> = Vec::new();
        let mut error = None;
        let max_workers = config.world * config.streams + 16;
        while !stopping.load(Ordering::Acquire) {
            drain_results(&receiver, &mut error);
            if error.is_some() {
                break;
            }
            let mut idx = 0;
            while idx < workers.len() {
                if workers[idx].is_finished() {
                    let worker = workers.swap_remove(idx);
                    if worker.join().is_err() {
                        error = Some("preparation relay panicked".into());
                        break;
                    }
                } else {
                    idx += 1;
                }
            }
            if error.is_some() {
                break;
            }
            match network.accept() {
                Ok((socket, _)) => {
                    if workers.len() >= max_workers {
                        drop(socket);
                    } else {
                        let (config, topology, held, slots, sender) =
                            (&config, &topology, &held, &slots, sender.clone());
                        workers.push(scope.spawn(move || {
                            let _ = sender.send(relay(socket, config, topology, held, slots));
                        }));
                    }
                }
                Err(e) if retry_accept(e.kind()) => {}
                Err(e) => {
                    error = Some(e.into());
                    break;
                }
            }
            if let Some(local_listener) = &local_listener {
                match local_listener.accept() {
                    Ok((socket, _)) => {
                        if workers.len() >= max_workers {
                            error = Some("preparation channel capacity exceeded".into());
                            break;
                        }
                        if let Err(e) = held.lock().unwrap().local(&socket) {
                            error = Some(e.into());
                            break;
                        }
                        let (config, topology, held, slots, sender) =
                            (&config, &topology, &held, &slots, sender.clone());
                        workers.push(scope.spawn(move || {
                            let _ = sender.send(local(socket, config, topology, held, slots));
                        }));
                    }
                    Err(e) if retry_accept(e.kind()) => {}
                    Err(e) => {
                        error = Some(e.into());
                        break;
                    }
                }
            }
            #[cfg(test)]
            tests::wait_for_worker_batch(&workers);
            thread::sleep(Duration::from_millis(10));
        }
        // Closing the sockets can itself produce worker errors.
        drain_results(&receiver, &mut error);
        held.lock().unwrap().stop();
        for worker in workers {
            if worker.join().is_err() && error.is_none() {
                error = Some("preparation relay panicked".into());
            }
        }
        error.map_or(Ok(()), Err)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const TIMEOUT: Duration = Duration::from_secs(3);

    #[test]
    fn stopped_connections_reject_and_close_late_sockets() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let tcp = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut peer, _) = listener.accept().unwrap();
        let (local, mut client) = UnixStream::pair().unwrap();
        peer.set_read_timeout(Some(TIMEOUT)).unwrap();
        client.set_read_timeout(Some(TIMEOUT)).unwrap();

        let mut held = Connections::default();
        held.stop();
        assert_eq!(
            held.tcp(&tcp).unwrap_err().kind(),
            io::ErrorKind::ConnectionAborted
        );
        assert_eq!(
            held.local(&local).unwrap_err().kind(),
            io::ErrorKind::ConnectionAborted
        );
        assert_eq!(peer.read(&mut [0]).unwrap(), 0);
        assert_eq!(client.read(&mut [0]).unwrap(), 0);
    }

    #[test]
    fn a_header_received_after_stop_cannot_start_a_bridge() {
        let source = TcpListener::bind("127.0.0.1:0").unwrap();
        let network = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = network.local_addr().unwrap();
        network.set_nonblocking(true).unwrap();
        let mut late = TcpStream::connect(address).unwrap();
        let mut active = TcpStream::connect(address).unwrap();
        late.set_read_timeout(Some(TIMEOUT)).unwrap();
        active.set_read_timeout(Some(TIMEOUT)).unwrap();
        let topology = Topology::plan(
            &vec![b"a 127.0.0.1/8 -\n".to_vec(); 2],
            &[address.port(), late.local_addr().unwrap().port()],
            false,
        )
        .unwrap();
        let config = Config {
            rank: 0,
            world: 2,
            ring: false,
            chain: false,
            streams: 2,
            source_port: source.local_addr().unwrap().port(),
        };
        let stopping = Arc::new(AtomicBool::new(false));
        let stop = stopping.clone();
        let (done, result) = mpsc::channel();
        thread::spawn(move || {
            let _ = done.send(serve(&config, &topology, network, None, &stop));
        });

        // The second channel proves the first was accepted. Its EOF marks shutdown.
        let expected = [1, 0, 0, 0, 1, 0, 0, 0];
        active.write_all(&expected).unwrap();
        socket2::SockRef::from(&source)
            .set_read_timeout(Some(TIMEOUT))
            .unwrap();
        let (mut upstream, _) = source.accept().unwrap();
        upstream.set_read_timeout(Some(TIMEOUT)).unwrap();
        let mut received = [0; 8];
        upstream.read_exact(&mut received).unwrap();
        assert_eq!(received, expected);
        stopping.store(true, Ordering::Release);
        assert_eq!(active.read(&mut [0]).unwrap(), 0);
        late.write_all(&[1, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        result.recv_timeout(TIMEOUT).unwrap().unwrap();
        assert_eq!(late.read(&mut [0]).unwrap(), 0);
        source.set_nonblocking(true).unwrap();
        assert_eq!(
            source.accept().unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
    }

    #[test]
    fn draining_worker_results_keeps_the_first_failure() {
        let (sender, receiver) = mpsc::channel();
        for result in [Ok(()), Ok(()), Err("boom".into()), Err("second".into())] {
            sender.send(result).unwrap();
        }
        let mut error = None;
        drain_results(&receiver, &mut error);
        assert_eq!(error.as_ref().unwrap().to_string(), "boom");
        assert!(matches!(
            receiver.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        sender.send(Err("later".into())).unwrap();
        drain_results(&receiver, &mut error);
        assert_eq!(error.unwrap().to_string(), "boom");
    }

    thread_local! {
        static WORKER_BATCH: std::cell::OnceCell<(usize, mpsc::Sender<()>)> = const { std::cell::OnceCell::new() };
    }

    // Let the clients finish in order while the listener is between polls.
    pub(super) fn wait_for_worker_batch(workers: &[thread::ScopedJoinHandle<'_, ()>]) {
        WORKER_BATCH.with(|batch| {
            if let Some((count, turn)) = batch.get()
                && workers.len() == *count
            {
                for worker in workers {
                    turn.send(()).unwrap();
                    let start = std::time::Instant::now();
                    while !worker.is_finished() {
                        assert!(start.elapsed() < TIMEOUT);
                        thread::sleep(Duration::from_millis(1));
                    }
                }
            }
        });
    }

    #[test]
    fn shutdown_reports_a_local_failure_queued_behind_completed_channels() {
        let temporary = tempfile::tempdir().unwrap();
        let path = temporary.path().join("channels.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let network = TcpListener::bind("127.0.0.1:0").unwrap();
        let source = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        network.set_nonblocking(true).unwrap();
        socket2::SockRef::from(&source)
            .set_read_timeout(Some(TIMEOUT))
            .unwrap();
        let topology = Topology::plan(
            &vec![b"a 127.0.0.1/8 -\n".to_vec(); 2],
            &[
                source.local_addr().unwrap().port(),
                network.local_addr().unwrap().port(),
            ],
            false,
        )
        .unwrap();
        let config = Config {
            rank: 1,
            world: 2,
            ring: false,
            chain: false,
            streams: 2,
            source_port: 0,
        };
        let mut clients = [(); 3].map(|_| UnixStream::connect(&path).unwrap());
        let count = clients.len();
        let stopping = Arc::new(AtomicBool::new(false));
        let stop = stopping.clone();
        let (turn, ready) = mpsc::channel();
        let worker = thread::spawn(move || {
            WORKER_BATCH.with(|batch| batch.set((count, turn)).unwrap());
            serve(&config, &topology, network, Some(listener), &stop)
        });

        for (stream, client) in clients[..2].iter_mut().enumerate() {
            ready.recv_timeout(TIMEOUT).unwrap();
            let expected = [1, 0, 0, 0, stream as u8, 0, 0, 0];
            client.write_all(&expected).unwrap();
            let (mut upstream, _) = source.accept().unwrap();
            upstream.set_read_timeout(Some(TIMEOUT)).unwrap();
            let mut received = [0; 8];
            upstream.read_exact(&mut received).unwrap();
            assert_eq!(received, expected);
            drop(upstream);
            client.set_read_timeout(Some(TIMEOUT)).unwrap();
            assert_eq!(client.read(&mut [0]).unwrap(), 0);
        }
        ready.recv_timeout(TIMEOUT).unwrap();
        stopping.store(true, Ordering::Release);
        clients[2].write_all(&[0; 8]).unwrap();
        let failure = worker.join().unwrap().unwrap_err();
        assert!(failure.to_string().contains("rank and stream slots"));
    }

    #[test]
    fn endpoint_errors_unlink_the_bound_socket() {
        let temporary = tempfile::tempdir().unwrap();
        let path = temporary.path().join("channels.sock");
        let config = Config {
            rank: 1,
            world: 2,
            ring: false,
            chain: false,
            streams: 1,
            source_port: 0,
        };
        let prepare = |mut input: &[u8]| {
            let _listener = UnixListener::bind(&path).unwrap();
            let _unlink = Unlink(&path);
            assert!(path.exists());
            read_topology(&mut input, &config)
        };
        for line in [
            &b"{\n"[..],
            b"[]\n",
            b"[{\"record\":[],\"port\":0},{\"record\":[],\"port\":0}]\n",
        ] {
            assert!(prepare(line).is_err());
            assert!(!path.try_exists().unwrap());
        }
    }

    #[test]
    fn replies_flush_one_json_line_and_report_broken_pipes() {
        let ready = serde_json::json!({"ready": true});
        let mut output = io::BufWriter::new(Vec::new());
        write_reply(&mut output, &ready).unwrap();
        assert_eq!(output.get_ref(), b"{\"ready\":true}\n");

        let (mut pipe, reader) = UnixStream::pair().unwrap();
        drop(reader);
        for failure in [
            write_reply(&mut pipe, &ready).unwrap_err(),
            write_reply(&mut io::BufWriter::new(pipe), &ready).unwrap_err(),
        ] {
            assert_eq!(
                failure.downcast_ref::<io::Error>().unwrap().kind(),
                io::ErrorKind::BrokenPipe
            );
        }
    }

    #[test]
    fn parent_watcher_retries_interrupted_reads_before_data_or_eof() {
        struct Interrupted<'a> {
            reads: usize,
            bytes: &'a [u8],
        }
        impl Read for Interrupted<'_> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                self.reads += 1;
                if self.reads <= 2 {
                    return Err(io::ErrorKind::Interrupted.into());
                }
                self.bytes.read(buf)
            }
        }

        for bytes in [&b""[..], b"x"] {
            let mut input = Interrupted { reads: 0, bytes };
            wait_for_eof(&mut input);
            assert_eq!(input.reads, 3);
            assert!(input.bytes.is_empty());
        }
    }

    #[test]
    fn interrupted_and_nonblocking_accepts_are_retryable() {
        assert!(retry_accept(io::ErrorKind::Interrupted));
        assert!(retry_accept(io::ErrorKind::WouldBlock));
        assert!(!retry_accept(io::ErrorKind::InvalidInput));
    }

    #[test]
    fn copy_buffered_transfers_multi_buffer_payload_across_eintr() {
        struct ChunkedEintrReader<'a> {
            data: &'a [u8],
            pos: usize,
            reads: usize,
        }
        impl Read for ChunkedEintrReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                self.reads += 1;
                if self.reads % 3 == 0 {
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "retry"));
                }
                let remaining = self.data.len() - self.pos;
                if remaining == 0 {
                    return Ok(0);
                }
                let take = remaining.min(buf.len()).min(131_073);
                buf[..take].copy_from_slice(&self.data[self.pos..self.pos + take]);
                self.pos += take;
                Ok(take)
            }
        }
        let payload: Vec<u8> = (0..(MAX_RELAY_BUFFER_BYTES * 2 + 12345))
            .map(|i| (i.wrapping_mul(31) & 0xff) as u8)
            .collect();
        let mut reader = ChunkedEintrReader { data: &payload, pos: 0, reads: 0 };
        let mut output = Vec::new();
        let copied = copy_buffered(&mut reader, &mut output, MAX_RELAY_BUFFER_BYTES).unwrap();
        assert_eq!(copied, payload.len() as u64);
        assert_eq!(output, payload);
    }

    #[test]
    fn relay_buffer_bytes_bounds_aggregate_heap_at_high_world_and_stream_counts() {
        assert_eq!(relay_buffer_bytes(2, 8), MAX_RELAY_BUFFER_BYTES);
        assert_eq!(relay_buffer_bytes(16, 8), MAX_RELAY_BUFFER_BYTES);
        assert_eq!(relay_buffer_bytes(2, 64), MAX_RELAY_BUFFER_BYTES);
        let scaled = relay_buffer_bytes(16, 64);
        assert!(scaled >= MIN_RELAY_BUFFER_BYTES && scaled < MAX_RELAY_BUFFER_BYTES);
        assert!(scaled * 2 * 15 * 64 <= RELAY_BUFFER_BUDGET_BYTES);
    }

    #[test]
    fn a_request_carries_the_preparing_host_device_selection_when_it_names_one() {
        let line = b"{\"rank\":1,\"world\":4,\"ring\":true,\"chain\":false,\"streams\":8,\
            \"source_port\":0,\"devices\":[\"rocep1s0f1\",\"roceP2p1s0f1\"]}\n";
        let Request { config, devices } = read_json(&mut &line[..]).unwrap();
        assert_eq!(
            (config.rank, config.world, config.ring, config.streams),
            (1, 4, true, 8)
        );
        assert_eq!(devices, ["rocep1s0f1", "roceP2p1s0f1"]);
        let line = b"{\"rank\":0,\"world\":2,\"ring\":false,\"streams\":1,\"source_port\":9}\n";
        let Request { config, devices } = read_json(&mut &line[..]).unwrap();
        assert_eq!((config.source_port, config.chain), (9, false));
        assert!(devices.is_empty());
    }

    #[test]
    fn accepted_relay_socket_disables_nagle_for_small_responses() {
        let source = TcpListener::bind("127.0.0.1:0").unwrap();
        let network = TcpListener::bind("127.0.0.1:0").unwrap();
        let peer = TcpListener::bind("127.0.0.1:0").unwrap();
        let topology = Topology::plan(
            &vec![b"a 127.0.0.1/8 -\n".to_vec(); 2],
            &[
                network.local_addr().unwrap().port(),
                peer.local_addr().unwrap().port(),
            ],
            false,
        )
        .unwrap();
        let config = Config {
            rank: 0,
            world: 2,
            ring: false,
            chain: false,
            streams: 1,
            source_port: source.local_addr().unwrap().port(),
        };
        let mut client = TcpStream::connect(network.local_addr().unwrap()).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let (accepted, _) = network.accept().unwrap();
        let observed = accepted.try_clone().unwrap();
        let held = Mutex::new(Connections::default());
        let slots = Mutex::new(HashSet::new());
        client.write_all(&1u32.to_le_bytes()).unwrap();
        client.write_all(&0u32.to_le_bytes()).unwrap();
        thread::scope(|scope| {
            let worker = scope.spawn(|| relay(accepted, &config, &topology, &held, &slots));
            let (mut upstream, _) = source.accept().unwrap();
            upstream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            upstream.read_exact(&mut [0; 8]).unwrap();
            let nodelay = observed.nodelay().unwrap();
            upstream.write_all(&[7, 11, 13, 17]).unwrap();
            let mut response = [0; 4];
            client.read_exact(&mut response).unwrap();
            client.shutdown(Shutdown::Both).unwrap();
            worker.join().unwrap().unwrap();
            assert_eq!(response, [7, 11, 13, 17]);
            assert!(nodelay);
        });
    }

    #[test]
    fn concurrent_direct_and_relayed_channels_preserve_both_directions_and_drain() {
        for (world, ring, chain) in [
            (2, false, false),
            (4, false, false),
            (4, true, false),
            (4, false, true),
        ] {
            let temporary = tempfile::tempdir().unwrap();
            let source = TcpListener::bind("127.0.0.1:0").unwrap();
            let source_port = source.local_addr().unwrap().port();
            let network = (0..world)
                .map(|_| TcpListener::bind("127.0.0.1:0").unwrap())
                .collect::<Vec<_>>();
            let ports = network
                .iter()
                .map(|s| s.local_addr().unwrap().port())
                .collect::<Vec<_>>();
            let records = vec![b"a 127.0.0.1/8 -\n".to_vec(); world];
            let topology =
                Topology::plan_shape(&records, &ports, ring, chain, false, false).unwrap();
            let stopping = AtomicBool::new(false);
            let streams = 4;
            thread::scope(|scope| {
                let server = scope.spawn(|| {
                    thread::scope(|scope| {
                        for _ in 0..(world - 1) * streams {
                            let (mut socket, _) = source.accept().unwrap();
                            scope.spawn(move || {
                                socket
                                    .set_read_timeout(Some(Duration::from_secs(10)))
                                    .unwrap();
                                let mut header = [0; 8];
                                socket.read_exact(&mut header).unwrap();
                                let mut bytes = vec![0; 1 << 20];
                                socket.read_exact(&mut bytes).unwrap();
                                assert!(bytes.iter().all(|b| *b == header[0] + header[4]));
                                socket.write_all(&bytes).unwrap();
                                socket.read_exact(&mut [0; 1]).unwrap();
                            });
                        }
                    });
                });
                let mut relays = Vec::new();
                for (rank, listener) in network.into_iter().enumerate() {
                    let local =
                        UnixListener::bind(temporary.path().join(rank.to_string())).unwrap();
                    listener.set_nonblocking(true).unwrap();
                    local.set_nonblocking(true).unwrap();
                    let (topology, stopping) = (&topology, &stopping);
                    relays.push(scope.spawn(move || {
                        serve(
                            &Config {
                                rank,
                                world,
                                ring,
                                chain,
                                streams,
                                source_port: if rank == 0 { source_port } else { 0 },
                            },
                            topology,
                            listener,
                            Some(local),
                            stopping,
                        )
                    }));
                }
                let mut clients = Vec::new();
                for rank in 1..world {
                    for stream in 0..streams {
                        let path = temporary.path().join(rank.to_string());
                        clients.push(scope.spawn(move || {
                            let mut socket = UnixStream::connect(path).unwrap();
                            socket
                                .set_read_timeout(Some(Duration::from_secs(10)))
                                .unwrap();
                            socket.write_all(&(rank as u32).to_le_bytes()).unwrap();
                            socket.write_all(&(stream as u32).to_le_bytes()).unwrap();
                            let bytes = vec![(rank + stream) as u8; 1 << 20];
                            socket.write_all(&bytes).unwrap();
                            let mut response = vec![0; bytes.len()];
                            socket.read_exact(&mut response).unwrap();
                            assert_eq!(response, bytes);
                            socket.write_all(&[1]).unwrap();
                        }));
                    }
                }
                for client in clients {
                    client.join().unwrap();
                }
                server.join().unwrap();
                stopping.store(true, Ordering::Release);
                for relay in relays {
                    relay.join().unwrap().unwrap();
                }
            });
        }
    }
    #[test]
    fn rejected_channel_aborts_blocked_siblings_before_workers_exit() {
        let temporary = tempfile::tempdir().unwrap();
        let source = TcpListener::bind("127.0.0.1:0").unwrap();
        let network = TcpListener::bind("127.0.0.1:0").unwrap();
        let local_path = temporary.path().join("channels.sock");
        let listener = UnixListener::bind(&local_path).unwrap();
        network.set_nonblocking(true).unwrap();
        listener.set_nonblocking(true).unwrap();
        let topology = Topology::plan(
            &vec![b"a 127.0.0.1/8 -\n".to_vec(); 2],
            &[
                source.local_addr().unwrap().port(),
                network.local_addr().unwrap().port(),
            ],
            false,
        )
        .unwrap();
        let worker = thread::spawn(move || {
            serve(
                &Config {
                    rank: 1,
                    world: 2,
                    ring: false,
                    chain: false,
                    streams: 2,
                    source_port: 0,
                },
                &topology,
                network,
                Some(listener),
                &AtomicBool::new(false),
            )
        });
        let mut active = UnixStream::connect(&local_path).unwrap();
        active
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        active.write_all(&[1, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        let (mut upstream, _) = source.accept().unwrap();
        upstream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        upstream.read_exact(&mut [0; 8]).unwrap();
        let mut rejected = UnixStream::connect(&local_path).unwrap();
        rejected.write_all(&[0; 8]).unwrap();
        assert_eq!(active.read(&mut [0; 1]).unwrap(), 0);
        assert_eq!(upstream.read(&mut [0; 1]).unwrap(), 0);
        assert!(
            worker
                .join()
                .unwrap()
                .unwrap_err()
                .to_string()
                .contains("rank and stream slots")
        );
    }

    #[test]
    fn stray_lan_probes_do_not_abort_active_relay() {
        let source = TcpListener::bind("127.0.0.1:0").unwrap();
        let network = TcpListener::bind("127.0.0.1:0").unwrap();
        let network_addr = network.local_addr().unwrap();
        let peer = TcpListener::bind("127.0.0.1:0").unwrap();
        network.set_nonblocking(true).unwrap();
        let topology = Topology::plan(
            &vec![b"a 127.0.0.1/8 -\n".to_vec(); 2],
            &[network_addr.port(), peer.local_addr().unwrap().port()],
            false,
        )
        .unwrap();
        let stopping = Arc::new(AtomicBool::new(false));
        let stop_worker = stopping.clone();
        let config = Config {
            rank: 0,
            world: 2,
            ring: false,
            chain: false,
            streams: 1,
            source_port: source.local_addr().unwrap().port(),
        };
        let worker = thread::spawn(move || serve(&config, &topology, network, None, &stop_worker));

        // Send several stray LAN probes (invalid header, immediate EOF) before the real peer.
        for payload in [&b"GET / HTTP/1.1\r\n"[..], &b""[..], &[0xff; 8][..]] {
            let mut probe = TcpStream::connect(network_addr).unwrap();
            let _ = probe.write_all(payload);
            let _ = probe.shutdown(Shutdown::Both);
        }
        // Real peer must still connect and transfer cleanly.
        let mut client = TcpStream::connect(network_addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        client.write_all(&1u32.to_le_bytes()).unwrap();
        client.write_all(&0u32.to_le_bytes()).unwrap();
        let (mut upstream, _) = source.accept().unwrap();
        upstream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        upstream.read_exact(&mut [0; 8]).unwrap();
        upstream.write_all(&[1, 2, 3, 4]).unwrap();
        let mut response = [0; 4];
        client.read_exact(&mut response).unwrap();
        assert_eq!(response, [1, 2, 3, 4]);
        client.shutdown(Shutdown::Both).unwrap();
        stopping.store(true, Ordering::Release);
        worker.join().unwrap().unwrap();
    }
}
