/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The gRPC `Pool` service: `Hello`, and one `Session` stream per instance process.

use super::core::{Event, OpenPeer, PoolHandle};
use crate::control::UnixConnectInfo;
use crate::proto::v2::{
    self, ClientMessage, HelloReply, HelloRequest, ServerMessage, pool_server::Pool,
};
use std::pin::Pin;
use std::sync::Arc;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};
use tokio_stream::{Stream, StreamExt, wrappers::ReceiverStream};
use tonic::{Request, Response, Status, Streaming};

/// Outbound messages queued per session before it is considered stuck.
const OUTBOUND: usize = 4096;
/// Maximum concurrent open `Session` and `Rank` streams served by one pool manager.
const MAX_SESSIONS: usize = 1024;

type SessionStream = Pin<Box<dyn Stream<Item = Result<ServerMessage, Status>> + Send>>;
type RankStream = Pin<Box<dyn Stream<Item = Result<v2::RankServerMessage, Status>> + Send>>;

struct PermitStream<O> {
    inner: ReceiverStream<O>,
    done: Option<oneshot::Sender<()>>,
}

impl<O> Stream for PermitStream<O> {
    type Item = O;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let item = Pin::new(&mut self.inner).poll_next(cx);
        if matches!(item, std::task::Poll::Ready(None)) {
            self.done.take();
        }
        item
    }
}

#[derive(Clone)]
pub struct PoolService {
    handle: PoolHandle,
    session_permits: Arc<Semaphore>,
    /// BLAKE2b-256 digest of `--auth-token-file`, enforced on non-Unix (`--listen`) RPCs.
    auth_token: Option<Arc<[u8; 32]>>,
}

impl PoolService {
    pub fn new(handle: PoolHandle) -> Self {
        Self::with_auth(handle, None)
    }

    pub fn with_auth(handle: PoolHandle, auth_token: Option<[u8; 32]>) -> Self {
        Self {
            handle,
            session_permits: Arc::new(Semaphore::new(MAX_SESSIONS)),
            auth_token: auth_token.map(Arc::new),
        }
    }

    /// Authenticate network (`!peer.unix`) RPCs against the configured bearer token digest.
    /// Unix-socket peers authenticate through kernel `SO_PEERCRED` UID/GID and socket permissions.
    fn authorize<T>(&self, request: &Request<T>, peer: &OpenPeer) -> Result<(), Status> {
        if peer.unix {
            return Ok(());
        }
        let Some(expected) = &self.auth_token else {
            return Ok(());
        };
        let authorized = request
            .metadata()
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .and_then(|header| header.split_once(' '))
            .is_some_and(|(scheme, token)| {
                scheme.eq_ignore_ascii_case("bearer")
                    && !token.is_empty()
                    && flare_selene::pool::verify_auth_token_hash(expected, token)
            });
        if authorized {
            Ok(())
        } else {
            Err(Status::unauthenticated(
                "missing or invalid pool authentication token",
            ))
        }
    }
    async fn forward<I: Send + 'static, O: Send + 'static>(
        &self,
        permit: OwnedSemaphorePermit,
        mut inbound: Streaming<I>,
        open: impl FnOnce(mpsc::Sender<O>, oneshot::Sender<Option<u64>>) -> Event + Send,
        message: fn(u64, I) -> Event,
        closed: fn(u64) -> Event,
    ) -> Result<Response<Pin<Box<dyn Stream<Item = Result<O, Status>> + Send>>>, Status> {
        let (tx, rx) = mpsc::channel(OUTBOUND);
        let (reply, answer) = oneshot::channel();
        let events = self.handle.events.clone();
        events
            .send(open(tx, reply))
            .await
            .map_err(|_| Status::unavailable("the pool is stopped"))?;
        if let Some(id) = answer
            .await
            .map_err(|_| Status::unavailable("the pool is stopped"))?
        {
            let (done_tx, mut done_rx) = oneshot::channel::<()>();
            tokio::spawn(async move {
                let _permit = permit;
                loop {
                    tokio::select! {
                        biased;
                        _ = &mut done_rx => {
                            let _ = events.send(closed(id)).await;
                            return;
                        }
                        msg = inbound.message() => match msg {
                            Ok(Some(m)) => {
                                if events.send(message(id, m)).await.is_err() {
                                    return;
                                }
                            }
                            Ok(None) | Err(_) => {
                                let _ = events.send(closed(id)).await;
                                return;
                            }
                        }
                    }
                }
            });
            let stream = PermitStream {
                inner: ReceiverStream::new(rx),
                done: Some(done_tx),
            };
            return Ok(Response::new(Box::pin(stream.map(Ok::<_, Status>))));
        }
        Ok(Response::new(Box::pin(
            ReceiverStream::new(rx).map(Ok::<_, Status>),
        )))
    }
}

#[tonic::async_trait]
impl Pool for PoolService {
    type SessionStream = SessionStream;
    type RankStream = RankStream;

    async fn rank(
        &self,
        request: Request<Streaming<v2::RankClientMessage>>,
    ) -> Result<Response<Self::RankStream>, Status> {
        let peer = peer(&request);
        self.authorize(&request, &peer)?;
        let Ok(permit) = self.session_permits.clone().try_acquire_owned() else {
            return Err(Status::resource_exhausted(
                "too many concurrent pool sessions",
            ));
        };
        let mut inbound = request.into_inner();
        let first = inbound
            .message()
            .await?
            .ok_or_else(|| Status::invalid_argument("the stream ended before `attach`"))?;
        let Some(v2::rank_client_message::M::Attach(attach)) = first.m else {
            return Err(Status::invalid_argument(
                "the first message must be `attach`",
            ));
        };
        self.forward(
            permit,
            inbound,
            |tx, reply| Event::RankOpen {
                peer,
                attach: Box::new(attach),
                tx,
                reply,
            },
            |aid, message| Event::RankMessage {
                aid,
                message: Box::new(message),
            },
            |aid| Event::RankClosed { aid },
        )
        .await
    }

    async fn hello(&self, request: Request<HelloRequest>) -> Result<Response<HelloReply>, Status> {
        let shared = &self.handle.shared;
        let peer = peer(&request);
        self.authorize(&request, &peer)?;
        let message = request.into_inner();
        if message.protocol != 2 {
            return Ok(Response::new(HelloReply {
                status: v2::HelloStatus::VersionMismatch as i32,
                protocol: 2,
                ..Default::default()
            }));
        }
        let same_host = peer.shared_memory(shared.uid, shared.gid);
        let readiness = *shared.readiness.lock().unwrap();
        Ok(Response::new(HelloReply {
            status: v2::HelloStatus::HelloOk as i32,
            pool_name: shared.name.clone(),
            protocol: 2,
            manager_incarnation: shared.incarnation,
            encryption: shared.encryption as i32,
            readiness: Some(readiness),
            data_transports: shared.transports.iter().map(|t| *t as i32).collect(),
            limits: Some(shared.limits.to_wire()),
            shared_memory: same_host.then(|| shared.shm.clone()),
        }))
    }

    async fn session(
        &self,
        request: Request<Streaming<ClientMessage>>,
    ) -> Result<Response<Self::SessionStream>, Status> {
        let peer = peer(&request);
        self.authorize(&request, &peer)?;
        let Ok(permit) = self.session_permits.clone().try_acquire_owned() else {
            return Err(Status::resource_exhausted(
                "too many concurrent pool sessions",
            ));
        };
        let mut inbound = request.into_inner();
        let first = inbound
            .message()
            .await?
            .ok_or_else(|| Status::invalid_argument("the stream ended before `open`"))?;
        let Some(v2::client_message::M::Open(open)) = first.m else {
            return Err(Status::invalid_argument("the first message must be `open`"));
        };
        self.forward(
            permit,
            inbound,
            |tx, reply| Event::Open {
                peer,
                open: Box::new(open),
                tx,
                reply,
            },
            |sid, message| Event::Message {
                sid,
                message: Box::new(message),
            },
            |sid| Event::Closed { sid },
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::Arena;
    use crate::pool::core::{Core, PoolConfig};

    #[test]
    fn pool_service_session_permits_cap_at_max_sessions() {
        let (_core, handle, _rx) = Core::new(
            PoolConfig::default(),
            v2::SharedMemory::default(),
            Arena::new(4096).unwrap(),
            None,
        );
        let svc = PoolService::new(handle);
        let mut held = Vec::new();
        for _ in 0..MAX_SESSIONS {
            held.push(svc.session_permits.clone().try_acquire_owned().unwrap());
        }
        assert!(svc.session_permits.clone().try_acquire_owned().is_err());
        drop(held.pop());
        assert!(svc.session_permits.clone().try_acquire_owned().is_ok());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn pool_service_authorizes_network_rpcs_and_exempts_unix_peers() {
        let (_core, handle, _rx) = Core::new(
            PoolConfig::default(),
            v2::SharedMemory::default(),
            Arena::new(4096).unwrap(),
            None,
        );
        let secret = "shared-pool-secret-token";
        let svc = PoolService::with_auth(handle, Some(flare_selene::pool::hash_auth_token(secret)));

        // Unix peer succeeds without any authorization metadata.
        use tonic::transport::server::Connected;
        let (unix_a, _unix_b) = tokio::net::UnixStream::pair().unwrap();
        let mut unix_req = Request::new(HelloRequest { protocol: 2 });
        unix_req.extensions_mut().insert(UnixConnectInfo {
            uds: unix_a.connect_info(),
            pidfd: None,
        });
        assert!(svc.hello(unix_req).await.is_ok());

        // Network peer without metadata is rejected with Unauthenticated.
        let err = svc
            .hello(Request::new(HelloRequest { protocol: 2 }))
            .await
            .unwrap_err();
        assert_eq!(err.code(), tonic::Code::Unauthenticated);

        // Wrong token / wrong scheme / empty bearer are rejected.
        for bad in ["Bearer wrong", "Basic shared-pool-secret-token", "Bearer ", ""] {
            let mut req = Request::new(HelloRequest { protocol: 2 });
            req.metadata_mut()
                .insert("authorization", bad.parse().unwrap());
            let err = svc.hello(req).await.unwrap_err();
            assert_eq!(err.code(), tonic::Code::Unauthenticated, "{bad:?}");
        }

        // Valid bearer token (case-insensitive scheme) succeeds.
        for good in [
            format!("Bearer {secret}"),
            format!("bearer {secret}"),
            format!("BEARER {secret}"),
        ] {
            let mut req = Request::new(HelloRequest { protocol: 2 });
            req.metadata_mut()
                .insert("authorization", good.parse().unwrap());
            assert!(svc.hello(req).await.is_ok(), "{good:?}");
        }

        // Authorization runs before permit acquisition in both Session and Rank handlers:
        // with every session permit already held, unauthenticated calls must still return
        // Unauthenticated, whereas authenticated calls pass auth and hit ResourceExhausted.
        let _held: Vec<_> = (0..MAX_SESSIONS)
            .map(|_| svc.session_permits.clone().try_acquire_owned().unwrap())
            .collect();
        assert_eq!(svc.session_permits.available_permits(), 0);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_svc = svc.clone();
        let server = tokio::spawn(async move {
            let _ = tonic::transport::Server::builder()
                .add_service(v2::pool_server::PoolServer::new(server_svc))
                .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener))
                .await;
        });

        let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
            .unwrap()
            .connect()
            .await
            .unwrap();
        let mut client = v2::pool_client::PoolClient::new(channel);
        let deadline = std::time::Duration::from_secs(5);

        // Unauthenticated Session and Rank return Unauthenticated even with 0 permits left.
        let (_tx, rx) = mpsc::channel::<ClientMessage>(1);
        let err = tokio::time::timeout(deadline, client.session(ReceiverStream::new(rx)))
            .await
            .unwrap()
            .unwrap_err();
        assert_eq!(err.code(), tonic::Code::Unauthenticated, "{err}");

        let (_rtx, rrx) = mpsc::channel::<v2::RankClientMessage>(1);
        let err = tokio::time::timeout(deadline, client.rank(ReceiverStream::new(rrx)))
            .await
            .unwrap()
            .unwrap_err();
        assert_eq!(err.code(), tonic::Code::Unauthenticated, "{err}");

        // Authenticated Session and Rank pass auth and hit ResourceExhausted.
        let (_tx, rx) = mpsc::channel::<ClientMessage>(1);
        let mut req = Request::new(ReceiverStream::new(rx));
        req.metadata_mut()
            .insert("authorization", format!("Bearer {secret}").parse().unwrap());
        let err = tokio::time::timeout(deadline, client.session(req))
            .await
            .unwrap()
            .unwrap_err();
        assert_eq!(err.code(), tonic::Code::ResourceExhausted, "{err}");

        let (_rtx, rrx) = mpsc::channel::<v2::RankClientMessage>(1);
        let mut req = Request::new(ReceiverStream::new(rrx));
        req.metadata_mut()
            .insert("authorization", format!("Bearer {secret}").parse().unwrap());
        let err = tokio::time::timeout(deadline, client.rank(req))
            .await
            .unwrap()
            .unwrap_err();
        assert_eq!(err.code(), tonic::Code::ResourceExhausted, "{err}");

        server.abort();
    }

    #[tokio::test]
    async fn permit_stream_drop_releases_permit_when_outbound_closes() {
        let (_core, handle, _rx) = Core::new(
            PoolConfig::default(),
            v2::SharedMemory::default(),
            Arena::new(4096).unwrap(),
            None,
        );
        let svc = PoolService::new(handle);
        let permit = svc.session_permits.clone().try_acquire_owned().unwrap();
        let (tx, rx) = mpsc::channel::<ServerMessage>(1);
        let (done_tx, mut done_rx) = oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            let _permit = permit;
            let _ = (&mut done_rx).await;
        });
        let mut stream = Box::pin(
            PermitStream {
                inner: ReceiverStream::new(rx),
                done: Some(done_tx),
            }
            .map(Ok::<_, Status>),
        );
        drop(tx);
        assert!(stream.next().await.is_none());
        task.await.unwrap();
        assert_eq!(svc.session_permits.available_permits(), MAX_SESSIONS);
    }
}

fn peer<T>(request: &Request<T>) -> OpenPeer {
    let info = request.extensions().get::<UnixConnectInfo>();
    let credentials = info.and_then(|info| info.uds.peer_cred);
    match credentials {
        Some(c) => OpenPeer {
            unix: true,
            pid: c.pid().unwrap_or(0) as u32,
            uid: c.uid(),
            gid: c.gid(),
            pidfd: info.and_then(|info| info.pidfd.clone()),
        },
        None => OpenPeer {
            unix: false,
            pid: 0,
            uid: 0,
            gid: 0,
            pidfd: None,
        },
    }
}
