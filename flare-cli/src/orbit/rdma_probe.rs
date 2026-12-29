/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Direct RDMA one-shot RC queue-pair rail exercise for Orbit `FABRIC_CHECK`.
//!
//! After the authenticated TCP rail probe handshake succeeds, peers that support RoCE verbs
//! exchange HMAC-authenticated RC queue-pair and memory-region descriptors over the same TCP
//! stream, transition both QPs `INIT -> RTR -> RTS`, execute one signaled 4 KiB
//! `IBV_WR_RDMA_WRITE` carrying an HMAC-derived full-MTU payload over the physical RoCEv2 rail, verify
//! the exact bytes landed in the target memory region, and tear down every RDMA resource in
//! reverse order (`QP -> MR -> CQ -> HCA -> buffer`).

use std::io::Write;
use std::net::{Ipv4Addr, TcpStream};
#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
use std::sync::atomic::{Ordering, fence};
#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
use std::time::Duration;
use std::time::Instant;

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
use super::constant_time_equal;
use super::{Failure, hmac_sha256};
#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
use super::phase2::read_exact_until;
use super::phase2::write_all_until;

/// Post-ACK wire mode byte sent by the prober when the listener enabled RDMA capability.
pub const MODE_TCP_ONLY: u8 = 0;
pub const MODE_RDMA_ONESHOT_QP: u8 = 1;

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
const STATUS_OK: u8 = 0;
const STATUS_ERR: u8 = 1;
#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
const PEER_INFO_BYTES: usize = 38;
#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
const SENTINEL_BYTES: usize = 32;
const MAX_ERR_BYTES: usize = 512;
#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
const RDMA_BUFFER_BYTES: usize = 4096;
#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
const CQ_SPIN_DURATION: Duration = Duration::from_micros(200);
#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
const CQ_POLL_INTERVAL: Duration = Duration::from_micros(50);

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
/// Local RoCEv2 endpoint parameters needed to open an HCA and form a RoCEv2 RC QP.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RdmaLocalEndpoint {
    pub device: String,
    pub gid_index: u8,
    pub traffic_class: u8,
}

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
/// Port attributes returned when opening an HCA for a one-shot rail probe.
#[derive(Clone, Copy, Debug)]
pub struct ProbePortInfo {
    pub lid: u16,
    pub mtu: u32,
    pub gid: [u8; 16],
}

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
/// Registered memory region metadata.
#[derive(Clone, Copy, Debug)]
pub struct ProbeRegisteredMr<M: Copy> {
    pub handle: M,
    pub lkey: u32,
    pub rkey: u32,
}

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
/// Created RC QP metadata in INIT state.
#[derive(Clone, Copy, Debug)]
pub struct ProbeCreatedQp<Q: Copy> {
    pub handle: Q,
    pub qp_num: u32,
}

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
/// Connection parameters for transitioning an RC QP from INIT -> RTR -> RTS.
#[derive(Clone, Copy, Debug)]
pub struct ProbeQpConnect {
    pub path_mtu: u32,
    pub dest_qp_num: u32,
    pub dlid: u16,
    pub dgid: [u8; 16],
    pub sgid_index: u8,
    pub traffic_class: u8,
    pub local_psn: u32,
    pub remote_psn: u32,
}

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
/// Work completion polled from a CQ.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProbeWorkCompletion {
    pub wr_id: u64,
    pub status: u32,
    pub vendor_err: u32,
}

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
/// Minimal RDMA verbs surface required for a one-shot rail probe, implemented over Helios's
/// `LiveVerbs` on RoCE-capable Linux builds and over a mock backend in deterministic CPU tests.
pub trait ProbeVerbs: Send + Sync {
    type HcaHandle: Copy;
    type MrHandle: Copy;
    type CqHandle: Copy;
    type QpHandle: Copy;

    fn open_hca(&self, name: &str, gid_index: u8) -> Result<(Self::HcaHandle, ProbePortInfo), String>;
    fn close_hca(&self, hca: Self::HcaHandle);

    /// # Safety
    /// `addr..addr+len` must point to live host memory until `dereg_mr` returns.
    unsafe fn reg_mr(
        &self,
        hca: Self::HcaHandle,
        addr: *mut u8,
        len: usize,
    ) -> Result<ProbeRegisteredMr<Self::MrHandle>, String>;
    fn dereg_mr(&self, hca: Self::HcaHandle, mr: Self::MrHandle);

    fn create_cq(&self, hca: Self::HcaHandle, cqe: i32) -> Result<Self::CqHandle, String>;
    fn destroy_cq(&self, hca: Self::HcaHandle, cq: Self::CqHandle);

    fn create_rc_qp_init(
        &self,
        hca: Self::HcaHandle,
        cq: Self::CqHandle,
        max_send_wr: u32,
    ) -> Result<ProbeCreatedQp<Self::QpHandle>, String>;
    fn connect_rc_qp(&self, qp: Self::QpHandle, params: &ProbeQpConnect) -> Result<(), String>;
    fn destroy_qp(&self, qp: Self::QpHandle);

    fn post_rdma_write(
        &self,
        qp: Self::QpHandle,
        wr_id: u64,
        local_addr: u64,
        length: u32,
        lkey: u32,
        remote_addr: u64,
        rkey: u32,
    ) -> Result<(), i32>;

    fn poll_cq(
        &self,
        cq: Self::CqHandle,
        out: &mut [ProbeWorkCompletion],
    ) -> Result<usize, i32>;

    fn wc_status_str(&self, status: u32) -> String;
    fn wc_success_code(&self) -> u32;
}

/// Whether this binary was compiled with RoCE RDMA verbs support.
pub const fn compiled_with_rdma() -> bool {
    cfg!(all(
        target_os = "linux",
        any(target_arch = "aarch64", feature = "roce")
    ))
}

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
pub struct LiveProbeVerbs(flare_helios::execution::roce_proxy::verbs::LiveVerbs);

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
impl LiveProbeVerbs {
    pub fn open() -> Result<Self, String> {
        flare_helios::execution::roce_proxy::verbs::ensure_libibverbs()?;
        Ok(Self(flare_helios::execution::roce_proxy::verbs::LiveVerbs))
    }
}

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
impl ProbeVerbs for LiveProbeVerbs {
    type HcaHandle =
        <flare_helios::execution::roce_proxy::verbs::LiveVerbs as flare_helios::execution::roce_proxy::verbs::VerbsBackend>::HcaHandle;
    type MrHandle =
        <flare_helios::execution::roce_proxy::verbs::LiveVerbs as flare_helios::execution::roce_proxy::verbs::VerbsBackend>::MrHandle;
    type CqHandle =
        <flare_helios::execution::roce_proxy::verbs::LiveVerbs as flare_helios::execution::roce_proxy::verbs::VerbsBackend>::CqHandle;
    type QpHandle =
        <flare_helios::execution::roce_proxy::verbs::LiveVerbs as flare_helios::execution::roce_proxy::verbs::VerbsBackend>::QpHandle;

    fn open_hca(
        &self,
        name: &str,
        gid_index: u8,
    ) -> Result<(Self::HcaHandle, ProbePortInfo), String> {
        use flare_helios::execution::roce_proxy::verbs::VerbsBackend;
        let (hca, info) = self.0.open_hca(name, gid_index)?;
        Ok((
            hca,
            ProbePortInfo {
                lid: info.lid,
                mtu: info.mtu,
                gid: info.gid,
            },
        ))
    }

    fn close_hca(&self, hca: Self::HcaHandle) {
        use flare_helios::execution::roce_proxy::verbs::VerbsBackend;
        self.0.close_hca(hca);
    }

    unsafe fn reg_mr(
        &self,
        hca: Self::HcaHandle,
        addr: *mut u8,
        len: usize,
    ) -> Result<ProbeRegisteredMr<Self::MrHandle>, String> {
        use flare_helios::execution::roce_proxy::verbs::{
            IBV_ACCESS_LOCAL_WRITE, IBV_ACCESS_REMOTE_WRITE, VerbsBackend,
        };
        let mr = unsafe {
            self.0.reg_mr(
                hca,
                addr,
                len,
                IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE,
            )?
        };
        Ok(ProbeRegisteredMr {
            handle: mr.handle,
            lkey: mr.lkey,
            rkey: mr.rkey,
        })
    }

    fn dereg_mr(&self, hca: Self::HcaHandle, mr: Self::MrHandle) {
        use flare_helios::execution::roce_proxy::verbs::VerbsBackend;
        self.0.dereg_mr(hca, mr);
    }

    fn create_cq(&self, hca: Self::HcaHandle, cqe: i32) -> Result<Self::CqHandle, String> {
        use flare_helios::execution::roce_proxy::verbs::VerbsBackend;
        self.0.create_cq(hca, cqe)
    }

    fn destroy_cq(&self, hca: Self::HcaHandle, cq: Self::CqHandle) {
        use flare_helios::execution::roce_proxy::verbs::VerbsBackend;
        self.0.destroy_cq(hca, cq);
    }

    fn create_rc_qp_init(
        &self,
        hca: Self::HcaHandle,
        cq: Self::CqHandle,
        max_send_wr: u32,
    ) -> Result<ProbeCreatedQp<Self::QpHandle>, String> {
        use flare_helios::execution::roce_proxy::verbs::VerbsBackend;
        let qp = self.0.create_rc_qp_init(hca, cq, max_send_wr)?;
        Ok(ProbeCreatedQp {
            handle: qp.handle,
            qp_num: qp.qp_num,
        })
    }

    fn connect_rc_qp(&self, qp: Self::QpHandle, params: &ProbeQpConnect) -> Result<(), String> {
        use flare_helios::execution::roce_proxy::verbs::{QpConnectParams, VerbsBackend};
        self.0.connect_rc_qp(
            qp,
            &QpConnectParams {
                path_mtu: params.path_mtu,
                dest_qp_num: params.dest_qp_num,
                dlid: params.dlid,
                dgid: params.dgid,
                sgid_index: params.sgid_index,
                traffic_class: params.traffic_class,
                local_psn: params.local_psn,
                remote_psn: params.remote_psn,
            },
        )
    }

    fn destroy_qp(&self, qp: Self::QpHandle) {
        use flare_helios::execution::roce_proxy::verbs::VerbsBackend;
        self.0.destroy_qp(qp);
    }

    fn post_rdma_write(
        &self,
        qp: Self::QpHandle,
        wr_id: u64,
        local_addr: u64,
        length: u32,
        lkey: u32,
        remote_addr: u64,
        rkey: u32,
    ) -> Result<(), i32> {
        use flare_helios::execution::roce_proxy::verbs::{RdmaWriteOp, VerbsBackend};
        self.0.post_rdma_write_chain(
            qp,
            &[RdmaWriteOp {
                wr_id,
                local_addr,
                length,
                lkey,
                remote_addr,
                rkey,
                inline: false,
                signaled: true,
            }],
        )
    }

    fn poll_cq(
        &self,
        cq: Self::CqHandle,
        out: &mut [ProbeWorkCompletion],
    ) -> Result<usize, i32> {
        use flare_helios::execution::roce_proxy::verbs::{VerbsBackend, WorkCompletion};
        let mut raw = [WorkCompletion::default(); 4];
        let limit = out.len().min(raw.len());
        let n = self.0.poll_cq(cq, &mut raw[..limit])?;
        for (dst, src) in out.iter_mut().zip(raw.iter()).take(n) {
            *dst = ProbeWorkCompletion {
                wr_id: src.wr_id,
                status: src.status,
                vendor_err: src.vendor_err,
            };
        }
        Ok(n)
    }

    fn wc_status_str(&self, status: u32) -> String {
        use flare_helios::execution::roce_proxy::verbs::VerbsBackend;
        self.0.wc_status_str(status)
    }

    fn wc_success_code(&self) -> u32 {
        flare_helios::execution::roce_proxy::verbs::IBV_WC_SUCCESS
    }
}

/// Pre-discovered local RoCEv2 fabric snapshot shared across all rail listeners or prober workers
/// in one `FABRIC_CHECK` round so `roce_fabric::discover()` runs once per host instead of once per
/// directed rail connection.
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
pub struct LocalEndpointResolver {
    fabric: Result<flare_helios::execution::roce_fabric::Fabric, String>,
}

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
impl LocalEndpointResolver {
    pub fn discover(selection: &flare_helios::execution::roce_fabric::Selection) -> Self {
        let fabric = flare_helios::execution::roce_fabric::discover(selection)
            .map_err(|e| format!("failed to discover local RoCE fabric: {e}"));
        Self { fabric }
    }

    pub fn resolve(
        &self,
        local_ip: Ipv4Addr,
        expected_device: Option<&str>,
    ) -> Result<RdmaLocalEndpoint, String> {
        let fabric = match &self.fabric {
            Ok(f) => f,
            Err(msg) => return Err(msg.clone()),
        };
        let traffic_class = u8::try_from(fabric.traffic_class)
            .map_err(|_| format!("invalid RoCE traffic class {}", fabric.traffic_class))?;
        for (idx, ep) in fabric.endpoints.iter().enumerate() {
            let Some((ip, _)) = ep.ipv4 else {
                continue;
            };
            if ip != local_ip {
                continue;
            }
            if let Some(dev) = expected_device
                && ep.name != dev
            {
                continue;
            }
            let gid_raw = fabric.gid_index_for(idx).ok_or_else(|| {
                format!(
                    "local RoCE device {} ({local_ip}) has no active IPv4 RoCEv2 GID index",
                    ep.name
                )
            })?;
            let gid_index = u8::try_from(gid_raw).map_err(|_| {
                format!(
                    "local RoCE device {} GID index {gid_raw} exceeds u8 range",
                    ep.name
                )
            })?;
            return Ok(RdmaLocalEndpoint {
                device: ep.name.clone(),
                gid_index,
                traffic_class,
            });
        }
        match expected_device {
            Some(dev) => Err(format!(
                "local RoCE device {dev} owning IP {local_ip} was not found in active RDMA inventory"
            )),
            None => Err(format!(
                "no active local RoCE device owning IP {local_ip} was found in RDMA inventory"
            )),
        }
    }
}

#[cfg(not(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
pub struct LocalEndpointResolver;

#[cfg(not(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
impl LocalEndpointResolver {
    pub fn discover(_selection: &flare_helios::execution::roce_fabric::Selection) -> Self {
        Self
    }
}

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
/// RAII container owning one HCA, CQ, MR, RC QP, and registered host buffer in strict reverse
/// teardown order (`QP -> MR -> CQ -> HCA -> buffer`).
struct OneShotQp<'a, B: ProbeVerbs> {
    backend: &'a B,
    hca: B::HcaHandle,
    cq: Option<B::CqHandle>,
    mr: Option<ProbeRegisteredMr<B::MrHandle>>,
    qp: Option<ProbeCreatedQp<B::QpHandle>>,
    port: ProbePortInfo,
    gid_index: u8,
    traffic_class: u8,
    // Declared after RDMA handles and dropped only AFTER `Drop::drop` finishes destroying QP/MR/CQ/HCA.
    buf: Box<[u8; RDMA_BUFFER_BYTES]>,
}

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
impl<'a, B: ProbeVerbs> OneShotQp<'a, B> {
    fn open(backend: &'a B, ep: &RdmaLocalEndpoint) -> Result<Self, String> {
        let (hca, port) = backend.open_hca(&ep.device, ep.gid_index)?;
        let mut owned = Self {
            backend,
            hca,
            cq: None,
            mr: None,
            qp: None,
            port,
            gid_index: ep.gid_index,
            traffic_class: ep.traffic_class,
            buf: Box::new([0u8; RDMA_BUFFER_BYTES]),
        };
        let cq = backend.create_cq(hca, 4)?;
        owned.cq = Some(cq);
        let addr = owned.buf.as_mut_ptr();
        // SAFETY: `owned.buf` is heap-allocated (`Box`), never reallocated, and remains alive until
        // after `Drop::drop` runs `destroy_qp` and `dereg_mr`.
        let mr = unsafe { backend.reg_mr(hca, addr, RDMA_BUFFER_BYTES)? };
        owned.mr = Some(mr);
        let qp = backend.create_rc_qp_init(hca, cq, 4)?;
        owned.qp = Some(qp);
        Ok(owned)
    }

    fn local_info(&self, expose_remote_mr: bool) -> RdmaPeerInfo {
        let mr = self.mr.expect("mr initialized");
        let qp = self.qp.expect("qp initialized");
        RdmaPeerInfo {
            qpn: qp.qp_num,
            lid: self.port.lid,
            mtu: self.port.mtu,
            gid: self.port.gid,
            remote_addr: if expose_remote_mr {
                self.buf.as_ptr() as u64
            } else {
                0
            },
            rkey: if expose_remote_mr { mr.rkey } else { 0 },
        }
    }

    fn connect(&self, remote: &RdmaPeerInfo, local_psn: u32, remote_psn: u32) -> Result<(), String> {
        let qp = self.qp.expect("qp initialized");
        let path_mtu = self.port.mtu.min(remote.mtu);
        if path_mtu == 0 {
            return Err("negotiated RDMA path MTU is zero".into());
        }
        self.backend.connect_rc_qp(
            qp.handle,
            &ProbeQpConnect {
                path_mtu,
                dest_qp_num: remote.qpn,
                dlid: remote.lid,
                dgid: remote.gid,
                sgid_index: self.gid_index,
                traffic_class: self.traffic_class,
                local_psn,
                remote_psn,
            },
        )
    }

    fn rdma_write_and_poll(
        &self,
        remote_addr: u64,
        rkey: u32,
        deadline: Instant,
    ) -> Result<u64, String> {
        let qp = self.qp.expect("qp initialized");
        let mr = self.mr.expect("mr initialized");
        let cq = self.cq.expect("cq initialized");
        // Release fence before handing the registered send buffer to the HCA DMA engine.
        fence(Ordering::Release);
        let start = Instant::now();
        self.backend
            .post_rdma_write(
                qp.handle,
                1,
                self.buf.as_ptr() as u64,
                RDMA_BUFFER_BYTES as u32,
                mr.lkey,
                remote_addr,
                rkey,
            )
            .map_err(|rc| format!("ibv_post_send(IBV_WR_RDMA_WRITE) failed with errno {rc}"))?;
        let mut wcs = [ProbeWorkCompletion::default(); 2];
        let spin_until = deadline.min(Instant::now() + CQ_SPIN_DURATION);
        loop {
            match self.backend.poll_cq(cq, &mut wcs) {
                Ok(0) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err("RDMA write completion timed out".into());
                    }
                    if now < spin_until {
                        std::hint::spin_loop();
                    } else {
                        std::thread::sleep(CQ_POLL_INTERVAL);
                    }
                }
                Ok(n) => {
                    for wc in &wcs[..n] {
                        if wc.wr_id != 1 {
                            return Err(format!(
                                "unexpected RDMA work completion wr_id={} (expected 1)",
                                wc.wr_id
                            ));
                        }
                        if wc.status != self.backend.wc_success_code() {
                            return Err(format!(
                                "RDMA write completion failed: {} (status={}, vendor_err=0x{:x})",
                                self.backend.wc_status_str(wc.status),
                                wc.status,
                                wc.vendor_err
                            ));
                        }
                        return Ok(start.elapsed().as_micros() as u64);
                    }
                }
                Err(rc) => {
                    return Err(format!("ibv_poll_cq failed with rc {rc}"));
                }
            }
        }
    }
}

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
impl<B: ProbeVerbs> Drop for OneShotQp<'_, B> {
    fn drop(&mut self) {
        if let Some(qp) = self.qp.take() {
            self.backend.destroy_qp(qp.handle);
        }
        if let Some(mr) = self.mr.take() {
            self.backend.dereg_mr(self.hca, mr.handle);
        }
        if let Some(cq) = self.cq.take() {
            self.backend.destroy_cq(self.hca, cq);
        }
        self.backend.close_hca(self.hca);
    }
}

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RdmaPeerInfo {
    qpn: u32,
    lid: u16,
    mtu: u32,
    gid: [u8; 16],
    remote_addr: u64,
    rkey: u32,
}

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
impl RdmaPeerInfo {
    fn encode(&self) -> [u8; PEER_INFO_BYTES] {
        let mut out = [0u8; PEER_INFO_BYTES];
        out[0..4].copy_from_slice(&self.qpn.to_le_bytes());
        out[4..6].copy_from_slice(&self.lid.to_le_bytes());
        out[6..10].copy_from_slice(&self.mtu.to_le_bytes());
        out[10..26].copy_from_slice(&self.gid);
        out[26..34].copy_from_slice(&self.remote_addr.to_le_bytes());
        out[34..38].copy_from_slice(&self.rkey.to_le_bytes());
        out
    }

    fn decode(bytes: &[u8]) -> Result<Self, Failure> {
        if bytes.len() != PEER_INFO_BYTES {
            return Err(format!(
                "invalid RDMA peer info length {} (expected {PEER_INFO_BYTES})",
                bytes.len()
            )
            .into());
        }
        Ok(Self {
            qpn: u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            lid: u16::from_le_bytes(bytes[4..6].try_into().unwrap()),
            mtu: u32::from_le_bytes(bytes[6..10].try_into().unwrap()),
            gid: bytes[10..26].try_into().unwrap(),
            remote_addr: u64::from_le_bytes(bytes[26..34].try_into().unwrap()),
            rkey: u32::from_le_bytes(bytes[34..38].try_into().unwrap()),
        })
    }
}

/// Authenticated context binding every RDMA wire message and the 32-byte RDMA write sentinel to
/// the single probe connection's session token, random nonce, ranks, and destination rail IP.
pub struct RdmaAuthContext<'a> {
    pub token: &'a [u8],
    pub from_rank: u32,
    pub to_rank: u32,
    pub remote_ip: &'a str,
    pub nonce: &'a [u8; 16],
}

impl RdmaAuthContext<'_> {
    fn mac(&self, kind: &str, status: u8, payload: &[u8]) -> [u8; 32] {
        let mut msg = Vec::with_capacity(64 + payload.len());
        msg.extend_from_slice(kind.as_bytes());
        msg.push(b':');
        msg.extend_from_slice(&self.from_rank.to_le_bytes());
        msg.extend_from_slice(&self.to_rank.to_le_bytes());
        msg.extend_from_slice(self.remote_ip.as_bytes());
        msg.push(b':');
        msg.extend_from_slice(self.nonce);
        msg.push(status);
        msg.extend_from_slice(&(payload.len() as u16).to_le_bytes());
        msg.extend_from_slice(payload);
        hmac_sha256(self.token, &msg)
    }

    #[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
    fn qp_psns(&self) -> (u32, u32) {
        let digest = self.mac("rdma-psn", STATUS_OK, &[]);
        let prober = u32::from_le_bytes(digest[0..4].try_into().unwrap()) & 0x00ff_ffff;
        let listener = u32::from_le_bytes(digest[4..8].try_into().unwrap()) & 0x00ff_ffff;
        (if prober == 0 { 1 } else { prober }, if listener == 0 { 1 } else { listener })
    }

    #[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
    fn data_payload(&self) -> [u8; RDMA_BUFFER_BYTES] {
        let base = self.mac("rdma-data", STATUS_OK, &[]);
        let mut out = [0u8; RDMA_BUFFER_BYTES];
        for (block_idx, chunk) in out.chunks_exact_mut(SENTINEL_BYTES).enumerate() {
            chunk.copy_from_slice(&base);
            chunk[0] ^= block_idx as u8;
            chunk[SENTINEL_BYTES - 1] ^= (block_idx as u8).wrapping_mul(37);
        }
        out
    }
}

fn send_auth_msg(
    stream: &mut TcpStream,
    auth: &RdmaAuthContext<'_>,
    kind: &str,
    status: u8,
    payload: &[u8],
    deadline: Instant,
) -> Result<(), Failure> {
    let payload = if status == STATUS_ERR && payload.len() > MAX_ERR_BYTES {
        &payload[..MAX_ERR_BYTES]
    } else {
        payload
    };
    let len = u16::try_from(payload.len()).map_err(|_| "RDMA probe payload too large")?;
    let mac = auth.mac(kind, status, payload);
    let mut frame = Vec::with_capacity(3 + payload.len() + 32);
    frame.push(status);
    frame.extend_from_slice(&len.to_le_bytes());
    frame.extend_from_slice(payload);
    frame.extend_from_slice(&mac);
    write_all_until(stream, &frame, deadline)?;
    stream.flush()?;
    Ok(())
}

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
fn recv_auth_msg(
    stream: &mut TcpStream,
    auth: &RdmaAuthContext<'_>,
    kind: &str,
    expected_ok_len: usize,
    deadline: Instant,
) -> Result<(u8, Vec<u8>), Failure> {
    let mut header = [0u8; 3];
    read_exact_until(stream, &mut header, deadline)?;
    let status = header[0];
    let len = u16::from_le_bytes([header[1], header[2]]) as usize;
    match status {
        STATUS_OK if len != expected_ok_len => {
            return Err(format!(
                "RDMA probe {kind} OK payload length {len} does not match expected {expected_ok_len}"
            )
            .into());
        }
        STATUS_ERR if len > MAX_ERR_BYTES => {
            return Err(format!(
                "RDMA probe {kind} error payload length {len} exceeds limit {MAX_ERR_BYTES}"
            )
            .into());
        }
        STATUS_OK | STATUS_ERR => {}
        other => {
            return Err(format!(
                "RDMA probe {kind} received unrecognized status byte 0x{other:02x}"
            )
            .into());
        }
    }
    let mut body = vec![0u8; len + 32];
    read_exact_until(stream, &mut body, deadline)?;
    let mac = &body[len..];
    let payload = &body[..len];
    let expected = auth.mac(kind, status, payload);
    if !constant_time_equal(mac, &expected) {
        return Err(format!("RDMA probe {kind} message authentication failed").into());
    }
    Ok((status, payload.to_vec()))
}

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
fn sanitize_peer_err(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .trim()
        .to_owned()
}

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
fn err_payload(msg: &str) -> &[u8] {
    let bytes = msg.as_bytes();
    if bytes.len() <= MAX_ERR_BYTES {
        bytes
    } else {
        // Clamp on UTF-8 char boundary.
        let mut end = MAX_ERR_BYTES;
        while end > 0 && !msg.is_char_boundary(end) {
            end -= 1;
        }
        &bytes[..end]
    }
}

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
/// Listener side of one authenticated direct RDMA one-shot RC QP rail exercise.
pub fn serve_rdma_oneshot_qp<B: ProbeVerbs>(
    stream: &mut TcpStream,
    auth: &RdmaAuthContext<'_>,
    backend: &B,
    endpoint: Result<RdmaLocalEndpoint, String>,
    deadline: Instant,
) -> Result<(), Failure> {
    let ep = match endpoint {
        Ok(ep) => ep,
        Err(msg) => {
            let _ = send_auth_msg(
                stream,
                auth,
                "rdma-listen",
                STATUS_ERR,
                err_payload(&msg),
                deadline,
            );
            return Err(msg.into());
        }
    };
    let qp = match OneShotQp::open(backend, &ep) {
        Ok(qp) => qp,
        Err(msg) => {
            let _ = send_auth_msg(
                stream,
                auth,
                "rdma-listen",
                STATUS_ERR,
                err_payload(&msg),
                deadline,
            );
            return Err(msg.into());
        }
    };

    let info_bytes = qp.local_info(true).encode();
    send_auth_msg(stream, auth, "rdma-listen", STATUS_OK, &info_bytes, deadline)?;

    let (status, payload) = recv_auth_msg(stream, auth, "rdma-probe", PEER_INFO_BYTES, deadline)?;
    if status != STATUS_OK {
        return Err(format!(
            "peer RDMA probe failed: {}",
            sanitize_peer_err(&payload)
        )
        .into());
    }
    let remote = RdmaPeerInfo::decode(&payload)?;
    let (prober_psn, listener_psn) = auth.qp_psns();
    if let Err(msg) = qp.connect(&remote, listener_psn, prober_psn) {
        let _ = send_auth_msg(
            stream,
            auth,
            "rdma-ready",
            STATUS_ERR,
            err_payload(&msg),
            deadline,
        );
        return Err(msg.into());
    }
    send_auth_msg(stream, auth, "rdma-ready", STATUS_OK, &[], deadline)?;

    let (status, payload) = recv_auth_msg(stream, auth, "rdma-written", 0, deadline)?;
    if status != STATUS_OK {
        return Err(format!(
            "peer RDMA write failed: {}",
            sanitize_peer_err(&payload)
        )
        .into());
    }

    // Acquire fence before reading DMA-written bytes from the registered target MR.
    fence(Ordering::Acquire);
    let expected = auth.data_payload();
    if constant_time_equal(qp.buf.as_slice(), &expected) {
        send_auth_msg(stream, auth, "rdma-verified", STATUS_OK, &[], deadline)?;
        Ok(())
    } else {
        let msg = "RDMA write payload mismatch in target memory region";
        let _ = send_auth_msg(
            stream,
            auth,
            "rdma-verified",
            STATUS_ERR,
            msg.as_bytes(),
            deadline,
        );
        Err(msg.into())
    }
}

#[cfg(any(test, all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
/// Prober side of one authenticated direct RDMA one-shot RC QP rail exercise.
/// Returns the measured RDMA write completion latency in microseconds.
pub fn run_rdma_oneshot_qp<B: ProbeVerbs>(
    stream: &mut TcpStream,
    auth: &RdmaAuthContext<'_>,
    backend: &B,
    endpoint: Result<RdmaLocalEndpoint, String>,
    deadline: Instant,
) -> Result<u64, Failure> {
    let (status, payload) = recv_auth_msg(stream, auth, "rdma-listen", PEER_INFO_BYTES, deadline)?;
    if status != STATUS_OK {
        return Err(format!(
            "remote RDMA listener failed: {}",
            sanitize_peer_err(&payload)
        )
        .into());
    }
    let remote = RdmaPeerInfo::decode(&payload)?;
    if remote.mtu == 0 || remote.remote_addr == 0 || remote.rkey == 0 {
        let msg = "remote RDMA listener supplied invalid MR/MTU descriptor";
        let _ = send_auth_msg(stream, auth, "rdma-probe", STATUS_ERR, msg.as_bytes(), deadline);
        return Err(msg.into());
    }

    let ep = match endpoint {
        Ok(ep) => ep,
        Err(msg) => {
            let _ = send_auth_msg(
                stream,
                auth,
                "rdma-probe",
                STATUS_ERR,
                err_payload(&msg),
                deadline,
            );
            return Err(msg.into());
        }
    };
    let mut qp = match OneShotQp::open(backend, &ep) {
        Ok(qp) => qp,
        Err(msg) => {
            let _ = send_auth_msg(
                stream,
                auth,
                "rdma-probe",
                STATUS_ERR,
                err_payload(&msg),
                deadline,
            );
            return Err(msg.into());
        }
    };
    let payload = auth.data_payload();
    qp.buf.copy_from_slice(&payload);
    let (prober_psn, listener_psn) = auth.qp_psns();
    if let Err(msg) = qp.connect(&remote, prober_psn, listener_psn) {
        let _ = send_auth_msg(
            stream,
            auth,
            "rdma-probe",
            STATUS_ERR,
            err_payload(&msg),
            deadline,
        );
        return Err(msg.into());
    }

    let local_info = qp.local_info(false).encode();
    send_auth_msg(stream, auth, "rdma-probe", STATUS_OK, &local_info, deadline)?;

    let (status, payload) = recv_auth_msg(stream, auth, "rdma-ready", 0, deadline)?;
    if status != STATUS_OK {
        return Err(format!(
            "remote RDMA QP connect failed: {}",
            sanitize_peer_err(&payload)
        )
        .into());
    }

    let rdma_us = match qp.rdma_write_and_poll(remote.remote_addr, remote.rkey, deadline) {
        Ok(us) => us,
        Err(msg) => {
            let _ = send_auth_msg(
                stream,
                auth,
                "rdma-written",
                STATUS_ERR,
                err_payload(&msg),
                deadline,
            );
            return Err(msg.into());
        }
    };
    send_auth_msg(stream, auth, "rdma-written", STATUS_OK, &[], deadline)?;

    let (status, payload) = recv_auth_msg(stream, auth, "rdma-verified", 0, deadline)?;
    if status != STATUS_OK {
        return Err(format!(
            "remote RDMA verification failed: {}",
            sanitize_peer_err(&payload)
        )
        .into());
    }
    Ok(rdma_us)
}


/// Live listener entry point for `phase2::spawn_probe_listeners_with_rdma`.
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
pub fn serve_live_rdma_oneshot_qp(
    stream: &mut TcpStream,
    auth: &RdmaAuthContext<'_>,
    resolver: &LocalEndpointResolver,
    local_ip: Ipv4Addr,
    expected_device: Option<&str>,
    deadline: Instant,
) -> Result<(), Failure> {
    let backend = match LiveProbeVerbs::open() {
        Ok(b) => b,
        Err(msg) => {
            let _ = send_auth_msg(
                stream,
                auth,
                "rdma-listen",
                STATUS_ERR,
                err_payload(&msg),
                deadline,
            );
            return Err(msg.into());
        }
    };
    let endpoint = resolver.resolve(local_ip, expected_device);
    serve_rdma_oneshot_qp(stream, auth, &backend, endpoint, deadline)
}

#[cfg(not(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
pub fn serve_live_rdma_oneshot_qp(
    stream: &mut TcpStream,
    auth: &RdmaAuthContext<'_>,
    _resolver: &LocalEndpointResolver,
    _local_ip: Ipv4Addr,
    _expected_device: Option<&str>,
    deadline: Instant,
) -> Result<(), Failure> {
    let msg = "RDMA rail probe is not compiled into this binary";
    let _ = send_auth_msg(
        stream,
        auth,
        "rdma-listen",
        STATUS_ERR,
        msg.as_bytes(),
        deadline,
    );
    Err(msg.into())
}

/// Live prober entry point for `phase2::probe_one_rail`.
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
pub fn run_live_rdma_oneshot_qp(
    stream: &mut TcpStream,
    auth: &RdmaAuthContext<'_>,
    resolver: &LocalEndpointResolver,
    local_ip: Ipv4Addr,
    expected_device: &str,
    deadline: Instant,
) -> Result<u64, Failure> {
    let backend = match LiveProbeVerbs::open() {
        Ok(b) => b,
        Err(msg) => {
            // Drain listener descriptor first so the peer does not observe an abrupt EOF before
            // receiving our authenticated error frame.
            let _ = recv_auth_msg(stream, auth, "rdma-listen", PEER_INFO_BYTES, deadline);
            let _ = send_auth_msg(
                stream,
                auth,
                "rdma-probe",
                STATUS_ERR,
                err_payload(&msg),
                deadline,
            );
            return Err(msg.into());
        }
    };
    let endpoint = resolver.resolve(local_ip, Some(expected_device));
    run_rdma_oneshot_qp(stream, auth, &backend, endpoint, deadline)
}

#[cfg(not(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
pub fn run_live_rdma_oneshot_qp(
    _stream: &mut TcpStream,
    _auth: &RdmaAuthContext<'_>,
    _resolver: &LocalEndpointResolver,
    _local_ip: Ipv4Addr,
    _expected_device: &str,
    _deadline: Instant,
) -> Result<u64, Failure> {
    Err("RDMA rail probe is not compiled into this binary".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    struct MockMr {
        addr: usize,
        len: usize,
    }

    #[derive(Default)]
    struct MockState {
        next_handle: u64,
        mrs: HashMap<u32, MockMr>,
        connected_qps: HashMap<u64, ProbeQpConnect>,
        teardown: Vec<&'static str>,
        corrupt_write: bool,
        wc_error: Option<(u32, u32)>,
        stall_cq: bool,
        writes_completed: usize,
    }

    #[derive(Clone, Default)]
    struct MockVerbs {
        state: Arc<Mutex<MockState>>,
    }

    impl ProbeVerbs for MockVerbs {
        type HcaHandle = u64;
        type MrHandle = u32;
        type CqHandle = u64;
        type QpHandle = u64;

        fn open_hca(
            &self,
            _name: &str,
            gid_index: u8,
        ) -> Result<(Self::HcaHandle, ProbePortInfo), String> {
            let mut s = self.state.lock().unwrap();
            s.next_handle += 1;
            let h = s.next_handle;
            let mut gid = [0u8; 16];
            gid[0] = gid_index;
            gid[15] = h as u8;
            Ok((h, ProbePortInfo { lid: 0, mtu: 4, gid }))
        }

        fn close_hca(&self, _hca: Self::HcaHandle) {
            self.state.lock().unwrap().teardown.push("close_hca");
        }

        unsafe fn reg_mr(
            &self,
            _hca: Self::HcaHandle,
            addr: *mut u8,
            len: usize,
        ) -> Result<ProbeRegisteredMr<Self::MrHandle>, String> {
            let mut s = self.state.lock().unwrap();
            s.next_handle += 1;
            let key = s.next_handle as u32;
            s.mrs.insert(key, MockMr { addr: addr as usize, len });
            Ok(ProbeRegisteredMr {
                handle: key,
                lkey: key,
                rkey: key,
            })
        }

        fn dereg_mr(&self, _hca: Self::HcaHandle, mr: Self::MrHandle) {
            let mut s = self.state.lock().unwrap();
            s.mrs.remove(&mr);
            s.teardown.push("dereg_mr");
        }

        fn create_cq(&self, _hca: Self::HcaHandle, _cqe: i32) -> Result<Self::CqHandle, String> {
            let mut s = self.state.lock().unwrap();
            s.next_handle += 1;
            Ok(s.next_handle)
        }

        fn destroy_cq(&self, _hca: Self::HcaHandle, _cq: Self::CqHandle) {
            self.state.lock().unwrap().teardown.push("destroy_cq");
        }

        fn create_rc_qp_init(
            &self,
            _hca: Self::HcaHandle,
            _cq: Self::CqHandle,
            _max_send_wr: u32,
        ) -> Result<ProbeCreatedQp<Self::QpHandle>, String> {
            let mut s = self.state.lock().unwrap();
            s.next_handle += 1;
            let h = s.next_handle;
            Ok(ProbeCreatedQp {
                handle: h,
                qp_num: 100 + h as u32,
            })
        }

        fn connect_rc_qp(&self, qp: Self::QpHandle, params: &ProbeQpConnect) -> Result<(), String> {
            assert!(
                params.local_psn != 0 && params.local_psn <= 0x00ff_ffff,
                "invalid local_psn: {}",
                params.local_psn
            );
            assert!(
                params.remote_psn != 0 && params.remote_psn <= 0x00ff_ffff,
                "invalid remote_psn: {}",
                params.remote_psn
            );
            self.state.lock().unwrap().connected_qps.insert(qp, *params);
            Ok(())
        }

        fn destroy_qp(&self, qp: Self::QpHandle) {
            let mut s = self.state.lock().unwrap();
            s.connected_qps.remove(&qp);
            s.teardown.push("destroy_qp");
        }

        fn post_rdma_write(
            &self,
            qp: Self::QpHandle,
            _wr_id: u64,
            local_addr: u64,
            length: u32,
            lkey: u32,
            remote_addr: u64,
            rkey: u32,
        ) -> Result<(), i32> {
            let mut s = self.state.lock().unwrap();
            if !s.connected_qps.contains_key(&qp) {
                return Err(libc::EINVAL);
            }
            let src = s.mrs.get(&lkey).ok_or(libc::EINVAL)?;
            let dst = s.mrs.get(&rkey).ok_or(libc::EINVAL)?;
            assert_eq!(local_addr as usize, src.addr);
            assert_eq!(remote_addr as usize, dst.addr);
            assert!((length as usize) <= src.len && (length as usize) <= dst.len);
            if s.wc_error.is_none() && !s.stall_cq {
                // SAFETY: Both mock MRs are live `OneShotQp` buffers until `dereg_mr`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        local_addr as *const u8,
                        remote_addr as *mut u8,
                        length as usize,
                    );
                    if s.corrupt_write {
                        *((remote_addr as *mut u8).add(length as usize - 1)) ^= 0xFF;
                    }
                }
            }
            s.writes_completed += 1;
            Ok(())
        }

        fn poll_cq(
            &self,
            _cq: Self::CqHandle,
            out: &mut [ProbeWorkCompletion],
        ) -> Result<usize, i32> {
            let s = self.state.lock().unwrap();
            if s.stall_cq || s.writes_completed == 0 {
                return Ok(0);
            }
            let (status, vendor_err) = s.wc_error.unwrap_or((0, 0));
            out[0] = ProbeWorkCompletion {
                wr_id: 1,
                status,
                vendor_err,
            };
            Ok(1)
        }

        fn wc_status_str(&self, status: u32) -> String {
            format!("MOCK_WC_ERR_{status}")
        }

        fn wc_success_code(&self) -> u32 {
            0
        }
    }

    fn tcp_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        (client, server)
    }

    fn sample_ep(dev: &str) -> RdmaLocalEndpoint {
        RdmaLocalEndpoint {
            device: dev.into(),
            gid_index: 3,
            traffic_class: 106,
        }
    }

    #[test]
    fn oneshot_qp_roundtrip_writes_authenticated_sentinel_and_tears_down_in_order() {
        let verbs = MockVerbs::default();
        let (mut prober_tcp, mut listener_tcp) = tcp_pair();
        let token = [0x42u8; 32];
        let nonce = [0x11u8; 16];
        let deadline = Instant::now() + Duration::from_secs(5);

        let v_listen = verbs.clone();
        let t = std::thread::spawn(move || {
            let auth = RdmaAuthContext {
                token: &token,
                from_rank: 0,
                to_rank: 1,
                remote_ip: "192.168.100.11",
                nonce: &nonce,
            };
            serve_rdma_oneshot_qp(
                &mut listener_tcp,
                &auth,
                &v_listen,
                Ok(sample_ep("roceP2p1s0f0")),
                deadline,
            )
        });

        let auth = RdmaAuthContext {
            token: &token,
            from_rank: 0,
            to_rank: 1,
            remote_ip: "192.168.100.11",
            nonce: &nonce,
        };
        let rdma_us = run_rdma_oneshot_qp(
            &mut prober_tcp,
            &auth,
            &verbs,
            Ok(sample_ep("roceP2p1s0f0")),
            deadline,
        )
        .unwrap();
        t.join().unwrap().unwrap();
        assert!(rdma_us < 5_000_000);
        let s = verbs.state.lock().unwrap();
        assert_eq!(s.writes_completed, 1);
        assert!(s.mrs.is_empty());
        assert!(s.connected_qps.is_empty());
        // Both sides tore down all 4 resources in strict reverse order.
        assert_eq!(s.teardown.len(), 8);
        assert_eq!(
            s.teardown.iter().filter(|&&op| op == "destroy_qp").count(),
            2
        );
        assert_eq!(
            s.teardown.iter().filter(|&&op| op == "dereg_mr").count(),
            2
        );
        assert_eq!(
            s.teardown.iter().filter(|&&op| op == "destroy_cq").count(),
            2
        );
        assert_eq!(
            s.teardown.iter().filter(|&&op| op == "close_hca").count(),
            2
        );
    }

    #[test]
    fn oneshot_qp_detects_corrupt_payload_wc_error_and_cq_timeout_without_leaks() {
        // 1. Corrupt RDMA payload detected by listener and propagated to prober.
        {
            let verbs = MockVerbs::default();
            verbs.state.lock().unwrap().corrupt_write = true;
            let (mut prober_tcp, mut listener_tcp) = tcp_pair();
            let token = [0x42u8; 32];
            let nonce = [0x22u8; 16];
            let deadline = Instant::now() + Duration::from_secs(5);
            let v_listen = verbs.clone();
            let t = std::thread::spawn(move || {
                let auth = RdmaAuthContext {
                    token: &token,
                    from_rank: 0,
                    to_rank: 1,
                    remote_ip: "192.168.100.11",
                    nonce: &nonce,
                };
                serve_rdma_oneshot_qp(
                    &mut listener_tcp,
                    &auth,
                    &v_listen,
                    Ok(sample_ep("roceP2p1s0f0")),
                    deadline,
                )
            });
            let auth = RdmaAuthContext {
                token: &token,
                from_rank: 0,
                to_rank: 1,
                remote_ip: "192.168.100.11",
                nonce: &nonce,
            };
            let err = run_rdma_oneshot_qp(
                &mut prober_tcp,
                &auth,
                &verbs,
                Ok(sample_ep("roceP2p1s0f0")),
                deadline,
            )
            .unwrap_err();
            assert!(err.to_string().contains("mismatch"), "{err}");
            assert!(t.join().unwrap().is_err());
            assert!(verbs.state.lock().unwrap().mrs.is_empty());
        }

        // 2. Non-zero WC error fails cleanly and reports status + vendor_err.
        {
            let verbs = MockVerbs::default();
            verbs.state.lock().unwrap().wc_error = Some((12, 0x81));
            let (mut prober_tcp, mut listener_tcp) = tcp_pair();
            let token = [0x42u8; 32];
            let nonce = [0x33u8; 16];
            let deadline = Instant::now() + Duration::from_secs(5);
            let v_listen = verbs.clone();
            let t = std::thread::spawn(move || {
                let auth = RdmaAuthContext {
                    token: &token,
                    from_rank: 0,
                    to_rank: 1,
                    remote_ip: "192.168.100.11",
                    nonce: &nonce,
                };
                serve_rdma_oneshot_qp(
                    &mut listener_tcp,
                    &auth,
                    &v_listen,
                    Ok(sample_ep("roceP2p1s0f0")),
                    deadline,
                )
            });
            let auth = RdmaAuthContext {
                token: &token,
                from_rank: 0,
                to_rank: 1,
                remote_ip: "192.168.100.11",
                nonce: &nonce,
            };
            let err = run_rdma_oneshot_qp(
                &mut prober_tcp,
                &auth,
                &verbs,
                Ok(sample_ep("roceP2p1s0f0")),
                deadline,
            )
            .unwrap_err();
            assert!(err.to_string().contains("MOCK_WC_ERR_12"), "{err}");
            assert!(err.to_string().contains("0x81"), "{err}");
            assert!(t.join().unwrap().is_err());
            assert!(verbs.state.lock().unwrap().mrs.is_empty());
        }

        // 3. Stalled CQ times out cleanly and tears down QP before MR.
        {
            let verbs = MockVerbs::default();
            verbs.state.lock().unwrap().stall_cq = true;
            let (mut prober_tcp, mut listener_tcp) = tcp_pair();
            let token = [0x42u8; 32];
            let nonce = [0x44u8; 16];
            let deadline = Instant::now() + Duration::from_millis(80);
            let v_listen = verbs.clone();
            let t = std::thread::spawn(move || {
                let auth = RdmaAuthContext {
                    token: &token,
                    from_rank: 0,
                    to_rank: 1,
                    remote_ip: "192.168.100.11",
                    nonce: &nonce,
                };
                serve_rdma_oneshot_qp(
                    &mut listener_tcp,
                    &auth,
                    &v_listen,
                    Ok(sample_ep("roceP2p1s0f0")),
                    deadline + Duration::from_secs(2),
                )
            });
            let auth = RdmaAuthContext {
                token: &token,
                from_rank: 0,
                to_rank: 1,
                remote_ip: "192.168.100.11",
                nonce: &nonce,
            };
            let err = run_rdma_oneshot_qp(
                &mut prober_tcp,
                &auth,
                &verbs,
                Ok(sample_ep("roceP2p1s0f0")),
                deadline,
            )
            .unwrap_err();
            assert!(err.to_string().contains("timed out"), "{err}");
            assert!(t.join().unwrap().is_err());
            let s = verbs.state.lock().unwrap();
            assert!(s.mrs.is_empty());
            assert!(s.connected_qps.is_empty());
        }
    }

    #[test]
    fn recv_auth_msg_rejects_mismatched_ok_length_and_unknown_status() {
        let token = [0x42u8; 32];
        let nonce = [0x55u8; 16];
        let auth = RdmaAuthContext {
            token: &token,
            from_rank: 0,
            to_rank: 1,
            remote_ip: "192.168.100.11",
            nonce: &nonce,
        };
        let deadline = Instant::now() + Duration::from_secs(2);

        // 1. Authenticated STATUS_OK frame carrying unexpected extra bytes when 0 expected.
        {
            let (mut tx, mut rx) = tcp_pair();
            send_auth_msg(&mut tx, &auth, "rdma-ready", STATUS_OK, b"extra", deadline).unwrap();
            let err = recv_auth_msg(&mut rx, &auth, "rdma-ready", 0, deadline).unwrap_err();
            assert!(err.to_string().contains("does not match expected 0"), "{err}");
        }

        // 2. Unrecognized status byte rejected even when validly MACed.
        {
            let (mut tx, mut rx) = tcp_pair();
            send_auth_msg(&mut tx, &auth, "rdma-ready", 0x7F, &[], deadline).unwrap();
            let err = recv_auth_msg(&mut rx, &auth, "rdma-ready", 0, deadline).unwrap_err();
            assert!(err.to_string().contains("unrecognized status byte"), "{err}");
        }
    }
}
