// SPDX-License-Identifier: Apache-2.0
//! mDNS/DNS-SD advertisement of the HTTP serving endpoint.
//!
//! The process that serves the client HTTP API registers one `_ai-gateway._tcp.local.` instance
//! while its listener is bound to a non-loopback address, unless advertisement is disabled. The
//! record follows the DNS-SD profile of the Internet-Draft `draft-su-ai-gateway-discovery-00`;
//! `docs/api.md` specifies it.

use flare_helios::{
    model::{CoreCapabilities, Modality},
    server::Server,
};
use mdns_sd::{
    DaemonStatus, IfKind, IfPredicate, Membership, RunningState, ServiceDaemon, ServiceInfo,
    UnregisterStatus,
};
use std::{
    net::{IpAddr, SocketAddr},
    time::{Duration, Instant},
};

/// DNS-SD service type of an HTTP endpoint that serves AI wire protocols.
pub const SERVICE_TYPE: &str = "_ai-gateway._tcp.local.";
/// Value of the TXT key `txtvers`, which versions the TXT key set.
const TXT_VERSION: &str = "1";
/// The profile's tokens for text-generation routes under `/v1`.
const TEXT_PROTOCOLS: [&str; 5] = [
    "chat-completions",
    "responses",
    "messages",
    "completions",
    "count-tokens",
];
/// The profile's token for the image-generation route under `/v1`.
const IMAGE_PROTOCOL: &str = "images-generations";
/// Longest wait for the mDNS thread to report its interfaces while registering.
const REPLY_TIMEOUT: Duration = Duration::from_secs(2);
/// Longest time withdrawing an advertisement and stopping the mDNS thread takes in total, so an
/// unresponsive thread delays closing the server by no more than this.
const TEARDOWN_TIMEOUT: Duration = Duration::from_secs(1);
/// mdns-sd repeats a goodbye 120 ms after the first; stopping its thread sooner drops the repeat.
const GOODBYE_REPEAT: Duration = Duration::from_millis(150);
/// A DNS label holds 63 bytes; an instance name appends `:` and up to five port digits.
const HOST_LABEL_BYTES: usize = 57;

/// The serving endpoint one advertisement describes.
#[derive(Clone, Debug)]
pub struct Endpoint {
    /// Address the HTTP listener is bound to.
    pub address: SocketAddr,
    /// Random identifier of this server start, as response IDs carry it.
    pub run: u64,
    /// Whether the authenticated routes require the serving key.
    pub authenticated: bool,
    /// Comma-separated protocol tokens derived from the loaded core's output modalities.
    pub protocols: String,
}

/// Derives the comma-separated mDNS `protocols` value from the core's structural capabilities,
/// returning `None` if no supported HTTP serving modality is advertised.
pub fn protocols_for_capabilities(capabilities: &CoreCapabilities) -> Option<String> {
    let mut tokens = Vec::new();
    if capabilities.produces(Modality::Text) {
        tokens.extend(TEXT_PROTOCOLS);
    }
    if capabilities.produces(Modality::Image) {
        tokens.push(IMAGE_PROTOCOL);
    }
    (!tokens.is_empty()).then(|| tokens.join(","))
}

/// The addresses an advertisement publishes for a listener's bind address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    /// Every address of the selected families on a non-loopback interface.
    Interfaces { ipv4: bool, ipv6: bool },
    /// One non-loopback address, on the interface that holds it.
    Address(IpAddr),
}

impl Scope {
    /// Whether the advertisement publishes a local interface address. A wildcard listener
    /// publishes no IPv6 link-local address: mdns-sd assigns addresses to interfaces by prefix,
    /// and every link-local address has the same one, so each would be announced on every link.
    pub fn publishes(self, address: IpAddr) -> bool {
        match self {
            Self::Interfaces { ipv4, ipv6 } => match address {
                IpAddr::V4(address) => ipv4 && !address.is_loopback(),
                IpAddr::V6(address) => {
                    ipv6 && !address.is_loopback() && !address.is_unicast_link_local()
                }
            },
            Self::Address(bound) => address == bound,
        }
    }
}

/// The scope for a listener bound to `bind`; a loopback listener is not advertised.
/// `ipv6_wildcard_accepts_ipv4` states whether a `::` listener also accepts IPv4 connections.
pub fn scope(bind: IpAddr, ipv6_wildcard_accepts_ipv4: bool) -> Option<Scope> {
    match bind.to_canonical() {
        bind if bind.is_loopback() => None,
        IpAddr::V4(bind) if bind.is_unspecified() => Some(Scope::Interfaces {
            ipv4: true,
            ipv6: false,
        }),
        IpAddr::V6(bind) if bind.is_unspecified() => Some(Scope::Interfaces {
            ipv4: ipv6_wildcard_accepts_ipv4,
            ipv6: true,
        }),
        bind => Some(Scope::Address(bind)),
    }
}

/// The TXT record of an endpoint, in publication order: the profile's four required keys, then
/// its optional ones. `path` is the prefix the `/v1` routes are mounted under, and `tls` is `0`
/// because the listener speaks plain HTTP.
pub fn txt(endpoint: &Endpoint) -> [(&'static str, String); 7] {
    [
        ("txtvers", TXT_VERSION.into()),
        ("path", "/".into()),
        ("tls", "0".into()),
        (
            "auth",
            if endpoint.authenticated { "1" } else { "0" }.into(),
        ),
        ("protocols", endpoint.protocols.clone()),
        ("product", "flare".into()),
        ("id", format!("{:016x}", endpoint.run)),
    ]
}

/// A registered advertisement. Dropping it sends the goodbye and stops the mDNS thread.
pub struct Advertisement {
    daemon: ServiceDaemon,
    fullname: String,
}

impl Advertisement {
    /// Advertises the endpoint `server` serves. Returns `None` when its listener is bound to a
    /// loopback address. An error leaves no mDNS thread behind and does not affect `server`.
    pub fn start(server: &Server) -> Result<Option<Self>, String> {
        let Some(protocols) = protocols_for_capabilities(server.capabilities()) else {
            return Ok(None);
        };
        Self::register(&Endpoint {
            address: server.address(),
            run: server.snapshot().session_id,
            authenticated: server.requires_api_key(),
            protocols,
        })
    }

    /// Advertises `endpoint`, or returns `None` when its address is a loopback address.
    pub fn register(endpoint: &Endpoint) -> Result<Option<Self>, String> {
        let Some(scope) = scope(endpoint.address.ip(), ipv6_wildcard_accepts_ipv4()) else {
            return Ok(None);
        };
        let name = host_name()?;
        let label = host_label(&name)?;
        let port = endpoint.address.port();
        let instance = format!("{label}:{port}");
        // The operating system's mDNS responder owns `<hostname>.local.`; claiming it would
        // conflict with that responder, and probing would rename the advertised host.
        let host = format!("flare-{:016x}.local.", endpoint.run);
        let properties = txt(endpoint);
        let info = match scope {
            // The mDNS thread fills in the interface addresses and follows their changes.
            Scope::Interfaces { .. } => {
                ServiceInfo::new(SERVICE_TYPE, &instance, &host, (), port, &properties[..])
                    .map(ServiceInfo::enable_addr_auto)
            }
            Scope::Address(address) => ServiceInfo::new(
                SERVICE_TYPE,
                &instance,
                &host,
                address,
                port,
                &properties[..],
            ),
        }
        .map_err(|error| error.to_string())?;
        let fullname = info.get_fullname().to_owned();
        let daemon = ServiceDaemon::new().map_err(|error| error.to_string())?;
        if let Err(error) = publish(&daemon, scope, info) {
            // Nothing is registered, so the thread stops without a goodbye.
            stop(&daemon, Instant::now() + TEARDOWN_TIMEOUT);
            return Err(error);
        }
        Ok(Some(Self { daemon, fullname }))
    }
}

/// Limits `daemon` to the scope's addresses and registers `info` on them.
fn publish(daemon: &ServiceDaemon, scope: Scope, info: ServiceInfo) -> Result<(), String> {
    let failed = |error: mdns_sd::Error| error.to_string();
    // A later selection overrides an earlier one, so only the scope's addresses stay enabled.
    daemon.disable_interface(IfKind::All).map_err(failed)?;
    daemon
        .enable_interface(IfKind::Predicate(IfPredicate::new(move |interface| {
            scope.publishes(interface.ip())
        })))
        .map_err(failed)?;
    let status = daemon
        .status()
        .map_err(failed)?
        .recv_timeout(REPLY_TIMEOUT)
        .map_err(|_| "the mDNS thread did not report its interfaces")?;
    match status {
        DaemonStatus::Running(state) => joined(&state)?,
        _ => return Err("the mDNS thread stopped".into()),
    }
    daemon.register(info).map_err(failed)
}

/// Stops the mDNS thread, waiting for its confirmation until `deadline`.
fn stop(daemon: &ServiceDaemon, deadline: Instant) {
    if let Ok(reply) = daemon.shutdown() {
        let _ = reply.recv_timeout(deadline.saturating_duration_since(Instant::now()));
    }
}

impl Drop for Advertisement {
    fn drop(&mut self) {
        let deadline = Instant::now() + TEARDOWN_TIMEOUT;
        let left = || deadline.saturating_duration_since(Instant::now());
        // The reply arrives after the first goodbye left on every interface.
        let withdrawn = self
            .daemon
            .unregister(&self.fullname)
            .ok()
            .and_then(|reply| reply.recv_timeout(left()).ok());
        if matches!(withdrawn, Some(UnregisterStatus::OK)) {
            std::thread::sleep(GOODBYE_REPEAT.min(left()));
        }
        stop(&self.daemon, deadline);
    }
}

/// Requires one enabled interface in the mDNS multicast group; without one nothing is announced.
fn joined(state: &RunningState) -> Result<(), String> {
    let memberships = || {
        state
            .enabled_intfs()
            .iter()
            .flat_map(|interface| [interface.ipv4(), interface.ipv6()])
            .flatten()
    };
    if memberships().any(Membership::is_joined) {
        return Ok(());
    }
    let cause = [
        state.ipv4_socket().bind_error(),
        state.ipv6_socket().bind_error(),
    ]
    .into_iter()
    .flatten()
    .chain(memberships().filter_map(Membership::join_error))
    .next();
    Err(match cause {
        Some(cause) => format!("no network interface joined the mDNS multicast group: {cause}"),
        None => "no network interface that is up holds an address to advertise".into(),
    })
}

/// Whether a listener bound to `::` also accepts IPv4 connections. Helios leaves `IPV6_V6ONLY`
/// at the operating system's default: Linux takes it from `net.ipv6.bindv6only`, and Windows
/// sets it.
fn ipv6_wildcard_accepts_ipv4() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/sys/net/ipv6/bindv6only")
            .is_ok_and(|value| value.trim() == "0")
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[cfg(unix)]
fn host_name() -> Result<String, String> {
    let mut name = [0u8; 256];
    // SAFETY: gethostname writes within the given length, which keeps the last byte zero.
    if unsafe { libc::gethostname(name.as_mut_ptr().cast(), name.len() - 1) } != 0 {
        return Err(format!(
            "cannot read the host name: {}",
            std::io::Error::last_os_error()
        ));
    }
    let length = name
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(name.len());
    String::from_utf8(name[..length].to_vec()).map_err(|_| "the host name is not UTF-8".into())
}

#[cfg(windows)]
fn host_name() -> Result<String, String> {
    crate::windows::host_name().map_err(|error| format!("cannot read the host name: {error}"))
}

/// The first DNS label of the host name, cut so that an instance name with a port fits a label.
fn host_label(name: &str) -> Result<&str, String> {
    let label = name.trim().split('.').next().unwrap_or_default();
    let mut end = label.len().min(HOST_LABEL_BYTES);
    while !label.is_char_boundary(end) {
        end -= 1;
    }
    if end == 0 {
        return Err("the host name is empty".into());
    }
    Ok(&label[..end])
}

#[cfg(test)]
mod tests {
    use super::*;
    use mdns_sd::{ResolvedService, ServiceEvent};
    use std::{
        net::{Ipv4Addr, Ipv6Addr, TcpListener},
        time::Instant,
    };

    const LAN_V4: IpAddr = IpAddr::V4(Ipv4Addr::new(192, 168, 1, 20));
    const LAN_V6: IpAddr = IpAddr::V6(Ipv6Addr::new(0xfd00, 0, 0, 0, 0, 0, 0, 0x20));

    fn endpoint(address: SocketAddr) -> Endpoint {
        Endpoint {
            address,
            run: 0x00ab_cdef_0123_4567,
            authenticated: true,
            protocols: TEXT_PROTOCOLS.join(","),
        }
    }

    /// An endpoint on `listener` with a random run, as a server start has: the advertised
    /// host name derives from the run, and concurrent test runs on one link must not share it.
    fn started(listener: &TcpListener) -> Endpoint {
        use std::hash::BuildHasher;
        Endpoint {
            run: std::collections::hash_map::RandomState::new().hash_one(0u8),
            ..endpoint(listener.local_addr().unwrap())
        }
    }

    #[test]
    fn loopback_binds_are_not_advertised() {
        for bind in ["127.0.0.1", "127.8.9.10", "::1", "::ffff:127.0.0.1"] {
            let bind: IpAddr = bind.parse().unwrap();
            assert_eq!(scope(bind, true), None, "{bind}");
            assert_eq!(scope(bind, false), None, "{bind}");
        }
        let registered = Advertisement::register(&endpoint("127.0.0.1:8000".parse().unwrap()));
        assert!(registered.unwrap().is_none());
    }

    #[test]
    fn wildcard_binds_advertise_the_families_the_listener_accepts() {
        let ipv4: IpAddr = Ipv4Addr::UNSPECIFIED.into();
        let ipv6: IpAddr = Ipv6Addr::UNSPECIFIED.into();
        for dual in [false, true] {
            assert_eq!(
                scope(ipv4, dual),
                Some(Scope::Interfaces {
                    ipv4: true,
                    ipv6: false
                })
            );
            assert_eq!(
                scope(ipv6, dual),
                Some(Scope::Interfaces {
                    ipv4: dual,
                    ipv6: true
                })
            );
        }
        let ipv4_only = scope(ipv4, true).unwrap();
        assert!(ipv4_only.publishes(LAN_V4));
        assert!(!ipv4_only.publishes(LAN_V6));
        assert!(!ipv4_only.publishes(Ipv4Addr::LOCALHOST.into()));
        let ipv6_only = scope(ipv6, false).unwrap();
        assert!(ipv6_only.publishes(LAN_V6));
        let link_local: IpAddr = "fe80::1".parse().unwrap();
        assert!(!ipv6_only.publishes(link_local));
        assert!(!scope(ipv6, true).unwrap().publishes(link_local));
        // A listener bound to one link-local address still advertises it.
        assert!(scope(link_local, true).unwrap().publishes(link_local));
        assert!(!ipv6_only.publishes(LAN_V4));
        assert!(!ipv6_only.publishes(Ipv6Addr::LOCALHOST.into()));
        let dual = scope(ipv6, true).unwrap();
        assert!(dual.publishes(LAN_V4) && dual.publishes(LAN_V6));
        assert!(!dual.publishes(Ipv4Addr::LOCALHOST.into()));
        assert!(!dual.publishes(Ipv6Addr::LOCALHOST.into()));
    }

    #[test]
    fn specific_binds_advertise_only_their_address() {
        for (bind, bound) in [
            (LAN_V4, LAN_V4),
            (LAN_V6, LAN_V6),
            ("::ffff:192.168.1.20".parse().unwrap(), LAN_V4),
        ] {
            let scope = scope(bind, true).unwrap();
            assert_eq!(scope, Scope::Address(bound));
            assert!(scope.publishes(bound));
            assert!(!scope.publishes(Ipv4Addr::new(192, 168, 1, 21).into()));
            assert!(!scope.publishes(Ipv4Addr::LOCALHOST.into()));
            assert!(!scope.publishes(if bound == LAN_V4 { LAN_V6 } else { LAN_V4 }));
        }
    }

    #[test]
    fn txt_record_follows_the_ai_gateway_profile() {
        let mut described = endpoint("0.0.0.0:8000".parse().unwrap());
        assert_eq!(
            txt(&described),
            [
                ("txtvers", "1".to_owned()),
                ("path", "/".to_owned()),
                ("tls", "0".to_owned()),
                ("auth", "1".to_owned()),
                (
                    "protocols",
                    "chat-completions,responses,messages,completions,count-tokens".to_owned()
                ),
                ("product", "flare".to_owned()),
                ("id", "00abcdef01234567".to_owned()),
            ]
        );
        described.authenticated = false;
        described.run = u64::MAX;
        let record = txt(&described);
        assert_eq!(record[3], ("auth", "0".to_owned()));
        assert_eq!(record[6], ("id", "ffffffffffffffff".to_owned()));
        // The profile caps the TXT payload, with one length byte per string, at 400 bytes.
        let payload: usize = record
            .iter()
            .map(|(key, value)| 1 + key.len() + 1 + value.len())
            .sum();
        assert!(payload <= 400, "{payload}");

        let caps = |outputs: Vec<Modality>| CoreCapabilities {
            input_modalities: vec![Modality::Text],
            output_modalities: outputs,
            logprobs: false,
            prompt_logprobs: false,
            image_editing: false,
            preview_images: false,
            image_outputs: vec![],
            iteration_bounds: None,
        };
        assert_eq!(
            protocols_for_capabilities(&caps(vec![Modality::Text])).as_deref(),
            Some("chat-completions,responses,messages,completions,count-tokens")
        );
        assert_eq!(
            protocols_for_capabilities(&caps(vec![Modality::Image])).as_deref(),
            Some("images-generations")
        );
        assert_eq!(
            protocols_for_capabilities(&caps(vec![Modality::Text, Modality::Image])).as_deref(),
            Some("chat-completions,responses,messages,completions,count-tokens,images-generations")
        );
        assert_eq!(protocols_for_capabilities(&caps(vec![Modality::Video])), None);
    }

    #[test]
    fn host_labels_keep_the_first_label_within_the_instance_name_limit() {
        assert_eq!(host_label("maxwell"), Ok("maxwell"));
        assert_eq!(host_label("maxwell.example.com\n"), Ok("maxwell"));
        assert_eq!(host_label(&"a".repeat(64)), Ok(&*"a".repeat(57)));
        // A two-byte character that straddles the limit is dropped whole.
        assert_eq!(
            host_label(&format!("{}é", "a".repeat(56))),
            Ok(&*"a".repeat(56))
        );
        assert!(host_label("").is_err());
        assert!(host_label(".example.com").is_err());
    }

    /// Waits for `wanted` on `events`, failing after ten seconds.
    fn expect<T>(
        events: &mdns_sd::Receiver<ServiceEvent>,
        what: &str,
        mut wanted: impl FnMut(ServiceEvent) -> Option<T>,
    ) -> T {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let event = events
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap_or_else(|_| {
                    panic!(
                        "{what} did not arrive within ten seconds; this test needs a \
                         non-loopback network interface that delivers multicast"
                    )
                });
            if let Some(found) = wanted(event) {
                return found;
            }
        }
    }

    fn resolved(events: &mdns_sd::Receiver<ServiceEvent>, fullname: &str) -> Box<ResolvedService> {
        expect(events, "the advertised instance", |event| match event {
            ServiceEvent::ServiceResolved(service)
                if service.fullname.eq_ignore_ascii_case(fullname) =>
            {
                Some(service)
            }
            _ => None,
        })
    }

    fn register(endpoint: &Endpoint) -> Advertisement {
        Advertisement::register(endpoint)
            .unwrap_or_else(|error| {
                panic!(
                    "{error}; this test needs a non-loopback network interface that delivers \
                     multicast"
                )
            })
            .expect("a non-loopback endpoint is advertised")
    }

    fn addresses(service: &ResolvedService) -> Vec<IpAddr> {
        service
            .addresses
            .iter()
            .map(|address| address.to_ip_addr())
            .collect()
    }

    #[test]
    fn a_browser_discovers_and_loses_the_registered_endpoint() {
        // Held listeners reserve ports, so the instance names are unique on this host.
        let listener = TcpListener::bind("0.0.0.0:0").unwrap();
        let wildcard = started(&listener);
        let advertisement = register(&wildcard);
        let fullname = advertisement.fullname.clone();
        let label = host_name().unwrap();
        let label = host_label(&label).unwrap();
        assert_eq!(
            fullname,
            format!("{label}:{}.{SERVICE_TYPE}", wildcard.address.port())
        );

        let browser = ServiceDaemon::new().unwrap();
        let events = browser.browse(SERVICE_TYPE).unwrap();
        let service = resolved(&events, &fullname);
        assert_eq!(service.ty_domain, SERVICE_TYPE);
        assert_eq!(service.port, wildcard.address.port());
        assert_eq!(service.host, format!("flare-{:016x}.local.", wildcard.run));
        let properties: Vec<_> = service
            .txt_properties
            .iter()
            .map(|property| (property.key().to_owned(), property.val_str().to_owned()))
            .collect();
        let expected: Vec<_> = txt(&wildcard)
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect();
        assert_eq!(properties, expected);
        let published = addresses(&service);
        assert!(!published.is_empty());
        assert!(
            published
                .iter()
                .all(|address| address.is_ipv4() && !address.is_loopback()),
            "{published:?}"
        );

        drop(advertisement);
        expect(&events, "the goodbye", |event| match event {
            ServiceEvent::ServiceRemoved(_, removed) if removed.eq_ignore_ascii_case(&fullname) => {
                Some(())
            }
            _ => None,
        });

        // A listener on one address publishes that address alone.
        let bound = published[0];
        let listener = TcpListener::bind((bound, 0)).unwrap();
        let specific = started(&listener);
        let advertisement = register(&specific);
        let service = resolved(&events, &advertisement.fullname);
        assert_eq!(service.port, specific.address.port());
        assert_eq!(addresses(&service), [bound]);
        drop(advertisement);
        let _ = browser.shutdown();
    }
}
