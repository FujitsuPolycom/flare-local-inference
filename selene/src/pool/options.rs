/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::{CacheGeometry, geometry};

/// The manager an instance shares prefix checkpoints with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolOptions {
    /// `unix:PATH`, plaintext `HOST:PORT`, or TLS `tls:HOST:PORT`.
    pub address: String,
    /// The CA certificate the manager's TLS certificate must chain to. Without
    /// one, TLS uses the host's trust store. Only a `tls:HOST:PORT` manager can use one.
    pub ca: Option<std::path::PathBuf>,
    /// Client TLS certificate chain PEM for mutual TLS (`tls:HOST:PORT` only; requires `key`).
    pub cert: Option<std::path::PathBuf>,
    /// Client TLS private key PEM for mutual TLS (`tls:HOST:PORT` only; requires `cert`).
    pub key: Option<std::path::PathBuf>,
    /// File containing the shared bearer authentication token for network (`HOST:PORT` or
    /// `tls:HOST:PORT`) managers.
    pub token_file: Option<std::path::PathBuf>,
}

/// Validate and eagerly load network authentication credentials for a pool connection.
pub(crate) fn validate_network_auth(
    address: &super::PoolAddress,
    ca: Option<&std::path::Path>,
    cert: Option<&std::path::Path>,
    key: Option<&std::path::Path>,
    token_file: Option<&std::path::Path>,
) -> crate::Result<(Option<super::net::ClientIdentity>, Option<super::net::AuthToken>)> {
    if ca.is_some() && !matches!(address, super::PoolAddress::Tcp(_)) {
        return Err(crate::Error::new(
            "a CA certificate applies to an encrypted network address",
        ));
    }
    if cert.is_some() != key.is_some() {
        return Err(crate::Error::new(
            "client TLS certificate and key go together",
        ));
    }
    if cert.is_some() && !matches!(address, super::PoolAddress::Tcp(_)) {
        return Err(crate::Error::new(
            "a client TLS certificate applies to an encrypted network address",
        ));
    }
    if token_file.is_some() && matches!(address, super::PoolAddress::Unix(_)) {
        return Err(crate::Error::new(
            "a pool authentication token file applies to a network address",
        ));
    }
    let client_identity = match (cert, key) {
        (Some(cert), Some(key)) => Some(super::net::read_client_identity(cert, key)?),
        _ => None,
    };
    let auth_token = token_file.map(super::net::read_auth_token).transpose()?;
    Ok((client_identity, auth_token))
}

impl PoolOptions {
    /// Pool options targeting `address` with no TLS CA, client certificate, or token file.
    pub fn new(address: impl Into<String>) -> Self {
        Self {
            address: address.into(),
            ca: None,
            cert: None,
            key: None,
            token_file: None,
        }
    }

    /// Check reachability and Hello before loading weights; registers no memory.
    pub fn reach(&self, wait: std::time::Duration) -> crate::Result<()> {
        use super::{Roots, conn, startup};
        use std::sync::{Arc, atomic::AtomicBool};
        let address = pool_address(&self.address)?;
        let (client_identity, auth_token) = validate_network_auth(
            &address,
            self.ca.as_deref(),
            self.cert.as_deref(),
            self.key.as_deref(),
            self.token_file.as_deref(),
        )?;
        let link = conn::Link {
            address,
            ca: self.ca.clone(),
            client_identity,
            auth_token,
            roots: Roots::System,
            wake: Arc::new(tokio::sync::Notify::new()),
            stop: Arc::new(AtomicBool::new(false)),
            startup: Arc::new(startup::Startup::new()),
            approve: None,
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| crate::Error::caused_by("cannot start the pool runtime", error))?;
        runtime.block_on(async {
            let mut reason = startup::NO_CONNECTION_ATTEMPT.to_string();
            let result = tokio::time::timeout(wait, async {
                let mut backoff = conn::FIRST_BACKOFF;
                loop {
                    match conn::reach(&link, conn::HELLO_TIMEOUT).await {
                        Ok(_) => return Ok(()),
                        Err(conn::Attempt::Disabled(why)) => return Err(crate::Error::new(why)),
                        Err(conn::Attempt::Retry(why)) => reason = why,
                        Err(conn::Attempt::Ended) => {}
                    }
                    tokio::time::sleep(backoff).await;
                    backoff = (backoff * 2).min(conn::MAX_BACKOFF);
                }
            })
            .await;
            result
                .unwrap_or_else(|_| Err(startup::reach_timeout(wait, &reason)))
                .map_err(startup::attachment_error)
        })
    }
}

/// Accept a Unix socket, plain TCP address, or explicit TLS address.
pub fn parse_pool_address(text: &str) -> std::result::Result<String, String> {
    pool_address(text).map(|_| text.to_owned())
}

pub fn pool_address(text: &str) -> std::result::Result<crate::pool::PoolAddress, String> {
    use crate::pool::PoolAddress;
    let invalid =
        || format!("invalid pool address '{text}': use unix:PATH, HOST:PORT or tls:HOST:PORT");
    if let Some(path) = text.strip_prefix("unix:") {
        return if path.is_empty() || path.chars().any(char::is_control) {
            Err(invalid())
        } else {
            Ok(PoolAddress::Unix(path.into()))
        };
    }
    let address = text.strip_prefix("tls:").unwrap_or(text);
    let host_valid = |host: &str| {
        if let Some(ip) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            return ip.parse::<std::net::Ipv6Addr>().is_ok();
        }
        !host.is_empty()
            && host
                .strip_suffix('.')
                .unwrap_or(host)
                .split('.')
                .all(|label| {
                    !label.is_empty()
                        && !label.starts_with('-')
                        && !label.ends_with('-')
                        && label
                            .bytes()
                            .all(|c| c.is_ascii_alphanumeric() || c == b'-')
                })
    };
    match address.rsplit_once(':') {
        Some((host, port))
            if host_valid(host)
                && port.bytes().all(|c| c.is_ascii_digit())
                && port.parse::<u16>().is_ok_and(|port| port != 0) =>
        {
            Ok(if text.starts_with("tls:") {
                PoolAddress::Tcp(address.to_owned())
            } else {
                PoolAddress::TcpPlaintext(address.to_owned())
            })
        }
        _ => Err(invalid()),
    }
}

/// What a pool shares: the model and record layout.
pub(super) fn pool_scope(
    identity: [u8; 32],
    geometry: &[CacheGeometry],
) -> crate::Result<crate::shared::Scope> {
    let mut scope = crate::shared::Scope::new(identity, geometry::fingerprint(geometry), geometry)?;
    for rank in &mut scope.geometry.ranks {
        pad_pool_rank(&mut rank.plane_bytes, &mut rank.row_bytes);
    }
    Ok(scope)
}

/// A session advertises each plane and row at its stored, block-aligned size.
pub fn pad_pool_rank(planes: &mut [u64], row: &mut u64) {
    for bytes in planes.iter_mut().chain([row]) {
        *bytes = bytes.next_multiple_of(geometry::BLOCK_BYTES);
    }
}

#[cfg(test)]
mod tests;
