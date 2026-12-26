/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Signed records: launch grants and the controller set.
//!
//! A [`Signed`] value carries the JSON encoding of its body exactly as the signer serialized it,
//! the signer's public key, and the signature over those bytes. Verification checks the signature
//! before parsing the body, so a record is trusted only in the form that was signed.

use serde::{Deserialize, Serialize, de::DeserializeOwned};

use super::identity::{Key, PublicKey};
use super::{Failure, hex, unhex};

/// Error returned by an agent when a signed grant's expiry has passed.
pub const GRANT_EXPIRED: &str = "the grant has expired";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Signed {
    /// The body as serialized by the signer.
    pub body: String,
    /// The signer's public key, hex.
    pub signer: String,
    /// Ed25519 signature over `body`, hex.
    pub signature: String,
}

impl Signed {
    pub fn sign<T: Serialize>(key: &Key, value: &T) -> Result<Self, Failure> {
        let body = serde_json::to_string(value)?;
        Ok(Self {
            signature: hex(&key.sign(body.as_bytes())),
            signer: key.public().to_hex(),
            body,
        })
    }

    pub fn signer(&self) -> Result<PublicKey, Failure> {
        PublicKey::from_hex(&self.signer)
    }

    /// The body, when `authorized` admits the signer and the signature verifies.
    pub fn verify<T: DeserializeOwned>(
        &self,
        authorized: impl Fn(&PublicKey) -> bool,
    ) -> Result<T, Failure> {
        let signer = self.signer()?;
        if !authorized(&signer) {
            return Err(format!("signer {} is not authorized", signer.fingerprint()).into());
        }
        signer.verify(self.body.as_bytes(), &unhex(&self.signature)?)?;
        Ok(serde_json::from_str(&self.body)?)
    }
}

/// One rank's host in a launch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Member {
    pub rank: usize,
    pub name: String,
    pub public_key: String,
    pub address: String,
    /// UUIDs of the GPUs the rank uses on its node; empty leaves the choice to the rank.
    #[serde(default)]
    pub gpus: Vec<String>,
    /// Total attributable device bytes for this rank across its assigned GPU(s), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank_bytes: Option<u64>,
}

/// Where a node-held core lives: the node's public key and the primary file's absolute path.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Source {
    pub public_key: String,
    pub path: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Core {
    /// The export identity every rank's file records.
    pub export: String,
    /// The primary file's length in bytes; cache entries carry it in their names.
    pub length: u64,
    /// The primary file's basename, then its companions.
    pub files: Vec<String>,
    /// Set when a node holds the core; absent when the controller sends it.
    pub source: Option<Source>,
    /// SHA-256 of the signed core envelope (`AuthorizedCore::envelope_digest`).
    /// All zeros only on legacy grants signed before envelope binding existed.
    #[serde(default)]
    pub envelope_digest: [u8; 32],
    /// Selected tensor-parallel deployment size for multi-deployment payload cores.
    #[serde(default)]
    pub tensor_parallel: Option<u32>,
    /// Selected authenticated deployment ID for multi-deployment payload cores.
    #[serde(default)]
    pub deployment_id: Option<String>,
}

impl Core {
    /// Expected signed envelope digest when the grant binds one.
    pub fn expected_envelope(&self) -> Option<[u8; 32]> {
        (self.envelope_digest != [0u8; 32]).then_some(self.envelope_digest)
    }
}

/// The controller's signed statement of one launch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Grant {
    pub group: String,
    /// The operator's name for the group, stable across launches.
    #[serde(default)]
    pub name: String,
    // The signed JSON field remains stable across artifact terminology.
    #[serde(rename = "package")]
    pub core: Core,
    pub members: Vec<Member>,
    /// Rank zero's rendezvous address as peers reach it (`HOST:PORT`, `[IPv6]:PORT`, or
    /// `[fe80::1%SCOPE]:PORT` with a numeric scope ID).
    pub rendezvous: String,
    /// Serving options every rank loads with.
    pub serving: Vec<String>,
    /// Options for rank zero alone: the HTTP bind and request handling.
    pub rank_zero: Vec<String>,
    pub roce_ring: bool,
    /// Fabric TCP endpoints for direct peer transfers or neighbor relays.
    #[serde(default)]
    pub transfer_fabric: Option<crate::fabric::Topology>,
    /// True for a single-host tensor-parallel core: one member runs every rank in one process
    /// over its GPUs, with no rendezvous.
    #[serde(default)]
    pub single_host: bool,
    /// Serve over a chain in rank order; a grant without the field is not a chain.
    #[serde(default)]
    pub roce_chain: bool,
    /// Use NIC hardware hairpinning for `roce_ring` or `roce_chain` instead of host CPU proxy
    /// relaying; a grant without the field preserves legacy CPU-proxy relaying.
    #[serde(default)]
    pub roce_hairpin: bool,
    /// Canonical digest of the saved `[[group]]` definition that originated this launch, used
    /// by `flare orbit apply` to detect configuration drift.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_digest: Option<String>,
    /// Ephemeral 32-byte mutual-authentication and AEAD seed (64 lowercase hex characters) for
    /// multi-host serving rendezvous. Omitted for single-host launches and legacy agents that do
    /// not advertise `rendezvous_auth`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rendezvous_token: Option<String>,
    pub issued: u64,
    pub expires: u64,
}

impl Grant {
    pub fn member(&self, key: &PublicKey) -> Option<&Member> {
        let hex = key.to_hex();
        self.members.iter().find(|m| m.public_key == hex)
    }

    pub fn rank(&self, rank: usize) -> Option<&Member> {
        self.members.iter().find(|m| m.rank == rank)
    }

    /// Whether the grant still authorizes a launch at `now`.
    pub fn current(&self, now: u64) -> bool {
        now <= self.expires
    }

    /// The cache directory holding this core's files for `rank`.
    pub fn cache_directory(&self, rank: usize) -> String {
        format!("{}-{}-rank{rank}", self.core.export, self.core.length)
    }

    /// The cache directory holding the complete core.
    pub fn complete_directory(&self) -> String {
        format!("{}-{}", self.core.export, self.core.length)
    }

    pub fn primary(&self) -> &str {
        &self.core.files[0]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RendezvousAddress {
    Concrete,
    Wildcard { port: u16 },
}

/// Validate a `HOST:PORT` rendezvous address and classify whether its host is a wildcard.
///
/// Rejects missing, zero, or non-digit ports; empty, leading-`-`, whitespace, or control-character
/// hosts; unbracketed IPv6; malformed brackets; non-IPv6 bracketed hosts; non-numeric or
/// out-of-range `%zone` scopes; and zoned wildcard addresses.
pub(crate) fn parse_rendezvous_address(address: &str) -> Result<RendezvousAddress, Failure> {
    let (host, port_str) = address
        .rsplit_once(':')
        .ok_or("rendezvous requires HOST:PORT")?;
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err("rendezvous port must be a valid TCP port".into());
    }
    let port: u16 = port_str
        .parse()
        .map_err(|_| "rendezvous port must be a valid TCP port")?;
    if port == 0 {
        return Err("rendezvous port must be nonzero".into());
    }
    if host.is_empty()
        || host.starts_with('-')
        || host.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err("rendezvous host is invalid".into());
    }
    let wildcard = if host.starts_with('[') || host.ends_with(']') {
        let inner = host
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .filter(|s| !s.is_empty())
            .ok_or("invalid bracketed rendezvous host")?;
        let (ip, has_zone) = match inner.split_once('%') {
            Some((_, zone))
                if zone.is_empty()
                    || !zone.bytes().all(|b| b.is_ascii_digit())
                    || zone.parse::<u32>().is_err() =>
            {
                return Err("invalid bracketed rendezvous host".into());
            }
            Some((ip, _)) => (ip, true),
            None => (inner, false),
        };
        let v6: std::net::Ipv6Addr = ip
            .parse()
            .map_err(|_| "invalid bracketed rendezvous host")?;
        let wildcard =
            v6.is_unspecified() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_unspecified());
        if wildcard && has_zone {
            return Err("wildcard rendezvous host must not include a zone".into());
        }
        wildcard
    } else {
        if host.contains(['[', ']', ':']) {
            return Err("invalid rendezvous host; IPv6 addresses must be bracketed".into());
        }
        host.parse::<std::net::Ipv4Addr>()
            .is_ok_and(|v4| v4.is_unspecified())
    };
    Ok(if wildcard {
        RendezvousAddress::Wildcard { port }
    } else {
        RendezvousAddress::Concrete
    })
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControllerKey {
    pub name: String,
    pub public_key: String,
}

/// The controllers a node obeys. Pairing adopts the orbit's revision; each update must be
/// signed by a member of the stored set.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControllerSet {
    pub revision: u64,
    pub keys: Vec<ControllerKey>,
}

impl ControllerSet {
    pub(super) fn validate_revision(&self) -> Result<(), Failure> {
        match self.revision {
            0 => Err("controller set revision must be at least 1".into()),
            u64::MAX => Err("controller set revision must be less than u64::MAX".into()),
            _ => Ok(()),
        }
    }

    pub fn contains(&self, key: &PublicKey) -> bool {
        let hex = key.to_hex();
        self.keys.iter().any(|k| k.public_key == hex)
    }

    pub fn public_keys(&self) -> Result<Vec<PublicKey>, Failure> {
        self.keys
            .iter()
            .map(|k| PublicKey::from_hex(&k.public_key))
            .collect()
    }
}

/// Verify a controller-set record against the set it replaces: a first record needs a signer in
/// its own list; a later one needs a higher revision and a signer from the stored set.
pub fn verify_controller_set(
    record: &Signed,
    stored: Option<&ControllerSet>,
) -> Result<ControllerSet, Failure> {
    let set: ControllerSet = match stored {
        None => record.verify(|_| true)?,
        Some(stored) => record.verify(|signer| stored.contains(signer))?,
    };
    set.validate_revision()?;
    if set.keys.is_empty() {
        return Err("a controller set must list at least one key".into());
    }
    set.public_keys()?;
    match stored {
        None => {
            let signer = record.signer()?;
            if !set.contains(&signer) {
                return Err("a controller set's first record must list its signer".into());
            }
        }
        Some(stored) if set.revision <= stored.revision => {
            return Err(format!(
                "controller set revision {} does not exceed the stored revision {}",
                set.revision, stored.revision
            )
            .into());
        }
        Some(_) => {}
    }
    Ok(set)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grant() -> Grant {
        Grant {
            group: "g".into(),
            name: "g".into(),
            core: Core {
                export: "export".into(),
                length: 10,
                files: vec!["model.safetensors".into()],
                source: None,
                envelope_digest: [7u8; 32],
                tensor_parallel: Some(2),
                deployment_id: None,
            },
            members: vec![Member {
                rank: 0,
                name: "n".into(),
                public_key: Key::from_seed(&[3; 32]).unwrap().public().to_hex(),
                address: "n:29900".into(),
                gpus: vec![],
                rank_bytes: None,
            }],
            rendezvous: "10.0.0.1:29800".into(),
            serving: vec![],
            rank_zero: vec![],
            roce_ring: false,
            transfer_fabric: None,
            single_host: false,
            roce_chain: false,
            roce_hairpin: false,
            spec_digest: None,
            rendezvous_token: None,
            issued: 100,
            expires: 700,
        }
    }

    #[test]
    fn signed_grants_keep_their_serialized_field_spelling() {
        let expected = grant();
        let body = serde_json::to_value(&expected).unwrap();
        assert!(body.get("package").is_some());
        assert!(body.get("core").is_none());
        assert_eq!(serde_json::from_value::<Grant>(body).unwrap(), expected);

        // Legacy grants lacking envelope_digest, tensor_parallel, and roce_hairpin still
        // deserialize cleanly and preserve CPU-proxy relaying for ring/chain grants.
        let mut legacy = serde_json::to_value(&expected).unwrap();
        legacy["roce_ring"] = serde_json::Value::Bool(true);
        legacy.as_object_mut().unwrap().remove("roce_hairpin");
        let package = legacy["package"].as_object_mut().unwrap();
        package.remove("envelope_digest");
        package.remove("tensor_parallel");
        let decoded: Grant = serde_json::from_value(legacy).unwrap();
        assert_eq!(decoded.core.envelope_digest, [0u8; 32]);
        assert_eq!(decoded.core.expected_envelope(), None);
        assert_eq!(decoded.core.tensor_parallel, None);
        assert!(decoded.roce_ring && !decoded.roce_hairpin);
        assert_eq!(decoded.rendezvous_token, None);

        // Grants with rendezvous_token: None omit the field; legacy Hellos default rendezvous_auth to false.
        assert!(body_without_token(&expected).get("rendezvous_token").is_none());
        let mut with_token = expected.clone();
        with_token.rendezvous_token = Some("aa".repeat(32));
        let encoded_with_token = serde_json::to_value(&with_token).unwrap();
        assert_eq!(
            encoded_with_token["rendezvous_token"].as_str(),
            Some("aa".repeat(32).as_str())
        );
        assert_eq!(
            serde_json::from_value::<Grant>(encoded_with_token).unwrap(),
            with_token
        );

        let legacy_hello = serde_json::json!({
            "version": super::super::PROTOCOL_VERSION,
            "kind": "node",
            "name": "legacy",
            "public_key": "00".repeat(32),
            "controllers_revision": 1
        });
        let decoded_hello: super::super::agent::Hello =
            serde_json::from_value(legacy_hello).unwrap();
        assert!(!decoded_hello.rendezvous_auth);
    }

    fn body_without_token(grant: &Grant) -> serde_json::Value {
        serde_json::to_value(grant).unwrap()
    }

    #[test]
    fn grants_verify_only_from_authorized_signers_and_unmodified() {
        let controller = Key::from_seed(&[1; 32]).unwrap();
        let other = Key::from_seed(&[2; 32]).unwrap();
        let signed = Signed::sign(&controller, &grant()).unwrap();
        let verified: Grant = signed.verify(|k| *k == controller.public()).unwrap();
        assert_eq!(verified, grant());
        assert!(signed.verify::<Grant>(|k| *k == other.public()).is_err());
        let mut forged = signed.clone();
        forged.body = forged.body.replace("\"expires\":700", "\"expires\":900");
        assert!(forged.verify::<Grant>(|_| true).is_err());
        let mut reissued = signed.clone();
        reissued.signer = other.public().to_hex();
        assert!(reissued.verify::<Grant>(|_| true).is_err());
        assert!(verified.current(700) && !verified.current(701));
        assert_eq!(verified.cache_directory(2), "export-10-rank2");
        assert!(
            verified
                .member(&Key::from_seed(&[3; 32]).unwrap().public())
                .is_some()
        );
    }

    #[test]
    fn controller_revisions_exclude_unpaired_and_exhausted_values() {
        let signer = Key::from_seed(&[1; 32]).unwrap();
        let set = |revision| ControllerSet {
            revision,
            keys: vec![ControllerKey {
                name: "controller".into(),
                public_key: signer.public().to_hex(),
            }],
        };
        for revision in [1, 3, u64::MAX - 1] {
            let first = set(revision);
            let record = Signed::sign(&signer, &first).unwrap();
            assert_eq!(verify_controller_set(&record, None).unwrap(), first);
        }
        let stored = set(1);
        for (revision, message) in [
            (0, "controller set revision must be at least 1"),
            (
                u64::MAX,
                "controller set revision must be less than u64::MAX",
            ),
        ] {
            let record = Signed::sign(&signer, &set(revision)).unwrap();
            for previous in [None, Some(&stored)] {
                let error = verify_controller_set(&record, previous).unwrap_err();
                assert_eq!(error.to_string(), message);
            }
        }
    }

    #[test]
    fn controller_sets_advance_only_through_their_members() {
        let first = Key::from_seed(&[1; 32]).unwrap();
        let second = Key::from_seed(&[2; 32]).unwrap();
        let stranger = Key::from_seed(&[9; 32]).unwrap();
        let key = |k: &Key, name: &str| ControllerKey {
            name: name.into(),
            public_key: k.public().to_hex(),
        };
        let revision1 = ControllerSet {
            revision: 1,
            keys: vec![key(&first, "first")],
        };
        // The first record must list its own signer.
        let bad = Signed::sign(&stranger, &revision1).unwrap();
        assert!(verify_controller_set(&bad, None).is_err());
        let record1 = Signed::sign(&first, &revision1).unwrap();
        let stored = verify_controller_set(&record1, None).unwrap();
        let revision2 = ControllerSet {
            revision: 2,
            keys: vec![key(&first, "first"), key(&second, "second")],
        };
        // Only a member of the stored set advances it, and only to a higher revision.
        assert!(
            verify_controller_set(&Signed::sign(&second, &revision2).unwrap(), Some(&stored))
                .is_err()
        );
        let stored =
            verify_controller_set(&Signed::sign(&first, &revision2).unwrap(), Some(&stored))
                .unwrap();
        let revision3 = ControllerSet {
            revision: 3,
            keys: vec![key(&second, "second")],
        };
        let stored =
            verify_controller_set(&Signed::sign(&second, &revision3).unwrap(), Some(&stored))
                .unwrap();
        // A removed controller cannot produce an accepted record, whatever list it carries.
        let revision4 = ControllerSet {
            revision: 4,
            keys: vec![key(&first, "first")],
        };
        assert!(
            verify_controller_set(&Signed::sign(&first, &revision4).unwrap(), Some(&stored))
                .is_err()
        );
        assert!(
            verify_controller_set(&Signed::sign(&second, &revision3).unwrap(), Some(&stored))
                .is_err()
        );
    }
}
