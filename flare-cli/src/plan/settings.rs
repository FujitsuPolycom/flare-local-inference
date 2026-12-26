/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Report the resolved options without serializing credentials or local paths.

use super::{Configuration, Run};
use clap::{ArgMatches, parser::ValueSource};
use flare_helios::{
    core::cache::{Entry, Root},
    offload::GATED_BACKGROUND_BATCH_BYTES,
    runtime_core::LoadOptions,
};
use serde::Serialize;
use std::{collections::BTreeMap, time::Duration};

#[derive(Serialize)]
pub(super) struct Source {
    pub version: Option<String>,
    pub repository: Option<String>,
    pub revision: Option<String>,
    pub commit: Option<String>,
    pub cached_tp_sizes: Vec<u32>,
    pub publisher: String,
    pub verified_weights: bool,
}

impl Source {
    pub fn read(args: &Run, lease: Option<&Entry>, publisher: &str) -> Self {
        // Origin details are optional for imported cores and older cache entries.
        let installed = lease.and_then(|entry| {
            let root = crate::cache_support::model_root(args.hub.core_cache.as_deref()).ok()?;
            let store = Root::open(root).ok()?;
            flare::hub::InstalledHubCore::read(&store, entry, Vec::new())
                .ok()
                .flatten()
        });
        let origin = installed.as_ref();
        Self {
            version: lease.map(|e| e.id().to_owned()),
            repository: origin.map(|o| o.repository().to_owned()),
            revision: origin.map(|o| o.revision().to_owned()),
            commit: origin.map(|o| o.commit().to_owned()),
            cached_tp_sizes: origin
                .map(|o| o.tensor_parallel_sizes().to_vec())
                .unwrap_or_default(),
            publisher: publisher.to_owned(),
            verified_weights: args.verify_weights,
        }
    }
}

#[derive(Serialize)]
pub(super) struct PrefixCache {
    pub enabled: bool,
    pub memory_bytes: Option<u64>,
    pub disk: bool,
    pub disk_limit_bytes: Option<u64>,
    pub pool: bool,
    pub pool_only_capture_buffer: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub identity_override: Option<String>,
    pub background_batch_bytes: usize,
    pub compression: String,
    pub drain_on_shutdown: String,
    pub max_age: String,
}

fn duration(value: Duration) -> String {
    match value {
        Duration::ZERO => "off".into(),
        Duration::MAX => "unlimited".into(),
        d => format!("{}s", d.as_secs_f64()),
    }
}

impl From<&LoadOptions> for PrefixCache {
    fn from(options: &LoadOptions) -> Self {
        let cfg = &options.prefix_cache;
        Self {
            enabled: cfg.enabled(),
            memory_bytes: cfg.memory_bytes,
            disk: cfg.disk.is_some() && cfg.disk_limit != Some(0),
            disk_limit_bytes: cfg.disk_limit,
            pool: cfg.pool.is_some(),
            pool_only_capture_buffer: cfg.pool_only_uses_capture_buffer(),
            identity_override: cfg.identity_override.clone(),
            background_batch_bytes: options
                .prefix_cache_background_batch_bytes
                .unwrap_or(GATED_BACKGROUND_BATCH_BYTES),
            compression: cfg.compression.to_string(),
            drain_on_shutdown: duration(cfg.drain_on_shutdown),
            max_age: duration(cfg.max_age),
        }
    }
}

pub(super) type Sources = BTreeMap<&'static str, &'static str>;

/// Clap retains explicit arguments even when their values match the defaults.
/// The remaining optional values have already been merged by Configuration.
pub(super) fn sources(args: &Run, config: &Configuration, matches: &ArgMatches) -> Sources {
    let cli = |id| matches.value_source(id) == Some(ValueSource::CommandLine);
    let mut result = Sources::new();
    for (id, configured, fallback) in [
        ("deployment", false, "auto"),
        (
            "tensor_parallel",
            false,
            if args.deployment.is_some() {
                "deployment"
            } else if args.gpus.is_empty() {
                "auto"
            } else {
                "gpus"
            },
        ),
        ("gpus", false, "auto"),
        ("host", config.server.host.is_some(), "default"),
        ("port", config.server.port.is_some(), "default"),
        (
            "served_model_name",
            args.server.served_model_name.is_some(),
            "core",
        ),
        (
            "scheduler_policy",
            config
                .server
                .scheduler_policy
                .as_ref()
                .is_some_and(|s| !s.trim().is_empty()),
            "default",
        ),
        ("max_concurrency", args.max_concurrency.is_some(), "auto"),
        (
            "memory_limit",
            args.server.config_memory_limit.is_some(),
            "default",
        ),
        ("pool_vram", args.pool_vram.is_some(), "auto"),
        ("pool_ram", args.pool_ram.is_some(), "auto"),
        (
            "kv_cache_limit",
            config
                .memory
                .kv_cache_limit
                .as_ref()
                .is_some_and(|s| !s.trim().is_empty()),
            "auto",
        ),
        ("kv_cache_extend", args.kv_cache_extend.is_some(), "auto"),
        (
            "embedding_table_storage",
            args.embedding_table_storage.is_some(),
            "auto",
        ),
        ("embedding_table_cache_size", false, "auto"),
        ("embedding_table_workers", false, "auto"),
        (
            "embedding_table_share_directory",
            args.embedding_table_share_from_config,
            "default",
        ),
        ("embedding_table_resident_scales", false, "auto"),
        ("no_embedding_table_prefetch", false, "auto"),
        (
            "prefix_cache_background_batch_bytes",
            args.prefix_cache_background_batch_bytes.is_some(),
            "default",
        ),
        (
            "prefix_cache_memory",
            args.prefix_cache_memory.is_some(),
            "default",
        ),
        (
            "prefix_cache_disk",
            args.prefix_cache_disk.is_some(),
            "default",
        ),
        (
            "prefix_cache_disk_limit",
            args.prefix_cache_disk_limit.is_some(),
            "default",
        ),
        (
            "prefix_cache_pool",
            args.prefix_cache_pool.is_some(),
            "default",
        ),
        ("prefix_cache_identity", false, "default"),
        (
            "prefix_cache_drain_on_shutdown",
            args.prefix_cache_drain_on_shutdown.is_some(),
            "default",
        ),
        (
            "prefix_cache_max_age",
            args.prefix_cache_max_age.is_some(),
            "default",
        ),
        (
            "lossless_kv_compression",
            args.lossless_kv_compression.is_some(),
            "default",
        ),
        ("mtp_draft_tokens", false, "core"),
        ("mtp_adaptive_verification", false, "core"),
        (
            "sleep_on_idle",
            args.server.sleep_on_idle_from_config,
            "default",
        ),
        (
            "sleep_on_idle_level",
            args.server.sleep_on_idle_level.is_some(),
            "auto",
        ),
        (
            "wake_on_request",
            args.server.wake_on_request_from_config,
            "auto",
        ),
    ] {
        let opposite = match id {
            "wake_on_request" => Some("no_wake_on_request"),
            "embedding_table_share_directory" => Some("no_embedding_table_share_directory"),
            "embedding_table_resident_scales" => Some("no_embedding_table_resident_scales"),
            "mtp_adaptive_verification" => Some("no_mtp_adaptive_verification"),
            _ => None,
        };
        let source = if cli(id) || opposite.is_some_and(cli) {
            "cli"
        } else if configured {
            "config"
        } else {
            fallback
        };
        result.insert(id, source);
    }
    result
}
