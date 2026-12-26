/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{Estimates, Plan};
use flare_helios::core::progress::format_bytes;
use std::fmt;

fn bytes(value: Option<u64>) -> String {
    value.map_or_else(|| "at load".into(), format_bytes)
}

fn switch(value: bool) -> &'static str {
    if value { "on" } else { "off" }
}

impl fmt::Display for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{} · TP {}", self.model, self.tensor_parallel)?;
        if let Some(alias) = &self.served_model_name {
            writeln!(f, "Alias        {alias}")?;
        }
        let source = &self.source;
        let version = source.version.as_deref().unwrap_or("local core");
        let verified = if source.verified_weights {
            "metadata and weights"
        } else {
            "metadata"
        };
        writeln!(
            f,
            "Core         {version} · {} · {verified} verified",
            source.publisher
        )?;
        if let (Some(repo), Some(rev), Some(commit)) =
            (&source.repository, &source.revision, &source.commit)
        {
            writeln!(
                f,
                "Cached Hub   {repo}@{rev} · {commit} · TP {:?}",
                source.cached_tp_sizes
            )?;
        }
        if let Some(id) = &self.deployment {
            let reason = self
                .deployment_candidates
                .iter()
                .find(|d| d.outcome == "selected")
                .map_or("pinned", |d| d.reason.as_str());
            writeln!(
                f,
                "Deployment   {id} ({}) · {reason}",
                self.mode.unwrap_or_default()
            )?;
        }
        for d in self
            .deployment_candidates
            .iter()
            .filter(|d| d.outcome != "selected")
        {
            let reason = d
                .reason
                .strip_prefix(&d.deployment)
                .and_then(|r| r.strip_prefix(": "))
                .unwrap_or(&d.reason);
            writeln!(
                f,
                "             {} {} (TP {}, {}) · {reason}",
                d.outcome, d.deployment, d.tensor_parallel, d.mode
            )?;
        }
        write!(
            f,
            "Placement    {} · {} {} probed",
            self.placement,
            self.visible_gpu_count,
            if self.visible_gpu_count == 1 {
                "GPU"
            } else {
                "GPUs"
            }
        )?;
        if let Some(linked) = self.used_nvlink_clique {
            write!(f, " · NVLink clique {}", switch(linked))?;
        }
        writeln!(f)?;
        for (i, r) in self.ranks.iter().enumerate() {
            let [major, minor] = r.architecture;
            let kind = if r.integrated {
                "unified memory"
            } else {
                "VRAM"
            };
            writeln!(
                f,
                "Rank {i}       GPU {} · SM{major}{minor} · {} free of {} {kind}",
                r.gpu,
                format_bytes(r.free_bytes),
                format_bytes(r.total_bytes)
            )?;
        }
        if let Some(host) = self.host_ram_bytes
            && self.ranks.iter().any(|r| !r.integrated)
        {
            writeln!(
                f,
                "Host RAM     {} free of {}",
                format_bytes(host.free),
                format_bytes(host.total)
            )?;
        }
        writeln!(f, "\nServing")?;
        writeln!(
            f,
            "Server       {} · {} scheduler",
            self.bind, self.scheduler_policy
        )?;
        writeln!(
            f,
            "Context      {} tokens · prefill chunk {} {}",
            self.max_sequence_tokens,
            self.prefill_chunk_tokens,
            if self.prefill_chunk_tokens == 1 {
                "token"
            } else {
                "tokens"
            }
        )?;
        write!(f, "Idle sleep   ")?;
        match (self.sleep_on_idle_seconds, self.effective_sleep_level) {
            (Some(secs), Some(level)) => {
                write!(f, "{secs}s · level {} ({level})", self.sleep_on_idle_level)?
            }
            _ => write!(f, "off")?,
        }
        writeln!(
            f,
            " · wake on request {}",
            if self.wake_on_request {
                "enabled"
            } else {
                "disabled"
            }
        )?;
        let prefix = &self.prefix_cache;
        write!(f, "Prefix cache offload {}", switch(prefix.enabled))?;
        if prefix.enabled {
            write!(
                f,
                " · RAM {} · disk {} · pool {} · compression {}",
                format_bytes(prefix.memory_bytes.unwrap_or(0)),
                if prefix.disk {
                    prefix.disk_limit_bytes.map_or("auto".into(), format_bytes)
                } else {
                    "off".into()
                },
                switch(prefix.pool),
                prefix.compression
            )?;
            write!(
                f,
                "\n             background batch {} · drain {} · max age {}",
                format_bytes(prefix.background_batch_bytes as u64),
                prefix.drain_on_shutdown,
                prefix.max_age
            )?;
            if prefix.pool_only_capture_buffer {
                write!(f, " · private pool capture buffer")?;
            }
            if let Some(identity) = &prefix.identity_override {
                write!(f, "\n             identity override {identity}")?;
            }
        }
        writeln!(f)?;
        for (source, label) in [("cli", "CLI         "), ("config", "Config      ")] {
            let keys: Vec<_> = self
                .setting_sources
                .iter()
                .filter_map(|(&key, &value)| (value == source).then_some(key))
                .collect();
            if !keys.is_empty() {
                writeln!(f, "{label} {}", keys.join(", "))?;
            }
        }

        writeln!(f, "\nMemory budget")?;
        writeln!(
            f,
            "Limits       memory {} · pool VRAM {} · pool RAM {}",
            self.memory_limit.as_deref().unwrap_or("default"),
            self.pool_vram.as_deref().unwrap_or("auto"),
            self.pool_ram.as_deref().unwrap_or("auto")
        )?;
        if let Some(estimates) = &self.estimates {
            let m = &estimates.memory;
            writeln!(
                f,
                "Reserves     {} headroom · {} host reserve · {} host inputs",
                format_bytes(m.device_headroom_bytes),
                format_bytes(m.host_reserve_bytes),
                format_bytes(m.input_host_bytes)
            )?;
            if m.prefix_host_bytes > 0 || m.prefix_device_bytes_per_rank > 0 {
                writeln!(
                    f,
                    "Prefix cache {} host · {} device per rank",
                    format_bytes(m.prefix_host_bytes),
                    format_bytes(m.prefix_device_bytes_per_rank)
                )?;
            }
        }
        for (i, r) in self.ranks.iter().enumerate() {
            write!(
                f,
                "Rank {i}       {} fixed on device",
                format_bytes(r.fixed_device_bytes)
            )?;
            if let Some(v) = r.fixed_mapped_host_bytes.filter(|&v| v > 0) {
                write!(f, " · {} mapped host", format_bytes(v))?;
            }
            if let Some(rank) = self.estimates.as_ref().and_then(|e| e.cache.ranks.get(i)) {
                write!(
                    f,
                    " · {} context overhead",
                    format_bytes(rank.context_overhead_bytes)
                )?;
            }
            if let Some(v) = r.occupied_limit_bytes {
                write!(f, " · {} cap", format_bytes(v))?;
            }
            if let Some(v) = r.estimated_cache_and_pool_bytes {
                write!(f, " · {} for caches and pools", format_bytes(v))?;
            }
            writeln!(f)?;
        }
        if let Some(e) = &self.estimates {
            writeln!(f, "\nEstimates before graph upload")?;
            let selection = if self.requested_concurrency.is_some() {
                "configured"
            } else {
                "auto"
            };
            writeln!(
                f,
                "Concurrency  {} ({selection}, prepared maximum {})",
                e.concurrency,
                self.prepared_concurrency.unwrap_or_default()
            )?;
            if let Some(reason) = &e.concurrency_reason {
                writeln!(f, "             Next larger batch rejected · {reason}")?;
            }
            e.write_cache(f, &self.kv_cache_limit, &self.kv_cache_extend)?;
            e.write_embeddings(f, self.embedding_table_storage)?;
            writeln!(
                f,
                "\nGraph upload and live memory availability can change these estimates."
            )?;
        } else {
            writeln!(f, "Legacy core · cache and pool estimates unavailable")?;
        }
        Ok(())
    }
}

impl Estimates {
    fn write_cache(&self, f: &mut fmt::Formatter<'_>, limit: &str, extension: &str) -> fmt::Result {
        if let Some(spec) = &self.speculation {
            if spec.enabled {
                let verification = spec
                    .fixed_width
                    .map_or("adaptive".into(), |w| format!("fixed width {w}"));
                writeln!(
                    f,
                    "Speculation  MTP · up to {} of {} drafts · {verification} · eligible widths {} · {} verification tokens",
                    spec.draft_tokens,
                    spec.maximum_draft_tokens,
                    spec.eligible_widths
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(", "),
                    spec.selected_token_capacity
                )?;
            } else {
                writeln!(
                    f,
                    "Speculation  MTP off · captured maximum {} drafts",
                    spec.maximum_draft_tokens
                )?;
            }
        }
        writeln!(
            f,
            "State rows   {} for execution · {} for snapshots (aliased)",
            self.cache.execution_rows, self.cache.snapshot_rows
        )?;
        if let Some(mode) = &self.effective_kv_limit {
            write!(f, "KV limit     {limit}")?;
            if mode != limit {
                write!(f, " ({mode})")?;
            }
            if let Some(n) = self.kv_ceiling_tokens {
                write!(f, " · ceiling {n} tokens")?;
            }
            if let Some(n) = self.kv_extent_tokens {
                write!(f, " · prepared extent {n} tokens")?;
            }
            if let Some(n) = self.preferred_kv_tokens {
                write!(f, " · preference {n} tokens")?;
            }
            writeln!(f)?;
            writeln!(
                f,
                "KV pages     {} logical / {} physical tokens · {} draft pages per request",
                self.logical_page_tokens, self.physical_page_tokens, self.draft_pages_per_request
            )?;
            writeln!(
                f,
                "Device KV    {} tokens shared · minimum {} tokens",
                self.device_kv_tokens, self.minimum_kv_tokens
            )?;
            write!(
                f,
                "Extension    {extension} · {}",
                self.effective_kv_extension
            )?;
            if let Some(n) = self.host_kv_floor_tokens {
                write!(f, " · target floor {n} tokens")?;
            }
            if self.host_kv_tokens > 0 {
                write!(
                    f,
                    " · {} extra tokens ({})",
                    self.host_kv_tokens,
                    format_bytes(self.memory.host_kv_bytes)
                )?;
            }
            writeln!(f)?;
        } else {
            writeln!(f, "Device KV    none")?;
        }
        if self.cache.device_pools.is_empty() {
            writeln!(f, "Device pools none")?;
        }
        for pool in &self.cache.device_pools {
            writeln!(
                f,
                "Device pool  {} · {} per rank · min {} · max {}",
                pool.name,
                format_bytes(pool.bytes),
                format_bytes(pool.minimum_bytes),
                format_bytes(pool.maximum_bytes)
            )?;
        }
        if let Some(n) = self.memory.async_host_pool_budget_bytes {
            writeln!(
                f,
                "Host budget  {} available for async transfers",
                format_bytes(n)
            )?;
        }
        for (i, rank) in self.cache.ranks.iter().enumerate() {
            writeln!(
                f,
                "Rank {i}       {} KV · {} execution state",
                format_bytes(rank.kv_bytes),
                format_bytes(rank.state_bytes)
            )?;
            if rank.async_device_reserve_bytes > 0 {
                writeln!(
                    f,
                    "             {} host pool (cap {}) · {} bounce buffers · {} async device reserve",
                    format_bytes(rank.host_pool_bytes),
                    format_bytes(rank.host_pool_cap_bytes),
                    format_bytes(rank.bounce_bytes),
                    format_bytes(rank.async_device_reserve_bytes)
                )?;
            }
        }
        Ok(())
    }

    fn write_embeddings(&self, f: &mut fmt::Formatter<'_>, requested: &str) -> fmt::Result {
        let Some(storage) = self.embedding_storage else {
            return Ok(());
        };
        writeln!(
            f,
            "Embeddings   {requested} ({storage}) · {} host allocation · {} cache",
            bytes(self.memory.embedding_host_bytes),
            bytes(self.embedding_cache_bytes)
        )?;
        write!(
            f,
            "             {} for full RAM placement · {} available",
            bytes(self.memory.embedding_full_ram_bytes),
            bytes(self.memory.embedding_budget_bytes)
        )?;
        if let Some(priority) = self.memory.unified_kv_priority_bytes {
            write!(f, " after {} KV priority", format_bytes(priority))?;
        }
        writeln!(f)?;
        if let Some(promotion) = self.memory.embedding_promotion {
            write!(
                f,
                "             {} of {} tables in RAM ({}) · {} staging · {} prefetch queue",
                promotion.resident_tables,
                promotion.total_tables,
                bytes(self.memory.embedding_resident_bytes),
                bytes(self.memory.embedding_staging_bytes),
                bytes(self.memory.embedding_prefetch_queue_bytes)
            )?;
            if let Some(next) = promotion.next_promotion_bytes {
                write!(
                    f,
                    "\n             next table at {} cache budget",
                    flare_helios::engram::format_promotion_threshold(next)
                )?;
            }
            writeln!(f)?;
        }
        if storage == "disk" {
            writeln!(
                f,
                "             resident scales {} · prefetch {} · deferred row cache {}",
                switch(self.embedding_resident_scales.unwrap_or(false)),
                switch(self.embedding_prefetch.unwrap_or(false)),
                switch(self.embedding_defer_row_cache.unwrap_or(false))
            )?;
        }
        Ok(())
    }
}
