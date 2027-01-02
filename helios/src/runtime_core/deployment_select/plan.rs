/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pre-context estimates for the deployment selected from authenticated metadata.

pub use super::DeploymentDecision;
use super::{DeploymentCapabilities, Feasibility, evaluate_memory};
use crate::Result;
use crate::runtime_core::{
    DeviceCapability, LoadOptions, MemorySnapshot, RankNeeds,
    format::{Core, invalid},
    memory, model, policy, protobuf, wire,
};
pub use crate::runtime_core::{
    memory::{CacheEstimate, DevicePoolEstimate, RankCacheEstimate},
    selection::SpeculationPlan,
};

/// The selected deployment and its adapted ranks remain owned by the verified core.
pub struct ServingProfile<'a> {
    pub contract: &'a wire::ServingContract,
    /// Automatic selection records each decision in preference order. Pinned cores skip it.
    pub candidates: &'a [DeploymentDecision],
    pub shared_ceiling: policy::SharedMemoryCeiling,
    pub ranks: Vec<RankNeeds>,
    pub deployment: Option<DeploymentCapabilities>,
    pub(in crate::runtime_core) cores: &'a [Core],
    pub(in crate::runtime_core) embedding_groups: Vec<model::EmbeddingGroup>,
}

/// Estimates use pre-context memory snapshots. Graph upload and host VMM support
/// determine the final physical cache capacities at load time.
#[derive(Debug)]
pub struct ServingEstimate {
    pub concurrency: u64,
    pub concurrency_reason: Option<String>,
    pub speculation: Option<SpeculationPlan>,
    pub memory: MemoryEstimate,
    pub cache: memory::CacheEstimate,
    pub kv_ceiling_pages: Option<u64>,
    pub kv_extent_pages: Option<u64>,
    pub draft_pages_per_request: u64,
    pub preferred_kv_tokens: Option<u64>,
    pub host_kv_floor_pages: Option<u64>,
    pub kv_limit: Option<String>,
    pub minimum_kv_pages: u64,
    pub host_kv_pages: u64,
    pub device_kv_pages: u64,
    pub cache_and_pool_bytes: Vec<u64>,
    pub embedding: Option<policy::ResolvedEmbeddingPlan>,
}

/// Headroom and host charges apply once per memory domain. Per-rank
/// workspace and transfer costs are accounted for separately.
#[derive(Debug, Default, serde::Serialize)]
pub struct MemoryEstimate {
    pub device_headroom_bytes: u64,
    pub host_reserve_bytes: u64,
    pub prefix_device_bytes_per_rank: u64,
    pub prefix_host_bytes: u64,
    pub input_host_bytes: u64,
    pub unified_kv_priority_bytes: Option<u64>,
    pub embedding_budget_bytes: Option<u64>,
    pub embedding_full_ram_bytes: Option<u64>,
    pub embedding_host_bytes: Option<u64>,
    pub embedding_resident_bytes: Option<u64>,
    pub embedding_staging_bytes: Option<u64>,
    pub embedding_prefetch_queue_bytes: Option<u64>,
    pub embedding_promotion: Option<crate::engram::EngramPromotionSummary>,
    pub async_host_pool_budget_bytes: Option<u64>,
    pub host_kv_bytes: u64,
}

#[derive(Default)]
pub(super) struct Budgets {
    pub prefix: memory::PrefixCachePlan,
    pub concurrency_reason: Option<String>,
    pub available: Vec<u64>,
    pub async_host: u64,
    pub unified: Option<UnifiedBudget>,
}

pub(super) struct UnifiedBudget {
    pub memory_class: policy::DeviceMemoryClass,
    pub memory: MemorySnapshot,
    pub fixed: u64,
    pub pools: u64,
    pub charged_embeddings: u64,
}

impl ServingProfile<'_> {
    pub fn validate_parameters(
        &self,
        overrides: &std::collections::BTreeMap<String, f32>,
    ) -> Result<()> {
        if !overrides.is_empty() {
            let contract = self
                .contract
                .model_contract
                .as_ref()
                .ok_or_else(|| invalid("core has no model contract"))?;
            let mut declared = protobuf::parse_core_parameter_declarations(contract)?;
            crate::model::contract::apply_core_parameter_defaults(&mut declared, overrides)
                .map_err(|error| invalid(error.to_string()))?;
        }
        Ok(())
    }

    /// Check the selected GPUs in rank order. Legacy cores expose fixed placement
    /// requirements but lack payload deployment profiles for pre-context sizing.
    pub fn estimate(
        &self,
        devices: &[DeviceCapability],
        host: MemorySnapshot,
        options: &LoadOptions,
    ) -> Result<Option<ServingEstimate>> {
        options.validate_limits(Some(self.contract.prefill_chunk_size))?;
        if devices.is_empty() || devices.len() != self.ranks.len() {
            return Err(invalid("model rank count must match selected devices"));
        }
        for (i, (device, rank)) in devices.iter().zip(&self.ranks).enumerate() {
            if device.architecture != rank.architecture {
                return Err(invalid(format!(
                    "rank {i} requires SM{}{}, selected GPU is SM{}{}",
                    rank.architecture[0],
                    rank.architecture[1],
                    device.architecture[0],
                    device.architecture[1]
                )));
            }
        }
        let integrated: Vec<_> = devices.iter().map(DeviceCapability::is_unified).collect();
        let host_class =
            policy::most_conservative_memory_class(devices.iter().map(|d| d.memory_class));
        let unified = integrated.contains(&true);
        if !options.embedding_table_share_from_config
            && let Some(reason) = options.embedding_share_requirement(unified)
        {
            return Err(invalid(reason));
        }
        let Some(cap) = &self.deployment else {
            return Ok(None);
        };
        if cap.cluster_world.is_some()
            || self.cores.len() != devices.len()
            || cap.ranks.len() != devices.len()
            || cap
                .ranks
                .iter()
                .enumerate()
                .any(|(i, r)| r.rank as usize != i)
        {
            return Err(invalid(
                "planning requires all ranks of a single-host deployment in order",
            ));
        }
        cap.check_requested_capabilities(options).map_err(invalid)?;
        let options = &LoadOptions {
            shared_ceiling: self.shared_ceiling.for_devices(devices),
            ..options.clone()
        };
        let (active, mut budgets) = cap.estimate_budgets(devices, host, options)?;
        let speculation = self
            .cores
            .first()
            .and_then(|c| c.execution.as_ref())
            .map(|execution| {
                let config = serde_json::json!({
                    "speculative_widths": self.contract.speculative_widths,
                    "speculative_fixed_width": self.contract.speculative_fixed_width,
                    "speculative_token_capacity": self.contract.speculative_token_capacity,
                    "speculative_proposal_source": self.contract.speculative_proposal_source,
                });
                options.speculation(execution, active as usize, &config)
            })
            .transpose()?;
        let totals: Vec<_> = devices.iter().map(|d| d.memory.total).collect();
        let (width, draft) = cap.cache_geometry(options);
        let logical = cap.logical_page_tokens;
        let ceiling = if cap.page_tokens == 0 {
            None
        } else {
            memory::page_ceiling_for_draft(
                options.kv_cache_limit,
                host_class,
                options.memory_limit,
                cap.max_sequence_tokens,
                active,
                logical,
                draft,
            )?
        };
        let minimum_kv_pages = if cap.page_tokens == 0 {
            0
        } else {
            memory::minimum_kv_pages(active, cap.page_tokens, ceiling)?
        };
        let explicit_consumers = self
            .contract
            .model_contract
            .as_ref()
            .and_then(|m| crate::engram::explicit_wire_consumers(&m.graphs));
        let (tokens, staging) = model::embedding_geometry(
            &self.embedding_groups,
            self.cores,
            explicit_consumers.as_ref(),
        )?;
        let (embedding, queues) = model::embedding_profile(
            &self.embedding_groups,
            cap.engram.has_scale_planes,
            staging,
            unified,
            options,
        )?;
        let resolve_tables = |plan| -> Result<_> {
            let base = memory::engram_host_plan_from_resolved(
                true,
                plan,
                embedding.weight_bytes,
                embedding.scale_bytes,
                staging,
                queues,
            )?;
            let (resolved, storage) = memory::refine_engram_plan(
                base,
                &self.embedding_groups,
                &tokens,
                unified,
                options,
            )?;
            Ok((resolved, storage.promotion))
        };
        let numeric_limit = options
            .memory_limit
            .and_then(crate::runtime_core::MemoryLimit::numeric);
        let mut detail = MemoryEstimate {
            device_headroom_bytes: memory::device_headroom(
                numeric_limit,
                cap.serving_headroom_bytes(),
            ),
            host_reserve_bytes: budgets.unified.as_ref().map_or(0, |shared| {
                memory::unified_reserve(shared.memory.total, true, numeric_limit.is_some())
            }),
            prefix_device_bytes_per_rank: budgets.prefix.device_bytes,
            prefix_host_bytes: budgets.prefix.offload_host,
            input_host_bytes: budgets
                .prefix
                .host_future
                .saturating_sub(budgets.prefix.offload_host),
            embedding_full_ram_bytes: embedding.has_tables.then(|| embedding.total_ram_bytes()),
            ..Default::default()
        };
        let mut tables = None;
        if let Some(shared) = &budgets.unified
            && cap.engram.has_tables
        {
            let priority = model::unified_kv_priority_bytes(
                self.cores,
                &integrated,
                shared.memory_class,
                options.memory_limit,
                options.kv_cache_limit,
                options.max_concurrency,
                active as usize,
                cap.max_sequence_tokens,
                logical,
                draft,
            );
            let plan = policy::plan_unified_memory(policy::UnifiedMemoryRequest {
                memory_class: shared.memory_class,
                memory: shared.memory,
                memory_limit: options.memory_limit,
                shared_ceiling: options.shared_ceiling,
                default_headroom: cap.serving_headroom_bytes(),
                fixed_model_bytes: shared.fixed,
                min_device_pool_bytes: shared.pools,
                kv_concurrency_context_bytes: priority,
                embedding,
                explicit_embedding_storage: options.embedding_table_storage,
                explicit_embedding_cache_bytes: options.embedding_table_cache_bytes,
                explicit_resident_scales: options.embedding_table_resident_scales,
                no_embedding_prefetch: options.no_embedding_table_prefetch,
            })
            .map_err(invalid)?;
            detail.unified_kv_priority_bytes = (priority != u64::MAX).then_some(priority);
            detail.embedding_budget_bytes = Some(plan.surplus_above_kv);
            let resolved = resolve_tables(plan.embedding)?;
            tables = Some(resolved);
            // The feasibility pass already charged mandatory embedding storage.
            let extra = resolved
                .0
                .total_bytes
                .saturating_sub(shared.charged_embeddings)
                .div_ceil(integrated.iter().filter(|&&i| i).count() as u64);
            for (available, &shared) in budgets.available.iter_mut().zip(&integrated) {
                if shared {
                    *available = available.saturating_sub(extra);
                }
            }
        }
        let extent = cap
            .ranks
            .iter()
            .flat_map(|r| &r.kv_planes)
            .map(|p| p.maximum)
            .min();
        let estimate_cache = |async_host, report: &mut memory::CacheEstimate| {
            memory::estimate_post_pool_vram_kv_pages(
                self.cores,
                &budgets.available,
                &totals,
                &integrated,
                active,
                width,
                cap.page_tokens,
                logical,
                minimum_kv_pages,
                ceiling,
                async_host,
                host.total,
                options,
                Some(report),
            )
        };
        let mut cache = memory::CacheEstimate::default();
        let mut device_kv_pages = estimate_cache(budgets.async_host, &mut cache)?;
        let mut host_kv_pages = 0;
        let mut host_kv_floor_pages = None;
        if !unified {
            let extent = extent.unwrap_or(0);
            let floor = if logical > 0 {
                policy::discrete_auto_kv_floor_pages(
                    cap.max_sequence_tokens,
                    logical,
                    draft,
                    active,
                    ceiling.map(|c| c.maximum),
                    extent,
                )
            } else {
                0
            };
            let spillable = memory::spillable_kv_bytes_per_page(self.cores);
            // A zero budget leaves only mandatory allocations, including explicit
            // cache and scale overrides even when the storage tier is automatic.
            if cap.engram.has_tables {
                let minimum = policy::resolve_auto_embedding_plan(
                    embedding,
                    0,
                    false,
                    options.embedding_table_storage,
                    options.embedding_table_cache_bytes,
                    options.embedding_table_resident_scales,
                    options.no_embedding_table_prefetch,
                );
                tables = Some(resolve_tables(minimum)?);
            }
            let reserved = tables.map_or(0, |(plan, _)| plan.total_bytes);
            let host_plan = |vram_kv_pages, async_host| {
                let request = policy::DiscreteHostMemoryRequest {
                    host_ram_free: host.free.saturating_sub(budgets.prefix.host_future),
                    host_ram_total: host.total,
                    apply_host_reserve: true,
                    wddm_non_local_budget: None,
                    fixed_mapped_host: cap
                        .ranks
                        .iter()
                        .fold(0u64, |sum, r| sum.saturating_add(r.fixed_mapped_host_bytes)),
                    local_ranks: devices.len() as u64,
                    vram_kv_pages,
                    kv_max_pages: ceiling.map_or(extent, |c| c.maximum.min(extent)),
                    page_width: logical,
                    kv_floor_pages: floor,
                    spillable_bytes_per_page_per_rank: spillable,
                    kv_extend_mode: options.kv_cache_extend,
                    // VMM granularity is known only after the driver opens the devices.
                    host_vmm_supported: logical > 0,
                    has_spillable_kv: memory::has_spillable_kv_plane(self.cores),
                    async_host_pool_wanted_bytes: memory::async_transfer_host_wanted_bytes(
                        self.cores,
                        &integrated,
                        async_host,
                        host.total,
                        options.pool_ram_limit,
                    ),
                    embedding,
                    explicit_embedding_storage: options.embedding_table_storage,
                    explicit_embedding_cache_bytes: options.embedding_table_cache_bytes,
                    explicit_resident_scales: options.embedding_table_resident_scales,
                    no_embedding_prefetch: options.no_embedding_table_prefetch,
                };
                policy::discrete_host_budgets(request, reserved)
            };
            let (mut plan, mut embedding_budget) = host_plan(device_kv_pages, budgets.async_host);
            detail.host_reserve_bytes = flare_selene::offload::host_reserve_bytes(host.total);
            if cap.has_async_transfers {
                let budget = if options.pool_ram_limit.is_none() {
                    plan.async_host_pool_budget_bytes.min(budgets.async_host)
                } else {
                    budgets.async_host
                };
                detail.async_host_pool_budget_bytes = Some(budget);
                if budget != budgets.async_host {
                    // A smaller pool needs fewer GPU page tables. Keep the loader's
                    // chosen pool limit fixed when accounting for the extra device pages.
                    device_kv_pages = estimate_cache(budget, &mut cache)?;
                    (plan, embedding_budget) = host_plan(device_kv_pages, budget);
                }
            }
            if cap.engram.has_tables {
                detail.embedding_budget_bytes = Some(embedding_budget);
                if options.embedding_table_storage.is_none() {
                    let candidate = resolve_tables(plan.embedding)?;
                    // Keep the mandatory plan if optional resident scales would
                    // displace an explicitly sized row cache.
                    if candidate.0.total_bytes <= embedding_budget {
                        tables = Some(candidate);
                    }
                }
            }
            if logical > 0 && options.kv_cache_extend == super::super::KvCacheExtend::Auto {
                host_kv_floor_pages = Some(floor);
            }
            host_kv_pages = plan.kv_extend_target_pages.saturating_sub(device_kv_pages);
            detail.host_kv_bytes = plan.kv_extend_host_bytes;
        }
        let tables = tables.map(|(resolved, promotion)| {
            detail.embedding_host_bytes = Some(resolved.total_bytes);
            detail.embedding_resident_bytes = Some(resolved.resident_bytes);
            detail.embedding_staging_bytes = Some(resolved.staging_bytes);
            detail.embedding_prefetch_queue_bytes = Some(resolved.prefetch_queue_bytes);
            detail.embedding_promotion = Some(promotion);
            policy::ResolvedEmbeddingPlan {
                storage: resolved.storage,
                resident_scales: resolved.resident_scales,
                prefetch_enabled: resolved.prefetch_enabled,
                defer_row_cache: resolved.defer_row_cache,
                cache_bytes: resolved.cache_bytes,
            }
        });
        for (rank, profile) in cache.ranks.iter_mut().zip(&cap.ranks) {
            rank.context_overhead_bytes =
                memory::pre_context_overhead_bytes(cap.architecture, profile.uses_tma);
        }
        Ok(Some(ServingEstimate {
            concurrency: active,
            concurrency_reason: budgets.concurrency_reason,
            speculation,
            memory: detail,
            cache,
            kv_ceiling_pages: ceiling.map(|p| p.maximum),
            kv_extent_pages: extent,
            preferred_kv_tokens: memory::preferred_kv_tokens(options, cap.has_device_pool),
            draft_pages_per_request: draft,
            host_kv_floor_pages,
            kv_limit: (cap.page_tokens != 0).then(|| {
                policy::effective_kv_limit_label(
                    options.kv_cache_limit,
                    host_class,
                    options.memory_limit,
                )
            }),
            minimum_kv_pages,
            device_kv_pages,
            host_kv_pages,
            cache_and_pool_bytes: budgets.available,
            embedding: tables,
        }))
    }
}

impl DeploymentCapabilities {
    fn estimate_budgets(
        &self,
        devices: &[DeviceCapability],
        host: MemorySnapshot,
        options: &LoadOptions,
    ) -> Result<(u64, Budgets)> {
        let mut trial = options.clone();
        let mut budgets = Budgets::default();
        let prepared = usize::try_from(self.max_active)
            .map_err(|_| invalid("prepared concurrency exceeds usize"))?;
        let host_class =
            policy::most_conservative_memory_class(devices.iter().map(|d| d.memory_class));
        let max = if options.max_concurrency.is_some() {
            options.active_slots(prepared)? as u64
        } else {
            let class_cap = policy::automatic_concurrency_ceiling(
                host_class,
                options.memory_limit,
                prepared as u64,
            );
            if class_cap < prepared as u64 {
                let effective_class = host_class.with_memory_limit(options.memory_limit);
                budgets.concurrency_reason = Some(format!(
                    "capped at {class_cap} of {prepared} for {effective_class} memory class"
                ));
            }
            class_cap
        };
        let min = if options.max_concurrency.is_some() {
            max
        } else {
            1
        };
        let (_, draft) = self.cache_geometry(options);
        let logical = self.logical_page_tokens;
        let virtual_pages = self
            .ranks
            .iter()
            .flat_map(|r| &r.kv_planes)
            .map(|p| p.maximum)
            .min()
            .unwrap_or(0);
        let any_unified = devices.iter().any(DeviceCapability::is_unified);
        for active in (min..=max).rev() {
            trial.max_concurrency = Some(active as usize);
            let enforce_stage1 = options.max_concurrency.is_none()
                && self.page_tokens > 0
                && logical > 0
                && policy::enforces_context_before_concurrency(options.kv_cache_limit, active);
            if active > min && enforce_stage1 {
                let ceiling = memory::page_ceiling_for_draft(
                    options.kv_cache_limit,
                    host_class,
                    options.memory_limit,
                    self.max_sequence_tokens,
                    active,
                    logical,
                    draft,
                )
                .ok()
                .flatten();
                let min_pages =
                    memory::minimum_kv_pages(active, self.page_tokens, ceiling).unwrap_or(0);
                let target_pages = policy::automatic_stage1_kv_target_pages(
                    options.kv_cache_limit,
                    self.has_device_pool,
                    options.pool_vram_limit.is_some(),
                    self.max_sequence_tokens,
                    active,
                    logical,
                    draft,
                    min_pages,
                    ceiling.map(|c| c.maximum),
                    virtual_pages,
                );
                let target_tokens = target_pages.saturating_mul(logical);
                let stage1_check = match options.kv_cache_extend {
                    crate::runtime_core::KvCacheExtend::Tokens(_) => {
                        memory::preferred_kv_tokens(options, self.has_device_pool)
                            .map(|tokens| (Some(tokens), None))
                    }
                    crate::runtime_core::KvCacheExtend::Ram if !any_unified => {
                        let preferred = memory::preferred_kv_tokens(options, self.has_device_pool);
                        let host_target = std::num::NonZeroU64::new(target_tokens);
                        (preferred.is_some() || host_target.is_some())
                            .then_some((preferred, host_target))
                    }
                    crate::runtime_core::KvCacheExtend::Ram => None,
                    crate::runtime_core::KvCacheExtend::Off
                    | crate::runtime_core::KvCacheExtend::Auto => {
                        Some((Some(target_tokens), None))
                    }
                };
                if let Some((preferred, host_target)) = stage1_check
                    && let Feasibility::Infeasible { reason, .. } = evaluate_memory(
                        self,
                        devices,
                        host,
                        None,
                        &trial,
                        preferred,
                        host_target,
                        None,
                    )?
                {
                    budgets.concurrency_reason = Some(format!(
                        "{active} requests with full-context KV target: {reason}"
                    ));
                    continue;
                }
            }
            match evaluate_memory(
                self,
                devices,
                host,
                None,
                &trial,
                None,
                None,
                Some(&mut budgets),
            )? {
                Feasibility::Feasible => return Ok((active, budgets)),
                Feasibility::Infeasible { reason, .. } if active == min => {
                    return Err(invalid(reason));
                }
                Feasibility::Infeasible { reason, .. } => {
                    budgets.concurrency_reason = Some(format!("{active} requests: {reason}"));
                }
            }
        }
        unreachable!("the minimum concurrency returns its feasibility result")
    }
}
