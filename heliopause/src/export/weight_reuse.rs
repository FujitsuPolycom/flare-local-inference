/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Reuse signed weight payloads with compatible declared preparation layouts.

use std::collections::{BTreeMap, BTreeSet};

use helios_core::core::{cache, protection, reader, schema::wire as pwire};
use pyo3::{exceptions::PyValueError, prelude::*};
use serde::{Deserialize, Serialize};

use super::{
    CaptureRequest, RankOutput, Result, WeightPayloadGroup, WeightPayloadSourceSpan,
    WeightPayloadSources, invalid, weight_payload,
};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Source {
    #[serde(with = "envelope_base64")]
    envelope: Vec<u8>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    external_bodies: Vec<ExternalBodyEntry>,
    publishers: Vec<helios_core::runtime_core::Publisher>,
    #[serde(default)]
    preparation_manifest: Option<serde_json::Value>,
    #[serde(default)]
    rebuild_manifest: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct ExternalBodyEntry {
    sha256: String,
    #[serde(with = "envelope_base64")]
    bytes: Vec<u8>,
}

mod envelope_base64 {
    use base64::{Engine, display::Base64Display, engine::general_purpose::STANDARD};
    use serde::{Deserializer, Serializer, de};

    pub(super) fn serialize<S>(envelope: &[u8], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.collect_str(&Base64Display::new(envelope, &STANDARD))
    }

    pub(super) fn deserialize<'de, D>(deserializer: D) -> Result<Vec<u8>, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct EnvelopeVisitor;

        impl de::Visitor<'_> for EnvelopeVisitor {
            type Value = Vec<u8>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a base64-encoded signed weight envelope")
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                STANDARD.decode(value).map_err(E::custom)
            }
        }

        deserializer.deserialize_str(EnvelopeVisitor)
    }
}

#[pyclass(module = "flare_heliopause")]
pub(crate) struct NativeWeightSource {
    pub(crate) source: Source,
    // The entry's hardlinks retain all payloads without one open file per weight.
    _entry: cache::Entry,
}

#[pymethods]
impl NativeWeightSource {
    fn metadata(&self) -> PyResult<String> {
        serde_json::to_string(&self.source)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

#[pyfunction]
fn export_reuse_weights(
    py: Python<'_>,
    cache: String,
    model: String,
    profiles: String,
) -> PyResult<NativeWeightSource> {
    py.detach(|| open_source(std::path::Path::new(&cache), &model, &profiles))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ReusableWeightSummary {
    pub(crate) total_bytes: u64,
    pub(crate) engram_bytes: u64,
    pub(crate) rank_payloads: BTreeMap<u32, Vec<(String, u64)>>,
}

#[pyfunction]
#[pyo3(signature = (cache, model, world_size, architecture, preparation_manifest, profiles, rank=None))]
fn export_verified_reusable_weight_bytes(
    py: Python<'_>,
    cache: String,
    model: String,
    world_size: usize,
    architecture: Vec<i32>,
    preparation_manifest: String,
    profiles: String,
    rank: Option<u32>,
) -> PyResult<u64> {
    py.detach(|| {
        verified_reusable_weight_bytes(
            std::path::Path::new(&cache),
            &model,
            world_size,
            &architecture,
            &preparation_manifest,
            &profiles,
            rank,
        )
    })
    .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyfunction]
#[pyo3(signature = (cache, model, world_size, architecture, preparation_manifest, profiles, rank=None))]
fn export_verified_reusable_weight_summary(
    py: Python<'_>,
    cache: String,
    model: String,
    world_size: usize,
    architecture: Vec<i32>,
    preparation_manifest: String,
    profiles: String,
    rank: Option<u32>,
) -> PyResult<String> {
    let summary = py
        .detach(|| {
            verified_reusable_weight_summary(
                std::path::Path::new(&cache),
                &model,
                world_size,
                &architecture,
                &preparation_manifest,
                &profiles,
                rank,
            )
        })
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    serde_json::to_string(&summary).map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyfunction]
fn export_verified_planned_blob_bytes(
    py: Python<'_>,
    cache: String,
    planned_payloads: Vec<(String, u64)>,
) -> PyResult<u64> {
    py.detach(|| verified_planned_blob_bytes(std::path::Path::new(&cache), &planned_payloads))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

pub(crate) fn verified_planned_blob_bytes(
    cache: &std::path::Path,
    planned_payloads: &[(String, u64)],
) -> Result<u64> {
    if planned_payloads.is_empty() || !cache.join("blobs").is_dir() {
        return Ok(0);
    }
    let root = cache::Root::open(cache)?;
    let mut seen_ids = BTreeSet::new();
    let mut total = 0u64;
    for (raw_id, declared_nbytes) in planned_payloads {
        if *declared_nbytes == 0 {
            continue;
        }
        let Ok(id) = helios_core::core::PayloadId::parse(raw_id.trim()) else {
            continue;
        };
        if !seen_ids.insert(id) {
            continue;
        }
        let Ok(Some(object)) = root.payload(id) else {
            continue;
        };
        if object.length() == *declared_nbytes {
            total = total.saturating_add(*declared_nbytes);
        }
    }
    Ok(total)
}

fn is_target_layer_group(group: &str) -> bool {
    group
        .strip_prefix("layer-")
        .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

fn scoped_parameters(
    manifest: &super::wire::PreparationManifest,
    scope: i32,
) -> Vec<(&str, Option<&super::wire::PreparationValue>)> {
    manifest
        .parameters
        .iter()
        .filter(|p| p.scope == scope)
        .map(|p| (p.key.as_str(), p.value.as_ref()))
        .collect()
}

fn non_layer_weight_scope_differs(
    previous: &super::wire::PreparationManifest,
    expected: &super::wire::PreparationManifest,
) -> bool {
    let draft_scope = super::wire::PreparationParameterScope::DraftWeight as i32;
    let combine_scope = super::wire::PreparationParameterScope::Combine as i32;
    if scoped_parameters(previous, draft_scope) != scoped_parameters(expected, draft_scope)
        || scoped_parameters(previous, combine_scope) != scoped_parameters(expected, combine_scope)
    {
        return true;
    }
    for key in [
        "speculation.method",
        "speculation.vocabulary_parallel_sampling",
    ] {
        let prev_value = previous
            .parameters
            .iter()
            .find(|p| p.key == key)
            .map(|p| &p.value);
        let exp_value = expected
            .parameters
            .iter()
            .find(|p| p.key == key)
            .map(|p| &p.value);
        if prev_value != exp_value {
            return true;
        }
    }
    false
}

fn pure_target_layer_payload_ids(rank: &pwire::RankBody) -> BTreeSet<Vec<u8>> {
    let Ok(Some(catalog)) = helios_core::core::prepared_weights::catalog(rank) else {
        return BTreeSet::new();
    };
    let mut layer_ranges: BTreeMap<&str, Vec<(u64, u64)>> = BTreeMap::new();
    let mut non_layer_ranges: BTreeMap<&str, Vec<(u64, u64)>> = BTreeMap::new();
    for view in &catalog.views {
        let Some(allocation) = rank.allocations.get(view.allocation as usize) else {
            return BTreeSet::new();
        };
        let Some(end) = view.offset.checked_add(view.nbytes) else {
            return BTreeSet::new();
        };
        if is_target_layer_group(&view.group) {
            layer_ranges
                .entry(allocation.name.as_str())
                .or_default()
                .push((view.offset, end));
        } else {
            non_layer_ranges
                .entry(allocation.name.as_str())
                .or_default()
                .push((view.offset, end));
        }
    }
    for ranges in layer_ranges.values_mut() {
        *ranges = super::reachability::merge_ranges(std::mem::take(ranges));
    }
    let mut candidate_ids = BTreeSet::new();
    let mut poisoned_ids = BTreeSet::new();
    for initializer in &rank.initializers {
        let Some(source) = initializer.source.as_ref() else {
            continue;
        };
        if source.role != pwire::PayloadRole::Weights as i32 {
            continue;
        }
        let Some(slice) = source.slice.as_ref() else {
            continue;
        };
        let start = initializer.destination_offset;
        let Some(end) = start.checked_add(slice.nbytes) else {
            poisoned_ids.insert(slice.payload_id.clone());
            continue;
        };
        let covered_by_layers = layer_ranges
            .get(initializer.allocation.as_str())
            .is_some_and(|ranges| {
                ranges
                    .iter()
                    .any(|&(r_start, r_end)| r_start <= start && end <= r_end)
            });
        let overlaps_non_layer = non_layer_ranges
            .get(initializer.allocation.as_str())
            .is_some_and(|ranges| {
                ranges
                    .iter()
                    .any(|&(r_start, r_end)| start < r_end && r_start < end)
            });
        if covered_by_layers && !overlaps_non_layer {
            candidate_ids.insert(slice.payload_id.clone());
        } else {
            poisoned_ids.insert(slice.payload_id.clone());
        }
    }
    for id in &poisoned_ids {
        candidate_ids.remove(id);
    }
    candidate_ids
}

pub(crate) fn verified_reusable_weight_bytes(
    cache: &std::path::Path,
    model: &str,
    world_size: usize,
    architecture: &[i32],
    preparation_manifest_json: &str,
    profiles: &str,
    rank: Option<u32>,
) -> Result<u64> {
    Ok(verified_reusable_weight_summary(
        cache,
        model,
        world_size,
        architecture,
        preparation_manifest_json,
        profiles,
        rank,
    )?
    .total_bytes)
}

#[allow(deprecated)]
pub(crate) fn verified_reusable_weight_summary(
    cache: &std::path::Path,
    model: &str,
    world_size: usize,
    architecture: &[i32],
    preparation_manifest_json: &str,
    profiles: &str,
    rank_filter: Option<u32>,
) -> Result<ReusableWeightSummary> {
    if world_size == 0 {
        return Err(invalid("world_size must be positive"));
    }
    if architecture.is_empty() {
        return Err(invalid("architecture must be non-empty"));
    }
    if let Some(target_rank) = rank_filter
        && target_rank as usize >= world_size
    {
        return Err(invalid("rank index exceeds world_size"));
    }
    let publishers = super::conversion::payload_publishers(profiles)?;
    let manifest_value: serde_json::Value = serde_json::from_str(preparation_manifest_json)?;
    let expected: super::wire::PreparationManifest =
        super::binding::message("PreparationManifest", &manifest_value)?;
    helios_core::runtime_core::validate_preparation_manifest(&expected)?;
    let model_key = cache::model_key(model)?;

    if publishers.is_empty() || !cache.join("models").join(&model_key).is_dir() {
        return Ok(ReusableWeightSummary::default());
    }
    let root = cache::Root::open(cache)?;
    let mut entry_ids = Vec::new();
    if let Some(default_id) = root.ref_entry(&model_key)? {
        entry_ids.push(default_id);
    }
    for version in root.versions(&model_key)? {
        if !entry_ids.contains(&version) {
            entry_ids.push(version);
        }
    }

    let mut best = ReusableWeightSummary::default();
    for entry_id in entry_ids {
        let Ok(entry) = root.entry(&model_key, &entry_id) else {
            continue;
        };
        let Ok(primary) = root.primary(&entry) else {
            continue;
        };
        let Ok(metadata) = reader::Metadata::open(&primary) else {
            continue;
        };
        let Ok(catalog) = protection::verify(
            &metadata.envelope,
            &publishers,
            protection::Selection::Catalog,
        ) else {
            continue;
        };
        if catalog.core().model_identity != model {
            continue;
        }

        for deployment in 0..catalog.deployment_count() {
            let Ok(body) = catalog.deployment_body(deployment) else {
                continue;
            };
            if body.tensor_parallel as usize != world_size || body.architecture != architecture {
                continue;
            }
            let Ok(Some(previous)) = helios_core::runtime_core::resolve_preparation(
                body.preparation.as_ref(),
                body.rebuild.as_ref(),
            ) else {
                continue;
            };
            if !helios_core::runtime_core::compatible_for_weight_reuse(previous.as_ref(), &expected)
            {
                continue;
            }
            let Ok(verified) = protection::verify(
                &metadata.envelope,
                &publishers,
                protection::Selection::Deployment {
                    deployment,
                    rank: rank_filter,
                },
            ) else {
                continue;
            };

            let restrict_to_target_layers =
                non_layer_weight_scope_differs(previous.as_ref(), &expected);
            let mut verified_ids = BTreeSet::new();
            let mut total_bytes = 0u64;
            let mut engram_bytes = 0u64;
            let mut rank_payloads: BTreeMap<u32, Vec<(String, u64)>> = BTreeMap::new();
            let mut rank_seen: BTreeMap<u32, BTreeSet<helios_core::core::PayloadId>> =
                BTreeMap::new();

            for rank_body in verified.ranks() {
                if rank_filter.is_some_and(|target| rank_body.rank != target) {
                    continue;
                }
                let allowed_layer_ids =
                    restrict_to_target_layers.then(|| pure_target_layer_payload_ids(rank_body));
                for initializer in &rank_body.initializers {
                    let Some(source) = initializer.source.as_ref() else {
                        continue;
                    };
                    // Only non-tuned stable weight payloads retain deterministic
                    // content-addressed digests on a fresh export without `--reuse-weights`.
                    if source.role != pwire::PayloadRole::Weights as i32 {
                        continue;
                    }
                    let Some(slice) = source.slice.as_ref() else {
                        continue;
                    };
                    if let Some(allowed) = &allowed_layer_ids
                        && !allowed.contains(&slice.payload_id)
                    {
                        continue;
                    }
                    let Ok(raw_id): std::result::Result<[u8; 32], _> =
                        slice.payload_id.as_slice().try_into()
                    else {
                        continue;
                    };
                    let Ok(declared_len) = verified.catalog().length(&slice.payload_id) else {
                        continue;
                    };
                    let id = helios_core::core::PayloadId::from_bytes(raw_id);
                    if rank_seen.entry(rank_body.rank).or_default().insert(id) {
                        rank_payloads
                            .entry(rank_body.rank)
                            .or_default()
                            .push((id.to_hex(), declared_len));
                    }
                    if verified_ids.insert(id)
                        && let Ok(Some(object)) = root.payload(id)
                        && object.length() == declared_len
                    {
                        total_bytes = total_bytes.saturating_add(declared_len);
                    }
                }
            }

            if let Some(engram) = verified.deployment().and_then(|dep| dep.engram.as_ref()) {
                let mut record_engram_use = |owner_rank: Option<u32>, source: &pwire::PayloadUse| {
                    if source.role != pwire::PayloadRole::Weights as i32 {
                        return;
                    }
                    let Some(slice) = source.slice.as_ref() else {
                        return;
                    };
                    let Ok(raw_id): std::result::Result<[u8; 32], _> =
                        slice.payload_id.as_slice().try_into()
                    else {
                        return;
                    };
                    let Ok(declared_len) = verified.catalog().length(&slice.payload_id) else {
                        return;
                    };
                    let id = helios_core::core::PayloadId::from_bytes(raw_id);
                    if let Some(r) = owner_rank
                        && rank_seen.entry(r).or_default().insert(id)
                    {
                        rank_payloads
                            .entry(r)
                            .or_default()
                            .push((id.to_hex(), declared_len));
                    }
                    if verified_ids.insert(id)
                        && let Ok(Some(object)) = root.payload(id)
                        && object.length() == declared_len
                    {
                        total_bytes = total_bytes.saturating_add(declared_len);
                        engram_bytes = engram_bytes.saturating_add(declared_len);
                    }
                };
                for table in &engram.tables {
                    if rank_filter.is_none() {
                        for source in table.weights.iter().chain(table.scales.iter()) {
                            record_engram_use(None, source);
                        }
                    }
                    for shard in &table.shards {
                        if rank_filter.is_none_or(|target| shard.rank == target) {
                            for source in shard.weights.iter().chain(shard.scales.iter()) {
                                record_engram_use(Some(shard.rank), source);
                            }
                        }
                    }
                }
            }

            let candidate = ReusableWeightSummary {
                total_bytes,
                engram_bytes,
                rank_payloads,
            };
            if candidate.total_bytes > best.total_bytes
                || (candidate.total_bytes == best.total_bytes
                    && candidate.rank_payloads.len() > best.rank_payloads.len())
            {
                best = candidate;
            }
        }
    }
    Ok(best)
}

pub(crate) fn open_source(
    cache: &std::path::Path,
    model: &str,
    profiles: &str,
) -> Result<NativeWeightSource> {
    let root = cache::Root::open(cache)?;
    let entry = root.resolve(&cache::model_key(&model)?)?.ok_or_else(|| {
        invalid(
            "--reuse-weights requires a cached default model version; export with weights first",
        )
    })?;
    let metadata = reader::Metadata::open(&root.primary(&entry)?)?;
    let publishers = super::conversion::payload_publishers(&profiles)?;
    let catalog = protection::verify_metadata(
        &metadata,
        &publishers,
        protection::Selection::Catalog,
    )?;
    if catalog.core().model_identity != model {
        return Err(invalid("cached weight source belongs to a different model"));
    }
    let mut payloads = BTreeSet::new();
    for deployment in 0..catalog.deployment_count() {
        let verified = protection::verify_metadata(
            &metadata,
            &publishers,
            protection::Selection::Deployment {
                deployment,
                rank: None,
            },
        )?;
        for rank in verified.ranks() {
            for initializer in &rank.initializers {
                let Some(source) = initializer
                    .source
                    .as_ref()
                    .filter(|source| is_weight(source.role))
                else {
                    continue;
                };
                let slice = source
                    .slice
                    .as_ref()
                    .ok_or_else(|| invalid("weight initializer has no payload slice"))?;
                if payloads.contains(&slice.payload_id) {
                    continue;
                }
                let id = helios_core::core::PayloadId::from_bytes(
                    slice.payload_id.as_slice().try_into()?,
                );
                let object = root.payload(id)?.ok_or_else(|| {
                    invalid(format!("--reuse-weights is missing cached payload {id}"))
                })?;
                if object.length() != verified.catalog().length(&slice.payload_id)? {
                    return Err(invalid(format!(
                        "cached weight payload {id} has a different length"
                    )));
                }
                payloads.insert(slice.payload_id.clone());
            }
        }
        if let Some(engram) = verified.deployment().and_then(|body| body.engram.as_ref()) {
            for source in engram_uses(engram) {
                let slice = source
                    .slice
                    .as_ref()
                    .ok_or_else(|| invalid("cached Engram plane has no slice"))?;
                let id = helios_core::core::PayloadId::from_bytes(
                    slice.payload_id.as_slice().try_into()?,
                );
                let object = root.payload(id)?.ok_or_else(|| {
                    invalid(format!(
                        "--reuse-weights is missing cached Engram payload {id}"
                    ))
                })?;
                if object.length() != verified.catalog().length(&slice.payload_id)? {
                    return Err(invalid("cached Engram payload has a different length"));
                }
                payloads.insert(slice.payload_id.clone());
            }
        }
    }
    if payloads.is_empty() {
        return Err(invalid(
            "--reuse-weights requires a cached model version containing weights",
        ));
    }
    let envelope_wire = protection::envelope(&metadata.envelope)?;
    let body_store = metadata.body_store();
    let mut external_bodies = Vec::new();
    for (sha256, stored_nbytes) in protection::external_body_refs(&envelope_wire)? {
        let bytes = body_store.read_body(&sha256, stored_nbytes)?;
        external_bodies.push(ExternalBodyEntry {
            sha256: helios_core::core::PayloadId::from_bytes(sha256).to_hex(),
            bytes,
        });
    }
    Ok(NativeWeightSource {
        source: Source {
            envelope: metadata.envelope,
            external_bodies,
            publishers,
            preparation_manifest: None,
            rebuild_manifest: None,
        },
        _entry: entry,
    })
}

fn is_weight(role: i32) -> bool {
    role == pwire::PayloadRole::Weights as i32 || role == pwire::PayloadRole::TunedWeights as i32
}

pub(crate) fn numeric_ranges(
    request: &CaptureRequest,
    allocations: &[super::Allocation],
) -> Result<Vec<(u64, u64)>> {
    if request.options.reuse_weights.is_none() {
        return Ok(Vec::new());
    }
    let declaration: weight_payload::WeightPayloadDeclaration = serde_json::from_value(
        request
            .weight_payload
            .clone()
            .ok_or_else(|| invalid("--reuse-weights requires semantic weight declarations"))?,
    )?;
    let owners = super::capture::weight_allocations(allocations);
    let addresses: BTreeMap<_, _> = owners
        .iter()
        .map(|owner| (owner.name.as_str(), owner.address))
        .collect();
    let catalog = weight_payload::extract(
        &declaration.into_request(owners.clone(), request.zero_ranges.clone()),
    )?;
    let mut ranges = Vec::new();
    for group in &catalog.groups {
        for span in &group.spans {
            let start = addresses[span.allocation.as_str()] + span.destination_offset;
            let end = start + span.nbytes;
            for &(numeric_start, numeric_end) in &request.numeric {
                let begin = start.max(numeric_start);
                let stop = end.min(numeric_end);
                if begin < stop {
                    ranges.push((begin, stop));
                }
            }
        }
    }
    Ok(super::reachability::merge_ranges(ranges))
}

#[allow(deprecated)]
fn expected_preparation(source: &Source) -> Result<super::wire::PreparationManifest> {
    match (&source.preparation_manifest, &source.rebuild_manifest) {
        (Some(_), Some(_)) => Err(invalid(
            "--reuse-weights cannot specify both preparation_manifest and deprecated rebuild_manifest",
        )),
        (Some(value), None) => {
            let manifest: super::wire::PreparationManifest =
                super::binding::message("PreparationManifest", value)?;
            helios_core::runtime_core::validate_preparation_manifest(&manifest)?;
            Ok(manifest)
        }
        (None, Some(value)) => {
            let legacy: super::wire::RebuildManifest =
                super::binding::message("RebuildManifest", value)?;
            Ok(helios_core::runtime_core::from_legacy_rebuild_manifest(
                &legacy,
            ))
        }
        (None, None) => Err(invalid(
            "--reuse-weights requires preparation input metadata",
        )),
    }
}

impl Source {
    pub(crate) fn engram(
        &self,
        request: &CaptureRequest,
        output: &RankOutput,
        data: &serde_json::Value,
    ) -> Result<pwire::Engram> {
        let verified = self.deployment(request, output)?;
        let previous = verified
            .deployment()
            .and_then(|body| body.engram.as_ref())
            .ok_or_else(|| invalid("--reuse-weights requires cached Engram embedding tables"))?;
        let mut metadata = data.clone();
        for table in metadata["tables"]
            .as_array_mut()
            .ok_or_else(|| invalid("Engram tables must be an array"))?
        {
            plane_lengths(table)?;
            if let Some(shards) = table
                .get_mut("shards")
                .and_then(|value| value.as_array_mut())
            {
                for shard in shards {
                    plane_lengths(shard)?;
                }
            }
        }
        let current: super::wire::Engram = super::binding::message("Engram", &metadata)?;
        rebind_engram(previous, &current)
    }

    pub(crate) fn groups(
        &self,
        request: &CaptureRequest,
        output: &RankOutput,
        catalog: &weight_payload::WeightPayloadCatalog,
        views: &WeightPayloadSources,
    ) -> Result<Vec<WeightPayloadGroup>> {
        let verified = self.deployment(request, output)?;
        map_groups(
            verified
                .rank(request.rank as u32)
                .ok_or_else(|| invalid("cached deployment lacks the preparation rank"))?,
            verified.catalog(),
            output,
            catalog,
            views,
        )
    }

    fn body_store(&self) -> Result<Option<std::sync::Arc<dyn protection::BodyStore>>> {
        if self.external_bodies.is_empty() {
            return Ok(None);
        }
        let mut entries = Vec::with_capacity(self.external_bodies.len());
        for entry in &self.external_bodies {
            let id = helios_core::core::PayloadId::parse(&entry.sha256)?;
            entries.push((*id.as_bytes(), entry.bytes.clone()));
        }
        Ok(Some(std::sync::Arc::new(
            protection::MemoryBodyStore::from_entries(entries),
        )))
    }

    #[allow(deprecated)]
    fn deployment(
        &self,
        request: &CaptureRequest,
        output: &RankOutput,
    ) -> Result<protection::VerifiedCore> {
        let expected = expected_preparation(self)?;
        let bodies = self.body_store()?;
        let shared = protection::verify_with_bodies(
            &self.envelope,
            bodies.clone(),
            &self.publishers,
            protection::Selection::Catalog,
        )?;
        for deployment in 0..shared.deployment_count() {
            let body = shared.deployment_body(deployment)?;
            if body.tensor_parallel as usize != request.world_size
                || body.architecture != output.index.ranks[0].architecture
            {
                continue;
            }
            let previous = helios_core::runtime_core::resolve_preparation(
                body.preparation.as_ref(),
                body.rebuild.as_ref(),
            )?
            .ok_or_else(|| invalid("cached deployment has no preparation input metadata"))?;
            if !helios_core::runtime_core::compatible_for_weight_reuse(previous.as_ref(), &expected)
            {
                return Err(invalid(
                    "--reuse-weights requires the same recipe, checkpoint revision, tensor-parallel size, and weight conversion settings",
                ));
            }
            return Ok(protection::verify_with_bodies(
                &self.envelope,
                bodies,
                &self.publishers,
                protection::Selection::Deployment {
                    deployment,
                    rank: Some(request.rank as u32),
                },
            )?);
        }
        Err(invalid(
            "--reuse-weights has no cached deployment with the requested architecture and tensor-parallel size",
        ))
    }
}

pub(crate) fn engram_uses(engram: &pwire::Engram) -> Vec<&pwire::PayloadUse> {
    engram
        .tables
        .iter()
        .flat_map(|table| {
            table.weights.iter().chain(table.scales.iter()).chain(
                table
                    .shards
                    .iter()
                    .flat_map(|shard| shard.weights.iter().chain(shard.scales.iter())),
            )
        })
        .collect()
}

fn plane_lengths(value: &mut serde_json::Value) -> Result<()> {
    for plane in ["weights", "scales"] {
        if let Some(parts) = value.get_mut(plane).filter(|parts| !parts.is_null()) {
            let sources: Vec<super::FileSource> = serde_json::from_value(parts.clone())?;
            let nbytes = sources.iter().try_fold(0u64, |sum, source| {
                sum.checked_add(source.nbytes)
                    .ok_or_else(|| invalid("Engram plane length overflow"))
            })?;
            *parts = serde_json::json!({"offset":0,"nbytes":nbytes});
        }
    }
    Ok(())
}

fn rebind_engram(previous: &pwire::Engram, current: &super::wire::Engram) -> Result<pwire::Engram> {
    if previous.token_map != current.token_map
        || previous.pad_token_id != current.pad_token_id
        || previous.compressed_vocabulary != current.compressed_vocabulary
        || previous.tables.len() != current.tables.len()
    {
        return Err(invalid(
            "Engram vocabulary or table catalog differs from the cached weights",
        ));
    }
    let plane = |old: &Option<pwire::PayloadUse>,
                 new: &Option<super::wire::Span>|
     -> Result<Option<pwire::PayloadUse>> {
        match (old, new) {
            (None, None) => Ok(None),
            (Some(old), Some(new))
                if old
                    .slice
                    .as_ref()
                    .is_some_and(|slice| slice.nbytes == new.nbytes) =>
            {
                Ok(Some(old.clone()))
            }
            _ => Err(invalid(
                "Engram weight or scale plane differs from the cached layout",
            )),
        }
    };
    let mut result = previous.clone();
    for (old, new) in result.tables.iter_mut().zip(&current.tables) {
        let hash_matches = match (&old.hash, &new.hash) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.method == b.method
                    && a.orders == b.orders
                    && a.multipliers == b.multipliers
                    && a.primes == b.primes
                    && a.offsets == b.offsets
            }
            _ => false,
        };
        if old.layer != new.layer
            || old.rows != new.rows
            || old.embedding_width != new.embedding_width
            || old.scale_block != new.scale_block
            || old.encoding != new.encoding
            || old.global_scale.to_bits() != new.global_scale.to_bits()
            || !hash_matches
            || old.shards.len() != new.shards.len()
        {
            return Err(invalid(
                "Engram embedding table geometry, encoding, or hashing differs from the cached weights",
            ));
        }
        old.weights = plane(&old.weights, &new.weights)?;
        old.scales = plane(&old.scales, &new.scales)?;
        for (old, new) in old.shards.iter_mut().zip(&new.shards) {
            if old.rank != new.rank || old.first_row != new.first_row || old.rows != new.rows {
                return Err(invalid(
                    "Engram embedding shard partition differs from the cached weights",
                ));
            }
            old.weights = plane(&old.weights, &new.weights)?;
            old.scales = plane(&old.scales, &new.scales)?;
        }
        old.weight_buffer = new.weight_buffer.clone();
        old.scale_buffer = new.scale_buffer.clone();
        old.hash_buffer = new.hash_buffer.clone();
        old.ready_event = new.ready_event.clone();
        old.request_buffer = new.request_buffer.clone();
        old.prefetch_buffer = new.prefetch_buffer.clone();
    }
    Ok(result)
}

fn map_groups(
    previous: &pwire::RankBody,
    payloads: &helios_core::core::schema::Catalog,
    output: &RankOutput,
    catalog: &weight_payload::WeightPayloadCatalog,
    views: &WeightPayloadSources,
) -> Result<Vec<WeightPayloadGroup>> {
    let bundle = &output.index.ranks[0];
    let rebuild = bundle
        .rebuild_weights
        .as_ref()
        .ok_or_else(|| invalid("--reuse-weights requires declared weight views"))?;
    let current = super::core::convert_prepared(rebuild, bundle, Some(views))?;
    let prior = helios_core::core::prepared_weights::catalog(previous)?.ok_or_else(|| {
        invalid("cached rank has no prepared weight catalog; export with weights first")
    })?;
    let old_views: BTreeMap<_, _> = prior
        .views
        .iter()
        .map(|view| (view.name.as_str(), view))
        .collect();
    // Every view in an allocation must preserve the same relative placement.
    // Allocation names and absolute addresses may change between preparations.
    let mut placements = BTreeMap::<String, (String, u64, u64)>::new();
    for view in &current.views {
        let old = old_views.get(view.name.as_str()).ok_or_else(|| {
            invalid(format!(
                "cached weights lack view {}; export with weights",
                view.name
            ))
        })?;
        let mut normalized = (*old).clone();
        normalized.allocation = view.allocation;
        normalized.offset = view.offset;
        if normalized != *view {
            return Err(invalid(format!(
                "weight view {} has a different layout or checkpoint mapping; export without --reuse-weights",
                view.name
            )));
        }
        let old_allocation = previous
            .allocations
            .get(old.allocation as usize)
            .ok_or_else(|| invalid("cached weight allocation is absent"))?;
        let allocation = &bundle.allocations[view.allocation as usize];
        let placement = (allocation.name.clone(), old.offset, view.offset);
        if let Some((name, old_origin, origin)) = placements.get(&old_allocation.name) {
            if name != &placement.0
                || i128::from(view.offset) - i128::from(old.offset)
                    != i128::from(*origin) - i128::from(*old_origin)
            {
                return Err(invalid(format!(
                    "weight allocation {} has a different relative layout; export without --reuse-weights",
                    old_allocation.name
                )));
            }
        } else {
            placements.insert(old_allocation.name.clone(), placement);
        }
    }
    // Publication coalesces adjacent initializers across owner spans. Coverage
    // merges those spans without changing their zero-elision boundaries.
    let coverage: Vec<_> = catalog
        .groups
        .iter()
        .map(|group| {
            let mut allocations = BTreeMap::<&str, Vec<(u64, u64)>>::new();
            for span in &group.spans {
                allocations.entry(&span.allocation).or_default().push((
                    span.destination_offset,
                    span.destination_offset + span.nbytes,
                ));
            }
            for ranges in allocations.values_mut() {
                *ranges = super::reachability::merge_ranges(std::mem::take(ranges));
            }
            (group, allocations)
        })
        .collect();
    let mut result = BTreeMap::<String, WeightPayloadGroup>::new();
    for initializer in &previous.initializers {
        let Some(source) = initializer
            .source
            .as_ref()
            .filter(|source| is_weight(source.role))
        else {
            continue;
        };
        let slice = source
            .slice
            .as_ref()
            .ok_or_else(|| invalid("cached weight initializer has no slice"))?;
        let Some((allocation, old_origin, origin)) = placements.get(&initializer.allocation) else {
            return Err(invalid(
                "cached weight allocation has no matching declared views",
            ));
        };
        let offset = i128::from(initializer.destination_offset) + i128::from(*origin)
            - i128::from(*old_origin);
        let offset = u64::try_from(offset)
            .map_err(|_| invalid("reused weight offset is outside its allocation"))?;
        let end = offset
            .checked_add(slice.nbytes)
            .ok_or_else(|| invalid("reused weight extent overflow"))?;
        let storage = if source.role == pwire::PayloadRole::TunedWeights as i32 {
            weight_payload::StorageClass::Tuned
        } else {
            weight_payload::StorageClass::Stable
        };
        let group = coverage.iter().find(|(group, allocations)| group.storage == storage &&
            allocations.get(allocation.as_str()).is_some_and(|ranges|
                ranges.iter().any(|&(start, stop)| start <= offset && end <= stop)))
            .map(|(group, _)| *group)
            .ok_or_else(|| invalid(format!(
                "rank {} cached {} weight initializer {}[{offset}..{end}] is not covered by one declared weight group; export with weights",
                previous.rank, storage.as_str(), allocation,
            )))?;
        let resolved = result
            .entry(group.name.clone())
            .or_insert_with(|| WeightPayloadGroup {
                name: group.name.clone(),
                storage: group.storage.as_str().to_string(),
                nbytes: 0,
                spans: Vec::new(),
                payload_id: slice.payload_id.clone(),
            });
        if resolved.payload_id != slice.payload_id {
            return Err(invalid(
                "cached weight group uses multiple payload objects; export with weights",
            ));
        }
        resolved.nbytes = payloads.length(&slice.payload_id)?;
        resolved.spans.push(WeightPayloadSourceSpan {
            allocation: allocation.clone(),
            destination_offset: offset,
            source_offset: slice.offset,
            nbytes: slice.nbytes,
        });
    }
    Ok(result.into_values().collect())
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(export_reuse_weights, module)?)?;
    module.add_function(wrap_pyfunction!(
        export_verified_reusable_weight_bytes,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        export_verified_reusable_weight_summary,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        export_verified_planned_blob_bytes,
        module
    )?)?;
    module.add_class::<NativeWeightSource>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        Source, verified_planned_blob_bytes, verified_reusable_weight_bytes,
        verified_reusable_weight_summary,
    };
    use crate::export::{
        FilePart, FileSource, RankOutput, WeightPayloadGroup, WeightPayloadSourceSpan,
        WeightPayloadSources, WeightPayloadView, core::publish_payload, protection, wire,
    };
    use helios_core::core::PayloadId;
    use helios_core::runtime_core::{
        compatible_for_weight_reuse, from_legacy_rebuild_manifest,
        wire::{RebuildManifest, RebuildSpeculation},
    };

    #[allow(deprecated)]
    fn legacy_compatible(previous: &RebuildManifest, expected: &RebuildManifest) -> bool {
        compatible_for_weight_reuse(
            &from_legacy_rebuild_manifest(previous),
            &from_legacy_rebuild_manifest(expected),
        )
    }

    #[test]
    #[allow(deprecated)]
    fn draft_body_quantization_must_match_for_weight_reuse() {
        let manifest = |value: Option<&str>| RebuildManifest {
            speculation: Some(RebuildSpeculation {
                draft_body_quantization: value.map(str::to_string),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(legacy_compatible(&manifest(None), &manifest(None)));
        assert!(legacy_compatible(
            &manifest(Some("mxfp8")),
            &manifest(Some("mxfp8"))
        ));
        for (previous, expected) in [(None, Some("mxfp8")), (Some("mxfp8"), None)] {
            assert!(!legacy_compatible(
                &manifest(previous),
                &manifest(expected)
            ));
        }
    }

    #[test]
    #[allow(deprecated)]
    fn weight_reuse_resolves_inherited_dflash_body_precision() {
        for (online, scope, equivalent) in [
            (true, "all", true),
            (true, "", true),
            (false, "all", false),
            (false, "", false),
            (true, "kda-input", false),
        ] {
            let implicit = RebuildManifest {
                online_mxfp8: online,
                online_mxfp8_scope: scope.into(),
                speculation: Some(RebuildSpeculation {
                    method: "dflash2".into(),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let mut explicit = implicit.clone();
            explicit
                .speculation
                .as_mut()
                .unwrap()
                .draft_body_quantization = Some("mxfp8".into());
            assert_eq!(legacy_compatible(&implicit, &explicit), equivalent);
            assert_eq!(legacy_compatible(&explicit, &implicit), equivalent);
            // Disabling drafts reuses only target views, whose compatibility is
            // validated independently of the unconsumed draft-body setting.
            let mut target_only = implicit.clone();
            target_only.speculation = None;
            assert!(legacy_compatible(&implicit, &target_only));
            assert!(legacy_compatible(&explicit, &target_only));
            assert!(!legacy_compatible(&target_only, &explicit));
        }
    }

    #[test]
    fn source_metadata_preserves_envelope_bytes() {
        let bytes: Vec<u8> = (0..=255).collect();
        for length in [0, 1, 2, 3, 255, 256] {
            let source = Source {
                envelope: bytes[..length].to_vec(),
                external_bodies: Vec::new(),
                publishers: Vec::new(),
                preparation_manifest: Some(serde_json::json!({"version":1,"recipe":"fixture"})),
                rebuild_manifest: None,
            };
            let json = serde_json::to_string(&source).unwrap();
            let metadata: serde_json::Value = serde_json::from_str(&json).unwrap();
            let encoded = metadata["envelope"].as_str().unwrap();
            assert_eq!(encoded.len(), length.div_ceil(3) * 4);
            let from_json: Source = serde_json::from_str(&json).unwrap();
            let from_value: Source = serde_json::from_value(metadata).unwrap();
            for restored in [from_json, from_value] {
                assert_eq!(restored.envelope, source.envelope);
                assert_eq!(restored.preparation_manifest, source.preparation_manifest);
            }
        }
    }

    #[test]
    fn source_metadata_uses_standard_padded_base64() {
        let source = Source {
            envelope: vec![0xfb, 0xff],
            external_bodies: Vec::new(),
            publishers: Vec::new(),
            preparation_manifest: None,
            rebuild_manifest: None,
        };
        let metadata = serde_json::to_value(&source).unwrap();
        assert_eq!(metadata["envelope"], "+/8=");
        let restored: Source = serde_json::from_value(metadata).unwrap();
        assert_eq!(restored.envelope, source.envelope);
    }

    #[test]
    fn source_metadata_rejects_invalid_envelope_encoding() {
        for envelope in [
            serde_json::json!("*"),
            serde_json::json!("+/8"),
            serde_json::json!("+/9="),
            serde_json::json!("+/8=\n"),
            serde_json::json!([251, 255]),
            serde_json::Value::Null,
        ] {
            let metadata = serde_json::json!({"envelope":envelope,"publishers":[]});
            assert!(
                serde_json::from_value::<Source>(metadata.clone()).is_err(),
                "{metadata}"
            );
        }
    }

    fn test_publisher() -> (protection::Publisher, String) {
        let signer = protection::Publisher::from_seed(
            &[13u8; 32],
            "local-development".into(),
            "local-development".into(),
            true,
            None,
        )
        .unwrap();
        let profiles = serde_json::to_string(&[serde_json::json!({
            "name": "local-development",
            "namespace": signer.namespace,
            "public_key": signer.public_key(),
            "development": true,
        })])
        .unwrap();
        (signer, profiles)
    }

    fn manifest_json(
        repo: &str,
        revision: &str,
        local_checkpoint: bool,
        has_draft: bool,
        language_model_only: bool,
        speculation_method: Option<&str>,
    ) -> (wire::PreparationManifest, String) {
        let mut params = vec![
            serde_json::json!({
                "key": "language_model_only",
                "scope": "PREPARATION_PARAMETER_SCOPE_COMBINE",
                "value": {"bool_value": language_model_only},
            }),
            serde_json::json!({
                "key": "online_mxfp8",
                "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT",
                "value": {"bool_value": false},
            }),
        ];
        if has_draft {
            params.push(serde_json::json!({
                "key": "speculation.has_draft",
                "scope": "PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT",
                "value": {"bool_value": true},
            }));
        }
        if let Some(method) = speculation_method {
            params.push(serde_json::json!({
                "key": "speculation.method",
                "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT",
                "value": {"string_value": method},
            }));
        }
        let value = serde_json::json!({
            "version": 1,
            "recipe": "fixture_model",
            "source_identity": "src-1",
            "checkpoint_repository": repo,
            "checkpoint_revision": revision,
            "local_checkpoint": local_checkpoint,
            "reproduction_args": ["ignition", "export", "fixture-300b"],
            "parameters": params,
        });
        let proto_manifest: wire::PreparationManifest =
            crate::export::binding::message("PreparationManifest", &value).unwrap();
        (proto_manifest, serde_json::to_string(&value).unwrap())
    }

    fn build_rank_output(
        src_dir: &std::path::Path,
        rank: usize,
        model_id: &str,
        architecture: &[i32],
        preparation: Option<wire::PreparationManifest>,
        layer_bytes: &[u8],
        misc_bytes: &[u8],
        engram_bytes: Option<&[u8]>,
    ) -> RankOutput {
        let rank_dir = src_dir.join(format!("rank-{rank}"));
        std::fs::create_dir_all(&rank_dir).unwrap();
        let mut storage = Vec::with_capacity(layer_bytes.len() + misc_bytes.len());
        storage.extend_from_slice(layer_bytes);
        storage.extend_from_slice(misc_bytes);
        let cubin = b"cubin-bytes".to_vec();
        let graph = b"graph-bytes".to_vec();
        std::fs::write(rank_dir.join("storage.bin"), &storage).unwrap();
        std::fs::write(rank_dir.join("cubin.bin"), &cubin).unwrap();
        std::fs::write(rank_dir.join("graph.bin"), &graph).unwrap();

        let mut bundle = wire::BundleIndex {
            architecture: architecture.to_vec(),
            context: Some(Default::default()),
            allocations: vec![wire::Allocation {
                name: "device-0".into(),
                nbytes: storage.len() as u64,
                alignment: 256,
                file: Some("storage.bin".into()),
                data_spans: vec![wire::Span {
                    offset: 0,
                    nbytes: storage.len() as u64,
                    filename: String::new(),
                }],
                address: Some(0x1000),
                ..Default::default()
            }],
            modules: vec![wire::Module {
                name: "kernel".into(),
                file: "cubin.bin".into(),
                globals: vec![],
            }],
            functions: vec![wire::Function {
                module: "kernel".into(),
                symbol: "decode".into(),
                ..Default::default()
            }],
            graphs: vec![wire::GraphIndex {
                name: "decode".into(),
                resource: "graph.bin".into(),
                node_count: 1,
                functions: vec![0],
                ..Default::default()
            }],
            rebuild_weights: Some(wire::RebuildWeights {
                version: 1,
                tensors: vec![
                    wire::RebuildTensor {
                        name: "weights.layers[0].w".into(),
                        dtype: "uint8".into(),
                        element_bytes: 1,
                        shape: vec![layer_bytes.len() as u64],
                        stride: vec![1],
                        layout_type: "Tensor".into(),
                        storage: Some(wire::Reference {
                            allocation: "device-0".into(),
                            offset: 0,
                        }),
                        ..Default::default()
                    },
                    wire::RebuildTensor {
                        name: "draft.head.w".into(),
                        dtype: "uint8".into(),
                        element_bytes: 1,
                        shape: vec![misc_bytes.len() as u64],
                        stride: vec![1],
                        layout_type: "Tensor".into(),
                        storage: Some(wire::Reference {
                            allocation: "device-0".into(),
                            offset: layer_bytes.len() as u64,
                        }),
                        ..Default::default()
                    },
                ],
                unavailable: vec![],
            }),
            ..Default::default()
        };
        bundle.resources.insert(
            "storage.bin".into(),
            wire::Span {
                offset: 0,
                nbytes: storage.len() as u64,
                filename: String::new(),
            },
        );
        let cubin_off = (storage.len() as u64).next_multiple_of(4096).max(4096);
        let graph_off = cubin_off + 4096;
        bundle.resources.insert(
            "cubin.bin".into(),
            wire::Span {
                offset: cubin_off,
                nbytes: cubin.len() as u64,
                filename: String::new(),
            },
        );
        bundle.resources.insert(
            "graph.bin".into(),
            wire::Span {
                offset: graph_off,
                nbytes: graph.len() as u64,
                filename: String::new(),
            },
        );
        let mut payload = vec![
            FilePart {
                offset: 0,
                source: FileSource {
                    path: rank_dir.join("storage.bin"),
                    offset: 0,
                    nbytes: storage.len() as u64,
                },
            },
            FilePart {
                offset: cubin_off,
                source: FileSource {
                    path: rank_dir.join("cubin.bin"),
                    offset: 0,
                    nbytes: cubin.len() as u64,
                },
            },
            FilePart {
                offset: graph_off,
                source: FileSource {
                    path: rank_dir.join("graph.bin"),
                    offset: 0,
                    nbytes: graph.len() as u64,
                },
            },
        ];
        let engram_proto = engram_bytes.map(|eb| {
            assert_eq!(eb.len() % 80, 0);
            let rows = (eb.len() / 80) as u64;
            let scales = vec![1u8; (rows as usize) * 10];
            let engram_off = graph_off + 4096;
            let scale_off = engram_off + (eb.len() as u64).next_multiple_of(4096).max(4096);
            std::fs::write(rank_dir.join("engram-w.bin"), eb).unwrap();
            std::fs::write(rank_dir.join("engram-s.bin"), &scales).unwrap();
            payload.push(FilePart {
                offset: engram_off,
                source: FileSource {
                    path: rank_dir.join("engram-w.bin"),
                    offset: 0,
                    nbytes: eb.len() as u64,
                },
            });
            payload.push(FilePart {
                offset: scale_off,
                source: FileSource {
                    path: rank_dir.join("engram-s.bin"),
                    offset: 0,
                    nbytes: scales.len() as u64,
                },
            });
            wire::Engram {
                token_map: vec![],
                pad_token_id: 1,
                compressed_vocabulary: 100,
                tables: vec![wire::EngramTable {
                    layer: 1,
                    rows,
                    embedding_width: 160,
                    scale_block: 16,
                    hash: Some(wire::EngramHash {
                        method: wire::engram_hash::Method::EosXorModulo as i32,
                        ..Default::default()
                    }),
                    weight_buffer: "weights".into(),
                    scale_buffer: "scales".into(),
                    hash_buffer: "hashes".into(),
                    request_buffer: "requests".into(),
                    ready_event: "ready".into(),
                    encoding: wire::engram_table::Encoding::Nvfp4E4m3Global as i32,
                    global_scale: 1.0,
                    weights: Some(wire::Span {
                        offset: engram_off,
                        nbytes: eb.len() as u64,
                        filename: String::new(),
                    }),
                    scales: Some(wire::Span {
                        offset: scale_off,
                        nbytes: scales.len() as u64,
                        filename: String::new(),
                    }),
                    ..Default::default()
                }],
            }
        });
        let weight_payload = Some(WeightPayloadSources {
            groups: vec![
                WeightPayloadGroup {
                    name: "layer-000".into(),
                    storage: "stable".into(),
                    nbytes: layer_bytes.len() as u64,
                    spans: vec![WeightPayloadSourceSpan {
                        allocation: "device-0".into(),
                        destination_offset: 0,
                        source_offset: 0,
                        nbytes: layer_bytes.len() as u64,
                    }],
                    payload_id: Vec::new(),
                },
                WeightPayloadGroup {
                    name: "misc".into(),
                    storage: "stable".into(),
                    nbytes: misc_bytes.len() as u64,
                    spans: vec![WeightPayloadSourceSpan {
                        allocation: "device-0".into(),
                        destination_offset: layer_bytes.len() as u64,
                        source_offset: layer_bytes.len() as u64,
                        nbytes: misc_bytes.len() as u64,
                    }],
                    payload_id: Vec::new(),
                },
            ],
            initial_state: WeightPayloadGroup {
                name: "initial-state".into(),
                storage: "state".into(),
                ..Default::default()
            },
            views: vec![
                WeightPayloadView {
                    name: "weights.layers[0].w".into(),
                    group: "layer-000".into(),
                    storage: "stable".into(),
                    sources: vec![],
                    packing: String::new(),
                    packing_parameters: None,
                    statistics_domain: String::new(),
                },
                WeightPayloadView {
                    name: "draft.head.w".into(),
                    group: "misc".into(),
                    storage: "stable".into(),
                    sources: vec![],
                    packing: String::new(),
                    packing_parameters: None,
                    statistics_domain: String::new(),
                },
            ],
            cached: vec![],
            engram: None,
        });
        RankOutput {
            hardware: Some("gb10".into()),
            payload_leases: Default::default(),
            index: wire::ModelIndex {
                version: 4,
                ranks: vec![bundle],
                contract: if rank == 0 {
                    Some(wire::ServingContract {
                        model_id: model_id.into(),
                        ..Default::default()
                    })
                } else {
                    None
                },
                frontend: (rank == 0).then(Default::default),
                sampling_defaults: (rank == 0).then(Default::default),
                preparation: if rank == 0 { preparation } else { None },
                engram: if rank == 0 { engram_proto } else { None },
                ..Default::default()
            },
            payload,
            allocations: vec![],
            module_globals: vec![],
            external: vec![],
            staging: None,
            weight_payload,
        }
    }

    #[test]
    fn verified_reusable_weights_scan_non_default_entries_filter_no_mtp_draft_and_validate_inputs() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("cores");
        let (signer, profiles) = test_publisher();
        let model_id = "org/Fixture-Model";
        let rev = "1bae0e1088993b9b82de08f59de5be5a34e42170";
        let (tp4_manifest, tp4_manifest_json) =
            manifest_json(model_id, rev, false, true, false, Some("method_a"));
        let (_, no_mtp_manifest_json) =
            manifest_json(model_id, rev, false, false, false, None);
        let (_, lmo_manifest_json) =
            manifest_json(model_id, rev, false, true, true, Some("method_a"));
        let (_, other_method_json) =
            manifest_json(model_id, rev, false, true, false, Some("method_b"));
        let (_, wrong_rev_json) =
            manifest_json(model_id, "ffff", false, true, false, Some("method_a"));

        // 1. Publish a TP2 core (with Engram) first, then publish a TP1 core so refs/<model>
        // points to TP1 rather than TP2.
        let r0_layer = vec![0x21u8; 4096];
        let r0_misc = vec![0x22u8; 1024];
        let r1_layer = vec![0x31u8; 4096];
        let r1_misc = vec![0x32u8; 1024];
        let engram_w = vec![0x41u8; 1600];
        let tp2_src = dir.path().join("tp2-src");
        let rank0 = build_rank_output(
            &tp2_src,
            0,
            model_id,
            &[12, 1],
            Some(tp4_manifest.clone()),
            &r0_layer,
            &r0_misc,
            Some(&engram_w),
        );
        let rank1 = build_rank_output(
            &tp2_src,
            1,
            model_id,
            &[12, 1],
            None,
            &r1_layer,
            &r1_misc,
            None,
        );
        publish_payload(
            std::path::Path::new(""),
            &[rank0, rank1],
            vec![],
            None,
            &signer,
            Some(cache.clone()),
            false,
            "directory",
        )
        .unwrap();

        // Publish TP1 afterwards so `refs/<model_key>` points to TP1!
        let tp1_src = dir.path().join("tp1-src");
        let tp1_rank0 = build_rank_output(
            &tp1_src,
            0,
            model_id,
            &[12, 1],
            Some(tp4_manifest),
            &vec![0x99u8; 2048],
            &vec![0x98u8; 512],
            None,
        );
        publish_payload(
            std::path::Path::new(""),
            &[tp1_rank0],
            vec![],
            None,
            &signer,
            Some(cache.clone()),
            false,
            "directory",
        )
        .unwrap();

        // Full TP2 re-export still finds the non-default TP2 entry:
        // 2 * (4096 layer + 1024 misc) + (1600 engram_w + 200 engram_s) = 12,040 bytes.
        let summary = verified_reusable_weight_summary(
            &cache,
            model_id,
            2,
            &[12, 1],
            &tp4_manifest_json,
            &profiles,
            None,
        )
        .unwrap();
        assert_eq!(summary.total_bytes, 12_040);
        assert_eq!(summary.engram_bytes, 1_800);
        assert_eq!(summary.rank_payloads.get(&0).unwrap().len(), 2);
        assert_eq!(summary.rank_payloads.get(&1).unwrap().len(), 2);
        assert!(
            summary
                .rank_payloads
                .get(&1)
                .unwrap()
                .contains(&(PayloadId::of(&r1_layer).to_hex(), 4096))
        );

        // Per-rank queries cover each rank's device weights (and any sharded Engram planes
        // owned by that rank); unsharded Engram planes are deployment-scoped (`rank = None`).
        let rank0_summary = verified_reusable_weight_summary(
            &cache,
            model_id,
            2,
            &[12, 1],
            &tp4_manifest_json,
            &profiles,
            Some(0),
        )
        .unwrap();
        assert_eq!(rank0_summary.total_bytes, 5_120);
        assert_eq!(rank0_summary.engram_bytes, 0);
        assert_eq!(rank0_summary.rank_payloads.get(&0).unwrap().len(), 2);

        let peer1_bytes = verified_reusable_weight_bytes(
            &cache,
            model_id,
            2,
            &[12, 1],
            &tp4_manifest_json,
            &profiles,
            Some(1),
        )
        .unwrap();
        assert_eq!(peer1_bytes, 5_120);

        // `--no-mtp`, `--language-model-only`, and differing `speculation.method` against
        // the target+draft core credit only pure `layer-000` payloads (2 * 4096 = 8192)
        // plus Engram (1800) = 9,992, excluding `misc`/draft payloads.
        for subset_json in [
            &no_mtp_manifest_json,
            &lmo_manifest_json,
            &other_method_json,
        ] {
            let subset = verified_reusable_weight_summary(
                &cache,
                model_id,
                2,
                &[12, 1],
                subset_json,
                &profiles,
                None,
            )
            .unwrap();
            assert_eq!(subset.total_bytes, 9_992);
            assert_eq!(subset.engram_bytes, 1_800);
            assert_eq!(subset.rank_payloads.get(&1).unwrap().len(), 1);
            assert_eq!(
                subset.rank_payloads.get(&1).unwrap()[0],
                (PayloadId::of(&r1_layer).to_hex(), 4096)
            );
        }

        // Mismatched revision or architecture returns 0.
        assert_eq!(
            verified_reusable_weight_bytes(
                &cache,
                model_id,
                2,
                &[12, 1],
                &wrong_rev_json,
                &profiles,
                None,
            )
            .unwrap(),
            0
        );
        assert_eq!(
            verified_reusable_weight_bytes(
                &cache,
                model_id,
                2,
                &[12, 0],
                &tp4_manifest_json,
                &profiles,
                None,
            )
            .unwrap(),
            0
        );

        // Local-checkpoint provenance (`local_checkpoint: true, checkpoint_revision: ""`) matches cleanly.
        let local_id = "my-local-checkpoint";
        let (local_manifest, local_json) =
            manifest_json("/srv/models/my-local-checkpoint", "", true, false, false, None);
        let local_src = dir.path().join("local-src");
        let local_rank0 = build_rank_output(
            &local_src,
            0,
            local_id,
            &[12, 1],
            Some(local_manifest),
            &vec![0x55u8; 3072],
            &vec![0x56u8; 512],
            None,
        );
        publish_payload(
            std::path::Path::new(""),
            &[local_rank0],
            vec![],
            None,
            &signer,
            Some(cache.clone()),
            false,
            "directory",
        )
        .unwrap();
        assert_eq!(
            verified_reusable_weight_bytes(
                &cache,
                local_id,
                1,
                &[12, 1],
                &local_json,
                &profiles,
                None,
            )
            .unwrap(),
            3_584
        );

        // Invalid inputs fail loudly rather than returning Ok(0).
        assert!(
            verified_reusable_weight_bytes(
                &cache,
                model_id,
                0,
                &[12, 1],
                &tp4_manifest_json,
                &profiles,
                None,
            )
            .is_err()
        );
        assert!(
            verified_reusable_weight_bytes(
                &cache,
                model_id,
                2,
                &[],
                &tp4_manifest_json,
                &profiles,
                None,
            )
            .is_err()
        );
        assert!(
            verified_reusable_weight_bytes(
                &cache,
                "",
                2,
                &[12, 1],
                &tp4_manifest_json,
                &profiles,
                None,
            )
            .is_err()
        );
        assert!(
            verified_reusable_weight_bytes(
                &cache,
                model_id,
                2,
                &[12, 1],
                &tp4_manifest_json,
                &profiles,
                Some(2),
            )
            .is_err()
        );
        assert!(
            verified_reusable_weight_bytes(
                &cache,
                model_id,
                2,
                &[12, 1],
                "not-json",
                &profiles,
                None,
            )
            .is_err()
        );
        assert!(
            verified_reusable_weight_bytes(
                &cache,
                model_id,
                2,
                &[12, 1],
                &tp4_manifest_json,
                "not-json",
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn verified_reusable_weights_reject_untrusted_signatures_and_missing_or_truncated_blobs() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("cores");
        let (signer, profiles) = test_publisher();
        let untrusted_signer = protection::Publisher::from_seed(
            &[99u8; 32],
            "local-development".into(),
            "local-development".into(),
            true,
            None,
        )
        .unwrap();
        let untrusted_profiles = serde_json::to_string(&[serde_json::json!({
            "name": "local-development",
            "namespace": untrusted_signer.namespace,
            "public_key": untrusted_signer.public_key(),
            "development": true,
        })])
        .unwrap();

        let model_id = "org/Fixture-Security";
        let rev = "2cbe0e1088993b9b82de08f59de5be5a34e42171";
        let (manifest, manifest_json_str) =
            manifest_json(model_id, rev, false, true, false, None);

        let layer_bytes = vec![0x61u8; 4096];
        let misc_bytes = vec![0x62u8; 1024];
        let engram_w = vec![0x63u8; 1600];
        let engram_s_len = (engram_w.len() / 80) * 10;
        let src_dir = dir.path().join("src");
        let rank0 = build_rank_output(
            &src_dir,
            0,
            model_id,
            &[12, 1],
            Some(manifest),
            &layer_bytes,
            &misc_bytes,
            Some(&engram_w),
        );
        publish_payload(
            std::path::Path::new(""),
            &[rank0],
            vec![],
            None,
            &signer,
            Some(cache.clone()),
            false,
            "directory",
        )
        .unwrap();

        // Trusted publisher credits all four blobs: 4096 + 1024 + 1600 + 200 = 6,920 bytes.
        let baseline = verified_reusable_weight_summary(
            &cache,
            model_id,
            1,
            &[12, 1],
            &manifest_json_str,
            &profiles,
            None,
        )
        .unwrap();
        assert_eq!(baseline.total_bytes, 6_920);
        assert_eq!(baseline.engram_bytes, (engram_w.len() + engram_s_len) as u64);

        // Untrusted publisher profile rejects the signed envelope and returns 0 reusable bytes.
        let untrusted = verified_reusable_weight_summary(
            &cache,
            model_id,
            1,
            &[12, 1],
            &manifest_json_str,
            &untrusted_profiles,
            None,
        )
        .unwrap();
        assert_eq!(untrusted.total_bytes, 0);
        assert_eq!(untrusted.engram_bytes, 0);
        assert!(untrusted.rank_payloads.is_empty());

        let blobs_dir = cache.join("blobs");
        let make_writable = |path: &std::path::Path| {
            let mut perms = std::fs::metadata(path).unwrap().permissions();
            perms.set_readonly(false);
            std::fs::set_permissions(path, perms).unwrap();
        };

        // Truncating the `layer-000` companion blob by 1 byte drops its 4,096-byte credit cleanly.
        let layer_blob = blobs_dir.join(PayloadId::of(&layer_bytes).file_name());
        make_writable(&layer_blob);
        let original_layer_blob = std::fs::read(&layer_blob).unwrap();
        std::fs::write(
            &layer_blob,
            &original_layer_blob[..original_layer_blob.len() - 1],
        )
        .unwrap();
        let after_truncate = verified_reusable_weight_summary(
            &cache,
            model_id,
            1,
            &[12, 1],
            &manifest_json_str,
            &profiles,
            None,
        )
        .unwrap();
        assert_eq!(after_truncate.total_bytes, 6_920 - layer_bytes.len() as u64);
        assert_eq!(
            after_truncate.engram_bytes,
            (engram_w.len() + engram_s_len) as u64
        );

        // Overwriting the `misc` companion blob with invalid non-safetensors bytes drops its credit.
        let misc_blob = blobs_dir.join(PayloadId::of(&misc_bytes).file_name());
        make_writable(&misc_blob);
        let corrupt_len = std::fs::metadata(&misc_blob).unwrap().len() as usize;
        std::fs::write(&misc_blob, vec![0xffu8; corrupt_len]).unwrap();
        let after_corrupt = verified_reusable_weight_summary(
            &cache,
            model_id,
            1,
            &[12, 1],
            &manifest_json_str,
            &profiles,
            None,
        )
        .unwrap();
        assert_eq!(
            after_corrupt.total_bytes,
            6_920 - layer_bytes.len() as u64 - misc_bytes.len() as u64
        );
        assert_eq!(
            after_corrupt.engram_bytes,
            (engram_w.len() + engram_s_len) as u64
        );

        // Removing the Engram weight companion blob drops its credit from both totals.
        let engram_w_blob = blobs_dir.join(PayloadId::of(&engram_w).file_name());
        std::fs::remove_file(&engram_w_blob).unwrap();
        let after_remove = verified_reusable_weight_summary(
            &cache,
            model_id,
            1,
            &[12, 1],
            &manifest_json_str,
            &profiles,
            None,
        )
        .unwrap();
        assert_eq!(after_remove.total_bytes, engram_s_len as u64);
        assert_eq!(after_remove.engram_bytes, engram_s_len as u64);

        // Planned companion verification (`verified_planned_blob_bytes`) matches the same
        // container-framing and exact-length contract: intact companions receive credit,
        // while 1-byte truncated, non-safetensors garbage, wrong-length, or missing blobs
        // receive 0 credit, and a non-existent cache directory is not created.
        let uninitialized_cache = dir.path().join("uninitialized-peer");
        let layer_hex = PayloadId::of(&layer_bytes).to_hex();
        let misc_hex = PayloadId::of(&misc_bytes).to_hex();
        let engram_s_id = {
            let scales = vec![1u8; engram_s_len];
            PayloadId::of(&scales).to_hex()
        };
        assert_eq!(
            verified_planned_blob_bytes(
                &uninitialized_cache,
                &[(engram_s_id.clone(), engram_s_len as u64)],
            )
            .unwrap(),
            0
        );
        assert!(!uninitialized_cache.exists());
        assert_eq!(
            verified_planned_blob_bytes(
                &cache,
                &[
                    (layer_hex.clone(), layer_bytes.len() as u64),
                    (misc_hex.clone(), misc_bytes.len() as u64),
                    (engram_s_id.clone(), engram_s_len as u64),
                    (engram_s_id.clone(), engram_s_len as u64),
                ],
            )
            .unwrap(),
            engram_s_len as u64
        );
        assert_eq!(
            verified_planned_blob_bytes(
                &cache,
                &[(engram_s_id, (engram_s_len as u64) + 1)],
            )
            .unwrap(),
            0
        );
    }
}
