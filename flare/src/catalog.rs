// SPDX-License-Identifier: Apache-2.0
//! Published Hub discovery hints; signed core inspection remains authoritative.
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

fn null_default<'de, D: serde::Deserializer<'de>, T: Deserialize<'de> + Default>(
    deserializer: D,
) -> Result<T, D::Error> {
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// A download hint for the selected platform. Only signed core inspection and
/// the runtime's memory planner can establish whether a deployment will load.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PublishedBuild {
    #[default]
    Unknown,
    SingleGpu,
    Unavailable(&'static str),
}

impl PublishedBuild {
    pub fn reason(self) -> &'static str {
        match self {
            Self::Unknown => "Single-GPU support unknown",
            Self::SingleGpu => "Single-GPU build listed",
            Self::Unavailable(reason) => reason,
        }
    }
}

/// Unverified layout of one deployment on the selected platform revision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Topology {
    SingleHost,
    MultiHost,
}

/// Resolve the layout once so revision selection and filtering use the same target.
#[derive(Clone, Copy, Debug)]
pub struct SearchTarget<'a> {
    pub platform: &'a str,
    pub tensor_parallel: u32,
    pub topology: Topology,
}

impl<'a> SearchTarget<'a> {
    pub fn new(platform: &'a str, tensor_parallel: u32) -> Self {
        let topology =
            if tensor_parallel > 1 && matches!(platform, "ga10b" | "gb10" | "gb10b" | "gb300") {
                Topology::MultiHost
            } else {
                Topology::SingleHost
            };
        Self {
            platform,
            tensor_parallel,
            topology,
        }
    }
}

/// Ordered by the evidence a revision supplies for the requested deployment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DeploymentMatch {
    Unavailable,
    Unknown,
    UnknownTopology,
    UnknownPlatform,
    Listed,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PublishedDeployment {
    pub id: String,
    pub tensor_parallel: u32,
    /// A platform revision can contain a deployment exported without device identity.
    pub platform: Option<&'static str>,
    /// Publisher-defined IDs can omit the distinction between local and cluster ranks.
    pub topology: Option<Topology>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct CatalogEntry {
    #[serde(deserialize_with = "null_default")]
    pub id: String,
    /// None when the Hub reports no count or does not track this repository.
    pub downloads: Option<u64>,
    #[serde(deserialize_with = "null_default")]
    pub tags: Vec<String>,
    #[serde(deserialize_with = "null_default")]
    pub author: String,
    #[serde(alias = "pipeline_tag", deserialize_with = "null_default")]
    pub task: String,
    #[serde(deserialize_with = "null_default")]
    pub license: String,
    #[serde(deserialize_with = "null_default")]
    pub quantization: String,
    pub context_tokens: Option<u64>,
    pub parameter_count: Option<u64>,
    #[serde(deserialize_with = "null_default")]
    pub hardware: String,
    #[serde(skip_deserializing)]
    pub published_build: PublishedBuild,
    #[serde(skip_deserializing)]
    pub deployments: Vec<PublishedDeployment>,
    /// A partial upload can leave one layout uncertain alongside a complete build.
    #[serde(skip_deserializing)]
    pub incomplete_deployment_ids: Vec<String>,
    #[serde(deserialize_with = "null_default")]
    pub revision: String,
    #[serde(deserialize_with = "null_default")]
    pub revision_commit: String,
    #[serde(deserialize_with = "null_default")]
    pub revision_updated_at: String,
    /// Every file in one commit's inventory, including documentation. This is
    /// neither the selected deployment's transfer size nor its memory budget.
    pub revision_bytes: Option<u64>,
    #[serde(deserialize_with = "null_default")]
    pub base_model: String,
}

impl CatalogEntry {
    pub fn deployment_match(&self, target: SearchTarget<'_>) -> DeploymentMatch {
        use DeploymentMatch::*;
        if target.tensor_parallel == 1 && self.published_build == PublishedBuild::SingleGpu {
            return Listed;
        }
        let evidence = self
            .deployments
            .iter()
            .filter(|d| d.tensor_parallel == target.tensor_parallel)
            .map(|d| match d.topology {
                None => UnknownTopology,
                Some(layout) if layout != target.topology => Unavailable,
                Some(_) => match d.platform {
                    Some(platform) if platform == target.platform => Listed,
                    Some(_) => Unavailable,
                    None => UnknownPlatform,
                },
            })
            .max()
            .unwrap_or_else(|| match self.published_build {
                PublishedBuild::Unknown => Unknown,
                PublishedBuild::SingleGpu if self.deployments.is_empty() => Unknown,
                _ => Unavailable,
            });
        if evidence == Unavailable
            && self.incomplete_deployment_ids.iter().any(|id| {
                deployment(id, target.tensor_parallel).is_some_and(|d| {
                    d.platform.is_none_or(|p| p == target.platform)
                        && d.topology.is_none_or(|layout| layout == target.topology)
                })
            })
        {
            return Unknown;
        }
        evidence
    }
}

#[derive(Clone, Default, Deserialize)]
#[serde(default)]
struct HubEntry {
    #[serde(flatten)]
    entry: CatalogEntry,
    #[serde(deserialize_with = "null_default")]
    siblings: Vec<Sibling>,
    config: Value,
    #[serde(rename = "cardData")]
    card: Value,
    #[serde(deserialize_with = "null_default")]
    sha: String,
    #[serde(rename = "lastModified", deserialize_with = "null_default")]
    last_modified: String,
}
#[derive(Clone, Deserialize)]
struct Sibling {
    rfilename: String,
    #[serde(default)]
    size: Option<u64>,
}
#[derive(Deserialize)]
struct Refs {
    branches: Vec<Branch>,
    #[serde(default, deserialize_with = "null_default")]
    tags: Vec<Branch>,
}
#[derive(Deserialize)]
struct Branch {
    name: String,
}

const CATALOG_LIMIT: usize = 50;
const HUB_DOWNLOAD_QUERY_FILES: [&str; 5] = [
    "config.json",
    "config.yaml",
    "hyperparams.yaml",
    "params.json",
    "meta.yaml",
];
const PROJECT_TAGS: [&str; 2] = ["flare", "hyperflare"];
const RUNTIME_TAGS: [&str; 4] = [
    "flare-runtime-core",
    "flare-runtime-package",
    "hyperflare-runtime-core",
    "hyperflare-runtime-package",
];

fn explicit_core(item: &HubEntry) -> bool {
    item.entry
        .tags
        .iter()
        .map(String::as_str)
        .chain(item.config["model_type"].as_str())
        .any(|tag| RUNTIME_TAGS.contains(&tag))
}
fn prepared_layout(item: &HubEntry) -> bool {
    item.siblings
        .iter()
        .any(|s| s.rfilename == "model.safetensors")
        && item.siblings.iter().any(|s| {
            s.rfilename.starts_with("deployments/") && s.rfilename.ends_with(".safetensors")
        })
}
fn bounded(mut value: String) -> String {
    if value.len() > 512 {
        let mut end = 512;
        while !value.is_char_boundary(end) {
            end -= 1;
        }
        value.truncate(end);
    }
    value
}
fn strings(value: &Value) -> String {
    bounded(match value {
        Value::String(value) => value.clone(),
        Value::Array(values) => values
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(", "),
        _ => String::new(),
    })
}
fn apply_config(entry: &mut CatalogEntry, config: &Value) {
    if let Some(context) = config["flare"]["serving_context"]
        .as_u64()
        .filter(|n| *n > 0)
    {
        entry.context_tokens = Some(context);
    }
    // Packed safetensors element counts do not measure logical model parameters.
    if let Some(parameters) = config["flare"]["parameter_count"]
        .as_u64()
        .or_else(|| config["num_parameters"].as_u64())
        .filter(|n| *n > 0)
    {
        entry.parameter_count = Some(parameters);
    }
    let method = config["quantization_config"]["quant_method"]
        .as_str()
        .or_else(|| config["text_config"]["quantization_config"]["quant_method"].as_str());
    if entry.quantization.is_empty() {
        if let Some(method) = method.filter(|method| {
            matches!(
                *method,
                "nvfp4" | "mxfp4" | "mxfp8" | "fp8" | "int8" | "int4"
            )
        }) {
            entry.quantization = method.to_ascii_uppercase();
        }
    }
}
fn downloads_tracked(item: &HubEntry) -> bool {
    item.entry.downloads.is_some_and(|n| n > 0)
        || item
            .siblings
            .iter()
            .any(|s| HUB_DOWNLOAD_QUERY_FILES.contains(&s.rfilename.as_str()))
}
fn normalized_downloads(item: &HubEntry) -> Option<u64> {
    match item.entry.downloads {
        Some(0) if !downloads_tracked(item) => None,
        other => other,
    }
}
fn published_metadata(item: &mut HubEntry) {
    item.entry.downloads = normalized_downloads(item);
    if item.entry.author.is_empty() {
        item.entry.author = item
            .entry
            .id
            .split_once('/')
            .map_or("", |(owner, _)| owner)
            .into();
    }
    if item.entry.task.is_empty() {
        item.entry.task = strings(&item.card["pipeline_tag"]);
    }
    item.entry.author = bounded(std::mem::take(&mut item.entry.author));
    item.entry.task = bounded(std::mem::take(&mut item.entry.task));
    item.entry.license = strings(&item.card["license"]);
    if item.entry.license == "other" {
        let name = strings(&item.card["license_name"]);
        if !name.is_empty() {
            item.entry.license = name;
        }
    }
    item.entry.base_model = strings(&item.card["base_model"]);
    item.entry.parameter_count = item.card["parameter_count"].as_u64().filter(|n| *n > 0);
    let quantization: BTreeSet<_> = item
        .entry
        .tags
        .iter()
        .filter_map(|tag| {
            matches!(
                tag.as_str(),
                "nvfp4"
                    | "mxfp4"
                    | "mxfp8"
                    | "fp8"
                    | "int8"
                    | "int4"
                    | "exl2"
                    | "exl3"
                    | "awq"
                    | "gptq"
            )
            .then(|| tag.to_ascii_uppercase())
        })
        .collect();
    item.entry.quantization = quantization.into_iter().collect::<Vec<_>>().join(" / ");
    apply_config(&mut item.entry, &item.config);
}
fn repository_entry(id: &str) -> HubEntry {
    let mut item = HubEntry::default();
    item.entry.id = id.into();
    published_metadata(&mut item);
    item
}

// A name search and a tag search can supply the count and its tracking
// evidence separately. Keep the file inventory with its own commit, and never
// let a non-qualifying duplicate replace a qualifying core's inventory.
fn merge_search_metadata(kept: &mut HubEntry, mut other: HubEntry, allow_swap: bool) {
    let downloads = kept.entry.downloads.max(other.entry.downloads);
    if allow_swap && !downloads_tracked(kept) && downloads_tracked(&other) {
        std::mem::swap(kept, &mut other);
    }
    kept.entry.downloads = downloads;
    if kept.siblings.is_empty() && !other.siblings.is_empty() {
        kept.siblings = other.siblings;
        kept.sha = other.sha;
    }
    if kept.config.as_object().is_none_or(|obj| obj.is_empty()) {
        kept.config = other.config;
    }
    if kept.card.is_null() {
        kept.card = other.card;
    }
    if kept.entry.tags.is_empty() {
        kept.entry.tags = other.entry.tags;
    }
    if kept.last_modified.is_empty() {
        kept.last_modified = other.last_modified;
    }
}

fn candidates(
    entries: impl IntoIterator<Item = HubEntry>,
    query: &str,
    recommended: Option<&str>,
) -> Vec<HubEntry> {
    let query = query.trim().to_lowercase();
    let mut unique = BTreeMap::<String, (HubEntry, bool)>::new();
    for item in entries {
        let id = &item.entry.id;
        let Some((_, name)) = id.split_once('/') else {
            continue;
        };
        if id.len() > 512
            || (recommended != Some(id.as_str()) && !id.to_lowercase().contains(&query))
            || !matches!(crate::hub::repository(id), Ok((_, None)))
        {
            continue;
        }
        let publisher = item
            .siblings
            .iter()
            .any(|file| file.rfilename == "publisher.json");
        let name = name.to_ascii_lowercase();
        let named_and_tagged = (name.contains("-flare") || name.contains("-hyperflare"))
            && item
                .entry
                .tags
                .iter()
                .any(|tag| PROJECT_TAGS.contains(&tag.as_str()));
        // At least one response must identify a core on its own.
        let is_core =
            explicit_core(&item) || prepared_layout(&item) || publisher || named_and_tagged;
        if let Some((kept, eligible)) = unique.get_mut(id) {
            let mut incoming = item;
            let same_eligibility = *eligible == is_core;
            if !*eligible && is_core {
                std::mem::swap(kept, &mut incoming);
                *eligible = true;
            }
            merge_search_metadata(kept, incoming, same_eligibility);
        } else {
            unique.insert(id.clone(), (item, is_core));
        }
    }
    let mut recommendation = None;
    let mut positive = Vec::new();
    let mut untracked = Vec::new();
    let mut zero = Vec::new();
    for (mut item, is_core) in unique.into_values() {
        if !is_core {
            continue;
        }
        published_metadata(&mut item);
        if recommended == Some(item.entry.id.as_str()) {
            recommendation = Some(item);
            continue;
        }
        match item.entry.downloads {
            Some(0) => zero.push(item),
            Some(_) => positive.push(item),
            None => untracked.push(item),
        }
    }
    let recent_first = |a: &HubEntry, b: &HubEntry| {
        b.last_modified
            .cmp(&a.last_modified)
            .then_with(|| a.entry.id.cmp(&b.entry.id))
    };
    positive.sort_unstable_by(|a, b| {
        b.entry
            .downloads
            .cmp(&a.entry.downloads)
            .then_with(|| recent_first(a, b))
    });
    untracked.sort_unstable_by(recent_first);
    if positive.len() + untracked.len() < CATALOG_LIMIT {
        zero.sort_unstable_by(recent_first);
    }

    // Reserve up to half the places for untracked cores. They also fill
    // any places left by positive counts before measured zeros compete.
    let reserved = untracked.len().min(CATALOG_LIMIT / 2);
    let mut entries = positive;
    entries.truncate(CATALOG_LIMIT - reserved);
    let remaining = CATALOG_LIMIT - entries.len();
    entries.extend(untracked.into_iter().chain(zero).take(remaining));
    // Place the desktop recommendation first, outside the 50-result limit,
    // even when the Hub omits it.
    if let Some(id) = recommended {
        entries.insert(0, recommendation.unwrap_or_else(|| repository_entry(id)));
    }
    entries
}
fn read<T: DeserializeOwned>(
    agent: &ureq::Agent,
    url: &str,
    limit: u64,
) -> crate::settings::Result<T> {
    let text = agent
        .get(url)
        .call()?
        .body_mut()
        .with_config()
        .limit(limit)
        .read_to_string()?;
    Ok(serde_json::from_str(&text)?)
}
fn fetch_candidates(
    agent: &ureq::Agent,
    endpoint: &str,
    query: &str,
    recommended: Option<&str>,
) -> crate::settings::Result<Vec<HubEntry>> {
    // Hub filters intersect. Search each tag independently so publishers can
    // use a single runtime tag on a repository named for its checkpoint.
    let names = PROJECT_TAGS.into_iter().map(|name| ("search", name));
    let tags = PROJECT_TAGS
        .into_iter()
        .chain(RUNTIME_TAGS)
        .map(|tag| ("filter", tag));
    let base = url::Url::parse(endpoint)?;
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for (key, value) in names.chain(tags) {
            let mut url = base.clone();
            url.query_pairs_mut()
                .append_pair(key, value)
                .append_pair("full", "true")
                .append_pair("cardData", "true")
                .append_pair("limit", "500")
                .append_pair("sort", "downloads")
                .append_pair("direction", "-1");
            workers.push(
                scope.spawn(move || read::<Vec<HubEntry>>(agent, url.as_str(), 4 * 1024 * 1024)),
            );
        }
        let mut batches = Vec::new();
        let mut error = None;
        for worker in workers {
            match worker
                .join()
                .map_err(|_| "Hugging Face discovery worker failed")?
            {
                Ok(entries) => batches.push(entries),
                Err(failure) => error = Some(failure),
            }
        }
        if batches.is_empty()
            && let Some(error) = error
        {
            return Err(error);
        }
        Ok(candidates(
            batches.into_iter().flatten(),
            query,
            recommended,
        ))
    })
}
struct MetadataClient<'a> {
    agent: ureq::Agent,
    endpoint: &'a str,
    deadline: Instant,
    closing: Option<&'a AtomicBool>,
}

impl<'a> MetadataClient<'a> {
    fn new(timeout: Duration, closing: Option<&'a AtomicBool>) -> Self {
        Self {
            agent: ureq::Agent::config_builder()
                .timeout_global(Some(Duration::from_secs(2)))
                .build()
                .into(),
            endpoint: "https://huggingface.co",
            deadline: Instant::now() + timeout,
            closing,
        }
    }

    fn stopped(&self) -> bool {
        Instant::now() >= self.deadline
            || self
                .closing
                .is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    fn optional<T: DeserializeOwned>(&self, path: &str, limit: u64) -> Option<T> {
        if self.stopped() {
            return None;
        }
        read(&self.agent, &format!("{}{path}", self.endpoint), limit).ok()
    }
}
fn branch_platform(name: &str) -> Option<&'static str> {
    flare_helios::core::naming::PLATFORMS
        .into_iter()
        .find(|platform| {
            name == *platform
                || name
                    .strip_prefix(platform)
                    .is_some_and(|suffix| suffix.starts_with('-'))
        })
}
fn revision_inventory(item: &HubEntry) -> Option<u64> {
    if item.siblings.is_empty() || crate::hub::validate_commit(&item.sha).is_err() {
        return None;
    }
    item.siblings
        .iter()
        .try_fold(0u64, |total, file| total.checked_add(file.size?))
}
#[derive(Clone, Copy)]
enum Lookup<'a> {
    Discover(Option<SearchTarget<'a>>),
    Recommendation(&'a str),
}

impl<'a> Lookup<'a> {
    fn target(self) -> Option<SearchTarget<'a>> {
        match self {
            Self::Discover(target) => target,
            Self::Recommendation(platform) => Some(SearchTarget::new(platform, 1)),
        }
    }
}

fn apply_refs(entry: &mut CatalogEntry, refs: Refs, lookup: Lookup<'_>) -> Vec<(String, bool)> {
    let branches: BTreeSet<_> = refs
        .branches
        .into_iter()
        .chain(refs.tags)
        .map(|branch| branch.name)
        .filter(|name| name.len() <= 512 && branch_platform(name).is_some())
        .collect();
    let platforms: BTreeSet<_> = branches
        .iter()
        .filter_map(|name| branch_platform(name))
        .collect();
    entry.hardware = platforms
        .iter()
        .map(|name| name.to_ascii_uppercase())
        .collect::<Vec<_>>()
        .join(" / ");
    let mut revisions = Vec::new();
    let Some(fallback) = branches.first() else {
        return revisions;
    };
    if let Some(request) = lookup
        .target()
        .filter(|t| crate::hub::tp_revision_alias(t.platform))
    {
        let target = request.platform;
        let tp = request.tensor_parallel;
        if branches.contains(target) {
            revisions.push((target.to_owned(), true));
        }
        // A publisher can list TP1 on the platform branch and TP2 separately.
        // Preserve automatic single-GPU lookup and never substitute a smaller TP.
        let alias = format!("{target}-tp{tp}");
        if (tp > 1 || revisions.is_empty()) && branches.contains(&alias) {
            revisions.push((alias, true));
        }
        if !revisions.is_empty() {
            return revisions;
        }
        entry.published_build = PublishedBuild::Unavailable(if !platforms.contains(target) {
            "No build listed for this GPU"
        } else if tp > 1 {
            "No platform revision or exact TP revision listed"
        } else {
            "No automatic download for this GPU"
        });
    }
    // Another revision can supply display metadata only.
    if matches!(lookup, Lookup::Discover(..)) {
        revisions.push((fallback.clone(), false));
    }
    revisions
}

/// Only Heliopause's default IDs declare a width and host layout. A custom
/// ID leaves both platform and layout unspecified. A conflicting rank count
/// means the inventory cannot establish a complete deployment.
fn deployment(id: &str, width: u32) -> Option<PublishedDeployment> {
    let mut result = PublishedDeployment {
        id: id.to_owned(),
        tensor_parallel: width,
        platform: None,
        topology: None,
    };
    let base = id.strip_suffix("-pool").unwrap_or(id);
    let (base, topology) = match base.strip_suffix("-cluster") {
        Some(base) => (base, Topology::MultiHost),
        None => (base, Topology::SingleHost),
    };
    let Some((device, size)) = base.rsplit_once("-tp") else {
        return Some(result);
    };
    let platform = flare_helios::core::naming::PLATFORMS
        .into_iter()
        .find(|p| *p == device);
    if (device != "unknown-device" && platform.is_none())
        || size.is_empty()
        || !size.bytes().all(|b| b.is_ascii_digit())
    {
        return Some(result);
    }
    if size != width.to_string() {
        return None;
    }
    result.platform = platform;
    result.topology = Some(topology);
    Some(result)
}

/// Group graph files by deployment within the selected core directory. A
/// pooled single-GPU deployment can share a revision with multi-GPU builds.
fn published_build(remote: &HubEntry, platform: &str, entry: &mut CatalogEntry) -> PublishedBuild {
    use PublishedBuild::*;
    if remote.siblings.is_empty() || crate::hub::validate_commit(&remote.sha).is_err() {
        return Unknown;
    }
    let files = remote.siblings.iter().map(|file| file.rfilename.clone());
    let Ok(primary) = crate::hub::choose_file(files, None) else {
        return Unavailable("Cannot select a unique core file");
    };
    // A configuration can describe just one of several deployments. A larger
    // tensor-parallel size alone cannot rule out a single-GPU alternative.
    let single_gpu = remote.config["flare"]["tensor_parallel"].as_u64() == Some(1);
    let mut ranks = BTreeMap::<&str, (BTreeSet<u32>, bool)>::new();
    if let Some(directory) = primary
        .strip_suffix("model.safetensors")
        .filter(|path| path.is_empty() || path.ends_with('/'))
    {
        let prefix = format!("{directory}deployments/");
        for file in &remote.siblings {
            let Some(path) = file.rfilename.strip_prefix(&prefix) else {
                continue;
            };
            let Some((id, tail)) = path.split_once('/').filter(|(id, _)| !id.is_empty()) else {
                continue;
            };
            let Some((rank, file)) = tail.strip_prefix("rank-").and_then(|p| p.split_once('/'))
            else {
                continue;
            };
            if !matches!(file, "graphs.safetensors" | "kernels.safetensors") {
                continue;
            }
            let (graphs, malformed) = ranks.entry(id).or_default();
            if file == "graphs.safetensors" {
                match rank.parse::<u32>() {
                    Ok(index) if index.to_string() == rank => {
                        graphs.insert(index);
                    }
                    _ => *malformed = true,
                }
            }
        }
    }
    if ranks.is_empty() {
        return if single_gpu { SingleGpu } else { Unknown };
    }
    for (id, (graphs, malformed)) in ranks {
        let width = graphs.len() as u32;
        if !malformed
            && width > 0
            && graphs.iter().copied().eq(0..width)
            && let Some(listed) = deployment(id, width)
        {
            entry.deployments.push(listed);
        } else {
            entry.incomplete_deployment_ids.push(id.to_owned());
        }
    }
    let mut incomplete = !entry.incomplete_deployment_ids.is_empty();
    for d in entry.deployments.iter().filter(|d| d.tensor_parallel == 1) {
        if d.topology.is_none() || d.platform == Some(platform) {
            return SingleGpu;
        }
        incomplete = true;
    }
    if single_gpu || incomplete {
        return Unknown;
    }
    Unavailable("Only multi-GPU deployments listed")
}
fn apply_revision(entry: &mut CatalogEntry, revision: &str, remote: &HubEntry) {
    entry.revision = revision.into();
    entry.revision_bytes = revision_inventory(remote);
    entry.revision_commit = remote.sha.clone();
    entry.revision_updated_at = bounded(remote.last_modified.clone());
    if entry.downloads.is_none() {
        entry.downloads = remote.entry.downloads.filter(|&count| count > 0);
    }
    apply_config(entry, &remote.config);
}
fn enrich(mut item: HubEntry, lookup: Lookup<'_>, client: &MetadataClient<'_>) -> CatalogEntry {
    let base = format!("/api/models/{}", item.entry.id);
    if item
        .siblings
        .iter()
        .any(|file| file.rfilename == "config.json")
    {
        let revision = if crate::hub::validate_commit(&item.sha).is_ok() {
            &item.sha
        } else {
            "main"
        };
        if let Some(config) = client.optional::<Value>(
            &format!("/{}/raw/{revision}/config.json", item.entry.id),
            64 * 1024,
        ) {
            item.config = config;
            apply_config(&mut item.entry, &item.config);
        }
    }
    let Some(refs) = client.optional::<Refs>(&format!("{base}/refs"), 256 * 1024) else {
        return item.entry;
    };
    let mut best = None;
    for (revision, matches_target) in apply_refs(&mut item.entry, refs, lookup) {
        let encoded: String = url::form_urlencoded::byte_serialize(revision.as_bytes()).collect();
        let target = lookup.target().filter(|_| matches_target);
        let mut remote = match client.optional::<HubEntry>(
            &format!("{base}/revision/{encoded}?blobs=true"),
            2 * 1024 * 1024,
        ) {
            Some(remote) => remote,
            // A listed but unreadable TP revision leaves availability unknown.
            None if target.is_some_and(|t| t.tensor_parallel > 1) => HubEntry::default(),
            None => continue,
        };
        let mut candidate = item.entry.clone();
        apply_revision(&mut candidate, &revision, &remote);
        if remote
            .siblings
            .iter()
            .any(|file| file.rfilename == "config.json")
            && crate::hub::validate_commit(&remote.sha).is_ok()
            && let Some(config) = client.optional::<Value>(
                &format!("/{}/raw/{}/config.json", item.entry.id, remote.sha),
                64 * 1024,
            )
        {
            apply_config(&mut candidate, &config);
            remote.config = config;
        }
        let Some(target) = target else {
            return candidate;
        };
        candidate.published_build = published_build(&remote, target.platform, &mut candidate);
        let evidence = candidate.deployment_match(target);
        if evidence == DeploymentMatch::Listed {
            return candidate;
        }
        if best
            .as_ref()
            .is_none_or(|(previous, _)| evidence > *previous)
        {
            best = Some((evidence, candidate));
        }
    }
    best.map_or(item.entry, |(_, candidate)| candidate)
}

/// Check one prepared repository without searching the Hub or reading another
/// platform's inventory. Missing metadata leaves the recommendation hidden.
pub(crate) fn recommendation(
    id: &str,
    hardware: &str,
    closing: &AtomicBool,
) -> Option<CatalogEntry> {
    let entry = enrich(
        repository_entry(id),
        Lookup::Recommendation(hardware),
        &MetadataClient::new(Duration::from_secs(4), Some(closing)),
    );
    (!closing.load(Ordering::Acquire) && entry.published_build == PublishedBuild::SingleGpu)
        .then_some(entry)
}

/// Discover published core exports. Hub metadata never establishes trust or fit.
pub fn search(query: &str) -> crate::settings::Result<Vec<CatalogEntry>> {
    search_for_hardware(query, None)
}

/// Enrich at most 50 candidates on four workers. No enrichment request starts
/// after 12 seconds; an in-flight request has a two-second timeout.
/// If the requested branch is absent, another published platform branch supplies
/// display metadata only; `revision` records that branch without asserting fit.
pub fn search_for_hardware(
    query: &str,
    hardware: Option<&str>,
) -> crate::settings::Result<Vec<CatalogEntry>> {
    search_with_recommendation(query, hardware, None)
}

pub(crate) fn search_with_recommendation(
    query: &str,
    hardware: Option<&str>,
    recommended: Option<&str>,
) -> crate::settings::Result<Vec<CatalogEntry>> {
    search_catalog(
        query,
        hardware.map(|p| SearchTarget::new(p, 1)),
        recommended,
    )
}

/// Inspect the requested platform revision or its exact TP alias. Availability
/// hints never affect acquisition or signed deployment selection.
pub fn search_for_target(
    query: &str,
    target: Option<SearchTarget<'_>>,
) -> crate::settings::Result<Vec<CatalogEntry>> {
    search_catalog(query, target, None)
}

fn search_catalog(
    query: &str,
    target: Option<SearchTarget<'_>>,
    recommended: Option<&str>,
) -> crate::settings::Result<Vec<CatalogEntry>> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(20)))
        .build()
        .into();
    let entries = fetch_candidates(
        &agent,
        "https://huggingface.co/api/models",
        query,
        recommended,
    )?;
    let slots: Vec<_> = entries
        .iter()
        .map(|item| Mutex::new(item.entry.clone()))
        .collect();
    let cursor = AtomicUsize::new(0);
    let client = MetadataClient::new(Duration::from_secs(12), None);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                loop {
                    if client.stopped() {
                        break;
                    }
                    let index = cursor.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = entries.get(index) else {
                        break;
                    };
                    *slots[index].lock().unwrap_or_else(|e| e.into_inner()) =
                        enrich(item.clone(), Lookup::Discover(target), &client);
                }
            });
        }
    });
    Ok(slots
        .into_iter()
        .map(|slot| slot.into_inner().unwrap_or_else(|e| e.into_inner()))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn item(value: Value) -> HubEntry {
        serde_json::from_value(value).unwrap()
    }
    #[test]
    fn null_optional_fields_preserve_valid_repository_metadata() {
        let mut value = item(
            json!({"id":"author/core","author":null,"pipeline_tag":null,"downloads":null,"tags":null,"siblings":null,"sha":null,"lastModified":null,"cardData":null,"config":null}),
        );
        published_metadata(&mut value);
        assert_eq!(value.entry.author, "author");
        assert!(value.entry.task.is_empty());
        assert!(value.entry.tags.is_empty());
        assert_eq!(value.entry.downloads, None);
        assert!(value.last_modified.is_empty());
    }
    #[test]
    fn only_reported_zeros_with_tracking_evidence_are_measured() {
        let downloads = |value| {
            let mut repo = item(value);
            published_metadata(&mut repo);
            repo.entry.downloads
        };
        assert_eq!(
            downloads(json!({"downloads":null, "library_name":"flare"})),
            None
        );
        assert_eq!(downloads(json!({"config":{"model_type":"flare"}})), None);
        assert_eq!(downloads(json!({"downloads":0})), None);
        assert_eq!(
            downloads(json!({
                "downloads":0, "library_name":"hyperflare",
                "cardData":{"library_name":"hyperflare"},
                "config":{"tokenizer_config":{}},
                "siblings":[{"rfilename":"model.safetensors"},
                            {"rfilename":"folder/config.json"}]
            })),
            None
        );
        for file in [
            "config.json",
            "config.yaml",
            "hyperparams.yaml",
            "params.json",
            "meta.yaml",
        ] {
            assert_eq!(
                downloads(json!({"downloads":0, "siblings":[{"rfilename":file}]})),
                Some(0),
                "{file}"
            );
        }
        assert_eq!(downloads(json!({"downloads":42})), Some(42));
    }

    #[test]
    fn published_metadata_never_infers_context_parameters_or_precision_from_names() {
        let mut value = item(
            json!({"id":"author/27B-NVFP4-1M","pipeline_tag":"text-generation","tags":["nvfp4","mxfp8"],"cardData":{"license":"other","license_name":"lil-license-1.0","base_model":"upstream/model"},"config":{"max_position_embeddings":1048576},"safetensors":{"total":123}}),
        );
        published_metadata(&mut value);
        assert_eq!(value.entry.task, "text-generation");
        assert_eq!(value.entry.license, "lil-license-1.0");
        assert_eq!(value.entry.base_model, "upstream/model");
        assert_eq!(value.entry.quantization, "MXFP8 / NVFP4");
        assert_eq!(value.entry.context_tokens, None);
        assert_eq!(value.entry.parameter_count, None);
        apply_config(
            &mut value.entry,
            &json!({"flare":{"serving_context":1048576,"parameter_count":27000000000u64},"quantization_config":{"quant_method":"compressed-tensors"}}),
        );
        assert_eq!(value.entry.context_tokens, Some(1048576));
        assert_eq!(value.entry.parameter_count, Some(27000000000));
        assert_eq!(value.entry.quantization, "MXFP8 / NVFP4");
        let mut unknown = item(
            json!({"id":"a/NVFP4-27B-1M","config":{"quantization_config":{"quant_method":"modelopt"}}}),
        );
        published_metadata(&mut unknown);
        assert!(unknown.entry.quantization.is_empty());
        assert_eq!(unknown.entry.context_tokens, None);
        assert_eq!(unknown.entry.parameter_count, None);
    }
    #[test]
    fn revision_inventory_sums_all_files_not_repository_storage_or_one_deployment() {
        let mut value = item(
            json!({"sha":"1".repeat(40),"usedStorage":999999,"siblings":[{"rfilename":"README.md","size":13},{"rfilename":"model.safetensors","size":100},{"rfilename":"deployments/tp1/data.safetensors","size":20},{"rfilename":"deployments/tp8/data.safetensors","size":30}]}),
        );
        assert_eq!(revision_inventory(&value), Some(163));
        value.siblings[0].size = None;
        assert_eq!(revision_inventory(&value), None);
        value.siblings[0].size = Some(u64::MAX);
        assert_eq!(revision_inventory(&value), None);
        value.siblings[0].size = Some(13);
        value.sha = "invalid".into();
        assert_eq!(revision_inventory(&value), None);
    }
    fn refs(names: &[&str]) -> Refs {
        serde_json::from_value(json!({"branches": names.iter()
            .map(|name| json!({"name": name})).collect::<Vec<_>>()}))
        .unwrap()
    }

    #[test]
    fn only_downloadable_revisions_supply_build_hints() {
        let mut entry = CatalogEntry::default();
        assert_eq!(
            apply_refs(
                &mut entry,
                refs(&["gb10", "gb202-tp1", "gb202"]),
                Lookup::Discover(Some(SearchTarget::new("gb202", 1)))
            ),
            vec![("gb202".into(), true)]
        );
        assert_eq!(entry.hardware, "GB10 / GB202");
        let tagged = serde_json::from_value(json!({
            "branches":[{"name":"gb202-tp8"}], "tags":[{"name":"gb202-tp1"}]
        }))
        .unwrap();
        assert_eq!(
            apply_refs(
                &mut entry,
                tagged,
                Lookup::Discover(Some(SearchTarget::new("gb202", 1)))
            ),
            vec![("gb202-tp1".into(), true)]
        );
        assert_eq!(entry.published_build, PublishedBuild::Unknown);
        for (target, published) in [
            ("gb202", "gb202-tp8"),
            ("gb202", "gb202-tp1-custom"),
            ("ad102", "ad102-tp2"),
            ("ga102", "ga102-tp8"),
            ("gb10", "gb100-tp1"),
            ("gb10", "gb10b"),
        ] {
            let mut entry = CatalogEntry::default();
            assert_eq!(
                apply_refs(
                    &mut entry,
                    refs(&[published]),
                    Lookup::Discover(Some(SearchTarget::new(target, 1)))
                ),
                vec![(published.into(), false)]
            );
            assert!(matches!(
                entry.published_build,
                PublishedBuild::Unavailable(_)
            ));
        }
    }

    #[test]
    fn exact_platform_and_tp1_alias_match_download_rules_across_platforms() {
        for target in flare_helios::core::naming::PLATFORMS {
            for published in flare_helios::core::naming::PLATFORMS {
                for suffix in ["", "-tp1", "-tp8"] {
                    let name = format!("{published}{suffix}");
                    let mut entry = CatalogEntry::default();
                    let (revision, matched) = apply_refs(
                        &mut entry,
                        refs(&[&name]),
                        Lookup::Discover(Some(SearchTarget::new(target, 1))),
                    )
                    .pop()
                    .unwrap();
                    let expected = target == published && (suffix.is_empty() || suffix == "-tp1");
                    assert_eq!(entry.hardware, published.to_ascii_uppercase());
                    assert_eq!(revision, name);
                    assert_eq!(matched, expected, "{target} and {name}");
                    let mut recommendation = CatalogEntry::default();
                    let selected = apply_refs(
                        &mut recommendation,
                        refs(&[&name]),
                        Lookup::Recommendation(target),
                    );
                    assert_eq!(
                        selected.into_iter().next(),
                        expected.then(|| (name.clone(), true))
                    );
                    assert_eq!(recommendation.published_build, entry.published_build);
                    assert_eq!(
                        matches!(entry.published_build, PublishedBuild::Unavailable(_)),
                        !expected
                    );
                }
            }
        }
    }

    #[test]
    fn missing_platform_information_keeps_the_build_status_unknown() {
        for names in [vec![], vec!["main"], vec!["gb10unrelated", "custom-build"]] {
            let mut entry = CatalogEntry::default();
            assert_eq!(
                apply_refs(&mut entry, refs(&names), Lookup::Recommendation("gb10")),
                vec![]
            );
            assert_eq!(entry.published_build, PublishedBuild::Unknown);
        }
        for target in [None, Some("unknown")] {
            let mut entry = CatalogEntry::default();
            assert_eq!(
                apply_refs(
                    &mut entry,
                    refs(&["gb202", "gb10"]),
                    Lookup::Discover(target.map(|p| SearchTarget::new(p, 1)))
                ),
                vec![("gb10".into(), false)]
            );
            assert_eq!(entry.published_build, PublishedBuild::Unknown);
        }
        let unverified = item(json!({"hardware":"GB202", "published_build":"SingleGpu"}));
        assert_eq!(unverified.entry.published_build, PublishedBuild::Unknown);
    }

    fn published_build(remote: &HubEntry) -> PublishedBuild {
        super::published_build(remote, "gb202", &mut CatalogEntry::default())
    }

    fn revision(files: &[&str]) -> HubEntry {
        item(json!({"sha":"1".repeat(40),"siblings":files.iter()
            .map(|name| json!({"rfilename":name})).collect::<Vec<_>>()}))
    }

    #[test]
    fn missing_final_and_middle_ranks_do_not_advertise_narrower_builds() {
        for (id, extra_rank) in [
            ("gb202-tp2", None),
            ("gb202-tp2-cluster-pool", None),
            ("unknown-device-tp2", None),
            ("gb202-tp3", Some(2)),
        ] {
            let mut files = vec![
                "model.safetensors".to_owned(),
                format!("deployments/{id}/rank-0/graphs.safetensors"),
            ];
            if let Some(rank) = extra_rank {
                files.push(format!("deployments/{id}/rank-{rank}/graphs.safetensors"));
            }
            let mut remote = revision(&files.iter().map(String::as_str).collect::<Vec<_>>());
            for configured in [1, 2] {
                remote.config = json!({"flare":{"tensor_parallel":configured}});
                let mut entry = CatalogEntry::default();
                assert_eq!(
                    super::published_build(&remote, "gb202", &mut entry),
                    PublishedBuild::Unknown
                );
                assert!(entry.deployments.is_empty());
            }
        }
    }

    #[test]
    fn unrelated_files_and_malformed_siblings_leave_valid_rank_groups_visible() {
        let remote = revision(&[
            "model.safetensors",
            "deployments/README.md",
            "deployments/gb202-tp2/README.md",
            "deployments/gb202-tp2/rank-0/graphs.safetensors",
            "deployments/gb202-tp2/rank-1/graphs.safetensors",
            "deployments/broken/rank-0/graphs.safetensors",
            "deployments/broken/rank-bad/graphs.safetensors",
        ]);
        let mut entry = CatalogEntry::default();
        entry.published_build = super::published_build(&remote, "gb202", &mut entry);
        assert_eq!(entry.deployments.len(), 1);
        assert_eq!(
            entry.deployment_match(SearchTarget::new("gb202", 2)),
            DeploymentMatch::Listed
        );
        assert_eq!(entry.published_build, PublishedBuild::Unknown);
    }

    #[test]
    fn default_ids_without_device_identity_still_describe_the_host_layout() {
        for (id, platform, expected) in [
            ("unknown-device-tp2", "gb202", Topology::SingleHost),
            ("unknown-device-tp2-cluster", "gb10", Topology::MultiHost),
            (
                "unknown-device-tp2-cluster-pool",
                "gb300",
                Topology::MultiHost,
            ),
        ] {
            let remote = revision(&[
                "model.safetensors",
                &format!("deployments/{id}/rank-0/graphs.safetensors"),
                &format!("deployments/{id}/rank-1/graphs.safetensors"),
            ]);
            let mut entry = CatalogEntry::default();
            entry.published_build = super::published_build(&remote, platform, &mut entry);
            let target = SearchTarget::new(platform, 2);
            assert_eq!(entry.deployments[0].platform, None);
            assert_eq!(entry.deployments[0].topology, Some(expected));
            assert_eq!(
                entry.deployment_match(target),
                DeploymentMatch::UnknownPlatform
            );
        }
    }

    #[test]
    fn rank_groups_describe_each_deployment_independently() {
        let mut remote = revision(&[
            "model.safetensors",
            "deployments/gb202-tp2-pool/rank-0/graphs.safetensors",
            "deployments/gb202-tp2-pool/rank-1/graphs.safetensors",
            "deployments/gb202-tp3-cluster-pool/rank-2/graphs.safetensors",
            "deployments/gb202-tp3-cluster-pool/rank-1/graphs.safetensors",
            "deployments/gb202-tp3-cluster-pool/rank-0/graphs.safetensors",
            "deployments/opaque/rank-0/graphs.safetensors",
            "deployments/opaque/rank-1/graphs.safetensors",
            "deployments/gb202-tp4/rank-0/graphs.safetensors",
            "deployments/gb202-tp4/rank-2/graphs.safetensors",
            "deployments/gb10-tp2-cluster/rank-0/graphs.safetensors",
            "deployments/gb10-tp2-cluster/rank-1/graphs.safetensors",
        ]);
        remote.config = json!({"flare":{"tensor_parallel":4}});
        let mut entry = CatalogEntry::default();
        entry.published_build = super::published_build(&remote, "gb202", &mut entry);
        let evidence = |tensor_parallel, topology| {
            entry.deployment_match(SearchTarget {
                platform: "gb202",
                tensor_parallel,
                topology,
            })
        };
        assert_eq!(evidence(2, Topology::SingleHost), DeploymentMatch::Listed);
        assert_eq!(
            evidence(2, Topology::MultiHost),
            DeploymentMatch::UnknownTopology
        );
        assert_eq!(evidence(3, Topology::MultiHost), DeploymentMatch::Listed);
        assert_eq!(
            evidence(3, Topology::SingleHost),
            DeploymentMatch::Unavailable
        );
        assert_ne!(evidence(4, Topology::SingleHost), DeploymentMatch::Listed);
        assert_eq!(entry.deployments.len(), 4);
        assert_eq!(
            entry
                .deployments
                .iter()
                .filter(|d| d.topology.is_none())
                .count(),
            1
        );
        let spoofed = item(
            json!({"deployments":[{"id":"gb202-tp2","tensor_parallel":2,"topology":"single_host"}]}),
        );
        assert!(spoofed.entry.deployments.is_empty());
    }

    fn fetch_test_entry(
        target: Lookup<'_>,
        responses: &[(&str, Value)],
        close_after_last: bool,
    ) -> CatalogEntry {
        use std::{
            io::{ErrorKind, Write},
            net::TcpListener,
            thread,
        };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let closing = AtomicBool::new(false);
        let client = MetadataClient {
            endpoint: &endpoint,
            ..MetadataClient::new(Duration::from_secs(4), close_after_last.then_some(&closing))
        };
        thread::scope(|scope| {
            let lookup = scope.spawn(|| enrich(repository_entry("a/core"), target, &client));
            for (index, (path, body)) in responses.iter().enumerate() {
                let mut socket = loop {
                    match listener.accept() {
                        Ok((socket, _)) => break socket,
                        Err(e) if e.kind() == ErrorKind::WouldBlock => {
                            assert!(!lookup.is_finished(), "expected GET {path}");
                            thread::sleep(Duration::from_millis(1));
                        }
                        Err(e) => panic!("expected GET {path}: {e}"),
                    }
                };
                let (requested, _, _) = crate::hub::tests::read_http_request(&mut socket).unwrap();
                assert_eq!(requested, *path);
                if close_after_last && index + 1 == responses.len() {
                    closing.store(true, Ordering::Release);
                }
                let body = body.to_string();
                write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            }
            let entry = lookup.join().unwrap();
            assert_eq!(listener.accept().unwrap_err().kind(), ErrorKind::WouldBlock);
            entry
        })
    }

    #[test]
    fn incomplete_local_upload_stays_unknown_beside_complete_builds() {
        let local = SearchTarget::new("gb202", 2);
        let cluster = SearchTarget {
            topology: Topology::MultiHost,
            ..local
        };
        use DeploymentMatch::{Listed, Unavailable, Unknown};
        for (sibling, expected, local_status, cluster_status) in [
            (
                "gb202-tp1",
                SearchTarget::new("gb202", 1),
                Unknown,
                Unavailable,
            ),
            ("gb202-tp2-cluster", cluster, Unknown, Listed),
            ("gb202-tp2-pool", local, Listed, Unavailable),
        ] {
            let mut files = vec![
                json!({"rfilename":"model.safetensors"}),
                json!({"rfilename":"deployments/gb202-tp2/rank-0/graphs.safetensors"}),
            ];
            for rank in 0..expected.tensor_parallel {
                files.push(json!({"rfilename":
                    format!("deployments/{sibling}/rank-{rank}/graphs.safetensors")}));
            }
            let entry = fetch_test_entry(
                Lookup::Discover(Some(local)),
                &[
                    (
                        "/api/models/a/core/refs",
                        json!({"branches":[{"name":"gb202"}]}),
                    ),
                    (
                        "/api/models/a/core/revision/gb202?blobs=true",
                        json!({"sha":"1".repeat(40), "siblings":files}),
                    ),
                ],
                false,
            );
            assert_eq!(entry.deployments.len(), 1);
            assert_eq!(entry.deployment_match(expected), Listed);
            assert_eq!(entry.deployment_match(local), local_status);
            assert_eq!(entry.deployment_match(cluster), cluster_status);
        }
    }

    #[test]
    fn requested_width_and_unreadable_revisions_outrank_a_confirmed_miss() {
        let target = SearchTarget::new("gb202", 2);
        let refs = json!({"branches":[{"name":"gb202"},{"name":"gb202-tp2"}]});
        let single = json!({"sha":"1".repeat(40), "siblings":[
            {"rfilename":"model.safetensors"},
            {"rfilename":"deployments/gb202-tp1/rank-0/graphs.safetensors"}
        ]});
        let custom = json!({"sha":"2".repeat(40), "lastModified":"2026-11-05T12:00:00Z", "siblings":[
            {"rfilename":"model.safetensors"},
            {"rfilename":"deployments/custom/rank-0/graphs.safetensors"},
            {"rfilename":"deployments/custom/rank-1/graphs.safetensors"}
        ]});
        let search = |primary, alias| {
            fetch_test_entry(
                Lookup::Discover(Some(target)),
                &[
                    ("/api/models/a/core/refs", refs.clone()),
                    ("/api/models/a/core/revision/gb202?blobs=true", primary),
                    ("/api/models/a/core/revision/gb202-tp2?blobs=true", alias),
                ],
                false,
            )
        };
        let entry = search(single.clone(), custom.clone());
        assert_eq!(
            entry.deployment_match(target),
            DeploymentMatch::UnknownTopology
        );
        assert_eq!(entry.revision, "gb202-tp2");
        assert_eq!(entry.revision_updated_at, "2026-11-05T12:00:00Z");
        assert_eq!(entry.deployments[0].id, "custom");
        // A null response cannot deserialize as a Hub inventory.
        for (primary, alias, revision) in [
            (single.clone(), Value::Null, "gb202-tp2"),
            (Value::Null, single, "gb202"),
        ] {
            let entry = search(primary, alias);
            assert_eq!(entry.deployment_match(target), DeploymentMatch::Unknown);
            assert_eq!(entry.revision, revision);
            assert!(entry.revision_commit.is_empty() && entry.deployments.is_empty());
        }
        let entry = search(custom, Value::Null);
        assert_eq!(
            entry.deployment_match(target),
            DeploymentMatch::UnknownTopology
        );
        assert_eq!(entry.revision, "gb202");
    }

    #[test]
    fn exact_tp_revision_can_supply_a_build_missing_from_the_platform_branch() {
        let responses = [
            (
                "/api/models/a/core/refs",
                json!({"branches":[{"name":"gb300"},{"name":"gb300-tp1"},{"name":"gb300-tp2"}]}),
            ),
            (
                "/api/models/a/core/revision/gb300?blobs=true",
                json!({
                    "sha":"1".repeat(40), "lastModified":"2026-11-05T12:00:00Z",
                    "siblings":[{"rfilename":"model.safetensors"},
                        {"rfilename":"deployments/gb300-tp2/rank-0/graphs.safetensors"},
                        {"rfilename":"deployments/gb300-tp2/rank-1/graphs.safetensors"}]
                }),
            ),
            (
                "/api/models/a/core/revision/gb300-tp2?blobs=true",
                json!({
                    "sha":"2".repeat(40), "lastModified":"2026-12-15T12:00:00Z",
                    "siblings":[{"rfilename":"model.safetensors"},
                        {"rfilename":"deployments/gb300-tp2-cluster/rank-0/graphs.safetensors"},
                        {"rfilename":"deployments/gb300-tp2-cluster/rank-1/graphs.safetensors"}]
                }),
            ),
        ];
        let cluster = SearchTarget::new("gb300", 2);
        let local = SearchTarget {
            topology: Topology::SingleHost,
            ..cluster
        };
        let entry = fetch_test_entry(Lookup::Discover(Some(local)), &responses[..2], false);
        assert_eq!(entry.revision, "gb300");
        assert_eq!(entry.deployment_match(local), DeploymentMatch::Listed);
        let entry = fetch_test_entry(Lookup::Discover(Some(cluster)), &responses, false);
        assert_eq!(entry.revision, "gb300-tp2");
        assert_eq!(entry.revision_updated_at, "2026-12-15T12:00:00Z");
        assert_eq!(entry.deployment_match(cluster), DeploymentMatch::Listed);
        assert_eq!(entry.deployment_match(local), DeploymentMatch::Unavailable);
    }

    #[test]
    fn single_gpu_offload_remains_visible_alongside_larger_deployments() {
        let mut remote = revision(&[
            "model.safetensors",
            "weights/layer-000.safetensors",
            "deployments/gb202-tp2/rank-0/graphs.safetensors",
            "deployments/gb202-tp2/rank-1/graphs.safetensors",
            "deployments/gb202-tp1-pool/rank-0/graphs.safetensors",
            "deployments/gb202-tp1-pool/rank-0/extents-experts-dir.safetensors",
        ]);
        remote.config = json!({"flare":{"tensor_parallel":2}});
        for file in &mut remote.siblings {
            file.size = Some(128 << 30);
        }
        assert_eq!(revision_inventory(&remote), Some(768 << 30));
        assert_eq!(published_build(&remote), PublishedBuild::SingleGpu);
        remote.siblings.reverse();
        assert_eq!(published_build(&remote), PublishedBuild::SingleGpu);
    }

    #[test]
    fn only_complete_multi_gpu_layouts_exclude_a_selected_core() {
        let mut remote = revision(&[
            "folder/model.safetensors",
            "folder/deployments/opaque/rank-0/graphs.safetensors",
            "folder/deployments/opaque/rank-1/graphs.safetensors",
            "deployments/unrelated/rank-0/graphs.safetensors",
        ]);
        assert_eq!(
            published_build(&remote),
            PublishedBuild::Unavailable("Only multi-GPU deployments listed")
        );
        remote.config = json!({"flare":{"tensor_parallel":1}});
        assert_eq!(published_build(&remote), PublishedBuild::Unknown);
        remote.config = Value::Null;
        remote.siblings[2].rfilename = "folder/deployments/opaque/rank-2/graphs.safetensors".into();
        assert_eq!(published_build(&remote), PublishedBuild::Unknown);
        remote.siblings[2].rfilename = "folder/deployments/opaque/rank-1/graphs.safetensors".into();
        remote.siblings[3].rfilename = "folder/deployments/pool/rank-0/kernels.safetensors".into();
        assert_eq!(published_build(&remote), PublishedBuild::Unknown);
        remote.sha.clear();
        assert_eq!(published_build(&remote), PublishedBuild::Unknown);
    }

    #[test]
    fn primary_selection_handles_packed_cores_companions_and_missing_inventories() {
        for files in [
            vec!["README.md"],
            vec!["first.safetensors", "second.safetensors"],
        ] {
            assert!(matches!(
                published_build(&revision(&files)),
                PublishedBuild::Unavailable(_)
            ));
        }
        assert_eq!(published_build(&revision(&[])), PublishedBuild::Unknown);
        let blob = format!("{}.safetensors", "a".repeat(64));
        let mut packed = revision(&[
            "large-tp8.safetensors",
            "large-data-01-of-02.safetensors",
            &blob,
        ]);
        assert_eq!(published_build(&packed), PublishedBuild::Unknown);
        packed.config = json!({"flare":{"tensor_parallel":8}});
        assert_eq!(published_build(&packed), PublishedBuild::Unknown);
        packed.config = json!({"flare":{"tensor_parallel":1}});
        assert_eq!(published_build(&packed), PublishedBuild::SingleGpu);
        packed.sha = "bad".into();
        assert_eq!(published_build(&packed), PublishedBuild::Unknown);
    }
    #[test]
    fn update_time_belongs_to_the_resolved_build_revision() {
        let mut repository = item(json!({
            "id": "author/core",
            "lastModified": "2026-11-09T03:41:33.000Z"
        }));
        assert!(repository.entry.revision_updated_at.is_empty());
        let remote = item(json!({
            "sha": "1".repeat(40),
            "lastModified": "2026-11-05T18:06:29.000Z",
            "siblings": [{"rfilename": "model.safetensors", "size": 123}]
        }));
        apply_revision(&mut repository.entry, "gb10", &remote);
        assert_eq!(repository.entry.revision, "gb10");
        assert_eq!(repository.entry.revision_commit, "1".repeat(40));
        assert_eq!(repository.entry.revision_bytes, Some(123));
        assert_eq!(
            repository.entry.revision_updated_at,
            "2026-11-05T18:06:29.000Z"
        );
        for missing in [json!({}), json!({"lastModified": null})] {
            apply_revision(&mut repository.entry, "gb202", &item(missing));
            assert_eq!(repository.entry.revision, "gb202");
            assert!(repository.entry.revision_updated_at.is_empty());
        }
    }
    #[test]
    fn closing_during_a_recommendation_stops_the_next_request() {
        let responses = [
            (
                "/api/models/a/core/refs",
                json!({"branches": [{"name": "gb10"}]}),
            ),
            (
                "/api/models/a/core/revision/gb10?blobs=true",
                json!({
                    "sha": "1".repeat(40), "siblings": [{"rfilename": "config.json"}]
                }),
            ),
        ];
        for stop_after in 1..=responses.len() {
            let entry = fetch_test_entry(
                Lookup::Recommendation("gb10"),
                &responses[..stop_after],
                true,
            );
            assert_eq!(entry.hardware, "GB10");
            assert_eq!(entry.revision == "gb10", stop_after == 2);
        }
    }
    #[test]
    fn optional_enrichment_failure_preserves_legacy_candidates() {
        let values = vec![item(
            json!({"id":"a/Qwen-FLARE","siblings":[{"rfilename":"publisher.json"}],"tags":["nvfp4"],"lastModified":"2026-11-09T03:41:33.000Z","cardData":{"license":"mit"}}),
        )];
        let mut found = candidates(values, " QWEN ", None);
        assert_eq!(found.len(), 1);
        let result = enrich(
            found.remove(0),
            Lookup::Discover(Some(SearchTarget::new("gb10", 1))),
            &MetadataClient::new(Duration::ZERO, None),
        );
        assert_eq!(result.author, "a");
        assert_eq!(result.license, "mit");
        assert_eq!(result.quantization, "NVFP4");
        assert_eq!(result.revision_bytes, None);
        assert!(result.revision_updated_at.is_empty());
        assert_eq!(result.published_build, PublishedBuild::Unknown);
    }
    #[test]
    fn duplicate_queries_combine_counts_and_tracking_evidence_in_either_order() {
        let inventory = item(json!({
            "id":"a/core", "tags":["flare-runtime-core"], "sha":"1".repeat(40),
            "siblings":[{"rfilename":"config.json"}]
        }));
        let config = item(json!({
            "id":"a/core", "config":{"flare":{"serving_context":8192}}
        }));
        for count in [0, 42] {
            let reported = item(json!({"id":"a/core", "downloads":count}));
            for batch in [
                [reported.clone(), inventory.clone(), config.clone()],
                [config.clone(), inventory.clone(), reported],
            ] {
                let found = candidates(batch, "", None);
                assert_eq!(found.len(), 1);
                assert_eq!(found[0].entry.downloads, Some(count));
                assert_eq!(found[0].entry.context_tokens, Some(8192));
                assert_eq!(found[0].siblings[0].rfilename, "config.json");
                assert_eq!(found[0].sha, "1".repeat(40));
            }
        }
    }

    #[test]
    fn duplicate_queries_keep_qualifying_core_inventory_and_combine_counts() {
        let non_qualifying = item(json!({
            "id":"a/core", "sha":"2".repeat(40), "downloads": 7,
            "siblings":[{"rfilename":"README.md"}]
        }));
        let qualifying = item(json!({
            "id":"a/core", "tags":["flare-runtime-core"], "sha":"1".repeat(40),
            "siblings":[{"rfilename":"config.json"}]
        }));
        for batch in [
            [non_qualifying.clone(), qualifying.clone()],
            [qualifying, non_qualifying],
        ] {
            let found = candidates(batch, "", None);
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].entry.downloads, Some(7));
            assert_eq!(found[0].siblings[0].rfilename, "config.json");
            assert_eq!(found[0].sha, "1".repeat(40));
        }
    }

    #[test]
    fn duplicate_non_qualifying_positive_count_keeps_qualifying_core_inventory() {
        let qualifying_untracked = item(json!({
            "id":"a/core", "sha":"1".repeat(40),
            "siblings":[{"rfilename":"publisher.json"}, {"rfilename":"model.safetensors"}]
        }));
        let non_qualifying_positive = item(json!({
            "id":"a/core", "sha":"2".repeat(40), "downloads": 7,
            "siblings":[{"rfilename":"README.md"}]
        }));
        for batch in [
            [qualifying_untracked.clone(), non_qualifying_positive.clone()],
            [non_qualifying_positive, qualifying_untracked],
        ] {
            let found = candidates(batch, "", None);
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].entry.downloads, Some(7));
            assert_eq!(found[0].sha, "1".repeat(40));
            assert_eq!(found[0].siblings[0].rfilename, "publisher.json");
        }
    }

    fn ranked_core(name: &str, downloads: Option<u64>, minute: Option<u64>) -> HubEntry {
        let mut value = json!({
            "id":format!("a/{name}"), "tags":["flare-runtime-core"],
            "downloads":downloads,
        });
        if downloads == Some(0) {
            value["siblings"] = json!([{"rfilename":"config.json"}]);
        }
        if let Some(minute) = minute {
            value["lastModified"] = json!(format!("2026-01-01T00:{minute:02}:00Z"));
        }
        item(value)
    }

    #[test]
    fn platform_revisions_only_supply_positive_download_counts() {
        let mut remote = revision(&["config.json"]);
        for (count, expected) in [(0, None), (42, Some(42))] {
            remote.entry.downloads = Some(count);
            let untracked = ranked_core("core", None, None);
            let entries = candidates([untracked], "", Some("a/recommended"));
            assert_eq!(entries.len(), 2);
            for mut item in entries {
                apply_revision(&mut item.entry, "gb202", &remote);
                assert_eq!(item.entry.downloads, expected, "{}", item.entry.id);
            }
        }
    }

    #[test]
    fn download_groups_break_ties_by_repository_update_time_then_id() {
        let found = candidates(
            [
                ranked_core("zero-missing-ts", Some(0), None),
                ranked_core("zero-a", Some(0), Some(5)),
                ranked_core("zero-c", Some(0), Some(6)),
                ranked_core("zero-b", Some(0), Some(6)),
                ranked_core("untracked-missing-ts", None, None),
                ranked_core("untracked-c", None, Some(4)),
                ranked_core("untracked-a", None, Some(3)),
                ranked_core("untracked-b", None, Some(4)),
                ranked_core("positive-a", Some(1), Some(1)),
                ranked_core("positive-c", Some(1), Some(2)),
                ranked_core("positive-b", Some(1), Some(2)),
                ranked_core("popular", Some(42), Some(0)),
            ],
            "",
            None,
        );
        let ids: Vec<_> = found.iter().map(|item| item.entry.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "a/popular",
                "a/positive-b",
                "a/positive-c",
                "a/positive-a",
                "a/untracked-b",
                "a/untracked-c",
                "a/untracked-a",
                "a/untracked-missing-ts",
                "a/zero-b",
                "a/zero-c",
                "a/zero-a",
                "a/zero-missing-ts",
            ]
        );
    }

    #[test]
    fn catalog_limit_reserves_untracked_places_and_fills_unused_places() {
        for (available, expected) in [
            ([55, 10, 5], [40, 10, 0]),
            ([55, 30, 0], [25, 25, 0]),
            ([55, 0, 0], [50, 0, 0]),
            ([5, 55, 5], [5, 45, 0]),
            ([15, 30, 10], [15, 30, 5]),
            ([25, 25, 5], [25, 25, 0]),
        ] {
            let [positive, untracked, zero] = available;
            let popular =
                (1..=positive).map(|i| ranked_core(&format!("positive-{i}"), Some(i), Some(0)));
            let recent =
                (1..=untracked).map(|i| ranked_core(&format!("untracked-{i}"), None, Some(i)));
            let measured =
                (1..=zero).map(|i| ranked_core(&format!("zero-{i}"), Some(0), Some(i)));
            let found = candidates(popular.chain(recent).chain(measured), "", None);
            let mut ids = Vec::new();
            for ((group, count), keep) in ["positive", "untracked", "zero"]
                .into_iter()
                .zip(available)
                .zip(expected)
            {
                ids.extend(
                    (1..=count)
                        .rev()
                        .take(keep)
                        .map(|i| format!("a/{group}-{i}")),
                );
            }
            let actual: Vec<_> = found.into_iter().map(|item| item.entry.id).collect();
            assert_eq!(actual, ids, "{available:?}");
        }
    }

    #[test]
    fn recommendation_gets_one_lookup_even_outside_the_popular_results() {
        let recommended = "publisher/prepared";
        let popular = (1..=55).map(|i| {
            item(json!({
                "id":format!("author/core-{i}"), "tags":["flare-runtime-core"], "downloads":i
            }))
        });
        let mut entries = candidates(popular, "", Some(recommended));
        assert_eq!(entries.len(), 51);
        assert_eq!(entries[0].entry.id, recommended);
        assert_eq!(entries[0].entry.author, "publisher");
        assert_eq!(entries[0].entry.downloads, None);
        assert_eq!(entries[1].entry.downloads, Some(55));
        // Fallback revision lookup populates a measured count for an omitted recommendation.
        apply_revision(
            &mut entries[0].entry,
            "gb202",
            &item(json!({"downloads": 88, "sha": "1".repeat(40)})),
        );
        assert_eq!(entries[0].entry.downloads, Some(88));
        let listed = item(json!({
            "id":recommended, "tags":["flare-runtime-core"], "downloads":19,
            "cardData":{"license":"mit"}
        }));
        let entries = candidates([listed.clone(), listed], "display alias", Some(recommended));
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].entry.license, "mit");
        assert_eq!(entries[0].entry.downloads, Some(19));
    }

    #[test]
    fn project_tags_require_a_core_hint_and_runtime_tags_identify_cores() {
        for project in ["flare", "hyperflare"] {
            let found = candidates(
                [
                    item(json!({"id":"a/model-FLARE","tags":[project]})),
                    item(json!({"id":"a/model-HyperFlare-tp1","tags":[project]})),
                    item(json!({"id":"a/predictor","tags":[project]})),
                    item(json!({"id":"a/model-HyperFlare","tags":["unrelated"]})),
                ],
                "",
                None,
            );
            assert_eq!(
                found
                    .iter()
                    .map(|item| item.entry.id.as_str())
                    .collect::<Vec<_>>(),
                ["a/model-FLARE", "a/model-HyperFlare-tp1"]
            );
            for kind in ["core", "package"] {
                let tag = format!("{project}-runtime-{kind}");
                let found = candidates(
                    [
                        item(json!({"id":"a/checkpoint","tags":[tag]})),
                        item(json!({"id":"a/config","config":{"model_type":tag}})),
                        item(json!({"id":"a/other","tags":[format!("{tag}-tools")]})),
                    ],
                    "",
                    None,
                );
                assert_eq!(found.len(), 2);
                assert_eq!(found[0].entry.id, "a/checkpoint");
                assert_eq!(found[1].entry.id, "a/config");
            }
        }
    }

    #[test]
    fn independent_hub_searches_find_cores_with_checkpoint_names() {
        use std::{
            io::{ErrorKind, Write},
            net::TcpListener,
            thread,
        };

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let endpoint = format!("http://{}/api/models", listener.local_addr().unwrap());
        let agent = MetadataClient::new(Duration::from_secs(2), None).agent;
        let mut requests = BTreeSet::new();
        let found = thread::scope(|scope| {
            let lookup = scope.spawn(|| fetch_candidates(&agent, &endpoint, "model", None));
            while !lookup.is_finished() {
                let mut socket = match listener.accept() {
                    Ok((socket, _)) => socket,
                    Err(error) if error.kind() == ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(1));
                        continue;
                    }
                    Err(error) => panic!("expected a Hub search: {error}"),
                };
                let (path, _, _) = crate::hub::tests::read_http_request(&mut socket).unwrap();
                let url = url::Url::parse(&endpoint).unwrap().join(&path).unwrap();
                let filters: Vec<_> = url
                    .query_pairs()
                    .filter(|(key, _)| key == "filter" || key == "search")
                    .collect();
                assert_eq!(filters.len(), 1);
                let (key, value) = &filters[0];
                assert!(requests.insert(format!("{key}={value}")));
                let body = match (key.as_ref(), value.as_ref()) {
                    ("search", "flare") => {
                        write!(socket, "HTTP/1.1 503 Unavailable\r\nConnection: close\r\n\r\n").unwrap();
                        continue;
                    }
                    ("search", "hyperflare") => json!([{"id":"a/model-HYPERFLARE","tags":["hyperflare"]}]),
                    ("filter", "hyperflare") => json!([
                        {"id":"a/model-HYPERFLARE","tags":["hyperflare"]},
                        {"id":"a/model","tags":["hyperflare"],"siblings":[{"rfilename":"publisher.json"}]},
                    ]),
                    ("filter", "flare") => json!([]),
                    ("filter", tag) => json!([{"id":format!("a/model-{tag}"),"tags":[tag]}]),
                    _ => panic!("unexpected search {path}"),
                }.to_string();
                write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            }
            lookup.join().unwrap().unwrap()
        });
        assert_eq!(requests.len(), 8);
        assert_eq!(found.len(), 6);
        assert_eq!(found[0].entry.id, "a/model");
        assert_eq!(found[1].entry.id, "a/model-HYPERFLARE");
    }

    #[test]
    fn query_deduplicates_sorts_and_rejects_generic_tag_matches() {
        let found = candidates(
            vec![
                item(json!({"id":"a/CORE","tags":["flare-runtime-package"],"downloads":3})),
                item(json!({"id":"a/CORE","tags":["flare-runtime-package"],"downloads":3})),
                item(json!({"id":"b/core","tags":["flare-runtime-core"],"downloads":5})),
                item(json!({"id":"a/core@main","tags":["flare-runtime-core"]})),
                item(json!({"id":"a/solar-forecaster","tags":["flare"]})),
                item(json!({"id":"a/Flare-TTS","tags":["flare"]})),
            ],
            "core",
            None,
        );
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].entry.id, "b/core");
        assert_eq!(found[1].entry.id, "a/CORE");
    }
}
