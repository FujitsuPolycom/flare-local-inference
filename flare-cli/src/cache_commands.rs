/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Discover published cores and manage locally prepared models.

mod search;

use std::{
    collections::BTreeMap,
    io::{self, Write},
    path::{Path, PathBuf},
};

use flare_helios::core::cache::{self, Root};

use crate::cache_support::resolve_model;
use crate::download_cache::{self, Inspection, Reclaimed};
use crate::inspect::{Canvas, bytes, text, thousands};
use serde_json::Value;

use crate::cli::{
    CacheArgs, CacheCommand, CacheDownloads, CacheGc, CacheList, CacheRemove, CacheSpec,
};

pub fn run(args: CacheArgs) -> Result<(), Box<dyn std::error::Error>> {
    let model_root = || -> Result<PathBuf, Box<dyn std::error::Error>> {
        crate::cache_support::model_root(args.core_cache.as_deref())
            .map_err(|error| error.to_string().into())
    };
    let root = || -> Result<Root, Box<dyn std::error::Error>> { Ok(Root::open(model_root()?)?) };
    match args.command {
        CacheCommand::Search(options) => search::run(options, args.plain),
        CacheCommand::List(list) => list_entries(&root()?, list, args.plain),
        CacheCommand::Inspect(mut inspect) => {
            inspect.plain |= args.plain;
            crate::inspect::run(inspect)
        }
        CacheCommand::Download(download) => crate::hub::run_download(download),
        CacheCommand::Downloads(downloads) => show_downloads(&model_root()?, downloads, args.plain),
        CacheCommand::Select(spec) => select(&root()?, spec, args.plain),
        CacheCommand::Remove(remove) => remove_entry(&root()?, remove, args.plain),
        CacheCommand::Gc(gc) => collect(&root()?, gc, args.plain),
    }
}

fn write_to<W: Write>(writer: &mut W, content: &str) -> Result<(), Box<dyn std::error::Error>> {
    match writer.write_all(content.as_bytes()) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn write_line_to<W: Write>(
    writer: &mut W,
    content: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    match writer
        .write_all(content.as_bytes())
        .and_then(|()| writer.write_all(b"\n"))
    {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn write_stdout(content: &str) -> Result<(), Box<dyn std::error::Error>> {
    let mut stdout = io::stdout().lock();
    write_to(&mut stdout, content)
}

fn write_stdout_line(content: &str) -> Result<(), Box<dyn std::error::Error>> {
    let mut stdout = io::stdout().lock();
    write_line_to(&mut stdout, content)
}

fn show_downloads(
    model_root: &Path,
    downloads: CacheDownloads,
    plain: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let parent = downloads.cache_dir.as_deref().unwrap_or(model_root);
    let inspection = download_cache::inspect(parent, model_root)?;
    if downloads.json {
        write_stdout_line(&serde_json::to_string_pretty(&inspection)?)?;
    } else {
        write_stdout(&render_downloads(&inspection, plain))?;
    }
    Ok(())
}

fn split(spec: &str) -> Result<(String, String), Box<dyn std::error::Error>> {
    let (model, version) = spec.rsplit_once('@').ok_or("expected MODEL@VERSION")?;
    if model.is_empty() || version.is_empty() {
        return Err("expected MODEL@VERSION".into());
    }
    Ok((model.to_owned(), version.to_owned()))
}

/// Unique-inode accounting for one entry tree.
///
/// Logical bytes are the sizes recorded in the manifest and in the files. Physical bytes are the
/// allocated blocks, so sparse files and hard links are not over-counted as disk usage. On
/// platforms without block accounting the physical figures are reported as unavailable.
#[derive(Default)]
struct Usage {
    logical_bytes: u64,
    physical_bytes: Option<u64>,
    shared_logical_bytes: u64,
    shared_physical_bytes: Option<u64>,
    single_physical_bytes: Option<u64>,
    files: usize,
    shared_objects: usize,
}

impl Usage {
    fn with_physical_accounting() -> Self {
        Self {
            physical_bytes: Some(0),
            shared_physical_bytes: Some(0),
            single_physical_bytes: Some(0),
            ..Default::default()
        }
    }

    fn add_inode(
        &mut self,
        logical: u64,
        physical: Option<u64>,
        links: u64,
    ) -> Result<(), &'static str> {
        self.logical_bytes = self
            .logical_bytes
            .checked_add(logical)
            .ok_or("cache logical byte count overflow")?;
        if let Some(physical) = physical {
            self.physical_bytes = Some(
                self.physical_bytes
                    .unwrap_or(0)
                    .checked_add(physical)
                    .ok_or("cache physical byte count overflow")?,
            );
        }
        self.files += 1;
        if links > 1 {
            self.shared_logical_bytes = self
                .shared_logical_bytes
                .checked_add(logical)
                .ok_or("cache shared logical byte count overflow")?;
            if let Some(physical) = physical {
                self.shared_physical_bytes = Some(
                    self.shared_physical_bytes
                        .unwrap_or(0)
                        .checked_add(physical)
                        .ok_or("cache shared physical byte count overflow")?,
                );
            }
            self.shared_objects += 1;
        } else if let Some(physical) = physical {
            self.single_physical_bytes = Some(
                self.single_physical_bytes
                    .unwrap_or(0)
                    .checked_add(physical)
                    .ok_or("cache unshared physical byte count overflow")?,
            );
        }
        Ok(())
    }
}

#[cfg(unix)]
fn usage(directory: &Path) -> Result<Usage, Box<dyn std::error::Error>> {
    use std::os::unix::fs::MetadataExt;
    let mut seen: BTreeMap<(u64, u64), (u64, u64, u64)> = BTreeMap::new();
    let mut stack = vec![directory.to_path_buf()];
    while let Some(path) = stack.pop() {
        for entry in std::fs::read_dir(&path)? {
            let entry = entry?;
            let metadata = std::fs::symlink_metadata(entry.path())?;
            if metadata.is_dir() {
                stack.push(entry.path());
                continue;
            }
            if !metadata.is_file() {
                continue;
            }
            let physical = metadata
                .blocks()
                .checked_mul(512)
                .ok_or("cache physical byte count overflow")?;
            seen.insert(
                (metadata.dev(), metadata.ino()),
                (metadata.len(), physical, metadata.nlink()),
            );
        }
    }
    let mut usage = Usage::with_physical_accounting();
    for (logical, physical, links) in seen.values() {
        usage.add_inode(*logical, Some(*physical), *links)?;
    }
    Ok(usage)
}

#[cfg(windows)]
fn usage(directory: &Path) -> Result<Usage, Box<dyn std::error::Error>> {
    let mut seen: BTreeMap<(u64, u64), (u64, u64)> = BTreeMap::new();
    let mut stack = vec![directory.to_path_buf()];
    while let Some(path) = stack.pop() {
        for entry in std::fs::read_dir(&path)? {
            let entry = entry?;
            let metadata = std::fs::symlink_metadata(entry.path())?;
            if metadata.is_dir() {
                stack.push(entry.path());
                continue;
            }
            if metadata.is_file() {
                let (identity, links) = crate::windows::file_identity(&entry.path())
                    .ok_or("cannot read file identity for cache usage accounting")?;
                seen.insert(identity, (metadata.len(), links));
            }
        }
    }
    let mut usage = Usage::default();
    for (_, (logical, links)) in seen {
        usage.add_inode(logical, None, links)?;
    }
    Ok(usage)
}

fn reclaimable_summary(
    leased: bool,
    selected: Option<bool>,
    physical: Option<u64>,
    shared_objects: usize,
    single_physical: Option<u64>,
) -> (Option<u64>, Option<&'static str>) {
    if leased {
        (None, Some("leased by a running process"))
    } else if selected == Some(true) {
        (None, Some("selected default"))
    } else if selected.is_none() {
        (None, Some("default selection could not be read"))
    } else if physical.is_none() {
        (
            None,
            Some("allocated-block accounting is unavailable on this platform"),
        )
    } else if shared_objects > 0 {
        (
            single_physical,
            Some(
                "allocated bytes of single-linked inodes only; shared or externally hardlinked objects are excluded",
            ),
        )
    } else {
        (physical, None)
    }
}

fn build_list_document(root: &Root, list: &CacheList) -> Result<Value, Box<dyn std::error::Error>> {
    let models = match &list.model {
        Some(model) => vec![resolve_model(root, model).map_err(|error| error.to_string())?],
        None => root
            .models()?
            .into_iter()
            .map(|key| {
                let identity = cache::model_identity(&key).unwrap_or_else(|_| key.clone());
                (key, identity)
            })
            .collect(),
    };
    let mut documents = Vec::new();
    let mut hub_cores = Vec::new();
    let mut hub_rows = Vec::new();
    for (model, identity) in models {
        let (default, default_error) = match root.ref_entry(&model) {
            Ok(default) => (default, None),
            Err(error) => (None, Some(error.to_string())),
        };
        let versions = match root.versions(&model) {
            Ok(versions) => versions,
            Err(error) => {
                // One unreadable model must not hide the rest of the cache.
                let mut model_doc = serde_json::json!({
                    "model": identity,
                    "model_key": model,
                    "default": default,
                    "versions": [],
                    "error": error.to_string(),
                });
                if let Some(default_error) = default_error {
                    model_doc["default_error"] = serde_json::json!(default_error);
                }
                documents.push(model_doc);
                continue;
            }
        };
        let mut entries = Vec::new();
        for version in versions {
            let selected = if default_error.is_some() {
                None
            } else {
                Some(default.as_deref() == Some(version.as_str()))
            };
            let report = (|| -> Result<_, Box<dyn std::error::Error>> {
                let leased = root.is_leased(&model, &version)?;
                let entry = root.entry(&model, &version)?;
                let summary = root.summarize_entry(&entry)?;
                let usage = usage(entry.directory())?;
                let ready_sizes = summary
                    .deployments
                    .iter()
                    .filter(|deployment| deployment.ready)
                    .map(|deployment| deployment.tensor_parallel)
                    .collect();
                let (hub_core, hub_metadata_error) =
                    match flare::hub::InstalledHubCore::read(root, &entry, ready_sizes) {
                        Ok(core) => (core, None),
                        Err(error) => (None, Some(error.to_string())),
                    };
                Ok((leased, summary, usage, hub_core, hub_metadata_error))
            })();
            let (leased, summary, usage, hub_core, hub_metadata_error) = match report {
                Ok(values) => values,
                Err(error) => {
                    // One unreadable entry must not hide the rest of the cache.
                    entries.push(serde_json::json!({
                        "model": identity,
                        "model_key": model,
                        "version": version,
                        "default": selected,
                        "error": error.to_string(),
                    }));
                    continue;
                }
            };
            // Physical reclamation is only attributable when this entry owns the only link to
            // its bytes, nothing leases it, and default selection is known. Otherwise report why
            // it is unavailable.
            let physical = usage.physical_bytes;
            let (reclaimable, reclaimable_note) = reclaimable_summary(
                leased,
                selected,
                physical,
                usage.shared_objects,
                usage.single_physical_bytes,
            );
            if let Some(hub_core) = hub_core {
                hub_rows.push((documents.len(), entries.len()));
                hub_cores.push(hub_core);
            }
            let mut row = serde_json::json!({
                "model": identity,
                "model_key": model,
                "version": version,
                "default": selected,
                "leased": leased,
                "metadata": "unverified",
                "form": summary.form,
                "format_version": summary.format_version,
                "model_identity": summary.model_identity,
                "hardware_identity": summary.hardware_identity,
                "payloads": summary.payloads,
                "logical_bytes": summary.logical_bytes,
                "disk_logical_bytes": usage.logical_bytes,
                "disk_physical_bytes": physical,
                "shared_logical_bytes": usage.shared_logical_bytes,
                "shared_physical_bytes": usage.shared_physical_bytes,
                "files": usage.files,
                "shared_objects": usage.shared_objects,
                "reclaimable_bytes": reclaimable,
                "reclaimable_note": reclaimable_note,
                "deployments": summary.deployments.iter().map(|deployment| serde_json::json!({
                    "id": deployment.id,
                    "tensor_parallel": deployment.tensor_parallel,
                    "ready": deployment.ready,
                    "pages": deployment.pages,
                    "state_rows": deployment.state_rows,
                    "max_sequence_tokens": deployment.max_sequence_tokens,
                    "prefill_chunk_size": deployment.prefill_chunk_size,
                })).collect::<Vec<_>>(),
            });
            if let Some(hub_error) = hub_metadata_error {
                row["hub_metadata_error"] = serde_json::json!(hub_error);
            }
            entries.push(row);
        }
        let mut model_doc = serde_json::json!({
            "model": identity,
            "model_key": model,
            "default": default,
            "versions": entries,
        });
        if let Some(default_error) = default_error {
            model_doc["default_error"] = serde_json::json!(default_error);
        }
        documents.push(model_doc);
    }
    let options = flare::options::HubOptions {
        offline: list.offline,
        ..Default::default()
    };
    for ((model, version), report) in hub_rows
        .into_iter()
        .zip(flare::hub::check_core_updates(&options, &hub_cores))
    {
        let row = &mut documents[model]["versions"][version];
        row["installed_updated_at"] = serde_json::json!(report.installed_updated_at);
        row["update_available"] = serde_json::json!(report.update_available);
        row["update_commit"] =
            serde_json::json!(report.update.as_ref().map(|update| &update.commit));
        row["update_updated_at"] = serde_json::json!(
            report
                .update
                .as_ref()
                .map(|update| update.updated_at.as_str())
                .filter(|date| !date.is_empty())
        );
    }
    Ok(serde_json::json!({
        "cache": root.path().display().to_string(),
        "models": documents,
    }))
}

fn list_entries(
    root: &Root,
    list: CacheList,
    plain: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let document = build_list_document(root, &list)?;
    if list.json {
        write_stdout_line(&serde_json::to_string_pretty(&document)?)?;
    } else {
        write_stdout(&render_list(&document, Canvas::terminal(plain)))?;
    }
    Ok(())
}

fn entry_result(
    title: &str,
    model: &str,
    version: &str,
    plain: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut output = Canvas::terminal(plain);
    output.heading(title);
    output.row("Model", &text(&Value::String(model.into())));
    output.row("Version", &text(&Value::String(version.into())));
    write_stdout(&output.finish())
}

fn amount(value: &Value) -> String {
    value.as_u64().map_or_else(|| "unavailable".into(), bytes)
}

fn count(value: &Value) -> String {
    value.as_u64().map_or_else(|| "—".into(), thousands)
}

fn render_list(document: &Value, mut output: Canvas) -> String {
    let models = document["models"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let versions: usize = models
        .iter()
        .map(|model| model["versions"].as_array().map_or(0, Vec::len))
        .sum();
    let has_model_errors = models
        .iter()
        .any(|model| model.get("error").is_some() || model.get("default_error").is_some());
    output.heading("Local models");
    output.row("Storage", &text(&document["cache"]));
    if versions == 0 && !has_model_errors {
        output.note("No local model versions found.");
        return output.finish();
    }
    output.row(
        "Available",
        &format!(
            "{} model{} · {} version{}",
            models.len(),
            if models.len() == 1 { "" } else { "s" },
            versions,
            if versions == 1 { "" } else { "s" }
        ),
    );
    for model in models {
        output.heading(&text(&model["model"]));
        if let Some(default_error) = model.get("default_error") {
            output.row("Default", &format!("unreadable · {}", text(default_error)));
        }
        if let Some(model_error) = model.get("error") {
            output.row("Status", "UNREADABLE");
            output.row("Error", &text(model_error));
            output.note("");
            continue;
        }
        for entry in model["versions"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[])
        {
            let mut status = Vec::new();
            if entry["default"] == true {
                status.push("DEFAULT");
            }
            if entry["leased"] == true {
                status.push("IN USE");
            }
            if entry.get("error").is_some() {
                status.push("UNREADABLE");
            }
            let version = text(&entry["version"]);
            output.row(
                "Version",
                &if status.is_empty() {
                    version
                } else {
                    format!("{version}  [{}]", status.join(" · "))
                },
            );
            if let Some(error) = entry.get("error") {
                output.row("Error", &text(error));
                output.note("");
                continue;
            }
            if let Some(hub_error) = entry.get("hub_metadata_error") {
                output.row("Hub metadata", &format!("unreadable · {}", text(hub_error)));
            }
            if let Some(installed) = entry.get("installed_updated_at") {
                let date = |value: &Value| {
                    if value.is_null() {
                        "unavailable".into()
                    } else {
                        text(value)
                    }
                };
                output.row("Last updated", &date(installed));
                let available = entry["update_available"].as_bool();
                let availability = match available {
                    Some(true) => "yes",
                    Some(false) => "no",
                    None => "unavailable",
                };
                output.row("Update available", availability);
                if available == Some(true) {
                    output.row("Update date", &date(&entry["update_updated_at"]));
                }
            }
            output.row(
                "Format",
                &format!(
                    "{} v{}",
                    text(&entry["form"]),
                    text(&entry["format_version"])
                ),
            );
            output.row("Disk used", &amount(&entry["disk_physical_bytes"]));
            output.row(
                "Shared files",
                &format!(
                    "{} · {} hardlinked objects",
                    amount(&entry["shared_logical_bytes"]),
                    count(&entry["shared_objects"])
                ),
            );
            output.row(
                "Payload / file size",
                &format!(
                    "{} / {}",
                    if entry["form"] == "legacy" {
                        "unavailable".into()
                    } else {
                        amount(&entry["logical_bytes"])
                    },
                    amount(&entry["disk_logical_bytes"])
                ),
            );
            let reclamation = if entry["leased"] == true {
                "unavailable · in use by a running process".into()
            } else if entry["default"] == true {
                "unavailable · selected default".into()
            } else if entry["reclaimable_bytes"].is_null() {
                match entry["reclaimable_note"].as_str() {
                    Some(note)
                        if note != "allocated-block accounting is unavailable on this platform" =>
                    {
                        format!("unavailable · {}", text(&Value::String(note.into())))
                    }
                    _ => "unavailable · filesystem accounting unsupported".into(),
                }
            } else {
                format!(
                    "{}{}",
                    amount(&entry["reclaimable_bytes"]),
                    if entry["shared_objects"].as_u64().unwrap_or(0) > 0 {
                        " · excludes hardlinked files"
                    } else {
                        ""
                    }
                )
            };
            output.row("Reclaimable", &reclamation);
            for deployment in entry["deployments"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(&[])
            {
                output.row(
                    "Deployment",
                    &format!(
                        "{} · TP {} · {}",
                        text(&deployment["id"]),
                        count(&deployment["tensor_parallel"]),
                        if deployment["ready"] == true {
                            "ready"
                        } else {
                            "metadata only"
                        }
                    ),
                );
                output.row(
                    "Context / prefill",
                    &format!(
                        "{} / {} tokens",
                        count(&deployment["max_sequence_tokens"]),
                        count(&deployment["prefill_chunk_size"])
                    ),
                );
                output.row(
                    "Pages / state rows",
                    &format!(
                        "{} / {}",
                        count(&deployment["pages"]),
                        count(&deployment["state_rows"])
                    ),
                );
            }
            output.note("");
        }
    }
    output.note(
        "Capacity metadata is unverified. Use flare models inspect MODEL@VERSION for verified details.",
    );
    output.finish()
}

fn select(root: &Root, spec: CacheSpec, plain: bool) -> Result<(), Box<dyn std::error::Error>> {
    let (spec, version) = split(&spec.spec)?;
    let (model, identity) = resolve_model(root, &spec).map_err(|error| error.to_string())?;
    flare::application::ModelStore::open(root.path().to_owned())?
        .select_default(&model, &version)?;
    entry_result("Default model selected", &identity, &version, plain)?;
    Ok(())
}

fn remove_entry(
    root: &Root,
    remove: CacheRemove,
    plain: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let (spec, version) = split(&remove.spec)?;
    let (model, identity) = resolve_model(root, &spec).map_err(|error| error.to_string())?;
    flare::application::ModelStore::open(root.path().to_owned())?.remove(
        &model,
        &version,
        remove.clear_default,
    )?;
    entry_result("Model version removed", &identity, &version, plain)?;
    Ok(())
}

fn pruned_entry_json(entry: &cache::PrunedVersion) -> Value {
    let identity =
        cache::model_identity(&entry.model_key).unwrap_or_else(|_| entry.model_key.clone());
    serde_json::json!({
        "model": identity,
        "model_key": entry.model_key,
        "version": entry.version,
    })
}

fn pruned_entry_label(entry: &cache::PrunedVersion) -> String {
    let identity =
        cache::model_identity(&entry.model_key).unwrap_or_else(|_| entry.model_key.clone());
    text(&Value::String(format!("{identity}@{}", entry.version)))
}

fn render_pruned(pruned: &cache::Pruned, output: &mut Canvas) {
    output.heading("Pruned model versions");
    output.row("Removed versions", &thousands(pruned.removed.len() as u64));
    for entry in &pruned.removed {
        output.row("Removed", &pruned_entry_label(entry));
    }
    if !pruned.preserved_default.is_empty() {
        output.row(
            "Preserved defaults",
            &thousands(pruned.preserved_default.len() as u64),
        );
        for entry in &pruned.preserved_default {
            output.row("Default", &pruned_entry_label(entry));
        }
    }
    if !pruned.preserved_leased.is_empty() {
        output.row(
            "Preserved in use",
            &thousands(pruned.preserved_leased.len() as u64),
        );
        for entry in &pruned.preserved_leased {
            output.row("In use", &pruned_entry_label(entry));
        }
    }
    if !pruned.preserved_unrecognized.is_empty() {
        output.row(
            "Preserved unrecognized",
            &thousands(pruned.preserved_unrecognized.len() as u64),
        );
        for entry in &pruned.preserved_unrecognized {
            output.row("Unrecognized", &pruned_entry_label(entry));
        }
    }
}

struct GcReport {
    pruned: Option<cache::Pruned>,
    collected: Option<cache::Collected>,
    reclaimed: Option<Reclaimed>,
    failed_stage: Option<&'static str>,
    error: Option<String>,
}

impl GcReport {
    fn has_completed_stage(&self) -> bool {
        self.pruned.is_some() || self.collected.is_some() || self.reclaimed.is_some()
    }
}

fn gc_report_json(report: &GcReport) -> Result<Value, Box<dyn std::error::Error>> {
    let mut map = serde_json::Map::new();
    if let Some(collected) = &report.collected {
        map.insert("staging_trees".into(), serde_json::json!(collected.staging));
        map.insert(
            "empty_model_directories".into(),
            serde_json::json!(collected.empty_models),
        );
        map.insert(
            "payload_objects".into(),
            serde_json::json!(collected.objects),
        );
        map.insert(
            "legacy_containers".into(),
            serde_json::json!(collected.legacy),
        );
        map.insert(
            "preserved_transport_trees".into(),
            serde_json::json!(collected.preserved_transport),
        );
    }
    if let Some(pruned) = &report.pruned {
        map.insert(
            "pruned".into(),
            serde_json::json!({
                "removed": pruned.removed.iter().map(pruned_entry_json).collect::<Vec<_>>(),
                "preserved_default": pruned.preserved_default.iter().map(pruned_entry_json).collect::<Vec<_>>(),
                "preserved_leased": pruned.preserved_leased.iter().map(pruned_entry_json).collect::<Vec<_>>(),
                "preserved_unrecognized": pruned.preserved_unrecognized.iter().map(pruned_entry_json).collect::<Vec<_>>(),
            }),
        );
    }
    if let Some(reclaimed) = &report.reclaimed {
        map.insert("downloads".into(), serde_json::to_value(reclaimed)?);
    }
    if let Some(stage) = report.failed_stage {
        map.insert("failed_stage".into(), serde_json::json!(stage));
    }
    if let Some(error) = &report.error {
        map.insert("error".into(), serde_json::json!(error));
    }
    Ok(Value::Object(map))
}

fn render_gc_terminal(report: &GcReport, downloads_requested: bool, plain: bool) -> String {
    let mut output = Canvas::terminal(plain);
    if let Some(pruned) = &report.pruned {
        render_pruned(pruned, &mut output);
    }
    if let Some(collected) = &report.collected {
        output.heading("Unused model storage freed");
        output.row(
            "Temporary directories",
            &thousands(collected.staging as u64),
        );
        output.row(
            "Empty model directories",
            &thousands(collected.empty_models as u64),
        );
        output.row("Model files", &thousands(collected.objects as u64));
        output.row("Legacy model files", &thousands(collected.legacy as u64));
        if collected.preserved_transport > 0 && !downloads_requested {
            output.row(
                "Preserved downloads",
                &format!(
                    "{} legacy staging {}; use flare models gc --downloads",
                    thousands(collected.preserved_transport as u64),
                    if collected.preserved_transport == 1 {
                        "tree"
                    } else {
                        "trees"
                    }
                ),
            );
        }
    }
    if let Some(reclaimed) = &report.reclaimed {
        render_reclaimed(reclaimed, &mut output);
    }
    if let Some(error) = &report.error {
        output.heading("Garbage collection failed");
        if let Some(stage) = report.failed_stage {
            output.row("Failed stage", stage);
        }
        output.row("Error", &text(&Value::String(error.clone())));
    } else if report.collected.as_ref().is_none_or(|collected| {
        collected.staging == 0
            && collected.empty_models == 0
            && collected.objects == 0
            && collected.legacy == 0
    }) && report
        .pruned
        .as_ref()
        .is_none_or(|pruned| pruned.removed.is_empty())
        && report.reclaimed.as_ref().is_none_or(|reclaimed| {
            reclaimed.complete_files == 0
                && reclaimed.partial_files == 0
                && reclaimed.quarantined_files == 0
                && reclaimed.adopted_files == 0
                && reclaimed.repository_refs == 0
                && reclaimed.snapshot_files == 0
                && reclaimed.legacy_trees == 0
        })
    {
        output.note("Nothing to reclaim.");
    }
    output.finish()
}

fn run_gc_stages<FP, FC, FR>(
    prune: bool,
    downloads: bool,
    prune_fn: FP,
    collect_fn: FC,
    reclaim_fn: FR,
) -> (GcReport, Option<Box<dyn std::error::Error>>)
where
    FP: FnOnce() -> Result<cache::Pruned, Box<dyn std::error::Error>>,
    FC: FnOnce() -> Result<cache::Collected, Box<dyn std::error::Error>>,
    FR: FnOnce() -> Result<Reclaimed, Box<dyn std::error::Error>>,
{
    let mut report = GcReport {
        pruned: None,
        collected: None,
        reclaimed: None,
        failed_stage: None,
        error: None,
    };
    if prune {
        match prune_fn() {
            Ok(pruned) => report.pruned = Some(pruned),
            Err(error) => {
                report.failed_stage = Some("prune");
                report.error = Some(error.to_string());
                return (report, Some(error));
            }
        }
    }
    match collect_fn() {
        Ok(collected) => report.collected = Some(collected),
        Err(error) => {
            report.failed_stage = Some("collect");
            report.error = Some(error.to_string());
            return (report, Some(error));
        }
    }
    if downloads {
        match reclaim_fn() {
            Ok(reclaimed) => report.reclaimed = Some(reclaimed),
            Err(error) => {
                report.failed_stage = Some("downloads");
                report.error = Some(error.to_string());
                return (report, Some(error));
            }
        }
    }
    (report, None)
}

fn emit_gc_report<W: Write>(
    writer: &mut W,
    report: &GcReport,
    json: bool,
    downloads_requested: bool,
    plain: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if json {
        let document = gc_report_json(report)?;
        write_line_to(writer, &serde_json::to_string(&document)?)
    } else {
        write_to(
            writer,
            &render_gc_terminal(report, downloads_requested, plain),
        )
    }
}

fn collect(root: &Root, gc: CacheGc, plain: bool) -> Result<(), Box<dyn std::error::Error>> {
    let parent = gc.cache_dir.as_deref().unwrap_or(root.path());
    let (report, failure) = run_gc_stages(
        gc.prune,
        gc.downloads,
        || Ok(root.prune_versions()?),
        || Ok(root.collect()?),
        || Ok(download_cache::reclaim(parent, root.path())?),
    );
    if let Some(error) = failure {
        if report.has_completed_stage() {
            let mut stdout = io::stdout().lock();
            if let Err(report_error) =
                emit_gc_report(&mut stdout, &report, gc.json, gc.downloads, plain)
            {
                return Err(format!(
                    "{error} (and failed to write partial gc report: {report_error})"
                )
                .into());
            }
        }
        return Err(error);
    }
    let mut stdout = io::stdout().lock();
    emit_gc_report(&mut stdout, &report, gc.json, gc.downloads, plain)?;
    Ok(())
}

fn render_downloads(inspection: &Inspection, plain: bool) -> String {
    let transport = &inspection.transport;
    let mut output = Canvas::terminal(plain);
    output.heading("Download cache");
    output.row("Storage", &transport.root);
    if !transport.present {
        output.row("Transport", "no shared transport root");
    } else if transport.marker == "valid" {
        output.row(
            "Transport",
            &format!(
                "shared root · version 1 · {} retained",
                bytes(transport.retained_bytes)
            ),
        );
    } else {
        output.row(
            "Transport",
            &format!("{} marker · not managed by this command", transport.marker),
        );
    }
    if transport.present {
        output.row(
            "Acquisition lease",
            if transport.acquisition_active {
                "held · new-root cleanup is excluded"
            } else {
                "free"
            },
        );
    }
    let blobs = &transport.blobs;
    output.row(
        "Complete files",
        &format!(
            "{} · {}",
            thousands(blobs.complete_files as u64),
            bytes(blobs.complete_bytes)
        ),
    );
    output.row(
        "Partial files",
        &format!(
            "{} · {}",
            thousands(blobs.partial_files as u64),
            bytes(blobs.partial_bytes)
        ),
    );
    output.row(
        "Quarantined files",
        &format!(
            "{} · {}",
            thousands(blobs.quarantined_files as u64),
            bytes(blobs.quarantined_bytes)
        ),
    );
    output.row(
        "Adopted files",
        &format!(
            "{} · {}",
            thousands(blobs.adopted_files as u64),
            bytes(blobs.adopted_bytes)
        ),
    );
    output.row(
        "Active transfers",
        &format!(
            "{} · {}",
            thousands(blobs.active_files as u64),
            bytes(blobs.active_bytes)
        ),
    );
    let snapshots: usize = transport
        .repositories
        .iter()
        .map(|repository| repository.snapshots.len())
        .sum();
    let refs: usize = transport
        .repositories
        .iter()
        .map(|repository| repository.refs.len())
        .sum();
    output.row(
        "Repositories",
        &format!(
            "{} · {} ref{} · {} snapshot{}",
            thousands(transport.repositories.len() as u64),
            thousands(refs as u64),
            if refs == 1 { "" } else { "s" },
            thousands(snapshots as u64),
            if snapshots == 1 { "" } else { "s" }
        ),
    );
    for repository in &transport.repositories {
        output.row(
            &text(&Value::String(repository.folder.clone())),
            &format!(
                "scope {} · {} ref{} · {} snapshot{}",
                repository.scope,
                repository.refs.len(),
                if repository.refs.len() == 1 { "" } else { "s" },
                repository.snapshots.len(),
                if repository.snapshots.len() == 1 {
                    ""
                } else {
                    "s"
                }
            ),
        );
    }
    output.heading("Legacy download staging");
    if inspection.legacy.trees.is_empty() {
        output.note("No legacy Hugging Face staging trees found.");
    } else {
        for tree in &inspection.legacy.trees {
            output.row(
                &text(&Value::String(tree.path.clone())),
                &format!(
                    "{} · {} · complete {} / partial {}",
                    tree.kind,
                    if tree.active { "ACTIVE" } else { "idle" },
                    format_args!(
                        "{} · {}",
                        thousands(tree.complete_files as u64),
                        bytes(tree.complete_bytes)
                    ),
                    format_args!(
                        "{} · {}",
                        thousands(tree.partial_files as u64),
                        bytes(tree.partial_bytes)
                    )
                ),
            );
        }
    }
    output.note(
        "Blob, partial, quarantined, and adopted figures are apparent file sizes; snapshot entries share blob inodes.",
    );
    output.finish()
}

fn render_reclaimed(reclaimed: &Reclaimed, output: &mut Canvas) {
    output.heading("Download cache");
    if reclaimed.present {
        output.row(
            "Transport",
            &format!(
                "{} · {} retained",
                reclaimed.marker,
                bytes(reclaimed.retained_bytes)
            ),
        );
    } else {
        output.row("Transport", "no shared transport root");
    }
    output.row(
        "Removed complete files",
        &format!(
            "{} · {}",
            thousands(reclaimed.complete_files as u64),
            bytes(reclaimed.complete_bytes)
        ),
    );
    output.row(
        "Removed partial files",
        &format!(
            "{} · {}",
            thousands(reclaimed.partial_files as u64),
            bytes(reclaimed.partial_bytes)
        ),
    );
    output.row(
        "Removed repository metadata",
        &format!(
            "{} ref{} · {} snapshot file{}",
            thousands(reclaimed.repository_refs as u64),
            if reclaimed.repository_refs == 1 {
                ""
            } else {
                "s"
            },
            thousands(reclaimed.snapshot_files as u64),
            if reclaimed.snapshot_files == 1 {
                ""
            } else {
                "s"
            }
        ),
    );
    if reclaimed.acquisition_active {
        output.row(
            "Active acquisition",
            "transport preserved for the whole pass",
        );
    }
    output.row(
        "Removed adopted files",
        &format!(
            "{} · {}",
            thousands(reclaimed.adopted_files as u64),
            bytes(reclaimed.adopted_bytes)
        ),
    );
    output.row(
        "Removed quarantined files",
        &format!(
            "{} · {}",
            thousands(reclaimed.quarantined_files as u64),
            bytes(reclaimed.quarantined_bytes)
        ),
    );
    for scope in &reclaimed.retained {
        output.row(
            "Retained scope",
            &format!(
                "{} · {} · {} active",
                scope.scope,
                bytes(scope.retained_bytes),
                thousands(scope.active_files as u64)
            ),
        );
    }
    output.row(
        "Preserved active transfers",
        &format!(
            "{} · {}",
            thousands(reclaimed.active_files as u64),
            bytes(reclaimed.active_bytes)
        ),
    );
    output.row(
        "Removed legacy trees",
        &format!(
            "{} · {}",
            thousands(reclaimed.legacy_trees as u64),
            bytes(reclaimed.legacy_bytes)
        ),
    );
    if reclaimed.legacy_active > 0 {
        output.row(
            "Active legacy trees",
            &thousands(reclaimed.legacy_active as u64),
        );
    }
    if reclaimed.legacy_unknown_trees > 0 {
        output.row(
            "Unrecognized legacy trees",
            &thousands(reclaimed.legacy_unknown_trees as u64),
        );
    }
    if reclaimed.legacy_unverified > 0 {
        output.row(
            "Unverified legacy trees",
            &thousands(reclaimed.legacy_unverified as u64),
        );
    }
}

/// Unused on platforms without hard-linked cache entries; keeps the module portable.
#[allow(dead_code)]
fn _path_type(_: PathBuf) -> Option<PathBuf> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FailingWriter {
        kind: io::ErrorKind,
        calls: usize,
    }

    impl FailingWriter {
        fn new(kind: io::ErrorKind) -> Self {
            Self { kind, calls: 0 }
        }
    }

    impl Write for FailingWriter {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            self.calls += 1;
            Err(io::Error::new(self.kind, "simulated write failure"))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn write_to_ignores_broken_pipe_and_propagates_other_errors() {
        let mut broken = FailingWriter::new(io::ErrorKind::BrokenPipe);
        assert!(write_to(&mut broken, "hello").is_ok());
        assert_eq!(broken.calls, 1);

        let mut broken_line = FailingWriter::new(io::ErrorKind::BrokenPipe);
        assert!(write_line_to(&mut broken_line, "hello").is_ok());
        assert_eq!(
            broken_line.calls, 1,
            "write_line_to must stop after BrokenPipe without writing a trailing newline"
        );

        let mut denied = FailingWriter::new(io::ErrorKind::PermissionDenied);
        let error = write_to(&mut denied, "hello").unwrap_err();
        assert!(error.to_string().contains("simulated write failure"));

        let mut denied_line = FailingWriter::new(io::ErrorKind::PermissionDenied);
        let error = write_line_to(&mut denied_line, "hello").unwrap_err();
        assert!(error.to_string().contains("simulated write failure"));
    }

    #[test]
    fn usage_add_inode_rejects_u64_overflow() {
        let mut normal = Usage::with_physical_accounting();
        normal.add_inode(100, Some(4096), 1).unwrap();
        normal.add_inode(200, Some(8192), 2).unwrap();
        assert_eq!(normal.files, 2);
        assert_eq!(normal.logical_bytes, 300);
        assert_eq!(normal.physical_bytes, Some(12288));
        assert_eq!(normal.shared_logical_bytes, 200);
        assert_eq!(normal.shared_physical_bytes, Some(8192));
        assert_eq!(normal.shared_objects, 1);
        assert_eq!(normal.single_physical_bytes, Some(4096));

        let mut logical = Usage::with_physical_accounting();
        logical.add_inode(u64::MAX, Some(0), 1).unwrap();
        assert_eq!(
            logical.add_inode(1, Some(0), 1).unwrap_err(),
            "cache logical byte count overflow"
        );

        let mut physical = Usage::with_physical_accounting();
        physical.add_inode(0, Some(u64::MAX), 1).unwrap();
        assert_eq!(
            physical.add_inode(0, Some(1), 1).unwrap_err(),
            "cache physical byte count overflow"
        );

        let mut shared_logical = Usage::with_physical_accounting();
        shared_logical.shared_logical_bytes = u64::MAX;
        assert_eq!(
            shared_logical.add_inode(1, Some(0), 2).unwrap_err(),
            "cache shared logical byte count overflow"
        );

        let mut shared_phys = Usage::with_physical_accounting();
        shared_phys.shared_physical_bytes = Some(u64::MAX);
        assert_eq!(
            shared_phys.add_inode(0, Some(1), 2).unwrap_err(),
            "cache shared physical byte count overflow"
        );

        let mut unshared_phys = Usage::with_physical_accounting();
        unshared_phys.single_physical_bytes = Some(u64::MAX);
        assert_eq!(
            unshared_phys.add_inode(0, Some(1), 1).unwrap_err(),
            "cache unshared physical byte count overflow"
        );
    }

    #[test]
    fn reclaimable_summary_suppresses_reclamation_when_default_is_unknown() {
        assert_eq!(
            reclaimable_summary(false, None, Some(4096), 0, Some(4096)),
            (None, Some("default selection could not be read"))
        );
        assert_eq!(
            reclaimable_summary(false, Some(true), Some(4096), 0, Some(4096)),
            (None, Some("selected default"))
        );
        assert_eq!(
            reclaimable_summary(true, Some(false), Some(4096), 0, Some(4096)),
            (None, Some("leased by a running process"))
        );
        assert_eq!(
            reclaimable_summary(false, Some(false), None, 0, None),
            (
                None,
                Some("allocated-block accounting is unavailable on this platform")
            )
        );
        assert_eq!(
            reclaimable_summary(false, Some(false), Some(8192), 1, Some(4096)),
            (
                Some(4096),
                Some(
                    "allocated bytes of single-linked inodes only; shared or externally hardlinked objects are excluded"
                )
            )
        );
        assert_eq!(
            reclaimable_summary(false, Some(false), Some(4096), 0, Some(4096)),
            (Some(4096), None)
        );
    }

    #[test]
    fn render_list_surfaces_model_default_and_hub_metadata_errors_without_hiding_entries() {
        let document = serde_json::json!({
            "cache": "/tmp/example-cache",
            "models": [
                {
                    "model": "broken/model",
                    "model_key": "broken",
                    "default": null,
                    "default_error": "corrupt ref",
                    "versions": [],
                    "error": "versions directory unreadable"
                },
                {
                    "model": "healthy/model",
                    "model_key": "healthy",
                    "default": null,
                    "default_error": "default ref unreadable",
                    "versions": [
                        {
                            "model": "healthy/model",
                            "model_key": "healthy",
                            "version": "v1",
                            "default": null,
                            "leased": false,
                            "form": "payload",
                            "format_version": 2,
                            "logical_bytes": 1024,
                            "disk_logical_bytes": 1024,
                            "disk_physical_bytes": 4096,
                            "shared_logical_bytes": 0,
                            "shared_objects": 0,
                            "reclaimable_bytes": null,
                            "reclaimable_note": "default selection could not be read",
                            "hub_metadata_error": "corrupt hub origin",
                            "deployments": []
                        }
                    ]
                }
            ]
        });
        let rendered = render_list(&document, Canvas::terminal(true));
        assert!(rendered.contains("broken/model"), "{rendered}");
        assert!(rendered.contains("UNREADABLE"), "{rendered}");
        assert!(
            rendered.contains("versions directory unreadable"),
            "{rendered}"
        );
        assert!(rendered.contains("default ref unreadable"), "{rendered}");
        assert!(rendered.contains("corrupt hub origin"), "{rendered}");
        assert!(
            rendered.contains("unavailable · default selection could not be read"),
            "{rendered}"
        );
        assert!(
            !rendered.contains("No local model versions found."),
            "{rendered}"
        );

        // Model-only error with zero versions must still render rather than claiming an empty cache.
        let model_error_only = serde_json::json!({
            "cache": "/tmp/example-cache",
            "models": [
                {
                    "model": "broken/only",
                    "versions": [],
                    "error": "permission denied"
                }
            ]
        });
        let rendered_only = render_list(&model_error_only, Canvas::terminal(true));
        assert!(
            rendered_only.contains("permission denied"),
            "{rendered_only}"
        );
        assert!(
            !rendered_only.contains("No local model versions found."),
            "{rendered_only}"
        );

        // Missing arrays do not panic.
        let sparse = serde_json::json!({"cache": "/tmp/example-cache"});
        assert!(
            render_list(&sparse, Canvas::terminal(true)).contains("No local model versions found.")
        );
    }

    #[test]
    fn run_gc_stages_preserves_partial_results_on_later_stage_failure() {
        let pruned_sample = || cache::Pruned {
            removed: vec![cache::PrunedVersion {
                model_key: "demo".into(),
                version: "v1".into(),
            }],
            preserved_default: Vec::new(),
            preserved_leased: Vec::new(),
            preserved_unrecognized: Vec::new(),
        };

        // Failure on stage 1 leaves has_completed_stage == false.
        let (report0, err0) = run_gc_stages(
            true,
            false,
            || Err("prune io error".into()),
            || unreachable!("collect must not run after prune failure"),
            || unreachable!("reclaim must not run after prune failure"),
        );
        assert!(err0.is_some());
        assert!(!report0.has_completed_stage());
        assert_eq!(report0.failed_stage, Some("prune"));

        // Failure on stage 2 preserves pruned results in both JSON and terminal output.
        let (report1, err1) = run_gc_stages(
            true,
            true,
            || Ok(pruned_sample()),
            || Err("collect io error".into()),
            || unreachable!("reclaim must not run after collect failure"),
        );
        assert!(err1.is_some());
        assert!(report1.has_completed_stage());
        let mut json_buf = Vec::new();
        emit_gc_report(&mut json_buf, &report1, true, true, true).unwrap();
        let parsed: Value = serde_json::from_slice(&json_buf).unwrap();
        assert_eq!(parsed["failed_stage"], "collect");
        assert_eq!(parsed["error"], "collect io error");
        assert_eq!(parsed["pruned"]["removed"].as_array().unwrap().len(), 1);
        assert!(parsed.get("staging_trees").is_none());

        let mut term_buf = Vec::new();
        emit_gc_report(&mut term_buf, &report1, false, true, true).unwrap();
        let term = String::from_utf8(term_buf).unwrap();
        assert!(term.contains("demo@v1"), "{term}");
        assert!(term.contains("collect io error"), "{term}");

        // Failure on stage 3 preserves both pruned and collected results.
        let (report2, err2) = run_gc_stages(
            true,
            true,
            || Ok(pruned_sample()),
            || {
                Ok(cache::Collected {
                    staging: 2,
                    empty_models: 1,
                    objects: 3,
                    legacy: 0,
                    preserved_transport: 0,
                })
            },
            || Err("download reclaim io error".into()),
        );
        assert!(err2.is_some());
        assert!(report2.has_completed_stage());
        let mut json_buf2 = Vec::new();
        emit_gc_report(&mut json_buf2, &report2, true, true, true).unwrap();
        let parsed2: Value = serde_json::from_slice(&json_buf2).unwrap();
        assert_eq!(parsed2["failed_stage"], "downloads");
        assert_eq!(parsed2["error"], "download reclaim io error");
        assert_eq!(parsed2["staging_trees"], 2);
        assert_eq!(parsed2["payload_objects"], 3);
        assert_eq!(parsed2["pruned"]["removed"].as_array().unwrap().len(), 1);
    }

    fn install_fixture_entry(
        root: &Root,
        scratch: &Path,
        model_identity: &str,
        model_key: &str,
        version: &str,
        core_id: u8,
        select: bool,
    ) {
        use flare_helios::core::{
            PayloadId, cache, container, export, protection, reader, schema::wire,
        };
        use flare_helios::runtime_core::Publisher;
        use ring::signature::{Ed25519KeyPair, KeyPair};

        let payload = vec![core_id; 64];
        let source_dir = scratch.join(format!("source-{model_key}-{version}"));
        std::fs::create_dir_all(&source_dir).unwrap();
        let raw = scratch.join(format!("weights-{model_key}-{version}.bin"));
        std::fs::write(&raw, &payload).unwrap();
        let graph = scratch.join(format!("graph-{model_key}-{version}.bin"));
        std::fs::write(&graph, b"graph-bytes").unwrap();

        let id = PayloadId::of(&payload);
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Cache Unit Test".into(),
            namespace: "cachetest".into(),
            public_key,
            development: false,
        };
        let runtime = flare_helios::runtime_core::wire::ServingContract {
            model_id: model_identity.into(),
            identity: model_identity.into(),
            max_sequence_tokens: 8,
            prefill_chunk_size: 1,
            pages: 1,
            state_rows: 1,
            page_tokens: 1,
            model_contract: Some(flare_helios::runtime_core::wire::ModelContract {
                vocabulary: 8,
                graphs: vec![flare_helios::runtime_core::wire::GraphContract {
                    graph: "decode".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let rank = wire::RankBody {
            rank: 0,
            deployment_id: "sm120-tp1".into(),
            context: Some(Default::default()),
            allocations: vec![wire::Allocation {
                name: "device-0".into(),
                nbytes: payload.len() as u64,
                alignment: 4096,
                ..Default::default()
            }],
            initializers: vec![wire::Initializer {
                allocation: "device-0".into(),
                destination_offset: 0,
                source: Some(wire::PayloadUse {
                    slice: Some(wire::PayloadSlice {
                        payload_id: id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: payload.len() as u64,
                    }),
                    role: wire::PayloadRole::Weights as i32,
                }),
            }],
            graphs: vec![wire::Graph {
                name: "decode".into(),
                resource: 0,
                node_count: 1,
                ..Default::default()
            }],
            ..Default::default()
        };
        let request = export::PublishRequest {
            core: wire::CoreBody {
                model_identity: model_identity.into(),
                hardware_identity: "sm120".into(),
                frontend: Some(flare_helios::runtime_core::wire::FrontendSettings::default()),
                sampling_defaults: Some(
                    flare_helios::runtime_core::wire::DefaultSamplingParameters::default(),
                ),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "cachetest".into(),
                    official_source: "https://huggingface.co/cachetest/model".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![],
            deployments: vec![export::PublishDeployment {
                payloads: vec![],
                body: wire::DeploymentBody {
                    deployment_id: "sm120-tp1".into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: Some(runtime),
                    ..Default::default()
                },
                ranks: vec![export::PublishRank {
                    body: rank,
                    payloads: vec![export::PublishPayload {
                        role: wire::PayloadRole::Weights,
                        relative: "weights/layer-000.safetensors".into(),
                        tensor: Some(container::COMPANION_TENSOR.into()),
                        source: container::Slice::new(
                            std::sync::Arc::new(std::fs::File::open(&raw).unwrap()),
                            0,
                            payload.len() as u64,
                        )
                        .unwrap()
                        .into(),
                        id,
                    }],
                    resources: vec![export::PublishResource {
                        kind: wire::ExecutableKind::Graph,
                        path: graph,
                        nbytes: 11,
                    }],
                }],
            }],
            core_id: [core_id; 32],
            public_key,
            accepted: "cachetest".into(),
            no_weights: false,
        };
        export::publish(&request, &key, export::Destination::Directory(&source_dir)).unwrap();
        let metadata = reader::Metadata::open(&source_dir).unwrap();
        let verified = protection::verify(
            &metadata.envelope,
            &[publisher],
            protection::Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        let source = cache::CoreSource::new(metadata, verified).unwrap();
        if select {
            root.install_core(source, model_key, version).unwrap();
        } else {
            root.install_core_staged(source, model_key, version)
                .unwrap();
        }
    }

    #[test]
    fn build_list_document_isolates_unreadable_model_ref_and_versions_directory() {
        let scratch = tempfile::tempdir().unwrap();
        let directory = scratch.path().join("cache");
        let root = Root::open(&directory).unwrap();
        // Model A: corrupt refs/alpha (invalid entry id) AND invalid entry name inside models/alpha
        // so both root.ref_entry("alpha") and root.versions("alpha") fail cleanly.
        std::fs::create_dir_all(directory.join("refs")).unwrap();
        std::fs::write(directory.join("refs/alpha"), b"../invalid\n").unwrap();
        std::fs::create_dir_all(directory.join("models/alpha")).unwrap();
        std::fs::write(directory.join("models/alpha/bad name"), b"x").unwrap();
        // Model B: healthy installed core with valid default selection.
        install_fixture_entry(&root, scratch.path(), "org/beta", "beta", "v1", 1, true);
        // Model C: healthy installed core whose refs/gamma is subsequently corrupted, exercising
        // entry-level `default: null` and reclaimable suppression on a valid inspected entry.
        install_fixture_entry(&root, scratch.path(), "org/gamma", "gamma", "v1", 2, false);
        std::fs::write(directory.join("refs/gamma"), b"../invalid\n").unwrap();

        let list = CacheList {
            model: None,
            json: true,
            offline: true,
        };
        let document = build_list_document(&root, &list).unwrap();
        let models = document["models"].as_array().unwrap();
        assert_eq!(models.len(), 3, "{document}");
        let alpha = models
            .iter()
            .find(|m| m["model_key"] == "alpha")
            .expect("alpha model entry");
        assert!(alpha.get("error").is_some(), "{alpha}");
        assert!(alpha.get("default_error").is_some(), "{alpha}");
        assert_eq!(alpha["versions"].as_array().unwrap().len(), 0);
        let beta = models
            .iter()
            .find(|m| m["model_key"] == "beta")
            .expect("beta model entry");
        assert!(beta.get("error").is_none(), "{beta}");
        assert!(beta.get("default_error").is_none(), "{beta}");
        let beta_versions = beta["versions"].as_array().unwrap();
        assert_eq!(beta_versions.len(), 1);
        let beta_v1 = &beta_versions[0];
        assert!(beta_v1.get("error").is_none(), "{beta_v1}");
        assert_eq!(beta_v1.get("default"), Some(&Value::Bool(true)));
        let gamma = models
            .iter()
            .find(|m| m["model_key"] == "gamma")
            .expect("gamma model entry");
        assert!(gamma.get("error").is_none(), "{gamma}");
        assert!(gamma.get("default_error").is_some(), "{gamma}");
        let gamma_v1 = &gamma["versions"].as_array().unwrap()[0];
        assert!(gamma_v1.get("error").is_none(), "{gamma_v1}");
        assert_eq!(
            gamma_v1.get("default"),
            Some(&Value::Null),
            "unknown default selection must serialize as explicit null, got {gamma_v1}"
        );
        assert_eq!(
            gamma_v1.get("reclaimable_bytes"),
            Some(&Value::Null),
            "unknown default selection must suppress reclaimable_bytes, got {gamma_v1}"
        );
        assert_eq!(
            gamma_v1.get("reclaimable_note").and_then(Value::as_str),
            Some("default selection could not be read"),
            "unknown default selection must explain reclaimable suppression, got {gamma_v1}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn usage_counts_allocated_blocks_and_shared_inodes() {
        let directory = std::env::temp_dir().join(format!(
            "flare-cache-usage-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        let sparse = directory.join("sparse.bin");
        {
            use std::io::Write;
            let mut file = std::fs::File::create(&sparse).unwrap();
            file.set_len(8 << 20).unwrap();
            file.write_all(&[1u8; 4096]).unwrap();
        }
        std::fs::hard_link(&sparse, directory.join("shared.bin")).unwrap();
        let usage = usage(&directory).unwrap();
        assert_eq!(usage.files, 1, "one inode counts once");
        assert_eq!(usage.logical_bytes, 8 << 20);
        let physical = usage.physical_bytes.unwrap();
        assert!(
            physical < usage.logical_bytes,
            "sparse data must not count as disk usage"
        );
        assert_eq!(usage.shared_objects, 1);
        assert_eq!(usage.shared_logical_bytes, 8 << 20);
        assert_eq!(usage.single_physical_bytes, Some(0));
        let _ = std::fs::remove_dir_all(directory);
    }
}
