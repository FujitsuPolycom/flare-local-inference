// SPDX-License-Identifier: Apache-2.0
//! Browse the public Hub catalog without opening the local core cache.

use crate::{
    cli::ModelSearch,
    hardware::{detect_hub_plan_isolated, probe_capabilities_isolated},
    inspect::{Canvas, bytes, text, thousands},
};
use flare::catalog::{self, CatalogEntry, DeploymentMatch, PublishedBuild, SearchTarget, Topology};
use flare_helios::runtime_core::policy::{VisibleGpu, plan_hub_hardware};
use serde_json::{Value, json};

fn selected_platform(gpus: &[VisibleGpu], ordinals: &[i32]) -> Result<&'static str, String> {
    plan_hub_hardware(gpus, Some(ordinals))
        .map(|plan| plan.platform)
        .map_err(|error| error.replace("--revision", "--platform"))
}

fn target_platform(args: &ModelSearch) -> Result<Option<String>, Box<dyn std::error::Error>> {
    if let Some(platform) = &args.platform {
        return Ok(Some(platform.clone()));
    }
    if !args.gpus.is_empty() {
        let inherited = std::env::var("CUDA_VISIBLE_DEVICES").ok();
        crate::environment::visibility(&args.gpus, inherited.as_deref())?;
        let probe = probe_capabilities_isolated(&[])?;
        let topology = probe
            .topology
            .ok_or_else(|| {
                probe.probe_error.unwrap_or_else(|| {
                    "Cannot identify the selected GPUs. Specify --platform instead of --gpus."
                        .into()
                })
            })?
            .to_policy();
        return Ok(Some(
            selected_platform(&topology.gpus, &args.gpus)?.to_owned(),
        ));
    }
    match detect_hub_plan_isolated(None) {
        Ok(plan) => Ok(Some(plan.platform)),
        Err(_) if args.tensor_parallel.is_none() && args.topology.is_none() => Ok(None),
        Err(_) => Err(
            "Select a GPU platform with --platform or --gpus for a tensor-parallel search.".into(),
        ),
    }
}

fn search_target<'a>(
    args: &ModelSearch,
    platform: &'a str,
) -> Result<SearchTarget<'a>, &'static str> {
    let tp = args
        .tensor_parallel
        .map_or(args.gpus.len().max(1) as u32, |n| n.get());
    let mut target = SearchTarget::new(platform, tp);
    if let Some(topology) = args.topology {
        if topology == Topology::MultiHost && tp == 1 {
            return Err("--topology multi-host requires --tp greater than one");
        }
        target.topology = topology;
    }
    if args.gpus.len() > 1 {
        if args.topology == Some(Topology::MultiHost) {
            return Err("Select at most one local GPU for --topology multi-host");
        }
        target.topology = Topology::SingleHost;
    }
    Ok(target)
}

pub(super) fn run(args: ModelSearch, plain: bool) -> Result<(), Box<dyn std::error::Error>> {
    let query = args.query.as_deref().unwrap_or_default().trim();
    let platform = target_platform(&args)?;
    let target = platform
        .as_deref()
        .map(|p| search_target(&args, p))
        .transpose()?;
    let entries = catalog::search_for_target(query, target)
        .map_err(|error| format!("Hugging Face search failed: {error}"))?;
    let results = report(query, target, args.all, &entries);
    if args.json {
        println!("{}", serde_json::to_string_pretty(&results)?);
    } else {
        print!("{}", render(&results, Canvas::terminal(plain)));
    }
    Ok(())
}

fn availability(
    entry: &CatalogEntry,
    target: Option<SearchTarget<'_>>,
    evidence: DeploymentMatch,
) -> (&'static str, &'static str) {
    let Some(target) = target else {
        return ("unknown", PublishedBuild::Unknown.reason());
    };
    match evidence {
        DeploymentMatch::Listed if target.tensor_parallel == 1 => {
            ("single_gpu", PublishedBuild::SingleGpu.reason())
        }
        DeploymentMatch::Listed => match target.topology {
            Topology::SingleHost => ("single_host", "Local TP build listed"),
            Topology::MultiHost => ("multi_host", "Multi-host TP build listed"),
        },
        DeploymentMatch::UnknownTopology => {
            ("unknown", "Rank count matches but host topology is unknown")
        }
        DeploymentMatch::UnknownPlatform => (
            "unknown",
            "Rank count and host layout match but the GPU platform is unspecified",
        ),
        DeploymentMatch::Unknown if target.tensor_parallel == 1 => {
            ("unknown", PublishedBuild::Unknown.reason())
        }
        DeploymentMatch::Unknown => (
            "unknown",
            "TP deployment metadata unavailable or incomplete",
        ),
        DeploymentMatch::Unavailable => match entry.published_build {
            PublishedBuild::Unavailable(reason)
                if target.tensor_parallel == 1 || entry.deployments.is_empty() =>
            {
                ("unavailable", reason)
            }
            _ => ("unavailable", "No matching TP deployment listed"),
        },
    }
}

fn report(
    query: &str,
    target: Option<SearchTarget<'_>>,
    all: bool,
    entries: &[CatalogEntry],
) -> Value {
    let filtered = target.is_some() && !all;
    let models: Vec<_> = entries
        .iter()
        .filter_map(|entry| {
            let evidence = target.map_or(DeploymentMatch::Unknown, |t| entry.deployment_match(t));
            if filtered && evidence != DeploymentMatch::Listed {
                return None;
            }
            let (status, reason) = availability(entry, target, evidence);
            Some(json!({
                "id": entry.id,
                "downloads": entry.downloads,
                "base_model": entry.base_model,
                "task": entry.task,
                "license": entry.license,
                "quantization": entry.quantization,
                "context_tokens": entry.context_tokens,
                "parameter_count": entry.parameter_count,
                "hardware": entry.hardware,
                "published_build": status,
                "reason": reason,
                "deployments": entry.deployments,
                "revision": entry.revision,
                "revision_commit": entry.revision_commit,
                "revision_updated_at": entry.revision_updated_at,
                "revision_bytes": entry.revision_bytes,
            }))
        })
        .collect();
    json!({
        "query": query,
        "platform": target.map(|t| t.platform),
        "single_gpu_only": filtered && target.is_some_and(|t| t.tensor_parallel == 1),
        "tensor_parallel": target.map(|t| t.tensor_parallel),
        "topology": target.map(|t| t.topology),
        "filtered": filtered,
        "metadata": "unverified",
        "hidden": entries.len() - models.len(),
        "models": models,
    })
}

fn render(results: &Value, mut output: Canvas) -> String {
    output.heading("Flare cores on Hugging Face");
    let models = results["models"].as_array().unwrap();
    let hidden = results["hidden"].as_u64().unwrap() as usize;
    if models.is_empty() && hidden == 0 {
        output.note("No matching repositories found in the catalog.");
        return output.finish();
    }
    let platform = results["platform"].as_str();
    if let Some(platform) = platform {
        let tp = results["tensor_parallel"].as_u64().unwrap();
        let target = match tp {
            1 => format!("Single-GPU builds for {platform}"),
            _ if results["topology"] == "multi_host" => {
                format!("TP{tp} on {tp} hosts for {platform}")
            }
            _ => format!("TP{tp} on {tp} local GPUs for {platform}"),
        };
        if results["filtered"] == true {
            output.note(&format!(
                "{target} · Showing {} of {}",
                models.len(),
                models.len() + hidden
            ));
            if hidden > 0 {
                output.note("Use --all to include unknown and unavailable builds.");
            }
        } else {
            output.note(&format!("All matches · Checking {target}"));
        }
    } else {
        output.note(
            "No unique GPU platform detected. Showing all matches. Use --platform to filter.",
        );
    }
    if models.is_empty() {
        return output.finish();
    }
    output.note("Hub metadata is unverified. Sizes cover all files in each revision.");
    for model in models {
        output.heading(&text(&model["id"]));
        let mut details = Vec::new();
        if model["revision"] != "" {
            details.push(format!("Revision {}", text(&model["revision"])));
        }
        let updated = &model["revision_updated_at"];
        if let Some(raw) = updated.as_str().filter(|s| !s.is_empty()) {
            let date = raw
                .split_once('T')
                .filter(|(date, time)| {
                    time.ends_with('Z')
                        && date.len() == 10
                        && date.bytes().enumerate().all(|(i, b)| match i {
                            4 | 7 => b == b'-',
                            _ => b.is_ascii_digit(),
                        })
                })
                .map_or_else(|| text(updated), |(date, _)| date.to_owned());
            details.push(format!("Hub updated {date}"));
        }
        if let Some(size) = model["revision_bytes"].as_u64() {
            details.push(bytes(size));
        }
        if model["quantization"] != "" {
            details.push(text(&model["quantization"]));
        }
        if let Some(tokens) = model["context_tokens"].as_u64() {
            details.push(format!("{} tokens", thousands(tokens)));
        }
        if let Some(n) = model["downloads"].as_u64() {
            details.push(format!("Downloads {}", thousands(n)));
        } else {
            details.push("Downloads not tracked".to_owned());
        }
        output.note(&details.join(" · "));
        if results["filtered"] != true {
            let mut build = Vec::new();
            if platform.is_some() {
                build.push(text(&model["reason"]));
            }
            // Resident and pooled deployments can have the same rank layout.
            let layouts: std::collections::BTreeSet<_> = model["deployments"]
                .as_array()
                .unwrap()
                .iter()
                .map(|deployment| {
                    let width = deployment["tensor_parallel"].as_u64().unwrap();
                    let layout = match deployment["topology"].as_str() {
                        Some("multi_host") => "multi-host",
                        Some("single_host") => "local",
                        _ => "topology unknown",
                    };
                    (width, layout)
                })
                .collect();
            build.extend(
                layouts
                    .iter()
                    .map(|(width, layout)| format!("TP{width} {layout}")),
            );
            if model["hardware"] != "" {
                build.push(format!("Platforms {}", text(&model["hardware"])));
            }
            if !build.is_empty() {
                output.note(&build.join(" · "));
            }
        }
    }
    output.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use flare::catalog::PublishedDeployment;

    #[test]
    fn explicit_gpus_and_layout_reach_the_filter_and_report() {
        use crate::cli::{CacheCommand, Cli, Command};
        use clap::Parser;
        let parse = |flags: &[&str]| {
            let args = ["flare", "models", "search"].iter().chain(flags);
            let Command::Models(models) = Cli::try_parse_from(args).unwrap().command else {
                panic!("expected models");
            };
            let CacheCommand::Search(search) = models.command else {
                panic!("expected search");
            };
            search
        };
        let local = parse(&["--gpus", "0,1"]);
        let target = search_target(&local, "gb300").unwrap();
        assert_eq!(target.tensor_parallel, 2);
        assert_eq!(target.topology, Topology::SingleHost);
        let station = parse(&["--gpus", "0", "--tp", "2"]);
        assert_eq!(
            search_target(&station, "gb300").unwrap().topology,
            Topology::MultiHost
        );
        for (platform, layout, expected) in [
            ("gb300", "single-host", Topology::SingleHost),
            ("gb202", "multi-host", Topology::MultiHost),
        ] {
            let args = parse(&["--platform", platform, "--tp", "2", "--topology", layout]);
            let target = search_target(&args, args.platform.as_deref().unwrap()).unwrap();
            assert_eq!(target.topology, expected);
            let entry = CatalogEntry {
                deployments: vec![PublishedDeployment {
                    id: "test".into(),
                    tensor_parallel: 2,
                    topology: Some(expected),
                    platform: Some(platform),
                }],
                ..Default::default()
            };
            let results = report("", Some(target), false, &[entry]);
            assert_eq!(results["topology"], json!(expected));
            assert_eq!(results["models"][0]["published_build"], json!(expected));
        }
        let conflict = parse(&["--gpus", "0,1", "--topology", "multi-host"]);
        assert!(search_target(&conflict, "gb300").is_err());
        let single = parse(&["--tp", "1", "--topology", "multi-host"]);
        assert!(search_target(&single, "gb10").is_err());
    }

    #[test]
    fn mixed_station_uses_the_selected_platform_for_tp() {
        let gpu = |ordinal, platform, architecture| VisibleGpu {
            ordinal,
            architecture,
            platform: Some(platform),
            memory_class: flare_helios::runtime_core::DeviceMemoryClass::Discrete,
            total_bytes: 0,
            free_bytes: 0,
        };
        let station = [
            gpu(0, "gb300", [10, 3]),
            gpu(1, "gb202", [12, 0]),
            gpu(2, "gb202", [12, 0]),
        ];
        let rtx = selected_platform(&station, &[2, 1]).unwrap();
        let gb300 = selected_platform(&station, &[0]).unwrap();
        assert_eq!(SearchTarget::new(rtx, 2).topology, Topology::SingleHost);
        assert_eq!(SearchTarget::new(gb300, 2).topology, Topology::MultiHost);
        assert_eq!(SearchTarget::new(gb300, 1).topology, Topology::SingleHost);
        assert!(selected_platform(&station, &[0, 2]).is_err());
        assert!(selected_platform(&station, &[3]).is_err());
    }

    #[test]
    fn tp_search_requires_both_requested_width_and_host_layout() {
        let build = |id: &str, width, layout, platform| CatalogEntry {
            id: id.into(),
            published_build: PublishedBuild::Unavailable("Only multi-GPU deployments listed"),
            deployments: vec![PublishedDeployment {
                id: id.into(),
                tensor_parallel: width,
                topology: layout,
                platform,
            }],
            ..Default::default()
        };
        let entries = |platform| {
            [
                build("local", 2, Some(Topology::SingleHost), Some(platform)),
                build("cluster", 2, Some(Topology::MultiHost), Some(platform)),
                build("opaque", 2, None, None),
                build("larger", 4, Some(Topology::MultiHost), Some(platform)),
                build("anonymous", 2, Some(Topology::MultiHost), None),
            ]
        };
        for (platform, expected, layout, title) in [
            ("gb202", "local", "single_host", "2 local GPUs"),
            ("gb10", "cluster", "multi_host", "2 hosts"),
            ("gb10b", "cluster", "multi_host", "2 hosts"),
            ("ga10b", "cluster", "multi_host", "2 hosts"),
            ("gb300", "cluster", "multi_host", "2 hosts"),
        ] {
            let filtered = report(
                "",
                Some(SearchTarget::new(platform, 2)),
                false,
                &entries(platform),
            );
            assert_eq!(filtered["hidden"], 4);
            assert_eq!(filtered["single_gpu_only"], false);
            assert_eq!(filtered["topology"], layout);
            assert_eq!(filtered["models"][0]["id"], expected);
            assert_eq!(filtered["models"][0]["published_build"], layout);
            assert!(render(&filtered, Canvas::sized(80, false)).contains(title));
        }
        let all = report(
            "",
            Some(SearchTarget::new("gb10", 2)),
            true,
            &entries("gb10"),
        );
        assert_eq!(all["hidden"], 0);
        assert_eq!(all["models"][0]["published_build"], "unavailable");
        assert_eq!(all["models"][2]["published_build"], "unknown");
        assert_eq!(all["models"][3]["published_build"], "unavailable");
        assert_eq!(all["models"][4]["published_build"], "unknown");
        assert_eq!(all["models"][4]["deployments"][0]["topology"], "multi_host");
        assert!(
            all["models"][4]["reason"]
                .as_str()
                .unwrap()
                .contains("GPU platform")
        );
        let plain = render(&all, Canvas::sized(80, false));
        assert!(plain.contains("TP2 multi-host"));
        assert!(plain.contains("TP4 multi-host"));
    }

    #[test]
    fn filtering_uses_the_published_build_even_when_revisions_share_a_platform() {
        let single = CatalogEntry {
            id: "publisher/core".into(),
            hardware: "GB10".into(),
            revision: "gb10-tp1".into(),
            revision_updated_at: "2026-11-05T18:06:29.000Z".into(),
            revision_bytes: Some(1 << 30),
            context_tokens: Some(32768),
            published_build: PublishedBuild::SingleGpu,
            ..Default::default()
        };
        let multi = CatalogEntry {
            id: "publisher/core-multi".into(),
            hardware: "GB10".into(),
            revision: "gb10".into(),
            published_build: PublishedBuild::Unavailable("Only multi-GPU deployments listed"),
            ..Default::default()
        };
        let entries = [
            multi,
            single,
            CatalogEntry {
                id: "publisher/core-unknown".into(),
                ..Default::default()
            },
        ];
        let filtered = report("core", Some(SearchTarget::new("gb10", 1)), false, &entries);
        assert_eq!(filtered["metadata"], "unverified");
        assert_eq!(filtered["hidden"], 2);
        assert_eq!(filtered["models"].as_array().unwrap().len(), 1);
        let model = &filtered["models"][0];
        assert_eq!(model["id"], "publisher/core");
        assert_eq!(model["published_build"], "single_gpu");
        assert_eq!(model["revision"], "gb10-tp1");
        assert_eq!(model["revision_updated_at"], "2026-11-05T18:06:29.000Z");
        assert_eq!(model["revision_bytes"], 1 << 30);
        let plain = render(&filtered, Canvas::sized(80, false));
        assert!(plain.contains("Revision gb10-tp1 · Hub updated 2026-11-05"));
        assert!(!plain.contains("18:06:29"));
        assert!(plain.contains("32,768 tokens"));
        assert!(plain.contains("--all"));
        assert!(!plain.contains("core-multi"));

        let all = report("core", Some(SearchTarget::new("gb10", 1)), true, &entries);
        assert_eq!(all["hidden"], 0);
        assert_eq!(all["models"][0]["published_build"], "unavailable");
        assert_eq!(all["models"][1], *model);
        assert_eq!(all["models"][2]["published_build"], "unknown");
        let plain = render(&all, Canvas::sized(80, false));
        assert_eq!(plain.matches("Hub updated").count(), 1);
        assert!(plain.contains("Only multi-GPU deployments listed"));
        assert!(plain.contains("Single-GPU support unknown"));
    }

    #[test]
    fn json_and_plain_text_distinguish_untracked_downloads_from_zero() {
        for (downloads, expected, label) in [
            (None, Value::Null, "Downloads not tracked"),
            (Some(0), json!(0), "Downloads 0"),
            (Some(1250), json!(1250), "Downloads 1,250"),
        ] {
            let entry = CatalogEntry {
                id: "publisher/core".into(),
                downloads,
                ..Default::default()
            };
            let results = report("", None, false, &[entry]);
            assert_eq!(results["models"][0].get("downloads"), Some(&expected));
            let plain = render(&results, Canvas::sized(80, false));
            assert!(plain.lines().any(|line| line.trim() == label), "{plain}");
        }
    }

    #[test]
    fn malformed_hub_dates_keep_the_full_escaped_timestamp() {
        let entry = CatalogEntry {
            id: "publisher/core".into(),
            revision_updated_at: "2026\x1bT18:06:29Z".into(),
            ..Default::default()
        };
        let results = report("", None, false, &[entry]);
        let plain = render(&results, Canvas::sized(80, false));
        assert!(plain.contains(r"Hub updated 2026\u{1b}T18:06:29Z"));
        assert!(!plain.contains('\x1b'));
    }

    #[test]
    fn missing_platform_preserves_candidates_and_escapes_hub_text() {
        let entries = [CatalogEntry {
            id: "publisher/core".into(),
            revision: "gb202-\x1b[2J\n".into(),
            hardware: "GB202".into(),
            ..Default::default()
        }];
        let results = report("", None, false, &entries);
        assert!(results["platform"].is_null());
        assert_eq!(results["single_gpu_only"], false);
        assert_eq!(results["models"][0]["revision"], entries[0].revision);
        let plain = render(&results, Canvas::sized(80, false));
        assert!(plain.contains("--platform"));
        assert!(plain.contains("publisher/core"));
        assert!(plain.contains(r"gb202-\u{1b}[2J\n"));
        assert!(!plain.contains('\x1b'));

        let filtered = report("", Some(SearchTarget::new("gb10", 1)), false, &entries);
        assert_eq!(filtered["models"], json!([]));
        assert!(render(&filtered, Canvas::sized(80, false)).contains("--all"));
        let empty = report("absent", Some(SearchTarget::new("gb10", 1)), false, &[]);
        assert!(render(&empty, Canvas::sized(80, false)).contains("No matching repositories"));
    }
}
