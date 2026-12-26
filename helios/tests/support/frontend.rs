/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Convert reference checkpoint configuration for native frontend tests.

#![allow(dead_code)]

use crate::frontend::{Asset, TokenizerSettings};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn read_bytes(asset: &Asset) -> Result<Vec<u8>, String> {
    if asset.range.is_some() {
        return Err("reference fixture requires a source configuration file".into());
    }
    let bytes = std::fs::read(&asset.path)
        .map_err(|e| format!("{}: {e}", asset.path.display()))?;
    if format!("{:x}", Sha256::digest(&bytes)) != asset.sha256 {
        return Err("reference fixture asset SHA256 mismatch".into());
    }
    Ok(bytes)
}

fn read(asset: &Asset) -> Result<Value, String> {
    serde_json::from_slice(&read_bytes(asset)?).map_err(|e| e.to_string())
}

pub fn verify_asset(asset: &Asset) -> Result<(), String> {
    read_bytes(asset).map(|_| ())
}

pub fn parse_chat_template_arg(
    args: impl IntoIterator<Item = std::ffi::OsString>,
) -> Result<(Vec<std::ffi::OsString>, Option<std::path::PathBuf>), String> {
    let mut positional = Vec::new();
    let mut chat_template = None;
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        if arg == "--chat-template" {
            let path = iter
                .next()
                .ok_or_else(|| "--chat-template requires a path".to_owned())?;
            if path.is_empty() || path.to_str().is_some_and(|value| value.starts_with("--")) {
                return Err("--chat-template requires a path".into());
            }
            if chat_template
                .replace(std::path::PathBuf::from(path))
                .is_some()
            {
                return Err("--chat-template may be specified at most once".into());
            }
        } else if let Some(value) = arg
            .to_str()
            .and_then(|value| value.strip_prefix("--chat-template="))
        {
            if value.is_empty() {
                return Err("--chat-template requires a path".into());
            }
            if chat_template
                .replace(std::path::PathBuf::from(value))
                .is_some()
            {
                return Err("--chat-template may be specified at most once".into());
            }
        } else {
            positional.push(arg);
        }
    }
    Ok((positional, chat_template))
}

pub fn chat_template_asset(
    snapshot: Asset,
    override_path: Option<&std::path::Path>,
) -> Result<Asset, String> {
    let Some(path) = override_path else {
        return Ok(snapshot);
    };
    verify_asset(&snapshot)?;
    let path = std::path::absolute(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Asset {
        range: None,
        sha256: format!("{:x}", Sha256::digest(&bytes)),
        path,
    })
}

pub fn verified_annotated_template(
    snapshot: &Asset,
    patch_json: &str,
    annotated_path: std::path::PathBuf,
) -> Result<Asset, String> {
    verify_asset(snapshot)?;
    let patch: Value = serde_json::from_str(patch_json).map_err(|e| e.to_string())?;
    let source_sha256 = patch["source_sha256"]
        .as_str()
        .ok_or("template patch missing source_sha256")?;
    if snapshot.sha256 != source_sha256 {
        return Err(format!(
            "snapshot chat template digest {} does not match patch source_sha256 {}",
            snapshot.sha256, source_sha256
        ));
    }
    let result_sha256 = patch["result_sha256"]
        .as_str()
        .ok_or("template patch missing result_sha256")?;
    let path = std::path::absolute(&annotated_path).map_err(|e| e.to_string())?;
    Ok(Asset {
        range: None,
        path,
        sha256: result_sha256.into(),
    })
}

pub fn tokens(asset: &Asset) -> Result<TokenizerSettings, String> {
    let source = read(asset)?;
    let content = |value: &Value| value.get("content").unwrap_or(value).clone();
    let mut settings = serde_json::Map::new();
    for name in [
        "bos_token",
        "eos_token",
        "unk_token",
        "sep_token",
        "pad_token",
        "cls_token",
        "mask_token",
    ] {
        if let Some(value) = source.get(name).filter(|v| !v.is_null()) {
            settings.insert(name.into(), content(value));
        }
    }
    if let Some(values) = source
        .get("additional_special_tokens")
        .and_then(Value::as_array)
    {
        settings.insert(
            "additional_special_tokens".into(),
            json!({"values": values.iter().map(content).collect::<Vec<_>>()}),
        );
    }
    serde_json::from_value(settings.into()).map_err(|e| e.to_string())
}

#[cfg(feature = "images")]
pub fn image(
    preprocessor: &Asset,
    model: &Asset,
) -> Result<crate::frontend::images::ImageSettings, String> {
    let processor = read(preprocessor)?;
    let model = read(model)?;
    let settings = if processor["image_processor_type"] == "DeepSeekV4ImageProcessor" {
        json!({"deepseek4": {}})
    } else if model["model_type"] == "mimo_v2" {
        json!({"mimo": {
            "min_pixels": processor["min_pixels"], "max_pixels": processor["max_pixels"],
            "image_mean": processor["image_mean"], "image_std": processor["image_std"],
        }})
    } else {
        json!({"qwen": {
            "min_pixels": processor["size"]["shortest_edge"], "max_pixels": processor["size"]["longest_edge"],
            "position_side": 48, "image_token_id": model["image_token_id"], "video_token_id": model["video_token_id"],
        }})
    };
    serde_json::from_value(settings).map_err(|e| e.to_string())
}

pub fn contract(name: &str) -> crate::model::PreparedContract {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/support/contracts")
        .join(format!("{name}.json"));
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// The frontend syntax of a recipe: its `<name>_frontend.json` fixture when it has one (recipes
/// whose tests need no full prepared contract), otherwise the frontend of the full contract.
pub fn frontend_contract(name: &str) -> crate::model::contract::FrontendContract {
    let directory = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/support/contracts");
    match std::fs::read(directory.join(format!("{name}_frontend.json"))) {
        Ok(bytes) => serde_json::from_slice(&bytes).unwrap(),
        Err(_) => contract(name).frontend,
    }
}

pub fn model_config(contract: crate::model::PreparedContract) -> crate::model::ModelConfig {
    crate::model::ModelConfig {
        completion_token_capacity: 16,
        max_top_logprobs: 0,
        logprob_token_id_capacity: 0,
        prepared_sequence_tokens: 1048576,
        contract,
        model_id: "frontend-fixture".into(),
        identity: [0; 32],
        prefix_cache_identity: None,
        limits: crate::scheduler::SchedulerLimits {
            request_slots: 4,
            max_active: 4,
            max_sequence_tokens: 1048576,
            prefill_chunk_size: 4096,
            pages: 8192,
            snapshots: 16,
        },
        eos_token_ids: vec![1],
        sampling_ranges: Default::default(),
        sampling_defaults: Default::default(),
        max_new_tokens: 2048,
        speculative_widths: vec![],
        speculative_fixed_width: None,
        speculative_token_capacity: 512,
        decode_weight_bytes: 0,
        device_pages: None,
    }
}
