/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::model::PromptData;
use crate::{
    Result,
    cache::ConditioningEvent,
    frontend::{
        Frontend, RenderedPrompt,
        images::{ImageDescription, ImageProcessor, glm, video::VideoFramingKind},
    },
    model::PreparedInput,
};

pub(crate) fn prepare_input(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    images: &[ImageDescription],
    position_dimensions: usize,
) -> Result<PreparedInput> {
    if position_dimensions != 0 && position_dimensions != 3 {
        return Err(format!("unsupported GLM position_dimensions {position_dimensions}").into());
    }
    let markers = match processor {
        Some(proc) => proc.resolve_glm_markers(frontend)?,
        None => glm::resolve_markers(frontend)?,
    };
    let image_token = markers.image_id;
    let video_token = markers.video_id;

    if images.is_empty() {
        if rendered
            .token_ids
            .iter()
            .any(|&id| markers.is_disallowed_without_media(id))
        {
            return Err("image placeholders require matching image inputs".into());
        }
        let positions = if position_dimensions == 3 {
            (0..rendered.token_ids.len())
                .map(|position| [position as i64; 3])
                .collect()
        } else {
            Vec::new()
        };
        return Ok(PreparedInput {
            tokens: rendered.token_ids.clone(),
            token_expansions: Vec::new(),
            data: PromptData {
                positions,
                vision_token_indices: vec![-1; rendered.token_ids.len()],
                ..PromptData::default()
            },
            conditioning: Vec::new(),
            conditioned_inputs: Vec::new(),
        });
    }

    let processor = processor.ok_or("image processing is unavailable")?;
    let video_enabled = processor.video_config().is_some();
    let has_video_inputs = images.iter().any(ImageDescription::is_video);
    let has_video_markers = rendered
        .token_ids
        .iter()
        .any(|&id| markers.is_video_marker(id));
    if (has_video_inputs || has_video_markers) && !video_enabled {
        return Err("GLM video inputs require prepared frontend video settings".into());
    }
    if has_video_inputs && video_token.is_none() {
        return Err("video placeholder must encode one distinct token".into());
    }

    let placeholder_count = rendered
        .token_ids
        .iter()
        .filter(|id| **id == image_token || (video_enabled && video_token == Some(**id)))
        .count();
    if placeholder_count != images.len() {
        return Err("GLM image placeholders do not match the tokenizer or input images".into());
    }

    let processed = processor.describe_inputs(images)?;
    let use_timestamps = processor
        .video_config()
        .is_some_and(|cfg| cfg.framing == VideoFramingKind::TimestampedBracketed);
    let needs_frame_delimiters = use_timestamps && has_video_inputs;
    let (begin_image_token, end_image_token) = if needs_frame_delimiters {
        markers.timestamp_delimiters()?
    } else {
        (0, 0)
    };

    let mut tokens = Vec::new();
    let mut data = PromptData::default();
    let mut conditioning = Vec::new();
    let mut token_expansions = Vec::with_capacity(images.len());
    let (mut item, mut offset) = (0usize, 0usize);
    let mut cur_pos = 0i64;

    let emit_text = |tokens: &mut Vec<u32>,
                     data: &mut PromptData,
                     cur_pos: &mut i64,
                     ids: &[u32]| {
        for &id in ids {
            tokens.push(id);
            data.vision_token_indices.push(-1);
            if position_dimensions == 3 {
                data.positions.push([*cur_pos, *cur_pos, *cur_pos]);
                *cur_pos += 1;
            }
        }
    };

    for (source_index, &token) in rendered.token_ids.iter().enumerate() {
        let before = tokens.len();
        if token == image_token {
            let source = &images[item];
            if source.is_video() {
                return Err("GLM image placeholder matched a video input".into());
            }
            let geometry = processed.geometry[item];
            let [t, h_p, w_p] = geometry.grid_thw;
            if t != 1 || h_p <= 0 || w_p <= 0 || h_p % 2 != 0 || w_p % 2 != 0 {
                return Err(
                    "GLM image grid must have temporal size 1 and positive even spatial dimensions"
                        .into(),
                );
            }
            let (h_m, w_m) = (h_p / 2, w_p / 2);
            let count = geometry.tokens;
            if (h_m * w_m) as usize != count {
                return Err("GLM image token count does not match image grid".into());
            }
            conditioning.push(ConditioningEvent {
                position: tokens.len() as u64,
                identity: source.identity,
            });
            tokens.extend(std::iter::repeat_n(image_token, count));
            data.vision_token_indices
                .extend((offset..offset + count).map(|i| i as i32));
            if position_dimensions == 3 {
                for y in 0..h_m {
                    for x in 0..w_m {
                        data.positions.push([cur_pos, cur_pos + y, cur_pos + x]);
                    }
                }
                cur_pos += h_m.max(w_m);
            }
            offset += count;
            item += 1;
            token_expansions.push((source_index, tokens.len() - before - 1));
        } else if video_enabled && video_token == Some(token) {
            let source = &images[item];
            if !source.is_video() {
                return Err("GLM video placeholder matched a still image input".into());
            }
            let geometry = processed.geometry[item];
            let [t, h_p, w_p] = geometry.grid_thw;
            if t <= 0 || h_p <= 0 || w_p <= 0 || h_p % 2 != 0 || w_p % 2 != 0 {
                return Err(
                    "GLM video grid must have positive temporal and even spatial dimensions".into(),
                );
            }
            let (h_m, w_m) = (h_p / 2, w_p / 2);
            let chunk_tokens = (h_m * w_m) as usize;
            if (t as usize).checked_mul(chunk_tokens) != Some(geometry.tokens) {
                return Err("GLM video token count does not match video grid".into());
            }

            if use_timestamps {
                if source.video_chunk_timestamps_ms.len() != t as usize {
                    return Err(
                        "video timestamp count does not match temporal chunk count".into(),
                    );
                }
                for (chunk_idx, &ms) in source.video_chunk_timestamps_ms.iter().enumerate() {
                    emit_text(&mut tokens, &mut data, &mut cur_pos, &[begin_image_token]);
                    let identity = source
                        .video_chunk_identities
                        .get(chunk_idx)
                        .copied()
                        .unwrap_or(source.identity);
                    conditioning.push(ConditioningEvent {
                        position: tokens.len() as u64,
                        identity,
                    });
                    tokens.extend(std::iter::repeat_n(image_token, chunk_tokens));
                    data.vision_token_indices
                        .extend((offset..offset + chunk_tokens).map(|i| i as i32));
                    if position_dimensions == 3 {
                        for y in 0..h_m {
                            for x in 0..w_m {
                                data.positions.push([cur_pos, cur_pos + y, cur_pos + x]);
                            }
                        }
                        cur_pos += h_m.max(w_m);
                    }
                    offset += chunk_tokens;
                    emit_text(&mut tokens, &mut data, &mut cur_pos, &[end_image_token]);

                    let seconds = ms as f64 / 1000.0;
                    let label = format!("{seconds:.1} seconds");
                    let label_ids = frontend.encode(&label, false)?;
                    if label_ids
                        .iter()
                        .any(|&id| markers.is_disallowed_without_media(id))
                    {
                        return Err(
                            "GLM video timestamp label must encode as ordinary text tokens".into(),
                        );
                    }
                    emit_text(&mut tokens, &mut data, &mut cur_pos, &label_ids);
                }
            } else {
                for chunk_idx in 0..(t as usize) {
                    let identity = source
                        .video_chunk_identities
                        .get(chunk_idx)
                        .copied()
                        .unwrap_or(source.identity);
                    conditioning.push(ConditioningEvent {
                        position: tokens.len() as u64,
                        identity,
                    });
                    tokens.extend(std::iter::repeat_n(image_token, chunk_tokens));
                    data.vision_token_indices
                        .extend((offset..offset + chunk_tokens).map(|i| i as i32));
                    offset += chunk_tokens;
                }
                if position_dimensions == 3 {
                    for frame in 0..t {
                        for y in 0..h_m {
                            for x in 0..w_m {
                                data.positions
                                    .push([cur_pos + frame, cur_pos + y, cur_pos + x]);
                            }
                        }
                    }
                    cur_pos += t.max(h_m).max(w_m);
                }
            }
            item += 1;
            token_expansions.push((source_index, tokens.len() - before - 1));
        } else {
            emit_text(&mut tokens, &mut data, &mut cur_pos, &[token]);
        }
    }

    Ok(PreparedInput {
        tokens,
        token_expansions,
        data,
        conditioning,
        conditioned_inputs: vec![],
    })
}
