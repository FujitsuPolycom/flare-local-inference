/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Prepared frontend syntax and image layouts construct shared request data.

use crate::{
    Result,
    frontend::{
        Frontend, RenderedPrompt,
        images::{ImageProcessor, RgbImage},
        within_ordinary,
    },
    model::{ModelConfig, PreparedInput, PromptData, contract::ImageLayoutKind},
};
use serde_json::{Map, Value};

pub fn prepare_input(
    config: &ModelConfig,
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    images: Vec<RgbImage>,
) -> Result<PreparedInput> {
    let images = if images.is_empty() { vec![] } else {
        let processor = processor.ok_or("image processing is unavailable")?;
        images.into_iter().map(|image| Ok(crate::frontend::images::ImageInput {
            description: processor.describe_image(&image)?,
            source: crate::frontend::images::ImageSource::Decoded(std::sync::Arc::new(image)),
        })).collect::<Result<Vec<_>>>()?
    };
    prepare_image_inputs(config, frontend, processor, rendered, images)
}

pub fn prepare_image_inputs(
    config: &ModelConfig,
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    inputs: Vec<crate::frontend::images::ImageInput>,
) -> Result<PreparedInput> {
    prepare_multimodal_inputs(config, frontend, processor, rendered, inputs, Vec::new())
}

pub fn prepare_multimodal_inputs(
    config: &ModelConfig,
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    inputs: Vec<crate::frontend::images::ImageInput>,
    audios: Vec<crate::frontend::audio::ProcessedAudioClip>,
) -> Result<PreparedInput> {
    let images = inputs.iter().map(|i| i.description.clone()).collect::<Vec<_>>();
    if rendered
        .token_ids
        .iter()
        .any(|token| config.contract.frontend.rejected_tokens.contains(token))
    {
        return Err("prompt contains an input token outside the prepared frontend contract".into());
    }
    let mut prepared = match config.contract.frontend.image_layout {
        Some(ImageLayoutKind::Bracketed) => crate::frontend::images::layouts::bracketed::prepare_input(
            frontend,
            processor,
            rendered,
            &images,
            config.contract.frontend.image_tokens.as_ref(),
        )?,
        Some(ImageLayoutKind::Glm) => crate::frontend::images::layouts::glm::prepare_input(
            frontend, processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::ClassToken) => crate::frontend::images::layouts::class_token::prepare_input(
            config.contract.frontend.image_tokens.as_ref()
                .ok_or("class-token image layout requires a prepared feature token")?.feature_token,
            processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::Qwen) => crate::frontend::images::layouts::qwen::prepare_input(
            frontend, processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::Moonvit) => crate::frontend::images::layouts::moonvit::prepare_input(
            frontend, processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::Radio) => crate::frontend::images::layouts::radio::prepare_input(
            frontend, processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::Step) => crate::frontend::images::layouts::step::prepare_input(
            frontend, processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::Mimo) => crate::frontend::images::layouts::mimo::prepare_input(
            frontend, processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::DeepseekRowMajor) => {
            crate::frontend::images::layouts::deepseek::prepare_row_major_input(
                config.contract.vocabulary,
                frontend,
                processor,
                rendered,
                &images,
            )?
        }
        Some(ImageLayoutKind::Deepseek) => {
            crate::frontend::images::layouts::deepseek::prepare_input(
                config.contract.vocabulary,
                frontend,
                processor,
                rendered,
                &images,
            )?
        }
        None => {
            if !images.is_empty() {
                return Err("prepared input contract has no image layout".into());
            }
            PreparedInput {
                tokens: rendered.token_ids.clone(),
                token_expansions: vec![],
                data: PromptData {
                    positions: if config.contract.frontend.position_dimensions == 3 {
                        (0..rendered.token_ids.len())
                            .map(|p| [p as i64; 3])
                            .collect()
                    } else {
                        vec![]
                    },
                    ..Default::default()
                },
                conditioning: vec![],
                conditioned_inputs: vec![],
                conditioned_audio_inputs: vec![],
            }
        }
    };
    if prepared.token_expansions.len() != inputs.len() {
        return Err("image expansions do not match input descriptions".into());
    }
    if !images.is_empty() {
        let processor = std::sync::Arc::new(processor.ok_or("image processing is unavailable")?.clone());
        let geometry = images.iter().map(|i| i.geometry).collect::<Vec<_>>();
        let mut feature_offset = 0;
        let mut expansion_offset = 0;
        for ((input, geometry), (original, additional)) in inputs.into_iter().zip(&geometry)
            .zip(&prepared.token_expansions) {
            let start = original + expansion_offset;
            prepared.conditioned_inputs.push(crate::frontend::images::PreparedImageInput::new(
                input, start..start + additional + 1,
                feature_offset..feature_offset + geometry.tokens, processor.clone(),
            ));
            feature_offset += geometry.tokens;
            expansion_offset += additional;
        }
    }
    apply_audio_inputs(config, &mut prepared, audios)?;
    super::validate_prompt_data(config, &prepared.tokens, &prepared.data)?;
    validate_conditioned_inputs(config, &prepared.tokens, &prepared.data, &prepared.conditioned_inputs)?;
    validate_conditioned_audio_inputs(
        config,
        &prepared.tokens,
        &prepared.data,
        &prepared.conditioned_audio_inputs,
        &prepared.conditioning,
    )?;
    Ok(prepared)
}

fn apply_audio_inputs(
    config: &ModelConfig,
    prepared: &mut PreparedInput,
    audios: Vec<crate::frontend::audio::ProcessedAudioClip>,
) -> Result<()> {
    let audio_cap = &config.contract.audio;
    let audio_tokens_layout = config.contract.frontend.audio_tokens.as_ref();
    let placeholder_id = audio_tokens_layout.map(|t| t.feature_token);
    if audios.is_empty() {
        if audio_cap.enabled()
            && let Some(pid) = placeholder_id
            && prepared.tokens.contains(&pid)
        {
            return Err("audio placeholder count does not match input audio clips".into());
        }
        return Ok(());
    }
    if !audio_cap.enabled() {
        return Err(crate::Error::admission(
            crate::AdmissionError::Feature,
            "model core does not support audio inputs",
        ));
    }
    if audios.len() > audio_cap.max_clips {
        return Err(crate::Error::admission(
            crate::AdmissionError::Context,
            format!(
                "request contains {} audio clips, exceeding the prepared limit of {}",
                audios.len(),
                audio_cap.max_clips
            ),
        ));
    }
    let audio_layout =
        audio_tokens_layout.ok_or("audio input contract lacks an audio token layout")?;
    let feature_token = audio_layout.feature_token;
    let envelope = audio_layout.start_token.zip(audio_layout.end_token);

    let total_features: usize = audios.iter().map(|c| c.geometry.tokens).sum();
    if total_features > audio_cap.features_per_request {
        return Err(crate::Error::admission(
            crate::AdmissionError::Context,
            format!(
                "audio clips require {total_features} features, exceeding the prepared limit of {}",
                audio_cap.features_per_request
            ),
        ));
    }

    let has_vision_indices = !prepared.data.vision_token_indices.is_empty();
    let has_positions = !prepared.data.positions.is_empty();
    let placeholder_positions: Vec<usize> = prepared
        .tokens
        .iter()
        .enumerate()
        .filter(|&(pos, &id)| {
            id == feature_token
                && (!has_vision_indices || prepared.data.vision_token_indices[pos] < 0)
        })
        .map(|(pos, _)| pos)
        .collect();
    if placeholder_positions.len() != audios.len() {
        return Err("audio placeholder count does not match input audio clips".into());
    }

    if audios.iter().any(|c| c.geometry.tokens == 0) {
        return Err("audio clip produced zero feature tokens".into());
    }
    let old_len = prepared.tokens.len();
    let envelope_extra = if envelope.is_some() { 2 } else { 0 };
    let extra_total: usize = audios
        .iter()
        .map(|c| c.geometry.tokens + envelope_extra - 1)
        .sum();
    let new_len = old_len + extra_total;

    let mut new_tokens = Vec::with_capacity(new_len);
    let mut new_vision_indices = if has_vision_indices {
        Vec::with_capacity(new_len)
    } else {
        Vec::new()
    };
    let mut new_audio_indices = Vec::with_capacity(new_len);
    let mut new_positions = if has_positions {
        Vec::with_capacity(new_len)
    } else {
        Vec::new()
    };
    let mut old_to_new = vec![0usize; old_len + 1];
    let mut audio_iter = audios.into_iter();
    let mut next_placeholder = 0usize;
    let mut feature_cursor = 0usize;
    let mut new_audio_expansions: Vec<(usize, usize)> = Vec::new();
    let mut new_audio_conditioning: Vec<crate::cache::ConditioningEvent> = Vec::new();
    let mut prepared_audio_inputs: Vec<crate::frontend::audio::PreparedAudioInput> = Vec::new();

    // Map expanded index back to original rendered index before image expansions.
    let map_to_original = |pos: usize, img_expansions: &[(usize, usize)]| -> usize {
        let mut shift = 0usize;
        for &(orig, add) in img_expansions {
            if orig + shift < pos {
                shift += add;
            } else {
                break;
            }
        }
        pos.saturating_sub(shift)
    };

    let mut pos_delta = 0i64;
    for old_idx in 0..old_len {
        old_to_new[old_idx] = new_tokens.len();
        if placeholder_positions.get(next_placeholder) == Some(&old_idx) {
            let clip = audio_iter.next().unwrap();
            let count = clip.geometry.tokens;
            let span_start = new_tokens.len();
            let additional = count + envelope_extra - 1;
            let base_pos = if has_positions {
                prepared.data.positions[old_idx][0] + pos_delta
            } else {
                0
            };
            let mut local_p = base_pos;
            let mut push_token = |token: u32, audio_idx: i32| {
                new_tokens.push(token);
                if has_vision_indices {
                    new_vision_indices.push(-1);
                }
                new_audio_indices.push(audio_idx);
                if has_positions {
                    new_positions.push([local_p; 3]);
                    local_p += 1;
                }
            };
            if let Some((start_tok, _)) = envelope {
                push_token(start_tok, -1);
            }
            for offset in 0..count {
                push_token(feature_token, (feature_cursor + offset) as i32);
            }
            if let Some((_, end_tok)) = envelope {
                push_token(end_tok, -1);
            }
            let span_end = new_tokens.len();
            pos_delta += additional as i64;
            new_audio_conditioning.push(crate::cache::ConditioningEvent {
                position: span_start as u64,
                identity: clip.identity,
            });
            let orig_idx = map_to_original(old_idx, &prepared.token_expansions);
            new_audio_expansions.push((orig_idx, additional));
            prepared_audio_inputs.push(crate::frontend::audio::PreparedAudioInput {
                clip,
                token_span: span_start..span_end,
                feature_range: feature_cursor..feature_cursor + count,
            });
            feature_cursor += count;
            next_placeholder += 1;
        } else {
            new_tokens.push(prepared.tokens[old_idx]);
            if has_vision_indices {
                new_vision_indices.push(prepared.data.vision_token_indices[old_idx]);
            }
            new_audio_indices.push(-1);
            if has_positions {
                let p = prepared.data.positions[old_idx];
                new_positions.push([p[0] + pos_delta, p[1] + pos_delta, p[2] + pos_delta]);
            }
        }
    }
    old_to_new[old_len] = new_tokens.len();

    for span in &mut prepared.data.spans {
        span.start = old_to_new[span.start];
        span.end = old_to_new[span.end];
    }
    for input in &mut prepared.conditioned_inputs {
        input.token_span.start = old_to_new[input.token_span.start];
        input.token_span.end = old_to_new[input.token_span.end];
    }
    for event in &mut prepared.conditioning {
        let old_pos = event.position as usize;
        if let Some(&mapped) = old_to_new.get(old_pos) {
            event.position = mapped as u64;
        }
    }
    prepared.conditioning.extend(new_audio_conditioning);
    prepared.conditioning.sort_by_key(|e| e.position);
    prepared.token_expansions.extend(new_audio_expansions);
    prepared.token_expansions.sort_by_key(|&(orig, _)| orig);
    prepared.tokens = new_tokens;
    if has_vision_indices {
        prepared.data.vision_token_indices = new_vision_indices;
    }
    prepared.data.audio_token_indices = new_audio_indices;
    if has_positions {
        prepared.data.positions = new_positions;
    }
    prepared.conditioned_audio_inputs = prepared_audio_inputs;
    Ok(())
}

fn validate_feature_span(
    all_indices: &[i32],
    token_span: std::ops::Range<usize>,
    feature_start: usize,
    feature_count: usize,
    require_monotonic: bool,
) -> Result<()> {
    let indices = all_indices
        .get(token_span)
        .ok_or("conditioned input has no prompt feature indices")?;
    let mut seen = vec![false; feature_count];
    let mut expected_local = 0usize;
    for index in indices.iter().copied().filter(|index| *index >= 0) {
        let local = (index as usize)
            .checked_sub(feature_start)
            .filter(|local| *local < seen.len())
            .ok_or("conditioned feature belongs to another input")?;
        if std::mem::replace(&mut seen[local], true) {
            return Err("conditioned feature appears more than once in the prompt".into());
        }
        if require_monotonic && local != expected_local {
            return Err(
                "conditioned audio feature indices must be strictly monotonic within each span"
                    .into(),
            );
        }
        expected_local += 1;
    }
    if seen.iter().any(|seen| !seen) {
        return Err("conditioned input features are absent from its prompt span".into());
    }
    Ok(())
}

fn validate_conditioned_spans<T>(
    tokens_len: usize,
    all_indices: &[i32],
    inputs: &[T],
    require_monotonic: bool,
    geometry_err: &'static str,
    ownership_err: &'static str,
    mut inspect: impl FnMut(&T) -> Option<(std::ops::Range<usize>, std::ops::Range<usize>, usize)>,
) -> Result<()> {
    let mut token_end = 0usize;
    let mut feature_end = 0usize;
    for input in inputs {
        let Some((token_span, feature_range, feature_count)) = inspect(input) else {
            return Err(geometry_err.into());
        };
        if token_span.start < token_end
            || token_span.start >= token_span.end
            || token_span.end > tokens_len
            || feature_range.start != feature_end
            || feature_range.end.checked_sub(feature_end) != Some(feature_count)
            || feature_count == 0
            || feature_range.end > i32::MAX as usize
        {
            return Err(geometry_err.into());
        }
        validate_feature_span(
            all_indices,
            token_span.clone(),
            feature_end,
            feature_count,
            require_monotonic,
        )?;
        token_end = token_span.end;
        feature_end = feature_range.end;
    }
    if all_indices.iter().filter(|index| **index >= 0).count() != feature_end {
        return Err(ownership_err.into());
    }
    Ok(())
}

pub(crate) fn validate_conditioned_inputs(
    config: &ModelConfig,
    tokens: &[u32],
    data: &PromptData,
    inputs: &[crate::frontend::images::PreparedImageInput],
) -> Result<()> {
    let vision = &config.contract.vision;
    let max_patches = vision.patch_capacities.last().copied().unwrap_or(0);
    validate_conditioned_spans(
        tokens.len(),
        &data.vision_token_indices,
        inputs,
        false,
        "conditioned input spans or features violate prompt geometry",
        "prompt features are not owned by conditioned input spans",
        |input| {
            let valid = input.geometry.tokens <= vision.features_per_request
                && input.geometry.patches <= max_patches
                && input
                    .geometry
                    .tokens
                    .checked_mul(vision.patches_per_feature)
                    == Some(input.geometry.patches)
                && input.feature_range.end <= tokens.len();
            valid.then(|| {
                (
                    input.token_span.clone(),
                    input.feature_range.clone(),
                    input.geometry.tokens,
                )
            })
        },
    )
}

pub(crate) fn validate_conditioned_audio_inputs(
    config: &ModelConfig,
    tokens: &[u32],
    data: &PromptData,
    inputs: &[crate::frontend::audio::PreparedAudioInput],
    conditioning: &[crate::cache::ConditioningEvent],
) -> Result<()> {
    let audio = &config.contract.audio;
    if !inputs.is_empty() && !audio.enabled() {
        return Err("conditioned audio inputs require prepared audio capabilities".into());
    }
    if inputs.len() > audio.max_clips {
        return Err("conditioned audio clip count exceeds prepared limit".into());
    }
    let max_frames = audio.frame_capacities.last().copied().unwrap_or(0);
    validate_conditioned_spans(
        tokens.len(),
        &data.audio_token_indices,
        inputs,
        true,
        "conditioned audio spans or features violate prompt geometry",
        "prompt audio features are not owned by conditioned audio spans",
        |input| {
            let frames = input.clip.geometry.frames;
            let clip_tokens = input.clip.geometry.tokens;
            let valid = frames > 0
                && frames <= max_frames
                && clip_tokens == frames.div_ceil(audio.frames_per_feature)
                && frames.checked_mul(audio.mel_bins) == Some(input.clip.mel_features.len())
                && input.feature_range.end <= audio.features_per_request;
            valid.then(|| {
                (
                    input.token_span.clone(),
                    input.feature_range.clone(),
                    clip_tokens,
                )
            })
        },
    )?;
    for input in inputs {
        let mut matched = false;
        for event in conditioning {
            if event.position == input.token_span.start as u64 {
                if event.identity != input.clip.identity {
                    return Err(
                        "prompt conditioning identity does not match conditioned audio clip".into(),
                    );
                }
                matched = true;
            }
        }
        if !matched {
            return Err("conditioned audio clip lacks a matching conditioning event".into());
        }
    }
    Ok(())
}

/// Reasoning delimiters that the tokenizer encodes as one token which decodes back
/// to the delimiter, for output parsers that gate on token identity. Generated text
/// spells them in ordinary pieces when it mentions them, so only the token delimits.
/// Grammars and output parsers must share one derivation.
pub fn reasoning_delimiter_tokens(
    frontend: &Frontend,
    syntax: &super::contract::FrontendContract,
) -> Result<Vec<(u32, String)>> {
    let Some(reasoning) = syntax
        .reasoning
        .as_ref()
        .filter(|_| crate::output::OutputPipeline::gates_reasoning_tokens(syntax))
    else {
        return Ok(vec![]);
    };
    let mut tokens = Vec::new();
    for marker in [&reasoning.open, &reasoning.close] {
        if let [id] = frontend.encode(marker, false)?[..] {
            if frontend.decode(&[id], false)? == *marker {
                tokens.push((id, marker.clone()));
            }
        }
    }
    Ok(tokens)
}

/// The added tokens of the markers that the prepared syntax names: its reasoning delimiters and
/// terminal markers, the delimiters of the tool-call parser kind it selects, and its image feature
/// and span tokens. Request text that spells one must stay ordinary text even when the tokenizer does not
/// mark the token special and the chat template does not name it.
pub fn declared_control_tokens(
    frontend: &Frontend,
    syntax: &super::contract::FrontendContract,
) -> Result<Vec<u32>> {
    let mut tokens = Vec::new();
    for marker in crate::output::OutputPipeline::declared_markers(syntax) {
        tokens.extend(frontend.encode(marker, false)?);
    }
    tokens.extend(syntax.image_tokens.iter().flat_map(super::contract::ImageTokenLayout::token_ids));
    tokens.extend(syntax.audio_tokens.iter().flat_map(super::contract::AudioTokenLayout::token_ids));
    Ok(tokens)
}

/// `delimiters` comes from `reasoning_delimiter_tokens` for this frontend and contract.
pub fn prepare_output(
    config: &ModelConfig,
    frontend: &Frontend,
    rendered: &RenderedPrompt,
    messages: &[Value],
    options: &Map<String, Value>,
    structured: bool,
    delimiters: &[(u32, String)],
) -> Result<crate::output::OutputConfig> {
    let syntax = &config.contract.frontend;
    let effective = |name: &str| {
        options
            .get(name)
            .or_else(|| frontend.template_default(name))
    };
    let continuation = effective("continue_final_message")
        .is_some_and(|v| v == &Value::Bool(true) || v.as_str().is_some_and(|s| !s.is_empty()));
    let open_assistant = effective("add_generation_prompt") == Some(&Value::Bool(true))
        || (continuation && messages.last().is_some_and(|m| m["role"] == "assistant"));
    // Markers are found in the rendered text, skipping a spelling that request text wrote
    // completely. A marker the template builds from request fields (`'<|im_start|>' + role`)
    // has template-written bytes and stays a marker.
    let text = rendered.text.as_str();
    let ordinary = rendered.ordinary.as_slice();
    let find_last = |marker: &str, from: usize| {
        text[from..]
            .rmatch_indices(marker)
            .map(|(at, _)| from + at..from + at + marker.len())
            .find(|range| !within_ordinary(ordinary, range.start, range.end))
    };
    let starts = |at: usize, marker: &str| {
        text[at..].starts_with(marker) && !within_ordinary(ordinary, at, at + marker.len())
    };
    let body_start = open_assistant
        .then(|| find_last(&syntax.assistant_marker, 0))
        .flatten()
        .map(|marker| marker.end);
    let prefix = body_start.filter(|&body_start| {
        !syntax
            .message_end_markers
            .iter()
            .any(|end| find_last(end, body_start).is_some())
    });
    // A template may resume the assistant turn after an embedded tool response.
    let resumed = body_start.map(|body_start| {
        syntax
            .message_end_markers
            .iter()
            .filter_map(|end| find_last(end, body_start).map(|marker| marker.end))
            .max()
            .unwrap_or(body_start)
    });
    let mut reasoning = syntax.reasoning.as_ref().is_some_and(|r| {
        resumed.is_some_and(|from| {
            find_last(&r.open, from).is_some_and(|open| {
                find_last(&r.close, from).is_none_or(|close| open.start > close.start)
            })
        })
    });
    if let Some(r) = syntax
        .reasoning
        .as_ref()
        .filter(|r| r.kind == super::contract::ReasoningParserKind::XtmlThink)
    {
        // Ordinary XTML text can spell a delimiter without containing its control tokens.
        let last_marker = |marker: &str| -> Result<Option<usize>> {
            let ids = frontend.encode(marker, false)?;
            if ids.is_empty() {
                return Err("reasoning delimiters must encode to nonempty token sequences".into());
            }
            Ok(rendered
                .token_ids
                .windows(ids.len())
                .rposition(|tokens| tokens == ids))
        };
        let opened = last_marker(&r.open)?;
        let closed = last_marker(&r.close)?;
        reasoning =
            open_assistant && opened.is_some_and(|open| closed.is_none_or(|close| open > close));
    }
    let tools = options
        .get("tools")
        .or_else(|| frontend.template_default("tools"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if !tools.is_empty() && syntax.tools.is_none() {
        return Err("tool parsing is not prepared".into());
    }
    let markers = syntax
        .tools
        .as_ref()
        .map_or(&[] as &[&str], |tool| crate::output::OutputPipeline::envelope_markers(tool.kind));
    let mut control_tokens = markers
        .iter()
        .map(|&marker| {
            let ids = frontend.encode(marker, false)?;
            if ids.len() != 1 {
                return Err("output envelope delimiters must each occupy one tokenizer token".into());
            }
            Ok((ids[0], marker.to_owned()))
        })
        .collect::<Result<Vec<_>>>()?;
    if syntax.tools.as_ref().is_some_and(|tool| tool.kind == super::contract::ToolParserKind::Dsml) {
        let tokenizer = frontend.tokenizer();
        for name in crate::output::dsml::CONTROL_MARKERS {
            if let Some(&id) = tokenizer.get_added_vocabulary().get_vocab().get(name) {
                if !delimiters.iter().any(|(existing, _)| *existing == id) {
                    control_tokens.push((id, name.to_owned()));
                }
            }
        }
    }
    control_tokens.extend_from_slice(delimiters);
    let recipient = syntax.tools.as_ref().is_some_and(|t| t.kind == super::contract::ToolParserKind::Atem);
    if recipient {
        reasoning = prefix.is_some_and(|from| starts(from, " to=self<|message|>"));
    }
    let content_headers = syntax.tools.as_ref().is_some_and(|t| t.kind == super::contract::ToolParserKind::TmlJson);
    let start = if content_headers {
        // The last framing token generated as a control token decides whether the
        // prompt ends between frames, inside a header, or inside a frame body.
        crate::output::tml::prompt_start(&rendered.token_ids, &control_tokens)
    } else if recipient && !open_assistant {
        crate::output::tagged::OutputStart::RecipientFrame
    } else if recipient && prefix.is_some_and(|from| find_last("<|message|>", from).is_none()) {
        crate::output::tagged::OutputStart::RecipientHeader
    } else if recipient && prefix.is_some_and(|from| {
        starts(from, " to=") && ![" to=self<|message|>", " to=user<|message|>", " to=commentary<|message|>"].iter().any(|m| starts(from, m))
    }) {
        crate::output::tagged::OutputStart::ToolBody
    } else if !tools.is_empty()
        && syntax.tools.as_ref().is_some_and(|tool| {
            tool.kind == super::contract::ToolParserKind::Dsml
                && prefix.is_some_and(|from| {
                    let open = if tool.tag_separator == " " {
                        "<｜DSML｜ calls>"
                    } else {
                        "<｜DSML｜tool_calls>"
                    };
                    let body_end = from + text[from..].trim_end().len();
                    text[from..body_end].ends_with(open)
                        && !within_ordinary(ordinary, body_end - open.len(), body_end)
                })
        }) {
        crate::output::tagged::OutputStart::ToolBody
    } else if reasoning {
        crate::output::tagged::OutputStart::Reasoning
    } else {
        crate::output::tagged::OutputStart::Content
    };
    Ok(crate::output::OutputConfig {
        syntax: syntax.clone(),
        control_tokens,
        content: crate::output::tagged::OutputConfig {
            structured,
            start,
            tools,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn image_frontend() -> Frontend {
        use crate::frontend::{Asset, FrontendAssets};
        use sha2::{Digest, Sha256};
        static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!("flare-image-history-{}-{}", std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id)).collect();
        let model = tokenizers::models::bpe::BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer.add_special_tokens([
            "<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>",
            "<｜deepseek_image｜>", "<|media_pad|>", "<|media_begin|>", "<|media_content|>",
            "<|media_end|>", "<im_patch>", "<patch_start>", "<patch_end>", "<patch_newline>",
            "<im_start>", "<im_end>", "<image>", "<img>", "</img>",
            "<|image|>", "<|image>", "<image|>",
            "<|start|>", "<|message|>", "<|eom|>", "<|eot|>",
        ].map(|text| tokenizers::AddedToken::from(text, true))).unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name); std::fs::write(&path, bytes).unwrap();
            Asset { range: None, path, sha256: format!("{:x}", Sha256::digest(bytes)) }
        };
        let frontend = Frontend::load(FrontendAssets {
            tokenizer: asset("tokenizer.json", tokenizer.to_string(false).unwrap().as_bytes()),
            tokens: Default::default(), chat_template: Some(asset("chat_template.jinja", b"{% mark %}{{ messages[0].content }}")),
        }, Map::new()).unwrap();
        std::fs::remove_dir_all(root).unwrap();
        frontend
    }

    #[test]
    fn every_image_layout_describes_history_larger_than_the_feature_window() {
        use crate::frontend::images::{DeepseekRowMajorImageSettings, ImageSettings,
            MimoImageSettings, QwenImageSettings};
        use crate::model::contract::{ImageSpan, ImageTokenLayout};
        let frontend = image_frontend();
        let token = |text: &str| frontend.encode(text, false).unwrap()[0];
        let profiles = [
            (ImageLayoutKind::Qwen, ImageSettings::Qwen(QwenImageSettings {
                min_pixels: 4096, max_pixels: 65536, position_side: 48,
                image_token_id: token("<|image_pad|>"), video_token_id: token("<|video_pad|>"),
            }), "<|image_pad|>", 4),
            (ImageLayoutKind::Mimo, ImageSettings::Mimo(MimoImageSettings {
                min_pixels: 4096, max_pixels: 65536, image_mean: [0.5; 3], image_std: [0.5; 3],
            }), "<|image_pad|>", 4),
            (ImageLayoutKind::Deepseek, ImageSettings::Deepseek4 {}, "<｜deepseek_image｜>", 9),
            (ImageLayoutKind::DeepseekRowMajor, ImageSettings::DeepseekRowMajor(
                DeepseekRowMajorImageSettings { min_pixels: 46656, max_tokens: 1024,
                    max_width_height_ratio: None }), "<｜deepseek_image｜>", 9),
            (ImageLayoutKind::Moonvit, ImageSettings::Moonvit {}, "<|media_pad|>", 4),
            (ImageLayoutKind::Step, ImageSettings::Step {}, "<im_patch>", 16),
            (ImageLayoutKind::Radio, ImageSettings::Radio {}, "<image>", 4),
            (ImageLayoutKind::ClassToken, ImageSettings::PaddedGrid {}, "<image>", 4),
        ];
        for (layout, settings, placeholder, merge) in profiles {
            let initial = ImageProcessor::load(settings.clone(), Default::default()).unwrap();
            let geometry = initial.geometry(64, 64).unwrap();
            let mut config = super::super::tests::config();
            config.limits.max_sequence_tokens = 8192;
            config.limits.prefill_chunk_size = 4096;
            config.contract.vocabulary = 1000;
            config.contract.input_vocabulary = 1005;
            config.contract.vision = crate::model::VisionCapabilities {
                feature_slots: 4, features_per_request: geometry.tokens,
                max_images: 1, patches_per_feature: merge, patch_capacities: vec![geometry.patches],
                patch_features: 0,
            };
            let syntax = &mut config.contract.frontend;
            syntax.image_layout = Some(layout);
            syntax.position_dimensions = if layout == ImageLayoutKind::Qwen { 3 } else { 0 };
            syntax.rejected_tokens.clear();
            syntax.image_tokens = Some(ImageTokenLayout {
                feature_token: match layout { ImageLayoutKind::Deepseek => 1002,
                    ImageLayoutKind::DeepseekRowMajor => 1001, _ => token(placeholder) },
                span: match layout {
                    ImageLayoutKind::Deepseek => Some(ImageSpan { start_token: 1000, end_token: 1004,
                        max_tokens: 4096, interior_tokens: vec![1003], unscoped_tokens: vec![1001] }),
                    ImageLayoutKind::DeepseekRowMajor => Some(ImageSpan { start_token: 1000, end_token: 1003,
                        max_tokens: 4096, interior_tokens: vec![1002], unscoped_tokens: vec![] }),
                    _ => None,
                },
            });
            let limits = crate::frontend::images::ImageLimits {
                max_images: config.limits.max_sequence_tokens,
                max_total_patches: config.limits.max_sequence_tokens * merge,
                max_patches_per_image: geometry.patches, patches_per_feature: merge,
                ..Default::default()
            };
            let processor = ImageProcessor::load(settings, limits).unwrap();
            let text = format!("a{placeholder}b{placeholder}c{placeholder}d");
            let rendered = RenderedPrompt {
                audio_sources: vec![], message_boundaries: Vec::new(), token_ids: frontend.encode(&text, false).unwrap(),
                text, image_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![] };
            let images = (0..3).map(|i| RgbImage::new(64, 64, vec![i; 64 * 64 * 3]).unwrap()).collect();
            let prepared = prepare_input(&config, &frontend, Some(&processor), &rendered, images).unwrap();
            assert_eq!(prepared.conditioned_inputs.len(), 3, "{layout:?}");
            for (index, input) in prepared.conditioned_inputs.iter().enumerate() {
                assert_eq!(input.feature_range, index * geometry.tokens..(index + 1) * geometry.tokens);
                assert_eq!(input.geometry, geometry);
            }
            assert_eq!(prepared.data.vision_token_indices.iter().copied().max(), Some((3 * geometry.tokens - 1) as i32));
            assert_eq!(processor.preparation_counts().prepared_images, 0);
            assert!(prepared.tokens.len() < config.limits.max_sequence_tokens);
            let mut malformed = prepared.data.clone();
            let first = malformed.vision_token_indices.iter_mut().find(|index| **index >= 0).unwrap();
            *first = geometry.tokens as i32;
            assert!(validate_conditioned_inputs(&config, &prepared.tokens, &malformed,
                &prepared.conditioned_inputs).is_err());
            let mut oversized = config.clone();
            oversized.contract.vision.features_per_request -= 1;
            assert!(validate_conditioned_inputs(&oversized, &prepared.tokens, &prepared.data,
                &prepared.conditioned_inputs).is_err());
        }
    }

    #[test]
    fn xtml_continuation_distinguishes_literal_channel_markers() {
        use crate::frontend::{Asset, FrontendAssets};
        use crate::model::contract::{ReasoningParserKind, ToolParserKind};
        use sha2::{Digest, Sha256};

        let root = std::env::temp_dir().join(format!("flare-xtml-prefix-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer
            .add_special_tokens(
                ["<|open|>", "<|close|>", "<|sep|>"]
                    .map(|text| tokenizers::AddedToken::from(text, true)),
            )
            .unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset(
                    "tokenizer.json",
                    tokenizer.to_string(false).unwrap().as_bytes(),
                ),
                tokens: Default::default(),
                chat_template: Some(asset("chat_template.jinja", b"{% mark %}{{ messages[0].content }}")),
            },
            Map::new(),
        )
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        let mut config = super::super::tests::config();
        let mut syntax = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/qwen38.json"
        ))
        .unwrap()
        .frontend;
        syntax.assistant_marker = "<|open|>message role=\"assistant\"<|sep|>".into();
        syntax.message_end_markers = vec!["<|close|>message<|sep|>".into()];
        syntax.tools.as_mut().unwrap().kind = ToolParserKind::Xtml;
        let reason = syntax.reasoning.as_mut().unwrap();
        reason.kind = ReasoningParserKind::XtmlThink;
        reason.open = "<|open|>think<|sep|>".into();
        reason.close = "<|close|>think<|sep|>".into();
        config.contract.frontend = syntax;
        for (protocol, literal, expected) in [
            (
                "<|open|>think<|sep|>",
                "literal <|close|>think<|sep|>",
                true,
            ),
            (
                "<|open|>think<|sep|>",
                "literal <|close|>message<|sep|>",
                true,
            ),
            (
                "<|open|>think<|sep|><|close|>think<|sep|><|open|>response<|sep|>",
                "literal <|open|>think<|sep|>",
                false,
            ),
        ] {
            let prefix = config.contract.frontend.assistant_marker.clone() + protocol;
            let mut token_ids = frontend.encode(&prefix, false).unwrap();
            token_ids.extend(literal.bytes().map(u32::from));
            let rendered = RenderedPrompt {
                audio_sources: vec![], message_boundaries: Vec::new(),
                image_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![],
                text: prefix + literal,
                token_ids,
            };
            let output = prepare_output(
                &config,
                &frontend,
                &rendered,
                &[json!({"role":"assistant", "content":literal})],
                json!({"continue_final_message":true}).as_object().unwrap(),
                false,
                &[],
            )
            .unwrap();
            assert_eq!(
                output.content.start == crate::output::tagged::OutputStart::Reasoning,
                expected,
                "{literal}"
            );
        }
    }

    /// ASCII byte tokens 0..128, then `added` as non-special tokens from 128.
    fn ascii_frontend(added: &[&str]) -> Frontend {
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer
            .add_tokens(
                added
                    .iter()
                    .map(|text| tokenizers::AddedToken::from(*text, false))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        tokenizer_frontend(&tokenizer)
    }

    fn tokenizer_frontend(tokenizer: &tokenizers::Tokenizer) -> Frontend {
        use crate::frontend::{Asset, FrontendAssets};
        use sha2::{Digest, Sha256};
        static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-ascii-frontend-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset(
                    "tokenizer.json",
                    tokenizer.to_string(false).unwrap().as_bytes(),
                ),
                tokens: Default::default(),
                chat_template: Some(asset(
                    "chat_template.jinja",
                    b"{% mark %}{{ messages[0].content }}",
                )),
            },
            Map::new(),
        )
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        frontend
    }

    #[test]
    fn declared_markers_are_controls_that_request_text_cannot_spell() {
        use super::super::contract::{ImageSpan, ImageTokenLayout};
        // The tokenizer marks none of these special and the template names none of them.
        let declared = [
            "<think>", "</think>", "<tool_call>", "</tool_call>", "<feature>", "<begin>", "<end>",
            "<row>",
        ];
        let added = [&declared[..], &["/nothink"]].concat();
        let frontend = ascii_frontend(&added);
        let id = |text: &str| frontend.encode(text, false).unwrap()[0];
        let mut syntax = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/qwen38.json"
        ))
        .unwrap()
        .frontend;
        syntax.image_tokens = Some(ImageTokenLayout {
            feature_token: id("<feature>"),
            span: Some(ImageSpan {
                start_token: id("<begin>"),
                end_token: id("<end>"),
                max_tokens: 4,
                interior_tokens: vec![id("<row>")],
                unscoped_tokens: vec![],
            }),
        });
        let content = added.join(" ");
        let render = |frontend: &Frontend| {
            frontend
                .render_chat(&[json!({"role": "user", "content": content})], &Map::new())
                .unwrap()
                .token_ids
        };
        let count = |ids: &[u32], text: &str| ids.iter().filter(|token| **token == id(text)).count();
        let lexical = render(&frontend);
        assert!(declared.iter().all(|text| count(&lexical, text) == 1), "{lexical:?}");
        let tokens = declared_control_tokens(&frontend, &syntax).unwrap();
        assert!(declared.iter().all(|text| tokens.contains(&id(text))), "{tokens:?}");
        assert!(!tokens.contains(&id("/nothink")));
        let ids = render(&ascii_frontend(&added).with_controls(tokens));
        for text in declared {
            assert_eq!(count(&ids, text), 0, "{text}");
        }
        assert_eq!(count(&ids, "/nothink"), 1);
    }

    #[test]
    fn single_token_reasoning_delimiters_gate_generated_output() {
        use crate::output::{Event, Input, OutputPipeline, Termination};
        let mut config = super::super::tests::config();
        config.contract.frontend = serde_json::from_str::<crate::model::PreparedContract>(
            include_str!("../../tests/support/contracts/qwen38.json"),
        )
        .unwrap()
        .frontend;
        let rendered = RenderedPrompt {
            audio_sources: vec![],
            message_boundaries: Vec::new(),
            image_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
            text: format!("{}<think>\n", config.contract.frontend.assistant_marker),
            token_ids: vec![],
        };
        let options = json!({"add_generation_prompt":true});
        let prepare = |frontend: &Frontend| {
            prepare_output(
                &config,
                frontend,
                &rendered,
                &[],
                options.as_object().unwrap(),
                false,
                &reasoning_delimiter_tokens(frontend, &config.contract.frontend).unwrap(),
            )
            .unwrap()
        };
        assert!(prepare(&ascii_frontend(&[])).control_tokens.is_empty());
        let frontend = ascii_frontend(&["<think>", "</think>"]);
        let output = prepare(&frontend);
        assert_eq!(
            output.content.start,
            crate::output::tagged::OutputStart::Reasoning
        );
        assert_eq!(
            output.control_tokens,
            [(128, "<think>".to_owned()), (129, "</think>".to_owned())]
        );
        let unknown = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab([("[UNK]".to_owned(), 0)].into_iter().collect())
            .unk_token("[UNK]".into())
            .build()
            .unwrap();
        let unknown = tokenizer_frontend(&tokenizers::Tokenizer::new(unknown));
        assert_eq!(unknown.encode("</think>", false).unwrap(), [0]);
        assert!(prepare(&unknown).control_tokens.is_empty());
        let mut dsml = config.contract.frontend.clone();
        dsml.tools = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/deepseek41.json"
        ))
        .unwrap()
        .frontend
        .tools;
        assert_eq!(reasoning_delimiter_tokens(&frontend, &dsml).unwrap(),
            [(128, "<think>".to_owned()), (129, "</think>".to_owned())]);
        let spelled = |text: &str| text.bytes().map(u32::from).collect::<Vec<_>>();
        let tokens = [
            spelled("Quote </think> here.\n"),
            vec![129],
            spelled("\n\nWrite <think> too."),
        ]
        .concat();
        let mut parser = OutputPipeline::new(output);
        let mut events = Vec::new();
        for token in tokens {
            events.extend(parser.push(Input::Token(token)).unwrap());
            events.extend(
                parser
                    .push(Input::Text(&frontend.decode(&[token], false).unwrap()))
                    .unwrap(),
            );
        }
        events.extend(parser.finish(Termination::Eos).unwrap());
        let text = |reasoning: bool| -> String {
            events
                .iter()
                .filter_map(|event| match event {
                    Event::Reasoning(text) if reasoning => Some(text.as_str()),
                    Event::Content(text) if !reasoning => Some(text.as_str()),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(text(true), "Quote </think> here.");
        assert_eq!(text(false), "Write <think> too.");
    }

    #[test]
    fn initial_reasoning_uses_only_an_open_assistant_prefix() {
        let mut config = super::super::tests::config();
        let prepared: crate::model::PreparedContract =
            serde_json::from_str(include_str!("../../tests/support/contracts/qwen38.json"))
                .unwrap();
        config.contract.frontend = prepared.frontend;
        let frontend = crate::server::output::tests::frontend(&["x"]);
        let fixture: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/frontend/qwen38.json"
        )))
        .unwrap();
        for (name, reasoning) in [
            ("generation_prompt", true),
            ("thinking_disabled", false),
            ("assistant_continuation", false),
            ("reasoning_continuation", true),
            ("continuation_trailing_spaces", false),
            ("continuation_text_blocks", false),
        ] {
            let case = fixture["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|case| case["name"] == name)
                .unwrap();
            let rendered = RenderedPrompt {
                audio_sources: vec![], message_boundaries: Vec::new(),
                image_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![],
                text: case["rendered"].as_str().unwrap().into(),
                token_ids: vec![],
            };
            let output = prepare_output(
                &config,
                &frontend,
                &rendered,
                case["messages"].as_array().unwrap(),
                case["options"].as_object().unwrap(),
                false,
                &[],
            )
            .unwrap();
            assert_eq!(
                output.content.start == crate::output::tagged::OutputStart::Reasoning,
                reasoning,
                "{name}"
            );
        }
        for role in ["user", "tool"] {
            let messages = vec![json!({"role":role,"content":"literal <think>"})];
            for (options, suffix, expected) in [
                (json!({}), "", false),
                (
                    json!({"add_generation_prompt":true}),
                    "<|im_start|>assistant\n",
                    false,
                ),
                (
                    json!({"add_generation_prompt":true}),
                    "<|im_start|>assistant\n<think>\n",
                    true,
                ),
            ] {
                let rendered = RenderedPrompt {
                    audio_sources: vec![], message_boundaries: Vec::new(),
                    image_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![],
                    text: format!("<|im_start|>{role}\nliteral <think><|im_end|>\n{suffix}"),
                    token_ids: vec![],
                };
                assert_eq!(
                    prepare_output(
                        &config,
                        &frontend,
                        &rendered,
                        &messages,
                        options.as_object().unwrap(),
                        false,
                        &[],
                    )
                    .unwrap()
                    .content
                    .start
                        == crate::output::tagged::OutputStart::Reasoning,
                    expected
                );
            }
        }
        let messages = vec![json!({"role":"user","content":"<think>"})];
        let rendered = RenderedPrompt {
            audio_sources: vec![], message_boundaries: Vec::new(),
            image_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![],
            text: "<|im_start|>user\n<think>".into(),
            token_ids: vec![],
        };
        assert!(
            prepare_output(
                &config,
                &frontend,
                &rendered,
                &messages,
                json!({"continue_final_message":true}).as_object().unwrap(),
                false,
                &[],
            )
            .unwrap()
            .content
            .start
                != crate::output::tagged::OutputStart::Reasoning
        );
    }

    #[test]
    fn output_start_follows_the_open_dsml_assistant_suffix() {
        use crate::output::tagged::OutputStart;
        let frontend = crate::server::output::tests::frontend(&["x"]);
        let mut config = super::super::tests::config();
        let prepared: crate::model::PreparedContract = serde_json::from_str(include_str!(
            "../../tests/support/contracts/deepseek41.json"
        ))
        .unwrap();
        config.contract.frontend = prepared.frontend;
        let tools = json!([{"type":"function","function":{"name":"lookup"}}]);
        for separator in ["", " "] {
            config
                .contract
                .frontend
                .tools
                .as_mut()
                .unwrap()
                .tag_separator = separator.into();
            let open = if separator.is_empty() {
                "<｜DSML｜tool_calls>"
            } else {
                "<｜DSML｜ calls>"
            };
            for (suffix, expected) in [
                (format!("</think>\n\n{open}\n"), OutputStart::ToolBody),
                ("<think>".into(), OutputStart::Reasoning),
                ("</think>".into(), OutputStart::Content),
            ] {
                let rendered = RenderedPrompt {
                    audio_sources: vec![], message_boundaries: Vec::new(),
                    image_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![],
                    text: format!("<｜User｜>Hello<｜Assistant｜>{suffix}"),
                    token_ids: vec![],
                };
                let options = json!({"add_generation_prompt":true,"tools":tools});
                let output = prepare_output(
                    &config,
                    &frontend,
                    &rendered,
                    &[json!({"role":"user","content":"Hello"})],
                    options.as_object().unwrap(),
                    true,
                    &[],
                )
                .unwrap();
                assert_eq!(output.content.start, expected, "{suffix}");
                let envelope = crate::output::OutputPipeline::grammar_envelope(&output).unwrap();
                assert_eq!(envelope.tool_body_start, expected == OutputStart::ToolBody);
            }
        }
    }

    #[test]
    fn reasoning_resumes_after_an_embedded_tool_response() {
        use crate::model::contract::{ReasoningParser, ReasoningParserKind, ToolParserKind};
        use crate::output::tagged::OutputStart;
        let frontend = crate::server::output::tests::frontend(&["x"]);
        let mut config = super::super::tests::config();
        let mut syntax = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/qwen38.json"
        ))
        .unwrap()
        .frontend;
        syntax.assistant_marker = "<|turn>model\n".into();
        syntax.message_end_markers = vec!["<turn|>".into(), "<|tool_response>".into()];
        syntax.tools.as_mut().unwrap().kind = ToolParserKind::GemmaCall;
        syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ChannelThought,
            open: "<|channel>thought".into(),
            close: "<channel|>".into(),
            wrapping_newlines: 1,
            terminal_markers: vec![],
        });
        config.contract.frontend = syntax;
        let call = "<|turn>user\nHi<turn|>\n<|turn>model\n<|tool_call>call:f{}<tool_call|>\
                    <|tool_response>response:f{value:<|\"|>ok<|\"|>}<tool_response|>";
        for (text, expected) in [
            (format!("{call}<|channel>thought\n"), OutputStart::Reasoning),
            (call.into(), OutputStart::Content),
            (
                "<|turn>user\n<|channel>thought<turn|>\n<|turn>model\n".into(),
                OutputStart::Content,
            ),
            (
                "<|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>".into(),
                OutputStart::Content,
            ),
        ] {
            let rendered = RenderedPrompt {
                audio_sources: vec![],
                message_boundaries: Vec::new(),
                image_sources: vec![],
                image_checkpoint_hints: vec![],
                ordinary: vec![],
                text: text.clone(),
                token_ids: vec![],
            };
            let output = prepare_output(
                &config,
                &frontend,
                &rendered,
                &[json!({"role":"user","content":"Hi"})],
                json!({"add_generation_prompt":true}).as_object().unwrap(),
                false,
                &[],
            )
            .unwrap();
            assert_eq!(output.content.start, expected, "{text}");
        }
    }

    #[test]
    fn request_text_that_spells_a_marker_does_not_set_the_output_start() {
        use crate::model::contract::{ReasoningParserKind, ToolParserKind};
        use crate::output::tagged::OutputStart::{Content, Reasoning, RecipientHeader, ToolBody};
        let frontend = image_frontend();
        let contract = |json: &str| {
            serde_json::from_str::<crate::model::PreparedContract>(json).unwrap().frontend
        };
        let qwen = contract(include_str!("../../tests/support/contracts/qwen38.json"));
        let mut deepseek = contract(include_str!("../../tests/support/contracts/deepseek41.json"));
        deepseek.tools.as_mut().unwrap().tag_separator.clear();
        let mut atem = qwen.clone();
        atem.assistant_marker = "<|start|>assistant".into();
        atem.reasoning.as_mut().unwrap().kind = ReasoningParserKind::RecipientHeaders;
        atem.tools.as_mut().unwrap().kind = ToolParserKind::Atem;
        let tools = json!([{"type":"function","function":{"name":"lookup"}}]);
        // `text` ends with a marker; `spelled` is its last occurrence, which the request may have
        // written instead of the template.
        for (frontend_syntax, text, spelled, templated, requested) in [
            (qwen.clone(), "<|im_start|>assistant\n<think>\n", "<think>", Reasoning, Content),
            (qwen.clone(), "<|im_start|>assistant\n<think>\n<|im_end|>", "<|im_end|>", Content, Reasoning),
            (
                qwen.clone(),
                "<|im_start|>assistant\n<think>\n<|im_start|>assistant\n",
                "<|im_start|>assistant\n",
                Content,
                Reasoning,
            ),
            (atem, "<|start|>assistant to=self<|message|>", " to=self<|message|>", Reasoning, RecipientHeader),
            (
                deepseek,
                "<｜User｜>Hello<｜Assistant｜></think>\n\n<｜DSML｜tool_calls>\n",
                "<｜DSML｜tool_calls>",
                ToolBody,
                Content,
            ),
        ] {
            let mut config = super::super::tests::config();
            config.contract.frontend = frontend_syntax;
            let at = text.rfind(spelled).unwrap();
            for (ordinary, expected) in [(vec![], templated), (vec![at..at + spelled.len()], requested)] {
                let rendered = RenderedPrompt {
                    audio_sources: vec![],
                    message_boundaries: Vec::new(),
                    image_sources: vec![],
                    image_checkpoint_hints: vec![],
                    ordinary,
                    text: text.into(),
                    token_ids: vec![],
                };
                let options = json!({"add_generation_prompt":true,"tools":tools});
                let output = prepare_output(
                    &config,
                    &frontend,
                    &rendered,
                    &[json!({"role":"user","content":"Hi"})],
                    options.as_object().unwrap(),
                    false,
                    &[],
                )
                .unwrap();
                assert_eq!(output.content.start, expected, "{text:?} {:?}", rendered.ordinary);
            }
        }
    }

    /// A marker is skipped only when request text spelled all of it. Templates build markers from
    /// request fields (`'<|im_start|>' + message.role`, ` to=` + `message.recipient`); the start
    /// is then the one the same text has when no request ranges are recorded.
    #[test]
    fn markers_built_from_request_fields_give_the_start_of_a_prompt_without_ranges() {
        use crate::model::contract::{ReasoningParserKind, ToolParserKind};
        use crate::output::tagged::OutputStart::{self, Content, Reasoning, ToolBody};
        let frontend = image_frontend();
        let qwen = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/qwen38.json"
        ))
        .unwrap()
        .frontend;
        let mut atem = qwen.clone();
        atem.assistant_marker = "<|start|>assistant".into();
        atem.reasoning.as_mut().unwrap().kind = ReasoningParserKind::RecipientHeaders;
        atem.tools.as_mut().unwrap().kind = ToolParserKind::Atem;
        let user = json!({"role":"user","content":"Hi"});
        let reply = json!({"role":"assistant","content":"plan"});
        let tools = json!([{"type":"function","function":{"name":"lookup"}}]);
        let start = |syntax: &crate::model::contract::FrontendContract, text: &str, ordinary: Vec<std::ops::Range<usize>>, messages: &[Value], options: Value| {
            let mut config = super::super::tests::config();
            config.contract.frontend = syntax.clone();
            let rendered = RenderedPrompt {
                audio_sources: vec![],
                message_boundaries: Vec::new(),
                image_sources: vec![],
                image_checkpoint_hints: vec![],
                ordinary,
                text: text.into(),
                token_ids: vec![],
            };
            prepare_output(&config, &frontend, &rendered, messages, options.as_object().unwrap(), false, &[])
                .unwrap()
                .content
                .start
        };
        let span = |text: &str, part: &str| {
            let at = text.rfind(part).unwrap();
            at..at + part.len()
        };
        // ChatML: the role inside the header and the continued message are request text.
        let text = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\nplan";
        let ordinary = vec![span(text, "Hi"), span(text, "assistant"), span(text, "plan")];
        let continued = json!({"continue_final_message": true});
        for ranges in [vec![], ordinary] {
            let actual = start(&qwen, text, ranges.clone(), &[user.clone(), reply.clone()], continued.clone());
            assert_eq!(actual, Reasoning, "{ranges:?}");
        }
        // Atem: the recipient inside ` to=<recipient><|message|>` is request text.
        for (recipient, expected) in
            [("self", Reasoning), ("user", Content), ("commentary", Content), ("lookup", ToolBody)]
        {
            let text = format!("<|start|>assistant to={recipient}<|message|>");
            let options = json!({"add_generation_prompt": true, "tools": tools});
            for ranges in [vec![], vec![span(&text, recipient)]] {
                let actual = start(&atem, &text, ranges.clone(), &[user.clone()], options.clone());
                assert_eq!(actual, expected, "{text:?} {ranges:?}");
            }
        }
        // A marker inside one longer request range is skipped; one that template bytes complete is not.
        let text = "<|im_start|>assistant\n<think>\nsay: <|im_start|>assistant\n";
        let options = json!({"add_generation_prompt": true});
        let cases: [(Vec<std::ops::Range<usize>>, OutputStart); 3] = [
            (vec![], Content),
            (vec![span(text, "say: <|im_start|>assistant\n")], Reasoning),
            (vec![span(text, "say: <|im_start|>assist")], Content),
        ];
        for (ranges, expected) in cases {
            let actual = start(&qwen, text, ranges.clone(), &[user.clone()], options.clone());
            assert_eq!(actual, expected, "{ranges:?}");
        }
    }

    #[test]
    fn bracketed_layout_emits_atomic_spans_only_when_contract_declares_them() {
        use crate::frontend::images::{
            AreaBudgetImageSettings, ImageLimits, ImageSettings, PatchMergeImageSettings,
        };
        use crate::model::contract::{ImageSpan, ImageTokenLayout};
        let frontend = image_frontend();
        let token = |text: &str| frontend.encode(text, false).unwrap()[0];
        let image_token = token("<|image|>");
        let start_token = token("<|image>");
        let end_token = token("<image|>");
        let area_budget_proc = ImageProcessor::load(
            ImageSettings::AreaBudget(AreaBudgetImageSettings {
                patch_size: 16,
                pooling_kernel_size: 3,
                max_soft_tokens: 280,
            }),
            ImageLimits {
                max_patches_per_image: 2520,
                max_total_patches: 5040,
                patches_per_feature: 9,
                ..ImageLimits::default()
            },
        )
        .unwrap();
        let image = RgbImage::new(91, 37, vec![128; 91 * 37 * 3]).unwrap();
        // 91x37 under max_soft_tokens=280 resizes to 260 soft tokens (262-token envelope).
        let text = "Compare <|image|> and <|image|>".to_string();
        let rendered = RenderedPrompt {
            audio_sources: vec![],
            token_ids: frontend.encode(&text, false).unwrap(),
            message_boundaries: vec![],
            text,
            image_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
        };
        let mut config = super::super::tests::config();
        config.limits.max_sequence_tokens = 4096;
        config.limits.prefill_chunk_size = 512;
        config.contract.vocabulary = 1000;
        config.contract.input_vocabulary = 1000;
        config.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 4,
            features_per_request: 560,
            max_images: 2,
            patches_per_feature: 9,
            patch_capacities: vec![2520, 5040],
            patch_features: 768,
        };
        config.contract.frontend.image_layout = Some(ImageLayoutKind::Bracketed);
        config.contract.frontend.position_dimensions = 0;
        config.contract.frontend.rejected_tokens.clear();
        config.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: image_token,
            span: Some(ImageSpan {
                start_token,
                end_token,
                max_tokens: 282,
                interior_tokens: vec![],
                unscoped_tokens: vec![],
            }),
        });

        let prepared = prepare_input(
            &config,
            &frontend,
            Some(&area_budget_proc),
            &rendered,
            vec![image.clone(), image.clone()],
        )
        .unwrap();
        assert_eq!(prepared.data.spans.len(), 2);
        for ((span, input), event) in prepared
            .data
            .spans
            .iter()
            .zip(&prepared.conditioned_inputs)
            .zip(&prepared.conditioning)
        {
            assert_eq!(span, &input.token_span);
            assert_eq!(event.position, span.start as u64);
            assert_eq!(span.len(), 262);
            assert_eq!(prepared.tokens[span.start], start_token);
            assert_eq!(prepared.tokens[span.end - 1], end_token);
            assert!(
                prepared.tokens[span.start + 1..span.end - 1]
                    .iter()
                    .all(|id| *id == image_token)
            );
        }

        // Empty images still reject prompts containing the feature placeholder token.
        assert!(
            prepare_input(&config, &frontend, Some(&area_budget_proc), &rendered, vec![])
                .is_err()
        );

        // A valid 64-aligned chunk size smaller than the 262-token span is rejected.
        let mut small_chunk = config.clone();
        small_chunk.limits.prefill_chunk_size = 256;
        assert!(
            prepare_input(
                &small_chunk,
                &frontend,
                Some(&area_budget_proc),
                &rendered,
                vec![image.clone(), image.clone()],
            )
            .is_err()
        );

        // Span-less Bracketed rejects a processor with no envelope tokens (e.g. AreaBudget).
        let mut missing_env = config.clone();
        missing_env.contract.frontend.image_tokens.as_mut().unwrap().span = None;
        assert!(
            prepare_input(
                &missing_env,
                &frontend,
                Some(&area_budget_proc),
                &rendered,
                vec![image.clone(), image.clone()],
            )
            .is_err()
        );

        // Without declared atomic spans, PatchMerge resolves its envelope tokens and leaves data.spans empty.
        let mut pm_config = super::super::tests::config();
        pm_config.limits.max_sequence_tokens = 4096;
        pm_config.limits.prefill_chunk_size = 640;
        pm_config.contract.vocabulary = 1000;
        pm_config.contract.input_vocabulary = 1000;
        pm_config.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 4,
            features_per_request: 1152,
            max_images: 2,
            patches_per_feature: 4,
            patch_capacities: vec![2304, 4608],
            patch_features: 0,
        };
        pm_config.contract.frontend.image_layout = Some(ImageLayoutKind::Bracketed);
        pm_config.contract.frontend.position_dimensions = 0;
        pm_config.contract.frontend.rejected_tokens.clear();
        pm_config.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: image_token,
            span: None,
        });
        let pm_proc = ImageProcessor::load(
            ImageSettings::PatchMerge(PatchMergeImageSettings {
                patch_size: 14,
                min_pixels: 3136,
                max_pixels: 451_584,
                image_mean: [0.5, 0.5, 0.5],
                image_std: [0.5, 0.5, 0.5],
                image_token: "<|image|>".into(),
                start_token: "<|image>".into(),
                end_token: "<image|>".into(),
            }),
            ImageLimits {
                max_patches_per_image: 2304,
                max_total_patches: 4608,
                patches_per_feature: 4,
                ..ImageLimits::default()
            },
        )
        .unwrap();
        let pm_image = RgbImage::new(56, 56, vec![128; 56 * 56 * 3]).unwrap();
        let prepared = prepare_input(
            &pm_config,
            &frontend,
            Some(&pm_proc),
            &rendered,
            vec![pm_image.clone(), pm_image],
        )
        .unwrap();
        assert!(prepared.data.spans.is_empty());
        for (event, input) in prepared.conditioning.iter().zip(&prepared.conditioned_inputs) {
            assert_eq!(event.position, (input.token_span.start + 1) as u64);
        }
    }

    #[test]
    fn simultaneous_vision_and_audio_prompt_expansion_preserves_disjoint_indices_and_spans() {
        use crate::frontend::{
            audio::{AudioGeometry, ProcessedAudioClip},
            images::{AreaBudgetImageSettings, ImageInput, ImageLimits, ImageSettings, ImageSource, RgbImage},
        };
        use crate::model::{
            AudioCapabilities, VisionCapabilities,
            contract::{AudioPreparationKind, AudioTokenLayout, ImagePreparationKind, ImageSpan, ImageTokenLayout},
        };

        let frontend = image_frontend();
        let tok_id = |s: &str| frontend.encode(s, false).unwrap()[0];
        let mut config = super::super::tests::config();
        config.limits.max_sequence_tokens = 8192;
        config.limits.prefill_chunk_size = 4096;
        config.contract.vocabulary = 1000;
        config.contract.input_vocabulary = 1000;
        config.contract.vision = VisionCapabilities {
            feature_slots: 2,
            features_per_request: 280,
            max_images: 2,
            patches_per_feature: 4,
            patch_capacities: vec![64, 280],
            patch_features: 768,
        };
        config.contract.audio = AudioCapabilities {
            feature_slots: 2,
            features_per_request: 750,
            max_clips: 2,
            frames_per_feature: 4,
            frame_capacities: vec![256, 3000],
            mel_bins: 128,
        };
        config.contract.frontend.image_preparation = Some(ImagePreparationKind::AreaBudget);
        config.contract.frontend.image_layout = Some(ImageLayoutKind::Bracketed);
        config.contract.frontend.position_dimensions = 0;
        config.contract.frontend.rejected_tokens.clear();
        let boi = tok_id("<|image>");
        let img_tok = tok_id("<|image|>");
        let eoi = tok_id("<image|>");
        let boa = tok_id("<|media_begin|>");
        let aud_tok = tok_id("<|media_content|>");
        let eoa = tok_id("<|media_end|>");
        config.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: img_tok,
            span: Some(ImageSpan {
                start_token: boi,
                end_token: eoi,
                max_tokens: 282,
                interior_tokens: vec![],
                unscoped_tokens: vec![],
            }),
        });
        config.contract.frontend.audio_preparation = Some(AudioPreparationKind::Gemma4);
        config.contract.frontend.audio_tokens = Some(AudioTokenLayout {
            feature_token: aud_tok,
            start_token: Some(boa),
            end_token: Some(eoa),
        });

        let img_proc = ImageProcessor::load(
            ImageSettings::AreaBudget(AreaBudgetImageSettings {
                patch_size: 16,
                pooling_kernel_size: 2,
                max_soft_tokens: 70,
            }),
            ImageLimits {
                max_patches_per_image: 280,
                max_total_patches: 280,
                patches_per_feature: 4,
                ..ImageLimits::default()
            },
        )
        .unwrap();
        let rgb = std::sync::Arc::new(RgbImage::new(32, 32, vec![100; 32 * 32 * 3]).unwrap());
        let img_input = ImageInput {
            description: img_proc.describe_image(&rgb).unwrap(),
            source: ImageSource::Decoded(rgb.clone()),
        };
        let audio_clip = ProcessedAudioClip {
            geometry: AudioGeometry {
                frames: 12,
                tokens: 3,
            },
            mel_features: std::sync::Arc::from(vec![0.25; 12 * 128]),
            identity: [42u8; 32],
        };

        // Audio placeholder BEFORE Image placeholder:
        // [0, aud_tok, img_tok, 1]
        let rendered = RenderedPrompt {
            audio_sources: vec![],
            image_sources: vec![],
            image_checkpoint_hints: vec![],
            text: "a <|media_content|> <|image|> b".into(),
            token_ids: vec![0, aud_tok, img_tok, 1],
            message_boundaries: vec![],
            ordinary: vec![],
        };
        let img_tokens = img_input.description.geometry.tokens;
        assert!(img_tokens > 0);
        let prepared = prepare_multimodal_inputs(
            &config,
            &frontend,
            Some(&img_proc),
            &rendered,
            vec![img_input],
            vec![audio_clip],
        )
        .unwrap();

        // Audio expands aud_tok -> [boa, aud_tok x 3, eoa] at indices 1..6 (audio features 0..3).
        // Image expands img_tok -> [boi, img_tok x img_tokens, eoi] at indices 6..(8 + img_tokens).
        let mut expected_tokens = vec![0, boa, aud_tok, aud_tok, aud_tok, eoa, boi];
        expected_tokens.extend(std::iter::repeat_n(img_tok, img_tokens));
        expected_tokens.extend([eoi, 1]);
        assert_eq!(prepared.tokens, expected_tokens);

        let mut expected_audio = vec![-1, -1, 0, 1, 2, -1, -1];
        expected_audio.extend(std::iter::repeat_n(-1, img_tokens + 2));
        assert_eq!(prepared.data.audio_token_indices, expected_audio);

        let mut expected_vision = vec![-1; 7];
        expected_vision.extend(0..(img_tokens as i32));
        expected_vision.extend([-1, -1]);
        assert_eq!(prepared.data.vision_token_indices, expected_vision);

        // Zero overlap between vision and audio token indices!
        for (v, a) in prepared
            .data
            .vision_token_indices
            .iter()
            .zip(&prepared.data.audio_token_indices)
        {
            assert!(!(*v >= 0 && *a >= 0), "vision and audio indices collided!");
        }
        // Vision atomic span and conditioned_inputs token_span shifted cleanly to 6..(8 + img_tokens).
        let img_end = 8 + img_tokens;
        assert_eq!(prepared.data.spans, vec![6..img_end]);
        assert_eq!(prepared.conditioned_inputs[0].token_span, 6..img_end);
        assert_eq!(prepared.conditioned_audio_inputs[0].token_span, 1..6);
        assert_eq!(prepared.conditioned_audio_inputs[0].feature_range, 0..3);
        // Conditioning events sorted by position: audio at 1, image at 6.
        assert_eq!(prepared.conditioning.len(), 2);
        assert_eq!(prepared.conditioning[0].position, 1);
        assert_eq!(prepared.conditioning[1].position, 6);

        // Zero-token audio clip must be rejected cleanly without underflow even with no envelope tokens.
        let mut no_env_cfg = config.clone();
        no_env_cfg.contract.frontend.audio_tokens.as_mut().unwrap().start_token = None;
        no_env_cfg.contract.frontend.audio_tokens.as_mut().unwrap().end_token = None;
        let zero_clip = ProcessedAudioClip {
            geometry: AudioGeometry {
                frames: 0,
                tokens: 0,
            },
            mel_features: std::sync::Arc::from([]),
            identity: [0u8; 32],
        };
        let audio_only_rendered = RenderedPrompt {
            audio_sources: vec![],
            image_sources: vec![],
            image_checkpoint_hints: vec![],
            text: "a <|media_content|> b".into(),
            token_ids: vec![0, aud_tok, 1],
            message_boundaries: vec![],
            ordinary: vec![],
        };
        let err = prepare_multimodal_inputs(
            &no_env_cfg,
            &frontend,
            Some(&img_proc),
            &audio_only_rendered,
            vec![],
            vec![zero_clip],
        )
        .err()
        .expect("expected zero-token audio clip error");
        assert!(
            err.to_string().contains("zero feature tokens"),
            "unexpected error: {err}"
        );

        // Image placeholder BEFORE audio placeholder with 3D positions (Qwen layout):
        // exercises `map_to_original` shift across preceding image expansion and 3D position updates.
        let qwen_img_tok = tok_id("<|image_pad|>");
        let qwen_vid_tok = tok_id("<|video_pad|>");
        let qwen_proc = ImageProcessor::load(
            ImageSettings::Qwen(crate::frontend::images::QwenImageSettings {
                min_pixels: 4096,
                max_pixels: 65536,
                position_side: 48,
                image_token_id: qwen_img_tok,
                video_token_id: qwen_vid_tok,
            }),
            ImageLimits {
                max_patches_per_image: 280,
                max_total_patches: 280,
                patches_per_feature: 4,
                ..ImageLimits::default()
            },
        )
        .unwrap();
        let mut cfg_3d = config.clone();
        cfg_3d.contract.frontend.image_preparation = Some(ImagePreparationKind::Qwen);
        cfg_3d.contract.frontend.image_layout = Some(ImageLayoutKind::Qwen);
        cfg_3d.contract.frontend.position_dimensions = 3;
        cfg_3d.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: qwen_img_tok,
            span: None,
        });
        let img_before_audio_rendered = RenderedPrompt {
            audio_sources: vec![],
            image_sources: vec![],
            image_checkpoint_hints: vec![],
            text: "a <|image_pad|> <|media_content|> b".into(),
            token_ids: vec![0, qwen_img_tok, aud_tok, 1],
            message_boundaries: vec![],
            ordinary: vec![],
        };
        let qwen_rgb = std::sync::Arc::new(RgbImage::new(64, 64, vec![100; 64 * 64 * 3]).unwrap());
        let img_input_3d = ImageInput {
            description: qwen_proc.describe_image(&qwen_rgb).unwrap(),
            source: ImageSource::Decoded(qwen_rgb),
        };
        let qwen_img_tokens = img_input_3d.description.geometry.tokens;
        let audio_clip_3d = ProcessedAudioClip {
            geometry: AudioGeometry {
                frames: 12,
                tokens: 3,
            },
            mel_features: std::sync::Arc::from(vec![0.25; 12 * 128]),
            identity: [99u8; 32],
        };
        let prepared_3d = prepare_multimodal_inputs(
            &cfg_3d,
            &frontend,
            Some(&qwen_proc),
            &img_before_audio_rendered,
            vec![img_input_3d],
            vec![audio_clip_3d],
        )
        .unwrap();
        let img_additional = qwen_img_tokens - 1;
        let audio_start = 1 + qwen_img_tokens;
        let audio_end = audio_start + 5;
        assert_eq!(prepared_3d.token_expansions, vec![(1, img_additional), (2, 4)]);
        assert_eq!(prepared_3d.conditioned_inputs[0].token_span, 1..audio_start);
        assert_eq!(prepared_3d.conditioned_audio_inputs[0].token_span, audio_start..audio_end);
        assert_eq!(prepared_3d.conditioning.len(), 2);
        assert_eq!(prepared_3d.conditioning[0].position, 1);
        assert_eq!(prepared_3d.conditioning[1].position, audio_start as u64);
        assert_eq!(prepared_3d.data.positions.len(), prepared_3d.tokens.len());
        let audio_base = prepared_3d.data.positions[audio_start][0];
        assert!(audio_base > 0);
        for offset in 0..5usize {
            assert_eq!(
                prepared_3d.data.positions[audio_start + offset],
                [audio_base + offset as i64; 3]
            );
        }
        assert_eq!(
            prepared_3d.data.positions[audio_end],
            [audio_base + 5; 3]
        );

        // Literal audio placeholder token with empty audio inputs must be rejected.
        let literal_err = prepare_multimodal_inputs(
            &config,
            &frontend,
            Some(&img_proc),
            &audio_only_rendered,
            vec![],
            vec![],
        )
        .err()
        .expect("expected literal audio placeholder rejection");
        assert!(
            literal_err
                .to_string()
                .contains("audio placeholder count does not match"),
            "unexpected error: {literal_err}"
        );
    }

    #[test]
    fn validate_conditioned_audio_inputs_rejects_non_monotonic_feature_indices() {
        use crate::cache::ConditioningEvent;
        use crate::frontend::audio::{AudioGeometry, PreparedAudioInput, ProcessedAudioClip};
        use crate::model::AudioCapabilities;
        use crate::model::contract::AudioTokenLayout;

        let mut cfg = crate::model::tests::config();
        cfg.contract.vision = crate::model::VisionCapabilities::disabled();
        cfg.contract.frontend.image_tokens = None;
        cfg.contract.audio = AudioCapabilities {
            feature_slots: 2,
            features_per_request: 16,
            max_clips: 2,
            frames_per_feature: 4,
            frame_capacities: vec![256],
            mel_bins: 128,
        };
        cfg.contract.frontend.audio_tokens = Some(AudioTokenLayout {
            feature_token: 20,
            start_token: Some(19),
            end_token: Some(21),
        });

        let make_clip = |id: u8, token_span, feature_range| PreparedAudioInput {
            clip: ProcessedAudioClip {
                geometry: AudioGeometry { frames: 8, tokens: 2 },
                mel_features: std::sync::Arc::from(vec![0.0; 8 * 128]),
                identity: [id; 32],
            },
            token_span,
            feature_range,
        };

        let tokens = vec![1, 19, 20, 20, 21, 2];
        let inputs = vec![make_clip(0xAB, 1..5, 0..2)];
        let conditioning = vec![ConditioningEvent {
            position: 1,
            identity: [0xAB; 32],
        }];
        let mut data = PromptData {
            positions: (0..tokens.len()).map(|p| [p as i64; 3]).collect(),
            vision_token_indices: vec![],
            audio_token_indices: vec![-1, -1, 0, 1, -1, -1],
            spans: vec![],
        };
        validate_conditioned_audio_inputs(&cfg, &tokens, &data, &inputs, &conditioning).unwrap();

        // Reversing [0, 1] -> [1, 0] keeps identical tokens and conditioning events, so it must be rejected.
        data.audio_token_indices = vec![-1, -1, 1, 0, -1, -1];
        let err = validate_conditioned_audio_inputs(&cfg, &tokens, &data, &inputs, &conditioning)
            .unwrap_err();
        assert!(
            err.to_string().contains("strictly monotonic"),
            "unexpected error: {err}"
        );

        // Multi-clip canonical ordering passes, while reversing the second clip [2, 3] -> [3, 2] fails.
        let multi_tokens = vec![1, 19, 20, 20, 21, 19, 20, 20, 21, 2];
        let multi_inputs = vec![
            make_clip(0xAB, 1..5, 0..2),
            make_clip(0xCD, 5..9, 2..4),
        ];
        let multi_cond = vec![
            ConditioningEvent { position: 1, identity: [0xAB; 32] },
            ConditioningEvent { position: 5, identity: [0xCD; 32] },
        ];
        let mut multi_data = PromptData {
            positions: (0..multi_tokens.len()).map(|p| [p as i64; 3]).collect(),
            vision_token_indices: vec![],
            audio_token_indices: vec![-1, -1, 0, 1, -1, -1, 2, 3, -1, -1],
            spans: vec![],
        };
        validate_conditioned_audio_inputs(
            &cfg,
            &multi_tokens,
            &multi_data,
            &multi_inputs,
            &multi_cond,
        )
        .unwrap();
        multi_data.audio_token_indices = vec![-1, -1, 0, 1, -1, -1, 3, 2, -1, -1];
        assert!(
            validate_conditioned_audio_inputs(
                &cfg,
                &multi_tokens,
                &multi_data,
                &multi_inputs,
                &multi_cond,
            )
            .is_err()
        );
    }
}
