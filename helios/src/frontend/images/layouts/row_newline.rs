/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Expand each image placeholder into merged spatial rows terminated by a row-newline token,
//! with 3D M-RoPE positions advancing by `max(H, W + 1)` per image.

use crate::{
    Result,
    cache::ConditioningEvent,
    frontend::{
        RenderedPrompt,
        images::{ImageDescription, ImageProcessor},
    },
    model::{PreparedInput, PromptData, contract::ImageTokenLayout},
};

pub(crate) fn prepare_input(
    image_tokens: Option<&ImageTokenLayout>,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    images: &[ImageDescription],
) -> Result<PreparedInput> {
    let tokens_spec = processor.and_then(ImageProcessor::row_newline_tokens);
    if let (Some((image, _)), Some(layout)) = (tokens_spec, image_tokens)
        && image != layout.feature_token
    {
        return Err("row-newline image_token_id differs from contract feature_token".into());
    }
    let image_token = tokens_spec
        .map(|(image, _)| image)
        .or_else(|| image_tokens.map(|layout| layout.feature_token))
        .ok_or("row-newline image layout requires prepared image token settings")?;
    if let Some((_, newline_token)) = tokens_spec
        && rendered.token_ids.contains(&newline_token)
    {
        return Err("prompt contains an unexpanded image newline token".into());
    }
    let placeholder_count = rendered
        .token_ids
        .iter()
        .filter(|id| **id == image_token)
        .count();
    if placeholder_count != images.len() {
        return Err("image placeholder count does not match input images".into());
    }
    if images.is_empty() {
        let len = rendered.token_ids.len();
        return Ok(PreparedInput {
            tokens: rendered.token_ids.clone(),
            token_expansions: vec![],
            data: PromptData {
                positions: (0..len).map(|pos| [pos as i64; 3]).collect(),
                vision_token_indices: vec![-1; len],
                spans: vec![],
                image_ranges: vec![],
                ..PromptData::default()
            },
            conditioning: vec![],
            conditioned_inputs: vec![],
        });
    }
    let processor = processor.ok_or("image processing is unavailable")?;
    let (_, newline_token) = tokens_spec
        .ok_or("row-newline image layout requires a row-newline image processor")?;
    let patches_per_feature = processor
        .expected_patches_per_feature()
        .ok_or("row-newline image layout requires a row-newline image processor")?;
    let merge = patches_per_feature.isqrt();
    if merge == 0 || merge * merge != patches_per_feature {
        return Err("row-newline patches_per_feature must be a positive square".into());
    }
    let processed = processor.describe_inputs(images)?;
    let mut tokens = Vec::with_capacity(rendered.token_ids.len());
    let mut positions = Vec::with_capacity(rendered.token_ids.len());
    let mut vision_token_indices = Vec::with_capacity(rendered.token_ids.len());
    let mut image_ranges = Vec::with_capacity(images.len());
    let mut conditioning = Vec::with_capacity(images.len());
    let mut token_expansions = Vec::with_capacity(images.len());
    let mut current: i64 = 0;
    let mut image_index = 0usize;
    let mut feature_offset = 0usize;

    for (source_index, &token) in rendered.token_ids.iter().enumerate() {
        if token != image_token {
            tokens.push(token);
            positions.push([current, current, current]);
            vision_token_indices.push(-1);
            current += 1;
            continue;
        }
        let geometry = &processed.geometry[image_index];
        let grid_h = usize::try_from(geometry.grid_thw[1]).map_err(|_| "invalid vision height")?;
        let grid_w = usize::try_from(geometry.grid_thw[2]).map_err(|_| "invalid vision width")?;
        if geometry.grid_thw[0] != 1
            || grid_h == 0
            || grid_w == 0
            || grid_h % merge != 0
            || grid_w % merge != 0
        {
            return Err(
                "row-newline image grid must have positive dimensions divisible by merge_size"
                    .into(),
            );
        }
        let height = grid_h / merge;
        let width = grid_w / merge;
        if height.checked_mul(width) != Some(geometry.tokens) {
            return Err("row-newline image grid does not match feature count".into());
        }
        let start = tokens.len();
        conditioning.push(ConditioningEvent {
            position: start as u64,
            identity: images[image_index].identity,
        });
        for y in 0..height {
            for x in 0..width {
                let feature_index = i32::try_from(feature_offset + y * width + x)
                    .map_err(|_| "vision feature index exceeds int32")?;
                tokens.push(image_token);
                positions.push([current, current + y as i64, current + x as i64]);
                vision_token_indices.push(feature_index);
            }
            tokens.push(newline_token);
            positions.push([current, current + y as i64, current + width as i64]);
            vision_token_indices.push(-1);
        }
        let expanded = height * (width + 1);
        image_ranges.push(start..tokens.len());
        current += height.max(width + 1) as i64;
        feature_offset += geometry.tokens;
        image_index += 1;
        token_expansions.push((source_index, expanded - 1));
    }

    Ok(PreparedInput {
        tokens,
        token_expansions,
        data: PromptData {
            positions,
            vision_token_indices,
            spans: vec![],
            image_ranges,
            ..PromptData::default()
        },
        conditioning,
        conditioned_inputs: vec![],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::images::{
        ImageLimits, ImageSettings, RgbImage, RowNewlineImageSettings,
    };

    #[test]
    fn row_newline_expansion_emits_newlines_and_advances_3d_positions() {
        let processor = ImageProcessor::load(
            ImageSettings::RowNewline(RowNewlineImageSettings {
                min_pixels: 4096,
                max_pixels: 4_194_304,
                patch_size: 16,
                merge_size: 2,
                position_side: 128,
                image_token_id: 120120,
                newline_token_id: 120121,
            }),
            ImageLimits {
                max_patches_per_image: 16384,
                max_total_patches: 16384,
                patches_per_feature: 4,
                ..Default::default()
            },
        )
        .unwrap();
        // 64x64 -> 4x4 patches -> H=2, W=2 merged -> 2 rows x (2 image + 1 newline) = 6 tokens.
        let image = RgbImage::new(64, 64, vec![42; 64 * 64 * 3]).unwrap();
        let desc = processor.describe_image(&image).unwrap();
        assert_eq!(desc.geometry.tokens, 4);
        let rendered = RenderedPrompt {
            text: String::new(),
            token_ids: vec![10, 120118, 120120, 120119, 11],
            message_boundaries: vec![],
            image_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
        };
        let prepared = prepare_input(None, Some(&processor), &rendered, &[desc]).unwrap();
        assert_eq!(
            prepared.tokens,
            vec![10, 120118, 120120, 120120, 120121, 120120, 120120, 120121, 120119, 11]
        );
        assert_eq!(
            prepared.data.vision_token_indices,
            vec![-1, -1, 0, 1, -1, 2, 3, -1, -1, -1]
        );
        // Text tokens at 0, 1; image block starts at 2 with H=2, W+1=3 (max=3) -> next text at 5.
        assert_eq!(
            prepared.data.positions,
            vec![
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2],
                [2, 2, 3],
                [2, 2, 4],
                [2, 3, 2],
                [2, 3, 3],
                [2, 3, 4],
                [5, 5, 5],
                [6, 6, 6],
            ]
        );
        assert_eq!(prepared.token_expansions, vec![(2, 5)]);
        assert_eq!(prepared.conditioning.len(), 1);
        assert_eq!(prepared.conditioning[0].position, 2);
        assert_eq!(prepared.data.image_ranges, vec![2..8]);
        // Prompt scoring must treat both image features (2,3,5,6) and row newlines (4,7) as
        // image positions (null logprobs), while leaving surrounding text tokens scored.
        for pos in 0..prepared.tokens.len() {
            assert_eq!(
                prepared.data.is_image_position(pos),
                (2..8).contains(&pos),
                "position {pos}"
            );
        }

        // Text-only prompt emits 1D-equivalent 3D positions and rejects stray placeholder/newline tokens.
        let text_only = RenderedPrompt {
            text: String::new(),
            token_ids: vec![10, 11, 12],
            message_boundaries: vec![],
            image_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
        };
        let plain = prepare_input(None, Some(&processor), &text_only, &[]).unwrap();
        assert_eq!(plain.data.positions, vec![[0, 0, 0], [1, 1, 1], [2, 2, 2]]);
        assert_eq!(plain.data.vision_token_indices, vec![-1, -1, -1]);

        for bad_token in [120120, 120121] {
            let bad = RenderedPrompt {
                text: String::new(),
                token_ids: vec![10, bad_token],
                message_boundaries: vec![],
                image_sources: vec![],
                image_checkpoint_hints: vec![],
                ordinary: vec![],
            };
            assert!(prepare_input(None, Some(&processor), &bad, &[]).is_err());
        }

        // Mismatch between RowNewlineImageSettings.image_token_id and contract feature_token is rejected.
        let matching_layout = ImageTokenLayout {
            feature_token: 120120,
            video_feature_token: None,
            span: None,
        };
        assert!(prepare_input(Some(&matching_layout), Some(&processor), &text_only, &[]).is_ok());
        let mismatched_layout = ImageTokenLayout {
            feature_token: 999999,
            video_feature_token: None,
            span: None,
        };
        match prepare_input(Some(&mismatched_layout), Some(&processor), &text_only, &[]) {
            Ok(_) => panic!("expected feature_token mismatch error"),
            Err(err) => assert!(err.to_string().contains("feature_token")),
        }

        // Multi-image expansion with differing tall (H=4, W=1) and wide (H=2, W=3) aspect ratios
        // accumulates feature_offset, token_expansions, disjoint image_ranges, and max(H, W+1) steps.
        let tall = RgbImage::new(32, 128, vec![11; 32 * 128 * 3]).unwrap();
        let wide = RgbImage::new(96, 64, vec![22; 96 * 64 * 3]).unwrap();
        let desc_tall = processor.describe_image(&tall).unwrap();
        let desc_wide = processor.describe_image(&wide).unwrap();
        assert_eq!((desc_tall.geometry.tokens, desc_wide.geometry.tokens), (4, 6));
        let multi_rendered = RenderedPrompt {
            text: String::new(),
            token_ids: vec![10, 120120, 120120, 11],
            message_boundaries: vec![],
            image_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
        };
        let multi = prepare_input(None, Some(&processor), &multi_rendered, &[desc_tall, desc_wide])
            .unwrap();
        // Text token 10 at 0; tall image occupies 1..9 (4 rows * (1+1) = 8 tokens, step max(4, 2) = 4 -> 5);
        // wide image occupies 9..17 (2 rows * (3+1) = 8 tokens, step max(2, 4) = 4 -> 9); trailing 11 at 9.
        assert_eq!(multi.data.image_ranges, vec![1..9, 9..17]);
        assert_eq!(multi.token_expansions, vec![(1, 7), (2, 7)]);
        assert_eq!(multi.conditioning.len(), 2);
        assert_eq!((multi.conditioning[0].position, multi.conditioning[1].position), (1, 9));
        assert_eq!(
            multi.data.vision_token_indices,
            vec![
                -1,
                0, -1, 1, -1, 2, -1, 3, -1,
                4, 5, 6, -1, 7, 8, 9, -1,
                -1,
            ]
        );
        assert_eq!(multi.data.positions[0], [0, 0, 0]);
        assert_eq!(multi.data.positions[1], [1, 1, 1]);
        assert_eq!(multi.data.positions[8], [1, 4, 2]);
        assert_eq!(multi.data.positions[9], [5, 5, 5]);
        assert_eq!(multi.data.positions[16], [5, 6, 8]);
        assert_eq!(multi.data.positions[17], [9, 9, 9]);

        // Parameterized merge_size=4, patch_size=14 expands a 112x56 image (8x4 patches -> H=1, W=2).
        let custom_proc = ImageProcessor::load(
            ImageSettings::RowNewline(RowNewlineImageSettings {
                min_pixels: 56 * 56,
                max_pixels: 560 * 560,
                patch_size: 14,
                merge_size: 4,
                position_side: 32,
                image_token_id: 120120,
                newline_token_id: 120121,
            }),
            ImageLimits {
                max_patches_per_image: 1024,
                max_total_patches: 1024,
                patches_per_feature: 16,
                ..Default::default()
            },
        )
        .unwrap();
        let custom_img = RgbImage::new(112, 56, vec![7; 112 * 56 * 3]).unwrap();
        let custom_desc = custom_proc.describe_image(&custom_img).unwrap();
        assert_eq!(custom_desc.geometry.grid_thw, [1, 4, 8]);
        assert_eq!(custom_desc.geometry.tokens, 2);
        let custom_rendered = RenderedPrompt {
            text: String::new(),
            token_ids: vec![10, 120120, 11],
            message_boundaries: vec![],
            image_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
        };
        let custom_prepared =
            prepare_input(None, Some(&custom_proc), &custom_rendered, &[custom_desc]).unwrap();
        assert_eq!(custom_prepared.tokens, vec![10, 120120, 120120, 120121, 11]);
        assert_eq!(custom_prepared.data.vision_token_indices, vec![-1, 0, 1, -1, -1]);
        assert_eq!(custom_prepared.data.image_ranges, vec![1..4]);
        assert_eq!(custom_prepared.data.positions[4], [4, 4, 4]);
    }

    #[test]
    fn non_special_added_newline_token_stays_neutralized_in_user_prose() {
        use crate::frontend::{Asset, Frontend, FrontendAssets, FrontendSettings};
        use sha2::{Digest, Sha256};

        static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-row-newline-nonspecial-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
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
            .add_tokens(
                ["<|row_image_pad|>", "<|row_image_newline|>"]
                    .map(|t| tokenizers::AddedToken::from(t, false)),
            )
            .unwrap();
        assert!(
            !tokenizer
                .get_added_vocabulary()
                .is_special_token("<|row_image_newline|>")
        );
        let image_token_id = tokenizer.token_to_id("<|row_image_pad|>").unwrap();
        let newline_token_id = tokenizer.token_to_id("<|row_image_newline|>").unwrap();

        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let tok_bytes = tokenizer.to_string(false).unwrap().into_bytes();
        let tpl_bytes = br#"{%- for m in messages -%}{%- mark -%}{%- if m.content is string -%}{{ m.content }}{%- else -%}{%- for p in m.content -%}{%- if p.type == 'image' -%}<|row_image_pad|>{%- else -%}{{ p.text }}{%- endif -%}{%- endfor -%}{%- endif -%}{%- endfor -%}"#;
        let rn_settings = ImageSettings::RowNewline(RowNewlineImageSettings {
            min_pixels: 4096,
            max_pixels: 4_194_304,
            patch_size: 16,
            merge_size: 2,
            position_side: 128,
            image_token_id,
            newline_token_id,
        });
        let proc = ImageProcessor::load(
            rn_settings.clone(),
            ImageLimits {
                max_patches_per_image: 16384,
                max_total_patches: 16384,
                patches_per_feature: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let desc = proc
            .describe_image(&RgbImage::new(64, 64, vec![42; 64 * 64 * 3]).unwrap())
            .unwrap();
        let msg = [serde_json::json!({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                {"type": "text", "text": "Literal <|row_image_newline|> in prose"}
            ]
        })];

        // Without `ImageSettings` registration, a non-special added `newline_token_id` in user
        // prose tokenizes as the control token ID and trips the stray-newline hard error.
        let bare_frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset("bare_tok.json", &tok_bytes),
                tokens: Default::default(),
                chat_template: Some(asset("bare_tpl.jinja", tpl_bytes)),
            },
            serde_json::Map::new(),
        )
        .unwrap();
        let bare_rendered = bare_frontend
            .render_chat(&msg, &serde_json::Map::new())
            .unwrap();
        assert!(bare_rendered.token_ids.contains(&newline_token_id));
        let Err(bare_err) = prepare_input(
            None,
            Some(&proc),
            &bare_rendered,
            std::slice::from_ref(&desc),
        ) else {
            panic!("expected unexpanded newline rejection without ImageSettings controls");
        };
        assert!(
            bare_err
                .to_string()
                .contains("unexpanded image newline token"),
            "{bare_err}"
        );

        // Loading through `Frontend::load_with_settings` registers `RowNewline` control token IDs
        // in `Frontend.controls`, neutralizing user-spelled `<|row_image_newline|>` into ordinary
        // BPE pieces while expanding the template's image placeholder cleanly.
        let frontend_settings = FrontendSettings {
            prompt_encoder: crate::frontend::PromptEncoder::Jinja,
            image_placeholder_token_id: None,
            tokenizer: crate::frontend::TokenizerSettings::default(),
            eos_token_ids: Vec::new(),
            template_encoding: crate::frontend::TemplateEncoding::default(),
            image: Some(rn_settings),
            video: None,
        };
        let configured_frontend = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: asset("cfg_tok.json", &tok_bytes),
                tokens: Default::default(),
                chat_template: Some(asset("cfg_tpl.jinja", tpl_bytes)),
            },
            serde_json::Map::new(),
            &frontend_settings,
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&root);

        let rendered = configured_frontend
            .render_chat(&msg, &serde_json::Map::new())
            .unwrap();
        assert!(!rendered.token_ids.contains(&newline_token_id));
        assert_eq!(
            rendered
                .token_ids
                .iter()
                .filter(|id| **id == image_token_id)
                .count(),
            1
        );

        let prepared = prepare_input(None, Some(&proc), &rendered, &[desc]).unwrap();
        assert_eq!(prepared.data.positions.len(), prepared.tokens.len());
        assert_eq!(prepared.data.image_ranges.len(), 1);
    }
}
