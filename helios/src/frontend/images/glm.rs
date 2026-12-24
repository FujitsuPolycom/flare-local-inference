/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! GLM5Next aligned canvas resize, black padding, and CLIP normalization profile.

use super::{
    ImageGeometry, ImageLimits, ProcessedImages, RgbImage, resize as bicubic, video::VideoConfig,
};
use crate::{Error, Failure, FrontendError, Result, frontend::Frontend};
use std::borrow::Cow;

const IMAGE_TOKEN: &str = "<|image|>";
const VIDEO_TOKEN: &str = "<|video|>";
const BEGIN_IMAGE_TOKEN: &str = "<|begin_of_image|>";
const END_IMAGE_TOKEN: &str = "<|end_of_image|>";
const BEGIN_VIDEO_TOKEN: &str = "<|begin_of_video|>";
const END_VIDEO_TOKEN: &str = "<|end_of_video|>";

/// GLM placeholder and frame delimiter token IDs resolved once from the loaded tokenizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedMarkers {
    pub(crate) image_id: u32,
    pub(crate) video_id: Option<u32>,
    pub(crate) begin_image_id: Option<u32>,
    pub(crate) end_image_id: Option<u32>,
    pub(crate) begin_video_id: Option<u32>,
    pub(crate) end_video_id: Option<u32>,
}

impl ResolvedMarkers {
    pub(crate) fn is_video_marker(&self, token_id: u32) -> bool {
        self.video_id == Some(token_id)
            || self.begin_video_id == Some(token_id)
            || self.end_video_id == Some(token_id)
    }

    pub(crate) fn is_disallowed_without_media(&self, token_id: u32) -> bool {
        token_id == self.image_id
            || self.begin_image_id == Some(token_id)
            || self.end_image_id == Some(token_id)
            || self.is_video_marker(token_id)
    }

    /// Validate and return `(begin_image_id, end_image_id)` required for `TimestampedBracketed`
    /// GLM video framing, ensuring both encode as single tokens distinct from image/video markers.
    pub(crate) fn timestamp_delimiters(&self) -> Result<(u32, u32)> {
        let (Some(begin), Some(end)) = (self.begin_image_id, self.end_image_id) else {
            return Err(
                "GLM video timestamp framing requires single-token <|begin_of_image|> and <|end_of_image|> markers"
                    .into(),
            );
        };
        if begin == end
            || begin == self.image_id
            || end == self.image_id
            || self.is_video_marker(begin)
            || self.is_video_marker(end)
        {
            return Err(
                "GLM video frame delimiters must be distinct from image and video placeholder tokens"
                    .into(),
            );
        }
        Ok((begin, end))
    }
}

/// Cached GLM marker bindings attached to `Profile::Glm` once during startup validation.
#[derive(Clone, Default)]
pub(super) struct Markers {
    resolved: Option<ResolvedMarkers>,
}

impl Markers {
    pub(super) fn resolve(&self, frontend: &Frontend) -> Result<ResolvedMarkers> {
        if let Some(resolved) = self.resolved {
            return Ok(resolved);
        }
        resolve_markers(frontend)
    }

    pub(super) fn set(&mut self, resolved: ResolvedMarkers) {
        self.resolved = Some(resolved);
    }

    #[cfg(test)]
    pub(super) fn cached(&self) -> Option<ResolvedMarkers> {
        self.resolved
    }
}

pub(crate) fn resolve_markers(frontend: &Frontend) -> Result<ResolvedMarkers> {
    let single_token = |marker: &str| -> Result<Option<u32>> {
        Ok(match frontend.encode(marker, false)?.as_slice() {
            [token] => Some(*token),
            _ => None,
        })
    };
    let image_id = single_token(IMAGE_TOKEN)?
        .ok_or("image placeholder must encode one token")?;
    let video_id = single_token(VIDEO_TOKEN)?.filter(|&token| token != image_id);
    Ok(ResolvedMarkers {
        image_id,
        video_id,
        begin_image_id: single_token(BEGIN_IMAGE_TOKEN)?,
        end_image_id: single_token(END_IMAGE_TOKEN)?,
        begin_video_id: single_token(BEGIN_VIDEO_TOKEN)?,
        end_video_id: single_token(END_VIDEO_TOKEN)?,
    })
}

pub(super) const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
pub(super) const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
const PATCH: usize = 14;
const MERGE: usize = 2;
const FACTOR: usize = PATCH * MERGE;
const MIN_PIXELS: usize = 16 * FACTOR * FACTOR;
const MAX_PIXELS: usize = 8000 * FACTOR * FACTOR;
const PIXEL_WIDTH: usize = 3 * 2 * PATCH * PATCH;

fn align(value: usize) -> usize {
    value.div_ceil(FACTOR) * FACTOR
}

fn normalized_lut() -> [[f32; 256]; 3] {
    std::array::from_fn(|channel| {
        std::array::from_fn(|value| (value as f32 - MEAN[channel] * 255.) / (STD[channel] * 255.))
    })
}

fn pack_pair_into(
    first_pixels: &[u8],
    second_pixels: &[u8],
    geometry: ImageGeometry,
    normalized: &[[f32; 256]; 3],
    position_ids: &mut Vec<[i64; 2]>,
    pixel_values: &mut Vec<f32>,
) {
    for by in 0..geometry.height / FACTOR {
        for bx in 0..geometry.width / FACTOR {
            for dy in 0..MERGE {
                for dx in 0..MERGE {
                    let (row, col) = (by * MERGE + dy, bx * MERGE + dx);
                    position_ids.push([row as i64, col as i64]);
                    for channel in 0..3 {
                        for slice in [first_pixels, second_pixels] {
                            for y in 0..PATCH {
                                for x in 0..PATCH {
                                    let byte = slice[((row * PATCH + y) * geometry.width
                                        + col * PATCH
                                        + x)
                                        * 3
                                        + channel];
                                    pixel_values.push(normalized[channel][byte as usize]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Compute an aligned canvas geometry within a total spatiotemporal pixel budget across
/// `aligned_frames` frames (`aligned_frames == 1` for still images).
fn aligned_geometry(
    limits: ImageLimits,
    width: usize,
    height: usize,
    aligned_frames: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<ImageGeometry> {
    super::check_input_extent(limits, width, height)?;
    if aligned_frames == 0 || min_pixels == 0 || max_pixels < min_pixels {
        return Err(Error::frontend(FrontendError::Input(Failure::new(
            "invalid GLM geometry parameters",
        ))));
    }
    let aligned_frames_128 = aligned_frames as u128;
    let min_pixels_128 = min_pixels as u128;
    let max_pixels_128 = max_pixels as u128;

    let (mut h, mut w) = (align(height), align(width));
    let mut aligned_budget = aligned_frames_128 * (h as u128) * (w as u128);
    if aligned_budget < min_pixels_128 {
        let src_spatiotemporal = aligned_frames_128 * (height as u128) * (width as u128);
        let scale = (min_pixels as f64 / src_spatiotemporal as f64).sqrt();
        h = align((height as f64 * scale).ceil().max(1.) as usize);
        w = align((width as f64 * scale).ceil().max(1.) as usize);
        aligned_budget = aligned_frames_128 * (h as u128) * (w as u128);
    }
    if aligned_budget > max_pixels_128 {
        let minimum_pixels = aligned_frames_128 * (FACTOR as u128) * (FACTOR as u128);
        if max_pixels_128 < minimum_pixels {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "video max_pixels is too small for one aligned patch per temporal chunk",
            ))));
        }
        let (mut low, mut high) = (1usize, height);
        (h, w) = (FACTOR, FACTOR);
        while low <= high {
            let content_h = low + (high - low) / 2;
            let content_w = (width as f64 * content_h as f64 / height as f64)
                .floor()
                .max(1.) as usize;
            let (candidate_h, candidate_w) = (align(content_h), align(content_w));
            let pixel_budget = aligned_frames_128 * (candidate_h as u128) * (candidate_w as u128);
            if pixel_budget <= max_pixels_128 {
                (h, w) = (candidate_h, candidate_w);
                low = content_h + 1;
            } else {
                high = content_h - 1;
            }
        }
    }
    let patches = (h / PATCH)
        .checked_mul(w / PATCH)
        .ok_or_else(|| Error::frontend(FrontendError::Input(Failure::new("patch count overflow"))))?;
    super::check_image_patches(limits, patches)?;
    Ok(ImageGeometry {
        height: h,
        width: w,
        grid_thw: [1, (h / PATCH) as i64, (w / PATCH) as i64],
        patches,
        tokens: patches / (MERGE * MERGE),
    })
}

pub(super) fn geometry(limits: ImageLimits, width: usize, height: usize) -> Result<ImageGeometry> {
    aligned_geometry(limits, width, height, 1, MIN_PIXELS, MAX_PIXELS)
}

/// Compute one video chunk's aligned canvas geometry matching `Glm5NextVideoProcessor.smart_resize`.
///
/// `min_pixels` and `max_pixels` are total spatiotemporal pixel budgets across all
/// `aligned_frames = chunk_count * temporal_patch_size` frames (`tokens * temporal_patch_size * 28^2`,
/// i.e. `1568` pixels per token for `temporal_patch_size == 2`). Using `aligned_frames` matches
/// `Glm5NextVideoProcessor.sample_frames`, which duplicates a trailing odd frame before resizing.
pub(super) fn video_geometry(
    limits: ImageLimits,
    width: usize,
    height: usize,
    cfg: &VideoConfig,
    chunk_count: usize,
) -> Result<ImageGeometry> {
    let aligned_frames = cfg.aligned_frames(chunk_count)?;
    aligned_geometry(limits, width, height, aligned_frames, cfg.min_pixels, cfg.max_pixels)
}

/// Compute aspect-preserving `(content_width, content_height)` prior to black padding, matching
/// `Glm5NextVideoProcessor.resize`.
pub(super) fn video_content_size(
    src_width: usize,
    src_height: usize,
    geometry: ImageGeometry,
    aligned_frames: usize,
    min_pixels: usize,
) -> (usize, usize) {
    let mut scale = (geometry.height as f64 / src_height as f64)
        .min(geometry.width as f64 / src_width as f64);
    if (aligned_frames as u128) * (src_height as u128) * (src_width as u128) >= min_pixels as u128 {
        scale = scale.min(1.);
    }
    let content_h = (src_height as f64 * scale)
        .floor()
        .max(1.)
        .min(geometry.height as f64) as usize;
    let content_w = (src_width as f64 * scale)
        .floor()
        .max(1.)
        .min(geometry.width as f64) as usize;
    (content_w, content_h)
}

fn pad_into_canvas(pixels: &[u8], width: usize, height: usize, geometry: ImageGeometry) -> Vec<u8> {
    let mut padded = vec![0u8; geometry.height * geometry.width * 3];
    for row in 0..height {
        padded[row * geometry.width * 3..(row * geometry.width + width) * 3]
            .copy_from_slice(&pixels[row * width * 3..(row + 1) * width * 3]);
    }
    padded
}

pub(super) fn resize(image: &RgbImage, geometry: ImageGeometry) -> Vec<u8> {
    let (width, height) = video_content_size(
        image.width,
        image.height,
        geometry,
        1,
        MIN_PIXELS,
    );
    let pixels = bicubic::resize(image, width, height);
    pad_into_canvas(&pixels, width, height, geometry)
}

pub(super) fn resized_rgb(
    limits: ImageLimits,
    image: &RgbImage,
) -> Result<(ImageGeometry, Vec<u8>)> {
    let geometry = geometry(limits, image.width, image.height)?;
    Ok((geometry, resize(image, geometry)))
}

fn validate_chunk_geometry(limits: ImageLimits, geometry: ImageGeometry) -> Result<()> {
    if geometry.grid_thw[0] != 1
        || geometry.width == 0
        || geometry.height == 0
        || !geometry.width.is_multiple_of(FACTOR)
        || !geometry.height.is_multiple_of(FACTOR)
        || geometry.grid_thw[1] != (geometry.height / PATCH) as i64
        || geometry.grid_thw[2] != (geometry.width / PATCH) as i64
        || geometry.patches != (geometry.height / PATCH) * (geometry.width / PATCH)
        || geometry.tokens != geometry.patches / (MERGE * MERGE)
    {
        return Err(Error::frontend(FrontendError::Input(Failure::new(
            "GLM video chunk geometry does not match patch grid",
        ))));
    }
    super::check_image_patches(limits, geometry.patches)?;
    limits.check_batch(1, geometry.patches)?;
    Ok(())
}

/// Pack one temporal pair of RGB video frames into `[merge_h, merge_w, C, T=2, 14, 14]`
/// (`1176` f32/patch) with CLIP normalization and 2D `[row, col]` patch positions.
///
/// When `resize_budget` is `Some((aligned_frames, min_pixels))`, raw source frames are resized to
/// aspect-preserving content dimensions under the clip-wide spatiotemporal budget before
/// right/bottom black padding. When `None`, frames are already at pre-padded content dimensions
/// (`<= geometry.width x geometry.height`) from `VideoDecoder::decode_mp4_window` and receive
/// right/bottom black padding directly without a second resize.
pub(super) fn process_frame_pair(
    limits: ImageLimits,
    first: &RgbImage,
    second: &RgbImage,
    geometry: ImageGeometry,
    resize_budget: Option<(usize, usize)>,
) -> Result<ProcessedImages> {
    if first.width != second.width || first.height != second.height {
        return Err(Error::frontend(FrontendError::Input(Failure::new(
            "video frame pair dimensions must match",
        ))));
    }
    validate_chunk_geometry(limits, geometry)?;
    if resize_budget.is_none() && (first.width > geometry.width || first.height > geometry.height) {
        return Err(Error::frontend(FrontendError::Input(Failure::new(
            "decoded GLM video frame exceeds aligned canvas geometry",
        ))));
    }
    fn prepare<'a>(
        frame: &'a RgbImage,
        geometry: ImageGeometry,
        resize_budget: Option<(usize, usize)>,
    ) -> Cow<'a, [u8]> {
        if frame.width == geometry.width && frame.height == geometry.height {
            Cow::Borrowed(frame.pixels())
        } else if let Some((aligned_frames, min_pixels)) = resize_budget {
            let (content_w, content_h) = video_content_size(
                frame.width,
                frame.height,
                geometry,
                aligned_frames,
                min_pixels,
            );
            if content_w == frame.width && content_h == frame.height {
                Cow::Owned(pad_into_canvas(frame.pixels(), content_w, content_h, geometry))
            } else {
                let resized = bicubic::resize(frame, content_w, content_h);
                Cow::Owned(pad_into_canvas(&resized, content_w, content_h, geometry))
            }
        } else {
            Cow::Owned(pad_into_canvas(frame.pixels(), frame.width, frame.height, geometry))
        }
    }
    let first_pixels = prepare(first, geometry, resize_budget);
    let second_pixels = if std::ptr::eq(first, second) {
        Cow::Borrowed(first_pixels.as_ref())
    } else {
        prepare(second, geometry, resize_budget)
    };
    let mut result = ProcessedImages {
        geometry: vec![geometry],
        cu_seqlens: vec![0, geometry.patches as i32],
        ..Default::default()
    };
    result.reserve_outputs(geometry.patches, PIXEL_WIDTH, false, 1, 2)?;
    let normalized = normalized_lut();
    pack_pair_into(
        first_pixels.as_ref(),
        second_pixels.as_ref(),
        geometry,
        &normalized,
        &mut result.position_ids,
        &mut result.pixel_values,
    );
    Ok(result)
}

pub(super) fn process(limits: ImageLimits, images: &[RgbImage]) -> Result<ProcessedImages> {
    limits.check_batch(images.len(), 0)?;
    let geometry = images
        .iter()
        .map(|image| geometry(limits, image.width, image.height))
        .collect::<Result<Vec<_>>>()?;
    let patches = geometry
        .iter()
        .try_fold(0usize, |sum, image| sum.checked_add(image.patches))
        .ok_or("image patch count overflows")?;
    limits.check_batch(images.len(), patches)?;
    let mut result = ProcessedImages {
        geometry,
        cu_seqlens: vec![0],
        ..Default::default()
    };
    result.reserve_outputs(patches, PIXEL_WIDTH, false, images.len(), images.len() + 1)?;
    let normalized = normalized_lut();
    for (image, geometry) in images.iter().zip(&result.geometry) {
        let pixels = resize(image, *geometry);
        pack_pair_into(
            &pixels,
            &pixels,
            *geometry,
            &normalized,
            &mut result.position_ids,
            &mut result.pixel_values,
        );
        result
            .cu_seqlens
            .push(result.cu_seqlens.last().unwrap() + geometry.patches as i32);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::images::{ImageProcessor, ImageSettings};
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};

    #[test]
    fn canonical_processor_pixels_positions_and_padding() {
        let fixture: Value =
            serde_json::from_str(include_str!("../../../../tests/frontend/glm53_images.json"))
                .unwrap();
        let processor = ImageProcessor::load(
            ImageSettings::Glm {},
            ImageLimits {
                max_patches_per_image: 32768,
                max_total_patches: 32768,
                patches_per_feature: 4,
                ..ImageLimits::default()
            },
        )
        .unwrap();
        let hash = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        for case in fixture["cases"].as_array().unwrap() {
            let width = case["width"].as_u64().unwrap() as usize;
            let height = case["height"].as_u64().unwrap() as usize;
            let seed = case["seed"].as_u64().unwrap() as usize;
            let pixels = (0..height)
                .flat_map(|y| {
                    (0..width).flat_map(move |x| {
                        [(x * 7 + seed * 31) as u8, (y * 11) as u8, (x + y * 3) as u8]
                    })
                })
                .collect();
            let image = RgbImage::new(width, height, pixels).unwrap();
            let (geometry, resized) = processor.resized_rgb(&image).unwrap();
            assert_eq!(json!(geometry.grid_thw), case["grid"], "{width}x{height}");
            assert_eq!(hash(&resized), case["resized"], "resize {width}x{height}");
            let processed = processor.process(&[image]).unwrap();
            let pixels: Vec<_> = processed
                .pixel_values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            assert_eq!(hash(&pixels), case["pixels"], "pixels {width}x{height}");
            let positions: Vec<_> = processed
                .position_ids
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            assert_eq!(
                hash(&positions),
                case["positions"],
                "positions {width}x{height}"
            );
            assert_eq!(processed.cu_seqlens, [0, geometry.patches as i32]);
            assert!(processed.interpolation_indices.is_empty());
        }
    }

    fn solid_rgb(width: usize, height: usize, rgb: [u8; 3]) -> RgbImage {
        let mut pixels = Vec::with_capacity(width * height * 3);
        for _ in 0..(width * height) {
            pixels.extend_from_slice(&rgb);
        }
        RgbImage::new(width, height, pixels).unwrap()
    }

    #[test]
    fn video_geometry_matches_glm5_next_smart_resize() {
        use crate::frontend::images::video::VideoFramingKind;

        let limits = ImageLimits {
            max_patches_per_image: 32_768,
            max_total_patches: 1_000_000,
            patches_per_feature: 4,
            ..ImageLimits::default()
        };
        let min_video_pixels = 16 * 2 * FACTOR * FACTOR;
        let max_image_spatiotemporal = 8000 * 2 * FACTOR * FACTOR;
        let max_video_pixels = 240_000 * 2 * FACTOR * FACTOR;
        let make_cfg = |min_pixels, max_pixels| VideoConfig {
            temporal_patch_size: 2,
            chunk_frames: 2,
            fps: 2.0,
            min_frames: 2,
            max_frames: 2048,
            min_pixels,
            max_pixels,
            framing: VideoFramingKind::TimestampedBracketed,
        };
        let img_budget_cfg = make_cfg(min_video_pixels, max_image_spatiotemporal);
        let vid_budget_cfg = make_cfg(min_video_pixels, max_video_pixels);

        // Single-chunk video with image token bounds matches still-image geometry identically.
        for (w, h) in [(16, 16), (64, 48), (640, 360), (1920, 1080), (4000, 3000)] {
            let still = geometry(limits, w, h).unwrap();
            let vid = video_geometry(limits, w, h, &img_budget_cfg, 1).unwrap();
            assert_eq!(vid, still, "{w}x{h}");
        }

        // 1080p @ 10 chunks stays full aligned resolution (1092x1932); @ 120 chunks downscales
        // within the 240,000-token total spatiotemporal budget (aligned_frames = 240).
        let short_clip = video_geometry(limits, 1920, 1080, &vid_budget_cfg, 10).unwrap();
        assert_eq!((short_clip.width, short_clip.height), (1932, 1092));
        assert_eq!(short_clip.grid_thw, [1, 78, 138]);
        assert_eq!(short_clip.tokens, 39 * 69);

        let long_clip = video_geometry(limits, 1920, 1080, &vid_budget_cfg, 120).unwrap();
        assert_eq!((long_clip.width, long_clip.height), (1652, 924));
        assert!(240u128 * (long_clip.width as u128) * (long_clip.height as u128) <= max_video_pixels as u128);
        assert_eq!(video_content_size(1920, 1080, long_clip, 240, min_video_pixels), (1642, 924));

        // Tiny 32x32 clip: 1 chunk upscales to meet min_image_tokens=16 (112x112), while
        // 10 chunks already satisfies 20 * 56 * 56 = 62,720 >= 25,088 and stays 56x56.
        let tiny_1 = video_geometry(limits, 32, 32, &vid_budget_cfg, 1).unwrap();
        assert_eq!((tiny_1.width, tiny_1.height), (112, 112));
        let tiny_10 = video_geometry(limits, 32, 32, &vid_budget_cfg, 10).unwrap();
        assert_eq!((tiny_10.width, tiny_10.height), (56, 56));

        // Budget smaller than one aligned patch per chunk fails closed.
        let too_small_cfg = make_cfg(1568, 4 * 2 * FACTOR * FACTOR - 1);
        assert!(video_geometry(limits, 64, 64, &too_small_cfg, 4).is_err());
    }

    #[test]
    fn video_chunk_packs_temporal_pairs_duplicates_odd_frames_and_black_pads() {
        use crate::frontend::images::video::{VideoFramingKind, VideoInputSettings};

        let limits = ImageLimits {
            max_patches_per_image: 32_768,
            max_total_patches: 32_768,
            patches_per_feature: 4,
            ..ImageLimits::default()
        };
        let video_settings = VideoInputSettings {
            temporal_patch_size: 2,
            chunk_frames: 2,
            fps: 2.0,
            min_frames: 2,
            max_frames: 2048,
            min_pixels: 16 * 2 * FACTOR * FACTOR,
            max_pixels: 240_000 * 2 * FACTOR * FACTOR,
            framing: VideoFramingKind::TimestampedBracketed,
        };
        let processor = ImageProcessor::load(ImageSettings::Glm {}, limits)
            .unwrap()
            .with_video_settings(Some(video_settings))
            .unwrap();

        // Non-28-aligned 120x120 -> aligned canvas 140x140 (content 120x120 + 20px right/bottom black pad).
        let geo = processor.video_chunk_geometry(120, 120, 1).unwrap();
        assert_eq!((geo.width, geo.height), (140, 140));
        assert_eq!(geo.grid_thw, [1, 10, 10]);
        assert_eq!(geo.patches, 100);
        assert_eq!(geo.tokens, 25);

        let f0 = solid_rgb(120, 120, [255, 0, 0]);
        let f1 = solid_rgb(120, 120, [0, 0, 255]);
        let pair = processor.process_video_chunk(&[&f0, &f1], geo, Some(1)).unwrap();
        assert_eq!(pair.geometry, vec![geo]);
        assert_eq!(pair.pixel_values.len(), geo.patches * PIXEL_WIDTH);
        assert_eq!(pair.position_ids.len(), geo.patches);
        assert_eq!(pair.cu_seqlens, vec![0, geo.patches as i32]);
        assert!(pair.interpolation_indices.is_empty());
        assert!(pair.interpolation_weights.is_empty());

        // Patch 0 covers (0..14, 0..14), which is inside content (120x120):
        // Channel 0 temporal slice 0 = 255, slice 1 = 0; channel 2 slice 0 = 0, slice 1 = 255.
        let lut = normalized_lut();
        assert!((pair.pixel_values[0] - lut[0][255]).abs() < 1e-6);
        assert!((pair.pixel_values[PATCH * PATCH] - lut[0][0]).abs() < 1e-6);
        let ch2_offset = 2 * 2 * PATCH * PATCH;
        assert!((pair.pixel_values[ch2_offset] - lut[2][0]).abs() < 1e-6);
        assert!((pair.pixel_values[ch2_offset + PATCH * PATCH] - lut[2][255]).abs() < 1e-6);

        // Last patch (row=9, col=9) covers (126..140, 126..140), which is 100% black padding (0,0,0).
        let last_patch_base = (geo.patches - 1) * PIXEL_WIDTH;
        assert_eq!(pair.position_ids[geo.patches - 1], [9, 9]);
        assert!((pair.pixel_values[last_patch_base] - lut[0][0]).abs() < 1e-6);
        assert!((pair.pixel_values[last_patch_base + PATCH * PATCH] - lut[0][0]).abs() < 1e-6);
        assert!((pair.pixel_values[last_patch_base + ch2_offset + PATCH * PATCH] - lut[2][0]).abs() < 1e-6);

        // Pre-resized content path matches raw path bit-for-bit.
        let pre_resized = processor.process_video_chunk(&[&f0, &f1], geo, None).unwrap();
        assert_eq!(pre_resized.pixel_values, pair.pixel_values);
        assert_eq!(pre_resized.position_ids, pair.position_ids);

        // Odd trailing single frame duplicates [f0, f0] and matches still-image `process` bit-for-bit.
        let odd = processor.process_video_chunk(&[&f0], geo, Some(1)).unwrap();
        let still = processor.process(&[f0]).unwrap();
        assert_eq!(odd.pixel_values, still.pixel_values);
        assert_eq!(odd.position_ids, still.position_ids);
        assert_eq!(odd.cu_seqlens, still.cu_seqlens);
    }

    #[test]
    fn video_chunk_raw_and_decoded_paths_match_on_multi_chunk_clamp() {
        use crate::frontend::images::video::{VideoFramingKind, VideoInputSettings};

        let limits = ImageLimits {
            max_patches_per_image: 32_768,
            max_total_patches: 128_000,
            patches_per_feature: 4,
            ..ImageLimits::default()
        };
        let video_settings = VideoInputSettings {
            temporal_patch_size: 2,
            chunk_frames: 2,
            fps: 2.0,
            min_frames: 2,
            max_frames: 2048,
            min_pixels: 16 * 2 * FACTOR * FACTOR,
            max_pixels: 240_000 * 2 * FACTOR * FACTOR,
            framing: VideoFramingKind::TimestampedBracketed,
        };
        let processor = ImageProcessor::load(ImageSettings::Glm {}, limits)
            .unwrap()
            .with_video_settings(Some(video_settings))
            .unwrap();

        // 100x100 across chunk_count=10 (aligned_frames=20):
        // 20 * 100 * 100 = 200,000 >= min_pixels (25,088), so scale clamps to 1.0 and content stays
        // 100x100 with 12 px right/bottom black padding inside the 112x112 canvas.
        let chunk_count = 10usize;
        let clip_geo = processor.video_clip_geometry(100, 100, chunk_count).unwrap();
        assert_eq!((clip_geo.width, clip_geo.height), (112, 112));
        let chunk_geo = processor.video_chunk_geometry(100, 100, chunk_count).unwrap();
        assert_eq!((chunk_geo.width, chunk_geo.height), (112, 112));
        assert_eq!(chunk_geo.grid_thw, [1, 8, 8]);

        let target = processor
            .video_frame_target_size(100, 100, chunk_geo, chunk_count)
            .unwrap();
        assert_eq!(target, (100, 100));

        let pattern_frame = |frame_idx: usize| {
            let pixels = (0..100usize)
                .flat_map(|y| {
                    (0..100usize).flat_map(move |x| {
                        [
                            (x * 7 + frame_idx * 19 + 5) as u8,
                            (y * 11 + frame_idx * 23 + 9) as u8,
                            (x + y * 3 + frame_idx * 29 + 13) as u8,
                        ]
                    })
                })
                .collect();
            RgbImage::new(100, 100, pixels).unwrap()
        };
        let f0 = pattern_frame(0);
        let f1 = pattern_frame(1);

        let raw = processor
            .process_video_chunk(&[&f0, &f1], chunk_geo, Some(chunk_count))
            .unwrap();
        let decoded = processor
            .process_video_chunk(&[&f0, &f1], chunk_geo, None)
            .unwrap();
        assert_eq!(raw.pixel_values, decoded.pixel_values);
        assert_eq!(raw.position_ids, decoded.position_ids);
        assert_eq!(raw.cu_seqlens, decoded.cu_seqlens);

        // Verify the clip-wide clamp differs from a 1-chunk upscale (2 * 100 * 100 < 25,088 -> scale 1.12).
        let single_chunk = processor
            .process_video_chunk(&[&f0, &f1], chunk_geo, Some(1))
            .unwrap();
        assert_ne!(raw.pixel_values, single_chunk.pixel_values);

        // Bottom-right corner pixel (111, 111) inside patch (row=7, col=7) is black padding (0,0,0).
        let lut = normalized_lut();
        let last_patch_base = (chunk_geo.patches - 1) * PIXEL_WIDTH;
        let corner_in_patch = 13 * PATCH + 13;
        assert_eq!(raw.pixel_values[last_patch_base + corner_in_patch], lut[0][0]);
        assert_eq!(
            raw.pixel_values[last_patch_base + PATCH * PATCH + corner_in_patch],
            lut[0][0]
        );
    }
}
