/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Area-bounded resizing and spatially grouped RGB patch packing.

use super::*;

#[derive(Clone, Copy)]
pub(super) enum Normalization {
    Symmetric,
    Channel { mean: [f32; 3], std: [f32; 3] },
    ScaledChannel { mean: [f32; 3], std: [f32; 3] },
}

#[derive(Clone)]
pub(super) struct PatchProcessor {
    pub(super) limits: ImageLimits,
    pub(super) patch_size: usize,
    pub(super) min_pixels: usize,
    pub(super) max_pixels: usize,
    pub(super) normalization: Normalization,
    pub(super) resize: fn(&RgbImage, usize, usize) -> Vec<u8>,
}

pub(super) fn compute_geometry(
    limits: ImageLimits,
    patch_size: usize,
    width: usize,
    height: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<ImageGeometry> {
    check_input_extent(limits, width, height)?;
    if width.max(height) as f64 / width.min(height) as f64 > 200.0 {
        return Err(Error::frontend(FrontendError::Input(Failure::new(
            "image aspect ratio exceeds 200",
        ))));
    }
    let factor = (patch_size * MERGE) as f64;
    let (h, w) = (height as f64, width as f64);
    let mut target_h = ((h / factor).round_ties_even() * factor).max(factor);
    let mut target_w = ((w / factor).round_ties_even() * factor).max(factor);
    if target_h * target_w > max_pixels as f64 {
        let beta = (h * w / max_pixels as f64).sqrt();
        target_h = ((h / beta / factor).floor() * factor).max(factor);
        target_w = ((w / beta / factor).floor() * factor).max(factor);
    } else if target_h * target_w < min_pixels as f64 {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        target_h = (h * beta / factor).ceil() * factor;
        target_w = (w * beta / factor).ceil() * factor;
    }
    let (height, width) = (target_h as usize, target_w as usize);
    let patches = height / patch_size * (width / patch_size);
    check_image_patches(limits, patches)?;
    Ok(ImageGeometry {
        height,
        width,
        grid_thw: [
            1,
            (height / patch_size) as i64,
            (width / patch_size) as i64,
        ],
        patches,
        tokens: patches / (MERGE * MERGE),
    })
}

impl PatchProcessor {
    pub(super) fn pixel_width(&self) -> usize {
        3 * 2 * self.patch_size * self.patch_size
    }

    pub fn geometry(&self, width: usize, height: usize) -> Result<ImageGeometry> {
        self.geometry_with_bounds(width, height, self.min_pixels, self.max_pixels)
    }

    pub fn geometry_with_bounds(
        &self,
        width: usize,
        height: usize,
        min_pixels: usize,
        max_pixels: usize,
    ) -> Result<ImageGeometry> {
        compute_geometry(self.limits, self.patch_size, width, height, min_pixels, max_pixels)
    }

    fn normalized_lut(&self) -> [Vec<f32>; 3] {
        std::array::from_fn(|channel| {
            (0..256)
                .map(|value| match self.normalization {
                    Normalization::Symmetric => (value as f32 - 127.5) / 127.5,
                    Normalization::ScaledChannel { mean, std } => {
                        (value as f32 - mean[channel] * 255.) / (std[channel] * 255.)
                    }
                    Normalization::Channel { mean, std } => {
                        (value as f32 * (1.0 / 255.0) - mean[channel]) / std[channel]
                    }
                })
                .collect()
        })
    }

    fn pack_pair_into(
        &self,
        first_pixels: &[u8],
        second_pixels: &[u8],
        width: usize,
        height: usize,
        normalized: &[Vec<f32>; 3],
        position_ids: &mut Vec<[i64; 2]>,
        pixel_values: &mut Vec<f32>,
    ) {
        let grid_h = height / self.patch_size;
        let grid_w = width / self.patch_size;
        for by in 0..grid_h / MERGE {
            for bx in 0..grid_w / MERGE {
                for dy in 0..MERGE {
                    for dx in 0..MERGE {
                        let (row, col) = (by * MERGE + dy, bx * MERGE + dx);
                        position_ids.push([row as i64, col as i64]);
                        for channel in 0..3 {
                            for slice in [first_pixels, second_pixels] {
                                for y in 0..self.patch_size {
                                    for x in 0..self.patch_size {
                                        let byte = slice[((row * self.patch_size + y) * width
                                            + col * self.patch_size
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

    /// Pack a single temporal pair of RGB frames into `[grid_h * grid_w, pixel_width]` patches
    /// at the target `geometry`. Frames already matching `(geometry.width, geometry.height)` are
    /// read directly without reallocating or re-filtering; identical frame pointers reuse one resize.
    pub fn process_frame_pair(
        &self,
        first: &RgbImage,
        second: &RgbImage,
        geometry: ImageGeometry,
    ) -> Result<ProcessedImages> {
        use std::borrow::Cow;
        if first.width != second.width || first.height != second.height {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "video frame pair dimensions must match",
            ))));
        }
        let factor = self.patch_size * MERGE;
        if geometry.grid_thw[0] != 1
            || geometry.width == 0
            || geometry.height == 0
            || !geometry.width.is_multiple_of(factor)
            || !geometry.height.is_multiple_of(factor)
            || geometry.grid_thw[1] != (geometry.height / self.patch_size) as i64
            || geometry.grid_thw[2] != (geometry.width / self.patch_size) as i64
            || geometry.patches != (geometry.height / self.patch_size) * (geometry.width / self.patch_size)
            || geometry.tokens != geometry.patches / (MERGE * MERGE)
        {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "video pair geometry does not match patch grid",
            ))));
        }
        check_image_patches(self.limits, geometry.patches)?;
        self.limits.check_batch(1, geometry.patches)?;
        let pixel_width = self.pixel_width();
        let mut result = ProcessedImages {
            pixel_values: Vec::with_capacity(
                geometry.patches.checked_mul(pixel_width).ok_or(
                    Error::frontend(FrontendError::Input(Failure::new(
                        "patch buffer extent overflow",
                    ))),
                )?,
            ),
            geometry: vec![geometry],
            position_ids: Vec::with_capacity(geometry.patches),
            interpolation_indices: Vec::new(),
            interpolation_weights: Vec::new(),
            cu_seqlens: vec![0, geometry.patches as i32],
            precomputed_features: None,
        };
        result.reserve_outputs(geometry.patches, pixel_width, false, 1, 2)?;
        let normalized = self.normalized_lut();
        let first_pixels = if first.width == geometry.width && first.height == geometry.height {
            Cow::Borrowed(first.pixels())
        } else {
            Cow::Owned((self.resize)(first, geometry.width, geometry.height))
        };
        let second_pixels = if std::ptr::eq(first, second) {
            Cow::Borrowed(first_pixels.as_ref())
        } else if second.width == geometry.width && second.height == geometry.height {
            Cow::Borrowed(second.pixels())
        } else {
            Cow::Owned((self.resize)(second, geometry.width, geometry.height))
        };
        self.pack_pair_into(
            first_pixels.as_ref(),
            second_pixels.as_ref(),
            geometry.width,
            geometry.height,
            &normalized,
            &mut result.position_ids,
            &mut result.pixel_values,
        );
        Ok(result)
    }

    pub fn resized_rgb(&self, image: &RgbImage) -> Result<(ImageGeometry, Vec<u8>)> {
        let geometry = self.geometry(image.width, image.height)?;
        Ok((
            geometry,
            (self.resize)(image, geometry.width, geometry.height),
        ))
    }

    pub fn process(&self, images: &[RgbImage]) -> Result<ProcessedImages> {
        self.limits.check_batch(images.len(), 0)?;
        let geometry: Vec<_> = images
            .iter()
            .map(|image| self.geometry(image.width, image.height))
            .collect::<Result<_>>()?;
        let total: usize = geometry
            .iter()
            .try_fold(0usize, |sum, image| sum.checked_add(image.patches))
            .ok_or_else(|| {
                Error::frontend(FrontendError::Input(Failure::new("patch count overflow")))
            })?;
        self.limits.check_batch(images.len(), total)?;
        let pixel_width = self.pixel_width();
        let mut result = ProcessedImages {
            pixel_values: Vec::with_capacity(
                total
                    .checked_mul(pixel_width)
                    .ok_or(Error::frontend(FrontendError::Input(Failure::new(
                        "patch buffer extent overflow",
                    ))))?,
            ),
            geometry,
            position_ids: Vec::with_capacity(total),
            interpolation_indices: Vec::new(),
            interpolation_weights: Vec::new(),
            cu_seqlens: vec![0],
            precomputed_features: None,
        };
        result.reserve_outputs(total, pixel_width, false, images.len(), images.len() + 1)?;
        let normalized = self.normalized_lut();
        for (image, geometry) in images.iter().zip(&result.geometry) {
            let pixels = (self.resize)(image, geometry.width, geometry.height);
            self.pack_pair_into(
                &pixels,
                &pixels,
                geometry.width,
                geometry.height,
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
}
