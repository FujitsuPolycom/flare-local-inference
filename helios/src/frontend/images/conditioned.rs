/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Per-image prompt descriptions and reconstructible CPU preparation inputs.

use super::{ImageGeometry, ImageProcessor, ProcessedImages, RgbImage};
use crate::Result;
use std::{
    collections::VecDeque,
    ops::Range,
    sync::{Arc, Mutex},
};

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ImageDescription {
    pub identity: [u8; 32],
    pub width: usize,
    pub height: usize,
    pub geometry: ImageGeometry,
    /// Per-chunk timestamps in milliseconds for video inputs; empty for still images.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub video_chunk_timestamps_ms: Vec<u64>,
    /// Per-chunk semantic identities for video inputs; empty for still images.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub video_chunk_identities: Vec<[u8; 32]>,
}

impl ImageDescription {
    pub fn width(&self) -> usize {
        self.width
    }
    pub fn height(&self) -> usize {
        self.height
    }
    pub fn is_video(&self) -> bool {
        !self.video_chunk_identities.is_empty()
            || !self.video_chunk_timestamps_ms.is_empty()
            || self.geometry.grid_thw[0] > 1
    }
    pub fn encode(&self) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(self).map_err(|e| e.to_string())?)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        Ok(serde_json::from_slice(bytes).map_err(|e| e.to_string())?)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageEncoding {
    Png,
    Jpeg,
    Webp,
    Gif,
}

#[derive(Debug)]
pub(super) struct DecodedBudget {
    pub(super) capacity: u64,
    pub(super) used: std::sync::atomic::AtomicU64,
}
impl DecodedBudget {
    pub(super) fn new(capacity: u64) -> Self {
        Self {
            capacity,
            used: std::sync::atomic::AtomicU64::new(0),
        }
    }
    fn available(&self) -> u64 {
        self.capacity
            .saturating_sub(self.used.load(std::sync::atomic::Ordering::Relaxed))
    }
    fn reserve(self: &Arc<Self>, bytes: u64) -> Option<DecodedLease> {
        use std::sync::atomic::Ordering::Relaxed;
        self.used
            .fetch_update(Relaxed, Relaxed, |used| {
                used.checked_add(bytes)
                    .filter(|total| *total <= self.capacity)
            })
            .ok()?;
        Some(DecodedLease {
            budget: self.clone(),
            bytes,
        })
    }
}
#[derive(Debug)]
struct DecodedLease {
    budget: Arc<DecodedBudget>,
    bytes: u64,
}
impl Drop for DecodedLease {
    fn drop(&mut self) {
        self.budget
            .used
            .fetch_sub(self.bytes, std::sync::atomic::Ordering::Relaxed);
    }
}
#[derive(Debug)]
pub struct RetainedDecoded {
    image: Arc<RgbImage>,
    _lease: Option<DecodedLease>,
}

/// Heap byte capacity retained by an `RgbImage` across its RGB, alpha, and CMYK buffers.
fn rgb_image_retained_bytes(image: &RgbImage) -> Option<u64> {
    let bytes = image
        .pixels
        .capacity()
        .checked_add(image.alpha.as_ref().map_or(0, Vec::capacity))?
        .checked_add(image.cmyk.as_ref().map_or(0, Vec::capacity))?;
    u64::try_from(bytes).ok()
}

fn reserve_frame_group(
    budget: &Arc<DecodedBudget>,
    frames: Vec<Arc<RgbImage>>,
) -> Option<Vec<RetainedDecoded>> {
    let mut retained = Vec::with_capacity(frames.len());
    for image in frames {
        let bytes = rgb_image_retained_bytes(&image)?;
        let lease = budget.reserve(bytes)?;
        retained.push(RetainedDecoded {
            image,
            _lease: Some(lease),
        });
    }
    Some(retained)
}

const MAX_REFILL_WINDOW_FRAMES: usize = 64;

/// Size a `decode_video_mp4_window` refill from remaining free `DecodedBudget` capacity so
/// contended requests decode only the `needed` frames for the active chunk rather than decoding
/// and discarding lookahead frames that cannot be retained.
fn refill_window_len(
    avail_bytes: u64,
    frame_bytes: u64,
    needed: usize,
    remaining: usize,
    chunk_frames: usize,
) -> usize {
    let align = chunk_frames.max(1);
    let after = remaining.saturating_sub(needed);
    let max_extra = MAX_REFILL_WINDOW_FRAMES.saturating_sub(needed).min(after);
    let fit = usize::try_from(avail_bytes / frame_bytes.max(1)).unwrap_or(usize::MAX);
    let extra = if fit >= max_extra {
        if max_extra < after {
            (max_extra / align) * align
        } else {
            max_extra
        }
    } else {
        (fit / align) * align
    };
    needed
        .saturating_add(extra)
        .min(remaining)
        .max(needed.min(remaining))
}

#[derive(Debug)]
pub struct VideoClipSource {
    mp4_bytes: Arc<[u8]>,
    frame_count: usize,
    src_width: usize,
    src_height: usize,
    target_width: usize,
    target_height: usize,
    chunk_frames: usize,
    seek_plan: Arc<super::video::VideoSeekPlan>,
    /// Lazily filled sliding window of resized RGB8 frames bounded by `DecodedBudget`.
    window: Mutex<VecDeque<(usize, RetainedDecoded)>>,
}

impl VideoClipSource {
    pub fn frame_count(&self) -> usize {
        self.frame_count
    }

    pub fn chunk_frames(&self) -> usize {
        self.chunk_frames
    }

    /// Create an independent sliding window over the same immutable MP4 payload and seek plan.
    pub fn fork_window(&self) -> Self {
        Self {
            mp4_bytes: self.mp4_bytes.clone(),
            frame_count: self.frame_count,
            src_width: self.src_width,
            src_height: self.src_height,
            target_width: self.target_width,
            target_height: self.target_height,
            chunk_frames: self.chunk_frames,
            seek_plan: self.seek_plan.clone(),
            window: Mutex::new(VecDeque::new()),
        }
    }

    pub fn release_all(&self) {
        self.window.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    pub fn release_range(&self, range: &Range<usize>) {
        self.window
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|(index, _)| !range.contains(index));
    }

    fn first_cached_from(&self, from: usize) -> Option<usize> {
        self.window
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter_map(|(index, _)| (*index >= from).then_some(*index))
            .min()
    }

    fn take_range(&self, range: &Range<usize>) -> Option<Vec<RetainedDecoded>> {
        let mut window = self.window.lock().unwrap_or_else(|e| e.into_inner());
        let expected = range.end.saturating_sub(range.start);
        if window.len() < expected {
            return None;
        }
        // Fast path: sequential chunk sits at the head of the sliding window.
        let at_front = window
            .iter()
            .take(expected)
            .enumerate()
            .all(|(offset, (idx, _))| *idx == range.start + offset);
        if at_front {
            let mut frames = Vec::with_capacity(expected);
            for _ in 0..expected {
                if let Some((_, retained)) = window.pop_front() {
                    frames.push(retained);
                }
            }
            return Some(frames);
        }
        let all_present = range
            .clone()
            .all(|target| window.iter().any(|(idx, _)| *idx == target));
        if !all_present {
            return None;
        }
        let mut frames = Vec::with_capacity(expected);
        for target in range.clone() {
            let pos = window.iter().position(|(idx, _)| *idx == target)?;
            frames.push(window.remove(pos)?.1);
        }
        Some(frames)
    }
}

#[derive(Clone, Debug)]
pub enum ImageSource {
    Decoded(Arc<RgbImage>),
    Encoded {
        encoding: ImageEncoding,
        bytes: Arc<[u8]>,
        decoded: Arc<Mutex<Option<RetainedDecoded>>>,
    },
    /// Metadata-probed video clip source held between admission and per-chunk splitting.
    VideoClip(Arc<VideoClipSource>),
    /// One temporal chunk of video frames referencing a shared `VideoClipSource` without cloning pixels.
    VideoChunk {
        clip: Arc<VideoClipSource>,
        frame_range: Range<usize>,
    },
}

impl ImageSource {
    pub fn release_decoded(&self) {
        match self {
            Self::Encoded { decoded, .. } => {
                decoded.lock().unwrap_or_else(|e| e.into_inner()).take();
            }
            Self::VideoClip(clip) => clip.release_all(),
            Self::VideoChunk { clip, frame_range } => clip.release_range(frame_range),
            Self::Decoded(_) => {}
        }
    }
}

#[derive(Clone, Debug)]
pub struct ImageInput {
    pub description: ImageDescription,
    pub source: ImageSource,
}

#[derive(Clone)]
pub struct PreparedImageInput {
    pub identity: [u8; 32],
    pub token_span: Range<usize>,
    pub feature_range: Range<usize>,
    pub geometry: ImageGeometry,
    pub source: ImageSource,
    processor: Arc<ImageProcessor>,
}

impl std::fmt::Debug for PreparedImageInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedImageInput")
            .field("identity", &self.identity)
            .field("token_span", &self.token_span)
            .field("feature_range", &self.feature_range)
            .field("geometry", &self.geometry)
            .finish()
    }
}

impl PreparedImageInput {
    pub fn new(
        input: ImageInput,
        token_span: Range<usize>,
        feature_range: Range<usize>,
        processor: Arc<ImageProcessor>,
    ) -> Self {
        Self {
            identity: input.description.identity,
            geometry: input.description.geometry,
            token_span,
            feature_range,
            source: input.source,
            processor,
        }
    }

    #[cfg(feature = "server")]
    pub(crate) fn conditioned_input(&self) -> crate::scheduler::ConditionedInput {
        crate::scheduler::ConditionedInput {
            token_span: self.token_span.clone(),
            feature_range: self.feature_range.clone(),
            patches: self.geometry.patches,
        }
    }

    /// Decouple mutable `VideoClipSource` sliding windows across cloned `PreparedImageInput`
    /// lists (such as `n > 1` multi-choice requests) while preserving shared immutable MP4 bytes
    /// and seek plans and keeping chunks from the same clip within a choice linked to one window.
    pub fn fork_video_clip_windows(inputs: &mut [Self]) {
        let mut forks: std::collections::HashMap<
            *const VideoClipSource,
            (Arc<VideoClipSource>, Arc<VideoClipSource>),
        > = std::collections::HashMap::new();
        for input in inputs {
            match &mut input.source {
                ImageSource::VideoChunk { clip, .. } | ImageSource::VideoClip(clip) => {
                    let key = Arc::as_ptr(clip);
                    let forked = forks
                        .entry(key)
                        .or_insert_with(|| (clip.clone(), Arc::new(clip.fork_window())))
                        .1
                        .clone();
                    *clip = forked;
                }
                ImageSource::Decoded(_) | ImageSource::Encoded { .. } => {}
            }
        }
    }

    #[cfg(feature = "server")]
    fn materialize_with_store(
        &self,
        store: Option<&flare_selene::input::InputStore>,
        key: [u8; 32],
        metadata: &'static [u8],
        validate: impl Fn(&ProcessedImages) -> bool,
        produce: impl FnOnce() -> Result<ProcessedImages>,
    ) -> Result<ProcessedImages> {
        if let Some(record) = store.and_then(|s| s.get_blocking(key, true)) {
            if let Some(bytes) = &record.payload
                && let Ok(images) = ProcessedImages::decode(bytes)
                && validate(&images)
            {
                self.release_decoded();
                return Ok(images);
            }
            if let Some(store) = store {
                store.invalidate(key);
            }
        }
        let images = produce()?;
        if let Some(store) = store {
            let bytes = images
                .encoded_len()?
                .checked_add(metadata.len())
                .ok_or("prepared image record extent overflows")?;
            store.insert_with(key, bytes as u64, || {
                Ok(flare_selene::input::PreparedInputRecord {
                    metadata: Arc::from(metadata),
                    payload: Some(Arc::new(images.encode()?)),
                })
            })?;
        }
        Ok(images)
    }

    #[cfg(feature = "server")]
    pub fn materialize_cached(
        &self,
        store: Option<&flare_selene::input::InputStore>,
    ) -> Result<ProcessedImages> {
        self.materialize_with_store(
            store,
            self.identity,
            b"flare-prepared-image-v1",
            |images| self.valid_processed(images),
            || self.materialize(),
        )
    }

    fn valid_processed(&self, images: &ProcessedImages) -> bool {
        use super::Profile;
        let pixel_width = self.processor.patch_features();
        let patches = self.geometry.patches;
        let interpolation = matches!(
            self.processor.profile,
            Profile::Qwen(_) | Profile::Moonvit | Profile::Step | Profile::Radio | Profile::PaddedGrid
        );
        let sequences = if matches!(self.processor.profile, Profile::Step) {
            let local = self.geometry.grid_thw[1] * self.geometry.grid_thw[2];
            (0..=local)
                .map(|i| (i * 1296) as i32)
                .chain(std::iter::once(patches as i32))
                .collect::<Vec<_>>()
        } else if matches!(
            self.processor.profile,
            Profile::DeepSeek4 | Profile::DeepseekRowMajor(_)
        ) {
            vec![
                0,
                (self.geometry.grid_thw[1] * self.geometry.grid_thw[2]) as i32,
            ]
        } else if matches!(self.processor.profile, Profile::PaddedGrid) {
            vec![0, patches as i32 + 1]
        } else {
            vec![0, patches as i32]
        };
        images.geometry.as_slice() == [self.geometry]
            && images.precomputed_features.is_none()
            && images.pixel_values.len() == patches * pixel_width
            && images.position_ids.len() == patches
            && images.interpolation_indices.len() == if interpolation { patches } else { 0 }
            && images.interpolation_weights.len() == if interpolation { patches } else { 0 }
            && images.cu_seqlens == sequences
    }

    fn offloaded_cache_identity(&self, hidden_dim: usize, endpoint: &str) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        hash.update(b"flare-offloaded-vision-v1\0");
        hash.update(self.identity);
        hash.update((hidden_dim as u64).to_le_bytes());
        hash.update((endpoint.len() as u64).to_le_bytes());
        hash.update(endpoint.as_bytes());
        hash.finalize().into()
    }

    fn valid_offloaded(&self, images: &ProcessedImages, hidden_dim: usize) -> bool {
        let Some(expected_bytes) = self
            .geometry
            .tokens
            .checked_mul(hidden_dim)
            .and_then(|v| v.checked_mul(2))
        else {
            return false;
        };
        images.geometry.as_slice() == [self.geometry]
            && images.pixel_values.is_empty()
            && images.position_ids.is_empty()
            && images.interpolation_indices.is_empty()
            && images.interpolation_weights.is_empty()
            && images.cu_seqlens.is_empty()
            && images.precomputed_features.as_deref().is_some_and(|bytes| {
                bytes.len() == expected_bytes
                    && bytes.len() <= super::vision_sidecar::MAX_RESPONSE_BYTES
                    && super::vision_sidecar::bf16_all_finite(bytes)
            })
    }

    fn load_still_image(&self) -> Result<RetainedDecoded> {
        let image = match &self.source {
            ImageSource::Decoded(image) => RetainedDecoded {
                image: image.clone(),
                _lease: None,
            },
            ImageSource::Encoded {
                encoding,
                bytes,
                decoded,
            } => {
                let retained = decoded.lock().unwrap().take();
                match retained {
                    Some(image) => image,
                    None => RetainedDecoded {
                        image: Arc::new(self.processor.decode_encoded(*encoding, bytes)?),
                        _lease: None,
                    },
                }
            }
            ImageSource::VideoChunk { .. } | ImageSource::VideoClip(_) => {
                return Err(crate::Error::admission(
                    crate::AdmissionError::Invalid,
                    "offloaded vision sidecar does not support video inputs",
                ));
            }
        };
        if self.processor.semantic_identity(&image.image) != self.identity {
            return Err("image source differs from its prompt description".into());
        }
        Ok(image)
    }

    #[cfg(feature = "server")]
    pub(crate) fn materialize_offloaded_cached(
        &self,
        store: Option<&flare_selene::input::InputStore>,
        hidden_dim: usize,
        client: &mut super::vision_sidecar::VisionSidecarClient,
        stop: &std::sync::atomic::AtomicBool,
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<ProcessedImages> {
        let key = self.offloaded_cache_identity(hidden_dim, client.endpoint());
        self.materialize_with_store(
            store,
            key,
            b"flare-prepared-image-v2",
            |images| self.valid_offloaded(images, hidden_dim),
            || self.materialize_offloaded(hidden_dim, client, stop, cancelled),
        )
    }

    fn materialize_offloaded(
        &self,
        hidden_dim: usize,
        client: &mut super::vision_sidecar::VisionSidecarClient,
        stop: &std::sync::atomic::AtomicBool,
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<ProcessedImages> {
        let image = self.load_still_image()?;
        let (geometry, rgb) = self.processor.resized_rgb(&image.image)?;
        drop(image);
        if geometry != self.geometry {
            return Err("resized image geometry differs from its prompt description".into());
        }
        let height = u32::try_from(geometry.height)
            .map_err(|_| crate::Error::from("resized image height exceeds u32"))?;
        let width = u32::try_from(geometry.width)
            .map_err(|_| crate::Error::from("resized image width exceeds u32"))?;
        let features = client
            .encode_rgb8(&rgb, height, width, stop, cancelled)
            .map_err(|err| {
                crate::Error::admission(crate::AdmissionError::Unavailable, err.to_string())
            })?;
        drop(rgb);
        if features.header.num_tokens as usize != geometry.tokens
            || features.header.hidden_dim as usize != hidden_dim
        {
            return Err(crate::Error::admission(
                crate::AdmissionError::Unavailable,
                format!(
                    "vision sidecar returned {}x{} features; core expects {}x{}",
                    features.header.num_tokens,
                    features.header.hidden_dim,
                    geometry.tokens,
                    hidden_dim
                ),
            ));
        }
        self.processor.record_prepared();
        Ok(ProcessedImages {
            geometry: vec![geometry],
            precomputed_features: Some(features.bf16_bytes),
            ..Default::default()
        })
    }

    pub fn release_decoded(&self) {
        self.source.release_decoded();
    }

    fn retain_lookahead_frames(
        &self,
        clip: &VideoClipSource,
        start_index: usize,
        mut frames: impl Iterator<Item = Arc<RgbImage>>,
    ) {
        let mut next_idx = start_index;
        let mut retained_entries = Vec::new();
        while next_idx < clip.frame_count {
            let group_len = clip.chunk_frames.min(clip.frame_count - next_idx);
            let mut group = Vec::with_capacity(group_len);
            for _ in 0..group_len {
                let Some(img) = frames.next() else {
                    break;
                };
                group.push(img);
            }
            if group.len() < group_len {
                break;
            }
            if let Some(retained) = reserve_frame_group(&self.processor.decoded_budget, group) {
                for img in retained {
                    retained_entries.push((next_idx, img));
                    next_idx += 1;
                }
            } else {
                break;
            }
        }
        if !retained_entries.is_empty() {
            let mut window = clip.window.lock().unwrap_or_else(|e| e.into_inner());
            for (idx, retained) in retained_entries {
                if !window.iter().any(|(existing, _)| *existing == idx) {
                    window.push_back((idx, retained));
                }
            }
            window.make_contiguous().sort_by_key(|(idx, _)| *idx);
        }
    }

    pub fn materialize(&self) -> Result<ProcessedImages> {
        if let ImageSource::VideoChunk { clip, frame_range } = &self.source {
            if frame_range.is_empty() || frame_range.end > clip.frame_count {
                return Err("video chunk frame range out of bounds".into());
            }
            let retained_chunk = if let Some(hit) = clip.take_range(frame_range) {
                hit
            } else {
                // Drop only stale prefix (and any partial overlap inside `frame_range`) so future
                // lookahead frames at or past `frame_range.end` survive retries and are not
                // re-decoded.
                clip.release_range(&(0..frame_range.end));
                let needed = frame_range.len();
                let stop_at = clip
                    .first_cached_from(frame_range.end)
                    .unwrap_or(clip.frame_count);
                let remaining = stop_at.saturating_sub(frame_range.start).max(needed);
                let frame_bytes = (clip.target_width * clip.target_height * 3).max(1) as u64;
                let window_len = refill_window_len(
                    self.processor.decoded_budget.available(),
                    frame_bytes,
                    needed,
                    remaining,
                    clip.chunk_frames,
                );
                let decoded = self.processor.decode_video_mp4_window(
                    &clip.mp4_bytes,
                    &clip.seek_plan,
                    clip.src_width,
                    clip.src_height,
                    clip.target_width,
                    clip.target_height,
                    frame_range.start,
                    needed,
                    window_len,
                )?;
                if decoded.len() < needed {
                    return Err("decoded video window missing required chunk frames".into());
                }
                let mut iter = decoded.into_iter();
                let chunk: Vec<RetainedDecoded> = iter
                    .by_ref()
                    .take(needed)
                    .map(|image| RetainedDecoded {
                        image,
                        _lease: None,
                    })
                    .collect();
                self.retain_lookahead_frames(clip, frame_range.start + needed, iter);
                chunk
            };
            let frame_refs: Vec<&RgbImage> =
                retained_chunk.iter().map(|r| r.image.as_ref()).collect();
            if let Some(frame) = frame_refs
                .iter()
                .find(|frame| (frame.width(), frame.height()) != (clip.target_width, clip.target_height))
            {
                return Err(format!(
                    "decoded video frame dimensions {}x{} differ from expected {}x{}",
                    frame.width(),
                    frame.height(),
                    clip.target_width,
                    clip.target_height
                )
                .into());
            }
            let result = self
                .processor
                .process_video_chunk(&frame_refs, self.geometry, None)?;
            if !self.valid_processed(&result) {
                return Err("video chunk preprocessing differs from its prompt geometry".into());
            }
            return Ok(result);
        }
        if matches!(&self.source, ImageSource::VideoClip(_)) {
            return Err(
                "video clip source must be split into temporal chunks before materialization"
                    .into(),
            );
        }
        let image = self.load_still_image()?;
        let result = self.processor.process_one(&image.image)?;
        if !self.valid_processed(&result) {
            return Err("image preprocessing differs from its prompt geometry".into());
        }
        Ok(result)
    }
}

impl ImageProcessor {
    pub fn encoded_source(
        &self,
        encoding: ImageEncoding,
        bytes: Arc<[u8]>,
        decoded: Option<RgbImage>,
    ) -> ImageSource {
        let decoded = decoded.and_then(|image| {
            let bytes = rgb_image_retained_bytes(&image)?;
            let lease = self.decoded_budget.reserve(bytes)?;
            Some(RetainedDecoded {
                image: Arc::new(image),
                _lease: Some(lease),
            })
        });
        ImageSource::Encoded {
            encoding,
            bytes,
            decoded: Arc::new(Mutex::new(decoded)),
        }
    }

    /// Demux MP4 container metadata without touching NVDEC, computing exact clip geometry,
    /// chunk timestamps, content-addressed chunk identities, and the keyframe seek plan for
    /// lazy windowed decode during `ImagePreparation`.
    pub fn describe_video_mp4(&self, mp4_bytes: Arc<[u8]>) -> Result<ImageInput> {
        use sha2::{Digest, Sha256};

        let cfg = self.video.ok_or_else(|| {
            crate::Error::frontend(crate::FrontendError::Input(crate::Failure::new(
                "prepared model does not support video inputs",
            )))
        })?;
        if mp4_bytes.len() > self.limits.max_encoded_bytes {
            return Err(crate::Error::frontend(crate::FrontendError::Input(
                crate::Failure::new("encoded video exceeds the configured byte limit"),
            )));
        }
        let decoder = self.video_decoder.as_ref().ok_or_else(|| {
            crate::Error::frontend(crate::FrontendError::ImageDecode(crate::Failure::new(
                "hardware NVDEC H.264 video decoding is unavailable on this host",
            )))
        })?;

        let probe = decoder.probe_mp4(&mp4_bytes, &cfg, self.limits, self.video_chunk_timestamp_mode())?;
        let frame_count = probe.seek_plan.keep_indices.len();
        if frame_count == 0 || probe.chunk_timestamps_ms.is_empty() {
            return Err("video clip contains zero frames".into());
        }
        let chunk_count = probe.chunk_timestamps_ms.len();
        if chunk_count != frame_count.div_ceil(cfg.chunk_frames) {
            return Err("video timestamp count does not match sampled frame count".into());
        }
        let geometry = self.video_clip_geometry(probe.width, probe.height, chunk_count)?;
        let (target_width, target_height) =
            self.video_frame_target_size(probe.width, probe.height, geometry, chunk_count)?;
        let mp4_sha256: [u8; 32] = Sha256::digest(&mp4_bytes).into();
        let chunk_identities: Vec<[u8; 32]> = (0..chunk_count)
            .map(|chunk| self.video_chunk_semantic_identity(&mp4_sha256, chunk))
            .collect();
        let identity =
            self.video_clip_semantic_identity(&chunk_identities, &probe.chunk_timestamps_ms);
        let description = ImageDescription {
            identity,
            width: probe.width,
            height: probe.height,
            geometry,
            video_chunk_timestamps_ms: probe.chunk_timestamps_ms,
            video_chunk_identities: chunk_identities,
        };
        let source = ImageSource::VideoClip(Arc::new(VideoClipSource {
            mp4_bytes,
            frame_count,
            src_width: probe.width,
            src_height: probe.height,
            target_width,
            target_height,
            chunk_frames: cfg.chunk_frames,
            seek_plan: Arc::new(probe.seek_plan),
            window: Mutex::new(VecDeque::new()),
        }));
        Ok(ImageInput {
            description,
            source,
        })
    }

    pub fn describe_image(&self, image: &RgbImage) -> Result<ImageDescription> {
        Ok(ImageDescription {
            identity: self.semantic_identity(image),
            width: image.width(),
            height: image.height(),
            geometry: self.geometry(image.width(), image.height())?,
            video_chunk_timestamps_ms: Vec::new(),
            video_chunk_identities: Vec::new(),
        })
    }

    pub fn describe_inputs(&self, inputs: &[ImageDescription]) -> Result<ProcessedImages> {
        self.check_batch(inputs.len(), 0)?;
        let geometry = inputs
            .iter()
            .map(|i| {
                if i.is_video() {
                    let chunks = usize::try_from(i.geometry.grid_thw[0])
                        .map_err(|_| crate::Error::from("invalid video temporal chunk count"))?;
                    self.video_clip_geometry(i.width, i.height, chunks)
                } else {
                    self.geometry(i.width, i.height)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        if geometry.iter().zip(inputs).any(|(g, i)| *g != i.geometry) {
            return Err("image description geometry differs from the preparation profile".into());
        }
        self.check_batch(inputs.len(), geometry.iter().map(|g| g.patches).sum())?;
        Ok(ProcessedImages {
            geometry,
            ..Default::default()
        })
    }

    pub fn decode_encoded(&self, encoding: ImageEncoding, bytes: &[u8]) -> Result<RgbImage> {
        let image = match encoding {
            ImageEncoding::Png => self.decode_png(bytes),
            ImageEncoding::Jpeg => self.decode_jpeg(bytes),
            ImageEncoding::Webp => self.decode_webp(bytes),
            ImageEncoding::Gif => self.decode_gif(bytes),
        }?;
        self.counts
            .decoded
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(image)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::images::{
        DeepseekRowMajorImageSettings, ImageLimits, ImageSettings, MimoImageSettings,
        PatchMergeImageSettings, QwenImageSettings,
    };

    fn settings() -> Vec<ImageSettings> {
        vec![
            ImageSettings::Qwen(QwenImageSettings {
                min_pixels: 65536,
                max_pixels: 16777216,
                position_side: 48,
                image_token_id: 248056,
                video_token_id: 248057, ..Default::default() }),
            ImageSettings::Mimo(MimoImageSettings {
                min_pixels: 65536,
                max_pixels: 16777216,
                image_mean: [0.5; 3],
                image_std: [0.5; 3],
            }),
            ImageSettings::PatchMerge(PatchMergeImageSettings {
                patch_size: 14,
                min_pixels: 3136,
                max_pixels: 451584,
                image_mean: [0.48145466, 0.4578275, 0.40821073],
                image_std: [0.26862954, 0.26130258, 0.27577711],
                image_token: "image".into(),
                start_token: "start".into(),
                end_token: "end".into(),
            }),
            ImageSettings::Deepseek4 {},
            ImageSettings::DeepseekRowMajor(DeepseekRowMajorImageSettings {
                min_pixels: 46656,
                max_tokens: 1024,
                max_width_height_ratio: None,
            }),
            ImageSettings::Moonvit {},
            ImageSettings::Step {},
            ImageSettings::Radio {},
            ImageSettings::Glm {},
            ImageSettings::PaddedGrid {},
            ImageSettings::AreaBudget(crate::frontend::images::AreaBudgetImageSettings {
                patch_size: 16,
                pooling_kernel_size: 3,
                max_soft_tokens: 280,
            }),
        ]
    }

    fn processor(settings: ImageSettings) -> Arc<ImageProcessor> {
        let patches_per_feature = match &settings {
            ImageSettings::AreaBudget(area_budget) => {
                area_budget.pooling_kernel_size * area_budget.pooling_kernel_size
            }
            _ => 1,
        };
        Arc::new(
            ImageProcessor::load(
                settings,
                ImageLimits {
                    max_patches_per_image: 65536,
                    max_total_patches: 65536,
                    patches_per_feature,
                    ..Default::default()
                },
            )
            .unwrap(),
        )
    }

    fn image(width: usize, height: usize, seed: usize) -> RgbImage {
        RgbImage::new(
            width,
            height,
            (0..width * height * 3)
                .map(|i| ((i * 13 + seed) % 256) as u8)
                .collect(),
        )
        .unwrap()
    }

    fn input(
        processor: Arc<ImageProcessor>,
        source: ImageSource,
        description: ImageDescription,
    ) -> PreparedImageInput {
        let tokens = description.geometry.tokens;
        PreparedImageInput::new(
            ImageInput {
                description,
                source,
            },
            3..tokens + 3,
            0..tokens,
            processor,
        )
    }

    fn png(image: &RgbImage) -> Arc<[u8]> {
        let mut bytes = vec![];
        {
            let mut encoder =
                png::Encoder::new(&mut bytes, image.width() as u32, image.height() as u32);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            encoder
                .write_header()
                .unwrap()
                .write_image_data(image.pixels())
                .unwrap();
        }
        bytes.into()
    }

    #[test]
    fn independent_preparation_matches_batches_for_every_profile() {
        for settings in settings() {
            let processor = processor(settings.clone());
            let images = [image(192, 64, 7), image(37, 29, 51)];
            let descriptions = images
                .iter()
                .map(|i| processor.describe_image(i).unwrap())
                .collect::<Vec<_>>();
            let description = processor.describe_inputs(&descriptions).unwrap();
            assert!(description.pixel_values.is_empty(), "{settings:?}");
            assert!(description.position_ids.is_empty(), "{settings:?}");
            assert_eq!(processor.preparation_counts().prepared_images, 0);
            let expected = processor.process(&images).unwrap();
            let mut actual = ProcessedImages::default();
            for (source, description) in images.into_iter().zip(descriptions) {
                assert_eq!(
                    ImageDescription::decode(&description.encode().unwrap()).unwrap(),
                    description
                );
                let prepared = input(
                    processor.clone(),
                    ImageSource::Decoded(Arc::new(source)),
                    description,
                );
                let processed = prepared.materialize().unwrap();
                assert_eq!(
                    processed.pixel_values.capacity(),
                    processed.pixel_values.len()
                );
                assert_eq!(
                    processed.position_ids.capacity(),
                    processed.position_ids.len()
                );
                assert_eq!(
                    processed.interpolation_indices.capacity(),
                    processed.interpolation_indices.len()
                );
                assert_eq!(
                    processed.interpolation_weights.capacity(),
                    processed.interpolation_weights.len()
                );
                assert_eq!(processed.cu_seqlens.capacity(), processed.cu_seqlens.len());
                let encoded = processed.encode().unwrap();
                assert_eq!(encoded.len(), processed.encoded_len().unwrap());
                assert_eq!(encoded.capacity(), encoded.len());
                let decoded = ProcessedImages::decode(&encoded).unwrap();
                assert_eq!(decoded.geometry.capacity(), decoded.geometry.len());
                assert_eq!(decoded.pixel_values.capacity(), decoded.pixel_values.len());
                assert_eq!(decoded.position_ids.capacity(), decoded.position_ids.len());
                assert_eq!(
                    decoded.interpolation_indices.capacity(),
                    decoded.interpolation_indices.len()
                );
                assert_eq!(
                    decoded.interpolation_weights.capacity(),
                    decoded.interpolation_weights.len()
                );
                assert_eq!(decoded.cu_seqlens.capacity(), decoded.cu_seqlens.len());
                assert_eq!(decoded.encode().unwrap(), encoded, "{settings:?}");
                actual.append(processed);
            }
            assert_eq!(actual.geometry, expected.geometry, "{settings:?}");
            assert_eq!(actual.pixel_values, expected.pixel_values, "{settings:?}");
            assert_eq!(actual.position_ids, expected.position_ids, "{settings:?}");
            assert_eq!(
                actual.interpolation_indices, expected.interpolation_indices,
                "{settings:?}"
            );
            assert_eq!(
                actual.interpolation_weights, expected.interpolation_weights,
                "{settings:?}"
            );
            assert_eq!(actual.cu_seqlens, expected.cu_seqlens, "{settings:?}");
            assert_eq!(processor.preparation_counts().prepared_images, 2);
        }
    }

    #[test]
    fn semantic_identity_includes_profile_and_consumed_moonvit_channels() {
        let source = image(37, 29, 7);
        let ids = settings()
            .into_iter()
            .map(|s| processor(s).semantic_identity(&source))
            .collect::<Vec<_>>();
        for (index, id) in ids.iter().enumerate() {
            assert!(!ids[..index].contains(id));
        }
        let moonvit = processor(ImageSettings::Moonvit {});
        let original = moonvit.semantic_identity(&source);
        let mut altered = source.clone();
        altered.alpha = Some(vec![255; 37 * 29]);
        let alpha = moonvit.semantic_identity(&altered);
        assert_ne!(original, alpha);
        altered.alpha.as_mut().unwrap()[0] = 1;
        assert_ne!(alpha, moonvit.semantic_identity(&altered));
        altered = source.clone();
        altered.cmyk = Some(vec![127; 37 * 29 * 4]);
        let cmyk = moonvit.semantic_identity(&altered);
        assert_ne!(original, cmyk);
        altered.cmyk.as_mut().unwrap()[0] = 1;
        assert_ne!(cmyk, moonvit.semantic_identity(&altered));
        altered = source.clone();
        altered.nearest_resize = true;
        assert_ne!(original, moonvit.semantic_identity(&altered));
        let qwen = processor(settings().remove(0));
        assert_eq!(
            qwen.semantic_identity(&source),
            qwen.semantic_identity(&altered)
        );
        let mut config = settings().remove(1);
        let ImageSettings::Mimo(ref mut settings) = config else {
            unreachable!()
        };
        settings.image_mean[0] = 0.25;
        assert_ne!(ids[1], processor(config).semantic_identity(&source));
    }

    #[test]
    fn encoded_source_reconstructs_and_media_type_has_separate_lookup_identity() {
        let processor = processor(ImageSettings::Moonvit {});
        let source = image(37, 29, 7);
        let encoded = png(&source);
        let decoded = processor
            .decode_encoded(ImageEncoding::Png, &encoded)
            .unwrap();
        let description = processor.describe_image(&decoded).unwrap();
        let prepared = input(
            processor.clone(),
            processor.encoded_source(ImageEncoding::Png, encoded.clone(), None),
            description,
        );
        let expected = processor.process_one(&decoded).unwrap();
        assert_eq!(
            prepared.materialize().unwrap().encode().unwrap(),
            expected.encode().unwrap()
        );
        assert_eq!(processor.preparation_counts().decoded_images, 2);
        assert_ne!(
            processor.source_identity(ImageEncoding::Png, &encoded),
            processor.source_identity(ImageEncoding::Jpeg, &encoded)
        );
        assert_ne!(
            processor.source_identity(ImageEncoding::Png, &encoded),
            prepared.identity
        );
        assert!(
            processor
                .decode_encoded(ImageEncoding::Jpeg, &encoded)
                .is_err()
        );
    }

    #[test]
    fn initial_decoded_source_is_consumed_once_and_prefix_coverage_releases_it() {
        let processor = processor(ImageSettings::Moonvit {});
        let source = image(37, 29, 7);
        let bytes = png(&source);
        let description = processor.describe_image(&source).unwrap();
        let prepared = input(
            processor.clone(),
            processor.encoded_source(ImageEncoding::Png, bytes.clone(), Some(source)),
            description.clone(),
        );
        let first = prepared.materialize().unwrap();
        assert_eq!(processor.preparation_counts().decoded_images, 0);
        assert_eq!(
            prepared.materialize().unwrap().encode().unwrap(),
            first.encode().unwrap()
        );
        assert_eq!(processor.preparation_counts().decoded_images, 1);
        let source = image(37, 29, 7);
        let prepared = input(
            processor.clone(),
            processor.encoded_source(ImageEncoding::Png, bytes, Some(source)),
            description,
        );
        prepared.release_decoded();
        assert_eq!(
            prepared.materialize().unwrap().encode().unwrap(),
            first.encode().unwrap()
        );
        assert_eq!(processor.preparation_counts().decoded_images, 2);
    }

    #[test]
    fn decoded_source_retention_is_shared_bounded_and_tracks_live_processing_leases() {
        let processor = Arc::new(
            ImageProcessor::load(
                ImageSettings::Moonvit {},
                ImageLimits {
                    max_input_pixels: 16,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let clone = processor.clone();
        let mut sources = (0..8)
            .map(|seed| {
                let decoded = image(2, 2, seed);
                processor.encoded_source(ImageEncoding::Png, png(&decoded), Some(decoded))
            })
            .collect::<Vec<_>>();
        assert_eq!(clone.preparation_counts().decoded_source_capacity, 128);
        assert_eq!(clone.preparation_counts().decoded_source_bytes, 96);
        let mut oversized = Vec::with_capacity(128);
        oversized.extend_from_slice(&[7; 12]);
        let oversized = RgbImage::new(2, 2, oversized).unwrap();
        let skipped =
            processor.encoded_source(ImageEncoding::Png, png(&oversized), Some(oversized));
        let ImageSource::Encoded { decoded, .. } = &skipped else {
            unreachable!()
        };
        assert!(decoded.lock().unwrap().is_none());
        let selected = sources.pop().unwrap();
        let ImageSource::Encoded { decoded, .. } = &selected else {
            unreachable!()
        };
        let in_use = decoded.lock().unwrap().take().unwrap();
        selected.release_decoded();
        assert_eq!(clone.preparation_counts().decoded_source_bytes, 96);
        drop(sources);
        assert_eq!(clone.preparation_counts().decoded_source_bytes, 12);
        drop(in_use);
        assert_eq!(clone.preparation_counts().decoded_source_bytes, 0);
    }

    #[test]
    fn eight_small_sources_use_one_decode_each_within_shared_budget() {
        let processor = Arc::new(
            ImageProcessor::load(
                ImageSettings::Moonvit {},
                ImageLimits {
                    max_input_pixels: 16,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let inputs = (0..8)
            .map(|seed| {
                let bytes = png(&image(2, 2, seed));
                let decoded = processor
                    .decode_encoded(ImageEncoding::Png, &bytes)
                    .unwrap();
                let description = processor.describe_image(&decoded).unwrap();
                input(
                    processor.clone(),
                    processor.encoded_source(ImageEncoding::Png, bytes, Some(decoded)),
                    description,
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(processor.preparation_counts().decoded_source_bytes, 96);
        for image in inputs {
            image.materialize().unwrap();
        }
        assert_eq!(processor.preparation_counts().decoded_images, 8);
        assert_eq!(processor.preparation_counts().prepared_images, 8);
        assert_eq!(processor.preparation_counts().decoded_source_bytes, 0);
    }

    #[cfg(feature = "server")]
    #[test]
    fn processed_cache_hit_skips_decode_and_patch_preparation() {
        let store = flare_selene::input::InputStore::start(
            64 << 20,
            None,
            flare_selene::input::DiskBudget::new(0, 0),
        )
        .unwrap();
        let processor = processor(ImageSettings::Step {});
        let source = image(192, 64, 7);
        let description = processor.describe_image(&source).unwrap();
        let prepared = input(
            processor.clone(),
            processor.encoded_source(ImageEncoding::Png, png(&source), None),
            description,
        );
        let before = processor.preparation_counts();
        let first = prepared.materialize_cached(Some(&store)).unwrap();
        let cached = processor.preparation_counts();
        assert_eq!(cached.decoded_images, before.decoded_images + 1);
        assert_eq!(cached.prepared_images, before.prepared_images + 1);
        let second = prepared.materialize_cached(Some(&store)).unwrap();
        assert_eq!(second.encode().unwrap(), first.encode().unwrap());
        assert_eq!(processor.preparation_counts(), cached);
        assert_eq!(store.stats().hits, 1);
    }

    #[cfg(feature = "server")]
    #[test]
    fn patch_merge_materializes_and_caches_with_exact_pixel_width() {
        let store = flare_selene::input::InputStore::start(
            64 << 20,
            None,
            flare_selene::input::DiskBudget::new(0, 0),
        )
        .unwrap();
        let processor = processor(ImageSettings::PatchMerge(PatchMergeImageSettings {
            patch_size: 14,
            min_pixels: 3136,
            max_pixels: 451584,
            image_mean: [0.48145466, 0.4578275, 0.40821073],
            image_std: [0.26862954, 0.26130258, 0.27577711],
            image_token: "image".into(),
            start_token: "start".into(),
            end_token: "end".into(),
        }));
        let source = image(56, 56, 7);
        let description = processor.describe_image(&source).unwrap();
        let patches = description.geometry.patches;
        let prepared = input(
            processor.clone(),
            processor.encoded_source(ImageEncoding::Png, png(&source), None),
            description,
        );
        let first = prepared.materialize_cached(Some(&store)).unwrap();
        assert_eq!(first.pixel_values.len(), patches * 1176);
        assert_eq!(first.pixel_values.capacity(), first.pixel_values.len());
        let cached = processor.preparation_counts();
        let second = prepared.materialize_cached(Some(&store)).unwrap();
        assert_eq!(second.pixel_values, first.pixel_values);
        assert_eq!(processor.preparation_counts(), cached);
        assert_eq!(store.stats().hits, 1);
    }

    #[cfg(feature = "server")]
    #[test]
    fn cached_tensor_extents_are_validated_before_use() {
        let store = flare_selene::input::InputStore::start(
            64 << 20,
            None,
            flare_selene::input::DiskBudget::new(0, 0),
        )
        .unwrap();
        let processor = processor(ImageSettings::Moonvit {});
        let source = image(37, 29, 7);
        let description = processor.describe_image(&source).unwrap();
        let prepared = input(
            processor.clone(),
            processor.encoded_source(ImageEncoding::Png, png(&source), None),
            description,
        );
        let mut malformed = processor.process(&[source]).unwrap();
        malformed.position_ids.pop();
        store.insert(
            prepared.identity,
            Arc::new(flare_selene::input::PreparedInputRecord {
                metadata: Arc::from(&b"flare-prepared-image-v1"[..]),
                payload: Some(Arc::new(malformed.encode().unwrap())),
            }),
        );
        let result = prepared.materialize_cached(Some(&store)).unwrap();
        assert_eq!(result.position_ids.len(), prepared.geometry.patches);
        assert_eq!(processor.preparation_counts().decoded_images, 1);
        assert_eq!(processor.preparation_counts().prepared_images, 1);
        let repaired = prepared.materialize_cached(Some(&store)).unwrap();
        assert_eq!(repaired.encode().unwrap(), result.encode().unwrap());
        assert_eq!(processor.preparation_counts().decoded_images, 1);
        assert_eq!(processor.preparation_counts().prepared_images, 1);
    }

    #[test]
    fn malformed_binary_records_cannot_allocate_from_unbounded_counts() {
        let mut bytes = b"FLAREIMG\x01".to_vec();
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(ProcessedImages::decode(&bytes).is_err());
        let valid = ProcessedImages::default().encode().unwrap();
        for end in 0..valid.len() {
            assert!(ProcessedImages::decode(&valid[..end]).is_err());
        }
        let mut trailing = valid.clone();
        trailing.push(0);
        assert!(ProcessedImages::decode(&trailing).is_err());
    }

    #[test]
    fn video_clip_is_lazy_on_admission_and_obeys_decoded_budget_sliding_window() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use crate::frontend::images::video::{
            VideoConfig, VideoDecoder, VideoFramingKind, VideoInputSettings, VideoSeekPlan,
            VideoTrackProbe,
        };

        struct CountingDecoder {
            frames: Vec<Arc<RgbImage>>,
            probe_calls: AtomicUsize,
            window_calls: AtomicUsize,
            window_requests: Mutex<Vec<(usize, usize, usize)>>,
        }
        impl VideoDecoder for CountingDecoder {
            fn probe_mp4(
                &self,
                _: &[u8],
                cfg: &VideoConfig,
                _: ImageLimits,
                timestamp_mode: crate::frontend::images::video::ChunkTimestampMode,
            ) -> Result<VideoTrackProbe> {
                assert_eq!(timestamp_mode, crate::frontend::images::video::ChunkTimestampMode::Midpoint);
                self.probe_calls.fetch_add(1, Ordering::Relaxed);
                let chunk_count = self.frames.len().div_ceil(cfg.chunk_frames);
                Ok(VideoTrackProbe {
                    width: 64,
                    height: 64,
                    chunk_timestamps_ms: (0..chunk_count)
                        .map(|c| (c as u64) * 1000 + 250)
                        .collect(),
                    seek_plan: VideoSeekPlan {
                        sample_count: self.frames.len(),
                        keep_indices: (0..self.frames.len()).collect(),
                        closed_gop_keyframes: vec![0],
                    },
                })
            }
            fn decode_mp4_window(
                &self,
                _: &[u8],
                _: &VideoConfig,
                _: ImageLimits,
                _: &VideoSeekPlan,
                _: usize,
                _: usize,
                _: usize,
                _: usize,
                start_frame: usize,
                min_needed: usize,
                max_keep: usize,
            ) -> Result<Vec<Arc<RgbImage>>> {
                self.window_calls.fetch_add(1, Ordering::Relaxed);
                self.window_requests
                    .lock()
                    .unwrap()
                    .push((start_frame, min_needed, max_keep));
                let end = (start_frame + max_keep).min(self.frames.len());
                Ok(self.frames[start_frame..end].to_vec())
            }
        }

        let frames: Vec<Arc<RgbImage>> = (0..6)
            .map(|seed| Arc::new(image(64, 64, seed * 17)))
            .collect();
        let decoder = Arc::new(CountingDecoder {
            frames: frames.clone(),
            probe_calls: AtomicUsize::new(0),
            window_calls: AtomicUsize::new(0),
            window_requests: Mutex::new(Vec::new()),
        });
        let qwen_settings = QwenImageSettings {
            min_pixels: 4096,
            max_pixels: 65_536,
            position_side: 48,
            image_token_id: 248_056,
            video_token_id: 248_057,
        };
        let video_settings = VideoInputSettings {
            fps: 2.0,
            min_frames: 4,
            max_frames: 768,
            min_pixels: 4096,
            max_pixels: 65_536,
            temporal_patch_size: 2,
            chunk_frames: 2,
            framing: VideoFramingKind::TimestampedBracketed,
        };
        // `max_input_pixels = 5000` -> `source_retention_bytes = 5000 * 8 = 40_000 B`,
        // which fits 3 frames (36_864 B) of 64*64*3 = 12_288 B, so chunk-aligned lookahead
        // retains at most 1 lookahead chunk (2 frames = 24_576 B) per decode window.
        let limits = ImageLimits {
            max_input_pixels: 5000,
            max_patches_per_image: 64,
            max_total_patches: 256,
            patches_per_feature: 4,
            ..Default::default()
        };
        let processor = Arc::new(
            ImageProcessor::load(ImageSettings::Qwen(qwen_settings), limits)
                .unwrap()
                .with_video_settings(Some(video_settings))
                .unwrap()
                .with_video_decoder(decoder.clone()),
        );

        // Admission probes MP4 metadata only: zero NVDEC decode, zero DecodedBudget usage.
        let admitted = processor.describe_video_mp4(Arc::from(&b"mp4"[..])).unwrap();
        assert_eq!(decoder.probe_calls.load(Ordering::Relaxed), 1);
        assert_eq!(decoder.window_calls.load(Ordering::Relaxed), 0);
        assert_eq!(processor.preparation_counts().decoded_source_capacity, 40_000);
        assert_eq!(processor.preparation_counts().decoded_source_bytes, 0);

        let desc = admitted.description;
        assert!(desc.is_video());
        assert_eq!(desc.video_chunk_identities.len(), 3);
        let ImageSource::VideoClip(clip_source) = admitted.source else {
            unreachable!()
        };

        let chunk_geo = ImageGeometry {
            height: 64,
            width: 64,
            grid_thw: [1, 4, 4],
            patches: 16,
            tokens: 4,
        };
        let make_chunk = |clip: &Arc<VideoClipSource>, chunk: usize| {
            PreparedImageInput::new(
                ImageInput {
                    description: ImageDescription {
                        identity: desc.video_chunk_identities[chunk],
                        width: 64,
                        height: 64,
                        geometry: chunk_geo,
                        video_chunk_timestamps_ms: Vec::new(),
                        video_chunk_identities: Vec::new(),
                    },
                    source: ImageSource::VideoChunk {
                        clip: clip.clone(),
                        frame_range: (chunk * 2)..((chunk * 2 + 2).min(clip.frame_count())),
                    },
                },
                0..4,
                0..4,
                processor.clone(),
            )
        };
        let chunk0 = make_chunk(&clip_source, 0);
        let chunk1 = make_chunk(&clip_source, 1);
        let chunk2 = make_chunk(&clip_source, 2);

        // Chunk 0 triggers the first lazy decode window: with 40_000 B free (fits 1 lookahead
        // chunk = 2 frames), window_len = 4 (2 consumed for chunk 0 + 2 retained for chunk 1).
        let out0 = chunk0.materialize().unwrap();
        assert_eq!(out0.geometry, vec![chunk_geo]);
        assert_eq!(decoder.window_calls.load(Ordering::Relaxed), 1);
        assert_eq!(*decoder.window_requests.lock().unwrap(), vec![(0, 2, 4)]);
        assert_eq!(processor.preparation_counts().decoded_source_bytes, 24_576);

        // Chunk 1 hits the sliding window without another NVDEC call and frees its lease.
        let out1 = chunk1.materialize().unwrap();
        assert_eq!(out1.geometry, vec![chunk_geo]);
        assert_eq!(decoder.window_calls.load(Ordering::Relaxed), 1);
        assert_eq!(processor.preparation_counts().decoded_source_bytes, 0);

        // Chunk 2 misses the emptied window and decodes only the remaining 2 frames.
        let out2 = chunk2.materialize().unwrap();
        assert_eq!(out2.geometry, vec![chunk_geo]);
        assert_eq!(decoder.window_calls.load(Ordering::Relaxed), 2);
        assert_eq!(
            *decoder.window_requests.lock().unwrap(),
            vec![(0, 2, 4), (4, 2, 2)]
        );
        assert_eq!(processor.preparation_counts().decoded_source_bytes, 0);

        // Under full DecodedBudget contention, a missing chunk requests ONLY `needed = 2` frames
        // instead of decoding and discarding lookahead frames.
        let blocker = processor.decoded_budget.reserve(40_000).unwrap();
        let chunk0_contended = make_chunk(&clip_source, 0);
        chunk0_contended.materialize().unwrap();
        assert_eq!(
            *decoder.window_requests.lock().unwrap(),
            vec![(0, 2, 4), (4, 2, 2), (0, 2, 2)]
        );
        drop(blocker);

        // Retrying chunk 0 while chunk 1 (frames 2..4) is already cached preserves the future
        // lookahead frames and requests only `needed = 2` frames without re-decoding 2..4.
        chunk0.materialize().unwrap();
        assert_eq!(processor.preparation_counts().decoded_source_bytes, 24_576);
        let reqs_before_retry = decoder.window_requests.lock().unwrap().len();
        chunk0.materialize().unwrap();
        assert_eq!(
            &decoder.window_requests.lock().unwrap()[reqs_before_retry..],
            &[(0, 2, 2)]
        );
        assert_eq!(processor.preparation_counts().decoded_source_bytes, 24_576);
        let calls_before_preserved_hit = decoder.window_calls.load(Ordering::Relaxed);
        chunk1.materialize().unwrap();
        assert_eq!(
            decoder.window_calls.load(Ordering::Relaxed),
            calls_before_preserved_hit
        );
        assert_eq!(processor.preparation_counts().decoded_source_bytes, 0);

        // `release_decoded()` drops retained lookahead frames immediately on prefix-cache hit.
        chunk0.materialize().unwrap();
        assert_eq!(processor.preparation_counts().decoded_source_bytes, 24_576);
        chunk1.release_decoded();
        assert_eq!(processor.preparation_counts().decoded_source_bytes, 0);

        // Decoupled per-choice windows (`fork_video_clip_windows`) prevent n > 1 round-robin
        // thrashing while sharing the underlying immutable MP4 bytes and seek plan.
        let multi_limits = ImageLimits {
            max_input_pixels: 16_000,
            max_patches_per_image: 64,
            max_total_patches: 256,
            patches_per_feature: 4,
            ..Default::default()
        };
        let multi_decoder = Arc::new(CountingDecoder {
            frames: frames.clone(),
            probe_calls: AtomicUsize::new(0),
            window_calls: AtomicUsize::new(0),
            window_requests: Mutex::new(Vec::new()),
        });
        let multi_processor = Arc::new(
            ImageProcessor::load(
                ImageSettings::Qwen(QwenImageSettings {
                    min_pixels: 4096,
                    max_pixels: 65_536,
                    position_side: 48,
                    image_token_id: 248_056,
                    video_token_id: 248_057,
                }),
                multi_limits,
            )
            .unwrap()
            .with_video_settings(Some(video_settings))
            .unwrap()
            .with_video_decoder(multi_decoder.clone()),
        );
        let multi_admitted = multi_processor
            .describe_video_mp4(Arc::from(&b"mp4-multi"[..]))
            .unwrap();
        let ImageSource::VideoClip(choice0_clip) = multi_admitted.source else {
            unreachable!()
        };
        let choice0_chunks: Vec<PreparedImageInput> = (0..3)
            .map(|chunk| {
                PreparedImageInput::new(
                    ImageInput {
                        description: ImageDescription {
                            identity: multi_admitted.description.video_chunk_identities[chunk],
                            width: 64,
                            height: 64,
                            geometry: chunk_geo,
                            video_chunk_timestamps_ms: Vec::new(),
                            video_chunk_identities: Vec::new(),
                        },
                        source: ImageSource::VideoChunk {
                            clip: choice0_clip.clone(),
                            frame_range: (chunk * 2)..((chunk * 2 + 2).min(6)),
                        },
                    },
                    0..4,
                    0..4,
                    multi_processor.clone(),
                )
            })
            .collect();
        let mut choice1_chunks = choice0_chunks.clone();
        PreparedImageInput::fork_video_clip_windows(&mut choice1_chunks);
        // Chunks within choice 1 share one forked clip distinct from choice 0's clip.
        let choice1_clips: Vec<*const VideoClipSource> = choice1_chunks
            .iter()
            .map(|input| match &input.source {
                ImageSource::VideoChunk { clip, .. } => Arc::as_ptr(clip),
                _ => unreachable!(),
            })
            .collect();
        assert_ne!(choice1_clips[0], Arc::as_ptr(&choice0_clip));
        assert_eq!(choice1_clips[0], choice1_clips[1]);
        assert_eq!(choice1_clips[1], choice1_clips[2]);

        // Round-robin chunks 0, 1, 2 across choices 0 and 1: each choice fills one 6-frame
        // window on chunk 0 and hits its own sliding window on chunks 1 and 2 (2 decodes total).
        for chunk in 0..3 {
            choice0_chunks[chunk].materialize().unwrap();
            choice1_chunks[chunk].materialize().unwrap();
        }
        assert_eq!(multi_decoder.window_calls.load(Ordering::Relaxed), 2);
        assert_eq!(
            *multi_decoder.window_requests.lock().unwrap(),
            vec![(0, 2, 6), (0, 2, 6)]
        );
        assert_eq!(multi_processor.preparation_counts().decoded_source_bytes, 0);

        // Cached video chunk skips NVDEC decode on `input_store` hits.
        #[cfg(feature = "server")]
        {
            let store = flare_selene::input::InputStore::start(
                64 << 20,
                None,
                flare_selene::input::DiskBudget::new(0, 0),
            )
            .unwrap();
            let first = chunk2.materialize_cached(Some(&store)).unwrap();
            assert_eq!(first.geometry, vec![chunk_geo]);
            let calls_before_hit = decoder.window_calls.load(Ordering::Relaxed);
            let cached = chunk2.materialize_cached(Some(&store)).unwrap();
            assert_eq!(cached.geometry, vec![chunk_geo]);
            assert_eq!(
                decoder.window_calls.load(Ordering::Relaxed),
                calls_before_hit
            );
            assert_eq!(store.stats().hits, 1);
        }
    }

    #[test]
    fn glm_video_clip_is_lazy_and_decodes_at_pre_pad_content_dimensions() {
        use crate::frontend::images::video::{
            ChunkTimestampMode, VideoConfig, VideoDecoder, VideoFramingKind, VideoInputSettings,
            VideoSeekPlan, VideoTrackProbe, chunk_timestamps_ms_for_mode,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct GlmStubDecoder {
            decode_calls: AtomicUsize,
            requested_target: Mutex<Option<(usize, usize)>>,
        }
        impl VideoDecoder for GlmStubDecoder {
            fn probe_mp4(
                &self,
                _mp4_bytes: &[u8],
                cfg: &VideoConfig,
                _limits: ImageLimits,
                timestamp_mode: ChunkTimestampMode,
            ) -> Result<VideoTrackProbe> {
                assert_eq!(timestamp_mode, ChunkTimestampMode::ChunkStart);
                Ok(VideoTrackProbe {
                    width: 640,
                    height: 360,
                    seek_plan: VideoSeekPlan {
                        sample_count: 4,
                        keep_indices: vec![0, 1, 2, 3],
                        closed_gop_keyframes: vec![0],
                    },
                    chunk_timestamps_ms: chunk_timestamps_ms_for_mode(
                        &[0.0, 0.5, 1.0, 1.5],
                        cfg.chunk_frames,
                        timestamp_mode,
                    ),
                })
            }

            fn decode_mp4_window(
                &self,
                _mp4_bytes: &[u8],
                _cfg: &VideoConfig,
                _limits: ImageLimits,
                _seek_plan: &VideoSeekPlan,
                expected_src_width: usize,
                expected_src_height: usize,
                target_width: usize,
                target_height: usize,
                start_frame: usize,
                _min_needed: usize,
                max_keep: usize,
            ) -> Result<Vec<Arc<RgbImage>>> {
                assert_eq!((expected_src_width, expected_src_height), (640, 360));
                *self.requested_target.lock().unwrap() = Some((target_width, target_height));
                self.decode_calls.fetch_add(1, Ordering::Relaxed);
                let end = (start_frame + max_keep).min(4);
                let mut out = Vec::with_capacity(end - start_frame);
                for idx in start_frame..end {
                    let val = (idx as u8 + 1) * 50;
                    out.push(Arc::new(
                        RgbImage::new(
                            target_width,
                            target_height,
                            vec![val; target_width * target_height * 3],
                        )
                        .unwrap(),
                    ));
                }
                Ok(out)
            }
        }

        let decoder = Arc::new(GlmStubDecoder {
            decode_calls: AtomicUsize::new(0),
            requested_target: Mutex::new(None),
        });
        let video_settings = VideoInputSettings {
            temporal_patch_size: 2,
            chunk_frames: 2,
            fps: 2.0,
            min_frames: 2,
            max_frames: 2048,
            min_pixels: 16 * 2 * 28 * 28,
            max_pixels: 240_000 * 2 * 28 * 28,
            framing: VideoFramingKind::TimestampedBracketed,
        };
        let proc = Arc::new(
            ImageProcessor::load(
                ImageSettings::Glm {},
                ImageLimits {
                    max_patches_per_image: 32_768,
                    max_total_patches: 65_536,
                    patches_per_feature: 4,
                    ..Default::default()
                },
            )
            .unwrap()
            .with_video_settings(Some(video_settings))
            .unwrap()
            .with_video_decoder(decoder.clone()),
        );

        let admitted = proc.describe_video_mp4(Arc::from(&b"glm-mp4"[..])).unwrap();
        assert_eq!(decoder.decode_calls.load(Ordering::Relaxed), 0);
        assert!(admitted.description.is_video());
        assert_eq!((admitted.description.geometry.width, admitted.description.geometry.height), (644, 364));
        assert_eq!(admitted.description.geometry.grid_thw, [2, 26, 46]);
        assert_eq!(admitted.description.video_chunk_timestamps_ms, vec![0, 1000]);
        let chunk_geo = ImageGeometry {
            height: 364,
            width: 644,
            grid_thw: [1, 26, 46],
            patches: 26 * 46,
            tokens: 13 * 23,
        };
        let ImageSource::VideoClip(clip) = admitted.source else {
            panic!("expected VideoClip");
        };
        let chunk0 = PreparedImageInput::new(
            ImageInput {
                description: ImageDescription {
                    identity: admitted.description.video_chunk_identities[0],
                    width: 640,
                    height: 360,
                    geometry: chunk_geo,
                    video_chunk_timestamps_ms: vec![],
                    video_chunk_identities: vec![],
                },
                source: ImageSource::VideoChunk {
                    clip: clip.clone(),
                    frame_range: 0..2,
                },
            },
            0..chunk_geo.tokens,
            0..chunk_geo.tokens,
            proc.clone(),
        );
        let processed = chunk0.materialize().unwrap();
        // Decoder received unstretched pre-pad content dimensions (640x360), not 644x364!
        assert_eq!(*decoder.requested_target.lock().unwrap(), Some((640, 360)));
        assert_eq!(processed.pixel_values.len(), chunk_geo.patches * 1176);
        assert_eq!(processed.cu_seqlens, vec![0, chunk_geo.patches as i32]);
    }

    #[test]
    fn glm_video_chunk_materialize_rejects_mismatched_decoded_frame_dimensions() {
        use crate::frontend::images::video::{
            ChunkTimestampMode, VideoConfig, VideoDecoder, VideoFramingKind, VideoInputSettings,
            VideoSeekPlan, VideoTrackProbe, chunk_timestamps_ms_for_mode,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct UndersizedFrameDecoder {
            decode_calls: AtomicUsize,
        }
        impl VideoDecoder for UndersizedFrameDecoder {
            fn probe_mp4(
                &self,
                _mp4_bytes: &[u8],
                cfg: &VideoConfig,
                _limits: ImageLimits,
                timestamp_mode: ChunkTimestampMode,
            ) -> Result<VideoTrackProbe> {
                Ok(VideoTrackProbe {
                    width: 640,
                    height: 360,
                    seek_plan: VideoSeekPlan {
                        sample_count: 2,
                        keep_indices: vec![0, 1],
                        closed_gop_keyframes: vec![0],
                    },
                    chunk_timestamps_ms: chunk_timestamps_ms_for_mode(
                        &[0.0, 0.5],
                        cfg.chunk_frames,
                        timestamp_mode,
                    ),
                })
            }

            fn decode_mp4_window(
                &self,
                _mp4_bytes: &[u8],
                _cfg: &VideoConfig,
                _limits: ImageLimits,
                _seek_plan: &VideoSeekPlan,
                _expected_src_width: usize,
                _expected_src_height: usize,
                _target_width: usize,
                _target_height: usize,
                _start_frame: usize,
                _min_needed: usize,
                _max_keep: usize,
            ) -> Result<Vec<Arc<RgbImage>>> {
                self.decode_calls.fetch_add(1, Ordering::Relaxed);
                // Return undersized 320x180 frames (< 640x360 target and < 644x364 canvas).
                let frame = Arc::new(RgbImage::new(320, 180, vec![42; 320 * 180 * 3]).unwrap());
                Ok(vec![frame.clone(), frame])
            }
        }

        let decoder = Arc::new(UndersizedFrameDecoder {
            decode_calls: AtomicUsize::new(0),
        });
        let video_settings = VideoInputSettings {
            temporal_patch_size: 2,
            chunk_frames: 2,
            fps: 2.0,
            min_frames: 2,
            max_frames: 2048,
            min_pixels: 16 * 2 * 28 * 28,
            max_pixels: 240_000 * 2 * 28 * 28,
            framing: VideoFramingKind::TimestampedBracketed,
        };
        let proc = Arc::new(
            ImageProcessor::load(
                ImageSettings::Glm {},
                ImageLimits {
                    max_patches_per_image: 32_768,
                    max_total_patches: 65_536,
                    patches_per_feature: 4,
                    ..Default::default()
                },
            )
            .unwrap()
            .with_video_settings(Some(video_settings))
            .unwrap()
            .with_video_decoder(decoder.clone()),
        );

        let admitted = proc.describe_video_mp4(Arc::from(&b"glm-bad-dims"[..])).unwrap();
        let chunk_geo = ImageGeometry {
            height: 364,
            width: 644,
            grid_thw: [1, 26, 46],
            patches: 26 * 46,
            tokens: 13 * 23,
        };
        let ImageSource::VideoClip(clip) = admitted.source else {
            panic!("expected VideoClip");
        };
        let chunk0 = PreparedImageInput::new(
            ImageInput {
                description: ImageDescription {
                    identity: admitted.description.video_chunk_identities[0],
                    width: 640,
                    height: 360,
                    geometry: chunk_geo,
                    video_chunk_timestamps_ms: vec![],
                    video_chunk_identities: vec![],
                },
                source: ImageSource::VideoChunk {
                    clip,
                    frame_range: 0..2,
                },
            },
            0..chunk_geo.tokens,
            0..chunk_geo.tokens,
            proc,
        );

        let err = chunk0.materialize().unwrap_err().to_string();
        assert!(
            err.contains("decoded video frame dimensions 320x180 differ from expected 640x360"),
            "{err}"
        );
        assert_eq!(decoder.decode_calls.load(Ordering::Relaxed), 1);

        #[cfg(feature = "server")]
        {
            let store = flare_selene::input::InputStore::start(
                64 << 20,
                None,
                flare_selene::input::DiskBudget::new(0, 0),
            )
            .unwrap();
            let err = chunk0.materialize_cached(Some(&store)).unwrap_err().to_string();
            assert!(
                err.contains("decoded video frame dimensions 320x180 differ from expected 640x360"),
                "{err}"
            );
            assert_eq!(store.stats().hits, 0);
            assert_eq!(decoder.decode_calls.load(Ordering::Relaxed), 2);
        }
    }

    #[test]
    fn describe_video_mp4_rejects_timestamp_and_frame_count_mismatch() {
        use crate::frontend::images::video::{
            ChunkTimestampMode, VideoConfig, VideoDecoder, VideoFramingKind, VideoInputSettings,
            VideoSeekPlan, VideoTrackProbe,
        };

        struct MismatchedProbeDecoder;
        impl VideoDecoder for MismatchedProbeDecoder {
            fn probe_mp4(
                &self,
                _mp4_bytes: &[u8],
                _cfg: &VideoConfig,
                _limits: ImageLimits,
                _timestamp_mode: ChunkTimestampMode,
            ) -> Result<VideoTrackProbe> {
                Ok(VideoTrackProbe {
                    width: 112,
                    height: 112,
                    seek_plan: VideoSeekPlan {
                        sample_count: 2,
                        keep_indices: vec![0, 1],
                        closed_gop_keyframes: vec![0],
                    },
                    // 2 frames at chunk_frames = 2 yields 1 chunk, not 3.
                    chunk_timestamps_ms: vec![0, 1000, 2000],
                })
            }

            fn decode_mp4_window(
                &self,
                _: &[u8],
                _: &VideoConfig,
                _: ImageLimits,
                _: &VideoSeekPlan,
                _: usize,
                _: usize,
                _: usize,
                _: usize,
                _: usize,
                _: usize,
                _: usize,
            ) -> Result<Vec<Arc<RgbImage>>> {
                unreachable!("admission must reject mismatched probe before decoding")
            }
        }

        let video_settings = VideoInputSettings {
            temporal_patch_size: 2,
            chunk_frames: 2,
            fps: 2.0,
            min_frames: 2,
            max_frames: 2048,
            min_pixels: 16 * 2 * 28 * 28,
            max_pixels: 240_000 * 2 * 28 * 28,
            framing: VideoFramingKind::TimestampedBracketed,
        };
        let proc = ImageProcessor::load(
            ImageSettings::Glm {},
            ImageLimits {
                max_patches_per_image: 32_768,
                max_total_patches: 65_536,
                patches_per_feature: 4,
                ..Default::default()
            },
        )
        .unwrap()
        .with_video_settings(Some(video_settings))
        .unwrap()
        .with_video_decoder(Arc::new(MismatchedProbeDecoder));

        let err = proc
            .describe_video_mp4(Arc::from(&b"mismatched-mp4"[..]))
            .unwrap_err()
            .to_string();
        assert!(err.contains("timestamp count"), "{err}");
    }

    #[cfg(feature = "server")]
    #[test]
    fn offloaded_sidecar_materializes_and_caches_bf16_features_in_input_store() {
        use super::super::vision_sidecar::{
            DTYPE_BF16, REQ_HEADER_BYTES, VisionResponseHeader, VisionSidecarClient,
            pack_response_header, unpack_request_header,
        };
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        let store = flare_selene::input::InputStore::start(
            64 << 20,
            None,
            flare_selene::input::DiskBudget::new(0, 0),
        )
        .unwrap();
        let proc = processor(ImageSettings::DeepseekRowMajor(
            DeepseekRowMajorImageSettings {
                min_pixels: 46656,
                max_tokens: 1024,
                max_width_height_ratio: None,
            },
        ));
        let source = image(84, 84, 3);
        let description = proc.describe_image(&source).unwrap();
        let expected_tokens = description.geometry.tokens;
        let expected_height = description.geometry.height as u32;
        let expected_width = description.geometry.width as u32;
        let hidden_dim = 16usize;
        let expected_bf16 = [0x80u8, 0x3F].repeat(expected_tokens * hidden_dim);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server_calls = Arc::new(AtomicUsize::new(0));
        let calls_ref = server_calls.clone();
        let response_bytes = expected_bf16.clone();
        let server = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let mut req_raw = [0u8; REQ_HEADER_BYTES];
            conn.read_exact(&mut req_raw).unwrap();
            let req = unpack_request_header(&req_raw).unwrap();
            assert_eq!((req.height, req.width), (expected_height, expected_width));
            let mut body = vec![0u8; req.rgb8_len as usize];
            conn.read_exact(&mut body).unwrap();
            calls_ref.fetch_add(1, Ordering::SeqCst);
            let rsp = VisionResponseHeader {
                req_id: req.req_id,
                num_tokens: expected_tokens as u32,
                hidden_dim: hidden_dim as u32,
                dtype: DTYPE_BF16,
                elapsed_us: 250,
            };
            conn.write_all(&pack_response_header(rsp).unwrap()).unwrap();
            conn.write_all(&response_bytes).unwrap();
        });

        let mut client = VisionSidecarClient::with_timeouts(
            &format!("tcp://127.0.0.1:{port}"),
            Duration::from_secs(5),
            Duration::from_secs(5),
        )
        .unwrap();
        let stop = std::sync::atomic::AtomicBool::new(false);
        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let prepared = input(
            proc.clone(),
            proc.encoded_source(ImageEncoding::Png, png(&source), None),
            description.clone(),
        );
        let first = prepared
            .materialize_offloaded_cached(Some(&store), hidden_dim, &mut client, &stop, &cancelled)
            .unwrap();
        assert_eq!(first.precomputed_features.as_deref(), Some(expected_bf16.as_slice()));
        assert!(first.pixel_values.is_empty());
        assert_eq!(server_calls.load(Ordering::SeqCst), 1);

        // Record v2 round-trip preserves precomputed_features and rejects truncation and oversize.
        let encoded = first.encode().unwrap();
        assert!(encoded.starts_with(b"FLAREIMG\x02"));
        let decoded = ProcessedImages::decode(&encoded).unwrap();
        assert_eq!(decoded.precomputed_features, first.precomputed_features);
        assert!(ProcessedImages::decode(&encoded[..encoded.len() - 1]).is_err());
        let mut oversized = ProcessedImages::default().encode().unwrap();
        oversized[8] = 2; // FLAREIMG\x02
        let over_len = super::super::vision_sidecar::MAX_RESPONSE_BYTES + 2;
        oversized.extend_from_slice(&(over_len as u64).to_le_bytes());
        oversized.resize(oversized.len() + over_len, 0);
        assert!(ProcessedImages::decode(&oversized).is_err());

        // Second call hits InputStore and skips both decode and sidecar TCP RTT.
        let counts_after_first = proc.preparation_counts();
        let second = prepared
            .materialize_offloaded_cached(Some(&store), hidden_dim, &mut client, &stop, &cancelled)
            .unwrap();
        assert_eq!(second.precomputed_features, first.precomputed_features);
        assert_eq!(proc.preparation_counts(), counts_after_first);
        assert_eq!(server_calls.load(Ordering::SeqCst), 1);
        assert_eq!(store.stats().hits, 1);

        // Switching to a different endpoint hashes a distinct cache key (no stale disk reuse).
        assert_ne!(
            prepared.offloaded_cache_identity(hidden_dim, "127.0.0.1:29868"),
            prepared.offloaded_cache_identity(hidden_dim, "192.0.2.10:29868")
        );

        server.join().unwrap();

        // Corrupted InputStore record is invalidated and repaired via a fresh sidecar call,
        // and mismatched sidecar num_tokens/hidden_dim is rejected cleanly.
        let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let port2 = listener2.local_addr().unwrap().port();
        let repaired_bytes = expected_bf16.clone();
        let server2 = std::thread::spawn(move || {
            let (mut conn, _) = listener2.accept().unwrap();
            // Request 1: valid repair response
            let mut req_raw = [0u8; REQ_HEADER_BYTES];
            conn.read_exact(&mut req_raw).unwrap();
            let req = unpack_request_header(&req_raw).unwrap();
            let mut body = vec![0u8; req.rgb8_len as usize];
            conn.read_exact(&mut body).unwrap();
            let rsp = VisionResponseHeader {
                req_id: req.req_id,
                num_tokens: expected_tokens as u32,
                hidden_dim: hidden_dim as u32,
                dtype: DTYPE_BF16,
                elapsed_us: 10,
            };
            conn.write_all(&pack_response_header(rsp).unwrap()).unwrap();
            conn.write_all(&repaired_bytes).unwrap();
            // Request 2: wrong hidden_dim (8 instead of 16)
            conn.read_exact(&mut req_raw).unwrap();
            let req2 = unpack_request_header(&req_raw).unwrap();
            let mut body2 = vec![0u8; req2.rgb8_len as usize];
            conn.read_exact(&mut body2).unwrap();
            let bad_rsp = VisionResponseHeader {
                req_id: req2.req_id,
                num_tokens: expected_tokens as u32,
                hidden_dim: 8,
                dtype: DTYPE_BF16,
                elapsed_us: 10,
            };
            conn.write_all(&pack_response_header(bad_rsp).unwrap()).unwrap();
            conn.write_all(&[0x80u8, 0x3F].repeat(expected_tokens * 8)).unwrap();
        });
        let mut client2 = VisionSidecarClient::with_timeouts(
            &format!("tcp://127.0.0.1:{port2}"),
            Duration::from_secs(5),
            Duration::from_secs(5),
        )
        .unwrap();
        let corrupt_key = prepared.offloaded_cache_identity(hidden_dim, client2.endpoint());
        store.insert(
            corrupt_key,
            Arc::new(flare_selene::input::PreparedInputRecord {
                metadata: Arc::from(&b"flare-prepared-image-v2"[..]),
                payload: Some(Arc::new(b"FLAREIMG\x02corrupt".to_vec())),
            }),
        );
        let repaired = prepared
            .materialize_offloaded_cached(Some(&store), hidden_dim, &mut client2, &stop, &cancelled)
            .unwrap();
        assert_eq!(repaired.precomputed_features.as_deref(), Some(expected_bf16.as_slice()));
        let mismatch_err = prepared
            .materialize_offloaded_cached(None, hidden_dim, &mut client2, &stop, &cancelled)
            .unwrap_err()
            .to_string();
        assert!(mismatch_err.contains("vision sidecar returned"), "{mismatch_err}");
        server2.join().unwrap();

        // Video inputs are rejected by offloaded materialization.
        let video_clip = Arc::new(VideoClipSource {
            mp4_bytes: Arc::from(&b"mp4"[..]),
            frame_count: 2,
            src_width: 84,
            src_height: 84,
            target_width: 84,
            target_height: 84,
            chunk_frames: 2,
            seek_plan: Arc::new(super::super::video::VideoSeekPlan {
                sample_count: 2,
                keep_indices: vec![0, 1],
                closed_gop_keyframes: vec![0],
            }),
            window: Mutex::new(VecDeque::new()),
        });
        let video_input = input(proc, ImageSource::VideoClip(video_clip), description);
        let video_err = video_input
            .materialize_offloaded_cached(None, hidden_dim, &mut client, &stop, &cancelled)
            .unwrap_err()
            .to_string();
        assert!(video_err.contains("does not support video"), "{video_err}");
    }
}
