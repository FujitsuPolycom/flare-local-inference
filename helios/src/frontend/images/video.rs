/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Video frame sampling, NV12-to-RGB8 color conversion, and lazy NVDEC MP4 decoding.

use super::{ImageLimits, RgbImage, resize};
use crate::{Error, ExecutionError, Failure, FrontendError, Result};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Maximum coded H.264 frame extent admitted for NVDEC decoding (4K UHD).
/// 20 NV12 DPB surfaces at 4096x2160 require ~253 MiB, fitting within the 256 MiB
/// `NVDEC_TRANSIENT_HEADROOM_BYTES` device budget in `runtime_core/memory.rs`.
pub const MAX_NVDEC_WIDTH: u32 = 4096;
pub const MAX_NVDEC_HEIGHT: u32 = 2160;
pub const MAX_NVDEC_PIXELS: u64 = (MAX_NVDEC_WIDTH as u64) * (MAX_NVDEC_HEIGHT as u64);

/// Maximum transient full-resolution host NV12 bytes decoded in one `decode_mp4_window` call.
const MAX_TRANSIENT_NV12_BYTES: u64 = 64 << 20;

/// Prompt framing mode for expanded video chunks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "i32", into = "i32")]
pub enum VideoFramingKind {
    #[default]
    Contiguous = 1,
    TimestampedBracketed = 2,
}

impl TryFrom<i32> for VideoFramingKind {
    type Error = String;

    fn try_from(value: i32) -> std::result::Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Contiguous),
            2 => Ok(Self::TimestampedBracketed),
            other => Err(format!("unsupported video framing kind {other}")),
        }
    }
}

impl From<VideoFramingKind> for i32 {
    fn from(value: VideoFramingKind) -> Self {
        value as i32
    }
}

/// Wire-level generic video preprocessing settings carried by `FrontendSettings.video`.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoInputSettings {
    pub temporal_patch_size: u32,
    pub chunk_frames: u32,
    pub fps: f32,
    pub min_frames: u32,
    pub max_frames: u32,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub framing: VideoFramingKind,
}

/// Validated video preprocessing configuration shared across vision profiles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoConfig {
    pub temporal_patch_size: usize,
    pub chunk_frames: usize,
    pub fps: f32,
    pub min_frames: usize,
    pub max_frames: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub framing: VideoFramingKind,
}

impl VideoConfig {
    /// Validate explicitly declared `VideoInputSettings`.
    pub fn from_settings(settings: &VideoInputSettings) -> Result<Self> {
        let temporal_patch_size = settings.temporal_patch_size as usize;
        let chunk_frames = settings.chunk_frames as usize;
        let min_frames = settings.min_frames as usize;
        let max_frames = settings.max_frames as usize;
        if !(temporal_patch_size == 1 || temporal_patch_size == 2)
            || chunk_frames < temporal_patch_size
            || !chunk_frames.is_multiple_of(temporal_patch_size)
            || !settings.fps.is_finite()
            || settings.fps <= 0.0
            || min_frames == 0
            || max_frames < min_frames
            || settings.min_pixels == 0
            || settings.max_pixels < settings.min_pixels
        {
            return Err("invalid prepared video input settings".into());
        }
        Ok(Self {
            temporal_patch_size,
            chunk_frames,
            fps: settings.fps,
            min_frames,
            max_frames,
            min_pixels: settings.min_pixels,
            max_pixels: settings.max_pixels,
            framing: settings.framing,
        })
    }

    /// Total temporal frames covered by `chunk_count` temporal patches (`chunk_count * temporal_patch_size`).
    pub fn aligned_frames(&self, chunk_count: usize) -> Result<usize> {
        if chunk_count == 0 {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "video must contain at least one temporal chunk",
            ))));
        }
        chunk_count.checked_mul(self.temporal_patch_size).ok_or_else(|| {
            Error::frontend(FrontendError::Input(Failure::new(
                "video frame count overflow",
            )))
        })
    }
}

/// Immutable per-clip seek plan computed once during metadata-only admission so lazy windowed
/// decodes reuse sampled display indices and closed-GOP keyframe offsets without recomputing them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VideoSeekPlan {
    pub sample_count: usize,
    pub keep_indices: Vec<usize>,
    pub closed_gop_keyframes: Vec<usize>,
}

/// Metadata-only MP4 probe result sufficient to cost, describe, and schedule a video clip
/// without invoking NVDEC decode during request admission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VideoTrackProbe {
    pub width: usize,
    pub height: usize,
    pub seek_plan: VideoSeekPlan,
    pub chunk_timestamps_ms: Vec<u64>,
}

/// Select strictly increasing display-order frame indices to keep from a track.
///
/// Sources at or below `target_fps` (or without valid fps metadata) keep every frame when
/// `total_frames <= max_frames` so no frame is duplicated or dropped with shifted timestamps.
/// Higher-fps sources and any clip exceeding `max_frames` sample uniformly across `0..total_frames`,
/// clamped to `[min_frames, max_frames]` and aligned down to a multiple of `temporal_patch_size`
/// when at least one temporal unit is available.
pub fn sample_frame_indices(
    total_frames: usize,
    src_fps: f64,
    target_fps: f64,
    min_frames: usize,
    max_frames: usize,
    temporal_patch_size: usize,
) -> Result<Vec<usize>> {
    if total_frames == 0 {
        return Err(Error::frontend(FrontendError::Input(Failure::new(
            "video must contain at least one frame",
        ))));
    }
    if !target_fps.is_finite() || target_fps <= 0.0 || temporal_patch_size == 0 || max_frames == 0 {
        return Err(Error::frontend(FrontendError::Input(Failure::new(
            "invalid video frame sampling parameters",
        ))));
    }
    let cap = max_frames.min(total_frames);
    let low_or_missing_fps = !src_fps.is_finite() || src_fps <= 0.0 || src_fps <= target_fps;
    if low_or_missing_fps && total_frames <= max_frames {
        return Ok((0..total_frames).collect());
    }
    let desired = if low_or_missing_fps {
        cap
    } else {
        (total_frames as f64 / src_fps * target_fps).floor() as usize
    };
    let clamped = desired.max(min_frames.min(total_frames)).min(cap);
    let count = if clamped >= temporal_patch_size {
        (clamped / temporal_patch_size) * temporal_patch_size
    } else {
        clamped.max(1)
    };
    // Because `1 <= count <= total_frames`, exact integer floor division `(i * total_frames) / count`
    // advances by at least 1 each step and stays strictly below `total_frames`.
    let mut indices = Vec::with_capacity(count);
    for i in 0..count {
        let idx = ((i as u128 * total_frames as u128) / count as u128) as usize;
        debug_assert!(indices.last().is_none_or(|&prev| idx > prev));
        debug_assert!(idx < total_frames);
        indices.push(idx);
    }
    debug_assert_eq!(indices.len(), count);
    Ok(indices)
}

/// Strategy for deriving per-chunk display timestamps from sampled frame PTS values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChunkTimestampMode {
    /// Midpoint of each chunk's first and last frame PTS (padding trailing partial chunks with
    /// the final frame's timestamp), matching Qwen3VL `_calculate_timestamps`.
    #[default]
    Midpoint,
    /// First frame PTS of each chunk (`timestamps[::chunk_frames]`), matching
    /// `Glm5NextProcessor.replace_video_token`.
    ChunkStart,
}

/// Compute per-chunk millisecond timestamps from sampled frame PTS values under `mode`.
pub fn chunk_timestamps_ms_for_mode(
    frame_pts_secs: &[f64],
    chunk_frames: usize,
    mode: ChunkTimestampMode,
) -> Vec<u64> {
    if frame_pts_secs.is_empty() || chunk_frames == 0 {
        return Vec::new();
    }
    let last = *frame_pts_secs.last().unwrap();
    let chunks = frame_pts_secs.len().div_ceil(chunk_frames);
    let mut out = Vec::with_capacity(chunks);
    for chunk in 0..chunks {
        let first = frame_pts_secs[chunk * chunk_frames];
        let ts = match mode {
            ChunkTimestampMode::Midpoint => {
                let end_idx = chunk * chunk_frames + chunk_frames - 1;
                let second = frame_pts_secs.get(end_idx).copied().unwrap_or(last);
                (first + second) * 0.5
            }
            ChunkTimestampMode::ChunkStart => first,
        };
        out.push((ts.max(0.0) * 1000.0).round() as u64);
    }
    out
}

/// Supported ITU-T H.264 Table E-5 YCbCr-to-RGB color matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColorMatrix {
    Bt709,
    Bt601,
    Bt2020,
}

impl ColorMatrix {
    fn from_h264(matrix_coefficients: u8) -> Result<Self> {
        match matrix_coefficients {
            1 | 2 => Ok(Self::Bt709),
            5 | 6 => Ok(Self::Bt601),
            9 => Ok(Self::Bt2020),
            other => Err(Error::frontend(FrontendError::ImageDecode(Failure::new(
                format!("unsupported H.264 color matrix_coefficients {other}"),
            )))),
        }
    }
}

struct YuvLut {
    y: [i32; 256],
    rv: [i32; 256],
    gu: [i32; 256],
    gv: [i32; 256],
    bu: [i32; 256],
}

impl YuvLut {
    fn new(full_range: bool, matrix: ColorMatrix) -> Self {
        // Fixed-point Q16 coefficients for BT.709, BT.601, and BT.2020 NCL in limited/full range.
        let (y_scale, y_bias, rv, gu, gv, bu) = match (matrix, full_range) {
            (ColorMatrix::Bt709, false) => {
                (1.164_383_6, 16.0, 1.792_741_1, -0.213_248_6, -0.532_909_3, 2.112_401_8)
            }
            (ColorMatrix::Bt709, true) => {
                (1.0, 0.0, 1.574_8, -0.187_324_3, -0.468_124_3, 1.855_6)
            }
            (ColorMatrix::Bt601, false) => {
                (1.164_383_6, 16.0, 1.596_026_8, -0.391_762_3, -0.812_967_6, 2.017_232_1)
            }
            (ColorMatrix::Bt601, true) => {
                (1.0, 0.0, 1.402, -0.344_136_3, -0.714_136_3, 1.772)
            }
            (ColorMatrix::Bt2020, false) => {
                (1.164_383_6, 16.0, 1.678_674_1, -0.187_326_1, -0.650_424_3, 2.141_772_3)
            }
            (ColorMatrix::Bt2020, true) => {
                (1.0, 0.0, 1.474_6, -0.164_553_1, -0.571_353_1, 1.881_4)
            }
        };
        const SCALE: f64 = 65536.0;
        let mut lut = Self {
            y: [0; 256],
            rv: [0; 256],
            gu: [0; 256],
            gv: [0; 256],
            bu: [0; 256],
        };
        for i in 0..256 {
            let yf = (i as f64 - y_bias) * y_scale;
            let cf = i as f64 - 128.0;
            lut.y[i] = (yf * SCALE).round() as i32;
            lut.rv[i] = (cf * rv * SCALE).round() as i32;
            lut.gu[i] = (cf * gu * SCALE).round() as i32;
            lut.gv[i] = (cf * gv * SCALE).round() as i32;
            lut.bu[i] = (cf * bu * SCALE).round() as i32;
        }
        lut
    }
}

fn nv12_to_rgb8_with_lut(
    y_plane: &[u8],
    uv_plane: &[u8],
    width: usize,
    height: usize,
    lut: &YuvLut,
) -> Result<RgbImage> {
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(Error::frontend(FrontendError::ImageDecode(Failure::new(
            format!("NV12 frame requires positive even dimensions, got {width}x{height}"),
        ))));
    }
    let y_expected = width.checked_mul(height).ok_or("NV12 luma extent overflow")?;
    let uv_expected = width
        .checked_mul(height / 2)
        .ok_or("NV12 chroma extent overflow")?;
    if y_plane.len() != y_expected || uv_plane.len() != uv_expected {
        return Err(Error::frontend(FrontendError::ImageDecode(Failure::new(
            "NV12 plane byte length does not match frame dimensions",
        ))));
    }
    let rgb_len = y_expected
        .checked_mul(3)
        .ok_or("RGB8 output extent overflow")?;
    let mut rgb = vec![0u8; rgb_len];

    for row in 0..height {
        let y_row = &y_plane[row * width..(row + 1) * width];
        let uv_row = &uv_plane[(row / 2) * width..(row / 2 + 1) * width];
        let out_row = &mut rgb[row * width * 3..(row + 1) * width * 3];
        for pair_x in 0..(width / 2) {
            let u = usize::from(uv_row[pair_x * 2]);
            let v = usize::from(uv_row[pair_x * 2 + 1]);
            let rv = lut.rv[v];
            let guv = lut.gu[u] + lut.gv[v];
            let bu = lut.bu[u];
            for dx in 0..2 {
                let x = pair_x * 2 + dx;
                let yv = lut.y[usize::from(y_row[x])] + (1 << 15);
                let base = x * 3;
                out_row[base] = ((yv + rv) >> 16).clamp(0, 255) as u8;
                out_row[base + 1] = ((yv + guv) >> 16).clamp(0, 255) as u8;
                out_row[base + 2] = ((yv + bu) >> 16).clamp(0, 255) as u8;
            }
        }
    }
    RgbImage::new(width, height, rgb)
}

/// Convert tightly packed host NV12 planes (`Y: width*height`, `UV: width*(height/2)`)
/// into row-major RGB8 using LUT-accelerated BT.709, BT.601, or BT.2020 NCL conversion.
pub fn nv12_to_rgb8(
    y_plane: &[u8],
    uv_plane: &[u8],
    width: usize,
    height: usize,
    full_range: bool,
    matrix_coefficients: u8,
) -> Result<RgbImage> {
    let matrix = ColorMatrix::from_h264(matrix_coefficients)?;
    let lut = YuvLut::new(full_range, matrix);
    nv12_to_rgb8_with_lut(y_plane, uv_plane, width, height, &lut)
}

/// Tracks display-order frame selection against `keep_indices` and detects dropped or skipped frames.
struct KeepTracker<'a> {
    keep_indices: &'a [usize],
    cursor: usize,
    skipped_requested: bool,
}

impl<'a> KeepTracker<'a> {
    fn new(keep_indices: &'a [usize]) -> Self {
        Self {
            keep_indices,
            cursor: 0,
            skipped_requested: false,
        }
    }

    fn next_action(&mut self, display_idx: usize) -> tinymp4::KeepAction {
        if self.cursor >= self.keep_indices.len() {
            tinymp4::KeepAction::Stop
        } else if display_idx == self.keep_indices[self.cursor] {
            self.cursor += 1;
            tinymp4::KeepAction::Keep
        } else if display_idx < self.keep_indices[self.cursor] {
            tinymp4::KeepAction::Skip
        } else {
            self.skipped_requested = true;
            tinymp4::KeepAction::Stop
        }
    }

    fn verify_complete(&self, decoded_len: usize) -> Result<()> {
        if self.skipped_requested
            || self.cursor != self.keep_indices.len()
            || decoded_len != self.keep_indices.len()
        {
            return Err(Error::frontend(FrontendError::ImageDecode(Failure::new(
                format!(
                    "NVDEC decoded {decoded_len} of {} requested video frames",
                    self.keep_indices.len()
                ),
            ))));
        }
        Ok(())
    }
}

/// Compute decode-order sync-sample indices where a closed-GOP partition holds:
/// every sample before `kf` has strictly smaller PTS than every sample at or after `kf`,
/// and `samples[kf]` itself has the minimum PTS in `samples[kf..]` (no leading B-frames).
/// Decoding `samples[kf..]` therefore displays frames in the same order as full-track
/// decode with every display index shifted by `kf`.
pub(crate) fn closed_gop_keyframes(samples: &[tinymp4::DemuxedSample]) -> Vec<usize> {
    if samples.is_empty() {
        return Vec::new();
    }
    let n = samples.len();
    let mut suffix_min_pts = vec![0i64; n];
    let mut min_pts = i64::MAX;
    for i in (0..n).rev() {
        min_pts = min_pts.min(samples[i].pts);
        suffix_min_pts[i] = min_pts;
    }
    let mut keyframes = vec![0usize];
    let mut prefix_max_pts = samples[0].pts;
    for (i, sample) in samples.iter().enumerate().skip(1) {
        if sample.keyframe
            && prefix_max_pts < suffix_min_pts[i]
            && sample.pts == suffix_min_pts[i]
        {
            keyframes.push(i);
        }
        prefix_max_pts = prefix_max_pts.max(sample.pts);
    }
    keyframes
}

/// Return the latest closed-GOP keyframe index `<= target_display_idx`.
fn latest_closed_gop_keyframe(closed_keyframes: &[usize], target_display_idx: usize) -> usize {
    let pos = closed_keyframes.partition_point(|&kf| kf <= target_display_idx);
    if pos == 0 {
        0
    } else {
        closed_keyframes[pos - 1]
    }
}

/// Cap a lazy decode window so full-resolution transient host NV12 buffers stay bounded within
/// `MAX_TRANSIENT_NV12_BYTES`, while always allowing at least `min_needed` frames (one chunk).
fn cap_window_for_nv12_ram(
    requested: usize,
    min_needed: usize,
    src_width: usize,
    src_height: usize,
    chunk_frames: usize,
) -> usize {
    let nv12_bytes_per_frame = (src_width as u64)
        .saturating_mul(src_height as u64)
        .saturating_mul(3)
        / 2;
    let fit = usize::try_from(MAX_TRANSIENT_NV12_BYTES / nv12_bytes_per_frame.max(1))
        .unwrap_or(usize::MAX);
    let aligned = if chunk_frames > 1 && fit >= chunk_frames {
        (fit / chunk_frames) * chunk_frames
    } else {
        fit
    };
    requested.min(aligned.max(min_needed))
}

/// Serialize an NVDEC decode call under `lock` and latch `undrained` before releasing `lock`
/// whenever CUDA stream drain confirmation fails.
fn run_serialized_decode<T, F>(
    lock: &Mutex<()>,
    undrained: &AtomicBool,
    decode: F,
) -> Result<T>
where
    F: FnOnce() -> tinymp4::Result<T>,
{
    let res = {
        let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if undrained.load(Ordering::Acquire) {
            return Err(Error::execution(
                ExecutionError::Drain,
                "NVDEC decoder is disabled after an unconfirmed CUDA stream drain",
            ));
        }
        let res = decode();
        if let Err(ref e) = res
            && !e.is_drained()
        {
            // Latch permanently while still holding `lock` so no concurrent caller waiting on
            // `lock` can observe `undrained == false` and invoke NVDEC on an undrained context.
            undrained.store(true, Ordering::Release);
        }
        res
    };
    res.map_err(|e| {
        if !e.is_drained() {
            return Error::Execution(ExecutionError::Drain(Failure::caused_by(
                format!("NVDEC video decode left CUDA stream undrained: {e}"),
                e,
            )));
        }
        Error::frontend(FrontendError::ImageDecode(Failure::caused_by(
            format!("NVDEC video decode failed: {e}"),
            e,
        )))
    })
}

/// Abstract video decoder interface so HTTP admission and frontend tests can exercise
/// the full video pipeline without requiring GPU hardware in CPU test suites.
pub(crate) trait VideoDecoder: Send + Sync {
    /// Demux MP4 container metadata, compute sampled display indices, closed-GOP seek offsets,
    /// and per-chunk display timestamps without invoking GPU decode.
    fn probe_mp4(
        &self,
        mp4_bytes: &[u8],
        cfg: &VideoConfig,
        limits: ImageLimits,
        timestamp_mode: ChunkTimestampMode,
    ) -> Result<VideoTrackProbe>;

    /// Lazily decode a bounded sub-window `[start_frame .. start_frame + max_keep)` of sampled
    /// frames, converting NV12 to RGB8 and resizing each frame to `(target_width, target_height)`.
    #[allow(clippy::too_many_arguments)]
    fn decode_mp4_window(
        &self,
        mp4_bytes: &[u8],
        cfg: &VideoConfig,
        limits: ImageLimits,
        seek_plan: &VideoSeekPlan,
        expected_src_width: usize,
        expected_src_height: usize,
        target_width: usize,
        target_height: usize,
        start_frame: usize,
        min_needed: usize,
        max_keep: usize,
    ) -> Result<Vec<Arc<RgbImage>>>;

    fn is_undrained(&self) -> bool {
        false
    }
}

/// Hardware NVDEC H.264 MP4 decoder bound to a live rank-0 CUDA context.
pub struct NvdecVideoDecoder {
    lib: std::mem::ManuallyDrop<tinymp4::NvdecLibrary>,
    cuda_ctx: usize,
    caps: tinymp4::NvdecCapabilities,
    lock: Mutex<()>,
    undrained: AtomicBool,
}

impl Drop for NvdecVideoDecoder {
    fn drop(&mut self) {
        if !self.undrained.load(Ordering::Acquire) {
            // SAFETY: `self.lib` is only dropped once when no CUDA stream was left undrained.
            unsafe {
                std::mem::ManuallyDrop::drop(&mut self.lib);
            }
        }
    }
}

impl NvdecVideoDecoder {
    /// Load `libnvcuvid` and verify H.264 4:2:0 8-bit NV12 decode support on `cuda_ctx`.
    ///
    /// # Safety
    /// `cuda_ctx` must be a valid, live `CUcontext` that outlives this decoder through confirmed
    /// shutdown drain.
    pub unsafe fn probe(cuda_ctx: *mut c_void) -> Result<Self> {
        if cuda_ctx.is_null() {
            return Err(Error::frontend(FrontendError::ImageDecode(Failure::new(
                "NVDEC requires a live CUDA context",
            ))));
        }
        let lib = tinymp4::NvdecLibrary::load().map_err(|e| {
            Error::frontend(FrontendError::ImageDecode(Failure::caused_by(
                format!("NVDEC unavailable: {e}"),
                e,
            )))
        })?;
        let caps = unsafe { lib.probe_h264_nv12(cuda_ctx) }.map_err(|e| {
            Error::frontend(FrontendError::ImageDecode(Failure::caused_by(
                format!("NVDEC H.264 probe failed: {e}"),
                e,
            )))
        })?;
        Ok(Self {
            lib: std::mem::ManuallyDrop::new(lib),
            cuda_ctx: cuda_ctx as usize,
            caps,
            lock: Mutex::new(()),
            undrained: AtomicBool::new(false),
        })
    }

    pub fn capabilities(&self) -> tinymp4::NvdecCapabilities {
        self.caps
    }

    pub fn is_undrained(&self) -> bool {
        self.undrained.load(Ordering::Acquire)
    }

    fn demux_limits(&self, limits: ImageLimits) -> tinymp4::DemuxLimits {
        tinymp4::DemuxLimits {
            max_samples: 100_000,
            max_width: self.caps.max_width.min(MAX_NVDEC_WIDTH),
            max_height: self.caps.max_height.min(MAX_NVDEC_HEIGHT),
            max_pixels: (limits.max_input_pixels as u64).min(MAX_NVDEC_PIXELS),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_selected(
        &self,
        track: &tinymp4::DemuxedH264Track<'_>,
        keep_indices: &[usize],
        demux_limits: tinymp4::DemuxLimits,
        expected_src_width: usize,
        expected_src_height: usize,
        target_width: usize,
        target_height: usize,
    ) -> Result<Vec<Arc<RgbImage>>> {
        let decode_cfg = tinymp4::DecodeConfig {
            max_width: demux_limits.max_width,
            max_height: demux_limits.max_height,
            max_frames: keep_indices.len(),
        };

        let mut tracker = KeepTracker::new(keep_indices);
        // Serialize only the hardware NVDEC call on `self.lock`; release before CPU color
        // conversion and bicubic resizing so concurrent requests do not serialize on CPU work.
        // Any unconfirmed CUDA stream drain latches `self.undrained` before releasing `self.lock`.
        let decoded_nv12 = run_serialized_decode(&self.lock, &self.undrained, || unsafe {
            self.lib.decode_h264_track(
                self.cuda_ctx as *mut c_void,
                track,
                &decode_cfg,
                |display_idx, _ts| tracker.next_action(display_idx),
            )
        })?;

        tracker.verify_complete(decoded_nv12.len())?;
        if decoded_nv12.is_empty() {
            return Err(Error::frontend(FrontendError::ImageDecode(Failure::new(
                "NVDEC decoded zero frames from MP4 video",
            ))));
        }

        let mut frames = Vec::with_capacity(decoded_nv12.len());
        let mut cached_lut: Option<(bool, ColorMatrix, YuvLut)> = None;

        // Consume each NV12 frame in place so its Y/UV planes and full-resolution RGB8 buffer drop
        // immediately after resizing to `(target_width, target_height)`.
        for frame in decoded_nv12 {
            let width = frame.width as usize;
            let height = frame.height as usize;
            if width != expected_src_width || height != expected_src_height {
                return Err(Error::frontend(FrontendError::ImageDecode(Failure::new(
                    format!(
                        "decoded H.264 frame dimensions ({width}x{height}) differ from MP4 track metadata ({expected_src_width}x{expected_src_height})"
                    ),
                ))));
            }
            let matrix = ColorMatrix::from_h264(frame.matrix_coefficients)?;
            let lut = match &mut cached_lut {
                Some((cached_range, cached_matrix, lut))
                    if *cached_range == frame.full_range && *cached_matrix == matrix =>
                {
                    lut
                }
                slot => {
                    *slot = Some((
                        frame.full_range,
                        matrix,
                        YuvLut::new(frame.full_range, matrix),
                    ));
                    &slot.as_ref().unwrap().2
                }
            };
            let rgb = nv12_to_rgb8_with_lut(&frame.y_plane, &frame.uv_plane, width, height, lut)?;
            drop(frame);
            let resized = if rgb.width() == target_width && rgb.height() == target_height {
                rgb
            } else {
                let pixels = resize::resize(&rgb, target_width, target_height);
                drop(rgb);
                RgbImage::new(target_width, target_height, pixels)?
            };
            frames.push(Arc::new(resized));
        }

        Ok(frames)
    }
}

impl VideoDecoder for NvdecVideoDecoder {
    fn probe_mp4(
        &self,
        mp4_bytes: &[u8],
        cfg: &VideoConfig,
        limits: ImageLimits,
        timestamp_mode: ChunkTimestampMode,
    ) -> Result<VideoTrackProbe> {
        let demux_limits = self.demux_limits(limits);
        let track = tinymp4::demux_h264_mp4(mp4_bytes, &demux_limits).map_err(|e| {
            Error::frontend(FrontendError::ImageDecode(Failure::caused_by(
                format!("invalid MP4 video: {e}"),
                e,
            )))
        })?;
        let keep_indices = sample_frame_indices(
            track.samples.len(),
            track.fps(),
            f64::from(cfg.fps),
            cfg.min_frames,
            cfg.max_frames,
            cfg.temporal_patch_size,
        )?;
        let closed_keyframes = closed_gop_keyframes(&track.samples);
        let mut display_pts: Vec<i64> = track.samples.iter().map(|s| s.pts).collect();
        display_pts.sort_unstable();
        let kept_pts_secs: Vec<f64> = keep_indices
            .iter()
            .map(|&idx| track.raw_pts_to_secs(display_pts[idx]))
            .collect();
        let chunk_timestamps_ms = chunk_timestamps_ms_for_mode(&kept_pts_secs, cfg.chunk_frames, timestamp_mode);
        Ok(VideoTrackProbe {
            width: track.width as usize,
            height: track.height as usize,
            seek_plan: VideoSeekPlan {
                sample_count: track.samples.len(),
                keep_indices,
                closed_gop_keyframes: closed_keyframes,
            },
            chunk_timestamps_ms,
        })
    }

    fn decode_mp4_window(
        &self,
        mp4_bytes: &[u8],
        cfg: &VideoConfig,
        limits: ImageLimits,
        seek_plan: &VideoSeekPlan,
        expected_src_width: usize,
        expected_src_height: usize,
        target_width: usize,
        target_height: usize,
        start_frame: usize,
        min_needed: usize,
        max_keep: usize,
    ) -> Result<Vec<Arc<RgbImage>>> {
        if self.undrained.load(Ordering::Acquire) {
            return Err(Error::execution(
                ExecutionError::Drain,
                "NVDEC decoder is disabled after an unconfirmed CUDA stream drain",
            ));
        }
        let demux_limits = self.demux_limits(limits);
        let mut track = tinymp4::demux_h264_mp4(mp4_bytes, &demux_limits).map_err(|e| {
            Error::frontend(FrontendError::ImageDecode(Failure::caused_by(
                format!("invalid MP4 video: {e}"),
                e,
            )))
        })?;
        if track.samples.len() != seek_plan.sample_count {
            return Err(Error::frontend(FrontendError::ImageDecode(Failure::new(
                "video track sample count differs from admission probe",
            ))));
        }
        let capped_keep = cap_window_for_nv12_ram(
            max_keep,
            min_needed,
            expected_src_width,
            expected_src_height,
            cfg.chunk_frames,
        );
        let end = start_frame
            .saturating_add(capped_keep)
            .min(seek_plan.keep_indices.len());
        if start_frame >= seek_plan.keep_indices.len() || start_frame >= end {
            return Err(Error::frontend(FrontendError::ImageDecode(Failure::new(
                "requested video frame window is out of range",
            ))));
        }
        let slice = &seek_plan.keep_indices[start_frame..end];
        let kf = latest_closed_gop_keyframe(&seek_plan.closed_gop_keyframes, slice[0]);
        if kf == 0 {
            self.decode_selected(
                &track,
                slice,
                demux_limits,
                expected_src_width,
                expected_src_height,
                target_width,
                target_height,
            )
        } else {
            track.samples.drain(..kf);
            let shifted: Vec<usize> = slice.iter().map(|&idx| idx - kf).collect();
            self.decode_selected(
                &track,
                &shifted,
                demux_limits,
                expected_src_width,
                expected_src_height,
                target_width,
                target_height,
            )
        }
    }

    fn is_undrained(&self) -> bool {
        self.undrained.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_config_validates_generic_temporal_and_chunk_bounds() {
        let valid_pair = VideoInputSettings {
            temporal_patch_size: 2,
            chunk_frames: 2,
            fps: 2.0,
            min_frames: 4,
            max_frames: 768,
            min_pixels: 65_536,
            max_pixels: 786_432,
            framing: VideoFramingKind::TimestampedBracketed,
        };
        let cfg = VideoConfig::from_settings(&valid_pair).unwrap();
        assert_eq!(cfg.temporal_patch_size, 2);
        assert_eq!(cfg.chunk_frames, 2);
        assert_eq!(cfg.framing, VideoFramingKind::TimestampedBracketed);

        // Multi-frame 2D chunk (for example MoonViT3D temporal_patch_size=1, chunk_frames=4).
        let valid_chunk4 = VideoInputSettings {
            temporal_patch_size: 1,
            chunk_frames: 4,
            framing: VideoFramingKind::Contiguous,
            ..valid_pair
        };
        assert_eq!(VideoConfig::from_settings(&valid_chunk4).unwrap().chunk_frames, 4);

        for bad in [
            VideoInputSettings { temporal_patch_size: 0, ..valid_pair },
            VideoInputSettings { temporal_patch_size: 3, chunk_frames: 3, ..valid_pair },
            VideoInputSettings { chunk_frames: 3, ..valid_pair },
            VideoInputSettings { fps: 0.0, ..valid_pair },
            VideoInputSettings { min_frames: 8, max_frames: 4, ..valid_pair },
            VideoInputSettings { min_pixels: 1000, max_pixels: 500, ..valid_pair },
        ] {
            assert!(VideoConfig::from_settings(&bad).is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn sampling_keeps_short_low_fps_and_uniformly_samples_long_or_high_fps() {
        assert_eq!(
            sample_frame_indices(6, 1.5, 2.0, 4, 768, 2).unwrap(),
            vec![0, 1, 2, 3, 4, 5]
        );
        assert_eq!(
            sample_frame_indices(4, 2.0, 2.0, 4, 768, 2).unwrap(),
            vec![0, 1, 2, 3]
        );
        let long_low = sample_frame_indices(1800, 2.0, 2.0, 4, 12, 2).unwrap();
        assert_eq!(long_low.len(), 12);
        assert_eq!(long_low[0], 0);
        assert_eq!(*long_low.last().unwrap(), 1650);
        assert!(long_low.windows(2).all(|w| w[0] < w[1]));

        assert_eq!(
            sample_frame_indices(6, 0.0, 2.0, 4, 12, 2).unwrap(),
            vec![0, 1, 2, 3, 4, 5]
        );
        let long_missing = sample_frame_indices(120, 0.0, 2.0, 4, 12, 2).unwrap();
        assert_eq!(long_missing.len(), 12);
        assert_eq!(long_missing[0], 0);
        assert_eq!(*long_missing.last().unwrap(), 110);

        let sampled = sample_frame_indices(64, 8.0, 2.0, 4, 768, 2).unwrap();
        assert_eq!(sampled.len(), 16);
        assert_eq!(sampled[0], 0);
        assert_eq!(sampled[1], 4);
        assert_eq!(sampled[15], 60);
        assert!(sampled.windows(2).all(|w| w[0] < w[1]));

        let capped = sample_frame_indices(600, 30.0, 2.0, 4, 12, 2).unwrap();
        assert_eq!(capped.len(), 12);
        assert!(capped.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn chunk_timestamps_match_midpoints_across_chunk_sizes() {
        let pts = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
        assert_eq!(
            chunk_timestamps_ms_for_mode(&pts, 2, ChunkTimestampMode::Midpoint),
            vec![250, 1250, 2250]
        );
        assert_eq!(
            chunk_timestamps_ms_for_mode(&pts, 1, ChunkTimestampMode::Midpoint),
            vec![0, 500, 1000, 1500, 2000, 2500]
        );
        assert_eq!(
            chunk_timestamps_ms_for_mode(&[0.0, 0.5, 1.0], 2, ChunkTimestampMode::Midpoint),
            vec![250, 1000]
        );
        // ChunkStart mode selects each chunk's leading frame PTS (matching Glm5NextProcessor timestamps[::2]).
        assert_eq!(
            chunk_timestamps_ms_for_mode(&pts, 2, ChunkTimestampMode::ChunkStart),
            vec![0, 1000, 2000]
        );
        assert_eq!(
            chunk_timestamps_ms_for_mode(&[0.2, 0.7, 1.2, 1.7], 2, ChunkTimestampMode::ChunkStart),
            vec![200, 1200]
        );
        assert_eq!(
            chunk_timestamps_ms_for_mode(&[0.0, 0.5, 1.0], 2, ChunkTimestampMode::ChunkStart),
            vec![0, 1000]
        );
    }

    #[test]
    fn nv12_to_rgb8_matches_bt709_bt601_bt2020_and_rejects_unsupported_matrices() {
        let y = [16u8, 235, 16, 235];
        let uv = [128u8, 128];
        let rgb = nv12_to_rgb8(&y, &uv, 2, 2, false, 1).unwrap();
        assert_eq!(&rgb.pixels()[0..3], &[0, 0, 0]);
        assert_eq!(&rgb.pixels()[3..6], &[255, 255, 255]);

        let rgb = nv12_to_rgb8(&[63u8; 4], &[102u8, 240], 2, 2, false, 1).unwrap();
        let p = &rgb.pixels()[0..3];
        assert!(p[0] >= 253 && p[1] <= 3 && p[2] <= 3, "got {p:?}");

        let rgb_full = nv12_to_rgb8(&[128u8; 4], &[128u8, 128], 2, 2, true, 1).unwrap();
        assert_eq!(&rgb_full.pixels()[0..3], &[128, 128, 128]);

        let rgb601 = nv12_to_rgb8(&[81u8; 4], &[90u8, 240], 2, 2, false, 6).unwrap();
        let p601 = &rgb601.pixels()[0..3];
        assert!(p601[0] >= 253 && p601[1] <= 3 && p601[2] <= 3, "got {p601:?}");

        let rgb2020 = nv12_to_rgb8(&[74u8; 4], &[96u8, 240], 2, 2, false, 9).unwrap();
        let p2020 = &rgb2020.pixels()[0..3];
        assert!(p2020[0] >= 253 && p2020[1] <= 3 && p2020[2] <= 3, "got {p2020:?}");

        for bad_matrix in [0u8, 4, 7, 10] {
            let err = nv12_to_rgb8(&[128u8; 4], &[128u8, 128], 2, 2, false, bad_matrix)
                .unwrap_err()
                .to_string();
            assert!(err.contains("matrix_coefficients"), "{bad_matrix}: {err}");
        }

        assert!(nv12_to_rgb8(&[16; 3], &[128; 2], 3, 1, false, 1).is_err());
        assert!(nv12_to_rgb8(&[16; 3], &[128; 2], 2, 2, false, 1).is_err());
    }

    #[test]
    fn keep_tracker_rejects_skipped_or_truncated_display_frames() {
        let keep = [0usize, 2, 4];
        let mut ok = KeepTracker::new(&keep);
        assert_eq!(ok.next_action(0), tinymp4::KeepAction::Keep);
        assert_eq!(ok.next_action(1), tinymp4::KeepAction::Skip);
        assert_eq!(ok.next_action(2), tinymp4::KeepAction::Keep);
        assert_eq!(ok.next_action(3), tinymp4::KeepAction::Skip);
        assert_eq!(ok.next_action(4), tinymp4::KeepAction::Keep);
        assert_eq!(ok.next_action(5), tinymp4::KeepAction::Stop);
        ok.verify_complete(3).unwrap();
        assert!(ok.verify_complete(2).is_err());

        let mut skipped = KeepTracker::new(&keep);
        assert_eq!(skipped.next_action(0), tinymp4::KeepAction::Keep);
        assert_eq!(skipped.next_action(3), tinymp4::KeepAction::Stop);
        assert!(skipped.verify_complete(1).is_err());
    }

    #[test]
    fn transient_nv12_ram_cap_bounds_4k_windows_while_preserving_chunk_minimum() {
        // 4K UHD NV12 frame = 4096 * 2160 * 3 / 2 = 13,271,040 B -> 64 MiB fits 5 frames -> 4 (aligned to 2).
        assert_eq!(cap_window_for_nv12_ram(64, 2, 4096, 2160, 2), 4);
        // 1080p NV12 frame = 1920 * 1080 * 3 / 2 = 3,110,400 B -> 64 MiB fits 21 frames -> 20 (aligned to 2).
        assert_eq!(cap_window_for_nv12_ram(64, 2, 1920, 1080, 2), 20);
        // Minimum needed frames (one chunk) is always preserved.
        assert_eq!(cap_window_for_nv12_ram(64, 4, 4096, 2160, 4), 4);
    }

    #[test]
    fn nvdec_probes_and_decodes_h264_mp4_on_gpu() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        use std::ffi::{c_int, c_uint};

        #[cfg(target_os = "windows")]
        let lib_name = "nvcuda.dll";
        #[cfg(not(target_os = "windows"))]
        let lib_name = "libcuda.so.1";

        let lib = unsafe { libloading::Library::new(lib_name) }.expect("load CUDA driver");
        let (ctx, stream, stream_destroy, primary_ctx_release, mp4) = unsafe {
            let cu_init = *lib
                .get::<unsafe extern "system" fn(c_uint) -> c_int>(b"cuInit\0")
                .unwrap();
            let retain = *lib
                .get::<unsafe extern "system" fn(*mut *mut c_void, c_int) -> c_int>(
                    b"cuDevicePrimaryCtxRetain\0",
                )
                .unwrap();
            let set_ctx = *lib
                .get::<unsafe extern "system" fn(*mut c_void) -> c_int>(b"cuCtxSetCurrent\0")
                .unwrap();
            let stream_create = *lib
                .get::<unsafe extern "system" fn(*mut *mut c_void, c_uint) -> c_int>(
                    b"cuStreamCreate\0",
                )
                .unwrap();
            let mem_alloc = *lib
                .get::<unsafe extern "system" fn(*mut u64, usize) -> c_int>(b"cuMemAlloc_v2\0")
                .unwrap();
            let mem_free = *lib
                .get::<unsafe extern "system" fn(u64) -> c_int>(b"cuMemFree_v2\0")
                .unwrap();
            let memcpy_htod = *lib
                .get::<unsafe extern "system" fn(u64, *const c_void, usize) -> c_int>(
                    b"cuMemcpyHtoD_v2\0",
                )
                .unwrap();
            let stream_destroy = *lib
                .get::<unsafe extern "system" fn(*mut c_void) -> c_int>(b"cuStreamDestroy_v2\0")
                .unwrap();
            let primary_ctx_release = *lib
                .get::<unsafe extern "system" fn(c_int) -> c_int>(b"cuDevicePrimaryCtxRelease_v2\0")
                .unwrap();

            assert_eq!(cu_init(0), 0, "cuInit failed");
            let mut ctx = std::ptr::null_mut();
            assert_eq!(retain(&mut ctx, 0), 0, "cuDevicePrimaryCtxRetain failed");
            assert_eq!(set_ctx(ctx), 0, "cuCtxSetCurrent failed");
            let mut stream = std::ptr::null_mut();
            assert_eq!(stream_create(&mut stream, 1), 0, "cuStreamCreate failed");

            let (width, height) = (256u32, 192u32);
            let lumas: Vec<u8> = (0..36u8).map(|i| 20 + i * 6).collect();
            let mut raw =
                Vec::with_capacity((width as usize * height as usize * 3 / 2) * lumas.len());
            for &y_val in &lumas {
                raw.extend(std::iter::repeat_n(y_val, (width * height) as usize));
                raw.extend(std::iter::repeat_n(128u8, (width * height / 2) as usize));
            }
            let mut dptr = 0u64;
            assert_eq!(mem_alloc(&mut dptr, raw.len()), 0, "cuMemAlloc_v2 failed");
            assert_eq!(
                memcpy_htod(dptr, raw.as_ptr().cast(), raw.len()),
                0,
                "cuMemcpyHtoD_v2 failed"
            );

            let nvenc = tinymp4::NvencLibrary::load().expect("load NVENC for fixture");
            let encoded = nvenc
                .encode_nv12_clip(
                    ctx,
                    stream,
                    &tinymp4::Nv12ClipInput {
                        device_ptr: dptr,
                        width,
                        height,
                        frame_count: lumas.len(),
                        fps: 4,
                    },
                    &tinymp4::H264EncodeConfig {
                        target_quality: 16,
                        gop_length: 8,
                    },
                )
                .expect("NVENC encode fixture");
            assert_eq!(mem_free(dptr), 0);
            let mp4 = tinymp4::mux_mp4(&encoded, None).expect("mux fixture MP4");
            (ctx, stream, stream_destroy, primary_ctx_release, mp4)
        };

        let decoder = unsafe { NvdecVideoDecoder::probe(ctx) }.expect("probe NVDEC");
        assert!(decoder.capabilities().max_width >= 1920);
        assert!(!decoder.is_undrained());

        let cfg = VideoConfig {
            temporal_patch_size: 2,
            chunk_frames: 2,
            fps: 2.0,
            min_frames: 4,
            max_frames: 768,
            min_pixels: 4096,
            max_pixels: 65_536,
            framing: VideoFramingKind::TimestampedBracketed,
        };
        let limits = ImageLimits::default();
        let probe = decoder
            .probe_mp4(&mp4, &cfg, limits, ChunkTimestampMode::Midpoint)
            .expect("probe MP4");
        assert_eq!((probe.width, probe.height), (256, 192));
        assert_eq!(probe.seek_plan.keep_indices.len(), 18);
        assert_eq!(probe.seek_plan.closed_gop_keyframes, vec![0, 8, 16, 24, 32]);
        assert_eq!(
            probe.chunk_timestamps_ms,
            vec![250, 1250, 2250, 3250, 4250, 5250, 6250, 7250, 8250]
        );
        let glm_probe = decoder
            .probe_mp4(&mp4, &cfg, limits, ChunkTimestampMode::ChunkStart)
            .expect("probe MP4 chunk-start");
        assert_eq!(
            glm_probe.chunk_timestamps_ms,
            vec![0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]
        );

        let full = decoder
            .decode_mp4_window(
                &mp4,
                &cfg,
                limits,
                &probe.seek_plan,
                256,
                192,
                256,
                192,
                0,
                2,
                18,
            )
            .expect("full lazy window decode");
        assert!(!decoder.is_undrained());
        assert_eq!(full.len(), 18);
        let mut prev_mean = -1.0f64;
        for frame in &full {
            let mean: f64 = frame.pixels().iter().map(|&b| f64::from(b)).sum::<f64>()
                / frame.pixels().len() as f64;
            assert!(
                mean > prev_mean + 5.0,
                "expected increasing luma, got {mean:.1} after {prev_mean:.1}"
            );
            prev_mean = mean;
        }

        // Cross-GOP window and non-zero offset inside final GOP match full decode bit-for-bit.
        let cross_gop = decoder
            .decode_mp4_window(
                &mp4,
                &cfg,
                limits,
                &probe.seek_plan,
                256,
                192,
                256,
                192,
                10,
                2,
                4,
            )
            .expect("cross-GOP window decode");
        assert_eq!(cross_gop.len(), 4);
        for (idx, frame) in cross_gop.iter().enumerate() {
            assert_eq!(frame.pixels(), full[10 + idx].pixels());
        }
        let tail_offset = decoder
            .decode_mp4_window(
                &mp4,
                &cfg,
                limits,
                &probe.seek_plan,
                256,
                192,
                256,
                192,
                17,
                1,
                1,
            )
            .expect("tail-GOP window decode");
        assert_eq!(tail_offset.len(), 1);
        assert_eq!(tail_offset[0].pixels(), full[17].pixels());

        drop(decoder);
        unsafe {
            let _ = stream_destroy(stream);
            let _ = primary_ctx_release(0);
        }
    }

    #[test]
    fn run_serialized_decode_latches_undrained_before_releasing_lock() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicUsize;

        let lock = Arc::new(Mutex::new(()));
        let undrained = Arc::new(AtomicBool::new(false));
        let started = Arc::new(Barrier::new(2));
        let second_invoked = Arc::new(AtomicUsize::new(0));

        let lock1 = lock.clone();
        let undrained1 = undrained.clone();
        let started1 = started.clone();
        let t1 = std::thread::spawn(move || {
            run_serialized_decode(&lock1, &undrained1, || -> tinymp4::Result<()> {
                started1.wait();
                std::thread::sleep(std::time::Duration::from_millis(20));
                Err(tinymp4::Error::NvdecDecode {
                    drained: false,
                    message: "simulated stream sync failure".to_owned(),
                })
            })
        });

        started.wait();
        let lock2 = lock.clone();
        let undrained2 = undrained.clone();
        let second_invoked2 = second_invoked.clone();
        let t2 = std::thread::spawn(move || {
            run_serialized_decode(&lock2, &undrained2, || -> tinymp4::Result<()> {
                second_invoked2.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
        });

        let r1 = t1.join().unwrap();
        let r2 = t2.join().unwrap();
        assert!(matches!(r1, Err(Error::Execution(ExecutionError::Drain(_)))));
        assert!(matches!(r2, Err(Error::Execution(ExecutionError::Drain(_)))));
        assert_eq!(second_invoked.load(Ordering::Relaxed), 0);
        assert!(undrained.load(Ordering::Acquire));

        let clean_lock = Mutex::new(());
        let clean_undrained = AtomicBool::new(false);
        let drained_err = run_serialized_decode(&clean_lock, &clean_undrained, || -> tinymp4::Result<()> {
            Err(tinymp4::Error::NvdecDecode {
                drained: true,
                message: "bad packet".to_owned(),
            })
        });
        assert!(matches!(drained_err, Err(Error::Frontend(_))));
        assert!(!clean_undrained.load(Ordering::Acquire));
        assert_eq!(
            run_serialized_decode(&clean_lock, &clean_undrained, || Ok(42)).unwrap(),
            42
        );
    }

    #[test]
    fn closed_gop_keyframes_handle_ippp_bframes_and_open_gop() {
        let make_sample = |pts: i64, keyframe: bool| tinymp4::DemuxedSample {
            offset: 0,
            size: 1,
            dts: 0,
            pts,
            duration: 1,
            keyframe,
        };

        let ippp: Vec<_> = (0..12)
            .map(|i| make_sample(i as i64, i % 4 == 0))
            .collect();
        let kfs = closed_gop_keyframes(&ippp);
        assert_eq!(kfs, vec![0, 4, 8]);
        assert_eq!(latest_closed_gop_keyframe(&kfs, 0), 0);
        assert_eq!(latest_closed_gop_keyframe(&kfs, 3), 0);
        assert_eq!(latest_closed_gop_keyframe(&kfs, 4), 4);
        assert_eq!(latest_closed_gop_keyframe(&kfs, 11), 8);

        let closed_b = vec![
            make_sample(0, true),
            make_sample(3, false),
            make_sample(1, false),
            make_sample(2, false),
            make_sample(4, true),
            make_sample(7, false),
            make_sample(5, false),
            make_sample(6, false),
        ];
        assert_eq!(closed_gop_keyframes(&closed_b), vec![0, 4]);

        let open_b = vec![
            make_sample(0, true),
            make_sample(3, false),
            make_sample(1, false),
            make_sample(2, false),
            make_sample(6, true),
            make_sample(4, false),
            make_sample(5, false),
            make_sample(7, false),
        ];
        assert_eq!(closed_gop_keyframes(&open_b), vec![0]);
    }
}
