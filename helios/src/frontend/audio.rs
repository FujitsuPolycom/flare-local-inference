/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native WAV decoding, resampling, Mel-spectrogram extraction, and audio graph tensor packing.

use crate::{AdmissionError, Error, Result};
use sha2::{Digest, Sha256};
use std::{borrow::Cow, f64::consts::PI, ops::Range, sync::Arc};

/// Maximum accepted raw WAV payload size (64 MiB).
pub const MAX_AUDIO_FILE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum accepted decoded source samples per channel before resampling.
pub const MAX_SOURCE_SAMPLES: usize = 192_000 * 120;
/// Maximum accepted channels in a WAV stream.
pub const MAX_AUDIO_CHANNELS: u16 = 16;
/// Minimum accepted WAV sample rate in Hz.
pub const MIN_SAMPLE_RATE_HZ: u32 = 1_000;
/// Maximum accepted WAV sample rate in Hz.
pub const MAX_SAMPLE_RATE_HZ: u32 = 384_000;

const WAVE_FORMAT_PCM: u16 = 0x0001;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

// KSDATAFORMAT_SUBTYPE_PCM: 00000001-0000-0010-8000-00aa00389b71
const SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];
// KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: 00000003-0000-0010-8000-00aa00389b71
const SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];

fn invalid_audio(message: impl Into<String>) -> Error {
    Error::admission(AdmissionError::Invalid, message.into())
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum AudioSettings {
    Gemma4(Gemma4AudioSettings),
}

impl AudioSettings {
    pub fn preparation_kind(&self) -> crate::model::contract::AudioPreparationKind {
        match self {
            Self::Gemma4(_) => crate::model::contract::AudioPreparationKind::Gemma4,
        }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gemma4AudioSettings {
    pub sample_rate_hz: u32,
    pub frame_length: u32,
    pub hop_length: u32,
    pub fft_length: u32,
    pub n_mels: u32,
    pub min_frequency: f32,
    pub max_frequency: f32,
    pub mel_floor: f32,
    pub max_audio_tokens: u32,
}

impl Gemma4AudioSettings {
    pub fn validate(&self) -> Result<()> {
        if !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&self.sample_rate_hz) {
            return Err("invalid audio sample_rate_hz".into());
        }
        if self.frame_length == 0
            || self.hop_length == 0
            || self.fft_length < 2
            || self.fft_length < self.frame_length
            || !self.fft_length.is_power_of_two()
            || self.fft_length > 65_536
        {
            return Err("invalid audio STFT frame, hop, or FFT geometry".into());
        }
        if self.n_mels == 0 || self.n_mels > 1024 {
            return Err("invalid audio mel filterbank bin count".into());
        }
        let nyquist = self.sample_rate_hz as f32 * 0.5;
        if !self.min_frequency.is_finite()
            || !self.max_frequency.is_finite()
            || self.min_frequency < 0.0
            || self.min_frequency >= self.max_frequency
            || self.max_frequency > nyquist + 1e-3
        {
            return Err("invalid audio mel frequency bounds".into());
        }
        if !self.mel_floor.is_finite() || self.mel_floor <= 0.0 {
            return Err("invalid audio mel_floor".into());
        }
        if self.max_audio_tokens == 0 {
            return Err("invalid audio max_audio_tokens".into());
        }
        Ok(())
    }
}

/// Decoded mono floating-point audio samples at their source sample rate.
#[derive(Clone, Debug)]
pub struct AudioClip {
    pub sample_rate_hz: u32,
    pub samples: Vec<f32>,
}

/// Extracted Mel frame and soft-token counts for one audio clip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioGeometry {
    pub frames: usize,
    pub tokens: usize,
}

/// Extracted log-Mel features for one clip ready for `GraphKind::Audio` upload.
#[derive(Clone, Debug)]
pub struct ProcessedAudioClip {
    pub geometry: AudioGeometry,
    /// Row-major `[frames, mel_bins]` log-Mel features, shared across multi-choice clones.
    pub mel_features: Arc<[f32]>,
    /// Content hash used for prefix-cache conditioning identity.
    pub identity: [u8; 32],
}

/// Prompt-bound audio clip pairing extracted features with its expanded token span and feature range.
#[derive(Clone, Debug)]
pub struct PreparedAudioInput {
    pub clip: ProcessedAudioClip,
    pub token_span: Range<usize>,
    pub feature_range: Range<usize>,
}

#[derive(Clone, Debug)]
struct MelFilter {
    first_bin: usize,
    weights: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct AudioProcessor {
    settings: AudioSettings,
    capabilities: crate::model::AudioCapabilities,
    window: Vec<f64>,
    /// Sparse per-band HTK Mel filterbank storing each band's contiguous non-zero FFT bin span.
    mel_filters: Vec<MelFilter>,
}

impl AudioProcessor {
    pub fn load(
        settings: AudioSettings,
        capabilities: crate::model::AudioCapabilities,
    ) -> Result<Self> {
        capabilities.validate()?;
        if !capabilities.enabled() {
            return Err("invalid audio limits".into());
        }
        let (window, mel_filters) = match &settings {
            AudioSettings::Gemma4(cfg) => {
                cfg.validate()?;
                if cfg.n_mels as usize != capabilities.mel_bins {
                    return Err("audio frontend n_mels differs from prepared AudioCapacity.mel_bins".into());
                }
                let window = periodic_hann_window(cfg.frame_length as usize);
                let num_freq_bins = cfg.fft_length as usize / 2 + 1;
                let mel_filters = htk_mel_filter_bank(
                    num_freq_bins,
                    cfg.n_mels as usize,
                    cfg.min_frequency as f64,
                    cfg.max_frequency as f64,
                    cfg.sample_rate_hz as f64,
                );
                (window, mel_filters)
            }
        };
        Ok(Self {
            settings,
            capabilities,
            window,
            mel_filters,
        })
    }

    pub fn capabilities(&self) -> &crate::model::AudioCapabilities {
        &self.capabilities
    }

    /// Validate a WAV header and return its Mel frame and audio token geometry without decoding
    /// sample payloads, resampling, or running STFT/Mel extraction.
    pub fn inspect_wav_geometry(&self, bytes: &[u8]) -> Result<AudioGeometry> {
        let parsed = parse_wav_header(bytes)?;
        match &self.settings {
            AudioSettings::Gemma4(cfg) => self
                .gemma4_geometry(cfg, parsed.num_source_samples, parsed.sample_rate_hz)
                .map(|(_, geometry)| geometry),
        }
    }

    pub fn process_wav(&self, bytes: &[u8]) -> Result<ProcessedAudioClip> {
        let parsed = parse_wav_header(bytes)?;
        match &self.settings {
            AudioSettings::Gemma4(cfg) => {
                let (num_samples, geometry) =
                    self.gemma4_geometry(cfg, parsed.num_source_samples, parsed.sample_rate_hz)?;
                let clip = decode_wav_samples(&parsed)?;
                self.extract_gemma4_validated(cfg, &clip, num_samples, geometry)
            }
        }
    }

    #[cfg(test)]
    fn process_pcm(&self, clip: &AudioClip) -> Result<ProcessedAudioClip> {
        if clip.samples.is_empty() {
            return Err(invalid_audio("audio clip contains no samples"));
        }
        if !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&clip.sample_rate_hz) {
            return Err(invalid_audio(format!(
                "unsupported audio sample rate {} Hz",
                clip.sample_rate_hz
            )));
        }
        if clip.samples.len() > MAX_SOURCE_SAMPLES {
            return Err(invalid_audio(format!(
                "audio clip has {} samples, exceeding maximum of {MAX_SOURCE_SAMPLES}",
                clip.samples.len()
            )));
        }
        if !clip.samples.iter().all(|s| s.is_finite()) {
            return Err(invalid_audio("audio clip contains non-finite samples"));
        }
        match &self.settings {
            AudioSettings::Gemma4(cfg) => {
                let (num_samples, geometry) =
                    self.gemma4_geometry(cfg, clip.samples.len(), clip.sample_rate_hz)?;
                self.extract_gemma4_validated(cfg, clip, num_samples, geometry)
            }
        }
    }

    fn gemma4_geometry(
        &self,
        cfg: &Gemma4AudioSettings,
        source_samples: usize,
        sample_rate_hz: u32,
    ) -> Result<(usize, AudioGeometry)> {
        let frame_length = cfg.frame_length as usize;
        let hop_length = cfg.hop_length as usize;
        let pad_left = frame_length / 2;
        let num_samples = expected_resampled_len(source_samples, sample_rate_hz, cfg.sample_rate_hz)?;

        // Exact frame-count invariant matching Gemma4AudioFeatureExtractor._extract_spectrogram:
        // frame_size_for_unfold = frame_length + 1; valid frame i requires
        // i * hop_length + frame_length < pad_left + num_samples.
        // Check frame and token bounds before decoding/resampling to avoid CPU/RAM exhaustion on oversized inputs.
        let padded_len = pad_left
            .checked_add(num_samples)
            .ok_or_else(|| invalid_audio("audio length overflows"))?;
        let num_frames = if padded_len <= frame_length {
            0
        } else {
            (padded_len - frame_length - 1) / hop_length + 1
        };
        if num_frames == 0 {
            return Err(invalid_audio("audio clip is too short to produce a Mel frame"));
        }
        let max_frames = *self
            .capabilities
            .frame_capacities
            .last()
            .ok_or("audio capabilities lack frame capacities")?;
        if num_frames > max_frames {
            return Err(Error::admission(
                AdmissionError::Context,
                format!(
                    "audio clip has {num_frames} Mel frames, exceeding the prepared limit of {max_frames}",
                ),
            ));
        }
        let tokens = num_frames.div_ceil(self.capabilities.frames_per_feature);
        if tokens > cfg.max_audio_tokens as usize || tokens > self.capabilities.features_per_request
        {
            return Err(Error::admission(
                AdmissionError::Context,
                format!(
                    "audio clip requires {tokens} audio tokens, exceeding the prepared limit of {}",
                    (cfg.max_audio_tokens as usize).min(self.capabilities.features_per_request)
                ),
            ));
        }
        Ok((
            num_samples,
            AudioGeometry {
                frames: num_frames,
                tokens,
            },
        ))
    }

    fn extract_gemma4_validated(
        &self,
        cfg: &Gemma4AudioSettings,
        clip: &AudioClip,
        num_samples: usize,
        geometry: AudioGeometry,
    ) -> Result<ProcessedAudioClip> {
        let frame_length = cfg.frame_length as usize;
        let hop_length = cfg.hop_length as usize;
        let fft_length = cfg.fft_length as usize;
        let n_mels = cfg.n_mels as usize;
        let pad_left = frame_length / 2;
        let num_frames = geometry.frames;
        let tokens = geometry.tokens;
        let resampled = resample_to(&clip.samples, clip.sample_rate_hz, cfg.sample_rate_hz)?;
        debug_assert_eq!(resampled.len(), num_samples);

        let num_freq_bins = fft_length / 2 + 1;
        let mel_floor = cfg.mel_floor as f64;
        let mut mel_features = vec![0.0f32; num_frames * n_mels];
        let mut fft_re = vec![0.0f64; fft_length];
        let mut fft_im = vec![0.0f64; fft_length];
        let mut magnitudes = vec![0.0f64; num_freq_bins];

        for frame_idx in 0..num_frames {
            fft_re.fill(0.0);
            fft_im.fill(0.0);
            let frame_start = frame_idx * hop_length;
            for j in 0..frame_length {
                let pos = frame_start + j;
                if pos >= pad_left {
                    fft_re[j] = (resampled[pos - pad_left] as f64) * self.window[j];
                }
            }
            fft_radix2_inplace(&mut fft_re, &mut fft_im);
            for k in 0..num_freq_bins {
                magnitudes[k] = fft_re[k].hypot(fft_im[k]);
            }
            let out_row = &mut mel_features[frame_idx * n_mels..(frame_idx + 1) * n_mels];
            for (filter, out) in self.mel_filters.iter().zip(out_row.iter_mut()) {
                let mut acc = 0.0f64;
                for (offset, &w) in filter.weights.iter().enumerate() {
                    acc += magnitudes[filter.first_bin + offset] * w;
                }
                *out = (acc + mel_floor).ln() as f32;
            }
        }

        let mut hasher = Sha256::new();
        hasher.update(b"flare-audio-gemma4-v1\0");
        hasher.update(cfg.sample_rate_hz.to_le_bytes());
        hasher.update(cfg.frame_length.to_le_bytes());
        hasher.update(cfg.hop_length.to_le_bytes());
        hasher.update(cfg.fft_length.to_le_bytes());
        hasher.update(cfg.n_mels.to_le_bytes());
        hasher.update((num_frames as u64).to_le_bytes());
        hasher.update((tokens as u64).to_le_bytes());
        for &val in &mel_features {
            hasher.update(val.to_le_bytes());
        }
        let identity: [u8; 32] = hasher.finalize().into();

        Ok(ProcessedAudioClip {
            geometry,
            mel_features: Arc::from(mel_features),
            identity,
        })
    }
}

#[derive(Clone, Copy)]
enum WavSampleFormat {
    Pcm16,
    Float32,
}

struct ParsedWav<'a> {
    format: WavSampleFormat,
    channels: u16,
    sample_rate_hz: u32,
    block_align: u16,
    num_source_samples: usize,
    data: &'a [u8],
}

fn parse_wav_header(bytes: &[u8]) -> Result<ParsedWav<'_>> {
    if bytes.len() < 12 {
        return Err(invalid_audio("WAV data is truncated before the RIFF header"));
    }
    if bytes.len() > MAX_AUDIO_FILE_BYTES {
        return Err(invalid_audio(format!(
            "WAV payload exceeds maximum size of {MAX_AUDIO_FILE_BYTES} bytes"
        )));
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(invalid_audio("invalid WAV header: expected RIFF/WAVE"));
    }
    let riff_size = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let riff_end = riff_size
        .checked_add(8)
        .ok_or_else(|| invalid_audio("WAV RIFF chunk size overflows"))?;
    if riff_end < 12 || riff_end > bytes.len() || bytes.len() - riff_end > (riff_end & 1) {
        return Err(invalid_audio("invalid WAV RIFF chunk size"));
    }

    struct FmtChunk {
        format: WavSampleFormat,
        channels: u16,
        sample_rate_hz: u32,
        block_align: u16,
    }

    let mut fmt: Option<FmtChunk> = None;
    let mut data_slice: Option<&[u8]> = None;

    let mut cursor = 12usize;
    while cursor + 8 <= riff_end {
        let chunk_id = &bytes[cursor..cursor + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[cursor + 4],
            bytes[cursor + 5],
            bytes[cursor + 6],
            bytes[cursor + 7],
        ]) as usize;
        let payload_start = cursor + 8;
        let payload_end = payload_start
            .checked_add(chunk_size)
            .ok_or_else(|| invalid_audio("WAV chunk size overflows"))?;
        if payload_end > riff_end {
            return Err(invalid_audio("WAV chunk extends past end of payload"));
        }
        let payload = &bytes[payload_start..payload_end];
        if chunk_id == b"fmt " {
            if fmt.is_some() {
                return Err(invalid_audio("WAV payload contains duplicate fmt chunk"));
            }
            if payload.len() < 16 {
                return Err(invalid_audio("WAV fmt chunk is truncated"));
            }
            let raw_format = u16::from_le_bytes([payload[0], payload[1]]);
            let channels = u16::from_le_bytes([payload[2], payload[3]]);
            let sample_rate_hz =
                u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let block_align = u16::from_le_bytes([payload[12], payload[13]]);
            let bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);

            if channels == 0 || channels > MAX_AUDIO_CHANNELS {
                return Err(invalid_audio(format!(
                    "unsupported WAV channel count {channels}"
                )));
            }
            if !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&sample_rate_hz) {
                return Err(invalid_audio(format!(
                    "unsupported WAV sample rate {sample_rate_hz} Hz"
                )));
            }
            let format = match (raw_format, bits_per_sample) {
                (WAVE_FORMAT_PCM, 16) => WavSampleFormat::Pcm16,
                (WAVE_FORMAT_IEEE_FLOAT, 32) => WavSampleFormat::Float32,
                (WAVE_FORMAT_EXTENSIBLE, bits) => {
                    if payload.len() < 40 {
                        return Err(invalid_audio("WAV extensible fmt chunk is truncated"));
                    }
                    let cb_size = u16::from_le_bytes([payload[16], payload[17]]) as usize;
                    if cb_size < 22 || payload.len() < 18 + cb_size {
                        return Err(invalid_audio(format!(
                            "invalid WAV extensible cbSize {cb_size} for {}-byte fmt chunk",
                            payload.len()
                        )));
                    }
                    let valid_bits = u16::from_le_bytes([payload[18], payload[19]]);
                    if valid_bits != 0 && valid_bits != bits {
                        return Err(invalid_audio(format!(
                            "unsupported WAV extensible valid bit depth {valid_bits} in {bits}-bit container"
                        )));
                    }
                    let subformat = &payload[24..40];
                    if subformat == SUBTYPE_PCM && bits == 16 {
                        WavSampleFormat::Pcm16
                    } else if subformat == SUBTYPE_IEEE_FLOAT && bits == 32 {
                        WavSampleFormat::Float32
                    } else {
                        return Err(invalid_audio(
                            "unsupported WAV extensible format; expected PCM 16-bit or IEEE float32",
                        ));
                    }
                }
                _ => {
                    return Err(invalid_audio(format!(
                        "unsupported WAV audio format {raw_format} ({bits_per_sample}-bit); expected PCM 16-bit or IEEE float32"
                    )));
                }
            };
            let bytes_per_sample = match format {
                WavSampleFormat::Pcm16 => 2u16,
                WavSampleFormat::Float32 => 4u16,
            };
            let expected_align = channels
                .checked_mul(bytes_per_sample)
                .ok_or_else(|| invalid_audio("WAV block alignment overflows"))?;
            if block_align != expected_align {
                return Err(invalid_audio("WAV block_align does not match channels and bit depth"));
            }
            fmt = Some(FmtChunk {
                format,
                channels,
                sample_rate_hz,
                block_align,
            });
        } else if chunk_id == b"data" {
            if data_slice.is_some() {
                return Err(invalid_audio("WAV payload contains duplicate data chunk"));
            }
            data_slice = Some(payload);
        }
        // RIFF chunks are padded to an even byte boundary.
        let padded_size = chunk_size + (chunk_size & 1);
        cursor = payload_start
            .checked_add(padded_size)
            .ok_or_else(|| invalid_audio("WAV chunk offset overflows"))?;
    }
    if cursor < riff_end {
        return Err(invalid_audio("WAV payload has truncated trailing chunk header"));
    }

    let fmt = fmt.ok_or_else(|| invalid_audio("WAV payload is missing fmt chunk"))?;
    let data = data_slice.ok_or_else(|| invalid_audio("WAV payload is missing data chunk"))?;
    if data.is_empty() {
        return Err(invalid_audio("WAV data chunk is empty"));
    }
    let align = fmt.block_align as usize;
    if !data.len().is_multiple_of(align) {
        return Err(invalid_audio("WAV data chunk is truncated mid-frame"));
    }
    let num_source_samples = data.len() / align;
    if num_source_samples > MAX_SOURCE_SAMPLES {
        return Err(invalid_audio(format!(
            "WAV clip has {num_source_samples} frames, exceeding maximum of {MAX_SOURCE_SAMPLES}"
        )));
    }
    Ok(ParsedWav {
        format: fmt.format,
        channels: fmt.channels,
        sample_rate_hz: fmt.sample_rate_hz,
        block_align: fmt.block_align,
        num_source_samples,
        data,
    })
}

fn decode_wav_samples(parsed: &ParsedWav<'_>) -> Result<AudioClip> {
    let align = parsed.block_align as usize;
    let channels_f64 = parsed.channels as f64;
    let mut samples = Vec::with_capacity(parsed.num_source_samples);

    match parsed.format {
        WavSampleFormat::Pcm16 => {
            for frame in parsed.data.chunks_exact(align) {
                let mut sum = 0.0f64;
                for ch in frame.chunks_exact(2) {
                    let s = i16::from_le_bytes([ch[0], ch[1]]) as f64 / 32768.0;
                    sum += s;
                }
                samples.push((sum / channels_f64) as f32);
            }
        }
        WavSampleFormat::Float32 => {
            for frame in parsed.data.chunks_exact(align) {
                let mut sum = 0.0f64;
                for ch in frame.chunks_exact(4) {
                    let s = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    if !s.is_finite() {
                        return Err(invalid_audio("WAV float32 sample is non-finite"));
                    }
                    sum += s as f64;
                }
                samples.push((sum / channels_f64) as f32);
            }
        }
    }

    Ok(AudioClip {
        sample_rate_hz: parsed.sample_rate_hz,
        samples,
    })
}

/// Strictly decode a RIFF/WAVE payload (PCM16 LE or IEEE float32 LE, mono or multi-channel averaged to mono).
pub fn decode_wav(bytes: &[u8]) -> Result<AudioClip> {
    let parsed = parse_wav_header(bytes)?;
    decode_wav_samples(&parsed)
}

/// Return the output sample count produced by resampling `input_len` samples from `src_rate` to `dst_rate`.
pub fn expected_resampled_len(input_len: usize, src_rate: u32, dst_rate: u32) -> Result<usize> {
    if src_rate == 0 || dst_rate == 0 {
        return Err(invalid_audio("audio sample rate must be positive"));
    }
    if input_len == 0 {
        return Ok(0);
    }
    if src_rate == dst_rate {
        return Ok(input_len);
    }
    let out_len_u128 = (input_len as u128)
        .checked_mul(dst_rate as u128)
        .map(|v| (v + (src_rate as u128 / 2)) / src_rate as u128)
        .ok_or_else(|| invalid_audio("resampled audio length overflows"))?;
    usize::try_from(out_len_u128)
        .ok()
        .filter(|&n| n > 0 && n <= MAX_SOURCE_SAMPLES)
        .ok_or_else(|| invalid_audio("resampled audio length exceeds supported bounds"))
}

/// Resample mono audio from `src_rate` to `dst_rate` using anti-aliased Lanczos-3 windowed sinc.
/// Borrows `samples` without allocating when `src_rate == dst_rate`.
pub fn resample_to<'a>(samples: &'a [f32], src_rate: u32, dst_rate: u32) -> Result<Cow<'a, [f32]>> {
    let out_len = expected_resampled_len(samples.len(), src_rate, dst_rate)?;
    if out_len == 0 || src_rate == dst_rate {
        return Ok(Cow::Borrowed(samples));
    }

    let ratio = dst_rate as f64 / src_rate as f64;
    let cutoff = ratio.min(1.0);
    let a = 3.0f64;
    let radius = (a / cutoff).ceil() as isize;
    let n_src = samples.len() as isize;

    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let center = (i as f64) / ratio;
        let center_idx = center.floor() as isize;
        let start = (center_idx - radius).max(0);
        let end = (center_idx + radius).min(n_src - 1);
        let mut acc = 0.0f64;
        let mut weight_sum = 0.0f64;
        for j in start..=end {
            let x = (center - j as f64) * cutoff;
            if x.abs() < a {
                let w = lanczos_kernel(x, a);
                acc += (samples[j as usize] as f64) * w;
                weight_sum += w;
            }
        }
        let val = if weight_sum > 0.0 {
            (acc / weight_sum).clamp(f32::MIN as f64, f32::MAX as f64) as f32
        } else {
            0.0
        };
        out.push(val);
    }
    Ok(Cow::Owned(out))
}

#[inline]
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

#[inline]
fn lanczos_kernel(x: f64, a: f64) -> f64 {
    sinc(x) * sinc(x / a)
}

/// Periodic Hann window matching `transformers.audio_utils.window_function(n, "hann", periodic=True)`.
fn periodic_hann_window(length: usize) -> Vec<f64> {
    let denom = length as f64;
    (0..length)
        .map(|n| {
            // Cast through f32 to match `window_function(frame_length).astype(np.float32)` in HF.
            let w = (0.5 - 0.5 * (2.0 * PI * n as f64 / denom).cos()) as f32;
            w as f64
        })
        .collect()
}

#[inline]
fn hertz_to_mel_htk(freq: f64) -> f64 {
    2595.0 * (1.0 + freq / 700.0).log10()
}

#[inline]
fn mel_to_hertz_htk(mel: f64) -> f64 {
    700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
}

/// Sparse triangular HTK Mel filterbank matching `transformers.audio_utils.mel_filter_bank(..., norm=None, mel_scale="htk")`.
fn htk_mel_filter_bank(
    num_frequency_bins: usize,
    num_mel_filters: usize,
    min_frequency: f64,
    max_frequency: f64,
    sampling_rate: f64,
) -> Vec<MelFilter> {
    let mel_min = hertz_to_mel_htk(min_frequency);
    let mel_max = hertz_to_mel_htk(max_frequency);
    let points = num_mel_filters + 2;
    let filter_freqs: Vec<f64> = (0..points)
        .map(|i| {
            let mel = mel_min + (mel_max - mel_min) * (i as f64) / ((points - 1) as f64);
            mel_to_hertz_htk(mel)
        })
        .collect();
    let nyquist = (sampling_rate as u64 / 2) as f64;
    let fft_freqs: Vec<f64> = (0..num_frequency_bins)
        .map(|k| nyquist * (k as f64) / ((num_frequency_bins - 1) as f64))
        .collect();

    let mut filters = Vec::with_capacity(num_mel_filters);
    for m in 0..num_mel_filters {
        let left = filter_freqs[m];
        let center = filter_freqs[m + 1];
        let right = filter_freqs[m + 2];
        let mut first_bin = 0usize;
        let mut weights = Vec::new();
        for (k, &f) in fft_freqs.iter().enumerate() {
            let down = (f - left) / (center - left);
            let up = (right - f) / (right - center);
            let w = down.min(up).max(0.0);
            if w != 0.0 {
                if weights.is_empty() {
                    first_bin = k;
                } else {
                    debug_assert_eq!(k, first_bin + weights.len());
                }
                weights.push(w);
            }
        }
        filters.push(MelFilter { first_bin, weights });
    }
    filters
}

/// In-place iterative radix-2 Cooley-Tukey FFT (`re.len() == im.len()`, power of two).
fn fft_radix2_inplace(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = -2.0 * PI / (len as f64);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        let mut start = 0usize;
        while start < n {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half] * w_re - im[start + k + half] * w_im;
                let v_im = re[start + k + half] * w_im + im[start + k + half] * w_re;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
            start += len;
        }
        len <<= 1;
    }
}

pub mod packing {
    use super::ProcessedAudioClip;
    use crate::{
        Result,
        execution::Dtype,
        model::{AudioCapabilities, ModelConfig, inputs::UploadBatch},
        scheduler::RequestHandle,
    };

    pub(crate) fn tensor_layout(
        audio: &AudioCapabilities,
        name: &str,
        frame_capacity: usize,
    ) -> Result<(Dtype, usize)> {
        use Dtype::{Float32, Int32};
        match name {
            "audio_mel_features" => {
                let elements = frame_capacity
                    .checked_mul(audio.mel_bins)
                    .ok_or("audio mel feature buffer extent overflows")?;
                Ok((Float32, elements))
            }
            "audio_num_frames" | "audio_num_features" | "audio_feature_offset" => Ok((Int32, 1)),
            _ => Err(format!("audio layout has no tensor {name}").into()),
        }
    }

    pub(crate) fn prepare(
        config: &ModelConfig,
        handle: RequestHandle,
        clip: &ProcessedAudioClip,
        frame_capacity: usize,
        destination_feature_offset: usize,
    ) -> Result<UploadBatch> {
        let audio = &config.contract.audio;
        if !audio.enabled() {
            return Err("audio is not enabled in the prepared contract".into());
        }
        let max_capacity = *audio
            .frame_capacities
            .last()
            .ok_or("missing audio frame capacities")?;
        if clip.geometry.frames == 0
            || clip.geometry.frames > frame_capacity
            || frame_capacity > max_capacity
            || clip.geometry.frames.checked_mul(audio.mel_bins) != Some(clip.mel_features.len())
            || destination_feature_offset
                .checked_add(clip.geometry.tokens)
                .is_none_or(|end| end > audio.features_per_request)
            || handle.slot as usize >= config.limits.max_active
            || handle.generation == 0
            || handle.generation > i64::MAX as u64
        {
            return Err("invalid audio graph input extent".into());
        }
        let num_frames = i32::try_from(clip.geometry.frames)
            .map_err(|_| "audio frame count exceeds int32")?;
        let num_features = i32::try_from(clip.geometry.tokens)
            .map_err(|_| "audio feature count exceeds int32")?;
        let feature_offset = i32::try_from(destination_feature_offset)
            .map_err(|_| "audio feature offset exceeds int32")?;

        let total_floats = frame_capacity
            .checked_mul(audio.mel_bins)
            .ok_or("audio mel buffer extent overflows")?;
        let pad_floats = total_floats - clip.mel_features.len();

        let mut staging = UploadBatch::default();
        staging.put(
            "audio_mel_features",
            0,
            clip.mel_features
                .iter()
                .copied()
                .chain(std::iter::repeat_n(0.0f32, pad_floats))
                .flat_map(f32::to_le_bytes),
        );
        staging.i32("audio_num_frames", 0, [num_frames]);
        staging.i32("audio_num_features", 0, [num_features]);
        staging.i32("audio_feature_offset", 0, [feature_offset]);
        Ok(staging)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn wrap_wav(fmt: &[u8], data: &[u8]) -> Vec<u8> {
        let riff_size = (4 + 8 + fmt.len() + 8 + data.len()) as u32;
        let mut buf = Vec::with_capacity(12 + 8 + fmt.len() + 8 + data.len());
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&riff_size.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        buf.extend_from_slice(fmt);
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
        buf.extend_from_slice(data);
        buf
    }

    fn encode_wav(
        sample_rate_hz: u32,
        channels: u16,
        format_tag: u16,
        bits_per_sample: u16,
        data: &[u8],
    ) -> Vec<u8> {
        let block_align = channels * (bits_per_sample / 8);
        let byte_rate = sample_rate_hz * block_align as u32;
        let mut fmt = Vec::with_capacity(16);
        fmt.extend_from_slice(&format_tag.to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&sample_rate_hz.to_le_bytes());
        fmt.extend_from_slice(&byte_rate.to_le_bytes());
        fmt.extend_from_slice(&block_align.to_le_bytes());
        fmt.extend_from_slice(&bits_per_sample.to_le_bytes());
        wrap_wav(&fmt, data)
    }

    pub(crate) fn encode_pcm16_wav(sample_rate_hz: u32, channels: u16, interleaved: &[i16]) -> Vec<u8> {
        let data: Vec<u8> = interleaved.iter().flat_map(|s| s.to_le_bytes()).collect();
        encode_wav(sample_rate_hz, channels, WAVE_FORMAT_PCM, 16, &data)
    }

    pub(crate) fn encode_f32_wav(sample_rate_hz: u32, channels: u16, interleaved: &[f32]) -> Vec<u8> {
        let data: Vec<u8> = interleaved.iter().flat_map(|s| s.to_le_bytes()).collect();
        encode_wav(sample_rate_hz, channels, WAVE_FORMAT_IEEE_FLOAT, 32, &data)
    }

    fn gemma4_processor() -> AudioProcessor {
        AudioProcessor::load(
            AudioSettings::Gemma4(Gemma4AudioSettings {
                sample_rate_hz: 16_000,
                frame_length: 320,
                hop_length: 160,
                fft_length: 512,
                n_mels: 128,
                min_frequency: 0.0,
                max_frequency: 8_000.0,
                mel_floor: 1e-3,
                max_audio_tokens: 750,
            }),
            crate::model::AudioCapabilities {
                feature_slots: 1,
                features_per_request: 750,
                max_clips: 4,
                frames_per_feature: 4,
                frame_capacities: vec![256, 1000, 3000],
                mel_bins: 128,
            },
        )
        .unwrap()
    }

    #[test]
    fn decode_wav_supports_pcm16_f32_and_stereo_downmix() {
        let pcm = encode_pcm16_wav(16_000, 2, &[16384, -16384, 8192, 8192]);
        let decoded = decode_wav(&pcm).unwrap();
        assert_eq!(decoded.sample_rate_hz, 16_000);
        assert_eq!(decoded.samples.len(), 2);
        assert!((decoded.samples[0] - 0.0).abs() < 1e-6);
        assert!((decoded.samples[1] - 0.25).abs() < 1e-6);

        let f32_wav = encode_f32_wav(24_000, 1, &[0.25, -0.5, 0.75]);
        let decoded_f32 = decode_wav(&f32_wav).unwrap();
        assert_eq!(decoded_f32.sample_rate_hz, 24_000);
        assert_eq!(decoded_f32.samples, vec![0.25, -0.5, 0.75]);
    }

    #[test]
    fn decode_wav_rejects_malformed_truncated_and_invalid_inputs_without_panicking() {
        assert!(decode_wav(b"").is_err());
        assert!(decode_wav(b"RIFF\x00\x00\x00\x00WAVE").is_err());
        assert!(decode_wav(b"OggS0123456789abcdef").is_err());
        let mut valid = encode_pcm16_wav(16_000, 1, &[0, 100, 200, 300]);
        // Truncate inside data chunk
        valid.pop();
        assert!(decode_wav(&valid).is_err());
        // Zero sample rate
        let mut zero_rate = encode_pcm16_wav(16_000, 1, &[0, 100]);
        zero_rate[24..28].copy_from_slice(&0u32.to_le_bytes());
        assert!(decode_wav(&zero_rate).is_err());
        // NaN in float32 WAV
        let nan_wav = encode_f32_wav(16_000, 1, &[0.1, f32::NAN]);
        assert!(decode_wav(&nan_wav).is_err());
        // Unsupported 8-bit PCM
        let mut pcm8 = encode_pcm16_wav(16_000, 1, &[0, 100]);
        pcm8[34..36].copy_from_slice(&8u16.to_le_bytes());
        assert!(decode_wav(&pcm8).is_err());
        // Inflated RIFF chunk size (extends past EOF) must be rejected rather than clamped.
        let mut inflated_riff = encode_pcm16_wav(16_000, 1, &[0, 100]);
        let bad_size = (inflated_riff.len() as u32) + 64;
        inflated_riff[4..8].copy_from_slice(&bad_size.to_le_bytes());
        assert!(decode_wav(&inflated_riff).is_err());
        // Trailing bytes past declared RIFF size must be rejected.
        let mut trailing_riff = encode_pcm16_wav(16_000, 1, &[0, 100]);
        trailing_riff.extend_from_slice(&[0u8; 8]);
        assert!(decode_wav(&trailing_riff).is_err());
        // Duplicate fmt chunk must be rejected.
        let base_wav = encode_pcm16_wav(16_000, 1, &[0, 100]);
        let fmt_chunk = &base_wav[12..36];
        let data_chunk = &base_wav[36..];
        let mut dup_fmt = Vec::new();
        dup_fmt.extend_from_slice(b"RIFF");
        dup_fmt.extend_from_slice(&((4 + fmt_chunk.len() * 2 + data_chunk.len()) as u32).to_le_bytes());
        dup_fmt.extend_from_slice(b"WAVE");
        dup_fmt.extend_from_slice(fmt_chunk);
        dup_fmt.extend_from_slice(fmt_chunk);
        dup_fmt.extend_from_slice(data_chunk);
        assert!(decode_wav(&dup_fmt).is_err());
        // Duplicate data chunk (including a NaN first data chunk followed by a clean one) must be rejected.
        let nan_base = encode_f32_wav(16_000, 1, &[f32::NAN, 0.0]);
        let clean_base = encode_f32_wav(16_000, 1, &[0.1, 0.2]);
        let f32_fmt = &nan_base[12..36];
        let nan_data = &nan_base[36..];
        let clean_data = &clean_base[36..];
        let mut dup_data = Vec::new();
        dup_data.extend_from_slice(b"RIFF");
        dup_data.extend_from_slice(&((4 + f32_fmt.len() + nan_data.len() + clean_data.len()) as u32).to_le_bytes());
        dup_data.extend_from_slice(b"WAVE");
        dup_data.extend_from_slice(f32_fmt);
        dup_data.extend_from_slice(nan_data);
        dup_data.extend_from_slice(clean_data);
        assert!(decode_wav(&dup_data).is_err());
    }

    #[test]
    fn resampler_preserves_sine_frequency_from_48khz_to_16khz() {
        let src_rate = 48_000u32;
        let dst_rate = 16_000u32;
        let samples: Vec<f32> = (0..src_rate as usize)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / (src_rate as f32)).sin())
            .collect();
        let resampled = resample_to(&samples, src_rate, dst_rate).unwrap();
        assert_eq!(resampled.len(), dst_rate as usize);
        // Check interior samples away from boundary transients against analytical 16 kHz sine.
        let max_err = (100..15_900)
            .map(|i| {
                let expected =
                    (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / (dst_rate as f32)).sin();
                (resampled[i] - expected).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "resampled sine max_err={max_err}");
    }

    #[test]
    fn gemma4_mel_extractor_matches_huggingface_golden_values() {
        // Golden values computed directly by transformers Gemma4AudioFeatureExtractor()
        // on 1.0 s 16 kHz waveform: 0.5*sin(2*pi*440*t) + 0.25*cos(2*pi*1000*t).
        let proc = gemma4_processor();
        let samples: Vec<f32> = (0..16_000)
            .map(|i| {
                let t = (i as f32) / 16_000.0;
                0.5 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.25 * (2.0 * std::f32::consts::PI * 1000.0 * t).cos()
            })
            .collect();
        let clip = proc
            .process_pcm(&AudioClip {
                sample_rate_hz: 16_000,
                samples,
            })
            .unwrap();
        assert_eq!(clip.geometry.frames, 99);
        assert_eq!(clip.geometry.tokens, 25);
        assert_eq!(clip.mel_features.len(), 99 * 128);

        let golden_frame_0 = [
            -6.9077554f32, 0.8504024, -0.3345306, 0.6612629, 0.1534655, 0.5838097, 0.3088495,
            0.6728187,
        ];
        let golden_frame_10 = [
            -6.9077554f32, -3.8200262, -4.9072704, -3.8724442, -4.3492541, -6.7833133, -6.811862,
            -3.4980114,
        ];
        let golden_frame_50 = [
            -6.9077554f32, -3.8141477, -4.9019427, -3.8796794, -4.3562655, -6.7043009, -6.7495914,
            -3.4964151,
        ];
        let mut max_abs_err = 0.0f32;
        for (frame_idx, golden) in [
            (0usize, &golden_frame_0),
            (10, &golden_frame_10),
            (50, &golden_frame_50),
        ] {
            let row = &clip.mel_features[frame_idx * 128..frame_idx * 128 + 8];
            for (k, (&got, &want)) in row.iter().zip(golden.iter()).enumerate() {
                let err = (got - want).abs();
                max_abs_err = max_abs_err.max(err);
                assert!(
                    err < 1e-4,
                    "frame {frame_idx} bin {k}: got {got}, expected {want}, err {err}"
                );
            }
        }
        assert!(max_abs_err < 1e-4, "max_abs_err={max_abs_err}");

        // Second golden check against HF transformers 5.26.0 Gemma4AudioFeatureExtractor
        // (N=8000 at 16 kHz, float64 phase cast to f32 matching numpy default:
        //  (0.5*sin(2*pi*440*t) + 0.3*sin(2*pi*880*t)).astype(float32)).
        let wav8k: Vec<f32> = (0..8_000)
            .map(|i| {
                let t = (i as f64) / 16_000.0;
                (0.5 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                    + 0.3 * (2.0 * std::f64::consts::PI * 880.0 * t).sin()) as f32
            })
            .collect();
        let clip8k = proc
            .process_pcm(&AudioClip {
                sample_rate_hz: 16_000,
                samples: wav8k,
            })
            .unwrap();
        assert_eq!((clip8k.geometry.frames, clip8k.geometry.tokens), (49, 13));
        let n = clip8k.mel_features.len() as f64;
        let mean = clip8k.mel_features.iter().map(|&v| v as f64).sum::<f64>() / n;
        let var = clip8k
            .mel_features
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / n;
        let std = var.sqrt();
        let min = clip8k.mel_features.iter().copied().fold(f32::INFINITY, f32::min);
        let max = clip8k.mel_features.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!((mean - (-4.32365465)).abs() < 1e-4, "mean={mean}");
        assert!((std - 3.12508845).abs() < 1e-4, "std={std}");
        assert!((min - (-6.90775537)).abs() < 1e-4, "min={min}");
        assert!((max - 3.52741623).abs() < 1e-4, "max={max}");

        let golden8k_f0 = [
            -6.9077554f32, 1.0663325, -0.118789, 0.8752275, 0.3673643, 0.7960911, 0.5210972,
            0.877238,
        ];
        let golden8k_f48 = [
            -6.9077554f32, -4.821682, -5.7589092, -4.0135927, -4.4857378, -4.6087556, -4.8526025,
            -3.7819915,
        ];
        for (frame_idx, golden) in [(0usize, &golden8k_f0), (48, &golden8k_f48)] {
            let row = &clip8k.mel_features[frame_idx * 128..frame_idx * 128 + 8];
            for (k, (&got, &want)) in row.iter().zip(golden.iter()).enumerate() {
                assert!(
                    (got - want).abs() < 1e-4,
                    "8k frame {frame_idx} bin {k}: got {got}, expected {want}"
                );
            }
        }
        // Check HTK mel filterbank column sums[:5] match HF mel_filter_bank and sparse layout
        // stores only non-zero weights (band 0 is all-zero in Gemma 4).
        assert!(proc.mel_filters[0].weights.is_empty());
        let total_sparse_weights: usize = proc.mel_filters.iter().map(|f| f.weights.len()).sum();
        assert!(
            total_sparse_weights < 600,
            "expected sparse filterbank (~512 weights vs 32,896 dense), got {total_sparse_weights}"
        );
        let want_col_sums = [0.0f64, 0.7660077, 0.2339923, 0.6243701, 0.3756299];
        for (m, &want) in want_col_sums.iter().enumerate() {
            let got: f64 = proc.mel_filters[m].weights.iter().sum();
            assert!((got - want).abs() < 1e-5, "col {m}: got {got}, want {want}");
        }

        // Verify sparse filterbank output is bit-for-bit identical to dense accumulation across all frames/bands.
        {
            let mel_min = hertz_to_mel_htk(0.0);
            let mel_max = hertz_to_mel_htk(8_000.0);
            let filter_freqs: Vec<f64> = (0..130)
                .map(|i| mel_to_hertz_htk(mel_min + (mel_max - mel_min) * (i as f64) / 129.0))
                .collect();
            let fft_freqs: Vec<f64> = (0..257).map(|k| 8_000.0 * (k as f64) / 256.0).collect();
            let mut dense = vec![0.0f64; 257 * 128];
            for k in 0..257 {
                for m in 0..128 {
                    let down = (fft_freqs[k] - filter_freqs[m]) / (filter_freqs[m + 1] - filter_freqs[m]);
                    let up = (filter_freqs[m + 2] - fft_freqs[k]) / (filter_freqs[m + 2] - filter_freqs[m + 1]);
                    dense[k * 128 + m] = down.min(up).max(0.0);
                }
            }
            let mags: Vec<f64> = (0..257).map(|k| ((k * 37 + 11) % 97) as f64 * 0.125).collect();
            let mel_floor = 1e-3f64;
            for m in 0..128 {
                let mut dense_acc = 0.0f64;
                for (k, &mag) in mags.iter().enumerate() {
                    let w = dense[k * 128 + m];
                    if w != 0.0 {
                        dense_acc += mag * w;
                    }
                }
                let dense_out = (dense_acc + mel_floor).ln() as f32;
                let filter = &proc.mel_filters[m];
                let mut sparse_acc = 0.0f64;
                for (offset, &w) in filter.weights.iter().enumerate() {
                    sparse_acc += mags[filter.first_bin + offset] * w;
                }
                let sparse_out = (sparse_acc + mel_floor).ln() as f32;
                assert_eq!(
                    sparse_out.to_bits(),
                    dense_out.to_bits(),
                    "band {m}: sparse {sparse_out} != dense {dense_out}"
                );
            }
        }

        // Verify exact frame and soft-token counts across non-multiple-of-128 waveform lengths.
        for (n_samples, want_frames, want_tokens) in [
            (5000usize, 31usize, 8usize),
            (4960, 30, 8),
            (8000, 49, 13),
            (320, 1, 1),
            (400, 2, 1),
        ] {
            let wav: Vec<f32> = (0..n_samples)
                .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 16_000.0).sin() * 0.5)
                .collect();
            let out = proc
                .process_pcm(&AudioClip {
                    sample_rate_hz: 16_000,
                    samples: wav,
                })
                .unwrap();
            assert_eq!(
                (out.geometry.frames, out.geometry.tokens),
                (want_frames, want_tokens),
                "n_samples={n_samples}"
            );
        }
    }

    #[test]
    fn audio_bounds_checked_before_resampling_and_same_rate_borrows_without_copy() {
        let proc = gemma4_processor();
        // Same-rate path borrows the input slice without cloning.
        let mono = vec![0.1f32; 640];
        let borrowed = resample_to(&mono, 16_000, 16_000).unwrap();
        assert!(matches!(borrowed, Cow::Borrowed(_)));
        assert_eq!(borrowed.as_ptr(), mono.as_ptr());

        // Oversized 384 kHz clip (35 s -> 560,000 samples at 16 kHz -> 3,499 frames > max_frames 3000)
        // must fail immediately with AdmissionError::Context before running Lanczos resampling.
        let oversized = AudioClip {
            sample_rate_hz: 384_000,
            samples: vec![0.0f32; 384_000 * 35],
        };
        let err = proc.process_pcm(&oversized).unwrap_err();
        assert!(
            matches!(err, Error::Admission(AdmissionError::Context(_))),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn stereo_f32_max_downmix_stays_finite_and_extensible_valid_bits_checked() {
        // Stereo float32 WAV with f32::MAX on both channels must accumulate in f64 without overflowing to inf.
        let wav = encode_f32_wav(16_000, 2, &[f32::MAX, f32::MAX, -f32::MAX, -f32::MAX]);
        let decoded = decode_wav(&wav).unwrap();
        assert_eq!(decoded.samples.len(), 2);
        assert!(decoded.samples[0].is_finite() && decoded.samples[0] == f32::MAX);
        assert!(decoded.samples[1].is_finite() && decoded.samples[1] == -f32::MAX);

        // WAVE_FORMAT_EXTENSIBLE helper.
        let make_extensible = |bits: u16, valid_bits: u16, subtype: &[u8; 16], data: &[u8]| {
            let channels = 1u16;
            let block_align = channels * (bits / 8);
            let byte_rate = 16_000u32 * block_align as u32;
            let mut fmt = Vec::with_capacity(40);
            fmt.extend_from_slice(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
            fmt.extend_from_slice(&channels.to_le_bytes());
            fmt.extend_from_slice(&16_000u32.to_le_bytes());
            fmt.extend_from_slice(&byte_rate.to_le_bytes());
            fmt.extend_from_slice(&block_align.to_le_bytes());
            fmt.extend_from_slice(&bits.to_le_bytes());
            fmt.extend_from_slice(&22u16.to_le_bytes()); // cbSize
            fmt.extend_from_slice(&valid_bits.to_le_bytes());
            fmt.extend_from_slice(&0u32.to_le_bytes()); // channel mask
            fmt.extend_from_slice(subtype);
            wrap_wav(&fmt, data)
        };
        let pcm_data = 16384i16.to_le_bytes();
        assert!(decode_wav(&make_extensible(16, 16, &SUBTYPE_PCM, &pcm_data)).is_ok());
        assert!(decode_wav(&make_extensible(16, 0, &SUBTYPE_PCM, &pcm_data)).is_ok());
        assert!(decode_wav(&make_extensible(16, 12, &SUBTYPE_PCM, &pcm_data)).is_err());
        let f32_data = 0.5f32.to_le_bytes();
        assert!(decode_wav(&make_extensible(32, 24, &SUBTYPE_IEEE_FLOAT, &f32_data)).is_err());

        // fft_length == 1 must be rejected so htk_mel_filter_bank never divides by zero.
        let bad_fft = Gemma4AudioSettings {
            sample_rate_hz: 16_000,
            frame_length: 1,
            hop_length: 1,
            fft_length: 1,
            n_mels: 128,
            min_frequency: 0.0,
            max_frequency: 8_000.0,
            mel_floor: 1e-3,
            max_audio_tokens: 750,
        };
        assert!(bad_fft.validate().is_err());

        // Extreme alternating float32 samples resampled via Lanczos-3 must stay finite (no NaN Mel).
        let proc = gemma4_processor();
        let alternating: Vec<f32> = (0..4800)
            .map(|i| if i % 2 == 0 { f32::MAX } else { f32::MIN })
            .collect();
        let resampled = resample_to(&alternating, 48_000, 16_000).unwrap();
        assert!(resampled.iter().all(|v| v.is_finite()));
        let processed = proc
            .process_pcm(&AudioClip {
                sample_rate_hz: 48_000,
                samples: alternating,
            })
            .unwrap();
        assert!(processed.mel_features.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn resampler_handles_fractional_44100_to_16000_hz() {
        let src_rate = 44_100u32;
        let dst_rate = 16_000u32;
        let samples: Vec<f32> = (0..src_rate as usize)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / (src_rate as f32)).sin())
            .collect();
        let resampled = resample_to(&samples, src_rate, dst_rate).unwrap();
        assert_eq!(resampled.len(), expected_resampled_len(samples.len(), src_rate, dst_rate).unwrap());
        assert_eq!(resampled.len(), dst_rate as usize);
        let max_err = (100..15_900)
            .map(|i| {
                let expected =
                    (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / (dst_rate as f32)).sin();
                (resampled[i] - expected).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "44.1k->16k resampled sine max_err={max_err}");

        // Non-integer second length rounds consistently with expected_resampled_len.
        let odd_len = 22_057usize;
        let odd_resampled = resample_to(&samples[..odd_len], src_rate, dst_rate).unwrap();
        assert_eq!(
            odd_resampled.len(),
            expected_resampled_len(odd_len, src_rate, dst_rate).unwrap()
        );
    }

    #[test]
    fn decode_wav_validates_extensible_cb_size_and_process_pcm_rejects_non_finite() {
        let make_extensible_cb = |cb_size: u16, extra_pad: usize| {
            let bits = 16u16;
            let channels = 1u16;
            let block_align = channels * (bits / 8);
            let byte_rate = 16_000u32 * block_align as u32;
            let mut fmt = Vec::with_capacity(40 + extra_pad);
            fmt.extend_from_slice(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
            fmt.extend_from_slice(&channels.to_le_bytes());
            fmt.extend_from_slice(&16_000u32.to_le_bytes());
            fmt.extend_from_slice(&byte_rate.to_le_bytes());
            fmt.extend_from_slice(&block_align.to_le_bytes());
            fmt.extend_from_slice(&bits.to_le_bytes());
            fmt.extend_from_slice(&cb_size.to_le_bytes());
            fmt.extend_from_slice(&16u16.to_le_bytes()); // valid_bits
            fmt.extend_from_slice(&0u32.to_le_bytes()); // channel mask
            fmt.extend_from_slice(&SUBTYPE_PCM);
            fmt.resize(40 + extra_pad, 0);
            wrap_wav(&fmt, &16384i16.to_le_bytes())
        };
        assert!(decode_wav(&make_extensible_cb(0, 0)).is_err());
        assert!(decode_wav(&make_extensible_cb(20, 0)).is_err());
        assert!(decode_wav(&make_extensible_cb(24, 0)).is_err());
        assert!(decode_wav(&make_extensible_cb(22, 0)).is_ok());
        assert!(decode_wav(&make_extensible_cb(24, 2)).is_ok());

        let proc = gemma4_processor();
        for bad_sample in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut samples = vec![0.0f32; 1600];
            samples[512] = bad_sample;
            let err = proc
                .process_pcm(&AudioClip {
                    sample_rate_hz: 16_000,
                    samples,
                })
                .unwrap_err();
            assert!(
                matches!(err, Error::Admission(AdmissionError::Invalid(_))),
                "expected Invalid for {bad_sample}, got {err}"
            );
        }
        for bad_rate in [0, MIN_SAMPLE_RATE_HZ - 1, MAX_SAMPLE_RATE_HZ + 1] {
            let err = proc
                .process_pcm(&AudioClip {
                    sample_rate_hz: bad_rate,
                    samples: vec![0.0f32; 1600],
                })
                .unwrap_err();
            assert!(
                matches!(err, Error::Admission(AdmissionError::Invalid(_))),
                "expected Invalid for rate {bad_rate}, got {err}"
            );
        }

        // inspect_wav_geometry matches process_wav without decoding float32 sample payloads.
        let valid_wav = encode_pcm16_wav(44_100, 2, &vec![1000i16; 44_100 * 2]);
        let geom = proc.inspect_wav_geometry(&valid_wav).unwrap();
        let extracted = proc.process_wav(&valid_wav).unwrap();
        assert_eq!(geom, extracted.geometry);

        let mut nan_samples = vec![0.0f32; 16_000];
        nan_samples[10] = f32::NAN;
        let nan_wav = encode_f32_wav(16_000, 1, &nan_samples);
        assert_eq!(
            proc.inspect_wav_geometry(&nan_wav).unwrap(),
            AudioGeometry {
                frames: 99,
                tokens: 25,
            }
        );
        assert!(matches!(
            proc.process_wav(&nan_wav).unwrap_err(),
            Error::Admission(AdmissionError::Invalid(_))
        ));
    }
}
