/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Shared cross-platform GitHub Release contract, digest, tar/PAX, ELF, and version-probe helpers
//! used by both standalone host `flare update` and `flare orbit update`.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

pub type Failure = Box<dyn std::error::Error + Send + Sync>;

/// Default base URL for GitHub Release redirects and asset downloads.
pub const DEFAULT_RELEASE_BASE_URL: &str = "https://github.com/NVIDIA/hyperflare-inference/releases";

pub const MAX_ARCHIVE_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_EXPANDED_ARCHIVE_BYTES: u64 = 1024 * 1024 * 1024;
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(15);
pub const MAX_PROBE_OUTPUT_BYTES: usize = 16 * 1024;

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn unhex(text: &str) -> Result<Vec<u8>, Failure> {
    if !text.len().is_multiple_of(2) || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid hex {text:?}").into());
    }
    Ok((0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect())
}

pub fn unhex32(text: &str) -> Result<[u8; 32], Failure> {
    unhex(text)?
        .try_into()
        .map_err(|_| "expected 32 hex-encoded bytes".into())
}

pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    ring::digest::digest(&ring::digest::SHA256, bytes)
        .as_ref()
        .try_into()
        .unwrap()
}

/// Constant-time byte-slice comparison for digests, MACs, and pairing proofs.
pub(crate) fn constant_time_equal(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

/// Normalize a user-supplied release tag or version (for example `0.2.0` -> `v0.2.0`).
pub fn normalize_tag(version: &str) -> Result<String, Failure> {
    let trimmed = version.trim();
    if trimmed.is_empty()
        || trimmed.contains("..")
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'+'))
    {
        return Err(format!("invalid release version {version:?}").into());
    }
    if trimmed.as_bytes()[0].is_ascii_digit() {
        Ok(format!("v{trimmed}"))
    } else {
        Ok(trimmed.to_owned())
    }
}

/// Strip a leading `v` from a version tag when followed by a digit (for example `v0.2.0` -> `0.2.0`).
pub fn strip_version_prefix(tag: &str) -> &str {
    match tag.strip_prefix('v') {
        Some(rest) if rest.as_bytes().first().is_some_and(u8::is_ascii_digit) => rest,
        _ => tag,
    }
}

/// Map `(os, arch)` to the GitHub Release archive published by `.github/workflows/release.yml`.
pub fn asset_name_for_platform(os: &str, arch: &str) -> Result<&'static str, Failure> {
    match (os, arch) {
        ("linux", "x86_64") => Ok("flare-linux-amd64.tgz"),
        ("linux", "aarch64") => Ok("flare-linux-arm64.tgz"),
        ("windows", "x86_64") => Ok("flare-windows-amd64.zip"),
        ("windows", "aarch64") => Ok("flare-windows-arm64.zip"),
        _ => Err(format!("no published Flare release archive for {os}/{arch}").into()),
    }
}

/// Reject self-updates that would replace a transport-capable Linux x86_64 RoCE build with the
/// published `flare-linux-amd64.tgz` binary (which is built without `--features roce`).
pub(crate) fn check_release_transport_compat(
    os: &str,
    arch: &str,
    roce_transport: bool,
) -> Result<(), Failure> {
    if os == "linux" && arch == "x86_64" && roce_transport {
        return Err(
            "refusing self-update on Linux x86_64 RoCE build: published flare-linux-amd64.tgz does not include --features roce; update manually with a RoCE-enabled binary and `flare agent install`"
                .into(),
        );
    }
    Ok(())
}

/// Parse `flare --version` output (`flare <VERSION>`).
pub fn parse_flare_version_output(stdout: &str) -> Result<String, Failure> {
    let trimmed = stdout.trim();
    let version = trimmed
        .strip_prefix("flare ")
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .ok_or_else(|| format!("unexpected `flare --version` output: {trimmed:?}"))?;
    Ok(version.to_owned())
}

#[cfg(any(unix, test))]
pub(crate) struct BoundedReader<R> {
    pub(crate) inner: R,
    pub(crate) read: u64,
    pub(crate) limit: u64,
}

#[cfg(any(unix, test))]
impl<R: Read> Read for BoundedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.read = self.read.saturating_add(n as u64);
        if self.read > self.limit {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "decompressed release archive exceeds {}-byte limit",
                    self.limit
                ),
            ));
        }
        Ok(n)
    }
}

/// Parse POSIX.1-2001 PAX extended header records (`<length> <key>=<value>\n`), extracting
/// `path` and `size` overrides when present. Fails closed on malformed records.
#[cfg(any(unix, test))]
pub(crate) fn parse_pax_records(data: &[u8]) -> Result<(Option<String>, Option<u64>), Failure> {
    let mut path = None;
    let mut size = None;
    let mut offset = 0usize;
    while offset < data.len() {
        let rest = &data[offset..];
        let Some(space) = rest.iter().position(|&b| b == b' ') else {
            return Err("invalid PAX extended header record: missing length delimiter".into());
        };
        let len_str = std::str::from_utf8(&rest[..space])
            .map_err(|e| format!("invalid PAX record length UTF-8: {e}"))?;
        let record_len: usize = len_str
            .parse()
            .map_err(|e| format!("invalid PAX record length {len_str:?}: {e}"))?;
        if record_len <= space + 1 || record_len > rest.len() {
            return Err(format!("invalid PAX record length {record_len}").into());
        }
        let record = &rest[..record_len];
        if record.last() != Some(&b'\n') {
            return Err("invalid PAX extended header record: missing trailing newline".into());
        }
        let kv = &record[space + 1..record.len() - 1];
        if let Some(eq) = kv.iter().position(|&b| b == b'=') {
            let key = &kv[..eq];
            let value = &kv[eq + 1..];
            if key == b"path" {
                let text = std::str::from_utf8(value)
                    .map_err(|e| format!("invalid PAX path UTF-8: {e}"))?;
                path = Some(text.to_owned());
            } else if key == b"size" {
                let text = std::str::from_utf8(value)
                    .map_err(|e| format!("invalid PAX size UTF-8: {e}"))?;
                let parsed: u64 = text
                    .parse()
                    .map_err(|e| format!("invalid PAX size {text:?}: {e}"))?;
                size = Some(parsed);
            }
        }
        offset += record_len;
    }
    Ok((path, size))
}

#[cfg(any(unix, test))]
pub(crate) fn read_full_block(reader: &mut impl Read, buf: &mut [u8; 512]) -> Result<bool, Failure> {
    let mut read = 0;
    while read < buf.len() {
        let n = reader.read(&mut buf[read..])?;
        if n == 0 {
            if read == 0 {
                return Ok(false);
            }
            return Err("truncated tar header in release archive".into());
        }
        read += n;
    }
    Ok(true)
}

#[cfg(any(unix, test))]
pub(crate) fn discard_exact(reader: &mut impl Read, mut remaining: u64) -> Result<(), Failure> {
    let mut scratch = [0u8; 8192];
    while remaining > 0 {
        let chunk = (remaining as usize).min(scratch.len());
        let n = reader.read(&mut scratch[..chunk])?;
        if n == 0 {
            return Err("truncated tar entry in release archive".into());
        }
        remaining -= n as u64;
    }
    Ok(())
}

#[cfg(any(unix, test))]
pub(crate) fn c_str_field(bytes: &[u8]) -> &str {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end]).unwrap_or("")
}

#[cfg(any(unix, test))]
pub(crate) fn parse_tar_octal(field: &[u8]) -> Result<u64, Failure> {
    if field.first().copied() == Some(0x80) {
        let mut value = 0u64;
        for &b in &field[1..] {
            value = value
                .checked_mul(256)
                .ok_or("tar binary size overflow")?
                | u64::from(b);
        }
        return Ok(value);
    }
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    let text = std::str::from_utf8(&field[..end])
        .map_err(|e| format!("invalid non-UTF-8 tar octal field: {e}"))?
        .trim();
    if text.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(text, 8)
        .map_err(|e| format!("invalid tar octal field {text:?}: {e}").into())
}

#[cfg(any(unix, test))]
pub(crate) fn verify_tar_checksum(header: &[u8; 512]) -> Result<(), Failure> {
    let stored = parse_tar_octal(&header[148..156])?;
    let mut unsigned_sum = 0u64;
    let mut signed_sum = 0i64;
    for (index, &byte) in header.iter().enumerate() {
        let value = if (148..156).contains(&index) {
            b' '
        } else {
            byte
        };
        unsigned_sum += u64::from(value);
        signed_sum += i64::from(value as i8);
    }
    if stored != unsigned_sum && stored as i64 != signed_sum {
        return Err("corrupt tar header checksum in release archive".into());
    }
    Ok(())
}

/// Verify that a Linux binary is a 64-bit little-endian ELF matching `expected_arch`.
#[cfg(any(unix, test))]
pub fn validate_elf_binary(
    bytes: &[u8],
    expected_os: &str,
    expected_arch: &str,
) -> Result<(), Failure> {
    if expected_os != "linux" {
        return Err(format!("unsupported agent OS {expected_os:?}").into());
    }
    validate_elf_header(bytes, expected_arch)
}

/// Verify a 64-bit little-endian Linux ELF header matches `expected_arch`.
#[cfg(any(unix, test))]
pub fn validate_elf_header(bytes: &[u8], expected_arch: &str) -> Result<(), Failure> {
    if bytes.len() < 20 || &bytes[0..4] != b"\x7fELF" {
        return Err("extracted flare binary is not an ELF executable".into());
    }
    if bytes[4] != 2 || bytes[5] != 1 {
        return Err("extracted flare binary is not a 64-bit little-endian ELF executable".into());
    }
    let expected_machine: u16 = match expected_arch {
        "x86_64" => 62,
        "aarch64" => 183,
        _ => return Err(format!("unsupported Linux architecture {expected_arch:?}").into()),
    };
    let actual_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    if actual_machine != expected_machine {
        return Err(format!(
            "extracted flare ELF architecture mismatch: expected {expected_arch} (e_machine={expected_machine}), got e_machine={actual_machine}"
        )
        .into());
    }
    Ok(())
}

fn spawn_bounded_pipe_reader(mut pipe: impl Read + Send + 'static) -> mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut captured = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            match pipe.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let remaining = MAX_PROBE_OUTPUT_BYTES.saturating_sub(captured.len());
                    if remaining > 0 {
                        captured.extend_from_slice(&buf[..n.min(remaining)]);
                    }
                }
            }
        }
        let _ = tx.send(captured);
    });
    rx
}

/// Execute `binary --version` with bounded stdout/stderr draining and deadline enforcement.
pub(crate) fn probe_binary_version(binary: &Path, label: &str) -> Result<String, Failure> {
    let mut child = Command::new(binary)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to execute {label} {}: {e}", binary.display()))?;
    let stdout_rx = child.stdout.take().map(spawn_bounded_pipe_reader);
    let stderr_rx = child.stderr.take().map(spawn_bounded_pipe_reader);
    let deadline = Instant::now() + PROBE_TIMEOUT;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "{label} {} --version timed out after {}s",
                binary.display(),
                PROBE_TIMEOUT.as_secs()
            )
            .into());
        }
        thread::sleep(Duration::from_millis(20));
    };
    let stdout_timeout = deadline
        .saturating_duration_since(Instant::now())
        .max(Duration::from_millis(500));
    let stdout_bytes = match stdout_rx {
        Some(rx) => match rx.recv_timeout(stdout_timeout) {
            Ok(bytes) => bytes,
            Err(mpsc::RecvTimeoutError::Disconnected) => Vec::new(),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                return Err(format!(
                    "timed out draining stdout from {label} {} --version",
                    binary.display()
                )
                .into());
            }
        },
        None => Vec::new(),
    };
    let stderr_timeout = deadline
        .saturating_duration_since(Instant::now())
        .max(Duration::from_millis(500));
    let stderr_bytes = match stderr_rx {
        Some(rx) => match rx.recv_timeout(stderr_timeout) {
            Ok(bytes) => bytes,
            Err(mpsc::RecvTimeoutError::Disconnected) => Vec::new(),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                return Err(format!(
                    "timed out draining stderr from {label} {} --version",
                    binary.display()
                )
                .into());
            }
        },
        None => Vec::new(),
    };
    let stdout = String::from_utf8_lossy(&stdout_bytes);
    let stderr = String::from_utf8_lossy(&stderr_bytes);
    if !status.success() {
        return Err(format!(
            "{label} {} --version exited with {status}{}",
            binary.display(),
            if stderr.trim().is_empty() {
                String::new()
            } else {
                format!(": {}", stderr.trim())
            }
        )
        .into());
    }
    parse_flare_version_output(&stdout)
}
