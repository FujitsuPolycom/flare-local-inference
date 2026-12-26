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
pub const DEFAULT_RELEASE_BASE_URL: &str =
    "https://github.com/NVIDIA/hyperflare-inference/releases";

pub const MAX_ARCHIVE_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_EXPANDED_ARCHIVE_BYTES: u64 = 1024 * 1024 * 1024;
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(15);
const PROBE_DRAIN_GRACE: Duration = Duration::from_millis(500);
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
    if !trimmed
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_alphanumeric)
        || trimmed.ends_with('.')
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
        .filter(|v| !v.chars().any(char::is_control))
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

#[cfg(any(unix, test))]
fn parse_pax_decimal(field: &[u8], what: &str) -> Result<u64, Failure> {
    let text = std::str::from_utf8(field).map_err(|e| format!("invalid PAX {what} UTF-8: {e}"))?;
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("invalid PAX {what} {text:?}").into());
    }
    text.parse::<u64>()
        .map_err(|e| format!("invalid PAX {what} {text:?}: {e}").into())
}

/// Parsed PAX extended-header update for a keyword (`path` or `size`).
///
/// Per POSIX.1-2001 `pax`, a zero-length value (`<len> <key>=\n`) deletes any prior override.
#[cfg(any(unix, test))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PaxValue<T> {
    Set(T),
    Clear,
}

/// Parse POSIX.1-2001 PAX extended header records (`<length> <key>=<value>\n`), returning
/// `Set` / `Clear` updates for `path` and `size` when present. Fails closed on malformed records.
#[cfg(any(unix, test))]
pub(crate) fn parse_pax_record_updates(
    data: &[u8],
) -> Result<(Option<PaxValue<String>>, Option<PaxValue<u64>>), Failure> {
    let mut path = None;
    let mut size = None;
    let mut offset = 0usize;
    while offset < data.len() {
        let rest = &data[offset..];
        let Some(space) = rest.iter().position(|&b| b == b' ') else {
            return Err("invalid PAX extended header record: missing length delimiter".into());
        };
        let record_len_u64 = parse_pax_decimal(&rest[..space], "record length")?;
        let record_len = usize::try_from(record_len_u64)
            .map_err(|_| format!("invalid PAX record length {record_len_u64}"))?;
        if record_len <= space + 1 || record_len > rest.len() {
            return Err(format!("invalid PAX record length {record_len}").into());
        }
        let record = &rest[..record_len];
        if record.last() != Some(&b'\n') {
            return Err("invalid PAX extended header record: missing trailing newline".into());
        }
        let kv = &record[space + 1..record.len() - 1];
        let eq = kv
            .iter()
            .position(|&b| b == b'=')
            .filter(|&pos| pos != 0)
            .ok_or("invalid PAX extended header record: missing key or '=' separator")?;
        let key = &kv[..eq];
        let value = &kv[eq + 1..];
        if key == b"path" {
            if value.is_empty() {
                path = Some(PaxValue::Clear);
            } else {
                let text = std::str::from_utf8(value)
                    .map_err(|e| format!("invalid PAX path UTF-8: {e}"))?;
                path = Some(PaxValue::Set(text.to_owned()));
            }
        } else if key == b"size" {
            if value.is_empty() {
                size = Some(PaxValue::Clear);
            } else {
                size = Some(PaxValue::Set(parse_pax_decimal(value, "size")?));
            }
        }
        offset += record_len;
    }
    Ok((path, size))
}

/// Parse POSIX.1-2001 PAX extended header records (`<length> <key>=<value>\n`), extracting
/// `path` and `size` overrides when present. Fails closed on malformed records and empty
/// `path=` / `size=` deletion records (callers supporting POSIX deletion semantics use
/// [`parse_pax_record_updates`]).
#[cfg(any(unix, test))]
pub(crate) fn parse_pax_records(data: &[u8]) -> Result<(Option<String>, Option<u64>), Failure> {
    let (path, size) = parse_pax_record_updates(data)?;
    let path_val = match path {
        Some(PaxValue::Set(p)) => Some(p),
        Some(PaxValue::Clear) => return Err("invalid PAX path: empty value".into()),
        None => None,
    };
    let size_val = match size {
        Some(PaxValue::Set(s)) => Some(s),
        Some(PaxValue::Clear) => return Err("invalid PAX size: empty value".into()),
        None => None,
    };
    Ok((path_val, size_val))
}

fn read_retry(reader: &mut impl Read, buf: &mut [u8]) -> std::io::Result<usize> {
    loop {
        match reader.read(buf) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            result => return result,
        }
    }
}

#[cfg(any(unix, test))]
pub(crate) fn read_full_block(
    reader: &mut impl Read,
    buf: &mut [u8; 512],
) -> Result<bool, Failure> {
    let mut read = 0;
    while read < buf.len() {
        let n = read_retry(reader, &mut buf[read..])?;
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
pub(crate) fn tar_padded_size(size: u64) -> Result<u64, Failure> {
    Ok(size.checked_add(511).ok_or("tar entry size overflow")? / 512 * 512)
}

#[cfg(any(unix, test))]
pub(crate) fn drain_to_eof(reader: &mut impl Read) -> Result<(), Failure> {
    let mut scratch = [0u8; 8192];
    while read_retry(reader, &mut scratch)? != 0 {}
    Ok(())
}

#[cfg(any(unix, test))]
pub(crate) fn discard_exact(reader: &mut impl Read, mut remaining: u64) -> Result<(), Failure> {
    let mut scratch = [0u8; 8192];
    while remaining > 0 {
        let chunk = remaining.min(scratch.len() as u64) as usize;
        let n = read_retry(reader, &mut scratch[..chunk])?;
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
            value = value.checked_mul(256).ok_or("tar binary size overflow")? | u64::from(b);
        }
        return Ok(value);
    }
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    let text = std::str::from_utf8(&field[..end])
        .map_err(|e| format!("invalid non-UTF-8 tar octal field: {e}"))?
        .trim_ascii();
    if text.is_empty() {
        return Ok(0);
    }
    if !text.bytes().all(|b| matches!(b, b'0'..=b'7')) {
        return Err(format!("invalid tar octal field {text:?}").into());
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

fn spawn_bounded_pipe_reader(
    mut pipe: impl Read + Send + 'static,
) -> mpsc::Receiver<std::io::Result<Vec<u8>>> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut captured = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            match read_retry(&mut pipe, &mut buf) {
                Ok(0) => {
                    let _ = tx.send(Ok(captured));
                    return;
                }
                Ok(n) => {
                    let remaining = MAX_PROBE_OUTPUT_BYTES.saturating_sub(captured.len());
                    if remaining > 0 {
                        captured.extend_from_slice(&buf[..n.min(remaining)]);
                    }
                }
                Err(err) => {
                    let _ = tx.send(Err(err));
                    return;
                }
            }
        }
    });
    rx
}

fn recv_pipe_output(
    rx: Option<mpsc::Receiver<std::io::Result<Vec<u8>>>>,
    deadline: Instant,
    stream_name: &str,
    label: &str,
    binary: &Path,
) -> Result<Vec<u8>, Failure> {
    let Some(rx) = rx else {
        return Ok(Vec::new());
    };
    let timeout = deadline.saturating_duration_since(Instant::now());
    match rx.recv_timeout(timeout) {
        Ok(Ok(bytes)) => Ok(bytes),
        Ok(Err(err)) => Err(format!(
            "failed reading {stream_name} from {label} {} --version: {err}",
            binary.display()
        )
        .into()),
        Err(mpsc::RecvTimeoutError::Disconnected) => Err(format!(
            "{stream_name} reader exited unexpectedly while probing {label} {} --version",
            binary.display()
        )
        .into()),
        Err(mpsc::RecvTimeoutError::Timeout) => Err(format!(
            "timed out draining {stream_name} from {label} {} --version",
            binary.display()
        )
        .into()),
    }
}

fn drain_probe_outputs(
    stdout_rx: Option<mpsc::Receiver<std::io::Result<Vec<u8>>>>,
    stderr_rx: Option<mpsc::Receiver<std::io::Result<Vec<u8>>>>,
    deadline: Instant,
    drain_grace: Duration,
    label: &str,
    binary: &Path,
) -> Result<(Vec<u8>, Vec<u8>), Failure> {
    // The child has exited, but both readers may still need time to report EOF.
    let drain_deadline = deadline.max(Instant::now() + drain_grace);
    let stdout = recv_pipe_output(stdout_rx, drain_deadline, "stdout", label, binary)?;
    let stderr = recv_pipe_output(stderr_rx, drain_deadline, "stderr", label, binary)?;
    Ok((stdout, stderr))
}

/// Execute `binary --version` with bounded stdout/stderr draining and deadline enforcement.
pub(crate) fn probe_binary_version(binary: &Path, label: &str) -> Result<String, Failure> {
    probe_binary_version_with_timeout(binary, label, PROBE_TIMEOUT, PROBE_DRAIN_GRACE)
}

fn probe_binary_version_with_timeout(
    binary: &Path,
    label: &str,
    timeout: Duration,
    drain_grace: Duration,
) -> Result<String, Failure> {
    let mut child = Command::new(binary)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to execute {label} {}: {e}", binary.display()))?;
    let stdout_rx = child.stdout.take().map(spawn_bounded_pipe_reader);
    let stderr_rx = child.stderr.take().map(spawn_bounded_pipe_reader);
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(err.into());
            }
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "{label} {} --version timed out after {}s",
                binary.display(),
                timeout.as_secs()
            )
            .into());
        }
        thread::sleep(Duration::from_millis(20).min(remaining));
    };
    let (stdout_bytes, stderr_bytes) =
        drain_probe_outputs(stdout_rx, stderr_rx, deadline, drain_grace, label, binary)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;

    struct InterruptOnce<R> {
        inner: R,
        interrupted: bool,
    }

    impl<R> InterruptOnce<R> {
        fn new(inner: R) -> Self {
            Self {
                inner,
                interrupted: false,
            }
        }
    }

    impl<R: Read> Read for InterruptOnce<R> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if !self.interrupted {
                self.interrupted = true;
                return Err(io::Error::new(io::ErrorKind::Interrupted, "signal"));
            }
            self.inner.read(buf)
        }
    }

    struct PrefixThenError {
        prefix: &'static [u8],
        sent: bool,
    }

    impl Read for PrefixThenError {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if !self.sent {
                self.sent = true;
                let n = self.prefix.len().min(buf.len());
                buf[..n].copy_from_slice(&self.prefix[..n]);
                return Ok(n);
            }
            Err(io::Error::other("pipe failure"))
        }
    }

    #[test]
    fn normalize_tag_rejects_path_aliases_and_leading_punctuation() {
        for bad in [
            "", " ", ".", " . ", "0.2.0.", ".hidden", "-x", "+x", "v0..2",
        ] {
            assert!(normalize_tag(bad).is_err(), "expected error for {bad:?}");
        }
        assert_eq!(normalize_tag("0.2.0").unwrap(), "v0.2.0");
        assert_eq!(normalize_tag("v0.2.0").unwrap(), "v0.2.0");
        assert_eq!(normalize_tag("0.2.0-rc.1+b").unwrap(), "v0.2.0-rc.1+b");
    }

    #[test]
    fn parse_flare_version_output_rejects_multiline_and_control_chars() {
        for bad in [
            "flare 0.2.0\nwarning: extra\n",
            "flare \n0.2.0",
            "flare 0.2.0\rextra",
            "flare 0.2.0\x1b[31m",
        ] {
            assert!(
                parse_flare_version_output(bad).is_err(),
                "expected error for {bad:?}"
            );
        }
        assert_eq!(
            parse_flare_version_output("flare 0.2.0\r\n").unwrap(),
            "0.2.0"
        );
        assert_eq!(
            parse_flare_version_output("flare 0.2.0 (abc123)\n").unwrap(),
            "0.2.0 (abc123)"
        );
    }

    #[test]
    fn parse_pax_records_rejects_malformed_and_preserves_equals_in_path() {
        for bad in [
            &b"7 path\n"[..],
            b"3 \n",
            b"5 =a\n",
            b"+11 path=a\n",
            b"11 size=+1\n",
            b"8 path=\n",
            b"8 size=\n",
        ] {
            assert!(
                parse_pax_records(bad).is_err(),
                "expected error for {:?}",
                String::from_utf8_lossy(bad)
            );
        }
        assert_eq!(
            parse_pax_records(b"12 path=a=b\n16 custom=empty\n9 size=1\n").unwrap(),
            (Some("a=b".to_owned()), Some(1))
        );
        for bad in [
            &b"7 path\n"[..],
            b"3 \n",
            b"5 =a\n",
            b"+11 path=a\n",
            b"11 size=+1\n",
        ] {
            assert!(
                parse_pax_record_updates(bad).is_err(),
                "expected update error for {:?}",
                String::from_utf8_lossy(bad)
            );
        }
        assert_eq!(
            parse_pax_record_updates(b"8 path=\n8 size=\n").unwrap(),
            (Some(PaxValue::Clear), Some(PaxValue::Clear))
        );
        assert_eq!(
            parse_pax_record_updates(b"12 path=a=b\n9 size=1\n").unwrap(),
            (
                Some(PaxValue::Set("a=b".to_owned())),
                Some(PaxValue::Set(1))
            )
        );
    }

    #[test]
    fn parse_tar_octal_rejects_sign_and_non_ascii_whitespace() {
        assert!(parse_tar_octal(b"+644\0").is_err());
        assert!(parse_tar_octal(b"\xc2\xa0\0").is_err());
        assert!(parse_tar_octal(b"078\0").is_err());
        assert_eq!(parse_tar_octal(b" 000644 \0").unwrap(), 0o644);
        assert_eq!(parse_tar_octal(b"\0\0\0").unwrap(), 0);
    }

    #[test]
    fn tar_helpers_retry_interrupted_and_clamp_large_discard() {
        let mut block = [0u8; 512];
        assert!(read_full_block(&mut InterruptOnce::new(&[0x5au8; 512][..]), &mut block).unwrap());
        assert_eq!(block, [0x5au8; 512]);

        let mut tail = &b"0123456789tail"[..];
        discard_exact(&mut InterruptOnce::new(&mut tail), 10).unwrap();
        assert_eq!(tail, b"tail");

        let mut short = &b"short"[..];
        assert!(discard_exact(&mut short, 1u64 << 32).is_err());
        assert!(short.is_empty());

        let mut remaining = &b"trailing-bytes"[..];
        drain_to_eof(&mut InterruptOnce::new(&mut remaining)).unwrap();
        assert!(remaining.is_empty());
    }

    #[test]
    fn probe_drain_uses_remaining_time_or_post_exit_grace() {
        let drain = |deadline, grace| {
            let (stdout_tx, stdout_rx) = mpsc::channel();
            let (stderr_tx, stderr_rx) = mpsc::channel();
            thread::scope(|scope| {
                scope.spawn(|| {
                    thread::sleep(Duration::from_millis(20));
                    let _ = stdout_tx.send(Ok(b"flare 0.2.0\n".to_vec()));
                    let _ = stderr_tx.send(Ok(b"diagnostic".to_vec()));
                });
                drain_probe_outputs(
                    Some(stdout_rx),
                    Some(stderr_rx),
                    deadline,
                    grace,
                    "test binary",
                    Path::new("flare"),
                )
            })
        };
        let now = Instant::now();
        let expired = now.checked_sub(Duration::from_millis(1)).unwrap_or(now);
        for (deadline, grace) in [
            (expired, PROBE_DRAIN_GRACE),
            (Instant::now() + Duration::from_secs(5), Duration::ZERO),
        ] {
            let (stdout, stderr) = drain(deadline, grace).unwrap();
            assert_eq!(stdout, b"flare 0.2.0\n");
            assert_eq!(stderr, b"diagnostic");
        }
        // Hold both channels open with no sender activity so zero grace deterministically times out.
        let (_stdout_tx, stdout_rx) = mpsc::channel();
        let (_stderr_tx, stderr_rx) = mpsc::channel();
        let err = drain_probe_outputs(
            Some(stdout_rx),
            Some(stderr_rx),
            expired,
            Duration::ZERO,
            "test binary",
            Path::new("flare"),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("timed out draining stdout"), "{err}");
    }

    #[test]
    fn probe_drain_does_not_restart_grace_for_stderr() {
        let (stdout_tx, stdout_rx) = mpsc::channel();
        let (_stderr_tx, stderr_rx) = mpsc::channel();
        let grace = Duration::from_millis(600);
        let sender = thread::spawn(move || {
            thread::sleep(Duration::from_millis(300));
            let sent = Instant::now();
            stdout_tx.send(Ok(Vec::new())).unwrap();
            sent
        });
        let start = Instant::now();
        let expired = start.checked_sub(Duration::from_millis(1)).unwrap_or(start);
        let result = drain_probe_outputs(
            Some(stdout_rx),
            Some(stderr_rx),
            expired,
            grace,
            "test binary",
            Path::new("flare"),
        );
        let end = Instant::now();
        let sent = sender.join().unwrap();
        let err = result.unwrap_err().to_string();
        assert!(err.contains("timed out draining stderr"), "{err}");
        assert!(end >= start + grace);
        assert!(end < sent + grace, "stderr received a fresh grace period");
    }

    #[cfg(unix)]
    #[test]
    fn version_probe_grants_drain_time_only_after_exit() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let script = |name: &str, body: &str| {
            let path = dir.path().join(name);
            std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
            path
        };

        // The child exits well before the probe deadline while a background sleeper holds both
        // pipes open past the deadline, verifying post-exit drain grace applies after child exit.
        let near = script("version", "sleep 0.8 &\nprintf 'flare 0.2.0\\n'");
        let version = probe_binary_version_with_timeout(
            &near,
            "test binary",
            Duration::from_millis(400),
            Duration::from_secs(5),
        )
        .unwrap();
        assert_eq!(version, "0.2.0");

        let no_grace_err = probe_binary_version_with_timeout(
            &near,
            "test binary",
            Duration::from_millis(400),
            Duration::ZERO,
        )
        .unwrap_err()
        .to_string();
        assert!(
            no_grace_err.contains("timed out draining stdout"),
            "{no_grace_err}"
        );

        let hanging = script("hang", "exec sleep 30");
        let timeout = Duration::from_millis(100);
        let start = Instant::now();
        let err = probe_binary_version_with_timeout(
            &hanging,
            "test binary",
            timeout,
            Duration::from_secs(5),
        )
        .unwrap_err()
        .to_string();
        let elapsed = start.elapsed();
        assert_eq!(
            err,
            format!(
                "test binary {} --version timed out after 0s",
                hanging.display()
            )
        );
        assert!(
            (timeout..Duration::from_secs(5)).contains(&elapsed),
            "{elapsed:?}"
        );
    }

    #[test]
    fn pipe_reader_retries_interrupted_propagates_errors_and_enforces_deadline() {
        // Interrupted read recovers and delivers complete payload.
        let rx = spawn_bounded_pipe_reader(InterruptOnce::new(&b"flare 0.2.0\n"[..]));
        let bytes = recv_pipe_output(
            Some(rx),
            Instant::now() + Duration::from_secs(5),
            "stdout",
            "test binary",
            Path::new("flare"),
        )
        .unwrap();
        assert_eq!(bytes, b"flare 0.2.0\n");

        // Excess output is drained while captured buffer stays bounded.
        let big = vec![b'x'; MAX_PROBE_OUTPUT_BYTES + 8192];
        let rx_big = spawn_bounded_pipe_reader(io::Cursor::new(big));
        let capped = recv_pipe_output(
            Some(rx_big),
            Instant::now() + Duration::from_secs(5),
            "stdout",
            "test binary",
            Path::new("flare"),
        )
        .unwrap();
        assert_eq!(capped.len(), MAX_PROBE_OUTPUT_BYTES);

        // Read error after a valid version prefix propagates instead of masquerading as EOF.
        let rx_err = spawn_bounded_pipe_reader(PrefixThenError {
            prefix: b"flare 0.2.0\n",
            sent: false,
        });
        let err = recv_pipe_output(
            Some(rx_err),
            Instant::now() + Duration::from_secs(5),
            "stdout",
            "test binary",
            Path::new("flare"),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("pipe failure"), "got: {err}");

        // Expired deadline times out without granting post-deadline grace windows.
        let (_tx_hold, rx_hold) = mpsc::channel::<io::Result<Vec<u8>>>();
        let now = Instant::now();
        let expired = now.checked_sub(Duration::from_millis(1)).unwrap_or(now);
        let timeout_err = recv_pipe_output(
            Some(rx_hold),
            expired,
            "stdout",
            "test binary",
            Path::new("flare"),
        )
        .unwrap_err()
        .to_string();
        assert!(
            timeout_err.contains("timed out draining stdout"),
            "got: {timeout_err}"
        );

        // Unexpected reader-thread disconnect fails closed instead of returning empty output.
        let (tx_drop, rx_drop) = mpsc::channel::<io::Result<Vec<u8>>>();
        drop(tx_drop);
        let disc_err = recv_pipe_output(
            Some(rx_drop),
            Instant::now() + Duration::from_secs(5),
            "stderr",
            "test binary",
            Path::new("flare"),
        )
        .unwrap_err()
        .to_string();
        assert!(disc_err.contains("exited unexpectedly"), "got: {disc_err}");
    }
}
