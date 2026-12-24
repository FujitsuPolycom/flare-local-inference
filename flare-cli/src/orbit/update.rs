/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! GitHub Release resolution and Linux CLI archive extraction for `flare orbit update`.

use std::io::Read;
use std::time::Duration;

use flate2::read::GzDecoder;
use serde::Deserialize;

use super::{Failure, constant_time_equal, hex, sha256, unhex32};

/// Default GitHub REST API base URL.
pub const DEFAULT_GITHUB_API_BASE: &str = "https://api.github.com";

const METADATA_TIMEOUT: Duration = Duration::from_secs(30);
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_ARCHIVE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_BINARY_BYTES: u64 = 512 * 1024 * 1024;
const MAX_EXPANDED_ARCHIVE_BYTES: u64 = 1024 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleaseInfo {
    pub tag_name: String,
    pub version: String,
    pub assets: Vec<ReleaseAsset>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleaseAsset {
    pub name: String,
    pub download_url: String,
    pub digest: Option<String>,
    pub size: Option<u64>,
}

#[derive(Deserialize)]
struct GitHubRelease {
    tag_name: String,
    #[serde(default)]
    assets: Vec<GitHubAsset>,
}

#[derive(Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    digest: Option<String>,
    #[serde(default)]
    size: Option<u64>,
}

/// Validate an `OWNER/REPO` GitHub repository identifier.
pub fn validate_repo(repo: &str) -> Result<(&str, &str), Failure> {
    let trimmed = repo.trim();
    let Some((owner, name)) = trimmed.split_once('/') else {
        return Err(format!("invalid GitHub repository {repo:?}: expected OWNER/REPO").into());
    };
    let valid_segment = |segment: &str| {
        !segment.is_empty()
            && segment != "."
            && segment != ".."
            && !segment.contains('/')
            && segment
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    };
    if !valid_segment(owner) || !valid_segment(name) {
        return Err(format!("invalid GitHub repository {repo:?}: expected OWNER/REPO").into());
    }
    Ok((owner, name))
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

/// Map a node's `(os, arch)` tuple to the GitHub Release archive name published by `.github/workflows/release.yml`.
pub fn asset_name_for_platform(os: &str, arch: &str) -> Result<&'static str, Failure> {
    match (os, arch) {
        ("linux", "x86_64") => Ok("flare-linux-amd64.tgz"),
        ("linux", "aarch64") => Ok("flare-linux-arm64.tgz"),
        _ => Err(format!("no published Linux agent archive for {os}/{arch}").into()),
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

fn http_agent(timeout: Duration, https_only: bool) -> ureq::Agent {
    ureq::Agent::config_builder()
        .https_only(https_only)
        .timeout_global(Some(timeout))
        .build()
        .into()
}

fn user_agent() -> String {
    format!("flare/{}", env!("CARGO_PKG_VERSION"))
}

/// Resolve release metadata from a configurable GitHub API base URL.
pub fn fetch_release_from(
    api_base: &str,
    repo: &str,
    version: Option<&str>,
) -> Result<ReleaseInfo, Failure> {
    let (owner, name) = validate_repo(repo)?;
    let base = api_base.trim_end_matches('/');
    let url = match version {
        Some(ver) => {
            let tag = normalize_tag(ver)?;
            format!("{base}/repos/{owner}/{name}/releases/tags/{tag}")
        }
        None => format!("{base}/repos/{owner}/{name}/releases/latest"),
    };
    let agent = http_agent(METADATA_TIMEOUT, base.starts_with("https://"));
    let mut response = agent
        .get(&url)
        .header("User-Agent", &user_agent())
        .header("Accept", "application/vnd.github+json")
        .call()
        .map_err(|error| match error {
            ureq::Error::StatusCode(404) => match version {
                Some(ver) => format!("GitHub release {ver:?} not found in {owner}/{name}"),
                None => format!("no published GitHub release found in {owner}/{name}"),
            },
            other => format!("failed to query GitHub release metadata at {url}: {other}"),
        })?;
    let release: GitHubRelease = response
        .body_mut()
        .read_json()
        .map_err(|e| format!("invalid GitHub release metadata from {url}: {e}"))?;
    if release.tag_name.trim().is_empty() {
        return Err(format!("GitHub release metadata from {url} lacks tag_name").into());
    }
    let version = strip_version_prefix(release.tag_name.trim()).to_owned();
    let assets = release
        .assets
        .into_iter()
        .map(|asset| ReleaseAsset {
            name: asset.name,
            download_url: asset.browser_download_url,
            digest: asset.digest,
            size: asset.size,
        })
        .collect();
    Ok(ReleaseInfo {
        tag_name: release.tag_name,
        version,
        assets,
    })
}

impl ReleaseInfo {
    /// Locate the release asset for `(os, arch)`.
    pub fn asset_for_platform(&self, os: &str, arch: &str) -> Result<&ReleaseAsset, Failure> {
        let expected_name = asset_name_for_platform(os, arch)?;
        self.assets
            .iter()
            .find(|asset| asset.name == expected_name)
            .ok_or_else(|| {
                format!(
                    "release {} does not contain asset {}",
                    self.tag_name, expected_name
                )
                .into()
            })
    }
}

/// Download a release `.tgz` asset, verify its official GitHub download URL (when using the
/// default API base) and SHA-256 digest when present, and extract and architecture-check
/// `flare/flare`.
pub(crate) fn download_and_extract_binary_for_base(
    api_base: &str,
    asset: &ReleaseAsset,
    expected_os: &str,
    expected_arch: &str,
) -> Result<Vec<u8>, Failure> {
    download_and_extract_binary_with_limits(
        api_base,
        asset,
        expected_os,
        expected_arch,
        MAX_ARCHIVE_BYTES,
        MAX_BINARY_BYTES,
    )
}

fn download_and_extract_binary_with_limits(
    api_base: &str,
    asset: &ReleaseAsset,
    expected_os: &str,
    expected_arch: &str,
    max_archive_bytes: u64,
    max_binary_bytes: u64,
) -> Result<Vec<u8>, Failure> {
    if api_base == DEFAULT_GITHUB_API_BASE {
        let required_prefix = format!(
            "https://github.com/{}/releases/download/",
            crate::cli::DEFAULT_RELEASE_REPO
        );
        if !asset.download_url.starts_with(&required_prefix) {
            return Err(format!(
                "refusing release asset {} from unexpected download URL {}",
                asset.name, asset.download_url
            )
            .into());
        }
    }
    if let Some(size) = asset.size
        && size > max_archive_bytes
    {
        return Err(format!(
            "release asset {} size ({size} bytes) exceeds {max_archive_bytes}-byte limit",
            asset.name
        )
        .into());
    }
    let agent = http_agent(DOWNLOAD_TIMEOUT, api_base.starts_with("https://"));
    let mut response = agent
        .get(&asset.download_url)
        .header("User-Agent", &user_agent())
        .header("Accept", "application/octet-stream")
        .call()
        .map_err(|e| format!("failed to download {}: {e}", asset.name))?;
    let mut archive = Vec::new();
    let mut reader = response
        .body_mut()
        .as_reader()
        .take(max_archive_bytes.saturating_add(1));
    reader
        .read_to_end(&mut archive)
        .map_err(|e| format!("failed reading {}: {e}", asset.name))?;
    if archive.len() as u64 > max_archive_bytes {
        return Err(format!(
            "release asset {} exceeds {max_archive_bytes}-byte limit",
            asset.name
        )
        .into());
    }
    if let Some(expected_digest) = asset.digest.as_deref() {
        verify_asset_digest(&asset.name, &archive, expected_digest)?;
    }
    extract_flare_binary_from_tgz_with_limit(&archive, expected_os, expected_arch, max_binary_bytes)
}

fn verify_asset_digest(name: &str, bytes: &[u8], digest: &str) -> Result<(), Failure> {
    let Some(expected_hex) = digest.strip_prefix("sha256:") else {
        return Err(format!("unsupported release asset digest {digest:?} on {name}").into());
    };
    let expected = unhex32(expected_hex)
        .map_err(|e| format!("invalid sha256 digest on release asset {name}: {e}"))?;
    let actual = sha256(bytes);
    if !constant_time_equal(&actual, &expected) {
        return Err(format!(
            "release asset {name} SHA-256 mismatch: expected {}, got {}",
            expected_hex,
            hex(&actual)
        )
        .into());
    }
    Ok(())
}

/// Extract `flare/flare` from a gzip-compressed POSIX tar archive and verify its ELF architecture.
#[cfg(test)]
pub fn extract_flare_binary_from_tgz(
    archive: &[u8],
    expected_os: &str,
    expected_arch: &str,
) -> Result<Vec<u8>, Failure> {
    extract_flare_binary_from_tgz_with_limits(
        archive,
        expected_os,
        expected_arch,
        MAX_BINARY_BYTES,
        MAX_EXPANDED_ARCHIVE_BYTES,
    )
}

fn extract_flare_binary_from_tgz_with_limit(
    archive: &[u8],
    expected_os: &str,
    expected_arch: &str,
    max_binary_bytes: u64,
) -> Result<Vec<u8>, Failure> {
    extract_flare_binary_from_tgz_with_limits(
        archive,
        expected_os,
        expected_arch,
        max_binary_bytes,
        MAX_EXPANDED_ARCHIVE_BYTES,
    )
}

struct BoundedReader<R> {
    inner: R,
    read: u64,
    limit: u64,
}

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
/// `path` and `size` overrides when present.
fn parse_pax_records(data: &[u8]) -> Result<(Option<String>, Option<u64>), Failure> {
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

fn extract_flare_binary_from_tgz_with_limits(
    archive: &[u8],
    expected_os: &str,
    expected_arch: &str,
    max_binary_bytes: u64,
    max_expanded_bytes: u64,
) -> Result<Vec<u8>, Failure> {
    let mut decoder = BoundedReader {
        inner: GzDecoder::new(archive),
        read: 0,
        limit: max_expanded_bytes,
    };
    let mut header = [0u8; 512];
    let mut gnu_long_name: Option<String> = None;
    let mut pax_path: Option<String> = None;
    let mut pax_size: Option<u64> = None;

    loop {
        if !read_full_block(&mut decoder, &mut header)? {
            break;
        }
        if header.iter().all(|&b| b == 0) {
            break;
        }
        verify_tar_checksum(&header)?;
        let header_size = parse_tar_octal(&header[124..136])?;
        let typeflag = header[156];

        if typeflag == b'x' {
            if header_size > 64 * 1024 {
                return Err("tar PAX extended header exceeds 64 KiB".into());
            }
            let padded_size = header_size
                .checked_add(511)
                .ok_or("tar entry size overflow")?
                / 512
                * 512;
            let mut raw = vec![0u8; header_size as usize];
            decoder.read_exact(&mut raw)?;
            discard_exact(&mut decoder, padded_size - header_size)?;
            let (p, s) = parse_pax_records(&raw)?;
            if p.is_some() {
                pax_path = p;
            }
            if s.is_some() {
                pax_size = s;
            }
            continue;
        }

        if typeflag == b'g' {
            let padded_size = header_size
                .checked_add(511)
                .ok_or("tar entry size overflow")?
                / 512
                * 512;
            discard_exact(&mut decoder, padded_size)?;
            continue;
        }

        let size = pax_size.take().unwrap_or(header_size);
        let padded_size = size
            .checked_add(511)
            .ok_or("tar entry size overflow")?
            / 512
            * 512;

        if typeflag == b'L' {
            if size > 64 * 1024 {
                return Err("tar GNU longname entry exceeds 64 KiB".into());
            }
            let mut raw = vec![0u8; size as usize];
            decoder.read_exact(&mut raw)?;
            discard_exact(&mut decoder, padded_size - size)?;
            let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            gnu_long_name = Some(String::from_utf8_lossy(&raw[..end]).into_owned());
            continue;
        }

        let gnu_name = gnu_long_name.take();
        let entry_path = if let Some(path) = pax_path.take() {
            path
        } else if let Some(long) = gnu_name {
            long
        } else {
            let name = c_str_field(&header[0..100]);
            let prefix = c_str_field(&header[345..500]);
            if prefix.is_empty() {
                name.to_owned()
            } else {
                format!("{prefix}/{name}")
            }
        };

        let normalized = entry_path.trim_start_matches("./");
        let is_regular = typeflag == 0 || typeflag == b'0';
        if is_regular && normalized == "flare/flare" {
            if size == 0 || size > max_binary_bytes {
                return Err(format!(
                    "extracted flare/flare size ({size} bytes) is out of bounds"
                )
                .into());
            }
            let mut binary = vec![0u8; size as usize];
            decoder.read_exact(&mut binary)?;
            validate_elf_binary(&binary, expected_os, expected_arch)?;
            return Ok(binary);
        }

        discard_exact(&mut decoder, padded_size)?;
    }

    Err("release archive does not contain regular file flare/flare".into())
}

fn read_full_block(reader: &mut impl Read, buf: &mut [u8; 512]) -> Result<bool, Failure> {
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

fn discard_exact(reader: &mut impl Read, mut remaining: u64) -> Result<(), Failure> {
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

fn c_str_field(bytes: &[u8]) -> &str {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end]).unwrap_or("")
}

fn parse_tar_octal(field: &[u8]) -> Result<u64, Failure> {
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
    u64::from_str_radix(text, 8).map_err(|e| format!("invalid tar octal field {text:?}: {e}").into())
}

fn verify_tar_checksum(header: &[u8; 512]) -> Result<(), Failure> {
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
pub fn validate_elf_binary(
    bytes: &[u8],
    expected_os: &str,
    expected_arch: &str,
) -> Result<(), Failure> {
    if expected_os != "linux" {
        return Err(format!("unsupported agent OS {expected_os:?}").into());
    }
    if bytes.len() < 20 || &bytes[0..4] != b"\x7fELF" {
        return Err("extracted flare/flare is not an ELF executable".into());
    }
    if bytes[4] != 2 || bytes[5] != 1 {
        return Err("extracted flare/flare is not a 64-bit little-endian ELF executable".into());
    }
    let expected_machine: u16 = match expected_arch {
        "x86_64" => 62,  // EM_X86_64
        "aarch64" => 183, // EM_AARCH64
        _ => return Err(format!("unsupported Linux architecture {expected_arch:?}").into()),
    };
    let actual_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    if actual_machine != expected_machine {
        return Err(format!(
            "extracted flare/flare ELF architecture mismatch: expected {expected_arch} (e_machine={expected_machine}), got e_machine={actual_machine}"
        )
        .into());
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write;
    use std::net::TcpListener;
    use std::thread;

    pub(crate) fn fake_elf(arch: &str, payload: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0u8; 64];
        bytes[0..4].copy_from_slice(b"\x7fELF");
        bytes[4] = 2; // 64-bit
        bytes[5] = 1; // little-endian
        let machine: u16 = match arch {
            "x86_64" => 62,
            "aarch64" => 183,
            other => panic!("unsupported test arch {other}"),
        };
        bytes[18..20].copy_from_slice(&machine.to_le_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }

    pub(crate) fn build_tgz(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut tar = Vec::new();
        for (path, content) in entries {
            let mut header = [0u8; 512];
            let name_bytes = path.as_bytes();
            header[..name_bytes.len()].copy_from_slice(name_bytes);
            header[100..107].copy_from_slice(b"0000755");
            header[108..115].copy_from_slice(b"0000000");
            header[116..123].copy_from_slice(b"0000000");
            let size_octal = format!("{:011o}", content.len());
            header[124..135].copy_from_slice(size_octal.as_bytes());
            header[136..147].copy_from_slice(b"00000000000");
            header[148..156].fill(b' ');
            header[156] = b'0';
            header[257..263].copy_from_slice(b"ustar\0");
            header[263..265].copy_from_slice(b"00");
            let checksum: u32 = header.iter().map(|&b| u32::from(b)).sum();
            let checksum_octal = format!("{checksum:06o}\0 ");
            header[148..156].copy_from_slice(checksum_octal.as_bytes());
            tar.extend_from_slice(&header);
            tar.extend_from_slice(content);
            let rem = content.len() % 512;
            if rem != 0 {
                tar.resize(tar.len() + (512 - rem), 0);
            }
        }
        tar.resize(tar.len() + 1024, 0);
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&tar).unwrap();
        encoder.finish().unwrap()
    }

    #[test]
    fn repo_and_tag_validation() {
        assert_eq!(MAX_ARCHIVE_BYTES, 512 * 1024 * 1024);
        assert_eq!(MAX_BINARY_BYTES, 512 * 1024 * 1024);
        assert_eq!(
            validate_repo("NVIDIA/hyperflare-inference").unwrap(),
            ("NVIDIA", "hyperflare-inference")
        );
        assert!(validate_repo("invalid").is_err());
        assert!(validate_repo("a/b/c").is_err());
        assert!(validate_repo("../evil").is_err());
        assert_eq!(normalize_tag("0.2.0").unwrap(), "v0.2.0");
        assert_eq!(normalize_tag("v0.2.0").unwrap(), "v0.2.0");
        assert!(normalize_tag("").is_err());
        assert!(normalize_tag("v0..2").is_err());
        assert!(normalize_tag("v0.2.0/x").is_err());
        assert!(normalize_tag("v0.2.0/../x").is_err());
        assert_eq!(strip_version_prefix("v1.2.3"), "1.2.3");
        assert_eq!(strip_version_prefix("1.2.3"), "1.2.3");
        assert_eq!(strip_version_prefix("vnext"), "vnext");
        assert_eq!(
            asset_name_for_platform("linux", "x86_64").unwrap(),
            "flare-linux-amd64.tgz"
        );
        assert_eq!(
            asset_name_for_platform("linux", "aarch64").unwrap(),
            "flare-linux-arm64.tgz"
        );
        assert!(user_agent().starts_with("flare/"));
    }

    #[test]
    fn extract_flare_binary_validates_path_and_elf_arch() {
        let elf = fake_elf("aarch64", b"payload-arm64");
        let tgz = build_tgz(&[("flare/LICENSE", b"Apache-2.0"), ("flare/flare", &elf)]);
        let extracted = extract_flare_binary_from_tgz(&tgz, "linux", "aarch64").unwrap();
        assert_eq!(extracted, elf);
        let err = extract_flare_binary_from_tgz(&tgz, "linux", "x86_64")
            .unwrap_err()
            .to_string();
        assert!(err.contains("architecture mismatch"), "got: {err}");
    }

    #[test]
    fn extract_flare_binary_handles_pax_headers() {
        let elf = fake_elf("x86_64", b"payload-pax");
        let pax_payload = b"22 mtime=1766530000.5\n";
        let mut tar = Vec::new();
        // PAX extended header entry (typeflag 'x') as emitted by Python tarfile default format.
        let mut pax_header = [0u8; 512];
        let pax_name = b"PaxHeader/flare";
        pax_header[..pax_name.len()].copy_from_slice(pax_name);
        pax_header[100..107].copy_from_slice(b"0000644");
        pax_header[108..115].copy_from_slice(b"0000000");
        pax_header[116..123].copy_from_slice(b"0000000");
        let pax_size = format!("{:011o}", pax_payload.len());
        pax_header[124..135].copy_from_slice(pax_size.as_bytes());
        pax_header[136..147].copy_from_slice(b"00000000000");
        pax_header[148..156].fill(b' ');
        pax_header[156] = b'x';
        pax_header[257..263].copy_from_slice(b"ustar\0");
        pax_header[263..265].copy_from_slice(b"00");
        let checksum: u32 = pax_header.iter().map(|&b| u32::from(b)).sum();
        let checksum_octal = format!("{checksum:06o}\0 ");
        pax_header[148..156].copy_from_slice(checksum_octal.as_bytes());
        tar.extend_from_slice(&pax_header);
        tar.extend_from_slice(pax_payload);
        tar.resize(tar.len() + (512 - pax_payload.len() % 512), 0);

        let mut file_header = [0u8; 512];
        let name_bytes = b"flare/flare";
        file_header[..name_bytes.len()].copy_from_slice(name_bytes);
        file_header[100..107].copy_from_slice(b"0000755");
        file_header[108..115].copy_from_slice(b"0000000");
        file_header[116..123].copy_from_slice(b"0000000");
        let size_octal = format!("{:011o}", elf.len());
        file_header[124..135].copy_from_slice(size_octal.as_bytes());
        file_header[136..147].copy_from_slice(b"00000000000");
        file_header[148..156].fill(b' ');
        file_header[156] = b'0';
        file_header[257..263].copy_from_slice(b"ustar\0");
        file_header[263..265].copy_from_slice(b"00");
        let checksum: u32 = file_header.iter().map(|&b| u32::from(b)).sum();
        let checksum_octal = format!("{checksum:06o}\0 ");
        file_header[148..156].copy_from_slice(checksum_octal.as_bytes());
        tar.extend_from_slice(&file_header);
        tar.extend_from_slice(&elf);
        let rem = elf.len() % 512;
        if rem != 0 {
            tar.resize(tar.len() + (512 - rem), 0);
        }
        tar.resize(tar.len() + 1024, 0);
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&tar).unwrap();
        let tgz = encoder.finish().unwrap();

        let extracted = extract_flare_binary_from_tgz(&tgz, "linux", "x86_64").unwrap();
        assert_eq!(extracted, elf);
    }

    #[test]
    fn fetch_release_and_download_verify_sha256() {
        let elf = fake_elf("x86_64", b"flare-release-bytes");
        let tgz = build_tgz(&[("flare/flare", &elf)]);
        let digest = format!("sha256:{}", hex(&sha256(&tgz)));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let tgz_clone = tgz.clone();
        let digest_clone = digest.clone();
        let server = thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut req = [0u8; 4096];
                let n = stream.read(&mut req).unwrap();
                let request_line = String::from_utf8_lossy(&req[..n]);
                if request_line.starts_with("GET /repos/NVIDIA/hyperflare-inference/releases/latest")
                {
                    let body = serde_json::json!({
                        "tag_name": "v0.4.2",
                        "assets": [{
                            "name": "flare-linux-amd64.tgz",
                            "browser_download_url": format!("http://{addr}/download/flare-linux-amd64.tgz"),
                            "digest": digest_clone,
                            "size": tgz_clone.len(),
                        }]
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    stream.write_all(resp.as_bytes()).unwrap();
                } else {
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/gzip\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        tgz_clone.len()
                    );
                    stream.write_all(head.as_bytes()).unwrap();
                    stream.write_all(&tgz_clone).unwrap();
                }
            }
        });

        let release = fetch_release_from(
            &format!("http://{addr}"),
            crate::cli::DEFAULT_RELEASE_REPO,
            None,
        )
        .unwrap();
        assert_eq!(release.tag_name, "v0.4.2");
        assert_eq!(release.version, "0.4.2");
        let asset = release.asset_for_platform("linux", "x86_64").unwrap();
        let downloaded = download_and_extract_binary_for_base(
            &format!("http://{addr}"),
            asset,
            "linux",
            "x86_64",
        )
        .unwrap();
        assert_eq!(downloaded, elf);
        server.join().unwrap();

        // Corrupt digest is rejected.
        let mut bad_asset = asset.clone();
        bad_asset.digest = Some(format!("sha256:{}", "00".repeat(32)));
        let err = verify_asset_digest(&bad_asset.name, &tgz, bad_asset.digest.as_deref().unwrap())
            .unwrap_err()
            .to_string();
        assert!(err.contains("SHA-256 mismatch"), "got: {err}");
    }

    #[test]
    fn official_origin_download_url_prefix_refused() {
        for url in [
            "https://evil.example/NVIDIA/hyperflare-inference/releases/download/v0.4.2/flare-linux-amd64.tgz",
            "http://github.com/NVIDIA/hyperflare-inference/releases/download/v0.4.2/flare-linux-amd64.tgz",
            "https://github.com/other-org/hyperflare-inference/releases/download/v0.4.2/flare-linux-amd64.tgz",
        ] {
            let asset = ReleaseAsset {
                name: "flare-linux-amd64.tgz".into(),
                download_url: url.into(),
                digest: None,
                size: Some(64),
            };
            let err = download_and_extract_binary_for_base(
                DEFAULT_GITHUB_API_BASE,
                &asset,
                "linux",
                "x86_64",
            )
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("unexpected download URL"),
                "url={url}, got: {err}"
            );
        }
    }

    #[test]
    fn archive_and_binary_size_caps_enforced() {
        // Pre-check rejects declared asset size exceeding MAX_ARCHIVE_BYTES without network I/O.
        let huge_declared = ReleaseAsset {
            name: "flare-linux-amd64.tgz".into(),
            download_url: "http://127.0.0.1:1/unused.tgz".into(),
            digest: None,
            size: Some(MAX_ARCHIVE_BYTES + 1),
        };
        let err = download_and_extract_binary_for_base(
            "http://127.0.0.1:1",
            &huge_declared,
            "linux",
            "x86_64",
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("exceeds"), "got: {err}");

        // Streaming read cap rejects archives exceeding max_archive_bytes even when size is None,
        // and accepts an archive at the exact boundary.
        let elf = fake_elf("x86_64", b"bounded-payload");
        let tgz = build_tgz(&[("flare/flare", &elf)]);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let tgz_clone = tgz.clone();
        let server = thread::spawn(move || {
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut req = [0u8; 1024];
                let _ = stream.read(&mut req);
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/gzip\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    tgz_clone.len()
                );
                stream.write_all(head.as_bytes()).unwrap();
                stream.write_all(&tgz_clone).unwrap();
            }
        });

        let asset = ReleaseAsset {
            name: "flare-linux-amd64.tgz".into(),
            download_url: format!("http://{addr}/flare-linux-amd64.tgz"),
            digest: None,
            size: None,
        };
        let over_archive = download_and_extract_binary_with_limits(
            &format!("http://{addr}"),
            &asset,
            "linux",
            "x86_64",
            (tgz.len() as u64) - 1,
            MAX_BINARY_BYTES,
        )
        .unwrap_err()
        .to_string();
        assert!(over_archive.contains("exceeds"), "got: {over_archive}");

        // Exact declared and streamed archive size boundary succeeds, while binary cap below
        // elf.len() rejects.
        let mut exact_asset = asset.clone();
        exact_asset.size = Some(tgz.len() as u64);
        let over_binary = download_and_extract_binary_with_limits(
            &format!("http://{addr}"),
            &exact_asset,
            "linux",
            "x86_64",
            tgz.len() as u64,
            (elf.len() as u64) - 1,
        )
        .unwrap_err()
        .to_string();
        assert!(over_binary.contains("out of bounds"), "got: {over_binary}");

        let ok = download_and_extract_binary_with_limits(
            &format!("http://{addr}"),
            &exact_asset,
            "linux",
            "x86_64",
            tgz.len() as u64,
            elf.len() as u64,
        )
        .unwrap();
        assert_eq!(ok, elf);
        server.join().unwrap();

        // Empty flare/flare is rejected as out of bounds.
        let empty_tgz = build_tgz(&[("flare/flare", b"")]);
        let empty_err = extract_flare_binary_from_tgz(&empty_tgz, "linux", "x86_64")
            .unwrap_err()
            .to_string();
        assert!(empty_err.contains("out of bounds"), "got: {empty_err}");
    }

    #[test]
    fn verify_asset_digest_fails_closed_on_unsupported_or_malformed_digests() {
        let payload = b"archive-bytes";
        for bad in ["", "sha256", "sha512:abcd", "SHA256:0000", "md5:1234"] {
            let err = verify_asset_digest("flare-linux-amd64.tgz", payload, bad)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("unsupported release asset digest"),
                "digest={bad:?}, got: {err}"
            );
        }
        for malformed in ["sha256:not-hex", "sha256:deadbeef"] {
            let err = verify_asset_digest("flare-linux-amd64.tgz", payload, malformed)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("invalid sha256 digest"),
                "digest={malformed:?}, got: {err}"
            );
        }
        let good = format!("sha256:{}", hex(&sha256(payload)));
        verify_asset_digest("flare-linux-amd64.tgz", payload, &good).unwrap();
    }

    #[test]
    fn parse_tar_octal_handles_base256_overflow_and_invalid_utf8() {
        // Valid base-256 values including u64::MAX.
        let small = [0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0];
        assert_eq!(parse_tar_octal(&small).unwrap(), 256);
        let max_u64 = [0x80, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff];
        assert_eq!(parse_tar_octal(&max_u64).unwrap(), u64::MAX);

        // Values >= 2^64 must return an overflow error instead of wrapping mod 2^64.
        let overflow_64 = [0x80, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0];
        let err64 = parse_tar_octal(&overflow_64).unwrap_err().to_string();
        assert!(err64.contains("overflow"), "got: {err64}");
        let overflow_80 = [0x80, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let err80 = parse_tar_octal(&overflow_80).unwrap_err().to_string();
        assert!(err80.contains("overflow"), "got: {err80}");

        // Negative base-256 (0xff) and non-UTF-8 bytes must fail rather than decoding as 0.
        let negative_base256 = [0xff; 12];
        assert!(parse_tar_octal(&negative_base256).is_err());
        let bad_utf8 = [0xfe, 0x00, 0x00];
        assert!(parse_tar_octal(&bad_utf8).is_err());

        // Invalid octal digits fail; empty/zero-padded octal decodes as 0.
        assert!(parse_tar_octal(b"00089\0").is_err());
        assert_eq!(parse_tar_octal(b"\0\0\0").unwrap(), 0);
        assert_eq!(parse_tar_octal(b"0000100\0").unwrap(), 64);
    }

    #[test]
    fn validate_elf_binary_rejects_invalid_os_magic_class_endian_and_arch() {
        let x64 = fake_elf("x86_64", b"ok");
        let arm64 = fake_elf("aarch64", b"ok");
        validate_elf_binary(&x64, "linux", "x86_64").unwrap();
        validate_elf_binary(&x64[..20], "linux", "x86_64").unwrap();
        validate_elf_binary(&arm64, "linux", "aarch64").unwrap();

        assert!(
            validate_elf_binary(&x64, "macos", "x86_64")
                .unwrap_err()
                .to_string()
                .contains("unsupported agent OS")
        );
        assert!(
            validate_elf_binary(b"\x7fELF", "linux", "x86_64")
                .unwrap_err()
                .to_string()
                .contains("not an ELF")
        );
        assert!(
            validate_elf_binary(&[0u8; 64], "linux", "x86_64")
                .unwrap_err()
                .to_string()
                .contains("not an ELF")
        );

        let mut elf32 = x64.clone();
        elf32[4] = 1; // ELFCLASS32
        assert!(
            validate_elf_binary(&elf32, "linux", "x86_64")
                .unwrap_err()
                .to_string()
                .contains("64-bit little-endian")
        );

        let mut elf_be = x64.clone();
        elf_be[5] = 2; // ELFDATA2MSB
        assert!(
            validate_elf_binary(&elf_be, "linux", "x86_64")
                .unwrap_err()
                .to_string()
                .contains("64-bit little-endian")
        );

        assert!(
            validate_elf_binary(&x64, "linux", "riscv64")
                .unwrap_err()
                .to_string()
                .contains("unsupported Linux architecture")
        );
    }

    #[test]
    fn extract_tar_rejects_corrupt_checksum_missing_symlink_and_oversized_longname() {
        let elf = fake_elf("x86_64", b"tar-edge");

        // Missing flare/flare.
        let missing = build_tgz(&[("flare/README.md", b"hello")]);
        assert!(
            extract_flare_binary_from_tgz(&missing, "linux", "x86_64")
                .unwrap_err()
                .to_string()
                .contains("does not contain regular file flare/flare")
        );

        // Normalized ./flare/flare succeeds.
        let dot_slash = build_tgz(&[("./flare/flare", &elf)]);
        assert_eq!(
            extract_flare_binary_from_tgz(&dot_slash, "linux", "x86_64").unwrap(),
            elf
        );

        // Corrupt checksum fails.
        let mut bad_header = [0u8; 512];
        bad_header[..11].copy_from_slice(b"flare/flare");
        bad_header[148..156].copy_from_slice(b"000000\0 ");
        let mut tar = bad_header.to_vec();
        tar.resize(tar.len() + 1024, 0);
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&tar).unwrap();
        let corrupt_tgz = enc.finish().unwrap();
        assert!(
            extract_flare_binary_from_tgz(&corrupt_tgz, "linux", "x86_64")
                .unwrap_err()
                .to_string()
                .contains("checksum")
        );

        // Symlink named flare/flare is ignored, not extracted as a regular file.
        let mut link_header = [0u8; 512];
        link_header[..11].copy_from_slice(b"flare/flare");
        link_header[124..135].copy_from_slice(b"00000000000");
        link_header[148..156].fill(b' ');
        link_header[156] = b'2'; // symlink
        let csum: u32 = link_header.iter().map(|&b| u32::from(b)).sum();
        link_header[148..156].copy_from_slice(format!("{csum:06o}\0 ").as_bytes());
        let mut link_tar = link_header.to_vec();
        link_tar.resize(link_tar.len() + 1024, 0);
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&link_tar).unwrap();
        let link_tgz = enc.finish().unwrap();
        assert!(
            extract_flare_binary_from_tgz(&link_tgz, "linux", "x86_64")
                .unwrap_err()
                .to_string()
                .contains("does not contain regular file flare/flare")
        );

        // GNU longname exceeding 64 KiB fails, while exact 64 KiB and valid GNU longname
        // naming flare/flare succeed.
        let mut long_header = [0u8; 512];
        long_header[..10].copy_from_slice(b"././@LongL");
        let big_size = format!("{:011o}", 64 * 1024 + 1);
        long_header[124..135].copy_from_slice(big_size.as_bytes());
        long_header[148..156].fill(b' ');
        long_header[156] = b'L';
        let csum: u32 = long_header.iter().map(|&b| u32::from(b)).sum();
        long_header[148..156].copy_from_slice(format!("{csum:06o}\0 ").as_bytes());
        let mut long_tar = long_header.to_vec();
        long_tar.resize(long_tar.len() + 1024, 0);
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&long_tar).unwrap();
        let long_tgz = enc.finish().unwrap();
        assert!(
            extract_flare_binary_from_tgz(&long_tgz, "linux", "x86_64")
                .unwrap_err()
                .to_string()
                .contains("exceeds 64 KiB")
        );

        let build_longname_tgz = |long_payload: &[u8], file_bytes: &[u8]| -> Vec<u8> {
            let mut tar = Vec::new();
            let mut lh = [0u8; 512];
            lh[..10].copy_from_slice(b"././@LongL");
            let lsize = format!("{:011o}", long_payload.len());
            lh[124..135].copy_from_slice(lsize.as_bytes());
            lh[148..156].fill(b' ');
            lh[156] = b'L';
            let lsum: u32 = lh.iter().map(|&b| u32::from(b)).sum();
            lh[148..156].copy_from_slice(format!("{lsum:06o}\0 ").as_bytes());
            tar.extend_from_slice(&lh);
            tar.extend_from_slice(long_payload);
            let rem = long_payload.len() % 512;
            if rem != 0 {
                tar.resize(tar.len() + (512 - rem), 0);
            }

            let mut fh = [0u8; 512];
            fh[..9].copy_from_slice(b"truncated");
            let fsize = format!("{:011o}", file_bytes.len());
            fh[124..135].copy_from_slice(fsize.as_bytes());
            fh[148..156].fill(b' ');
            fh[156] = b'0';
            let fsum: u32 = fh.iter().map(|&b| u32::from(b)).sum();
            fh[148..156].copy_from_slice(format!("{fsum:06o}\0 ").as_bytes());
            tar.extend_from_slice(&fh);
            tar.extend_from_slice(file_bytes);
            let frem = file_bytes.len() % 512;
            if frem != 0 {
                tar.resize(tar.len() + (512 - frem), 0);
            }
            tar.resize(tar.len() + 1024, 0);
            let mut enc = GzEncoder::new(Vec::new(), Compression::default());
            enc.write_all(&tar).unwrap();
            enc.finish().unwrap()
        };
        let valid_long = build_longname_tgz(b"flare/flare\0", &elf);
        assert_eq!(
            extract_flare_binary_from_tgz(&valid_long, "linux", "x86_64").unwrap(),
            elf
        );
        let mut max_long_payload = vec![0u8; 64 * 1024];
        max_long_payload[..12].copy_from_slice(b"flare/flare\0");
        let max_long = build_longname_tgz(&max_long_payload, &elf);
        assert_eq!(
            extract_flare_binary_from_tgz(&max_long, "linux", "x86_64").unwrap(),
            elf
        );

        // Truncated tar header block (< 512 bytes) fails cleanly.
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&[b'a'; 100]).unwrap();
        let trunc_tgz = enc.finish().unwrap();
        assert!(
            extract_flare_binary_from_tgz(&trunc_tgz, "linux", "x86_64")
                .unwrap_err()
                .to_string()
                .contains("truncated tar header")
        );

        // Both unsigned and signed tar checksums succeed on headers containing high-bit bytes.
        for use_signed in [false, true] {
            let mut hdr = [0u8; 512];
            hdr[..11].copy_from_slice(b"flare/flare");
            hdr[20] = 0x80; // high-bit byte after NUL terminator splits unsigned vs signed sum
            let fsize = format!("{:011o}", elf.len());
            hdr[124..135].copy_from_slice(fsize.as_bytes());
            hdr[148..156].fill(b' ');
            hdr[156] = b'0';
            let sum: u64 = if use_signed {
                hdr.iter().map(|&b| i64::from(b as i8)).sum::<i64>() as u64
            } else {
                hdr.iter().map(|&b| u64::from(b)).sum()
            };
            hdr[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
            verify_tar_checksum(&hdr).unwrap();
        }

        // Version output parser and platform mapping edge cases.
        assert_eq!(parse_flare_version_output("flare 0.4.2\n").unwrap(), "0.4.2");
        assert!(parse_flare_version_output("").is_err());
        assert!(parse_flare_version_output("flare ").is_err());
        assert!(parse_flare_version_output("other 0.4.2").is_err());
        assert!(asset_name_for_platform("windows", "x86_64").is_err());
        assert!(asset_name_for_platform("linux", "riscv64").is_err());
    }

    #[test]
    fn extract_flare_binary_handles_pax_path_and_size_overrides() {
        let elf = fake_elf("x86_64", b"pax-override-payload");
        let path_rec = "path=flare/flare\n";
        let path_full = format!("{} {path_rec}", path_rec.len() + 3);
        let size_rec = format!("size={}\n", elf.len());
        let size_full = format!("{} {size_rec}", size_rec.len() + 3);
        let mut pax_payload = Vec::new();
        pax_payload.extend_from_slice(path_full.as_bytes());
        pax_payload.extend_from_slice(size_full.as_bytes());

        let mut tar = Vec::new();
        let mut pax_header = [0u8; 512];
        pax_header[..15].copy_from_slice(b"PaxHeader/entry");
        pax_header[100..107].copy_from_slice(b"0000644");
        pax_header[124..135].copy_from_slice(format!("{:011o}", pax_payload.len()).as_bytes());
        pax_header[148..156].fill(b' ');
        pax_header[156] = b'x';
        pax_header[257..263].copy_from_slice(b"ustar\0");
        pax_header[263..265].copy_from_slice(b"00");
        let pax_sum: u32 = pax_header.iter().map(|&b| u32::from(b)).sum();
        pax_header[148..156].copy_from_slice(format!("{pax_sum:06o}\0 ").as_bytes());
        tar.extend_from_slice(&pax_header);
        tar.extend_from_slice(&pax_payload);
        let pax_pad = (512 - pax_payload.len() % 512) % 512;
        tar.resize(tar.len() + pax_pad, 0);

        // Fallback header name differs from flare/flare and header size is zero; PAX overrides both.
        let mut file_header = [0u8; 512];
        file_header[..19].copy_from_slice(b"ignored/placeholder");
        file_header[100..107].copy_from_slice(b"0000755");
        file_header[124..135].copy_from_slice(b"00000000000");
        file_header[148..156].fill(b' ');
        file_header[156] = b'0';
        file_header[257..263].copy_from_slice(b"ustar\0");
        file_header[263..265].copy_from_slice(b"00");
        let file_sum: u32 = file_header.iter().map(|&b| u32::from(b)).sum();
        file_header[148..156].copy_from_slice(format!("{file_sum:06o}\0 ").as_bytes());
        tar.extend_from_slice(&file_header);
        tar.extend_from_slice(&elf);
        let file_pad = (512 - elf.len() % 512) % 512;
        tar.resize(tar.len() + file_pad, 0);
        tar.resize(tar.len() + 1024, 0);

        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&tar).unwrap();
        let tgz = enc.finish().unwrap();

        let extracted = extract_flare_binary_from_tgz(&tgz, "linux", "x86_64").unwrap();
        assert_eq!(extracted, elf);
    }

    #[test]
    fn extract_flare_binary_bounds_expanded_archive_size() {
        let elf = fake_elf("x86_64", b"ok");
        let filler = vec![0x41u8; 16 * 1024];
        let tgz = build_tgz(&[("flare/filler", &filler), ("flare/flare", &elf)]);
        let err = extract_flare_binary_from_tgz_with_limits(&tgz, "linux", "x86_64", 4096, 8192)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("decompressed release archive exceeds 8192-byte limit"),
            "got: {err}"
        );
    }

    #[test]
    fn check_release_transport_compat_rejects_linux_x86_64_roce() {
        assert!(check_release_transport_compat("linux", "x86_64", true).is_err());
        assert!(check_release_transport_compat("linux", "x86_64", false).is_ok());
        assert!(check_release_transport_compat("linux", "aarch64", true).is_ok());
    }
}
