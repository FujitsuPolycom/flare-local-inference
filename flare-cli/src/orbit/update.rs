/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! GitHub Release resolution and Linux CLI archive extraction for `flare orbit update`.

use std::io::Read;
use std::time::Duration;

use flate2::read::MultiGzDecoder;
use serde::Deserialize;

use super::{Failure, constant_time_equal, hex, sha256, unhex32};
use crate::release::{
    BoundedReader, MAX_ARCHIVE_BYTES, MAX_EXPANDED_ARCHIVE_BYTES, PaxValue, c_str_field,
    discard_exact, drain_to_eof, parse_pax_record_updates, parse_tar_octal, read_full_block,
    tar_padded_size, verify_tar_checksum,
};
pub(crate) use crate::release::check_release_transport_compat;
pub use crate::release::{normalize_tag, strip_version_prefix, validate_elf_binary};
#[cfg(test)]
use crate::release::parse_flare_version_output;

/// Default GitHub REST API base URL.
pub const DEFAULT_GITHUB_API_BASE: &str = "https://api.github.com";

const METADATA_TIMEOUT: Duration = Duration::from_secs(30);
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_BINARY_BYTES: u64 = 512 * 1024 * 1024;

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

/// Map a node's `(os, arch)` tuple to the Linux GitHub Release archive published by
/// `.github/workflows/release.yml`.
pub fn asset_name_for_platform(os: &str, arch: &str) -> Result<&'static str, Failure> {
    if os != "linux" {
        return Err(format!("no published Linux agent archive for {os}/{arch}").into());
    }
    crate::release::asset_name_for_platform(os, arch)
        .map_err(|_| format!("no published Linux agent archive for {os}/{arch}").into())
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

fn normalize_api_base(api_base: &str) -> &str {
    api_base.trim().trim_end_matches('/')
}

fn is_https_url(url: &str) -> bool {
    url.get(..8)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
}

fn api_base_host(api_base: &str) -> Option<&str> {
    let base = normalize_api_base(api_base);
    let (_, after_scheme) = base.split_once("://")?;
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or(after_scheme);
    let host_port = authority
        .rsplit_once('@')
        .map_or(authority, |(_, rest)| rest);
    if host_port.starts_with('[') {
        return None;
    }
    let host = host_port
        .split_once(':')
        .map_or(host_port, |(host, _)| host)
        .trim_end_matches('.');
    (!host.is_empty()).then_some(host)
}

fn is_default_github_api_base(api_base: &str) -> bool {
    api_base_host(api_base).is_some_and(|host| host.eq_ignore_ascii_case("api.github.com"))
}

fn requires_https(api_base: &str) -> bool {
    is_https_url(api_base) || is_default_github_api_base(api_base)
}

fn validate_official_download_url(asset_name: &str, download_url: &str) -> Result<(), Failure> {
    let reject = || {
        Err(format!(
            "refusing release asset {asset_name} from unexpected download URL {download_url:?}"
        )
        .into())
    };
    let required_prefix = format!(
        "https://github.com/{}/releases/download/",
        crate::cli::DEFAULT_RELEASE_REPO
    );
    let Some(rest) = download_url.strip_prefix(&required_prefix) else {
        return reject();
    };
    if rest.is_empty()
        || rest
            .bytes()
            .any(|b| matches!(b, b'?' | b'#' | b'\\' | b'@' | 0..=0x20 | 0x7f))
    {
        return reject();
    }
    let mut segments = 0usize;
    let mut last_segment = "";
    for segment in rest.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return reject();
        }
        let lower = segment.to_ascii_lowercase();
        if lower.contains("%2e") || lower.contains("%2f") || lower.contains("%5c") {
            return reject();
        }
        last_segment = segment;
        segments += 1;
    }
    if segments != 2 || last_segment != asset_name {
        return reject();
    }
    Ok(())
}

/// Resolve release metadata from a configurable GitHub API base URL.
pub fn fetch_release_from(
    api_base: &str,
    repo: &str,
    version: Option<&str>,
) -> Result<ReleaseInfo, Failure> {
    let (owner, name) = validate_repo(repo)?;
    let base = normalize_api_base(api_base);
    let url = match version {
        Some(ver) => {
            let tag = normalize_tag(ver)?;
            format!("{base}/repos/{owner}/{name}/releases/tags/{tag}")
        }
        None => format!("{base}/repos/{owner}/{name}/releases/latest"),
    };
    let agent = http_agent(METADATA_TIMEOUT, requires_https(base));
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
    let base = normalize_api_base(api_base);
    if is_default_github_api_base(base) {
        validate_official_download_url(&asset.name, &asset.download_url)?;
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
    let agent = http_agent(DOWNLOAD_TIMEOUT, requires_https(base));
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

fn extract_flare_binary_from_tgz_with_limits(
    archive: &[u8],
    expected_os: &str,
    expected_arch: &str,
    max_binary_bytes: u64,
    max_expanded_bytes: u64,
) -> Result<Vec<u8>, Failure> {
    let mut decoder = BoundedReader {
        inner: MultiGzDecoder::new(archive),
        read: 0,
        limit: max_expanded_bytes,
    };
    let mut header = [0u8; 512];
    let mut gnu_long_name: Option<String> = None;
    let mut pax_path: Option<PaxValue<String>> = None;
    let mut pax_size: Option<PaxValue<u64>> = None;
    let mut pax_global_path: Option<String> = None;
    let mut pax_global_size: Option<u64> = None;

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
            let padded_size = tar_padded_size(header_size)?;
            let mut raw = vec![0u8; header_size as usize];
            decoder.read_exact(&mut raw)?;
            discard_exact(&mut decoder, padded_size - header_size)?;
            let (p, s) = parse_pax_record_updates(&raw)?;
            if p.is_some() {
                pax_path = p;
            }
            if s.is_some() {
                pax_size = s;
            }
            continue;
        }

        if typeflag == b'g' {
            if header_size > 64 * 1024 {
                return Err("tar PAX global extended header exceeds 64 KiB".into());
            }
            let padded_size = tar_padded_size(header_size)?;
            let mut raw = vec![0u8; header_size as usize];
            decoder.read_exact(&mut raw)?;
            discard_exact(&mut decoder, padded_size - header_size)?;
            let (p, s) = parse_pax_record_updates(&raw)?;
            match p {
                Some(PaxValue::Set(v)) => pax_global_path = Some(v),
                Some(PaxValue::Clear) => pax_global_path = None,
                None => {}
            }
            match s {
                Some(PaxValue::Set(v)) => pax_global_size = Some(v),
                Some(PaxValue::Clear) => pax_global_size = None,
                None => {}
            }
            continue;
        }

        if typeflag == b'L' {
            if header_size > 64 * 1024 {
                return Err("tar GNU longname entry exceeds 64 KiB".into());
            }
            let padded_size = tar_padded_size(header_size)?;
            let mut raw = vec![0u8; header_size as usize];
            decoder.read_exact(&mut raw)?;
            discard_exact(&mut decoder, padded_size - header_size)?;
            let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            gnu_long_name = Some(String::from_utf8_lossy(&raw[..end]).into_owned());
            continue;
        }

        if typeflag == b'K' {
            if header_size > 64 * 1024 {
                return Err("tar GNU longlink entry exceeds 64 KiB".into());
            }
            let padded_size = tar_padded_size(header_size)?;
            discard_exact(&mut decoder, padded_size)?;
            continue;
        }

        // POSIX.1-2001 PAX allows data-bearing hard links (typeflag '1'); only typeflags '2'..'6'
        // (symlink, char/block device, directory, FIFO) are always header-only.
        let raw_size = match pax_size.take() {
            Some(PaxValue::Set(s)) => s,
            Some(PaxValue::Clear) => header_size,
            None => pax_global_size.unwrap_or(header_size),
        };
        let size = if matches!(typeflag, b'2'..=b'6') {
            0
        } else {
            raw_size
        };
        let padded_size = tar_padded_size(size)?;

        let gnu_name = gnu_long_name.take();
        let entry_path = match pax_path.take() {
            Some(PaxValue::Set(path)) => path,
            pax_update => {
                let global_path = if matches!(pax_update, Some(PaxValue::Clear)) {
                    None
                } else {
                    pax_global_path.as_deref()
                };
                if let Some(long) = gnu_name {
                    long
                } else if let Some(global) = global_path {
                    global.to_owned()
                } else {
                    let name = c_str_field(&header[0..100]);
                    let prefix = if &header[257..263] == b"ustar\0" {
                        c_str_field(&header[345..500])
                    } else {
                        ""
                    };
                    if prefix.is_empty() {
                        name.to_owned()
                    } else {
                        format!("{prefix}/{name}")
                    }
                }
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
            drain_to_eof(&mut decoder)?;
            return Ok(binary);
        }

        discard_exact(&mut decoder, padded_size)?;
    }

    Err("release archive does not contain regular file flare/flare".into())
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

    fn finish_tar_header(header: &mut [u8; 512]) {
        header[148..156].fill(b' ');
        let sum: u32 = header.iter().map(|&b| u32::from(b)).sum();
        header[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
    }

    fn make_tar_header(name: &str, typeflag: u8, size: usize, ustar_magic: &[u8; 8]) -> [u8; 512] {
        let mut header = [0u8; 512];
        let name_bytes = name.as_bytes();
        header[..name_bytes.len()].copy_from_slice(name_bytes);
        header[100..107].copy_from_slice(b"0000755");
        header[108..115].copy_from_slice(b"0000000");
        header[116..123].copy_from_slice(b"0000000");
        header[124..135].copy_from_slice(format!("{size:011o}").as_bytes());
        header[136..147].copy_from_slice(b"00000000000");
        header[156] = typeflag;
        header[257..265].copy_from_slice(ustar_magic);
        finish_tar_header(&mut header);
        header
    }

    fn append_padded(tar: &mut Vec<u8>, data: &[u8]) {
        tar.extend_from_slice(data);
        let rem = data.len() % 512;
        if rem != 0 {
            tar.resize(tar.len() + (512 - rem), 0);
        }
    }

    fn gzip_bytes(data: &[u8]) -> Vec<u8> {
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(data).unwrap();
        enc.finish().unwrap()
    }

    fn pax_record(key: &str, value: &str) -> String {
        let body = format!(" {key}={value}\n");
        let mut digits = 1usize;
        loop {
            let total = digits + body.len();
            let actual_digits = total.to_string().len();
            if actual_digits == digits {
                return format!("{total}{body}");
            }
            digits = actual_digits;
        }
    }

    #[test]
    fn official_origin_validation_normalizes_api_base_and_rejects_url_traversal() {
        assert!(is_https_url("https://api.github.com"));
        assert!(is_https_url("HTTPS://API.GITHUB.COM"));
        assert!(!is_https_url("http://127.0.0.1:8080"));
        assert!(!is_https_url("https:"));
        // Multibyte UTF-8 straddling byte index 8 must not panic.
        assert!(!is_https_url("http://\u{00e9}xample.test"));
        assert!(!is_https_url("http://\u{2603}example.test"));

        assert!(!is_default_github_api_base("http://127.0.0.1:8080"));
        assert!(!is_default_github_api_base(
            "https://api.github.com.evil.test"
        ));
        assert!(!is_default_github_api_base("https://[::1]:8443"));

        let valid_url = format!(
            "https://github.com/{}/releases/download/v0.4.2/flare-linux-amd64.tgz",
            crate::cli::DEFAULT_RELEASE_REPO
        );
        validate_official_download_url("flare-linux-amd64.tgz", &valid_url).unwrap();

        let evil_asset = ReleaseAsset {
            name: "flare-linux-amd64.tgz".into(),
            download_url: "https://evil.example/flare-linux-amd64.tgz".into(),
            digest: None,
            size: Some(64),
        };
        for api_base in [
            "https://api.github.com/",
            "https://api.github.com///",
            "HTTPS://API.GITHUB.COM",
            "  https://API.GitHub.com/  ",
            "https://api.github.com:443",
            "https://api.github.com:443/",
            "https://api.github.com.",
            "https://api.github.com.:443/",
            "https://user@api.github.com",
            "http://api.github.com",
        ] {
            assert!(
                is_default_github_api_base(api_base),
                "expected official GitHub API host for {api_base:?}"
            );
            assert!(
                requires_https(normalize_api_base(api_base)),
                "expected HTTPS policy for {api_base:?}"
            );
            let err =
                download_and_extract_binary_for_base(api_base, &evil_asset, "linux", "x86_64")
                    .unwrap_err()
                    .to_string();
            assert!(
                err.contains("unexpected download URL"),
                "api_base={api_base:?}, got: {err}"
            );
        }
        assert!(requires_https("HTTPS://mirror.example.test"));
        assert!(!requires_https("http://127.0.0.1:8080"));
        let http_asset = ReleaseAsset {
            name: "flare-linux-amd64.tgz".into(),
            download_url: "http://127.0.0.1:1/flare-linux-amd64.tgz".into(),
            digest: None,
            size: Some(64),
        };
        let https_err = download_and_extract_binary_for_base(
            "HTTPS://mirror.example.test",
            &http_asset,
            "linux",
            "x86_64",
        )
        .unwrap_err()
        .to_string();
        assert!(
            https_err.contains("failed to download") && https_err.contains("https"),
            "expected https_only transport rejection, got: {https_err}"
        );

        let base_prefix = format!(
            "https://github.com/{}/releases/download/",
            crate::cli::DEFAULT_RELEASE_REPO
        );
        for bad_suffix in [
            "",
            "v0.4.2",
            "v0.4.2/",
            "/v0.4.2/flare-linux-amd64.tgz",
            "v0.4.2//flare-linux-amd64.tgz",
            "v0.4.2/./flare-linux-amd64.tgz",
            "v0.4.2/extra/flare-linux-amd64.tgz",
            "v0.4.2/other-asset.tgz",
            "../../../evil/repo/releases/download/v1/flare-linux-amd64.tgz",
            "%2e%2e/flare-linux-amd64.tgz",
            "%2E/flare-linux-amd64.tgz",
            "v0.4.2/%2e%2e/flare-linux-amd64.tgz",
            "v0.4.2/%2E/flare-linux-amd64.tgz",
            "v0.4.2%2ffake/flare-linux-amd64.tgz",
            "v0.4.2%2Ffake/flare-linux-amd64.tgz",
            "v0.4.2%5cfake/flare-linux-amd64.tgz",
            "v0.4.2%5Cfake/flare-linux-amd64.tgz",
            "v0.4.2/%5c/flare-linux-amd64.tgz",
            "v0.4.2/flare-linux-amd64.tgz?token=1",
            "v0.4.2/flare-linux-amd64.tgz#frag",
            "v0.4.2/flare@evil.tgz",
            "v0.4.2\\flare-linux-amd64.tgz",
            "v0.4.2/flare linux.tgz",
            "v0.4.2/flare\n.tgz",
        ] {
            let url = format!("{base_prefix}{bad_suffix}");
            let err = validate_official_download_url("flare-linux-amd64.tgz", &url)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("unexpected download URL"),
                "suffix={bad_suffix:?}, got: {err}"
            );
        }
    }

    #[test]
    fn extract_flare_binary_verifies_gzip_trailer_handles_multi_member_and_bounds_tail() {
        let elf = fake_elf("x86_64", b"gzip-trailer-check");
        let valid_tgz = build_tgz(&[("flare/flare", &elf)]);
        assert_eq!(
            extract_flare_binary_from_tgz(&valid_tgz, "linux", "x86_64").unwrap(),
            elf
        );

        // Corrupting the gzip CRC32 trailer must fail even though flare/flare bytes already decoded.
        let mut bad_crc = valid_tgz.clone();
        let len = bad_crc.len();
        bad_crc[len - 8] ^= 0xff;
        assert!(extract_flare_binary_from_tgz(&bad_crc, "linux", "x86_64").is_err());

        // Corrupting the gzip ISIZE trailer must fail.
        let mut bad_isize = valid_tgz.clone();
        bad_isize[len - 4] ^= 0x01;
        assert!(extract_flare_binary_from_tgz(&bad_isize, "linux", "x86_64").is_err());

        // Truncating the gzip trailer or appending non-gzip trailing bytes must fail.
        assert!(extract_flare_binary_from_tgz(&valid_tgz[..len - 4], "linux", "x86_64").is_err());
        let mut trailing_garbage = valid_tgz.clone();
        trailing_garbage.extend_from_slice(b"not-gzip");
        assert!(extract_flare_binary_from_tgz(&trailing_garbage, "linux", "x86_64").is_err());
        assert!(extract_flare_binary_from_tgz(&[], "linux", "x86_64").is_err());

        // Multi-member concatenated gzip archives (including an empty member) decode cleanly.
        let mut member1_tar = Vec::new();
        member1_tar.extend_from_slice(&make_tar_header("flare/LICENSE", b'0', 10, b"ustar\x0000"));
        append_padded(&mut member1_tar, b"Apache-2.0");
        let mut member2_tar = Vec::new();
        member2_tar.extend_from_slice(&make_tar_header(
            "flare/flare",
            b'0',
            elf.len(),
            b"ustar\x0000",
        ));
        append_padded(&mut member2_tar, &elf);
        member2_tar.resize(member2_tar.len() + 1024, 0);
        let mut multi_tgz = gzip_bytes(&member1_tar);
        multi_tgz.extend_from_slice(&gzip_bytes(&[]));
        multi_tgz.extend_from_slice(&gzip_bytes(&member2_tar));
        assert_eq!(
            extract_flare_binary_from_tgz(&multi_tgz, "linux", "x86_64").unwrap(),
            elf
        );

        // Trailing decompressed data after flare/flare still obeys max_expanded_bytes.
        let filler = vec![0x42u8; 16 * 1024];
        let tail_bomb = build_tgz(&[("flare/flare", &elf), ("flare/trailing", &filler)]);
        let err =
            extract_flare_binary_from_tgz_with_limits(&tail_bomb, "linux", "x86_64", 4096, 8192)
                .unwrap_err()
                .to_string();
        assert!(
            err.contains("decompressed release archive exceeds 8192-byte limit"),
            "got: {err}"
        );
    }

    #[test]
    fn extract_flare_binary_handles_pax_before_gnu_longname_old_gnu_and_header_only_entries() {
        let elf = fake_elf("x86_64", b"tar-edge-pax-gnu");

        // 1. PAX size override followed by GNU 'L' longname and GNU 'K' longlink must apply PAX
        // size and GNU longname to the following file rather than consuming them on 'L' or 'K'.
        let pax_payload = pax_record("size", &elf.len().to_string());
        let long_payload = b"flare/flare\0";
        let longlink_payload = b"ignored-link-target\0";
        let mut tar = Vec::new();
        tar.extend_from_slice(&make_tar_header(
            "PaxHeader/entry",
            b'x',
            pax_payload.len(),
            b"ustar\x0000",
        ));
        append_padded(&mut tar, pax_payload.as_bytes());
        tar.extend_from_slice(&make_tar_header(
            "././@LongLink",
            b'L',
            long_payload.len(),
            b"ustar  \0",
        ));
        append_padded(&mut tar, long_payload);
        tar.extend_from_slice(&make_tar_header(
            "././@LongLink",
            b'K',
            longlink_payload.len(),
            b"ustar  \0",
        ));
        append_padded(&mut tar, longlink_payload);
        tar.extend_from_slice(&make_tar_header("truncated", b'0', 0, b"ustar\x0000"));
        append_padded(&mut tar, &elf);
        tar.resize(tar.len() + 1024, 0);
        let pax_gnu_tgz = gzip_bytes(&tar);
        assert_eq!(
            extract_flare_binary_from_tgz(&pax_gnu_tgz, "linux", "x86_64").unwrap(),
            elf
        );

        // 2. Old-GNU header ("ustar  \0") with atime bytes at offset 345 must not prepend a prefix,
        // while POSIX ustar ("ustar\x0000") still honors the prefix field.
        let mut old_gnu_tar = Vec::new();
        let mut old_gnu_hdr = make_tar_header("flare/flare", b'0', elf.len(), b"ustar  \0");
        old_gnu_hdr[345..357].copy_from_slice(b"14700000000\0");
        finish_tar_header(&mut old_gnu_hdr);
        old_gnu_tar.extend_from_slice(&old_gnu_hdr);
        append_padded(&mut old_gnu_tar, &elf);
        old_gnu_tar.resize(old_gnu_tar.len() + 1024, 0);
        assert_eq!(
            extract_flare_binary_from_tgz(&gzip_bytes(&old_gnu_tar), "linux", "x86_64").unwrap(),
            elf
        );

        let mut posix_prefix_tar = Vec::new();
        let mut posix_hdr = make_tar_header("flare", b'0', elf.len(), b"ustar\x0000");
        posix_hdr[345..350].copy_from_slice(b"flare");
        finish_tar_header(&mut posix_hdr);
        posix_prefix_tar.extend_from_slice(&posix_hdr);
        append_padded(&mut posix_prefix_tar, &elf);
        posix_prefix_tar.resize(posix_prefix_tar.len() + 1024, 0);
        assert_eq!(
            extract_flare_binary_from_tgz(&gzip_bytes(&posix_prefix_tar), "linux", "x86_64")
                .unwrap(),
            elf
        );

        // 3. Header-only entries ('2' symlink through '6' FIFO) with nonzero size must not skip
        // subsequent tar headers.
        let mut header_only_tar = Vec::new();
        for (name, typeflag) in [
            ("flare/symlink", b'2'),
            ("flare/chardev", b'3'),
            ("flare/blockdev", b'4'),
            ("flare/", b'5'),
            ("flare/fifo", b'6'),
        ] {
            header_only_tar.extend_from_slice(&make_tar_header(
                name,
                typeflag,
                4096,
                b"ustar\x0000",
            ));
        }
        header_only_tar.extend_from_slice(&make_tar_header(
            "flare/flare",
            b'0',
            elf.len(),
            b"ustar\x0000",
        ));
        append_padded(&mut header_only_tar, &elf);
        header_only_tar.resize(header_only_tar.len() + 1024, 0);
        assert_eq!(
            extract_flare_binary_from_tgz(&gzip_bytes(&header_only_tar), "linux", "x86_64")
                .unwrap(),
            elf
        );

        // 4. Hard links ('1') honor their payload size across PAX 'x' size overrides, PAX 'x' path
        // + header size, plain header size, zero-size hard links, and global PAX 'g' size
        // overrides without losing 512-byte tar alignment.
        let link_payload = vec![0xA5u8; 513];
        let pax_size_rec = pax_record("size", &link_payload.len().to_string());
        let pax_path_rec = pax_record("path", "flare/hardlink-with-data");
        let pax_zero_rec = pax_record("path", "flare/hardlink-empty");

        let mut pax_hardlink_tar = Vec::new();
        pax_hardlink_tar.extend_from_slice(&make_tar_header(
            "PaxHeader/hardlink-size",
            b'x',
            pax_size_rec.len(),
            b"ustar\x0000",
        ));
        append_padded(&mut pax_hardlink_tar, pax_size_rec.as_bytes());
        pax_hardlink_tar.extend_from_slice(&make_tar_header(
            "flare/hardlink-size",
            b'1',
            0,
            b"ustar\x0000",
        ));
        append_padded(&mut pax_hardlink_tar, &link_payload);

        pax_hardlink_tar.extend_from_slice(&make_tar_header(
            "PaxHeader/hardlink-path",
            b'x',
            pax_path_rec.len(),
            b"ustar\x0000",
        ));
        append_padded(&mut pax_hardlink_tar, pax_path_rec.as_bytes());
        pax_hardlink_tar.extend_from_slice(&make_tar_header(
            "flare/hardlink-path",
            b'1',
            link_payload.len(),
            b"ustar\x0000",
        ));
        append_padded(&mut pax_hardlink_tar, &link_payload);

        pax_hardlink_tar.extend_from_slice(&make_tar_header(
            "flare/hardlink-plain-data",
            b'1',
            link_payload.len(),
            b"ustar\x0000",
        ));
        append_padded(&mut pax_hardlink_tar, &link_payload);

        pax_hardlink_tar.extend_from_slice(&make_tar_header(
            "PaxHeader/hardlink-empty",
            b'x',
            pax_zero_rec.len(),
            b"ustar\x0000",
        ));
        append_padded(&mut pax_hardlink_tar, pax_zero_rec.as_bytes());
        pax_hardlink_tar.extend_from_slice(&make_tar_header(
            "flare/hardlink-empty",
            b'1',
            0,
            b"ustar\x0000",
        ));

        pax_hardlink_tar.extend_from_slice(&make_tar_header(
            "flare/flare",
            b'0',
            elf.len(),
            b"ustar\x0000",
        ));
        append_padded(&mut pax_hardlink_tar, &elf);
        pax_hardlink_tar.resize(pax_hardlink_tar.len() + 1024, 0);
        assert_eq!(
            extract_flare_binary_from_tgz(&gzip_bytes(&pax_hardlink_tar), "linux", "x86_64")
                .unwrap(),
            elf
        );

        let global_set_rec = format!(
            "{}{}",
            pax_record("path", "flare/global-override"),
            pax_record("size", &link_payload.len().to_string())
        );
        let global_clear_rec = format!("{}{}", pax_record("path", ""), pax_record("size", ""));
        let mut global_pax_hardlink_tar = Vec::new();
        global_pax_hardlink_tar.extend_from_slice(&make_tar_header(
            "pax_global_header",
            b'g',
            global_set_rec.len(),
            b"ustar\x0000",
        ));
        append_padded(&mut global_pax_hardlink_tar, global_set_rec.as_bytes());
        global_pax_hardlink_tar.extend_from_slice(&make_tar_header(
            "flare/hardlink-global",
            b'1',
            0,
            b"ustar\x0000",
        ));
        append_padded(&mut global_pax_hardlink_tar, &link_payload);
        // Clearing global `path=` and `size=` via a subsequent `g` header restores header values.
        global_pax_hardlink_tar.extend_from_slice(&make_tar_header(
            "pax_global_header",
            b'g',
            global_clear_rec.len(),
            b"ustar\x0000",
        ));
        append_padded(&mut global_pax_hardlink_tar, global_clear_rec.as_bytes());
        global_pax_hardlink_tar.extend_from_slice(&make_tar_header(
            "flare/flare",
            b'0',
            elf.len(),
            b"ustar\x0000",
        ));
        append_padded(&mut global_pax_hardlink_tar, &elf);
        global_pax_hardlink_tar.resize(global_pax_hardlink_tar.len() + 1024, 0);
        assert_eq!(
            extract_flare_binary_from_tgz(&gzip_bytes(&global_pax_hardlink_tar), "linux", "x86_64")
                .unwrap(),
            elf
        );
    }

    #[test]
    fn standalone_and_orbit_tgz_extractors_match_on_multi_member_and_gzip_trailers() {
        let elf = fake_elf("x86_64", b"multi-member-parity");

        let mut member1 = Vec::new();
        member1.extend_from_slice(&make_tar_header("flare/NOTICE", b'0', 6, b"ustar\x0000"));
        append_padded(&mut member1, b"notice");

        let mut member2 = Vec::new();
        member2.extend_from_slice(&make_tar_header(
            "flare/flare",
            b'0',
            elf.len(),
            b"ustar\x0000",
        ));
        append_padded(&mut member2, &elf);
        member2.resize(member2.len() + 1024, 0);

        let mut multi_tgz = gzip_bytes(&member1);
        multi_tgz.extend_from_slice(&gzip_bytes(&[]));
        multi_tgz.extend_from_slice(&gzip_bytes(&member2));

        assert_eq!(
            extract_flare_binary_from_tgz(&multi_tgz, "linux", "x86_64").unwrap(),
            elf
        );

        let tmp = tempfile::tempdir().unwrap();
        let ok_dir = tmp.path().join("ok");
        crate::self_update::extract_tgz_to_dir(&multi_tgz, &ok_dir, "x86_64").unwrap();
        assert_eq!(std::fs::read(ok_dir.join("flare")).unwrap(), elf);
        assert_eq!(std::fs::read(ok_dir.join("NOTICE")).unwrap(), b"notice");

        let len = multi_tgz.len();
        let mut bad_crc = multi_tgz.clone();
        bad_crc[len - 8] ^= 0xff;
        assert!(extract_flare_binary_from_tgz(&bad_crc, "linux", "x86_64").is_err());
        assert!(
            crate::self_update::extract_tgz_to_dir(&bad_crc, &tmp.path().join("bad_crc"), "x86_64")
                .is_err()
        );

        let mut bad_isize = multi_tgz.clone();
        bad_isize[len - 4] ^= 0x01;
        assert!(extract_flare_binary_from_tgz(&bad_isize, "linux", "x86_64").is_err());
        assert!(
            crate::self_update::extract_tgz_to_dir(
                &bad_isize,
                &tmp.path().join("bad_isize"),
                "x86_64"
            )
            .is_err()
        );

        assert!(extract_flare_binary_from_tgz(&multi_tgz[..len - 4], "linux", "x86_64").is_err());
        assert!(
            crate::self_update::extract_tgz_to_dir(
                &multi_tgz[..len - 4],
                &tmp.path().join("trunc"),
                "x86_64"
            )
            .is_err()
        );

        let mut trailing_garbage = multi_tgz.clone();
        trailing_garbage.extend_from_slice(b"junk");
        assert!(extract_flare_binary_from_tgz(&trailing_garbage, "linux", "x86_64").is_err());
        assert!(
            crate::self_update::extract_tgz_to_dir(
                &trailing_garbage,
                &tmp.path().join("garbage"),
                "x86_64"
            )
            .is_err()
        );
    }
}
