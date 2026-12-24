/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Standalone host-side `flare update` and background auto-update for installations
//! created by `install.sh` or `install.ps1` (identified by `install.json`).

use std::fs;
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
#[cfg(unix)]
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[cfg(any(windows, test))]
use flate2::Crc;
#[cfg(any(windows, test))]
use flate2::read::DeflateDecoder;
#[cfg(any(unix, test))]
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};

#[cfg(any(unix, test))]
use crate::release::{
    BoundedReader, c_str_field, discard_exact, parse_pax_records, parse_tar_octal,
    read_full_block, validate_elf_header, verify_tar_checksum,
};
pub use crate::release::{
    DEFAULT_RELEASE_BASE_URL, asset_name_for_platform, normalize_tag, strip_version_prefix,
};
use crate::release::{
    Failure, MAX_ARCHIVE_BYTES, MAX_EXPANDED_ARCHIVE_BYTES, check_release_transport_compat,
    constant_time_equal, hex, probe_binary_version, sha256, unhex32,
};

const AUTO_CHECK_COOLDOWN_SECS: u64 = 6 * 3600;
const AUTO_ERROR_BACKOFF_SECS: u64 = 3600;
const METADATA_TIMEOUT: Duration = Duration::from_secs(30);
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_SUMS_BYTES: u64 = 1024 * 1024;
const MAX_ARCHIVE_ENTRIES: usize = 16_384;

/// Metadata written by `install.sh` and `install.ps1` to identify a standalone installation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstallMetadata {
    pub schema_version: u32,
    pub method: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    pub install_root: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bin_link: Option<PathBuf>,
    #[serde(default = "default_true")]
    pub auto_update: bool,
    #[serde(default)]
    pub installed_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub added_to_path: Option<bool>,
}

/// Persisted transaction record written before activating a new release so a
/// post-swap metadata write failure can be reconciled on the next launch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct PendingCommit {
    from: String,
    to: String,
    background: bool,
    checked_unix: u64,
}

/// Persisted background update check state and one-shot startup swap notice.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_check_unix: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error_unix: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_swap_notice: Option<SwapNotice>,
}

/// Records an automatic binary swap so the next startup displays an `[    OK    ]` notice once.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwapNotice {
    pub from: String,
    pub to: String,
}

/// Options controlling `flare update`.
#[derive(Clone, Debug, Default)]
pub struct UpdateOptions {
    pub version: Option<String>,
    pub check: bool,
    pub force: bool,
    pub background: bool,
}

/// Outcome of an update or check invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UpdateOutcome {
    UpToDate {
        current: String,
        latest: String,
    },
    UpdateAvailable {
        current: String,
        latest: String,
        pinned: bool,
        force: bool,
    },
    Updated {
        from: String,
        to: String,
    },
    SkippedNotEligible,
    SkippedBusy,
}

fn default_true() -> bool {
    true
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn user_agent() -> String {
    format!("flare/{}", env!("CARGO_PKG_VERSION"))
}

fn install_json_path(install_root: &Path) -> PathBuf {
    install_root.join("install.json")
}

fn update_state_path(install_root: &Path) -> PathBuf {
    install_root.join("update-state.json")
}

fn pending_commit_path(install_root: &Path) -> PathBuf {
    install_root.join("pending-commit.json")
}

/// Persistent lock file placed alongside `install_root` so its inode/handle
/// survives deleting `install_root` during uninstall and serializes uninstall
/// against concurrent background updaters.
fn update_lock_path(install_root: &Path) -> Result<PathBuf, Failure> {
    let parent = install_root
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| format!("invalid install root {}", install_root.display()))?;
    let name = install_root
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .ok_or_else(|| format!("invalid install root {}", install_root.display()))?;
    Ok(parent.join(format!(".{name}.flare-update.lock")))
}

fn read_install_metadata(install_root: &Path) -> Option<InstallMetadata> {
    let raw = fs::read_to_string(install_json_path(install_root)).ok()?;
    let meta = serde_json::from_str::<InstallMetadata>(&raw).ok()?;
    if meta.schema_version == 1 && meta.method == "installer" {
        Some(meta)
    } else {
        None
    }
}

/// Locate the standalone `install.json` governing `exe`, if any.
///
/// Only binaries inside an installation created by `install.sh` (versioned
/// `<root>/versions/<ver>/flare`) or `install.ps1` (`<root>/flare.exe`) match.
/// Package-managed binaries (`/usr/bin/flare`), Orbit agent copies
/// (`~/.local/lib/flare-agent/flare`), manual extracts, and source builds return `None`.
pub fn discover_install(exe: &Path) -> Option<(PathBuf, InstallMetadata)> {
    let resolved = fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
    let parent = resolved.parent()?;
    let mut candidates = Vec::with_capacity(2);
    candidates.push(parent.to_path_buf());
    if let Some(grandparent) = parent.parent()
        && grandparent.file_name().and_then(|n| n.to_str()) == Some("versions")
        && let Some(root) = grandparent.parent()
    {
        candidates.push(root.to_path_buf());
    }
    for root in candidates {
        if let Some(meta) = read_install_metadata(&root) {
            return Some((root, meta));
        }
    }
    None
}

/// Return the version currently activated by `<install_root>/current` on Unix,
/// falling back to `fallback` on Windows or when `current` is absent.
fn active_version_for_install(install_root: &Path, fallback: &str) -> String {
    #[cfg(unix)]
    {
        if let Ok(target) = fs::read_link(install_root.join("current"))
            && let Some(name) = target.file_name().and_then(|n| n.to_str())
            && !name.is_empty()
        {
            return name.to_owned();
        }
    }
    #[cfg(not(unix))]
    let _ = install_root;
    fallback.to_owned()
}

/// On Unix, return `true` when `exe` resides under the active `current` target
/// rather than a retained older `versions/<ver>/` directory.
fn is_active_install_binary(install_root: &Path, exe: &Path) -> bool {
    #[cfg(unix)]
    {
        let current_link = install_root.join("current").join("flare");
        if current_link.exists() {
            let Ok(active_exe) = fs::canonicalize(&current_link) else {
                return false;
            };
            let Ok(this_exe) = fs::canonicalize(exe) else {
                return false;
            };
            return active_exe == this_exe;
        }
    }
    #[cfg(not(unix))]
    let _ = (install_root, exe);
    true
}

fn read_pending_commit(install_root: &Path) -> Option<PendingCommit> {
    fs::read_to_string(pending_commit_path(install_root))
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
}

/// Reconcile a staged `pending-commit.json` once the lock is held. Returns `true`
/// when all metadata writes are complete (or no pending record existed).
fn reconcile_pending_commit(
    install_root: &Path,
    meta: &mut InstallMetadata,
    state: &mut UpdateState,
    active_version: &str,
) -> bool {
    let Some(pending) = read_pending_commit(install_root) else {
        return true;
    };
    if active_version != pending.to {
        // The active binary does not match the pending commit (for example, a
        // previous swap rolled back or crashed before activation). Drop the stale record.
        let _ = fs::remove_file(pending_commit_path(install_root));
        return true;
    }

    let mut install_ok = true;
    if meta.installed_version != pending.to {
        meta.installed_version = pending.to.clone();
        install_ok = write_json_atomic(&install_json_path(install_root), meta).is_ok();
    }

    let mut state_dirty = false;
    if pending.background && pending.from != pending.to {
        let needs_update = state
            .pending_swap_notice
            .as_ref()
            .is_none_or(|existing| existing.to != pending.to);
        if needs_update {
            let from = state
                .pending_swap_notice
                .as_ref()
                .map(|existing| existing.from.clone())
                .unwrap_or_else(|| pending.from.clone());
            if from == pending.to {
                state.pending_swap_notice = None;
            } else {
                state.pending_swap_notice = Some(SwapNotice {
                    from,
                    to: pending.to.clone(),
                });
            }
            state_dirty = true;
        }
    } else if state.pending_swap_notice.is_some() {
        state.pending_swap_notice = None;
        state_dirty = true;
    }
    if state.last_check_unix.is_none_or(|ts| ts < pending.checked_unix) {
        state.last_check_unix = Some(pending.checked_unix);
        state_dirty = true;
    }
    if state.last_error_unix.is_some() {
        state.last_error_unix = None;
        state_dirty = true;
    }

    let state_ok = if state_dirty {
        write_json_atomic(&update_state_path(install_root), state).is_ok()
    } else {
        true
    };

    if install_ok && state_ok {
        let _ = fs::remove_file(pending_commit_path(install_root));
        true
    } else {
        false
    }
}

fn read_update_state(install_root: &Path) -> UpdateState {
    fs::read_to_string(update_state_path(install_root))
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), Failure> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("path {} has no parent directory", path.display()))?;
    fs::create_dir_all(parent)?;
    let mut content = serde_json::to_string_pretty(value)?;
    content.push('\n');
    let nonce = random_nonce();
    let temp = parent.join(format!(
        ".{}.{}.{nonce}.tmp",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("flare"),
        std::process::id()
    ));
    let result = (|| -> Result<(), Failure> {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        file.write_all(content.as_bytes())?;
        file.sync_all()?;
        drop(file);
        replace_file_atomic(&temp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

fn replace_file_atomic(src: &Path, dst: &Path) -> io::Result<()> {
    fs::rename(src, dst)
}

fn random_nonce() -> String {
    let mut bytes = [0u8; 8];
    if ring::rand::SecureRandom::fill(&ring::rand::SystemRandom::new(), &mut bytes).is_err() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        bytes = (nanos as u64).to_le_bytes();
    }
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Parse a stable `MAJOR.MINOR.PATCH` version (with optional leading `v`).
pub fn parse_semver(text: &str) -> Option<(u64, u64, u64)> {
    let stripped = strip_version_prefix(text.trim());
    let mut parts = stripped.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch = parts.next()?.parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

fn http_agent(timeout: Duration, https_only: bool, follow_redirects: bool) -> ureq::Agent {
    let mut builder = ureq::Agent::config_builder()
        .https_only(https_only)
        .timeout_global(Some(timeout))
        .http_status_as_error(false);
    if !follow_redirects {
        builder = builder.max_redirects(0);
    }
    builder.build().into()
}

/// Resolve the latest release tag via HTTP redirect on `<release_base_url>/latest`
/// (avoiding unauthenticated GitHub REST API rate limits).
pub fn resolve_latest_tag(release_base_url: &str) -> Result<String, Failure> {
    let base = release_base_url.trim_end_matches('/');
    let latest_url = format!("{base}/latest");
    let https_only = base.starts_with("https://");
    let agent = http_agent(METADATA_TIMEOUT, https_only, false);

    let mut location: Option<String> = None;
    for use_head in [true, false] {
        let req = if use_head {
            agent.head(&latest_url)
        } else {
            agent.get(&latest_url)
        };
        let response = req
            .header("User-Agent", &user_agent())
            .call()
            .map_err(|e| format!("failed to resolve latest release from {latest_url}: {e}"))?;
        let status = response.status().as_u16();
        if (300..400).contains(&status) {
            if let Some(loc) = response.headers().get("location").and_then(|v| v.to_str().ok()) {
                location = Some(loc.to_owned());
                break;
            }
            return Err(format!("redirect from {latest_url} lacked a Location header").into());
        }
        if use_head && status == 405 {
            continue;
        }
        return Err(format!(
            "latest release endpoint {latest_url} returned HTTP {status} instead of a tag redirect"
        )
        .into());
    }

    let loc = location.ok_or_else(|| format!("no redirect returned from {latest_url}"))?;
    let (_, after_tag) = loc.rsplit_once("/tag/").ok_or_else(|| {
        format!("latest release redirect {loc:?} did not point to a /tag/<VERSION> path")
    })?;
    let tag = after_tag
        .split(['?', '#'])
        .next()
        .unwrap_or("")
        .trim_end_matches('/');
    normalize_tag(tag)
}

/// Parse a `sha256sum`-formatted `SHA256SUMS` body and return the 32-byte digest for `asset_name`.
pub fn parse_sha256sums(sums_text: &str, asset_name: &str) -> Result<[u8; 32], Failure> {
    for line in sums_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(hex_digest) = parts.next() else {
            continue;
        };
        let Some(raw_name) = parts.next() else {
            continue;
        };
        let name = raw_name.trim_start_matches('*').trim_start_matches("./");
        if name == asset_name {
            return unhex32(hex_digest)
                .map_err(|e| format!("invalid SHA-256 digest for {asset_name} in SHA256SUMS: {e}").into());
        }
    }
    Err(format!("SHA256SUMS does not contain an entry for {asset_name}").into())
}

fn download_bytes(url: &str, timeout: Duration, https_only: bool, max_bytes: u64) -> Result<Vec<u8>, Failure> {
    let agent = http_agent(timeout, https_only, true);
    let mut response = agent
        .get(url)
        .header("User-Agent", &user_agent())
        .call()
        .map_err(|e| format!("failed to download {url}: {e}"))?;
    let status = response.status().as_u16();
    if status != 200 {
        return Err(format!("download {url} returned HTTP {status}").into());
    }
    let mut data = Vec::new();
    let mut reader = response
        .body_mut()
        .as_reader()
        .take(max_bytes.saturating_add(1));
    reader
        .read_to_end(&mut data)
        .map_err(|e| format!("failed reading {url}: {e}"))?;
    if data.len() as u64 > max_bytes {
        return Err(format!("download {url} exceeded {max_bytes}-byte limit").into());
    }
    Ok(data)
}

fn verify_official_download_url(release_base_url: &str, url: &str) -> Result<(), Failure> {
    if release_base_url.trim_end_matches('/') == DEFAULT_RELEASE_BASE_URL {
        let required_prefix = format!("{DEFAULT_RELEASE_BASE_URL}/download/");
        if !url.starts_with(&required_prefix) {
            return Err(format!("refusing release download from unexpected URL {url}").into());
        }
    }
    Ok(())
}

/// Download `SHA256SUMS` and the platform archive for `tag`, enforcing strict SHA-256 verification.
pub fn fetch_verified_archive(
    release_base_url: &str,
    tag: &str,
    asset_name: &str,
) -> Result<Vec<u8>, Failure> {
    let base = release_base_url.trim_end_matches('/');
    let https_only = base.starts_with("https://");
    let sums_url = format!("{base}/download/{tag}/SHA256SUMS");
    let archive_url = format!("{base}/download/{tag}/{asset_name}");
    verify_official_download_url(base, &sums_url)?;
    verify_official_download_url(base, &archive_url)?;

    let sums_bytes = download_bytes(&sums_url, METADATA_TIMEOUT, https_only, MAX_SUMS_BYTES)?;
    let sums_text = String::from_utf8(sums_bytes)
        .map_err(|e| format!("SHA256SUMS is not valid UTF-8: {e}"))?;
    let expected = parse_sha256sums(&sums_text, asset_name)?;

    let archive = download_bytes(&archive_url, DOWNLOAD_TIMEOUT, https_only, MAX_ARCHIVE_BYTES)?;
    let actual = sha256(&archive);
    if !constant_time_equal(&actual, &expected) {
        return Err(format!(
            "SHA-256 mismatch for {asset_name}: expected {}, got {}",
            hex(&expected),
            hex(&actual)
        )
        .into());
    }
    Ok(archive)
}

fn validate_archive_relpath(raw: &str) -> Result<Option<PathBuf>, Failure> {
    let trimmed = raw.trim_start_matches("./").trim_end_matches('/');
    if trimmed.is_empty() || trimmed == "flare" {
        return Ok(None);
    }
    let Some(stripped) = trimmed.strip_prefix("flare/") else {
        return Err(format!("unexpected archive entry outside flare/: {raw:?}").into());
    };
    if stripped.is_empty() || stripped.contains('\\') || stripped.starts_with('/') {
        return Err(format!("invalid archive entry path {raw:?}").into());
    }
    let mut rel = PathBuf::new();
    for segment in stripped.split('/') {
        if segment.is_empty() || matches!(segment, "." | "..") {
            return Err(format!("invalid archive entry path {raw:?}").into());
        }
        if segment.chars().any(|c| c == '\0' || c < ' ' || c == ':') {
            return Err(format!("invalid character in archive entry path {raw:?}").into());
        }
        rel.push(segment);
    }
    if rel.to_str().is_some_and(|s| {
        s.eq_ignore_ascii_case("install.json")
            || s.eq_ignore_ascii_case("update-state.json")
            || s.eq_ignore_ascii_case("pending-commit.json")
    }) {
        return Err(format!("archive entry {raw:?} collides with installer metadata").into());
    }
    for comp in rel.components() {
        if !matches!(comp, Component::Normal(_)) {
            return Err(format!("non-normal path component in archive entry {raw:?}").into());
        }
    }
    Ok(Some(rel))
}

/// Extract a release `.tgz` archive into `dest_dir` (stripping the leading `flare/` directory)
/// and validate the extracted ELF binary against `expected_arch`.
#[cfg(any(unix, test))]
pub fn extract_tgz_to_dir(
    archive: &[u8],
    dest_dir: &Path,
    expected_arch: &str,
) -> Result<(), Failure> {
    fs::create_dir_all(dest_dir)?;
    let mut decoder = BoundedReader {
        inner: GzDecoder::new(archive),
        read: 0,
        limit: MAX_EXPANDED_ARCHIVE_BYTES,
    };
    let mut header = [0u8; 512];
    let mut gnu_long_name: Option<String> = None;
    let mut pax_path: Option<String> = None;
    let mut pax_size: Option<u64> = None;
    let mut entries = 0usize;
    let mut total_bytes = 0u64;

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
                return Err("tar PAX header exceeds 64 KiB".into());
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

        entries += 1;
        if entries > MAX_ARCHIVE_ENTRIES {
            return Err("release archive exceeds entry count limit".into());
        }

        let entry_path = if let Some(p) = pax_path.take() {
            let _ = gnu_long_name.take();
            p
        } else if let Some(long) = gnu_long_name.take() {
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

        let Some(rel) = validate_archive_relpath(&entry_path)? else {
            discard_exact(&mut decoder, padded_size)?;
            continue;
        };
        let out_path = dest_dir.join(&rel);

        match typeflag {
            b'5' => {
                fs::create_dir_all(&out_path)?;
                discard_exact(&mut decoder, padded_size)?;
            }
            0 | b'0' => {
                total_bytes = total_bytes
                    .checked_add(size)
                    .ok_or("release archive total extracted size overflow")?;
                if total_bytes > MAX_EXPANDED_ARCHIVE_BYTES {
                    return Err("release archive exceeds maximum extracted size".into());
                }
                if let Some(parent) = out_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                let mut file = fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&out_path)?;
                copy_exact(&mut decoder, &mut file, size)?;
                discard_exact(&mut decoder, padded_size - size)?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt as _;
                    let mode = if rel == Path::new("flare") {
                        0o755
                    } else {
                        0o644
                    };
                    fs::set_permissions(&out_path, fs::Permissions::from_mode(mode))?;
                }
            }
            other => {
                return Err(format!(
                    "unsupported tar entry type {other:?} for {entry_path:?} in release archive"
                )
                .into());
            }
        }
    }

    let cli_path = dest_dir.join("flare");
    if !cli_path.is_file() {
        return Err("release archive does not contain flare/flare".into());
    }
    let header_bytes = read_file_prefix(&cli_path, 64)?;
    validate_elf_header(&header_bytes, expected_arch)?;
    Ok(())
}

/// Extract a release `.zip` archive into `dest_dir` (stripping the leading `flare/` directory)
/// and validate the extracted PE executable(s) against `expected_arch`.
#[cfg(any(windows, test))]
pub fn extract_zip_to_dir(
    archive: &[u8],
    dest_dir: &Path,
    expected_arch: &str,
) -> Result<(), Failure> {
    fs::create_dir_all(dest_dir)?;
    let eocd_pos = find_zip_eocd(archive)?;
    let total_entries = u16::from_le_bytes([archive[eocd_pos + 10], archive[eocd_pos + 11]]) as usize;
    let cd_size = u32::from_le_bytes([
        archive[eocd_pos + 12],
        archive[eocd_pos + 13],
        archive[eocd_pos + 14],
        archive[eocd_pos + 15],
    ]) as usize;
    let cd_offset = u32::from_le_bytes([
        archive[eocd_pos + 16],
        archive[eocd_pos + 17],
        archive[eocd_pos + 18],
        archive[eocd_pos + 19],
    ]) as usize;

    if total_entries > MAX_ARCHIVE_ENTRIES {
        return Err("release zip archive exceeds entry count limit".into());
    }
    let cd_end = cd_offset
        .checked_add(cd_size)
        .filter(|&end| end <= eocd_pos)
        .ok_or("corrupt zip central directory bounds")?;

    let mut pos = cd_offset;
    let mut total_bytes = 0u64;
    for _ in 0..total_entries {
        if pos + 46 > cd_end || &archive[pos..pos + 4] != b"PK\x01\x02" {
            return Err("corrupt zip central directory header".into());
        }
        let method = u16::from_le_bytes([archive[pos + 10], archive[pos + 11]]);
        let expected_crc = u32::from_le_bytes([
            archive[pos + 16],
            archive[pos + 17],
            archive[pos + 18],
            archive[pos + 19],
        ]);
        let comp_size = u32::from_le_bytes([
            archive[pos + 20],
            archive[pos + 21],
            archive[pos + 22],
            archive[pos + 23],
        ]) as usize;
        let uncomp_size = u32::from_le_bytes([
            archive[pos + 24],
            archive[pos + 25],
            archive[pos + 26],
            archive[pos + 27],
        ]) as u64;
        let name_len = u16::from_le_bytes([archive[pos + 28], archive[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([archive[pos + 30], archive[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([archive[pos + 32], archive[pos + 33]]) as usize;
        let ext_attrs = u32::from_le_bytes([
            archive[pos + 38],
            archive[pos + 39],
            archive[pos + 40],
            archive[pos + 41],
        ]);
        let local_offset = u32::from_le_bytes([
            archive[pos + 42],
            archive[pos + 43],
            archive[pos + 44],
            archive[pos + 45],
        ]) as usize;

        let name_start = pos + 46;
        let name_end = name_start + name_len;
        let next_pos = name_end + extra_len + comment_len;
        if next_pos > cd_end {
            return Err("truncated zip central directory entry".into());
        }
        let raw_name = std::str::from_utf8(&archive[name_start..name_end])
            .map_err(|e| format!("non-UTF-8 zip entry name: {e}"))?;
        pos = next_pos;

        // Reject Unix symlinks recorded in external attributes.
        let unix_mode = (ext_attrs >> 16) & 0o170000;
        if unix_mode == 0o120000 {
            return Err(format!("refusing symlink entry {raw_name:?} in release zip").into());
        }

        let is_dir = raw_name.ends_with('/');
        let Some(rel) = validate_archive_relpath(raw_name)? else {
            continue;
        };
        let out_path = dest_dir.join(&rel);
        if is_dir {
            fs::create_dir_all(&out_path)?;
            continue;
        }

        total_bytes = total_bytes
            .checked_add(uncomp_size)
            .ok_or("release zip total extracted size overflow")?;
        if total_bytes > MAX_EXPANDED_ARCHIVE_BYTES {
            return Err("release zip exceeds maximum extracted size".into());
        }

        if local_offset + 30 > archive.len() || &archive[local_offset..local_offset + 4] != b"PK\x03\x04" {
            return Err(format!("corrupt local file header for zip entry {raw_name:?}").into());
        }
        let local_name_len =
            u16::from_le_bytes([archive[local_offset + 26], archive[local_offset + 27]]) as usize;
        let local_extra_len =
            u16::from_le_bytes([archive[local_offset + 28], archive[local_offset + 29]]) as usize;
        let data_start = local_offset + 30 + local_name_len + local_extra_len;
        let data_end = data_start
            .checked_add(comp_size)
            .filter(|&end| end <= archive.len())
            .ok_or_else(|| format!("truncated zip data for entry {raw_name:?}"))?;
        let compressed = &archive[data_start..data_end];

        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut out_file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&out_path)?;

        let mut crc = Crc::new();
        let written = match method {
            0 => {
                crc.update(compressed);
                out_file.write_all(compressed)?;
                compressed.len() as u64
            }
            8 => {
                let mut decoder = DeflateDecoder::new(compressed).take(uncomp_size.saturating_add(1));
                let mut buf = [0u8; 32 * 1024];
                let mut total = 0u64;
                loop {
                    let n = decoder.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    total += n as u64;
                    if total > uncomp_size {
                        return Err(format!(
                            "zip entry {raw_name:?} decompressed beyond declared size"
                        )
                        .into());
                    }
                    crc.update(&buf[..n]);
                    out_file.write_all(&buf[..n])?;
                }
                total
            }
            other => {
                return Err(format!(
                    "unsupported zip compression method {other} for entry {raw_name:?}"
                )
                .into());
            }
        };
        if written != uncomp_size {
            return Err(format!(
                "zip entry {raw_name:?} size mismatch: expected {uncomp_size}, got {written}"
            )
            .into());
        }
        if crc.sum() != expected_crc {
            return Err(format!(
                "zip entry {raw_name:?} CRC-32 mismatch: expected {expected_crc:#010x}, got {:#010x}",
                crc.sum()
            )
            .into());
        }
    }

    let cli_path = dest_dir.join("flare.exe");
    if !cli_path.is_file() {
        return Err("release archive does not contain flare/flare.exe".into());
    }
    let cli_bytes = read_file_prefix(&cli_path, 4096)?;
    validate_pe_header(&cli_bytes, expected_arch)?;
    let app_path = dest_dir.join("flare-app.exe");
    if app_path.is_file() {
        let app_bytes = read_file_prefix(&app_path, 4096)?;
        validate_pe_header(&app_bytes, expected_arch)?;
    }
    Ok(())
}

#[cfg(any(windows, test))]
fn find_zip_eocd(archive: &[u8]) -> Result<usize, Failure> {
    if archive.len() < 22 {
        return Err("release zip archive is truncated".into());
    }
    let min_pos = archive.len().saturating_sub(22 + 65_535);
    for pos in (min_pos..=archive.len() - 22).rev() {
        if &archive[pos..pos + 4] == b"PK\x05\x06" {
            let comment_len = u16::from_le_bytes([archive[pos + 20], archive[pos + 21]]) as usize;
            if pos + 22 + comment_len == archive.len() {
                return Ok(pos);
            }
        }
    }
    Err("release zip archive lacks an end-of-central-directory record".into())
}

fn read_file_prefix(path: &Path, max_len: usize) -> io::Result<Vec<u8>> {
    let mut file = fs::File::open(path)?;
    let mut buf = vec![0u8; max_len];
    let mut read = 0;
    while read < max_len {
        let n = file.read(&mut buf[read..])?;
        if n == 0 {
            break;
        }
        read += n;
    }
    buf.truncate(read);
    Ok(buf)
}

/// Verify a Windows PE executable header matches `expected_arch`.
#[cfg(any(windows, test))]
pub fn validate_pe_header(bytes: &[u8], expected_arch: &str) -> Result<(), Failure> {
    if bytes.len() < 64 || &bytes[0..2] != b"MZ" {
        return Err("extracted Windows binary is not a PE executable".into());
    }
    let pe_offset = u32::from_le_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]) as usize;
    if pe_offset + 6 > bytes.len() || &bytes[pe_offset..pe_offset + 4] != b"PE\0\0" {
        return Err("extracted Windows binary has an invalid PE header".into());
    }
    let expected_machine: u16 = match expected_arch {
        "x86_64" => 0x8664,
        "aarch64" => 0xAA64,
        _ => return Err(format!("unsupported Windows architecture {expected_arch:?}").into()),
    };
    let actual_machine = u16::from_le_bytes([bytes[pe_offset + 4], bytes[pe_offset + 5]]);
    if actual_machine != expected_machine {
        return Err(format!(
            "extracted Windows PE architecture mismatch: expected {expected_arch} (machine={expected_machine:#x}), got {actual_machine:#x}"
        )
        .into());
    }
    Ok(())
}

#[cfg(any(unix, test))]
fn copy_exact(reader: &mut impl Read, writer: &mut impl Write, mut remaining: u64) -> Result<(), Failure> {
    let mut buf = [0u8; 32 * 1024];
    while remaining > 0 {
        let chunk = (remaining as usize).min(buf.len());
        let n = reader.read(&mut buf[..chunk])?;
        if n == 0 {
            return Err("truncated tar file entry in release archive".into());
        }
        writer.write_all(&buf[..n])?;
        remaining -= n as u64;
    }
    Ok(())
}

struct UpdateLock {
    #[allow(dead_code)]
    file: fs::File,
}

impl UpdateLock {
    fn try_acquire(install_root: &Path) -> Result<Option<Self>, Failure> {
        let path = update_lock_path(install_root)?;
        let Some(parent) = path.parent() else {
            return Err(format!("lock path {} has no parent directory", path.display()).into());
        };
        if !parent.is_dir() {
            return Err(format!("install root parent {} does not exist", parent.display()).into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd as _;
            let file = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&path)?;
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
            if rc != 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::WouldBlock {
                    return Ok(None);
                }
                return Err(format!("failed locking {}: {err}", path.display()).into());
            }
            Ok(Some(Self { file }))
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt as _;
            // Exclusive share mode (0) guarantees single-flight lock across processes.
            match fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(false)
                .share_mode(0)
                .open(&path)
            {
                Ok(file) => Ok(Some(Self { file })),
                Err(err) if err.raw_os_error() == Some(32) || err.raw_os_error() == Some(33) => {
                    Ok(None)
                }
                Err(err) => Err(format!("failed locking {}: {err}", path.display()).into()),
            }
        }
    }
}

#[cfg(unix)]
fn apply_extracted_unix(
    install_root: &Path,
    meta: &InstallMetadata,
    staged_dir: &Path,
    target_version: &str,
    previous_version: &str,
) -> Result<(), Failure> {
    apply_extracted_unix_with_hook(
        install_root,
        meta,
        staged_dir,
        target_version,
        previous_version,
        |_| Ok(()),
    )
}

#[cfg(unix)]
fn apply_extracted_unix_with_hook<H>(
    install_root: &Path,
    meta: &InstallMetadata,
    staged_dir: &Path,
    target_version: &str,
    previous_version: &str,
    mut hook: H,
) -> Result<(), Failure>
where
    H: FnMut(&str) -> Result<(), Failure>,
{
    use std::os::unix::fs::symlink;

    let versions_dir = install_root.join("versions");
    fs::create_dir_all(&versions_dir)?;

    let target_dir = versions_dir.join(target_version);
    let mut replaced_dir: Option<PathBuf> = None;
    if target_dir.exists() {
        let backup = versions_dir.join(format!(
            ".replaced-{target_version}-{}-{}",
            std::process::id(),
            random_nonce()
        ));
        fs::rename(&target_dir, &backup)?;
        replaced_dir = Some(backup);
    }
    if let Err(err) = fs::rename(staged_dir, &target_dir) {
        if let Some(backup) = replaced_dir {
            let _ = fs::rename(backup, &target_dir);
        }
        return Err(err.into());
    }

    let tmp_current = install_root.join(format!(".current.{}.{}", std::process::id(), random_nonce()));
    let activate_result = (|| -> Result<(), Failure> {
        hook("before_symlink")?;
        symlink(Path::new("versions").join(target_version), &tmp_current)?;
        hook("before_current_rename")?;
        fs::rename(&tmp_current, install_root.join("current"))?;
        Ok(())
    })();
    if let Err(err) = activate_result {
        let _ = fs::remove_file(&tmp_current);
        if let Some(backup) = replaced_dir {
            let failed = versions_dir.join(format!(
                ".failed-{target_version}-{}-{}",
                std::process::id(),
                random_nonce()
            ));
            let _ = fs::rename(&target_dir, &failed);
            let _ = fs::rename(&backup, &target_dir);
            let _ = fs::remove_dir_all(&failed);
        } else {
            let _ = fs::remove_dir_all(&target_dir);
        }
        return Err(err);
    }

    if let Some(bin_link) = &meta.bin_link
        && !bin_link.exists()
        && let Some(parent) = bin_link.parent()
        && fs::create_dir_all(parent).is_ok()
    {
        let tmp_bin = parent.join(format!(".flare.link.{}.{}", std::process::id(), random_nonce()));
        if symlink(install_root.join("current").join("flare"), &tmp_bin).is_ok() {
            let _ = fs::rename(&tmp_bin, bin_link);
        }
    }

    if let Some(backup) = replaced_dir {
        let _ = fs::remove_dir_all(backup);
    }

    // Keep the new version and the immediately previous version on disk.
    if let Ok(entries) = fs::read_dir(&versions_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if name_str == target_version || name_str == previous_version {
                continue;
            }
            let _ = fs::remove_dir_all(entry.path());
        }
    }
    Ok(())
}

#[cfg(any(windows, test))]
fn cleanup_stale_backups_in(install_root: &Path, preserve_dir: Option<&Path>) {
    let Ok(entries) = fs::read_dir(install_root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if preserve_dir.is_some_and(|preserve| path == preserve) {
            continue;
        }
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str.ends_with(".old.exe") {
            let _ = fs::remove_file(&path);
        } else if (name_str.starts_with('.') && name_str.ends_with(".old"))
            || name_str.starts_with(".staging-")
            || name_str.ends_with(".failed")
        {
            if path.is_dir() {
                let _ = fs::remove_dir_all(&path);
            } else {
                let _ = fs::remove_file(&path);
            }
        }
    }
}

#[cfg(windows)]
fn apply_extracted_windows(
    install_root: &Path,
    staged_dir: &Path,
    previous_version: &str,
) -> Result<(), Failure> {
    apply_extracted_windows_with_hook(install_root, staged_dir, previous_version, |_| Ok(()))
}

/// Transactional in-place replacement used on Windows (compiled in tests on Unix
/// so rollback paths are verified on every host). Keeps the complete old set of
/// executables, notices, and overwritten files until every replacement lands.
#[cfg(any(windows, test))]
fn apply_extracted_windows_with_hook<H>(
    install_root: &Path,
    staged_dir: &Path,
    previous_version: &str,
    mut hook: H,
) -> Result<(), Failure>
where
    H: FnMut(&str) -> Result<(), Failure>,
{
    cleanup_stale_backups_in(install_root, Some(staged_dir));

    let pid = std::process::id();
    let nonce = random_nonce();
    let staged_entries: Vec<(std::ffi::OsString, PathBuf)> = fs::read_dir(staged_dir)?
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .map(|e| (e.file_name(), e.path()))
        .collect();

    let mut backup_names: Vec<std::ffi::OsString> = vec![
        "flare.exe".into(),
        "flare-app.exe".into(),
        "licenses".into(),
        "third_party".into(),
    ];
    for (name, _) in &staged_entries {
        if !backup_names.contains(name) {
            backup_names.push(name.clone());
        }
    }

    let mut moved_backups: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut placed_paths: Vec<PathBuf> = Vec::new();

    let swap_result = (|| -> Result<(), Failure> {
        for (idx, name) in backup_names.iter().enumerate() {
            let existing = install_root.join(name);
            if existing.exists() {
                hook(&format!("backup:{idx}:{}", name.to_string_lossy()))?;
                let name_str = name.to_string_lossy();
                let backup = if let Some(stem) = name_str.strip_suffix(".exe") {
                    install_root.join(format!("{stem}.{previous_version}.{pid}.{nonce}.old.exe"))
                } else {
                    install_root.join(format!(".{name_str}.{previous_version}.{pid}.{nonce}.old"))
                };
                fs::rename(&existing, &backup)?;
                moved_backups.push((existing, backup));
            }
        }
        for (idx, (name, src)) in staged_entries.iter().enumerate() {
            hook(&format!("place:{idx}:{}", name.to_string_lossy()))?;
            let dst = install_root.join(name);
            fs::rename(src, &dst)?;
            placed_paths.push(dst);
        }
        Ok(())
    })();

    if let Err(err) = swap_result {
        for placed in placed_paths.into_iter().rev() {
            if placed.exists() {
                let removed = if placed.is_dir() {
                    fs::remove_dir_all(&placed)
                } else {
                    fs::remove_file(&placed)
                };
                if removed.is_err() {
                    let failed = install_root.join(format!(
                        ".{}.{pid}.{nonce}.failed",
                        placed
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("entry")
                    ));
                    let _ = fs::rename(&placed, &failed);
                }
            }
        }
        for (original, backup) in moved_backups.into_iter().rev() {
            if backup.exists() {
                if original.exists() {
                    let failed = install_root.join(format!(
                        ".{}.{pid}.{nonce}.failed",
                        original
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("entry")
                    ));
                    let _ = fs::rename(&original, &failed);
                }
                let _ = fs::rename(&backup, &original);
            }
        }
        return Err(err);
    }

    for (_, backup) in moved_backups {
        if backup.is_dir() {
            let _ = fs::remove_dir_all(&backup);
        } else {
            let _ = fs::remove_file(&backup);
        }
    }
    Ok(())
}

#[cfg(any(windows, test))]
fn cleanup_stale_backups_locked(install_root: &Path) {
    if let Ok(Some(_lock)) = UpdateLock::try_acquire(install_root) {
        cleanup_stale_backups_in(install_root, None);
    }
}

/// Remove any stale `*.old.exe` backups left behind by an earlier Windows self-update.
pub fn cleanup_stale_backups() {
    #[cfg(windows)]
    {
        if let Ok(exe) = std::env::current_exe()
            && let Some((root, _)) = discover_install(&exe)
        {
            cleanup_stale_backups_locked(&root);
        }
    }
}

/// Return and atomically clear any pending automatic-swap notice for the running version.
pub fn take_pending_swap_notice() -> Option<SwapNotice> {
    let exe = std::env::current_exe().ok()?;
    take_pending_swap_notice_for(&exe, env!("CARGO_PKG_VERSION"))
}

pub(crate) fn take_pending_swap_notice_for(exe: &Path, current_version: &str) -> Option<SwapNotice> {
    let (install_root, _meta) = discover_install(exe)?;
    if !is_active_install_binary(&install_root, exe) {
        // Retained older binaries must not acquire the lock, reconcile metadata, or consume notices.
        return None;
    }
    let _lock = UpdateLock::try_acquire(&install_root).ok().flatten()?;
    let mut meta = read_install_metadata(&install_root)?;
    let mut state = read_update_state(&install_root);
    let active_version = active_version_for_install(&install_root, current_version);
    reconcile_pending_commit(&install_root, &mut meta, &mut state, &active_version);
    let notice = state.pending_swap_notice.clone()?;
    if notice.from == notice.to || notice.to != current_version {
        // Clear no-op or stale mismatched notices on the active binary so future updates are not wedged.
        state.pending_swap_notice = None;
        let _ = write_json_atomic(&update_state_path(&install_root), &state);
        return None;
    }
    state.pending_swap_notice = None;
    let _ = write_json_atomic(&update_state_path(&install_root), &state);
    Some(notice)
}

/// Decide whether a standalone installation is eligible for a background update check right now.
pub(crate) fn should_spawn_background_check(
    exe: &Path,
    current_version: &str,
    config_auto: Option<bool>,
    now: u64,
) -> bool {
    if current_version == "0.0.0" || parse_semver(current_version).is_none() {
        return false;
    }
    let Some((install_root, meta)) = discover_install(exe) else {
        return false;
    };
    if !is_active_install_binary(&install_root, exe) {
        return false;
    }
    let auto_enabled = config_auto.unwrap_or(meta.auto_update);
    if !auto_enabled {
        return false;
    }
    let state = read_update_state(&install_root);
    if let Some(last) = state.last_check_unix
        && now.saturating_sub(last) < AUTO_CHECK_COOLDOWN_SECS
    {
        return false;
    }
    if let Some(last_err) = state.last_error_unix
        && now.saturating_sub(last_err) < AUTO_ERROR_BACKOFF_SECS
    {
        return false;
    }
    true
}

/// Opportunistically spawn `flare update --background` without blocking the current command.
pub fn maybe_spawn_background_update(config_auto: Option<bool>, config_path: Option<&Path>) {
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    if !should_spawn_background_check(&exe, env!("CARGO_PKG_VERSION"), config_auto, now_unix()) {
        return;
    }
    let mut cmd = Command::new(&exe);
    if let Some(path) = config_path {
        cmd.arg("--config").arg(path);
    }
    cmd.args(["update", "--background"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(DETACHED_PROCESS | CREATE_NO_WINDOW);
    }
    #[cfg_attr(not(unix), allow(unused_mut))]
    if let Ok(mut child) = cmd.spawn() {
        #[cfg(unix)]
        let _ = thread::spawn(move || {
            let _ = child.wait();
        });
        #[cfg(not(unix))]
        let _ = child;
    }
}

/// Execute `flare update` (foreground or background) for the current executable.
pub fn run_update(options: &UpdateOptions, config_auto: Option<bool>) -> Result<UpdateOutcome, Failure> {
    let exe = std::env::current_exe()?;
    run_update_with_base(
        &exe,
        env!("CARGO_PKG_VERSION"),
        DEFAULT_RELEASE_BASE_URL,
        options,
        config_auto,
        |binary| probe_binary_version(binary, "staged binary"),
    )
}

pub(crate) fn run_update_with_base<F>(
    exe: &Path,
    current_version: &str,
    release_base_url: &str,
    options: &UpdateOptions,
    config_auto: Option<bool>,
    probe: F,
) -> Result<UpdateOutcome, Failure>
where
    F: Fn(&Path) -> Result<String, Failure>,
{
    let Some((install_root, _initial_meta)) = discover_install(exe) else {
        if options.background {
            return Ok(UpdateOutcome::SkippedNotEligible);
        }
        return Err(format!(
            "cannot self-update {}: no installer install.json was found (update via your package manager, rebuild from source, or install with install.sh / install.ps1)",
            exe.display()
        )
        .into());
    };

    let Some(_lock) = UpdateLock::try_acquire(&install_root)? else {
        if options.background {
            return Ok(UpdateOutcome::SkippedBusy);
        }
        return Err("another flare update is already running for this installation".into());
    };

    // Revalidate install.json under the persistent lock so a concurrent uninstall
    // cannot be resurrected by stale metadata read before locking.
    let Some(mut meta) = read_install_metadata(&install_root) else {
        if options.background {
            return Ok(UpdateOutcome::SkippedNotEligible);
        }
        return Err(format!(
            "cannot self-update {}: installation at {} was removed or lacks valid install.json",
            exe.display(),
            install_root.display()
        )
        .into());
    };

    let active_version = active_version_for_install(&install_root, current_version);
    if options.background {
        let auto_enabled = config_auto.unwrap_or(meta.auto_update);
        if !auto_enabled
            || !is_active_install_binary(&install_root, exe)
            || active_version == "0.0.0"
            || parse_semver(&active_version).is_none()
        {
            return Ok(UpdateOutcome::SkippedNotEligible);
        }
    }

    let now = now_unix();
    let mut state = read_update_state(&install_root);
    reconcile_pending_commit(&install_root, &mut meta, &mut state, &active_version);
    if options.background {
        if let Some(last) = state.last_check_unix
            && now.saturating_sub(last) < AUTO_CHECK_COOLDOWN_SECS
        {
            return Ok(UpdateOutcome::SkippedNotEligible);
        }
        if let Some(last_err) = state.last_error_unix
            && now.saturating_sub(last_err) < AUTO_ERROR_BACKOFF_SECS
        {
            return Ok(UpdateOutcome::SkippedNotEligible);
        }
    }

    let previous_last_check = state.last_check_unix;
    let result = perform_update_locked(
        &install_root,
        &mut meta,
        &mut state,
        &active_version,
        release_base_url,
        options,
        probe,
        now,
    );

    if options.background && result.is_err() {
        // Restore prior check timestamp so AUTO_ERROR_BACKOFF_SECS governs retries
        // instead of the longer AUTO_CHECK_COOLDOWN_SECS window.
        state.last_check_unix = previous_last_check;
        state.last_error_unix = Some(now);
        let _ = write_json_atomic(&update_state_path(&install_root), &state);
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn perform_update_locked<F>(
    install_root: &Path,
    meta: &mut InstallMetadata,
    state: &mut UpdateState,
    current_version: &str,
    release_base_url: &str,
    options: &UpdateOptions,
    probe: F,
    now: u64,
) -> Result<UpdateOutcome, Failure>
where
    F: Fn(&Path) -> Result<String, Failure>,
{
    let tag = match options.version.as_deref() {
        Some(ver) => normalize_tag(ver)?,
        None => resolve_latest_tag(release_base_url)?,
    };
    let target_version = strip_version_prefix(&tag).to_owned();

    if options.background {
        state.last_check_unix = Some(now);
        state.last_error_unix = None;
        let _ = write_json_atomic(&update_state_path(install_root), state);

        // Background auto-updates strictly move forward across stable MAJOR.MINOR.PATCH releases.
        let (Some(cur_sv), Some(tgt_sv)) = (parse_semver(current_version), parse_semver(&target_version))
        else {
            return Ok(UpdateOutcome::UpToDate {
                current: current_version.to_owned(),
                latest: target_version,
            });
        };
        if tgt_sv <= cur_sv {
            return Ok(UpdateOutcome::UpToDate {
                current: current_version.to_owned(),
                latest: target_version,
            });
        }
    } else if !options.force {
        let up_to_date = if options.version.is_none() {
            match (parse_semver(current_version), parse_semver(&target_version)) {
                (Some(cur_sv), Some(tgt_sv)) => tgt_sv <= cur_sv,
                _ => current_version == target_version,
            }
        } else {
            current_version == target_version
        };
        if up_to_date {
            return Ok(UpdateOutcome::UpToDate {
                current: current_version.to_owned(),
                latest: target_version,
            });
        }
    }

    if options.check {
        return Ok(UpdateOutcome::UpdateAvailable {
            current: current_version.to_owned(),
            latest: target_version,
            pinned: options.version.is_some(),
            force: options.force,
        });
    }

    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    check_release_transport_compat(os, arch, cfg!(feature = "roce"))?;
    let asset_name = asset_name_for_platform(os, arch)?;
    let archive = fetch_verified_archive(release_base_url, &tag, asset_name)?;

    let stage_parent = if cfg!(unix) {
        install_root.join("versions")
    } else {
        install_root.to_path_buf()
    };
    fs::create_dir_all(&stage_parent)?;
    let staged_dir = stage_parent.join(format!(
        ".staging-{target_version}-{}-{}",
        std::process::id(),
        random_nonce()
    ));

    let apply_result = (|| -> Result<(), Failure> {
        let pending = PendingCommit {
            from: current_version.to_owned(),
            to: target_version.clone(),
            background: options.background,
            checked_unix: now,
        };
        #[cfg(unix)]
        {
            extract_tgz_to_dir(&archive, &staged_dir, arch)?;
            let staged_cli = staged_dir.join("flare");
            let reported = probe(&staged_cli)?;
            if reported != target_version {
                return Err(format!(
                    "downloaded binary reported version {reported:?}, expected {target_version:?}"
                )
                .into());
            }
            write_json_atomic(&pending_commit_path(install_root), &pending)?;
            if let Err(err) =
                apply_extracted_unix(install_root, meta, &staged_dir, &target_version, current_version)
            {
                let _ = fs::remove_file(pending_commit_path(install_root));
                return Err(err);
            }
        }
        #[cfg(windows)]
        {
            extract_zip_to_dir(&archive, &staged_dir, arch)?;
            let staged_cli = staged_dir.join("flare.exe");
            let reported = probe(&staged_cli)?;
            if reported != target_version {
                return Err(format!(
                    "downloaded binary reported version {reported:?}, expected {target_version:?}"
                )
                .into());
            }
            write_json_atomic(&pending_commit_path(install_root), &pending)?;
            if let Err(err) = apply_extracted_windows(install_root, &staged_dir, current_version) {
                let _ = fs::remove_file(pending_commit_path(install_root));
                return Err(err);
            }
        }
        Ok(())
    })();

    if staged_dir.exists() {
        let _ = fs::remove_dir_all(&staged_dir);
    }
    apply_result?;

    let reconciled = reconcile_pending_commit(install_root, meta, state, &target_version);

    // The new binaries are already committed on disk. In background mode do not
    // return a post-swap metadata write failure that would record last_error_unix;
    // pending-commit.json stays on disk so the next launch reconciles both files.
    if !options.background && !reconciled {
        return Err("updated binaries succeeded, but failed persisting install.json or update-state.json; the next launch will reconcile pending-commit.json".into());
    }

    Ok(UpdateOutcome::Updated {
        from: current_version.to_owned(),
        to: target_version,
    })
}

/// Emit a short reminder on Linux when a local Orbit agent copy exists beside a host update.
pub fn maybe_print_orbit_agent_note(home: &Path) {
    #[cfg(unix)]
    {
        let agent_bin = home.join(".local/lib/flare-agent/flare");
        if agent_bin.is_file() {
            eprintln!(
                "Note: an Orbit agent is installed at {}. Refresh a local agent with `flare agent install`, or paired remote agents with `flare orbit update`.",
                agent_bin.display()
            );
        }
    }
    #[cfg(not(unix))]
    {
        let _ = home;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::DeflateEncoder;
    #[cfg(unix)]
    use flate2::write::GzEncoder;
    #[cfg(unix)]
    use std::net::TcpListener;

    #[cfg(unix)]
    fn fake_elf(arch: &str, payload: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0u8; 64];
        bytes[0..4].copy_from_slice(b"\x7fELF");
        bytes[4] = 2;
        bytes[5] = 1;
        let machine: u16 = match arch {
            "x86_64" => 62,
            "aarch64" => 183,
            other => panic!("unsupported arch {other}"),
        };
        bytes[18..20].copy_from_slice(&machine.to_le_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }

    fn fake_pe(arch: &str, payload: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0u8; 0x80];
        bytes[0..2].copy_from_slice(b"MZ");
        bytes[60..64].copy_from_slice(&(0x40u32).to_le_bytes());
        bytes[0x40..0x44].copy_from_slice(b"PE\0\0");
        let machine: u16 = match arch {
            "x86_64" => 0x8664,
            "aarch64" => 0xAA64,
            other => panic!("unsupported arch {other}"),
        };
        bytes[0x44..0x46].copy_from_slice(&machine.to_le_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }

    #[cfg(unix)]
    fn build_tgz(entries: &[(&str, &[u8])]) -> Vec<u8> {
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

    fn build_zip(entries: &[(&str, &[u8], bool)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for (name, data, deflate) in entries {
            let local_offset = out.len() as u32;
            let mut crc = Crc::new();
            crc.update(data);
            let crc32 = crc.sum();
            let (method, payload) = if *deflate {
                let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
                enc.write_all(data).unwrap();
                (8u16, enc.finish().unwrap())
            } else {
                (0u16, data.to_vec())
            };
            let name_bytes = name.as_bytes();
            // Local file header
            out.extend_from_slice(b"PK\x03\x04");
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&method.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&crc32.to_le_bytes());
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(&payload);

            // Central directory header
            cd.extend_from_slice(b"PK\x01\x02");
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&method.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&crc32.to_le_bytes());
            cd.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&local_offset.to_le_bytes());
            cd.extend_from_slice(name_bytes);
        }
        let cd_offset = out.len() as u32;
        out.extend_from_slice(&cd);
        // End of central directory
        out.extend_from_slice(b"PK\x05\x06");
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(cd.len() as u32).to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[cfg(unix)]
    fn spawn_release_server(
        tag: &'static str,
        asset_name: &'static str,
        archive: Vec<u8>,
        sums_override: Option<String>,
        requests_expected: usize,
    ) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let sums = sums_override.unwrap_or_else(|| {
            let digest = hex(&sha256(&archive));
            format!("{digest}  {asset_name}\n")
        });
        let handle = thread::spawn(move || {
            for _ in 0..requests_expected {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                let first_line = req.lines().next().unwrap_or("");
                let mut parts = first_line.split_whitespace();
                let method = parts.next().unwrap_or("");
                let path = parts.next().unwrap_or("");
                if path == "/releases/latest" {
                    let resp = format!(
                        "HTTP/1.1 302 Found\r\nLocation: http://{addr}/releases/tag/{tag}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    stream.write_all(resp.as_bytes()).unwrap();
                } else if path == format!("/releases/download/{tag}/SHA256SUMS") {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        sums.len(),
                        sums
                    );
                    stream.write_all(resp.as_bytes()).unwrap();
                } else if path == format!("/releases/download/{tag}/{asset_name}") && method == "GET" {
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        archive.len()
                    );
                    stream.write_all(head.as_bytes()).unwrap();
                    stream.write_all(&archive).unwrap();
                } else {
                    stream
                        .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .unwrap();
                }
            }
        });
        (format!("http://{addr}/releases"), handle)
    }

    #[test]
    fn semver_and_sha256sums_parsing() {
        assert_eq!(parse_semver("0.8.1"), Some((0, 8, 1)));
        assert_eq!(parse_semver("v1.2.3"), Some((1, 2, 3)));
        assert_eq!(parse_semver("v1.2.3-rc1"), None);
        assert_eq!(parse_semver("1.2"), None);
        assert!(parse_semver("0.8.0").unwrap() > parse_semver("0.7.11").unwrap());

        let hash = "ab".repeat(32);
        let sums = format!("{hash}  flare-linux-amd64.tgz\n{} *flare-windows-amd64.zip\n", "cd".repeat(32));
        assert_eq!(
            hex(&parse_sha256sums(&sums, "flare-linux-amd64.tgz").unwrap()),
            hash
        );
        assert_eq!(
            hex(&parse_sha256sums(&sums, "flare-windows-amd64.zip").unwrap()),
            "cd".repeat(32)
        );
        assert!(parse_sha256sums(&sums, "missing.tgz").is_err());
    }

    #[test]
    fn zip_extraction_verifies_deflate_crc_and_pe_header() {
        let dir = tempfile::tempdir().unwrap();
        let cli = fake_pe("x86_64", b"cli-payload");
        let app = fake_pe("x86_64", b"app-payload");
        let zip = build_zip(&[
            ("flare/flare.exe", &cli, true),
            ("flare/flare-app.exe", &app, true),
            ("flare/LICENSE", b"Apache-2.0\n", false),
            ("flare/licenses/PyTorch.txt", b"BSD\n", true),
        ]);
        let dest = dir.path().join("out");
        extract_zip_to_dir(&zip, &dest, "x86_64").unwrap();
        assert_eq!(fs::read(dest.join("flare.exe")).unwrap(), cli);
        assert_eq!(fs::read(dest.join("flare-app.exe")).unwrap(), app);
        assert_eq!(fs::read(dest.join("LICENSE")).unwrap(), b"Apache-2.0\n");
        assert_eq!(fs::read(dest.join("licenses/PyTorch.txt")).unwrap(), b"BSD\n");

        // Arch mismatch fails closed.
        let bad_dest = dir.path().join("bad-arch");
        let err = extract_zip_to_dir(&zip, &bad_dest, "aarch64")
            .unwrap_err()
            .to_string();
        assert!(err.contains("PE architecture mismatch"), "got: {err}");

        // Path traversal fails closed even when flare.exe is valid.
        let evil_zip = build_zip(&[
            ("flare/flare.exe", &cli, false),
            ("flare/../evil.exe", &cli, false),
        ]);
        let evil_dest = dir.path().join("evil");
        let evil_err = extract_zip_to_dir(&evil_zip, &evil_dest, "x86_64")
            .unwrap_err()
            .to_string();
        assert!(
            evil_err.contains("invalid archive entry path"),
            "got: {evil_err}"
        );
        assert!(!dir.path().join("evil.exe").exists());

        // Case-insensitive installer metadata collision fails closed even when flare.exe is valid.
        let meta_zip = build_zip(&[
            ("flare/flare.exe", &cli, false),
            ("flare/INSTALL.JSON", b"{}", false),
        ]);
        let meta_dest = dir.path().join("meta-collision");
        let meta_err = extract_zip_to_dir(&meta_zip, &meta_dest, "x86_64")
            .unwrap_err()
            .to_string();
        assert!(
            meta_err.contains("collides with installer metadata"),
            "got: {meta_err}"
        );
        assert!(!meta_dest.join("INSTALL.JSON").exists());
        assert!(!meta_dest.join("install.json").exists());
    }

    #[test]
    fn non_installer_binary_is_never_eligible_for_auto_or_self_update() {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("flare");
        fs::write(&exe, b"binary").unwrap();

        assert!(discover_install(&exe).is_none());
        assert!(!should_spawn_background_check(&exe, "0.7.11", Some(true), 1_000_000));

        let bg = run_update_with_base(
            &exe,
            "0.7.11",
            "http://127.0.0.1:1/releases",
            &UpdateOptions {
                background: true,
                ..Default::default()
            },
            Some(true),
            |_| unreachable!(),
        )
        .unwrap();
        assert_eq!(bg, UpdateOutcome::SkippedNotEligible);

        let fg = run_update_with_base(
            &exe,
            "0.7.11",
            "http://127.0.0.1:1/releases",
            &UpdateOptions::default(),
            None,
            |_| unreachable!(),
        )
        .unwrap_err()
        .to_string();
        assert!(fg.contains("install.json"), "got: {fg}");
    }

    #[cfg(unix)]
    #[test]
    fn background_auto_update_swaps_symlink_and_records_one_shot_startup_notice() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let install_root = dir.path().join("share/flare");
        let v_old = install_root.join("versions/0.7.11");
        fs::create_dir_all(&v_old).unwrap();
        let old_exe = v_old.join("flare");
        fs::write(&old_exe, fake_elf(std::env::consts::ARCH, b"old")).unwrap();
        symlink("versions/0.7.11", install_root.join("current")).unwrap();
        let bin_dir = dir.path().join("bin");
        fs::create_dir_all(&bin_dir).unwrap();
        let bin_link = bin_dir.join("flare");
        symlink(install_root.join("current/flare"), &bin_link).unwrap();

        let meta = InstallMetadata {
            schema_version: 1,
            method: "installer".into(),
            repo: None,
            install_root: install_root.clone(),
            bin_link: Some(bin_link.clone()),
            auto_update: true,
            installed_version: "0.7.11".into(),
            added_to_path: None,
        };
        write_json_atomic(&install_json_path(&install_root), &meta).unwrap();

        // Config opt-out suppresses background updates even with install.json present.
        assert!(!should_spawn_background_check(&bin_link, "0.7.11", Some(false), 1_000_000));
        assert!(should_spawn_background_check(&bin_link, "0.7.11", None, 1_000_000));
        // Dev builds (0.0.0) never auto-update.
        assert!(!should_spawn_background_check(&bin_link, "0.0.0", Some(true), 1_000_000));

        let new_elf = fake_elf(std::env::consts::ARCH, b"new-0.8.0");
        let asset_name = asset_name_for_platform("linux", std::env::consts::ARCH).unwrap();
        let tgz = build_tgz(&[
            ("flare/flare", &new_elf),
            ("flare/LICENSE", b"Apache-2.0\n"),
            ("flare/third_party/rust/README.md", b"notices\n"),
        ]);
        let (base_url, server) = spawn_release_server("v0.8.0", asset_name, tgz, None, 3);

        let outcome = run_update_with_base(
            &bin_link,
            "0.7.11",
            &base_url,
            &UpdateOptions {
                background: true,
                ..Default::default()
            },
            None,
            |_| Ok("0.8.0".into()),
        )
        .unwrap();
        server.join().unwrap();

        assert_eq!(
            outcome,
            UpdateOutcome::Updated {
                from: "0.7.11".into(),
                to: "0.8.0".into(),
            }
        );
        assert_eq!(
            fs::read_link(install_root.join("current")).unwrap(),
            PathBuf::from("versions/0.8.0")
        );
        assert_eq!(fs::read(&bin_link).unwrap(), new_elf);
        assert_eq!(
            fs::read(install_root.join("current/LICENSE")).unwrap(),
            b"Apache-2.0\n"
        );
        // Previous version kept for active processes / rollback.
        assert!(install_root.join("versions/0.7.11/flare").is_file());

        // Pending startup swap notice fires once for 0.8.0, then clears.
        let notice = take_pending_swap_notice_for(&bin_link, "0.8.0").unwrap();
        assert_eq!(
            notice,
            SwapNotice {
                from: "0.7.11".into(),
                to: "0.8.0".into(),
            }
        );
        assert!(take_pending_swap_notice_for(&bin_link, "0.8.0").is_none());

        // Cooldown prevents an immediate second background check.
        assert!(!should_spawn_background_check(&bin_link, "0.8.0", None, now_unix()));
    }

    #[cfg(unix)]
    #[test]
    fn checksum_mismatch_fails_closed_without_mutating_current_symlink() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let install_root = dir.path().join("share/flare");
        let v_old = install_root.join("versions/0.7.11");
        fs::create_dir_all(&v_old).unwrap();
        fs::write(v_old.join("flare"), fake_elf(std::env::consts::ARCH, b"old")).unwrap();
        symlink("versions/0.7.11", install_root.join("current")).unwrap();
        let meta = InstallMetadata {
            schema_version: 1,
            method: "installer".into(),
            repo: None,
            install_root: install_root.clone(),
            bin_link: None,
            auto_update: true,
            installed_version: "0.7.11".into(),
            added_to_path: None,
        };
        write_json_atomic(&install_json_path(&install_root), &meta).unwrap();

        let asset_name = asset_name_for_platform("linux", std::env::consts::ARCH).unwrap();
        let tgz = build_tgz(&[("flare/flare", &fake_elf(std::env::consts::ARCH, b"new"))]);
        let bad_sums = format!("{}  {asset_name}\n", "00".repeat(32));
        let (base_url, server) = spawn_release_server("v0.8.0", asset_name, tgz, Some(bad_sums), 3);

        let err = run_update_with_base(
            &install_root.join("current/flare"),
            "0.7.11",
            &base_url,
            &UpdateOptions::default(),
            None,
            |_| Ok("0.8.0".into()),
        )
        .unwrap_err()
        .to_string();
        server.join().unwrap();

        assert!(err.contains("SHA-256 mismatch"), "got: {err}");
        assert_eq!(
            fs::read_link(install_root.join("current")).unwrap(),
            PathBuf::from("versions/0.7.11")
        );
    }

    #[cfg(unix)]
    #[test]
    fn background_post_tag_failure_uses_error_backoff_not_check_cooldown() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let install_root = dir.path().join("share/flare");
        let v_old = install_root.join("versions/0.7.11");
        fs::create_dir_all(&v_old).unwrap();
        fs::write(v_old.join("flare"), fake_elf(std::env::consts::ARCH, b"old")).unwrap();
        symlink("versions/0.7.11", install_root.join("current")).unwrap();
        let meta = InstallMetadata {
            schema_version: 1,
            method: "installer".into(),
            repo: None,
            install_root: install_root.clone(),
            bin_link: None,
            auto_update: true,
            installed_version: "0.7.11".into(),
            added_to_path: None,
        };
        write_json_atomic(&install_json_path(&install_root), &meta).unwrap();

        let asset_name = asset_name_for_platform("linux", std::env::consts::ARCH).unwrap();
        let tgz = build_tgz(&[("flare/flare", &fake_elf(std::env::consts::ARCH, b"new"))]);
        let bad_sums = format!("{}  {asset_name}\n", "00".repeat(32));
        let (base_url, server) = spawn_release_server("v0.8.0", asset_name, tgz, Some(bad_sums), 3);

        let exe = install_root.join("current/flare");
        let err = run_update_with_base(
            &exe,
            "0.7.11",
            &base_url,
            &UpdateOptions {
                background: true,
                ..Default::default()
            },
            None,
            |_| Ok("0.8.0".into()),
        )
        .unwrap_err()
        .to_string();
        server.join().unwrap();

        assert!(err.contains("SHA-256 mismatch"), "got: {err}");
        let state = read_update_state(&install_root);
        let err_ts = state.last_error_unix.expect("last_error_unix must be recorded");
        assert_eq!(state.last_check_unix, None);
        assert!(!should_spawn_background_check(
            &exe,
            "0.7.11",
            None,
            err_ts + AUTO_ERROR_BACKOFF_SECS - 1
        ));
        assert!(should_spawn_background_check(
            &exe,
            "0.7.11",
            None,
            err_ts + AUTO_ERROR_BACKOFF_SECS
        ));
    }

    #[test]
    fn cleanup_stale_backups_sweeps_stale_artifacts_and_preserves_active_stage() {
        let dir = tempfile::tempdir().unwrap();
        let keep = dir.path().join("flare.exe");
        let stale_exe = dir.path().join("flare.0.7.11.42.abcd.old.exe");
        let stale_dir = dir.path().join(".licenses.0.7.11.42.abcd.old");
        let stale_stage = dir.path().join(".staging-0.7.12-42-abcd");
        let active_stage = dir.path().join(".staging-0.8.0-99-efgh");
        let stale_failed = dir.path().join(".flare.exe.42.abcd.failed");
        fs::write(&keep, b"live").unwrap();
        fs::write(&stale_exe, b"old").unwrap();
        fs::create_dir_all(&stale_dir).unwrap();
        fs::create_dir_all(&stale_stage).unwrap();
        fs::create_dir_all(&active_stage).unwrap();
        fs::write(&stale_failed, b"failed").unwrap();

        // While UpdateLock is held, concurrent startup cleanup must leave rollback backups alone.
        let lock = UpdateLock::try_acquire(dir.path()).unwrap().unwrap();
        cleanup_stale_backups_locked(dir.path());
        assert!(keep.is_file());
        assert!(stale_exe.is_file());
        assert!(stale_dir.is_dir());
        assert!(stale_stage.is_dir());
        assert!(active_stage.is_dir());
        assert!(stale_failed.is_file());

        // Passing preserve_dir protects the active staging directory during apply.
        cleanup_stale_backups_in(dir.path(), Some(&active_stage));
        assert!(keep.is_file());
        assert!(!stale_exe.exists());
        assert!(!stale_dir.exists());
        assert!(!stale_stage.exists());
        assert!(active_stage.is_dir());
        assert!(!stale_failed.exists());

        drop(lock);
        cleanup_stale_backups_locked(dir.path());
        assert!(keep.is_file());
        assert!(!active_stage.exists());
    }

    #[test]
    fn parse_pax_path_handles_multibyte_utf8_and_malformed_lengths() {
        let value = "path=flare/café\n".as_bytes();
        let mut total = value.len() + 2; // "NN "
        while format!("{total} ").len() + value.len() != total {
            total = format!("{total} ").len() + value.len();
        }
        let valid = [format!("{total} ").as_bytes(), value].concat();
        assert_eq!(
            parse_pax_records(&valid).unwrap(),
            (Some("flare/café".to_owned()), None)
        );
        assert!(parse_pax_records(b"2 path=a\n").is_err());
        assert!(parse_pax_records(b"0 path=a\n").is_err());
    }

    #[cfg(windows)]
    #[test]
    fn apply_extracted_windows_replaces_files_and_sweeps_backups() {
        let dir = tempfile::tempdir().unwrap();
        let install_root = dir.path().join("Flare");
        let staged = dir.path().join("staged");
        fs::create_dir_all(install_root.join("licenses")).unwrap();
        fs::create_dir_all(staged.join("licenses")).unwrap();
        fs::write(install_root.join("flare.exe"), b"old-cli").unwrap();
        fs::write(install_root.join("flare-app.exe"), b"old-app").unwrap();
        fs::write(install_root.join("licenses/stale.txt"), b"stale").unwrap();
        fs::write(staged.join("flare.exe"), b"new-cli").unwrap();
        fs::write(staged.join("flare-app.exe"), b"new-app").unwrap();
        fs::write(staged.join("licenses/PyTorch.txt"), b"bsd").unwrap();

        apply_extracted_windows(&install_root, &staged, "0.7.11").unwrap();

        assert_eq!(fs::read(install_root.join("flare.exe")).unwrap(), b"new-cli");
        assert_eq!(
            fs::read(install_root.join("flare-app.exe")).unwrap(),
            b"new-app"
        );
        assert!(!install_root.join("licenses/stale.txt").exists());
        assert_eq!(
            fs::read(install_root.join("licenses/PyTorch.txt")).unwrap(),
            b"bsd"
        );
    }

    #[cfg(unix)]
    #[test]
    fn background_auto_update_never_downgrades_and_check_reports_available() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let install_root = dir.path().join("share/flare");
        let v_cur = install_root.join("versions/0.9.0");
        fs::create_dir_all(&v_cur).unwrap();
        fs::write(v_cur.join("flare"), fake_elf(std::env::consts::ARCH, b"cur")).unwrap();
        symlink("versions/0.9.0", install_root.join("current")).unwrap();
        let meta = InstallMetadata {
            schema_version: 1,
            method: "installer".into(),
            repo: None,
            install_root: install_root.clone(),
            bin_link: None,
            auto_update: true,
            installed_version: "0.9.0".into(),
            added_to_path: None,
        };
        write_json_atomic(&install_json_path(&install_root), &meta).unwrap();

        let asset_name = asset_name_for_platform("linux", std::env::consts::ARCH).unwrap();
        let (base_url, server) = spawn_release_server("v0.8.0", asset_name, Vec::new(), None, 2);

        // Background auto-update sees 0.8.0 <= 0.9.0 and refuses to downgrade.
        let bg = run_update_with_base(
            &install_root.join("current/flare"),
            "0.9.0",
            &base_url,
            &UpdateOptions {
                background: true,
                ..Default::default()
            },
            None,
            |_| unreachable!(),
        )
        .unwrap();
        assert_eq!(
            bg,
            UpdateOutcome::UpToDate {
                current: "0.9.0".into(),
                latest: "0.8.0".into(),
            }
        );

        // Foreground --check reports when a newer version is available without mutating disk.
        let check = run_update_with_base(
            &install_root.join("versions/0.7.11/flare"),
            "0.7.11",
            &base_url,
            &UpdateOptions {
                check: true,
                ..Default::default()
            },
            None,
            |_| unreachable!(),
        )
        .unwrap();
        server.join().unwrap();
        // When `current` points at 0.9.0, checking from any binary compares against the active 0.9.0.
        assert_eq!(
            check,
            UpdateOutcome::UpToDate {
                current: "0.9.0".into(),
                latest: "0.8.0".into(),
            }
        );

        // With `current` pointing at 0.7.11, --check reports 0.8.0 available.
        let v_old = install_root.join("versions/0.7.11");
        fs::create_dir_all(&v_old).unwrap();
        fs::write(v_old.join("flare"), fake_elf(std::env::consts::ARCH, b"old")).unwrap();
        let _ = fs::remove_file(install_root.join("current"));
        symlink("versions/0.7.11", install_root.join("current")).unwrap();
        let (base_url2, server2) = spawn_release_server("v0.8.0", asset_name, Vec::new(), None, 1);
        let check2 = run_update_with_base(
            &install_root.join("current/flare"),
            "0.7.11",
            &base_url2,
            &UpdateOptions {
                check: true,
                ..Default::default()
            },
            None,
            |_| unreachable!(),
        )
        .unwrap();
        server2.join().unwrap();
        assert_eq!(
            check2,
            UpdateOutcome::UpdateAvailable {
                current: "0.7.11".into(),
                latest: "0.8.0".into(),
                pinned: false,
                force: false,
            }
        );
    }

    #[test]
    fn windows_swap_rolls_back_on_second_backup_and_after_first_place() {
        let setup = |dir: &Path| {
            let root = dir.join("Flare");
            let staged = dir.join("staged");
            fs::create_dir_all(root.join("licenses")).unwrap();
            fs::create_dir_all(staged.join("licenses")).unwrap();
            fs::write(root.join("flare.exe"), b"old-cli").unwrap();
            fs::write(root.join("flare-app.exe"), b"old-app").unwrap();
            fs::write(root.join("licenses/old.txt"), b"old-lic").unwrap();
            fs::write(root.join("keep.txt"), b"unrelated").unwrap();
            fs::write(staged.join("flare.exe"), b"new-cli").unwrap();
            fs::write(staged.join("flare-app.exe"), b"new-app").unwrap();
            fs::write(staged.join("licenses/new.txt"), b"new-lic").unwrap();
            (root, staged)
        };

        // Failure while backing up the second executable restores the first executable and notices.
        let dir1 = tempfile::tempdir().unwrap();
        let (root1, staged1) = setup(dir1.path());
        let err1 = apply_extracted_windows_with_hook(&root1, &staged1, "0.7.11", |step| {
            if step == "backup:1:flare-app.exe" {
                return Err("injected second backup failure".into());
            }
            Ok(())
        })
        .unwrap_err()
        .to_string();
        assert!(err1.contains("second backup failure"), "got: {err1}");
        assert_eq!(fs::read(root1.join("flare.exe")).unwrap(), b"old-cli");
        assert_eq!(fs::read(root1.join("flare-app.exe")).unwrap(), b"old-app");
        assert_eq!(fs::read(root1.join("licenses/old.txt")).unwrap(), b"old-lic");
        assert_eq!(fs::read(root1.join("keep.txt")).unwrap(), b"unrelated");

        // Failure after the first staged entry lands removes the new file and restores the full old set.
        let dir2 = tempfile::tempdir().unwrap();
        let (root2, staged2) = setup(dir2.path());
        let mut place_count = 0usize;
        let err2 = apply_extracted_windows_with_hook(&root2, &staged2, "0.7.11", |step| {
            if step.starts_with("place:") {
                place_count += 1;
                if place_count == 2 {
                    return Err("injected second place failure".into());
                }
            }
            Ok(())
        })
        .unwrap_err()
        .to_string();
        assert!(err2.contains("second place failure"), "got: {err2}");
        assert_eq!(fs::read(root2.join("flare.exe")).unwrap(), b"old-cli");
        assert_eq!(fs::read(root2.join("flare-app.exe")).unwrap(), b"old-app");
        assert_eq!(fs::read(root2.join("licenses/old.txt")).unwrap(), b"old-lic");
        assert!(!root2.join("licenses/new.txt").exists());
        assert_eq!(fs::read(root2.join("keep.txt")).unwrap(), b"unrelated");
    }

    #[cfg(unix)]
    #[test]
    fn unix_same_version_activation_failure_restores_previous_contents() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let install_root = dir.path().join("share/flare");
        let v_cur = install_root.join("versions/0.8.0");
        let staged = install_root.join("versions/.staging-0.8.0");
        fs::create_dir_all(&v_cur).unwrap();
        fs::create_dir_all(&staged).unwrap();
        fs::write(v_cur.join("flare"), b"original-0.8.0").unwrap();
        fs::write(staged.join("flare"), b"replacement-0.8.0").unwrap();
        symlink("versions/0.8.0", install_root.join("current")).unwrap();
        let meta = InstallMetadata {
            schema_version: 1,
            method: "installer".into(),
            repo: None,
            install_root: install_root.clone(),
            bin_link: None,
            auto_update: true,
            installed_version: "0.8.0".into(),
            added_to_path: None,
        };

        let err = apply_extracted_unix_with_hook(
            &install_root,
            &meta,
            &staged,
            "0.8.0",
            "0.8.0",
            |step| {
                if step == "before_current_rename" {
                    return Err("injected rename failure".into());
                }
                Ok(())
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("injected rename failure"), "got: {err}");
        assert_eq!(
            fs::read(install_root.join("current/flare")).unwrap(),
            b"original-0.8.0"
        );
    }

    #[cfg(unix)]
    #[test]
    fn retained_linux_binary_preserves_active_notice_and_refuses_downgrade() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let install_root = dir.path().join("share/flare");
        let v_old = install_root.join("versions/1.0.0");
        let v_cur = install_root.join("versions/1.2.0");
        fs::create_dir_all(&v_old).unwrap();
        fs::create_dir_all(&v_cur).unwrap();
        fs::write(v_old.join("flare"), fake_elf(std::env::consts::ARCH, b"1.0.0")).unwrap();
        fs::write(v_cur.join("flare"), fake_elf(std::env::consts::ARCH, b"1.2.0")).unwrap();
        symlink("versions/1.2.0", install_root.join("current")).unwrap();
        let meta = InstallMetadata {
            schema_version: 1,
            method: "installer".into(),
            repo: None,
            install_root: install_root.clone(),
            bin_link: None,
            auto_update: true,
            installed_version: "1.2.0".into(),
            added_to_path: None,
        };
        write_json_atomic(&install_json_path(&install_root), &meta).unwrap();
        let state = UpdateState {
            pending_swap_notice: Some(SwapNotice {
                from: "1.0.0".into(),
                to: "1.2.0".into(),
            }),
            ..Default::default()
        };
        write_json_atomic(&update_state_path(&install_root), &state).unwrap();

        // Retained 1.0.0 binary must not spawn background checks or consume 1.2.0's notice.
        assert!(!should_spawn_background_check(&v_old.join("flare"), "1.0.0", None, 1_000_000));
        assert!(take_pending_swap_notice_for(&v_old.join("flare"), "1.0.0").is_none());
        let notice = take_pending_swap_notice_for(&v_cur.join("flare"), "1.2.0").unwrap();
        assert_eq!(notice.to, "1.2.0");
    }

    #[cfg(unix)]
    #[test]
    fn reconcile_pending_commit_repairs_install_json_and_notice() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let install_root = dir.path().join("share/flare");
        let v_new = install_root.join("versions/0.8.0");
        fs::create_dir_all(&v_new).unwrap();
        fs::write(v_new.join("flare"), fake_elf(std::env::consts::ARCH, b"0.8.0")).unwrap();
        symlink("versions/0.8.0", install_root.join("current")).unwrap();
        let meta = InstallMetadata {
            schema_version: 1,
            method: "installer".into(),
            repo: None,
            install_root: install_root.clone(),
            bin_link: None,
            auto_update: true,
            installed_version: "0.7.11".into(),
            added_to_path: None,
        };
        write_json_atomic(&install_json_path(&install_root), &meta).unwrap();
        let pending = PendingCommit {
            from: "0.7.11".into(),
            to: "0.8.0".into(),
            background: true,
            checked_unix: 12345,
        };
        write_json_atomic(&pending_commit_path(&install_root), &pending).unwrap();

        let notice = take_pending_swap_notice_for(&v_new.join("flare"), "0.8.0").unwrap();
        assert_eq!(
            notice,
            SwapNotice {
                from: "0.7.11".into(),
                to: "0.8.0".into(),
            }
        );
        let repaired_meta = read_install_metadata(&install_root).unwrap();
        assert_eq!(repaired_meta.installed_version, "0.8.0");
        assert!(!pending_commit_path(&install_root).exists());
        let repaired_state = read_update_state(&install_root);
        assert_eq!(repaired_state.last_check_unix, Some(12345));
    }

    #[cfg(unix)]
    #[test]
    fn chained_background_updates_coalesce_swap_notice_and_clear_stale() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let install_root = dir.path().join("share/flare");
        let v_old = install_root.join("versions/0.7.10");
        let v_mid = install_root.join("versions/0.7.11");
        let v_new = install_root.join("versions/0.8.0");
        fs::create_dir_all(&v_old).unwrap();
        fs::create_dir_all(&v_mid).unwrap();
        fs::create_dir_all(&v_new).unwrap();
        fs::write(v_old.join("flare"), fake_elf(std::env::consts::ARCH, b"0.7.10")).unwrap();
        fs::write(v_mid.join("flare"), fake_elf(std::env::consts::ARCH, b"0.7.11")).unwrap();
        fs::write(v_new.join("flare"), fake_elf(std::env::consts::ARCH, b"0.8.0")).unwrap();
        let mut meta = InstallMetadata {
            schema_version: 1,
            method: "installer".into(),
            repo: None,
            install_root: install_root.clone(),
            bin_link: None,
            auto_update: true,
            installed_version: "0.7.10".into(),
            added_to_path: None,
        };
        write_json_atomic(&install_json_path(&install_root), &meta).unwrap();

        // First unnoticed background swap: 0.7.10 -> 0.7.11.
        let mut state = UpdateState::default();
        symlink("versions/0.7.11", install_root.join("current")).unwrap();
        write_json_atomic(
            &pending_commit_path(&install_root),
            &PendingCommit {
                from: "0.7.10".into(),
                to: "0.7.11".into(),
                background: true,
                checked_unix: 100,
            },
        )
        .unwrap();
        assert!(reconcile_pending_commit(&install_root, &mut meta, &mut state, "0.7.11"));
        assert_eq!(
            state.pending_swap_notice,
            Some(SwapNotice {
                from: "0.7.10".into(),
                to: "0.7.11".into(),
            })
        );

        // Second unnoticed background swap before any TTY notice consumption: 0.7.11 -> 0.8.0.
        let _ = fs::remove_file(install_root.join("current"));
        symlink("versions/0.8.0", install_root.join("current")).unwrap();
        write_json_atomic(
            &pending_commit_path(&install_root),
            &PendingCommit {
                from: "0.7.11".into(),
                to: "0.8.0".into(),
                background: true,
                checked_unix: 200,
            },
        )
        .unwrap();
        assert!(reconcile_pending_commit(&install_root, &mut meta, &mut state, "0.8.0"));
        assert_eq!(
            state.pending_swap_notice,
            Some(SwapNotice {
                from: "0.7.10".into(),
                to: "0.8.0".into(),
            })
        );

        // Retained older binary must not consume or clear the notice.
        assert!(take_pending_swap_notice_for(&v_old.join("flare"), "0.7.10").is_none());
        assert_eq!(
            read_update_state(&install_root).pending_swap_notice,
            Some(SwapNotice {
                from: "0.7.10".into(),
                to: "0.8.0".into(),
            })
        );

        // Active binary consumes the coalesced notice once.
        assert_eq!(
            take_pending_swap_notice_for(&v_new.join("flare"), "0.8.0"),
            Some(SwapNotice {
                from: "0.7.10".into(),
                to: "0.8.0".into(),
            })
        );
        assert!(read_update_state(&install_root).pending_swap_notice.is_none());

        // Stale mismatched notice on the active binary is cleared rather than wedging future notices.
        state.pending_swap_notice = Some(SwapNotice {
            from: "0.7.0".into(),
            to: "0.7.1".into(),
        });
        write_json_atomic(&update_state_path(&install_root), &state).unwrap();
        assert!(take_pending_swap_notice_for(&v_new.join("flare"), "0.8.0").is_none());
        assert!(read_update_state(&install_root).pending_swap_notice.is_none());
    }
}
