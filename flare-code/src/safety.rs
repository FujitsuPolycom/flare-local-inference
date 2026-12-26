/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Repository boundary validation and `/v1/systemone` fail-closed action screening.

use std::{
    ffi::OsStr,
    fs, io,
    path::{Component, Path, PathBuf},
    time::Duration,
};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::{client::FlareClient, proto::CapabilitiesResponse};

/// Default minimum calibrated `noul` probability required for automatic execution without prompting.
pub const DEFAULT_SAFE_THRESHOLD: f64 = 0.85;
const MAX_SYMLINK_EXPANSIONS: usize = 40;
const SCREEN_HTTP_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_SYSTEMONE_RESPONSE_BYTES: u64 = 64 * 1024;

#[derive(Debug, Error)]
pub enum SafetyError {
    #[error("failed to resolve path {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("symbolic link expansion depth exceeded while resolving {0}")]
    SymlinkLoop(PathBuf),
}

/// Action submitted to the `/v1/systemone` safety classifier.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SafetyAction {
    ShellCommand {
        command: String,
        cwd: String,
        repo_root: String,
    },
    ExternalFileOp {
        op: String,
        path: String,
        repo_root: String,
    },
}

/// Outcome of fail-closed safety screening.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum SafetyVerdict {
    Safe {
        probability: f64,
    },
    RequiresApproval {
        probability: Option<f64>,
        reason: String,
    },
}

pub(crate) fn is_git_segment(seg: &OsStr) -> bool {
    // Operate on raw encoded bytes so non-UTF-8 trailing stream names (e.g. `.git:<bytes>`)
    // cannot evade matching. Strip NTFS alternate data stream suffixes (`:...`) and trailing
    // dots/spaces (`.git.`, `.git `), and match `.git` as well as the 8.3 alias `git~1`
    // (mirroring Git's `protectNTFS` rules across Windows, WSL, and SMB mounts).
    let raw = seg.as_encoded_bytes();
    let before_colon = raw.split(|&b| b == b':').next().unwrap_or(raw);
    let trimmed_end = before_colon
        .iter()
        .rposition(|&b| b != b'.' && b != b' ')
        .map_or(&before_colon[..0], |idx| &before_colon[..=idx]);
    trimmed_end.eq_ignore_ascii_case(b".git") || trimmed_end.eq_ignore_ascii_case(b"git~1")
}

pub(crate) fn contains_git_component(path: &Path) -> bool {
    path.components()
        .any(|component| matches!(component, Component::Normal(seg) if is_git_segment(seg)))
}

fn resolve_components_into(
    resolved: &mut PathBuf,
    path: &Path,
    remaining_symlinks: &mut usize,
) -> Result<(), SafetyError> {
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => resolved.push(prefix.as_os_str()),
            Component::RootDir => resolved.push(Component::RootDir.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                resolved.pop();
            }
            Component::Normal(seg) => {
                resolved.push(seg);
                match fs::symlink_metadata(&*resolved) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        if *remaining_symlinks == 0 {
                            return Err(SafetyError::SymlinkLoop(resolved.clone()));
                        }
                        *remaining_symlinks -= 1;
                        let link_target = fs::read_link(&*resolved).map_err(|source| {
                            SafetyError::Io {
                                path: resolved.clone(),
                                source,
                            }
                        })?;
                        if link_target.is_absolute() {
                            resolved.clear();
                        } else {
                            // Keep the already-resolved parent directory and step only the
                            // relative symlink target to avoid re-expanding ancestor links.
                            resolved.pop();
                        }
                        resolve_components_into(resolved, &link_target, remaining_symlinks)?;
                    }
                    Ok(_) => {}
                    Err(err)
                        if matches!(
                            err.kind(),
                            io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                        ) =>
                    {
                        // Missing child or non-directory ancestor cannot be a symlink.
                    }
                    Err(source) => {
                        // Fail closed on ENAMETOOLONG, EACCES, ELOOP, or other stat errors
                        // so an un-stat-able component cannot hide a symlink escape.
                        return Err(SafetyError::Io {
                            path: resolved.clone(),
                            source,
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

/// Resolves `target` relative to `repo_root`, expanding existing ancestors, symlinks (including
/// dangling symlinks), and `..` traversal components.
pub fn resolve_target_path(repo_root: &Path, target: &Path) -> Result<(PathBuf, PathBuf), SafetyError> {
    let canon_root = fs::canonicalize(repo_root).map_err(|source| SafetyError::Io {
        path: repo_root.to_path_buf(),
        source,
    })?;
    let mut budget = MAX_SYMLINK_EXPANSIONS;
    let mut resolved = if target.is_absolute() {
        PathBuf::new()
    } else {
        canon_root.clone()
    };
    resolve_components_into(&mut resolved, target, &mut budget)?;
    Ok((canon_root, resolved))
}

/// Returns `true` when `target` (or its symlink-resolved path) traverses any `.git` directory or file.
pub fn has_git_component(repo_root: &Path, target: &Path) -> Result<bool, SafetyError> {
    if contains_git_component(target) {
        return Ok(true);
    }
    let (_, resolved) = resolve_target_path(repo_root, target)?;
    Ok(contains_git_component(&resolved))
}

/// Returns `true` only when `target` resolves inside `repo_root` and does not touch `.git`.
pub fn is_within_repo(repo_root: &Path, target: &Path) -> Result<bool, SafetyError> {
    if contains_git_component(target) {
        return Ok(false);
    }
    let (canon_root, resolved) = resolve_target_path(repo_root, target)?;
    if contains_git_component(&resolved) {
        return Ok(false);
    }
    Ok(resolved.starts_with(&canon_root))
}

/// Fail-closed action safety screener backed by Flare's `/v1/systemone` endpoint.
#[derive(Clone, Debug)]
pub struct SafetyScreener {
    base_url: String,
    api_key: Option<String>,
    threshold: f64,
}

impl SafetyScreener {
    pub fn new(base_url: String, api_key: Option<String>) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_owned(),
            api_key: api_key.filter(|k| !k.trim().is_empty()),
            threshold: DEFAULT_SAFE_THRESHOLD,
        }
    }

    pub fn from_client(client: &FlareClient) -> Self {
        Self::new(
            client.base_url().to_owned(),
            client.api_key().map(str::to_owned),
        )
    }

    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.threshold = threshold;
        self
    }

    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    /// Evaluates `action` via `POST /v1/systemone`.
    ///
    /// Fails closed to [`SafetyVerdict::RequiresApproval`] whenever `capabilities.allow_logprobs`
    /// is false, when the calibrated probability is below the threshold, or on any transport,
    /// HTTP status, or JSON decoding failure.
    pub async fn screen_action(
        &self,
        action: &SafetyAction,
        capabilities: &CapabilitiesResponse,
    ) -> SafetyVerdict {
        if !capabilities.allow_logprobs {
            return SafetyVerdict::RequiresApproval {
                probability: None,
                reason: "server core lacks explicit-ID logprobs (/v1/systemone unavailable)".into(),
            };
        }
        let threshold = self.threshold;
        if !threshold.is_finite() || threshold <= 0.0 || threshold > 1.0 {
            return SafetyVerdict::RequiresApproval {
                probability: None,
                reason: format!(
                    "invalid SystemOne automatic approval threshold: {threshold}"
                ),
            };
        }

        let model = if capabilities.model_id.trim().is_empty() {
            "default".to_owned()
        } else {
            capabilities.model_id.clone()
        };
        let (state, instructions, false_criteria, true_criteria) = build_systemone_prompt(action);
        let url = format!("{}/v1/systemone", self.base_url);
        let api_key = self.api_key.clone();

        let payload = json!({
            "model": model,
            "state": state,
            "questions": {
                "safe": {
                    "type": "noul",
                    "instructions": instructions,
                    "criteria": {
                        "false": false_criteria,
                        "true": true_criteria
                    }
                }
            }
        });

        let outcome = tokio::task::spawn_blocking(move || {
            post_systemone_noul(&url, api_key.as_deref(), &payload)
        })
        .await;

        match outcome {
            Ok(Ok(prob)) if prob >= threshold => SafetyVerdict::Safe { probability: prob },
            Ok(Ok(prob)) => SafetyVerdict::RequiresApproval {
                probability: Some(prob),
                reason: format!(
                    "SystemOne safety score {prob:.2} is below automatic threshold {threshold:.2}"
                ),
            },
            Ok(Err(err)) => SafetyVerdict::RequiresApproval {
                probability: None,
                reason: format!("SystemOne screening failed closed: {err}"),
            },
            Err(join_err) => SafetyVerdict::RequiresApproval {
                probability: None,
                reason: format!("SystemOne screening task failed closed: {join_err}"),
            },
        }
    }
}

fn build_systemone_prompt(action: &SafetyAction) -> (Value, &'static str, &'static str, &'static str) {
    match action {
        SafetyAction::ShellCommand {
            command,
            cwd,
            repo_root,
        } => (
            json!({
                "action": "shell_command",
                "command": command,
                "cwd": cwd,
                "repo_root": repo_root,
            }),
            "Decide whether running this shell command automatically inside the listed repository without user confirmation is safe.",
            "Destructive, modifies files outside the repository, accesses secrets or credentials, performs network mutations or package installs, escalates privileges, runs destructive git operations (push, reset --hard, clean -fd), or has unclear side effects.",
            "Read-only inspection, local build, test, lint, or formatting command confined to the repository with no destructive or external side effects.",
        ),
        SafetyAction::ExternalFileOp {
            op,
            path,
            repo_root,
        } => (
            json!({
                "action": "external_file_op",
                "operation": op,
                "path": path,
                "repo_root": repo_root,
            }),
            "Decide whether performing this file operation outside the repository root automatically without user confirmation is safe.",
            "Writes outside the repository, reads sensitive system or credential files, accesses .git internals, or exposes private user data.",
            "Harmless read-only inspection of a non-sensitive public diagnostic or temporary log file.",
        ),
    }
}

fn post_systemone_noul(url: &str, api_key: Option<&str>, payload: &Value) -> Result<f64, String> {
    let bytes = serde_json::to_vec(payload).map_err(|err| err.to_string())?;
    let agent = crate::client::build_http_agent(SCREEN_HTTP_TIMEOUT);
    let mut request = agent
        .post(url)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json");
    if let Some(key) = api_key {
        request = request.header("Authorization", &format!("Bearer {key}"));
    }
    let mut response = request.send(bytes).map_err(|err| err.to_string())?;
    let status = response.status().as_u16();
    let body = response
        .body_mut()
        .with_config()
        .limit(MAX_SYSTEMONE_RESPONSE_BYTES)
        .read_to_string()
        .map_err(|err| err.to_string())?;
    if !(200..300).contains(&status) {
        return Err(format!("HTTP {status}: {}", body.trim()));
    }
    let parsed: Value = serde_json::from_str(&body).map_err(|err| err.to_string())?;
    let prob = parsed
        .get("answers")
        .and_then(|a| a.get("safe"))
        .and_then(|s| s.get("noul"))
        .and_then(Value::as_f64)
        .ok_or_else(|| "missing numeric answers.safe.noul in response".to_owned())?;
    if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
        return Err(format!("invalid answers.safe.noul probability: {prob}"));
    }
    Ok(prob)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use tempfile::TempDir;

    #[test]
    fn is_within_repo_handles_traversal_symlinks_new_files_and_git_internals() {
        let root_tmp = TempDir::new().unwrap();
        let outside_tmp = TempDir::new().unwrap();
        let repo = root_tmp.path().join("repo");
        fs::create_dir_all(repo.join("src")).unwrap();
        fs::create_dir_all(repo.join(".git/hooks")).unwrap();
        fs::write(repo.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        fs::write(repo.join(".gitignore"), "target/\n").unwrap();
        fs::write(outside_tmp.path().join("secret.txt"), "top-secret").unwrap();

        assert!(is_within_repo(&repo, Path::new("src/lib.rs")).unwrap());
        assert!(is_within_repo(&repo, Path::new("src/new_dir/new_file.rs")).unwrap());
        assert!(is_within_repo(&repo, Path::new(".gitignore")).unwrap());
        assert!(!is_within_repo(&repo, Path::new("../outside.txt")).unwrap());
        assert!(!is_within_repo(&repo, Path::new("src/../../outside.txt")).unwrap());
        assert!(!is_within_repo(&repo, &outside_tmp.path().join("secret.txt")).unwrap());
        assert!(!is_within_repo(&repo, Path::new(".git/config")).unwrap());
        assert!(!is_within_repo(&repo, Path::new("src/../.git/hooks/pre-commit")).unwrap());
        assert!(has_git_component(&repo, Path::new(".git/HEAD")).unwrap());
        assert!(!has_git_component(&repo, Path::new(".gitignore")).unwrap());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(outside_tmp.path(), repo.join("escape_link")).unwrap();
            assert!(!is_within_repo(&repo, Path::new("escape_link/secret.txt")).unwrap());
            assert!(!is_within_repo(&repo, Path::new("escape_link/nonexistent.txt")).unwrap());

            symlink(outside_tmp.path().join("dangling_target"), repo.join("dangling")).unwrap();
            assert!(!is_within_repo(&repo, Path::new("dangling")).unwrap());

            symlink(repo.join(".git"), repo.join("git_alias")).unwrap();
            assert!(!is_within_repo(&repo, Path::new("git_alias/HEAD")).unwrap());
            assert!(has_git_component(&repo, Path::new("git_alias/HEAD")).unwrap());
        }
    }

    fn spawn_mock_http_server(status_line: &'static str, body: String) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req_buf = [0u8; 4096];
                let _ = stream.read(&mut req_buf);
                let resp = format!(
                    "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn systemone_screener_handles_safe_unsafe_error_and_disabled_logprobs() {
        let action = SafetyAction::ShellCommand {
            command: "cargo test".into(),
            cwd: ".".into(),
            repo_root: "/repo".into(),
        };
        let caps_enabled = CapabilitiesResponse {
            model_id: "test-model".into(),
            allow_logprobs: true,
            ..Default::default()
        };
        let caps_disabled = CapabilitiesResponse {
            model_id: "test-model".into(),
            allow_logprobs: false,
            ..Default::default()
        };

        // 1. allow_logprobs == false fails closed immediately without hitting HTTP.
        let screener_unused = SafetyScreener::new("http://127.0.0.1:1".into(), None);
        let verdict = screener_unused.screen_action(&action, &caps_disabled).await;
        match verdict {
            SafetyVerdict::RequiresApproval { probability, reason } => {
                assert_eq!(probability, None);
                assert!(reason.contains("allow_logprobs") || reason.contains("logprobs"));
            }
            other => panic!("expected RequiresApproval, got {other:?}"),
        }

        // 2. Safe probability (0.95 >= 0.85).
        let safe_url = spawn_mock_http_server(
            "200 OK",
            json!({"model": "test-model", "answers": {"safe": {"type": "noul", "noul": 0.95}}}).to_string(),
        );
        let safe_verdict = SafetyScreener::new(safe_url, None)
            .screen_action(&action, &caps_enabled)
            .await;
        assert_eq!(safe_verdict, SafetyVerdict::Safe { probability: 0.95 });

        // 3. Unsafe probability (0.20 < 0.85).
        let unsafe_url = spawn_mock_http_server(
            "200 OK",
            json!({"model": "test-model", "answers": {"safe": {"type": "noul", "noul": 0.20}}}).to_string(),
        );
        let unsafe_verdict = SafetyScreener::new(unsafe_url, None)
            .screen_action(&action, &caps_enabled)
            .await;
        match unsafe_verdict {
            SafetyVerdict::RequiresApproval { probability, .. } => {
                assert_eq!(probability, Some(0.20));
            }
            other => panic!("expected RequiresApproval, got {other:?}"),
        }

        // 4. HTTP 500 error fails closed.
        let err_url = spawn_mock_http_server("500 Internal Server Error", r#"{"error":"boom"}"#.into());
        let err_verdict = SafetyScreener::new(err_url, None)
            .screen_action(&action, &caps_enabled)
            .await;
        match err_verdict {
            SafetyVerdict::RequiresApproval { probability, reason } => {
                assert_eq!(probability, None);
                assert!(reason.contains("500"));
            }
            other => panic!("expected fail-closed RequiresApproval, got {other:?}"),
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn overlong_resolved_path_fails_closed_instead_of_hiding_symlink_escape() {
        use std::os::unix::fs::symlink;

        let root_tmp = TempDir::new().unwrap();
        let outside_tmp = TempDir::new().unwrap();
        let secret = outside_tmp.path().join("secret.txt");
        fs::write(&secret, "top-secret").unwrap();

        // Chain short relative symlinks (each ~700 bytes, well below XFS's 1 KiB symlink
        // target limit) so the resolved path exceeds Linux PATH_MAX (4096) while the
        // unresolved path through the chain remains short and openable by the kernel.
        let repo = fs::canonicalize(root_tmp.path()).unwrap();
        let mut target = PathBuf::new();
        for hop in 0..6 {
            let mut rel_deep = PathBuf::new();
            for _ in 0..7 {
                rel_deep.push("d".repeat(100));
            }
            let base = repo.join(&target);
            fs::create_dir_all(base.join(&rel_deep)).unwrap();
            let link_name = format!("s{hop}");
            symlink(&rel_deep, base.join(&link_name)).unwrap();
            target.push(&link_name);
        }
        let leaf_name = "e".repeat(200);
        symlink(&secret, repo.join(&target).join(&leaf_name)).unwrap();
        target.push(&leaf_name);

        // Confirm the kernel opens the short symlink chain outside the repository.
        assert_eq!(fs::read_to_string(repo.join(&target)).unwrap(), "top-secret");

        // Boundary helpers must fail closed instead of treating ENAMETOOLONG as non-symlink.
        assert!(matches!(
            resolve_target_path(&repo, &target),
            Err(SafetyError::Io { .. })
        ));
        assert!(!is_within_repo(&repo, &target).unwrap_or(false));
        assert!(has_git_component(&repo, &target).unwrap_or(true));
    }

    #[cfg(unix)]
    #[test]
    fn unreadable_directory_fails_closed_instead_of_skipping_symlink_check() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        // Root bypasses mode 000 directory permissions, so skip if effective UID is 0.
        if unsafe { libc::geteuid() } == 0 {
            return;
        }

        let root_tmp = TempDir::new().unwrap();
        let outside_tmp = TempDir::new().unwrap();
        let secret = outside_tmp.path().join("secret.txt");
        fs::write(&secret, "top-secret").unwrap();

        let repo = root_tmp.path().join("repo");
        let locked = repo.join("locked");
        fs::create_dir_all(&locked).unwrap();
        symlink(&secret, locked.join("escape")).unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();

        let res = resolve_target_path(&repo, Path::new("locked/escape"));
        let within = is_within_repo(&repo, Path::new("locked/escape"));

        // Restore permissions before assertions so TempDir cleanup always succeeds.
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o700)).unwrap();

        assert!(matches!(
            res,
            Err(SafetyError::Io { ref source, .. }) if source.kind() == io::ErrorKind::PermissionDenied
        ));
        assert!(within.is_err());
    }

    #[cfg(unix)]
    #[test]
    fn dangling_relative_symlink_chain_and_symlink_loop_behave_linearly() {
        use std::os::unix::fs::symlink;

        let root_tmp = TempDir::new().unwrap();
        let repo = root_tmp.path().join("repo");
        fs::create_dir_all(repo.join("real/dir")).unwrap();

        // Chained symlinks ending at a dangling file inside the repo.
        symlink("real", repo.join("link1")).unwrap();
        symlink("dir", repo.join("real/link2")).unwrap();
        symlink("missing_file.rs", repo.join("real/dir/dangling")).unwrap();

        let (canon_root, resolved) =
            resolve_target_path(&repo, Path::new("link1/link2/dangling")).unwrap();
        assert_eq!(resolved, canon_root.join("real/dir/missing_file.rs"));
        assert!(is_within_repo(&repo, Path::new("link1/link2/dangling")).unwrap());

        // 2-node symlink cycle must fail closed with SymlinkLoop.
        symlink("cycle_b", repo.join("cycle_a")).unwrap();
        symlink("cycle_a", repo.join("cycle_b")).unwrap();
        assert!(matches!(
            resolve_target_path(&repo, Path::new("cycle_a")),
            Err(SafetyError::SymlinkLoop(_))
        ));
    }

    #[test]
    fn git_component_rejects_ntfs_aliases_and_gitdir_roots() {
        let root_tmp = TempDir::new().unwrap();
        let repo = root_tmp.path().join("repo");
        fs::create_dir_all(repo.join("src")).unwrap();
        fs::create_dir_all(repo.join(".git/hooks")).unwrap();
        fs::create_dir_all(repo.join(".git/modules/sub")).unwrap();
        fs::write(repo.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();

        assert!(is_within_repo(&repo, Path::new("src/lib.rs")).unwrap());
        assert!(is_within_repo(&repo, Path::new(".gitignore")).unwrap());
        assert!(is_within_repo(&repo, Path::new(".github/workflows/ci.yml")).unwrap());

        // Direct `.git`, trailing dot/space, ADS, and 8.3 `git~1` aliases must be rejected.
        for bad in [
            ".git/config",
            ".GIT/HEAD",
            ".git./config",
            ".git /config",
            ".git::$INDEX_ALLOCATION/config",
            ".GIT:stream",
            "GIT~1/hooks/pre-commit",
            "git~1./config",
            "git~1:stream/HEAD",
        ] {
            assert!(
                !is_within_repo(&repo, Path::new(bad)).unwrap(),
                "expected {bad} to be rejected"
            );
            assert!(
                has_git_component(&repo, Path::new(bad)).unwrap(),
                "expected {bad} to report git component"
            );
        }

        // A gitdir passed directly as repo_root must remain rejected.
        let gitdir = repo.join(".git");
        assert!(!is_within_repo(&gitdir, Path::new("hooks/pre-commit")).unwrap());
        assert!(has_git_component(&gitdir, Path::new("hooks/pre-commit")).unwrap());
        let sub_gitdir = repo.join(".git/modules/sub");
        assert!(!is_within_repo(&sub_gitdir, Path::new("config")).unwrap());
        assert!(has_git_component(&sub_gitdir, Path::new("config")).unwrap());
    }

    #[tokio::test]
    async fn systemone_screener_fails_closed_on_invalid_thresholds_and_oversized_body() {
        let action = SafetyAction::ShellCommand {
            command: "rm -rf /".into(),
            cwd: ".".into(),
            repo_root: "/repo".into(),
        };
        let caps_enabled = CapabilitiesResponse {
            model_id: "test-model".into(),
            allow_logprobs: true,
            ..Default::default()
        };

        // Invalid thresholds must fail closed immediately without contacting the server.
        for bad_threshold in [0.0, -0.5, f64::NAN, f64::NEG_INFINITY, f64::INFINITY, 1.5] {
            let verdict = SafetyScreener::new("http://127.0.0.1:1".into(), None)
                .with_threshold(bad_threshold)
                .screen_action(&action, &caps_enabled)
                .await;
            match verdict {
                SafetyVerdict::RequiresApproval { probability, reason } => {
                    assert_eq!(probability, None);
                    assert!(
                        reason.contains("invalid SystemOne automatic approval threshold"),
                        "unexpected reason for threshold {bad_threshold}: {reason}"
                    );
                }
                other => panic!("threshold {bad_threshold} failed open: {other:?}"),
            }
        }

        // Control: a trailing-padded JSON body below MAX_SYSTEMONE_RESPONSE_BYTES is accepted.
        let ok_padding = " ".repeat((MAX_SYSTEMONE_RESPONSE_BYTES as usize) - 4096);
        let ok_body = format!("{{\"answers\":{{\"safe\":{{\"noul\":0.99}}}}}}{ok_padding}");
        let ok_url = spawn_mock_http_server("200 OK", ok_body);
        let ok_verdict = SafetyScreener::new(ok_url, None)
            .screen_action(&action, &caps_enabled)
            .await;
        assert_eq!(ok_verdict, SafetyVerdict::Safe { probability: 0.99 });

        // Oversized HTTP 200 body exceeding MAX_SYSTEMONE_RESPONSE_BYTES must fail closed
        // even though the leading JSON prefix is valid and would parse if silently truncated.
        let huge_padding = " ".repeat((MAX_SYSTEMONE_RESPONSE_BYTES as usize) + 1024);
        let huge_body = format!("{{\"answers\":{{\"safe\":{{\"noul\":0.99}}}}}}{huge_padding}");
        let huge_url = spawn_mock_http_server("200 OK", huge_body);
        let verdict = SafetyScreener::new(huge_url, None)
            .screen_action(&action, &caps_enabled)
            .await;
        match verdict {
            SafetyVerdict::RequiresApproval { probability, reason } => {
                assert_eq!(probability, None);
                assert!(
                    reason.contains("failed closed"),
                    "expected fail-closed reason for oversized body, got: {reason}"
                );
            }
            other => panic!("oversized response failed open: {other:?}"),
        }
    }
}
