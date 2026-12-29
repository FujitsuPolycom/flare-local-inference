/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Worker workspace tools (`read`, `edit`, `write`, `shell`), PTY-to-`Append` background output
//! streaming, and disk-backed verbatim code pin hydration.

use std::{
    collections::{HashMap, VecDeque},
    ffi::OsString,
    fs::{self, File},
    future::Future,
    io::{Read, Write},
    path::{Component, Path, PathBuf},
    pin::Pin,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc as std_mpsc,
    },
    time::{Duration, Instant, SystemTime},
};

use portable_pty::{CommandBuilder, PtySize, native_pty_system};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, watch};

use crate::{
    proto::AppendChunk,
    safety::{
        SafetyAction, contains_git_component, has_git_component, is_git_segment, is_within_repo,
        resolve_target_path,
    },
    workspace::MergeConflict,
};

/// Default maximum lines returned by one `read` call.
pub const DEFAULT_READ_MAX_LINES: usize = 2_000;
/// Maximum formatted text bytes returned by one `read` call (`64 KiB`).
pub const DEFAULT_READ_MAX_BYTES: usize = 64 * 1024;
/// Default maximum raw image file size (`16 MiB`, safely under the `32 MiB` gRPC frame ceiling
/// after base64 expansion).
pub const DEFAULT_MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
/// Hard client cap on raw image bytes before base64 encoding (`22 MiB` raw ≈ `29.3 MiB` base64).
pub const MAX_CLIENT_IMAGE_BYTES: usize = 22 * 1024 * 1024;
/// Default `shell` timeout in seconds.
pub const DEFAULT_SHELL_TIMEOUT_SECS: u64 = 120;
/// Maximum permitted `shell` timeout in seconds.
pub const MAX_SHELL_TIMEOUT_SECS: u64 = 600;
/// Live head streaming budget before spilling full `shell` output to a session log (`24 KiB`).
pub const SHELL_LIVE_HEAD_BUDGET: usize = 24 * 1024;
/// Tail bytes included in the tool result after a `shell` spill (`8 KiB`).
pub const SHELL_SPILL_TAIL_BYTES: usize = 8 * 1024;
/// Flush threshold for incremental `Append` chunks during `shell` execution (`4 KiB`).
pub const SHELL_FLUSH_CHUNK_BYTES: usize = 4 * 1024;
/// Flush interval for incremental `Append` chunks during `shell` execution.
pub const SHELL_FLUSH_INTERVAL: Duration = Duration::from_millis(250);

/// Default maximum match lines returned by one `grep` call.
pub const DEFAULT_GREP_MAX_MATCHES: usize = 50;
/// Largest `max_matches` a `grep` call may request.
pub const MAX_GREP_MAX_MATCHES: usize = 500;
/// Maximum formatted bytes one `grep` call returns (`32 KiB`).
pub const GREP_MAX_OUTPUT_BYTES: usize = 32 * 1024;
/// Maximum characters of a matched line `grep` returns before clipping it.
pub const GREP_MAX_LINE_CHARS: usize = 500;

/// Context lines added above and below each conflict-marker span during auto-pinning.
pub const CONFLICT_PIN_CONTEXT_LINES: usize = 5;

const BINARY_PROBE_BYTES: usize = 8 * 1024;

static ATOMIC_SEQ: AtomicU64 = AtomicU64::new(0);

/// Authorization hook invoked before executing shell commands or out-of-repo file operations.
pub trait ActionAuthorizer: Send + Sync {
    fn authorize<'a>(
        &'a self,
        action: SafetyAction,
    ) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'a>>;
}

/// Authorizer that permits all actions without prompting (used for `--allow-unsafe` and unit tests).
pub struct AllowAllAuthorizer;

impl ActionAuthorizer for AllowAllAuthorizer {
    fn authorize<'a>(
        &'a self,
        _action: SafetyAction,
    ) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'a>> {
        Box::pin(async { Ok(()) })
    }
}

/// Authorizer that denies all screened actions (used for safety tests).
pub struct DenyAllAuthorizer;

impl ActionAuthorizer for DenyAllAuthorizer {
    fn authorize<'a>(
        &'a self,
        action: SafetyAction,
    ) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'a>> {
        Box::pin(async move { Err(format!("action denied: {action:?}")) })
    }
}

/// Execution disposition for a `shell` tool call, distinguishing a process that actually ran from
/// pre-launch rejections (denied authorization or invalid/missing working directory or arguments).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShellExecutionDisposition {
    /// The shell process launched and produced an exit status or termination outcome.
    Executed,
    /// Authorization denied the shell request before process launch.
    Denied,
    /// The shell request was rejected before process launch (for example invalid arguments, a
    /// missing working directory, or a spawn failure).
    Skipped,
}

/// Structured output returned by executing one worker tool call.
#[derive(Clone, Debug)]
pub struct ToolOutcome {
    pub content: String,
    pub image_urls: Vec<String>,
    pub is_error: bool,
    pub summary: String,
    pub diff: Option<String>,
    pub spill_log_path: Option<String>,
    pub elapsed_ms: u64,
    pub inspected_paths: Vec<String>,
    pub shell_disposition: Option<ShellExecutionDisposition>,
}

/// Reference to a repository line range returned by a worker for disk-backed hydration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodePin {
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub note: String,
}

/// Reference to an in-repo image file returned by a worker for disk-backed hydration back into
/// the main thread's tool result.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImagePin {
    pub path: String,
    pub note: String,
}

/// Disk-verified image pin carrying the validated MIME type, optional pixel dimensions, byte size,
/// and base64 `data:` URL hydrated verbatim from disk.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HydratedImagePin {
    pub path: String,
    pub note: String,
    pub mime_type: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub byte_len: usize,
    pub data_url: String,
}

/// Result of validating and hydrating a worker's `image_pins` against live in-repo image files.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HydratedImagePinsResult {
    pub pins: Vec<HydratedImagePin>,
    pub dropped: usize,
}

/// Computes the effective raw image byte cap from a server-advertised `max_image_bytes` value.
pub fn effective_max_image_bytes(server_max_bytes: u64) -> usize {
    if server_max_bytes == 0 {
        DEFAULT_MAX_IMAGE_BYTES
    } else {
        usize::try_from(server_max_bytes)
            .unwrap_or(MAX_CLIENT_IMAGE_BYTES)
            .min(MAX_CLIENT_IMAGE_BYTES)
    }
}

/// Validates every requested [`ImagePin`] against live in-repo image files (excluding `.git/` and
/// out-of-repo paths), sniffs PNG/JPEG/WebP/GIF headers, enforces `max_image_bytes`, and hydrates
/// base64 `data:` URLs verbatim from disk.
pub fn hydrate_image_pins(
    repo_root: &Path,
    requested: &[ImagePin],
    max_image_bytes: usize,
) -> HydratedImagePinsResult {
    hydrate_image_pins_in_workspace(repo_root, None, requested, max_image_bytes)
}

/// Hydrates requested [`ImagePin`] references against an optional worker overlay `upper_dir` first
/// (so screenshots written to gitignored paths such as `tests/shots/*.png` inside the transaction
/// expand cleanly to the main thread without committing them to git), falling back to `repo_root`.
pub fn hydrate_image_pins_in_workspace(
    repo_root: &Path,
    upper_dir: Option<&Path>,
    requested: &[ImagePin],
    max_image_bytes: usize,
) -> HydratedImagePinsResult {
    let canonical_root = fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    let canonical_upper =
        upper_dir.map(|dir| fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf()));
    let mut out = HydratedImagePinsResult::default();
    let mut seen_paths = std::collections::HashSet::new();

    for pin in requested {
        let raw_path = pin.path.trim();
        if raw_path.is_empty() {
            out.dropped += 1;
            continue;
        }
        let target = Path::new(raw_path);
        if has_git_component(&canonical_root, target).unwrap_or(true)
            || !is_within_repo(&canonical_root, target).unwrap_or(false)
        {
            out.dropped += 1;
            continue;
        }
        let Ok((_, resolved)) = resolve_target_path(&canonical_root, target) else {
            out.dropped += 1;
            continue;
        };
        let display = format_display_path(&canonical_root, &resolved);
        if !seen_paths.insert(display.clone()) {
            continue;
        }
        let load_path = if let (Some(upper), Ok(rel)) =
            (canonical_upper.as_deref(), resolved.strip_prefix(&canonical_root))
        {
            match resolve_overlay_read_path(&canonical_root, upper, rel) {
                Ok(mapped) if mapped.is_file() => mapped,
                _ => {
                    out.dropped += 1;
                    continue;
                }
            }
        } else {
            resolved
        };
        match load_hydrated_image(&display, &load_path, pin.note.trim(), max_image_bytes) {
            Ok(hydrated) => out.pins.push(hydrated),
            Err(_) => out.dropped += 1,
        }
    }

    out
}

/// Disk-verified code pin carrying exact verbatim numbered `L<n>:` lines from `repo_root`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HydratedPin {
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub note: String,
    pub snippet: String,
}

/// Result of validating and hydrating a worker's `pins` against live UTF-8 in-repo files.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HydratedPinsResult {
    pub pins: Vec<HydratedPin>,
    pub dropped: usize,
}

/// Validates every requested [`CodePin`] against live UTF-8 in-repo files (excluding `.git/` and
/// out-of-repo paths) and hydrates exact numbered `L<n>:` lines from disk verbatim, with no
/// count, line, or byte budget: a pin's requested `end_line` is clamped only to the file's own
/// line count.
pub fn hydrate_pins(repo_root: &Path, requested: &[CodePin]) -> HydratedPinsResult {
    let canonical_root = fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    let mut out = HydratedPinsResult::default();

    for pin in requested {
        let raw_path = pin.path.trim();
        if raw_path.is_empty() {
            out.dropped += 1;
            continue;
        }
        let target = Path::new(raw_path);
        if has_git_component(&canonical_root, target).unwrap_or(true)
            || !is_within_repo(&canonical_root, target).unwrap_or(false)
        {
            out.dropped += 1;
            continue;
        }
        let Ok((_, resolved)) = resolve_target_path(&canonical_root, target) else {
            out.dropped += 1;
            continue;
        };
        let Ok(bytes) = fs::read(&resolved) else {
            out.dropped += 1;
            continue;
        };
        let probe = bytes.len().min(BINARY_PROBE_BYTES);
        if bytes[..probe].contains(&0) {
            out.dropped += 1;
            continue;
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            out.dropped += 1;
            continue;
        };
        let lines: Vec<&str> = text.lines().collect();
        if lines.is_empty() {
            out.dropped += 1;
            continue;
        }

        let start = pin.start_line.max(1);
        if start > lines.len() {
            out.dropped += 1;
            continue;
        }
        let end = pin.end_line.max(start).min(lines.len());

        let mut snippet = String::new();
        let mut actual_end = start.saturating_sub(1);
        for (offset, line) in lines[start - 1..end].iter().enumerate() {
            let line_no = start + offset;
            snippet.push_str(&format!("L{line_no}: {line}\n"));
            actual_end = line_no;
        }

        let display = format_display_path(&canonical_root, &resolved);
        out.pins.push(HydratedPin {
            path: display,
            start_line: start,
            end_line: actual_end,
            note: pin.note.trim().to_owned(),
            snippet,
        });
    }

    out
}

/// Auto-hydrates verbatim disk pins spanning `±CONFLICT_PIN_CONTEXT_LINES` around every conflict
/// marker block reported in `conflicts`.
pub fn hydrate_conflict_pins(repo_root: &Path, conflicts: &[MergeConflict]) -> Vec<HydratedPin> {
    let mut requested = Vec::new();
    for conflict in conflicts {
        if conflict.conflict_spans.is_empty() {
            continue;
        }
        // Merge overlapping/adjacent expanded spans within the same file.
        let mut expanded: Vec<(usize, usize)> = conflict
            .conflict_spans
            .iter()
            .map(|span| {
                (
                    span.start_line.saturating_sub(CONFLICT_PIN_CONTEXT_LINES).max(1),
                    span.end_line.saturating_add(CONFLICT_PIN_CONTEXT_LINES),
                )
            })
            .collect();
        expanded.sort_by_key(|&(s, e)| (s, e));
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (s, e) in expanded {
            if let Some((_, prev_e)) = merged.last_mut()
                && s <= prev_e.saturating_add(1)
            {
                *prev_e = (*prev_e).max(e);
            } else {
                merged.push((s, e));
            }
        }
        for (s, e) in merged {
            requested.push(CodePin {
                path: conflict.rel_path.clone(),
                start_line: s,
                end_line: e,
                note: format!("merge conflict: {}", conflict.reason),
            });
        }
    }
    hydrate_pins(repo_root, &requested).pins
}

#[derive(Clone, Debug)]
struct CachedFile {
    modified: Option<SystemTime>,
    len: u64,
    bytes: Vec<u8>,
}

/// Formats a byte count using binary units (`B`, `KiB`, `MiB`, `GiB`).
pub fn format_binary_size(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    if bytes < 1024 {
        format!("{bytes} B")
    } else if (bytes as f64) < MIB {
        format!("{:.1} KiB", bytes as f64 / KIB)
    } else if (bytes as f64) < GIB {
        format!("{:.1} MiB", bytes as f64 / MIB)
    } else {
        format!("{:.2} GiB", bytes as f64 / GIB)
    }
}

/// Optional rootless Linux `overlayfs` redirection for an isolated worker workspace.
#[derive(Clone, Debug)]
pub struct OverlayMountSpec {
    pub lower_dir: PathBuf,
    pub upper_dir: PathBuf,
    pub work_dir: PathBuf,
    pub merged_dir: PathBuf,
    /// When true (`scout` forks), bind-mount `lower_dir` read-only inside the private mount
    /// namespace so shell commands cannot mutate source files while keeping `target/` writable
    /// inside an isolated per-worker overlay for test/check builds.
    pub read_only: bool,
}

/// Stateful workspace tool executor maintaining spill log paths and an in-memory file cache.
pub struct ToolExecutor {
    repo_root: PathBuf,
    session_log_dir: PathBuf,
    spill_log_paths: Vec<String>,
    file_cache: HashMap<PathBuf, CachedFile>,
    overlay: Option<OverlayMountSpec>,
    max_image_bytes: usize,
}

#[derive(Deserialize)]
struct ReadArgs {
    path: String,
    #[serde(default)]
    start_line: Option<i64>,
    #[serde(default)]
    end_line: Option<i64>,
}

#[derive(Deserialize)]
struct GrepArgs {
    pattern: String,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    glob: Option<Vec<String>>,
    #[serde(default)]
    max_matches: Option<i64>,
    #[serde(default)]
    offset: Option<i64>,
}

#[derive(Deserialize)]
struct ViewImageArgs {
    path: String,
}

#[derive(Deserialize)]
struct EditArgs {
    path: String,
    target: String,
    replacement: String,
}

#[derive(Deserialize)]
struct WriteArgs {
    path: String,
    content: String,
}

#[derive(Deserialize)]
struct ShellArgs {
    command: String,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    timeout_seconds: Option<i64>,
}

/// Monotonic tool-interrupt signal emitted on a steer-pending `Esc` press.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ToolInterruptSignal {
    /// Monotonic generation incremented on each `Esc` tool-interrupt request.
    pub seq: u64,
    /// Latest steer ID pending when the interrupt was requested (`0` when no steer was recorded).
    /// Workers whose steer cursor has already reached `target_steer_id` ignore the interrupt.
    pub target_steer_id: u64,
}

/// Per-worker hook watching [`ToolInterruptSignal`] against the worker's round baseline and
/// consumed steer cursor.
pub struct ToolInterruptHook {
    pub rx: watch::Receiver<ToolInterruptSignal>,
    pub baseline_seq: u64,
    pub worker_steer_cursor: u64,
}

impl ToolInterruptHook {
    fn is_triggered(&self) -> bool {
        let sig = *self.rx.borrow();
        sig.seq > self.baseline_seq
            && (sig.target_steer_id == 0 || self.worker_steer_cursor < sig.target_steer_id)
    }
}

/// Optional live streaming sinks attached to a `shell` invocation.
#[derive(Default)]
pub struct ShellStreamHooks {
    pub append_tx: Option<mpsc::Sender<AppendChunk>>,
    pub display_tx: Option<mpsc::UnboundedSender<String>>,
    pub cancel: Option<watch::Receiver<bool>>,
    /// Signal hook for interrupting a running shell command on a steer-pending `Esc` press
    /// without terminating the enclosing worker or interrupting siblings that already consumed
    /// the steer.
    pub tool_interrupt: Option<ToolInterruptHook>,
    /// Generation counter + baseline for terminating the enclosing worker on a
    /// second `Esc` press without aborting the entire trunk turn.
    pub worker_terminate: Option<(watch::Receiver<u64>, u64)>,
}

impl ToolExecutor {
    pub fn new(repo_root: PathBuf, session_log_dir: PathBuf) -> Self {
        let canonical = fs::canonicalize(&repo_root).unwrap_or(repo_root);
        Self {
            repo_root: canonical,
            session_log_dir,
            spill_log_paths: Vec::new(),
            file_cache: HashMap::new(),
            overlay: None,
            max_image_bytes: DEFAULT_MAX_IMAGE_BYTES,
        }
    }

    /// Creates a tool executor backed by a rootless Linux `overlayfs` mount spec so all
    /// in-repository mutations land strictly in `overlay.upper_dir` and `shell` runs inside the
    /// merged view without touching `repo_root`.
    pub fn new_overlay(
        repo_root: PathBuf,
        overlay: OverlayMountSpec,
        session_log_dir: PathBuf,
    ) -> Self {
        let canonical = fs::canonicalize(&repo_root).unwrap_or(repo_root);
        Self {
            repo_root: canonical,
            session_log_dir,
            spill_log_paths: Vec::new(),
            file_cache: HashMap::new(),
            overlay: Some(overlay),
            max_image_bytes: DEFAULT_MAX_IMAGE_BYTES,
        }
    }

    /// Configures the maximum raw image size accepted by `view_image`.
    pub fn with_max_image_bytes(mut self, max_image_bytes: usize) -> Self {
        self.max_image_bytes = max_image_bytes.clamp(1, MAX_CLIENT_IMAGE_BYTES);
        self
    }

    fn map_read_path(&self, resolved: &Path) -> Result<PathBuf, std::io::Error> {
        let Some(ov) = &self.overlay else {
            return Ok(resolved.to_path_buf());
        };
        let Ok(rel) = resolved.strip_prefix(&self.repo_root) else {
            return Ok(resolved.to_path_buf());
        };
        resolve_overlay_read_path(&self.repo_root, &ov.upper_dir, rel)
    }

    fn map_write_path(&self, resolved: &Path) -> Result<PathBuf, std::io::Error> {
        let Some(ov) = &self.overlay else {
            return Ok(resolved.to_path_buf());
        };
        let Ok(rel) = resolved.strip_prefix(&self.repo_root) else {
            return Ok(resolved.to_path_buf());
        };
        resolve_overlay_write_path(&ov.upper_dir, rel)
    }

    pub fn repo_root(&self) -> &Path {
        &self.repo_root
    }

    pub fn session_log_dir(&self) -> &Path {
        &self.session_log_dir
    }

    pub fn spill_log_paths(&self) -> &[String] {
        &self.spill_log_paths
    }

    pub fn register_spill_log(&mut self, path: String) {
        if !self.spill_log_paths.contains(&path) {
            self.spill_log_paths.push(path);
        }
    }

    /// Clears cached file bytes (called after external disk rollbacks such as `/rewind`).
    pub fn clear_caches(&mut self) {
        self.file_cache.clear();
    }

    /// Dispatches only read-only worker tools (`read`, `grep`, `view_image`, and `shell`) for
    /// `scout` workers.
    pub async fn execute_readonly_json(
        &mut self,
        call_id: &str,
        name: &str,
        arguments_json: &str,
        authorizer: &dyn ActionAuthorizer,
        shell_hooks: ShellStreamHooks,
    ) -> ToolOutcome {
        match name {
            "read" | "grep" | "view_image" | "shell" => {
                self.execute_json(call_id, name, arguments_json, authorizer, shell_hooks)
                    .await
            }
            other => err_outcome(
                other,
                format!(
                    "tool {other:?} is not permitted in scout workers (allowed: read, grep, view_image, shell)"
                ),
            ),
        }
    }

    fn refresh_file_cache(&mut self, abs_path: &Path, bytes: &[u8]) {
        if let Ok(meta) = fs::metadata(abs_path) {
            self.file_cache.insert(
                abs_path.to_path_buf(),
                CachedFile {
                    modified: meta.modified().ok(),
                    len: meta.len(),
                    bytes: bytes.to_vec(),
                },
            );
        } else {
            self.file_cache.remove(abs_path);
        }
    }

    /// Dispatches a JSON worker tool call by name (`read`, `grep`, `view_image`, `edit`, `write`,
    /// `shell`).
    pub async fn execute_json(
        &mut self,
        call_id: &str,
        name: &str,
        arguments_json: &str,
        authorizer: &dyn ActionAuthorizer,
        shell_hooks: ShellStreamHooks,
    ) -> ToolOutcome {
        let started = Instant::now();
        let mut outcome = match name {
            "read" => match serde_json::from_str::<ReadArgs>(arguments_json) {
                Ok(args) => self.read(&args.path, args.start_line, args.end_line, authorizer).await,
                Err(err) => err_outcome("read", format!("invalid read arguments: {err}")),
            },
            "grep" => match serde_json::from_str::<GrepArgs>(arguments_json) {
                Ok(args) => {
                    self.grep_with_cancel(
                        &args.pattern,
                        args.path.as_deref(),
                        args.glob.as_deref(),
                        args.max_matches,
                        args.offset,
                        shell_hooks.cancel.clone(),
                        shell_hooks.worker_terminate.clone(),
                    )
                    .await
                }
                Err(err) => err_outcome("grep", format!("invalid grep arguments: {err}")),
            },
            "view_image" => match serde_json::from_str::<ViewImageArgs>(arguments_json) {
                Ok(args) => self.view_image(&args.path, authorizer).await,
                Err(err) => err_outcome("view_image", format!("invalid view_image arguments: {err}")),
            },
            "edit" => match serde_json::from_str::<EditArgs>(arguments_json) {
                Ok(args) => {
                    self.edit(&args.path, &args.target, &args.replacement, authorizer)
                        .await
                }
                Err(err) => err_outcome("edit", format!("invalid edit arguments: {err}")),
            },
            "write" => match serde_json::from_str::<WriteArgs>(arguments_json) {
                Ok(args) => self.write(&args.path, &args.content, authorizer).await,
                Err(err) => err_outcome("write", format!("invalid write arguments: {err}")),
            },
            "shell" => match serde_json::from_str::<ShellArgs>(arguments_json) {
                Ok(args) => {
                    self.shell(
                        call_id,
                        &args.command,
                        args.cwd.as_deref(),
                        args.timeout_seconds,
                        authorizer,
                        shell_hooks,
                    )
                    .await
                }
                Err(err) => shell_err_outcome(
                    "shell",
                    format!("invalid shell arguments: {err}"),
                    ShellExecutionDisposition::Skipped,
                ),
            },
            other => err_outcome(other, format!("unknown worker tool {other:?}")),
        };
        outcome.elapsed_ms = started.elapsed().as_millis() as u64;
        outcome
    }

    fn is_registered_spill_log(&self, resolved: &Path) -> bool {
        self.spill_log_paths.iter().any(|logged| {
            let logged_path = Path::new(logged);
            logged_path == resolved
                || fs::canonicalize(logged_path)
                    .ok()
                    .is_some_and(|canon| canon == resolved)
        })
    }

    fn read_cached_bytes(&mut self, path: &Path) -> Result<Vec<u8>, std::io::Error> {
        let meta = fs::metadata(path)?;
        let modified = meta.modified().ok();
        let len = meta.len();
        if let Some(cached) = self.file_cache.get(path)
            && cached.len == len
            && cached.modified == modified
        {
            return Ok(cached.bytes.clone());
        }
        let bytes = fs::read(path)?;
        self.file_cache.insert(
            path.to_path_buf(),
            CachedFile {
                modified,
                len,
                bytes: bytes.clone(),
            },
        );
        Ok(bytes)
    }

    /// Reads numbered lines from a UTF-8 text file, enforcing 2,000-line and `64 KiB` caps.
    pub async fn read(
        &mut self,
        path: &str,
        start_line: Option<i64>,
        end_line: Option<i64>,
        authorizer: &dyn ActionAuthorizer,
    ) -> ToolOutcome {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return err_outcome("Read", "path must not be empty");
        }
        let target = Path::new(trimmed);
        let (_, resolved) = match resolve_target_path(&self.repo_root, target) {
            Ok(pair) => pair,
            Err(err) => return err_outcome(&format!("Read {trimmed}"), err.to_string()),
        };
        let within = is_within_repo(&self.repo_root, target).unwrap_or(false);
        if !within && !self.is_registered_spill_log(&resolved) {
            let action = SafetyAction::ExternalFileOp {
                op: "read".into(),
                path: resolved.to_string_lossy().into_owned(),
                repo_root: self.repo_root.to_string_lossy().into_owned(),
            };
            if let Err(reason) = authorizer.authorize(action).await {
                return err_outcome(&format!("Read {trimmed} (denied)"), reason);
            }
        }

        let start = match start_line {
            Some(v) if v < 1 => {
                return err_outcome(
                    &format!("Read {trimmed}"),
                    format!("start_line must be >= 1, got {v}"),
                );
            }
            Some(v) => v as usize,
            None => 1,
        };
        let requested_end = match end_line {
            Some(v) if v < 1 => {
                return err_outcome(
                    &format!("Read {trimmed}"),
                    format!("end_line must be >= 1, got {v}"),
                );
            }
            Some(v) if (v as usize) < start => {
                return err_outcome(
                    &format!("Read {trimmed}"),
                    format!("end_line ({v}) must be >= start_line ({start})"),
                );
            }
            Some(v) => v as usize,
            None => start.saturating_add(DEFAULT_READ_MAX_LINES - 1),
        };

        let read_path = match self.map_read_path(&resolved) {
            Ok(p) => p,
            Err(err) => {
                return err_outcome(
                    &format!("Read {trimmed}"),
                    format!("failed to read {trimmed}: {err}"),
                );
            }
        };
        let bytes = match self.read_cached_bytes(&read_path) {
            Ok(bytes) => bytes,
            Err(err) => {
                return err_outcome(
                    &format!("Read {trimmed}"),
                    format!("failed to read {trimmed}: {err}"),
                );
            }
        };

        let probe_len = bytes.len().min(BINARY_PROBE_BYTES);
        if bytes[..probe_len].contains(&0) {
            let size = format_binary_size(bytes.len() as u64);
            return err_outcome(
                &format!("Read {trimmed} (binary, {size})"),
                format!("binary file '{trimmed}' ({size}) cannot be read as text"),
            );
        }

        if bytes.is_empty() {
            let display = format_display_path(&self.repo_root, &resolved);
            return ToolOutcome {
                content: format!("[{trimmed}: empty file (0 B)]"),
                image_urls: Vec::new(),
                is_error: false,
                summary: format!("{trimmed} (empty)"),
                diff: None,
                spill_log_path: None,
                elapsed_ms: 0,
                inspected_paths: vec![display],
                shell_disposition: None,
            };
        }

        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = text.lines().collect();
        let total_lines = lines.len();
        if start > total_lines {
            return err_outcome(
                &format!("Read {trimmed}"),
                format!("start_line {start} exceeds file length ({total_lines} lines)"),
            );
        }

        let capped_end = requested_end
            .min(start.saturating_add(DEFAULT_READ_MAX_LINES - 1))
            .min(total_lines);

        let mut body = String::new();
        let mut actual_end = start - 1;
        for (idx, line) in lines[start - 1..capped_end].iter().enumerate() {
            let line_no = start + idx;
            let formatted = format!("L{line_no}: {line}\n");
            if !body.is_empty() && body.len() + formatted.len() > DEFAULT_READ_MAX_BYTES {
                break;
            }
            if body.is_empty() && formatted.len() > DEFAULT_READ_MAX_BYTES {
                let cut =
                    floor_char_boundary(&formatted, DEFAULT_READ_MAX_BYTES.saturating_sub(32));
                body.push_str(&formatted[..cut]);
                body.push_str("... [line truncated]\n");
                actual_end = line_no;
                break;
            }
            body.push_str(&formatted);
            actual_end = line_no;
        }

        let truncated = start > 1 || actual_end < total_lines;
        let line_count = actual_end.saturating_sub(start) + 1;
        let content = if truncated {
            format!("[{trimmed}: lines {start}-{actual_end} of {total_lines}]\n{body}")
        } else {
            body
        };

        let display = format_display_path(&self.repo_root, &resolved);
        ToolOutcome {
            content,
            image_urls: Vec::new(),
            is_error: false,
            summary: format!("{trimmed}:{start}-{actual_end} ({line_count} lines)"),
            diff: None,
            spill_log_path: None,
            elapsed_ms: 0,
            inspected_paths: vec![display],
            shell_disposition: None,
        }
    }

    /// Searches repository file contents for lines matching `pattern` and returns
    /// `path:line:text` matches in path order, capped at `max_matches` lines and
    /// [`GREP_MAX_OUTPUT_BYTES`] of formatted output.
    ///
    /// The search never leaves the workspace, so it runs no safety screen: an out-of-workspace
    /// `path` is rejected. Files are the ones `read` would see, so the walk honors ignore files,
    /// skips hidden and binary files, and reflects the worker's overlay (deleted files are
    /// skipped, files created in the overlay are searched).
    pub async fn grep(
        &mut self,
        pattern: &str,
        path: Option<&str>,
        globs: Option<&[String]>,
        max_matches: Option<i64>,
        offset: Option<i64>,
    ) -> ToolOutcome {
        self.grep_with_cancel(pattern, path, globs, max_matches, offset, None, None)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn grep_with_cancel(
        &mut self,
        pattern: &str,
        path: Option<&str>,
        globs: Option<&[String]>,
        max_matches: Option<i64>,
        offset: Option<i64>,
        cancel_rx: Option<tokio::sync::watch::Receiver<bool>>,
        worker_terminate: Option<(tokio::sync::watch::Receiver<u64>, u64)>,
    ) -> ToolOutcome {
        let label = format!("Grep {}", clip_chars(pattern, 40));
        let repo_root = self.repo_root.clone();
        let overlay = self.overlay.clone();
        let pattern = pattern.to_owned();
        let path = path.map(str::to_owned);
        let globs = globs.map(<[String]>::to_vec);
        let cancel = GrepCancel {
            cancel_rx,
            worker_terminate,
        };
        let blocking = tokio::task::spawn_blocking(move || {
            run_grep_with_cancel(
                &repo_root,
                overlay.as_ref(),
                &pattern,
                path.as_deref(),
                globs.as_deref(),
                max_matches,
                offset,
                &cancel,
            )
        });
        match blocking.await {
            Ok(Ok((content, summary))) => ToolOutcome {
                content,
                image_urls: Vec::new(),
                is_error: false,
                summary,
                diff: None,
                spill_log_path: None,
                elapsed_ms: 0,
                inspected_paths: Vec::new(),
                shell_disposition: None,
            },
            Ok(Err(err)) => err_outcome(&label, err),
            Err(join) => err_outcome(&label, format!("grep search task failed: {join}")),
        }
    }

    /// Loads a local PNG, JPEG, WebP, or GIF image (overlay-aware inside `modify` workers)
    /// and returns it as a multimodal `data:` URL alongside format, dimension, and size metadata.
    pub async fn view_image(
        &mut self,
        path: &str,
        authorizer: &dyn ActionAuthorizer,
    ) -> ToolOutcome {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return err_outcome("View", "path must not be empty");
        }
        let target = Path::new(trimmed);
        match has_git_component(&self.repo_root, target) {
            Ok(true) => {
                return err_outcome(
                    &format!("View {trimmed} (rejected)"),
                    "refusing to read image files inside .git/ internals",
                );
            }
            Ok(false) => {}
            Err(err) => return err_outcome(&format!("View {trimmed} (rejected)"), err.to_string()),
        }
        let (_, resolved) = match resolve_target_path(&self.repo_root, target) {
            Ok(pair) => pair,
            Err(err) => return err_outcome(&format!("View {trimmed}"), err.to_string()),
        };
        let within = is_within_repo(&self.repo_root, target).unwrap_or(false);
        if !within {
            let action = SafetyAction::ExternalFileOp {
                op: "view_image".into(),
                path: resolved.to_string_lossy().into_owned(),
                repo_root: self.repo_root.to_string_lossy().into_owned(),
            };
            if let Err(reason) = authorizer.authorize(action).await {
                return err_outcome(&format!("View {trimmed} (denied)"), reason);
            }
        }

        let read_path = match self.map_read_path(&resolved) {
            Ok(p) => p,
            Err(err) => return err_outcome(&format!("View {trimmed}"), err.to_string()),
        };
        let display = format_display_path(&self.repo_root, &resolved);
        match load_hydrated_image(&display, &read_path, "", self.max_image_bytes) {
            Ok(img) => {
                let dims = match (img.width, img.height) {
                    (Some(w), Some(h)) => format!("{w}x{h}, "),
                    _ => String::new(),
                };
                let size = format_binary_size(img.byte_len as u64);
                ToolOutcome {
                    content: format!(
                        "[image {display}: {}, {dims}{size}]",
                        img.mime_type
                    ),
                    image_urls: vec![img.data_url],
                    is_error: false,
                    summary: format!("{trimmed} ({dims}{size})"),
                    diff: None,
                    spill_log_path: None,
                    elapsed_ms: 0,
                    inspected_paths: vec![display],
                    shell_disposition: None,
                }
            }
            Err(err) => err_outcome(&format!("View {trimmed}"), err),
        }
    }

    /// Replaces one exact occurrence of `target` with `replacement`, writes atomically, and
    /// returns a compact unified diff and updated line span.
    pub async fn edit(
        &mut self,
        path: &str,
        target: &str,
        replacement: &str,
        authorizer: &dyn ActionAuthorizer,
    ) -> ToolOutcome {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return err_outcome("Edit", "path must not be empty");
        }
        if target.is_empty() {
            return err_outcome(&format!("Edit {trimmed}"), "target text must not be empty");
        }
        let target_path = Path::new(trimmed);
        match has_git_component(&self.repo_root, target_path) {
            Ok(true) => {
                return err_outcome(
                    &format!("Edit {trimmed} (rejected)"),
                    "refusing to edit files inside .git/ internals",
                );
            }
            Ok(false) => {}
            Err(err) => return err_outcome(&format!("Edit {trimmed} (rejected)"), err.to_string()),
        }
        let (_, resolved) = match resolve_target_path(&self.repo_root, target_path) {
            Ok(pair) => pair,
            Err(err) => return err_outcome(&format!("Edit {trimmed}"), err.to_string()),
        };
        if !is_within_repo(&self.repo_root, target_path).unwrap_or(false) {
            let action = SafetyAction::ExternalFileOp {
                op: "edit".into(),
                path: resolved.to_string_lossy().into_owned(),
                repo_root: self.repo_root.to_string_lossy().into_owned(),
            };
            if let Err(reason) = authorizer.authorize(action).await {
                return err_outcome(&format!("Edit {trimmed} (denied)"), reason);
            }
        }

        let read_path = match self.map_read_path(&resolved) {
            Ok(p) => p,
            Err(err) => {
                return err_outcome(
                    &format!("Edit {trimmed}"),
                    format!("failed to read {trimmed}: {err}"),
                );
            }
        };
        let bytes = match self.read_cached_bytes(&read_path) {
            Ok(bytes) => bytes,
            Err(err) => {
                return err_outcome(
                    &format!("Edit {trimmed}"),
                    format!("failed to read {trimmed}: {err}"),
                );
            }
        };
        let content = match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(_) => {
                return err_outcome(
                    &format!("Edit {trimmed}"),
                    format!("file '{trimmed}' is not valid UTF-8"),
                );
            }
        };

        let matches: Vec<usize> = content.match_indices(target).map(|(idx, _)| idx).collect();
        if matches.is_empty() {
            let hints = nearest_candidate_lines(&content, target, 3);
            let mut msg = format!("target not found in {trimmed}.");
            if !hints.is_empty() {
                msg.push_str("\nNearest candidate lines:\n");
                for (line_no, line) in hints {
                    msg.push_str(&format!("  L{line_no}: {line}\n"));
                }
            }
            return err_outcome(&format!("Edit {trimmed} (0 matches)"), msg);
        }
        if matches.len() >= 2 {
            let line_nums: Vec<String> = matches
                .iter()
                .map(|&idx| (1 + content[..idx].bytes().filter(|&b| b == b'\n').count()).to_string())
                .collect();
            return err_outcome(
                &format!("Edit {trimmed} ({} matches)", matches.len()),
                format!(
                    "target matched {} times in {trimmed} at lines {}; include more surrounding context",
                    matches.len(),
                    line_nums.join(", ")
                ),
            );
        }

        let offset = matches[0];
        let mut updated = String::with_capacity(content.len() - target.len() + replacement.len());
        updated.push_str(&content[..offset]);
        updated.push_str(replacement);
        updated.push_str(&content[offset + target.len()..]);

        let write_path = match self.map_write_path(&resolved) {
            Ok(p) => p,
            Err(err) => {
                return err_outcome(
                    &format!("Edit {trimmed}"),
                    format!("failed to prepare write path for {trimmed}: {err}"),
                );
            }
        };
        if let Err(err) = atomic_write_file(&write_path, updated.as_bytes()) {
            return err_outcome(
                &format!("Edit {trimmed}"),
                format!("failed to write {trimmed}: {err}"),
            );
        }

        let (diff, added, removed, new_start, new_end) =
            build_unified_diff(trimmed, &content, &updated);
        self.refresh_file_cache(&write_path, updated.as_bytes());

        let header = format!(
            "[{trimmed}: updated lines {new_start}-{new_end} (+{added} -{removed})]\n{diff}"
        );
        let display = format_display_path(&self.repo_root, &resolved);
        ToolOutcome {
            content: header,
            image_urls: Vec::new(),
            is_error: false,
            summary: format!("{trimmed} (+{added} -{removed})"),
            diff: Some(diff),
            spill_log_path: None,
            elapsed_ms: 0,
            inspected_paths: vec![display],
            shell_disposition: None,
        }
    }

    /// Creates or overwrites a UTF-8 file atomically, creating missing parent directories.
    pub async fn write(
        &mut self,
        path: &str,
        content: &str,
        authorizer: &dyn ActionAuthorizer,
    ) -> ToolOutcome {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return err_outcome("Write", "path must not be empty");
        }
        let target_path = Path::new(trimmed);
        match has_git_component(&self.repo_root, target_path) {
            Ok(true) => {
                return err_outcome(
                    &format!("Write {trimmed} (rejected)"),
                    "refusing to write files inside .git/ internals",
                );
            }
            Ok(false) => {}
            Err(err) => {
                return err_outcome(&format!("Write {trimmed} (rejected)"), err.to_string());
            }
        }
        let (_, resolved) = match resolve_target_path(&self.repo_root, target_path) {
            Ok(pair) => pair,
            Err(err) => return err_outcome(&format!("Write {trimmed}"), err.to_string()),
        };
        if !is_within_repo(&self.repo_root, target_path).unwrap_or(false) {
            let action = SafetyAction::ExternalFileOp {
                op: "write".into(),
                path: resolved.to_string_lossy().into_owned(),
                repo_root: self.repo_root.to_string_lossy().into_owned(),
            };
            if let Err(reason) = authorizer.authorize(action).await {
                return err_outcome(&format!("Write {trimmed} (denied)"), reason);
            }
        }

        let write_path = match self.map_write_path(&resolved) {
            Ok(p) => p,
            Err(err) => {
                return err_outcome(
                    &format!("Write {trimmed}"),
                    format!("failed to prepare write path for {trimmed}: {err}"),
                );
            }
        };
        if let Some(parent) = write_path.parent()
            && let Err(err) = fs::create_dir_all(parent)
        {
            return err_outcome(
                &format!("Write {trimmed}"),
                format!("failed to create parent directory {}: {err}", parent.display()),
            );
        }
        if let Err(err) = atomic_write_file(&write_path, content.as_bytes()) {
            return err_outcome(
                &format!("Write {trimmed}"),
                format!("failed to write {trimmed}: {err}"),
            );
        }

        let lines = content.lines().count();
        self.refresh_file_cache(&write_path, content.as_bytes());
        let size = format_binary_size(content.len() as u64);
        let display = format_display_path(&self.repo_root, &resolved);
        ToolOutcome {
            content: format!("wrote {trimmed} ({lines} lines, {size})"),
            image_urls: Vec::new(),
            is_error: false,
            summary: format!("{trimmed} ({lines} lines, {size})"),
            diff: None,
            spill_log_path: None,
            elapsed_ms: 0,
            inspected_paths: vec![display],
            shell_disposition: None,
        }
    }

    /// Runs a shell command in a PTY (`bash -c` when available, `/bin/sh -c` fallback on Unix)
    /// with ANSI stripping, live `Append` head streaming (`24 KiB` head), and automatic session
    /// spill log + `8 KiB` tail on large output.
    pub async fn shell(
        &mut self,
        call_id: &str,
        command: &str,
        cwd: Option<&str>,
        timeout_seconds: Option<i64>,
        authorizer: &dyn ActionAuthorizer,
        hooks: ShellStreamHooks,
    ) -> ToolOutcome {
        let cmd_trimmed = command.trim();
        if cmd_trimmed.is_empty() {
            return shell_err_outcome(
                "Run",
                "command must not be empty",
                ShellExecutionDisposition::Skipped,
            );
        }
        let cwd_display = cwd.map(str::trim).filter(|s| !s.is_empty()).unwrap_or(".");
        let (_, resolved_cwd) = match resolve_target_path(&self.repo_root, Path::new(cwd_display)) {
            Ok(pair) => pair,
            Err(err) => {
                return shell_err_outcome(
                    &format!("Run {cmd_trimmed}"),
                    err.to_string(),
                    ShellExecutionDisposition::Skipped,
                );
            }
        };
        let cwd_exists = self
            .map_read_path(&resolved_cwd)
            .is_ok_and(|mapped| mapped.is_dir());
        if !cwd_exists {
            return shell_err_outcome(
                &format!("Run {cmd_trimmed}"),
                format!("working directory does not exist: {cwd_display}"),
                ShellExecutionDisposition::Skipped,
            );
        }

        let action = SafetyAction::ShellCommand {
            command: cmd_trimmed.to_owned(),
            cwd: cwd_display.to_owned(),
            repo_root: self.repo_root.to_string_lossy().into_owned(),
        };
        if let Err(reason) = authorizer.authorize(action).await {
            return shell_err_outcome(
                &format!("Run {cmd_trimmed} (denied)"),
                reason,
                ShellExecutionDisposition::Denied,
            );
        }

        let timeout_secs = match timeout_seconds {
            Some(v) => (v.clamp(1, MAX_SHELL_TIMEOUT_SECS as i64)) as u64,
            None => DEFAULT_SHELL_TIMEOUT_SECS,
        };

        let log_dir = self.session_log_dir.clone();
        let safe_call_id = sanitize_filename(call_id);
        let command_owned = cmd_trimmed.to_owned();
        let cwd_owned = resolved_cwd;
        let overlay_spec = self.overlay.clone();
        let repo_root_owned = self.repo_root.clone();

        let run_result = tokio::task::spawn_blocking(move || {
            run_pty_command(
                &safe_call_id,
                &command_owned,
                &cwd_owned,
                &repo_root_owned,
                overlay_spec.as_ref(),
                Duration::from_secs(timeout_secs),
                &log_dir,
                hooks,
            )
        })
        .await;

        match run_result {
            Ok(Ok(result)) => {
                if let Some(spill) = &result.spill_log_path {
                    self.register_spill_log(spill.clone());
                }
                let status_label = if result.timed_out {
                    format!("timed out after {timeout_secs}s")
                } else if result.interrupted_by_steer {
                    "interrupted by user steer".to_owned()
                } else if result.terminated_by_user {
                    "terminated by user".to_owned()
                } else if result.cancelled {
                    "cancelled".to_owned()
                } else {
                    format!("exit {}", result.exit_code)
                };
                ToolOutcome {
                    content: result.content,
                    image_urls: Vec::new(),
                    is_error: result.exit_code != 0
                        || result.timed_out
                        || result.cancelled
                        || result.interrupted_by_steer
                        || result.terminated_by_user,
                    summary: format!("{} ({status_label})", clamp_chars(cmd_trimmed, 60)),
                    diff: None,
                    spill_log_path: result.spill_log_path,
                    elapsed_ms: 0,
                    inspected_paths: Vec::new(),
                    shell_disposition: Some(ShellExecutionDisposition::Executed),
                }
            }
            Ok(Err(err)) => shell_err_outcome(
                &format!("Run {}", clamp_chars(cmd_trimmed, 60)),
                err,
                ShellExecutionDisposition::Skipped,
            ),
            Err(join_err) => shell_err_outcome(
                &format!("Run {}", clamp_chars(cmd_trimmed, 60)),
                format!("shell task failed: {join_err}"),
                ShellExecutionDisposition::Skipped,
            ),
        }
    }
}

struct PtyRunOutput {
    content: String,
    exit_code: i32,
    timed_out: bool,
    cancelled: bool,
    interrupted_by_steer: bool,
    terminated_by_user: bool,
    spill_log_path: Option<String>,
}

fn is_overlay_whiteout_metadata(meta: &fs::Metadata) -> bool {
    #[cfg(target_os = "linux")]
    {
        crate::workspace::is_overlay_whiteout_meta(meta)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = meta;
        false
    }
}

fn is_overlay_whiteout_file(path: &Path) -> bool {
    #[cfg(target_os = "linux")]
    {
        crate::workspace::is_overlay_whiteout(path)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        false
    }
}

fn is_overlay_opaque_directory(path: &Path) -> bool {
    #[cfg(target_os = "linux")]
    {
        crate::workspace::is_overlay_opaque_dir(path)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        false
    }
}

fn mark_overlay_opaque_directory(path: &Path) -> std::io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        crate::workspace::set_overlay_opaque_dir(path)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        Ok(())
    }
}

const MAX_OVERLAY_SYMLINK_HOPS: usize = 40;

fn path_has_git_segment(rel: &Path) -> bool {
    contains_git_component(rel)
}

/// Resolves a symlink target found at `current_rel/link_name` strictly inside `canonical_upper`.
/// Rejects targets that escape `canonical_upper` or reference `.git/` internals.
fn resolve_overlay_symlink_target(
    canonical_upper: &Path,
    current_rel: &Path,
    target: &Path,
) -> std::io::Result<PathBuf> {
    let mut resolved = if target.is_absolute() {
        let stripped = target.strip_prefix(canonical_upper).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!(
                    "overlay symlink target {} escapes worker workspace",
                    target.display()
                ),
            )
        })?;
        let mut base = PathBuf::new();
        for comp in stripped.components() {
            match comp {
                Component::Normal(seg) => base.push(seg),
                Component::CurDir => {}
                Component::ParentDir => {
                    if !base.pop() {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            "overlay symlink escapes worker workspace",
                        ));
                    }
                }
                Component::RootDir | Component::Prefix(_) => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "overlay symlink escapes worker workspace",
                    ));
                }
            }
        }
        base
    } else {
        let mut base = current_rel.to_path_buf();
        for comp in target.components() {
            match comp {
                Component::Normal(seg) => base.push(seg),
                Component::CurDir => {}
                Component::ParentDir => {
                    if !base.pop() {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            "overlay symlink escapes worker workspace",
                        ));
                    }
                }
                Component::RootDir | Component::Prefix(_) => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "overlay symlink escapes worker workspace",
                    ));
                }
            }
        }
        base
    };
    if resolved.as_os_str().is_empty() {
        resolved = PathBuf::new();
    }
    if path_has_git_segment(&resolved) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "refusing to follow overlay symlink into .git/ internals",
        ));
    }
    Ok(resolved)
}

fn push_rel_components_front(queue: &mut VecDeque<OsString>, rel: &Path) -> std::io::Result<()> {
    let mut segs = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => segs.push(seg.to_os_string()),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "overlay path escapes worker workspace",
                ));
            }
        }
    }
    for seg in segs.into_iter().rev() {
        queue.push_front(seg);
    }
    Ok(())
}

/// Resolves a repository-relative path `rel` for reading against canonicalized `overlayfs`
/// Outcome of resolving a repository-relative path against an overlay workspace.
struct ResolvedOverlayRead {
    path: PathBuf,
    followed_symlink: bool,
    opaque_ancestor: bool,
}

/// Resolves a repository-relative path `rel` for reading against an `overlayfs`
/// `upper_dir` and `repo_root` (`lowerdir`). Detects ancestor/leaf whiteouts and
/// `user.overlay.opaque=y` directories so deleted subtrees never fall back to `repo_root`, and
/// blocks symlinks inside `upper_dir` that escape `upper_dir` or target `.git/`.
fn resolve_overlay_read_path_canonical(
    canonical_root: &Path,
    canonical_upper: &Path,
    rel: &Path,
) -> std::io::Result<ResolvedOverlayRead> {
    let root_is_opaque = is_overlay_opaque_directory(canonical_upper);
    resolve_overlay_read_path_canonical_inner(
        canonical_root,
        canonical_upper,
        rel,
        root_is_opaque,
        false,
    )
}

fn resolve_overlay_read_path_canonical_inner(
    canonical_root: &Path,
    canonical_upper: &Path,
    rel: &Path,
    root_is_opaque: bool,
    lower_is_canonical_no_symlinks: bool,
) -> std::io::Result<ResolvedOverlayRead> {
    let mut queue = VecDeque::new();
    push_rel_components_front(&mut queue, rel)?;
    if queue.is_empty() {
        return Ok(ResolvedOverlayRead {
            path: canonical_upper.to_path_buf(),
            followed_symlink: false,
            opaque_ancestor: root_is_opaque,
        });
    }

    let mut current_rel = PathBuf::new();
    let mut opaque_ancestor = root_is_opaque;
    let mut symlink_hops = 0usize;
    let mut followed_symlink = false;

    while let Some(comp) = queue.pop_front() {
        let upper_cur = canonical_upper.join(&current_rel).join(&comp);
        match fs::symlink_metadata(&upper_cur) {
            Ok(meta) => {
                if is_overlay_whiteout_metadata(&meta) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "file deleted in worker workspace",
                    ));
                }
                if meta.file_type().is_symlink() {
                    symlink_hops += 1;
                    if symlink_hops > MAX_OVERLAY_SYMLINK_HOPS {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            "too many symlink levels in worker workspace",
                        ));
                    }
                    let target = fs::read_link(&upper_cur)?;
                    let resolved_rel =
                        resolve_overlay_symlink_target(canonical_upper, &current_rel, &target)?;
                    push_rel_components_front(&mut queue, &resolved_rel)?;
                    current_rel.clear();
                    opaque_ancestor = root_is_opaque;
                    followed_symlink = true;
                    continue;
                }
                if meta.is_dir() {
                    if is_overlay_opaque_directory(&upper_cur) {
                        opaque_ancestor = true;
                    }
                    current_rel.push(&comp);
                } else {
                    if !queue.is_empty() {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::NotFound,
                            "path traverses a non-directory entry in worker workspace",
                        ));
                    }
                    let canonical_file = fs::canonicalize(&upper_cur)?;
                    if !canonical_file.starts_with(canonical_upper) {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            "resolved overlay file escapes worker workspace",
                        ));
                    }
                    return Ok(ResolvedOverlayRead {
                        path: canonical_file,
                        followed_symlink,
                        opaque_ancestor,
                    });
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                if opaque_ancestor {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "file deleted in worker workspace",
                    ));
                }
                let mut full_rel = current_rel.join(&comp);
                for rest in queue {
                    full_rel.push(rest);
                }
                if followed_symlink && path_has_git_segment(&full_rel) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "refusing to follow overlay symlink into .git/ internals",
                    ));
                }
                if !followed_symlink && lower_is_canonical_no_symlinks {
                    return Ok(ResolvedOverlayRead {
                        path: canonical_root.join(&full_rel),
                        followed_symlink: false,
                        opaque_ancestor: false,
                    });
                }
                let (_, lower_resolved) =
                    resolve_target_path(canonical_root, &full_rel).map_err(|e| {
                        std::io::Error::new(std::io::ErrorKind::PermissionDenied, e.to_string())
                    })?;
                if !lower_resolved.starts_with(canonical_root) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "resolved lower path escapes repository workspace",
                    ));
                }
                if followed_symlink
                    && lower_resolved
                        .strip_prefix(canonical_root)
                        .is_ok_and(path_has_git_segment)
                {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "refusing to follow overlay symlink into .git/ internals",
                    ));
                }
                return Ok(ResolvedOverlayRead {
                    path: lower_resolved,
                    followed_symlink,
                    opaque_ancestor: false,
                });
            }
            Err(err) => return Err(err),
        }
    }

    Ok(ResolvedOverlayRead {
        path: canonical_upper.join(&current_rel),
        followed_symlink,
        opaque_ancestor,
    })
}

/// Resolves a repository-relative path `rel` for reading against an `overlayfs` `upper_dir` and
/// `repo_root` (`lowerdir`).
fn resolve_overlay_read_path(
    repo_root: &Path,
    upper_dir: &Path,
    rel: &Path,
) -> std::io::Result<PathBuf> {
    let canonical_root = fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    let canonical_upper = fs::canonicalize(upper_dir).unwrap_or_else(|_| upper_dir.to_path_buf());
    resolve_overlay_read_path_canonical(&canonical_root, &canonical_upper, rel).map(|r| r.path)
}

/// Resolves a repository-relative path `rel` for writing strictly inside `upper_dir`.
/// Rejects symlinks escaping `upper_dir` or targeting `.git/`, and replaces any ancestor whiteout
/// node with an opaque directory (`user.overlay.opaque=y`) so deleted lowerdir files stay hidden.
fn resolve_overlay_write_path(upper_dir: &Path, rel: &Path) -> std::io::Result<PathBuf> {
    let canonical_upper = fs::canonicalize(upper_dir).unwrap_or_else(|_| upper_dir.to_path_buf());
    let mut queue = VecDeque::new();
    push_rel_components_front(&mut queue, rel)?;
    if queue.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "write path must name a file inside worker workspace",
        ));
    }

    let mut current_rel = PathBuf::new();
    let mut symlink_hops = 0usize;

    while let Some(comp) = queue.pop_front() {
        if is_git_segment(&comp) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "refusing to write inside .git/ internals",
            ));
        }
        let upper_cur = canonical_upper.join(&current_rel).join(&comp);
        let is_last = queue.is_empty();
        match fs::symlink_metadata(&upper_cur) {
            Ok(meta) => {
                if is_overlay_whiteout_file(&upper_cur) {
                    fs::remove_file(&upper_cur)?;
                    if !is_last {
                        fs::create_dir(&upper_cur)?;
                        mark_overlay_opaque_directory(&upper_cur)?;
                    }
                    current_rel.push(&comp);
                } else if meta.file_type().is_symlink() {
                    symlink_hops += 1;
                    if symlink_hops > MAX_OVERLAY_SYMLINK_HOPS {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            "too many symlink levels in worker workspace",
                        ));
                    }
                    let target = fs::read_link(&upper_cur)?;
                    let resolved_rel =
                        resolve_overlay_symlink_target(&canonical_upper, &current_rel, &target)?;
                    if resolved_rel.as_os_str().is_empty() {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            "overlay symlink resolves to workspace root",
                        ));
                    }
                    push_rel_components_front(&mut queue, &resolved_rel)?;
                    current_rel.clear();
                    continue;
                } else if meta.is_dir() {
                    if is_last {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::IsADirectory,
                            "write target is a directory",
                        ));
                    }
                    current_rel.push(&comp);
                } else {
                    if !is_last {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            "write path parent is not a directory",
                        ));
                    }
                    current_rel.push(&comp);
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                if !is_last {
                    fs::create_dir(&upper_cur)?;
                }
                current_rel.push(&comp);
            }
            Err(err) => return Err(err),
        }
    }

    let final_path = canonical_upper.join(&current_rel);
    if let Some(parent) = final_path.parent() {
        let canonical_parent = fs::canonicalize(parent)?;
        if !canonical_parent.starts_with(&canonical_upper) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "write destination escapes worker workspace",
            ));
        }
    }
    Ok(final_path)
}

/// Resolves the preferred Unix interactive shell executable (`bash` when present, falling back to
/// `/bin/sh`).
#[cfg(unix)]
fn preferred_unix_shell() -> &'static str {
    if Path::new("/bin/bash").is_file() {
        "/bin/bash"
    } else if Path::new("/usr/bin/bash").is_file() {
        "/usr/bin/bash"
    } else {
        "/bin/sh"
    }
}

fn kill_pty_process_group(child: &mut dyn portable_pty::Child) {
    #[cfg(unix)]
    if let Some(pid) = child.process_id() {
        // PTY children start their own session (`pgid == pid`), so signalling `-pid` tears down
        // wrapper shells and subprocesses together instead of leaving an orphan holding a mount.
        let _ = std::process::Command::new("/bin/kill")
            .args(["-KILL", &format!("-{pid}")])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
    let _ = child.kill();
}

#[allow(clippy::too_many_arguments)]
fn run_pty_command(
    safe_call_id: &str,
    command: &str,
    cwd: &Path,
    repo_root: &Path,
    overlay: Option<&OverlayMountSpec>,
    timeout: Duration,
    session_log_dir: &Path,
    hooks: ShellStreamHooks,
) -> Result<PtyRunOutput, String> {
    let pty_system = native_pty_system();
    let pair = pty_system
        .openpty(PtySize {
            rows: 24,
            cols: 120,
            pixel_width: 0,
            pixel_height: 0,
        })
        .map_err(|err| format!("failed to allocate PTY: {err}"))?;

    let mut cmd = if let Some(ov) = overlay {
        // Mount the overlay at `merged_dir`, then bind-mount it directly over `lower_dir`
        // (`repo_root`) inside the private mount namespace so even absolute paths to `repo_root`
        // cannot read or mutate the live repository.
        let target_cwd = match cwd.strip_prefix(repo_root) {
            Ok(rel) if !rel.as_os_str().is_empty() => ov.lower_dir.join(rel),
            Ok(_) => ov.lower_dir.clone(),
            Err(_) => cwd.to_path_buf(),
        };
        #[cfg(unix)]
        let shell_bin = preferred_unix_shell();
        #[cfg(not(unix))]
        let shell_bin = "/bin/sh";

        // Retry transient `EBUSY` (exit 32) from asynchronous kernel `ovl_put_super` teardown on
        // back-to-back overlay mounts, synchronously `umount` before leaving the namespace, and
        // isolate each command in its own PID namespace (`--pid --fork --kill-child=SIGKILL`) so
        // detached/backgrounded or timed-out descendants can never outlive the `shell` call and
        // pin the `upperdir`/`workdir` overlay lock. Use a dedicated mount source name
        // (`flare-code-ov`) so `mount(8)` never blames an unrelated host `overlay` mount on EBUSY.
        let ov_mount_fn = "ov_mount() { \
_i=0; while :; do \
_err=$(mount -t overlay flare-code-ov -o \"$1\" \"$2\" 2>&1) && return 0; \
_rc=$?; _i=$((_i + 1)); \
if [ \"$_rc\" -ne 32 ] || [ \"$_i\" -ge 40 ]; then printf '%s\\n' \"$_err\" >&2; return \"$_rc\"; fi; \
sleep 0.05; \
done; }; \
mount -t proc proc /proc 2>/dev/null || true; ";

        let mut c = CommandBuilder::new("unshare");
        c.arg("--user");
        c.arg("--map-root-user");
        c.arg("--mount");
        c.arg("--pid");
        c.arg("--fork");
        c.arg("--kill-child=SIGKILL");
        c.arg("/bin/sh");
        c.arg("-c");
        if ov.read_only {
            c.arg(format!(
                "{ov_mount_fn}\
mount --bind \"$1\" \"$1\" && mount -o remount,ro,bind \"$1\" || exit $?; \
_ov_t=0; \
if [ -d \"$1/target\" ]; then \
  ov_mount \"userxattr,lowerdir=$1/target,upperdir=$2/target,workdir=$3/target\" \"$4/target\" || exit $?; \
  mount --bind \"$4/target\" \"$1/target\" || {{ umount \"$4/target\" 2>/dev/null; exit 1; }}; \
  _ov_t=1; \
else \
  export CARGO_TARGET_DIR=\"${{CARGO_TARGET_DIR:-$2/cargo-target}}\"; \
fi; \
export PYTHONDONTWRITEBYTECODE=1; \
(cd \"$5\" && {shell_bin} -c \"$6\"); \
_rc=$?; \
if [ \"$_ov_t\" -eq 1 ]; then \
  umount \"$1/target\" 2>/dev/null || umount -l \"$1/target\" 2>/dev/null || true; \
  umount \"$4/target\" 2>/dev/null || umount -l \"$4/target\" 2>/dev/null || true; \
fi; \
exit \"$_rc\""
            ));
        } else {
            c.arg(format!(
                "{ov_mount_fn}\
ov_mount \"userxattr,lowerdir=$1,upperdir=$2,workdir=$3\" \"$4\" || exit $?; \
mount --bind \"$4\" \"$1\" || {{ umount \"$4\" 2>/dev/null; exit 1; }}; \
(cd \"$5\" && {shell_bin} -c \"$6\"); \
_rc=$?; \
umount \"$1\" 2>/dev/null || umount -l \"$1\" 2>/dev/null || true; \
umount \"$4\" 2>/dev/null || umount -l \"$4\" 2>/dev/null || true; \
exit \"$_rc\""
            ));
        }
        c.arg("--");
        c.arg(ov.lower_dir.to_string_lossy().as_ref());
        c.arg(ov.upper_dir.to_string_lossy().as_ref());
        c.arg(ov.work_dir.to_string_lossy().as_ref());
        c.arg(ov.merged_dir.to_string_lossy().as_ref());
        c.arg(target_cwd.to_string_lossy().as_ref());
        c.arg(command);
        c.cwd("/");
        c
    } else {
        #[cfg(unix)]
        {
            let mut c = CommandBuilder::new(preferred_unix_shell());
            c.arg("-c");
            c.arg(command);
            c.cwd(cwd);
            c
        }
        #[cfg(windows)]
        {
            let mut c = CommandBuilder::new("powershell");
            c.arg("-NoProfile");
            c.arg("-Command");
            c.arg(command);
            c.cwd(cwd);
            c
        }
    };
    cmd.env("TERM", "xterm-256color");
    cmd.env("PAGER", "cat");

    let mut child = pair
        .slave
        .spawn_command(cmd)
        .map_err(|err| format!("failed to spawn command in PTY: {err}"))?;
    drop(pair.slave);

    let mut reader = pair
        .master
        .try_clone_reader()
        .map_err(|err| format!("failed to clone PTY reader: {err}"))?;

    let (chunk_tx, chunk_rx) = std_mpsc::channel::<Vec<u8>>();
    let reader_handle = std::thread::Builder::new()
        .name("flare-code-pty-reader".into())
        .spawn(move || {
            let mut buf = [0u8; 4096];
            loop {
                match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if chunk_tx.send(buf[..n].to_vec()).is_err() {
                            break;
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(err) if err.raw_os_error() == Some(5) => break,
                    Err(_) => break,
                }
            }
        })
        .map_err(|err| format!("failed to start PTY reader thread: {err}"))?;

    let deadline = Instant::now() + timeout;
    let mut exit_code: Option<i32> = None;
    let mut timed_out = false;
    let mut cancelled = false;
    let mut interrupted_by_steer = false;
    let mut terminated_by_user = false;
    let mut child_exit_at: Option<Instant> = None;

    let mut raw_all_before_spill: Vec<u8> = Vec::new();
    let mut spill_file: Option<(PathBuf, File)> = None;
    let mut head_emitted = String::new();
    let mut pending_flush = String::new();
    let mut last_flush = Instant::now();
    let mut spilled = false;
    let mut total_sanitized_bytes: usize = 0;
    let mut tail_ring = String::new();

    let flush_pending = |pending: &mut String,
                         append_tx: &Option<mpsc::Sender<AppendChunk>>,
                         last: &mut Instant| {
        if pending.is_empty() {
            return;
        }
        let chunk = std::mem::take(pending);
        if let Some(tx) = append_tx {
            let _ = tx.blocking_send(AppendChunk {
                text: chunk,
                flush_prefill: true,
            });
        }
        *last = Instant::now();
    };

    loop {
        if exit_code.is_none()
            && let Ok(Some(status)) = child.try_wait()
        {
            exit_code = Some(status.exit_code() as i32);
            child_exit_at = Some(Instant::now());
        }

        if hooks.cancel.as_ref().is_some_and(|rx| *rx.borrow()) {
            cancelled = true;
            if exit_code.is_none() {
                kill_pty_process_group(&mut *child);
            }
            break;
        }
        if hooks
            .worker_terminate
            .as_ref()
            .is_some_and(|(rx, baseline)| *rx.borrow() > *baseline)
        {
            terminated_by_user = true;
            if exit_code.is_none() {
                kill_pty_process_group(&mut *child);
            }
            break;
        }
        if exit_code.is_none()
            && hooks
                .tool_interrupt
                .as_ref()
                .is_some_and(ToolInterruptHook::is_triggered)
        {
            interrupted_by_steer = true;
            kill_pty_process_group(&mut *child);
            break;
        }
        if exit_code.is_none() && Instant::now() >= deadline {
            timed_out = true;
            kill_pty_process_group(&mut *child);
            break;
        }

        match chunk_rx.recv_timeout(Duration::from_millis(25)) {
            Ok(raw_bytes) => {
                let raw_lossy = String::from_utf8_lossy(&raw_bytes);
                let clean = strip_ansi(&raw_lossy);
                if !clean.is_empty()
                    && let Some(tx) = &hooks.display_tx
                {
                    let _ = tx.send(clean.clone());
                }

                if spilled {
                    if let Some((_, file)) = spill_file.as_mut() {
                        let _ = file.write_all(&raw_bytes);
                    }
                } else {
                    raw_all_before_spill.extend_from_slice(&raw_bytes);
                }

                total_sanitized_bytes = total_sanitized_bytes.saturating_add(clean.len());
                append_tail_bounded(&mut tail_ring, &clean, SHELL_SPILL_TAIL_BYTES);

                if !spilled {
                    if head_emitted.len() + pending_flush.len() + clean.len()
                        <= SHELL_LIVE_HEAD_BUDGET
                    {
                        pending_flush.push_str(&clean);
                        if pending_flush.len() >= SHELL_FLUSH_CHUNK_BYTES
                            || last_flush.elapsed() >= SHELL_FLUSH_INTERVAL
                        {
                            head_emitted.push_str(&pending_flush);
                            flush_pending(&mut pending_flush, &hooks.append_tx, &mut last_flush);
                        }
                    } else {
                        let remaining_head = SHELL_LIVE_HEAD_BUDGET
                            .saturating_sub(head_emitted.len() + pending_flush.len());
                        let cut = floor_char_boundary(&clean, remaining_head);
                        if cut > 0 {
                            pending_flush.push_str(&clean[..cut]);
                        }
                        if !pending_flush.is_empty() {
                            head_emitted.push_str(&pending_flush);
                            flush_pending(&mut pending_flush, &hooks.append_tx, &mut last_flush);
                        }
                        spilled = true;
                        let spill_path = open_spill_log(session_log_dir, safe_call_id)?;
                        let mut file = File::create(&spill_path).map_err(|err| {
                            format!("failed to create spill log {}: {err}", spill_path.display())
                        })?;
                        file.write_all(&raw_all_before_spill).map_err(|err| {
                            format!("failed to write spill log {}: {err}", spill_path.display())
                        })?;
                        raw_all_before_spill.clear();
                        spill_file = Some((spill_path, file));
                    }
                }
            }
            Err(std_mpsc::RecvTimeoutError::Timeout) => {
                if !spilled
                    && !pending_flush.is_empty()
                    && last_flush.elapsed() >= SHELL_FLUSH_INTERVAL
                {
                    head_emitted.push_str(&pending_flush);
                    flush_pending(&mut pending_flush, &hooks.append_tx, &mut last_flush);
                }
                if let Some(exited) = child_exit_at
                    && exited.elapsed() >= Duration::from_millis(120)
                {
                    break;
                }
            }
            Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                if exit_code.is_none()
                    && let Ok(status) = child.wait()
                {
                    exit_code = Some(status.exit_code() as i32);
                }
                break;
            }
        }
    }

    while let Ok(raw_bytes) = chunk_rx.try_recv() {
        let clean = strip_ansi(&String::from_utf8_lossy(&raw_bytes));
        if !clean.is_empty()
            && let Some(tx) = &hooks.display_tx
        {
            let _ = tx.send(clean.clone());
        }
        total_sanitized_bytes = total_sanitized_bytes.saturating_add(clean.len());
        append_tail_bounded(&mut tail_ring, &clean, SHELL_SPILL_TAIL_BYTES);
        if spilled {
            if let Some((_, file)) = spill_file.as_mut() {
                let _ = file.write_all(&raw_bytes);
            }
        } else if head_emitted.len() + pending_flush.len() + clean.len() <= SHELL_LIVE_HEAD_BUDGET
        {
            pending_flush.push_str(&clean);
        } else {
            raw_all_before_spill.extend_from_slice(&raw_bytes);
            let remaining_head = SHELL_LIVE_HEAD_BUDGET
                .saturating_sub(head_emitted.len() + pending_flush.len());
            let cut = floor_char_boundary(&clean, remaining_head);
            if cut > 0 {
                pending_flush.push_str(&clean[..cut]);
            }
            head_emitted.push_str(&pending_flush);
            flush_pending(&mut pending_flush, &hooks.append_tx, &mut last_flush);
            spilled = true;
            let spill_path = open_spill_log(session_log_dir, safe_call_id)?;
            let mut file = File::create(&spill_path).map_err(|err| {
                format!("failed to create spill log {}: {err}", spill_path.display())
            })?;
            let _ = file.write_all(&raw_all_before_spill);
            raw_all_before_spill.clear();
            spill_file = Some((spill_path, file));
        }
    }

    if exit_code.is_none() {
        exit_code = child.try_wait().ok().flatten().map(|s| s.exit_code() as i32);
    }
    drop(pair.master);
    if !timed_out && !cancelled && !interrupted_by_steer && !terminated_by_user {
        let _ = reader_handle.join();
    }

    let final_exit = exit_code.unwrap_or(if timed_out { 124 } else { 130 });
    let status_trailer = if timed_out {
        format!(
            "\n[timed out after {}s; exit code: {final_exit}]",
            timeout.as_secs()
        )
    } else if interrupted_by_steer {
        format!("\n[interrupted by user steering; exit code: {final_exit}]")
    } else if terminated_by_user {
        format!("\n[worker terminated by user; exit code: {final_exit}]")
    } else if cancelled {
        format!("\n[cancelled; exit code: {final_exit}]")
    } else {
        format!("\n[exit code: {final_exit}]")
    };

    let (content, spill_log_path) = if spilled {
        let (path, mut file) = spill_file.expect("spill file opened when spilled");
        let _ = file.flush();
        let path_str = path.to_string_lossy().into_owned();
        let omitted = total_sanitized_bytes.saturating_sub(head_emitted.len() + tail_ring.len());
        let footer = format!(
            "\n[... {omitted} bytes omitted, full log at {path_str} ...]\n{tail_ring}{status_trailer}"
        );
        if let Some(tx) = &hooks.append_tx {
            let _ = tx.blocking_send(AppendChunk {
                text: footer.clone(),
                flush_prefill: false,
            });
        }
        (format!("{head_emitted}{footer}"), Some(path_str))
    } else {
        let final_chunk = format!("{pending_flush}{status_trailer}");
        if let Some(tx) = &hooks.append_tx {
            let _ = tx.blocking_send(AppendChunk {
                text: final_chunk.clone(),
                flush_prefill: false,
            });
        }
        (format!("{head_emitted}{final_chunk}"), None)
    };

    Ok(PtyRunOutput {
        content,
        exit_code: final_exit,
        timed_out,
        cancelled,
        interrupted_by_steer,
        terminated_by_user,
        spill_log_path,
    })
}

fn open_spill_log(session_log_dir: &Path, safe_call_id: &str) -> Result<PathBuf, String> {
    fs::create_dir_all(session_log_dir).map_err(|err| {
        format!(
            "failed to create session log directory {}: {err}",
            session_log_dir.display()
        )
    })?;
    let seq = ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
    Ok(session_log_dir.join(format!("{safe_call_id}-{seq}.log")))
}

fn sanitize_filename(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    if cleaned.is_empty() {
        "call".to_owned()
    } else {
        cleaned
    }
}

fn append_tail_bounded(tail: &mut String, addition: &str, limit: usize) {
    tail.push_str(addition);
    if tail.len() > limit {
        let excess = tail.len() - limit;
        let cut = ceil_char_boundary(tail, excess);
        tail.drain(..cut);
    }
}

/// Strips ANSI CSI/OSC/ESC control sequences and normalizes CRLF line endings.
pub fn strip_ansi(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == 0x1b {
            i += 1;
            if i >= bytes.len() {
                break;
            }
            match bytes[i] {
                b'[' => {
                    i += 1;
                    while i < bytes.len() && !(0x40..=0x7e).contains(&bytes[i]) {
                        i += 1;
                    }
                    if i < bytes.len() {
                        i += 1;
                    }
                }
                b']' => {
                    i += 1;
                    while i < bytes.len() {
                        if bytes[i] == 0x07 {
                            i += 1;
                            break;
                        }
                        if bytes[i] == 0x1b && i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                            i += 2;
                            break;
                        }
                        i += 1;
                    }
                }
                b'(' | b')' | b'*' | b'+' => {
                    i = (i + 2).min(bytes.len());
                }
                _ => {
                    i += 1;
                }
            }
        } else if bytes[i] == b'\r' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 1;
            } else {
                out.push(b'\n');
                i += 1;
            }
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Returns at most `max_chars` leading characters of `text`, marking a clip with `…`.
fn clip_chars(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut indices = text.char_indices();
    let keep = max_chars - 1;
    let Some((keep_end, _)) = indices.nth(keep) else {
        return text.to_owned();
    };
    if indices.next().is_some() {
        let mut clipped = String::with_capacity(keep_end + '…'.len_utf8());
        clipped.push_str(&text[..keep_end]);
        clipped.push('…');
        return clipped;
    }
    text.to_owned()
}

/// Match text of one `grep` result line: the matched line with its terminator and trailing
/// whitespace removed, clipped at [`GREP_MAX_LINE_CHARS`].
fn grep_line_text(bytes: &[u8]) -> String {
    let raw = String::from_utf8_lossy(bytes);
    let line = raw.trim_end_matches(['\n', '\r']).trim_end();
    clip_chars(line, GREP_MAX_LINE_CHARS)
}

/// Repository-relative display path of a `grep` match, using `/` separators.
fn grep_display_path(rel: &Path) -> String {
    rel.to_string_lossy().replace('\\', "/")
}

/// Builds the `glob` parameter's include/exclude filter rooted at `root`, or `None` when the
/// call specified no globs.
fn grep_overrides(
    root: &Path,
    globs: Option<&[String]>,
) -> Result<Option<ignore::overrides::Override>, String> {
    let Some(globs) = globs.filter(|globs| !globs.is_empty()) else {
        return Ok(None);
    };
    let mut builder = ignore::overrides::OverrideBuilder::new(root);
    for glob in globs {
        builder
            .add(glob)
            .map_err(|err| format!("invalid glob {glob:?}: {err}"))?;
    }
    builder
        .build()
        .map(Some)
        .map_err(|err| format!("invalid glob set: {err}"))
}

/// Cancellation signals polled by a blocking `grep` walk and file scan.
struct GrepCancel {
    cancel_rx: Option<tokio::sync::watch::Receiver<bool>>,
    worker_terminate: Option<(tokio::sync::watch::Receiver<u64>, u64)>,
}

impl GrepCancel {
    fn is_cancelled(&self) -> bool {
        if self.cancel_rx.as_ref().is_some_and(|rx| *rx.borrow()) {
            return true;
        }
        if let Some((rx, baseline)) = self.worker_terminate.as_ref()
            && *rx.borrow() > *baseline
        {
            return true;
        }
        false
    }
}

/// Evaluates whether a repository-relative file path is allowed by a root-anchored glob set.
fn glob_allows_file(overrides: Option<&ignore::overrides::Override>, repo_rel: &Path) -> bool {
    let Some(overrides) = overrides else {
        return true;
    };
    match overrides.matched(repo_rel, false) {
        ignore::Match::Ignore(_) => false,
        ignore::Match::Whitelist(_) => true,
        ignore::Match::None => overrides.num_whitelists() == 0,
    }
}

/// Reader wrapper that polls `GrepCancel` before each underlying read so long scans with no
/// matching lines stop promptly after cancellation.
struct CancellableReader<'a, R> {
    inner: R,
    cancel: &'a GrepCancel,
}

impl<R: std::io::Read> std::io::Read for CancellableReader<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.cancel.is_cancelled() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "grep search cancelled",
            ));
        }
        self.inner.read(buf)
    }
}

/// Streams repository-relative paths of the files under `root` that the ignore files,
/// hidden-file rules, Git metadata restriction, and repository-relative `overrides` leave visible.
/// When `overlay_ignore` is supplied, ignore files are loaded from the visible merged overlay view
/// (upper file overriding or deleting the lower file) rather than from the physical lower tree.
fn build_grep_lower_walker(
    root: &Path,
    ignore_base: &Path,
    rel_base: &Path,
    overrides: Option<ignore::overrides::Override>,
    overlay_ignore: Option<(&Path, &Path)>,
) -> impl Iterator<Item = PathBuf> {
    let filter_root = root.to_path_buf();
    let filter_ignore_base = ignore_base.to_path_buf();
    let filter_base = rel_base.to_path_buf();
    let filter_overrides = overrides.clone();
    let mut builder = ignore::WalkBuilder::new(root);
    let overlay_ctx = overlay_ignore.map(|(repo_root, upper_repo_root)| {
        let (global_ignore, _) = ignore::gitignore::Gitignore::global();
        let root_ignore = effective_root_ignore(repo_root, upper_repo_root);
        (
            repo_root.to_path_buf(),
            upper_repo_root.to_path_buf(),
            global_ignore,
            root_ignore,
            std::sync::Mutex::new(std::collections::HashMap::new()),
        )
    });
    let use_physical_ignore = overlay_ctx.is_none();
    builder
        .hidden(true)
        .parents(use_physical_ignore)
        .git_ignore(use_physical_ignore)
        .git_global(use_physical_ignore)
        .git_exclude(use_physical_ignore)
        .ignore(use_physical_ignore)
        .follow_links(false)
        .sort_by_file_path(|a, b| a.cmp(b))
        .threads(1)
        .filter_entry(move |entry| {
            let Ok(rel) = entry.path().strip_prefix(&filter_root) else {
                return true;
            };
            if rel.as_os_str().is_empty() {
                return true;
            }
            let repo_rel = filter_base.join(rel);
            let ignore_rel = filter_ignore_base.join(rel);
            if path_has_git_segment(&repo_rel) || path_has_git_segment(&ignore_rel) {
                return false;
            }
            let is_dir = entry.file_type().is_some_and(|ft| ft.is_dir());
            if is_dir
                && let Some(ov) = filter_overrides.as_ref()
                && matches!(ov.matched(&repo_rel, true), ignore::Match::Ignore(_))
            {
                return false;
            }
            if let Some((repo_root, upper_repo_root, global_ignore, root_ignore, dir_cache)) =
                overlay_ctx.as_ref()
            {
                let mut cache = dir_cache.lock().unwrap();
                return !is_ignored_in_overlay_repo(
                    repo_root,
                    upper_repo_root,
                    global_ignore,
                    root_ignore,
                    &mut cache,
                    &ignore_rel,
                    is_dir,
                );
            }
            true
        });
    let root = root.to_path_buf();
    let rel_base = rel_base.to_path_buf();
    builder.build().filter_map(move |entry| {
        let entry = entry.ok()?;
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            return None;
        }
        let rel = entry.path().strip_prefix(&root).ok()?;
        if rel.as_os_str().is_empty() {
            return None;
        }
        let repo_rel = rel_base.join(rel);
        if path_has_git_segment(&repo_rel) || !glob_allows_file(overrides.as_ref(), &repo_rel) {
            return None;
        }
        Some(repo_rel)
    })
}

fn add_ignore_file_lines(builder: &mut ignore::gitignore::GitignoreBuilder, path: &Path) {
    if let Ok(contents) = fs::read_to_string(path) {
        for line in contents.lines() {
            let _ = builder.add_line(None, line);
        }
    }
}

/// Loads the visible `.gitignore` and `.ignore` rules for `dir`, consulting the overlay upper
/// directory first so upper replacements and whiteouts take precedence over lower ignore files.
fn effective_dir_ignore_rules(lower_dir: &Path, upper_dir: &Path) -> ignore::gitignore::Gitignore {
    let mut builder = ignore::gitignore::GitignoreBuilder::new(lower_dir);
    let opaque_upper = is_overlay_opaque_directory(upper_dir);
    for name in [".gitignore", ".ignore"] {
        let upper_file = upper_dir.join(name);
        match fs::symlink_metadata(&upper_file) {
            Ok(meta) => {
                if !is_overlay_whiteout_metadata(&meta) && meta.is_file() {
                    add_ignore_file_lines(&mut builder, &upper_file);
                }
            }
            Err(_) => {
                if !opaque_upper {
                    let lower_file = lower_dir.join(name);
                    if lower_file.is_file() {
                        add_ignore_file_lines(&mut builder, &lower_file);
                    }
                }
            }
        }
    }
    builder
        .build()
        .unwrap_or_else(|_| ignore::gitignore::Gitignore::empty())
}

/// Loads the visible root ignore rules (`.git/info/exclude`, plus effective `.gitignore` and
/// `.ignore`) for an overlay-mounted repository.
fn effective_root_ignore(repo_root: &Path, upper_repo_root: &Path) -> ignore::gitignore::Gitignore {
    let mut builder = ignore::gitignore::GitignoreBuilder::new(repo_root);
    let exclude = repo_root.join(".git").join("info").join("exclude");
    if exclude.is_file() {
        add_ignore_file_lines(&mut builder, &exclude);
    }
    let opaque_upper = is_overlay_opaque_directory(upper_repo_root);
    for name in [".gitignore", ".ignore"] {
        let upper_file = upper_repo_root.join(name);
        match fs::symlink_metadata(&upper_file) {
            Ok(meta) => {
                if !is_overlay_whiteout_metadata(&meta) && meta.is_file() {
                    add_ignore_file_lines(&mut builder, &upper_file);
                }
            }
            Err(_) => {
                if !opaque_upper {
                    let lower_file = repo_root.join(name);
                    if lower_file.is_file() {
                        add_ignore_file_lines(&mut builder, &lower_file);
                    }
                }
            }
        }
    }
    builder
        .build()
        .unwrap_or_else(|_| ignore::gitignore::Gitignore::empty())
}

/// Evaluates whether `repo_rel` is ignored by the global gitignore (`core.excludesFile`), the
/// visible root ignore files, or the visible nested `.gitignore`/`.ignore` files in ancestor
/// directories of the merged overlay view.
#[allow(clippy::too_many_arguments)]
fn is_ignored_in_overlay_repo(
    repo_root: &Path,
    upper_repo_root: &Path,
    global_ignore: &ignore::gitignore::Gitignore,
    root_ignore: &ignore::gitignore::Gitignore,
    dir_cache: &mut std::collections::HashMap<PathBuf, ignore::gitignore::Gitignore>,
    repo_rel: &Path,
    is_dir: bool,
) -> bool {
    let mut ignored = matches!(
        global_ignore.matched_path_or_any_parents(repo_rel, is_dir),
        ignore::Match::Ignore(_)
    );
    match root_ignore.matched_path_or_any_parents(repo_rel, is_dir) {
        ignore::Match::Ignore(_) => ignored = true,
        ignore::Match::Whitelist(_) => ignored = false,
        ignore::Match::None => {}
    }
    let mut cur_rel = PathBuf::new();
    let mut components = repo_rel.components().peekable();
    while let Some(comp) = components.next() {
        if components.peek().is_none() {
            break;
        }
        cur_rel.push(comp);
        if !dir_cache.contains_key(&cur_rel) {
            let rules = effective_dir_ignore_rules(
                &repo_root.join(&cur_rel),
                &upper_repo_root.join(&cur_rel),
            );
            dir_cache.insert(cur_rel.clone(), rules);
        }
        let Some(dir_ignore) = dir_cache.get(&cur_rel) else {
            unreachable!();
        };
        let sub_rel = repo_rel.strip_prefix(&cur_rel).unwrap_or(repo_rel);
        match dir_ignore.matched_path_or_any_parents(sub_rel, is_dir) {
            ignore::Match::Ignore(_) => ignored = true,
            ignore::Match::Whitelist(_) => ignored = false,
            ignore::Match::None => {}
        }
    }
    ignored
}

/// Streams repository-relative paths of the files that exist in an `overlayfs` upper directory.
/// Evaluates the visible merged ignore files across both layers and prunes `.git/` independent
/// of glob rules.
fn build_grep_upper_walker(
    repo_root: &Path,
    upper_repo_root: &Path,
    upper_root: &Path,
    ignore_base: &Path,
    rel_base: &Path,
    overrides: Option<ignore::overrides::Override>,
) -> impl Iterator<Item = PathBuf> {
    let (global_ignore, _) = ignore::gitignore::Gitignore::global();
    let root_ignore = effective_root_ignore(repo_root, upper_repo_root);
    let filter_repo_root = repo_root.to_path_buf();
    let filter_upper_repo_root = upper_repo_root.to_path_buf();
    let filter_root = upper_root.to_path_buf();
    let filter_ignore_base = ignore_base.to_path_buf();
    let filter_base = rel_base.to_path_buf();
    let filter_overrides = overrides.clone();
    let dir_cache = std::sync::Mutex::new(std::collections::HashMap::new());
    let mut builder = ignore::WalkBuilder::new(upper_root);
    builder
        .hidden(true)
        .parents(false)
        .git_ignore(false)
        .git_global(false)
        .git_exclude(false)
        .ignore(false)
        .follow_links(false)
        .sort_by_file_path(|a, b| a.cmp(b))
        .threads(1)
        .filter_entry(move |entry| {
            let Ok(rel) = entry.path().strip_prefix(&filter_root) else {
                return true;
            };
            if rel.as_os_str().is_empty() {
                return true;
            }
            let repo_rel = filter_base.join(rel);
            let ignore_rel = filter_ignore_base.join(rel);
            if path_has_git_segment(&repo_rel) || path_has_git_segment(&ignore_rel) {
                return false;
            }
            let is_dir = entry.file_type().is_some_and(|ft| ft.is_dir());
            if is_dir
                && let Some(ov) = filter_overrides.as_ref()
                && matches!(ov.matched(&repo_rel, true), ignore::Match::Ignore(_))
            {
                return false;
            }
            let mut cache = dir_cache.lock().unwrap();
            !is_ignored_in_overlay_repo(
                &filter_repo_root,
                &filter_upper_repo_root,
                &global_ignore,
                &root_ignore,
                &mut cache,
                &ignore_rel,
                is_dir,
            )
        });
    let upper_root = upper_root.to_path_buf();
    let rel_base = rel_base.to_path_buf();
    builder.build().filter_map(move |entry| {
        let entry = entry.ok()?;
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            return None;
        }
        let rel = entry.path().strip_prefix(&upper_root).ok()?;
        if rel.as_os_str().is_empty() {
            return None;
        }
        let repo_rel = rel_base.join(rel);
        if path_has_git_segment(&repo_rel) || !glob_allows_file(overrides.as_ref(), &repo_rel) {
            return None;
        }
        Some(repo_rel)
    })
}

/// Why a `grep` search stopped before it ran out of matches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GrepTruncation {
    /// The search reached `max_matches` and at least one further match exists.
    Matches,
    /// The formatted output reached [`GREP_MAX_OUTPUT_BYTES`].
    Bytes,
}

/// Match state shared by every file one `grep` call searches.
#[derive(Debug)]
struct GrepAccumulator {
    offset_remaining: usize,
    max_matches: usize,
    line_limit: usize,
    emitted: usize,
    skipped: usize,
    files: usize,
    bytes: usize,
    truncated: Option<GrepTruncation>,
    stop: bool,
    lines: Vec<String>,
}

/// `grep_searcher` sink appending one file's matches to the shared accumulator.
struct GrepSink<'a> {
    accumulator: &'a mut GrepAccumulator,
    cancel: &'a GrepCancel,
    display_path: String,
    counted_file: bool,
}

impl grep_searcher::Sink for GrepSink<'_> {
    type Error = std::io::Error;

    fn matched(
        &mut self,
        _searcher: &grep_searcher::Searcher,
        mat: &grep_searcher::SinkMatch<'_>,
    ) -> Result<bool, Self::Error> {
        if self.cancel.is_cancelled() {
            return Ok(false);
        }
        if self.accumulator.stop {
            return Ok(false);
        }
        // A match past the cap is what proves the search holds more than it returned, so the walk
        // stops here rather than after reading the whole tree.
        if self.accumulator.emitted >= self.accumulator.max_matches {
            self.accumulator.truncated = Some(GrepTruncation::Matches);
            self.accumulator.stop = true;
            return Ok(false);
        }
        if self.accumulator.offset_remaining > 0 {
            self.accumulator.offset_remaining -= 1;
            self.accumulator.skipped += 1;
            return Ok(true);
        }
        let line_number = mat.line_number().unwrap_or(0);
        let line = format!(
            "{}:{}:{}",
            self.display_path,
            line_number,
            grep_line_text(mat.bytes())
        );
        if self.accumulator.bytes + line.len() + 1 > self.accumulator.line_limit {
            self.accumulator.truncated = Some(GrepTruncation::Bytes);
            self.accumulator.stop = true;
            return Ok(false);
        }
        self.accumulator.bytes += line.len() + 1;
        self.accumulator.lines.push(line);
        self.accumulator.emitted += 1;
        if !self.counted_file {
            self.counted_file = true;
            self.accumulator.files += 1;
        }
        Ok(true)
    }
}

/// Byte length reserved inside [`GREP_MAX_OUTPUT_BYTES`] for the truncation footer.
fn grep_marker_reserve(max_matches: usize) -> usize {
    let matches_footer = format!(
        "\n… stopped at {max_matches} matches; narrow path/glob, raise max_matches, or set offset"
    );
    let bytes_footer = format!(
        "\n… stopped at {GREP_MAX_OUTPUT_BYTES} bytes of output; narrow path/glob or set offset"
    );
    matches_footer.len().max(bytes_footer.len())
}

/// Runs one `grep` search and returns the formatted result body and the tool card summary.
#[allow(clippy::too_many_arguments)]
fn run_grep_with_cancel(
    repo_root: &Path,
    overlay: Option<&OverlayMountSpec>,
    pattern: &str,
    path: Option<&str>,
    globs: Option<&[String]>,
    max_matches: Option<i64>,
    offset: Option<i64>,
    cancel: &GrepCancel,
) -> Result<(String, String), String> {
    if pattern.is_empty() {
        return Err("pattern must not be empty".into());
    }
    let max_matches = match max_matches {
        Some(value) if value < 1 => return Err(format!("max_matches must be >= 1, got {value}")),
        Some(value) => (value as usize).min(MAX_GREP_MAX_MATCHES),
        None => DEFAULT_GREP_MAX_MATCHES,
    };
    let offset = match offset {
        Some(value) if value < 0 => return Err(format!("offset must be >= 0, got {value}")),
        Some(value) => value as usize,
        None => 0,
    };
    let matcher = grep_regex::RegexMatcherBuilder::new()
        .build(pattern)
        .map_err(|err| format!("invalid regular expression: {err}"))?;

    let raw_path = path.map(str::trim).filter(|p| !p.is_empty()).unwrap_or(".");
    let target = Path::new(raw_path);
    let active_overlay = overlay.filter(|ov| !ov.read_only);
    let canon_root = fs::canonicalize(repo_root)
        .map_err(|err| format!("failed to resolve repository root: {err}"))?;
    let canon_upper_root = active_overlay.and_then(|ov| fs::canonicalize(&ov.upper_dir).ok());
    let upper_for_resolve = canon_upper_root
        .as_deref()
        .or_else(|| active_overlay.map(|ov| ov.upper_dir.as_path()));
    let root_is_opaque = upper_for_resolve.is_some_and(is_overlay_opaque_directory);

    let mut resolved_overlay: Option<ResolvedOverlayRead> = None;
    let rel_root = if let Some(upper_dir) = upper_for_resolve {
        // Preserve the requested repository-relative path before overlay lookup so a lower symlink
        // replaced by a regular upper file resolves to the upper file rather than the symlink's
        // lower target.
        let lexical_target = if target.is_absolute() {
            target
                .strip_prefix(&canon_root)
                .or_else(|_| target.strip_prefix(repo_root))
                .map_err(|_| {
                    format!(
                        "path {raw_path:?} is outside the repository workspace or inside .git/; grep searches only repository files"
                    )
                })?
                .to_path_buf()
        } else {
            target.to_path_buf()
        };
        let mut normalized = PathBuf::new();
        for comp in lexical_target.components() {
            match comp {
                std::path::Component::CurDir => {}
                std::path::Component::Normal(seg) => normalized.push(seg),
                std::path::Component::ParentDir => {
                    if !normalized.pop() {
                        return Err(format!(
                            "path {raw_path:?} is outside the repository workspace or inside .git/; grep searches only repository files"
                        ));
                    }
                }
                std::path::Component::RootDir | std::path::Component::Prefix(_) => {
                    return Err(format!(
                        "path {raw_path:?} is outside the repository workspace or inside .git/; grep searches only repository files"
                    ));
                }
            }
        }
        if path_has_git_segment(&normalized) {
            return Err(format!(
                "path {raw_path:?} is outside the repository workspace or inside .git/; grep searches only repository files"
            ));
        }
        if !normalized.as_os_str().is_empty() {
            match resolve_overlay_read_path_canonical_inner(
                &canon_root,
                upper_dir,
                &normalized,
                root_is_opaque,
                false,
            ) {
                Ok(resolved_info) => {
                    let canon_info = fs::canonicalize(&resolved_info.path)
                        .unwrap_or_else(|_| resolved_info.path.clone());
                    let within_lower = canon_info
                        .strip_prefix(&canon_root)
                        .is_ok_and(|sub| !path_has_git_segment(sub));
                    let within_upper = canon_upper_root.as_deref().is_some_and(|upper_root| {
                        canon_info
                            .strip_prefix(upper_root)
                            .is_ok_and(|sub| !path_has_git_segment(sub))
                    });
                    if !within_lower && !within_upper {
                        return Err(format!(
                            "path {raw_path:?} is outside the repository workspace or inside .git/; grep searches only repository files"
                        ));
                    }
                    resolved_overlay = Some(resolved_info);
                }
                Err(err) => {
                    if err.kind() == std::io::ErrorKind::NotFound {
                        return Err(format!(
                            "path {raw_path:?} does not exist inside the repository workspace"
                        ));
                    }
                    return Err(format!("path {raw_path:?} cannot be searched: {err}"));
                }
            }
        }
        normalized
    } else {
        let (_, resolved) = resolve_target_path(repo_root, target)
            .map_err(|err| format!("failed to resolve {raw_path}: {err}"))?;
        if !is_within_repo(repo_root, target).unwrap_or(false) {
            return Err(format!(
                "path {raw_path:?} is outside the repository workspace or inside .git/; grep searches only repository files"
            ));
        }
        resolved
            .strip_prefix(&canon_root)
            .map_err(|_| format!("path {raw_path:?} is outside the repository workspace"))?
            .to_path_buf()
    };

    // Compile and validate globs against the canonical repository root once so direct-file,
    // lower-layer, and upper-layer searches all evaluate the same repository-relative patterns.
    let overrides = grep_overrides(&canon_root, globs)?;
    let lower_path = canon_root.join(&rel_root);

    // Reserve space for the truncation footer once so the complete result stays within
    // GREP_MAX_OUTPUT_BYTES without reallocating footer strings on every match.
    let line_limit = GREP_MAX_OUTPUT_BYTES.saturating_sub(grep_marker_reserve(max_matches));
    let mut accumulator = GrepAccumulator {
        offset_remaining: offset,
        max_matches,
        line_limit,
        emitted: 0,
        skipped: 0,
        files: 0,
        bytes: 0,
        truncated: None,
        stop: false,
        lines: Vec::new(),
    };
    let mut searcher = grep_searcher::SearcherBuilder::new()
        .line_number(true)
        .binary_detection(grep_searcher::BinaryDetection::quit(b'\x00'))
        .build();
    let search_one = |rel: &Path,
                      lower_is_canonical_no_symlinks: bool,
                      accumulator: &mut GrepAccumulator,
                      searcher: &mut grep_searcher::Searcher|
     -> Result<(), String> {
        if accumulator.stop || path_has_git_segment(rel) {
            return Ok(());
        }
        if cancel.is_cancelled() {
            return Err("grep search cancelled".into());
        }
        // A path the overlay deleted resolves to nothing, and an unreadable file or directory is
        // skipped during walks: one bad entry does not fail the search. Direct-file callers surface
        // the returned error.
        let (read_path, followed_symlink) = match upper_for_resolve {
            Some(upper_dir) => match resolve_overlay_read_path_canonical_inner(
                &canon_root,
                upper_dir,
                rel,
                root_is_opaque,
                lower_is_canonical_no_symlinks,
            ) {
                Ok(info) => (info.path, info.followed_symlink),
                Err(err) => {
                    return Err(format!(
                        "failed to resolve {}: {err}",
                        grep_display_path(rel)
                    ));
                }
            },
            None => (canon_root.join(rel), false),
        };
        let canon_read = if followed_symlink {
            let canon = fs::canonicalize(&read_path).map_err(|err| {
                format!("failed to read {}: {err}", grep_display_path(rel))
            })?;
            // Enforce containment and the .git metadata boundary on the resolved candidate path
            // whenever a symlink was followed during resolution.
            let within_lower = canon
                .strip_prefix(&canon_root)
                .is_ok_and(|sub| !path_has_git_segment(sub));
            let within_upper = canon_upper_root.as_deref().is_some_and(|upper_root| {
                canon
                    .strip_prefix(upper_root)
                    .is_ok_and(|sub| !path_has_git_segment(sub))
            });
            if !within_lower && !within_upper {
                return Err(format!(
                    "path {:?} resolves outside the repository workspace",
                    grep_display_path(rel)
                ));
            }
            canon
        } else {
            read_path
        };
        if !canon_read.is_file() {
            return Ok(());
        }
        let file = fs::File::open(&canon_read)
            .map_err(|err| format!("failed to read {}: {err}", grep_display_path(rel)))?;
        let sink = GrepSink {
            accumulator,
            cancel,
            display_path: grep_display_path(rel),
            counted_file: false,
        };
        match searcher.search_reader(&matcher, CancellableReader { inner: file, cancel }, sink) {
            Ok(()) => {
                if cancel.is_cancelled() {
                    Err("grep search cancelled".into())
                } else {
                    Ok(())
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted && cancel.is_cancelled() => {
                Err("grep search cancelled".into())
            }
            Err(err) => Err(format!("failed to read {}: {err}", grep_display_path(rel))),
        }
    };

    let target_is_file = match resolved_overlay.as_ref() {
        Some(info) => info.path.is_file(),
        None => lower_path.is_file(),
    };
    if target_is_file {
        if glob_allows_file(overrides.as_ref(), &rel_root) {
            search_one(&rel_root, false, &mut accumulator, &mut searcher)?;
        }
    } else {
        if resolved_overlay
            .as_ref()
            .is_some_and(|info| info.followed_symlink && !info.path.exists())
        {
            return Err(format!(
                "path {raw_path:?} does not exist inside the repository workspace"
            ));
        }
        // When an overlay symlink resolves to a directory, derive its canonical
        // repository-relative path so both layers are walked under the same target directory while
        // keeping `rel_root` as the display prefix.
        let (walk_rel, opaque_ancestor) = match resolved_overlay.as_ref() {
            Some(info) if info.followed_symlink && info.path.is_dir() => {
                let target_rel = upper_for_resolve
                    .and_then(|upper_dir| info.path.strip_prefix(upper_dir).ok())
                    .or_else(|| info.path.strip_prefix(&canon_root).ok());
                match target_rel {
                    Some(sub) if !path_has_git_segment(sub) => {
                        (sub.to_path_buf(), info.opaque_ancestor)
                    }
                    _ => {
                        return Err(format!(
                            "path {raw_path:?} cannot be searched: resolved symlink escapes repository workspace or enters .git/"
                        ));
                    }
                }
            }
            Some(info) => (rel_root.clone(), info.opaque_ancestor),
            None => (rel_root.clone(), false),
        };
        let lower_walk_dir = if !opaque_ancestor {
            let candidate = canon_root.join(&walk_rel);
            candidate.is_dir().then_some(candidate)
        } else {
            None
        };
        let writable_upper_root = active_overlay.map(|ov| ov.upper_dir.as_path());
        let upper_walk_dir = writable_upper_root.and_then(|upper_repo_root| {
            let candidate = upper_repo_root.join(&walk_rel);
            candidate.is_dir().then_some((upper_repo_root, candidate))
        });
        let overlay_ignore =
            writable_upper_root.map(|upper_repo_root| (canon_root.as_path(), upper_repo_root));
        let mut lower_iter = lower_walk_dir.as_deref().map(|dir| {
            build_grep_lower_walker(dir, &walk_rel, &rel_root, overrides.clone(), overlay_ignore)
                .peekable()
        });
        let mut upper_iter = upper_walk_dir.as_ref().map(|(upper_repo_root, upper)| {
            build_grep_upper_walker(
                &canon_root,
                upper_repo_root,
                upper,
                &walk_rel,
                &rel_root,
                overrides,
            )
            .peekable()
        });
        if lower_iter.is_none() && upper_iter.is_none() {
            return Err(format!(
                "path {raw_path:?} does not exist inside the repository workspace"
            ));
        }
        loop {
            if accumulator.stop {
                break;
            }
            if cancel.is_cancelled() {
                return Err("grep search cancelled".into());
            }
            let (next_rel, from_lower_only) = match (
                lower_iter.as_mut().and_then(|it| it.peek()),
                upper_iter.as_mut().and_then(|it| it.peek()),
            ) {
                (Some(l), Some(u)) => match l.cmp(u) {
                    std::cmp::Ordering::Less => (lower_iter.as_mut().unwrap().next(), true),
                    std::cmp::Ordering::Greater => (upper_iter.as_mut().unwrap().next(), false),
                    std::cmp::Ordering::Equal => {
                        let _ = upper_iter.as_mut().unwrap().next();
                        (lower_iter.as_mut().unwrap().next(), false)
                    }
                },
                (Some(_), None) => (lower_iter.as_mut().unwrap().next(), true),
                (None, Some(_)) => (upper_iter.as_mut().unwrap().next(), false),
                (None, None) => break,
            };
            let Some(rel) = next_rel else {
                break;
            };
            if let Err(err) = search_one(&rel, from_lower_only, &mut accumulator, &mut searcher)
                && cancel.is_cancelled()
            {
                return Err(err);
            }
        }
    }
    if cancel.is_cancelled() {
        return Err("grep search cancelled".into());
    }

    let clipped_pattern = clip_chars(pattern, 40);
    if accumulator.lines.is_empty() {
        let content = if accumulator.skipped > 0 {
            format!(
                "no matches at offset {offset}: the search found {} match(es) before it",
                accumulator.skipped
            )
        } else {
            "no matches".to_owned()
        };
        let summary = if accumulator.skipped > 0 {
            format!("{clipped_pattern} (no matches at offset {offset})")
        } else {
            format!("{clipped_pattern} (no matches)")
        };
        return Ok((content, summary));
    }

    let mut content = accumulator.lines.join("\n");
    match accumulator.truncated {
        Some(GrepTruncation::Matches) => content.push_str(&format!(
            "\n… stopped at {max_matches} matches; narrow path/glob, raise max_matches, or set offset"
        )),
        Some(GrepTruncation::Bytes) => content.push_str(&format!(
            "\n… stopped at {GREP_MAX_OUTPUT_BYTES} bytes of output; narrow path/glob or set offset"
        )),
        None => {}
    }
    let summary = if accumulator.truncated.is_some() {
        format!(
            "{clipped_pattern} ({}+ matches in {} file(s))",
            accumulator.emitted, accumulator.files
        )
    } else {
        format!(
            "{clipped_pattern} ({} matches in {} file(s))",
            accumulator.emitted, accumulator.files
        )
    };
    Ok((content, summary))
}

fn format_display_path(repo_root: &Path, abs: &Path) -> String {
    if let Ok(rel) = abs.strip_prefix(repo_root) {
        let s = rel.to_string_lossy().replace('\\', "/");
        if s.is_empty() { ".".to_owned() } else { s }
    } else {
        abs.to_string_lossy().replace('\\', "/")
    }
}

fn atomic_write_file(path: &Path, bytes: &[u8]) -> Result<(), std::io::Error> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let seq = ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".flare-code-tmp-{}-{seq}", std::process::id()));
    let existing_perms = fs::metadata(path).ok().map(|m| m.permissions());
    let write_res = (|| -> std::io::Result<()> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        if let Some(perms) = existing_perms {
            let _ = fs::set_permissions(&tmp_path, perms);
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

fn nearest_candidate_lines(content: &str, target: &str, limit: usize) -> Vec<(usize, String)> {
    let probe = target
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or_else(|| target.trim());
    if probe.is_empty() {
        return Vec::new();
    }
    let probe_lower = probe.to_ascii_lowercase();
    let probe_tokens: Vec<&str> = probe_lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|tok| !tok.is_empty())
        .collect();

    let mut scored: Vec<(usize, usize, String)> = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        let mut score = 0usize;
        if lower == probe_lower {
            score += 100;
        } else if lower.contains(&probe_lower) || probe_lower.contains(&lower) {
            score += 50;
        }
        for tok in &probe_tokens {
            if lower.contains(tok) {
                score += tok.len().min(12);
            }
        }
        if score > 0 {
            scored.push((score, idx + 1, clamp_chars(line, 120)));
        }
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored
        .into_iter()
        .take(limit)
        .map(|(_, line_no, text)| (line_no, text))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiffOp {
    Equal(usize, usize),
    Delete(usize),
    Insert(usize),
}

/// Computes a minimal line-level Myers edit script over `a` and `b`, returning `None` if edit
/// distance exceeds `max_d` so large generated rewrites fall back cleanly without excess memory.
fn myers_diff_lines(a: &[&str], b: &[&str], max_d: usize) -> Option<Vec<DiffOp>> {
    let n = a.len();
    let m = b.len();
    let limit = (n + m).min(max_d);
    let offset = limit as isize;
    let mut v = vec![0usize; 2 * limit + 1];
    let mut trace: Vec<Vec<usize>> = Vec::new();

    for d in 0..=limit {
        trace.push(v.clone());
        let d_i = d as isize;
        let mut k = -d_i;
        while k <= d_i {
            let idx = (k + offset) as usize;
            let mut x = if k == -d_i || (k != d_i && v[idx - 1] < v[idx + 1]) {
                v[idx + 1]
            } else {
                v[idx - 1] + 1
            };
            let mut y = (x as isize - k) as usize;
            while x < n && y < m && a[x] == b[y] {
                x += 1;
                y += 1;
            }
            v[idx] = x;
            if x >= n && y >= m {
                // Backtrack through `trace` to reconstruct the exact edit script.
                let mut ops = Vec::new();
                let mut bx = n;
                let mut by = m;
                for step in (0..=d).rev() {
                    let prev_v = &trace[step];
                    let bk = bx as isize - by as isize;
                    let step_i = step as isize;
                    let prev_k = if step == 0 {
                        0
                    } else if bk == -step_i
                        || (bk != step_i
                            && prev_v[(bk - 1 + offset) as usize]
                                < prev_v[(bk + 1 + offset) as usize])
                    {
                        bk + 1
                    } else {
                        bk - 1
                    };
                    let prev_x = if step == 0 {
                        0
                    } else {
                        prev_v[(prev_k + offset) as usize]
                    };
                    let prev_y = (prev_x as isize - prev_k) as usize;
                    while bx > prev_x && by > prev_y {
                        bx -= 1;
                        by -= 1;
                        ops.push(DiffOp::Equal(bx, by));
                    }
                    if step > 0 {
                        if bx == prev_x {
                            by -= 1;
                            ops.push(DiffOp::Insert(by));
                        } else {
                            bx -= 1;
                            ops.push(DiffOp::Delete(bx));
                        }
                    }
                }
                ops.reverse();
                return Some(ops);
            }
            k += 2;
        }
    }
    None
}

/// Builds a real multi-hunk unified diff with 3 lines of context per hunk.
pub(crate) fn build_unified_diff(
    display_path: &str,
    old_text: &str,
    new_text: &str,
) -> (String, usize, usize, usize, usize) {
    let old_lines: Vec<&str> = old_text.lines().collect();
    let new_lines: Vec<&str> = new_text.lines().collect();

    let mut prefix = 0usize;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }

    let mut suffix = 0usize;
    while suffix < old_lines.len() - prefix
        && suffix < new_lines.len() - prefix
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let old_change_end = old_lines.len() - suffix;
    let new_change_end = new_lines.len() - suffix;

    if prefix == old_change_end && prefix == new_change_end {
        return (String::new(), 0, 0, 1, 1);
    }

    let old_mid = &old_lines[prefix..old_change_end];
    let new_mid = &new_lines[prefix..new_change_end];

    let mut full_ops: Vec<DiffOp> = Vec::with_capacity(old_lines.len() + new_lines.len());
    for i in 0..prefix {
        full_ops.push(DiffOp::Equal(i, i));
    }
    if let Some(mid_ops) = myers_diff_lines(old_mid, new_mid, 4096) {
        for op in mid_ops {
            full_ops.push(match op {
                DiffOp::Equal(oi, ni) => DiffOp::Equal(prefix + oi, prefix + ni),
                DiffOp::Delete(oi) => DiffOp::Delete(prefix + oi),
                DiffOp::Insert(ni) => DiffOp::Insert(prefix + ni),
            });
        }
    } else {
        for oi in prefix..old_change_end {
            full_ops.push(DiffOp::Delete(oi));
        }
        for ni in prefix..new_change_end {
            full_ops.push(DiffOp::Insert(ni));
        }
    }
    for s in 0..suffix {
        full_ops.push(DiffOp::Equal(old_change_end + s, new_change_end + s));
    }

    let ctx = 3usize;
    let change_indices: Vec<usize> = full_ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| (!matches!(op, DiffOp::Equal(_, _))).then_some(i))
        .collect();

    let mut hunks: Vec<(usize, usize)> = Vec::new();
    for idx in change_indices {
        let start = idx.saturating_sub(ctx);
        let end = (idx + ctx + 1).min(full_ops.len());
        if let Some(last) = hunks.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            hunks.push((start, end));
        }
    }

    let mut diff = String::new();
    diff.push_str(&format!("--- a/{display_path}\n+++ b/{display_path}\n"));
    let mut total_added = 0usize;
    let mut total_removed = 0usize;

    for (h_start, h_end) in hunks {
        let mut old_start_idx: Option<usize> = None;
        let mut new_start_idx: Option<usize> = None;
        let mut old_count = 0usize;
        let mut new_count = 0usize;

        for op in &full_ops[h_start..h_end] {
            match *op {
                DiffOp::Equal(oi, ni) => {
                    old_start_idx.get_or_insert(oi);
                    new_start_idx.get_or_insert(ni);
                    old_count += 1;
                    new_count += 1;
                }
                DiffOp::Delete(oi) => {
                    old_start_idx.get_or_insert(oi);
                    old_count += 1;
                }
                DiffOp::Insert(ni) => {
                    new_start_idx.get_or_insert(ni);
                    new_count += 1;
                }
            }
        }
        let hunk_old_start = match old_start_idx {
            Some(oi) => oi + 1,
            None => 0,
        };
        let hunk_new_start = match new_start_idx {
            Some(ni) => ni + 1,
            None => 0,
        };
        diff.push_str(&format!(
            "@@ -{},{} +{},{} @@\n",
            hunk_old_start, old_count, hunk_new_start, new_count
        ));
        for op in &full_ops[h_start..h_end] {
            match *op {
                DiffOp::Equal(oi, _) => {
                    diff.push(' ');
                    diff.push_str(old_lines[oi]);
                    diff.push('\n');
                }
                DiffOp::Delete(oi) => {
                    total_removed += 1;
                    diff.push('-');
                    diff.push_str(old_lines[oi]);
                    diff.push('\n');
                }
                DiffOp::Insert(ni) => {
                    total_added += 1;
                    diff.push('+');
                    diff.push_str(new_lines[ni]);
                    diff.push('\n');
                }
            }
        }
    }

    let updated_start = (prefix + 1).min(new_lines.len().max(1));
    let updated_end = new_change_end.max(updated_start);
    (diff, total_added, total_removed, updated_start, updated_end)
}

fn err_outcome(summary: &str, message: impl Into<String>) -> ToolOutcome {
    ToolOutcome {
        content: message.into(),
        image_urls: Vec::new(),
        is_error: true,
        summary: summary.to_owned(),
        diff: None,
        spill_log_path: None,
        elapsed_ms: 0,
        inspected_paths: Vec::new(),
        shell_disposition: None,
    }
}

fn shell_err_outcome(
    summary: &str,
    message: impl Into<String>,
    disposition: ShellExecutionDisposition,
) -> ToolOutcome {
    let mut outcome = err_outcome(summary, message);
    outcome.shell_disposition = Some(disposition);
    outcome
}

fn load_hydrated_image(
    display_path: &str,
    disk_path: &Path,
    note: &str,
    max_image_bytes: usize,
) -> Result<HydratedImagePin, String> {
    let meta = fs::metadata(disk_path)
        .map_err(|err| format!("failed to stat image {display_path}: {err}"))?;
    if !meta.is_file() {
        return Err(format!("{display_path} is not a regular file"));
    }
    let byte_len = usize::try_from(meta.len())
        .map_err(|_| format!("image {display_path} exceeds addressable size"))?;
    if byte_len == 0 {
        return Err(format!("image {display_path} is empty (0 B)"));
    }
    if byte_len > max_image_bytes {
        return Err(format!(
            "image {display_path} exceeds size limit ({} > {})",
            format_binary_size(byte_len as u64),
            format_binary_size(max_image_bytes as u64)
        ));
    }
    let bytes =
        fs::read(disk_path).map_err(|err| format!("failed to read image {display_path}: {err}"))?;
    if bytes.len() > max_image_bytes {
        return Err(format!(
            "image {display_path} exceeds size limit ({} > {})",
            format_binary_size(bytes.len() as u64),
            format_binary_size(max_image_bytes as u64)
        ));
    }
    let Some((mime_type, dims)) = sniff_image_format(&bytes) else {
        return Err(format!(
            "unsupported image format for {display_path}; expected PNG, JPEG, WebP, or GIF"
        ));
    };
    let encoded = encode_base64(&bytes);
    let data_url = format!("data:{mime_type};base64,{encoded}");
    Ok(HydratedImagePin {
        path: display_path.to_owned(),
        note: note.to_owned(),
        mime_type: mime_type.to_owned(),
        width: dims.map(|(w, _)| w),
        height: dims.map(|(_, h)| h),
        byte_len: bytes.len(),
        data_url,
    })
}

fn sniff_image_format(bytes: &[u8]) -> Option<(&'static str, Option<(u32, u32)>)> {
    // PNG: 8-byte signature followed by IHDR chunk carrying big-endian width/height at [16..24].
    if bytes.len() >= 8 && bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        let dims = if bytes.len() >= 24 && &bytes[12..16] == b"IHDR" {
            let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
            let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
            (w > 0 && h > 0).then_some((w, h))
        } else {
            None
        };
        return Some(("image/png", dims));
    }
    // JPEG: SOI marker 0xFF 0xD8 0xFF.
    if bytes.len() >= 3 && bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some(("image/jpeg", parse_jpeg_dimensions(bytes)));
    }
    // GIF87a / GIF89a: little-endian u16 width/height at [6..10].
    if bytes.len() >= 10 && (bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a")) {
        let w = u32::from(u16::from_le_bytes([bytes[6], bytes[7]]));
        let h = u32::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        return Some(("image/gif", (w > 0 && h > 0).then_some((w, h))));
    }
    // WebP: RIFF....WEBP.
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some(("image/webp", parse_webp_dimensions(bytes)));
    }
    None
}

fn parse_jpeg_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let mut i = 2usize;
    while i + 4 <= bytes.len() {
        while i < bytes.len() && bytes[i] == 0xFF {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let marker = bytes[i];
        i += 1;
        // Standalone markers with no payload length.
        if matches!(marker, 0xD8 | 0xD9 | 0x01 | 0xD0..=0xD7) {
            continue;
        }
        if i + 2 > bytes.len() {
            break;
        }
        let seg_len = usize::from(u16::from_be_bytes([bytes[i], bytes[i + 1]]));
        if seg_len < 2 || i + seg_len > bytes.len() {
            break;
        }
        if matches!(
            marker,
            0xC0 | 0xC1 | 0xC2 | 0xC3 | 0xC5 | 0xC6 | 0xC7 | 0xC9 | 0xCA | 0xCB | 0xCD | 0xCE | 0xCF
        ) && seg_len >= 7
        {
            let h = u32::from(u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]));
            let w = u32::from(u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]));
            return (w > 0 && h > 0).then_some((w, h));
        }
        i += seg_len;
    }
    None
}

fn parse_webp_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 30 {
        return None;
    }
    match &bytes[12..16] {
        b"VP8X" => {
            let w = 1 + (u32::from(bytes[24]) | (u32::from(bytes[25]) << 8) | (u32::from(bytes[26]) << 16));
            let h = 1 + (u32::from(bytes[27]) | (u32::from(bytes[28]) << 8) | (u32::from(bytes[29]) << 16));
            Some((w, h))
        }
        b"VP8 " if bytes[23] == 0x9D && bytes[24] == 0x01 && bytes[25] == 0x2A => {
            let w = u32::from(u16::from_le_bytes([bytes[26], bytes[27]]) & 0x3FFF);
            let h = u32::from(u16::from_le_bytes([bytes[28], bytes[29]]) & 0x3FFF);
            (w > 0 && h > 0).then_some((w, h))
        }
        b"VP8L" if bytes.len() >= 25 && bytes[20] == 0x2F => {
            let bits = u32::from_le_bytes([bytes[21], bytes[22], bytes[23], bytes[24]]);
            let w = 1 + (bits & 0x3FFF);
            let h = 1 + ((bits >> 14) & 0x3FFF);
            Some((w, h))
        }
        _ => None,
    }
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut chunks = input.chunks_exact(3);
    for chunk in chunks.by_ref() {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
    }
    let rem = chunks.remainder();
    if rem.len() == 1 {
        let n = u32::from(rem[0]) << 16;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem.len() == 2 {
        let n = (u32::from(rem[0]) << 16) | (u32::from(rem[1]) << 8);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push('=');
    }
    out
}

fn floor_char_boundary(s: &str, mut index: usize) -> usize {
    if index >= s.len() {
        return s.len();
    }
    while index > 0 && !s.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn ceil_char_boundary(s: &str, mut index: usize) -> usize {
    if index >= s.len() {
        return s.len();
    }
    while index < s.len() && !s.is_char_boundary(index) {
        index += 1;
    }
    index
}

fn clamp_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}…")
    } else {
        collected
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::ConflictSpan;
    use tempfile::TempDir;

    fn make_executor() -> (TempDir, TempDir, ToolExecutor) {
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        let exec = ToolExecutor::new(repo.path().to_path_buf(), logs.path().to_path_buf());
        (repo, logs, exec)
    }

    #[tokio::test]
    async fn read_handles_ranges_2000_line_cap_64k_byte_cap_and_binary_rejection() {
        let (repo, _logs, mut exec) = make_executor();
        let many_lines: String = (1..=2200).map(|i| format!("line-{i}\n")).collect();
        fs::write(repo.path().join("many.txt"), &many_lines).unwrap();

        let res = exec.read("many.txt", None, None, &AllowAllAuthorizer).await;
        assert!(!res.is_error);
        assert!(res.content.starts_with("[many.txt: lines 1-2000 of 2200]\n"));
        assert!(res.content.contains("L1: line-1\n"));
        assert!(res.content.contains("L2000: line-2000\n"));
        assert!(!res.content.contains("L2001: line-2001"));

        let slice = exec
            .read("many.txt", Some(10), Some(12), &AllowAllAuthorizer)
            .await;
        assert!(!slice.is_error);
        assert!(slice.content.starts_with("[many.txt: lines 10-12 of 2200]\n"));
        assert!(slice.content.contains("L10: line-10\nL11: line-11\nL12: line-12\n"));

        let wide_lines: String = (1..=200)
            .map(|i| format!("row-{i:03}-{}\n", "x".repeat(600)))
            .collect();
        fs::write(repo.path().join("wide.txt"), &wide_lines).unwrap();
        let capped = exec.read("wide.txt", None, None, &AllowAllAuthorizer).await;
        assert!(!capped.is_error);
        assert!(capped.content.len() <= DEFAULT_READ_MAX_BYTES + 128);
        assert!(capped.content.starts_with("[wide.txt: lines 1-"));

        fs::write(repo.path().join("blob.bin"), b"\x7fELF\x00\x01\x02\x03").unwrap();
        let bin = exec.read("blob.bin", None, None, &AllowAllAuthorizer).await;
        assert!(bin.is_error);
        assert!(bin.content.contains("binary file"));
    }

    #[tokio::test]
    async fn grep_searches_ignore_aware_files_in_path_order() {
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::create_dir_all(repo.path().join("target")).unwrap();
        fs::write(repo.path().join(".gitignore"), "target\n").unwrap();
        fs::write(
            repo.path().join("src/beta.rs"),
            "fn beta() {}\nfn needle() {}\n",
        )
        .unwrap();
        fs::write(
            repo.path().join("src/alpha.rs"),
            "// needle\nfn alpha() {}\n",
        )
        .unwrap();
        fs::write(repo.path().join("target/ignored.rs"), "needle\n").unwrap();
        fs::write(repo.path().join(".hidden.rs"), "needle\n").unwrap();
        fs::write(repo.path().join("src/bin.dat"), b"\x00needle").unwrap();
        // A nested ignore file applies to its own directory, as it does for `rg`.
        fs::create_dir_all(repo.path().join("src/gen")).unwrap();
        fs::write(repo.path().join("src/gen/.gitignore"), "generated.rs\n").unwrap();
        fs::write(repo.path().join("src/gen/generated.rs"), "needle\n").unwrap();

        let found = exec.grep("needle", None, None, None, None).await;
        assert!(!found.is_error, "{}", found.content);
        assert_eq!(
            found.content,
            "src/alpha.rs:1:// needle\nsrc/beta.rs:2:fn needle() {}"
        );
        assert_eq!(found.summary, "needle (2 matches in 2 file(s))");

        // A `path` argument narrows the search to that file or directory.
        let narrowed = exec
            .grep("needle", Some("src/beta.rs"), None, None, None)
            .await;
        assert!(!narrowed.is_error, "{}", narrowed.content);
        assert_eq!(narrowed.content, "src/beta.rs:2:fn needle() {}");

        let no_match = exec.grep("absent_symbol", None, None, None, None).await;
        assert!(!no_match.is_error, "{}", no_match.content);
        assert_eq!(no_match.content, "no matches");
        assert_eq!(no_match.summary, "absent_symbol (no matches)");

        // The regex is a Rust regular expression, not a literal: alternations and classes match.
        let regex = exec.grep("fn (alpha|beta)", None, None, None, None).await;
        assert!(!regex.is_error, "{}", regex.content);
        assert!(regex.content.contains("src/alpha.rs:2:fn alpha() {}"));
        assert!(regex.content.contains("src/beta.rs:1:fn beta() {}"));
    }

    #[test]
    fn clip_chars_handles_zero_and_boundary_lengths() {
        assert_eq!(clip_chars("", 0), "");
        assert_eq!(clip_chars("abc", 0), "");
        assert_eq!(clip_chars("abc", 1), "…");
        assert_eq!(clip_chars("a", 1), "a");
        assert_eq!(clip_chars("abc", 3), "abc");
        assert_eq!(clip_chars("abcd", 3), "ab…");
    }

    #[tokio::test]
    async fn grep_caps_pages_clips_lines_and_reports_which_limit_stopped_it() {
        let (repo, _logs, mut exec) = make_executor();
        let lines: String = (1..=6).map(|i| format!("needle line {i}\n")).collect();
        fs::write(repo.path().join("hits.txt"), &lines).unwrap();

        let capped = exec.grep("needle", None, None, Some(2), None).await;
        assert!(!capped.is_error, "{}", capped.content);
        assert!(
            capped
                .content
                .starts_with("hits.txt:1:needle line 1\nhits.txt:2:needle line 2\n")
        );
        assert!(capped.content.ends_with(
            "… stopped at 2 matches; narrow path/glob, raise max_matches, or set offset"
        ));
        assert_eq!(capped.summary, "needle (2+ matches in 1 file(s))");

        // The last page ends without a truncation marker: no further match exists past it.
        let last_page = exec.grep("needle", None, None, Some(2), Some(4)).await;
        assert!(!last_page.is_error, "{}", last_page.content);
        assert!(
            last_page
                .content
                .starts_with("hits.txt:5:needle line 5\nhits.txt:6:needle line 6")
        );
        assert!(!last_page.content.contains("stopped at"));
        assert_eq!(last_page.summary, "needle (2 matches in 1 file(s))");

        let past_end = exec.grep("needle", None, None, Some(2), Some(9)).await;
        assert!(!past_end.is_error, "{}", past_end.content);
        assert_eq!(
            past_end.content,
            "no matches at offset 9: the search found 6 match(es) before it"
        );

        // A matched line wider than GREP_MAX_LINE_CHARS is clipped rather than returned whole.
        let wide = format!("needle {}\n", "x".repeat(900));
        fs::write(repo.path().join("wide.txt"), &wide).unwrap();
        let clipped = exec
            .grep("needle", Some("wide.txt"), None, None, None)
            .await;
        assert!(!clipped.is_error, "{}", clipped.content);
        let match_line = clipped.content.lines().next().unwrap();
        assert!(match_line.ends_with('…'), "{match_line}");
        assert_eq!(
            match_line.chars().count(),
            "wide.txt:1:".chars().count() + GREP_MAX_LINE_CHARS
        );

        // Enough matching lines to exceed GREP_MAX_OUTPUT_BYTES stop on the byte budget.
        let bulk: String = (1..=200)
            .map(|i| format!("needle-{i} {}\n", "y".repeat(400)))
            .collect();
        fs::write(repo.path().join("bulk.txt"), &bulk).unwrap();
        let budgeted = exec
            .grep("needle-", Some("bulk.txt"), None, Some(500), None)
            .await;
        assert!(!budgeted.is_error, "{}", budgeted.content);
        assert!(
            budgeted.content.ends_with(&format!(
                "… stopped at {GREP_MAX_OUTPUT_BYTES} bytes of output; narrow path/glob or set offset"
            )),
            "{}",
            budgeted.content
        );
        assert!(budgeted.content.len() <= GREP_MAX_OUTPUT_BYTES);
    }

    #[tokio::test]
    async fn grep_glob_filters_include_and_exclude_paths() {
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::write(repo.path().join("src/keep.rs"), "needle\n").unwrap();
        fs::write(repo.path().join("src/skip.rs"), "needle\n").unwrap();
        fs::write(repo.path().join("notes.md"), "needle\n").unwrap();

        let included = exec
            .grep("needle", None, Some(&["*.rs".to_owned()]), None, None)
            .await;
        assert!(!included.is_error, "{}", included.content);
        assert!(!included.content.contains("notes.md"));
        assert!(included.content.contains("src/keep.rs:1:needle"));

        let excluded = exec
            .grep(
                "needle",
                None,
                Some(&["*.rs".to_owned(), "!src/skip.rs".to_owned()]),
                None,
                None,
            )
            .await;
        assert!(!excluded.is_error, "{}", excluded.content);
        assert_eq!(excluded.content, "src/keep.rs:1:needle");

        let bad_glob = exec
            .grep("needle", None, Some(&["[".to_owned()]), None, None)
            .await;
        assert!(bad_glob.is_error);
        assert!(
            bad_glob.content.contains("invalid glob"),
            "{}",
            bad_glob.content
        );

        // Direct-file searches must enforce the same glob validation and exclusion rules.
        let excluded_file = exec
            .grep(
                "needle",
                Some("notes.md"),
                Some(&["*.rs".to_owned()]),
                None,
                None,
            )
            .await;
        assert!(!excluded_file.is_error, "{}", excluded_file.content);
        assert_eq!(excluded_file.content, "no matches");

        let bad_glob_file = exec
            .grep("needle", Some("notes.md"), Some(&["[".to_owned()]), None, None)
            .await;
        assert!(bad_glob_file.is_error);
        assert!(
            bad_glob_file.content.contains("invalid glob"),
            "{}",
            bad_glob_file.content
        );
    }

    #[tokio::test]
    async fn grep_overlay_upper_respects_lower_nested_gitignore() {
        let lower = TempDir::new().unwrap();
        let upper = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(lower.path().join("sub")).unwrap();
        fs::write(lower.path().join("sub/.gitignore"), "generated.tmp\n").unwrap();
        fs::write(lower.path().join("sub/kept.rs"), "needle\n").unwrap();
        fs::create_dir_all(upper.path().join("sub")).unwrap();
        fs::write(upper.path().join("sub/generated.tmp"), "needle\n").unwrap();
        fs::write(upper.path().join("sub/new.rs"), "needle\n").unwrap();

        let mut exec = ToolExecutor::new_overlay(
            lower.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: lower.path().to_path_buf(),
                upper_dir: upper.path().to_path_buf(),
                work_dir: upper.path().to_path_buf(),
                merged_dir: upper.path().to_path_buf(),
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let result = exec.grep("needle", None, None, None, None).await;
        assert!(!result.is_error, "{}", result.content);
        assert!(
            result.content.contains("sub/kept.rs:1:needle"),
            "{}",
            result.content
        );
        assert!(
            result.content.contains("sub/new.rs:1:needle"),
            "{}",
            result.content
        );
        assert!(
            !result.content.contains("generated.tmp"),
            "overlay-created file excluded by nested .gitignore must be omitted: {}",
            result.content
        );
    }

    #[tokio::test]
    async fn grep_prunes_git_metadata_even_with_whitelisting_glob_and_in_overlay() {
        let lower = TempDir::new().unwrap();
        let upper = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(lower.path().join(".git")).unwrap();
        fs::write(lower.path().join(".git/config"), "needle-git-lower\n").unwrap();
        fs::create_dir_all(lower.path().join("git~1")).unwrap();
        fs::write(lower.path().join("git~1/config"), "needle-git-alias-lower\n").unwrap();
        fs::write(lower.path().join("kept.rs"), "needle-lower\n").unwrap();
        fs::create_dir_all(upper.path().join(".git")).unwrap();
        fs::write(upper.path().join(".git/config"), "needle-git-upper\n").unwrap();
        fs::create_dir_all(upper.path().join("git~1")).unwrap();
        fs::write(upper.path().join("git~1/config"), "needle-git-alias-upper\n").unwrap();
        fs::write(upper.path().join("upper.rs"), "needle-upper\n").unwrap();

        let mut exec = ToolExecutor::new_overlay(
            lower.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: lower.path().to_path_buf(),
                upper_dir: upper.path().to_path_buf(),
                work_dir: upper.path().to_path_buf(),
                merged_dir: upper.path().to_path_buf(),
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let result = exec
            .grep(
                "needle",
                None,
                Some(&[".git/**".to_owned(), "git~1/**".to_owned(), "*.rs".to_owned()]),
                None,
                None,
            )
            .await;
        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("kept.rs:1:needle-lower"));
        assert!(result.content.contains("upper.rs:1:needle-upper"));
        assert!(
            !result.content.contains("needle-git"),
            ".git and git~1 metadata must remain excluded even when globs whitelist them: {}",
            result.content
        );
        let direct_overlay_alias = exec
            .grep("needle", Some("git~1/config"), None, None, None)
            .await;
        assert!(
            direct_overlay_alias.is_error,
            "direct overlay grep on git~1 must be rejected: {}",
            direct_overlay_alias.content
        );

        // Non-overlay direct and recursive grep must enforce the same git~1 exclusion.
        let mut plain_exec =
            ToolExecutor::new(lower.path().to_path_buf(), logs.path().to_path_buf());
        let plain_recursive = plain_exec
            .grep("needle", None, None, None, None)
            .await;
        assert!(!plain_recursive.is_error, "{}", plain_recursive.content);
        assert!(plain_recursive.content.contains("kept.rs:1:needle-lower"));
        assert!(
            !plain_recursive.content.contains("needle-git"),
            "non-overlay recursive grep must exclude git~1 alias: {}",
            plain_recursive.content
        );
        let plain_direct = plain_exec
            .grep("needle", Some("git~1/config"), None, None, None)
            .await;
        assert!(
            plain_direct.is_error,
            "non-overlay direct grep on git~1 must be rejected: {}",
            plain_direct.content
        );
    }

    #[tokio::test]
    async fn grep_uses_repo_root_globs_for_subdirectory_and_upper_ignore_rules() {
        let lower = TempDir::new().unwrap();
        let upper = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(lower.path().join("src")).unwrap();
        fs::write(lower.path().join("src/keep.rs"), "needle\n").unwrap();
        fs::write(lower.path().join("src/skip.rs"), "needle\n").unwrap();
        fs::write(upper.path().join(".ignore"), "ignored_by_upper.rs\n").unwrap();
        fs::write(upper.path().join("ignored_by_upper.rs"), "needle\n").unwrap();
        fs::write(upper.path().join("kept_by_upper.rs"), "needle\n").unwrap();

        let mut exec = ToolExecutor::new_overlay(
            lower.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: lower.path().to_path_buf(),
                upper_dir: upper.path().to_path_buf(),
                work_dir: upper.path().to_path_buf(),
                merged_dir: upper.path().to_path_buf(),
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let sub = exec
            .grep("needle", Some("src"), Some(&["!src/skip.rs".to_owned()]), None, None)
            .await;
        assert!(!sub.is_error, "{}", sub.content);
        assert!(sub.content.contains("src/keep.rs:1:needle"), "{}", sub.content);
        assert!(
            !sub.content.contains("src/skip.rs"),
            "repo-relative exclusion must apply when searching a subdirectory: {}",
            sub.content
        );

        let root = exec.grep("needle", None, None, None, None).await;
        assert!(!root.is_error, "{}", root.content);
        assert!(root.content.contains("kept_by_upper.rs:1:needle"), "{}", root.content);
        assert!(
            !root.content.contains("ignored_by_upper.rs"),
            "upper-layer .ignore must exclude upper-layer files: {}",
            root.content
        );
    }

    #[tokio::test]
    async fn grep_stops_when_cancelled() {
        let (repo, _logs, mut exec) = make_executor();
        fs::write(repo.path().join("a.rs"), "needle\n").unwrap();
        let (tx, rx) = tokio::sync::watch::channel(true);
        let outcome = exec
            .grep_with_cancel("needle", None, None, None, None, Some(rx), None)
            .await;
        drop(tx);
        assert!(outcome.is_error);
        assert!(outcome.content.contains("cancelled"), "{}", outcome.content);
    }

    #[tokio::test]
    async fn grep_rejects_outside_paths_and_invalid_arguments() {
        let (repo, _logs, mut exec) = make_executor();
        fs::write(repo.path().join("src.rs"), "needle\n").unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join(".git/config"), "needle\n").unwrap();

        let escaped = exec
            .grep("needle", Some("../outside"), None, None, None)
            .await;
        assert!(escaped.is_error);
        assert!(
            escaped.content.contains("outside the repository workspace"),
            "{}",
            escaped.content
        );

        let git = exec
            .grep("needle", Some(".git/config"), None, None, None)
            .await;
        assert!(git.is_error);
        assert!(git.content.contains(".git/"), "{}", git.content);

        let missing = exec
            .grep("needle", Some("no-such-dir"), None, None, None)
            .await;
        assert!(missing.is_error);
        assert!(
            missing.content.contains("does not exist"),
            "{}",
            missing.content
        );

        let bad_regex = exec.grep("needle(", None, None, None, None).await;
        assert!(bad_regex.is_error);
        assert!(
            bad_regex.content.contains("invalid regular expression"),
            "{}",
            bad_regex.content
        );

        let empty_pattern = exec.grep("", None, None, None, None).await;
        assert!(empty_pattern.is_error);
        assert!(empty_pattern.content.contains("pattern must not be empty"));

        let bad_offset = exec.grep("needle", None, None, None, Some(-1)).await;
        assert!(bad_offset.is_error);
        assert!(bad_offset.content.contains("offset must be >= 0"));

        let bad_max = exec.grep("needle", None, None, Some(0), None).await;
        assert!(bad_max.is_error);
        assert!(bad_max.content.contains("max_matches must be >= 1"));
    }

    #[tokio::test]
    async fn grep_json_dispatch_accepts_null_optionals_without_a_safety_screen() {
        let (repo, _logs, mut exec) = make_executor();
        fs::write(repo.path().join("a.rs"), "needle\n").unwrap();

        // The schema's nulls for the optional parameters deserialize, and a read-only worker may
        // call `grep` with an authorizer that denies everything: the search is never screened.
        let read_only = exec
            .execute_readonly_json(
                "call-grep",
                "grep",
                r#"{"pattern":"needle","path":null,"glob":null,"max_matches":null,"offset":null}"#,
                &DenyAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!read_only.is_error, "{}", read_only.content);
        assert_eq!(read_only.content, "a.rs:1:needle");

        // `path` may be omitted entirely, which searches the repository root.
        let omitted_path = exec
            .execute_json(
                "call-root",
                "grep",
                r#"{"pattern":"needle"}"#,
                &DenyAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!omitted_path.is_error, "{}", omitted_path.content);
        assert_eq!(omitted_path.content, "a.rs:1:needle");

        // Write tools stay unreachable in read-only workers.
        let denied = exec
            .execute_readonly_json(
                "call-edit",
                "edit",
                "{}",
                &DenyAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(denied.is_error);
        assert!(denied.content.contains("not permitted in scout workers"));
    }

    #[tokio::test]
    async fn grep_sees_overlay_created_and_modified_files_and_prunes_ignored_ones() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::create_dir_all(repo.path().join("deleted_dir")).unwrap();
        fs::write(repo.path().join(".gitignore"), "target\n").unwrap();
        fs::write(repo.path().join("src/keep.rs"), "fn keep() {}\n").unwrap();
        fs::write(
            repo.path().join("deleted_dir/gone.rs"),
            "needle in the deleted directory\n",
        )
        .unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src")).unwrap();
        fs::create_dir_all(upper_dir.join("deleted_dir")).unwrap();
        fs::create_dir_all(upper_dir.join("target")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        // A file the worker created, one it rewrote, an opaque directory hiding a deleted file,
        // and ignored build output in the upper layer.
        fs::write(upper_dir.join("src/added.rs"), "needle created\n").unwrap();
        fs::write(upper_dir.join("src/keep.rs"), "needle rewritten\n").unwrap();
        mark_overlay_opaque_directory(&upper_dir.join("deleted_dir")).unwrap();
        fs::write(upper_dir.join("target/build.rs"), "needle build output\n").unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let found = exec.grep("needle", None, None, None, None).await;
        assert!(!found.is_error, "{}", found.content);
        assert_eq!(
            found.content,
            "src/added.rs:1:needle created\nsrc/keep.rs:1:needle rewritten"
        );
        assert!(
            !found.content.contains("needle in the deleted directory"),
            "deleted opaque directory must not be searched: {}",
            found.content
        );
        assert!(
            !found.content.contains("needle build output"),
            "ignored build output in the upper layer must not be searched: {}",
            found.content
        );
    }

    #[test]
    fn overlay_grep_respects_global_gitignore_rules() {
        let repo = TempDir::new().unwrap();
        let upper = TempDir::new().unwrap();
        let mut global_builder = ignore::gitignore::GitignoreBuilder::new(repo.path());
        global_builder.add_line(None, "*.log").unwrap();
        let global_ignore = global_builder.build().unwrap();
        let root_ignore = ignore::gitignore::Gitignore::empty();
        let mut cache = std::collections::HashMap::new();

        assert!(is_ignored_in_overlay_repo(
            repo.path(),
            upper.path(),
            &global_ignore,
            &root_ignore,
            &mut cache,
            Path::new("src/debug.log"),
            false,
        ));
        assert!(!is_ignored_in_overlay_repo(
            repo.path(),
            upper.path(),
            &global_ignore,
            &root_ignore,
            &mut cache,
            Path::new("src/keep.rs"),
            false,
        ));
    }

    #[tokio::test]
    async fn grep_honors_upper_ignore_rules_for_lower_files() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join("masked.rs"), "needle hidden\n").unwrap();
        fs::write(repo.path().join("revealed.rs"), "needle visible\n").unwrap();
        fs::write(repo.path().join(".ignore"), "revealed.rs\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(&upper_dir).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        // Replacing `.ignore` in the upper layer hides `masked.rs` and un-hides `revealed.rs`.
        fs::write(upper_dir.join(".ignore"), "masked.rs\n").unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );
        let found = exec.grep("needle", None, None, None, None).await;
        assert!(!found.is_error, "{}", found.content);
        assert!(
            found.content.contains("revealed.rs:1:needle visible"),
            "expected upper .ignore override to reveal lower file: {}",
            found.content
        );
        assert!(
            !found.content.contains("masked.rs"),
            "expected upper .ignore rule to hide lower file: {}",
            found.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_explicit_path_resolves_overlay_before_lower_symlink() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join("original.txt"), "needle from lower target\n").unwrap();
        std::os::unix::fs::symlink(
            repo.path().join("original.txt"),
            repo.path().join("alias.txt"),
        )
        .unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(&upper_dir).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        fs::write(upper_dir.join("alias.txt"), "needle from upper file\n").unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );
        let found = exec.grep("needle", Some("alias.txt"), None, None, None).await;
        assert!(!found.is_error, "{}", found.content);
        assert!(
            found.content.contains("alias.txt:1:needle from upper file"),
            "expected upper regular file to shadow lower symlink: {}",
            found.content
        );
        assert!(
            !found.content.contains("lower target"),
            "must not follow lower symlink shadowed by upper file: {}",
            found.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_surfaces_read_error_for_explicit_file() {
        use std::os::unix::fs::PermissionsExt;
        // Root ignores mode 000 read checks, so skip when running as euid 0.
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        let unreadable = repo.path().join("secret.txt");
        fs::write(&unreadable, "needle\n").unwrap();
        fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o000)).unwrap();

        let mut exec = ToolExecutor::new(repo.path().to_path_buf(), logs.path().to_path_buf());
        let res = exec.grep("needle", Some("secret.txt"), None, None, None).await;
        let _ = fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o644));
        assert!(
            res.is_error,
            "expected read error for unreadable direct file, got: {}",
            res.content
        );
    }

    #[test]
    fn cancellable_reader_stops_unmatched_scan_after_start() {
        use std::io::Read;
        struct DelayedCancelReader {
            reads: usize,
            cancel_tx: tokio::sync::watch::Sender<bool>,
        }
        impl Read for DelayedCancelReader {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.reads += 1;
                if self.reads == 2 {
                    let _ = self.cancel_tx.send(true);
                }
                let fill = b"no matching content here\n".repeat(64);
                let n = fill.len().min(buf.len());
                buf[..n].copy_from_slice(&fill[..n]);
                Ok(n)
            }
        }
        let (tx, rx) = tokio::sync::watch::channel(false);
        let cancel = GrepCancel {
            cancel_rx: Some(rx),
            worker_terminate: None,
        };
        let mut reader = CancellableReader {
            inner: DelayedCancelReader {
                reads: 0,
                cancel_tx: tx,
            },
            cancel: &cancel,
        };
        let mut buf = [0u8; 256];
        assert!(reader.read(&mut buf).is_ok());
        assert!(reader.read(&mut buf).is_ok());
        let err = reader.read(&mut buf).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::Interrupted);
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn grep_skips_overlayfs_leaf_whiteout() {
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::write(repo.path().join("src/keep.rs"), "needle keep\n").unwrap();
        fs::write(repo.path().join("src/gone.rs"), "needle deleted\n").unwrap();
        if crate::workspace::OverlayfsBackend::is_available_for(repo.path()).is_err() {
            return;
        }
        use crate::workspace::WorkspaceBackend as _;
        let backend = crate::workspace::OverlayfsBackend;
        let ws = backend.create_branch(repo.path(), 78).unwrap();
        let mut exec = ws.tool_executor(logs.path().to_path_buf());
        let rm_out = exec
            .shell(
                "rm-leaf",
                "rm src/gone.rs",
                None,
                Some(30),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!rm_out.is_error, "rm src/gone.rs failed: {}", rm_out.content);

        let found = exec.grep("needle", None, None, None, None).await;
        assert!(!found.is_error, "{}", found.content);
        assert!(found.content.contains("src/keep.rs:1:needle keep"));
        assert!(
            !found.content.contains("needle deleted"),
            "leaf whiteout must hide deleted lower file from grep: {}",
            found.content
        );
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn grep_explicit_path_on_overlay_deleted_target_errors() {
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::create_dir_all(repo.path().join("deleted_dir")).unwrap();
        fs::write(repo.path().join("src/gone.rs"), "needle deleted\n").unwrap();
        fs::write(repo.path().join("deleted_dir/inner.rs"), "needle inner\n").unwrap();
        if crate::workspace::OverlayfsBackend::is_available_for(repo.path()).is_err() {
            return;
        }
        use crate::workspace::WorkspaceBackend as _;
        let backend = crate::workspace::OverlayfsBackend;
        let ws = backend.create_branch(repo.path(), 79).unwrap();
        let mut exec = ws.tool_executor(logs.path().to_path_buf());
        let rm_out = exec
            .shell(
                "rm-targets",
                "rm src/gone.rs && rm -rf deleted_dir",
                None,
                Some(30),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!rm_out.is_error, "rm failed: {}", rm_out.content);

        let file_res = exec.grep("needle", Some("src/gone.rs"), None, None, None).await;
        assert!(
            file_res.is_error && file_res.content.contains("does not exist"),
            "explicit grep on deleted overlay file must error: {}",
            file_res.content
        );

        let dir_res = exec.grep("needle", Some("deleted_dir"), None, None, None).await;
        assert!(
            dir_res.is_error && dir_res.content.contains("does not exist"),
            "explicit grep on deleted overlay directory must error: {}",
            dir_res.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_explicit_path_on_overlay_symlink_escape_or_git_errors() {
        let repo = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join(".git/config"), "needle git-secret\n").unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        let outside_dir = outside.path().join("ext_dir");
        fs::create_dir_all(&outside_dir).unwrap();
        let outside_file = outside_dir.join("secret.txt");
        fs::write(&outside_file, "needle outside-secret\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        std::os::unix::fs::symlink(&outside_file, upper_dir.join("src/leak.txt")).unwrap();
        std::os::unix::fs::symlink(&outside_dir, upper_dir.join("src/ext_dir")).unwrap();
        std::os::unix::fs::symlink("../../.git/config", upper_dir.join("src/gitcfg")).unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        for target in ["src/leak.txt", "src/ext_dir", "src/gitcfg"] {
            let res = exec.grep("needle", Some(target), None, None, None).await;
            assert!(
                res.is_error && res.content.contains("cannot be searched"),
                "explicit grep on {target} must error instead of reporting no matches: {}",
                res.content
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_explicit_path_on_overlay_symlink_to_lower_file_finds_matches() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::write(repo.path().join("src/target.rs"), "fn needle_hit() {}\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        std::os::unix::fs::symlink("target.rs", upper_dir.join("src/alias.rs")).unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let res = exec
            .grep("needle_hit", Some("src/alias.rs"), None, None, None)
            .await;
        assert!(!res.is_error, "unexpected error: {}", res.content);
        assert!(
            res.content.contains("src/alias.rs:1:fn needle_hit() {}"),
            "expected match via overlay symlink to lower file, got: {}",
            res.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_explicit_path_on_overlay_symlink_to_lower_dir_finds_matches() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src/real")).unwrap();
        fs::write(repo.path().join("src/real/lib.rs"), "fn dir_needle() {}\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        std::os::unix::fs::symlink("real", upper_dir.join("src/alias")).unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let res = exec
            .grep("dir_needle", Some("src/alias"), None, None, None)
            .await;
        assert!(!res.is_error, "unexpected error: {}", res.content);
        assert!(
            res.content.contains("src/alias/lib.rs:1:fn dir_needle() {}"),
            "expected match via overlay symlink to lower directory, got: {}",
            res.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_explicit_path_on_overlay_symlink_to_merged_dir_finds_both_layers() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src/real")).unwrap();
        fs::write(repo.path().join("src/real/old.rs"), "fn needle_old() {}\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src/real")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        fs::write(upper_dir.join("src/real/new.rs"), "fn needle_new() {}\n").unwrap();
        std::os::unix::fs::symlink("real", upper_dir.join("src/alias")).unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let res = exec
            .grep("needle_", Some("src/alias"), None, None, None)
            .await;
        assert!(!res.is_error, "unexpected error: {}", res.content);
        assert!(
            res.content.contains("src/alias/old.rs:1:fn needle_old() {}")
                && res.content.contains("src/alias/new.rs:1:fn needle_new() {}"),
            "expected matches from both lower and upper layers through symlink, got: {}",
            res.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_explicit_path_on_overlay_symlink_shadowing_lower_dir_follows_target() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src/item")).unwrap();
        fs::create_dir_all(repo.path().join("src/real")).unwrap();
        fs::write(repo.path().join("src/item/old.rs"), "fn needle_shadowed() {}\n").unwrap();
        fs::write(repo.path().join("src/real/new.rs"), "fn needle_target() {}\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        std::os::unix::fs::symlink("real", upper_dir.join("src/item")).unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let res = exec
            .grep("needle_", Some("src/item"), None, None, None)
            .await;
        assert!(!res.is_error, "unexpected error: {}", res.content);
        assert!(
            res.content.contains("src/item/new.rs:1:fn needle_target() {}")
                && !res.content.contains("needle_shadowed"),
            "expected symlink target matches without shadowed lower directory, got: {}",
            res.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_overlay_dir_symlink_evaluates_ignore_rules_on_target_dir() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src/real")).unwrap();
        fs::create_dir_all(repo.path().join("src/item")).unwrap();
        fs::write(repo.path().join("src/real/.gitignore"), "gen.rs\n").unwrap();
        fs::write(repo.path().join("src/real/keep.rs"), "fn needle_keep() {}\n").unwrap();
        fs::write(repo.path().join("src/real/gen.rs"), "fn needle_ignored_lower() {}\n").unwrap();
        fs::write(repo.path().join("src/item/.gitignore"), "*.rs\n").unwrap();
        fs::write(repo.path().join("src/item/old.rs"), "fn needle_shadowed() {}\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src/real")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        fs::write(upper_dir.join("src/real/gen.rs"), "fn needle_ignored_upper() {}\n").unwrap();
        fs::write(upper_dir.join("src/real/new.rs"), "fn needle_upper_keep() {}\n").unwrap();
        std::os::unix::fs::symlink("real", upper_dir.join("src/alias")).unwrap();
        std::os::unix::fs::symlink("real", upper_dir.join("src/item")).unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let alias_res = exec
            .grep("needle_", Some("src/alias"), None, None, None)
            .await;
        assert!(!alias_res.is_error, "unexpected error: {}", alias_res.content);
        assert!(
            alias_res.content.contains("src/alias/keep.rs:1:fn needle_keep() {}")
                && alias_res.content.contains("src/alias/new.rs:1:fn needle_upper_keep() {}")
                && !alias_res.content.contains("gen.rs"),
            "expected lower target-dir .gitignore to exclude upper gen.rs, got: {}",
            alias_res.content
        );

        let item_res = exec
            .grep("needle_", Some("src/item"), None, None, None)
            .await;
        assert!(!item_res.is_error, "unexpected error: {}", item_res.content);
        assert!(
            item_res.content.contains("src/item/keep.rs:1:fn needle_keep() {}")
                && item_res.content.contains("src/item/new.rs:1:fn needle_upper_keep() {}")
                && !item_res.content.contains("gen.rs")
                && !item_res.content.contains("needle_shadowed"),
            "expected shadowed dir .gitignore not to suppress target matches, got: {}",
            item_res.content
        );
    }

    #[tokio::test]
    async fn grep_read_only_overlay_ignores_upper_dir() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::create_dir_all(repo.path().join("target/sub")).unwrap();
        fs::write(repo.path().join("src/lib.rs"), "fn needle_lower() {}\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("cargo-target")).unwrap();
        fs::create_dir_all(upper_dir.join("target/sub")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        fs::write(
            upper_dir.join("cargo-target/out.txt"),
            "needle_upper_cargo\n",
        )
        .unwrap();
        fs::write(
            upper_dir.join("target/sub/out.txt"),
            "needle_upper_target\n",
        )
        .unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: true,
            },
            logs.path().to_path_buf(),
        );

        let cargo_file = exec
            .grep("needle_", Some("cargo-target/out.txt"), None, None, None)
            .await;
        assert!(
            cargo_file.is_error && cargo_file.content.contains("does not exist"),
            "expected read_only grep to ignore unmounted upper cargo-target file, got: {:?}",
            cargo_file
        );

        let target_file = exec
            .grep("needle_", Some("target/sub/out.txt"), None, None, None)
            .await;
        assert!(
            target_file.is_error && target_file.content.contains("does not exist"),
            "expected read_only grep to ignore upper target file consistently with dir walk, got: {:?}",
            target_file
        );

        let target_dir = exec
            .grep("needle_", Some("target/sub"), None, None, None)
            .await;
        assert!(
            !target_dir.is_error && target_dir.content == "no matches",
            "expected read_only grep on lower target/sub dir to report no matches, got: {:?}",
            target_dir
        );

        let lower_res = exec
            .grep("needle_", Some("src"), None, None, None)
            .await;
        assert!(
            !lower_res.is_error
                && lower_res
                    .content
                    .contains("src/lib.rs:1:fn needle_lower() {}"),
            "expected read_only grep to still read lower repo tree, got: {:?}",
            lower_res
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_dangling_overlay_dir_symlink_reports_missing() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src/item")).unwrap();
        fs::write(repo.path().join("src/item/old.rs"), "fn needle_shadowed() {}\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        std::os::unix::fs::symlink("missing", upper_dir.join("src/item")).unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let res = exec.grep("needle_", Some("src/item"), None, None, None).await;
        assert!(
            res.is_error && res.content.contains("does not exist"),
            "expected dangling overlay dir symlink to report missing path, got: {:?}",
            res
        );
    }

    #[tokio::test]
    async fn grep_walks_upper_directory_when_overlay_replaces_lower_file_with_dir() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::write(repo.path().join("src/item"), "old file content\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src/item")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        fs::write(
            upper_dir.join("src/item/child.rs"),
            "needle in replacement dir\n",
        )
        .unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let found = exec.grep("needle", Some("src/item"), None, None, None).await;
        assert!(!found.is_error, "{}", found.content);
        assert_eq!(
            found.content,
            "src/item/child.rs:1:needle in replacement dir"
        );
    }

    #[tokio::test]
    async fn edit_and_write_enforce_uniqueness_diffs_sequential_edits_and_git_rejection() {
        let (repo, _logs, mut exec) = make_executor();
        let w = exec
            .write(
                "src/lib.rs",
                "pub fn alpha() -> i32 {\n    1\n}\n\npub fn beta() -> i32 {\n    1\n}\n",
                &AllowAllAuthorizer,
            )
            .await;
        assert!(!w.is_error);

        let multi = exec
            .edit("src/lib.rs", "    1", "    2", &AllowAllAuthorizer)
            .await;
        assert!(multi.is_error);
        assert!(multi.content.contains("2") && multi.content.contains("6"));

        let zero = exec
            .edit("src/lib.rs", "pub fn alpha() -> u64", "x", &AllowAllAuthorizer)
            .await;
        assert!(zero.is_error);
        assert!(zero.content.contains("L1:"));

        let e1 = exec
            .edit(
                "src/lib.rs",
                "pub fn alpha() -> i32 {\n    1\n}",
                "pub fn alpha() -> i32 {\n    42\n}",
                &AllowAllAuthorizer,
            )
            .await;
        assert!(!e1.is_error, "{}", e1.content);
        let diff = e1.diff.as_deref().unwrap();
        assert!(diff.contains("-    1\n") && diff.contains("+    42\n"));

        let e2 = exec
            .edit(
                "src/lib.rs",
                "\npub fn beta() -> i32 {\n    1\n}\n",
                "",
                &AllowAllAuthorizer,
            )
            .await;
        assert!(!e2.is_error, "{}", e2.content);
        assert!(e2.summary.contains("(+0 -4)"), "got {}", e2.summary);
        assert_eq!(
            fs::read_to_string(repo.path().join("src/lib.rs")).unwrap(),
            "pub fn alpha() -> i32 {\n    42\n}\n"
        );

        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join(".git/config"), "[core]\n").unwrap();
        let bad_edit = exec
            .edit(".git/config", "[core]", "[hacked]", &AllowAllAuthorizer)
            .await;
        assert!(bad_edit.is_error);
        assert!(bad_edit.content.contains(".git/"));
        let bad_write = exec
            .write(".git/hooks/post-checkout", "#!/bin/sh\n", &AllowAllAuthorizer)
            .await;
        assert!(bad_write.is_error);
        assert!(bad_write.content.contains(".git/"));
    }

    #[tokio::test]
    async fn shell_supports_bashisms_strips_ansi_enforces_timeout_and_spills_with_append() {
        let (_repo, _logs, mut exec) = make_executor();

        #[cfg(unix)]
        if preferred_unix_shell().ends_with("bash") {
            let bashism = exec
                .shell(
                    "call-bash",
                    "set -o pipefail; [[ 'flare' == fl* ]] && echo bash-ok",
                    None,
                    Some(10),
                    &AllowAllAuthorizer,
                    ShellStreamHooks::default(),
                )
                .await;
            assert!(!bashism.is_error, "{}", bashism.content);
            assert!(bashism.content.contains("bash-ok"));
        }

        let color = exec
            .shell(
                "call-ansi",
                r#"printf '\033[31mhello\033[0m world\n'"#,
                None,
                Some(10),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!color.is_error, "{}", color.content);
        assert!(color.content.contains("hello world"));
        assert!(!color.content.contains('\x1b'));
        assert!(color.content.contains("[exit code: 0]"));

        let timed = exec
            .shell(
                "call-timeout",
                "sleep 10",
                None,
                Some(1),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(timed.is_error);
        assert!(timed.content.contains("timed out"));

        let (append_tx, mut append_rx) = mpsc::channel(64);
        let spill = exec
            .shell(
                "call-big",
                "awk 'BEGIN { for (i = 1; i <= 1000; i++) printf(\"line-%04d %050d\\n\", i, i) }'",
                None,
                Some(15),
                &AllowAllAuthorizer,
                ShellStreamHooks {
                    append_tx: Some(append_tx),
                    ..Default::default()
                },
            )
            .await;
        assert!(!spill.is_error, "{}", spill.content);
        let log_path = spill
            .spill_log_path
            .as_deref()
            .expect("large output must spill to session log");
        assert!(Path::new(log_path).exists());
        assert!(exec.spill_log_paths().iter().any(|p| p == log_path));
        assert!(spill.content.contains("bytes omitted, full log at"));
        assert!(spill.content.contains("line-1000"));

        let mut streamed = String::new();
        let mut chunk_count = 0usize;
        while let Some(chunk) = append_rx.recv().await {
            streamed.push_str(&chunk.text);
            chunk_count += 1;
        }
        assert!(chunk_count >= 2, "expected multiple incremental Append chunks");
        assert_eq!(streamed, spill.content);

        let read_spill = exec
            .read(log_path, Some(1), Some(5), &DenyAllAuthorizer)
            .await;
        assert!(!read_spill.is_error, "{}", read_spill.content);
        assert!(read_spill.content.contains("L1: line-0001"));
    }

    #[test]
    fn hydrate_pins_enforces_in_repo_utf8_bounds_and_auto_pins_conflicts() {
        let repo = TempDir::new().unwrap();
        let lines: String = (1..=60).map(|i| format!("fn line_{i}() {{}}\n")).collect();
        fs::write(repo.path().join("src.rs"), &lines).unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(repo.path().join("bin.dat"), b"\x00\x01\x02").unwrap();

        let res = hydrate_pins(
            repo.path(),
            &[
                CodePin {
                    path: "src.rs".into(),
                    start_line: 2,
                    end_line: 55, // honored verbatim
                    note: "core fn".into(),
                },
                CodePin {
                    path: ".git/HEAD".into(),
                    start_line: 1,
                    end_line: 1,
                    note: "must drop".into(),
                },
                CodePin {
                    path: "../outside.txt".into(),
                    start_line: 1,
                    end_line: 1,
                    note: "must drop".into(),
                },
                CodePin {
                    path: "bin.dat".into(),
                    start_line: 1,
                    end_line: 1,
                    note: "must drop".into(),
                },
            ],
        );
        assert_eq!(res.pins.len(), 1);
        assert_eq!(res.dropped, 3);
        assert_eq!(res.pins[0].start_line, 2);
        assert_eq!(res.pins[0].end_line, 55);
        assert!(res.pins[0].snippet.contains("L2: fn line_2() {}\n"));
        assert!(res.pins[0].snippet.contains("L42: fn line_42() {}\n"));
        assert!(res.pins[0].snippet.ends_with("L55: fn line_55() {}\n"));
        assert!(!res.pins[0].snippet.contains("L56:"));

        let conflict_pins = hydrate_conflict_pins(
            repo.path(),
            &[MergeConflict {
                rel_path: "src.rs".into(),
                reason: "overlap".into(),
                conflict_spans: vec![ConflictSpan {
                    start_line: 20,
                    end_line: 24,
                }],
            }],
        );
        assert_eq!(conflict_pins.len(), 1);
        assert_eq!(conflict_pins[0].start_line, 15);
        assert_eq!(conflict_pins[0].end_line, 29);
        assert!(conflict_pins[0].snippet.contains("L15: fn line_15() {}\n"));
        assert!(conflict_pins[0].snippet.contains("L29: fn line_29() {}\n"));
    }

    #[test]
    fn build_unified_diff_emits_separate_hunks_for_distant_edits() {
        let old_lines: Vec<String> = (1..=200).map(|i| format!("line {i}")).collect();
        let mut new_lines = old_lines.clone();
        new_lines[4] = "line 5 MODIFIED".into();
        new_lines[194] = "line 195 MODIFIED".into();
        let old_text = format!("{}\n", old_lines.join("\n"));
        let new_text = format!("{}\n", new_lines.join("\n"));

        let (diff, added, removed, _, _) = build_unified_diff("big.rs", &old_text, &new_text);
        assert_eq!(added, 2);
        assert_eq!(removed, 2);
        let hunk_count = diff.lines().filter(|l| l.starts_with("@@ ")).count();
        assert_eq!(hunk_count, 2, "distant edits must emit 2 separate hunks:\n{diff}");
        assert!(!diff.contains("line 100"), "unchanged interior lines must not appear in diff:\n{diff}");
        assert!(diff.contains("-line 5\n+line 5 MODIFIED\n"));
        assert!(diff.contains("-line 195\n+line 195 MODIFIED\n"));
    }

    fn minimal_png_bytes(width: u32, height: u32) -> Vec<u8> {
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        out.extend_from_slice(&13u32.to_be_bytes());
        out.extend_from_slice(b"IHDR");
        out.extend_from_slice(&width.to_be_bytes());
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
        out.extend_from_slice(&0u32.to_be_bytes()); // dummy CRC for header sniff tests
        out
    }

    #[tokio::test]
    async fn view_image_and_hydrate_image_pins_validate_format_size_git_and_external_paths() {
        let repo = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();

        let png = minimal_png_bytes(12, 34);
        fs::write(repo.path().join("shot.png"), &png).unwrap();
        fs::write(repo.path().join("notes.txt"), b"not an image").unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join(".git/secret.png"), &png).unwrap();
        let ext_path = outside.path().join("external.png");
        fs::write(&ext_path, &png).unwrap();

        let mut exec = ToolExecutor::new(repo.path().to_path_buf(), logs.path().to_path_buf())
            .with_max_image_bytes(1024);

        // In-repo PNG loads cleanly via both direct and read-only dispatch.
        let ok = exec
            .execute_readonly_json(
                "c1",
                "view_image",
                r#"{"path":"shot.png"}"#,
                &DenyAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!ok.is_error, "in-repo PNG should load without prompt: {}", ok.content);
        assert!(ok.content.contains("image/png") && ok.content.contains("12x34"));
        assert_eq!(ok.image_urls.len(), 1);
        assert!(ok.image_urls[0].starts_with("data:image/png;base64,"));

        // Non-image, .git/, and external paths (when denied) fail closed.
        let bad_fmt = exec.view_image("notes.txt", &AllowAllAuthorizer).await;
        assert!(bad_fmt.is_error && bad_fmt.image_urls.is_empty());

        let git_err = exec.view_image(".git/secret.png", &AllowAllAuthorizer).await;
        assert!(git_err.is_error && git_err.content.contains(".git/"));

        let ext_denied = exec
            .view_image(ext_path.to_str().unwrap(), &DenyAllAuthorizer)
            .await;
        assert!(ext_denied.is_error && ext_denied.image_urls.is_empty());

        let ext_allowed = exec
            .view_image(ext_path.to_str().unwrap(), &AllowAllAuthorizer)
            .await;
        assert!(!ext_allowed.is_error && ext_allowed.image_urls.len() == 1);

        // Size limit rejects oversized images.
        let mut tiny = ToolExecutor::new(repo.path().to_path_buf(), logs.path().to_path_buf())
            .with_max_image_bytes(16);
        let too_big = tiny.view_image("shot.png", &AllowAllAuthorizer).await;
        assert!(too_big.is_error && too_big.content.contains("exceeds size limit"));

        // hydrate_image_pins keeps valid unique in-repo images and drops invalid/external/.git/non-images.
        let hydrated = hydrate_image_pins(
            repo.path(),
            &[
                ImagePin {
                    path: "shot.png".into(),
                    note: "main view".into(),
                },
                ImagePin {
                    path: "./shot.png".into(),
                    note: "duplicate".into(),
                },
                ImagePin {
                    path: "notes.txt".into(),
                    note: "not image".into(),
                },
                ImagePin {
                    path: ".git/secret.png".into(),
                    note: "git".into(),
                },
                ImagePin {
                    path: ext_path.to_string_lossy().into_owned(),
                    note: "outside".into(),
                },
            ],
            1024,
        );
        assert_eq!(hydrated.pins.len(), 1);
        assert_eq!(hydrated.dropped, 3);
        assert_eq!(hydrated.pins[0].path, "shot.png");
        assert_eq!(hydrated.pins[0].width, Some(12));
        assert_eq!(hydrated.pins[0].height, Some(34));
        assert_eq!(hydrated.pins[0].data_url, ok.image_urls[0]);

        // Overlay-only images (e.g. gitignored `tests/shots/*.png` written in a worker) hydrate
        // from `upper_dir` while falling back to `repo_root` for untouched files.
        let upper = TempDir::new().unwrap();
        fs::create_dir_all(upper.path().join("tests/shots")).unwrap();
        fs::write(upper.path().join("tests/shots/midgame.png"), &png).unwrap();
        let overlay_hydrated = hydrate_image_pins_in_workspace(
            repo.path(),
            Some(upper.path()),
            &[
                ImagePin {
                    path: "tests/shots/midgame.png".into(),
                    note: "overlay-only gitignored capture".into(),
                },
                ImagePin {
                    path: "shot.png".into(),
                    note: "existing host image".into(),
                },
            ],
            1024,
        );
        assert_eq!(overlay_hydrated.dropped, 0);
        assert_eq!(overlay_hydrated.pins.len(), 2);
        assert_eq!(overlay_hydrated.pins[0].path, "tests/shots/midgame.png");
        assert_eq!(overlay_hydrated.pins[1].path, "shot.png");

        // RFC 4648 base64 sanity vectors.
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn overlay_tools_block_upper_dir_symlink_escapes_and_respect_opaque_and_whiteout_ancestors()
    {
        use std::os::unix::fs::symlink;

        let repo = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();

        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join(".git/config"), "[core]\n").unwrap();
        fs::create_dir_all(repo.path().join("subdir")).unwrap();
        fs::write(repo.path().join("subdir/old.rs"), "fn old() {}\n").unwrap();
        let secret_file = outside.path().join("secret.txt");
        fs::write(&secret_file, "top-secret-host-data\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(&upper_dir).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();

        // Symlinks in upper_dir pointing outside workspace or into `.git/` / `git~1/`.
        fs::create_dir_all(repo.path().join("git~1")).unwrap();
        fs::write(repo.path().join("git~1/config"), "[core]\n").unwrap();
        symlink(&secret_file, upper_dir.join("escape_file.txt")).unwrap();
        symlink(outside.path(), upper_dir.join("escape_dir")).unwrap();
        symlink(".git/config", upper_dir.join("git_link.txt")).unwrap();
        symlink("git~1/config", upper_dir.join("git_alias_link.txt")).unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir: upper_dir.clone(),
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        // read, view_image, edit, and write must all reject upper_dir symlink escapes without
        // reading or mutating host files outside the overlay.
        let r_file = exec
            .read("escape_file.txt", None, None, &DenyAllAuthorizer)
            .await;
        assert!(r_file.is_error, "read through upper symlink must fail");
        assert!(!r_file.content.contains("top-secret-host-data"));

        let r_dir = exec
            .read("escape_dir/secret.txt", None, None, &DenyAllAuthorizer)
            .await;
        assert!(r_dir.is_error, "read through upper dir symlink must fail");

        let r_git = exec
            .read("git_link.txt", None, None, &DenyAllAuthorizer)
            .await;
        assert!(r_git.is_error, "read through upper symlink into .git must fail");

        let r_git_alias = exec
            .read("git_alias_link.txt", None, None, &DenyAllAuthorizer)
            .await;
        assert!(
            r_git_alias.is_error,
            "read through upper symlink into git~1 must fail"
        );

        let w_git_alias = exec
            .write("git~1/hook", "blocked\n", &AllowAllAuthorizer)
            .await;
        assert!(
            w_git_alias.is_error,
            "overlay write into git~1 alias must fail"
        );
        let direct_overlay_write_err =
            resolve_overlay_write_path(&upper_dir, Path::new("git~1/hook")).unwrap_err();
        assert_eq!(
            direct_overlay_write_err.kind(),
            std::io::ErrorKind::PermissionDenied,
            "resolve_overlay_write_path must directly reject git~1 segments: {direct_overlay_write_err}"
        );
        let symlink_overlay_write_err =
            resolve_overlay_write_path(&upper_dir, Path::new("git_alias_link.txt")).unwrap_err();
        assert_eq!(
            symlink_overlay_write_err.kind(),
            std::io::ErrorKind::PermissionDenied,
            "resolve_overlay_write_path must reject symlinks targeting git~1: {symlink_overlay_write_err}"
        );
        assert!(!upper_dir.join("git~1/hook").exists());

        let v_escape = exec
            .view_image("escape_file.txt", &DenyAllAuthorizer)
            .await;
        assert!(v_escape.is_error, "view_image through upper symlink must fail");

        let e_escape = exec
            .edit(
                "escape_file.txt",
                "top-secret",
                "tampered",
                &DenyAllAuthorizer,
            )
            .await;
        assert!(e_escape.is_error, "edit through upper symlink must fail");

        let w_escape = exec
            .write("escape_file.txt", "overwritten\n", &DenyAllAuthorizer)
            .await;
        assert!(w_escape.is_error, "write through upper symlink must fail");

        let w_dir_escape = exec
            .write("escape_dir/pwned.txt", "overwritten\n", &DenyAllAuthorizer)
            .await;
        assert!(
            w_dir_escape.is_error,
            "write through upper dir symlink must fail"
        );
        assert_eq!(
            fs::read_to_string(&secret_file).unwrap(),
            "top-secret-host-data\n",
            "host file outside repo must remain untouched"
        );
        assert!(!outside.path().join("pwned.txt").exists());

        // An opaque upper directory must block lowerdir fallback (preventing deleted file
        // resurrection) while still allowing new files to be written and read inside it.
        let upper_subdir = upper_dir.join("subdir");
        fs::create_dir_all(&upper_subdir).unwrap();
        mark_overlay_opaque_directory(&upper_subdir).unwrap();
        let read_deleted = exec
            .read("subdir/old.rs", None, None, &DenyAllAuthorizer)
            .await;
        assert!(
            read_deleted.is_error,
            "read under opaque upper dir must not resurrect lowerdir subdir/old.rs"
        );
        let write_new = exec
            .write("subdir/new.rs", "fn fresh() {}\n", &DenyAllAuthorizer)
            .await;
        assert!(!write_new.is_error, "write under opaque upper dir failed: {}", write_new.content);
        let read_new = exec
            .read("subdir/new.rs", None, None, &DenyAllAuthorizer)
            .await;
        assert!(!read_new.is_error && read_new.content.contains("fn fresh()"));

        // Live overlayfs test when userns overlayfs is supported on this host: `rm -rf subdir`
        // creates an ancestor whiteout; `read`/`edit` must report deleted and `write` must
        // replace the ancestor whiteout with an opaque dir without resurrecting `subdir/old.rs`.
        if crate::workspace::OverlayfsBackend::is_available_for(repo.path()).is_ok() {
            use crate::workspace::WorkspaceBackend as _;
            let backend = crate::workspace::OverlayfsBackend;
            let ws = backend.create_branch(repo.path(), 77).unwrap();
            let mut live_exec = ws.tool_executor(logs.path().to_path_buf());
            let rm_out = live_exec
                .shell(
                    "rm-subdir",
                    "rm -rf subdir",
                    None,
                    Some(30),
                    &AllowAllAuthorizer,
                    ShellStreamHooks::default(),
                )
                .await;
            assert!(!rm_out.is_error, "rm -rf subdir failed: {}", rm_out.content);

            let read_after_rm = live_exec
                .read("subdir/old.rs", None, None, &DenyAllAuthorizer)
                .await;
            assert!(
                read_after_rm.is_error,
                "read after rm -rf subdir must not fall back to lowerdir: {}",
                read_after_rm.content
            );

            let write_after_rm = live_exec
                .write("subdir/new.rs", "fn recreated() {}\n", &DenyAllAuthorizer)
                .await;
            assert!(
                !write_after_rm.is_error,
                "write after rm -rf subdir must replace ancestor whiteout with opaque dir: {}",
                write_after_rm.content
            );

            let read_old_still_gone = live_exec
                .read("subdir/old.rs", None, None, &DenyAllAuthorizer)
                .await;
            assert!(
                read_old_still_gone.is_error,
                "subdir/old.rs must stay deleted after writing subdir/new.rs"
            );
            let read_recreated = live_exec
                .read("subdir/new.rs", None, None, &DenyAllAuthorizer)
                .await;
            assert!(!read_recreated.is_error && read_recreated.content.contains("fn recreated()"));
        }
    }

    #[tokio::test]
    async fn tool_interrupt_during_post_exit_pty_drain_does_not_fail_succeeded_shell() {
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        let mut exec = ToolExecutor::new(repo.path().to_path_buf(), logs.path().to_path_buf());

        // 1. The parent shell exits 0 while a backgrounded subshell holds the PTY open. The
        // subshell waits until the parent is reaped, reports that, and then keeps writing until
        // the test releases it, so `tool_interrupt` is set while the drain loop already holds the
        // exit status and is still reading chunks. Firing it in that window must not turn the
        // succeeded command into an error.
        //
        // `run_pty_command` breaks out of the drain once a 25ms receive timeout elapses more than
        // 120ms after it saw the exit status, so the subshell's own writes are what hold the
        // drain open. The test releases the subshell only after setting the interrupt, and the
        // subshell caps its keepalive loop and prints `tail-after-exit` only when the release file
        // exists, so a missed drain window unblocks `reader_handle.join()` and fails the assertion
        // promptly while `tail-after-exit` remains evidence that the active drain loop saw the
        // interrupt.
        //
        // The parent shell is the PTY session leader, so its exit hangs up the terminal and
        // signals the subshell. The parent therefore waits for the subshell's readiness file
        // before exiting, so the subshell installs its `HUP` ignore before the hangup arrives.
        let ready_path = repo.path().join("post-exit-drain-ready");
        let ready_arg = ready_path.to_string_lossy().into_owned();
        let release_path = repo.path().join("post-exit-drain-release");
        let release_arg = release_path.to_string_lossy().into_owned();
        let (interrupt_tx, interrupt_rx) = watch::channel(ToolInterruptSignal::default());
        let (display_tx, mut display_rx) = mpsc::unbounded_channel::<String>();
        let interrupt_sender = interrupt_tx.clone();
        let trigger_release = release_path.clone();
        let trigger_task = tokio::spawn(async move {
            let mut seen = String::new();
            while let Some(chunk) = display_rx.recv().await {
                seen.push_str(&chunk);
                if seen.contains("subshell-saw-exit") {
                    let _ = interrupt_sender.send(ToolInterruptSignal {
                        seq: 1,
                        target_steer_id: 1,
                    });
                    fs::write(&trigger_release, "release\n").unwrap();
                    break;
                }
            }
        });

        let drain_command = format!(
            "echo parent-done; ( trap '' HUP; : > '{ready_arg}'; parent=$$; \
             while kill -0 \"$parent\" 2>/dev/null; do :; done; \
             echo subshell-saw-exit; \
             i=0; while [ ! -e '{release_arg}' ] && [ \"$i\" -lt 200 ]; do echo keepalive; sleep 0.01; i=$((i + 1)); done; \
             if [ -e '{release_arg}' ]; then echo tail-after-exit; fi ) & \
             while [ ! -e '{ready_arg}' ]; do :; done; exit 0"
        );
        let drain_out = exec
            .shell(
                "drain-ok",
                &drain_command,
                None,
                Some(10),
                &AllowAllAuthorizer,
                ShellStreamHooks {
                    display_tx: Some(display_tx),
                    tool_interrupt: Some(ToolInterruptHook {
                        rx: interrupt_rx,
                        baseline_seq: 0,
                        worker_steer_cursor: 0,
                    }),
                    ..Default::default()
                },
            )
            .await;
        trigger_task.await.unwrap();
        assert!(
            !drain_out.is_error,
            "tool_interrupt during post-exit drain must not fail exit-0 command: {} | {}",
            drain_out.summary,
            drain_out.content
        );
        assert!(drain_out.content.contains("parent-done"));
        assert!(drain_out.content.contains("tail-after-exit"));
        assert!(drain_out.content.contains("[exit code: 0]"));
        assert!(!drain_out.content.contains("interrupted by user steering"));

        // 2. A command whose worker already consumed `target_steer_id` ignores the interrupt.
        let (_already_tx, already_rx) = watch::channel(ToolInterruptSignal {
            seq: 1,
            target_steer_id: 1,
        });
        let skipped_out = exec
            .shell(
                "already-steered",
                "echo already-consumed-ok",
                None,
                Some(10),
                &AllowAllAuthorizer,
                ShellStreamHooks {
                    tool_interrupt: Some(ToolInterruptHook {
                        rx: already_rx,
                        baseline_seq: 0,
                        worker_steer_cursor: 1,
                    }),
                    ..Default::default()
                },
            )
            .await;
        assert!(
            !skipped_out.is_error && skipped_out.content.contains("already-consumed-ok"),
            "sibling that already consumed steer must not be interrupted: {}",
            skipped_out.content
        );

        // 3. A still-running command whose worker has not consumed `target_steer_id` is
        // interrupted promptly.
        let (live_tx, live_rx) = watch::channel(ToolInterruptSignal::default());
        let (live_display_tx, mut live_display_rx) = mpsc::unbounded_channel::<String>();
        let live_trigger = tokio::spawn(async move {
            let mut seen = String::new();
            while let Some(chunk) = live_display_rx.recv().await {
                seen.push_str(&chunk);
                if seen.contains("running-now") {
                    let _ = live_tx.send(ToolInterruptSignal {
                        seq: 1,
                        target_steer_id: 2,
                    });
                    break;
                }
            }
        });
        let started = Instant::now();
        let interrupted_out = exec
            .shell(
                "still-running",
                "echo running-now && sleep 30",
                None,
                Some(30),
                &AllowAllAuthorizer,
                ShellStreamHooks {
                    display_tx: Some(live_display_tx),
                    tool_interrupt: Some(ToolInterruptHook {
                        rx: live_rx,
                        baseline_seq: 0,
                        worker_steer_cursor: 1,
                    }),
                    ..Default::default()
                },
            )
            .await;
        live_trigger.await.unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "active shell must be interrupted promptly"
        );
        assert!(interrupted_out.is_error);
        assert!(interrupted_out.content.contains("running-now"));
        assert!(
            interrupted_out
                .content
                .contains("interrupted by user steering")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn file_tools_preserve_filesystem_error_instead_of_git_message() {
        use std::os::unix::fs::PermissionsExt;

        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        let locked = repo.path().join("locked");
        fs::create_dir_all(&locked).unwrap();
        fs::write(locked.join("note.txt"), "hello\n").unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();

        struct RestoreMode(PathBuf);
        impl Drop for RestoreMode {
            fn drop(&mut self) {
                let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o755));
            }
        }
        let _restore = RestoreMode(locked);

        let expected_err = has_git_component(repo.path(), Path::new("locked/note.txt"))
            .unwrap_err()
            .to_string();
        let mut exec = ToolExecutor::new(repo.path().to_path_buf(), logs.path().to_path_buf());
        let outcomes = [
            (
                "view_image",
                exec.view_image("locked/note.txt", &AllowAllAuthorizer)
                    .await,
            ),
            (
                "edit",
                exec.edit("locked/note.txt", "hello", "world", &AllowAllAuthorizer)
                    .await,
            ),
            (
                "write",
                exec.write("locked/note.txt", "world\n", &AllowAllAuthorizer)
                    .await,
            ),
        ];
        for (tool_name, out) in outcomes {
            assert!(out.is_error, "{tool_name} must reject unverifiable path");
            assert!(
                !out.content.contains(".git/"),
                "{tool_name} must not misreport permission failure as .git/ access: {}",
                out.content
            );
            assert!(
                out.content.contains(&expected_err),
                "{tool_name} should preserve the exact resolver I/O error ({expected_err}), got: {}",
                out.content
            );
        }
    }
}
