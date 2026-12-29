/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Client-side session metadata storage and non-invasive Git working-tree snapshots.

use std::{
    collections::BTreeSet,
    fmt,
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Component, Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use ignore::WalkBuilder;
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{IgnoredAny, MapAccess, Visitor},
};
use sha2::{Digest, Sha256};
use thiserror::Error;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("invalid session id {0:?}")]
    InvalidSessionId(String),
    #[error("session {0:?} not found")]
    NotFound(String),
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported session layout version {version} at {path}")]
    UnsupportedLayout { path: PathBuf, version: u32 },
    #[error("corrupt session data at {path}: {reason}")]
    CorruptSession { path: PathBuf, reason: String },
    #[error("git tree restore error: {0}")]
    Git(String),
}

/// Public alias for [`StoreError`].
pub type SessionStoreError = StoreError;

/// Turn-boundary checkpoint persisted inside [`SessionRecord`] for atomic `/rewind`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnCheckpoint {
    pub turn_index: usize,
    pub continuation_id: String,
    pub git_tree_oid: Option<String>,
    pub summary: String,
    pub created_unix_ms: u64,
    pub transcript_len: usize,
    /// Prefix fingerprint of the system prompt and tool catalog active when `continuation_id` was
    /// recorded. Absent on older checkpoints; a missing or mismatched value forces a transcript
    /// rebuild on `/rewind` instead of reusing a continuation from another catalog schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_fingerprint: Option<String>,
    /// Cache salt associated with `continuation_id` on the server. Preserved when a session forks
    /// and reuses its parent's continuation; absent on older checkpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_salt: Option<String>,
    /// Verified repository file edits merged onto disk during an interrupted (cancelled or
    /// failed) turn whose transcript messages were not committed. Retained on the turn's recovery
    /// checkpoint so reopening preserves verified edit attribution until `/rewind` reverts those
    /// disk changes (truncating this checkpoint) or compaction absorbs them into a handoff ledger.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub uncommitted_modified_files: Vec<StoredFileEdit>,
}

/// Persisted assistant tool call inside [`StoredMessage`] for clean session rebuilds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Harness-verified file modification attached to a persisted tool result or compaction handoff.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredFileEdit {
    pub path: String,
    pub op: String,
}

/// Harness-recorded command execution attached to a persisted worker tool result or compaction
/// handoff.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredCommandRecord {
    pub command: String,
    pub status: String,
}

/// Harness-verified ledger snapshot attached to a persisted compaction handoff message so
/// multi-round compaction carries forward structured facts without trusting display text.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredCompactionLedger {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modified_files: Vec<StoredFileEdit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub read_files: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub commands: Vec<StoredCommandRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub user_requests: Vec<String>,
}

/// Harness-owned structured metadata persisted alongside a [`StoredMessage`] for compaction
/// attribution and multi-round ledger carry-forward. Never sent to the model; unmarked legacy
/// messages deserialize with `None`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredMessageMetadata {
    /// Verified file edits promoted to the repository by a successful `modify` tool result.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modified_files: Vec<StoredFileEdit>,
    /// Verified repository paths hydrated from disk as text or image pins on this tool result.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inspected_files: Vec<String>,
    /// Bounded command executions observed by the harness inside a `scout`, `audit`, or `modify`
    /// worker.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub executed_commands: Vec<StoredCommandRecord>,
    /// Present only on harness-generated compaction handoff messages, carrying the structured
    /// removed-step ledger from that compaction round.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction_handoff: Option<StoredCompactionLedger>,
}

impl StoredMessageMetadata {
    pub fn is_empty(&self) -> bool {
        self.modified_files.is_empty()
            && self.inspected_files.is_empty()
            && self.executed_commands.is_empty()
            && self.compaction_handoff.is_none()
    }
}

/// Fallback transcript entry persisted for recovery when an ephemeral continuation expires.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredMessage {
    pub role: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<StoredToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(default)]
    pub is_error: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub image_urls: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<StoredMessageMetadata>,
}

impl StoredMessage {
    /// Returns `true` when this message is a harness-generated compaction handoff carrying
    /// structured compaction metadata.
    pub fn is_compaction_handoff(&self) -> bool {
        self.role == "user"
            && self
                .metadata
                .as_ref()
                .is_some_and(|meta| meta.compaction_handoff.is_some())
    }
}

/// Recoverable intent recorded when a rewind publishes a shortened session before finishing the
/// matching git working-tree restore. The previous transcript log generation remains on disk until
/// the restore completes and the final manifest clears this field.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingRewind {
    pub git_tree_oid: String,
    pub previous_log_generation: u64,
}

/// Persistent client session record stored outside the workspace under XDG data storage.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionRecord {
    pub session_id: String,
    pub continuation_id: String,
    pub git_tree_oid: Option<String>,
    pub model_id: String,
    /// SHA-256 fingerprint of message 0 (system prompt) and the static session tool catalog used
    /// when `continuation_id` was created. When absent or mismatched on resume/rewind, the
    /// continuation is rebuilt from `transcript_fallback` so tool schemas and system instructions
    /// stay in sync across client upgrades and capability changes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_fingerprint: Option<String>,
    /// Cache salt associated with the live server `continuation_id`. Preserved across `fork()`
    /// while a forked session reuses its parent's continuation, and updated to `session_id`
    /// whenever a continuation is created fresh or rebuilt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_salt: Option<String>,
    pub created_unix_ms: u64,
    pub updated_unix_ms: u64,
    pub title: String,
    #[serde(default)]
    pub transcript_fallback: Vec<StoredMessage>,
    #[serde(default)]
    pub checkpoints: Vec<TurnCheckpoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_rewind: Option<PendingRewind>,
}

impl SessionRecord {
    /// Returns the known server `cache_salt` namespace owning `self.continuation_id`, or `None`
    /// when unknown (for example, a legacy session or fork created before `cache_salt` was
    /// persisted and fast-attached without rebuilding).
    pub fn known_cache_salt(&self) -> Option<&str> {
        self.cache_salt.as_deref().filter(|s| !s.is_empty())
    }

    /// Listing metadata for this record, without the fallback transcript.
    pub fn summary(&self) -> SessionSummary {
        SessionSummary {
            session_id: self.session_id.clone(),
            title: self.title.clone(),
            model_id: self.model_id.clone(),
            created_unix_ms: self.created_unix_ms,
            updated_unix_ms: self.updated_unix_ms,
            message_count: self.transcript_fallback.len(),
            user_turns: user_turn_count(&self.transcript_fallback),
        }
    }
}

/// Listing metadata for one persisted session, which is all a session picker needs from a record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSummary {
    pub session_id: String,
    pub title: String,
    pub model_id: String,
    pub created_unix_ms: u64,
    pub updated_unix_ms: u64,
    /// Fallback transcript messages the session carries.
    pub message_count: usize,
    /// User messages in the fallback transcript.
    pub user_turns: usize,
}

/// Layout version of [`ManifestEnvelope`]. A `{session_id}.json` without a `version` key is a
/// record whose transcript was stored inline, and is migrated to an enveloped manifest plus a
/// generation-named transcript log when it is first read.
const MANIFEST_VERSION: u32 = 1;

/// Envelope stored in `{session_id}.json` for versioned sessions.
///
/// Nesting metadata inside `manifest` prevents older clients that expect `SessionRecord` fields
/// at the top level from deserializing a versioned manifest as an empty inline session.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct ManifestEnvelope {
    version: u32,
    manifest: SessionManifest,
}

/// Metadata of one persisted session, stored inside [`ManifestEnvelope`] in `{session_id}.json`.
///
/// The fallback transcript and the turn checkpoints live in
/// `{session_id}.transcript.{log_generation}.jsonl`, one entry per line; `log_bytes` is the
/// committed byte length of that log when this manifest was written. Loading validates every byte
/// and entry count through `log_bytes` and ignores bytes strictly beyond `log_bytes`.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct SessionManifest {
    session_id: String,
    continuation_id: String,
    git_tree_oid: Option<String>,
    model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prefix_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cache_salt: Option<String>,
    created_unix_ms: u64,
    updated_unix_ms: u64,
    title: String,
    /// User messages in the fallback transcript.
    user_turns: usize,
    /// Recoverable rewind intent when a git restore has not yet finished.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pending_rewind: Option<PendingRewind>,
    /// Revision, active generation, counts, and committed log byte length.
    #[serde(flatten)]
    rev: SessionRevision,
}

impl SessionManifest {
    fn from_record(
        record: &SessionRecord,
        revision: u64,
        log_generation: u64,
        log_bytes: u64,
    ) -> Self {
        Self::from_record_with_user_turns(
            record,
            revision,
            log_generation,
            log_bytes,
            user_turn_count(&record.transcript_fallback),
        )
    }

    fn from_record_with_user_turns(
        record: &SessionRecord,
        revision: u64,
        log_generation: u64,
        log_bytes: u64,
        user_turns: usize,
    ) -> Self {
        Self {
            session_id: record.session_id.clone(),
            continuation_id: record.continuation_id.clone(),
            git_tree_oid: record.git_tree_oid.clone(),
            model_id: record.model_id.clone(),
            prefix_fingerprint: record.prefix_fingerprint.clone(),
            cache_salt: record.cache_salt.clone(),
            created_unix_ms: record.created_unix_ms,
            updated_unix_ms: record.updated_unix_ms,
            title: record.title.clone(),
            user_turns,
            pending_rewind: record.pending_rewind.clone(),
            rev: SessionRevision {
                revision,
                log_generation,
                log_bytes,
                message_count: record.transcript_fallback.len(),
                checkpoint_count: record.checkpoints.len(),
            },
        }
    }

    fn revision_token(&self) -> SessionRevision {
        self.rev.clone()
    }

    fn matches_delta_base(
        &self,
        expected: &SessionRevision,
        msg_base: usize,
        cp_base: usize,
    ) -> bool {
        self.rev == *expected
            && self.rev.message_count == msg_base
            && self.rev.checkpoint_count == cp_base
    }

    fn summary(&self) -> SessionSummary {
        SessionSummary {
            session_id: self.session_id.clone(),
            title: self.title.clone(),
            model_id: self.model_id.clone(),
            created_unix_ms: self.created_unix_ms,
            updated_unix_ms: self.updated_unix_ms,
            message_count: self.rev.message_count,
            user_turns: self.user_turns,
        }
    }

    fn into_record(
        self,
        transcript_fallback: Vec<StoredMessage>,
        checkpoints: Vec<TurnCheckpoint>,
    ) -> SessionRecord {
        SessionRecord {
            session_id: self.session_id,
            continuation_id: self.continuation_id,
            git_tree_oid: self.git_tree_oid,
            model_id: self.model_id,
            prefix_fingerprint: self.prefix_fingerprint,
            cache_salt: self.cache_salt,
            created_unix_ms: self.created_unix_ms,
            updated_unix_ms: self.updated_unix_ms,
            title: self.title,
            transcript_fallback,
            checkpoints,
            pending_rewind: self.pending_rewind,
        }
    }
}

fn user_turn_count(messages: &[StoredMessage]) -> usize {
    messages
        .iter()
        .filter(|message| message.role == "user")
        .count()
}

/// One line of the transcript log: either a fallback transcript message or a turn checkpoint.
/// Messages keep their relative order and checkpoints keep theirs, so the two kinds may interleave.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", content = "entry", rename_all = "snake_case")]
enum TranscriptLogEntry {
    Message(StoredMessage),
    Checkpoint(TurnCheckpoint),
}

/// Borrowed counterpart of [`TranscriptLogEntry`] for serializing an existing message or checkpoint
/// without cloning it.
#[derive(Serialize)]
struct TranscriptLogLine<'a, T: Serialize> {
    kind: &'static str,
    entry: &'a T,
}

/// Encodes the entries of a transcript log, one compact JSON line per message and per checkpoint.
fn encode_log_lines(
    messages: &[StoredMessage],
    checkpoints: &[TurnCheckpoint],
) -> Result<Vec<u8>, StoreError> {
    let mut payload = Vec::new();
    for message in messages {
        serde_json::to_writer(
            &mut payload,
            &TranscriptLogLine {
                kind: "message",
                entry: message,
            },
        )?;
        payload.push(b'\n');
    }
    for checkpoint in checkpoints {
        serde_json::to_writer(
            &mut payload,
            &TranscriptLogLine {
                kind: "checkpoint",
                entry: checkpoint,
            },
        )?;
        payload.push(b'\n');
    }
    Ok(payload)
}

/// Parses every byte in the committed prefix `bytes` strictly.
///
/// Any unterminated final line or malformed entry inside the committed span returns
/// [`StoreError::CorruptSession`] so damage inside committed history is never silently truncated.
fn fold_committed_transcript_log(
    log_path: &Path,
    bytes: &[u8],
) -> Result<(Vec<StoredMessage>, Vec<TurnCheckpoint>), StoreError> {
    let mut messages = Vec::new();
    let mut checkpoints = Vec::new();
    let mut start = 0usize;
    let mut line_no = 0usize;
    while start < bytes.len() {
        let Some(offset) = bytes[start..].iter().position(|&b| b == b'\n') else {
            return Err(StoreError::CorruptSession {
                path: log_path.to_path_buf(),
                reason: format!(
                    "unterminated JSONL entry at byte offset {start} inside committed span of {} bytes",
                    bytes.len()
                ),
            });
        };
        line_no += 1;
        let end = start + offset;
        let entry: TranscriptLogEntry = serde_json::from_slice(&bytes[start..end]).map_err(|e| {
            StoreError::CorruptSession {
                path: log_path.to_path_buf(),
                reason: format!("malformed JSONL entry at line {line_no}: {e}"),
            }
        })?;
        match entry {
            TranscriptLogEntry::Message(message) => messages.push(message),
            TranscriptLogEntry::Checkpoint(checkpoint) => checkpoints.push(checkpoint),
        }
        start = end + 1;
    }
    Ok((messages, checkpoints))
}

/// Result of inspecting the top-level JSON `"version"` key in a `{session_id}.json` file.
///
/// The streaming visitor skips every other field without materializing the transcript while keeping
/// an explicit `"version": null` distinct from an absent `"version"` key so malformed versioned
/// files never fall back to legacy migration.
enum LayoutKind {
    Legacy,
    ManifestV1,
    Unsupported(u32),
    InvalidVersion(String),
}

enum VersionField {
    Absent,
    U64(u64),
    Invalid(String),
    NonObject,
}

struct LayoutProbe(VersionField);

impl<'de> Deserialize<'de> for LayoutProbe {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ProbeVisitor;

        impl<'de> Visitor<'de> for ProbeVisitor {
            type Value = LayoutProbe;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON session object")
            }

            fn visit_bool<E>(self, _v: bool) -> Result<Self::Value, E> {
                Ok(LayoutProbe(VersionField::NonObject))
            }

            fn visit_i64<E>(self, _v: i64) -> Result<Self::Value, E> {
                Ok(LayoutProbe(VersionField::NonObject))
            }

            fn visit_u64<E>(self, _v: u64) -> Result<Self::Value, E> {
                Ok(LayoutProbe(VersionField::NonObject))
            }

            fn visit_f64<E>(self, _v: f64) -> Result<Self::Value, E> {
                Ok(LayoutProbe(VersionField::NonObject))
            }

            fn visit_str<E>(self, _v: &str) -> Result<Self::Value, E> {
                Ok(LayoutProbe(VersionField::NonObject))
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(LayoutProbe(VersionField::NonObject))
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(LayoutProbe(VersionField::NonObject))
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut version = VersionField::Absent;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "version" {
                        let raw: serde_json::Value = map.next_value()?;
                        version = match raw.as_u64() {
                            Some(n) => VersionField::U64(n),
                            None => VersionField::Invalid(raw.to_string()),
                        };
                    } else {
                        let _: IgnoredAny = map.next_value()?;
                    }
                }
                Ok(LayoutProbe(version))
            }
        }

        deserializer.deserialize_any(ProbeVisitor)
    }
}

fn classify_layout(path: &Path, bytes: &[u8]) -> Result<LayoutKind, StoreError> {
    let probe: LayoutProbe = serde_json::from_slice(bytes)?;
    match probe.0 {
        VersionField::NonObject => Err(StoreError::CorruptSession {
            path: path.to_path_buf(),
            reason: "session file root is not a JSON object".into(),
        }),
        VersionField::Absent => Ok(LayoutKind::Legacy),
        VersionField::Invalid(raw) => Ok(LayoutKind::InvalidVersion(raw)),
        VersionField::U64(version_u64) => {
            let Ok(version) = u32::try_from(version_u64) else {
                return Ok(LayoutKind::InvalidVersion(version_u64.to_string()));
            };
            if version == MANIFEST_VERSION {
                Ok(LayoutKind::ManifestV1)
            } else {
                Ok(LayoutKind::Unsupported(version))
            }
        }
    }
}

/// Compact persisted revision identity for one session's manifest and transcript log.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionRevision {
    /// Monotonically increasing revision published with every manifest write.
    revision: u64,
    /// Generation suffix identifying `{session_id}.transcript.{log_generation}.jsonl`.
    log_generation: u64,
    /// Committed byte length of the active generation's transcript log.
    log_bytes: u64,
    /// Fallback transcript messages the session carries.
    message_count: usize,
    /// Turn checkpoints the session carries.
    checkpoint_count: usize,
}

/// Process-owned advisory file lock serializing concurrent saves to the same session across
/// stores and processes.
struct SessionFileLock(File);

#[cfg(unix)]
impl Drop for SessionFileLock {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;
        let _ = unsafe { libc::flock(self.0.as_raw_fd(), libc::LOCK_UN) };
    }
}

impl SessionFileLock {
    fn acquire(lock_path: &Path) -> Result<Self, StoreError> {
        let map_io = |source| StoreError::Io {
            path: lock_path.to_path_buf(),
            source,
        };
        if let Some(parent) = lock_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(map_io)?;
        }
        #[cfg(unix)]
        let file = {
            use std::os::unix::fs::OpenOptionsExt;
            OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .mode(0o600)
                .open(lock_path)
                .map_err(map_io)?
        };
        #[cfg(not(unix))]
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_path)
            .map_err(map_io)?;
        lock_exclusive(&file).map_err(map_io)?;
        Ok(Self(file))
    }
}

#[cfg(unix)]
fn lock_exclusive(file: &File) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    loop {
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) } == 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        if err.kind() != std::io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

#[cfg(windows)]
fn lock_exclusive(file: &File) -> std::io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{LOCKFILE_EXCLUSIVE_LOCK, LockFileEx};
    use windows_sys::Win32::System::IO::OVERLAPPED;
    let mut operation: OVERLAPPED = unsafe { std::mem::zeroed() };
    if unsafe { LockFileEx(file.as_raw_handle(), LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &mut operation) }
        == 0
    {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn lock_exclusive(_file: &File) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "exclusive advisory file locking is unsupported on this platform",
    ))
}

/// Returns the current UNIX timestamp in milliseconds.
pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Generates a unique, sortable, filesystem-safe session identifier.
pub fn generate_session_id() -> String {
    let ms = now_unix_ms();
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let mut hasher = Sha256::new();
    hasher.update(ms.to_le_bytes());
    hasher.update(pid.to_le_bytes());
    hasher.update(seq.to_le_bytes());
    let digest = hasher.finalize();
    format!(
        "s-{ms:013x}-{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3]
    )
}

/// Computes the 16-hex-character repository hash key used to partition session and log directories.
pub fn repo_hash(repo_root: &Path) -> String {
    let canonical = fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    let mut hasher = Sha256::new();
    hasher.update(canonical.to_string_lossy().as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for byte in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Resolves the default user session store directory (`~/.local/share/flare-code/sessions`,
/// falling back to the system temp directory when `home` is `None`).
pub fn default_sessions_base_dir(home: Option<&Path>) -> PathBuf {
    if let Some(home) = home {
        return home
            .join(".local")
            .join("share")
            .join("flare-code")
            .join("sessions");
    }
    std::env::temp_dir().join("flare-code").join("sessions")
}

/// File-backed store for [`SessionRecord`]s scoped to one repository.
///
/// Each session is a versioned `{session_id}.json` manifest envelope holding metadata, beside a
/// generation-named `{session_id}.transcript.{log_generation}.jsonl` log holding its fallback
/// transcript and turn checkpoints, one JSON entry per line. Saves serialize per session with an
/// advisory file lock. [`SessionStore::save_session_delta`] appends only the newly added entries
/// when the on-disk manifest matches the caller-supplied [`SessionRevision`] bound to the record
/// being extended; [`SessionStore::save_session`] and conflict fallbacks write a new generation
/// log and atomically publish the manifest that selects it before removing the previous generation
/// file.
#[derive(Clone, Debug)]
pub struct SessionStore {
    repo_dir: PathBuf,
}

#[cfg(test)]
type BeforeManifestCommitHook<'a> = &'a dyn Fn(&Path) -> Result<(), StoreError>;

impl SessionStore {
    pub fn for_repo(repo_root: &Path, home: Option<&Path>) -> Self {
        Self::with_base_dir(default_sessions_base_dir(home), repo_root)
    }

    pub fn with_base_dir(base_dir: PathBuf, repo_root: &Path) -> Self {
        let hash = repo_hash(repo_root);
        Self {
            repo_dir: base_dir.join(hash),
        }
    }

    pub fn repo_dir(&self) -> &Path {
        &self.repo_dir
    }

    pub fn logs_dir(&self) -> PathBuf {
        self.repo_dir.join("logs")
    }

    fn validate_session_id(session_id: &str) -> Result<(), StoreError> {
        if session_id.is_empty()
            || session_id.len() > 128
            || !session_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(StoreError::InvalidSessionId(session_id.to_owned()));
        }
        Ok(())
    }

    fn record_path(&self, session_id: &str) -> Result<PathBuf, StoreError> {
        Self::validate_session_id(session_id)?;
        Ok(self.repo_dir.join(format!("{session_id}.json")))
    }

    fn lock_path(&self, session_id: &str) -> Result<PathBuf, StoreError> {
        Self::validate_session_id(session_id)?;
        Ok(self.repo_dir.join(format!(".{session_id}.lock")))
    }

    /// Path of the transcript log for generation `log_generation` of `session_id`.
    fn log_path(&self, session_id: &str, log_generation: u64) -> Result<PathBuf, StoreError> {
        Self::validate_session_id(session_id)?;
        Ok(self
            .repo_dir
            .join(format!("{session_id}.transcript.{log_generation}.jsonl")))
    }

    /// Writes the whole transcript log of `record` to a distinct generation filename through a
    /// temporary file and rename, leaving any previous generation intact until the manifest commits.
    /// Deliberately omits `sync_all` (unlike `tools.rs::atomic_write_file`) because the store
    /// targets interactive process-crash recovery rather than power-loss durability.
    fn write_generation_log(
        &self,
        session_id: &str,
        log_generation: u64,
        record: &SessionRecord,
    ) -> Result<(PathBuf, u64), StoreError> {
        let log_path = self.log_path(session_id, log_generation)?;
        let payload = encode_log_lines(&record.transcript_fallback, &record.checkpoints)?;
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = self.repo_dir.join(format!(
            ".tmp-{}-{}-{seq}.jsonl",
            session_id,
            std::process::id()
        ));
        let write_result = (|| -> std::io::Result<()> {
            let mut file = File::create(&tmp_path)?;
            file.write_all(&payload)?;
            fs::rename(&tmp_path, &log_path)?;
            Ok(())
        })();
        if let Err(source) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(StoreError::Io {
                path: log_path,
                source,
            });
        }
        Ok((log_path, payload.len() as u64))
    }

    /// Appends `payload` to the transcript log at `log_path`.
    fn append_log(&self, log_path: &Path, payload: &[u8]) -> Result<(), StoreError> {
        let mut file = File::options()
            .append(true)
            .open(log_path)
            .map_err(|source| StoreError::Io {
                path: log_path.to_path_buf(),
                source,
            })?;
        file.write_all(payload).map_err(|source| StoreError::Io {
            path: log_path.to_path_buf(),
            source,
        })
    }

    /// Writes `manifest` inside a versioned [`ManifestEnvelope`] as `{session_id}.json` through a
    /// temporary file and rename.
    fn write_manifest(
        &self,
        manifest_path: &Path,
        manifest: &SessionManifest,
    ) -> Result<(), StoreError> {
        let envelope = ManifestEnvelope {
            version: MANIFEST_VERSION,
            manifest: manifest.clone(),
        };
        let payload = serde_json::to_vec(&envelope)?;
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = self.repo_dir.join(format!(
            ".tmp-{}-{}-{seq}.json",
            manifest.session_id,
            std::process::id()
        ));
        let write_result = (|| -> std::io::Result<()> {
            let mut file = File::create(&tmp_path)?;
            file.write_all(&payload)?;
            file.write_all(b"\n")?;
            fs::rename(&tmp_path, manifest_path)?;
            Ok(())
        })();
        if let Err(source) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(StoreError::Io {
                path: manifest_path.to_path_buf(),
                source,
            });
        }
        Ok(())
    }

    fn rollback_pending_write(
        new_generation_path: Option<&Path>,
        append_rollback: Option<&(PathBuf, u64)>,
    ) {
        if let Some(new_path) = new_generation_path {
            let _ = fs::remove_file(new_path);
        } else if let Some((log_path, base_bytes)) = append_rollback
            && let Ok(file) = File::options().write(true).open(log_path)
        {
            let _ = file.set_len(*base_bytes);
        }
    }

    /// Reads the current on-disk v1 manifest envelope, if one exists and is valid.
    fn read_current_manifest(
        &self,
        manifest_path: &Path,
        expected_session_id: &str,
    ) -> Result<Option<SessionManifest>, StoreError> {
        let bytes = match fs::read(manifest_path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(source) => {
                return Err(StoreError::Io {
                    path: manifest_path.to_path_buf(),
                    source,
                });
            }
        };
        match classify_layout(manifest_path, &bytes)? {
            LayoutKind::ManifestV1 => {
                let envelope: ManifestEnvelope = serde_json::from_slice(&bytes)?;
                if envelope.manifest.session_id != expected_session_id {
                    return Err(StoreError::CorruptSession {
                        path: manifest_path.to_path_buf(),
                        reason: format!(
                            "manifest session_id {:?} does not match filename {:?}",
                            envelope.manifest.session_id, expected_session_id
                        ),
                    });
                }
                Ok(Some(envelope.manifest))
            }
            LayoutKind::Legacy => Ok(None),
            LayoutKind::Unsupported(version) => Err(StoreError::UnsupportedLayout {
                path: manifest_path.to_path_buf(),
                version,
            }),
            LayoutKind::InvalidVersion(raw) => Err(StoreError::CorruptSession {
                path: manifest_path.to_path_buf(),
                reason: format!("invalid manifest version {raw}"),
            }),
        }
    }

    /// Internal save implementation executed while holding the per-session advisory file lock.
    ///
    /// When `delta` is `Some((Some(expected), message_base, checkpoint_base))` and the on-disk
    /// manifest matches `expected`, only entries from those bases onward are encoded and appended
    /// to the active generation log. Otherwise, a full log is written to a fresh generation
    /// filename, the manifest is atomically renamed to select it, and the old generation log is
    /// removed best-effort only after the manifest commits.
    fn save_locked(
        &self,
        record: &SessionRecord,
        delta: Option<(Option<&SessionRevision>, usize, usize)>,
        #[cfg(test)] before_manifest_commit: Option<BeforeManifestCommitHook<'_>>,
    ) -> Result<(PathBuf, SessionRevision), StoreError> {
        let manifest_path = self.record_path(&record.session_id)?;
        let lock_path = self.lock_path(&record.session_id)?;
        fs::create_dir_all(&self.repo_dir).map_err(|source| StoreError::Io {
            path: self.repo_dir.clone(),
            source,
        })?;
        let _lock = SessionFileLock::acquire(&lock_path)?;

        let current = self.read_current_manifest(&manifest_path, &record.session_id)?;
        let next_revision = current
            .as_ref()
            .map_or(1, |m| m.rev.revision.saturating_add(1));

        let try_append = delta.and_then(|(expected, msg_base, cp_base)| {
            let cur = current.as_ref()?;
            let known = expected?;
            if !cur.matches_delta_base(known, msg_base, cp_base)
                || record.transcript_fallback.len() < msg_base
                || record.checkpoints.len() < cp_base
            {
                return None;
            }
            let log_path = self.log_path(&record.session_id, cur.rev.log_generation).ok()?;
            let on_disk = fs::metadata(&log_path).ok()?.len();
            if on_disk != cur.rev.log_bytes {
                return None;
            }
            Some((
                cur.rev.log_generation,
                cur.rev.log_bytes,
                cur.user_turns,
                log_path,
                msg_base,
                cp_base,
            ))
        });

        let (
            old_generation_to_remove,
            new_generation_path,
            append_rollback,
            log_generation,
            log_bytes,
            appended_user_turns,
        ) = if let Some((generation, base_bytes, base_user_turns, log_path, msg_base, cp_base)) =
            try_append
        {
            let new_messages = &record.transcript_fallback[msg_base..];
            let payload = encode_log_lines(new_messages, &record.checkpoints[cp_base..])?;
            let appended = if payload.is_empty() {
                Ok(())
            } else {
                self.append_log(&log_path, &payload)
            };
            match appended {
                Ok(()) => (
                    None,
                    None,
                    (!payload.is_empty()).then_some((log_path, base_bytes)),
                    generation,
                    base_bytes + payload.len() as u64,
                    Some(base_user_turns + user_turn_count(new_messages)),
                ),
                Err(_) => {
                    let new_gen = generation.saturating_add(1);
                    let (new_path, bytes) =
                        self.write_generation_log(&record.session_id, new_gen, record)?;
                    (Some(generation), Some(new_path), None, new_gen, bytes, None)
                }
            }
        } else {
            let prev_gen = current.as_ref().map(|m| m.rev.log_generation);
            let new_gen = prev_gen.map_or(1, |g| g.saturating_add(1));
            let (new_path, bytes) =
                self.write_generation_log(&record.session_id, new_gen, record)?;
            (prev_gen, Some(new_path), None, new_gen, bytes, None)
        };

        #[cfg(test)]
        if let Some(hook) = before_manifest_commit
            && let Err(err) = hook(&manifest_path)
        {
            Self::rollback_pending_write(new_generation_path.as_deref(), append_rollback.as_ref());
            return Err(err);
        }

        let manifest = match appended_user_turns {
            Some(user_turns) => SessionManifest::from_record_with_user_turns(
                record,
                next_revision,
                log_generation,
                log_bytes,
                user_turns,
            ),
            None => SessionManifest::from_record(record, next_revision, log_generation, log_bytes),
        };
        if let Err(err) = self.write_manifest(&manifest_path, &manifest) {
            Self::rollback_pending_write(new_generation_path.as_deref(), append_rollback.as_ref());
            return Err(err);
        }
        let revision = manifest.revision_token();

        if let Some(old_gen) = old_generation_to_remove
            && let Ok(old_path) = self.log_path(&record.session_id, old_gen)
        {
            let _ = fs::remove_file(old_path);
        }

        Ok((manifest_path, revision))
    }

    /// Persists `record` as its versioned manifest envelope plus a new generation-named transcript
    /// log, and returns the manifest path.
    ///
    /// Use [`SessionStore::save_session_delta`] for ordinary turn appends whose prefix matches the
    /// [`SessionRevision`] bound to the loaded record. `save_session` writes a full replacement log
    /// under a new generation filename, atomically publishes the manifest selecting it, and removes
    /// the previous generation log only afterward.
    pub fn save_session(&self, record: &SessionRecord) -> Result<PathBuf, StoreError> {
        let (path, _) = self.save_session_with_revision(record)?;
        Ok(path)
    }

    /// Same as [`SessionStore::save_session`], returning the persisted [`SessionRevision`] token
    /// bound to the written record.
    pub fn save_session_with_revision(
        &self,
        record: &SessionRecord,
    ) -> Result<(PathBuf, SessionRevision), StoreError> {
        let (path, revision) = self.save_locked(
            record,
            None,
            #[cfg(test)]
            None,
        )?;
        Ok((path, revision))
    }

    /// Writes `record` to a new log generation and commits the manifest with a `pending_rewind`
    /// intent while retaining the previous generation log on disk.
    ///
    /// Call [`SessionStore::commit_staged_rewind`] after `restore_git_tree_oid` succeeds to clear
    /// `pending_rewind` and remove the previous generation log. If the process exits between these
    /// two steps, reopening observes `pending_rewind` and can finish restoring the working tree.
    pub fn save_session_staged_rewind(
        &self,
        record: &SessionRecord,
        target_git_tree_oid: &str,
    ) -> Result<(PathBuf, SessionRevision, Option<u64>), StoreError> {
        let manifest_path = self.record_path(&record.session_id)?;
        let lock_path = self.lock_path(&record.session_id)?;
        fs::create_dir_all(&self.repo_dir).map_err(|source| StoreError::Io {
            path: self.repo_dir.clone(),
            source,
        })?;
        let _lock = SessionFileLock::acquire(&lock_path)?;

        let current = self.read_current_manifest(&manifest_path, &record.session_id)?;
        let next_revision = current
            .as_ref()
            .map_or(1, |m| m.rev.revision.saturating_add(1));
        let prev_gen = current.as_ref().map(|m| m.rev.log_generation);
        let new_gen = prev_gen.map_or(1, |g| g.saturating_add(1));
        let (new_path, bytes) =
            self.write_generation_log(&record.session_id, new_gen, record)?;

        let mut staged = record.clone();
        staged.pending_rewind = prev_gen.map(|previous_log_generation| PendingRewind {
            git_tree_oid: target_git_tree_oid.to_owned(),
            previous_log_generation,
        });
        let manifest = SessionManifest::from_record(&staged, next_revision, new_gen, bytes);
        if let Err(err) = self.write_manifest(&manifest_path, &manifest) {
            Self::rollback_pending_write(Some(&new_path), None);
            return Err(err);
        }
        Ok((manifest_path, manifest.revision_token(), prev_gen))
    }

    /// Clears `pending_rewind` after a staged git restore completes and removes the retained
    /// previous generation log best-effort.
    pub fn commit_staged_rewind(
        &self,
        record: &SessionRecord,
        previous_log_generation: Option<u64>,
    ) -> Result<(PathBuf, SessionRevision), StoreError> {
        let mut finalized = record.clone();
        finalized.pending_rewind = None;
        let saved = self.save_locked(
            &finalized,
            None,
            #[cfg(test)]
            None,
        )?;
        if let Some(old_gen) = previous_log_generation
            && let Ok(old_path) = self.log_path(&record.session_id, old_gen)
        {
            let _ = fs::remove_file(old_path);
        }
        Ok(saved)
    }

    /// Appends only entries at or after `(message_base, checkpoint_base)` when the on-disk manifest
    /// and active generation log still match `expected`.
    ///
    /// When `expected` is `None` or the on-disk revision differs (for example after a concurrent
    /// writer, another snapshot saved through a cloned store handle, or a crash leaving uncommitted
    /// bytes), this falls back to writing a complete new generation log and publishing a new
    /// manifest revision so a manifest never references another writer's entries.
    pub fn save_session_delta(
        &self,
        record: &SessionRecord,
        expected: Option<&SessionRevision>,
        message_base: usize,
        checkpoint_base: usize,
    ) -> Result<(PathBuf, SessionRevision), StoreError> {
        self.save_locked(
            record,
            Some((expected, message_base, checkpoint_base)),
            #[cfg(test)]
            None,
        )
    }

    /// Loads one persisted [`SessionRecord`] by `session_id`, validating every byte and entry count
    /// inside the committed prefix `..manifest.log_bytes` and ignoring bytes strictly beyond it.
    ///
    /// A `{session_id}.json` without a `version` key is a legacy inline record and is migrated to
    /// an enveloped manifest plus generation-named transcript log only when its embedded
    /// `session_id` matches the requested filename stem.
    pub fn load_session(&self, session_id: &str) -> Result<SessionRecord, StoreError> {
        let (record, _) = self.load_session_with_revision(session_id)?;
        Ok(record)
    }

    /// Loads one persisted [`SessionRecord`] together with the [`SessionRevision`] token bound to
    /// that exact record snapshot.
    ///
    /// Returns `None` for the revision token when uncommitted trailing bytes existed beyond
    /// `manifest.log_bytes` or when a concurrent writer migrated a legacy file before this call
    /// acquired the migration lock, forcing the caller's next delta save to write a full new
    /// generation.
    pub fn load_session_with_revision(
        &self,
        session_id: &str,
    ) -> Result<(SessionRecord, Option<SessionRevision>), StoreError> {
        const MAX_GENERATION_RETRIES: usize = 8;
        let manifest_path = self.record_path(session_id)?;
        let mut last_missing_generation: Option<(u64, u64, u64)> = None;

        for attempt in 0..=MAX_GENERATION_RETRIES {
            let bytes = match fs::read(&manifest_path) {
                Ok(bytes) => bytes,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    return Err(StoreError::NotFound(session_id.to_owned()));
                }
                Err(source) => {
                    return Err(StoreError::Io {
                        path: manifest_path,
                        source,
                    });
                }
            };
            match classify_layout(&manifest_path, &bytes)? {
                LayoutKind::ManifestV1 => {
                    let envelope: ManifestEnvelope = serde_json::from_slice(&bytes)?;
                    let manifest = envelope.manifest;
                    if manifest.session_id != session_id {
                        return Err(StoreError::CorruptSession {
                            path: manifest_path,
                            reason: format!(
                                "manifest session_id {:?} does not match requested session {:?}",
                                manifest.session_id, session_id
                            ),
                        });
                    }
                    let log_path = self.log_path(session_id, manifest.rev.log_generation)?;
                    let log = match fs::read(&log_path) {
                        Ok(log) => log,
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                            if manifest.rev.log_bytes == 0
                                && manifest.rev.message_count == 0
                                && manifest.rev.checkpoint_count == 0
                            {
                                Vec::new()
                            } else {
                                let identity = (
                                    manifest.rev.revision,
                                    manifest.rev.log_generation,
                                    manifest.rev.log_bytes,
                                );
                                // If a writer replaced the manifest and retired the old generation
                                // between reading the manifest and opening its log, retry against
                                // the new manifest. Report corruption only when the manifest still
                                // selects the same missing generation.
                                if attempt < MAX_GENERATION_RETRIES
                                    && last_missing_generation != Some(identity)
                                    && let Ok(Some(current)) =
                                        self.read_current_manifest(&manifest_path, session_id)
                                    && (
                                        current.rev.revision,
                                        current.rev.log_generation,
                                        current.rev.log_bytes,
                                    ) != identity
                                {
                                    last_missing_generation = Some(identity);
                                    continue;
                                }
                                return Err(StoreError::CorruptSession {
                                    path: log_path,
                                    reason: format!(
                                        "missing transcript log for committed span of {} bytes",
                                        manifest.rev.log_bytes
                                    ),
                                });
                            }
                        }
                        Err(source) => {
                            return Err(StoreError::Io {
                                path: log_path,
                                source,
                            });
                        }
                    };
                    if (log.len() as u64) < manifest.rev.log_bytes {
                        return Err(StoreError::CorruptSession {
                            path: log_path,
                            reason: format!(
                                "transcript log is {} bytes, shorter than committed {} bytes",
                                log.len(),
                                manifest.rev.log_bytes
                            ),
                        });
                    }
                    let committed_len = manifest.rev.log_bytes as usize;
                    let (transcript_fallback, checkpoints) =
                        fold_committed_transcript_log(&log_path, &log[..committed_len])?;
                    if transcript_fallback.len() != manifest.rev.message_count {
                        return Err(StoreError::CorruptSession {
                            path: log_path,
                            reason: format!(
                                "manifest expects {} messages, transcript log contains {}",
                                manifest.rev.message_count,
                                transcript_fallback.len()
                            ),
                        });
                    }
                    if checkpoints.len() != manifest.rev.checkpoint_count {
                        return Err(StoreError::CorruptSession {
                            path: log_path,
                            reason: format!(
                                "manifest expects {} checkpoints, transcript log contains {}",
                                manifest.rev.checkpoint_count,
                                checkpoints.len()
                            ),
                        });
                    }
                    let actual_user_turns = user_turn_count(&transcript_fallback);
                    if actual_user_turns != manifest.user_turns {
                        return Err(StoreError::CorruptSession {
                            path: log_path,
                            reason: format!(
                                "manifest expects {} user turns, transcript log contains {}",
                                manifest.user_turns, actual_user_turns
                            ),
                        });
                    }
                    let revision = manifest.revision_token();
                    let record = manifest.into_record(transcript_fallback, checkpoints);
                    let rev_opt = ((log.len() as u64) == revision.log_bytes).then_some(revision);
                    return Ok((record, rev_opt));
                }
                LayoutKind::Unsupported(version) => {
                    return Err(StoreError::UnsupportedLayout {
                        path: manifest_path,
                        version,
                    });
                }
                LayoutKind::InvalidVersion(raw) => {
                    return Err(StoreError::CorruptSession {
                        path: manifest_path,
                        reason: format!("invalid manifest version {raw}"),
                    });
                }
                LayoutKind::Legacy => {
                    let record: SessionRecord = serde_json::from_slice(&bytes)?;
                    if record.session_id != session_id {
                        return Err(StoreError::CorruptSession {
                            path: manifest_path,
                            reason: format!(
                                "legacy session_id {:?} does not match requested session {:?}",
                                record.session_id, session_id
                            ),
                        });
                    }
                    let migrated_rev = match self.migrate_record(session_id, &record) {
                        Ok(rev) => rev,
                        Err(err) if is_read_only_store_error(&err) => None,
                        Err(err) => return Err(err),
                    };
                    return Ok((record, migrated_rev));
                }
            }
        }
        unreachable!("load_session_with_revision loop always returns on the final attempt")
    }

    /// Rewrites a validated legacy inline record at `{file_stem}.json` as a versioned manifest
    /// envelope plus generation-named transcript log under the session lock.
    ///
    /// Returns `Ok(Some(revision))` only when this call performed the migration itself; returns
    /// `Ok(None)` if a manifest already existed when the lock was acquired so callers never bind
    /// another writer's revision token to a locally loaded legacy record.
    fn migrate_record(
        &self,
        file_stem: &str,
        record: &SessionRecord,
    ) -> Result<Option<SessionRevision>, StoreError> {
        if record.session_id != file_stem {
            return Err(StoreError::CorruptSession {
                path: self.repo_dir.join(format!("{file_stem}.json")),
                reason: format!(
                    "legacy session_id {:?} does not match filename {:?}",
                    record.session_id, file_stem
                ),
            });
        }
        let manifest_path = self.record_path(file_stem)?;
        let lock_path = self.lock_path(file_stem)?;
        fs::create_dir_all(&self.repo_dir).map_err(|source| StoreError::Io {
            path: self.repo_dir.clone(),
            source,
        })?;
        let _lock = SessionFileLock::acquire(&lock_path)?;
        // Re-check under the lock so a concurrent migration or save is never overwritten.
        if self.read_current_manifest(&manifest_path, file_stem)?.is_some() {
            return Ok(None);
        }
        let (log_path, log_bytes) = self.write_generation_log(file_stem, 1, record)?;
        let manifest = SessionManifest::from_record(record, 1, 1, log_bytes);
        if let Err(err) = self.write_manifest(&manifest_path, &manifest) {
            let _ = fs::remove_file(&log_path);
            return Err(err);
        }
        Ok(Some(manifest.revision_token()))
    }

    /// Lists persisted sessions for this repository sorted newest-first by `updated_unix_ms`.
    ///
    /// Each session is described by its manifest alone, so listing cost follows the number of
    /// sessions rather than the size of their transcripts. A `{session_id}.json` without a
    /// `version` key whose embedded `session_id` matches the filename stem is migrated once and
    /// listed; versioned manifests with an unknown or invalid version, malformed schema, or
    /// mismatched `session_id` are skipped without touching any transcript log.
    pub fn list_sessions(&self) -> Result<Vec<SessionSummary>, StoreError> {
        let entries = match fs::read_dir(&self.repo_dir) {
            Ok(entries) => entries,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(source) => {
                return Err(StoreError::Io {
                    path: self.repo_dir.clone(),
                    source,
                });
            }
        };
        let mut manifests: Vec<(String, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.starts_with('.') || !name.ends_with(".json") {
                continue;
            }
            let stem = &name[..name.len() - ".json".len()];
            if Self::validate_session_id(stem).is_err() {
                continue;
            }
            manifests.push((stem.to_owned(), path));
        }
        let mut sessions = Vec::with_capacity(manifests.len());
        let mut migrate_enabled = true;
        for (stem, path) in manifests {
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            let Ok(layout) = classify_layout(&path, &bytes) else {
                continue;
            };
            match layout {
                LayoutKind::ManifestV1 => {
                    if let Ok(envelope) = serde_json::from_slice::<ManifestEnvelope>(&bytes)
                        && envelope.manifest.session_id == stem
                    {
                        sessions.push(envelope.manifest.summary());
                    }
                }
                LayoutKind::Unsupported(_) | LayoutKind::InvalidVersion(_) => {}
                LayoutKind::Legacy => {
                    let Ok(record) = serde_json::from_slice::<SessionRecord>(&bytes) else {
                        continue;
                    };
                    if record.session_id != stem {
                        continue;
                    }
                    if migrate_enabled
                        && let Err(err) = self.migrate_record(&stem, &record)
                        && is_read_only_store_error(&err)
                    {
                        migrate_enabled = false;
                    }
                    sessions.push(record.summary());
                }
            }
        }
        sessions.sort_by(|a, b| {
            b.updated_unix_ms
                .cmp(&a.updated_unix_ms)
                .then_with(|| b.session_id.cmp(&a.session_id))
        });
        Ok(sessions)
    }
}

struct TempIndexGuard(PathBuf);

fn is_read_only_store_error(err: &StoreError) -> bool {
    matches!(
        err,
        StoreError::Io { source, .. }
            if matches!(
                source.kind(),
                std::io::ErrorKind::PermissionDenied
                    | std::io::ErrorKind::ReadOnlyFilesystem
                    | std::io::ErrorKind::Unsupported
            )
    )
}

impl Drop for TempIndexGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        let mut lock = self.0.as_os_str().to_os_string();
        lock.push(".lock");
        let _ = fs::remove_file(PathBuf::from(lock));
    }
}

/// Captures a Git tree OID representing the current working tree using a private temporary
/// `GIT_INDEX_FILE` so the repository's `.git/index` is never modified.
pub fn capture_git_tree_oid(repo_root: &Path) -> Option<String> {
    let check = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args([
            "rev-parse",
            "--is-inside-work-tree",
            "--show-toplevel",
            "--git-path",
            "index",
        ])
        .output()
        .ok()?;
    if !check.status.success() {
        return None;
    }
    let stdout = std::str::from_utf8(&check.stdout).ok()?;
    let mut lines = stdout.lines();
    if lines.next()? != "true" {
        return None;
    }
    let toplevel = PathBuf::from(lines.next()?);
    let index = repo_root.join(lines.next()?);
    if lines.next().is_some() {
        return None;
    }

    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_index = std::env::temp_dir().join(format!(
        "flare-code-git-index-{}-{}-{seq}",
        std::process::id(),
        now_unix_ms()
    ));
    let _guard = TempIndexGuard(tmp_index.clone());

    let private_git = |args: &[&str]| {
        Command::new("git")
            .arg("-C")
            .arg(repo_root)
            .env("GIT_INDEX_FILE", &tmp_index)
            .args(["-c", "core.sparseCheckout=false"])
            .args(args)
            .output()
            .ok()
    };
    // Seed entries without stat caches or assume-unchanged/skip-worktree flags so `git add -A`
    // rehashes every tracked-but-ignored file on disk without reading stale index state or
    // touching the repository's real index.
    if index.try_exists().ok()? {
        let ls_out = Command::new("git")
            .arg("-C")
            .arg(repo_root)
            .args(["ls-files", "-s", "-z", "--full-name", ":/"])
            .output()
            .ok()?;
        if !ls_out.status.success() {
            return None;
        }
        let mut seen = BTreeSet::new();
        let mut seed_input = Vec::new();
        for record in ls_out.stdout.split(|&b| b == 0) {
            if record.is_empty() {
                continue;
            }
            let tab = record.iter().position(|&b| b == b'\t')?;
            let header = std::str::from_utf8(&record[..tab]).ok()?;
            let mut parts = header.split_ascii_whitespace();
            let mode = parts.next()?;
            let oid = parts.next()?;
            let path_bytes = &record[tab + 1..];
            let path_str = std::str::from_utf8(path_bytes).ok()?;
            if !seen.insert(path_str) {
                continue;
            }
            let Ok(meta) = fs::symlink_metadata(toplevel.join(path_str)) else {
                continue;
            };
            if mode == "160000" && !meta.is_dir() {
                continue;
            }
            seed_input.extend_from_slice(mode.as_bytes());
            seed_input.push(b' ');
            seed_input.extend_from_slice(oid.as_bytes());
            seed_input.extend_from_slice(b" 0\t");
            seed_input.extend_from_slice(path_bytes);
            seed_input.push(0);
        }
        if !seed_input.is_empty()
            && !run_git_with_stdin(
                repo_root,
                &tmp_index,
                &["-c", "core.sparseCheckout=false", "update-index", "-z", "--index-info"],
                &seed_input,
            )
            .ok()?
            .success()
        {
            return None;
        }
    } else if !private_git(&["read-tree", "HEAD"])?.status.success() {
        // Only an unborn HEAD permits starting with an empty index.
        let head = private_git(&["rev-parse", "--verify", "--quiet", "HEAD"])?;
        if head.status.code() != Some(1) {
            return None;
        }
    }

    if !private_git(&["add", "-A"])?.status.success() {
        return None;
    }
    let tree_out = private_git(&["write-tree"])?;
    if !tree_out.status.success() {
        return None;
    }

    let oid = String::from_utf8_lossy(&tree_out.stdout).trim().to_owned();
    if is_valid_git_oid(&oid) {
        Some(oid)
    } else {
        None
    }
}

fn run_git_with_stdin(
    repo_root: &Path,
    tmp_index: &Path,
    args: &[&str],
    input: &[u8],
) -> std::io::Result<std::process::ExitStatus> {
    let mut child = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .env("GIT_INDEX_FILE", tmp_index)
        .args(args)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()?;
    let write_res = if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(input)
    } else {
        Ok(())
    };
    let status = child.wait();
    write_res?;
    status
}

pub(crate) fn is_valid_git_oid(oid: &str) -> bool {
    (oid.len() == 40 || oid.len() == 64) && oid.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_protected_workspace_path(rel: &str) -> bool {
    let path = Path::new(rel);
    for (idx, component) in path.components().enumerate() {
        match component {
            Component::Normal(seg) => {
                if seg.eq_ignore_ascii_case(".git") {
                    return true;
                }
                if idx == 0 && seg == "target" {
                    return true;
                }
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return true,
            Component::CurDir => {}
        }
    }
    false
}

fn prune_empty_parent_dirs(repo_root: &Path, start_dir: Option<&Path>) {
    let mut cur = start_dir;
    while let Some(dir) = cur {
        if dir == repo_root {
            break;
        }
        let Ok(rel) = dir.strip_prefix(repo_root) else {
            break;
        };
        if is_protected_workspace_path(&rel.to_string_lossy()) {
            break;
        }
        match fs::remove_dir(dir) {
            Ok(()) => cur = dir.parent(),
            Err(_) => break,
        }
    }
}

fn has_git_marker(dir: &Path) -> std::io::Result<bool> {
    match fs::symlink_metadata(dir.join(".git")) {
        Ok(_) => Ok(true),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err),
    }
}

fn collect_visible_workspace_files(repo_root: &Path) -> Vec<String> {
    let mut files = BTreeSet::new();
    let mut builder = WalkBuilder::new(repo_root);
    builder
        .hidden(false)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .ignore(true)
        .parents(true)
        .require_git(false)
        .filter_entry(|entry| {
            let name = entry.file_name().to_string_lossy();
            if name == ".git" {
                return false;
            }
            if entry.depth() > 0 && entry.file_type().is_some_and(|ft| ft.is_dir()) {
                return name != "target" && matches!(has_git_marker(entry.path()), Ok(false));
            }
            true
        });

    for entry in builder.build().flatten() {
        if !entry
            .file_type()
            .is_some_and(|ft| ft.is_file() || ft.is_symlink())
        {
            continue;
        }
        let Ok(rel) = entry.path().strip_prefix(repo_root) else {
            continue;
        };
        let mut parts = Vec::new();
        let mut valid = true;
        for component in rel.components() {
            match component {
                Component::CurDir => {}
                Component::Normal(seg) => {
                    if let Some(s) = seg.to_str() {
                        parts.push(s);
                    } else {
                        valid = false;
                        break;
                    }
                }
                _ => {
                    valid = false;
                    break;
                }
            }
        }
        if valid && !parts.is_empty() {
            files.insert(parts.join("/"));
        }
    }
    files.into_iter().collect()
}

enum CollisionBlocker {
    NestedGitRepo,
    ProtectedTargetDir,
}

fn dir_collision_blocker(dir: &Path) -> std::io::Result<Option<CollisionBlocker>> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if name.eq_ignore_ascii_case(".git") {
            return Ok(Some(CollisionBlocker::NestedGitRepo));
        }
        if entry.file_type()?.is_dir() {
            if name == "target" {
                return Ok(Some(CollisionBlocker::ProtectedTargetDir));
            }
            if let Some(blocker) = dir_collision_blocker(&entry.path())? {
                return Ok(Some(blocker));
            }
        }
    }
    Ok(None)
}

fn colliding_directories(
    repo_root: &Path,
    target_blob_paths: &BTreeSet<String>,
) -> Result<Vec<PathBuf>, StoreError> {
    let mut dirs = Vec::new();
    for rel in target_blob_paths {
        // Forced checkout replaces file and symlink ancestors. Never follow them during cleanup.
        let mut path = repo_root.to_path_buf();
        let mut parts = Path::new(rel).iter().peekable();
        while let Some(part) = parts.next() {
            path.push(part);
            match fs::symlink_metadata(&path) {
                Ok(meta) if meta.is_dir() => {}
                Ok(_) => break,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => break,
                Err(source) => return Err(StoreError::Io { path, source }),
            }
            let collision = parts.peek().is_none();
            if collision && (is_protected_workspace_path(rel) || part == "target") {
                return Err(StoreError::Git(format!(
                    "cannot replace protected directory {rel:?}"
                )));
            }
            if collision {
                match dir_collision_blocker(&path).map_err(|source| StoreError::Io {
                    path: path.clone(),
                    source,
                })? {
                    Some(CollisionBlocker::NestedGitRepo) => {
                        return Err(StoreError::Git(format!(
                            "restoring {rel:?} would modify a nested Git repository"
                        )));
                    }
                    Some(CollisionBlocker::ProtectedTargetDir) => {
                        return Err(StoreError::Git(format!(
                            "cannot replace protected directory {rel:?}"
                        )));
                    }
                    None => {
                        dirs.push(path);
                        break;
                    }
                }
            }
            if has_git_marker(&path).map_err(|source| StoreError::Io {
                path: path.clone(),
                source,
            })? {
                return Err(StoreError::Git(format!(
                    "restoring {rel:?} would modify a nested Git repository"
                )));
            }
        }
    }
    Ok(dirs)
}

fn is_under_any_prefix(rel: &str, prefixes: &BTreeSet<String>) -> bool {
    prefixes.contains(rel)
        || prefixes
            .iter()
            .any(|p| rel.starts_with(p.as_str()) && rel.as_bytes().get(p.len()) == Some(&b'/'))
}

/// Restores the working tree from `target_oid` without modifying the repository's index.
///
/// Files present in `target_oid` are checked out forcibly and non-ignored workspace files absent
/// from `target_oid` are removed (pruning empty parent directories). A directory blocking a
/// snapshot file is removed with its ignored contents. A nested Git repository or protected path
/// blocking a snapshot file aborts the restore before any workspace files are removed. Other
/// nested repositories, gitlink directories, ignored files, and `target` directories are excluded
/// from removal.
pub fn restore_git_tree_oid(repo_root: &Path, target_oid: &str) -> Result<(), SessionStoreError> {
    if !is_valid_git_oid(target_oid) {
        return Err(StoreError::Git(format!("invalid git tree OID {target_oid:?}")));
    }

    let check = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "--is-inside-work-tree"])
        .output()
        .map_err(|err| StoreError::Git(format!("failed to execute git: {err}")))?;
    if !check.status.success() || String::from_utf8_lossy(&check.stdout).trim() != "true" {
        return Err(StoreError::Git(format!(
            "{} is not inside a git working tree",
            repo_root.display()
        )));
    }

    let kind_out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["cat-file", "-t", target_oid])
        .output()
        .map_err(|err| StoreError::Git(format!("git cat-file failed: {err}")))?;
    if !kind_out.status.success() || String::from_utf8_lossy(&kind_out.stdout).trim() != "tree" {
        return Err(StoreError::Git(format!(
            "git object {target_oid} is not a valid tree"
        )));
    }

    let ls_out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["ls-tree", "-r", "-z", target_oid])
        .output()
        .map_err(|err| StoreError::Git(format!("git ls-tree failed: {err}")))?;
    if !ls_out.status.success() {
        return Err(StoreError::Git(format!(
            "git ls-tree failed: {}",
            String::from_utf8_lossy(&ls_out.stderr).trim()
        )));
    }

    let listing = std::str::from_utf8(&ls_out.stdout)
        .map_err(|_| StoreError::Git("git ls-tree returned a non-UTF-8 path".into()))?;
    let mut target_paths = BTreeSet::new();
    let mut target_blob_paths = BTreeSet::new();
    let mut target_gitlink_paths = BTreeSet::new();
    for entry in listing.split_terminator('\0') {
        let (header, rel) = entry
            .split_once('\t')
            .ok_or_else(|| StoreError::Git("invalid git ls-tree record".into()))?;
        target_paths.insert(rel.to_owned());
        match header.split_ascii_whitespace().nth(1) {
            Some("blob") => {
                target_blob_paths.insert(rel.to_owned());
            }
            Some("commit") => {
                target_gitlink_paths.insert(rel.to_owned());
            }
            _ => {}
        }
    }

    // Validate collisions and populate the private index before removing any workspace files.
    let colliding = colliding_directories(repo_root, &target_blob_paths)?;

    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_index = std::env::temp_dir().join(format!(
        "flare-code-git-restore-{}-{}-{seq}",
        std::process::id(),
        now_unix_ms()
    ));
    let _guard = TempIndexGuard(tmp_index.clone());

    let read_out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .env("GIT_INDEX_FILE", &tmp_index)
        .args(["-c", "core.sparseCheckout=false", "read-tree", target_oid])
        .output()
        .map_err(|err| StoreError::Git(format!("git read-tree failed: {err}")))?;
    if !read_out.status.success() {
        return Err(StoreError::Git(format!(
            "git read-tree {target_oid} failed: {}",
            String::from_utf8_lossy(&read_out.stderr).trim()
        )));
    }

    // Strip gitlinks from the private index before checkout so restore never replaces a file at
    // a gitlink path with an empty directory or writes inside an enclosing nested repository.
    if !target_gitlink_paths.is_empty() {
        let mut remove_input = Vec::new();
        for rel in &target_gitlink_paths {
            remove_input.extend_from_slice(rel.as_bytes());
            remove_input.push(0);
        }
        let status = run_git_with_stdin(
            repo_root,
            &tmp_index,
            &[
                "-c",
                "core.sparseCheckout=false",
                "update-index",
                "--force-remove",
                "-z",
                "--stdin",
            ],
            &remove_input,
        )
        .map_err(|err| StoreError::Git(format!("git update-index failed: {err}")))?;
        if !status.success() {
            return Err(StoreError::Git(
                "git update-index --force-remove failed for gitlink entries".into(),
            ));
        }
    }

    for path in colliding {
        fs::remove_dir_all(&path).map_err(|source| StoreError::Io { path, source })?;
    }
    for rel in collect_visible_workspace_files(repo_root) {
        if target_paths.contains(&rel)
            || is_protected_workspace_path(&rel)
            || is_under_any_prefix(&rel, &target_gitlink_paths)
        {
            continue;
        }
        let abs = repo_root.join(&rel);
        match fs::remove_file(&abs) {
            Ok(()) => prune_empty_parent_dirs(repo_root, abs.parent()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => {
                return Err(StoreError::Io { path: abs, source });
            }
        }
    }

    if !target_blob_paths.is_empty() {
        let checkout_out = Command::new("git")
            .arg("-C")
            .arg(repo_root)
            .env("GIT_INDEX_FILE", &tmp_index)
            .args([
                "-c",
                "core.sparseCheckout=false",
                "checkout-index",
                "-a",
                "-f",
            ])
            .output()
            .map_err(|err| StoreError::Git(format!("git checkout-index failed: {err}")))?;
        if !checkout_out.status.success() {
            return Err(StoreError::Git(format!(
                "git checkout-index failed: {}",
                String::from_utf8_lossy(&checkout_out.stderr).trim()
            )));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn atomic_save_load_and_list_sessions_sorted_newest_first() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = SessionStore::with_base_dir(base.path().to_path_buf(), repo.path());

        let first = SessionRecord {
            session_id: "sess-1".into(),
            continuation_id: "cont-1".into(),
            git_tree_oid: Some("a".repeat(40)),
            model_id: "model-a".into(),
            prefix_fingerprint: None,
            cache_salt: None,
            created_unix_ms: 1000,
            updated_unix_ms: 1000,
            title: "First task".into(),
            transcript_fallback: vec![StoredMessage {
                role: "user".into(),
                text: "hello".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_name: None,
                is_error: false,
                image_urls: Vec::new(),
                metadata: None,
            }],
            checkpoints: vec![TurnCheckpoint {
                turn_index: 0,
                continuation_id: "cont-1".into(),
                git_tree_oid: Some("a".repeat(40)),
                summary: "session start".into(),
                created_unix_ms: 1000,
                transcript_len: 0,
                prefix_fingerprint: None,
                cache_salt: None,
                uncommitted_modified_files: Vec::new(),
            }],
            pending_rewind: None,
        };
        let second = SessionRecord {
            session_id: "sess-2".into(),
            continuation_id: "cont-2".into(),
            git_tree_oid: None,
            model_id: "model-a".into(),
            prefix_fingerprint: None,
            cache_salt: None,
            created_unix_ms: 2000,
            updated_unix_ms: 2500,
            title: "Second task".into(),
            transcript_fallback: Vec::new(),
            checkpoints: Vec::new(),
            pending_rewind: None,
        };

        store.save_session(&first).unwrap();
        store.save_session(&second).unwrap();

        let loaded = store.load_session("sess-1").unwrap();
        assert_eq!(loaded, first);

        let listed = store.list_sessions().unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].session_id, "sess-2");
        assert_eq!(listed[1].session_id, "sess-1");

        assert!(matches!(
            store.load_session("../escape"),
            Err(StoreError::InvalidSessionId(_))
        ));
    }

    fn message(role: &str, text: &str) -> StoredMessage {
        StoredMessage {
            role: role.into(),
            text: text.into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            is_error: false,
            image_urls: Vec::new(),
            metadata: None,
        }
    }

    fn record_with(session_id: &str, title: &str, updated_unix_ms: u64) -> SessionRecord {
        SessionRecord {
            session_id: session_id.into(),
            continuation_id: format!("cont-{session_id}"),
            git_tree_oid: None,
            model_id: "model-a".into(),
            prefix_fingerprint: None,
            cache_salt: None,
            created_unix_ms: updated_unix_ms,
            updated_unix_ms,
            title: title.into(),
            transcript_fallback: vec![message("user", "hi"), message("assistant", "hello")],
            checkpoints: Vec::new(),
            pending_rewind: None,
        }
    }

    fn store_in(base: &TempDir, repo: &TempDir) -> SessionStore {
        SessionStore::with_base_dir(base.path().to_path_buf(), repo.path())
    }

    fn read_envelope(store: &SessionStore, session_id: &str) -> ManifestEnvelope {
        let path = store.record_path(session_id).unwrap();
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
    }

    fn active_log_path(store: &SessionStore, session_id: &str) -> PathBuf {
        let envelope = read_envelope(store, session_id);
        store
            .log_path(session_id, envelope.manifest.rev.log_generation)
            .unwrap()
    }

    #[test]
    fn saving_an_extended_session_appends_to_the_transcript_log() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let mut record = record_with("sess-1", "Refactor parser", 1000);
        let (manifest_path, rev) = store.save_session_with_revision(&record).unwrap();
        let log_path = active_log_path(&store, "sess-1");
        let log_before = fs::read(&log_path).unwrap();
        assert_eq!(
            log_before.iter().filter(|&&b| b == b'\n').count(),
            2,
            "the log holds one line per stored message"
        );

        let msg_base = record.transcript_fallback.len();
        let cp_base = record.checkpoints.len();
        record
            .transcript_fallback
            .push(message("user", "next question"));
        record.checkpoints.push(TurnCheckpoint {
            turn_index: 1,
            continuation_id: "cont-sess-1".into(),
            git_tree_oid: None,
            summary: "turn 1".into(),
            created_unix_ms: 2000,
            transcript_len: 3,
            prefix_fingerprint: None,
            cache_salt: None,
            uncommitted_modified_files: Vec::new(),
        });
        record.updated_unix_ms = 2000;
        store
            .save_session_delta(&record, Some(&rev), msg_base, cp_base)
            .unwrap();

        let log_path_after = active_log_path(&store, "sess-1");
        assert_eq!(
            log_path_after, log_path,
            "delta append stays on the active generation log"
        );
        let log_after = fs::read(&log_path_after).unwrap();
        assert!(
            log_after.starts_with(&log_before),
            "extending a session keeps the entries the log already holds"
        );
        assert_eq!(
            log_after.iter().filter(|&&b| b == b'\n').count(),
            4,
            "the log gains one line per new message and per new checkpoint"
        );

        let manifest = fs::read_to_string(&manifest_path).unwrap();
        assert!(
            !manifest.contains("next question") && !manifest.contains("hello"),
            "the manifest carries no transcript text: {manifest}"
        );
        assert!(
            manifest.len() < 1024,
            "the manifest stays small as the transcript grows: {} bytes",
            manifest.len()
        );

        let loaded = store.load_session("sess-1").unwrap();
        assert_eq!(loaded, record);
        let listed = store.list_sessions().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].message_count, 3);
        assert_eq!(listed[0].user_turns, 2);
    }

    #[test]
    fn a_rewind_rewrites_the_transcript_log_in_a_new_generation() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let mut record = record_with("sess-1", "Refactor parser", 1000);
        record.transcript_fallback = vec![
            message("user", "first"),
            message("assistant", "second"),
            message("user", "third"),
        ];
        store.save_session(&record).unwrap();
        let old_log_path = active_log_path(&store, "sess-1");

        // A rewind shortens the transcript, so it writes a new generation log and removes the old
        // generation only after the manifest commits.
        let mut rewound = record.clone();
        rewound.transcript_fallback.truncate(1);
        rewound.updated_unix_ms = 3000;
        store.save_session(&rewound).unwrap();

        let new_log_path = active_log_path(&store, "sess-1");
        assert_ne!(new_log_path, old_log_path);
        assert!(!old_log_path.exists(), "old generation log is removed after manifest commit");
        let log_after = fs::read(&new_log_path).unwrap();
        assert_eq!(
            log_after.iter().filter(|&&b| b == b'\n').count(),
            1,
            "the rewritten log holds only the entries the session still has"
        );
        assert!(
            !String::from_utf8_lossy(&log_after).contains("third"),
            "a dropped turn leaves no entry in the log"
        );
        assert_eq!(store.load_session("sess-1").unwrap(), rewound);
        assert_eq!(store.list_sessions().unwrap()[0].message_count, 1);
    }

    #[test]
    fn manifest_commit_failure_preserves_previous_generation_log() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let original = record_with("sess-atomic", "Original", 1000);
        store.save_session(&original).unwrap();
        let old_gen = read_envelope(&store, "sess-atomic").manifest.rev.log_generation;
        let old_log_path = store.log_path("sess-atomic", old_gen).unwrap();
        let old_log_bytes = fs::read(&old_log_path).unwrap();

        let mut replacement = original.clone();
        replacement.title = "Replaced".into();
        replacement.continuation_id = "cont-replaced".into();
        replacement.transcript_fallback = vec![message("user", "rewound")];
        let err = store
            .save_locked(
                &replacement,
                None,
                Some(&|manifest_path| {
                    Err(StoreError::Io {
                        path: manifest_path.to_path_buf(),
                        source: std::io::Error::other("simulated manifest write failure"),
                    })
                }),
            )
            .unwrap_err();
        assert!(matches!(err, StoreError::Io { .. }));

        // The previous manifest and log must still be intact and reopen cleanly.
        assert_eq!(fs::read(&old_log_path).unwrap(), old_log_bytes);
        assert_eq!(store_in(&base, &repo).load_session("sess-atomic").unwrap(), original);
    }

    #[test]
    fn concurrent_stores_with_equal_length_divergent_turns_stay_consistent() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store_a = store_in(&base, &repo);
        let store_b = store_in(&base, &repo);

        let initial = record_with("sess-race", "Initial", 1000);
        store_a.save_session(&initial).unwrap();

        let (mut rec_a, rev_a) = store_a.load_session_with_revision("sess-race").unwrap();
        let (mut rec_b, rev_b) = store_b.load_session_with_revision("sess-race").unwrap();
        let base_msgs = rec_a.transcript_fallback.len();
        let base_cps = rec_a.checkpoints.len();

        rec_a.continuation_id = "cont-A".into();
        rec_a.transcript_fallback.push(message("user", "turn-A"));
        rec_b.continuation_id = "cont-B".into();
        rec_b.transcript_fallback.push(message("user", "turn-B"));

        store_a
            .save_session_delta(&rec_a, rev_a.as_ref(), base_msgs, base_cps)
            .unwrap();
        store_b
            .save_session_delta(&rec_b, rev_b.as_ref(), base_msgs, base_cps)
            .unwrap();

        // Store B saw a newer revision than it loaded, so it wrote a new generation log with its
        // own transcript instead of appending onto A's log.
        let loaded = store_in(&base, &repo).load_session("sess-race").unwrap();
        assert_eq!(loaded.continuation_id, "cont-B");
        assert_eq!(loaded.transcript_fallback, rec_b.transcript_fallback);
        assert!(
            !loaded
                .transcript_fallback
                .iter()
                .any(|m| m.text == "turn-A")
        );
    }

    #[test]
    fn a_log_changed_by_another_writer_is_replaced_rather_than_extended() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let mut record = record_with("sess-1", "Refactor parser", 1000);
        let (_, rev) = store.save_session_with_revision(&record).unwrap();
        let log_path = active_log_path(&store, "sess-1");

        // Another writer appended a complete entry behind this store's back, so the log on disk is
        // no longer the revision this store last wrote.
        let mut log = fs::read(&log_path).unwrap();
        log.extend_from_slice(
            br#"{"kind":"checkpoint","entry":{"turn_index":9,"continuation_id":"other","git_tree_oid":null,"summary":"foreign","created_unix_ms":1,"transcript_len":0}}"#,
        );
        log.push(b'\n');
        fs::write(&log_path, &log).unwrap();

        let msg_base = record.transcript_fallback.len();
        let cp_base = record.checkpoints.len();
        record
            .transcript_fallback
            .push(message("user", "next question"));
        store
            .save_session_delta(&record, Some(&rev), msg_base, cp_base)
            .unwrap();

        let rewritten_path = active_log_path(&store, "sess-1");
        assert_ne!(rewritten_path, log_path);
        let rewritten = fs::read(&rewritten_path).unwrap();
        assert!(
            !String::from_utf8_lossy(&rewritten).contains("foreign"),
            "a log at another length is replaced, not extended"
        );
        assert_eq!(
            rewritten.iter().filter(|&&b| b == b'\n').count(),
            3,
            "the replacement log holds one line per stored message"
        );
        assert_eq!(store.load_session("sess-1").unwrap(), record);
    }

    #[test]
    fn load_ignores_uncommitted_bytes_beyond_manifest_log_bytes() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let record = record_with("sess-1", "Refactor parser", 1000);
        store.save_session(&record).unwrap();
        let log_path = active_log_path(&store, "sess-1");

        // An append interrupted mid-line leaves an unterminated entry strictly beyond log_bytes.
        let mut log = fs::read(&log_path).unwrap();
        log.extend_from_slice(br#"{"kind":"message","entry":{"role":"assistant","text":"half"#);
        fs::write(&log_path, &log).unwrap();

        assert_eq!(
            store.load_session("sess-1").unwrap(),
            record,
            "the incomplete entry beyond log_bytes is ignored and the committed entries are kept"
        );

        let (_, rev_opt) = store.load_session_with_revision("sess-1").unwrap();
        assert!(
            rev_opt.is_none(),
            "uncommitted trailing bytes must suppress delta revision binding"
        );
        // The next save writes a new generation without the trailing uncommitted bytes.
        let mut extended = record.clone();
        let msg_base = extended.transcript_fallback.len();
        let cp_base = extended.checkpoints.len();
        extended
            .transcript_fallback
            .push(message("user", "after recovery"));
        store
            .save_session_delta(&extended, rev_opt.as_ref(), msg_base, cp_base)
            .unwrap();
        let repaired_path = active_log_path(&store, "sess-1");
        let repaired = fs::read(&repaired_path).unwrap();
        assert_eq!(
            repaired.iter().filter(|&&b| b == b'\n').count(),
            3,
            "the repaired log holds one line per stored message"
        );
        assert!(
            !String::from_utf8_lossy(&repaired).contains("half"),
            "the incomplete entry is gone from the new generation log"
        );
        assert_eq!(store.load_session("sess-1").unwrap(), extended);
    }

    #[test]
    fn load_rejects_missing_short_and_corrupt_committed_logs_without_modifying_files() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let record = record_with("sess-corrupt", "Corrupt test", 1000);
        let manifest_path = store.save_session(&record).unwrap();
        let log_path = active_log_path(&store, "sess-corrupt");
        let original_manifest = fs::read(&manifest_path).unwrap();
        let original_log = fs::read(&log_path).unwrap();

        // Missing log file.
        fs::remove_file(&log_path).unwrap();
        assert!(matches!(
            store.load_session("sess-corrupt"),
            Err(StoreError::CorruptSession { .. })
        ));
        assert_eq!(fs::read(&manifest_path).unwrap(), original_manifest);
        assert!(!log_path.exists());

        // Short log file (truncated inside committed prefix).
        let short = original_log[..original_log.len() / 2].to_vec();
        fs::write(&log_path, &short).unwrap();
        assert!(matches!(
            store.load_session("sess-corrupt"),
            Err(StoreError::CorruptSession { .. })
        ));
        assert_eq!(fs::read(&log_path).unwrap(), short);

        // Malformed entry inside committed prefix (same byte length as committed span).
        let mut corrupt = original_log.clone();
        corrupt[2] = b'{';
        corrupt[3] = b'!';
        fs::write(&log_path, &corrupt).unwrap();
        assert!(matches!(
            store.load_session("sess-corrupt"),
            Err(StoreError::CorruptSession { .. })
        ));
        assert_eq!(fs::read(&log_path).unwrap(), corrupt);
        assert_eq!(fs::read(&manifest_path).unwrap(), original_manifest);
    }

    #[test]
    fn legacy_inline_records_migrate_to_a_manifest_envelope_and_transcript_log() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        fs::create_dir_all(store.repo_dir()).unwrap();
        let mut record = record_with("legacy", "Legacy session", 2000);
        record.checkpoints.push(TurnCheckpoint {
            turn_index: 0,
            continuation_id: "cont-legacy".into(),
            git_tree_oid: None,
            summary: "session start".into(),
            created_unix_ms: 2000,
            transcript_len: 0,
            prefix_fingerprint: None,
            cache_salt: None,
            uncommitted_modified_files: Vec::new(),
        });
        let manifest_path = store.record_path("legacy").unwrap();
        // A session written with its transcript inline in `{session_id}.json`, and no log.
        fs::write(&manifest_path, serde_json::to_vec_pretty(&record).unwrap()).unwrap();

        assert_eq!(
            store.load_session("legacy").unwrap(),
            record,
            "migration preserves the record"
        );

        let envelope = read_envelope(&store, "legacy");
        assert_eq!(envelope.version, MANIFEST_VERSION);
        assert_eq!(envelope.manifest.rev.message_count, 2);
        assert_eq!(envelope.manifest.rev.checkpoint_count, 1);
        let log_path = store
            .log_path("legacy", envelope.manifest.rev.log_generation)
            .unwrap();
        assert_eq!(
            envelope.manifest.rev.log_bytes,
            fs::read(&log_path).unwrap().len() as u64
        );
        assert!(
            !fs::read_to_string(&manifest_path)
                .unwrap()
                .contains("hello"),
            "the manifest left by migration carries no transcript text"
        );
        assert!(
            serde_json::from_slice::<SessionRecord>(&fs::read(&manifest_path).unwrap()).is_err(),
            "legacy SessionRecord deserializer must reject a v1 manifest envelope"
        );
        assert_eq!(
            store.load_session("legacy").unwrap(),
            record,
            "the migrated session reloads unchanged"
        );
    }

    #[test]
    fn listing_migrates_records_written_before_the_transcript_log() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        fs::create_dir_all(store.repo_dir()).unwrap();
        let record = record_with("legacy", "Legacy session", 2000);
        let manifest_path = store.record_path("legacy").unwrap();
        fs::write(&manifest_path, serde_json::to_vec_pretty(&record).unwrap()).unwrap();

        let listed = store.list_sessions().unwrap();
        assert_eq!(listed, vec![record.summary()]);
        let log_path = active_log_path(&store, "legacy");
        assert!(
            log_path.exists(),
            "the first listing writes the transcript log the record lacked"
        );
        assert_eq!(
            store.list_sessions().unwrap(),
            listed,
            "the migrated manifest lists the same session"
        );
        assert_eq!(store.load_session("legacy").unwrap(), record);
    }

    #[test]
    fn listing_reads_the_manifest_rather_than_the_transcript_log() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let record = record_with("sess-1", "Refactor parser", 1000);
        store.save_session(&record).unwrap();
        let expected = record.summary();
        assert_eq!(expected.message_count, 2);
        assert_eq!(expected.user_turns, 1);

        // Replace the transcript log with bytes that hold no entry, so only a listing that reads
        // the manifest alone can still describe the session.
        fs::write(active_log_path(&store, "sess-1"), vec![b'x'; 32]).unwrap();

        let listed = store.list_sessions().unwrap();
        assert_eq!(
            listed,
            vec![expected],
            "listing reads the manifest, not the transcript log"
        );
    }

    #[test]
    fn listing_ignores_a_transcript_log_without_a_manifest() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        store
            .save_session(&record_with("sess-1", "Kept", 1000))
            .unwrap();
        fs::write(
            store.repo_dir().join("ghost.transcript.1.jsonl"),
            b"{\"kind\":\"message\",\"entry\":{}}\n",
        )
        .unwrap();

        let listed = store.list_sessions().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].session_id, "sess-1");
    }

    #[test]
    fn a_manifest_of_another_layout_version_is_rejected_and_not_listed() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let record = record_with("sess-1", "Refactor parser", 1000);
        let manifest_path = store.save_session(&record).unwrap();
        let mut envelope = read_envelope(&store, "sess-1");
        envelope.version = 99;
        fs::write(&manifest_path, serde_json::to_vec(&envelope).unwrap()).unwrap();

        assert!(matches!(
            store.load_session("sess-1"),
            Err(StoreError::UnsupportedLayout { version: 99, .. })
        ));
        assert!(
            store.list_sessions().unwrap().is_empty(),
            "a manifest of another layout version is not listed as a session"
        );
    }

    #[test]
    fn version_null_and_renamed_legacy_backup_never_overwrite_sessions() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let kept = record_with("sess-kept", "Keep me", 5000);
        let kept_manifest_path = store.save_session(&kept).unwrap();
        let kept_log_path = active_log_path(&store, "sess-kept");
        let kept_log = fs::read(&kept_log_path).unwrap();
        let kept_manifest = fs::read(&kept_manifest_path).unwrap();

        // Explicit `"version": null` must not fall back to legacy migration.
        let null_version = serde_json::json!({
            "version": null,
            "session_id": "sess-kept",
            "continuation_id": "c-bad",
            "git_tree_oid": null,
            "model_id": "m",
            "created_unix_ms": 1,
            "updated_unix_ms": 2,
            "title": "Bad"
        });
        let null_path = store.repo_dir().join("sess-null.json");
        fs::write(&null_path, serde_json::to_vec(&null_version).unwrap()).unwrap();
        assert!(matches!(
            store.load_session("sess-null"),
            Err(StoreError::CorruptSession { .. })
        ));

        // A renamed legacy backup whose embedded session_id matches `sess-kept` must never migrate
        // over `sess-kept` during listing or loading.
        let stale_backup = record_with("sess-kept", "Old backup", 1000);
        fs::write(
            store.repo_dir().join("sess-kept-backup.json"),
            serde_json::to_vec(&stale_backup).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            store.load_session("sess-kept-backup"),
            Err(StoreError::CorruptSession { .. })
        ));

        let listed = store.list_sessions().unwrap();
        assert_eq!(listed, vec![kept.summary()]);
        assert_eq!(fs::read(&kept_manifest_path).unwrap(), kept_manifest);
        assert_eq!(fs::read(&kept_log_path).unwrap(), kept_log);
    }

    #[test]
    fn future_or_malformed_versioned_manifest_never_wipes_transcript_log() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let record = record_with("sess-v2", "Keep log", 1000);
        let manifest_path = store.save_session(&record).unwrap();
        let log_path = active_log_path(&store, "sess-v2");
        let original_log = fs::read(&log_path).unwrap();
        assert!(!original_log.is_empty());

        let v2_manifest = serde_json::json!({
            "version": 2,
            "manifest": {
                "session_id": "sess-v2",
                "title": "Future"
            }
        });
        fs::write(&manifest_path, serde_json::to_vec(&v2_manifest).unwrap()).unwrap();
        assert!(matches!(
            store.load_session("sess-v2"),
            Err(StoreError::UnsupportedLayout { version: 2, .. })
        ));
        assert!(store.list_sessions().unwrap().is_empty());
        assert_eq!(fs::read(&log_path).unwrap(), original_log);

        let malformed_v1 = serde_json::json!({
            "version": 1,
            "manifest": {
                "session_id": "sess-v2"
            }
        });
        fs::write(&manifest_path, serde_json::to_vec(&malformed_v1).unwrap()).unwrap();
        assert!(matches!(
            store.load_session("sess-v2"),
            Err(StoreError::Json(_))
        ));
        assert!(store.list_sessions().unwrap().is_empty());
        assert_eq!(fs::read(&log_path).unwrap(), original_log);
    }

    #[test]
    fn load_session_respects_manifest_log_bytes_commit_watermark() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let mut record = record_with("sess-wm", "Watermark", 1000);
        store.save_session(&record).unwrap();
        let log_path = active_log_path(&store, "sess-wm");
        let committed_len = fs::metadata(&log_path).unwrap().len();

        // Simulate a crash after appending a complete JSONL line before updating the manifest.
        let extra = StoredMessage {
            role: "user".into(),
            text: "uncommitted turn".into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            is_error: false,
            image_urls: Vec::new(),
            metadata: None,
        };
        let extra_bytes = encode_log_lines(&[extra], &[]).unwrap();
        let mut file = File::options().append(true).open(&log_path).unwrap();
        file.write_all(&extra_bytes).unwrap();

        let reloaded = store_in(&base, &repo).load_session("sess-wm").unwrap();
        assert_eq!(reloaded.transcript_fallback, record.transcript_fallback);
        assert_eq!(reloaded.checkpoints, record.checkpoints);

        // Next save on the same store writes a new generation log without the uncommitted line.
        record.title = "Updated".into();
        let fresh_store = store_in(&base, &repo);
        let _ = fresh_store.load_session("sess-wm").unwrap();
        fresh_store.save_session(&record).unwrap();
        let new_log_path = active_log_path(&fresh_store, "sess-wm");
        assert_eq!(fs::metadata(&new_log_path).unwrap().len(), committed_len);
    }

    #[test]
    fn list_sessions_migrates_legacy_record_statelessly() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let record = record_with("sess-legacy", "Legacy", 1000);
        fs::create_dir_all(store.repo_dir()).unwrap();
        fs::write(
            store.repo_dir().join("sess-legacy.json"),
            serde_json::to_vec(&record).unwrap(),
        )
        .unwrap();

        let listed = store.list_sessions().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].session_id, "sess-legacy");
        assert!(store.repo_dir().join("sess-legacy.transcript.1.jsonl").exists());
    }

    fn git(root: &Path, args: &[&str]) -> String {
        let out = Command::new("git")
            .arg("-C")
            .arg(root)
            .args(["-c", "user.name=Test", "-c", "user.email=test@example.com"])
            .args(["-c", "commit.gpgsign=false"])
            .args(args)
            .output()
            .expect("run git");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    }

    fn git_repo() -> TempDir {
        let repo = TempDir::new().unwrap();
        git(repo.path(), &["init", "-q"]);
        repo
    }

    fn commit_files(root: &Path, files: &[(&str, &str)]) {
        for (name, contents) in files {
            fs::write(root.join(name), contents).unwrap();
        }
        git(root, &["add", "-f", "."]);
        git(root, &["commit", "-q", "-m", "initial"]);
    }

    #[test]
    fn capture_and_restore_preserve_tracked_but_ignored_files() {
        let repo = git_repo();
        let root = repo.path();
        commit_files(
            root,
            &[
                (".gitignore", "ignored.lock\nstaged.env\n"),
                ("ignored.lock", "v1\n"),
            ],
        );
        let lock = root.join("ignored.lock");
        let staged = root.join("staged.env");
        fs::write(&staged, "s1\n").unwrap();
        git(root, &["add", "-f", "staged.env"]);
        let index = root.join(".git/index");
        let before = fs::read(&index).unwrap();

        let oid = capture_git_tree_oid(root).unwrap();
        assert_eq!(git(root, &["show", &format!("{oid}:ignored.lock")]), "v1\n");
        assert_eq!(git(root, &["show", &format!("{oid}:staged.env")]), "s1\n");
        fs::write(&lock, "v2\n").unwrap();
        assert_ne!(capture_git_tree_oid(root).unwrap(), oid);
        assert_eq!(fs::read(&index).unwrap(), before);

        fs::remove_file(&staged).unwrap();
        restore_git_tree_oid(root, &oid).unwrap();
        assert_eq!(fs::read_to_string(&lock).unwrap(), "v1\n");
        assert_eq!(fs::read_to_string(staged).unwrap(), "s1\n");
        fs::remove_file(&lock).unwrap();
        restore_git_tree_oid(root, &oid).unwrap();
        assert_eq!(fs::read_to_string(lock).unwrap(), "v1\n");
        assert_eq!(fs::read(index).unwrap(), before);
    }

    #[test]
    fn capture_preserves_unmerged_index_stages_for_present_and_deleted_files() {
        let repo = git_repo();
        let root = repo.path();
        let tree = |contents: &str| {
            fs::write(root.join("present"), contents).unwrap();
            fs::write(root.join("deleted"), contents).unwrap();
            git(root, &["add", "-A"]);
            git(root, &["write-tree"])
        };
        let base = tree("base");
        let theirs = tree("theirs");
        let ours = tree("ours");
        git(
            root,
            &["read-tree", "-m", base.trim(), ours.trim(), theirs.trim()],
        );
        let unmerged = git(root, &["ls-files", "--unmerged"]);
        assert_eq!(unmerged.lines().count(), 6);
        let index = root.join(".git/index");
        let before = fs::read(&index).unwrap();
        fs::write(root.join("present"), "working tree").unwrap();
        fs::remove_file(root.join("deleted")).unwrap();

        let oid = capture_git_tree_oid(root).unwrap();
        assert_eq!(
            git(root, &["ls-tree", "-r", "--name-only", &oid]),
            "present\n"
        );
        assert_eq!(
            git(root, &["show", &format!("{oid}:present")]),
            "working tree"
        );
        assert_eq!(fs::read(index).unwrap(), before);
    }

    #[test]
    fn capture_uses_head_for_ignored_files_when_the_index_is_missing() {
        let repo = git_repo();
        let root = repo.path();
        commit_files(
            root,
            &[(".gitignore", "ignored.lock\n"), ("ignored.lock", "v1\n")],
        );
        let index = root.join(".git/index");
        fs::remove_file(&index).unwrap();
        fs::write(root.join("ignored.lock"), "v2\n").unwrap();
        let oid = capture_git_tree_oid(root).unwrap();
        assert_eq!(git(root, &["show", &format!("{oid}:ignored.lock")]), "v2\n");
        assert!(!index.exists());
    }

    #[test]
    fn capture_and_restore_work_with_an_unborn_head() {
        let repo = git_repo();
        let root = repo.path();
        let file = root.join("untracked.txt");
        fs::write(&file, "before").unwrap();
        let oid = capture_git_tree_oid(root).unwrap();
        fs::write(&file, "after").unwrap();
        fs::write(root.join("created.txt"), "extra").unwrap();
        restore_git_tree_oid(root, &oid).unwrap();
        assert_eq!(fs::read_to_string(file).unwrap(), "before");
        assert!(!root.join("created.txt").exists());
        assert!(!root.join(".git/index").exists());
    }

    #[test]
    fn restore_git_tree_oid_preserves_nested_git_repos_and_submodules() {
        let repo = git_repo();
        let root = repo.path();
        commit_files(root, &[("parent.txt", "before")]);
        git(root, &["init", "-q", "vendor/nested"]);
        let nested = root.join("vendor/nested");
        commit_files(&nested, &[("a.txt", "committed")]);
        fs::write(nested.join("uncommitted.txt"), "uncommitted").unwrap();
        // A linked worktree has a .git file, as does an initialized submodule.
        git(
            &nested,
            &["worktree", "add", "-q", "--detach", "../sub", "HEAD"],
        );
        let sub = root.join("vendor/sub");
        let git_file = fs::read(sub.join(".git")).unwrap();
        fs::write(sub.join("sub.txt"), "submodule work").unwrap();

        let oid = capture_git_tree_oid(root).unwrap();
        fs::write(root.join("parent.txt"), "after").unwrap();
        fs::write(root.join("created.txt"), "extra").unwrap();
        restore_git_tree_oid(root, &oid).unwrap();
        assert_eq!(
            fs::read_to_string(root.join("parent.txt")).unwrap(),
            "before"
        );
        assert!(!root.join("created.txt").exists());
        assert!(nested.join(".git").is_dir());
        assert_eq!(
            fs::read_to_string(nested.join("a.txt")).unwrap(),
            "committed"
        );
        assert_eq!(
            fs::read_to_string(nested.join("uncommitted.txt")).unwrap(),
            "uncommitted"
        );
        assert_eq!(fs::read(sub.join(".git")).unwrap(), git_file);
        assert_eq!(fs::read_to_string(sub.join("a.txt")).unwrap(), "committed");
        assert_eq!(
            fs::read_to_string(sub.join("sub.txt")).unwrap(),
            "submodule work"
        );
    }

    #[test]
    fn restore_git_tree_oid_replaces_colliding_directory_with_tracked_file() {
        let repo = git_repo();
        let root = repo.path();
        commit_files(
            root,
            &[
                ("foo", "file-v1\n"),
                ("other.txt", "v1\n"),
                (".gitignore", "*.log\n"),
            ],
        );
        let index = root.join(".git/index");
        let before = fs::read(&index).unwrap();
        let oid = capture_git_tree_oid(root).unwrap();
        let foo = root.join("foo");
        let other = root.join("other.txt");
        for with_ignored_file in [false, true] {
            fs::remove_file(&foo).unwrap();
            fs::create_dir(&foo).unwrap();
            if with_ignored_file {
                fs::write(foo.join("scratch.log"), "scratch").unwrap();
            }
            fs::write(&other, "v2\n").unwrap();
            restore_git_tree_oid(root, &oid).unwrap();
            assert!(foo.is_file());
            assert_eq!(fs::read_to_string(&foo).unwrap(), "file-v1\n");
            assert_eq!(fs::read_to_string(&other).unwrap(), "v1\n");
            assert_eq!(fs::read(&index).unwrap(), before);
        }
    }

    #[test]
    fn restore_git_tree_oid_refuses_to_delete_nested_git_repo_replacing_tracked_file() {
        for nested in ["foo", "foo/inner"] {
            let repo = git_repo();
            let root = repo.path();
            commit_files(
                root,
                &[("a", "file"), ("foo", "file-v1\n"), ("other.txt", "v1\n")],
            );
            let oid = capture_git_tree_oid(root).unwrap();
            fs::remove_file(root.join("a")).unwrap();
            fs::create_dir(root.join("a")).unwrap();
            fs::remove_file(root.join("foo")).unwrap();
            git(root, &["init", "-q", nested]);
            let work = root.join(nested).join("work.txt");
            fs::write(&work, "work").unwrap();
            fs::write(root.join("created.txt"), "extra").unwrap();
            fs::write(root.join("other.txt"), "v2\n").unwrap();

            assert!(matches!(
                restore_git_tree_oid(root, &oid),
                Err(StoreError::Git(msg)) if msg.contains("nested Git repository")
            ));
            assert!(root.join("a").is_dir());
            assert!(root.join(nested).join(".git").is_dir());
            assert_eq!(fs::read_to_string(work).unwrap(), "work");
            assert_eq!(
                fs::read_to_string(root.join("created.txt")).unwrap(),
                "extra"
            );
            assert_eq!(fs::read_to_string(root.join("other.txt")).unwrap(), "v2\n");
        }
    }

    #[test]
    fn restore_refuses_to_overwrite_a_tracked_path_inside_a_nested_worktree() {
        let repo = git_repo();
        let root = repo.path();
        fs::create_dir(root.join("target")).unwrap();
        commit_files(
            root,
            &[(".gitignore", "target/\n"), ("target/file", "parent")],
        );
        let oid = capture_git_tree_oid(root).unwrap();
        git(root, &["init", "-q", "target"]);
        let file = root.join("target/file");
        fs::write(&file, "nested").unwrap();
        fs::write(root.join("created.txt"), "extra").unwrap();

        assert!(matches!(
            restore_git_tree_oid(root, &oid),
            Err(StoreError::Git(msg)) if msg.contains("nested Git repository")
        ));
        assert_eq!(fs::read_to_string(file).unwrap(), "nested");
        assert_eq!(
            fs::read_to_string(root.join("created.txt")).unwrap(),
            "extra"
        );
    }

    #[test]
    fn capture_sees_assume_unchanged_skip_worktree_and_same_size_rewrites() {
        let repo = git_repo();
        let root = repo.path();
        git(root, &["config", "core.trustctime", "false"]);
        commit_files(
            root,
            &[
                (".gitignore", "ignored.lock\n"),
                ("ignored.lock", "v1\n"),
                ("assumed.txt", "a1\n"),
                ("skipped.txt", "s1\n"),
            ],
        );
        git(root, &["update-index", "--assume-unchanged", "assumed.txt"]);
        git(root, &["update-index", "--skip-worktree", "skipped.txt"]);

        let index = root.join(".git/index");
        let before_index = fs::read(&index).unwrap();
        let oid1 = capture_git_tree_oid(root).unwrap();

        // Rewrite same-size contents on all three paths.
        fs::write(root.join("ignored.lock"), "v2\n").unwrap();
        fs::write(root.join("assumed.txt"), "a2\n").unwrap();
        fs::write(root.join("skipped.txt"), "s2\n").unwrap();
        let oid2 = capture_git_tree_oid(root).unwrap();

        assert_ne!(oid1, oid2);
        assert_eq!(git(root, &["show", &format!("{oid2}:ignored.lock")]), "v2\n");
        assert_eq!(git(root, &["show", &format!("{oid2}:assumed.txt")]), "a2\n");
        assert_eq!(git(root, &["show", &format!("{oid2}:skipped.txt")]), "s2\n");
        assert_eq!(fs::read(&index).unwrap(), before_index);
    }

    #[test]
    fn capture_and_restore_handle_sparse_checkout_local_edits() {
        let repo = git_repo();
        let root = repo.path();
        fs::create_dir_all(root.join("in_cone")).unwrap();
        fs::create_dir_all(root.join("out_cone")).unwrap();
        commit_files(
            root,
            &[("in_cone/a.txt", "in-v1\n"), ("out_cone/b.txt", "old-out\n")],
        );
        git(root, &["sparse-checkout", "init", "--cone"]);
        git(root, &["sparse-checkout", "set", "in_cone"]);

        // Recreate an out-of-cone tracked file on disk with a local edit.
        fs::create_dir_all(root.join("out_cone")).unwrap();
        fs::write(root.join("out_cone/b.txt"), "modified-user-edit\n").unwrap();
        let index = root.join(".git/index");
        let before_index = fs::read(&index).unwrap();

        let oid = capture_git_tree_oid(root).unwrap();
        assert_eq!(
            git(root, &["show", &format!("{oid}:out_cone/b.txt")]),
            "modified-user-edit\n"
        );
        assert_eq!(
            git(root, &["show", &format!("{oid}:in_cone/a.txt")]),
            "in-v1\n"
        );

        fs::write(root.join("out_cone/b.txt"), "later-edit\n").unwrap();
        fs::write(root.join("in_cone/a.txt"), "in-v2\n").unwrap();
        restore_git_tree_oid(root, &oid).unwrap();
        assert_eq!(
            fs::read_to_string(root.join("out_cone/b.txt")).unwrap(),
            "modified-user-edit\n"
        );
        assert_eq!(
            fs::read_to_string(root.join("in_cone/a.txt")).unwrap(),
            "in-v1\n"
        );
        assert_eq!(fs::read(&index).unwrap(), before_index);
    }

    #[test]
    fn capture_and_restore_preserve_plain_files_under_a_gitlink_without_git_marker() {
        let repo = git_repo();
        let root = repo.path();
        commit_files(root, &[("parent.txt", "v1")]);
        let head = git(root, &["rev-parse", "HEAD"]).trim().to_owned();
        git(
            root,
            &[
                "update-index",
                "--add",
                "--cacheinfo",
                &format!("160000,{head},vendor/sub"),
            ],
        );

        // Populate vendor/sub with plain files and no .git marker before capture.
        fs::create_dir_all(root.join("vendor/sub")).unwrap();
        fs::write(root.join("vendor/sub/keep.txt"), "keep-me").unwrap();
        let tree_oid = capture_git_tree_oid(root).unwrap();
        let listing = git(root, &["ls-tree", "-r", &tree_oid]);
        assert!(listing.contains(&format!("160000 commit {head}\tvendor/sub")));
        assert!(!listing.contains("vendor/sub/keep.txt"));

        fs::write(root.join("parent.txt"), "v2").unwrap();
        fs::write(root.join("extra.txt"), "remove-me").unwrap();

        restore_git_tree_oid(root, &tree_oid).unwrap();
        assert_eq!(fs::read_to_string(root.join("parent.txt")).unwrap(), "v1");
        assert!(!root.join("extra.txt").exists());
        assert_eq!(
            fs::read_to_string(root.join("vendor/sub/keep.txt")).unwrap(),
            "keep-me"
        );
    }

    #[test]
    fn restore_does_not_mutate_gitlink_paths_or_write_into_nested_repo() {
        let repo = git_repo();
        let root = repo.path();
        commit_files(root, &[("parent.txt", "v1")]);
        let head = git(root, &["rev-parse", "HEAD"]).trim().to_owned();
        git(
            root,
            &[
                "update-index",
                "--add",
                "--cacheinfo",
                &format!("160000,{head},vendor/sub"),
            ],
        );
        fs::create_dir_all(root.join("vendor/sub")).unwrap();
        let tree_oid = capture_git_tree_oid(root).unwrap();

        // Replace gitlink directory with a regular file: restore must not delete it or make an empty dir.
        fs::remove_dir_all(root.join("vendor/sub")).unwrap();
        fs::write(root.join("vendor/sub"), "user-file").unwrap();
        fs::write(root.join("parent.txt"), "v2").unwrap();
        restore_git_tree_oid(root, &tree_oid).unwrap();
        assert!(root.join("vendor/sub").is_file());
        assert_eq!(
            fs::read_to_string(root.join("vendor/sub")).unwrap(),
            "user-file"
        );
        assert_eq!(fs::read_to_string(root.join("parent.txt")).unwrap(), "v1");

        // Replace vendor/ with a nested Git repository: restore must not create vendor/sub inside it.
        fs::remove_dir_all(root.join("vendor")).unwrap();
        git(root, &["init", "-q", "vendor"]);
        fs::write(root.join("vendor/work.txt"), "nested-work").unwrap();
        fs::write(root.join("parent.txt"), "v3").unwrap();
        restore_git_tree_oid(root, &tree_oid).unwrap();
        assert!(!root.join("vendor/sub").exists());
        assert_eq!(
            fs::read_to_string(root.join("vendor/work.txt")).unwrap(),
            "nested-work"
        );
        assert_eq!(fs::read_to_string(root.join("parent.txt")).unwrap(), "v1");
    }

    #[test]
    fn restore_refuses_to_replace_protected_target_directory() {
        let repo = git_repo();
        let root = repo.path();
        commit_files(
            root,
            &[("target", "file-v1\n"), ("foo", "foo-v1\n"), ("other.txt", "v1\n")],
        );
        let oid = capture_git_tree_oid(root).unwrap();

        // Top-level colliding target directory.
        fs::remove_file(root.join("target")).unwrap();
        fs::create_dir(root.join("target")).unwrap();
        fs::write(root.join("target/artifact.bin"), "keep").unwrap();
        fs::write(root.join("created.txt"), "extra").unwrap();

        assert!(matches!(
            restore_git_tree_oid(root, &oid),
            Err(StoreError::Git(msg)) if msg.contains("protected directory")
        ));
        assert_eq!(
            fs::read_to_string(root.join("target/artifact.bin")).unwrap(),
            "keep"
        );
        assert_eq!(
            fs::read_to_string(root.join("created.txt")).unwrap(),
            "extra"
        );

        // Nested target directory inside a colliding directory.
        fs::remove_dir_all(root.join("target")).unwrap();
        fs::write(root.join("target"), "file-v1\n").unwrap();
        fs::remove_file(root.join("foo")).unwrap();
        fs::create_dir_all(root.join("foo/target")).unwrap();
        fs::write(root.join("foo/target/artifact.bin"), "keep-nested").unwrap();

        assert!(matches!(
            restore_git_tree_oid(root, &oid),
            Err(StoreError::Git(msg)) if msg.contains("protected directory")
        ));
        assert_eq!(
            fs::read_to_string(root.join("foo/target/artifact.bin")).unwrap(),
            "keep-nested"
        );
        assert_eq!(
            fs::read_to_string(root.join("created.txt")).unwrap(),
            "extra"
        );
    }

    #[cfg(unix)]
    #[test]
    fn restore_replaces_ignored_file_and_symlink_ancestors_without_following_links() {
        let repo = git_repo();
        let root = repo.path();
        let foo = root.join("foo");
        fs::create_dir(&foo).unwrap();
        commit_files(
            root,
            &[(".gitignore", "foo\n*.log\n"), ("foo/bar.txt", "saved")],
        );
        let oid = capture_git_tree_oid(root).unwrap();
        fs::write(root.join("keep.log"), "ignored").unwrap();
        fs::remove_dir_all(&foo).unwrap();
        fs::write(&foo, "blocker").unwrap();
        restore_git_tree_oid(root, &oid).unwrap();
        assert_eq!(fs::read_to_string(foo.join("bar.txt")).unwrap(), "saved");

        let outside = TempDir::new().unwrap();
        let external = outside.path().join("bar.txt");
        fs::create_dir(&external).unwrap();
        fs::write(external.join("keep"), "external").unwrap();
        fs::remove_dir_all(&foo).unwrap();
        std::os::unix::fs::symlink(outside.path(), &foo).unwrap();
        restore_git_tree_oid(root, &oid).unwrap();
        assert!(!foo.is_symlink());
        assert_eq!(fs::read_to_string(foo.join("bar.txt")).unwrap(), "saved");
        assert_eq!(
            fs::read_to_string(external.join("keep")).unwrap(),
            "external"
        );
        assert_eq!(
            fs::read_to_string(root.join("keep.log")).unwrap(),
            "ignored"
        );
    }

    #[test]
    fn capture_git_tree_oid_preserves_real_git_index_bytes() {
        let repo = git_repo();
        commit_files(repo.path(), &[("tracked.txt", "v1\n")]);

        // Stage one partial edit in the real index, and also leave an untracked file on disk.
        fs::write(repo.path().join("tracked.txt"), "v2-staged\n").unwrap();
        git(repo.path(), &["add", "tracked.txt"]);
        fs::write(repo.path().join("untracked.txt"), "dirty-worktree\n").unwrap();

        let index_path = repo.path().join(".git/index");
        let index_before = fs::read(&index_path).unwrap();

        let oid1 = capture_git_tree_oid(repo.path()).expect("capture working tree OID");
        let index_after = fs::read(&index_path).unwrap();
        assert_eq!(index_before, index_after, ".git/index must remain untouched");

        // Modifying the untracked file changes the captured working-tree OID.
        fs::write(repo.path().join("untracked.txt"), "dirty-worktree-2\n").unwrap();
        let oid2 = capture_git_tree_oid(repo.path()).expect("capture updated tree OID");
        assert_ne!(oid1, oid2);
        assert_eq!(index_before, fs::read(&index_path).unwrap());
    }

    #[test]
    fn restore_git_tree_oid_rolls_back_edits_deletes_new_files_and_preserves_index_and_target() {
        let repo = git_repo();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        commit_files(
            repo.path(),
            &[
                (".gitignore", "target/\n"),
                ("src/lib.rs", "pub fn v() -> i32 { 1 }\n"),
            ],
        );

        // Leave a staged change in real .git/index and an ignored build artifact in target/.
        fs::write(repo.path().join("src/lib.rs"), "pub fn v() -> i32 { 2 }\n").unwrap();
        git(repo.path(), &["add", "src/lib.rs"]);
        fs::create_dir_all(repo.path().join("target/release")).unwrap();
        fs::write(repo.path().join("target/release/keep.bin"), b"artifact-v1").unwrap();

        let index_path = repo.path().join(".git/index");
        let index_before = fs::read(&index_path).unwrap();

        // Snapshot working tree at v2.
        let oid_v2 = capture_git_tree_oid(repo.path()).expect("capture v2 tree");

        // Now edit existing file, delete nothing, create new files in nested dirs, and add target artifact.
        fs::write(repo.path().join("src/lib.rs"), "pub fn v() -> i32 { 999 }\n").unwrap();
        fs::create_dir_all(repo.path().join("src/created")).unwrap();
        fs::write(repo.path().join("src/created/temp.rs"), "pub fn extra() {}\n").unwrap();
        fs::write(repo.path().join("target/release/newer.bin"), b"artifact-v2").unwrap();

        restore_git_tree_oid(repo.path(), &oid_v2).expect("restore v2 tree");

        assert_eq!(
            fs::read_to_string(repo.path().join("src/lib.rs")).unwrap(),
            "pub fn v() -> i32 { 2 }\n"
        );
        assert!(!repo.path().join("src/created/temp.rs").exists());
        assert!(!repo.path().join("src/created").exists());
        assert_eq!(
            fs::read(repo.path().join("target/release/keep.bin")).unwrap(),
            b"artifact-v1"
        );
        assert_eq!(
            fs::read(repo.path().join("target/release/newer.bin")).unwrap(),
            b"artifact-v2"
        );
        assert_eq!(
            index_before,
            fs::read(&index_path).unwrap(),
            "real .git/index must remain byte-for-byte untouched across restore"
        );
        assert_eq!(capture_git_tree_oid(repo.path()).as_deref(), Some(oid_v2.as_str()));
    }

    #[test]
    fn shared_store_delta_save_never_mixes_equal_count_divergent_records() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let store_clone = store.clone();

        let initial = record_with("sess-shared", "Initial", 1000);
        store.save_session(&initial).unwrap();

        let (mut rec_a, rev_a) = store.load_session_with_revision("sess-shared").unwrap();
        let mut rec_b = initial.clone();
        rec_b.continuation_id = "cont-B".into();
        rec_b.transcript_fallback = vec![
            message("user", "different-user-B"),
            message("assistant", "different-assistant-B"),
        ];
        // Publishing B through the cloned store handle must not redirect A's delta append onto B's log.
        let (_, _rev_b) = store_clone.save_session_with_revision(&rec_b).unwrap();

        let base_msgs = rec_a.transcript_fallback.len();
        let base_cps = rec_a.checkpoints.len();
        rec_a.continuation_id = "cont-A".into();
        rec_a.transcript_fallback.push(message("user", "suffix-A"));
        store
            .save_session_delta(&rec_a, rev_a.as_ref(), base_msgs, base_cps)
            .unwrap();

        let loaded = store.load_session("sess-shared").unwrap();
        assert_eq!(loaded.continuation_id, "cont-A");
        assert_eq!(loaded.transcript_fallback, rec_a.transcript_fallback);
        assert!(
            !loaded
                .transcript_fallback
                .iter()
                .any(|m| m.text.contains("different-"))
        );
    }

    #[test]
    fn migrate_record_returns_none_when_another_writer_already_migrated() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);

        let newer = record_with("sess-mig", "Newer", 2000);
        store.save_session(&newer).unwrap();

        let stale_legacy = record_with("sess-mig", "Stale", 1000);
        let migrated = store.migrate_record("sess-mig", &stale_legacy).unwrap();
        assert!(
            migrated.is_none(),
            "migrate_record must not return another writer's revision token"
        );
        assert_eq!(store.load_session("sess-mig").unwrap(), newer);
    }

    #[test]
    fn streaming_layout_probe_classifies_version_presence_without_full_value() {
        let p = Path::new("sess.json");
        assert!(matches!(
            classify_layout(p, br#"{"session_id":"s","transcript_fallback":[1,2,3]}"#).unwrap(),
            LayoutKind::Legacy
        ));
        assert!(matches!(
            classify_layout(p, br#"{"version":1,"manifest":{}}"#).unwrap(),
            LayoutKind::ManifestV1
        ));
        assert!(matches!(
            classify_layout(p, br#"{"version":2,"manifest":{}}"#).unwrap(),
            LayoutKind::Unsupported(2)
        ));
        assert!(matches!(
            classify_layout(p, br#"{"version":null,"session_id":"s"}"#).unwrap(),
            LayoutKind::InvalidVersion(ref raw) if raw == "null"
        ));
        assert!(matches!(
            classify_layout(p, br#"[]"#),
            Err(StoreError::CorruptSession { .. })
        ));
    }

    #[test]
    fn stored_message_metadata_round_trips_and_legacy_lines_default_to_none() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);

        let mut rec = record_with("sess-meta", "Metadata round trip", 1000);
        rec.transcript_fallback = vec![
            StoredMessage {
                role: "tool".into(),
                text: "success: true\nSummary: done".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("call-1".into()),
                tool_name: Some("modify".into()),
                is_error: false,
                image_urls: Vec::new(),
                metadata: Some(StoredMessageMetadata {
                    modified_files: vec![StoredFileEdit {
                        path: "docs/a, b.md".into(),
                        op: "modify (+2 -0)".into(),
                    }],
                    inspected_files: vec!["a/pin.rs".into()],
                    executed_commands: vec![StoredCommandRecord {
                        command: "cargo test".into(),
                        status: "FAILED (exit 101)".into(),
                    }],
                    compaction_handoff: None,
                }),
            },
            StoredMessage {
                role: "user".into(),
                text: "Compacted session context:\nGoal: keep going\n".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_name: None,
                is_error: false,
                image_urls: Vec::new(),
                metadata: Some(StoredMessageMetadata {
                    modified_files: Vec::new(),
                    inspected_files: Vec::new(),
                    executed_commands: Vec::new(),
                    compaction_handoff: Some(StoredCompactionLedger {
                        modified_files: vec![StoredFileEdit {
                            path: "src/lib.rs".into(),
                            op: "modify (+1 -0)".into(),
                        }],
                        read_files: vec!["src/main.rs".into()],
                        commands: vec![StoredCommandRecord {
                            command: "cargo test".into(),
                            status: "FAILED (exit 101)".into(),
                        }],
                        user_requests: vec!["Fix parser".into()],
                    }),
                }),
            },
        ];

        store.save_session(&rec).unwrap();
        let loaded = store.load_session("sess-meta").unwrap();
        assert_eq!(loaded.transcript_fallback, rec.transcript_fallback);
        assert!(loaded.transcript_fallback[1].is_compaction_handoff());
        assert!(!loaded.transcript_fallback[0].is_compaction_handoff());

        // Legacy StoredMessage JSON lacking `metadata` deserializes cleanly with `metadata: None`.
        let legacy: StoredMessage =
            serde_json::from_str(r#"{"role":"user","text":"Compacted session context:\nfake"}"#)
                .unwrap();
        assert!(legacy.metadata.is_none());
        assert!(!legacy.is_compaction_handoff());
    }
}
