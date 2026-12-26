/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Repository guidance discovery: `AGENTS.md` files composed into the trunk system prompt.
//!
//! Guidance is read once per system-prompt construction (session creation, continuation rebuild,
//! and compaction) so every continuation of a session starts from the same message 0 and the
//! `scout` / `audit` / `modify` forks that reuse it through `require_exact_prefix` inherit the
//! same guidance.

#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::{
    collections::HashMap,
    ffi::OsString,
    fs,
    io::{BufRead, BufReader, Read, Write},
    path::{Component, Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

use crate::{safety::contains_git_component, session_store::is_valid_git_oid};

/// File name searched in the repository root and in its ancestor directories.
pub const AGENTS_MD_NAME: &str = "AGENTS.md";

/// Total byte budget shared by every discovered `AGENTS.md` file.
///
/// Guidance occupies the system prompt of every worker continuation, so it competes with
/// repository content for the model context window.
pub const AGENTS_MD_TOTAL_BYTE_CAP: usize = 32 * 1024;

/// Maximum number of ancestor directories inspected above the repository root.
const MAX_ANCESTOR_DEPTH: usize = 8;

// Limit link metadata and cumulative tree reads separately from the guidance text budget.
const MAX_GIT_SYMLINKS: usize = 40;
const MAX_GIT_SYMLINK_BYTES: usize = 4096;
const MAX_GIT_PATH_STEPS: usize = 256;
const MAX_GIT_TREE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_BATCH_DRAIN_BYTES: u64 = 64 * 1024;
const MAX_BATCH_RESPAWNS: usize = MAX_ANCESTOR_DEPTH + 1;

/// One `AGENTS.md` document from disk or a Git tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentsDoc {
    /// Absolute path of the guidance file, before resolving its symlinks.
    pub path: PathBuf,
    /// Document text, clipped to the remaining byte budget.
    pub text: String,
    /// True when the document was clipped by [`AGENTS_MD_TOTAL_BYTE_CAP`].
    pub truncated: bool,
}

/// Reads `AGENTS.md` in `repo_root` and in up to [`MAX_ANCESTOR_DEPTH`] parent directories.
///
/// The byte budget is spent from the most specific document outward, so the cap can only clip the
/// least specific guidance. Returned documents are ordered from the outermost ancestor to
/// `repo_root`, letting the most specific instructions appear last. A missing or unreadable
/// document is skipped without error, and `AGENTS.md` files in subdirectories are not searched
/// because the trunk does not know which subdirectories a turn will touch.
pub fn discover_agents_docs(repo_root: &Path) -> Vec<AgentsDoc> {
    discover(repo_root, None)
}

/// Reads guidance from `target_git_tree_oid` at every visited level inside the Git worktree
/// (within [`MAX_ANCESTOR_DEPTH`] and [`AGENTS_MD_TOTAL_BYTE_CAP`]). Only ancestors above the
/// worktree contribute guidance from disk. The depth, byte budget and document order match
/// [`discover_agents_docs`].
pub fn discover_agents_docs_for_git_tree(
    repo_root: &Path,
    target_git_tree_oid: &str,
) -> Vec<AgentsDoc> {
    discover(repo_root, Some(target_git_tree_oid))
}

fn has_disk_guidance_candidate(root: &Path) -> bool {
    root.ancestors()
        .take(MAX_ANCESTOR_DEPTH + 1)
        .any(|dir| fs::symlink_metadata(dir.join(AGENTS_MD_NAME)).is_ok())
}

fn discover(repo_root: &Path, tree: Option<&str>) -> Vec<AgentsDoc> {
    let Ok(root) = repo_root.canonicalize() else {
        return Vec::new();
    };
    if tree.is_none() && !has_disk_guidance_candidate(&root) {
        return Vec::new();
    }
    let toplevel = git_toplevel(&root);
    let mut git_batch = match tree {
        Some(oid) => {
            let Some(top) = toplevel.as_deref() else {
                // Only a known snapshot can inherit guidance from disk ancestors.
                return Vec::new();
            };
            let Some(batch) = GitBatchReader::open(top, oid) else {
                return Vec::new();
            };
            Some(batch)
        }
        None => None,
    };
    let display_root = if repo_root.is_absolute()
        && !repo_root
            .as_os_str()
            .as_encoded_bytes()
            .split(|&b| std::path::is_separator(b.into()))
            .any(|part| matches!(part, b"." | b".."))
    {
        repo_root
    } else {
        &root
    };
    let mut docs = Vec::new();
    let mut seen = Vec::new();
    let mut remaining = AGENTS_MD_TOTAL_BYTE_CAP;
    for (depth, dir) in root.ancestors().take(MAX_ANCESTOR_DEPTH + 1).enumerate() {
        if remaining == 0 {
            break;
        }
        let worktree = toplevel.as_deref().filter(|top| dir.starts_with(top));
        let result = match (tree, worktree, git_batch.as_mut()) {
            (Some(oid), Some(top), Some(batch)) => {
                read_agents_md_from_git_tree(batch, top, oid, dir, &seen, remaining)
            }
            _ => read_agents_md_from_disk(
                dir,
                worktree,
                tree.and(toplevel.as_deref()),
                &seen,
                remaining,
            ),
        };
        let Some((target, bytes)) = result else {
            continue;
        };
        seen.push(target);
        // An absolute alias can name the requested directory without naming its real parents.
        let display_dir = display_root
            .ancestors()
            .nth(depth)
            .filter(|p| depth == 0 || *p == dir || p.canonicalize().is_ok_and(|real| real == dir))
            .unwrap_or(dir);
        let kept = truncate_utf8(&bytes, remaining);
        docs.push(AgentsDoc {
            path: display_dir.join(AGENTS_MD_NAME),
            text: String::from_utf8_lossy(kept).into_owned(),
            truncated: bytes.len() > remaining,
        });
        remaining -= kept.len();
    }
    docs.reverse();
    docs
}

fn git_path(bytes: &[u8]) -> Option<&Path> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Some(Path::new(std::ffi::OsStr::from_bytes(bytes)))
    }
    #[cfg(not(unix))]
    {
        Some(Path::new(std::str::from_utf8(bytes).ok()?))
    }
}

fn git_command(dir: &Path) -> Command {
    let mut command = Command::new("git");
    command
        .arg("-C")
        .arg(dir)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_COMMON_DIR")
        .env_remove("GIT_OBJECT_DIRECTORY")
        .env_remove("GIT_ALTERNATE_OBJECT_DIRECTORIES")
        .env("GIT_NO_LAZY_FETCH", "1")
        .env("GIT_TERMINAL_PROMPT", "0");
    command
}

fn git_toplevel(root: &Path) -> Option<PathBuf> {
    // Repository configuration cannot extend the worktree past its nearest .git entry.
    let boundary = root
        .ancestors()
        .find(|dir| fs::symlink_metadata(dir.join(".git")).is_ok())?;
    let output = git_command(root)
        .args(["rev-parse", "--show-toplevel"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = git_path(output.stdout.strip_suffix(b"\n")?)?
        .canonicalize()
        .ok()?;
    (path == boundary).then_some(path)
}

#[cfg(unix)]
fn dir_is_world_writable_or_unreadable(dir: &Path) -> bool {
    !fs::metadata(dir).is_ok_and(|meta| meta.mode() & 0o002 == 0)
}

#[cfg(unix)]
fn trusted_ancestor_file(dir: &Path, owner: u32) -> bool {
    // Other users can supply guidance in a shared directory even if it has the sticky bit.
    owner == 0 || owner == unsafe { libc::geteuid() } || !dir_is_world_writable_or_unreadable(dir)
}

#[cfg(unix)]
fn resolve_ancestor_candidate(dir: &Path) -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt;

    let mut current = dir.to_path_buf();
    let mut pending = vec![std::ffi::OsString::from(AGENTS_MD_NAME)];
    let mut links = 0;
    for step in 0..MAX_GIT_PATH_STEPS {
        let part = pending.pop()?;
        if part == "." {
            continue;
        }
        if part == ".." {
            if current == dir || !current.pop() {
                return None;
            }
            continue;
        }
        if contains_git_component(Path::new(&part)) {
            return None;
        }
        let parent_untrusted = dir_is_world_writable_or_unreadable(&current);
        let next = current.join(&part);
        let meta = fs::symlink_metadata(&next).ok()?;
        if parent_untrusted
            && (meta.file_type().is_symlink()
                || (meta.uid() != 0 && meta.uid() != unsafe { libc::geteuid() }))
        {
            return None;
        }
        if meta.file_type().is_symlink() {
            links += 1;
            if links > MAX_GIT_SYMLINKS {
                return None;
            }
            let dest = fs::read_link(&next).ok()?;
            let dest_bytes = dest.as_os_str().as_bytes();
            if dest_bytes.is_empty()
                || (pending.is_empty()
                    && (dest_bytes.ends_with(b"/")
                        || dest_bytes.ends_with(b"/.")
                        || dest_bytes == b"."))
            {
                return None;
            }
            let rel = if dest.is_absolute() {
                let stripped = dest.strip_prefix(dir).ok()?;
                current = dir.to_path_buf();
                stripped
            } else {
                dest.as_path()
            };
            let parts: Vec<std::ffi::OsString> = rel
                .components()
                .map(|c| match c {
                    Component::Normal(name) => Some(name.to_owned()),
                    Component::CurDir => Some(std::ffi::OsString::from(".")),
                    Component::ParentDir => Some(std::ffi::OsString::from("..")),
                    Component::RootDir | Component::Prefix(_) => None,
                })
                .collect::<Option<Vec<_>>>()?;
            if parts.len() + pending.len() > MAX_GIT_PATH_STEPS - step - 1 {
                return None;
            }
            pending.extend(parts.into_iter().rev());
            continue;
        }
        current = next;
        if pending.is_empty() {
            return (meta.is_file() && current.starts_with(dir)).then_some(current);
        }
        if !meta.is_dir() {
            return None;
        }
    }
    None
}

fn read_agents_md_from_disk(
    dir: &Path,
    worktree: Option<&Path>,
    rewinding: Option<&Path>,
    seen: &[PathBuf],
    remaining: usize,
) -> Option<(PathBuf, Vec<u8>)> {
    let candidate = dir.join(AGENTS_MD_NAME);
    #[cfg(unix)]
    let target = if worktree.is_none() {
        resolve_ancestor_candidate(dir)?
    } else {
        candidate.canonicalize().ok()?
    };
    #[cfg(not(unix))]
    let target = candidate.canonicalize().ok()?;
    let relative = target.strip_prefix(worktree.unwrap_or(dir)).ok()?;
    if contains_git_component(relative)
        || rewinding.is_some_and(|top| target.starts_with(top))
        || seen.contains(&target)
        || !fs::symlink_metadata(&target).ok()?.is_file()
    {
        return None;
    }
    let mut options = fs::File::options();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // A FIFO substituted before open must not block the descriptor check.
        options.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
    }
    let file = options.open(&target).ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() {
        return None;
    }
    #[cfg(unix)]
    if worktree.is_none()
        && (!trusted_ancestor_file(dir, metadata.uid())
            || !target
                .parent()
                .is_some_and(|parent| trusted_ancestor_file(parent, metadata.uid())))
    {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(remaining.saturating_add(1) as u64)
        .read_to_end(&mut bytes)
        .ok()?;
    Some((target, bytes))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TreeMode {
    RegularFile,
    Symlink,
    Tree,
    Other,
}

struct GitBatchProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl GitBatchProcess {
    fn spawn(top: &Path) -> Option<Self> {
        let mut child = git_command(top)
            .args(["cat-file", "--batch"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let stdin = child.stdin.take()?;
        let stdout = BufReader::new(child.stdout.take()?);
        Some(Self {
            child,
            stdin,
            stdout,
        })
    }

    fn kill_and_reap(mut self) {
        drop(self.stdin);
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    fn close_cleanly(mut self) {
        drop(self.stdin);
        drop(self.stdout);
        let _ = self.child.wait();
    }
}

enum HeaderQuery {
    Present(u64),
    Missing,
    ProtocolError,
}

/// Reuses a single `git cat-file --batch` process across tree traversal and blob reads.
struct GitBatchReader {
    top: PathBuf,
    process: Option<GitBatchProcess>,
    trees: HashMap<String, Vec<u8>>,
    cached_tree_bytes: u64,
    respawns: usize,
}

impl Drop for GitBatchReader {
    fn drop(&mut self) {
        if let Some(process) = self.process.take() {
            process.close_cleanly();
        }
    }
}

impl GitBatchReader {
    fn open(top: &Path, root_tree_oid: &str) -> Option<Self> {
        if !is_valid_git_oid(root_tree_oid) {
            return None;
        }
        let mut reader = Self {
            top: top.to_path_buf(),
            process: Some(GitBatchProcess::spawn(top)?),
            trees: HashMap::new(),
            cached_tree_bytes: 0,
            respawns: 0,
        };
        // Reading and caching the root tree validates that `root_tree_oid` names a tree object.
        reader.load_tree(root_tree_oid)?;
        Some(reader)
    }

    fn abort_process(&mut self) {
        if let Some(process) = self.process.take() {
            process.kill_and_reap();
        }
    }

    fn ensure_process(&mut self) -> Option<&mut GitBatchProcess> {
        if self.process.is_none() {
            if self.respawns >= MAX_BATCH_RESPAWNS {
                return None;
            }
            self.respawns += 1;
            self.process = Some(GitBatchProcess::spawn(&self.top)?);
        }
        self.process.as_mut()
    }

    fn query_header(&mut self, oid: &str, expected_kind: &str) -> Option<u64> {
        if !is_valid_git_oid(oid) {
            return None;
        }
        let outcome = (|| -> HeaderQuery {
            let Some(process) = self.ensure_process() else {
                return HeaderQuery::ProtocolError;
            };
            if process.stdin.write_all(oid.as_bytes()).is_err()
                || process.stdin.write_all(b"\n").is_err()
                || process.stdin.flush().is_err()
            {
                return HeaderQuery::ProtocolError;
            }

            let mut header = String::new();
            // A valid header fits a 64-hex SHA-256 OID, type, and u64 size.
            if process
                .stdout
                .by_ref()
                .take(128)
                .read_line(&mut header)
                .is_err()
            {
                return HeaderQuery::ProtocolError;
            }
            let Some(line) = header.strip_suffix('\n') else {
                return HeaderQuery::ProtocolError;
            };
            let Some((returned_oid, rest)) = line.split_once(' ') else {
                return HeaderQuery::ProtocolError;
            };
            if !returned_oid.eq_ignore_ascii_case(oid) {
                return HeaderQuery::ProtocolError;
            }
            if rest == "missing" {
                return HeaderQuery::Missing;
            }
            let Some((kind, size_str)) = rest.split_once(' ') else {
                return HeaderQuery::ProtocolError;
            };
            if kind != expected_kind {
                return HeaderQuery::ProtocolError;
            }
            match size_str.parse::<u64>() {
                Ok(size) => HeaderQuery::Present(size),
                Err(_) => HeaderQuery::ProtocolError,
            }
        })();
        match outcome {
            HeaderQuery::Present(size) => Some(size),
            HeaderQuery::Missing => None,
            HeaderQuery::ProtocolError => {
                self.abort_process();
                None
            }
        }
    }

    fn read_exact_with_newline(&mut self, size: usize) -> Option<Vec<u8>> {
        let mut bytes = vec![0u8; size];
        let mut terminator = [0u8; 1];
        let ok = {
            let process = self.process.as_mut()?;
            process.stdout.read_exact(&mut bytes).is_ok()
                && process.stdout.read_exact(&mut terminator).is_ok()
                && terminator == [b'\n']
        };
        if !ok {
            self.abort_process();
            return None;
        }
        Some(bytes)
    }

    fn drain_with_newline(&mut self, size: u64) {
        let mut remaining = size;
        let mut buf = [0u8; 4096];
        let mut terminator = [0u8; 1];
        let ok = (|| -> Option<()> {
            let process = self.process.as_mut()?;
            while remaining > 0 {
                let want = (remaining as usize).min(buf.len());
                process.stdout.read_exact(&mut buf[..want]).ok()?;
                remaining -= want as u64;
            }
            process.stdout.read_exact(&mut terminator).ok()?;
            (terminator == [b'\n']).then_some(())
        })()
        .is_some();
        if !ok {
            self.abort_process();
        }
    }

    fn load_tree(&mut self, tree_oid: &str) -> Option<&[u8]> {
        let key = tree_oid.to_ascii_lowercase();
        if !self.trees.contains_key(&key) {
            let size = self.query_header(&key, "tree")?;
            let next_total = self.cached_tree_bytes.checked_add(size)?;
            if next_total > MAX_GIT_TREE_BYTES {
                self.abort_process();
                return None;
            }
            let raw = self.read_exact_with_newline(size as usize)?;
            validate_raw_git_tree(&raw, key.len() / 2)?;
            self.cached_tree_bytes = next_total;
            self.trees.insert(key.clone(), raw);
        }
        self.trees.get(&key).map(Vec::as_slice)
    }

    fn lookup_entry(&mut self, tree_oid: &str, name: &[u8]) -> Option<(TreeMode, String)> {
        let hash_len = tree_oid.len() / 2;
        let raw = self.load_tree(tree_oid)?;
        find_raw_git_tree_entry(raw, hash_len, name)
    }

    fn read_blob(
        &mut self,
        blob_oid: &str,
        max_bytes: usize,
        keep_partial: bool,
    ) -> Option<Vec<u8>> {
        let size = self.query_header(blob_oid, "blob")?;
        if size <= max_bytes as u64 {
            return self.read_exact_with_newline(size as usize);
        }
        if !keep_partial {
            if size <= MAX_BATCH_DRAIN_BYTES {
                self.drain_with_newline(size);
            } else {
                self.abort_process();
            }
            return None;
        }
        let want = max_bytes.saturating_add(1);
        let mut bytes = vec![0u8; want];
        let ok = self
            .process
            .as_mut()
            .is_some_and(|process| process.stdout.read_exact(&mut bytes).is_ok());
        // Always close the batch process after an unconsumed oversized blob tail.
        self.abort_process();
        ok.then_some(bytes)
    }
}

fn hex_encode_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn parse_raw_tree_mode(mode_bytes: &[u8]) -> Option<TreeMode> {
    if mode_bytes.is_empty() || !mode_bytes.iter().all(|b| (b'0'..=b'7').contains(b)) {
        return None;
    }
    let mode = mode_bytes.iter().try_fold(0u32, |acc, &b| {
        acc.checked_mul(8)?.checked_add(u32::from(b - b'0'))
    })?;
    Some(match mode & 0o170000 {
        0o100000 => TreeMode::RegularFile,
        0o120000 => TreeMode::Symlink,
        0o040000 => TreeMode::Tree,
        _ => TreeMode::Other,
    })
}

fn validate_raw_git_tree(raw: &[u8], hash_len: usize) -> Option<()> {
    if !matches!(hash_len, 20 | 32) {
        return None;
    }
    let mut cursor = 0usize;
    while cursor < raw.len() {
        let space = raw[cursor..].iter().position(|&b| b == b' ')?;
        parse_raw_tree_mode(&raw[cursor..cursor + space])?;
        cursor += space + 1;
        let nul = raw[cursor..].iter().position(|&b| b == 0)?;
        if nul == 0 {
            return None;
        }
        cursor += nul + 1;
        if raw.len().saturating_sub(cursor) < hash_len {
            return None;
        }
        cursor += hash_len;
    }
    Some(())
}

fn find_raw_git_tree_entry(
    raw: &[u8],
    hash_len: usize,
    target_name: &[u8],
) -> Option<(TreeMode, String)> {
    let mut cursor = 0usize;
    while cursor < raw.len() {
        let space = raw[cursor..].iter().position(|&b| b == b' ')?;
        let mode = parse_raw_tree_mode(&raw[cursor..cursor + space])?;
        cursor += space + 1;
        let nul = raw[cursor..].iter().position(|&b| b == 0)?;
        let name = &raw[cursor..cursor + nul];
        cursor += nul + 1;
        if raw.len().saturating_sub(cursor) < hash_len {
            return None;
        }
        if name == target_name {
            return Some((mode, hex_encode_lower(&raw[cursor..cursor + hash_len])));
        }
        cursor += hash_len;
    }
    None
}

fn os_str_bytes(value: &std::ffi::OsStr) -> Option<&[u8]> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Some(value.as_bytes())
    }
    #[cfg(not(unix))]
    {
        value.to_str().map(str::as_bytes)
    }
}

fn read_agents_md_from_git_tree(
    batch: &mut GitBatchReader,
    top: &Path,
    tree: &str,
    dir: &Path,
    seen: &[PathBuf],
    remaining: usize,
) -> Option<(PathBuf, Vec<u8>)> {
    let path = dir.strip_prefix(top).ok()?.join(AGENTS_MD_NAME);
    let (target, blob_oid) = resolve_git_blob(batch, top, tree, &path)?;
    if seen.contains(&target) {
        return None;
    }
    let bytes = batch.read_blob(&blob_oid, remaining, true)?;
    Some((target, bytes))
}

// Distinct paths may share a blob. Resolve both identities before reading guidance.
fn resolve_git_blob(
    batch: &mut GitBatchReader,
    top: &Path,
    root_tree_oid: &str,
    rel_path: &Path,
) -> Option<(PathBuf, String)> {
    let mut pending: Vec<OsString> = rel_path
        .components()
        .map(|component| match component {
            Component::Normal(name) => Some(name.to_owned()),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    if pending.is_empty() {
        return None;
    }
    pending.reverse();

    let mut current_path = PathBuf::new();
    let mut tree_stack = vec![root_tree_oid.to_owned()];
    let mut links = 0usize;

    for step in 0..MAX_GIT_PATH_STEPS {
        let part = pending.pop()?;
        if part == "." {
            continue;
        }
        if part == ".." {
            if tree_stack.len() <= 1 || !current_path.pop() {
                return None;
            }
            tree_stack.pop();
            continue;
        }
        if contains_git_component(Path::new(&part)) {
            return None;
        }
        let name_bytes = os_str_bytes(part.as_os_str())?;
        let current_tree = tree_stack.last()?.clone();
        let (mode, oid) = batch.lookup_entry(&current_tree, name_bytes)?;
        match mode {
            TreeMode::RegularFile => {
                if !pending.is_empty() {
                    return None;
                }
                current_path.push(&part);
                return Some((top.join(current_path), oid));
            }
            TreeMode::Tree => {
                if pending.is_empty() {
                    return None;
                }
                current_path.push(&part);
                tree_stack.push(oid);
            }
            TreeMode::Symlink => {
                links += 1;
                if links > MAX_GIT_SYMLINKS {
                    return None;
                }
                let link = batch.read_blob(&oid, MAX_GIT_SYMLINK_BYTES, false)?;
                let destination = git_path(&link)?;
                if link.is_empty()
                    || destination.has_root()
                    || (pending.is_empty()
                        && (link.ends_with(b"/") || link.ends_with(b"/.") || link == b"."))
                {
                    return None;
                }
                let parts: Vec<OsString> = destination
                    .components()
                    .map(|component| match component {
                        Component::Normal(name) => Some(name.to_owned()),
                        Component::CurDir => Some(OsString::from(".")),
                        Component::ParentDir => Some(OsString::from("..")),
                        Component::RootDir | Component::Prefix(_) => None,
                    })
                    .collect::<Option<Vec<_>>>()?;
                if parts.is_empty() || parts.len() + pending.len() > MAX_GIT_PATH_STEPS - step - 1 {
                    return None;
                }
                pending.extend(parts.into_iter().rev());
            }
            TreeMode::Other => return None,
        }
    }
    None
}

/// Renders discovered guidance as one system-prompt section, or `None` when nothing was found.
pub fn compose_section(docs: &[AgentsDoc]) -> Option<String> {
    if docs.is_empty() {
        return None;
    }
    let mut section = String::from(
        "[REPOSITORY GUIDANCE] The AGENTS.md instructions below, ordered from the outermost directory to the repository root, govern work in this repository.\n",
    );
    for doc in docs {
        section.push_str("\n--- ");
        section.push_str(&doc.path.display().to_string());
        section.push_str(" ---\n");
        section.push_str(doc.text.trim_end());
        section.push('\n');
        if doc.truncated {
            section.push_str(&format!(
                "(truncated at the {AGENTS_MD_TOTAL_BYTE_CAP}-byte total AGENTS.md budget)\n"
            ));
        }
    }
    Some(section)
}

/// Appends the discovered repository guidance to `base`, returning `base` unchanged when the
/// repository has no readable `AGENTS.md`.
pub fn compose_system_prompt(base: &str, repo_root: &Path) -> String {
    let docs = discover_agents_docs(repo_root);
    let Some(section) = compose_section(&docs) else {
        return base.to_owned();
    };
    let mut prompt = String::with_capacity(base.len() + section.len() + 2);
    prompt.push_str(base);
    prompt.push_str("\n\n");
    prompt.push_str(&section);
    prompt
}

/// Appends repository guidance resolved for `target_git_tree_oid` when present, so a rewind
/// builds message 0 for the tree it is about to restore rather than the tree it is discarding.
pub fn compose_system_prompt_for_git_tree(
    base: &str,
    repo_root: &Path,
    target_git_tree_oid: Option<&str>,
) -> String {
    let docs = match target_git_tree_oid {
        Some(oid) => discover_agents_docs_for_git_tree(repo_root, oid),
        None => discover_agents_docs(repo_root),
    };
    let Some(section) = compose_section(&docs) else {
        return base.to_owned();
    };
    let mut prompt = String::with_capacity(base.len() + section.len() + 2);
    prompt.push_str(base);
    prompt.push_str("\n\n");
    prompt.push_str(&section);
    prompt
}

/// Clips `bytes` to at most `cap` bytes without splitting a UTF-8 code point.
fn truncate_utf8(bytes: &[u8], cap: usize) -> &[u8] {
    if bytes.len() <= cap {
        return bytes;
    }
    let mut end = cap;
    while end > 0 && (bytes[end] & 0xc0) == 0x80 {
        end -= 1;
    }
    &bytes[..end]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session_store::capture_git_tree_oid;
    use std::fs;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;
    use tempfile::TempDir;

    fn worktree() -> (TempDir, PathBuf) {
        let temp = TempDir::new().unwrap();
        // Keep the entire ancestor search inside the fixture.
        let mut repo = temp.path().to_owned();
        for _ in 0..=MAX_ANCESTOR_DEPTH {
            repo.push("level");
        }
        fs::create_dir_all(&repo).unwrap();
        let status = git_command(&repo).args(["init", "-q"]).status().unwrap();
        assert!(status.success());
        (temp, repo)
    }

    fn doc(dir: &Path, text: &str) -> AgentsDoc {
        AgentsDoc {
            path: dir.join(AGENTS_MD_NAME),
            text: text.to_owned(),
            truncated: false,
        }
    }

    #[cfg(unix)]
    #[test]
    fn guidance_links_read_the_selected_version_of_the_target() {
        let (_temp, repo) = worktree();
        let guidance = repo.join(AGENTS_MD_NAME);
        for target in ["CLAUDE.md", "./CLAUDE.md"] {
            fs::write(repo.join("CLAUDE.md"), "snapshot").unwrap();
            symlink(target, &guidance).unwrap();
            let tree = capture_git_tree_oid(&repo).unwrap();
            fs::write(repo.join("CLAUDE.md"), "working copy").unwrap();

            assert_eq!(discover_agents_docs(&repo), [doc(&repo, "working copy")]);
            assert_eq!(
                discover_agents_docs_for_git_tree(&repo, &tree),
                [doc(&repo, "snapshot")]
            );
            fs::remove_file(&guidance).unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn configured_worktree_cannot_widen_the_guidance_boundary() {
        let (_temp, repo) = worktree();
        fs::write(repo.parent().unwrap().join("outside"), "outside").unwrap();
        symlink("../outside", repo.join(AGENTS_MD_NAME)).unwrap();
        let status = git_command(&repo)
            .args(["config", "core.worktree", "/"])
            .status()
            .unwrap();
        assert!(status.success());
        assert!(git_toplevel(&repo.canonicalize().unwrap()).is_none());
        assert!(discover_agents_docs(&repo).is_empty());
    }

    #[test]
    fn rewind_requires_a_known_tree_and_worktree_even_with_ancestor_guidance() {
        let (_temp, repo) = worktree();
        let parent = repo.parent().unwrap();
        fs::write(parent.join(AGENTS_MD_NAME), "outer").unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "inner").unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        for oid in ["", "HEAD", &"z".repeat(tree.len()), &"f".repeat(tree.len())] {
            assert!(
                discover_agents_docs_for_git_tree(&repo, oid).is_empty(),
                "{oid}"
            );
        }
        assert!(discover_agents_docs_for_git_tree(parent, &tree).is_empty());
    }

    #[test]
    fn linked_worktree_uses_its_own_guidance_and_snapshot() {
        let (_temp, repo) = worktree();
        let status = git_command(&repo)
            .args([
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "initial",
            ])
            .status()
            .unwrap();
        assert!(status.success());
        // The containing repository records this directory as a gitlink, not a document.
        let linked = repo.join(AGENTS_MD_NAME);
        let status = git_command(&repo)
            .args(["worktree", "add", "-q", "--detach"])
            .arg(&linked)
            .status()
            .unwrap();
        assert!(status.success());
        assert!(linked.join(".git").is_file());
        fs::write(linked.join(AGENTS_MD_NAME), "snapshot").unwrap();
        let tree = capture_git_tree_oid(&linked).unwrap();
        fs::write(linked.join(AGENTS_MD_NAME), "working copy").unwrap();
        assert_eq!(
            discover_agents_docs(&linked),
            [doc(&linked, "working copy")]
        );
        assert_eq!(
            discover_agents_docs_for_git_tree(&linked, &tree),
            [doc(&linked, "snapshot")]
        );
        let outer = capture_git_tree_oid(&repo).unwrap();
        assert!(discover_agents_docs_for_git_tree(&repo, &outer).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn guidance_aliases_keep_the_innermost_path_but_equal_files_are_distinct() {
        let (_temp, repo) = worktree();
        let sub = repo.join("sub");
        fs::create_dir(&sub).unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "rules").unwrap();
        let alias = sub.join(AGENTS_MD_NAME);
        symlink("../AGENTS.md", &alias).unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        assert_eq!(discover_agents_docs(&sub), [doc(&sub, "rules")]);
        assert_eq!(
            discover_agents_docs_for_git_tree(&sub, &tree),
            [doc(&sub, "rules")]
        );

        fs::remove_file(&alias).unwrap();
        fs::write(alias, "rules").unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        let expected = [doc(&repo, "rules"), doc(&sub, "rules")];
        assert_eq!(discover_agents_docs(&sub), expected);
        assert_eq!(discover_agents_docs_for_git_tree(&sub, &tree), expected);
    }

    #[cfg(unix)]
    #[test]
    fn guidance_rejects_escaping_and_unresolved_links() {
        let (_temp, repo) = worktree();
        let secret = repo.parent().unwrap().join("secret.txt");
        fs::write(&secret, "private").unwrap();
        let guidance = repo.join(AGENTS_MD_NAME);
        fs::write(repo.join("plain"), "not a directory").unwrap();
        for target in [
            secret.as_path(),
            Path::new("plain/rules"),
            Path::new("../secret.txt"),
            Path::new("missing"),
            Path::new(AGENTS_MD_NAME),
        ] {
            symlink(target, &guidance).unwrap();
            let tree = capture_git_tree_oid(&repo).unwrap();
            assert!(discover_agents_docs(&repo).is_empty(), "{target:?}");
            assert!(discover_agents_docs_for_git_tree(&repo, &tree).is_empty());
            fs::remove_file(&guidance).unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn guidance_rejects_links_into_git_metadata_at_any_depth() {
        let (_temp, repo) = worktree();
        let guidance = repo.join(AGENTS_MD_NAME);
        assert!(repo.join(".git/config").is_file());
        symlink(".git/config", &guidance).unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        assert!(discover_agents_docs(&repo).is_empty());
        assert!(discover_agents_docs_for_git_tree(&repo, &tree).is_empty());

        for name in ["nested/.GIT", "nested/.git"] {
            fs::remove_file(&guidance).unwrap();
            fs::create_dir_all(repo.join(name)).unwrap();
            let config = Path::new(name).join("config");
            fs::write(repo.join(&config), "private").unwrap();
            symlink(config, &guidance).unwrap();
            assert!(guidance.is_file());
            assert!(discover_agents_docs(&repo).is_empty());
        }
    }

    #[cfg(unix)]
    #[test]
    fn rewind_follows_links_through_snapshot_directories() {
        let (_temp, repo) = worktree();
        let sub = repo.join("sub");
        fs::create_dir(repo.join("rules")).unwrap();
        fs::write(repo.join("rules/AGENTS.md"), "snapshot").unwrap();
        symlink("rules", &sub).unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        fs::remove_file(&sub).unwrap();
        fs::create_dir(&sub).unwrap();
        fs::write(sub.join(AGENTS_MD_NAME), "discarded").unwrap();
        assert_eq!(
            discover_agents_docs_for_git_tree(&sub, &tree),
            [doc(&sub, "snapshot")]
        );
    }

    #[cfg(unix)]
    #[test]
    fn rewind_limits_link_count_and_path_steps_independently() {
        let (_temp, repo) = worktree();
        fs::write(repo.join("rules"), "snapshot").unwrap();
        let mut target = PathBuf::from("rules");
        for i in 1..MAX_GIT_SYMLINKS {
            let name = PathBuf::from(i.to_string());
            symlink(target, repo.join(&name)).unwrap();
            target = name;
        }
        let guidance = repo.join(AGENTS_MD_NAME);
        symlink(&target, &guidance).unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        assert_eq!(
            discover_agents_docs_for_git_tree(&repo, &tree),
            [doc(&repo, "snapshot")]
        );
        fs::remove_file(&guidance).unwrap();
        symlink(target, repo.join("extra")).unwrap();
        symlink("extra", &guidance).unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        assert!(discover_agents_docs_for_git_tree(&repo, &tree).is_empty());

        fs::remove_file(&guidance).unwrap();
        fs::create_dir(repo.join("d")).unwrap();
        fs::write(repo.join("d/file"), "keeps the directory in the tree").unwrap();
        let path = "d/../".repeat(MAX_GIT_PATH_STEPS / 2) + "rules";
        symlink(path, &guidance).unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        assert_eq!(discover_agents_docs(&repo), [doc(&repo, "snapshot")]);
        assert!(discover_agents_docs_for_git_tree(&repo, &tree).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn shared_ancestors_accept_only_user_or_root_owned_guidance() {
        use std::os::unix::fs::PermissionsExt;

        let (_temp, repo) = worktree();
        let parent = repo.parent().unwrap();
        let guidance = parent.join(AGENTS_MD_NAME);
        fs::write(&guidance, "outer").unwrap();
        let other = if fs::metadata(&guidance).unwrap().uid() == 1 {
            2
        } else {
            1
        };
        fs::set_permissions(parent, fs::Permissions::from_mode(0o1777)).unwrap();
        assert!(!trusted_ancestor_file(parent, other));
        assert!(trusted_ancestor_file(parent, 0));
        assert_eq!(discover_agents_docs(&repo), [doc(parent, "outer")]);

        // Symlinks in a world-writable ancestor are rejected even if the target is user-owned.
        fs::remove_file(&guidance).unwrap();
        fs::write(parent.join("user.md"), "user").unwrap();
        symlink("user.md", &guidance).unwrap();
        assert!(discover_agents_docs(&repo).is_empty());

        // Missing/unreadable directories fail closed for non-owner files.
        assert!(!trusted_ancestor_file(&parent.join("nonexistent"), other));

        // Restore non-world-writable permissions on parent and check world-writable target subdir.
        fs::set_permissions(parent, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(trusted_ancestor_file(parent, other));
        let shared = parent.join("shared");
        fs::create_dir(&shared).unwrap();
        fs::write(shared.join("rules.md"), "sub").unwrap();
        fs::set_permissions(&shared, fs::Permissions::from_mode(0o1777)).unwrap();
        assert!(!trusted_ancestor_file(&shared, other));
        fs::remove_file(&guidance).unwrap();
        symlink("shared/rules.md", &guidance).unwrap();
        assert_eq!(discover_agents_docs(&repo), [doc(parent, "sub")]);

        // A symlink planted inside a world-writable subdirectory is rejected even if it
        // redirects to a user-owned file in a non-world-writable sibling directory.
        let private = parent.join("private");
        fs::create_dir(&private).unwrap();
        fs::write(private.join("notes"), "secret").unwrap();
        fs::remove_file(shared.join("rules.md")).unwrap();
        symlink("../private/notes", shared.join("rules.md")).unwrap();
        assert!(discover_agents_docs(&repo).is_empty());
        fs::set_permissions(&shared, fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn guidance_rejects_trailing_directory_markers_on_blob_links() {
        let (_temp, repo) = worktree();
        let guidance = repo.join(AGENTS_MD_NAME);
        fs::write(repo.join("rules"), "not a directory").unwrap();
        for target in ["rules/", "rules/.", "."] {
            symlink(target, &guidance).unwrap();
            let tree = capture_git_tree_oid(&repo).unwrap();
            assert!(discover_agents_docs(&repo).is_empty(), "{target}");
            assert!(
                discover_agents_docs_for_git_tree(&repo, &tree).is_empty(),
                "{target}"
            );
            fs::remove_file(&guidance).unwrap();
        }
        // Trailing slash on an intermediate directory link still resolves to its AGENTS.md blob.
        let dir_target = repo.join("rules_dir");
        fs::create_dir(&dir_target).unwrap();
        fs::write(dir_target.join(AGENTS_MD_NAME), "snapshot").unwrap();
        let sub = repo.join("sub");
        symlink("rules_dir/", &sub).unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        fs::remove_file(&sub).unwrap();
        fs::create_dir(&sub).unwrap();
        fs::write(sub.join(AGENTS_MD_NAME), "discarded").unwrap();
        assert_eq!(
            discover_agents_docs_for_git_tree(&sub, &tree),
            [doc(&sub, "snapshot")]
        );
    }

    #[test]
    fn guidance_rejects_directories_instead_of_rendering_tree_listings() {
        let (_temp, repo) = worktree();
        let guidance = repo.join(AGENTS_MD_NAME);
        fs::create_dir(&guidance).unwrap();
        fs::write(guidance.join("rules"), "not guidance").unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        assert!(discover_agents_docs(&repo).is_empty());
        assert!(discover_agents_docs_for_git_tree(&repo, &tree).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn guidance_skips_a_fifo_without_a_writer() {
        let (_temp, repo) = worktree();
        let status = Command::new("mkfifo")
            .arg(repo.join(AGENTS_MD_NAME))
            .status()
            .unwrap();
        assert!(status.success());
        fs::write(repo.parent().unwrap().join(AGENTS_MD_NAME), "outer").unwrap();
        assert_eq!(
            discover_agents_docs(&repo),
            [doc(repo.parent().unwrap(), "outer")]
        );
    }

    #[test]
    fn relative_roots_visit_the_worktree_once_without_disk_fallback() {
        // Run in a child so the fixture's working directory is private to this test.
        let fixture = "sub/guidance-snapshot.oid";
        if let Ok(tree) = fs::read_to_string(fixture) {
            let root = Path::new(".").canonicalize().unwrap();
            let sub = root.join("sub");
            assert_eq!(git_toplevel(&sub).as_deref(), Some(root.as_path()));
            assert_eq!(
                discover_agents_docs_for_git_tree(Path::new("sub"), &tree),
                [doc(&sub, "snapshot")]
            );
            for path in [Path::new("."), Path::new("sub/..")] {
                assert_eq!(discover_agents_docs(path), [doc(&root, "discarded")]);
                assert!(discover_agents_docs_for_git_tree(path, &tree).is_empty());
            }
            return;
        }
        let (_temp, repo) = worktree();
        let sub = repo.join("sub");
        fs::create_dir(&sub).unwrap();
        fs::write(sub.join(AGENTS_MD_NAME), "snapshot").unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        fs::write(repo.join(fixture), tree).unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "discarded").unwrap();
        fs::remove_file(sub.join(AGENTS_MD_NAME)).unwrap();
        let output = Command::new(std::env::current_exe().unwrap())
            .current_dir(repo)
            .env("GIT_DIR", "missing")
            .arg("--exact")
            .arg(std::thread::current().name().unwrap())
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("1 passed"),
            "{output:?}"
        );
    }

    #[test]
    fn rewind_uses_the_snapshot_through_the_worktree_root() {
        let (_temp, repo) = worktree();
        let parent = repo.parent().unwrap();
        let sub = repo.join("crates/a");
        fs::create_dir_all(&sub).unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "root").unwrap();
        fs::write(sub.join(AGENTS_MD_NAME), "crate").unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        fs::write(parent.join(AGENTS_MD_NAME), "user").unwrap();
        for dir in [repo.as_path(), sub.parent().unwrap(), &sub] {
            fs::write(dir.join(AGENTS_MD_NAME), "discarded").unwrap();
        }
        assert_eq!(
            discover_agents_docs_for_git_tree(&sub, &tree),
            [doc(parent, "user"), doc(&repo, "root"), doc(&sub, "crate")]
        );
    }

    #[cfg(unix)]
    #[test]
    fn absolute_alias_displays_the_requested_root_but_walks_real_parents() {
        let (temp, repo) = worktree();
        let sub = repo.join("sub");
        fs::create_dir(&sub).unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "root").unwrap();
        fs::write(sub.join(AGENTS_MD_NAME), "inner").unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        let alias = temp.path().join("alias");
        symlink(&sub, &alias).unwrap();
        fs::write(temp.path().join(AGENTS_MD_NAME), "unrelated").unwrap();
        let expected = [
            doc(&repo.canonicalize().unwrap(), "root"),
            doc(&alias, "inner"),
        ];
        assert_eq!(discover_agents_docs(&alias), expected);
        assert_eq!(discover_agents_docs_for_git_tree(&alias, &tree), expected);
        assert_eq!(
            discover_agents_docs(&alias.join("..")),
            [doc(&repo.canonicalize().unwrap(), "root")]
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn rewind_preserves_non_utf8_worktree_and_directory_names() {
        use std::os::unix::ffi::OsStrExt;
        let (_temp, repo) = worktree();
        let top = repo.with_file_name(std::ffi::OsStr::from_bytes(b"repo\xff "));
        fs::rename(repo, &top).unwrap();
        let sub = top.join(std::ffi::OsStr::from_bytes(b"crate\xfe"));
        fs::create_dir(&sub).unwrap();
        fs::write(sub.join(AGENTS_MD_NAME), "snapshot").unwrap();
        // Build the tree directly with git because `capture_git_tree_oid` requires UTF-8 paths.
        assert!(
            git_command(&top)
                .args(["add", "-A"])
                .status()
                .unwrap()
                .success()
        );
        let write_tree = git_command(&top).arg("write-tree").output().unwrap();
        assert!(write_tree.status.success());
        let tree = String::from_utf8(write_tree.stdout)
            .unwrap()
            .trim()
            .to_owned();
        fs::write(sub.join(AGENTS_MD_NAME), "discarded").unwrap();
        assert_eq!(
            discover_agents_docs_for_git_tree(&sub, &tree),
            [doc(&sub, "snapshot")]
        );
    }

    #[test]
    fn disk_and_git_distinguish_exact_budget_from_oversized_guidance() {
        let (_temp, repo) = worktree();
        let cap = AGENTS_MD_TOTAL_BYTE_CAP;
        let prefix = "x".repeat(cap);
        for size in [cap, cap + 1, cap * 32] {
            fs::write(repo.join(AGENTS_MD_NAME), "x".repeat(size)).unwrap();
            let tree = capture_git_tree_oid(&repo).unwrap();
            for docs in [
                discover_agents_docs(&repo),
                discover_agents_docs_for_git_tree(&repo, &tree),
            ] {
                assert_eq!(docs.len(), 1);
                assert_eq!(docs[0].text, prefix);
                assert_eq!(docs[0].truncated, size > cap);
            }
        }
    }

    #[test]
    fn readers_limit_the_outer_document_to_the_remaining_budget_and_one_byte() {
        let (_temp, repo) = worktree();
        let root = repo.canonicalize().unwrap();
        let sub = repo.join("sub");
        fs::create_dir(&sub).unwrap();
        let inner = "x".repeat(AGENTS_MD_TOTAL_BYTE_CAP - 2);
        fs::write(sub.join(AGENTS_MD_NAME), &inner).unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "a\u{540d}tail").unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        let disk = read_agents_md_from_disk(&root, Some(&root), None, &[], 2).unwrap();
        let mut batch = GitBatchReader::open(&root, &tree).unwrap();
        let git = read_agents_md_from_git_tree(&mut batch, &root, &tree, &root, &[], 2).unwrap();
        assert_eq!(disk.1, b"a\xe5\x90");
        assert_eq!(git.1, disk.1);
        let mut outer = doc(&repo, "a");
        outer.truncated = true;
        let expected = [outer, doc(&sub, &inner)];
        assert_eq!(discover_agents_docs(&sub), expected);
        assert_eq!(discover_agents_docs_for_git_tree(&sub, &tree), expected);
    }

    #[cfg(unix)]
    #[test]
    fn disk_ancestors_confine_links_and_cannot_reintroduce_discarded_guidance() {
        let (temp, repo) = worktree();
        let tree = capture_git_tree_oid(&repo).unwrap();
        let parent = repo.parent().unwrap();
        let guidance = parent.join(AGENTS_MD_NAME);
        let outside = temp.path().join("secret.txt");
        fs::write(&outside, "private").unwrap();
        symlink(outside, &guidance).unwrap();
        assert!(discover_agents_docs(&repo).is_empty());
        assert!(discover_agents_docs_for_git_tree(&repo, &tree).is_empty());

        fs::remove_file(&guidance).unwrap();
        fs::write(parent.join("user.md"), "user").unwrap();
        symlink("user.md", &guidance).unwrap();
        let expected = [doc(parent, "user")];
        assert_eq!(discover_agents_docs(&repo), expected);
        assert_eq!(discover_agents_docs_for_git_tree(&repo, &tree), expected);

        fs::remove_file(&guidance).unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "discarded").unwrap();
        symlink(repo.join(AGENTS_MD_NAME), guidance).unwrap();
        assert!(discover_agents_docs_for_git_tree(&repo, &tree).is_empty());
    }

    #[test]
    fn truncate_utf8_preserves_code_point_boundaries() {
        let text = "a\u{e9}\u{540d}";
        let bytes = text.as_bytes();
        assert_eq!(truncate_utf8(bytes, 0), b"");
        assert_eq!(truncate_utf8(bytes, 1), b"a");
        assert_eq!(truncate_utf8(bytes, 2), b"a");
        assert_eq!(truncate_utf8(bytes, 3), b"a\xc3\xa9");
        assert_eq!(truncate_utf8(bytes, bytes.len()), bytes);
    }

    #[test]
    fn missing_guidance_leaves_the_system_prompt_unchanged() {
        let dir = TempDir::new().unwrap();
        let repo = dir.path().join("repo");
        fs::create_dir(&repo).unwrap();

        let prompt = compose_system_prompt("base prompt", &repo);
        assert_eq!(prompt, "base prompt");
    }

    #[test]
    fn ancestor_guidance_precedes_repository_guidance() {
        let dir = TempDir::new().unwrap();
        let repo = dir.path().join("nested").join("repo");
        fs::create_dir_all(&repo).unwrap();
        fs::write(dir.path().join(AGENTS_MD_NAME), "outer rules").unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "inner rules").unwrap();

        let docs = discover_agents_docs(&repo);
        let texts: Vec<&str> = docs.iter().map(|doc| doc.text.as_str()).collect();
        assert_eq!(texts, vec!["outer rules", "inner rules"]);

        let prompt = compose_system_prompt("base prompt", &repo);
        let outer = prompt.find("outer rules").unwrap();
        let inner = prompt.find("inner rules").unwrap();
        assert!(
            outer < inner,
            "ancestor guidance must precede repository guidance"
        );
    }

    #[test]
    fn byte_budget_clips_the_least_specific_guidance() {
        let dir = TempDir::new().unwrap();
        let repo = dir.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        let large = "x".repeat(AGENTS_MD_TOTAL_BYTE_CAP);
        fs::write(dir.path().join(AGENTS_MD_NAME), &large).unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "inner rules").unwrap();

        let docs = discover_agents_docs(&repo);
        assert_eq!(docs.len(), 2);
        let inner = docs.iter().find(|doc| doc.path.starts_with(&repo)).unwrap();
        assert_eq!(inner.text, "inner rules");
        assert!(
            !inner.truncated,
            "the repository root keeps its full budget"
        );

        let outer = docs
            .iter()
            .find(|doc| doc.path == dir.path().join(AGENTS_MD_NAME))
            .unwrap();
        assert!(outer.truncated);
        assert_eq!(
            inner.text.len() + outer.text.len(),
            AGENTS_MD_TOTAL_BYTE_CAP
        );
        let section = compose_section(&docs).unwrap();
        assert!(section.contains("(truncated at the 32768-byte total AGENTS.md budget)"));
    }

    #[test]
    fn rendered_section_names_each_source_path() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join(AGENTS_MD_NAME), "rules\n").unwrap();

        let docs = discover_agents_docs(dir.path());
        let section = compose_section(&docs).unwrap();
        assert!(section.starts_with("[REPOSITORY GUIDANCE]"));
        assert!(section.contains(&format!(
            "--- {} ---",
            dir.path().join(AGENTS_MD_NAME).display()
        )));
        assert!(section.contains("rules\n"));
    }

    #[test]
    fn plain_discovery_without_agents_md_has_no_disk_candidate() {
        let (_temp, repo) = worktree();
        let nested = repo.join("a/b/c");
        fs::create_dir_all(&nested).unwrap();
        let canonical = nested.canonicalize().unwrap();
        assert!(!has_disk_guidance_candidate(&canonical));
        assert!(discover_agents_docs(&nested).is_empty());
    }

    #[test]
    fn rewind_enforces_git_symlink_byte_cap_empty_and_uppercase_tree_oid() {
        let (_temp, repo) = worktree();
        fs::write(repo.join("rules.md"), "rules").unwrap();
        assert!(
            git_command(&repo)
                .args(["add", "rules.md"])
                .output()
                .unwrap()
                .status
                .success()
        );
        let write_symlink_tree = |link_bytes: &[u8]| -> String {
            let mut hash = git_command(&repo)
                .args(["hash-object", "-w", "--stdin"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            hash.stdin.take().unwrap().write_all(link_bytes).unwrap();
            let hash_out = hash.wait_with_output().unwrap();
            assert!(hash_out.status.success());
            let blob_oid = String::from_utf8(hash_out.stdout)
                .unwrap()
                .trim()
                .to_owned();

            let cacheinfo = format!("120000,{blob_oid},{AGENTS_MD_NAME}");
            let update = git_command(&repo)
                .args(["update-index", "--add", "--cacheinfo", &cacheinfo])
                .output()
                .unwrap();
            assert!(update.status.success());
            let write_tree = git_command(&repo).arg("write-tree").output().unwrap();
            assert!(write_tree.status.success());
            String::from_utf8(write_tree.stdout)
                .unwrap()
                .trim()
                .to_owned()
        };

        // 0-byte 120000 symlink blob must be rejected.
        let empty_tree = write_symlink_tree(b"");
        assert!(discover_agents_docs_for_git_tree(&repo, &empty_tree).is_empty());

        // Guard-sensitive MAX_GIT_SYMLINK_BYTES check: exact 4096-byte link to `rules.md`
        // resolves cleanly (including uppercase tree OID), while 4097-byte link is rejected.
        let padded_link = |len: usize| format!(".{}rules.md", "/".repeat(len - 9)).into_bytes();
        let at_cap_tree = write_symlink_tree(&padded_link(MAX_GIT_SYMLINK_BYTES));
        assert_eq!(
            discover_agents_docs_for_git_tree(&repo, &at_cap_tree),
            [doc(&repo, "rules")]
        );
        assert_eq!(
            discover_agents_docs_for_git_tree(&repo, &at_cap_tree.to_ascii_uppercase()),
            [doc(&repo, "rules")]
        );
        let over_cap_tree = write_symlink_tree(&padded_link(MAX_GIT_SYMLINK_BYTES + 1));
        assert!(discover_agents_docs_for_git_tree(&repo, &over_cap_tree).is_empty());

        // 65 KiB 120000 symlink blob (above MAX_BATCH_DRAIN_BYTES) is rejected and still
        // allows a subsequent level to resolve cleanly via lazy batch respawn.
        let huge_sub = repo.join("sub");
        fs::create_dir_all(&huge_sub).unwrap();
        let mut root_hash = git_command(&repo)
            .args(["hash-object", "-w", "--stdin"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        root_hash
            .stdin
            .take()
            .unwrap()
            .write_all(b"parent guidance")
            .unwrap();
        let root_blob = String::from_utf8(root_hash.wait_with_output().unwrap().stdout)
            .unwrap()
            .trim()
            .to_owned();
        let mut huge_hash = git_command(&repo)
            .args(["hash-object", "-w", "--stdin"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        huge_hash
            .stdin
            .take()
            .unwrap()
            .write_all(&vec![b'x'; (MAX_BATCH_DRAIN_BYTES as usize) + 1024])
            .unwrap();
        let huge_blob = String::from_utf8(huge_hash.wait_with_output().unwrap().stdout)
            .unwrap()
            .trim()
            .to_owned();
        assert!(
            git_command(&repo)
                .args([
                    "update-index",
                    "--add",
                    "--cacheinfo",
                    &format!("100644,{root_blob},{AGENTS_MD_NAME}"),
                    "--cacheinfo",
                    &format!("120000,{huge_blob},sub/{AGENTS_MD_NAME}"),
                ])
                .output()
                .unwrap()
                .status
                .success()
        );
        let mixed_tree = String::from_utf8(
            git_command(&repo)
                .arg("write-tree")
                .output()
                .unwrap()
                .stdout,
        )
        .unwrap()
        .trim()
        .to_owned();
        assert_eq!(
            discover_agents_docs_for_git_tree(&huge_sub, &mixed_tree),
            [doc(&repo, "parent guidance")]
        );
    }

    #[cfg(unix)]
    #[test]
    fn non_worktree_ancestor_enforces_symlink_hop_path_step_and_absolute_in_dir_guards() {
        let temp = TempDir::new().unwrap();
        let outside = temp.path().join("outside");
        let ancestor = temp.path().join("ancestor");
        let leaf = ancestor.join("leaf");
        fs::create_dir_all(&outside).unwrap();
        fs::create_dir_all(&leaf).unwrap();
        let canonical_ancestor = ancestor.canonicalize().unwrap();
        let canonical_outside = outside.canonicalize().unwrap();
        fs::write(ancestor.join("rules.md"), "ancestor rules").unwrap();
        fs::write(outside.join("secret.md"), "outside secret").unwrap();

        let guidance = ancestor.join(AGENTS_MD_NAME);

        // 1. Absolute symlink pointing inside `ancestor` is accepted; outside is rejected.
        symlink(canonical_ancestor.join("rules.md"), &guidance).unwrap();
        assert_eq!(
            discover_agents_docs(&leaf),
            [doc(&ancestor, "ancestor rules")]
        );
        fs::remove_file(&guidance).unwrap();
        symlink(canonical_outside.join("secret.md"), &guidance).unwrap();
        assert!(discover_agents_docs(&leaf).is_empty());

        // 2. Symlink hop limit: chain of MAX_GIT_SYMLINKS succeeds; +1 hop is rejected.
        fs::remove_file(&guidance).unwrap();
        let mut target = PathBuf::from("rules.md");
        for i in 1..MAX_GIT_SYMLINKS {
            let link_name = PathBuf::from(format!("hop_{i}"));
            symlink(&target, ancestor.join(&link_name)).unwrap();
            target = link_name;
        }
        symlink(&target, &guidance).unwrap();
        assert_eq!(
            discover_agents_docs(&leaf),
            [doc(&ancestor, "ancestor rules")]
        );
        fs::remove_file(&guidance).unwrap();
        symlink(&target, ancestor.join("hop_extra")).unwrap();
        symlink("hop_extra", &guidance).unwrap();
        assert!(discover_agents_docs(&leaf).is_empty());

        // 3. Path-step limit: > MAX_GIT_PATH_STEPS components inside ancestor is rejected.
        fs::remove_file(&guidance).unwrap();
        fs::create_dir(ancestor.join("d")).unwrap();
        let long_rel = "d/../".repeat(MAX_GIT_PATH_STEPS / 2) + "rules.md";
        symlink(&long_rel, &guidance).unwrap();
        assert!(discover_agents_docs(&leaf).is_empty());
    }
}
